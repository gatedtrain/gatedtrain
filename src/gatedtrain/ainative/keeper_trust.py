"""AN-8 to AN-10, AN-14, AN-15: the driver side of the keeper.

`KeeperTrust` and `KeeperAlphaLedger` implement the step 1 `TrustBackend` and `AlphaLedger` interfaces as requests to
the keeper (`keeper.protocol.KeeperClient`); the stage machine is unchanged, and the trust stages branch on
`ctx.trust.mode` where the keeper does the work (it splits, scores, gates and builds the report).

A project is bound to one keeper by `bind_project`: `trust/keeper.json` (`KEEPER_BINDING`: the socket, the key
fingerprint and the project id) and `trust/keeper.pub` (`KEEPER_PUB`: the public key the keeper served when the
project was bound). Every call first asks the keeper for its key (`hello`) and refuses (AN-14) a keeper that serves
another key than the binding's, and every envelope received is verified against `trust/keeper.pub` (whose
fingerprint must be the binding's) and appended to the project's receipts (`RECEIPTS`, append-only: one
`O_APPEND | O_NOFOLLOW` write per line, as step 1's ledger; an envelope already there is not appended again). The
receipts are what the machine counts as a side effect, so a spend the keeper reports with a refusal
(`RefusedAfterSpend`) is appended before the refusal is raised and the attempt is logged `failed`.

The receipts are synced with the keeper (`sync`) after every `evaluate`, `gate` and `report`: the keeper lists every
envelope it signed for the project (`records`), and each one the receipts lack is verified and appended. A driver can
miss an envelope without any tampering: a client that gave up during an evaluation never received that attempt's claim
and grant, and the next evaluate settles the attempt in the keeper; after a retrain the identical request that would
return the stored claim is never sent.

The project copy of the key is a convenience, not a trust anchor: `gatedtrain verify` anchors on the key the keeper
serves or on a fingerprint the reader holds (AN-14).
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..canonical import canonical_json, sha256_bytes
from ..errors import Problem, Refused
from ..output import notice
from . import sealed_eval, signing
from .alpha_investing import PLANNING_ALPHA
from .campaign_rules import RULE as CAMPAIGN_RULE, plain_file_name
from .keeper import modes, protocol
from .keeper.protocol import KeeperClient, RefusedAfterSpend
from .project import Project, _refuse_links, _write_atomic
from .trust import SealedRef

# Keeper-mode records are `schema_version` KEEPER_SCHEMA_VERSION; the keeper's report is REPORT_SCHEMA_VERSION since AN-27.
KEEPER_RECORD_VERSIONS = (sealed_eval.KEEPER_SCHEMA_VERSION, *sealed_eval.MODE_REPORT_VERSIONS)
KEEPER_BINDING = "trust/keeper.json"
KEEPER_PUB = "trust/keeper.pub"
RECEIPTS = "trust/keeper/records.jsonl"
BINDING_SCHEMA = "gatedtrain.ainative.keeper_binding"
BINDING_SCHEMA_VERSION = 1
_BINDING_KEYS = frozenset({"schema", "schema_version", "socket", "fingerprint", "project_id"})

DRIVER_NEVER_HOLDS = "the keeper splits and scores; the driver never holds sealed items"
KEEPER_SPENDS = "the keeper spends alpha when it grants a sealed evaluation"


def _refuse(rule: str, field: str, message: str, fix: str) -> Refused:
    return Refused([Problem(rule, field, message, fix)])


def _anchor(field: str, message: str, fix: str = "check the keeper; a project stays bound to the key it was "
            "bound to (`gatedtrain verify` checks the records)") -> Refused:
    return _refuse("AN-14", field, message, fix)


# The message of a keeper that predates `images`: its exact-key check of `compute` (state._backend_compute).
OLD_KEEPER_COMPUTE_MESSAGE = "compute is not {jobs, seconds, gpu_seconds}, each a whole number >= 0"


def _older_keeper_refusal(exc: Refused, compute: dict) -> bool:
    """True only for the refusal a keeper without `images` gives a `compute` that carries it: AN-10 on the field
    `compute` with that keeper's exact-key message, while the totals sent are themselves whole numbers >= 0 (so the
    extra key is the only possible cause). Any other refusal is the keeper's real answer."""
    totals = [v for k, v in compute.items() if k != "images"]
    ok_totals = all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in totals)
    return ok_totals and any(p.rule == "AN-10" and p.field == "compute" and p.message == OLD_KEEPER_COMPUTE_MESSAGE
                             for p in exc.problems)


def project_id(project: Project) -> str:
    """The id the keeper knows the project by: the sha256 of the canonical JSON of the project document (goal, data,
    pipeline, budget, creation time), so a copy of the binding in another project does not match."""
    return sha256_bytes(canonical_json(project._doc()))


def backend_compute(project: Project) -> dict:
    """AN-10, AN-22: the project's job totals `{jobs, seconds, gpu_seconds}` from its local backend's records
    (`LocalBackend.jobs`, which reads records only: no runtime, no host file); zeros for a project without jobs, plus
    `images`, the driver's declaration of the trainer images. The keeper states them in the report as the driver's
    (cooperative, not checked by the keeper). A keeper that predates `images` refuses the extra key (AN-10): `report`
    then sends the totals alone and warns."""
    from . import image_provenance
    from .backend import LocalBackend          # backend imports this module (project_id)

    jobs = LocalBackend(project).jobs()
    out = {"jobs": len(jobs), "seconds": sum(j.seconds for j in jobs), "gpu_seconds": sum(j.gpu_seconds for j in jobs)}
    # `images` (IMG-7, IMG-8): the trainer images of the job records with what the lock files say about each; the
    # keeper re-derives `in_maintainer_lock` itself. They never cost the job totals: when only they fail, the report
    # carries the totals without images (and `verify` then says the images are not declared).
    try:
        out["images"] = image_provenance.driver_images(project)
    except Exception as exc:                     # the class only; the totals above stand
        notice(f"warning: the project's trainer images cannot be read ({type(exc).__name__}); the report states the "
               "job totals without trainer images")
    return out


@dataclass(frozen=True)
class KeeperBinding:
    socket: str
    fingerprint: str
    project_id: str


def _read(project: Project, rel: str) -> bytes | None:
    _refuse_links(project.root, rel)
    try:
        return (project.root / rel).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _anchor(rel, f"cannot read the keeper record ({type(exc).__name__})",
                      "check the file permissions") from None


def project_account_uids(root: Path, binding: str = KEEPER_BINDING) -> frozenset[int]:
    """AN-29: the uids of the accounts that wrote the project: the owner of its root directory and of the keeper binding
    (`binding`: `trust/keeper.json`, or a campaign directory's `campaign.json`), each read with `lstat` (a link is the
    link's own owner, never its target's). A listener of one of these uids that claims separate-user mode is not
    separate from whoever wrote the records, so a reader under a third account must not take the kernel's "another
    uid than mine" for a separate user. A path that cannot be read adds no uid."""
    uids = set()
    for path in (Path(root), Path(root) / binding):
        try:
            uids.add(os.lstat(path).st_uid)
        except OSError:
            continue
    return frozenset(uids)


def client_mode(hello: Any, attested_uid: int | None, root: Path, binding: str = KEEPER_BINDING) -> tuple[str, str]:
    """AN-29: `(mode, note)` a driver may state for the keeper that answered `hello`: its claim weakened by the
    kernel's answer about the listener (`attested_uid`), where the accounts that wrote `root` (and its `binding`,
    `project_account_uids`) count as the reader's own; a claim of separate-user mode from such a listener is refused.
    `KeeperTrust` (a project) and `CampaignTrust` (a campaign directory) both state their mode with it."""
    return modes.effective_client_mode(modes.claimed_mode(hello), attested_uid, os.geteuid(),
                                       project_account_uids(root, binding))


def load_binding(project: Project) -> KeeperBinding | None:
    """The project's keeper binding, None when the project has none; refused (AN-14) when it is malformed."""
    data = _read(project, KEEPER_BINDING)
    if data is None:
        return None
    try:
        doc = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        doc = None
    if not (isinstance(doc, dict) and set(doc) == _BINDING_KEYS and doc["schema"] == BINDING_SCHEMA
            and doc["schema_version"] == BINDING_SCHEMA_VERSION
            and all(isinstance(doc[k], str) for k in ("socket", "fingerprint", "project_id"))):
        raise _anchor(KEEPER_BINDING, "the keeper binding is malformed",
                      "restore it; a project cannot be rebound to another keeper")
    return KeeperBinding(doc["socket"], doc["fingerprint"], doc["project_id"])


def _hello_key(hello: Any) -> tuple[str, bytes]:
    """(fingerprint, public PEM) of a `hello` result, checked against each other (AN-14)."""
    fp = hello.get("fingerprint") if isinstance(hello, dict) else None
    pem = hello.get("public_pem") if isinstance(hello, dict) else None
    if not (isinstance(fp, str) and isinstance(pem, str)):
        raise _anchor("hello", "the keeper serves no signing key", "start the keeper with `keeper serve`")
    if signing.fingerprint(signing.load_public_pem(pem.encode("ascii"))) != fp:
        raise _anchor("hello", "the keeper's public key does not have the fingerprint it states",
                      "check that the socket is a gatedtrain keeper's")
    return fp, pem.encode("ascii")


def bind_project(project: Project, socket: Path, require_keeper_mode: str | None = None) -> KeeperBinding:
    """Bind the project to the keeper at `socket`: ask its key (`hello`), open the project in the keeper, then write
    `trust/keeper.pub` and `trust/keeper.json`. Binding again to the same key is a no-op; a binding to another key is
    refused (AN-14), since the project's signed records name the first one.

    Both calls wait with the long-op deadline (`protocol.LONG_OP_TIMEOUT_S`, read at call time), as `KeeperTrust.check`
    does: on a keeper busy with another client's evaluation the wait is queueing, not work; a keeper that is not
    running still fails at the connect (AN-12)."""
    socket = Path(socket).absolute()
    client = KeeperClient(socket, timeout=protocol.LONG_OP_TIMEOUT_S)
    fp, pem = _hello_key(client.call("hello", None, {}))
    pid = project_id(project)
    existing = load_binding(project)
    if existing is not None and (existing.fingerprint != fp or existing.project_id != pid):
        raise _anchor(KEEPER_BINDING, "the project is already bound to a keeper with another key",
                      "a project stays with the keeper it was bound to; create a new project for another keeper")
    # AN-28: the project's policy is fixed by this first open, in the keeper. The default (`any`, or None) sends nothing:
    # it is the keeper's own default, and a keeper that predates AN-28 refuses the argument (AN-12).
    args = {} if require_keeper_mode in (None, modes.REQUIRE_ANY) else {"require_keeper_mode": require_keeper_mode}
    client.call("open_project", pid, args)
    for rel, data in ((KEEPER_PUB, pem), (KEEPER_BINDING, canonical_json({
            "schema": BINDING_SCHEMA, "schema_version": BINDING_SCHEMA_VERSION, "socket": str(socket),
            "fingerprint": fp, "project_id": pid}))):
        _refuse_links(project.root, rel)
        _write_atomic(project.root / rel, data)
    return KeeperBinding(str(socket), fp, pid)


# The small records every keeper-mode run writes (the training part and the arm records are left out: the step 1
# ones can be large, and a keeper intake always writes a `sealed_summary` too).
_MARKED_RECORDS = ("sealed_summary", "power", "registration", "gate_result", "report")


def keeper_records(project: Project) -> bool:
    """True when the project holds keeper-mode records: receipts, the keeper's public key, or a trust stage record
    (`_MARKED_RECORDS`) of `schema_version` 2 with a `gatedtrain.ainative.` schema."""
    if any(os.path.lexists(project.root / rel) for rel in (RECEIPTS, KEEPER_PUB)):
        return True
    stages = project.root / "stages"
    paths = [p for name in _MARKED_RECORDS for p in stages.glob(f"*/{name}.json")] if stages.is_dir() else []
    for path in sorted(paths):
        try:
            doc = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get("schema_version") in KEEPER_RECORD_VERSIONS and \
                str(doc.get("schema", "")).startswith("gatedtrain.ainative."):
            return True
    return False


class KeeperTrust:
    """`TrustBackend` as keeper requests (mode `keeper`). Construction reads the binding and the key copy and refuses
    (AN-14) when either is missing or they disagree; it does not connect. `check()` asks the keeper's key (an
    unreachable keeper refuses, AN-12)."""

    mode = "keeper"

    def __init__(self, project: Project, client: KeeperClient | None = None) -> None:
        self.project = project
        binding = load_binding(project)
        if binding is None:
            raise _anchor(KEEPER_BINDING, "the project has no keeper binding",
                          "bind the project to its keeper (`gatedtrain project create ... --keeper SOCKET`)")
        if binding.project_id != project_id(project):
            raise _anchor(f"{KEEPER_BINDING}.project_id", "the keeper binding was made for another project",
                          "a binding cannot be copied between projects; bind this project to the keeper")
        pem = _read(project, KEEPER_PUB)
        if pem is None:
            raise _anchor(KEEPER_PUB, "the project's copy of the keeper key is missing",
                          "restore trust/keeper.pub from the keeper (`hello`)")
        self.public = signing.load_public_pem(pem)
        if signing.fingerprint(self.public) != binding.fingerprint:
            raise _anchor(KEEPER_PUB, "the project's copy of the keeper key is not the key the project was bound to",
                          "restore trust/keeper.pub from the keeper the project was bound to")
        self.binding = binding
        self.client = client if client is not None else KeeperClient(Path(binding.socket))
        self._guarantee: str | None = None
        self._keeper_mode: str | None = None

    # ---- transport ------------------------------------------------------------------------------------------------

    def check(self) -> dict:
        """Ask the keeper's key (`hello`) and refuse (AN-14) another key than the binding's; returns the hello.

        The `hello` names the project, so its guarantee is the one for the project's sealed set (AN-21: downgraded
        for good once rootful access was seen on the set), the text its intake summary and report state.

        The keeper serves one connection at a time, so this `hello` may queue behind another client's evaluation: it
        waits with the long-op deadline (`protocol.LONG_OP_TIMEOUT_S`, read at call time) unless the client has an
        explicit timeout. A keeper that is not running still fails at once (the connect is refused, AN-12)."""
        timeout = self.client.timeout if self.client.timeout is not None else protocol.LONG_OP_TIMEOUT_S
        asking = KeeperClient(self.client.socket_path, timeout=timeout)
        hello = asking.call("hello", self.binding.project_id, {})
        fp, _ = _hello_key(hello)
        if fp != self.binding.fingerprint:
            raise _anchor("keeper", "the keeper at the socket serves another key than the one this project was bound "
                          "to (a keeper with another state, or another keeper)",
                          "start the keeper the project was bound to; its signed records name that key")
        if not isinstance(hello.get("sealed_guarantee"), str):
            raise _anchor("hello", "the keeper states no guarantee", "check that the socket is a gatedtrain keeper's")
        self._guarantee = hello["sealed_guarantee"]
        # AN-29: the keeper's claim is weakened by what the kernel says about the process that listens; a claim of
        # separate-user mode from a listener with this process's own uid is refused
        mode, note = client_mode(hello, asking.last_attested_uid, self.project.root)
        self._keeper_mode = mode
        return {**hello, "effective_mode": mode, "mode_note": note}

    def _call(self, op: str, args: dict | None = None) -> Any:
        self.check()
        return self.client.call(op, self.binding.project_id, args or {})

    @property
    def keeper_mode(self) -> str:
        """The effective mode (AN-29) at the last `check`: the keeper's claim weakened by the kernel's answer."""
        if self._keeper_mode is None:
            self.check()
        return self._keeper_mode

    @property
    def sealed_guarantee(self) -> str:
        if self._guarantee is None:
            self.check()
        return self._guarantee

    # ---- envelopes and receipts -----------------------------------------------------------------------------------

    def verified(self, envelope: Any, kind: str) -> dict:
        """The record of an envelope signed by the bound key (AN-14), for this project when it names one."""
        record = signing.verify(envelope, self.public, kind=kind)
        if "project_id" in record and record["project_id"] != self.binding.project_id:
            raise _anchor(kind, "the keeper signed this record for another project", "check the keeper")
        return record

    def _receipt_lines(self) -> list[bytes]:
        data = _read(self.project, RECEIPTS)
        return [line for line in (data or b"").split(b"\n") if line]

    def receipts(self) -> list[dict]:
        """Every envelope in `RECEIPTS`, each verified against the bound key; refused (AN-14) on a bad line."""
        out = []
        for n, line in enumerate(self._receipt_lines(), 1):
            try:
                env = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                env = None
            if not isinstance(env, dict):
                raise _anchor(f"{RECEIPTS} line {n}", "the receipt is not a JSON object",
                              "the receipts were altered; restore them (`gatedtrain verify` checks them)")
            self.verified(env, env.get("kind") if isinstance(env.get("kind"), str) else "")
            out.append(env)
        return out

    def _append(self, envelope: dict) -> None:
        """Append a verified envelope to the receipts unless it is already there (one `O_APPEND` write per line)."""
        line = canonical_json(envelope)
        if line in self._receipt_lines():
            return
        _refuse_links(self.project.root, RECEIPTS)
        path = self.project.root / RECEIPTS
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
        try:
            os.write(fd, line + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)

    def _keep(self, envelope: Any, kind: str) -> dict:
        record = self.verified(envelope, kind)
        self._append(envelope)
        return record

    def sync(self) -> int:
        """Append to the receipts every envelope the keeper signed for this project that they lack, each verified
        against the bound key for this project first (AN-14); returns how many were appended (for example a claim
        and grant the driver never received)."""
        held = self._call("records")
        if not isinstance(held, list):
            raise _anchor("records", "the keeper's record list is malformed", "check the keeper")
        have = set(self._receipt_lines())
        added = 0
        for env in held:
            kind = env.get("kind") if isinstance(env, dict) else None
            self.verified(env, kind if isinstance(kind, str) else "")
            if canonical_json(env) not in have:
                self._append(env)
                have.add(canonical_json(env))
                added += 1
        return added

    def receipt(self, kind: str, **match: Any) -> dict | None:
        """The last receipt of `kind` whose record has the given values, or None."""
        found = None
        for env in self.receipts():
            if env["kind"] == kind and all(env["record"].get(k) == v for k, v in match.items()):
                found = env
        return found

    # ---- intake ---------------------------------------------------------------------------------------------------

    def seal(self, items: list[dict]) -> SealedRef:
        raise _refuse("AN-8", "seal", "the driver cannot seal items under the keeper", DRIVER_NEVER_HOLDS)

    def run_sealed(self, ref: SealedRef, generate: Any) -> list[dict]:
        raise _refuse("AN-8", "run_sealed", "the driver cannot run the sealed items under the keeper",
                      DRIVER_NEVER_HOLDS)

    def claim_sealed_evaluation(self, candidate_sha256: str, registration_hash: str) -> dict:
        raise _refuse("AN-8", "claim_sealed_evaluation", "the driver cannot claim a sealed evaluation by itself under "
                      "the keeper; `evaluate` asks the keeper, which spends alpha first", DRIVER_NEVER_HOLDS)

    def intake(self, raw: bytes, data_sha256: str, *, accept_inconclusive: bool = False,
               training: dict | None = None, label_policy: str | None = None) -> dict:
        """The keeper's split of the data file: `{sealed_id, train_rows, sealed_summary, power, reused}`. Data whose
        split would most likely be INCONCLUSIVE are refused (AN-6) unless `accept_inconclusive`."""
        args = {"data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": data_sha256,
                "accept_inconclusive": bool(accept_inconclusive)}
        if training is not None:         # AN-42: the training data are by reference; the op carries the hashed key list
            args["training"] = training
        if label_policy is not None:     # AN-40: the stage states the policy; the keeper records it
            args["label_policy"] = label_policy
        return self._call("intake", args)

    def sealed_summary(self, ref: SealedRef | None = None) -> dict:
        """The keeper's summary of the project's sealed set; with `ref`, refused unless it is that set."""
        summary = self._call("sealed_summary")
        if not isinstance(summary, dict) or (ref is not None and summary.get("manifest_sha256") != ref.sealed_id):
            raise _refuse("AN-8", "sealed_summary", "the keeper's sealed set of this project is not the one named",
                          "pass the sealed set id the keeper returned at intake")
        return summary

    # ---- metric confirmation and registrations --------------------------------------------------------------------

    def confirm_metric(self, values: dict, sentence: str) -> dict:
        """Record the owner's confirmation of the deciding metric in the keeper (AN-18); returns the envelope."""
        env = self._call("confirm_metric", {**values, "sentence": sentence})
        self._keep(env, "metric_confirmation")
        return env

    def register(self, registration: dict, *, accept_inconclusive: bool = False) -> str:
        # AN-41: sent only when the person accepts an inconclusive test, so every other request is unchanged
        out = self._call("register", {"registration": registration,
                                      **({"accept_inconclusive": True} if accept_inconclusive else {})})
        env = out.get("envelope") if isinstance(out, dict) else None
        record = self._keep(env, "registration")
        digest = out.get("hash")
        if record.get("hash") != digest or record.get("registration") != registration or \
                sha256_bytes(canonical_json(registration)) != digest:
            raise _anchor("register", "the keeper's signed registration is not the registration sent",
                          "check the keeper")
        return digest

    def generator_assets(self, names: list[str]) -> dict:
        """AN-38: the manifest hash the keeper holds for each asset name and the keeper's environment hash, to build
        a registration. Read only; `register` checks the registered values against the keeper's own again."""
        out = self._call("generator_assets", {"names": list(names)})
        if not (isinstance(out, dict) and isinstance(out.get("generator_assets"), dict)
                and isinstance(out.get("environment_sha256"), str)):
            raise _anchor("generator_assets", "the keeper's answer is not {generator_assets, environment_sha256}",
                          "check the keeper")
        return out

    def registration_envelope(self, hash: str) -> dict:
        """The keeper's signed envelope of the registration `hash` (verified, appended to the receipts)."""
        out = self._call("registration", {"hash": hash})
        env = out.get("envelope") if isinstance(out, dict) else None
        record = self._keep(env, "registration")
        if record.get("hash") != hash or record.get("registration") != out.get("registration") or \
                sha256_bytes(canonical_json(record.get("registration"))) != hash:
            raise _anchor("registration", "the keeper's signed registration does not have the hash asked for",
                          "check the keeper")
        return env

    def registration(self, hash: str) -> dict:
        return self.registration_envelope(hash)["record"]["registration"]

    def latest_registration(self) -> str | None:
        return self._call("latest_registration")

    # ---- attempts -------------------------------------------------------------------------------------------------

    def evaluate(self, registration_hash: str, baseline: tuple[dict, str], candidate: tuple[dict, str], *,
                 baseline_identity: str | None = None) -> dict:
        """Ask the keeper for a sealed attempt: it grants alpha, signs the claim and scores both arms. Returns the
        claim record. `baseline_identity` (AN-38) is the baseline's identity in the keeper's claim when it is not the
        reference's own hash: a `baseline_asset` registration signs the asset's manifest hash. A refusal after the grant
        (the scoring failed) appends the spend's envelopes before it is raised, so the machine logs the attempt
        `failed`. Either way the receipts are then synced with the keeper (`sync`), which also brings in an earlier
        attempt this driver gave up on."""
        args = {"registration_hash": registration_hash,
                "baseline": {"record": baseline[0], "sha256": baseline[1]},
                "candidate": {"record": candidate[0], "sha256": candidate[1]}}
        try:
            out = self._call("evaluate", args)
        except RefusedAfterSpend as exc:
            res = exc.result
            for key, kind in (("claim", "claim"), ("ledger", "ledger_entry"), ("summary", "gate_summary"),
                              ("settle", "ledger_entry")):
                if res.get(key) is not None:
                    self._keep(res[key], kind)
            try:
                self.sync()
            except Refused:                          # the refusal below is the one to report; a later op syncs
                pass
            raise Refused(exc.problems) from None
        claim = self._keep(out.get("claim") if isinstance(out, dict) else None, "claim")
        grant = self._keep(out.get("ledger"), "ledger_entry")
        want = {"registration_hash": registration_hash,
                "baseline_model_sha256": baseline_identity if baseline_identity is not None else baseline[1],
                "candidate_model_sha256": candidate[1], "attempt_id": out.get("attempt_id"), "alpha": out.get("alpha")}
        if any(claim.get(k) != v for k, v in want.items()) or grant.get("attempt_id") != claim.get("attempt_id") or \
                grant.get("alpha") != claim.get("alpha") or grant.get("entry") != "grant":
            raise _anchor("evaluate", "the keeper's signed claim is not for the attempt requested", "check the keeper")
        self.sync()
        return claim

    def sealed_evaluation(self) -> dict | None:
        """The project's latest claim record in the keeper, or None."""
        latest = None
        for env in self._call("records"):
            if isinstance(env, dict) and env.get("kind") == "claim":
                latest = self.verified(env, "claim")
        return latest

    def gate(self, attempt_id: str) -> dict:
        """The attempt's gate summary record (status and alpha only; the keeper keeps the effect and the records).
        For a project enrolled in a campaign round the keeper sends no summary (design section 5.5: no status): the
        result is then `{round, ledger}`, the round number and the verified ledger settle record."""
        out = self._call("gate", {"attempt_id": attempt_id})
        if isinstance(out, dict) and "summary" not in out and "round" in out:
            settle = self._keep(out.get("ledger"), "ledger_entry")
            n = out["round"]
            if settle.get("attempt_id") != attempt_id or settle.get("entry") != "settle" or \
                    not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
                raise _anchor("gate", "the keeper's signed settle is not for the attempt requested",
                              "check the keeper")
            self.sync()
            return {"round": n, "ledger": settle}
        summary = self._keep(out.get("summary") if isinstance(out, dict) else None, "gate_summary")
        settle = self._keep(out.get("ledger"), "ledger_entry")
        if summary.get("attempt_id") != attempt_id or settle.get("attempt_id") != attempt_id or \
                settle.get("entry") != "settle":
            raise _anchor("gate", "the keeper's signed gate summary is not for the attempt requested",
                          "check the keeper")
        self.sync()
        return summary

    def report(self) -> dict:
        """The keeper's signed report record (`schema_version` 2); the receipts are synced before it is returned, so
        the project holds every envelope the report rests on. For a project enrolled in a campaign round the keeper
        signs a `round_result` instead (design section 5.2 change 2), whose record is returned the same way. When
        the project's backend recorded at least one job,
        the request carries its job totals (`backend_compute`), which the report states as the driver's (AN-10); a
        project without jobs sends none, so a keeper that does not know `compute` still reports it. Job records that
        cannot be read never block the report: no totals are sent and a notice goes out. Notices are `output.notice`
        calls: inside `output.notice_scope()` (which `cli.main` enters) they are queued for the command's `emit`, so
        `--json` carries them in its warnings; a library caller can read them with `output.drain_notices()` inside its
        own `output.notice_scope()`, and outside any scope they are printed to stderr at once."""
        try:
            compute = backend_compute(self.project)
        except Exception as exc:                 # the class only: the report does not rest on the driver's totals
            compute = None
            notice(f"warning: the project's job records cannot be read ({type(exc).__name__}); the keeper's report "
                   "states no job totals of the driver")
        send = {"compute": compute} if compute and compute["jobs"] > 0 else None
        try:
            out = self._call("report", send)
        except Refused as exc:
            if not (send and "images" in compute and _older_keeper_refusal(exc, compute)):
                raise
            # A keeper that predates `images` refuses the unknown key before it changes any state: retry once with
            # the totals alone, and say that the report will carry no trainer image provenance once that worked.
            out = self._call("report", {"compute": {k: v for k, v in compute.items() if k != "images"}})
            notice("warning: the keeper does not know trainer image provenance; the report states no trainer images")
        env = out.get("report") if isinstance(out, dict) else None
        kind = "round_result" if isinstance(env, dict) and env.get("kind") == "round_result" else "report"
        record = self._keep(env, kind)
        self.sync()
        return record

    def account_round_gpu(self) -> dict | None:
        """For a project enrolled in a campaign round: send the driver's GPU seconds of this round project so far to
        the keeper as the round's running total (`campaign_account_gpu`; AN-10: driver-reported, cooperative, not
        checked by the keeper). The seconds are the sum the project's backend recorded for its jobs
        (`backend_compute`), never the driver's wall clock. The round and the campaign come from the project's signed
        `round_open` receipt (brought in by `sync`). Returns the keeper's answer, None for a project that is not
        enrolled. The same total again changes nothing; the keeper refuses a total below the one it holds."""
        self.sync()
        opened = self.receipt("round_open", step="open", project_id=self.binding.project_id)
        if opened is None:
            return None
        rec = opened["record"]
        gpu_seconds = backend_compute(self.project)["gpu_seconds"]
        self.check()
        return self.client.call("campaign_account_gpu", rec["campaign_id"],
                                {"round": rec["round"], "gpu_seconds": gpu_seconds})

    def _holds_round_open(self) -> bool:
        """Whether the project's receipts hold a `round_open` (step `open`) for this project signed by the bound key,
        read locally without asking the keeper. A line that does not parse or verify counts as absent here (the
        stages that use the receipts verify every line and refuse a bad one)."""
        for line in self._receipt_lines():
            try:
                env = json.loads(line.decode("utf-8"))
                if not (isinstance(env, dict) and env.get("kind") == "round_open"):
                    continue
                rec = self.verified(env, "round_open")
            except (UnicodeDecodeError, ValueError, Refused):
                continue
            if rec.get("step") == "open" and rec.get("project_id") == self.binding.project_id:
                return True
        return False

    def round_sizes(self) -> dict | None:
        """The campaign's set sizes for this project when it is enrolled in a round (`campaign_round_sizes`): `{round,
        n_unique, n_sealed_each, train_rows, regression: [{name, n_sealed}]}`, counts only, as the person confirmed
        them; None for a project that is not enrolled, or a keeper without the op. Only a project whose receipts hold
        its signed `round_open` asks the keeper (`campaign round-open --project` syncs it there); any other project
        gets None without a keeper call, so an ordinary project's plan stays local. A malformed answer is refused
        (AN-14)."""
        if not self._holds_round_open():
            return None
        try:
            out = self._call("campaign_round_sizes")
        except Refused as exc:
            if any((p.rule == CAMPAIGN_RULE and p.field == "project") or (p.rule == protocol.RULE and p.field == "op")
                   for p in exc.problems):
                return None
            raise

        def count(x: Any) -> bool:
            return isinstance(x, int) and not isinstance(x, bool) and x >= 0
        regs = out.get("regression") if isinstance(out, dict) else None
        if not (isinstance(out, dict) and all(count(out.get(k)) for k in ("round", "n_unique", "n_sealed_each",
                                                                          "train_rows"))
                and isinstance(regs, list) and all(isinstance(r, dict) and set(r) == {"name", "n_sealed"} and
                                                   plain_file_name(r["name"]) and count(r["n_sealed"]) for r in regs)):
            raise _anchor("campaign_round_sizes", "the keeper's campaign sizes are malformed", "check the keeper")
        return out

    def chain_head(self) -> list[dict]:
        """The files `[{name, sha256}]` this round project's baseline must list (`campaign_round_base`): the
        campaign's chain head when the round was opened (round 1: the start files). Refused (AN-37) by the keeper when
        the project is not enrolled or its round is no longer planned; a malformed answer (a name with a path, a
        control character or twice) is refused (AN-14), and so is one that is not the round and the start files of the
        project's own signed `round_open` receipt (brought in by `sync`). The hashes are what the pipeline checks its
        baseline bytes against; a path never comes from the keeper."""
        out = self._call("campaign_round_base")
        files = out.get("files") if isinstance(out, dict) else None
        n = out.get("round") if isinstance(out, dict) else None
        if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1 and isinstance(files, list) and files and
                all(isinstance(f, dict) and set(f) == {"name", "sha256"} and plain_file_name(f["name"]) and
                    isinstance(f["sha256"], str) and protocol.SHA256_ID.fullmatch(f["sha256"]) for f in files) and
                len({f["name"] for f in files}) == len(files)):
            raise _anchor("campaign_round_base", "the keeper's chain head is malformed", "check the keeper")
        self.sync()
        opened = self.receipt("round_open", step="open", project_id=self.binding.project_id)
        if opened is None or opened["record"].get("round") != n or \
                opened["record"].get("start_files") != [[f["name"], f["sha256"]] for f in files]:
            raise _anchor("campaign_round_base", "the keeper's chain head is not the round and start files of the "
                          "project's signed round_open record", "check the keeper (`gatedtrain verify`)")
        return [{"name": f["name"], "sha256": f["sha256"]} for f in files]

    def alpha(self) -> dict:
        """The alpha-investing state of the project's sealed set, its ledger envelopes verified."""
        out = self._call("alpha")
        if not isinstance(out, dict) or not isinstance(out.get("entries"), list):
            raise _refuse("AN-15", "alpha", "the keeper's alpha state is malformed", "check the keeper")
        out["records"] = [signing.verify(e, self.public, kind="ledger_entry") for e in out["entries"]]
        return out


class KeeperAlphaLedger:
    """`AlphaLedger` read from the keeper. The keeper spends: `spend` and `record` refuse (AN-15)."""

    planning_alpha = PLANNING_ALPHA

    def __init__(self, trust: KeeperTrust) -> None:
        self.trust = trust

    def available(self) -> float:
        return self.trust.alpha()["available"]

    def spend(self, attempt_id: str) -> float:
        raise _refuse("AN-15", "spend", "the driver cannot spend alpha under the keeper", KEEPER_SPENDS)

    def record(self, attempt_id: str, passed: bool) -> None:
        raise _refuse("AN-15", "record", "the driver cannot record an outcome under the keeper; the keeper gates",
                      KEEPER_SPENDS)

    def entries(self) -> list[dict]:
        """One entry per attempt on the sealed set (every project that uses it, named by `project_id`; `j` is the
        attempt's place in the set's ledger), in grant order; an open attempt has `passed` and the settled amounts
        None. `project_entries` keeps this project's."""
        out: dict[str, dict] = {}
        for row in self.trust.alpha()["records"]:
            aid = row.get("attempt_id")
            if row.get("entry") == "grant":
                out[aid] = {"attempt_id": aid, "project_id": row.get("project_id"), "j": row.get("j"),
                            "alpha": row.get("alpha"), "passed": None, "alpha_spent": None, "alpha_earned": None,
                            "wealth_after": None}
            elif row.get("entry") == "settle" and aid in out:
                out[aid].update(passed=row.get("passed"), alpha_spent=row.get("cost"), alpha_earned=row.get("earned"),
                                wealth_after=row.get("wealth_after"))
        return list(out.values())

    def project_entries(self) -> list[dict]:
        """The entries of this project's own attempts (`entries` lists the whole sealed set's)."""
        return [e for e in self.entries() if e["project_id"] == self.trust.binding.project_id]
