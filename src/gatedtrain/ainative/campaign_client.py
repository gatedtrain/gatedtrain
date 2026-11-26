"""The driver side of a campaign (design sections 5.5, 5.10, 5.11): `CampaignTrust` asks the keeper's campaign ops
through the keeper client and keeps the small driver-side record of the campaign in its root directory.

Root layout (written by the driver; the keeper's records stay the authority):
- `campaign.json`: the binding (`BINDING_SCHEMA`): the keeper's socket, the key fingerprint it served and the campaign id.
- `keeper.pub`: the public key the keeper served when the campaign was bound.
- `setup.json`: the driver's own note of what it sent at create and add-regression (data hash, claim, caps, budget,
  the sealed size, the regression sets) and `start_model_dir`, the absolute path of `--start-model DIR` (a hint for
  the pack's `use_chain_head` stage, which checks every byte by sha256 against the keeper's chain head). Nothing here
  is sealed-derived, and nothing the person confirms is read from it: the confirmation sentence is built from the
  keeper's `campaign_confirmation_plan`, the values the keeper signs.
- `records.jsonl`: every signed envelope the keeper returned (confirmation, approvals, round opens, the report),
  verified against `keeper.pub` first, one canonical JSON object per line.
- `report.json`: the signed campaign report envelope, once the campaign is closed. The close also fetches every
  envelope the keeper signed for the campaign (`campaign_records`: the campaign open and the round results too) into
  `records.jsonl`, so `campaign verify --keeper` finds exactly the keeper's list.
- `projects.json`: where each round project's directory is (`round_open` with `project`), a hint for `campaign
  verify`, which takes only directories inside the campaign root and checks each project's own binding; nothing in
  it is trusted.

The directory is made mode 0700 (an existing directory that other users can reach is refused) and `records.jsonl`
0600 (the other files are written through temp files, 0600).

Every call first asks the keeper's key (`hello`) and refuses (AN-14) another key than the binding's. Failures are
`Refused`; the CLI shows them as exit 3.

The person-only steps (create, confirm, approve, add-regression) are in this class for the CLI. No MCP tool wraps
them; the keeper also checks the caller's uid.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..canonical import canonical_json, sha256_bytes
from ..errors import Problem, Refused
from . import signing
from .keeper import modes, protocol, texts
from .keeper.protocol import KeeperClient
from .keeper.state import DEFAULT_REGRESSION_MARGIN
from .keeper_trust import _hello_key, client_mode
from .project import _refuse_links, _write_atomic

BINDING = "campaign.json"
PUBLIC_KEY = "keeper.pub"
SETUP = "setup.json"
RECORDS = "records.jsonl"
REPORT = "report.json"
PROJECTS = "projects.json"
PROJECTS_SCHEMA = "gatedtrain.ainative.campaign_projects"
BINDING_SCHEMA = "gatedtrain.ainative.campaign_binding"
SETUP_SCHEMA = "gatedtrain.ainative.campaign_setup"
SCHEMA_VERSION = 1
_BINDING_KEYS = frozenset({"schema", "schema_version", "socket", "fingerprint", "campaign_id"})
CAMPAIGN_KEEPER_VERSION = "0.8.0"          # the first keeper release that serves campaign ops


def _private_root(root: Path) -> None:
    """Refuse (AN-14) a campaign root that is a link, not a directory, or reachable by other users (group or world
    bits): its records are the person's. A root this user created is made 0700 by `bind`."""
    try:
        st = os.lstat(root)
    except OSError as exc:
        raise _anchor("root", f"the campaign directory cannot be read ({type(exc).__name__})",
                      "pass a directory you own") from None
    if not os.path.isdir(root) or os.path.islink(root):
        raise _anchor("root", "the campaign path is not a plain directory", "pass a directory, not a link or a file")
    if st.st_mode & 0o077:
        raise _anchor("root", "the campaign directory can be read or entered by other users (its mode is not 0700)",
                      "run `chmod 700` on the directory, or pass a new one")


class OpenRefused(Refused):
    """The keeper's own refusal of `campaign_open` (any rule but AN-12, the transport and keeper-state rule): it
    stored no campaign under the id it was sent. `campaign create` undoes the binding it made only on this."""


def _refuse(rule: str, field: str, message: str, fix: str) -> Refused:
    return Refused([Problem(rule, field, message, fix)])


def _anchor(field: str, message: str, fix: str) -> Refused:
    return _refuse("AN-14", field, message, fix)


def new_campaign_id() -> str:
    """A fresh campaign id: `sha256:` and 64 hex digits (the keeper names a campaign by it)."""
    return "sha256:" + hashlib.sha256(os.urandom(32)).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _read(root: Path, rel: str) -> bytes | None:
    _refuse_links(root, rel)
    try:
        return (root / rel).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _anchor(rel, f"cannot read the campaign record ({type(exc).__name__})", "check the file permissions") \
            from None


def _num(x: Any) -> str:
    return f"{x:g}"


# ---- the sentences the person confirms (the keeper checks that they name what it requires) -------------------------

def confirmation_sentence(values: dict) -> str:
    """The plain sentence the person confirms for the campaign, built from the keeper's `campaign_confirmation_plan`
    (`values`: what the keeper will sign, never a driver-side file): every value the keeper requires (the target
    data's sha256, the size of S and C, the claim's scorer and direction, both margins, the caps, the GPU budget, every
    start file's sha256, each regression set's name, sha256, size, scorer and margin, or the waiver,
    `accept_inconclusive`, and the decoding clause of the deployment the campaign was opened with, or that the mode is
    not pinned until round 1: `texts.decoding_confirmation_clause`) and, for the person's own check, the round and
    closing GPU estimates."""
    claim, target = values["claim"], values["target"]
    parts = [f"campaign {values['campaign_id']}",
             f"target data {target['data_sha256']} with S and C of {target['n_sealed_each']:,} items each",
             f"scorer {claim['scorer']} ({claim['direction']}), round margin {_num(claim['round_margin'])} and "
             f"closing margin {_num(claim['closing_margin'])}"]
    if values["accept_inconclusive"]:
        parts.append("the sets are smaller than the plan needs, so the tests will most likely be INCONCLUSIVE "
                     "(accept_inconclusive)")
    if values["no_regression_guard"]:
        parts.append("other abilities are not checked (no-regression-guard)")
    for reg in values["regression"] if isinstance(values["regression"], list) else []:
        parts.append(f"regression set {reg['name']} {reg['data_sha256']} with {reg['n_sealed']:,} items, scorer "
                     f"{reg['scorer']}, margin {_num(reg['margin'])}")
    caps = values["caps"]
    parts.append(f"at most {caps['max_rounds']} rounds and a stop after {caps['max_consecutive_fails']} rounds "
                 "that did not pass in a row")
    parts.append(f"GPU budget {_num(values['gpu_hours'])} hours, about {_num(values['round_gpu_hours'])} hours for "
                 f"a round and {_num(values['closing_gpu_hours'])} hours for the closing test")
    parts.append("start model files " + ", ".join(f"{n} {s}" for n, s in values["start_files"]))
    parts.append(texts.decoding_confirmation_clause(values.get("deployment")))
    return "I confirm " + "; ".join(parts) + "."


def approval_sentence(campaign_id: str, plan: dict) -> str:
    """The plain sentence the person approves a round with: it names the campaign, the round number, the round's GPU
    hours estimate and the GPU hours left (as `campaign_round_plan` shows them), which the keeper requires."""
    return (f"I approve round {plan['round']} of campaign {campaign_id}: it is estimated at "
            f"{_num(plan['round_gpu_hours'])} GPU hours, and {_num(plan['gpu_hours_left'])} GPU hours are left of "
            f"{_num(plan['gpu_hours'])} (the closing test needs {_num(plan['closing_gpu_hours'])}).")


def read_projects(root: Path) -> dict[str, str]:
    """The round projects' directories noted in `projects.json` (a hint, never trusted): `{project_id: path}`."""
    raw = _read(Path(root), PROJECTS)
    try:
        doc = json.loads(raw.decode("utf-8")) if raw is not None else None
    except (UnicodeDecodeError, ValueError):
        doc = None
    if not (isinstance(doc, dict) and doc.get("schema") == PROJECTS_SCHEMA and isinstance(doc.get("projects"), dict)):
        return {}
    return {k: v for k, v in doc["projects"].items() if isinstance(k, str) and isinstance(v, str)}


class CampaignTrust:
    """One campaign's keeper ops. Construction reads the binding and the key copy and refuses (AN-14) when either is
    missing or they disagree; it does not connect."""

    def __init__(self, root: Path, client: KeeperClient | None = None) -> None:
        self.root = Path(root).absolute()
        raw = _read(self.root, BINDING)
        if raw is None:
            raise _anchor(BINDING, "the directory holds no campaign (no campaign.json)",
                          "create it with `gatedtrain campaign create` or pass the campaign's directory")
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            doc = None
        if not (isinstance(doc, dict) and set(doc) == _BINDING_KEYS and doc["schema"] == BINDING_SCHEMA
                and doc["schema_version"] == SCHEMA_VERSION
                and all(isinstance(doc[k], str) for k in ("socket", "fingerprint", "campaign_id"))):
            raise _anchor(BINDING, "the campaign binding is malformed", "restore it; a campaign cannot be rebound")
        pem = _read(self.root, PUBLIC_KEY)
        if pem is None:
            raise _anchor(PUBLIC_KEY, "the campaign's copy of the keeper key is missing",
                          "restore keeper.pub from the keeper the campaign was bound to")
        self.public = signing.load_public_pem(pem)
        if signing.fingerprint(self.public) != doc["fingerprint"]:
            raise _anchor(PUBLIC_KEY, "the campaign's copy of the keeper key is not the key it was bound to",
                          "restore keeper.pub from the keeper the campaign was bound to")
        self.socket = doc["socket"]
        self.fingerprint = doc["fingerprint"]
        self.campaign_id = doc["campaign_id"]
        self.client = client if client is not None else KeeperClient(Path(self.socket))
        self._keeper_mode: str | None = None

    # ---- binding --------------------------------------------------------------------------------------------------

    @classmethod
    def bind(cls, root: Path, socket: Path, campaign_id: str | None = None) -> "CampaignTrust":
        """Bind the directory `root` to the keeper at `socket`: ask its key (`hello`), then write `keeper.pub` and
        `campaign.json` with a fresh campaign id (or `campaign_id`). Binding again to the same key keeps the id (a
        create that stopped half way resumes); another key is refused (AN-14)."""
        root, socket = Path(root).absolute(), Path(socket).absolute()
        fp, pem = _hello_key(KeeperClient(socket, timeout=protocol.LONG_OP_TIMEOUT_S).call("hello", None, {}))
        if root.exists():
            _private_root(root)
        if (root / BINDING).exists():
            existing = cls(root)
            if existing.fingerprint != fp:
                raise _anchor(BINDING, "the campaign is already bound to a keeper with another key",
                              "a campaign stays with the keeper it was bound to; use another directory")
            return existing
        if not root.exists():
            root.mkdir(mode=0o700, parents=True)
            os.chmod(root, 0o700)                # the campaign's records are the person's: no other uid reads them
        for rel in (PUBLIC_KEY, BINDING):
            _refuse_links(root, rel)
        _write_atomic(root / PUBLIC_KEY, pem)
        _write_atomic(root / BINDING, canonical_json({
            "schema": BINDING_SCHEMA, "schema_version": SCHEMA_VERSION, "socket": str(socket), "fingerprint": fp,
            "campaign_id": campaign_id or new_campaign_id()}))
        return cls(root)

    # ---- transport ------------------------------------------------------------------------------------------------

    def check(self) -> dict:
        """Ask the keeper's key (`hello` for this campaign, so it states the campaign's recorded modes) and refuse
        (AN-14) another key than the binding's; returns the hello with `effective_mode` and `mode_note`: the keeper's
        claim weakened by the kernel's answer about its listener (AN-29, `keeper_trust.client_mode`; the accounts that
        wrote this directory count as the reader's own), kept as `keeper_mode` (D4)."""
        timeout = self.client.timeout if self.client.timeout is not None else protocol.LONG_OP_TIMEOUT_S
        asking = KeeperClient(self.client.socket_path, timeout=timeout)
        hello = asking.call("hello", self.campaign_id, {})
        fp, _ = _hello_key(hello)
        if fp != self.fingerprint:
            raise _anchor("keeper", "the keeper at the socket serves another key than the one this campaign was "
                          "bound to", "start the keeper the campaign was bound to")
        mode, note = client_mode(hello, asking.last_attested_uid, self.root, BINDING)
        self._keeper_mode = mode
        return {**hello, "effective_mode": mode, "mode_note": note}

    @property
    def keeper_mode(self) -> str:
        """The effective mode (AN-29) at the last `check` (every op checks first)."""
        if self._keeper_mode is None:
            self.check()
        return self._keeper_mode

    def _call(self, op: str, args: dict | None = None) -> Any:
        self.check()
        return self._request(op, args)

    def _request(self, op: str, args: dict | None = None) -> Any:
        """One op on the keeper (after `check`); a keeper without the op gets a plain hint."""
        try:
            return self.client.call(op, self.campaign_id, args or {})
        except Refused as exc:
            if any(p.rule == protocol.RULE and p.field == "op" for p in exc.problems):    # a keeper before campaigns
                raise _refuse(protocol.RULE, "op", f"the keeper does not know the op {op}",
                              f"campaigns need a gatedtrain {CAMPAIGN_KEEPER_VERSION} keeper or later; update the "
                              "keeper (`gatedtrain setup keeper`) and start it again") from None
            raise

    def _keep(self, envelope: Any, kind: str) -> dict:
        """Verify an envelope against the bound key and append it to the records unless it is there already."""
        record = signing.verify(envelope, self.public, kind=kind)
        if "campaign_id" in record and record["campaign_id"] != self.campaign_id:
            raise _anchor(kind, "the keeper signed this record for another campaign", "check the keeper")
        line = canonical_json(envelope)
        held = (_read(self.root, RECORDS) or b"").split(b"\n")
        if line not in held:
            path = self.root / RECORDS
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            try:
                os.write(fd, line + b"\n")
                os.fsync(fd)
            finally:
                os.close(fd)
        return record

    # ---- the driver's own setup record ----------------------------------------------------------------------------

    def setup(self) -> dict | None:
        raw = _read(self.root, SETUP)
        if raw is None:
            return None
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            doc = None
        if not (isinstance(doc, dict) and doc.get("schema") == SETUP_SCHEMA and doc.get("campaign_id") ==
                self.campaign_id):
            raise _anchor(SETUP, "the campaign's setup record is malformed", "restore it or create the campaign again")
        return doc

    def start_model_dir(self) -> Path | None:
        """The start model's directory as `campaign create --start-model` named it (absolute), or None for a root
        made before the hint existed or without a setup record. A hint, never a trust anchor: a stage that reads
        bytes from it checks each file's sha256 against the keeper's chain head (`KeeperTrust.chain_head`) and
        refuses a mismatch. Refused (AN-14) when it is not an absolute path or holds a control character (NUL
        among them)."""
        setup = self.setup()
        if setup is None or "start_model_dir" not in setup:
            return None
        value = setup["start_model_dir"]
        if not (isinstance(value, str) and os.path.isabs(value) and
                not any(ord(c) < 32 or ord(c) == 127 for c in value)):
            raise _anchor(f"{SETUP}.start_model_dir", "the start model directory noted at create is not an absolute "
                          "path", "restore setup.json, or pass the start model's directory yourself")
        return Path(value)

    def _save_setup(self, doc: dict) -> None:
        _refuse_links(self.root, SETUP)
        _write_atomic(self.root / SETUP, canonical_json({"schema": SETUP_SCHEMA, "schema_version": SCHEMA_VERSION,
                                                         "campaign_id": self.campaign_id, **doc}))

    # ---- the person's steps ---------------------------------------------------------------------------------------

    def open(self, raw: bytes, *, claim: dict, caps: dict, gpu_hours: float, start_files: list[dict],
             round_mde: float | None = None, accept_inconclusive: bool = False, no_regression_guard: bool = False,
             round_gpu_hours: float | None = None, closing_gpu_hours: float | None = None,
             start_model_dir: Path | None = None, deployment: dict | None = None,
             require_keeper_mode: str | None = None) -> dict:
        """`campaign_open`: seal S and C from the target file; `deployment` (`{sampler, eval_seeds}`, K-1) pins the
        decoding from the start and the confirmation names it; `require_keeper_mode` (AN-28) is the campaign's policy,
        sent only when it is not `any` (the keeper's default). Keeps the driver's note of what it sent, and
        `start_model_dir` (made absolute), the directory `start_files` were hashed from, as a hint
        (`start_model_dir()`). The keeper's own refusal of the open is `OpenRefused`."""
        args: dict[str, Any] = {"data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": sha256_bytes(raw),
                                "claim": claim, "caps": caps, "gpu_hours": gpu_hours, "start_files": start_files,
                                "accept_inconclusive": accept_inconclusive,
                                "no_regression_guard": no_regression_guard}
        for key, value in (("round_mde", round_mde), ("round_gpu_hours", round_gpu_hours),
                           ("closing_gpu_hours", closing_gpu_hours), ("deployment", deployment),
                           ("require_keeper_mode", None if require_keeper_mode == modes.REQUIRE_ANY
                            else require_keeper_mode)):
            if value is not None:
                args[key] = value
        self.check()
        try:
            result = self._request("campaign_open", args)
        except Refused as exc:
            if any(p.rule == protocol.RULE for p in exc.problems):     # transport or keeper state: it may hold it
                raise
            raise OpenRefused(exc.problems) from None
        previous = self.setup() or {}
        if start_model_dir is not None:
            previous["start_model_dir"] = str(Path(start_model_dir).absolute())
        self._save_setup({**previous, "data_sha256": args["data_sha256"], "claim": claim, "caps": caps,
                          "gpu_hours": gpu_hours,
                          "start_files": sorted([f["name"], f["sha256"]] for f in start_files),
                          "accept_inconclusive": accept_inconclusive, "no_regression_guard": no_regression_guard,
                          "n_sealed_each": result["power"]["n_sealed"], "regression": previous.get("regression", [])})
        return result

    def add_regression(self, raw: bytes, *, name: str, margin: float | None = None, scorer: str | None = None,
                       scorer_params: dict | None = None) -> dict:
        """`campaign_add_regression`; the scorer defaults to the claim's."""
        args: dict[str, Any] = {"name": name, "data_b64": base64.b64encode(raw).decode("ascii"),
                                "data_sha256": sha256_bytes(raw)}
        for key, value in (("margin", margin), ("scorer", scorer), ("scorer_params", scorer_params)):
            if value is not None:
                args[key] = value
        result = self._call("campaign_add_regression", args)
        setup = self.setup()
        if setup is not None:
            claim = setup["claim"]
            reg = {"name": name, "data_sha256": args["data_sha256"], "n_sealed": result["power"]["n_sealed"],
                   "margin": float(DEFAULT_REGRESSION_MARGIN if margin is None else margin),
                   "scorer": claim["scorer"] if scorer is None else scorer}
            setup["regression"] = [r for r in setup["regression"] if r["name"] != name] + [reg]
            self._save_setup({k: v for k, v in setup.items() if k not in ("schema", "schema_version", "campaign_id")})
        return result

    def confirmation_plan(self) -> dict:
        """`campaign_confirmation_plan`: what the confirmation sentence must show, as the keeper will sign it."""
        plan = self._call("campaign_confirmation_plan")
        if not (isinstance(plan, dict) and plan.get("campaign_id") == self.campaign_id):
            raise _anchor("campaign_confirmation_plan", "the keeper's confirmation values are malformed",
                          "check the keeper")
        return plan

    def confirm(self, sentence: str) -> dict:
        """`campaign_confirm` (owner uid only): the signed confirmation envelope."""
        env = self._call("campaign_confirm", {"sentence": sentence})
        self._keep(env, "campaign_confirmation")
        return env

    def approve_round(self, n: int, sentence: str) -> dict:
        """`campaign_approve_round` (owner uid only): the signed approval envelope of round n."""
        env = self._call("campaign_approve_round", {"round": n, "sentence": sentence})
        self._keep(env, "round_open")
        return env

    # ---- the rounds -----------------------------------------------------------------------------------------------

    def round_open(self, project_id: str, project: Path | None = None) -> dict:
        """`campaign_round_open` for the project; `project`, its directory, is noted in `projects.json` for
        `campaign verify`."""
        result = self._call("campaign_round_open", {"project_id": project_id})
        env = result.get("round_open") if isinstance(result, dict) else None
        if env is not None:
            self._keep(env, "round_open")
        if project is not None:
            known = self.projects()
            if known.get(project_id) != str(Path(project).absolute()):
                _refuse_links(self.root, PROJECTS)
                _write_atomic(self.root / PROJECTS, canonical_json({
                    "schema": PROJECTS_SCHEMA, "schema_version": SCHEMA_VERSION,
                    "projects": {**known, project_id: str(Path(project).absolute())}}))
        return result

    def projects(self) -> dict[str, str]:
        """`{project_id: directory}` from `projects.json` (empty when there is none or it is malformed: a hint only)."""
        return read_projects(self.root)

    def round_abandon(self, n: int) -> dict:
        return self._call("campaign_round_abandon", {"round": n})

    def status(self) -> dict:
        return self._call("campaign_status")

    def round_plan(self) -> dict:
        return self._call("campaign_round_plan")

    def account_gpu(self, n: int, gpu_seconds: int) -> dict:
        """The round's running GPU seconds total, as the driver measured it (cooperative, AN-10)."""
        return self._call("campaign_account_gpu", {"round": n, "gpu_seconds": gpu_seconds})

    def check_regression(self, round: int, baseline: dict, candidate: dict) -> dict:
        """The round's regression check: `baseline` and `candidate` are `{record, sha256}`. Returns `{held}`."""
        return self._call("campaign_check_regression", {"round": round, "baseline": baseline,
                                                         "candidate": candidate})

    def close(self, final: dict | None = None, baseline: dict | None = None, *,
              abandon_pending: bool = False, skip_closing_test: bool = False) -> dict:
        """`campaign_close`: the signed report envelope, also stored in `report.json`. `abandon_pending` and
        `skip_closing_test` are the person's (owner uid only)."""
        args: dict[str, Any] = {}
        if final is not None:
            args["final"] = final
        if baseline is not None:
            args["baseline"] = baseline
        if abandon_pending:
            args["abandon_pending"] = True
        if skip_closing_test:
            args["skip_closing_test"] = True
        env = self._call("campaign_close", args)["report"]
        self._keep(env, "campaign_report")
        _refuse_links(self.root, REPORT)
        _write_atomic(self.root / REPORT, canonical_json(env))
        self.fetch_records()
        return env

    def fetch_records(self) -> int:
        """Append every envelope the keeper signed for the campaign (`campaign_records`) that the records lack, each
        verified first; returns how many it added."""
        held = self._call("campaign_records")
        if not isinstance(held, list):
            raise _anchor("campaign_records", "the keeper's record list is malformed", "check the keeper")
        before = len((_read(self.root, RECORDS) or b"").splitlines())
        for env in held:
            kind = env.get("kind") if isinstance(env, dict) else None
            self._keep(env, kind if isinstance(kind, str) else "")
        return len((_read(self.root, RECORDS) or b"").splitlines()) - before

    def stored_report(self) -> dict | None:
        """The report envelope kept at close, verified against the bound key; None before the close."""
        raw = _read(self.root, REPORT)
        if raw is None:
            return None
        try:
            env = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            env = None
        signing.verify(env, self.public, kind="campaign_report")
        return env

    def chain_head(self) -> list[dict]:
        """The keeper's current chain-head files as `[{name, sha256}]`: the model the next round starts from (the
        campaign's view; a round project's pipeline asks its own round's base with `KeeperTrust.chain_head`)."""
        return [{"name": name, "sha256": sha} for name, sha in self.status()["chain_head"]]
