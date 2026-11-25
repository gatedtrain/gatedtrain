"""The driver side of a campaign (design sections 5.5, 5.10, 5.11): `CampaignTrust` asks the keeper's campaign ops
through the keeper client and keeps the small driver-side record of the campaign in its root directory.

Root layout (written by the driver; the keeper's records stay the authority):
- `campaign.json`: the binding (`BINDING_SCHEMA`): the keeper's socket, the key fingerprint it served and the campaign id.
- `keeper.pub`: the public key the keeper served when the campaign was bound.
- `setup.json`: what the person was shown at create and add-regression (data hash, claim, caps, budget, the sealed
  size, the regression sets), from which the confirmation sentence is built. Nothing here is sealed-derived.
- `records.jsonl`: every signed envelope the keeper returned (confirmation, approvals, round opens, the report),
  verified against `keeper.pub` first, one canonical JSON object per line.
- `report.json`: the signed campaign report envelope, once the campaign is closed. The close also fetches every
  envelope the keeper signed for the campaign (`campaign_records`: the campaign open and the round results too) into
  `records.jsonl`, so `campaign verify --keeper` finds exactly the keeper's list.
- `projects.json`: where each round project's directory is (`round_open` with `project`), a hint for `campaign
  verify`, which takes only directories inside the campaign root and checks each project's own binding; nothing in
  it is trusted.

The directory is made mode 0700 and `records.jsonl` 0600 (the other files are written through temp files, 0600).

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
from .keeper import protocol
from .keeper.protocol import KeeperClient
from .keeper_trust import _hello_key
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

def confirmation_sentence(setup: dict, plan: dict) -> str:
    """The plain sentence the person confirms for the campaign: every value the keeper requires (the target data's
    sha256, the size of S and C, both margins, each regression set's name, sha256, size, scorer and margin, or the
    waiver, and `accept_inconclusive`) and, for the person's own check, the caps, the GPU budget with its estimates
    and the start files."""
    claim = setup["claim"]
    parts = [f"campaign {setup['campaign_id']}",
             f"target data {setup['data_sha256']} with S and C of {setup['n_sealed_each']:,} items each",
             f"scorer {claim['scorer']}, round margin {_num(claim['round_margin'])} and closing margin "
             f"{_num(claim['closing_margin'])}"]
    if setup["accept_inconclusive"]:
        parts.append("the sets are smaller than the plan needs, so the tests will most likely be INCONCLUSIVE "
                     "(accept_inconclusive)")
    if setup["no_regression_guard"]:
        parts.append("other abilities are not checked (no-regression-guard)")
    for reg in setup["regression"]:
        parts.append(f"regression set {reg['name']} {reg['data_sha256']} with {reg['n_sealed']:,} items, scorer "
                     f"{reg['scorer']}, margin {_num(reg['margin'])}")
    caps = setup["caps"]
    parts.append(f"at most {caps['max_rounds']} rounds and a stop after {caps['max_consecutive_fails']} rounds "
                 "that did not pass in a row")
    parts.append(f"GPU budget {_num(setup['gpu_hours'])} hours, about {_num(plan['round_gpu_hours'])} hours for "
                 f"a round and {_num(plan['closing_gpu_hours'])} hours for the closing test")
    parts.append("start model files " + ", ".join(f"{n} {s}" for n, s in setup["start_files"]))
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

    # ---- binding --------------------------------------------------------------------------------------------------

    @classmethod
    def bind(cls, root: Path, socket: Path, campaign_id: str | None = None) -> "CampaignTrust":
        """Bind the directory `root` to the keeper at `socket`: ask its key (`hello`), then write `keeper.pub` and
        `campaign.json` with a fresh campaign id (or `campaign_id`). Binding again to the same key keeps the id (a
        create that stopped half way resumes); another key is refused (AN-14)."""
        root, socket = Path(root).absolute(), Path(socket).absolute()
        fp, pem = _hello_key(KeeperClient(socket, timeout=protocol.LONG_OP_TIMEOUT_S).call("hello", None, {}))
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
        """Ask the keeper's key (`hello`) and refuse (AN-14) another key than the binding's; returns the hello."""
        timeout = self.client.timeout if self.client.timeout is not None else protocol.LONG_OP_TIMEOUT_S
        hello = KeeperClient(self.client.socket_path, timeout=timeout).call("hello", None, {})
        fp, _ = _hello_key(hello)
        if fp != self.fingerprint:
            raise _anchor("keeper", "the keeper at the socket serves another key than the one this campaign was "
                          "bound to", "start the keeper the campaign was bound to")
        return hello

    def _call(self, op: str, args: dict | None = None) -> Any:
        self.check()
        return self.client.call(op, self.campaign_id, args or {})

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

    def _save_setup(self, doc: dict) -> None:
        _refuse_links(self.root, SETUP)
        _write_atomic(self.root / SETUP, canonical_json({"schema": SETUP_SCHEMA, "schema_version": SCHEMA_VERSION,
                                                         "campaign_id": self.campaign_id, **doc}))

    # ---- the person's steps ---------------------------------------------------------------------------------------

    def open(self, raw: bytes, *, claim: dict, caps: dict, gpu_hours: float, start_files: list[dict],
             round_mde: float | None = None, accept_inconclusive: bool = False, no_regression_guard: bool = False,
             round_gpu_hours: float | None = None, closing_gpu_hours: float | None = None) -> dict:
        """`campaign_open`: seal S and C from the target file. Keeps what the person is shown for the sentence."""
        args: dict[str, Any] = {"data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": sha256_bytes(raw),
                                "claim": claim, "caps": caps, "gpu_hours": gpu_hours, "start_files": start_files,
                                "accept_inconclusive": accept_inconclusive,
                                "no_regression_guard": no_regression_guard}
        for key, value in (("round_mde", round_mde), ("round_gpu_hours", round_gpu_hours),
                           ("closing_gpu_hours", closing_gpu_hours)):
            if value is not None:
                args[key] = value
        result = self._call("campaign_open", args)
        previous = self.setup() or {}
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
                   "margin": float(0.05 if margin is None else margin),
                   "scorer": claim["scorer"] if scorer is None else scorer}
            setup["regression"] = [r for r in setup["regression"] if r["name"] != name] + [reg]
            self._save_setup({k: v for k, v in setup.items() if k not in ("schema", "schema_version", "campaign_id")})
        return result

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
              abandon_pending: bool = False) -> dict:
        """`campaign_close`: the signed report envelope, also stored in `report.json`. `abandon_pending` is the
        person's (owner uid only)."""
        args: dict[str, Any] = {}
        if final is not None:
            args["final"] = final
        if baseline is not None:
            args["baseline"] = baseline
        if abandon_pending:
            args["abandon_pending"] = True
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
        """The keeper's current chain-head files as `[{name, sha256}]`: the model the next round starts from (the pack's
        `use_chain_head` stage reads it)."""
        return [{"name": name, "sha256": sha} for name, sha in self.status()["chain_head"]]
