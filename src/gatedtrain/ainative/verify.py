"""AN-14: `gatedtrain verify <project>` checks a keeper project's signed records against a trust anchor.

The project's copy of the keeper key (`trust/keeper.pub`) is a convenience, not an anchor: an agent running as the user
can rewrite the project. The anchor is either the key the keeper serves over its socket (`keeper`; the keeper also
lists every envelope it signed for the project, `records`) or a key fingerprint the reader got out of band
(`fingerprint`). Against the anchor `verify_project` checks:

- the project's key copy and the fingerprint its binding names are the anchor's, so a project bound to another key
  is refused;
- every envelope in the receipts (`RECEIPTS`) verifies under the anchor key, for this project;
- each `registration`, `gate_result` and `report` record in the project equals the signed record its envelope holds
  (by `envelope_sha256` for the first two, by record equality for the report), and `report.md` is the rendering of
  `report.json` (`render_markdown`).

Without an anchor the same checks run against the project's own key copy and binding (anchor `none`): that proves the
records are consistent with each other, not that the keeper made them. Any failure is refused (AN-14); the caller
turns the anchor into the exit code (0 anchored, 1 consistency only). A keeper whose `hello` does not say it runs as
another uid than the owner's (`same_user` not false) is no anchor either: the owner can read its key
(`SAME_USER_KEEPER`, exit 1). Nor is a keeper whose `hello` for the project does not say `owner_has_root_docker` false
(AN-21; a `hello` without the field counts as true): a rootful daemon the owner reaches can read its key
(`ROOT_DOCKER_KEEPER`, exit 1). Under any anchor, a `report.json` that states any guarantee other than
`KEEPER_GUARANTEE` or the revision 25 text before it (`KEEPER_GUARANTEE_V2`, what every separate-user keeper of 0.5.0
to 0.7.x states; both are `ACCEPTED_GUARANTEES` and state the separate-user mode, `texts.SEPARATE_USER_TEXTS`) makes
the exit 1 too, with a warning naming which: the downgraded guarantee (`KEEPER_ROOT_DOCKER_GUARANTEE`,
`ROOT_DOCKER_REPORT`), the revision 23 guarantee (`KEEPER_GUARANTEE_V1`, stated before rootful access was checked,
`UNCHECKED_GUARANTEE_REPORT`), a same-user guarantee (`KEEPER_SAME_USER_GUARANTEE`, `SAME_USER_REPORT`;
`KEEPER_OWNER_RUN_GUARANTEE`, `OWNER_RUN_REPORT`) or a text this version does not know (`UNKNOWN_GUARANTEE_REPORT`).

A project enrolled in a campaign round (design section 5.2 change 2) holds a signed `round_result` in place of a
report, and its gate record names the signed ledger settle of its attempt instead of a gate summary. Its `report.json`
(`SCHEMA_ROUND_RESULT`, no `report.md`) must equal the latest `round_result` receipt of its round: a provisional
`accepted: false` (the round's regression sets not yet checked) is superseded by a later round result of the same
round, and the latest wins. The round result names no project (its record is an allow-list), so it is bound to the
project through the project's own signed records: the project's one `round_open` envelope (signed for this project)
names the same round, the gate record names the same round, the round result's alpha numbers are those of the settle
the gate record names, it comes after that settle in the receipts and is not older than it, and `accepted` is true
only when that settle passed. Such a project (any `round_result` or `round_open` receipt, round gate record or round
result) may hold no report and no report receipt. A project with none of these is checked exactly as before.
Offline, a round result signed for another campaign's round of the same number whose S settle had the same numbers
cannot be told from the project's own (`OFFLINE_ROUND_LIMIT`, stated in the output); `--keeper` closes this, since
the project must hold exactly the envelopes the keeper signed for it.

The keeper mode (AN-27 to AN-29, `verify_mode`) is stated as a fact with its sources (`keeper_mode`, `effective_mode`,
`mode_sources`). The effective mode (also `keeper_mode`, never the unverified claim) is the weakest of the keeper's
claim weakened by the kernel's answer about the process that listens on its socket, the `keeper_mode` of every signed
registration and claim receipt, and each report's mode; a report stronger than the receipts it covers, or whose
`modes_seen` or attempts contradict them, is refused (AN-14), and receipts with no stated mode give `mode_unknown`
(`MODE_UNKNOWN`, exit 1). A claim of separate-user mode from a listener with the reader's own uid, or with the uid that owns the project
files (the account that wrote the records, `project_account_uids`), is refused (AN-29, exit 3); `mode_basis` says what
the effective mode rests on (`kernel_attestation`, `signed_records`, `report_text`), and any result not anchored by the
keeper warns that the mode is as stated by the holder of the key (`MODE_STATED_NOTE`). A report of
`schema_version` 3 names its `keeper_mode`, which must agree with its signed guarantee text (AN-14); a version 2
report's mode is read from its text. A project whose registration requires `separate_user` is refused (AN-28, exit 3)
when the evidence shows same-user, also under `--accept-mode same-user`, which otherwise turns a same-user result
(`OWNER_RUN_REPORT`, `SAME_USER_REPORT`, `SAME_USER_KEEPER`) from exit 1 into exit 0 and says so.

Only `--keeper` finds a deleted record: the project must hold exactly the envelopes the keeper's `records` op lists for
it, no more and no fewer. Offline (`--fingerprint` or no anchor) a report is bound to this project through its
registration hash and attempt ids, which must be among the project's signed receipts, but a record removed together
with everything naming it cannot be seen (`OFFLINE_LIMIT`, stated in the output).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from ..errors import Problem, Refused
from . import image_provenance, report4, signing, verify_mode
from .keeper import modes, protocol
from .keeper.protocol import KeeperClient
from .keeper.texts import (ACCEPTED_GUARANTEES, KEEPER_GUARANTEE_V1, KEEPER_OWNER_RUN_GUARANTEE,
                           KEEPER_ROOT_DOCKER_GUARANTEE, KEEPER_SAME_USER_GUARANTEE, SAME_USER_TEXTS)
from .keeper_trust import KEEPER_PUB, RECEIPTS, _hello_key, load_binding, project_account_uids, project_id
from .project import Project, _refuse_links
from .sealed_eval import FEATURE_REPORT_SCHEMA_VERSION, MODE_REPORT_VERSIONS
from .trust_stages import (REPORT_MD, ROUND_GATE_KEYS, ROUND_RESULT_KEYS, SCHEMA_GATE_RESULT, SCHEMA_REGISTRATION,
                           SCHEMA_REPORT, SCHEMA_ROUND_RESULT, render_markdown)

CONSISTENCY_ONLY = "checked consistency only: no keeper and no fingerprint"
SAME_USER_KEEPER = ("the keeper runs as the owner's own uid, so the owner, and anything running as the owner, can read "
                    "its signing key: the records check against it, but a same-user keeper cannot anchor trust "
                    "(consistency only)")
ROOT_DOCKER_KEEPER = ("the keeper states that the user's account can reach a rootful Docker daemon, which can read its "
                      "key: checked consistency only")
ROOT_DOCKER_REPORT = ("the report states that the user's account could reach a rootful Docker or containerd daemon or "
                      "held a root-equivalent group while its sealed set was in use: nothing was sealed from the "
                      "user's account")
UNCHECKED_GUARANTEE_REPORT = ("the report states the guarantee of gatedtrain 0.4.0, which was stated before rootful "
                              "access was checked: its separate-user claim is not established")
OWNER_RUN_REPORT = verify_mode.OWNER_RUN_REPORT
SAME_USER_REPORT = ("the report states that the keeper ran as the owner's own OS user: nothing was sealed from the "
                    "user's account")
UNKNOWN_GUARANTEE_REPORT = ("the report states a guarantee this version of gatedtrain does not know: its separate-user "
                            "claim is not established")
OFFLINE_ROUND_LIMIT = ("offline verify binds a round result to this project through its round number and its settle's "
                       "alpha numbers only (a round result names no project or campaign); verify against the keeper "
                       "(--keeper) to check it is the one the keeper signed for this project")
MODE_UNKNOWN = ("mode unknown: the project holds keeper receipts, but no signed record or report states the keeper mode "
                "(receipts written before keeper modes state none), so no claim of separate-user sealing can be made; "
                "verify with --keeper against the keeper, or with --fingerprint once the project holds a report that "
                "states the mode")
SAME_USER_RECORDS = ("the project's signed records state that the keeper ran as the owner's own OS user: nothing was "
                     "sealed from the user's account")
OFFLINE_LIMIT = ("offline verify cannot detect deleted records; verify against the keeper (--keeper) to check "
                 "that the project holds every record the keeper signed for it")
BASIS_KERNEL, BASIS_RECORDS, BASIS_TEXT = "kernel_attestation", "signed_records", "report_text"    # `mode_basis`
NO_REPORT_IMAGES = "no report states any trainer image: --require-maintainer-images cannot be met by a project with " \
                   "no report"
MODE_UNKNOWN_HEADLINE = ("the records carry no keeper mode (written before 0.7.0) and no report states one")
_FP = re.compile(r"sha256:[0-9a-f]{64}")
_ENVELOPE_META = ("schema", "schema_version", "envelope_sha256")


def _bad(field: str, message: str, fix: str = "the project's records were altered or come from another keeper; "
         "do not trust its report") -> Refused:
    return Refused([Problem("AN-14", field, message, fix)])


def _read_json(project: Project, rel: str) -> Any:
    _refuse_links(project.root, rel)
    try:
        return json.loads((project.root / rel).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise _bad(rel, "the record cannot be read as JSON") from None


def _receipts(project: Project) -> list[tuple[str, Any]]:
    _refuse_links(project.root, RECEIPTS)
    try:
        data = (project.root / RECEIPTS).read_bytes()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise _bad(RECEIPTS, f"the receipts cannot be read ({type(exc).__name__})") from None
    out = []
    for n, line in enumerate((x for x in data.split(b"\n") if x), 1):
        try:
            out.append((f"{RECEIPTS} line {n}", json.loads(line.decode("utf-8"))))
        except (UnicodeDecodeError, ValueError):
            raise _bad(f"{RECEIPTS} line {n}", "the receipt is not JSON") from None
    return out


NO_KEEPER_EVIDENCE = {"claim": None, "attested": None, "effective": None}      # the mode evidence without a keeper


def keeper_evidence(keeper: Path, ident: str, account: frozenset[int]) -> tuple[str, Any, bool, bool, dict]:
    """AN-29, for every verifier that anchors on a keeper (a project's `verify`, `campaign verify`): ask the keeper at
    `keeper` its `hello` for `ident` (a project or campaign id) and the kernel who listens on its socket. Returns
    (fingerprint, public key, same_user, root_docker, evidence `{claim, attested, effective, note}`): the effective
    mode is the keeper's claim weakened by the kernel's answer, where `account` (the uids that wrote the records) and
    the reader's own uid count as the same user; a claim of separate-user mode from such a listener is refused.
    `root_docker` is true unless the `hello` says `owner_has_root_docker` false (AN-21)."""
    asking = KeeperClient(Path(keeper).absolute(), timeout=protocol.LONG_OP_TIMEOUT_S)
    hello = asking.call("hello", ident, {})
    fp, pem = _hello_key(hello)
    claim = modes.claimed_mode(hello)
    uid = asking.last_attested_uid
    mode, note = modes.effective_client_mode(claim, uid, os.geteuid(), account)    # refuses a contradiction
    attested = modes.attested_mode(uid, os.geteuid(), account)
    evidence = {"claim": claim, "attested": attested, "effective": mode, "note": note}
    return fp, signing.load_public_pem(pem), mode == modes.SAME_USER, \
        hello.get("owner_has_root_docker") is not False, evidence


def _anchor(project: Project, keeper: Path | None,
            fingerprint: str | None) -> tuple[str, str, Any, bool | None, bool | None, dict]:
    """(anchor kind, anchor fingerprint, anchor public key, whether the keeper runs as the owner's uid, whether the
    owner reaches a rootful daemon (AN-21); both None without a keeper, and True unless the keeper's `hello` for the
    project says false), and the mode evidence `{claim, attested, effective}` (all None without a keeper; AN-29:
    `same_user` is true unless the keeper claims separate-user mode and the kernel confirms another listener uid)."""
    if fingerprint is not None and not _FP.fullmatch(fingerprint):
        raise _bad("--fingerprint", "the fingerprint is not sha256:<64 lowercase hex>",
                   "pass the fingerprint `gatedtrain keeper fingerprint` printed at setup")
    binding = load_binding(project)
    if binding is None:
        raise _bad("trust/keeper.json", "the project is not bound to a keeper, so it holds no signed records",
                   "verify a project created with `gatedtrain project create ... --keeper SOCKET`")
    if binding.project_id != project_id(project):
        raise _bad("trust/keeper.json.project_id", "the keeper binding was made for another project")
    _refuse_links(project.root, KEEPER_PUB)
    try:
        copy = signing.load_public_pem((project.root / KEEPER_PUB).read_bytes())
    except OSError:
        raise _bad(KEEPER_PUB, "the project's copy of the keeper key is missing") from None
    same_user = root_docker = None
    evidence = dict(NO_KEEPER_EVIDENCE)
    if keeper is not None:
        kind = "keeper"
        fp, public, same_user, root_docker, evidence = keeper_evidence(
            keeper, binding.project_id, project_account_uids(project.root))   # the accounts that wrote the project
        if fingerprint is not None and fingerprint != fp:
            raise _bad("--fingerprint", "the keeper serves another key than the fingerprint given")
    elif fingerprint is not None:
        kind, fp, public = "fingerprint", fingerprint, copy
    else:
        kind, fp, public = "none", binding.fingerprint, copy
    if signing.fingerprint(copy) != fp:
        raise _bad(KEEPER_PUB, "the project's copy of the keeper key is not the anchor's key")
    if binding.fingerprint != fp:
        raise _bad("trust/keeper.json.fingerprint", "the project is bound to another key than the anchor's")
    return kind, fp, public, same_user, root_docker, evidence


_NAMED = {"registration.json": SCHEMA_REGISTRATION, "gate_result.json": SCHEMA_GATE_RESULT,
          "report.json": SCHEMA_REPORT}
_SCHEMAS = (*_NAMED.values(), SCHEMA_ROUND_RESULT)


def _records(project: Project) -> list[tuple[str, dict]]:
    """(path, record) of every registration, gate result and report record under `stages/`: each file named
    `registration.json`, `gate_result.json` or `report.json` must hold that record (a wrong schema is refused, never
    skipped), and any other record of those schemas is checked too. A `report.md` needs its `report.json`."""
    out = []
    stages = project.root / "stages"
    for path in sorted(stages.glob("*/*.json")) if stages.is_dir() else []:
        rel = path.relative_to(project.root).as_posix()
        doc = _read_json(project, rel)
        schema = doc.get("schema") if isinstance(doc, dict) else None
        want = _NAMED.get(path.name)
        if want is not None and schema != want and not (want == SCHEMA_REPORT and schema == SCHEMA_ROUND_RESULT):
            raise _bad(rel, f"the file does not hold a {want} record")
        if schema in _SCHEMAS:
            out.append((rel, doc))
    for path in sorted(stages.glob(f"*/{REPORT_MD}")) if stages.is_dir() else []:
        if not os.path.lexists(path.with_name("report.json")):
            raise _bad(path.relative_to(project.root).as_posix(), "report.md has no report.json next to it, so it "
                       "cannot be checked against a signed report")
    return out


def _check_round_result(by_sha: dict[str, dict], project: Project, pid: str, rel: str, doc: dict,
                        records: list[tuple[str, dict]]) -> None:
    """An enrolled round project's `report.json`: the latest `round_result` receipt of its round (a later one
    supersedes an earlier), bound to this project through its own signed records (module docstring); no
    `report.md` next to it."""
    body = {k: v for k, v in doc.items() if k not in _ENVELOPE_META}
    env = by_sha.get(doc.get("envelope_sha256")) if isinstance(doc.get("envelope_sha256"), str) else None
    if env is None or env["kind"] != "round_result" or env["record"] != body or set(body) != ROUND_RESULT_KEYS:
        raise _bad(rel, "report.json is not a round result the keeper signed")
    order = list(by_sha.values())
    latest = [e for e in order if e["kind"] == "round_result" and e["record"].get("round") == body["round"]]
    if latest[-1] is not env:
        raise _bad(rel, "report.json is not the latest round result of its round",
                   "run `gatedtrain project run <project> report` again to fetch the latest round result")
    opens = [e["record"] for e in order if e["kind"] == "round_open" and e["record"].get("step") == "open"]
    if len(opens) != 1 or opens[0].get("project_id") != pid or opens[0].get("round") != body["round"]:
        raise _bad(rel, "the round result is not for the round this project holds its signed round_open for")
    gates = [d for _, d in records if d["schema"] == SCHEMA_GATE_RESULT and "round" in d]
    if len(gates) != 1 or gates[0].get("round") != body["round"]:
        raise _bad(rel, "the round result is not for the round of this project's gate record")
    settle_env = by_sha.get(gates[0].get("envelope_sha256")) if isinstance(gates[0].get("envelope_sha256"), str) \
        else None
    settle = settle_env["record"] if settle_env is not None and settle_env["kind"] == "ledger_entry" else {}
    if settle.get("entry") != "settle" or \
            (settle.get("cost"), settle.get("earned"), settle.get("wealth_after")) != \
            (body["alpha_spent"], body["alpha_earned"], body["wealth_after"]) or \
            (body["accepted"] is True and settle.get("passed") is not True):
        raise _bad(rel, "the round result is not the result of the settle this project's gate record names")
    if order.index(settle_env) > order.index(env) or not str(body["utc"]) >= str(settle.get("utc")):
        raise _bad(rel, "the round result is older than the settle of this project's attempt")
    md = str(Path(rel).with_name(REPORT_MD))
    if os.path.lexists(project.root / md):
        raise _bad(md, "a round result has no report.md")


def _check_round_gate(by_sha: dict[str, dict], rel: str, doc: dict) -> None:
    """An enrolled round project's gate record: it names the signed settle of its attempt, whose claim this project
    holds with the same registration."""
    env = by_sha.get(doc.get("envelope_sha256")) if isinstance(doc.get("envelope_sha256"), str) else None
    claims = [e["record"] for e in by_sha.values() if e["kind"] == "claim" and
              e["record"].get("attempt_id") == doc.get("attempt_id")]
    if set(doc) != ROUND_GATE_KEYS or env is None or env["kind"] != "ledger_entry" or \
            env["record"].get("entry") != "settle" or env["record"].get("attempt_id") != doc.get("attempt_id") or \
            not claims or claims[-1].get("registration_hash") != doc.get("registration_hash"):
        raise _bad(rel, "the gate record does not name a signed settle of this project's attempt")


def _cross_bind(by_sha: dict[str, dict], rel: str, report: dict) -> None:
    """The report's registration and attempts must be this project's: its signed registration and claim receipts
    (the report record names no project)."""
    hashes = {e["record"].get("hash") for e in by_sha.values() if e["kind"] == "registration"}
    attempts = {e["record"].get("attempt_id") for e in by_sha.values() if e["kind"] == "claim"}
    if _dict(report.get("registration")).get("hash") not in hashes:
        raise _bad(f"{rel}.registration.hash", "the report's registration is not one this project holds signed")
    listed = report.get("attempts")
    if not isinstance(listed, list) or not listed or \
            any(_dict(a).get("attempt_id") not in attempts for a in listed):
        raise _bad(f"{rel}.attempts", "the report lists an attempt this project holds no signed claim for")


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _check_registration(rel: str, doc: dict, env: dict) -> None:
    rec = env["record"]
    reg = _dict(rec.get("registration"))
    clause = _dict(reg.get("clause") or (reg.get("clauses") or [None])[0])      # AN-41: the first of the clauses
    want = {"hash": rec.get("hash"), "scorer": clause.get("metric"), "direction": clause.get("direction"),
            "margin": clause.get("margin"), "alpha": clause.get("alpha"),
            "item_set_hash": _dict(reg.get("eval_distribution")).get("item_set_hash"),
            "post_hoc": bool(reg.get("post_hoc", False)), "amends": reg.get("amends")}
    if any(doc.get(k) != v for k, v in want.items()):
        raise _bad(rel, "the registration record is not the registration the keeper signed")


def _check_features(by_sha: dict, rel: str, doc: dict) -> None:
    """Report schema 4 (design 05 §18.13.6): a report states the revision-31 capabilities its signed registration uses.
    One that uses any is version 4 and lists exactly those `features`, with the headline qualifiers and known limits the
    fields give (a version 3 report of such a project is refused, since it would carry none of them); one that uses none
    is not version 4."""
    want_hash = _dict(doc.get("registration")).get("hash")
    reg = next((_dict(e["record"].get("registration")) for e in by_sha.values()
                if e["kind"] == "registration" and e["record"].get("hash") == want_hash), None)
    if reg is None:
        return                                          # the cross-binding names a missing registration separately
    want = report4.features(reg)
    is_v4 = doc.get("schema_version") == FEATURE_REPORT_SCHEMA_VERSION
    if bool(want) != is_v4 or (is_v4 and doc.get("features") != want):
        raise _bad(f"{rel}.features", "the report does not state the capabilities its signed registration uses "
                   f"(expected {want or 'none, and a version 3 report'})")
    if is_v4 and (doc.get("qualifiers") != report4.qualifiers(doc) or
                  [x for x in doc.get("known_limits") or [] if x.get("id") in _REPORT4_IDS] != report4.limits(doc)):
        raise _bad(f"{rel}.known_limits", "the report's headline qualifiers or known limits are not the ones its "
                   "fields give")


_REPORT4_IDS = frozenset({"label_free", "public_items", "sampled_draws", "seed_free", "overlap", "training_data",
                          "guard_noninferiority", "guard_visibility", "guard_intervals", "guard_cluster_bit"})


def verify_project(root: Path, *, keeper: Path | None, fingerprint: str | None) -> dict:
    """`{anchor: "keeper" | "fingerprint" | "none", checked, fingerprint, same_user, root_docker, report_guarantees,
    mode_basis, ...}`
    (`same_user` and `root_docker` None without a keeper; `report_guarantees`: the `sealed_guarantee` of each checked
    `report.json`, in path order); refused (AN-14) on a bad signature, a record the keeper does not hold, or a
    record, key copy or binding that differs from the anchor. `checked` counts the envelopes in the receipts plus the
    registration, gate result and report records compared with them."""
    project = Project.load(Path(root))
    kind, fp, public, same_user, root_docker, evidence = _anchor(project, keeper, fingerprint)
    pid = project_id(project)
    by_sha: dict[str, dict] = {}
    for where, env in _receipts(project):
        env_kind = env.get("kind") if isinstance(env, dict) else None
        record = signing.verify(env, public, kind=env_kind if isinstance(env_kind, str) else "")
        if "project_id" in record and record["project_id"] != pid:
            raise _bad(where, "the receipt was signed for another project")
        by_sha[signing.envelope_sha256(env)] = env
    if kind == "keeper":                     # the keeper's own list of what it signed for this project, both ways
        held = KeeperClient(Path(keeper).absolute(), timeout=protocol.LONG_OP_TIMEOUT_S).call("records", pid, {})
        if not isinstance(held, list):
            raise _bad("records", "the keeper's record list is malformed", "check the keeper")
        signed = set()
        for env in held:
            signing.verify(env, public)
            signed.add(signing.envelope_sha256(env))
        foreign = [sha for sha in by_sha if sha not in signed]
        if foreign:
            raise _bad(RECEIPTS, f"the keeper did not sign the receipt {foreign[0]} for this project",
                       "the receipt was made with the keeper's key but not by the keeper for this project; do not "
                       "trust it")
        missing = sorted(signed - set(by_sha))
        if missing:
            raise _bad(RECEIPTS, f"{len(missing)} record(s) the keeper signed for this project are missing from the "
                       f"project, first {missing[0]}: signed by the keeper but not received by the driver, or deleted "
                       "from the project", "run `gatedtrain project run <project> <stage>` or `gatedtrain project "
                       "report <project>` again to fetch them from the keeper, then verify again; if they stay "
                       "missing, do not trust the report")
    checked = len(by_sha)
    receipts = verify_mode.receipt_modes(list(by_sha.values()))              # AN-14: a value that is no mode is refused
    guarantees = []
    records = _records(project)
    enrolled = any(e["kind"] in ("round_result", "round_open") for e in by_sha.values()) or \
        any(doc["schema"] in (SCHEMA_ROUND_RESULT, SCHEMA_GATE_RESULT) and "round" in doc for _, doc in records)
    if enrolled and any(e["kind"] == "report" for e in by_sha.values()):
        raise _bad(RECEIPTS, "a campaign round project holds a report receipt; it gets a round result instead")
    report_modes: list[str | None] = []
    report_requirements: list[Any] = []
    user_added: list[str] = []
    undeclared, lock_hashes = [], []                                                       # IMG-9
    signed_report_mode = False                  # a report of the current version carries its mode as a signed field
    for rel, doc in records:
        schema = doc["schema"]
        if enrolled and schema == SCHEMA_REPORT:
            raise _bad(rel, "a campaign round project holds a report; it gets a round result instead")
        if schema == SCHEMA_ROUND_RESULT:
            _check_round_result(by_sha, project, pid, rel, doc, records)
        elif schema == SCHEMA_GATE_RESULT and "round" in doc:
            _check_round_gate(by_sha, rel, doc)
        elif schema == SCHEMA_REPORT:
            if not any(e["kind"] == "report" and e["record"] == doc for e in by_sha.values()):
                raise _bad(rel, "report.json is not a report the keeper signed")
            _cross_bind(by_sha, rel, doc)
            if _dict(doc.get("keeper")).get("fingerprint") != fp:
                raise _bad(f"{rel}.keeper.fingerprint", "the report names another key than the anchor's")
            _check_features(by_sha, rel, doc)                                   # schema 4 against the signed registration
            report_modes.append(verify_mode.report_mode(rel, doc, receipts))   # AN-14: refuses a contradiction
            signed_report_mode = signed_report_mode or doc.get("schema_version") in MODE_REPORT_VERSIONS
            report_requirements.append(doc.get("require_keeper_mode"))
            md = str(Path(rel).with_name(REPORT_MD))
            _refuse_links(project.root, md)
            try:
                text = (project.root / md).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                raise _bad(md, "report.md is missing") from None
            if text != render_markdown(doc):
                raise _bad(md, "report.md is not the rendering of report.json")
            guarantees.append(doc.get("sealed_guarantee"))
            user_added += [i for i in image_provenance.user_added_images(doc) if i not in user_added]     # IMG-9
            undeclared.append(image_provenance.images_undeclared(doc))
            h = image_provenance.report_lock_sha256(doc)
            if h is not None and h not in lock_hashes:
                lock_hashes.append(h)
        else:
            sha = doc.get("envelope_sha256")
            env = by_sha.get(sha) if isinstance(sha, str) else None
            want = "registration" if schema == SCHEMA_REGISTRATION else "gate_summary"
            if env is None or env["kind"] != want:
                raise _bad(f"{rel}.envelope_sha256", "the record names no signed envelope the project holds")
            if schema == SCHEMA_REGISTRATION:
                _check_registration(rel, doc, env)
            elif env["record"] != {k: v for k, v in doc.items() if k not in _ENVELOPE_META}:
                raise _bad(rel, "the gate result is not the gate summary the keeper signed")
        checked += 1
    require = verify_mode.required_mode(list(by_sha.values()), report_requirements)
    now = verify_mode.effective(evidence["effective"], report_modes, receipts[0])         # the weakest of all sources
    verify_mode.check_policy(require, now)                                # AN-28: whatever `--accept-mode` says
    basis = mode_basis(now, anchor=kind, attested=evidence["attested"], receipt_modes=receipts[0],
                       signed_report_mode=signed_report_mode, report_modes=report_modes)
    out = {"anchor": kind, "checked": checked, "fingerprint": fp, "same_user": same_user, "root_docker": root_docker,
           "report_guarantees": guarantees, "user_added_images": user_added,
           "images_undeclared": max(undeclared, default=image_provenance.IMAGES_NOT_STATED),   # the worst of any report
           "image_lock_sha256": lock_hashes,
           "keeper_mode": now, "effective_mode": now,           # never the unverified claim (that is in mode_sources)
           "mode_basis": basis,
           "mode_sources": verify_mode.sources(evidence["claim"], evidence["attested"], report_modes, receipts[0]),
           "mode_unknown": now is None and bool(by_sha), "receipt_modes": receipts[0],
           "mode_note": evidence.get("note"), "require_keeper_mode": require}
    if enrolled:                                  # a campaign round project only (the output is unchanged otherwise)
        out["round_results"] = sum(1 for _, d in records if d["schema"] == SCHEMA_ROUND_RESULT)
    return out


def mode_basis(effective_mode: str | None, *, anchor: str, attested: str | None, receipt_modes: list[str],
               signed_report_mode: bool, report_modes: list[str | None]) -> str | None:
    """What the effective mode rests on, so a reader never takes a statement for an observation (AN-27): `kernel_attestation`
    when the keeper is the anchor and the kernel answered for its listener (AN-29); `signed_records` when it comes from
    signed receipts or a signed `keeper_mode` field, which prove only that the holder of the key wrote them;
    `report_text` when it comes only from the guarantee text of a version 2 report; None when no mode is determined."""
    if effective_mode is None:
        return None
    if anchor == "keeper" and attested is not None:
        return BASIS_KERNEL
    if receipt_modes or signed_report_mode:
        return BASIS_RECORDS
    return BASIS_TEXT if any(m is not None for m in report_modes) else None


def report_warnings(out: dict) -> list[str]:
    """AN-14, AN-21: the warnings (each makes the exit 1) for the guarantees the checked reports state. An allow-list:
    only `ACCEPTED_GUARANTEES` pass (the current text and the revision 25 one, from before campaigns); the downgraded,
    the revision 23, the same-user and any other text each warn."""
    found = out.get("report_guarantees") or []
    known = {KEEPER_ROOT_DOCKER_GUARANTEE: ROOT_DOCKER_REPORT, KEEPER_GUARANTEE_V1: UNCHECKED_GUARANTEE_REPORT,
             KEEPER_SAME_USER_GUARANTEE: SAME_USER_REPORT, KEEPER_OWNER_RUN_GUARANTEE: OWNER_RUN_REPORT}
    warnings = [w for g, w in known.items() if g in found]
    if any(g not in ACCEPTED_GUARANTEES and g not in known for g in found):
        warnings.append(UNKNOWN_GUARANTEE_REPORT)
    if modes.SAME_USER in (out.get("receipt_modes") or []) and not out.get("same_user") and \
            not any(g in SAME_USER_TEXTS for g in found):
        warnings.append(SAME_USER_RECORDS)     # same-user receipts that neither a report text nor the keeper anchor say
    if out.get("mode_unknown"):
        warnings.append(MODE_UNKNOWN)
    return warnings
