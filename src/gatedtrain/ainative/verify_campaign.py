"""AN-14 for campaigns: `gatedtrain campaign verify <root>` checks a closed campaign's signed records against a trust
anchor (design section 5.2, `verify --keeper` for a campaign, (a)-(f)).

The campaign directory (`campaign_client`) holds the binding (`campaign.json`), a copy of the keeper's key
(`keeper.pub`), `records.jsonl` (every envelope the keeper signed for the campaign: the open, the confirmation, each
round's approval and open, the round results and the report) and `report.json` (the signed campaign report, whose
`ledgers` export every attempt on S, C and each regression set R with its signed claim, grant, gate summary and
settle, and whose `registrations` are the campaign's own registrations of its C and R tests). The anchor is chosen as
in `verify_project`: the key the keeper serves (`keeper`; a keeper whose `hello` does not say it runs as another uid
than the owner's, or whose owner reaches a rootful daemon, is consistency only), a fingerprint the reader got out of
band (`fingerprint`), or none (the directory's own key copy: consistency only). Checks, in order:

(a) Envelopes. Every record and the report verify under the anchor key, each with its own kind, and every record that
    names a campaign names this one; the confirmation is of the open (claim, caps, start files, S and C, and the
    deployment the campaign was opened with, if any); the report is among the records, names the anchor's key and
    repeats the signed open (claim, caps, round MDE, start files, S and C) and confirmation (regression sets with
    their margins, or the waiver). Each exported attempt envelope and each campaign registration verifies too; a
    registration's hash is the hash of its registration, and it carries the confirmed clause of its set (superiority
    at the closing margin on C, non-inferiority at the set's margin on R) and the claim's baseline.
(b) With `--keeper`, the directory holds exactly the envelopes the keeper's `campaign_records` lists: a deleted or a
    foreign record is refused (offline, a deleted record cannot be seen: `CAMPAIGN_OFFLINE_LIMIT`).
(c) Rounds. Each round has one approval and one open, named by the open; the report's rounds are those, with the
    project and start files the open signed. Each attempt on S is the one attempt of a project the campaign enrolled.
    A round result in the records is the result of its round's S settle (same alpha numbers, not older than the
    settle, accepted only if it passed), and the latest one of a round says what the report says. Every round
    project the verifier finds (a directory inside the campaign root, found there or named in `projects.json`, with
    no symlink below the root, whose binding names the project the round opened) passes `verify_project` in its
    enrolled shape, and its `report.json` is the campaign's latest round result of that round. A submitted round
    whose project is not found is named (`ROUND_PROJECT_NOT_FOUND`).
(d) The chain by file hashes: round n opens at, and its S attempt's baseline is, the chain head after the rounds
    before it (round 1: the start files); only an accepted round moves the head, to its S candidate's files; the
    final model and the candidate of every closing test are the last head.
(e) Ledgers: each ledger's attempts are numbered 1..n, every envelope of an attempt names the same attempt, set and
    owner, each grant is the bid of the wealth the earlier settles leave and the settles replay
    (`alpha_investing.replay`); the report's numbers are the settles'. S attempts belong to projects; C and R
    attempts to this campaign, purpose `round` or `closing`, bound to a round by their signed `round` field (the
    report's per-round regression rows are not used). Each round that passed S and was checked has exactly one
    `round` test per R set with the start files as baseline and the round's S candidate as candidate, or none for a
    set whose ledger, replayed up to that round, could not fund a test (the keeper then tests nothing and the set
    counts as not held); accepted is S passed and every one of them passed; a round not passed, or closed with its
    check abandoned (`regression_not_checked`), has none. The headline follows from the closing tests; a report
    whose `closing_test` says the person closed without it (after an accepted round) has no regression closing rows,
    a C row exactly when a stopped close had tested C (that test's numbers), and the headline `closing_test_not_run`.
(f) Counts and the close: every round was opened within `max_rounds` (at most `HARD_CEILING`) and before
    `max_consecutive_fails` rounds in a row were not accepted; R takes at most `max_rounds` round tests and one
    closing test per set; C takes one test, purpose closing, only when a round was accepted, its baseline the start
    files; nothing is tested on a set after its closing test, no S attempt after the closing test, and nothing is
    signed after the report. GPU hours are reported with their source: the keeper's own (signed gate records) and the
    driver-reported ones (cooperative, not checked). The report's decoding (K-2) is the open's deployment, if any, and
    the one every C and R test registered, and its report line and `decoding` known limit are recomputed from it.

The keeper mode (AN-27 to AN-29; owner decision D3) is stated as `verify_project` states it: with `--keeper` the
keeper's claim is weakened by the kernel's answer about the listener (`verify.keeper_evidence`; the accounts that
wrote the campaign directory count as the reader's own), the report's signed mode is checked against its text, its
`modes_seen` and the signed claims it exports (`_check_mode`), and the effective mode is the weakest of those, every
round project's and every claim's; the campaign's policy (`require_keeper_mode`, signed at the open) and any round
project's must be met by it (AN-28).

Failure is refused (AN-14; AN-15 for a ledger that does not replay; AN-28 for a policy the evidence does not meet;
AN-29 for a claim the kernel contradicts; AN-36 for a campaign that is not closed yet).
Returning without a refusal does not mean verified: a caller decides with `campaign_exit_ok(out)` (no anchor, a
keeper that is no anchor, a report guarantee or mode warning or a round project not found all leave it false), or
with `campaign_accepted_weaker(out, accept)` for `--accept-mode same-user`, and shows `campaign_warnings(out)`, as the
CLI does.
Offline (fingerprint or none) the same checks run, but a record removed from the directory (a round result, say) is
not detected, and a round result can only be bound by its round, numbers and time (`CAMPAIGN_OFFLINE_LIMIT`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from ..canonical import canonical_json, sha256_bytes
from ..errors import Problem, Refused
from .. import gates
from . import alpha_investing as ai
from . import signing, verify_mode
from .campaign_client import BINDING, PUBLIC_KEY, RECORDS, REPORT, CampaignTrust, read_projects
from .campaign_rules import HARD_CEILING, RULE as CAMPAIGN_RULE
from .keeper import modes, protocol
from .keeper.protocol import KeeperClient
from .keeper import texts
from .keeper.state import (CAMPAIGN_REPORT_SCHEMA_VERSION, CAMPAIGN_REPORT_VERSIONS, CLOSING_SKIP_REASONS,
                           DRIVER_REPORTED, ROUND_REASONS, SCHEMA_CAMPAIGN_REPORT, _deployment)
from .keeper.texts import REGRESSION_WAIVED
from .keeper_trust import KEEPER_BINDING, load_binding, project_account_uids
from .project import Project, _refuse_links
from .sealed_eval import REPORT_SCHEMA_VERSION
from .trust_stages import ROUND_RESULT_KEYS, SCHEMA_ROUND_RESULT
from .verify import (CONSISTENCY_ONLY, MODE_UNKNOWN, NO_KEEPER_EVIDENCE, OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT,
                     ROOT_DOCKER_KEEPER, SAME_USER_KEEPER, keeper_evidence, mode_basis, report_warnings,
                     verify_project)

CAMPAIGN_OFFLINE_LIMIT = ("offline campaign verify cannot detect a record deleted from the campaign directory, and "
                          "binds a round result to its round by its round number, alpha numbers and time only; verify "
                          "against the keeper (--keeper) to check that the campaign holds every record the keeper "
                          "signed for it")
ROUND_PROJECT_NOT_FOUND = ("not verified: the project directory of these submitted rounds was not found inside the "
                           "campaign directory (keep each round project in it, as a plain directory, not a link)")
GPU_KEEPER = "keeper"
CAMPAIGN_KINDS = ("campaign_open", "campaign_confirmation", "round_open", "round_result", "campaign_report")
_ATTEMPT_KINDS = {"claim": "claim", "grant": "ledger_entry", "summary": "gate_summary", "settle": "ledger_entry"}
_IDENT = ("attempt_id", "j", "sealed_id", "project_id", "owner", "purpose", "round")
_ROUND_STATES = ("passed", "failed", "inconclusive", "crashed", "abandoned")
_DEFAULT_FIX = "the campaign's records were altered or come from another keeper; do not trust its report"


def _bad(field: str, message: str, fix: str = _DEFAULT_FIX) -> Refused:
    return Refused([Problem("AN-14", field, message, fix)])


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


# ---- the anchor and the records ------------------------------------------------------------------------------------

def _anchor(trust: CampaignTrust, keeper: Path | None,
            fingerprint: str | None) -> tuple[str, str, Any, bool | None, bool | None, dict]:
    """(anchor kind, fingerprint, public key, same_user, root_docker, mode evidence), as `verify._anchor` for a
    project, with the same kernel attestation (AN-29, `verify.keeper_evidence`): the accounts that wrote the campaign
    directory (its owner and `campaign.json`'s) count as the reader's own."""
    if fingerprint is not None and not protocol.SHA256_ID.fullmatch(fingerprint):
        raise _bad("--fingerprint", "the fingerprint is not sha256:<64 lowercase hex>",
                   "pass the fingerprint `gatedtrain keeper fingerprint` printed at setup")
    copy = trust.public
    same_user = root_docker = None
    evidence = dict(NO_KEEPER_EVIDENCE)
    if keeper is not None:
        kind = "keeper"
        fp, public, same_user, root_docker, evidence = keeper_evidence(
            keeper, trust.campaign_id, project_account_uids(trust.root, BINDING))
        if fingerprint is not None and fingerprint != fp:
            raise _bad("--fingerprint", "the keeper serves another key than the fingerprint given")
    elif fingerprint is not None:
        kind, fp, public = "fingerprint", fingerprint, copy
    else:
        kind, fp, public = "none", trust.fingerprint, copy
    if signing.fingerprint(copy) != fp:
        raise _bad(PUBLIC_KEY, "the campaign's copy of the keeper key is not the anchor's key")
    if trust.fingerprint != fp:
        raise _bad("campaign.json.fingerprint", "the campaign is bound to another key than the anchor's")
    return kind, fp, public, same_user, root_docker, evidence


def _lines(root: Path) -> list[tuple[str, Any]]:
    _refuse_links(root, RECORDS)
    try:
        data = (root / RECORDS).read_bytes()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise _bad(RECORDS, f"the records cannot be read ({type(exc).__name__})") from None
    out = []
    for n, line in enumerate((x for x in data.split(b"\n") if x), 1):
        try:
            out.append((f"{RECORDS} line {n}", json.loads(line.decode("utf-8"))))
        except (UnicodeDecodeError, ValueError):
            raise _bad(f"{RECORDS} line {n}", "the record is not JSON") from None
    return out


def _records(root: Path, public: Any, cid: str) -> dict[str, dict]:
    """(a) The directory's records by envelope sha256, in file order: each verifies under the anchor key with its own
    campaign kind and, when it names a campaign, names this one."""
    by_sha: dict[str, dict] = {}
    for where, env in _lines(root):
        kind = env.get("kind") if isinstance(env, dict) else None
        if kind not in CAMPAIGN_KINDS:
            raise _bad(where, "the record is not of a kind the keeper signs for a campaign")
        rec = signing.verify(env, public, kind=kind)
        if "campaign_id" in rec and rec["campaign_id"] != cid:
            raise _bad(where, "the record was signed for another campaign")
        if kind == "round_result" and set(rec) != ROUND_RESULT_KEYS:
            raise _bad(where, "the round result does not hold exactly the round result fields")
        by_sha[signing.envelope_sha256(env)] = env
    return by_sha


def _keeper_list(keeper: Path, cid: str, public: Any, by_sha: dict[str, dict]) -> None:
    """(b) The directory holds exactly what the keeper signed for the campaign, both ways."""
    held = KeeperClient(Path(keeper).absolute(), timeout=protocol.LONG_OP_TIMEOUT_S).call("campaign_records", cid, {})
    if not isinstance(held, list):
        raise _bad("campaign_records", "the keeper's record list is malformed", "check the keeper")
    signed = set()
    for env in held:
        signing.verify(env, public)
        signed.add(signing.envelope_sha256(env))
    foreign = [sha for sha in by_sha if sha not in signed]
    if foreign:
        raise _bad(RECORDS, f"the keeper did not sign the record {foreign[0]} for this campaign",
                   "the record was made with the keeper's key but not by the keeper for this campaign; do not trust "
                   "it")
    missing = sorted(signed - set(by_sha))
    if missing:
        raise _bad(RECORDS, f"{len(missing)} record(s) the keeper signed for this campaign are missing from the "
                   f"campaign directory, first {missing[0]}", "run `gatedtrain campaign close <root>` again (a closed "
                   "campaign returns its stored report and fetches its records), then verify again; if they stay "
                   "missing, do not trust the report")


def _report(root: Path, public: Any, by_sha: dict[str, dict], cid: str, fp: str) -> tuple[dict, dict]:
    _refuse_links(root, REPORT)
    try:
        raw = (root / REPORT).read_bytes()
    except FileNotFoundError:
        raise Refused([Problem(CAMPAIGN_RULE, REPORT, "the campaign is not closed, so it has no report to verify",
                               "close it with `gatedtrain campaign close`, then verify")]) from None
    except OSError as exc:
        raise _bad(REPORT, f"the report cannot be read ({type(exc).__name__})") from None
    try:
        env = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise _bad(REPORT, "the report is not JSON") from None
    rep = signing.verify(env, public, kind="campaign_report")
    reports = [sha for sha, e in by_sha.items() if e["kind"] == "campaign_report"]
    if reports != [signing.envelope_sha256(env)]:
        raise _bad(RECORDS, "the records do not hold exactly one campaign report, the one in report.json")
    if rep.get("schema") != SCHEMA_CAMPAIGN_REPORT or rep.get("campaign_id") != cid or \
            rep.get("schema_version") not in CAMPAIGN_REPORT_VERSIONS:
        raise _bad(REPORT, "the report is not this campaign's report (or not a version this verifier reads)")
    if _dict(rep.get("keeper")).get("fingerprint") != fp:
        raise _bad(f"{REPORT}.keeper.fingerprint", "the report names another key than the anchor's")
    return env, rep


def _one(by_sha: dict[str, dict], kind: str, what: str) -> dict:
    found = [e["record"] for e in by_sha.values() if e["kind"] == kind]
    if len(found) != 1:
        raise _bad(RECORDS, f"the records hold {len(found)} {what}s; a campaign has exactly one")
    return found[0]


# ---- the exported ledgers ------------------------------------------------------------------------------------------

def _ledger(name: str, lg: Any, sealed_id: str, public: Any) -> list[dict]:
    """(e) One exported ledger: every attempt's envelopes verify and name it, the grants are the bids of the replayed
    wealth and the settles replay. Returns `[{attempt_id, j, ident, claim, grant, summary, settle, baseline_files,
    candidate_files}]` in ledger order."""
    field = f"ledgers.{name}"
    if not isinstance(lg, dict) or lg.get("sealed_id") != sealed_id or not isinstance(lg.get("attempts"), list):
        raise _bad(field, "the ledger is not the one of the set the campaign opened")
    out: list[dict] = []
    settles: list[dict] = []
    for i, a in enumerate(lg["attempts"], 1):
        where = f"{field}[{i - 1}]"
        envs = _dict(_dict(a).get("envelopes"))
        if set(envs) != set(_ATTEMPT_KINDS):
            raise _bad(where, "the attempt does not hold its claim, grant, gate summary and settle")
        recs = {k: signing.verify(envs[k], public, kind=kind) for k, kind in _ATTEMPT_KINDS.items()}
        ident = tuple(recs["claim"].get(k) for k in _IDENT)
        if ident[:3] != (a.get("attempt_id"), i, sealed_id) or \
                any(tuple(r.get(k) for k in _IDENT) != ident for r in recs.values()):
            raise _bad(where, "the attempt's envelopes do not all name this attempt, number and set")
        grant, settle, summary = recs["grant"], recs["settle"], recs["summary"]
        if grant.get("entry") != "grant" or settle.get("entry") != "settle":
            raise _bad(where, "the attempt's ledger entries are not a grant and a settle")
        wealth = ai.replay(settles)
        if grant.get("wealth_before") != wealth or not ai.can_bid(wealth) or grant.get("alpha") != ai.bid(wealth) or \
                not recs["claim"].get("alpha") == grant["alpha"] == settle.get("alpha") == summary.get("alpha"):
            raise Refused([Problem("AN-15", where, "the grant is not the bid of the replayed wealth",
                                   "the ledger was altered; do not trust the campaign report")])
        settles.append(settle)
        try:
            ai.replay(settles)
        except Refused as exc:
            raise Refused([Problem("AN-15", where, exc.problems[0].message, exc.problems[0].fix)]) from None
        if settle.get("passed") is not (summary.get("status") == gates.PASS) or \
                (summary.get("alpha_spent"), summary.get("alpha_earned"), summary.get("wealth_after")) != \
                (settle.get("cost"), settle.get("earned"), settle.get("wealth_after")):
            raise _bad(where, "the gate summary and the settle of the attempt disagree")
        out.append({"attempt_id": a["attempt_id"], "j": i, "owner": recs["claim"].get("owner"),
                    "project_id": recs["claim"].get("project_id"), "purpose": recs["claim"].get("purpose"),
                    "round": recs["claim"].get("round"), "claim": recs["claim"], "grant": grant, "summary": summary,
                    "settle": settle, "baseline_files": a.get("baseline_files"),
                    "candidate_files": a.get("candidate_files")})
    return out


def _numbers(row: dict, att: dict, where: str, *, passed: bool = True) -> None:
    """The report row's numbers are the attempt's settle's; `passed`: the row also states the passed bit (closing
    rows; a round row states its state instead)."""
    s = att["settle"]
    if (passed and "passed" not in row) or \
            (row.get("attempt_id"), row.get("alpha"), row.get("alpha_spent"), row.get("alpha_earned"),
             row.get("wealth_after"), row.get("passed", s["passed"])) != \
            (att["attempt_id"], s["alpha"], s["cost"], s["earned"], s["wealth_after"], s["passed"]):
        raise _bad(where, "the report's numbers are not those of the attempt's signed settle")


def _campaign_attempts(name: str, atts: list[dict], cid: str, max_rounds: int) -> None:
    owner = {"kind": "campaign", "id": cid}
    for a in atts:
        if a["owner"] != owner or a["project_id"] is not None or a["purpose"] not in ("round", "closing") or \
                (a["purpose"] == "closing") != (a["round"] is None):
            raise _bad(f"ledgers.{name}", f"attempt {a['j']} is not a test this campaign made (owner, purpose, round)")
    rounds_n = [a for a in atts if a["purpose"] == "round"]
    if len(rounds_n) > max_rounds or len(atts) - len(rounds_n) > 1 or len(atts) > max_rounds + 1:
        raise _bad(f"ledgers.{name}", f"the set was tested more often than the caps allow ({max_rounds} round tests "
                   "and one closing test)")
    closing = [a for a in atts if a["purpose"] == "closing"]
    if closing and atts[-1] is not closing[0]:
        raise _bad(f"ledgers.{name}", f"the set was tested after its closing test (attempt {closing[0]['j'] + 1})")


# ---- the registrations of the campaign's own tests -----------------------------------------------------------------

def _registrations(rep: dict, public: Any, cid: str) -> dict[str, dict]:
    out = {}
    for i, env in enumerate(_list(rep.get("registrations"))):
        rec = signing.verify(env, public, kind="registration")
        reg = rec.get("registration")
        if rec.get("campaign_id") != cid or not isinstance(reg, dict) or \
                rec.get("hash") != sha256_bytes(canonical_json(reg)):
            raise _bad(f"registrations[{i}]", "the registration is not one this campaign holds")
        out[rec["hash"]] = rec
    return out


def _check_registration(regs: dict[str, dict], att: dict, where: str, *, clause_type: str, margin: Any,
                        scorer: Any, direction: Any) -> str:
    claim = att["claim"]
    rec = regs.get(claim.get("registration_hash"))
    reg = _dict(_dict(rec).get("registration"))
    clause = _dict(reg.get("clause"))
    if rec is None or rec.get("sealed_id") != claim["sealed_id"] or \
            _dict(reg.get("eval_distribution")).get("item_set_hash") != claim["sealed_id"] or \
            _dict(reg.get("base_model")).get("model_ref_sha256") != claim.get("baseline_model_sha256") or \
            (clause.get("type"), clause.get("margin"), clause.get("metric"), clause.get("direction")) != \
            (clause_type, margin, scorer, direction):
        raise _bad(where, f"the test does not run under a {clause_type} registration of the campaign at its "
                   "confirmed margin and scorer")
    return claim["registration_hash"]


def _check_decoding(rep: dict, opened: Any, regs: dict[str, dict]) -> None:
    """(a) The decoding the report states (K-2): the deployment the campaign was opened with, if any, else the one
    the first round pinned (`pinned_by`); every campaign test ran under it; the report line and the `decoding` known
    limit are the texts recomputed from it."""
    dec = rep.get("decoding")
    dep = _dict(dec).get("deployment")
    shaped = dep is None or (isinstance(dep, dict) and set(dep) == {"sampler", "eval_seeds", "samples_per_item"} and
                             isinstance(dep["sampler"], dict) and isinstance(dep["eval_seeds"], list))
    pinned_by = "confirmation" if opened is not None else "first_round" if dep is not None else None
    limits = [x for x in _list(rep.get("known_limits")) if _dict(x).get("id") == "decoding"]
    try:
        stated = shaped and isinstance(dec, dict) and set(dec) == {"deployment", "pinned_by", "text"} and \
            dec["pinned_by"] == pinned_by and (opened is None or dep == opened) and \
            all(_deployment(_dict(r.get("registration"))) == dep for r in regs.values()) and \
            dec["text"] == texts.decoding_report_line(dep) and \
            limits == [{"id": "decoding", "text": texts.decoding_limit_text(dep)}]
    except (KeyError, TypeError, ValueError):            # a deployment the texts cannot be built from
        stated = False
    if not stated:
        raise _bad(f"{REPORT}.decoding", "the report's decoding is not the deployment the campaign's tests ran under, "
                   "with its estimand line and known limit")


# ---- the keeper mode (AN-14, AN-27 to AN-29; owner decisions D2, D3) ------------------------------------------------

def _check_mode(rep: dict, op: dict, attempts: list[dict], headline: str) -> tuple[str | None, tuple, str, bool]:
    """The report's mode, checked as `verify` checks a project report's (`verify_mode.report_mode`): a version 2
    report's signed `keeper_mode` must be a mode, agree with its guarantee text, and be neither stronger than the
    `keeper_mode` of any signed claim in its ledgers (S, C and every R) nor than its own `modes_seen`, which must not
    omit a weaker mode a claim states; a version 1 report states its mode by its text only. A version 2 report also
    repeats the policy the campaign opened with (`require_keeper_mode`) and, in same-user mode, its headline line
    ends with the qualifier (`HEADLINE_SUFFIX_SAME_USER`). Returns (the report's mode, the claims' modes as
    `verify_mode.receipt_modes` gives them, the campaign's policy, whether the report signs its mode)."""
    receipts = verify_mode.receipt_modes([{"kind": "claim", "record": a["claim"]} for a in attempts])
    signed = rep.get("schema_version") == CAMPAIGN_REPORT_SCHEMA_VERSION
    view = {"schema_version": REPORT_SCHEMA_VERSION if signed else None, "keeper_mode": rep.get("keeper_mode"),
            "sealed_guarantee": rep.get("sealed_guarantee"), "attempts": [], "modes_seen": rep.get("modes_seen")}
    mode = verify_mode.report_mode(REPORT, view, receipts)
    require = op.get("require_keeper_mode", modes.REQUIRE_ANY)
    if require not in modes.REQUIREMENTS:
        raise _bad("campaign_open.require_keeper_mode", "the campaign's requirement is not one of "
                   + ", ".join(modes.REQUIREMENTS))
    if signed:
        if rep.get("require_keeper_mode") != require:
            raise _bad(f"{REPORT}.require_keeper_mode", "the report's requirement is not the one the campaign was "
                       "opened with")
        line = texts.HEADLINE_TEXTS[headline] + (texts.HEADLINE_SUFFIX_SAME_USER if mode == modes.SAME_USER else "")
        if _list(rep.get("summary"))[-1:] != [line]:
            raise _bad(f"{REPORT}.summary", "the report's headline line does not carry the qualifier of its keeper "
                       "mode (or carries one its mode does not have)")
    return mode, receipts, require, signed


# ---- round projects ------------------------------------------------------------------------------------------------

def _inside(root: Path, path: Path) -> Path | None:
    """`path` (absolute, or relative to the campaign root) as a directory inside the root that no symlink below the
    root leads to, else None. Links above the root (a symlinked parent, macOS /tmp) are allowed: the root is resolved
    once and the path is taken relative to the root as given or as resolved."""
    root_abs, root_real = os.path.abspath(root), os.path.realpath(root)
    cand = os.path.abspath(path if path.is_absolute() else root / path)
    for base in (root_abs, root_real):
        if os.path.commonpath([base, cand]) == base and cand != base:
            rel = os.path.relpath(cand, base)
            break
    else:
        return None
    want = os.path.join(root_real, rel)
    return Path(want) if os.path.realpath(cand) == want else None


def _project_dirs(root: Path) -> dict[str, Path]:
    """`{project_id: directory}` of the bound projects under the campaign root: its subdirectories and the paths
    `projects.json` names (hints: each is taken only inside the root, without a symlink below it, and only by its own
    binding's project id; anything else is not found)."""
    candidates = [Path(x) for x in read_projects(root).values()]
    try:
        candidates += sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    except OSError:
        pass
    out: dict[str, Path] = {}
    for hint in candidates:
        try:                     # a hint is never trusted: outside the root, a link, an unreadable directory
            path = _inside(root, hint)
            if path is None or not (path / KEEPER_BINDING).is_file():
                continue
            binding = load_binding(Project.load(path))
        except (Refused, OSError, ValueError, UnicodeError):
            continue
        if binding is not None:
            out.setdefault(binding.project_id, path)
    return out


def _round_result_file(path: Path) -> dict | None:
    for f in sorted((path / "stages").glob("*/report.json")) if (path / "stages").is_dir() else []:
        try:
            doc = json.loads(f.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            continue
        if isinstance(doc, dict) and doc.get("schema") == SCHEMA_ROUND_RESULT:
            return doc
    return None


# ---- the campaign --------------------------------------------------------------------------------------------------

def verify_campaign(root: Path, *, keeper: Path | None, fingerprint: str | None) -> dict:
    """`{anchor, fingerprint, same_user, root_docker, campaign_id, checked, headline, regression_guard, rounds,
    projects_verified, projects_not_found, report_guarantees, gpu}` and the mode fields `verify_project` gives
    (`keeper_mode`, `effective_mode`, `mode_basis`, `mode_sources` with `round_projects`, `mode_unknown`,
    `receipt_modes`, `mode_note`, `require_keeper_mode`) for a closed campaign whose records pass every check of the
    module docstring; refused otherwise (AN-14, AN-15; AN-28 for a campaign whose policy the evidence does not meet;
    AN-29 for a keeper whose claim the kernel contradicts; AN-36 before the close)."""
    root = Path(root).absolute()
    trust = CampaignTrust(root)                    # the binding and the key copy agree, or AN-14
    cid = trust.campaign_id
    kind, fp, public, same_user, root_docker, evidence = _anchor(trust, keeper, fingerprint)
    by_sha = _records(root, public, cid)
    _, rep = _report(root, public, by_sha, cid, fp)            # a campaign that is not closed is refused first
    if kind == "keeper":
        _keeper_list(keeper, cid, public, by_sha)
    checked = len(by_sha)

    # (a) the report repeats the signed open and confirmation
    op = _one(by_sha, "campaign_open", "campaign open")
    conf = _one(by_sha, "campaign_confirmation", "campaign confirmation")
    start = op.get("start_files")
    s_id, c_id = op.get("target_sealed_id"), op.get("closing_sealed_id")
    target = _dict(conf.get("target"))
    if (conf.get("claim"), conf.get("caps"), conf.get("start_files"), target.get("s_sealed_id"),
            target.get("c_sealed_id"), conf.get("deployment")) != (op.get("claim"), op.get("caps"), start, s_id, c_id,
                                                                   op.get("deployment")):
        raise _bad("campaign_confirmation", "the confirmation is not of the campaign that was opened")
    claim, caps = _dict(op.get("claim")), _dict(op.get("caps"))
    if (rep.get("claim"), rep.get("caps"), rep.get("round_mde"), rep.get("accept_inconclusive"),
            _dict(rep.get("model_0")).get("files")) != (op.get("claim"), op.get("caps"), op.get("round_mde"),
                                                        op.get("accept_inconclusive"), start):
        raise _bad(REPORT, "the report's claim, caps or start files are not the ones the campaign opened with")
    max_rounds, max_fails = caps.get("max_rounds"), caps.get("max_consecutive_fails")
    if not (isinstance(max_rounds, int) and isinstance(max_fails, int) and 1 <= max_rounds <= HARD_CEILING
            and 1 <= max_fails <= max_rounds):
        raise _bad("campaign_open.caps", f"the caps are not within 1..{HARD_CEILING} rounds")
    waived = conf.get("regression") == "waived"
    sets = [] if waived else _list(conf.get("regression"))
    ledgers = _dict(rep.get("ledgers"))
    if waived != (rep.get("regression_guard") == "waived") or \
            (waived and (_list(ledgers.get("regression")) or _list(rep.get("summary"))[:1] != [REGRESSION_WAIVED])):
        raise _bad(f"{REPORT}.regression_guard", "the report does not state the confirmed regression guard")
    r_ledgers = _list(ledgers.get("regression"))
    if [(_dict(x).get("name"), _dict(x).get("sealed_id"), _dict(x).get("margin")) for x in r_ledgers] != \
            [(_dict(x).get("name"), _dict(x).get("sealed_id"), _dict(x).get("margin")) for x in sets]:
        raise _bad(f"{REPORT}.ledgers.regression", "the report's regression sets are not the confirmed ones")

    # (e) every ledger verifies and replays
    s_atts = _ledger("s", ledgers.get("s"), s_id, public)
    c_atts = _ledger("c", ledgers.get("c"), c_id, public)
    r_atts = {x["name"]: _ledger(f"regression.{x['name']}", lg, x["sealed_id"], public)
              for x, lg in zip(sets, r_ledgers)}
    checked += 4 * (len(s_atts) + len(c_atts) + sum(len(v) for v in r_atts.values()))
    for a in s_atts:
        if a["owner"] is not None or a["purpose"] is not None or a["round"] is not None or \
                not isinstance(a["project_id"], str):
            raise _bad("ledgers.s", f"attempt {a['j']} on the round set is not a round project's")
    if any(a["purpose"] != "closing" for a in c_atts) or len(c_atts) > 1:
        raise _bad("ledgers.c", "the closing set was tested by a round or more than once")
    _campaign_attempts("c", c_atts, cid, max_rounds)
    for name, atts in r_atts.items():
        _campaign_attempts(f"regression.{name}", atts, cid, max_rounds)
    regs = _registrations(rep, public, cid)
    checked += len(regs)

    # (c) approvals, opens and the report's rounds
    approvals: dict[int, str] = {}
    opens: dict[int, dict] = {}
    for sha, env in by_sha.items():
        rec = env["record"]
        if env["kind"] != "round_open":
            continue
        n, step = rec.get("round"), rec.get("step")
        book = approvals if step == "approval" else opens if step == "open" else None
        if book is None or not isinstance(n, int) or n in book:
            raise _bad(RECORDS, f"round {n} has more than one {step} or an unknown step")
        book[n] = sha if step == "approval" else rec
    rows = _list(rep.get("rounds"))
    if sorted(opens) != list(range(1, len(opens) + 1)) or [_dict(r).get("round") for r in rows] != sorted(opens):
        raise _bad(f"{REPORT}.rounds", "the report's rounds are not the rounds the campaign opened")
    for n, o in opens.items():
        if approvals.get(n) is None or o.get("approval_sha256") != approvals[n]:
            raise _bad(RECORDS, f"round {n} was not opened with the person's approval of round {n}")
    s_by_id = {a["attempt_id"]: a for a in s_atts}
    used: set[str] = set()
    for r in rows:
        n = r["round"]
        if (r.get("project_id"), r.get("start_files")) != (opens[n].get("project_id"), opens[n].get("start_files")) \
                or r.get("state") not in _ROUND_STATES or r.get("reason") not in ROUND_REASONS:
            raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n} is not the round the campaign opened")
        att = s_by_id.get(r.get("attempt_id")) if r.get("attempt_id") is not None else None
        if r.get("attempt_id") is not None and (att is None or att["project_id"] != r["project_id"]):
            raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n} names no attempt of its project on the round set")
        if att is None and r.get("state") != "abandoned":
            raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n} was not abandoned but holds no attempt")
        if att is not None:
            _numbers(r, att, f"{REPORT}.rounds[{n - 1}]", passed=False)
            if (r["state"] == "passed") is not att["settle"]["passed"] or \
                    r.get("candidate_files") != att["candidate_files"]:
                raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n}'s state or candidate is not its attempt's")
            used.add(att["attempt_id"])
    if used != set(s_by_id):
        raise _bad("ledgers.s", "an attempt on the round set belongs to no round the campaign opened (one sealed "
                   "attempt per enrolled project)")

    # (e) regression tests bound to rounds by their signed round and purpose; (d) the chain
    head = start
    for r in rows:
        n = r["round"]
        att = s_by_id.get(r.get("attempt_id"))
        if opens[n].get("start_files") != head or (att is not None and att["baseline_files"] != head):
            raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n} did not start from the chain head after the rounds "
                       "before it (the start files, or the last accepted round's candidate)")
        passed = att is not None and att["settle"]["passed"] is True
        checked_r = passed and not waived and r["reason"] != "regression_not_checked"
        held = True
        for x in sets:
            tests = [a for a in r_atts[x["name"]] if a["purpose"] == "round" and a["round"] == n]
            where = f"ledgers.regression.{x['name']}"
            if not checked_r:
                if tests:
                    raise _bad(where, f"round {n} was not checked against the set but the set holds a test for it")
                continue
            if not tests:
                # the keeper tests no set whose ledger cannot bid (the round counts as not held, nothing spent): only
                # when the set's own ledger, replayed up to this round's check, could not fund a test
                before = ai.replay([a["settle"] for a in r_atts[x["name"]]
                                    if a["purpose"] == "round" and a["round"] < n])
                if ai.can_bid(before):
                    raise _bad(where, f"round {n} passed its round test, but the set holds no test for it although "
                               "its ledger could fund one")
                held = False
                continue
            if len(tests) != 1:
                raise _bad(where, f"round {n} passed its round test, but the set holds {len(tests)} tests for "
                           "it (exactly one expected)")
            t = tests[0]
            if t["baseline_files"] != start or t["candidate_files"] != att["candidate_files"]:
                raise _bad(where, f"round {n}'s test of the set does not compare the round's candidate with the "
                           "start model by file hash")
            _check_registration(regs, t, where, clause_type="non_inferiority", margin=x.get("margin"),
                                scorer=x.get("scorer"), direction=x.get("direction"))
            held = held and t["settle"]["passed"] is True
        if r["reason"] == "regression_not_checked" and (not passed or waived or r.get("accepted")):
            raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n} names an abandoned regression check it cannot have")
        accepted = passed and (waived or (checked_r and held))
        if r.get("accepted") is not accepted or (r["reason"] == "accepted") is not accepted:
            raise _bad(f"{REPORT}.rounds[{n - 1}]", f"round {n}'s accepted bit is not what its signed tests give")
        if accepted:
            head = att["candidate_files"]
    stray = [(name, a["round"]) for name, atts in r_atts.items() for a in atts
             if a["purpose"] == "round" and a["round"] not in opens]
    if stray:
        raise _bad(f"ledgers.regression.{stray[0][0]}", f"the set holds a test for round {stray[0][1]}, which the "
                   "campaign did not open")

    # (f) caps at each round's open
    settled, fails = 0, 0
    for r in rows:
        where = f"{REPORT}.rounds[{r['round'] - 1}]"
        if settled >= min(max_rounds, HARD_CEILING):
            raise _bad(where, f"round {r['round']} was opened past max_rounds ({settled} round(s) submitted before "
                       f"it, cap {min(max_rounds, HARD_CEILING)})")
        if fails >= max_fails:
            raise _bad(where, f"round {r['round']} was opened past max_consecutive_fails ({fails} round(s) in a row "
                       f"not accepted before it, cap {max_fails})")
        if r["state"] != "abandoned":
            settled += 1
            fails = 0 if r["accepted"] else fails + 1

    # (d), (f) the close: C once, from the start files to the last head; R closing tests likewise
    any_accepted = any(r["accepted"] for r in rows)
    closing = _dict(rep.get("closing"))
    c_row = closing.get("c")
    final = rep.get("final")
    skipped = rep.get("closing_test")
    if skipped is not None and (not isinstance(skipped, dict) or set(skipped) != {"run", "skipped_by", "reason"} or
                                skipped["run"] is not False or skipped["skipped_by"] != "person" or
                                skipped["reason"] not in CLOSING_SKIP_REASONS or not any_accepted):
        raise _bad(f"{REPORT}.closing_test", "the report's closing_test is not a close without its closing test "
                   "after an accepted round")
    if skipped is not None:
        # the person closed without the closing test: no regression closing row; a closing test a stopped close made
        # stays in the ledgers and is checked below like any other, and C's, when it ran, is shown as `closing.c`
        if (c_row is not None) != bool(c_atts) or _list(closing.get("regression")) or \
                _dict(final).get("files") != head:
            raise _bad(f"{REPORT}.closing", "a close without its closing test states other closing rows than the "
                       "closing test on C a stopped close made, or another final model than the chain head")
        for c in c_atts:
            if c["baseline_files"] != start or c["candidate_files"] != head:
                raise _bad("ledgers.c", "the closing test does not compare the chain head with the start files")
            _check_registration(regs, c, "ledgers.c", clause_type="superiority", margin=claim.get("closing_margin"),
                                scorer=claim.get("scorer"), direction=claim.get("direction"))
            _numbers(_dict(c_row), c, f"{REPORT}.closing.c")
            if _dict(c_row).get("sealed_id") != c_id:
                raise _bad(f"{REPORT}.closing.c", "the closing row is not the closing set's")
    elif not any_accepted:
        if c_atts or final is not None or c_row is not None or _list(closing.get("regression")) or \
                any(a["purpose"] == "closing" for atts in r_atts.values() for a in atts):
            raise _bad("ledgers.c", "no round was accepted, yet a closing test ran")
    else:
        if len(c_atts) != 1 or _dict(final).get("files") != head:
            raise _bad("ledgers.c", "a round was accepted, but the closing set does not hold one closing test of the "
                       "last accepted round's candidate")
        c = c_atts[0]
        if c["baseline_files"] != start:
            raise _bad("ledgers.c", "the closing test's baseline is not the campaign's start files (model_0)")
        if c["candidate_files"] != head:
            raise _bad("ledgers.c", "the closing test's candidate is not the chain head")
        _check_registration(regs, c, "ledgers.c", clause_type="superiority", margin=claim.get("closing_margin"),
                            scorer=claim.get("scorer"), direction=claim.get("direction"))
        _numbers(_dict(c_row), c, f"{REPORT}.closing.c")
        if _dict(c_row).get("sealed_id") != c_id:
            raise _bad(f"{REPORT}.closing.c", "the closing row is not the closing set's")
        for a in s_atts:
            if str(a["claim"].get("utc")) > str(c["claim"].get("utc")):
                raise _bad("ledgers.s", f"attempt {a['j']} on the round set came after the closing test")
    r_rows = _list(closing.get("regression"))
    if any_accepted and skipped is None and not waived and \
            [_dict(x).get("name") for x in r_rows] != [x["name"] for x in sets]:
        raise _bad(f"{REPORT}.closing.regression", "the report's closing rows are not the regression sets")
    not_tested = False
    all_held = True
    for x in sets if skipped is not None else []:       # closing tests a stopped close made: checked, not shown
        for t in [a for a in r_atts[x["name"]] if a["purpose"] == "closing"]:
            if t["baseline_files"] != start or t["candidate_files"] != head:
                raise _bad(f"ledgers.regression.{x['name']}", "the set's closing test does not compare the final "
                           "model with the start files")
            _check_registration(regs, t, f"ledgers.regression.{x['name']}", clause_type="non_inferiority",
                                margin=x.get("margin"), scorer=x.get("scorer"), direction=x.get("direction"))
    for x, row in zip(sets, r_rows if any_accepted and skipped is None else []):
        tests = [a for a in r_atts[x["name"]] if a["purpose"] == "closing"]
        where = f"ledgers.regression.{x['name']}"
        if not tests:
            before = ai.replay([a["settle"] for a in r_atts[x["name"]]])
            if ai.can_bid(before) or _dict(row).get("tested") is not False:
                raise _bad(where, "the set has no closing test although its ledger could fund one")
            not_tested = True
            continue
        t = tests[0]
        if t["baseline_files"] != start or t["candidate_files"] != head:
            raise _bad(where, "the set's closing test does not compare the final model with the start files")
        _check_registration(regs, t, where, clause_type="non_inferiority", margin=x.get("margin"),
                            scorer=x.get("scorer"), direction=x.get("direction"))
        _numbers(_dict(row), t, f"{REPORT}.closing.regression")
        if _dict(row).get("held") is not t["settle"]["passed"]:
            raise _bad(f"{REPORT}.closing.regression", "the report's held bit is not the closing test's")
        all_held = all_held and t["settle"]["passed"] is True
    used_regs = {a["claim"]["registration_hash"] for atts in [c_atts, *r_atts.values()] for a in atts}
    if used_regs != set(regs):
        raise _bad(f"{REPORT}.registrations", "the report's registrations are not those of the campaign's tests")
    headline = "no_gain_found" if not any_accepted else "closing_test_not_run" if skipped is not None else \
        "closing_test_not_passed" if not \
        c_atts[0]["settle"]["passed"] else "regression_guard_not_completed" if not_tested else \
        "regression_not_held" if not all_held else "PASS"
    if rep.get("headline") != headline:
        raise _bad(f"{REPORT}.headline", f"the headline is not what the signed tests give ({headline})")
    _check_decoding(rep, op.get("deployment"), regs)
    report_mode, receipts, require, signed_mode = _check_mode(rep, op, [*s_atts, *c_atts, *(
        a for atts in r_atts.values() for a in atts)], headline)

    # (f) nothing after the close; round results bound to their rounds
    rep_utc = str(rep.get("utc"))
    every = [a for atts in [s_atts, c_atts, *r_atts.values()] for a in atts]
    if any(str(a["claim"].get("utc")) > rep_utc for a in every) or \
            any(str(e["record"].get("utc")) > rep_utc for e in by_sha.values() if "utc" in e["record"]):
        raise _bad(RECORDS, "a record or attempt was signed after the campaign's report")
    rows_by_n = {r["round"]: r for r in rows}
    latest: dict[int, str] = {}
    for sha, env in by_sha.items():
        if env["kind"] != "round_result":
            continue
        rr = env["record"]
        r = rows_by_n.get(rr["round"])
        att = s_by_id.get(_dict(r).get("attempt_id"))
        if att is None or (rr["alpha_spent"], rr["alpha_earned"], rr["wealth_after"]) != \
                (att["settle"]["cost"], att["settle"]["earned"], att["settle"]["wealth_after"]) or \
                (rr["accepted"] is True and att["settle"]["passed"] is not True) or \
                str(rr["utc"]) < str(att["settle"].get("utc")):
            raise _bad(RECORDS, f"a round result of round {rr['round']} is not the result of that round's settle "
                       "(another campaign's, or older than the settle)")
        latest[rr["round"]] = sha
    for n, sha in latest.items():
        if by_sha[sha]["record"]["accepted"] is not rows_by_n[n]["accepted"]:
            raise _bad(RECORDS, f"round {n}'s latest round result does not say what the report says")

    # (c) the round projects
    dirs = _project_dirs(root)
    verified, not_found, guarantees = [], [], [rep.get("sealed_guarantee")]
    round_modes: list[str | None] = []
    round_warnings: list[dict] = []                     # each round project's own `verify` warnings (terse, no sets)
    requirements = [require]
    for r in rows:
        n = r["round"]
        path = dirs.get(r["project_id"])
        if path is None:
            if r.get("attempt_id") is not None:
                not_found.append(n)
            continue
        try:
            out = verify_project(path, keeper=keeper, fingerprint=fingerprint)
        except Refused as exc:
            raise Refused([Problem(p.rule, f"round {n} project: {p.field}", p.message, p.fix)
                           for p in exc.problems]) from None
        if out["fingerprint"] != fp:
            raise _bad(f"round {n} project", "the round project is bound to another key than the campaign's")
        doc = _round_result_file(path)
        if doc is not None and (doc.get("envelope_sha256") != latest.get(n) or doc.get("round") != n):
            raise _bad(f"round {n} project", f"the project's round result is not the campaign's latest round "
                       f"result of round {n}")
        guarantees += out["report_guarantees"]
        round_modes.append(out.get("effective_mode"))        # each round project's own evidence (D3)
        requirements.append(out.get("require_keeper_mode"))
        if report_warnings(out):
            round_warnings.append({"round": n, "warnings": report_warnings(out)})
        checked += out["checked"]
        verified.append(n)

    gpu = _dict(rep.get("gpu"))
    keeper_gpu = _dict(gpu.get("keeper"))
    driver = gpu.get("driver_reported")
    if gpu.get("keeper_gpu_hours") != keeper_gpu.get("gpu_seconds", 0) / 3600.0 or \
            (driver is not None and (_dict(driver).get("label") != DRIVER_REPORTED or _dict(driver).get(
                "gpu_seconds") != sum(_dict(x).get("gpu_seconds", 0) for x in _list(_dict(driver).get("rounds"))))):
        raise _bad(f"{REPORT}.gpu", "the report's GPU hours are not labelled or do not add up")
    # the mode (AN-27): the weakest of the keeper's attested claim, the report's mode, every round project's and every
    # signed claim's; then the campaign's policy, and any round project's, whatever `--accept-mode` says (AN-28)
    now = verify_mode.effective(evidence["effective"], [report_mode, *round_modes], receipts[0])
    whose = "the campaign" if requirements[0] == modes.SEPARATE_USER else "a round project's registration"
    require = modes.SEPARATE_USER if modes.SEPARATE_USER in requirements else modes.REQUIRE_ANY
    verify_mode.check_policy(require, now, whose)
    mode_out = {"keeper_mode": now, "effective_mode": now,
                "mode_basis": mode_basis(now, anchor=kind, attested=evidence["attested"], receipt_modes=receipts[0],
                                         signed_report_mode=signed_mode, report_modes=[report_mode, *round_modes]),
                "mode_sources": {**verify_mode.sources(evidence["claim"], evidence["attested"], [report_mode],
                                                       receipts[0]), "round_projects": round_modes},
                "mode_unknown": now is None, "receipt_modes": receipts[0], "mode_note": evidence.get("note"),
                "require_keeper_mode": require}
    return {"anchor": kind, "fingerprint": fp, "same_user": same_user, "root_docker": root_docker, **mode_out,
            "campaign_id": cid, "checked": checked, "headline": headline,
            "regression_guard": "waived" if waived else "checked", "rounds": len(rows),
            "projects_verified": verified, "projects_not_found": not_found, "report_guarantees": guarantees,
            "round_warnings": round_warnings,
            "gpu": {"keeper": {"label": GPU_KEEPER, "gpu_hours": gpu.get("keeper_gpu_hours"),
                               "source": "the keeper's signed gate records"},
                    "driver_reported": None if driver is None else {
                        "label": DRIVER_REPORTED, "gpu_hours": _dict(driver).get("gpu_hours"),
                        "source": "the driver's own numbers (cooperative, not checked by the keeper)"},
                    "budget_gpu_hours": gpu.get("budget_gpu_hours")}}


def campaign_warnings(out: dict) -> list[str]:
    """The warnings `campaign verify` prints for a verified campaign: the anchor's limits (as `gatedtrain verify`),
    the guarantees and modes the reports and records state (`report_warnings`), the rounds whose project was not
    found, the waived regression guard, and (AN-27) without the keeper as the anchor, that the mode is as stated by
    the holder of the key (`MODE_STATED_NOTE`); then one line per round whose project's own `verify` warnings
    (`round_warnings`) hold one that the lines before do not state."""
    warnings: list[str] = []
    if out["anchor"] == "none":
        warnings += [CONSISTENCY_ONLY, CAMPAIGN_OFFLINE_LIMIT]
    elif out["anchor"] == "keeper" and out["same_user"]:
        warnings.append(SAME_USER_KEEPER)
    elif out["anchor"] == "keeper" and out["root_docker"]:
        warnings.append(ROOT_DOCKER_KEEPER)
    elif out["anchor"] == "fingerprint":
        warnings.append(CAMPAIGN_OFFLINE_LIMIT)
    if out["projects_verified"] and out["anchor"] != "keeper":    # the round projects' own offline limits
        warnings += [OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT]
    warnings += report_warnings(out)
    if out["projects_not_found"]:
        warnings.append(f"{ROUND_PROJECT_NOT_FOUND}: round(s) {', '.join(map(str, out['projects_not_found']))}")
    if out["regression_guard"] == "waived":
        warnings.append(REGRESSION_WAIVED)
    if out["anchor"] != "keeper" and out.get("effective_mode") is not None:
        warnings.append(texts.MODE_STATED_NOTE)
    for r in out.get("round_warnings") or []:          # a round project's own warnings the lines above do not state
        extra = [w for w in r["warnings"] if w not in warnings]
        if extra:
            warnings.append(f"round {r['round']} project: " + "; ".join(extra))
    return warnings


def campaign_exit_ok(out: dict) -> bool:
    """True when the campaign is verified against an anchor with nothing left unverified: a keeper that is no
    anchor (same user, rootful daemon), no anchor, an effective mode that is not separate-user (same-user from any
    source, a round project's own evidence included, or unknown; only `--accept-mode` accepts it), a report stating
    another guarantee or a round project not found makes the exit 1. The waived regression guard is stated, not a
    failure of the verification."""
    if out["anchor"] == "none" or (out["anchor"] == "keeper" and (out["same_user"] or out["root_docker"])):
        return False
    if out.get("effective_mode") != modes.SEPARATE_USER:
        return False
    return not report_warnings(out) and not out["projects_not_found"] and not out.get("round_warnings")


def campaign_accepted_weaker(out: dict, accept: str | None) -> bool:
    """`--accept-mode same-user` for a campaign (D3), as for a project (`verify_mode.accepted_weaker`): exactly a
    same-user result, and nothing else unverified (every submitted round's project found and verified, no round
    project whose mode is unknown)."""
    unknown = any(MODE_UNKNOWN in r["warnings"] for r in out.get("round_warnings") or [])
    return not out["projects_not_found"] and not unknown and verify_mode.accepted_weaker(out, accept)
