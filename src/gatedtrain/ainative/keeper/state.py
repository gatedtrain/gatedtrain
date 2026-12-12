"""The keeper's persistent state: projects, intake and sealed sets, metric confirmations and signed registrations
(AN-12, AN-14, AN-16, AN-17, AN-18; design 05 §18.9).

`KeeperState(state_dir)` owns the state directory for the life of the keeper: it holds an exclusive `fcntl.flock` on
`<state>/lock` (a second keeper on one state directory is refused, AN-12) and creates the Ed25519 signing key
`<state>/keeper.key` on first start. Every method takes the project id (`sha256:` of the canonical project document,
computed by the driver).

Layout under the state directory (every file mode 0600, every directory 0700, never written through a link):

- `intakes/<data hex>.json`: one per data file taken in; the commit point of an intake. Holds the training rows, the
  sealed summary and power bodies, the first project that took it in, the sorted input hashes of the sealed rows and
  of the rows released as training. A campaign's target file (`campaign_open`) also names its closing set C as
  `closing_sealed_id` (S is `sealed_id`, both sets' inputs count as sealed) and the first project is the campaign id;
  a campaign's regression file is an intake record of its own whose first project is the campaign id.
- `campaigns/<hex>/`: the campaign document, its rounds and records (`campaigns.CampaignStore`, design section 5.2);
  `campaigns/<hex>/registrations/<hash hex>.json`: the campaign's own registrations (a regression set's
  non-inferiority test, `campaign_check_regression`) with their envelopes. A round's document notes its regression
  check as `regression` `{held, attempts, round_result_sha256}` once the check finished.
  `campaigns/<hex>/mode_seen.json`: each keeper mode (AN-27) an op on the campaign was served in, with the first time
  and the key fingerprint, appended once per mode and never removed (`_record_campaign_mode`; written once the
  campaign document exists, never for a closed campaign). `campaigns/<hex>/models/<name>.json`: the model records the
  keeper kept at `evaluate` for the campaign's own tests (`_keep_round_models`: `model_0`, the start model, and
  `round-<n>`, each round's candidate), which every regression and closing test runs on.
  `campaigns/<hex>/report.json`: the signed campaign report (`campaign_close`), the commit point of the close; its
  sets are closed before it is written, and a start finishes a close that stopped after it (status `closed`, the
  report in the campaign's records). From the first closing test on, the campaign's status is `closing`: no round
  opens or is evaluated, no regression check runs.
  A campaign's data (target or regression) are taken in only by a project enrolled for one of its rounds, and only
  such a project is evaluated on its set S: one sealed attempt per round project, its baseline's files equal to the
  chain head (round 1: the start files), its registration under the campaign's confirmation (AN-8, AN-16, AN-18).
- `sets/<sealed hex>/items.json`: the sealed items (canonical JSON; the file's sha256 is the sealed set id);
  `sets/<sealed hex>/closed`: present once a report closed the set;
  `sets/<sealed hex>/root_docker_seen.json`: written once, at the first check on the set that found rootful access
  by the owner (AN-21: first time and reasons); from then on the set's guarantee is the downgraded text;
  `sets/<sealed hex>/mode_seen.json`: each keeper mode (AN-27) a request on the set was served in, with the first time
  and the key fingerprint, appended once per mode and never removed (a closed set is left as it is): the set's mode is
  the weakest ever recorded, so a set only ever gets weaker;
  `sets/<sealed hex>/attempts/<j>.json`: sealed attempt j on the set (from any project): its claim and ledger `grant`
  envelopes, and once settled its gate record, gate summary and ledger `settle` envelopes. The attempt files are the
  set's alpha-investing ledger; the grant is committed (this file written) before anything is scored. An attempt of a
  project names it as `project_id`; a campaign's own test of a regression set names `owner` `{kind: campaign,
  id}`, `purpose` (`round` or `closing`) and `round` instead, in the attempt and in every envelope it holds, and its
  envelopes are appended to no records file (no project holds them; a set's own result is never shown, design
  section 5.5). Such an attempt still open when the keeper starts is settled as not passed (MISSING);
  `sets/<sealed hex>/baseline/<key hex>.json`: the baseline's per-item records, scored once per set and key
  (baseline sha256, sampler, eval_seeds, evaluator entry; for a campaign round the baseline's sorted file-hash set
  in place of its sha256, so a new reference to the same files hits the cache, and the attempt also records
  `baseline_files` and `candidate_files`); `sets/<sealed hex>/records/<j>.json`: the candidate's
  per-item records of attempt j. Per-item records and gate records never leave the keeper.
- `projects/<project hex>/project.json`: the project (opened time, its data and sealed set, the latest registration,
  its sealed attempts; `enrolment` `{campaign_id, round}` once `campaign_round_open` enrolled it);
  `projects/<project hex>/registrations/<hash hex>.json`: each registration with its envelope;
  `projects/<project hex>/records.jsonl`: every envelope the keeper signed for the project and showed its driver, in
  order (not the gate records); `projects/<project hex>/report.json`: the project's signed report;
  `projects/<project hex>/round_result.json`: an enrolled round project's latest signed round result, in place of a
  report (it never closes a set).
- `models/<attempt hex>/<arm>/`: the keeper's copy of an arm's model files (AN-13), made before the grant under a fresh
  random hex per `evaluate` call; the generator runs only the copy. Removed once the arm is scored, on every other
  exit of `evaluate`, and (any leftover) when the keeper starts.
- `run/<hex>/`: one inference container's items, sampler and output directory (`inference.KeeperInference`), removed
  with the container on every path and (any leftover) when the keeper starts.

Files are written by temp file plus rename, except `records.jsonl`, which is append-only: one `O_APPEND | O_NOFOLLOW`
write per line, as step 1's ledger (a torn last line from a crash is dropped at the next start, before any append).

Item-level seal tracking (AN-16): an item is the sha256 of its
canonical `input`. A data file whose sha256 was taken in before reuses its sealed set (refused once a report closed
it); any other data holding an input that was ever sealed is refused, naming a count only; an input released as
training is forced into the training part of every later split, so it is never sealed.

No response, record or refusal holds a sealed input or label; an exception from scorer code is counted, never shown.

Attempts (AN-8, AN-9, AN-10, AN-15; spec §5.4): `evaluate` settles the set's open attempt, checks, grants alpha_j
(Foster-Stine, `alpha_investing`), commits and signs the claim, and only then scores (an exception while scoring,
a refusal or not, settles the attempt as not passed and returns the spend's envelopes in `RefusedAfterSpend`, naming
the exception class only); `gate` decides at alpha_j once
and settles the ledger; `report` builds and signs `report.json` (`schema_version` 2) from keeper records and closes
the set. For a project enrolled in a campaign round (design section 5.2 change 2, 5.5) the project never gets a gate
summary (no status, so FAIL and INCONCLUSIVE look the same): `gate` returns the ledger settle and the round number,
an evaluation that fails after the grant returns no summary, and `report` signs a `round_result`
(`ROUND_RESULT_KEYS`), stores it as `round_result.json`, appends it to the project's and the campaign's records and
leaves the set open. The round's `round_open` envelope (it names the project) is also appended to the project's
records at enrolment, so the project holds its round signed for it. An attempt still open at a restart is gated
normally when its per-item records were stored, else it settles
as not passed (MISSING); either happens on the next `evaluate`, `gate` or `report` on the set.
At start, envelopes an attempt file, report or round result holds but `records.jsonl` lacks (a crash between the two
writes) are appended again (an enrolled project's gate summary never is); only a stored report closes a set.

Batch generators (AN-25, AN-8, revision 25): when the registered generator is a scenario pack's batch generator,
each arm runs in the keeper's inference container (`inference`, a `KeeperInference`) on the keeper's copy of its
model files. Before the grant, a keeper without an inference container or an arm that lists no model files is
refused (AN-8), and `inference.ready` runs after the copies, last before the grant (image, daemon, script, time
bound, GPU wait). A container that fails after the grant is a crash (AN-9): the attempt settles as not passed. Each
container run is noted in the attempt as `inference` (arm, image ID, seconds, GPU seconds, exit code), crashed ones
too, and signed in its gate record; `report` sums the project's runs into `compute.keeper` and states the driver's
optional `compute` totals as `compute.backend`, marked as the driver's (AN-10).

Rootful-access detection (AN-21): `root_docker` is called at intake, sealed summary, evaluate,
gate and report on a set (and `hello` passes its own result); a positive result is a fact about the host, so it is
recorded once on every sealed set not yet closed, whichever set the op touched (a closed set and an existing record
are never changed). The intake summary, the report and `hello` for every project on such a set state the downgraded
guarantee from then on, also after the access ended. Without `root_docker` (tests that construct the state in
process) nothing is detected.
"""

from __future__ import annotations

import errno
import fcntl
import json
import math
import os
import pwd
import re
import secrets
import shutil
import stat
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ...canonical import canonical_json, sha256_bytes
from ... import gates, imagelock
from ...errors import Problem, Refused
from ...registration import check_contents, check_deployment, is_greedy, is_multi, resolved_evaluator_hash
# The largest GPU budget or estimate a campaign takes: 0.7.1's ceiling for the host file's `gpu_cap_h` (more than one
# 8-GPU node can burn in a year), so a campaign budget above it bounds nothing; a larger value is refused (AN-37).
from ...ext.launch import MAX_GPU_CAP_H
from .. import (alpha_investing as ai, guards, image_provenance, report4, samplerkinds, scorers, sealed_eval, signing,
                trainingref)
from ..campaign_rules import (DEFAULT_MAX_CONSECUTIVE_FAILS, DEFAULT_MAX_ROUNDS, HARD_CEILING, RULE as CAMPAIGN_RULE,
                              MAX_FILE_NAME_CHARS, Caps, admit_round, plain_file_name, r_can_fund)
from ..batch import BatchGenerator, BatchRunner
from ..alpha_investing import PLANNING_ALPHA
from ..project import _utc_now, _write_atomic
from ..limits import MAX_DATA_TEXT
from ..trust_stages import (KEEPER_SIGNED_BY, MAX_DATA_BYTES, MAX_MARGIN, SCHEMA_POWER, SCHEMA_REPORT,
                            SCHEMA_SEALED_SUMMARY, _registration, clause_plan, custom_kind, registered_base, registered_generator,
                            sampler_schema_sha256, scenario_batch_generators, scenario_generators, scenario_pack_of, scenario_smoke_items,
                            scenario_guard_declarations, scenario_label_policies, scenario_sampler_schemas, scenario_scorers,
                            scenario_training_declarations)
from . import envcheck, modes, texts
from . import protocol
from .protocol import RefusedAfterSpend

KEY_FILE = "keeper.key"
LOCK_FILE = "lock"
MODELS_DIR = "models"
STATE_SCHEMA_VERSION = 1
ARTIFACT_SCHEMA_VERSION = 2        # keeper-mode bodies of the step 1 `sealed_summary` and `power` records
SCHEMA_INTAKE = "gatedtrain.ainative.keeper_intake"
SCHEMA_PROJECT = "gatedtrain.ainative.keeper_project"
SCHEMA_REGISTRATION = "gatedtrain.ainative.keeper_registration"
SCHEMA_ATTEMPT = "gatedtrain.ainative.keeper_attempt"
SCHEMA_ARM_RECORDS = "gatedtrain.ainative.keeper_arm_records"
SCHEMA_STORED_REPORT = "gatedtrain.ainative.keeper_report"
SCHEMA_ROOT_DOCKER_SEEN = "gatedtrain.ainative.keeper_root_docker_seen"
SCHEMA_STORED_ROUND_RESULT = "gatedtrain.ainative.keeper_round_result"
SCHEMA_CAMPAIGN_MODEL = "gatedtrain.ainative.keeper_campaign_model"
SCHEMA_MODE_SEEN = "gatedtrain.keeper.mode_seen"
REPORT_SCHEMA_VERSION = sealed_eval.REPORT_SCHEMA_VERSION         # named in `sealed_eval`, with the versions accepted
NEW_DATA_FIX = "a new test needs new labelled data"
PASSED_FIX = "this project passed; write its report"
MAX_SENTENCE_CHARS = 4000
CONFIRMED_KEYS = ("scorer", "scorer_params", "direction", "margin", "role", "clause")
CAMPAIGN_CLAIM_KEYS = ("scorer", "scorer_params", "direction", "round_margin", "closing_margin")
MAX_REGRESSION_SETS = protocol.MAX_REGRESSION_SETS
ROUND_STATES = {gates.PASS: "passed", gates.FAIL: "failed", gates.INCONCLUSIVE: "inconclusive",
                gates.MISSING: "crashed"}
# What `campaign_status` shows of a round's state (design section 5.5): a settled round is `settled` whatever its
# gate status, so FAIL, INCONCLUSIVE and a crash look the same; its one bit is `accepted`.
SHOWN_ROUND_STATES = {"planned": "planned", "submitted": "submitted", "abandoned": "abandoned"}
# A campaign's state as `campaign_status` shows it: `damaged` when its signed confirmation cannot be adopted
# (`CampaignDamaged`; every other op of the campaign refuses with AN-12).
CAMPAIGN_STATES = ("awaiting_confirmation", "open", "closing", "closed", "damaged")
# A campaign-owned attempt (a regression set's test, design section 5.2, 5.6): `owner` names the campaign, `purpose`
# is `round` (the round's regression check, `round` = n) or `closing`, in place of a project id.
CAMPAIGN_PURPOSES = ("round", "closing")
# The signed campaign report (`campaign_report`, design section 5.2, 5.4, 5.5) and its stored copy.
SCHEMA_CAMPAIGN_REPORT = "gatedtrain.ainative.campaign_report"
SCHEMA_STORED_CAMPAIGN_REPORT = "gatedtrain.ainative.keeper_campaign_report"
# 2: the report states the keeper mode of the close (`keeper_mode`, `modes_seen`, `require_keeper_mode`), and a
# same-user headline carries the qualifier. Version 1 (unreleased test reports from before keeper modes, which state
# no mode and fail the decoding check anyway) is not read: `campaign verify` reads the versions listed here only.
CAMPAIGN_REPORT_SCHEMA_VERSION = 2
CAMPAIGN_REPORT_VERSIONS = (CAMPAIGN_REPORT_SCHEMA_VERSION,)
# A round's reason class in the report: never a statistic.
ROUND_REASONS = ("accepted", "not_accepted", "abandoned", "crashed", "regression_not_checked")
# Why the person closed a campaign without its closing test (`campaign_close` with `skip_closing_test`, owner uid
# only): the first check that would refuse the test, found without copying the models, else the person's own choice.
# The report states the class, never a path or a sealed value; its headline is then `closing_test_not_run`.
CLOSING_SKIP_REASONS = ("generator_not_served", "registration_refused", "model_records_not_available",
                        "model_files_mismatch", "model_files_unavailable", "keeper_state_damaged", "person_choice")
# Configuration defaults of a campaign (the person may confirm others; each is signed in the open and the
# confirmation): the smallest round gain S and C are sized for, and a regression set's non-inferiority margin.
DEFAULT_ROUND_MDE = 0.05
DEFAULT_REGRESSION_MARGIN = 0.05
# The campaign's GPU budget (design section 5.10): budget = (rounds x per-round estimate + closing arms) x 1.25. The
# keeper knows no pack, so a campaign opened without its own estimates splits the budget at the plan's text-pack
# anchors (0.8 GPU-h per round, 0.5 GPU-h for the closing arms): 3 rounds and 3.625 h give back 0.8 and 0.5.
# Configuration (planning) values, not trust constants: they only split a budget the person confirms, and every
# campaign may state its own estimates (`round_gpu_hours`, `closing_gpu_hours`).
GPU_BUDGET_FACTOR = 1.25
ROUND_GPU_ANCHOR = 0.8
CLOSING_GPU_ANCHOR = 0.5
DRIVER_REPORTED = "driver-reported"           # the label of the driver's GPU numbers (AN-10: the driver's, not checked)

_SHA = protocol.SHA256_ID
FILE_NAME_MESSAGE = (f"file name is not a plain name of 1 to {MAX_FILE_NAME_CHARS} characters (no path, no control "
                     "character, not . or ..)")


def _problem(rule: str, field: str, message: str, fix: str) -> Refused:
    return Refused([Problem(rule, field, message, fix)])


def _hex(value: str) -> str:
    return value.removeprefix("sha256:")


def _check_sha(value: Any, field: str, rule: str = "AN-12") -> str:
    if not (isinstance(value, str) and _SHA.fullmatch(value)):
        raise _problem(rule, field, f"{field} is not sha256:<64 lowercase hex>",
                       f"send the {field} the keeper returned")
    return value


def _id_taken(field: str, other: str) -> Refused:
    """A project id and a campaign id are both `sha256:` ids that the keeper reads as either (`_campaign_of`: a data
    file whose first project is a campaign id belongs to that campaign), so one id names one of them only (AN-37)."""
    return _problem(CAMPAIGN_RULE, field, f"this id is already {other}'s id at this keeper; a project and a campaign "
                    "never share an id", f"use a new id for the {field}")


def _check_requirement(require: Any) -> None:
    """A `require_keeper_mode` sent to `open_project` or `campaign_open` (AN-28): None, or one of
    `modes.REQUIREMENTS`."""
    if require is not None and require not in modes.REQUIREMENTS:
        raise _problem(modes.RULE_POLICY, "args.require_keeper_mode", "the requirement is not one of "
                       f"{', '.join(modes.REQUIREMENTS)}", f"send one of: {', '.join(modes.REQUIREMENTS)}")


def _check_served(mode: str, require: str, what: str) -> None:
    """AN-28 at the first open of a project or a campaign (`what`): a requirement this keeper cannot meet for the
    peer is refused before anything is stored."""
    if not modes.satisfies(mode, require):
        raise _problem(modes.RULE_POLICY, "args.require_keeper_mode", f"this keeper is {mode}, so it cannot serve a "
                       f"{what} that requires {require}", f"bind the {what} to a keeper under a separate OS user "
                       "(`gatedtrain setup keeper --mode separate-user`)")


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _damaged(rel: str) -> Refused:
    return _problem("AN-12", rel, "a keeper state file is damaged",
                    "restore the keeper's state directory from a backup")


class CampaignDamaged(Refused):
    """A campaign whose signed confirmation cannot be adopted (AN-12): the keeper still starts, `campaign_status`
    shows the campaign `damaged` and every op that uses it refuses with this problem."""


def _confirmation_damaged(rel: str) -> CampaignDamaged:
    return CampaignDamaged([Problem(
        "AN-12", rel, "the campaign's signed confirmation does not agree with its records or its campaign document "
        "(signed twice, a signature that fails, or other values); the campaign's operations refuse",
        "restore the keeper's state directory from a backup")])


def _gpu_estimates(gpu_hours: float, max_rounds: int, round_hours: Any = None,
                   closing_hours: Any = None) -> tuple[float, float]:
    """(one round's GPU hours, the closing arms' GPU hours) of a campaign: the values given, else the budget's share
    at the plan's anchors (`ROUND_GPU_ANCHOR`, `CLOSING_GPU_ANCHOR`) after the 1.25 margin. A given value must be a
    finite number above 0 and at most `MAX_GPU_CAP_H`, and one round plus the closing arms must fit the budget
    (AN-37)."""
    share = gpu_hours / GPU_BUDGET_FACTOR / (max_rounds * ROUND_GPU_ANCHOR + CLOSING_GPU_ANCHOR)
    out = []
    for field, value, anchor in (("round_gpu_hours", round_hours, ROUND_GPU_ANCHOR),
                                 ("closing_gpu_hours", closing_hours, CLOSING_GPU_ANCHOR)):
        if value is None:
            out.append(share * anchor)
        elif _num(value) and math.isfinite(value) and 0 < value <= MAX_GPU_CAP_H:
            out.append(float(value))
        else:
            raise _problem(CAMPAIGN_RULE, field, f"{field} is not a number above 0 and at most {MAX_GPU_CAP_H:,}",
                           f"send the GPU hours estimate in hours, or leave {field} out (a share of gpu_hours)")
    if out[0] + out[1] > gpu_hours:
        raise _problem(CAMPAIGN_RULE, "gpu_hours", "the GPU budget does not cover one round plus the closing test",
                       "raise gpu_hours, or lower round_gpu_hours or closing_gpu_hours")
    return out[0], out[1]


def _shown_hours(hours: float) -> float:
    """GPU hours as the person is shown them (two decimals); an approval sentence names these values."""
    return round(hours, 2)


class KeeperState:
    def __init__(self, state_dir: Path, *, owner_uid: int | None = None,
                 root_docker: Callable[[], list[str]] | None = None, inference: BatchRunner | None = None) -> None:
        self.dir = Path(state_dir)
        self.keeper_uid = os.geteuid()
        self.owner_uid = self.keeper_uid if owner_uid is None else owner_uid
        self.root_docker = root_docker
        self._peer_uid: int | None = None              # the peer of the op in progress (set by `_begin`, AN-27)
        self._mode_now = modes.SAME_USER               # the effective mode of the op in progress
        self.inference = inference          # the inference container (AN-25); None: a batch generator is refused
        self._mutex = threading.RLock()
        self.environment_sha256: str | None = None     # set by `serve` once it signed the environment record
        self.allow_label_free: frozenset[str] = frozenset()   # AN-40: the owner's `--allow-label-free`, set by `serve`
        self._lock_fd: int | None = self._take_lock()
        try:
            self.key = self._signing_key()
            self._remove_copies(self.dir / MODELS_DIR)          # leftovers of a keeper that stopped while scoring
            self._load_index()
            from .campaigns import CampaignStore              # lazy: campaigns imports this module
            self.campaigns = CampaignStore(self)
            self._repair_campaign_opens()
            self._repair_round_results()
            self._settle_campaign_attempts()
            self._repair_campaign_reports()
        except BaseException:
            self.close()
            raise

    # ---- lifetime -------------------------------------------------------------------------------------------------

    def _take_lock(self) -> int:
        try:
            fd = os.open(self.dir / LOCK_FILE, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        except OSError as exc:
            raise _problem("AN-12", "state", f"cannot open the state lock ({errno.errorcode.get(exc.errno, 'error')})",
                           "check the state directory exists and belongs to the keeper user") from None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise _problem("AN-12", "state", "another keeper holds this state directory",
                           "stop that keeper first; one state directory serves one keeper") from None
        return fd

    def close(self) -> None:
        """Release the state lock (the keeper is stopping)."""
        fd, self._lock_fd = self._lock_fd, None
        if fd is not None:
            os.close(fd)

    def _signing_key(self) -> Ed25519PrivateKey:
        path = self.dir / KEY_FILE
        if not os.path.lexists(path):
            signing.generate_key(path)
        return signing.load_private_key(path)

    # ---- files ----------------------------------------------------------------------------------------------------

    def _read(self, rel: str) -> bytes | None:
        try:
            fd = os.open(self.dir / rel, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except FileNotFoundError:
            return None
        except OSError:
            raise _damaged(rel) from None
        with os.fdopen(fd, "rb") as f:
            return f.read()

    def _read_json(self, rel: str, schema: str) -> dict | None:
        data = self._read(rel)
        if data is None:
            return None
        try:
            doc = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _damaged(rel) from None
        if not (isinstance(doc, dict) and doc.get("schema") == schema):
            raise _damaged(rel)
        return doc

    def _write(self, rel: str, data: bytes) -> None:
        path = self.dir / rel
        for parent in reversed(path.relative_to(self.dir).parents[:-1]):
            d = self.dir / parent
            if d.is_symlink():
                raise _damaged(str(parent))
            d.mkdir(mode=0o700, exist_ok=True)
        _write_atomic(path, data)

    def _write_json(self, rel: str, doc: dict) -> None:
        self._write(rel, canonical_json(doc))

    def _append(self, rel: str, envelope: dict) -> None:
        """One `O_APPEND` write per line, never through a link."""
        path = self.dir / rel
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            os.write(fd, canonical_json(envelope) + b"\n")
            os.fsync(fd)
        finally:
            os.close(fd)

    # ---- index ----------------------------------------------------------------------------------------------------

    def _load_index(self) -> None:
        """Seal tracking and the record index from the committed files; a torn last record line is dropped."""
        self._by_data: dict[str, str] = {}
        self._sealed: set[str] = set()
        self._released: set[str] = set()
        self._signed: set[str] = set()
        intakes = self.dir / "intakes"
        for path in sorted(intakes.glob("*.json")) if intakes.is_dir() else []:
            rec = self._read_json(f"intakes/{path.name}", SCHEMA_INTAKE)
            self._index_intake(rec)
        projects = self.dir / "projects"
        for path in sorted(projects.iterdir()) if projects.is_dir() else []:
            rel = f"projects/{path.name}/records.jsonl"
            self._drop_torn_line(rel)
            for env in self._read_records(rel):
                self._signed.add(signing.envelope_sha256(env))
        self._repair()

    def _index_intake(self, rec: dict) -> None:
        try:
            self._by_data[rec["data_sha256"]] = rec["sealed_id"]
            self._sealed.update(rec["sealed_input_hashes"])
            self._released.update(rec["released_input_hashes"])
        except (KeyError, TypeError):
            raise _damaged(f"intakes/{_hex(str(rec.get('data_sha256')))}.json") from None

    def _drop_torn_line(self, rel: str) -> None:
        data = self._read(rel)
        if data and not data.endswith(b"\n"):
            fd = os.open(self.dir / rel, os.O_WRONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            try:
                os.ftruncate(fd, data.rfind(b"\n") + 1)
                os.fsync(fd)
            finally:
                os.close(fd)

    def _read_records(self, rel: str) -> list[dict]:
        out = []
        for line in (self._read(rel) or b"").split(b"\n"):
            if not line:
                continue
            try:
                env = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                env = None
            if not isinstance(env, dict):
                raise _damaged(rel)
            out.append(env)
        return out

    # ---- projects -------------------------------------------------------------------------------------------------

    @staticmethod
    def _project_rel(project_id: str) -> str:
        return f"projects/{_hex(_check_sha(project_id, 'project'))}"

    def _project(self, project_id: str) -> dict:
        rel = self._project_rel(project_id)
        doc = self._read_json(f"{rel}/project.json", SCHEMA_PROJECT)
        if doc is None:
            raise _problem("AN-12", "project", "the keeper has not opened this project",
                           "open the project first (`open_project`, done when the project is bound to the keeper)")
        return doc

    def _save_project(self, doc: dict) -> None:
        self._write_json(f"{self._project_rel(doc['project_id'])}/project.json", doc)

    def _taken_in(self, project_id: str) -> tuple[dict, dict]:
        """(project, intake record) of a project that has taken in its data."""
        doc = self._project(project_id)
        if doc.get("data_sha256") is None:
            raise _problem("AN-16", "project", "the project has taken in no data yet", "run intake first")
        rec = self._intake_record(doc["data_sha256"])
        if rec is None:
            raise _damaged(f"{self._project_rel(project_id)}/project.json")
        return doc, rec

    def open_project(self, project_id: str, require_keeper_mode: str | None = None,
                     peer_uid: int | None = None) -> dict:
        """Open the project. `require_keeper_mode` (AN-28, one of `modes.REQUIREMENTS`; None: `any` for a new project,
        unchanged for an open one) is fixed by the first open: a later one that names another value is refused, and
        a requirement this keeper cannot meet for this peer is refused before anything is stored."""
        with self._mutex:
            _check_requirement(require_keeper_mode)
            rel = self._project_rel(project_id)
            doc = self._read_json(f"{rel}/project.json", SCHEMA_PROJECT)
            if doc is None:
                if self.campaigns._load(project_id) is not None:       # one namespace of ids (see `_id_taken`)
                    raise _id_taken("project", "a campaign")
                want = modes.REQUIRE_ANY if require_keeper_mode is None else require_keeper_mode
                _check_served(self.observe_mode(peer_uid)["mode"], want, "project")
                doc = {"schema": SCHEMA_PROJECT, "schema_version": STATE_SCHEMA_VERSION, "project_id": project_id,
                       "opened_utc": _utc_now(), "data_sha256": None, "sealed_id": None, "reused": None,
                       "latest_registration": None, "attempts": [], "require_keeper_mode": want}
                self._save_project(doc)
            elif require_keeper_mode is not None and require_keeper_mode != doc.get("require_keeper_mode",
                                                                                    modes.REQUIRE_ANY):
                raise _problem(modes.RULE_POLICY, "args.require_keeper_mode", "the project was opened with another "
                               "requirement, and it is fixed at the first open", "create a new project for another "
                               "requirement")
            return {"project_id": doc["project_id"], "opened_utc": doc["opened_utc"],
                    "require_keeper_mode": doc.get("require_keeper_mode", modes.REQUIRE_ANY)}

    # ---- intake (AN-16) -------------------------------------------------------------------------------------------

    def _intake_record(self, data_sha256: str) -> dict | None:
        return self._read_json(f"intakes/{_hex(data_sha256)}.json", SCHEMA_INTAKE)

    def _closed(self, sealed_id: str) -> bool:
        return os.path.lexists(self.dir / "sets" / _hex(sealed_id) / "closed")

    def _items(self, sealed_id: str) -> list[dict]:
        rel = f"sets/{_hex(sealed_id)}/items.json"
        data = self._read(rel)
        if data is None or sha256_bytes(data) != sealed_id:
            raise _damaged(rel)
        return json.loads(data.decode("utf-8"))

    def _result(self, rec: dict, reused: bool) -> dict:
        summary = {"schema": SCHEMA_SEALED_SUMMARY, "schema_version": ARTIFACT_SCHEMA_VERSION, **rec["sealed_summary"],
                   "guarantee": self._guarantee(rec["sealed_id"]),
                   "keeper_mode": self.set_mode(rec["sealed_id"], self._peer_uid)}
        power = {"schema": SCHEMA_POWER, "schema_version": ARTIFACT_SCHEMA_VERSION, **rec["power"]}
        return {"sealed_id": rec["sealed_id"], "train_rows": rec["train_rows"], "sealed_summary": summary,
                "power": power, "reused": bool(reused)}

    @staticmethod
    def _check_label_policy(rec: dict, label_policy: str) -> None:
        """AN-40: an intake that reuses a sealed set (AN-16 only hash-checks the file) states the policy again, and a
        difference from the policy recorded for that set is refused."""
        if rec.get("label_policy", sealed_eval.LABEL_REQUIRED) != label_policy:
            raise _problem("AN-40", "label_policy", "the data were taken in under another label policy than the one "
                           "sent now", "send the label_policy the set was sealed under, or " + NEW_DATA_FIX)

    def _seal_new(self, project_id: str, raw: bytes, data_sha256: str, accept_inconclusive: bool,
                  label_policy: str = "required") -> dict:
        s = sealed_eval.split_data(raw, data_sha256, planning_alpha=PLANNING_ALPHA,
                                   train_only=frozenset(self._released), label_policy=label_policy)
        inputs = set(s["input_hashes"])                  # a set: the order of first occurrence is not kept
        again = len(inputs & self._sealed)
        if again:
            raise _problem("AN-16", "data", f"{again} of the {len(inputs)} distinct inputs were sealed in an earlier "
                           "sealed set (the item is the input; a changed label or order does not make it new)",
                           NEW_DATA_FIX)
        if s["n_sealed"] < 1:
            raise _problem("AN-16", "data", "every input was released as training in an earlier intake, so nothing "
                           "is left to seal", NEW_DATA_FIX)
        if not s["conclusive"] and not accept_inconclusive:   # as step 1's intake_seal; nothing is stored yet
            raise _problem("AN-6", "accept_inconclusive",
                           f"the data are too small: the final test will most likely be INCONCLUSIVE "
                           f"({s['n_sealed']} sealed examples, {s['n_needed']} needed); about {s['more']} more "
                           "labelled examples would make it conclusive",
                           "add labelled examples, or send accept_inconclusive true to go on")
        items = canonical_json(s["sealed"])
        sealed_id = sha256_bytes(items)
        self._write(f"sets/{_hex(sealed_id)}/items.json", items)
        shown = {str(r["label"]) for r in s["train"]}
        counts: dict[str, int] = {}
        for item in s["sealed"]:
            key = str(item["label"])
            if key in shown:                             # no label text that only the sealed part holds
                counts[key] = counts.get(key, 0) + 1
        sealed_hashes = set(s["sealed_input_hashes"])
        summary = {"n": s["n_sealed"], "manifest_sha256": sealed_id, "label_counts": counts,
                   "label_counts_other": s["n_sealed"] - sum(counts.values())}
        if label_policy == sealed_eval.LABEL_NONE:       # AN-40: no label counts for a label-free set
            summary = {"n": s["n_sealed"], "manifest_sha256": sealed_id, "label_policy": label_policy}
        rec = {"schema": SCHEMA_INTAKE, "schema_version": STATE_SCHEMA_VERSION, "data_sha256": data_sha256,
               "sealed_id": sealed_id, "first_project_id": project_id, "utc": _utc_now(), "train_rows": s["train"],
               "sealed_summary": summary,
               "power": {**sealed_eval.power_record(s, planning_alpha=PLANNING_ALPHA),
                         "planning_alpha": PLANNING_ALPHA},
               "sealed_input_hashes": sorted(sealed_hashes),
               "released_input_hashes": sorted(inputs - sealed_hashes)}
        if label_policy == sealed_eval.LABEL_NONE:
            rec["label_policy"] = label_policy
        self._write_json(f"intakes/{_hex(data_sha256)}.json", rec)       # the commit point
        self._index_intake(rec)
        return rec

    def intake(self, project_id: str, raw: bytes, data_sha256: str, *, accept_inconclusive: bool = False,
               training: dict | None = None, label_policy: str = "required",
               peer_uid: int | None = None) -> dict:
        """Split and seal the data file (AN-16); returns `{sealed_id, train_rows, sealed_summary, power, reused}`.
        New data whose split would most likely be INCONCLUSIVE are refused (AN-6) unless `accept_inconclusive`,
        before anything is stored, so the same rows plus more can be taken in afterwards. With `training` (AN-42: the
        hashed key list of the user's training examples and their manifest) the whole file is sealed, with no split and
        no training part, after the keeper's own overlap check; no argument accepts an overlap."""
        with self._mutex:
            doc = self._project(project_id)
            if not isinstance(accept_inconclusive, bool):
                raise _problem("AN-6", "accept_inconclusive", "accept_inconclusive is not true or false",
                               "send true or false, or leave it out")
            _check_sha(data_sha256, "data_sha256", "AN-16")
            if not isinstance(raw, bytes) or len(raw) > MAX_DATA_BYTES:
                raise _problem("AN-6", "data", f"the data file is larger than {MAX_DATA_TEXT} ({MAX_DATA_BYTES} bytes)",
                               "split the data or use a smaller sample")
            if sha256_bytes(raw) != data_sha256:
                raise _problem("AN-16", "data_sha256", "the data received do not have the sha256 that was sent",
                               "send the data file and its sha256 unchanged")
            if label_policy not in sealed_eval.LABEL_POLICIES:
                raise _problem("AN-40", "label_policy", "label_policy is not 'required' or 'none'",
                               "send required (the default) or none")
            ref = self._check_training(training) if training is not None else None
            if doc["data_sha256"] is not None:
                if doc["data_sha256"] != data_sha256:
                    raise _problem("AN-16", "data", "this project has already taken in another data file",
                                   "create a new project for other data")
                rec = self._intake_record(data_sha256)
                if rec is None:
                    raise _damaged(f"{self._project_rel(project_id)}/project.json")
                self._intake_guard(doc, rec)
                self._check_reference_mode(rec, ref)
                self._check_label_policy(rec, label_policy)
                self._begin(project_id, rec["sealed_id"], peer_uid, enforce=True)       # AN-28
                self._check_set(rec["sealed_id"])
                return self._intake_result(rec, doc["reused"])
            rec = self._intake_record(data_sha256)
            self._intake_guard(doc, rec)
            if rec is not None:
                if self._closed(rec["sealed_id"]):
                    raise _problem("AN-16", "data", "the sealed set of these data was closed by a report",
                                   NEW_DATA_FIX)
                self._check_reference_mode(rec, ref)
                self._check_label_policy(rec, label_policy)
                reused = rec["first_project_id"] != project_id
                if ref is not None and reused:               # this project's own list: its own overlap check
                    self._refuse_overlap(*self._overlap(
                        [item["input"] for item in self._items(rec["sealed_id"])], ref))
            else:
                if ref is not None:
                    rec = self._seal_reference(project_id, raw, data_sha256, accept_inconclusive, ref, label_policy)
                else:
                    rec = self._seal_new(project_id, raw, data_sha256, accept_inconclusive, label_policy)
                reused = False
            self._begin(project_id, rec["sealed_id"], peer_uid, enforce=True)     # AN-28: before the project takes it
            doc.update(data_sha256=data_sha256, sealed_id=rec["sealed_id"], reused=reused)
            if ref is not None:
                doc["training_data"] = ref["record"]
            self._save_project(doc)
            self._check_set(rec["sealed_id"])
            return self._intake_result(rec, reused)

    def _intake_result(self, rec: dict, reused: bool) -> dict:
        """A project's intake result. For a campaign's target data (only an enrolled round project takes them in) the
        power record also counts the rows sealed in the closing set C as `n_held_out` (a count only), so training
        plus sealed plus held-out rows add up to the file's distinct rows; for any other data it is `_result`'s."""
        out = self._result(rec, reused)
        if rec.get("closing_sealed_id") is not None:
            out["power"]["n_held_out"] = rec["closing_summary"]["n"]
        return out

    def _campaign_of(self, rec: dict | None) -> str | None:
        """The campaign whose target or regression data the intake record holds, else None. A target record names
        its closing set; a regression record's first project is a campaign id (design section 5.2 change 1)."""
        if rec is None:
            return None
        first = rec.get("first_project_id")
        if rec.get("closing_sealed_id") is not None:
            return first
        if isinstance(first, str) and _SHA.fullmatch(first) and self.campaigns._load(first) is not None:
            return first
        return None

    def _intake_guard(self, doc: dict, rec: dict | None) -> None:
        """A campaign's data are taken in only by a project enrolled for one of its rounds, and such a project takes in
        its campaign's target data (set S) and nothing else (AN-16, before anything is stored)."""
        campaign = self._campaign_of(rec)
        enrolment = doc.get("enrolment")
        if enrolment is not None:
            if campaign != enrolment["campaign_id"] or rec.get("closing_sealed_id") is None:
                raise _problem("AN-16", "data", f"this project was enrolled for round {enrolment['round']} of "
                               f"campaign {enrolment['campaign_id']}; it takes in that campaign's target data only",
                               "send the campaign's target data file")
        elif campaign is not None:
            raise _problem("AN-16", "data", f"these data belong to campaign {campaign}; only a project enrolled for "
                           "one of its rounds takes them in", "open a round for this project "
                           "(campaign_round_open), or " + NEW_DATA_FIX)

    def sealed_summary(self, project_id: str, peer_uid: int | None = None) -> dict:
        with self._mutex:
            doc, rec = self._taken_in(project_id)
            self._begin(project_id, rec["sealed_id"], peer_uid)
            self._check_set(rec["sealed_id"])
            return self._result(rec, doc["reused"])["sealed_summary"]

    # ---- campaigns (design section 5.2, 5.4a, 5.5) --------------------------------------------------------------

    def _check_data(self, raw: Any, data_sha256: Any) -> None:
        _check_sha(data_sha256, "data_sha256", "AN-16")
        if not isinstance(raw, bytes) or len(raw) > MAX_DATA_BYTES:
            raise _problem("AN-6", "data", f"the data file is larger than 64 MiB ({MAX_DATA_BYTES} bytes)",
                           "split the data or use a smaller sample")
        if sha256_bytes(raw) != data_sha256:
            raise _problem("AN-16", "data_sha256", "the data received do not have the sha256 that was sent",
                           "send the data file and its sha256 unchanged")

    def _distinct_inputs(self, raw: bytes) -> tuple[int, int]:
        """(distinct rows, rows that may be sealed) of a data file; refuses (AN-16) inputs sealed before, by count.
        Checked before a split, so nothing is stored and the split's own sizing never sees an empty set."""
        unique, _ = sealed_eval.dedup(sealed_eval.parse_rows(raw))
        inputs = {r["ihash"] for r in unique}
        again = len(inputs & self._sealed)
        if again:
            raise _problem("AN-16", "data", f"{again:,} of the {len(inputs):,} distinct inputs were sealed in an "
                           "earlier sealed set (the item is the input; a changed label or order does not make it new)",
                           NEW_DATA_FIX)
        return len(inputs), len(inputs - self._released)

    def _summaries(self, sealed: list[dict], train: list[dict], sealed_id: str) -> dict:
        shown = {str(r["label"]) for r in train}
        counts: dict[str, int] = {}
        for item in sealed:
            key = str(item["label"])
            if key in shown:                             # no label text that only the sealed part holds
                counts[key] = counts.get(key, 0) + 1
        return {"n": len(sealed), "manifest_sha256": sealed_id, "label_counts": counts,
                "label_counts_other": len(sealed) - sum(counts.values())}

    def _store_set(self, rows: list[dict]) -> str:
        items = canonical_json(rows)
        sealed_id = sha256_bytes(items)
        self._write(f"sets/{_hex(sealed_id)}/items.json", items)
        return sealed_id

    @staticmethod
    def _regression_rows(margin: float) -> int:
        """Rows a regression file needs at `margin` (true difference 0): twice the non-inferiority plan's n
        (`sealed_eval.regression_size`)."""
        return sealed_eval.regression_size(PLANNING_ALPHA, margin=margin)["rows"]

    @staticmethod
    def _campaign_rows(round_mde: float, closing_margin: float) -> int:
        """Distinct rows a target file needs for S and C in full at `round_mde` and `closing_margin`
        (`sealed_eval.campaign_size`, the plan `split_campaign` uses)."""
        return sealed_eval.campaign_size(PLANNING_ALPHA, round_mde=round_mde, closing_margin=closing_margin)["rows"]

    def _seal_campaign(self, campaign_id: str, raw: bytes, data_sha256: str, round_mde: float,
                       closing_margin: float, accept_inconclusive: bool) -> dict:
        """Split the target file into S, C and the released rows (`split_campaign`), refusing before anything is
        stored; then write both sets and the intake record (the commit point), which names C as
        `closing_sealed_id` and holds both sets' inputs as sealed."""
        n, eligible = self._distinct_inputs(raw)
        if min(int(n * sealed_eval.MAX_SEALED_FRACTION) // 2, eligible // 2) < 1:
            raise _problem("AN-6", "data", f"the target data have {n:,} distinct rows ({eligible:,} that may be "
                           "sealed), too few to seal one row in each of the round set S and the closing set C",
                           f"add labelled rows (at round_mde {round_mde:g} and a closing margin of "
                           f"{closing_margin:g} a campaign needs {self._campaign_rows(round_mde, closing_margin):,} "
                           "distinct rows)")
        s = sealed_eval.split_campaign(raw, data_sha256, planning_alpha=PLANNING_ALPHA, round_mde=round_mde,
                                       closing_margin=closing_margin, train_only=frozenset(self._released))
        each = s["n_sealed_each"]
        if not s["conclusive"] and not accept_inconclusive:        # as intake's AN-6; nothing is stored yet
            total = int(round(2 * s["n_needed"] / sealed_eval.MAX_SEALED_FRACTION))
            points = f"{s['mde'] * 100:.1f}"
            per_set = self._regression_rows(DEFAULT_REGRESSION_MARGIN)
            raise _problem("AN-6", "accept_inconclusive",
                           f"the target data have {n:,} distinct rows; a campaign that can reliably see a gain of "
                           f"{round_mde * 100:g} points needs {total:,} ({2 * s['n_needed']:,} sealed in S and C, as "
                           f"many released), plus {per_set:,} for each regression set at the default margin; short "
                           f"by {s['more']:,}. With these rows S and C get {each:,} sealed "
                           f"items each, which can see a gain of about {points} points (accept_inconclusive)",
                           f"add {s['more']:,} labelled rows, or send accept_inconclusive true, which plans S and C "
                           f"for the largest effect these rows support (about {points} points) and says so in every "
                           "report")
        s_id, c_id = self._store_set(s["s"]), self._store_set(s["c"])
        sealed_hashes = set(s["s_input_hashes"]) | set(s["c_input_hashes"])
        rec = {"schema": SCHEMA_INTAKE, "schema_version": STATE_SCHEMA_VERSION, "data_sha256": data_sha256,
               "sealed_id": s_id, "closing_sealed_id": c_id, "first_project_id": campaign_id, "utc": _utc_now(),
               "train_rows": s["train"], "sealed_summary": self._summaries(s["s"], s["train"], s_id),
               "closing_summary": self._summaries(s["c"], s["train"], c_id),
               "power": {"n_unique": s["n_unique"], "n_sealed": each, "n_needed": s["n_needed"], "mde": s["mde"],
                         "target_mde": round_mde, "alpha": PLANNING_ALPHA, "power": sealed_eval.DEFAULT_POWER,
                         "sigma": sealed_eval.PILOT_SIGMA, "conclusive_expected": s["conclusive"],
                         "n_more_examples": s["more"], "planning_alpha": PLANNING_ALPHA,
                         "closing_margin": closing_margin},
               "sealed_input_hashes": sorted(sealed_hashes),
               "released_input_hashes": sorted(set(s["input_hashes"]) - sealed_hashes)}
        self._write_json(f"intakes/{_hex(data_sha256)}.json", rec)       # the commit point
        self._index_intake(rec)
        return rec

    def _seal_regression(self, campaign_id: str, raw: bytes, data_sha256: str, margin: float) -> dict:
        n, eligible = self._distinct_inputs(raw)
        if min(int(n * sealed_eval.MAX_SEALED_FRACTION), eligible) < 1:
            raise _problem("AN-6", "data", f"the regression data have {n:,} distinct rows ({eligible:,} that may be "
                           "sealed), too few to seal one row", "add labelled rows")
        s = sealed_eval.split_regression(raw, data_sha256, planning_alpha=PLANNING_ALPHA, margin=margin,
                                         train_only=frozenset(self._released))
        if not s["conclusive"]:
            rows = int(round(s["n_needed"] / sealed_eval.MAX_SEALED_FRACTION))
            raise _problem("AN-6", "data", f"the regression data have {n:,} distinct rows; a regression set at a "
                           f"margin of {margin * 100:g} points needs {rows:,} ({s['n_needed']:,} sealed, as many "
                           f"released); short by {s['more']:,}",
                           f"add {s['more']:,} labelled rows, or choose a larger margin")
        r_id = self._store_set(s["sealed"])
        sealed_hashes = set(s["sealed_input_hashes"])
        rec = {"schema": SCHEMA_INTAKE, "schema_version": STATE_SCHEMA_VERSION, "data_sha256": data_sha256,
               "sealed_id": r_id, "first_project_id": campaign_id, "utc": _utc_now(), "train_rows": s["train"],
               "sealed_summary": self._summaries(s["sealed"], s["train"], r_id),
               "power": {"n_unique": s["n_unique"], "n_sealed": s["n_sealed"], "n_needed": s["n_needed"],
                         "mde": s["mde"], "margin": margin, "alpha": PLANNING_ALPHA,
                         "power": sealed_eval.DEFAULT_POWER, "sigma": sealed_eval.PILOT_SIGMA,
                         "conclusive_expected": s["conclusive"], "n_more_examples": s["more"],
                         "planning_alpha": PLANNING_ALPHA},
               "sealed_input_hashes": sorted(sealed_hashes),
               "released_input_hashes": sorted(set(s["input_hashes"]) - sealed_hashes)}
        self._write_json(f"intakes/{_hex(data_sha256)}.json", rec)       # the commit point
        self._index_intake(rec)
        return rec

    @staticmethod
    def _campaign_claim(claim: Any) -> dict:
        if not isinstance(claim, dict) or set(claim) != set(CAMPAIGN_CLAIM_KEYS):
            raise _problem("AN-18", "claim", "the claim is not {scorer, scorer_params, direction, round_margin, "
                           "closing_margin}", "send the scorer, its parameters, the direction and both margins")
        spec = scorers.resolve(claim["scorer"])
        params = scorers.evaluator_entry(spec, claim["scorer_params"]).get("params", {})
        if claim["direction"] != spec.direction:
            raise _problem("AN-7", "claim.direction", f"scorer {spec.name} is {spec.direction}",
                           f"use direction {spec.direction}, or pick another scorer")
        for key in ("round_margin", "closing_margin"):
            if not (_num(claim[key]) and 0 <= claim[key] <= MAX_MARGIN):
                raise _problem("AN-7", f"claim.{key}", f"the margin is not a number from 0 to {MAX_MARGIN}",
                               "give the smallest gain that counts, as a fraction of the score (0.05 is 5 points)")
        return {"scorer": spec.name, "scorer_params": params, "direction": spec.direction,
                "round_margin": float(claim["round_margin"]), "closing_margin": float(claim["closing_margin"])}

    @staticmethod
    def _campaign_caps(caps: Any) -> dict:
        if not isinstance(caps, dict) or set(caps) != {"max_rounds", "max_consecutive_fails"} or \
                not all(isinstance(v, int) and not isinstance(v, bool) for v in caps.values()):
            raise _problem(CAMPAIGN_RULE, "caps",
                           "the caps are not {max_rounds, max_consecutive_fails} as whole numbers",
                           f"send max_rounds (default {DEFAULT_MAX_ROUNDS}) and max_consecutive_fails (default "
                           f"{DEFAULT_MAX_CONSECUTIVE_FAILS})")
        if not 1 <= caps["max_rounds"] <= HARD_CEILING:
            raise _problem(CAMPAIGN_RULE, "caps.max_rounds", f"max_rounds is not from 1 to {HARD_CEILING}",
                           f"choose at most {HARD_CEILING} rounds (default {DEFAULT_MAX_ROUNDS})")
        if not 1 <= caps["max_consecutive_fails"] <= caps["max_rounds"]:
            raise _problem(CAMPAIGN_RULE, "caps.max_consecutive_fails",
                           "max_consecutive_fails is not from 1 to max_rounds",
                           f"choose a number from 1 to max_rounds (default {DEFAULT_MAX_CONSECUTIVE_FAILS})")
        return {"max_rounds": caps["max_rounds"], "max_consecutive_fails": caps["max_consecutive_fails"]}

    @staticmethod
    def _start_files(files: Any) -> list[list[str]]:
        """The start model's files as sorted `[name, sha256]` pairs (the chain head's form); each name passes
        `campaign_rules.plain_file_name`, the client's check of the chain head."""
        if not (isinstance(files, list) and files and all(isinstance(f, dict) and set(f) == {"name", "sha256"}
                                                          for f in files)):
            raise _problem(CAMPAIGN_RULE, "start_files", "start_files is not a non-empty list of {name, sha256}",
                           "send each file of the start model with its sha256")
        pairs = []
        for f in files:
            if not plain_file_name(f["name"]):                   # the client's check of the chain head too
                raise _problem(CAMPAIGN_RULE, "start_files.name", FILE_NAME_MESSAGE,
                               "send the file names of the model directory, without a path")
            name = f["name"]
            pairs.append([name, _check_sha(f["sha256"], "start_files.sha256", CAMPAIGN_RULE)])
        if len({p[0] for p in pairs}) != len(pairs):
            raise _problem(CAMPAIGN_RULE, "start_files.name", "a file name appears twice", "send each file once")
        return sorted(pairs)

    def _campaign_result(self, doc: dict) -> dict:
        rec = self._intake_record(doc["data_sha256"])
        if rec is None or rec.get("closing_sealed_id") != doc["closing_sealed_id"]:
            raise _damaged(f"{self.campaigns._rel(doc['campaign_id'])}/campaign.json")
        self._check_set(rec["sealed_id"])
        out = self._result(rec, False)
        out["sealed_summary"]["closing"] = rec["closing_summary"]
        return {"campaign_id": doc["campaign_id"], "s_sealed_id": rec["sealed_id"],
                "c_sealed_id": rec["closing_sealed_id"], "train_rows": out["train_rows"],
                "sealed_summary": out["sealed_summary"], "power": out["power"], "reused": False}

    @staticmethod
    def _scorer(scorer: Any, params: Any, field: str) -> dict:
        """`{scorer, scorer_params, direction}` of a library or pack scorer (AN-17)."""
        if not isinstance(params, dict):
            raise _problem("AN-17", f"{field}_params", "the scorer parameters are not a JSON object",
                           "send the scorer's parameters as an object, or leave them out")
        spec = scorers.resolve(scorer)
        bound = scorers.evaluator_entry(spec, params).get("params", {})
        return {"scorer": spec.name, "scorer_params": bound, "direction": spec.direction}

    def campaign_open(self, campaign_id: str, raw: bytes, data_sha256: str, *, claim: dict, caps: dict,
                      gpu_hours: float, start_files: list, round_mde: float = DEFAULT_ROUND_MDE,
                      accept_inconclusive: bool = False, no_regression_guard: bool = False,
                      round_gpu_hours: float | None = None, closing_gpu_hours: float | None = None,
                      deployment: dict | None = None, require_keeper_mode: str | None = None,
                      peer_uid: int | None = None) -> dict:
        """Open a campaign on a target data file: seal S (round gates) and C (closing test), release the rest as
        training rows and store the campaign with its claim, caps, GPU budget and start files (chain head). A
        `deployment` `{sampler, eval_seeds}` is checked with the registration's sampler and seed rules and
        pinned from the start: the confirmation names its decoding mode and every round must register it (AN-8);
        without one, the first granted round pins it (`_sync_rounds`). The GPU
        estimates of one round and of the closing arms (`round_gpu_hours`, `closing_gpu_hours`, for the reserve
        that keeps rounds from starving the closing test) are stored as given, else as the budget's share at the
        plan's anchors (`_gpu_estimates`). Every
        argument is checked and the data are sized before anything is stored (AN-6, AN-16, AN-37). The same open
        again returns the stored result; one campaign runs per target set, whatever its id. `no_regression_guard`
        (the person's waiver, design section 5.6) records `regression: "waived"`: no regression set can be added.
        `require_keeper_mode` (AN-28, one of `modes.REQUIREMENTS`; None: `any`) is the campaign's policy, fixed and
        signed at the open with the mode observed for `peer_uid` (`keeper_mode`): a requirement this keeper cannot
        meet for this peer is refused before anything is stored, and every later op on the campaign's sets, its round
        projects' included (`_require`), is held to it.
        Returns `{campaign_id, s_sealed_id, c_sealed_id, train_rows, sealed_summary, power, reused}`."""
        with self._mutex:
            _check_sha(campaign_id, "campaign", CAMPAIGN_RULE)
            if self._read(f"{self._project_rel(campaign_id)}/project.json") is not None:
                raise _id_taken("campaign", "a project")
            _check_requirement(require_keeper_mode)
            require = modes.REQUIRE_ANY if require_keeper_mode is None else require_keeper_mode
            _check_served(self.observe_mode(peer_uid)["mode"], require, "campaign")
            for key, flag in (("accept_inconclusive", accept_inconclusive),
                              ("no_regression_guard", no_regression_guard)):
                if not isinstance(flag, bool):
                    raise _problem("AN-6" if key == "accept_inconclusive" else CAMPAIGN_RULE, key,
                                   f"{key} is not true or false", "send true or false, or leave it out")
            self._check_data(raw, data_sha256)
            settings = {"data_sha256": data_sha256, "claim": self._campaign_claim(claim),
                        "caps": self._campaign_caps(caps), "start_files": self._start_files(start_files),
                        "accept_inconclusive": accept_inconclusive, "no_regression_guard": no_regression_guard}
            if not (_num(round_mde) and 0 < round_mde <= MAX_MARGIN):
                raise _problem("AN-6", "round_mde", f"round_mde is not a number above 0 and at most {MAX_MARGIN}",
                               f"give the smallest round gain the sets are sized for (default {DEFAULT_ROUND_MDE:g})")
            if not (_num(gpu_hours) and math.isfinite(gpu_hours) and 0 < gpu_hours <= MAX_GPU_CAP_H):
                raise _problem(CAMPAIGN_RULE, "gpu_hours", f"gpu_hours is not a number above 0 and at most "
                               f"{MAX_GPU_CAP_H:,}", "send the campaign's GPU budget in hours")
            settings.update(round_mde=float(round_mde), gpu_hours=float(gpu_hours))
            settings["round_gpu_hours"], settings["closing_gpu_hours"] = _gpu_estimates(
                settings["gpu_hours"], settings["caps"]["max_rounds"], round_gpu_hours, closing_gpu_hours)
            if deployment is not None:
                settings["deployment"] = self._campaign_deployment(deployment)
            existing = self.campaigns._load(campaign_id)
            if existing is not None:
                if {k: existing.get(k) for k in settings if k != "deployment"} != \
                        {k: v for k, v in settings.items() if k != "deployment"} or \
                        self._created_deployment(existing) != settings.get("deployment") or \
                        self._campaign_require(existing) != require:
                    raise _problem(CAMPAIGN_RULE, "campaign", "this campaign is already open with other settings",
                                   "use the stored campaign (`campaign_status`), or open a new one on new data")
                self._campaign_ready(existing, peer_uid)
                self.campaigns.append_record(campaign_id, existing["open_envelope"])
                return self._campaign_result(existing)
            rec = self._intake_record(data_sha256)
            if rec is not None:
                if self.campaigns.by_target_set(rec["sealed_id"]) is not None:
                    raise _problem(CAMPAIGN_RULE, "data", "these data already have a campaign (open or closed)",
                                   "use that campaign; " + NEW_DATA_FIX)
                if rec.get("closing_sealed_id") is None or rec["first_project_id"] != campaign_id:
                    raise _problem("AN-16", "data", "these data were taken in before, so their sealed rows cannot "
                                   "be a campaign's", NEW_DATA_FIX)
                self._check_resume(rec, settings)                  # an open that stopped after the seal
            else:
                rec = self._seal_campaign(campaign_id, raw, data_sha256, settings["round_mde"],
                                          settings["claim"]["closing_margin"], accept_inconclusive)
            heads = settings["start_files"]
            sets = [rec["sealed_id"], rec["closing_sealed_id"]]
            mode = self._campaign_begin(campaign_id, sets, peer_uid, require)        # AN-28 before it is stored
            body = {"campaign_id": campaign_id, "target_sealed_id": rec["sealed_id"],
                    "closing_sealed_id": rec["closing_sealed_id"], **settings, "approval": "per_round",
                    "require_keeper_mode": require, "keeper_mode": mode, "utc": _utc_now()}
            env = signing.sign(self.key, "campaign_open", body)
            doc = {**body, "created_utc": body["utc"], "n_unique": rec["power"]["n_unique"],
                   "n_sealed_each": rec["power"]["n_sealed"], "train_rows": len(rec["train_rows"]),
                   "regression": "waived" if no_regression_guard else [], "status": "open", "confirmation": None,
                   "chain_head": heads, "gpu_hours_used": 0.0, "open_envelope": env}
            del doc["utc"], doc["keeper_mode"]                  # the mode at the open is the envelope's, not a state
            self.campaigns.open(campaign_id, doc)
            self._record_campaign_mode(campaign_id, self.observe_mode(peer_uid)["mode"])    # now that it is stored
            self.campaigns.append_record(campaign_id, env)
            return self._campaign_result(doc)

    @staticmethod
    def _campaign_deployment(dep: Any) -> dict:
        """A deployment given at `campaign_open`, in the pinned form (`_deployment`), checked with the registration's
        sampler and seed rules (`registration.check_deployment`); refused under the campaign rule naming the first
        problem (its own rule in the message)."""
        if isinstance(dep, dict) and custom_kind(dep.get("sampler")) is not None:
            raise _problem(CAMPAIGN_RULE, "deployment.sampler.kind", "a campaign takes no pack that declares a sampler "
                           "kind (AN-39)", "open the campaign with an LLM sampler")
        problems = check_deployment(dep)
        if problems:
            p = problems[0]
            raise _problem(CAMPAIGN_RULE, p.field, f"{p.message} ({p.rule})", p.fix)
        return {"sampler": dict(dep["sampler"]), "eval_seeds": list(dep["eval_seeds"]),
                "samples_per_item": len(dep["eval_seeds"])}

    @staticmethod
    def _created_deployment(doc: dict) -> dict | None:
        """The deployment the campaign was opened with (its signed `campaign_open`), or None: a deployment the first
        granted round pinned later is not one the person confirmed."""
        return ((doc.get("open_envelope") or {}).get("record") or {}).get("deployment")

    @staticmethod
    def _check_resume(rec: dict, settings: dict) -> None:
        """The sets an interrupted open stored were sized with these settings (else refused, by field only)."""
        power = rec.get("power") or {}
        if power.get("target_mde") != settings["round_mde"]:
            raise _problem("AN-16", "round_mde", "these data were sealed for this campaign with another round_mde",
                           "open the campaign with the round_mde used before, or " + NEW_DATA_FIX)
        if power.get("closing_margin") != settings["claim"]["closing_margin"]:
            raise _problem("AN-16", "claim.closing_margin", "these data were sealed for this campaign with another "
                           "closing margin", "open the campaign with the closing margin used before, or "
                           + NEW_DATA_FIX)
        if power.get("conclusive_expected") is not True and not settings["accept_inconclusive"]:
            raise _problem("AN-6", "accept_inconclusive", "the sets sealed for this campaign are smaller than the "
                           "plan needs, so the tests will most likely be INCONCLUSIVE",
                           "send accept_inconclusive true to go on, or " + NEW_DATA_FIX)

    def campaign_add_regression(self, campaign_id: str, raw: bytes, data_sha256: str, *, name: str,
                                margin: float = DEFAULT_REGRESSION_MARGIN, scorer: str | None = None,
                                scorer_params: dict | None = None, peer_uid: int | None = None) -> dict:
        """Seal a regression set R from a regression file (non-inferiority plan at `margin`, design section 5.6)
        with its own scorer (default: the claim's scorer, and its parameters when `scorer` is left out); at most
        `MAX_REGRESSION_SETS` per campaign, each name once, only before the confirmation and not after the waiver.
        Refused before anything is stored. Returns `{regression_sealed_id, train_rows, power}`."""
        with self._mutex:
            doc = self._adopt_confirmation(campaign_id)
            if not (isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name)):
                raise _problem(CAMPAIGN_RULE, "name", "the name is not 1 to 64 letters, digits, '_', '.' or '-'",
                               "name the regression set, such as math")
            if not (_num(margin) and 0 < margin <= MAX_MARGIN):
                raise _problem("AN-7", "margin", f"the margin is not a number above 0 and at most {MAX_MARGIN}",
                               f"give the largest loss that still counts as held (default "
                               f"{DEFAULT_REGRESSION_MARGIN:g}, {DEFAULT_REGRESSION_MARGIN * 100:g} points)")
            claim = doc["claim"]
            if scorer is None:
                found = self._scorer(claim["scorer"], claim["scorer_params"] if scorer_params is None
                                     else scorer_params, "scorer")
            else:
                found = self._scorer(scorer, {} if scorer_params is None else scorer_params, "scorer")
            self._check_data(raw, data_sha256)
            margin = float(margin)
            if doc["regression"] == "waived":
                raise _problem(CAMPAIGN_RULE, "regression", "the campaign was opened with no_regression_guard",
                               "open a new campaign without the waiver to add regression sets")
            for reg in doc["regression"]:
                if reg["name"] == name:
                    if (reg["data_sha256"], reg["margin"], reg["scorer"], reg["scorer_params"]) != \
                            (data_sha256, margin, found["scorer"], found["scorer_params"]):
                        raise _problem(CAMPAIGN_RULE, "name", "the campaign has a regression set of this name",
                                       "give each regression set its own name")
                    self._campaign_ready(doc, peer_uid)
                    return self._regression_result(reg)
            if doc["confirmation"] is not None or doc["status"] != "open":
                raise _problem(CAMPAIGN_RULE, "regression",
                               "the campaign's regression sets were fixed at its confirmation",
                               "open a new campaign on new data for other regression sets")
            if len(doc["regression"]) >= MAX_REGRESSION_SETS:
                raise _problem(CAMPAIGN_RULE, "regression", f"the campaign has {MAX_REGRESSION_SETS} regression sets, "
                               "the most it takes", "drop a regression set from the plan")
            self._campaign_begin(campaign_id, self._campaign_sets(doc), peer_uid, self._campaign_require(doc),
                                 record=False)                  # AN-28 before the new set is sealed
            rec = self._intake_record(data_sha256)
            if rec is not None:
                if rec["first_project_id"] != campaign_id or rec.get("closing_sealed_id") is not None or \
                        any(r["data_sha256"] == data_sha256 for r in doc["regression"]):
                    raise _problem("AN-16", "data", "these data were taken in before, so their sealed rows cannot "
                                   "be a new regression set", NEW_DATA_FIX)
                if (rec.get("power") or {}).get("margin") != margin:    # an add that stopped after the seal
                    raise _problem("AN-16", "margin", "these data were sealed for this campaign with another margin",
                                   "add the regression set with the margin used before, or " + NEW_DATA_FIX)
            else:
                rec = self._seal_regression(campaign_id, raw, data_sha256, margin)
            reg = {"name": name, "data_sha256": data_sha256, "n_unique": rec["power"]["n_unique"],
                   "sealed_id": rec["sealed_id"], "n_sealed": rec["power"]["n_sealed"], "margin": margin, **found}
            doc = {**doc, "regression": [*doc["regression"], reg]}
            self._campaign_ready(doc, peer_uid)
            self.campaigns.update(campaign_id, doc)
            return self._regression_result(reg)

    def _regression_result(self, reg: dict) -> dict:
        rec = self._intake_record(reg["data_sha256"])
        if rec is None or rec["sealed_id"] != reg["sealed_id"]:
            raise _damaged(f"intakes/{_hex(reg['data_sha256'])}.json")
        self._check_set(rec["sealed_id"])
        out = self._result(rec, False)
        return {"regression_sealed_id": rec["sealed_id"], "train_rows": out["train_rows"], "power": out["power"]}

    @staticmethod
    def _named(sentence: str, value: Any) -> bool:
        """True when the sentence names `value` as a whole token: a number is matched as `1,595` or `1595` (a fraction
        in `:g` or repr form, `0` or `0.0`), never inside a longer number or a sha256's hex."""
        if isinstance(value, str):
            forms = {value}
        elif isinstance(value, int):
            forms = {f"{value:,}", str(value)}
        else:
            forms = {f"{value:g}", repr(float(value))}
        # a token that starts with a digit is also not named right after a digit and a comma (`1,458` holds no
        # `458`); a comma after a space or a word (`sizes 1,595, 458`) is only punctuation
        return any(re.search(rf"(?<![\w.]){r'(?<!\d,)' if f[:1].isdigit() else ''}{re.escape(f)}(?!\w|[.,]\d)",
                             sentence) for f in forms)

    @staticmethod
    def _confirmation_values(doc: dict) -> dict:
        """What the person confirms of a campaign (the `campaign_confirmation` record without the sentence and the
        peer): the claim, the target data and its sealed sizes, the regression sets (or `waived`), the caps, the GPU
        budget with its estimates, the start files, the options and the deployment when the campaign was opened with
        one. Nothing in it is derived from a sealed item."""
        dep = KeeperState._created_deployment(doc)
        return {"campaign_id": doc["campaign_id"], "claim": doc["claim"],
                "target": {"data_sha256": doc["data_sha256"], "n_unique": doc["n_unique"],
                           "s_sealed_id": doc["target_sealed_id"], "c_sealed_id": doc["closing_sealed_id"],
                           "n_sealed_each": doc["n_sealed_each"], "train_rows": doc["train_rows"],
                           "round_mde": doc["round_mde"]},
                "regression": doc["regression"], "caps": doc["caps"], "gpu_hours": doc["gpu_hours"],
                "round_gpu_hours": doc["round_gpu_hours"], "closing_gpu_hours": doc["closing_gpu_hours"],
                "start_files": doc["start_files"], "accept_inconclusive": doc["accept_inconclusive"],
                "no_regression_guard": doc["no_regression_guard"], "approval": doc["approval"],
                **({} if dep is None else {"deployment": dep})}

    @staticmethod
    def _confirmation_tokens(doc: dict) -> list[tuple[str, Any]]:
        """(what, value) of every value the confirmation sentence must name as a whole token."""
        claim, caps = doc["claim"], doc["caps"]
        named = [("the target data's sha256", doc["data_sha256"]),
                 ("the size of S and C", doc["n_sealed_each"]),
                 ("the claim's scorer", claim["scorer"]), ("the claim's direction", claim["direction"]),
                 ("the round margin", claim["round_margin"]), ("the closing margin", claim["closing_margin"]),
                 ("max_rounds", caps["max_rounds"]), ("max_consecutive_fails", caps["max_consecutive_fails"]),
                 ("the GPU budget (gpu_hours)", doc["gpu_hours"])]
        named += [(f"start file {name}'s sha256", sha) for name, sha in doc["start_files"]]
        if doc["accept_inconclusive"]:
            named.append(("accept_inconclusive", "accept_inconclusive"))
        if doc["regression"] == "waived":
            named.append(("the waiver no-regression-guard", "no-regression-guard"))
        else:
            for reg in doc["regression"]:
                named += [(f"regression set {reg['name']}'s name", reg["name"]),
                          (f"regression set {reg['name']}'s sha256", reg["data_sha256"]),
                          (f"regression set {reg['name']}'s size", reg["n_sealed"]),
                          (f"regression set {reg['name']}'s margin", reg["margin"]),
                          (f"regression set {reg['name']}'s scorer", reg["scorer"])]
        return named + texts.decoding_tokens(KeeperState._created_deployment(doc))

    def campaign_confirmation_plan(self, campaign_id: str) -> dict:
        """What the confirmation sentence must show, as the keeper will sign it (`_confirmation_values`): the CLI
        builds the person's sentence from this, never from a driver-side file. Returns the values and `confirmed`
        (whether the campaign was confirmed already)."""
        with self._mutex:
            doc = self._adopt_confirmation(campaign_id)
            return {**self._confirmation_values(doc), "confirmed": doc["confirmation"] is not None}

    def _adopt_confirmation(self, campaign_id: str) -> dict:
        """The signed confirmation is committed when it is appended to the campaign's records; a stop before the
        campaign document noted it leaves `confirmation` null. Note the one signed confirmation now, only when it holds
        the campaign's current values (`_confirmation_values`); more than one, a signature that fails or other values
        is damage (`CampaignDamaged`, AN-12). Returns the campaign document."""
        doc = self.campaigns.get(campaign_id)
        if doc.get("confirmation") is not None:
            return doc
        signed = [env for env in self.campaigns.records(campaign_id) if env.get("kind") == "campaign_confirmation"]
        if not signed:
            return doc
        rel = self.campaigns._rel(campaign_id)
        if len(signed) != 1:
            raise _confirmation_damaged(rel)
        try:
            record = signing.verify(signed[0], self.key.public_key(), kind="campaign_confirmation")
        except Refused:
            raise _confirmation_damaged(rel) from None
        if {k: v for k, v in record.items() if k not in ("sentence", "peer_uid", "utc")} != \
                self._confirmation_values(doc):
            raise _confirmation_damaged(rel)
        doc = {**doc, "confirmation": signing.envelope_sha256(signed[0])}
        self.campaigns.update(campaign_id, doc)
        return doc

    def campaign_confirm(self, campaign_id: str, sentence: str, peer_uid: int) -> dict:
        """Record and sign the owner's confirmation of the campaign (`campaign_confirmation`): the claim (scorer,
        direction and margins), every data file's hash and sizes, every regression set's name, scorer and margin (or
        the waiver), the caps, the GPU budget with its round and closing estimates and the start files. The sentence
        shown to the person must name each value of `_confirmation_tokens` (as whole tokens: the claim's scorer and
        direction, both margins, max_rounds, max_consecutive_fails, gpu_hours, every start file's sha256, the target's
        sha256 and sealed size, each regression set's name, sha256, size, margin and scorer, and the decoding mode,
        temperature and samples per item of the deployment it was opened with, else that the mode is not pinned until
        round 1: `texts.decoding_tokens`), and `accept_inconclusive` or `no-regression-guard` when the campaign uses
        them. A campaign with no regression set and no waiver is
        refused. Returns the envelope; the same confirmation again returns the one on record. A confirmation signed
        before a stop is adopted (`_adopt_confirmation`); another sentence after it is refused."""
        with self._mutex:
            doc = self._adopt_confirmation(campaign_id)
            if peer_uid != self.owner_uid:
                raise _problem("AN-18", "peer", "the confirmation did not come from the owner uid",
                               "confirm the campaign as the user the keeper serves")
            if not (isinstance(sentence, str) and sentence.strip() and len(sentence) <= MAX_SENTENCE_CHARS):
                raise _problem("AN-18", "sentence", f"the sentence is not a text of 1 to {MAX_SENTENCE_CHARS} "
                               "characters", "send the plain sentence that was shown to the user")
            if doc["regression"] == []:
                raise _problem("AN-18", "regression", "the campaign has no regression set and the person did not "
                               "waive the regression guard", "add a regression set, or open the campaign with "
                               "no_regression_guard (the person's choice)")
            record = {**self._confirmation_values(doc), "sentence": sentence, "peer_uid": peer_uid}
            signed = [env for env in self.campaigns.records(campaign_id) if env.get("kind") == "campaign_confirmation"]
            same = [env for env in signed if {k: v for k, v in env["record"].items() if k != "utc"} == record]
            env = None
            if same:                                      # the same confirmation again (or after a crash): adopt it
                env = same[0]
            elif signed or doc["confirmation"] is not None:
                raise _problem(CAMPAIGN_RULE, "campaign", "the campaign was confirmed already",
                               "a confirmed campaign is fixed; open a new campaign on new data to change it")
            else:
                for what, value in self._confirmation_tokens(doc):
                    if not self._named(sentence, value):
                        raise _problem("AN-18", "sentence", f"the sentence does not name {what}",
                                       "show the person every data file's sha256, every sealed set's size, the "
                                       "claim's scorer and direction, the margins, the caps, the GPU budget, the start "
                                       "files' sha256, each regression set's name and scorer, the decoding mode and "
                                       "the options used (`campaign_confirmation_plan`), and send that sentence")
            self._campaign_ready(doc, peer_uid)
            if env is None:
                env = signing.sign(self.key, "campaign_confirmation", {**record, "utc": _utc_now()})
                self.campaigns.append_record(campaign_id, env)          # the commit point
            digest = signing.envelope_sha256(env)
            if doc["confirmation"] is None:
                self.campaigns.update(campaign_id, {**doc, "confirmation": digest})
            elif doc["confirmation"] != digest:
                raise _problem(CAMPAIGN_RULE, "campaign", "the campaign was confirmed already",
                               "a confirmed campaign is fixed; open a new campaign on new data to change it")
            return env

    def campaign_records(self, campaign_id: str) -> list[dict]:
        """Every envelope the keeper signed for the campaign, in order (design section 5.2): `campaign verify
        --keeper` checks that the campaign directory holds exactly these. Campaign-owned attempts and registrations
        are not among them (they reach the driver only in the signed campaign report)."""
        return self.campaigns.records(campaign_id)

    def campaign_status(self, campaign_id: str, peer_uid: int | None = None) -> dict:
        """What the agent may see of a campaign (design section 5.5): its state, chain head, each round's shown state
        (`SHOWN_ROUND_STATES`: planned, submitted, settled or abandoned; never FAIL versus INCONCLUSIVE) and one
        `accepted` bit, the caps, the alpha wealth of S and of C, `r_can_fund` (whether every regression set's ledger
        can still fund a round test and the closing test after it, `campaign_rules.r_can_fund`; null when the guard
        was waived: one bit, so no set's wealth or which set ran low is shown) and the GPU hours used (the
        driver-reported ones plus the keeper's own, two decimals); never a score, effect, interval or status
        reason. `state` is one of `CAMPAIGN_STATES`: a campaign whose signed confirmation cannot be adopted
        (`CampaignDamaged`) shows `damaged`, and its other ops refuse (AN-12). `keeper_mode` is the campaign's mode
        for this peer (`_campaign_mode`, AN-27) and `modes_seen` the modes recorded for it (`campaign_modes`), as
        `hello` states them for a project; a read records nothing."""
        with self._mutex:
            try:
                doc, damaged = self._sync_rounds(campaign_id), False
            except CampaignDamaged:
                doc, damaged = self.campaigns.get(campaign_id), True
            rounds = [{"n": r.get("n", i), "state": self._shown_state(r), "accepted": r.get("accepted") is True}
                      for i, r in enumerate(self.campaigns.rounds(campaign_id), 1)]
            regs = doc["regression"] if isinstance(doc["regression"], list) else []
            wealth = {"s": self._wealth(self._attempts(doc["target_sealed_id"])),
                      "c": self._wealth(self._attempts(doc["closing_sealed_id"])),
                      "r_can_fund": all(r_can_fund(self._wealth(self._attempts(r["sealed_id"]))) for r in regs)
                      if regs else None}
            shown = "damaged" if damaged else doc["status"] if doc["status"] != "open" or \
                doc["confirmation"] is not None else "awaiting_confirmation"
            return {"state": shown,
                    "chain_head": doc["chain_head"], "rounds": rounds, "caps": doc["caps"], "wealth": wealth,
                    "gpu_hours_used": _shown_hours(sum(self._gpu_seconds(doc)) / 3600.0),
                    "keeper_mode": self._campaign_mode(campaign_id, self._campaign_sets(doc), peer_uid),
                    "modes_seen": self.campaign_modes(campaign_id)}

    @staticmethod
    def _shown_state(r: dict) -> str:
        """A round's shown state: a round whose round test passed and whose regression check is still to run is
        `submitted` (pending regression); any other settled round is `settled`."""
        if r.get("state") == "passed" and r.get("accepted") is None:
            return "submitted"
        return SHOWN_ROUND_STATES.get(r.get("state"), "settled")

    # ---- campaign rounds: enrolment and the chain head (design section 5.2 changes 1, 3, 4; 5.3; 5.4) -------------

    def _sync_rounds(self, campaign_id: str) -> dict:
        """Bring each unfinished round up to the S ledger and the chain head up to the last accepted round; returns
        the campaign document. Derived from the attempt files (the commit points), so a stop between a grant or a
        settle and the round's update is repaired by the next call. A round whose project holds an S attempt is
        `submitted` while the attempt is open, else `passed`, `failed`, `inconclusive` or `crashed` (MISSING).
        `accepted` is True for a pass when the regression guard was waived, False for a non-pass, and stays None
        for a pass that the regression sets still have to hold. Only an accepted round moves the head. A
        confirmation signed but not noted is adopted first; one that cannot be is refused (`CampaignDamaged`)."""
        doc = self._adopt_confirmation(campaign_id)
        atts = None
        head = doc["start_files"]
        first = None                                 # the campaign's first granted attempt: it fixes the deployment
        for r in self.campaigns.rounds(campaign_id):
            if first is None and doc.get("deployment") is None and r["state"] not in ("planned", "abandoned"):
                atts = self._attempts(doc["target_sealed_id"]) if atts is None else atts
                first = next((a for a in atts if a.get("project_id") == r["project_id"]), None)
            if r["state"] in ("planned", "submitted"):
                atts = self._attempts(doc["target_sealed_id"]) if atts is None else atts
                mine = [a for a in atts if a.get("project_id") == r["project_id"]]
                if mine:
                    att = mine[0]
                    if first is None and doc.get("deployment") is None:
                        first = att
                    new = {**r, "attempt_id": att["attempt_id"], "baseline_files": att.get("baseline_files"),
                           "candidate_files": att.get("candidate_files"), "state": "submitted"}
                    if att.get("summary") is not None:
                        status = att["summary"]["record"]["status"]
                        new["state"] = ROUND_STATES.get(status, "crashed")
                        new["accepted"] = (doc["regression"] == "waived" or None) if status == gates.PASS else False
                    if new != r:
                        self.campaigns.put_round(campaign_id, r["n"], new)
                    r = new
            if r.get("accepted") is True:
                head = r["candidate_files"]
        update = {}
        if doc["chain_head"] != head:
            update["chain_head"] = head
        if doc.get("deployment") is None and first is not None:
            update["deployment"] = _deployment(
                self._stored_registration(first["project_id"], first["registration_hash"])["registration"])
        if update:
            doc = {**doc, **update}
            self.campaigns.update(campaign_id, doc)
        return doc

    def _settled_rounds(self, campaign_id: str) -> dict:
        """`_sync_rounds` after settling an attempt on S that a crash left open (`_settle_open`, as `evaluate`,
        `gate` and `report` do: gated when its per-item records were stored, else not passed), so the ops that admit
        the next round (`campaign_approve_round`, `campaign_round_open`) find a crashed round finished without its
        project's `report`. A damaged campaign is refused before anything is settled."""
        doc = self._sync_rounds(campaign_id)
        self._settle_open(doc["target_sealed_id"])
        return self._sync_rounds(campaign_id)

    @staticmethod
    def _check_deployment(campaign: dict, reg: dict) -> None:
        """Spec section 5.3: the sampler (decoding, temperature, max tokens, every sampler field), the eval seeds and
        the samples per item are fixed by the deployment the campaign was opened with, else by its first granted
        attempt, and identical in every round; refused (AN-8) naming the differing fields only."""
        pinned = campaign.get("deployment")
        if pinned is None:
            return
        mine = _deployment(reg)
        diff = sorted(f"sampler.{k}" for k in set(pinned["sampler"]) | set(mine["sampler"])
                      if pinned["sampler"].get(k, _MISSING) != mine["sampler"].get(k, _MISSING))
        diff += [f"clause.{k}" for k in ("eval_seeds", "samples_per_item") if pinned[k] != mine[k]]
        if diff:
            raise _problem("AN-8", f"registration.{diff[0]}", f"the registration's {', '.join(diff)} differ from the "
                           "campaign's pinned deployment (the one confirmed when it was created, else its first "
                           "round's); every round uses the same sampler and evaluation seeds",
                           "register with the sampler, eval_seeds and samples_per_item the campaign pinned")

    def _round_approval(self, campaign_id: str, n: int) -> dict | None:
        """The person's signed approval of round n (`round_open`, step `approval`, from the owner uid), or None.
        `campaign_approve_round` writes it; one approval serves its round number only."""
        public = self.key.public_key()
        for env in self.campaigns.records(campaign_id):
            if env.get("kind") != "round_open":
                continue
            try:
                rec = signing.verify(env, public, kind="round_open")
            except Refused:
                continue
            if rec.get("step") == "approval" and rec.get("campaign_id") == campaign_id and rec.get("round") == n \
                    and rec.get("peer_uid") == self.owner_uid:
                return env
        return None

    def _gpu_seconds(self, doc: dict) -> tuple[int, int]:
        """(driver-reported, keeper) GPU seconds the campaign used so far: the driver's running total of every round,
        abandoned rounds too (`campaign_account_gpu`), and the keeper's own inference GPU seconds of every granted
        attempt on S, C and the regression sets: a gated one's from its signed gate record (`_keeper_compute`, as the
        report sums them), an open one's (any open attempt on these sets, whichever project or campaign test holds
        it) from the containers it ran so far, which are the rows its settle will sign. So status shows the hours
        rising after each arm's container, before the settle, and the hours a plan shows before an open attempt is
        settled are those `campaign_approve_round` finds after it settles that attempt: the approval sentence does
        not go stale."""
        driver = sum(int(r.get("driver_gpu_seconds") or 0) for r in self.campaigns.rounds(doc["campaign_id"]))
        atts = [a for x in self._campaign_sets(doc) for a in self._attempts(x)]
        gated = [a for a in atts if a.get("gate_record") is not None]
        running = sum(int(r.get("gpu_seconds") or 0) for a in atts if a.get("gate_record") is None
                      for r in (a.get("inference") or []))
        return driver, _keeper_compute(gated)["gpu_seconds"] + running

    def _round_gpu_hours(self, doc: dict) -> tuple[float, float, float]:
        """(GPU hours left, one round's hours, the closing arms' hours) for `admit_round`'s GPU reserve (design
        section 5.10): the confirmed budget minus the driver-reported and the keeper's GPU hours so far."""
        driver, keeper = self._gpu_seconds(doc)
        if "round_gpu_hours" in doc:
            round_hours, closing_hours = doc["round_gpu_hours"], doc["closing_gpu_hours"]
        else:                                                   # a campaign stored before the estimates existed
            round_hours, closing_hours = _gpu_estimates(doc["gpu_hours"], doc["caps"]["max_rounds"])
        return doc["gpu_hours"] - (driver + keeper) / 3600.0, round_hours, closing_hours

    @staticmethod
    def _check_campaign_open(doc: dict) -> None:
        if doc["confirmation"] is None or doc["status"] != "open":
            raise _problem(CAMPAIGN_RULE, "campaign", "the campaign is not confirmed and open",
                           "confirm the campaign first (the person's step); a closed campaign takes no round")

    def _check_approval_sentence(self, sentence: str, named: tuple[tuple[str, Any], ...]) -> None:
        """Refused (AN-18) unless the approval sentence names each value of `named` (`(what, value)` pairs)."""
        for what, value in named:
            if not self._named(sentence, value):
                raise _problem("AN-18", "sentence", f"the sentence does not name {what}",
                               "show the person the campaign, the round number, the round's GPU hours estimate "
                               "and the GPU hours left (`campaign_round_plan`), and send that sentence")

    def _campaign_policy(self, doc: dict, peer_uid: int | None) -> None:
        """The campaign's mode policy (AN-28) for `peer_uid`, checked without recording the mode: a round op checks
        it before it settles a crashed attempt, so a refused peer leaves the attempt as it was; the op's
        `_campaign_ready` records the mode once nothing else can refuse it."""
        self._campaign_begin(doc["campaign_id"], self._campaign_sets(doc), peer_uid, self._campaign_require(doc),
                             record=False)

    def _admit_next(self, doc: dict, rounds: list[dict]) -> int:
        """The next round's number when the earlier rounds are finished and `campaign_rules.admit_round` admits it
        (sealed attempts: granted ones only, an abandoned round does not count; the consecutive-fail cap; S and R
        wealth; the GPU reserve); refused (AN-37) otherwise."""
        busy = [r["n"] for r in rounds if r["state"] in ("planned", "submitted") or
                (r["state"] == "passed" and r.get("accepted") is None)]
        if busy:
            raise _problem(CAMPAIGN_RULE, "round", f"round {busy[0]} is not finished",
                           "finish that round (evaluate and gate) or abandon it before it is submitted")
        settled = [r for r in rounds if r["state"] != "abandoned"]
        fails = 0
        for r in reversed(settled):
            if r.get("accepted") is True:
                break
            fails += 1
        regs = doc["regression"] if isinstance(doc["regression"], list) else []
        left, round_hours, closing_hours = self._round_gpu_hours(doc)
        problems = admit_round(
            rounds_submitted=len(settled), consecutive_fails=fails,
            caps=Caps(max_rounds=doc["caps"]["max_rounds"],
                      max_consecutive_fails=doc["caps"]["max_consecutive_fails"]),
            s_wealth=self._wealth(self._attempts(doc["target_sealed_id"])),
            r_wealths=[self._wealth(self._attempts(r["sealed_id"])) for r in regs],
            gpu_hours_left=left, round_gpu_hours=round_hours, closing_gpu_hours=closing_hours,
            any_passed=any(r.get("accepted") is True for r in rounds))
        if problems:
            raise Refused(problems)
        return len(rounds) + 1

    def _round_plan(self, doc: dict, n: int) -> dict:
        driver, keeper = self._gpu_seconds(doc)
        left, round_hours, closing_hours = self._round_gpu_hours(doc)
        # the rounds whose driver GPU seconds never reached the keeper count 0 in the hours used: listed by number
        # (counts only) so the person sees an under-reported budget
        missing = [r["n"] for r in self.campaigns.rounds(doc["campaign_id"]) if r.get("driver_gpu_seconds") is None]
        return {"campaign_id": doc["campaign_id"], "round": n, "gpu_hours": doc["gpu_hours"],
                "gpu_hours_used": _shown_hours((driver + keeper) / 3600.0),
                "driver_gpu_hours": _shown_hours(driver / 3600.0), "keeper_gpu_hours": _shown_hours(keeper / 3600.0),
                "driver_gpu_not_reported": missing,
                "gpu_hours_left": _shown_hours(left), "round_gpu_hours": _shown_hours(round_hours),
                "closing_gpu_hours": _shown_hours(closing_hours)}

    def campaign_round_plan(self, campaign_id: str) -> dict:
        """What the person is shown before approving the next round (design section 5.10): its number, the GPU
        budget, the hours used (driver-reported and the keeper's own), the hours left and the round's and the
        closing arms' estimates, in hours with two decimals, and the rounds whose driver GPU hours were never
        reported (`driver_gpu_not_reported`, round numbers). GPU numbers only, nothing from a sealed set. Returns
        `{campaign_id, round, gpu_hours, gpu_hours_used, driver_gpu_hours, keeper_gpu_hours, driver_gpu_not_reported,
        gpu_hours_left, round_gpu_hours, closing_gpu_hours}`."""
        with self._mutex:
            doc = self._sync_rounds(campaign_id)
            return self._round_plan(doc, len(self.campaigns.rounds(campaign_id)) + 1)

    def campaign_approve_round(self, campaign_id: str, n: int, sentence: str, peer_uid: int | None) -> dict:
        """The person's approval of round n (design section 5.10, owner decision 6), from the owner uid only (the
        CLI step, like `campaign_confirm`; no MCP tool wraps it). Only the next round of a confirmed, open campaign
        whose earlier rounds are finished and that `admit_round` admits can be approved. The sentence shown to the
        person must name the campaign, the round number, the round's GPU hours estimate and the GPU hours left (as
        `campaign_round_plan` shows them, whole tokens). Signs a `round_open` envelope with step `approval` into the
        campaign's records. One approval per round: the same approval again returns the one on record, another one
        is refused, and an opened round's approval is used up (`campaign_round_open` names it). An attempt on S that
        a crash left open is settled (`_settled_rounds`) after every check that does not need it (the owner uid,
        the arguments, the sentence's campaign and round, the rounds on record, the campaign's state and its mode
        policy), so a refusal for any of those settles nothing, and before the checks that read the settled round
        (`_admit_next`, and the GPU hours the sentence names). Returns the envelope."""
        with self._mutex:
            doc = self._sync_rounds(campaign_id)
            if peer_uid != self.owner_uid:
                raise _problem("AN-18", "peer", "the approval did not come from the owner uid",
                               "approve the round as the user the keeper serves")
            if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
                raise _problem(CAMPAIGN_RULE, "round", "the round is not a positive whole number",
                               "send the number of the round to approve")
            if not (isinstance(sentence, str) and sentence.strip() and len(sentence) <= MAX_SENTENCE_CHARS):
                raise _problem("AN-18", "sentence", f"the sentence is not a text of 1 to {MAX_SENTENCE_CHARS} "
                               "characters", "send the plain sentence that was shown to the user")
            rounds = self.campaigns.rounds(campaign_id)
            if any(r["n"] == n for r in rounds):
                raise _problem(CAMPAIGN_RULE, "round",
                               f"round {n} was opened already; an approval serves one round once",
                               "approve the next round (`campaign_round_plan` names it)")
            stored = self._round_approval(campaign_id, n)
            if stored is not None:
                rec = signing.verify(stored, self.key.public_key(), kind="round_open")
                if rec.get("sentence") == sentence:                 # the same approval again (or after a stop)
                    self._campaign_ready(doc, peer_uid)
                    return stored
                raise _problem(CAMPAIGN_RULE, "approval", f"round {n} was approved already",
                               "open the round with the approval on record; each round is approved once")
            self._check_campaign_open(doc)
            if n != len(rounds) + 1:
                raise _problem(CAMPAIGN_RULE, "round", f"round {n} is not the campaign's next round",
                               "approve the next round (`campaign_round_plan` names it)")
            self._check_approval_sentence(sentence, (("the campaign", campaign_id), ("the round number", n)))
            self._campaign_policy(doc, peer_uid)
            doc = self._settled_rounds(campaign_id)              # the checks below read the settled round
            self._admit_next(doc, self.campaigns.rounds(campaign_id))
            plan = self._round_plan(doc, n)
            self._check_approval_sentence(sentence, (("the round's GPU hours estimate", plan["round_gpu_hours"]),
                                                     ("the GPU hours left", plan["gpu_hours_left"])))
            self._campaign_ready(doc, peer_uid)
            env = signing.sign(self.key, "round_open", {
                "campaign_id": campaign_id, "round": n, "step": "approval", "sentence": sentence,
                "peer_uid": peer_uid, "round_gpu_hours": plan["round_gpu_hours"],
                "closing_gpu_hours": plan["closing_gpu_hours"], "gpu_hours_left": plan["gpu_hours_left"],
                "utc": _utc_now()})
            self.campaigns.append_record(campaign_id, env)
            return env

    def campaign_account_gpu(self, campaign_id: str, n: int, gpu_seconds: int, peer_uid: int | None = None) -> dict:
        """The driver's GPU seconds of round n so far (AN-10: the driver's numbers, cooperative, not checked by the
        keeper), a running total from its backend's job records: the same total again changes nothing, a larger one
        replaces it, a smaller one is refused. Any round the campaign opened counts, an abandoned one too; nothing
        is taken once the campaign is closing. The totals count against the GPU budget (`admit_round`'s reserve)
        and the campaign report lists them as `driver-reported`. Returns `{round, gpu_seconds, source,
        gpu_hours_used, gpu_hours_left}`."""
        if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
            raise _problem(CAMPAIGN_RULE, "round", "the round is not a positive whole number",
                           "send a round number it opened")
        if not (isinstance(gpu_seconds, int) and not isinstance(gpu_seconds, bool) and
                0 <= gpu_seconds <= MAX_COMPUTE):
            raise _problem("AN-10", "gpu_seconds", "gpu_seconds is not a whole number >= 0",
                           "send the round's GPU seconds so far from the backend's job records")
        with self._mutex:
            doc = self._sync_rounds(campaign_id)
            if doc["status"] != "open":
                raise _problem(CAMPAIGN_RULE, "campaign",
                               "the campaign is closing or closed, so it takes no more GPU time",
                               "report GPU time before the campaign is closed")
            found = [r for r in self.campaigns.rounds(campaign_id) if r["n"] == n]
            if not found:
                raise _problem(CAMPAIGN_RULE, "round",
                               "the campaign has no such round", "send a round number it opened")
            r = found[0]
            if self._project(r["project_id"]).get("enrolment") != {"campaign_id": campaign_id, "round": n}:
                raise _damaged(f"{self._project_rel(r['project_id'])}/project.json")
            before = int(r.get("driver_gpu_seconds") or 0)
            if gpu_seconds < before:
                raise _problem("AN-10", "gpu_seconds", "gpu_seconds is below the round's total reported before",
                               "send the round's running total, not the time since the last report")
            self._campaign_ready(doc, peer_uid, enforce=False)     # the driver's own numbers: never refused for mode
            if gpu_seconds > before or r.get("driver_gpu_seconds") is None:     # a first 0 is reported too
                self.campaigns.put_round(campaign_id, n, {**r, "driver_gpu_seconds": gpu_seconds})
            plan = self._round_plan(doc, n)
            return {"round": n, "gpu_seconds": gpu_seconds, "source": DRIVER_REPORTED,
                    "gpu_hours_used": plan["gpu_hours_used"], "gpu_hours_left": plan["gpu_hours_left"]}

    def campaign_round_open(self, campaign_id: str, project_id: str, peer_uid: int | None = None) -> dict:
        """Open the next round of a confirmed, open campaign for a project that has taken in nothing else and held
        no attempt: the earlier rounds are finished, `campaign_rules.admit_round` admits it (sealed attempts, the
        consecutive-fail cap, S and R wealth, GPU reserve) and the person approved this round
        (`campaign_approve_round`). Signs the `round_open` envelope (it names the approval it uses up), stores the
        round (`planned`, start files = the chain head) and enrols the project. The same open again returns the
        stored round. An attempt on S that a crash left open is settled (`_settled_rounds`) after every check that
        does not need it (the campaign's state, a fresh project, the person's approval of the next round number and
        the mode policy), so a refusal for any of those settles nothing, and before `_admit_next`, which reads the
        settled round. Returns `{round, start_files, round_open}`."""
        with self._mutex:
            doc = self._sync_rounds(campaign_id)
            project = self._project(project_id)
            rounds = self.campaigns.rounds(campaign_id)
            for r in rounds:
                if r["project_id"] == project_id and r["state"] == "planned":       # the same open again
                    self._campaign_ready(doc, peer_uid)
                    self.campaigns.append_record(campaign_id, r["open_envelope"])   # lost by a stop, if so
                    self._enrol(project_id, campaign_id, r["n"], r["open_envelope"])
                    return {"round": r["n"], "start_files": r["start_files"], "round_open": r["open_envelope"]}
            self._check_campaign_open(doc)
            if project.get("enrolment") is not None or project.get("attempts") or \
                    project.get("data_sha256") is not None:
                raise _problem(CAMPAIGN_RULE, "project", "a round needs a new project: this one was enrolled before, "
                               "holds a sealed attempt or has taken in data", "open a new project for the round")
            n = len(rounds) + 1                          # the number `_admit_next` returns when it admits the round
            approval = self._round_approval(campaign_id, n)
            if approval is None:
                raise _problem(CAMPAIGN_RULE, "approval", f"the person has not approved round {n}",
                               "ask the person to approve the round (`campaign_approve_round`), then open it")
            self._campaign_policy(doc, peer_uid)
            doc = self._settled_rounds(campaign_id)              # `_admit_next` reads the settled round
            n = self._admit_next(doc, self.campaigns.rounds(campaign_id))
            self._campaign_ready(doc, peer_uid)                    # AN-28: the round project spends on S
            env = signing.sign(self.key, "round_open", {
                "campaign_id": campaign_id, "round": n, "step": "open", "project_id": project_id,
                "start_files": doc["chain_head"], "approval_sha256": signing.envelope_sha256(approval),
                "utc": _utc_now()})
            self.campaigns.put_round(campaign_id, n, {
                "n": n, "project_id": project_id, "start_files": doc["chain_head"], "state": "planned",
                "accepted": None, "attempt_id": None, "baseline_files": None, "candidate_files": None,
                "open_envelope": env})                                             # the commit point
            self.campaigns.append_record(campaign_id, env)
            self._enrol(project_id, campaign_id, n, env)
            return {"round": n, "start_files": doc["chain_head"], "round_open": env}

    def _enrol(self, project_id: str, campaign_id: str, n: int, open_envelope: dict) -> None:
        """Enrol the project, then append the round's `round_open` envelope (it names the project) to the project's
        records: `verify` binds the project's round result to that round offline."""
        doc = self._project(project_id)
        enrolment = {"campaign_id": campaign_id, "round": n}
        if doc.get("enrolment") != enrolment:
            self._save_project({**doc, "enrolment": enrolment})
        self._append_copy(project_id, open_envelope)

    def _append_copy(self, project_id: str, env: dict) -> None:
        """Append an envelope that also lives in a campaign's records to the project's records unless the project's
        own records hold it (`_append_record` dedupes on the keeper-wide index)."""
        digest = signing.envelope_sha256(env)
        rel = f"{self._project_rel(project_id)}/records.jsonl"
        if digest not in self._signed or \
                digest not in {signing.envelope_sha256(e) for e in self._read_records(rel)}:
            self._append(rel, env)
            self._signed.add(digest)

    def campaign_round_abandon(self, campaign_id: str, n: int, peer_uid: int | None = None) -> dict:
        """Abandon round n before it is submitted (no sealed attempt was granted): it spends no alpha and does not
        count as a sealed attempt. After the grant the round runs to its result (AN-37)."""
        if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
            raise _problem(CAMPAIGN_RULE, "round", "the round is not a positive whole number",
                           "send a round number it opened")
        with self._mutex:
            doc = self._sync_rounds(campaign_id)
            found = [r for r in self.campaigns.rounds(campaign_id) if r["n"] == n]
            if not found:
                raise _problem(CAMPAIGN_RULE, "round",
                               "the campaign has no such round", "send a round number it opened")
            r = found[0]
            if r["state"] in ("planned", "abandoned"):         # spends nothing: never refused for mode
                self._campaign_ready(doc, peer_uid, enforce=False)
            if r["state"] == "planned":
                r = {**r, "state": "abandoned", "accepted": False}
                self.campaigns.put_round(campaign_id, n, r)
            if r["state"] != "abandoned":
                raise _problem(CAMPAIGN_RULE, "round",
                               f"round {n} was submitted (a sealed attempt was granted), so it can "
                               "no longer be abandoned", "gate the attempt; its result settles the round")
            return {"round": n, "state": "abandoned"}

    def campaign_round_base(self, project_id: str) -> dict:
        """The chain head a round project's baseline must list, addressed by the enrolled project itself, so a
        pipeline stage that only knows its project gets it without a path from the agent: `{round, files}`, `files`
        the `[{name, sha256}]` the round was opened on (round 1: the start files; later: the last accepted round's
        candidate files). Refused (AN-37) for a project that is not enrolled in a round and for a round that is no
        longer planned in an open campaign (only a planned round still trains from its base). Read-only (the round
        sync repairs what a stop left, as `campaign_status` does); file names and hashes only, as `campaign_status`
        shows the chain head."""
        with self._mutex:
            enrolment = self._project(project_id).get("enrolment")
            if enrolment is None:
                raise _problem(CAMPAIGN_RULE, "project", "the project is not enrolled in a campaign round",
                               "run the pipeline in the round's project (`gatedtrain campaign round-open`)")
            campaign_id = enrolment["campaign_id"]
            doc = self._sync_rounds(campaign_id)
            found = [r for r in self.campaigns.rounds(campaign_id) if r["n"] == enrolment["round"]]
            if not found or found[0]["project_id"] != project_id:
                raise _damaged(f"{self._project_rel(project_id)}/project.json")
            rnd = found[0]
            if doc["status"] != "open" or rnd["state"] != "planned":
                raise _problem(CAMPAIGN_RULE, "round",
                               f"round {rnd['n']} is not a planned round of an open campaign, so "
                               "it has no base to train from", "open the next round for a new project")
            return {"round": rnd["n"], "files": [{"name": name, "sha256": sha} for name, sha in rnd["start_files"]]}

    def campaign_round_sizes(self, project_id: str) -> dict:
        """The campaign's set sizes as an enrolled round project's `intake_seal` plan shows them,
        addressed by the enrolled project like `campaign_round_base`: `{round, n_unique, n_sealed_each, train_rows,
        regression: [{name, n_sealed}]}`, counts only, from the values the person confirms
        (`_confirmation_values`). Refused under the campaign rule for a project that is not enrolled in a round.
        Read-only."""
        with self._mutex:
            enrolment = self._project(project_id).get("enrolment")
            if enrolment is None:
                raise _problem(CAMPAIGN_RULE, "project", "the project is not enrolled in a campaign round",
                               "run the pipeline in the round's project (`gatedtrain campaign round-open`)")
            values = self._confirmation_values(self._adopt_confirmation(enrolment["campaign_id"]))
            target, regs = values["target"], values["regression"]
            return {"round": enrolment["round"], "n_unique": target["n_unique"],
                    "n_sealed_each": target["n_sealed_each"], "train_rows": target["train_rows"],
                    "regression": [{"name": r["name"], "n_sealed": r["n_sealed"]}
                                   for r in (regs if isinstance(regs, list) else [])]}

    def _enrolled_round(self, doc: dict, rec: dict) -> dict | None:
        """At `evaluate`, before anything is spent: None for a project outside any campaign; the project's round for
        an enrolled one; refused (AN-8) for a project that is not enrolled but whose set belongs to a campaign."""
        campaign = self._campaign_of(rec)
        enrolment = doc.get("enrolment")
        if campaign is None and enrolment is None:
            return None
        if enrolment is None or enrolment["campaign_id"] != campaign or rec.get("closing_sealed_id") is None:
            raise _problem("AN-8", "project", f"the sealed set belongs to campaign {campaign}; only a project "
                           "enrolled for one of its rounds is evaluated on it",
                           "open a round for a new project (campaign_round_open), or " + NEW_DATA_FIX)
        if doc["sealed_id"] != rec["sealed_id"]:          # C and R are tested by the campaign only (design 5.2)
            raise _problem("AN-8", "project", "a round project is evaluated on its campaign's round set only; the "
                           "closing and regression sets are tested by the campaign itself",
                           "take in the campaign's target data in the round project (intake), then evaluate")
        self._sync_rounds(enrolment["campaign_id"])
        found = [r for r in self.campaigns.rounds(enrolment["campaign_id"]) if r["n"] == enrolment["round"]]
        if not found or found[0]["project_id"] != doc["project_id"]:
            raise _damaged(f"{self._project_rel(doc['project_id'])}/project.json")
        return found[0]

    # ---- rootful-access detection (AN-21)------------------------------------------------------------------------

    def detect_root_docker(self) -> list[str]:
        """The current detection's reasons ([] without a detector); a detector that fails counts as positive."""
        if self.root_docker is None:
            return []
        try:
            return list(self.root_docker())
        except Exception as exc:                     # fail closed
            return [f"the rootful-access detection failed ({type(exc).__name__}): counted as rootful access"]

    def root_docker_seen(self, sealed_id: str) -> dict | None:
        """The set's `root_docker_seen` record (`{first_utc, reasons}`), or None."""
        return self._read_json(f"{self._set_rel(sealed_id)}/root_docker_seen.json", SCHEMA_ROOT_DOCKER_SEEN)

    def _open_sets(self) -> list[str]:
        """The ids of the sealed sets that hold their items and are not closed."""
        d = self.dir / "sets"
        names = sorted(p.name for p in d.iterdir()) if d.is_dir() else []
        return [f"sha256:{n}" for n in names if re.fullmatch(r"[0-9a-f]{64}", n)
                and os.path.lexists(d / n / "items.json") and not self._closed(f"sha256:{n}")]

    def record_root_docker(self, reasons: list[str]) -> None:
        """A positive detection: write `root_docker_seen` once on every open set that has
        none; closed sets and existing records stay as they are. Nothing for an empty `reasons`."""
        if not reasons:
            return
        with self._mutex:
            for sealed_id in self._open_sets():
                if self.root_docker_seen(sealed_id) is None:
                    self._write_json(f"{self._set_rel(sealed_id)}/root_docker_seen.json", {
                        "schema": SCHEMA_ROOT_DOCKER_SEEN, "schema_version": STATE_SCHEMA_VERSION,
                        "sealed_id": sealed_id, "first_utc": _utc_now(), "reasons": list(reasons)})

    def _check_set(self, sealed_id: str, reasons: list[str] | None = None) -> bool:
        """Run the detection (or take `reasons`) and record a positive result on every open set; True when the set
        was ever seen with rootful access (recorded) or the detection is positive now."""
        reasons = self.detect_root_docker() if reasons is None else reasons
        self.record_root_docker(reasons)
        return self.root_docker_seen(sealed_id) is not None or bool(reasons)

    def _guarantee(self, sealed_id: str) -> str:
        """The guarantee for the set (its recorded detection; run `_check_set` first)."""
        return texts.sealed_guarantee(self.keeper_uid, self.owner_uid,
                                      root_docker=self.root_docker_seen(sealed_id) is not None,
                                      mode=self.set_mode(sealed_id, self._peer_uid))

    def root_docker_for(self, project_id: str, reasons: list[str]) -> tuple[bool, list[str]]:
        """`hello` for a project: (rootful access now or recorded on the project's set, the
        reasons: the current ones, else the recorded ones with their first time). A project the keeper does not know,
        or one without a sealed set yet, reports the current state. For a campaign id, the campaign's sets
        (S, C and every R) are the project's set: any of them recorded counts."""
        with self._mutex:
            doc = self._read_json(f"{self._project_rel(project_id)}/project.json", SCHEMA_PROJECT)
            sealed_id = doc.get("sealed_id") if doc is not None else None
            campaign = self.campaigns._load(project_id) if doc is None else None
            sets = [sealed_id] if sealed_id else self._campaign_sets(campaign) if campaign is not None else []
            if not sets:
                return bool(reasons), list(reasons)
            if not any([self._check_set(x, reasons) for x in sets]):
                return False, []
            if reasons:
                return True, list(reasons)
            seen = next((r for r in (self.root_docker_seen(x) for x in sets) if r is not None), None)
            if seen is None:                     # a set counted as rootful without its record: no reasons to show
                return True, []
            return True, [f"recorded on this sealed set at {seen.get('first_utc')}: {r}"
                          for r in seen.get("reasons", [])]

    # ---- keeper mode (AN-27, AN-28) -------------------------------------------------------------------------------

    def observe_mode(self, peer_uid: int | None = None) -> dict:
        """`modes.observe` of this keeper now: its uids, its state directory and, per connection, the peer."""
        return modes.observe(self.keeper_uid, self.owner_uid, os.stat(self.dir), peer_uid)

    def mode_seen(self, sealed_id: str) -> dict | None:
        """The set's `mode_seen` record, or None."""
        return self._read_json(f"{self._set_rel(sealed_id)}/mode_seen.json", SCHEMA_MODE_SEEN)

    def modes_seen(self, sealed_id: str) -> list[dict]:
        """The modes recorded on the set, `[{mode, first_utc, fingerprint}]` in first-seen order."""
        return self._modes_in(f"{self._set_rel(sealed_id)}/mode_seen.json")

    def _modes_in(self, rel: str) -> list[dict]:
        doc = self._read_json(rel, SCHEMA_MODE_SEEN)
        return list(doc["modes"]) if doc is not None else []

    def _add_mode(self, rel: str, ident: dict, mode: str) -> None:
        """Append `mode` to the `mode_seen` record at `rel` (`ident`: whose record it is) once."""
        if any(m["mode"] == mode for m in self._modes_in(rel)):
            return
        entries = [*self._modes_in(rel), {"mode": mode, "first_utc": _utc_now(),
                                          "fingerprint": signing.fingerprint(self.key)}]
        self._write_json(rel, {"schema": SCHEMA_MODE_SEEN, "schema_version": STATE_SCHEMA_VERSION, **ident,
                               "modes": entries})

    def record_mode(self, sealed_id: str, mode: str) -> None:
        """Append `mode` to the set's `mode_seen` once (never changed or removed; a closed set is left as it is)."""
        with self._mutex:
            if not self._closed(sealed_id):
                self._add_mode(f"{self._set_rel(sealed_id)}/mode_seen.json", {"sealed_id": sealed_id}, mode)

    def _signed_modes(self, sealed_id: str) -> list[str]:
        """The `keeper_mode` of every signed claim on the set and every signed registration of a project on it, read
        from the keeper's own state: a second record of what the set was served in, so removing or restoring
        `mode_seen.json` cannot make the set stronger (AN-27). A value that is not a mode counts as `same_user`; a
        record that cannot be read is damaged (refused)."""
        found = [att["claim"].get("record", {}).get("keeper_mode") for att in self._raw_attempts(sealed_id)]
        projects = self.dir / "projects"
        for pdir in sorted(projects.iterdir()) if projects.is_dir() else []:
            doc = self._read_json(f"projects/{pdir.name}/project.json", SCHEMA_PROJECT)
            if doc is None or doc.get("sealed_id") != sealed_id:
                continue
            regs = pdir / "registrations"
            for path in sorted(regs.glob("*.json")) if regs.is_dir() else []:
                stored = self._read_json(f"projects/{pdir.name}/registrations/{path.name}", SCHEMA_REGISTRATION)
                record = stored.get("envelope", {}).get("record") if isinstance(stored, dict) else None
                found.append(record.get("keeper_mode") if isinstance(record, dict) else None)
        return [m if m in modes.MODES else modes.SAME_USER for m in found if m is not None]

    def set_mode(self, sealed_id: str, peer_uid: int | None = None) -> str:
        """The set's mode: the weakest ever recorded on it (`mode_seen`, and the `keeper_mode` of its signed claims and
        registrations) and the one observed now for `peer_uid` (so a set only ever gets weaker; a restart under a
        stronger observation never upgrades it, nor does deleting `mode_seen.json`)."""
        with self._mutex:
            seen = [m["mode"] for m in self.modes_seen(sealed_id)]
            return modes.weakest(self.observe_mode(peer_uid)["mode"], *seen, *self._signed_modes(sealed_id))

    def project_modes(self, project_id: str) -> list[str]:
        """The modes recorded on the project's sealed set (for `hello`), from the same two sources `set_mode` weighs:
        `mode_seen` and the `keeper_mode` of the signed claims and registrations, each mode once, in that order; []
        for an unknown project or one without a set yet. `hello` takes the weakest of these and the peer's
        observation, so it never states a mode stronger than the operations enforce."""
        with self._mutex:
            doc = self._read_json(f"{self._project_rel(project_id)}/project.json", SCHEMA_PROJECT)
            sealed_id = doc.get("sealed_id") if doc is not None else None
            if not sealed_id:
                return []
            found = [m["mode"] for m in self.modes_seen(sealed_id)] + self._signed_modes(sealed_id)
            return [m for i, m in enumerate(found) if m not in found[:i]]

    def _require(self, project_id: str) -> str:
        """The project's policy (AN-28); an enrolled round project also holds its campaign's (the stronger one wins),
        since its ops spend on the campaign's round set."""
        doc = self._project(project_id)
        own = doc.get("require_keeper_mode", modes.REQUIRE_ANY)
        enrolment = doc.get("enrolment")
        if enrolment is None:
            return own
        campaign = self._campaign_require(self.campaigns.get(enrolment["campaign_id"]))
        return modes.SEPARATE_USER if modes.SEPARATE_USER in (own, campaign) else modes.REQUIRE_ANY

    def _policy_owner(self, project_id: str) -> str:
        """Whose policy `_require` holds, for the AN-28 refusal: the project's own, else (an enrolled round project
        whose own policy is weaker) its campaign's."""
        doc = self._project(project_id)
        enrolment = doc.get("enrolment")
        if enrolment is None or doc.get("require_keeper_mode", modes.REQUIRE_ANY) == self._require(project_id):
            return "this project"
        return f"campaign {enrolment['campaign_id']}"

    def _begin(self, project_id: str, sealed_id: str, peer_uid: int | None, *, enforce: bool = False) -> str:
        """Start of an op that grants, settles or states something on the set: the mode observed for this peer is
        checked against the project's policy first when `enforce` (AN-28: a refused peer records nothing), then
        recorded on the set, and kept for the signed records and texts of this op."""
        with self._mutex:
            mode = self.set_mode(sealed_id, peer_uid)
            if enforce and not modes.satisfies(mode, self._require(project_id)):
                raise _problem(modes.RULE_POLICY, "keeper_mode", f"{self._policy_owner(project_id)} requires a "
                               f"{self._require(project_id)} keeper but this sealed set, as served to this peer, is "
                               f"{mode}",
                               "use a keeper under a separate OS user (`gatedtrain setup keeper --mode "
                               "separate-user`) and a new project, or create the project without "
                               "`--require-keeper-mode`")
            self.record_mode(sealed_id, self.observe_mode(peer_uid)["mode"])
            self._peer_uid, self._mode_now = peer_uid, mode
            return mode

    # ---- the keeper mode of a campaign (AN-27, AN-28) ----------------------------------------------------------------

    def _campaign_mode_rel(self, campaign_id: str) -> str:
        return f"{self.campaigns._rel(campaign_id)}/mode_seen.json"

    def campaign_modes_seen(self, campaign_id: str) -> list[dict]:
        """The modes the campaign's own ops were served in (`campaigns/<hex>/mode_seen.json`), `[{mode, first_utc,
        fingerprint}]` in first-seen order, appended once per mode and never removed."""
        return self._modes_in(self._campaign_mode_rel(campaign_id))

    @staticmethod
    def _campaign_require(doc: dict) -> str:
        """The campaign's policy `require_keeper_mode` (AN-28), fixed and signed at the open; `any` for a campaign
        opened before campaigns had one."""
        return doc.get("require_keeper_mode", modes.REQUIRE_ANY)

    def _campaign_mode(self, campaign_id: str, sets: list[str], peer_uid: int | None) -> str:
        """The campaign's mode for `peer_uid`: the weakest of this observation, the campaign's own `mode_seen` and
        `set_mode` of each of its sets (S, whose round projects record on it too, C and every R)."""
        seen = [m["mode"] for m in self.campaign_modes_seen(campaign_id)]
        return modes.weakest(self.observe_mode(peer_uid)["mode"], *seen,
                             *(self.set_mode(s, peer_uid) for s in sets))

    def campaign_modes(self, campaign_id: str) -> list[str]:
        """The modes recorded for the campaign (for `hello` and `campaign_status`, as `project_modes` for a project):
        its own `mode_seen`, then each set's `mode_seen` and signed claims and registrations, each mode once."""
        with self._mutex:
            doc = self.campaigns._load(campaign_id)
            if doc is None:
                return []
            found = [m["mode"] for m in self.campaign_modes_seen(campaign_id)]
            for sealed_id in self._campaign_sets(doc):
                found += [m["mode"] for m in self.modes_seen(sealed_id)] + self._signed_modes(sealed_id)
            return [m for i, m in enumerate(found) if m not in found[:i]]

    def _campaign_begin(self, campaign_id: str, sets: list[str], peer_uid: int | None, require: str, *,
                        enforce: bool = True, record: bool = True) -> str:
        """`_begin` for a campaign op: the campaign's mode for this peer (`_campaign_mode`) is checked against
        the campaign's policy `require` first when `enforce` (AN-28: a refused peer records nothing); then, when
        `record`, the observed mode is recorded on each of `sets` and, once the campaign is stored, in the campaign's
        own `mode_seen` (a closed campaign is left as it is); the mode is kept for the signed records and texts of
        this op, so no campaign op states the mode of the op before it."""
        with self._mutex:
            mode = self._campaign_mode(campaign_id, sets, peer_uid)
            if enforce and not modes.satisfies(mode, require):
                raise _problem(modes.RULE_POLICY, "keeper_mode", f"this campaign requires a {require} keeper but its "
                               f"sealed sets, as served to this peer, are {mode}",
                               "use a keeper under a separate OS user (`gatedtrain setup keeper --mode "
                               "separate-user`) and a new campaign, or create the campaign without "
                               "`--require-keeper-mode`")
            if record:
                now = self.observe_mode(peer_uid)["mode"]
                for sealed_id in sets:
                    self.record_mode(sealed_id, now)
                self._record_campaign_mode(campaign_id, now)
            self._peer_uid, self._mode_now = peer_uid, mode
            return mode

    def _record_campaign_mode(self, campaign_id: str, mode: str) -> None:
        """Append `mode` to the campaign's own `mode_seen` once, when the campaign is stored and not closed."""
        doc = self.campaigns._load(campaign_id)
        if doc is not None and doc.get("status") != "closed":
            self._add_mode(self._campaign_mode_rel(campaign_id), {"campaign_id": campaign_id}, mode)

    def _campaign_ready(self, doc: dict, peer_uid: int | None, *, enforce: bool = True) -> str:
        """`_campaign_begin` over every set of the stored campaign `doc` under its own policy."""
        return self._campaign_begin(doc["campaign_id"], self._campaign_sets(doc), peer_uid,
                                    self._campaign_require(doc), enforce=enforce)

    # ---- signed records -------------------------------------------------------------------------------------------

    def _sign_and_append(self, project_id: str, kind: str, record: dict) -> dict:
        env = signing.sign(self.key, kind, record)
        self._append(f"{self._project_rel(project_id)}/records.jsonl", env)
        self._signed.add(signing.envelope_sha256(env))
        return env

    def records(self, project_id: str) -> list[dict]:
        """Every envelope the keeper signed for the project, in order."""
        with self._mutex:
            self._project(project_id)
            return self._read_records(f"{self._project_rel(project_id)}/records.jsonl")

    def has_record(self, sha256: str) -> bool:
        with self._mutex:
            return isinstance(sha256, str) and sha256 in self._signed

    # ---- metric confirmation (AN-18) ------------------------------------------------------------------------------

    def _confirmations(self, project_id: str) -> list[dict]:
        return [env["record"] for env in self.records(project_id) if env.get("kind") == "metric_confirmation"]

    def confirm_metric(self, project_id: str, values: dict, sentence: str, peer_uid: int) -> dict:
        """Record and sign the owner's confirmation of the deciding metric (AN-18); returns the envelope."""
        with self._mutex:
            doc, _ = self._taken_in(project_id)
            if peer_uid != self.owner_uid:
                raise _problem("AN-18", "peer", "the confirmation did not come from the owner uid",
                               "run `gatedtrain keeper confirm` as the user the keeper serves")
            if not isinstance(values, dict) or set(values) - set(CONFIRMED_KEYS) or "scorer" not in values:
                raise _problem("AN-18", "values", "the confirmed values are not {scorer, scorer_params, direction, "
                               "margin}", "send the scorer, its parameters, the direction and the margin")
            spec = scorers.resolve(values["scorer"])
            params = scorers.evaluator_entry(spec, values.get("scorer_params", {})).get("params", {})
            direction = values.get("direction", spec.direction)
            if direction != spec.direction:
                raise _problem("AN-7", "direction", f"scorer {spec.name} is {spec.direction}",
                               f"use direction {spec.direction}, or pick another scorer")
            margin = values.get("margin")
            if not (_num(margin) and 0 <= margin <= MAX_MARGIN):
                raise _problem("AN-7", "margin", f"the margin is not a number from 0 to {MAX_MARGIN}",
                               "give the smallest gain that counts, as a fraction of the score (0.05 is 5 points)")
            if not (isinstance(sentence, str) and sentence.strip() and len(sentence) <= MAX_SENTENCE_CHARS):
                raise _problem("AN-18", "sentence", f"the sentence is not a text of 1 to {MAX_SENTENCE_CHARS} "
                               "characters", "send the plain sentence that was shown to the user")
            record = {"project_id": project_id, "sealed_id": doc["sealed_id"], "scorer": spec.name,
                      "scorer_params": params, "direction": direction, "margin": float(margin), "sentence": sentence,
                      "peer_uid": peer_uid}
            if spec.label_free:                      # AN-40: the statement the person was shown, as a hash
                record["statement_sha256"] = sha256_bytes(spec.label_free_statement.encode("utf-8"))
            if "role" in values or "clause" in values:           # AN-41: one confirmation per clause
                record.update(self._clause_confirmation(values, spec, float(margin), sentence))
            for env in self.records(project_id):            # the same confirmation again: the one on record
                if env.get("kind") == "metric_confirmation" and \
                        {k: v for k, v in env["record"].items() if k != "utc"} == record:
                    return env
            return self._sign_and_append(project_id, "metric_confirmation", {**record, "utc": _utc_now()})

    def _check_guard_confirmations(self, doc: dict, multi: dict, sup_spec: scorers.ScorerSpec, sup_params: dict) -> None:
        """AN-41 at `register`: each guard clause matches a confirmation of this project by role, name, scorer,
        parameters, direction and margin, and the superiority confirmation's sentence carries the clause-set sentence the
        keeper renders from the registered clauses, so the person saw every clause with its role and name."""
        rows = []
        for i, (c, ev) in enumerate(zip(multi["clauses"], multi["evaluators"])):
            spec, params = scorers.spec_for_evaluator(ev)
            rows.append(("superiority" if i == 0 else "guard", c["name"], spec.what, c["margin"]))
            if i == 0:
                continue
            if not self._confirmed(doc["project_id"], "guard", c["name"], spec, params, c.get("direction"),
                                   c.get("margin")):
                raise _problem(guards.RULE, f"registration.clauses[{i}]", f"no confirmation of this project matches the "
                               f"guard {c['name']!r} by role, name, scorer, parameters, direction and margin (a "
                               "confirmation of another clause cannot carry it)",
                               "confirm every clause (`gatedtrain keeper confirm`), then register again")
        want = texts.clause_set_sentence(rows)
        sup_confirmations = self._confirmed(doc["project_id"], "superiority", "superiority", sup_spec, sup_params,
                                            multi["clauses"][0].get("direction"), multi["clauses"][0].get("margin"))
        if not any(want in str(c.get("sentence", "")) for c in sup_confirmations):
            raise _problem(guards.RULE, "registration.clauses", "no confirmation of the superiority clause carries the "
                           "clause set sentence the keeper renders from the registered clauses, so the person did not "
                           "see every clause with its role and name", "confirm the metric again (`gatedtrain keeper "
                           "confirm`), which shows every clause")
        shown = texts.planning_sentence(self._guard_plan(doc, multi))
        if not any(want in str(c.get("sentence", "")) and shown in str(c.get("sentence", "")) for c in sup_confirmations):
            raise _problem(guards.RULE, "registration.clauses", "no confirmation of the superiority clause carries the "
                           "planning figures the keeper renders for the registered clauses and this sealed set, so the "
                           "person did not see the planned power", "confirm the metric again (`gatedtrain keeper "
                           "confirm`), which shows the planning figures")

    def _guard_plan(self, doc: dict, multi: dict) -> dict:
        """AN-41: the planning figures of a registration's clause set on its sealed set (`trust_stages.clause_plan`), from
        each clause's own scorer and margin and the pack that serves the registered generator."""
        served = registered_generator(multi)
        rows = []
        for i, (c, ev) in enumerate(zip(multi["clauses"], multi["evaluators"])):
            rows.append(("superiority" if i == 0 else "guard", c["name"], scorers.spec_for_evaluator(ev)[0].name,
                         c["margin"]))
        return clause_plan(rows, len(self._items(doc["sealed_id"])), served[0] if served else None)

    def _check_clause_set_binding(self, doc: dict, reg: dict) -> None:
        """AN-41: the clause set (roles, names, scorers, parameters, directions, margins) is bound to the sealed set at
        its first attempt; a registration of any project on that set with another clause set must be `post_hoc` (it then
        cannot PASS), so a weaker set is not tried in a second project after a failure. Applies when either side has
        guard clauses; what the bound set is, is not told."""
        atts = self._attempts(doc["sealed_id"])
        if not atts:
            return
        first = self._attempt_registration(atts[0])["registration"]
        if not (is_multi(first) or is_multi(reg)) or guards.clause_set(first) == guards.clause_set(reg):
            return
        if reg.get("post_hoc") is not True:
            raise _problem(guards.RULE, "registration", "this sealed set's first attempt bound another clause set "
                           "(clauses, scorers, parameters, directions, margins); a registration with a different one "
                           "is post hoc", "register it with post_hoc true (it cannot PASS), or register the bound set")

    @staticmethod
    def _clause_confirmation(values: dict, spec: scorers.ScorerSpec, margin: float, sentence: str) -> dict:
        """AN-41: the role and name a confirmation is for. A guard's scorer declares a guard, the name is the one it
        declares, the margin is within its `max_margin`, and the sentence carries the one the keeper renders from the
        scorer and the margin (a person who was shown something else confirmed something else)."""
        role, name = values.get("role"), values.get("clause")
        if role not in ("superiority", "guard") or not (isinstance(name, str) and guards.NAME_RE.fullmatch(name)):
            raise _problem(guards.RULE, "values", "a clause confirmation names a role (superiority or guard) and the "
                           "clause's name", "send `role` and `clause` with the scorer, direction and margin")
        if role == "superiority":
            if name != "superiority":
                raise _problem(guards.RULE, "values.clause", "the superiority clause is named `superiority`",
                               "name it so")
            return {"role": role, "clause": name}
        if spec.guard is None or name != spec.guard["name"]:
            raise _problem(guards.RULE, "values.clause", f"scorer {spec.name} declares no guard of this name, so it "
                           "cannot be confirmed as this guard", "confirm the guard the scenario pack declares")
        if margin > spec.guard["max_margin"]:
            raise _problem(guards.RULE, "values.margin", f"the guard's margin is above the pack's max_margin of "
                           f"{spec.guard['max_margin']:g} (the person may only lower it)", "confirm a lower margin")
        rendered = texts.guard_clause_sentence(name, spec.what, margin, spec.planning_sd)
        if rendered not in sentence:
            raise _problem(guards.RULE, "sentence", "the sentence does not carry the guard sentence the keeper renders "
                           "from the scorer and the margin", "show the person the keeper's sentence for this guard")
        return {"role": role, "clause": name, "rendered_sha256": sha256_bytes(rendered.encode("utf-8"))}

    def _confirmed(self, project_id: str, role: str, name: str, spec: scorers.ScorerSpec, params: dict,
                   direction: Any, margin: Any) -> list[dict]:
        """The project's confirmations of one clause: by role (a record without one is the superiority clause's),
        name, scorer, parameters, direction and margin (AN-18, AN-41)."""
        return [c for c in self._confirmations(project_id)
                if c.get("role", "superiority") == role and c.get("clause", "superiority") == name
                and c.get("scorer") == spec.name and c.get("scorer_params") == params
                and c.get("direction") == direction and c.get("margin") == margin]

    # ---- registrations (AN-7, AN-8, AN-17, AN-18) -----------------------------------------------------------------

    def _registration_rel(self, project_id: str, digest: str) -> str:
        return f"{self._project_rel(project_id)}/registrations/{_hex(digest)}.json"

    def _stored_registration(self, project_id: str, digest: str) -> dict | None:
        rel = self._registration_rel(project_id, digest)
        doc = self._read_json(rel, SCHEMA_REGISTRATION)
        if doc is not None and (doc.get("hash") != digest or sha256_bytes(canonical_json(doc["registration"]))
                                != digest):
            raise _damaged(rel)
        return doc

    def _campaign_registration_rel(self, campaign_id: str, digest: str) -> str:
        return f"{self.campaigns._rel(campaign_id)}/registrations/{_hex(digest)}.json"

    def _campaign_registration(self, campaign_id: str, digest: str) -> dict | None:
        """A registration the campaign holds itself (a regression set's non-inferiority test)."""
        rel = self._campaign_registration_rel(campaign_id, digest)
        doc = self._read_json(rel, SCHEMA_REGISTRATION)
        if doc is not None and (doc.get("hash") != digest or sha256_bytes(canonical_json(doc["registration"]))
                                != digest):
            raise _damaged(rel)
        return doc

    def _attempt_registration(self, att: dict) -> dict:
        """The stored registration an attempt was granted under: its project's, or its owning campaign's."""
        owner = att.get("owner")
        stored = self._stored_registration(att["project_id"], att["registration_hash"]) if owner is None else \
            self._campaign_registration(owner["id"], att["registration_hash"])
        if stored is None:
            raise _damaged(self._attempt_rel(att["sealed_id"], att["j"]))
        return stored

    def _check_registration(self, doc: dict, rec: dict, reg: Any, *,
                            regression: tuple[dict, dict] | None = None,
                            closing: dict | None = None) -> tuple[str, scorers.ScorerSpec]:
        """A project's registration (one superiority clause, under the project's or its campaign's confirmation),
        or with `regression` = (campaign, regression set) the campaign's own non-inferiority registration for that
        set, under the campaign's confirmation of the set's scorer, parameters and margin, or with `closing` = the
        campaign its own superiority registration for the closing test on C, under the confirmed claim with the
        closing margin (only campaign code passes these; `doc` then stands for the set: its `sealed_id`, no
        attempts)."""
        if not isinstance(reg, dict):
            raise _problem("AN-7", "registration", "the registration is not a JSON object", "send the registration")
        try:
            digest = sha256_bytes(canonical_json(reg))
        except (ValueError, TypeError, RecursionError):
            raise _problem("AN-7", "registration", "the registration is not canonical JSON",
                           "use plain JSON values") from None
        try:
            problems = check_contents(reg, greedy_allowed=True, one_clause_multi=True)    # AN-26: `evaluate` runs the determinism check
        except Exception as exc:                        # a malformed value the checker did not expect
            raise _problem("AN-7", "registration", f"the registration cannot be checked ({type(exc).__name__})",
                           "send a registration built by preregister") from None
        if problems:
            raise Refused(problems)
        multi = reg if is_multi(reg) else None
        if multi is not None:                   # AN-41: the superiority clause and its guards
            reg = self._guard_view(doc, reg, campaign=regression is not None or closing is not None
                                   or doc.get("enrolment") is not None)
        if multi is None and regression is None and closing is None and doc.get("enrolment") is None:
            self._refuse_singular_on_declared_pack(reg)           # a campaign's own tests keep their single clauses
            for field, message in guards.bootstrap_problems(reg):
                raise _problem(guards.RULE, field, message, "build the registration with `preregister`")
        clause = reg.get("clause")
        if not isinstance(clause, dict):
            raise _problem("AN-7", "registration.clause", "the keeper takes a registration with one clause",
                           "register one superiority clause")
        campaign = regression is not None or closing is not None or doc.get("enrolment") is not None
        self._check_training_reference(doc, rec, reg, campaign=campaign)
        self._check_label_free(doc, rec, reg, campaign=campaign)
        self._check_sampler_kind(doc, reg, campaign=campaign)
        self._check_generator_assets(reg, campaign=campaign)
        if regression is None and clause.get("type") != "superiority":
            raise _problem("AN-7", "registration.clause.type", "the keeper takes one superiority clause from a "
                           "project; a non-inferiority test runs only as a campaign's own regression check",
                           "register one superiority clause (as preregister builds it)")
        if regression is not None and clause.get("type") != "non_inferiority":
            raise _problem("AN-7", "registration.clause.type", "a regression set is tested with a non-inferiority "
                           "clause", "build the regression registration with a non-inferiority clause")
        if (reg.get("eval_distribution") or {}).get("item_set_hash") != doc["sealed_id"]:
            raise _problem("AN-7", "registration.eval_distribution.item_set_hash",
                           "the registered item set is not this project's sealed set",
                           "register the sealed set the keeper returned at intake")
        if clause.get("alpha") != PLANNING_ALPHA:
            raise _problem("AN-15", "registration.clause.alpha",
                           f"the registered alpha is not the planning alpha {PLANNING_ALPHA}; under the keeper the "
                           "test level of each attempt is set by alpha-investing",
                           f"register alpha {PLANNING_ALPHA} (the first bid at the initial wealth)")
        evs = reg.get("evaluators")
        ev = evs[0] if isinstance(evs, list) and evs and isinstance(evs[0], dict) else {}
        found = scorers.spec_for_evaluator(ev)
        if found is None or found[0].name != clause.get("metric") or \
                ev.get("manifest_hash") != resolved_evaluator_hash(ev):
            raise _problem("AN-17", "registration.evaluators[0]", "the registered evaluator is not the one the scorer "
                           "library resolves for the registered metric",
                           "register the evaluator entry of the confirmed scorer")
        spec, params = found
        if closing is not None:                           # the campaign's closing test: the confirmed claim
            claim = closing["claim"]
            if closing["confirmation"] is None or (claim["scorer"], claim["scorer_params"], claim["direction"],
                                                   claim["closing_margin"]) != \
                    (spec.name, params, clause.get("direction"), clause.get("margin")):
                raise _problem("AN-18", "registration", "the closing registration's scorer, parameters, direction and "
                               "margin are not the campaign's confirmed claim with its closing margin",
                               "build the closing registration from the campaign's confirmation")
        elif regression is not None:                      # the campaign's regression test: the confirmed set
            campaign, reg_set = regression
            if campaign["confirmation"] is None or (reg_set["scorer"], reg_set["scorer_params"], reg_set["direction"],
                                                    reg_set["margin"]) != \
                    (spec.name, params, clause.get("direction"), clause.get("margin")):
                raise _problem("AN-18", "registration", "the regression registration's scorer, parameters, direction "
                               "and margin are not the confirmed regression set's",
                               "build the regression registration from the campaign's confirmation")
        elif doc.get("enrolment") is not None:            # a round project: the campaign's confirmation, only
            campaign = self._adopt_confirmation(doc["enrolment"]["campaign_id"])
            claim = campaign["claim"]
            if campaign["confirmation"] is None or (claim["scorer"], claim["scorer_params"], claim["direction"],
                                                    claim["round_margin"]) != \
                    (spec.name, params, clause.get("direction"), clause.get("margin")):
                raise _problem("AN-18", "registration", "the registration's scorer, parameters, direction and "
                               "margin are not the campaign's confirmed scorer, parameters, direction and round "
                               "margin", "register the campaign's claim (`campaign_status` names the campaign)")
            self._check_deployment(self._sync_rounds(campaign["campaign_id"]), reg)
        elif not self._confirmed(doc["project_id"], "superiority", clause.get("name", "superiority"), spec, params,
                                 clause.get("direction"), clause.get("margin")):
            raise _problem("AN-18", "registration", "no metric confirmation of this project matches the "
                           "registration's scorer, parameters, direction and margin",
                           "confirm the metric for this project (`gatedtrain keeper confirm`), then register again")
        if rec.get("label_policy") == sealed_eval.LABEL_NONE and regression is None and closing is None \
                and doc.get("enrolment") is None:      # AN-40: the person's fixed sentence, in the matching record
            mine = self._confirmed(doc["project_id"], "superiority", clause.get("name", "superiority"), spec, params,
                                   clause.get("direction"), clause.get("margin"))
            if not any(self._label_free_sentence_ok(c, spec) for c in mine):
                raise _problem("AN-40", "registration", "the matching metric confirmation does not carry the fixed "
                               "'no ground truth' sentence with the registered scorer's statement; a label-free set "
                               "is never registered without the person's sentence",
                               "confirm the metric again (`gatedtrain keeper confirm`), which shows the sentence")
        kind = custom_kind(reg.get("sampler"))
        if kind is not None and kind in scenario_sampler_schemas() and regression is None and closing is None \
                and doc.get("enrolment") is None:      # AN-39: the owner saw the agent-chosen values
            want = samplerkinds.clause(reg["sampler"], scenario_sampler_schemas()[kind][1],
                                       (reg.get("clause") or {}).get("eval_seeds") or [])
            mine = self._confirmed(doc["project_id"], "superiority", clause.get("name", "superiority"), spec, params,
                                   clause.get("direction"), clause.get("margin"))
            # the clause ends in a full stop in the shown sentence (`keeper_confirmation`), so a seed list that is a
            # prefix of the confirmed one does not match
            if not any(f"{want}." in str(c.get("sentence", "")) for c in mine):
                raise _problem("AN-39", "registration", "no matching metric confirmation of this project names the "
                               "registered sampler kind, its determinism, every value and the samples per item; the "
                               "agent chose those values, so the owner must have seen them",
                               "confirm the metric again (`gatedtrain keeper confirm`), which shows the sampler")
        if regression is None and closing is None and doc.get("enrolment") is None:
            if multi is not None:                # AN-41: the person confirmed every clause and saw the whole set
                self._check_guard_confirmations(doc, multi, spec, params)
            self._check_clause_set_binding(doc, multi or reg)
        sigma = rec["power"].get("sigma")
        if not _num(sigma) or spec.planning_sd > sigma:
            raise _problem("AN-17", "registration.clause.metric",
                           f"scorer {spec.name} has a planning SD of {spec.planning_sd:g}, larger than the sealed set "
                           "was sized for, so the test would be underpowered",
                           f"the sealed set was sized for a planning SD of {sigma}; pick a library scorer or run "
                           "intake again with new data")
        items = self._items(doc["sealed_id"])
        bad = 0 if rec.get("label_policy") == sealed_eval.LABEL_NONE else \
            sum(1 for item in items if not _takes(spec, item["label"]))
        if bad:
            raise _problem("AN-17", "registration.clause.metric",
                           f"{bad} of {len(items)} sealed labels are not what scorer {spec.name} takes",
                           "pick a scorer that takes these labels, or label new data for this scorer and take it in")
        latest = doc.get("latest_registration")
        if doc.get("attempts") and digest != latest and not (reg.get("post_hoc") is True and
                                                             reg.get("amends") == latest):
            raise _problem("AN-8", "registration", "after the project's first sealed attempt a changed registration "
                           "is an amendment (attempts differ only in the candidate)",
                           f"register it with post_hoc true and amends {latest}")
        return digest, spec

    # ---- guard clauses (AN-41) ------------------------------------------------------------------------------------

    @staticmethod
    def _refuse_singular_on_declared_pack(reg: dict) -> None:
        """AN-41: a pack that declares `guards_required` or a `cluster_key` is registered in the `clauses` form
        only. The singular form never meets `_guard_view`, so it would skip the required guards, the cluster resampling and
        `min_clusters` (a guard-failing candidate would PASS). The keeper is the boundary, not the driver's `with_guards`."""
        served = registered_generator(reg)
        decl = scenario_guard_declarations().get(served[0]) if served else None
        if not decl:
            return
        need = f"the required guard {decl['guards_required'][0]!r}" if decl["guards_required"] else \
            f"the pack's cluster key {decl['cluster_key']!r}"
        raise _problem(guards.RULE, "registration.clauses", f"the scenario pack declares guards or a cluster key, so a "
                       f"registration is in the `clauses` form with {need} (a superiority-only registration skips them)",
                       "name the pack's guards in the preregister decision (`guards`)")

    def _guard_view(self, doc: dict, reg: dict, *, campaign: bool) -> dict:
        """AN-41 at `register`: a registration in the `clauses` form holds one superiority clause and one or two guards
        (`guards.shape_problems`), each clause's evaluator is a scorer the keeper resolves with its own hash, direction
        and metric, each guard's scorer declares a guard whose name the clause carries and whose `max_margin` the margin
        does not exceed, the pack's `guards_required` are all registered, `cluster_key` is the pack's (all clauses
        resample the same clusters, and the keeper refuses a registration without it) with at least `MIN_CLUSTERS`
        clusters in the sealed set, and there is no `pairing` and no greedy decoding. Returns the single-clause view
        of the superiority clause, which the remaining checks of `_check_registration` read. A campaign takes none."""
        def refuse(field: str, message: str, fix: str) -> None:
            raise _problem(guards.RULE, f"registration.{field}", message, fix)
        if campaign:
            refuse("clauses", "a campaign takes no registration with guard clauses", "run the pack as a project")
        problems = guards.shape_problems(reg)
        if problems:
            raise Refused(problems)
        if "pairing" in reg:
            refuse("pairing", "a registration with guards sets no pairing: a prediction a scorer cannot score crashes "
                   "the attempt, the gate library's rule for missing items is not used", "remove `pairing`")
        if is_greedy(reg.get("sampler")):
            refuse("sampler.decoding", "greedy decoding keeps the one-clause rule (REG-GREEDY)",
                   "register sampled decoding, or no guards")
        evs = reg["evaluators"]
        if not (isinstance(evs, list) and len(evs) == len(reg["clauses"])):
            refuse("evaluators", "evaluators lists each clause's scorer, in the clauses' order",
                   "build the registration with `preregister`")
        for field, message in guards.field_problems(reg, PLANNING_ALPHA):
            refuse(field.removeprefix("registration."), message, "build the registration with `preregister`")
        names: list[str] = []
        for i, (c, ev) in enumerate(zip(reg["clauses"], evs)):
            found = scorers.spec_for_evaluator(ev) if isinstance(ev, dict) else None
            f = f"clauses[{i}]"
            if found is None or c.get("evaluator") != ev.get("id") or ev.get("manifest_hash") != resolved_evaluator_hash(ev):
                scenario_scorers()           # a pack refused at load says why (the declaration that is wrong), not this text
                refuse(f"{f}.evaluator", "the clause's evaluator is not a scorer the keeper resolves with that hash",
                       "register the evaluator entry of a library or pack scorer")
            spec = found[0]
            if c.get("metric") != spec.name or c.get("direction") != spec.direction:
                refuse(f, "the clause's metric and direction are not its scorer's", "register the scorer's own")
            step = guards.scorer_step_problem(spec)
            if step is not None:
                refuse(f"{f}.evaluator", step, "have the scenario pack declare the scorer's `resolution` (the step of its "
                       "values), or `continuous: true`")
            prov = guards.scorer_provenance_problem(spec)
            if prov is not None:
                refuse(f"{f}.evaluator", prov, "have the scenario pack declare `planning_sd_provenance` {source, n, date} on "
                       "the scorer's entry")
            if spec.resolution is not None and _num(c.get("margin")) and c["margin"] > 0 \
                    and spec.resolution > guards.RESOLUTION_SHARE * c["margin"]:
                refuse(f"{f}.margin", f"the scorer {spec.name} resolves {spec.resolution:g} and the margin is "
                       f"{c['margin']:g}: a resolution may not exceed {guards.RESOLUTION_SHARE:g} of the smallest margin "
                       "it serves, or paired differences tie and the bound cannot clear the margin",
                       "use a finer scorer, or a larger margin")
            wanted = guards.planned_clauses([("superiority" if i == 0 else "guard", c.get("name"), c.get("margin"), 1.0)],
                                            1.0, sealed_eval.DEFAULT_MDE)[0]
            if c.get("planning_effect") != wanted["planning_effect"] or c.get("power") != sealed_eval.DEFAULT_POWER or \
                    c.get("sigma_plan") != "fixed":
                refuse(f"{f}.planning_effect", "the clause's planning inputs (planning effect, power, sigma plan) are the "
                       "framework's: a superiority clause is planned at its margin plus the planning MDE, a guard at a "
                       "true difference of 0, at the registered power with a fixed SD", "build the registration with "
                       "`preregister`")
            if i == 0:
                if c.get("name") != "superiority":
                    refuse(f"{f}.name", "the superiority clause is named `superiority`", "name it so")
                continue
            if spec.guard is None:
                refuse(f"{f}.evaluator", f"scorer {spec.name} declares no guard, so it cannot be a guard clause "
                       "(the pack decides which of its scorers protect something)", "use a scorer the pack declares a guard for")
            if c.get("name") != spec.guard["name"]:
                refuse(f"{f}.name", "the guard clause does not carry the name its scorer's guard declares",
                       f"name it {spec.guard['name']!r}")
            margin = c.get("margin")
            if not _num(margin) or margin > spec.guard["max_margin"]:
                refuse(f"{f}.margin", f"the guard's margin is above the pack's max_margin of "
                       f"{spec.guard['max_margin']:g} for {spec.guard['name']} (the person may only lower it)",
                       "register a margin at or below the ceiling")
            names.append(spec.guard["name"])
        smoke = self._smoke_problem(reg)                       # before any alpha: a scorer defect must cost none
        if smoke is not None:
            refuse("clauses", smoke, "have the scenario pack declare `smoke_items` (pairs of its own) that every scorer of "
                   "a clause scores without a defect")
        served = registered_generator(reg)
        decl = scenario_guard_declarations().get(served[0]) if served else None
        required = decl["guards_required"] if decl else ()
        missing = [n for n in required if n not in names]
        if missing:
            refuse("clauses", f"the pack requires the guard {missing[0]!r} and the registration has none of that name",
                   "register every guard the pack requires")
        key = decl["cluster_key"] if decl else None
        keys = {c.get("cluster_key") for c in reg["clauses"]}
        if keys != {key}:
            refuse("clauses[0].cluster_key", "every clause names the pack's cluster_key" if key is not None else
                   "the pack declares no cluster_key, so no clause names one",
                   "register the cluster key the pack declares on every clause" if key is not None else
                   "remove `cluster_key`")
        if key is not None:
            sizes: dict[str, int] = {}
            for item in self._items(doc["sealed_id"]):
                inp = item["input"]
                if not (isinstance(inp, dict) and key in inp):
                    refuse("clauses[0].cluster_key", "a sealed item has no value for the pack's cluster_key",
                           "take in data that carry the cluster field")
                label = canonical_json(inp[key])
                sizes[label] = sizes.get(label, 0) + 1
            if len(sizes) < guards.MIN_CLUSTERS or guards.effective_clusters(sizes.values()) < guards.MIN_EFFECTIVE_CLUSTERS \
                    or guards.max_cluster_share(sizes.values()) > guards.MAX_CLUSTER_SHARE:
                # Design revision 35: one refusal and one text for the count, the effective number and the cap on the largest
                # cluster, with no number taken from the set and no hint of which rule failed (one bit about the whole set).
                refuse("clauses[0].cluster_key", guards.CLUSTER_STRUCTURE_MESSAGE, guards.CLUSTER_STRUCTURE_FIX)
        return {**{k: v for k, v in reg.items() if k not in ("clauses", "evaluators", "multiplicity", "sigma_pilot")},
                "clause": reg["clauses"][0], "evaluators": [evs[0]], "multiplicity": {"plan": "single_gate",
                                                                                      "family": None},
                "sigma_pilot": reg["sigma_pilot"]["superiority"]}

    # ---- label-free items (AN-40) ---------------------------------------------------------------------------------

    @staticmethod
    def _require_served_pair(reg: dict, rule: str) -> tuple[str, str]:
        """The (pack, generator) a registration binds is a pair the keeper serves (the generator is the
        pack's own), so a pack's allowance or declaration is never applied to another pack's generator; `evaluate`
        refuses such a pair too, but only after the registration was stored."""
        served = registered_generator(reg)
        if served is None or scenario_pack_of(served[1]) != served[0] or (
                served[1] not in scenario_batch_generators() and served[1] not in scenario_generators()):
            raise _problem(rule, "registration.base_model.generator", "the registered generator is not one the keeper "
                           "serves for the registered scenario pack", "register the pack's own generator")
        return served

    def _check_label_free(self, doc: dict, rec: dict, reg: dict, *, campaign: bool) -> None:
        """AN-40 at `register`, before any alpha is spent: the pack's label policy equals the set's (both ways) and the
        registration says it; the deciding scorer declares `label_free` exactly when the set is label-free; and a
        label-free set is registered only for a pack the keeper owner allowed (`--allow-label-free`, never from a
        pack, a project or the environment). A campaign takes no label-free set. (The confirmation's fixed sentence is
        checked where the confirmation is matched.)"""
        def refuse(field: str, message: str, fix: str) -> None:
            raise _problem("AN-40", f"registration.{field}", message, fix)
        free = rec.get("label_policy", sealed_eval.LABEL_REQUIRED) == sealed_eval.LABEL_NONE
        if campaign:
            if free or reg.get("label_policy") is not None:
                refuse("label_policy", "a campaign takes no label-free set", "run the pack as a project")
            return
        served = registered_generator(reg)
        if served is not None and served[0] in scenario_label_policies() or free:
            served = self._require_served_pair(reg, "AN-40")
        pack_free = bool(served) and served[0] in scenario_label_policies()
        if pack_free != free:
            refuse("label_policy", "the pack's label_policy is " + ("none" if pack_free else "required") + " and the "
                   "sealed set was taken in " + ("without labels" if free else "with labels"),
                   "take in data the way the pack declares, or " + NEW_DATA_FIX)
        if (reg.get("label_policy") == sealed_eval.LABEL_NONE) != free:
            refuse("label_policy", "the registration's label_policy is not the sealed set's",
                   "build the registration with `preregister`")
        evs = reg.get("evaluators")
        found = scorers.spec_for_evaluator(evs[0] if isinstance(evs, list) and evs and isinstance(evs[0], dict) else {})
        if found is not None and found[0].label_free != free:
            refuse("evaluators[0]", "the scorer " + ("does not declare label_free, so it cannot score items without a "
                   "ground truth" if free else "declares label_free and is usable on label-free items only"),
                   "pick a scorer the pack declares label_free for a label-free set, and another for a labelled one")
        if free and served[0] not in self.allow_label_free:
            refuse("label_policy", f"this keeper was not started with --allow-label-free {served[0]}; the owner of the "
                   "keeper decides which packs may register label-free sets, whatever a confirmation says",
                   "ask the keeper's owner to start it with --allow-label-free for this pack")

    @staticmethod
    def _label_free_sentence_ok(c: dict, spec: scorers.ScorerSpec) -> bool:
        """AN-40: a confirmation record holds the hash of the scorer's statement and its sentence contains the fixed
        sentence with that statement verbatim."""
        want = texts.label_free_sentence(spec.label_free_statement)
        return c.get("statement_sha256") == sha256_bytes(spec.label_free_statement.encode("utf-8")) \
            and want in str(c.get("sentence", ""))

    # ---- training data by reference (AN-42) -----------------------------------------------------------------------

    _TRAINING_KEYS = frozenset({"manifest_sha256", "size", "n_files", "overlap_key", "public_items_sha256",
                                "key_hashes"})

    @classmethod
    def _check_training(cls, training: Any) -> dict:
        """The intake op's training statement: exact fields, whole numbers, a field name or None, a public hash or
        None, and a sorted key list within the caps whose hash is the manifest the project holds."""
        def bad(message: str) -> Refused:
            return _problem("AN-42", "training", message, "send the statement the project holds (its manifest, the "
                            "hashed key list and the pack's key and public hash)")
        if not (isinstance(training, dict) and set(training) == cls._TRAINING_KEYS):
            raise bad("the training statement is not {manifest_sha256, size, n_files, overlap_key, "
                      "public_items_sha256, key_hashes}")
        for key in ("size", "n_files"):
            if isinstance(training[key], bool) or not isinstance(training[key], int) or training[key] < 0:
                raise bad(f"{key} is not a whole number from 0")
        field = training["overlap_key"]
        if field is not None and not (isinstance(field, str) and trainingref.FIELD_RE.fullmatch(field)):
            raise bad("overlap_key is not a field name or null")
        public = training["public_items_sha256"]
        if public is not None and not (isinstance(public, str) and trainingref.SHA_RE.fullmatch(public)):
            raise bad("public_items_sha256 is not sha256:<64 hex> or null")
        try:
            sha, _ = trainingref.manifest(training["key_hashes"])
        except ValueError as exc:
            raise bad(str(exc)) from None
        if sha != training["manifest_sha256"]:
            raise bad("the key list does not have the manifest hash the project holds")
        return {"record": {k: training[k] for k in ("manifest_sha256", "size", "n_files")}, "keys": training["key_hashes"],
                "field": field, "public": public}

    @staticmethod
    def _check_reference_mode(rec: dict, ref: dict | None) -> None:
        """A sealed set made by reference and one made by a split are not interchangeable, in either direction."""
        if (rec.get("training_data") is not None) != (ref is not None):
            raise _problem("AN-42", "training", "these data were sealed " + ("with" if ref is None else "without") +
                           " the user's training statement, so they cannot be taken in the other way",
                           "send the same kind of intake that sealed them, or " + NEW_DATA_FIX)

    @staticmethod
    def _overlap(inputs: list, ref: dict) -> tuple[int, int, str]:
        try:
            checked, over = trainingref.overlap(inputs, ref["keys"], ref["field"])
        except ValueError:
            raise _problem("AN-42", "data", "a sealed input has no key field the pack's overlap_key names",
                           "check the pack's overlap_key against the data") from None
        return checked, over, trainingref.key_name(ref["field"])

    @staticmethod
    def _refuse_overlap(checked: int, over: int, _key: str) -> None:
        if over:
            raise _problem("AN-42", "data", f"{over} of the {checked} sealed inputs have a key in the training "
                           "statement; this keeper has no way to accept an overlap",
                           "remove those items from one side and take in new data")

    def _seal_reference(self, project_id: str, raw: bytes, data_sha256: str, accept_inconclusive: bool,
                        ref: dict, label_policy: str = "required") -> dict:
        """Seal the whole data file (AN-42): AN-16's rule that an input the training side has seen is never sealed
        (released inputs and earlier sealed ones, by count), the keeper's overlap check, the power statement at the
        file's size; nothing is stored before every refusal."""
        s = sealed_eval.seal_all(raw, data_sha256, planning_alpha=PLANNING_ALPHA, label_policy=label_policy)
        inputs = set(s["input_hashes"])
        released, again = len(inputs & self._released), len(inputs & self._sealed)
        if released or again:
            raise _problem("AN-16", "data", f"{released} of the {len(inputs)} distinct inputs were released as training "
                           f"in an earlier intake and {again} were sealed in an earlier sealed set (the item is the "
                           "input; a changed label or order does not make it new)", NEW_DATA_FIX)
        checked, over, key = self._overlap([r["input"] for r in s["sealed"]], ref)
        self._refuse_overlap(checked, over, key)
        if not s["conclusive"] and not accept_inconclusive:
            raise _problem("AN-6", "accept_inconclusive",
                           f"the data are too small: the final test will most likely be INCONCLUSIVE "
                           f"({s['n_sealed']} sealed examples, {s['n_needed']} needed); about {s['more']} more "
                           "labelled examples would make it conclusive",
                           "add labelled examples, or send accept_inconclusive true to go on")
        items = canonical_json(s["sealed"])
        sealed_id = sha256_bytes(items)
        self._write(f"sets/{_hex(sealed_id)}/items.json", items)
        public = ref["public"] is not None and ref["public"] == data_sha256     # the declared hash decides; no flag
        record = dict(ref["record"])
        rec = {"schema": SCHEMA_INTAKE, "schema_version": STATE_SCHEMA_VERSION, "data_sha256": data_sha256,
               "sealed_id": sealed_id, "first_project_id": project_id, "utc": _utc_now(), "train_rows": [],
               "sealed_summary": {"n": s["n_sealed"], "manifest_sha256": sealed_id,
                                  **({"label_policy": label_policy} if label_policy == "none" else
                                     {"label_counts": {}, "label_counts_other": s["n_sealed"]}),
                                  "training_data": record, "items_public": public},
               "power": {**sealed_eval.power_record(s, planning_alpha=PLANNING_ALPHA),
                         "planning_alpha": PLANNING_ALPHA},
               "training_data": record, "overlap": {"key": key, "n_checked": checked, "n_overlap": over},
               "items_public": public, "sealed_input_hashes": sorted(inputs), "released_input_hashes": [],
               **({"label_policy": label_policy} if label_policy == "none" else {})}
        self._write_json(f"intakes/{_hex(data_sha256)}.json", rec)       # the commit point
        self._index_intake(rec)
        return rec

    def _check_training_reference(self, doc: dict, rec: dict, reg: dict, *, campaign: bool) -> None:
        """AN-42 at `register`: the pack's declaration and the sealed set agree in both directions (the intake stage
        stated the training statement; the pack is named only now), and a by-reference registration carries the
        keeper's own record. A campaign takes no project of this kind."""
        def refuse(field: str, message: str, fix: str) -> None:
            raise _problem("AN-42", f"registration.{field}", message, fix)
        if campaign:
            if "training_data" in reg or rec.get("training_data") is not None:
                refuse("training_data", "a campaign takes no project whose training data are by reference",
                       "run the pack as a project")
            return
        served = registered_generator(reg)
        if served is not None and served[0] in scenario_training_declarations() or rec.get("training_data") is not None:
            served = self._require_served_pair(reg, "AN-42")
        decl = scenario_training_declarations().get(served[0]) if served else None
        by_reference = rec.get("training_data") is not None
        if (decl is not None) != by_reference:
            refuse("training_data", "the pack " + ("declares" if decl is not None else "does not declare") +
                   " training data by reference and the sealed set was " +
                   ("sealed with a split" if decl is not None else "sealed by reference"),
                   "take in the data the way the pack declares, or " + NEW_DATA_FIX)
        if not by_reference:
            if "training_data" in reg:
                refuse("training_data", "the registration holds training_data and the set was sealed with a split",
                       "remove `training_data`")
            return
        mine = doc.get("training_data")
        got = reg.get("training_data")
        if not isinstance(got, dict) or mine != {k: got.get(k) for k in ("manifest_sha256", "size", "n_files")}:
            refuse("training_data", "the registered training_data is not the statement this project's intake took "
                   "(manifest, size, files)", "build the registration with `preregister`")
        if got.get("items_public") is not rec["items_public"]:
            refuse("training_data.items_public", "items_public is not what the keeper's intake recorded",
                   "build the registration with `preregister`")
        if rec["overlap"]["key"] != trainingref.key_name(decl["overlap_key"]):
            refuse("overlap_key", "the pack's overlap_key is not the key the intake's overlap check used",
                   "take in the data again with the pack's key (new data)")
        if (decl["public_items_sha256"] == rec["data_sha256"]) is not rec["items_public"]:
            refuse("training_data.items_public", "the pack's declared public hash and the intake's items_public "
                   "disagree about whether the sealed file is the public benchmark", NEW_DATA_FIX)

    # ---- sampler kinds (AN-39) ------------------------------------------------------------------------------------

    def _check_sampler_kind(self, doc: dict, reg: dict, *, campaign: bool) -> None:
        """AN-39 at `register`: a sampler without `kind`, or with `kind: llm`, is today's (checked as before). Another
        kind is one an installed pack declares: its schema hash is the registered one, its keys, types and bounds hold,
        the generator is a batch generator of that pack, the evaluation seeds fit its determinism and `max_draws`, and
        the time budget `n_sealed * passes * seconds_per_item_seed` fits the generator's time limit (one more pass for
        the control run of a `seed_free` kind). A campaign takes no pack that declares a kind."""
        kind = custom_kind(reg.get("sampler"))
        if kind is None:
            return

        def refuse(field: str, message: str, fix: str) -> None:
            raise _problem("AN-39", field, message, fix)
        if campaign:
            refuse("registration.sampler.kind", "a campaign takes no pack that declares a sampler kind",
                   "run the pack as a project, or use a pack without sampler kinds")
        found = scenario_sampler_schemas().get(kind)
        if found is None:
            refuse("registration.sampler.kind", f"no installed scenario pack declares the sampler kind {kind!r}",
                   "install the scenario pack that declares it, or register the LLM sampler")
        pack_name, schema = found
        if reg.get("sampler_schema_sha256") != sampler_schema_sha256(kind):
            refuse("registration.sampler_schema_sha256", "the registered sampler_schema_sha256 is not the hash of the "
                   "installed pack's declared schema (the pack changed since the registration was built)",
                   "build the registration again with `preregister`")
        problems = samplerkinds.check_sampler(reg["sampler"], schema)
        if problems:
            raise Refused(problems)
        served = registered_generator(reg)
        gen = scenario_batch_generators().get(served[1]) if served else None
        if gen is None or served[0] != pack_name:
            refuse("registration.base_model.generator", "a sampler kind needs a batch generator of the pack that "
                   "declares it", "register the pack's batch generator")
        seeds = (reg.get("clause") or {}).get("eval_seeds")
        if not (isinstance(seeds, list) and seeds):
            refuse("registration.clause.eval_seeds", "the registration has no evaluation seeds", "register seeds")
        seed_free = schema["determinism"] == samplerkinds.SEED_FREE
        if seed_free and len(seeds) != 1:
            refuse("registration.clause.eval_seeds", f"a seed_free sampler kind has exactly one evaluation seed (AN-26's "
                   "control-seed check runs on it)", "register one evaluation seed")
        if len(seeds) > schema["max_draws"]:
            refuse("registration.clause.eval_seeds", f"{len(seeds)} evaluation seeds are more than the pack's "
                   f"max_draws of {schema['max_draws']} for this kind", f"register at most {schema['max_draws']} seeds")
        passes = len(seeds) + (1 if seed_free else 0)
        n = len(self._items(doc["sealed_id"]))
        need = n * passes * schema["seconds_per_item_seed"]
        if need > gen.time_limit_s:
            refuse("registration.sampler.kind", f"{n} items x {passes} passes x the pack's seconds_per_item_seed of "
                   f"{schema['seconds_per_item_seed']:g} s is {need:g} s, more than the generator's time limit of "
                   f"{gen.time_limit_s} s; the attempt could not finish and would spend alpha",
                   "register fewer seeds, or ask the pack's owner for a longer time limit")

    @staticmethod
    def _seed_free(full: dict) -> bool | None:
        """The determinism of a registered sampler kind as the installed pack declares it (True for `seed_free`), or
        None for the LLM sampler, whose control check keys on `decoding: greedy`."""
        kind = custom_kind(full.get("sampler"))
        found = scenario_sampler_schemas().get(kind) if kind is not None else None
        if kind is None:
            return None
        return True if found is None else found[1]["determinism"] == samplerkinds.SEED_FREE

    # ---- generator assets (AN-38) ---------------------------------------------------------------------------------

    def _asset_view(self, names: tuple[str, ...]) -> dict[str, str]:
        if self.inference is None or not hasattr(self.inference, "assets_view"):
            raise _problem("AN-38", "registration.generator_assets", "this keeper runs no inference container, so it "
                           "holds no asset lock", "start the keeper with an inference image and the owner's asset lock")
        return self.inference.assets_view(names)

    def generator_assets(self, names: list[str]) -> dict:
        """The manifest hash the keeper holds for each named asset and its environment hash (the read-only op that
        `preregister` uses to build `generator_assets` and `environment_sha256`); Refused (AN-38) for an unlocked name."""
        if not names:                       # a project that uses a sampler kind only: just the environment hash
            return {"generator_assets": {}, "environment_sha256": self.environment_sha256, "records": []}
        held = self._asset_view(tuple(names))
        records = self.inference.asset_records(list(names))
        return {"generator_assets": held, "environment_sha256": self.environment_sha256, "records": records}

    def _declared_assets(self, reg: dict) -> tuple[BatchGenerator | None, tuple[str, ...]]:
        served = registered_generator(reg)
        gen = scenario_batch_generators().get(served[1]) if served else None
        if gen is not None and scenario_pack_of(served[1]) != served[0]:
            gen = None                                   # `evaluate` refuses a pack the keeper does not serve
        return gen, tuple(gen.assets) if gen is not None else ()

    def _check_generator_assets(self, reg: dict, *, campaign: bool) -> None:
        """AN-38 at `register`: a generator without assets registers none of `generator_assets`,
        `environment_sha256` and `baseline_asset`; one with assets registers exactly its names, the keeper's own
        manifest for each, the keeper's environment hash, and (when the pack declares one) the `base_weights` asset
        that identifies the base model. A campaign takes no pack that declares assets."""
        gen, declared = self._declared_assets(reg)
        keys = [k for k in ("generator_assets", "environment_sha256", "baseline_asset") if k in reg]
        kind_used = custom_kind(reg.get("sampler")) is not None

        def refuse(field: str, message: str, fix: str) -> None:
            raise _problem("AN-38", f"registration.{field}", message, fix)
        if not declared:
            if kind_used:                    # a sampler kind: the environment hash, and no assets
                for key in ("generator_assets", "baseline_asset"):
                    if key in reg:
                        refuse(key, f"the registered generator declares no assets, so `{key}` has no meaning",
                               f"remove `{key}`")
                self._check_environment_hash(reg)
            elif keys:
                refuse(keys[0], f"the registered generator declares no assets, so `{keys[0]}` has no meaning",
                       f"remove `{keys[0]}`")
            return
        if campaign:
            refuse("generator_assets", "a campaign takes no pack whose generator declares assets",
                   "run the pack as a project, or use a pack without assets")
        given = reg.get("generator_assets")
        if given is None:
            refuse("generator_assets", "the generator declares assets and the registration has no generator_assets",
                   "build the registration with `preregister`, which asks the keeper for the hashes")
        if set(given) != set(declared):
            refuse("generator_assets", "the registered generator_assets are not the generator's declared assets "
                   f"({', '.join(sorted(declared))}): a name is missing or surplus", "register exactly the declared assets")
        held = self._asset_view(declared)
        for name in declared:
            if held[name] != given[name]:
                refuse(f"generator_assets.{name}", f"the manifest registered for asset {name!r} is not the one the "
                       "keeper holds", "register the manifest hash the keeper reports (preregister asks it)")
        self._check_environment_hash(reg)
        if reg.get("baseline_asset") != gen.baseline_asset:
            refuse("baseline_asset", "the registered baseline_asset is not the one the generator declares",
                   "register the base_weights asset the pack names, or none when it names none")
        if gen.baseline_asset is not None:
            kinds = {r["name"]: r["kind"] for r in self.inference.asset_records(list(declared))}
            if kinds[gen.baseline_asset] != "base_weights":
                refuse("baseline_asset", "baseline_asset is not an asset of kind base_weights",
                       "the owner locks the base weights as kind base_weights")
            if (reg.get("base_model") or {}).get("model_ref_sha256") != given[gen.baseline_asset]:
                refuse("baseline_asset", "the base model is not identified by the baseline_asset's manifest hash",
                       "register base_model.model_ref_sha256 as the asset's manifest hash")

    def _check_environment_hash(self, reg: dict) -> None:
        """AN-38: a project that uses a capability of revision 31 registers the keeper's environment hash."""
        if reg.get("environment_sha256") is None or reg["environment_sha256"] != self.environment_sha256:
            raise _problem("AN-38", "registration.environment_sha256", "the registered environment_sha256 is not the "
                           "keeper's environment hash (a pack upgrade or a changed script since the registration was "
                           "built)", "build the registration again with `preregister`")

    def _check_assets_for_evaluate(self, full: dict, gen: BatchGenerator | None) -> None:
        """AN-38, before the grant: the registered assets and environment hash are the generator's and the keeper's
        now. (The stat comparison of the directories is `inference.ready`'s.)"""
        if gen is None:
            return
        registered = full.get("generator_assets")
        if not gen.assets:
            if registered is not None:
                raise _problem("AN-38", "registration.generator_assets", "the registration holds assets and the "
                               "installed generator declares none", "register again")
            if custom_kind(full.get("sampler")) is not None and \
                    full.get("environment_sha256") != self.environment_sha256:
                raise _problem("AN-38", "registration.environment_sha256", "the keeper's environment hash is not the "
                               "registered environment_sha256 (a pack upgrade may have changed the sampler kind's "
                               "schema); this costs no alpha", "build the registration again with `preregister`")
            return
        if not isinstance(registered, dict) or set(registered) != set(gen.assets):
            raise _problem("AN-38", "registration.generator_assets", "the registered assets are not the installed "
                           "generator's declared assets", "register again with the installed pack")
        held = self._asset_view(tuple(gen.assets))
        for name, digest in registered.items():
            if held[name] != digest:
                raise _problem("AN-38", f"registration.generator_assets.{name}", f"asset {name!r} differs from the "
                               "registered one (the keeper's lock holds another manifest)", "register again")
        if full.get("environment_sha256") != self.environment_sha256:
            raise _problem("AN-38", "registration.environment_sha256", "the keeper's environment hash is not the "
                           "registered environment_sha256 (a pack upgrade or a changed script); this costs no alpha",
                           "build the registration again with `preregister`, then evaluate")

    def register(self, project_id: str, registration: dict, peer_uid: int | None = None, *,
                 accept_inconclusive: bool = False) -> dict:
        """Check, store and sign the registration; it becomes the project's latest. Returns `{hash, envelope}`, and for a
        registration with guard clauses `planning` (the figures, `trust_stages.clause_plan`). The signed record names the
        keeper mode and the project's policy (AN-27, AN-28). A registration with guard clauses whose set is too small for
        the registered power (`conclusive_expected` false) is refused unless `accept_inconclusive` (AN-6): the signed
        record then says `accept_inconclusive: true`, and the report states it."""
        if not isinstance(accept_inconclusive, bool):
            raise _problem("AN-6", "accept_inconclusive", "accept_inconclusive is not true or false",
                           "send true or false, or leave it out")
        with self._mutex:
            doc, rec = self._taken_in(project_id)
            self._begin(project_id, doc["sealed_id"], peer_uid, enforce=True)
            digest, _ = self._check_registration(doc, rec, registration)
            plan = self._guard_plan(doc, registration) if is_multi(registration) else None
            accepted = plan is not None and not plan["conclusive_expected"]
            if accepted and not accept_inconclusive:
                raise _problem("AN-6", "accept_inconclusive", "the sealed set is too small for the registered power of "
                               "these clauses: the test will most likely be inconclusive and an attempt would cost "
                               "alpha", "take in more data, or send accept_inconclusive true to go on")
            stored = self._stored_registration(project_id, digest)
            if stored is None:
                env = signing.sign(self.key, "registration", {
                    "project_id": project_id, "sealed_id": doc["sealed_id"], "hash": digest,
                    "registration": registration, "utc": _utc_now(), "keeper_mode": self._mode_now,
                    "require_keeper_mode": self._require(project_id),
                    **({"accept_inconclusive": True} if accepted else {})})
                stored = {"schema": SCHEMA_REGISTRATION, "schema_version": STATE_SCHEMA_VERSION, "hash": digest,
                          "registration": registration, "envelope": env}
                self._write_json(self._registration_rel(project_id, digest), stored)
            env = stored["envelope"]
            if signing.envelope_sha256(env) not in self._signed:
                self._append(f"{self._project_rel(project_id)}/records.jsonl", env)
                self._signed.add(signing.envelope_sha256(env))
            if doc.get("latest_registration") != digest:
                doc["latest_registration"] = digest
                self._save_project(doc)
            return {"hash": digest, "envelope": env, **({"planning": plan} if plan is not None else {})}

    def registration(self, project_id: str, hash: str) -> dict:
        with self._mutex:
            self._project(project_id)
            stored = self._stored_registration(project_id, _check_sha(hash, "hash", "AN-7"))
            if stored is None:
                raise _problem("AN-7", "hash", "no registration with this hash in this project",
                               "pass a hash that register returned for this project")
            return {"registration": stored["registration"], "envelope": stored["envelope"]}

    def latest_registration(self, project_id: str) -> str | None:
        with self._mutex:
            return self._project(project_id).get("latest_registration")

    # ---- hooks for the attempt ops --------------------------------------------------------------------------------

    def _record_attempt(self, project_id: str, attempt_id: str) -> None:
        """Note a sealed attempt of the project: from then on a changed registration is an amendment (AN-8)."""
        doc = self._project(project_id)
        doc["attempts"] = [*doc.get("attempts", []), attempt_id]
        self._save_project(doc)

    def _close_set(self, sealed_id: str) -> None:
        """Close the sealed set (a report on it was built): no reuse, no further claim (AN-16)."""
        self._write(f"sets/{_hex(sealed_id)}/closed", b"")

    # ---- attempts: storage --------------------------------------------------------------------------------------

    def _set_rel(self, sealed_id: str) -> str:
        return f"sets/{_hex(sealed_id)}"

    def _attempt_rel(self, sealed_id: str, j: int) -> str:
        return f"{self._set_rel(sealed_id)}/attempts/{j:06d}.json"

    def _raw_attempts(self, sealed_id: str) -> list[dict]:
        """The attempt files of the set in j order, checked for shape and numbering only."""
        d = self.dir / self._set_rel(sealed_id) / "attempts"
        out = []
        for path in sorted(d.glob("*.json")) if d.is_dir() else []:
            rel = f"{self._set_rel(sealed_id)}/attempts/{path.name}"
            doc = self._read_json(rel, SCHEMA_ATTEMPT)
            if doc is None or doc.get("j") != len(out) + 1 or path.name != f"{len(out) + 1:06d}.json" or \
                    doc.get("sealed_id") != sealed_id or \
                    not all(isinstance(doc.get(k), dict) for k in ("claim", "grant")):
                raise _damaged(rel)
            out.append(doc)
        return out

    def _attempts(self, sealed_id: str) -> list[dict]:
        """The set's attempts with every envelope verified (AN-14) and the ledger replayed (AN-15): each grant is the
        bid of the wealth the earlier settles leave, at most the last attempt is open, and every stored number equals
        the recomputed one."""
        public = self.key.public_key()
        atts = self._raw_attempts(sealed_id)
        settled: list[dict] = []
        for att in atts:
            kinds = {"claim": "claim", "grant": "ledger_entry", "gate_record": "gate_record",
                     "summary": "gate_summary", "settle": "ledger_entry"}
            recs = {}
            for key, kind in kinds.items():
                env = att.get(key)
                if env is not None:
                    recs[key] = signing.verify(env, public, kind=kind)
            ident = tuple(att.get(k) for k in _IDENT_KEYS)        # a project's attempt or a campaign's
            if (att.get("project_id") is None) == (att.get("owner") is None) or \
                    any(tuple(r.get(k) for k in _IDENT_KEYS) != ident for r in recs.values()) or \
                    recs["grant"].get("entry") != "grant" or recs["claim"]["alpha"] != recs["grant"]["alpha"]:
                raise _damaged(self._attempt_rel(sealed_id, att["j"]))
            is_open = "settle" not in recs
            if is_open != any(att.get(k) is None for k in ("gate_record", "summary", "settle")) or \
                    (is_open and att is not atts[-1]):
                raise _damaged(self._attempt_rel(sealed_id, att["j"]))
            wealth = ai.replay(settled)
            if recs["grant"]["wealth_before"] != wealth or not ai.can_bid(wealth) or \
                    recs["grant"]["alpha"] != ai.bid(wealth):
                raise _problem("AN-15", f"ledger[{att['j'] - 1}]", "the grant is not the bid of the replayed wealth",
                               "the ledger was altered; start a new test on new sealed data")
            if not is_open:
                row = recs["settle"]
                if row.get("entry") != "settle" or row["alpha"] != recs["grant"]["alpha"] or \
                        row["passed"] is not (recs["summary"]["status"] == gates.PASS):
                    raise _damaged(self._attempt_rel(sealed_id, att["j"]))
                settled.append(row)
        ai.replay(settled)
        return atts

    def _wealth(self, atts: list[dict]) -> float:
        """The wealth after the settled attempts; an open attempt counts as not passed."""
        wealth = ai.replay([a["settle"]["record"] for a in atts if a.get("settle") is not None])
        for a in atts:
            if a.get("settle") is None:
                wealth = ai.settle(wealth, a["grant"]["record"]["alpha"], False)["wealth_after"]
        return wealth

    def _append_record(self, project_id: str, env: dict) -> None:
        """Append an envelope to the project's records unless it is already there."""
        digest = signing.envelope_sha256(env)
        if digest not in self._signed:
            self._append(f"{self._project_rel(project_id)}/records.jsonl", env)
            self._signed.add(digest)

    def _repair(self) -> None:
        """After a crash between committing an attempt or report and appending to `records.jsonl`: append what is
        missing and note the attempt in its project."""
        sets = self.dir / "sets"
        for d in sorted(sets.iterdir()) if sets.is_dir() else []:
            sealed_id = f"sha256:{d.name}"
            for att in self._raw_attempts(sealed_id):
                if att.get("owner") is not None:       # a campaign's attempt: in no project's records
                    continue
                doc = self._project(att["project_id"])
                if att["attempt_id"] not in doc.get("attempts", []):
                    self._record_attempt(att["project_id"], att["attempt_id"])
                shown = ("claim", "grant", "settle") if doc.get("enrolment") is not None else \
                    ("claim", "grant", "summary", "settle")         # a round project never sees a gate summary
                for key in shown:
                    if att.get(key) is not None:
                        self._append_record(att["project_id"], att[key])
        projects = self.dir / "projects"
        for path in sorted(projects.iterdir()) if projects.is_dir() else []:
            stored = self._read_json(f"projects/{path.name}/report.json", SCHEMA_STORED_REPORT)
            if stored is not None:
                self._close_set(stored["sealed_id"])
                self._append_record(stored["project_id"], stored["envelope"])

    def _repair_campaign_opens(self) -> None:
        """After a stop between storing a campaign or a round (the commit point) and appending its signed open
        envelope (`campaign_open`, `round_open` with step `open`): append each envelope a stored document holds to the
        campaign's records and, for a round, enrol its project and copy the envelope into the project's records; note
        a confirmation that was appended but not noted (`_adopt_confirmation`). Repeated safely; a document that holds
        no envelope (a damaged or foreign one) is left alone, and so is a confirmation that cannot be adopted
        (`CampaignDamaged`: the keeper still starts, the campaign shows `damaged` and its ops refuse)."""
        for campaign_id in self.campaigns.ids():
            doc = self.campaigns.get(campaign_id)
            if isinstance(doc.get("open_envelope"), dict):
                self.campaigns.append_record(campaign_id, doc["open_envelope"])
            if "confirmation" in doc:
                try:
                    self._adopt_confirmation(campaign_id)
                except CampaignDamaged:              # `campaign_status` shows it damaged; its ops refuse (AN-12)
                    pass
            for r in self.campaigns.rounds(campaign_id):
                env, pid, n = r.get("open_envelope"), r.get("project_id"), r.get("n")
                if not (isinstance(env, dict) and isinstance(pid, str) and _SHA.fullmatch(pid) and isinstance(n, int)):
                    continue
                self.campaigns.append_record(campaign_id, env)
                if self._read_json(f"{self._project_rel(pid)}/project.json", SCHEMA_PROJECT) is not None:
                    self._enrol(pid, campaign_id, n, env)

    def _repair_round_results(self) -> None:
        """After a crash between storing a round result and appending it: append it to the project's and the
        campaign's records. A round result never closes a set."""
        projects = self.dir / "projects"
        for path in sorted(projects.iterdir()) if projects.is_dir() else []:
            stored = self._read_json(f"projects/{path.name}/round_result.json", SCHEMA_STORED_ROUND_RESULT)
            if stored is not None:
                self._append_copy(stored["project_id"], stored["envelope"])
                self.campaigns.append_record(stored["campaign_id"], stored["envelope"])

    def _read_arm(self, rel: str) -> list | None:
        doc = self._read_json(rel, SCHEMA_ARM_RECORDS)
        if doc is None:
            return None
        if not isinstance(doc.get("records"), list):
            raise _damaged(rel)
        return doc["records"]

    def _read_arm_clauses(self, rel: str) -> dict | None:
        """The guard clauses' records of one arm (AN-41), by clause name; None when there is no such file."""
        doc = self._read_json(rel, SCHEMA_ARM_RECORDS)
        if doc is None:
            return None
        if "clauses" not in doc:           # no guard clause: a registration with one superiority clause (revision 33)
            return None
        clauses = doc["clauses"]
        if not (isinstance(clauses, dict) and all(isinstance(v, list) for v in clauses.values())):
            raise _damaged(rel)
        return clauses

    def _write_arm(self, rel: str, model_sha: str, records: list, clauses: dict | None = None) -> None:
        extra = {"clauses": clauses} if clauses else {}          # a file without guards is as it was
        self._write_json(rel, {"schema": SCHEMA_ARM_RECORDS, "schema_version": STATE_SCHEMA_VERSION,
                               "model_ref_sha256": model_sha, "records": records, **extra})

    # ---- attempts: checks before the spend ------------------------------------------------------------------------

    def _owner_groups(self) -> set[int]:
        try:
            pw = pwd.getpwuid(self.owner_uid)
            return set(os.getgrouplist(pw.pw_name, pw.pw_gid))
        except (KeyError, OSError):
            return set()

    def _owner_may(self, st: os.stat_result, bits: tuple[int, int, int], groups: set[int] | None = None) -> bool:
        """Whether the owner uid has the (user, group, other) permission `bits` on `st` by its mode: the owner's
        class if it owns the file, else the group class if one of its groups (`os.getgrouplist`) owns it, else
        other. Root may."""
        if self.owner_uid == 0:
            return True
        if st.st_uid == self.owner_uid:
            return bool(st.st_mode & bits[0])
        if st.st_gid in (self._owner_groups() if groups is None else groups):
            return bool(st.st_mode & bits[1])
        return bool(st.st_mode & bits[2])

    def _owner_can_read(self, st: os.stat_result) -> bool:
        return self._owner_may(st, (stat.S_IRUSR, stat.S_IRGRP, stat.S_IROTH))

    def _owner_can_reach(self, real: str) -> bool:
        """Whether the owner uid may search (x) every ancestor directory of the resolved path `real`, so the file
        counts as readable by the owner only when the owner could also get to it. A directory that cannot be
        inspected counts as not searchable (fail closed)."""
        if self.owner_uid == 0:
            return True
        groups = self._owner_groups()
        parent = os.path.dirname(real)
        while True:
            try:
                st = os.stat(parent)
            except OSError:
                return False
            if not self._owner_may(st, (stat.S_IXUSR, stat.S_IXGRP, stat.S_IXOTH), groups):
                return False
            if parent == os.path.dirname(parent):
                return True
            parent = os.path.dirname(parent)

    @staticmethod
    def _remove_copies(path: Path) -> None:
        """Remove a model copy directory (never following a link); strict, as at start. Directories a close made
        read-only (`_seal_copies`) are given back their owner's permissions first."""
        if os.path.islink(path) or os.path.isfile(path):
            os.unlink(path)
        elif os.path.isdir(path):
            for top, _dirs, _files in os.walk(path):          # never follows a link
                os.chmod(top, 0o700)
            shutil.rmtree(path)

    @staticmethod
    def _seal_copies(path: Path) -> None:
        """Make a close's shared model copies read-only while its closing tests score them (files 0400, directories
        0500), so an in-process generator cannot change what a later closing test reads (the batch container mounts
        them read-only anyway); `_remove_copies` opens them up again. A failure is a refusal (AN-12) before the close
        commits `closing`."""
        try:
            for top, dirs, files in os.walk(path, topdown=False):
                for name in files:
                    if not os.path.islink(os.path.join(top, name)):
                        os.chmod(os.path.join(top, name), 0o400)
                os.chmod(top, 0o500)
        except OSError as exc:
            raise _problem("AN-12", "models", f"the keeper cannot make its model copies read-only "
                           f"({type(exc).__name__})", "check the keeper's state directory") from None

    @classmethod
    def _discard_copies(cls, path: Path) -> None:
        """Best effort while evaluating: a failed removal never changes the result (the sweep at start removes
        what is left)."""
        try:
            cls._remove_copies(path)
        except OSError:
            pass

    def _opened_ok(self, fd: int, st: os.stat_result, name: str) -> tuple[str, str] | None:
        """AN-13 on the file the copy actually opened (a parent directory swapped for a link after the path checks
        is caught here): it lies outside the keeper's state directory, the owner can read it and can search every
        directory above its kernel-reported path. Fails closed when the descriptor's path cannot be read."""
        try:
            real = os.path.realpath(os.readlink(f"/proc/self/fd/{fd}"))
        except OSError:
            return f"{name}: the keeper cannot tell where the opened file lies", \
                "run the keeper where /proc is mounted"
        state = os.path.realpath(self.dir)
        if not real.startswith("/") or real == state or real.startswith(state + os.sep):
            return f"{name} is inside the keeper's state directory", \
                "keep model files outside the keeper's state directory"
        if not self._owner_can_read(st):
            return f"{name} is not readable by the owner uid", "pass a file the user the keeper serves can read"
        if not self._owner_can_reach(real):
            return f"{name}: the owner uid cannot search a directory above the file", envcheck.TRAVERSE_FIX
        return None

    def _model_files(self, arm: str, record: dict, dest: Path) -> tuple[dict, list[list[str]]]:
        """AN-13: model files must be absolute paths outside the keeper's state directory that the owner can read, under
        directories the owner can search (the keeper is never a way to read a file the owner cannot). The checks on the
        paths here are an early filter; `envcheck.copy_model_files` repeats them on each opened descriptor
        (`_opened_ok`, authoritative), copies the files into `dest` and checks the copy. Returns the record the
        generator receives (the copies' paths) and the copies' sorted `[name, sha256]` pairs (the file-hash set)."""
        problems = []
        entries = record.get("files", [])
        state = os.path.realpath(self.dir)
        for i, entry in enumerate(entries if isinstance(entries, list) else []):
            path = entry.get("path") if isinstance(entry, dict) else None
            if not isinstance(path, str):
                continue
            field = f"{arm}.record.files[{i}]"
            name = os.path.basename(path)
            if not os.path.isabs(path):
                problems.append(Problem(envcheck.RULE, field, f"{name}: the path is not absolute",
                                        "list each model file by its absolute path"))
                continue
            real = os.path.realpath(path)
            if real == state or real.startswith(state + os.sep):
                problems.append(Problem(envcheck.RULE, field, f"{name} is inside the keeper's state directory",
                                        "keep model files outside the keeper's state directory"))
                continue
            try:
                st = os.stat(path)
            except OSError:
                continue                                  # copy_model_files names it
            if not self._owner_can_read(st):
                problems.append(Problem(envcheck.RULE, field, f"{name} is not readable by the owner uid",
                                        "pass a file the user the keeper serves can read"))
            elif not self._owner_can_reach(real):
                problems.append(Problem(envcheck.RULE, field, f"{name}: the owner uid cannot search a directory "
                                        "above the file", envcheck.TRAVERSE_FIX))
        if problems:
            raise Refused(problems)
        try:
            copied = envcheck.copy_model_files(record, dest, opened_ok=self._opened_ok)
        except Refused as exc:
            raise Refused([Problem(p.rule, f"{arm}.record.{p.field}", p.message, p.fix) for p in exc.problems]) \
                from None
        return envcheck.copied_record(record, dest), sorted([f["name"], f["sha256"]] for f in copied)

    def _arm_args(self, arm: str, value: Any) -> tuple[dict, str]:
        if not (isinstance(value, dict) and set(value) == {"record", "sha256"} and isinstance(value["record"], dict)):
            raise _problem("AN-8", arm, f"the {arm} is not {{record, sha256}} with a model record",
                           "send the model reference record and its sha256")
        sha = _check_sha(value["sha256"], f"{arm}.sha256", "AN-8")
        try:
            actual = sha256_bytes(canonical_json(value["record"]))
        except (ValueError, TypeError, RecursionError):
            raise _problem("AN-8", f"{arm}.record", "the model record is not canonical JSON",
                           "send the model reference record as the stage wrote it") from None
        if actual != sha:
            raise _problem("AN-8", f"{arm}.sha256", f"the {arm} record does not have the sha256 that was sent",
                           "send the record and the sha256 of its canonical JSON")
        return value["record"], sha

    # ---- attempts: ops ----------------------------------------------------------------------------------------------

    def alpha(self, project_id: str) -> dict:
        """The alpha-investing state of the project's sealed set (an open attempt counts as not passed)."""
        with self._mutex:
            doc, _ = self._taken_in(project_id)
            atts = self._attempts(doc["sealed_id"])
            wealth = self._wealth(atts)
            entries = [e for a in atts for e in (a["grant"], a.get("settle")) if e is not None]
            return {"sealed_id": doc["sealed_id"], "wealth": wealth,
                    "available": ai.bid(wealth) if ai.can_bid(wealth) else 0.0, "planning_alpha": PLANNING_ALPHA,
                    "rule": ai.RULE, "entries": entries}

    @staticmethod
    def _claim_response(att: dict) -> dict:
        return {"attempt_id": att["attempt_id"], "j": att["j"], "alpha": att["grant"]["record"]["alpha"],
                "claim": att["claim"], "ledger": att["grant"]}

    def evaluate(self, project_id: str, registration_hash: str, baseline: dict, candidate: dict,
                 peer_uid: int | None = None) -> dict:
        """Grant, sign and commit a sealed attempt, then score both arms (AN-8, AN-15); see the module docstring."""
        with self._mutex:
            doc, rec = self._taken_in(project_id)
            sealed_id = doc["sealed_id"]
            self._begin(project_id, sealed_id, peer_uid, enforce=True)
            self._check_set(sealed_id)
            rnd = self._enrolled_round(doc, rec)          # enrolled projects only, before anything else on the set
            self._settle_open(sealed_id)
            if self._closed(sealed_id):
                raise _problem("AN-16", "sealed set", "a report closed this sealed set; no further attempt is allowed "
                               "on it from any project", NEW_DATA_FIX)
            _check_sha(registration_hash, "registration_hash", "AN-8")
            base_rec, base_sha = self._arm_args("baseline", baseline)
            cand_rec, cand_sha = self._arm_args("candidate", candidate)
            atts = self._attempts(sealed_id)
            mine = [a for a in atts if a.get("project_id") == project_id]
            if mine and mine[-1]["registration_hash"] == registration_hash and \
                    mine[-1]["candidate_model_sha256"] == cand_sha:
                return self._claim_response(mine[-1])        # the same request again: the stored claim
            if rnd is not None:
                self._check_round(doc, rnd, mine, cand_rec)
            if any(a["summary"] is not None and a["summary"]["record"]["status"] == gates.PASS for a in mine):
                raise _problem("AN-9", "project", "this project has a PASS attempt; a PASS ends the project's "
                               "attempts", PASSED_FIX)
            if registration_hash != doc.get("latest_registration"):
                raise _problem("AN-8", "registration_hash", "the registration is not the project's latest",
                               "send the hash of the project's latest registration")
            full = self._stored_registration(project_id, registration_hash)["registration"]
            if rnd is None:             # AN-41: the clause set bound at the first attempt, before the grant too
                self._check_clause_set_binding(doc, full)
            base_asset = full.get("baseline_asset")
            if rnd is not None:                         # spec 5.3: one deployment for every round, before the spend
                self._check_deployment(self.campaigns.get(doc["enrolment"]["campaign_id"]), full)
            if base_asset is not None:                  # AN-38: the base model is a `base_weights` asset (design rev. 32)
                if base_rec.get("files") not in (None, []):
                    raise _problem("AN-8", "baseline.record.files", "the base model of this registration is a "
                                   "base_weights asset, so the baseline lists no model files (the keeper gives its arm an "
                                   "empty model directory and the asset at /assets/<name>)",
                                   "send a baseline record without files")
                base_sha = registered_base(full)        # its identity is the asset's manifest hash (claim, runs, key)
            elif base_sha != registered_base(full):
                raise _problem("AN-8", "baseline.sha256", "the baseline is not the base model that was registered",
                               "send the registered base model's record")
            if cand_sha == base_sha:
                raise _problem("AN-8", "candidate", "the candidate and the baseline are the same model",
                               "send the trained candidate's record")
            served = registered_generator(full)
            fn = scenario_generators().get(served[1]) if served else None
            gen = scenario_batch_generators().get(served[1]) if served else None      # AN-25: a batch generator
            if (fn is None and gen is None) or scenario_pack_of(served[1]) != served[0]:
                raise _problem("AN-8", "registration.base_model.generator", "the keeper does not serve the registered "
                               "scenario pack and generator", "install the registered scenario pack in the keeper")
            for arm, model_rec in (("baseline", base_rec), ("candidate", cand_rec)):
                if model_rec.get("generator") != served[1]:
                    raise _problem("AN-8", f"{arm}.record.generator", f"the {arm} model names another generator than "
                                   "the registered one", "both models must be served by the registered generator")
            evs = full.get("evaluators")
            ev = evs[0] if isinstance(evs, list) and evs and isinstance(evs[0], dict) else {}
            found = scorers.spec_for_evaluator(ev)
            if found is None or ev.get("manifest_hash") != resolved_evaluator_hash(ev):
                raise _problem("AN-8", "registration.evaluators[0]", "the registered evaluator is not the scorer the "
                               "keeper runs", "register again with the scorer the keeper serves")
            if is_multi(full):                  # AN-41: the scorers are total on the pack's smoke items, before the grant
                smoke = self._smoke_problem(full)
                if smoke is not None:
                    raise _problem("AN-41", "registration.clauses", smoke, "fix the scenario pack's scorers or its "
                                   "`smoke_items`, then register again")
            if gen is not None:
                self._check_batch(base_rec, cand_rec, baseline_asset=base_asset is not None)
            self._check_assets_for_evaluate(full, gen)         # AN-38: before the copies and the grant
            copies = self.dir / MODELS_DIR / secrets.token_hex(16)      # this attempt's copies (AN-13)
            try:
                (self.dir / MODELS_DIR).mkdir(mode=0o700, exist_ok=True)
                copies.mkdir(mode=0o700)
                runs, files = {}, {}
                for arm, model_rec in (("baseline", base_rec), ("candidate", cand_rec)):   # before the grant
                    if arm == "baseline" and base_asset is not None:     # nothing to copy: an empty directory
                        runs[arm], files[arm] = self._empty_model_arm(model_rec, copies / arm)
                    else:
                        runs[arm], files[arm] = self._model_files(arm, model_rec, copies / arm)
                if rnd is not None and files["baseline"] != rnd["start_files"]:      # the baseline is the chain head
                    raise _problem("AN-8", "baseline.record.files", f"the baseline's {len(files['baseline'])} files "
                                   f"are not the {len(rnd['start_files'])} files of round {rnd['n']}'s start model "
                                   "(the campaign's chain head)", "materialise the base from the chain head the "
                                   "keeper reports (`campaign_status`), not from another directory")
                wealth = self._wealth(atts)
                if not ai.can_bid(wealth):
                    raise _problem("AN-15", "alpha", f"the next bid {ai.bid(wealth):.6g} is below the smallest "
                                   f"allowed {ai.MIN_BID}: the alpha-investing wealth of this sealed set is spent",
                                   NEW_DATA_FIX)
                if gen is not None:
                    self.inference.ready(gen)      # image, daemon, script, time bound, GPU wait: last before the grant
                att = self._grant(project_id, sealed_id, registration_hash, base_sha, cand_sha, wealth,
                                  len(atts) + 1, full, ev, files=files if rnd is not None else None)
                if rnd is not None:
                    self._sync_rounds(doc["enrolment"]["campaign_id"])         # the round is submitted
                    # after the grant, so a refusal before it never keeps a record: the records the round's
                    # regression check runs on (model_0 only from a granted attempt on the start files)
                    self._keep_round_models(doc["enrolment"]["campaign_id"], rnd["n"], files["baseline"],
                                            (base_rec, base_sha), (cand_rec, cand_sha))
                try:
                    self._score(att, full, found, fn, runs["baseline"], runs["candidate"], ev, copies, batch=gen)
                except Exception as exc:                    # after the grant: the attempt settles, not passed
                    problems = exc.problems if isinstance(exc, Refused) else [Problem(
                        "AN-8", "evaluate", f"the sealed evaluation failed after alpha was granted "
                        f"({type(exc).__name__}); the attempt settles as not passed", "check the keeper (its disk "
                        "and its scenario pack), then train a new candidate")]  # class name only: may hold an item
                    settled = self._settle(att, crashed=True)
                    shown = {"settle": settled["settle"]} if rnd is not None else \
                        {"summary": settled["summary"], "settle": settled["settle"]}   # a round: no status
                    raise RefusedAfterSpend(problems, {**self._claim_response(settled), **shown}) from None
                return self._claim_response(att)
            finally:
                self._discard_copies(copies)

    def _check_round(self, doc: dict, rnd: dict, mine: list[dict], cand_rec: dict) -> None:
        """An enrolled round project, before anything is spent: one sealed attempt per project, its round still
        planned in an open campaign, and a candidate that lists its files (it may become the chain head)."""
        if mine:
            raise _problem("AN-8", "project", "a round project gets one sealed attempt and this one has had it",
                           "open the next round for a new project")
        campaign = self.campaigns.get(doc["enrolment"]["campaign_id"])
        if campaign["status"] != "open" or rnd["state"] != "planned":
            raise _problem("AN-8", "round", f"round {rnd['n']} is not a planned round of an open campaign; only "
                           "such a round is evaluated", "open the next round for a new project")
        files = cand_rec.get("files")
        if not (isinstance(files, list) and files):
            raise _problem("AN-8", "candidate.record.files", "a round's candidate must list its model files (they "
                           "become the chain head when the round is accepted)",
                           "list each model file with its sha256 under `files`")
        for f in files:                                 # the chain head's names: the client checks them the same way
            if isinstance(f, dict) and isinstance(f.get("path"), str) and \
                    not plain_file_name(os.path.basename(f["path"])):
                raise _problem(CAMPAIGN_RULE, "candidate.record.files", f"a candidate's {FILE_NAME_MESSAGE} (it "
                               "would become the chain head's name)", "give the model files plain names")

    def _empty_model_arm(self, record: dict, dest: Path) -> tuple[dict, list]:
        """AN-38 (design rev. 32): the baseline arm of a `baseline_asset` registration has no model files. Its model
        directory is an empty, read-only directory the keeper owns (the generator reads the base weights from
        `/assets/<name>`); the record the generator path receives names it under the keeper's own key (a key of the same
        name in the sent record is dropped), which `KeeperInference._model_dir` accepts for an empty `files` list only."""
        dest.mkdir(mode=0o700)
        os.chmod(dest, 0o500)
        sent = {k: v for k, v in record.items() if k not in ("files", "empty_model_dir")}
        return {**sent, "files": [], "empty_model_dir": str(dest)}, []

    def _check_batch(self, base_rec: dict, cand_rec: dict, *, baseline_asset: bool = False) -> None:
        """AN-8 (revision 25), before the grant: a batch generator runs only in the keeper's inference container, on
        the copy of the model files each arm lists."""
        if self.inference is None or not hasattr(self.inference, "ready"):
            raise _problem("AN-8", "registration.base_model.generator", "this keeper runs no inference container",
                           "start the keeper with an inference image (--inference-image; `gatedtrain setup host` "
                           "prints the command), or register a per-item generator")
        for arm, rec in (("baseline", base_rec), ("candidate", cand_rec)):
            if baseline_asset and arm == "baseline":          # the base is the asset; its record lists no files
                continue
            files = rec.get("files")
            if not (isinstance(files, list) and files):
                raise _problem("AN-8", f"{arm}.record.files", "a batch generator's model reference must list its "
                               "model files (the keeper mounts its copy of them)",
                               "list each model file with its sha256 under `files`")

    def _baseline_key(self, base_id: str, full: dict, ev: dict, *, by_files: bool = False) -> str:
        """The baseline cache key on the set: the sampler, eval seeds and evaluator plus the baseline's identity,
        which is the model-reference sha (every project outside a campaign: the key is unchanged) or, `by_files`,
        the sha256 of its sorted `[name, sha256]` file set (enrolled rounds, design section 5.2 change 3), so a new
        reference to the same files (another `label` or `job_id`) hits the cache."""
        ident = {"baseline_files_sha256": base_id} if by_files else {"baseline_model_sha256": base_id}
        # AN-38: a baseline scored with one asset set or one pack version is never reused with another; a
        # registration without the keys has the key of revision 30
        assets = {k: full[k] for k in ("generator_assets", "environment_sha256") if k in full}
        if is_multi(full):         # AN-41: the key holds every clause's evaluator and margin
            assets["clauses"] = [{"name": c["name"], "evaluator": e, "margin": c["margin"], "type": c["type"]}
                                 for c, e in zip(full["clauses"], full["evaluators"])]
        return sha256_bytes(canonical_json({**ident, "sampler": full.get("sampler"),
                                            "eval_seeds": guards.first_clause(full).get("eval_seeds"),
                                            "evaluator": ev, **assets}))

    def _grant(self, project_id: str | None, sealed_id: str, registration_hash: str, base_sha: str, cand_sha: str,
               wealth: float, j: int, full: dict, ev: dict, *, files: dict | None = None,
               campaign: dict | None = None) -> dict:
        """Commit and sign the spend. `files` (enrolled rounds and campaign tests): both arms' file-hash sets,
        recorded in the attempt as `baseline_files` and `candidate_files`; the baseline cache is then keyed by the
        file set. `campaign` (`{owner, purpose, round}`): a campaign-owned attempt, which names its owner in place
        of a project id and is noted in no project and appended to no records file."""
        alpha = ai.bid(wealth)
        attempt_id = f"{_hex(sealed_id)[:16]}.{j}"
        utc = _utc_now()
        ident = {"attempt_id": attempt_id, "j": j, "project_id": project_id, "sealed_id": sealed_id} \
            if campaign is None else {"attempt_id": attempt_id, "j": j, **campaign, "sealed_id": sealed_id}
        claim = signing.sign(self.key, "claim", {**ident, "registration_hash": registration_hash,
                                                 "baseline_model_sha256": base_sha, "candidate_model_sha256": cand_sha,
                                                 "alpha": alpha, "utc": utc, "keeper_mode": self._mode_now,
                                                 **{k: full[k] for k in ("generator_assets", "environment_sha256")
                                                    if k in full}})
        grant = signing.sign(self.key, "ledger_entry", {"entry": "grant", **ident, "alpha": alpha,
                                                        "wealth_before": wealth, "utc": utc})
        if files is None:
            key, extra = self._baseline_key(base_sha, full, ev), {}
        else:
            key = self._baseline_key(sha256_bytes(canonical_json(files["baseline"])), full, ev, by_files=True)
            extra = {"baseline_files": files["baseline"], "candidate_files": files["candidate"]}
        att = {"schema": SCHEMA_ATTEMPT, "schema_version": STATE_SCHEMA_VERSION, **ident,
               "registration_hash": registration_hash, "baseline_model_sha256": base_sha,
               "candidate_model_sha256": cand_sha, "baseline_key": key, **extra,
               "claim": claim, "grant": grant, "gate_record": None, "summary": None, "settle": None}
        self._write_json(self._attempt_rel(sealed_id, j), att)            # the commit point of the spend
        if campaign is None:
            self._record_attempt(project_id, attempt_id)
            self._append_record(project_id, claim)
            self._append_record(project_id, grant)
        return att

    def _score(self, att: dict, full: dict, found: tuple[scorers.ScorerSpec, dict], fn: Any, base_rec: dict,
               cand_rec: dict, ev: dict, copies: Path, *, batch: BatchGenerator | None = None,
               keep_copies: bool = False) -> None:
        """Score both arms on the records that name the keeper's copies; each arm's copy is removed (best effort)
        once it is scored, unless `keep_copies` (a close's copies serve its C test and every R test; the close
        removes them). With `batch`, each arm runs in the keeper's inference container, and each container run
        is noted in the attempt (`inference`, signed in its gate record)."""
        spec, params = found
        score = scorers.bind(spec, params)
        items = self._items(att["sealed_id"])
        generate = _canonical_output(fn) if fn is not None else None
        set_rel = self._set_rel(att["sealed_id"])
        base_rel = f"{set_rel}/baseline/{_hex(att['baseline_key'])}.json"
        multi = is_multi(full)

        def arm_records(arm: str, rec: dict) -> tuple[list, dict]:
            if not multi:
                return self._score_arm(att, arm, items, generate, rec, full, score, spec, batch), {}
            both, kept = sealed_eval.clause_scorer(self._clause_scorers(full))     # AN-41: one run, every scorer
            try:
                records = self._score_arm(att, arm, items, generate, rec, full, both, spec, batch)
            except sealed_eval.ClauseScoreCrash:
                raise Refused([Problem("AN-9", "evaluate", "the attempt crashed: a registered scorer could not "
                                       "score a prediction", "fix the scorer of the scenario pack")]) from None
            return records, sealed_eval.clause_records(records, kept)
        if self._read_arm(base_rel) is None:                  # scored once per set and key
            records, extra = arm_records("baseline", base_rec)
            self._write_arm(base_rel, att["baseline_model_sha256"], records, *([extra] if extra else []))
        if not keep_copies:
            self._discard_copies(copies / "baseline")
        records, extra = arm_records("candidate", cand_rec)
        if not keep_copies:
            self._discard_copies(copies / "candidate")
        self._write_arm(f"{set_rel}/records/{att['j']:06d}.json", att["candidate_model_sha256"], records,
                        *([extra] if extra else []))          # a project without guards writes as it always did

    @staticmethod
    def _smoke_problem(full: dict) -> str | None:
        """Design 05 §18.13.4: the registered pack's scorers of every clause are total on the pack's smoke items; the text
        of the first problem, or None. A pack that declares none has no clause form (a defect then could cost alpha)."""
        served = registered_generator(full)
        items = scenario_smoke_items().get(served[0]) if served else None
        if not items:
            return ("the scenario pack declares no `smoke_items`, so the keeper cannot check that the clauses' scorers "
                    "score without a defect before an attempt costs alpha")
        for ev in full["evaluators"]:
            found = scorers.spec_for_evaluator(ev)
            if found is None:
                return None                 # an unresolvable evaluator is refused with its own text elsewhere
            spec = found[0]
            problem = guards.smoke_problem(spec.name, scorers.bind(*found), spec.label_ok, spec.score_range, items)
            if problem is not None:
                return problem
        return None

    @staticmethod
    def _clause_scorers(full: dict) -> list[tuple[str, Any, tuple[float, float]]]:
        """Each clause's name, bound scorer and score range, in the registration's order (AN-41)."""
        out = []
        for c, ev in zip(full["clauses"], full["evaluators"]):
            found = scorers.spec_for_evaluator(ev)
            if found is None or ev.get("manifest_hash") != resolved_evaluator_hash(ev):
                raise _problem("AN-8", "registration.evaluators", "a registered evaluator is not the scorer the keeper "
                               "runs", "register again with the scorers the keeper serves")
            out.append((c["name"], scorers.bind(*found), found[0].score_range))
        return out

    def _score_arm(self, att: dict, arm: str, items: list[dict], generate: Any, rec: dict, full: dict, score: Any,
                   spec: scorers.ScorerSpec, batch: BatchGenerator | None) -> list:
        if batch is None:
            return sealed_eval.score_arm(items, generate, rec, full, score, score_range=spec.score_range,
                                         scorer_name=spec.name)
        self.inference.last_run = None
        try:
            records = sealed_eval.score_arm(items, None, rec, full, score, score_range=spec.score_range,
                                            scorer_name=spec.name, batch=batch, runner=self.inference,
                                            seed_free=self._seed_free(full))
        finally:                       # a crashed container counts too: the settle signs what ran
            run = self.inference.last_run
            if run is not None:
                row = {**run, "arm": arm}                                          # the state sets the arm
                if "environment_sha256" in full:                                   # AN-38: the run names it
                    row["environment_sha256"] = full["environment_sha256"]
                att.setdefault("inference", []).append(row)
                self.inference.last_run = None
        self._write_json(self._attempt_rel(att["sealed_id"], att["j"]), att)   # before the arm's records
        return records

    # ---- attempts: gate and settle ----------------------------------------------------------------------------------

    def _settle_open(self, sealed_id: str) -> None:
        for att in self._attempts(sealed_id):
            if att.get("settle") is None:
                self._settle(att)

    def _decide(self, att: dict, full: dict, *, missing: bool = False) -> dict:
        """The gate result at the claim's alpha; missing per-item records (a crash, a kill during scoring) make it
        MISSING, and so does `missing` (a campaign-owned attempt found open at a restart)."""
        if is_multi(full):
            return self._decide_clauses(att, full, missing=missing)
        alpha = att["grant"]["record"]["alpha"]
        set_rel = self._set_rel(att["sealed_id"])
        evs = full.get("evaluators")
        found = scorers.spec_for_evaluator(evs[0] if isinstance(evs, list) and evs and isinstance(evs[0], dict)
                                           else {})
        score_range = found[0].score_range if found else (0.0, 1.0)
        base = self._read_arm(f"{set_rel}/baseline/{_hex(att['baseline_key'])}.json")
        cand = self._read_arm(f"{set_rel}/records/{att['j']:06d}.json")
        expected = {"baseline": att["baseline_model_sha256"], "candidate": att["candidate_model_sha256"]}
        n_sealed = len(self._items(att["sealed_id"]))

        def run(b: list | None, c: list | None) -> dict:
            return sealed_eval.decide(full, {"records": b or [], "model_ref_sha256": expected["baseline"]},
                                      {"records": c or [], "model_ref_sha256": expected["candidate"]},
                                      alpha=alpha, n_sealed=n_sealed, expected_models=expected,
                                      score_range=score_range)
        if missing or found is None or base is None or cand is None:
            return run(None, None)
        try:
            return run(base, cand)
        except Exception:                                    # never leave a granted attempt unsettled
            return run(None, None)

    def _decide_clauses(self, att: dict, full: dict, *, missing: bool = False) -> dict:
        """AN-41: the gate result of a registration with guards: each clause on its own records at the claim's alpha,
        resampling the pack's clusters, combined by `and`. Missing records make every clause MISSING."""
        set_rel = self._set_rel(att["sealed_id"])
        items = self._items(att["sealed_id"])
        names = [c["name"] for c in full["clauses"]]
        scorer_list = self._clause_scorers(full)
        ranges = {n: r for n, _, r in scorer_list}
        key = guards.first_clause(full).get("cluster_key")
        clusters = {i: it["input"][key] for i, it in enumerate(items)} if key is not None else None
        expected = {"baseline": att["baseline_model_sha256"], "candidate": att["candidate_model_sha256"]}
        base_rel = f"{set_rel}/baseline/{_hex(att['baseline_key'])}.json"
        cand_rel = f"{set_rel}/records/{att['j']:06d}.json"

        def arms(b: list | None, c: list | None, bx: dict, cx: dict) -> dict:
            out = {}
            for i, n in enumerate(names):
                br, cr = (b, c) if i == 0 else (bx.get(n), cx.get(n))
                out[n] = ({"records": br or [], "model_ref_sha256": expected["baseline"]},
                          {"records": cr or [], "model_ref_sha256": expected["candidate"]})
            return out

        def run(b, c, bx, cx) -> dict:
            return sealed_eval.decide_clauses(full, arms(b, c, bx, cx), alpha=att["grant"]["record"]["alpha"],
                                              n_sealed=len(items), expected_models=expected, ranges=ranges,
                                              clusters=clusters)
        if missing:
            return run(None, None, {}, {})
        base, cand = self._read_arm(base_rel), self._read_arm(cand_rel)
        if base is None or cand is None:
            return run(None, None, {}, {})
        try:
            return run(base, cand, self._read_arm_clauses(base_rel) or {}, self._read_arm_clauses(cand_rel) or {})
        except Exception:                                    # never leave a granted attempt unsettled
            return run(None, None, {}, {})

    def _settle(self, att: dict, *, crashed: bool = False) -> dict:
        """Gate the open attempt once, sign the gate record, summary and ledger settle, commit them in the attempt
        file, then append the driver-visible ones to the project's records. Returns the settled attempt. A
        campaign-owned attempt is committed in its attempt file only; `crashed` settles it as MISSING."""
        pid = att.get("project_id")
        full = self._attempt_registration(att)["registration"]
        grant = att["grant"]["record"]
        alpha = grant["alpha"]
        post_hoc = bool(full.get("post_hoc", False))
        result = self._decide(att, full, missing=crashed)
        gate_result = {**result, "alpha": alpha, "attempt_id": att["attempt_id"],
                       "registration_hash": att["registration_hash"], "post_hoc": post_hoc}
        status = result["status"]
        row = ai.settle(grant["wealth_before"], alpha, status == gates.PASS)
        ident = {k: att[k] for k in ("attempt_id", "j", "project_id", "sealed_id")} if att.get("owner") is None \
            else {k: att[k] for k in ("attempt_id", "j", "owner", "purpose", "round", "sealed_id")}
        utc = _utc_now()
        gate_record = signing.sign(self.key, "gate_record", {
            **ident, "registration_hash": att["registration_hash"],
            "candidate_model_sha256": att["candidate_model_sha256"], "result": gate_result,
            "inference": list(att.get("inference") or []), "utc": utc})
        summary = signing.sign(self.key, "gate_summary", {
            **ident, "registration_hash": att["registration_hash"],
            "status": guards.driver_status(status, crashed) if is_multi(full) else status, "alpha": alpha,
            "alpha_spent": row["cost"], "alpha_earned": row["earned"], "wealth_after": row["wealth_after"],
            "post_hoc": post_hoc})
        settle = signing.sign(self.key, "ledger_entry", {"entry": "settle", **ident, **row, "utc": utc})
        att = {**att, "gate_record": gate_record, "summary": summary, "settle": settle}
        self._write_json(self._attempt_rel(att["sealed_id"], att["j"]), att)     # the commit point of the settle
        if att.get("owner") is not None:          # a campaign's test: no project, no records file (design 5.5)
            return att
        enrolment = self._project(pid).get("enrolment")
        if enrolment is None:                     # a round project never sees a gate summary (design section 5.5)
            self._append_record(pid, summary)
        self._append_record(pid, settle)
        if enrolment is not None:                                  # the round's result and the chain head
            self._sync_rounds(enrolment["campaign_id"])
        return att

    def gate(self, project_id: str, attempt_id: str, peer_uid: int | None = None) -> dict:
        """The attempt's gate summary and ledger settle envelopes (AN-9); computed once, then the stored ones. For an
        enrolled round project, `{ledger, round}`: the settle and the round number, no summary."""
        with self._mutex:
            doc, _ = self._taken_in(project_id)
            self._begin(project_id, doc["sealed_id"], peer_uid, enforce=True)
            self._check_set(doc["sealed_id"])
            found = [a for a in self._attempts(doc["sealed_id"])
                     if a["attempt_id"] == attempt_id and a.get("project_id") == project_id]
            if not found:
                raise _problem("AN-9", "attempt_id", "this project has no sealed attempt with this id",
                               "pass the attempt_id that evaluate returned for this project")
            att = found[0]
            if att.get("settle") is None:
                att = self._settle(att)
            enrolment = doc.get("enrolment")
            if enrolment is not None:             # design section 5.5: the settle (passed or not), never a status
                return {"ledger": att["settle"], "round": enrolment["round"]}
            return {"summary": att["summary"], "ledger": att["settle"]}

    # ---- report (AN-10, AN-16) --------------------------------------------------------------------------------------

    def report(self, project_id: str, compute: dict | None = None, peer_uid: int | None = None) -> dict:
        """Settle the set's open attempt, build and sign `report.json` (`schema_version` 2) from keeper records, close
        the sealed set (AN-16). A second call returns the stored envelope. `compute` (optional, AN-10): the driver's
        backend totals `{jobs, seconds, gpu_seconds}`, stated in the report as the driver's. An enrolled round
        project gets its signed round result instead (`_round_result`; `compute` is checked, then not used)."""
        with self._mutex:
            doc, rec = self._taken_in(project_id)
            backend = _backend_compute(compute)
            sealed_id = doc["sealed_id"]
            self._begin(project_id, sealed_id, peer_uid)
            self._check_set(sealed_id)
            if doc.get("enrolment") is not None:           # design section 5.2 change 2: no report, no close
                self._report_regression(doc)
                return {"report": self._round_result(doc)}
            rel = f"{self._project_rel(project_id)}/report.json"
            stored = self._read_json(rel, SCHEMA_STORED_REPORT)
            if stored is not None:
                signing.verify(stored["envelope"], self.key.public_key(), kind="report")
                self._close_set(sealed_id)
                self._append_record(project_id, stored["envelope"])
                return {"report": stored["envelope"]}
            self._settle_open(sealed_id)
            atts = self._attempts(sealed_id)
            mine = [a for a in atts if a.get("project_id") == project_id]
            if not mine:
                raise _problem("AN-10", "project", "the project has no settled sealed attempt to report",
                               "evaluate a candidate and gate it first")
            report = self._build_report(project_id, rec, atts, mine, backend)
            env = signing.sign(self.key, "report", report)
            self._close_set(sealed_id)              # before the report is stored: never a stored report on an open set
            self._write_json(rel, {"schema": SCHEMA_STORED_REPORT, "schema_version": STATE_SCHEMA_VERSION,
                                   "project_id": project_id, "sealed_id": sealed_id, "envelope": env})
            self._append_record(project_id, env)
            return {"report": env}

    # ---- round result (design section 5.2 change 2, 5.5) -------------------------------------------------------------

    def _round_result_rel(self, project_id: str) -> str:
        return f"{self._project_rel(project_id)}/round_result.json"

    def _round_result(self, doc: dict) -> dict:
        """The enrolled project's round result envelope: the stored (latest) one, else signed now from its settled S
        attempt (an open one settles first, as not passed when its records are missing) and the round's `accepted`
        bit. `accepted` is True only for a round accepted by `_sync_rounds` (S passed and the regression guard waived,
        or its regression sets held); a pass whose regression sets are still to be checked is reported not
        accepted until the regression check signs the final result (`_put_round_result` again). The set is never
        closed."""
        pid = doc["project_id"]
        cid, n = doc["enrolment"]["campaign_id"], doc["enrolment"]["round"]
        done = [r for r in self.campaigns.rounds(cid) if r["n"] == n and r.get("project_id") == pid and
                isinstance(r.get("regression"), dict) and isinstance(r["regression"].get("held"), bool)]
        if done:              # the check finished: its final result, signed now if a stop came before (never twice)
            self._finish_regression(cid, done[0])
        stored = self._read_json(self._round_result_rel(pid), SCHEMA_STORED_ROUND_RESULT)
        if stored is not None:
            signing.verify(stored["envelope"], self.key.public_key(), kind="round_result")
            self._append_copy(pid, stored["envelope"])
            self.campaigns.append_record(cid, stored["envelope"])
            return stored["envelope"]
        sealed_id = doc["sealed_id"]
        self._settle_open(sealed_id)
        mine = [a for a in self._attempts(sealed_id) if a.get("project_id") == pid]
        if not mine:
            raise _problem("AN-10", "project", "the project has no settled sealed attempt to report",
                           "evaluate a candidate and gate it first")
        self._sync_rounds(cid)
        found = [r for r in self.campaigns.rounds(cid) if r["n"] == n]
        if not found or found[0]["project_id"] != pid:
            raise _damaged(f"{self._project_rel(pid)}/project.json")
        return self._put_round_result(pid, cid, n, found[0].get("accepted") is True, mine[0]["settle"]["record"])

    def _put_round_result(self, project_id: str, campaign_id: str, n: int, accepted: bool, settle: dict) -> dict:
        """Sign round n's result (exactly `ROUND_RESULT_KEYS`: the one bit and the S ledger's settle numbers), store
        it as the project's `round_result.json` (the commit point; it replaces an earlier one, so the latest wins),
        then append it to the project's and the campaign's records. The regression check calls this again with the
        final `accepted` once the regression sets were checked; readers take the last `round_result` of a round in
        record order."""
        record = {"round": n, "accepted": bool(accepted), "alpha_spent": settle["cost"],
                  "alpha_earned": settle["earned"], "wealth_after": settle["wealth_after"], "utc": _utc_now()}
        env = signing.sign(self.key, "round_result", record)
        self._write_json(self._round_result_rel(project_id), {
            "schema": SCHEMA_STORED_ROUND_RESULT, "schema_version": STATE_SCHEMA_VERSION, "project_id": project_id,
            "campaign_id": campaign_id, "round": n, "envelope": env})
        self._append_copy(project_id, env)
        self.campaigns.append_record(campaign_id, env)
        return env

    # ---- the records a round's regression check runs on --------------------------------------------------------------

    def _campaign_model_rel(self, campaign_id: str, name: str) -> str:
        return f"{self.campaigns._rel(campaign_id)}/models/{name}.json"

    def _campaign_model(self, campaign_id: str, name: str) -> dict | None:
        """A model record the campaign keeps (`model_0`, or `round-<n>`: that round's candidate) as `{record,
        sha256}`, the arm shape `campaign_check_regression` takes; None when none is stored."""
        rel = self._campaign_model_rel(campaign_id, name)
        doc = self._read_json(rel, SCHEMA_CAMPAIGN_MODEL)
        if doc is None:
            return None
        arm = doc.get("arm")
        try:
            ok = isinstance(arm, dict) and set(arm) == {"record", "sha256"} and \
                sha256_bytes(canonical_json(arm["record"])) == arm["sha256"]
        except (ValueError, TypeError, RecursionError):
            ok = False
        if not ok:
            raise _damaged(rel)
        return arm

    def _model_0(self, campaign_id: str, doc: dict, supplied: Any) -> dict:
        """model_0's `{record, sha256}` for a campaign test (design section 5.6): the record the keeper kept at the
        first granted round's `evaluate` on the start files (`_keep_round_models`), never a record sent with the test,
        so a field added to a sent record never reaches the generator. A sent `baseline` is still taken (the ops kept
        their arguments) and must list the start files (AN-8). Only when no record is kept (state from before the
        store) is a sent record used, and only the very record a granted round attempt on the start files ran as its
        baseline (same sha256); it is then kept. Refused (AN-37) otherwise."""
        sent = None
        if supplied is not None:
            sent = self._arm_args("baseline", supplied)
            if self._declared_files(sent[0]) != doc["start_files"]:
                raise _problem("AN-8", "baseline.record.files", "the baseline's files are not the campaign's start "
                               "files; every regression and closing test compares with the start model (model_0)",
                               "send the start model's record (the campaign's start files), or leave it out")
        kept = self._campaign_model(campaign_id, "model_0")
        if kept is not None:
            return kept
        if sent is not None and any(a.get("baseline_model_sha256") == sent[1] and
                                    a.get("baseline_files") == doc["start_files"]
                                    for a in self._attempts(doc["target_sealed_id"])):
            arm_ = {"record": sent[0], "sha256": sent[1]}
            self._write_json(self._campaign_model_rel(campaign_id, "model_0"), {
                "schema": SCHEMA_CAMPAIGN_MODEL, "schema_version": STATE_SCHEMA_VERSION, "arm": arm_})
            return arm_
        raise _problem(CAMPAIGN_RULE, "regression",
                       "the keeper holds no record of the campaign's start model (model_0), "
                       "so it cannot run the campaign's tests", "send baseline: the record a round's sealed attempt "
                       "on the start files used as its baseline, unchanged (`campaign_check_regression`); or close "
                       "the campaign with abandon_pending or skip_closing_test (the person's step)")

    def _keep_round_models(self, campaign_id: str, n: int, base_files: list, base: tuple[dict, str],
                           cand: tuple[dict, str]) -> None:
        """At `evaluate` of round n, right after the grant (a refused request keeps nothing), with both arms' records
        hash-checked and their files copied and hashed by the keeper: keep the candidate's record as `round-<n>`, and
        the baseline's as `model_0` when its files are the campaign's start files and no model_0 is kept yet (a later
        round's baseline is the chain head). The keeper's own `report` runs the round's regression check on them;
        they are never sent back."""
        doc = self.campaigns.get(campaign_id)
        if base_files == doc["start_files"] and self._campaign_model(campaign_id, "model_0") is None:
            self._write_json(self._campaign_model_rel(campaign_id, "model_0"), {
                "schema": SCHEMA_CAMPAIGN_MODEL, "schema_version": STATE_SCHEMA_VERSION,
                "arm": {"record": base[0], "sha256": base[1]}})
        self._write_json(self._campaign_model_rel(campaign_id, f"round-{n}"), {
            "schema": SCHEMA_CAMPAIGN_MODEL, "schema_version": STATE_SCHEMA_VERSION,
            "arm": {"record": cand[0], "sha256": cand[1]}})

    def _report_regression(self, doc: dict) -> None:
        """`report` of an enrolled round project: when the round's S attempt settled as passed, the campaign has
        regression sets and the round's check has not run, run it (`campaign_check_regression`, on the records kept
        at `evaluate`: model_0 and the round's candidate) so the round result signed next is final. Nothing for a
        round that did not pass, a waived guard, a finished check or a campaign that is no longer open."""
        cid, n = doc["enrolment"]["campaign_id"], doc["enrolment"]["round"]
        self._settle_open(doc["sealed_id"])
        campaign = self._sync_rounds(cid)
        regs = campaign["regression"] if isinstance(campaign["regression"], list) else []
        found = [r for r in self.campaigns.rounds(cid) if r["n"] == n]
        if not regs or campaign["status"] != "open" or not found or found[0]["state"] != "passed" or \
                found[0].get("accepted") is not None:
            return
        model_0, cand = self._campaign_model(cid, "model_0"), self._campaign_model(cid, f"round-{n}")
        if model_0 is None or cand is None:
            what = "the campaign's start model (model_0)" if model_0 is None else f"round {n}'s candidate"
            raise _problem(CAMPAIGN_RULE, "regression", f"the keeper holds no record of {what}, so it cannot run round "
                           f"{n}'s regression check", "send the check with `campaign_check_regression` (baseline: the "
                           "record round 1's sealed attempt used as its baseline, unchanged; candidate: the round's "
                           "candidate), then report again; or close the campaign with abandon_pending (the person's "
                           "step)")
        self.campaign_check_regression(cid, n, model_0, cand, peer_uid=self._peer_uid)    # the report's own peer

    # ---- the regression guard: campaign-owned non-inferiority tests (design section 5.2, 5.6) ------------------------

    def campaign_check_regression(self, campaign_id: str, n: int, baseline: dict, candidate: dict,
                                  peer_uid: int | None = None) -> dict:
        """Round n's regression check, after its sealed attempt on S settled as passed: each regression set R is
        tested once, by the campaign (`_regression_test`: non-inferiority at the set's confirmed margin, the bid of
        the set's own ledger, the candidate against model_0, the campaign's start files). The round is accepted
        only when every set held (PASS); FAIL, INCONCLUSIVE and a crash all count as not held. Then the round's
        final `round_result` is signed (the latest wins) and the chain head moves for an accepted round. Returns
        `{held}` only, never a set's own result. Idempotent and resumable (a client that gave up waiting may
        send the same request again): a set tested before (also before a crash) is not tested
        again, and a finished check returns its stored result. `candidate` is the round's candidate record (the one
        its sealed attempt tested, by its sha256). The baseline of every test is the model_0 record the keeper kept at
        round 1's `evaluate` (`_model_0`); the `baseline` sent is only checked to list the start files."""
        if not (isinstance(n, int) and not isinstance(n, bool) and n >= 1):
            raise _problem(CAMPAIGN_RULE, "round", "the round is not a positive whole number",
                           "send a round number it opened")
        with self._mutex:
            doc = self._sync_rounds(campaign_id)
            regs = doc["regression"] if isinstance(doc["regression"], list) else []
            if not regs:
                raise _problem(CAMPAIGN_RULE, "regression",
                               "the campaign has no regression sets (the person waived the "
                               "guard), so a round's result is final at its round test",
                               "write the round result (`report`)")
            found = [r for r in self.campaigns.rounds(campaign_id) if r["n"] == n]
            if not found:
                raise _problem(CAMPAIGN_RULE, "round",
                               "the campaign has no such round", "send a round number it opened")
            rnd = found[0]
            if doc["status"] != "open":
                raise _problem(CAMPAIGN_RULE, "campaign",
                               "the campaign is closing or closed; its sets take no further test",
                               "read the campaign report (`campaign_close` returns the stored one)")
            done = rnd.get("regression")
            if isinstance(done, dict) and isinstance(done.get("held"), bool):      # finished: its stored result
                self._campaign_ready(doc, peer_uid, enforce=False)
                self._finish_regression(campaign_id, rnd)
                return {"held": done["held"]}
            if doc["status"] != "open" or rnd["state"] != "passed" or rnd.get("accepted") is not None:
                raise _problem(CAMPAIGN_RULE, "round",
                               f"round {n} has no sealed attempt that settled as passed and waits "
                               "for its regression check; regression sets are tested only after a round test passed",
                               "evaluate and gate the round's attempt first; a round whose test did not pass is final")
            s_att = [a for a in self._attempts(doc["target_sealed_id"]) if a["attempt_id"] == rnd["attempt_id"]]
            if not s_att:
                raise _damaged(self.campaigns._round_rel(campaign_id, n))
            _, cand_sha = self._arm_args("candidate", candidate)
            if cand_sha != s_att[0]["candidate_model_sha256"]:
                raise _problem("AN-8", "candidate.sha256", f"the candidate is not the model round {n}'s sealed attempt "
                               "tested", "send the round's candidate record unchanged")
            source = self._stored_registration(rnd["project_id"], s_att[0]["registration_hash"])
            if source is None:
                raise _damaged(self._registration_rel(rnd["project_id"], s_att[0]["registration_hash"]))
            source = source["registration"]
            model_0 = self._model_0(campaign_id, doc, baseline)
            base_sha = model_0["sha256"]
            for reg_set in regs:                     # every set's registration is checked before the first spend
                if not self._round_tests(campaign_id, reg_set, n):
                    self._check_registration(*self._regression_check_args(doc, reg_set),
                                             self._regression_registration(doc, reg_set, source, base_sha),
                                             regression=(doc, reg_set))
            self._campaign_ready(doc, peer_uid)                    # AN-28 before the first spend; the claims' mode
            attempts, held = [], True
            for reg_set in regs:
                mine = self._round_tests(campaign_id, reg_set, n)
                if mine:
                    att = mine[0]
                    if att.get("settle") is None:           # open after a stop the start did not see: not passed
                        att = self._settle(att, crashed=True)
                elif not ai.can_bid(self._wealth(self._attempts(reg_set["sealed_id"]))):
                    attempts.append(None)                    # nothing left to bid: not held, nothing spent
                    held = False
                    continue
                else:
                    att = self._regression_test(campaign_id, reg_set, purpose="round", n=n, baseline=model_0,
                                                candidate=candidate, candidate_files=rnd["candidate_files"],
                                                source=source)
                attempts.append(att["attempt_id"])
                held = held and att["settle"]["record"]["passed"] is True
            rnd = {**rnd, "accepted": held, "regression": {"held": held, "attempts": attempts}}
            self.campaigns.put_round(campaign_id, n, rnd)          # the commit point of the round's acceptance
            self._finish_regression(campaign_id, rnd)
            return {"held": held}

    def _round_tests(self, campaign_id: str, reg_set: dict, n: int) -> list[dict]:
        """The campaign's tests of the set for round n (at most one)."""
        return [a for a in self._attempts(reg_set["sealed_id"])
                if (a.get("owner") or {}).get("id") == campaign_id and a.get("purpose") == "round"
                and a.get("round") == n]

    def _regression_check_args(self, doc: dict, reg_set: dict) -> tuple[dict, dict]:
        """(the set as `_check_registration` reads a project: its sealed id, no attempts; the set's intake record)."""
        rec = self._intake_record(reg_set["data_sha256"])
        if rec is None or rec["sealed_id"] != reg_set["sealed_id"]:
            raise _damaged(f"intakes/{_hex(reg_set['data_sha256'])}.json")
        return {"project_id": None, "sealed_id": reg_set["sealed_id"], "attempts": [],
                "latest_registration": None}, rec

    @staticmethod
    def _regression_registration(doc: dict, reg_set: dict, source: dict, base_sha: str) -> dict:
        """The campaign's registration for a test of a regression set: one non-inferiority clause at the set's
        confirmed margin (planned at a true difference of 0, as the set was sized), the set's scorer, the deployment
        (sampler, eval seeds, samples per item) and generator of the round registration `source` (the campaign
        pins them, design section 5.3), and model_0's reference `base_sha` as the base."""
        spec = scorers.resolve(reg_set["scorer"])
        evaluator = scorers.evaluator_entry(spec, reg_set["scorer_params"])
        dep = _deployment(source)
        seeds = list(dep["eval_seeds"] or [])
        clause = {"type": "non_inferiority", "metric": spec.name, "direction": reg_set["direction"],
                  "margin": reg_set["margin"], "alpha": PLANNING_ALPHA, "power": sealed_eval.DEFAULT_POWER,
                  "planning_effect": 0.0, "sigma_plan": "fixed", "unit": "item",
                  "samples_per_item": dep["samples_per_item"] if dep["samples_per_item"] is not None else len(seeds),
                  "eval_seeds": seeds, "interval": "cluster_bootstrap", "blocking": True}
        v = {"scorer": spec.name, "direction": reg_set["direction"], "margin": reg_set["margin"],
             "alpha": PLANNING_ALPHA}
        return _registration(v, reg_set["sealed_id"], {"sampler": dep["sampler"], "eval_seeds": seeds}, base_sha,
                             registered_generator(source), evaluator, KEEPER_SIGNED_BY, clause=clause)

    def _store_campaign_registration(self, campaign_id: str, sealed_id: str, reg: dict) -> str:
        digest = sha256_bytes(canonical_json(reg))
        if self._campaign_registration(campaign_id, digest) is None:
            env = signing.sign(self.key, "registration", {"campaign_id": campaign_id, "sealed_id": sealed_id,
                                                          "hash": digest, "registration": reg, "utc": _utc_now()})
            self._write_json(self._campaign_registration_rel(campaign_id, digest), {
                "schema": SCHEMA_REGISTRATION, "schema_version": STATE_SCHEMA_VERSION, "hash": digest,
                "registration": reg, "envelope": env})
        return digest

    def _regression_test(self, campaign_id: str, reg_set: dict, *, purpose: str, n: int | None, baseline: dict,
                         candidate: dict, candidate_files: list, source: dict,
                         arms: tuple[dict, dict, Path] | None = None) -> dict:
        """One campaign-owned test of a regression set (round n's check, or the closing test): the campaign's
        non-inferiority registration, checked and stored under the campaign; at most `max_rounds` round tests and
        `max_rounds + 1` tests in all per set (the last one for the closing test); then `_campaign_test`. Returns
        the settled attempt."""
        if purpose not in CAMPAIGN_PURPOSES:
            raise ValueError(f"unknown purpose {purpose!r}")
        doc = self.campaigns.get(campaign_id)
        sealed_id = reg_set["sealed_id"]
        if self._closed(sealed_id):
            raise _problem("AN-16", "regression", "the campaign closed its regression sets; no further test is "
                           "allowed on them", "read the campaign report")
        _, base_sha = self._arm_args("baseline", baseline)
        _, cand_sha = self._arm_args("candidate", candidate)
        if cand_sha == base_sha:
            raise _problem("AN-8", "candidate", "the candidate and the baseline are the same model",
                           "send the trained candidate's record")
        mine = [a for a in self._attempts(sealed_id) if (a.get("owner") or {}).get("id") == campaign_id]
        cap = doc["caps"]["max_rounds"]
        if len(mine) >= cap + 1 or sum(a.get("purpose") == purpose for a in mine) >= \
                (cap if purpose == "round" else 1):
            raise _problem(CAMPAIGN_RULE, "regression",
                           f"a regression set takes at most {cap + 1} tests in this campaign "
                           f"(one per round, max_rounds {cap}, and one closing test), and its tests of this kind "
                           "are used up", "nothing more can be tested on the regression sets; close the campaign")
        reg = self._regression_registration(doc, reg_set, source, base_sha)
        self._check_registration(*self._regression_check_args(doc, reg_set), reg, regression=(doc, reg_set))
        return self._campaign_test(campaign_id, sealed_id, reg, purpose=purpose, n=n, baseline=baseline,
                                   candidate=candidate, candidate_files=candidate_files, what="a regression set",
                                   arms=arms)

    def _test_plan(self, reg: dict, base_rec: dict, cand_rec: dict) -> tuple[Any, Any, Any, dict]:
        """The checks of a campaign test that need no file (before the grant, and before a close commits `closing`):
        the keeper serves the registered pack's generator, both records name it, the registered evaluator is a scorer
        the keeper runs, and a batch generator takes both records. Returns `(fn, gen, found, ev)`."""
        served = registered_generator(reg)
        fn = scenario_generators().get(served[1]) if served else None
        gen = scenario_batch_generators().get(served[1]) if served else None
        if (fn is None and gen is None) or scenario_pack_of(served[1]) != served[0]:
            raise _problem("AN-8", "registration.base_model.generator", "the keeper does not serve the registered "
                           "scenario pack and generator", "install the registered scenario pack in the keeper")
        for arm, model_rec in (("baseline", base_rec), ("candidate", cand_rec)):
            if model_rec.get("generator") != served[1]:
                raise _problem("AN-8", f"{arm}.record.generator", f"the {arm} model names another generator than "
                               "the registered one", "both models must be served by the registered generator")
        ev = reg["evaluators"][0]
        found = scorers.spec_for_evaluator(ev)
        if found is None:
            raise _problem("AN-8", "registration.evaluators[0]", "the registered evaluator is not the scorer the "
                           "keeper runs", "add the regression set with a scorer the keeper serves")
        if gen is not None:
            if gen.assets:
                raise _problem("AN-38", "registration.base_model.generator", "a campaign takes no pack whose "
                               "generator declares assets", "run the pack as a project, or use a pack without assets")
            self._check_batch(base_rec, cand_rec)
        return fn, gen, found, ev

    def _copy_arms(self, doc: dict, base_rec: dict, cand_rec: dict, candidate_files: list,
                   copies: Path) -> tuple[dict, dict]:
        """Copy both arms of a campaign test into `copies` and check them by the copies' hashes (AN-8): the baseline
        is the campaign's start files (model_0), the candidate `candidate_files`. Returns `(runs, files)`. A file
        system error is a refusal that names its class only."""
        try:
            (self.dir / MODELS_DIR).mkdir(mode=0o700, exist_ok=True)
            copies.mkdir(mode=0o700)
        except OSError as exc:
            raise _problem("AN-12", "models", f"the keeper cannot make its model copy directory "
                           f"({type(exc).__name__})", "check the keeper's state directory (space, permissions)") \
                from None
        runs, files = {}, {}
        for arm, model_rec in (("baseline", base_rec), ("candidate", cand_rec)):
            runs[arm], files[arm] = self._model_files(arm, model_rec, copies / arm)
        if files["baseline"] != doc["start_files"]:
            raise _problem("AN-8", "baseline.record.files", f"the baseline's {len(files['baseline'])} files are "
                           f"not the {len(doc['start_files'])} files of the campaign's start model; every "
                           "regression test compares with the start model (model_0)",
                           "send the start model's record (the campaign's start files)")
        if files["candidate"] != candidate_files:
            raise _problem("AN-8", "candidate.record.files", f"the candidate's {len(files['candidate'])} files "
                           "are not the files of the model under test", "send the tested candidate's record")
        return runs, files

    def _campaign_test(self, campaign_id: str, sealed_id: str, reg: dict, *, purpose: str, n: int | None,
                       baseline: dict, candidate: dict, candidate_files: list, what: str,
                       arms: tuple[dict, dict, Path] | None = None) -> dict:
        """One campaign-owned sealed test under the campaign's own checked registration `reg` (a regression set's or
        the closing set's): the checks of `_test_plan`, both arms copied and checked by file hash (`_copy_arms`:
        baseline the start files, model_0; candidate `candidate_files`) before the grant, or the copies a close
        already made and checked (`arms`: `(runs, files, copies)`, owned by the caller); the bid of the set's own
        ledger granted to the attempt whose `owner` is the campaign; both arms scored (model_0 once per set and key);
        then gated and settled. An exception while scoring settles the attempt as not passed (its class is never
        shown). Returns the settled attempt."""
        doc = self.campaigns.get(campaign_id)
        if sealed_id == doc["closing_sealed_id"] and (purpose != "closing" or self._attempts(sealed_id)):
            raise _problem(CAMPAIGN_RULE, "closing", "the closing set C is tested once, by the campaign's close",
                           "read the campaign report")                # defence in depth: C's one test
        base_rec, base_sha = self._arm_args("baseline", baseline)
        cand_rec, cand_sha = self._arm_args("candidate", candidate)
        if cand_sha == base_sha:
            raise _problem("AN-8", "candidate", "the candidate and the baseline are the same model",
                           "send the trained candidate's record")
        fn, gen, found, ev = self._test_plan(reg, base_rec, cand_rec)
        own = arms is None
        copies = self.dir / MODELS_DIR / secrets.token_hex(16) if own else arms[2]
        try:
            if own:
                runs, files = self._copy_arms(doc, base_rec, cand_rec, candidate_files, copies)   # before the grant
            else:
                runs, files = arms[0], arms[1]
                if files["candidate"] != candidate_files or files["baseline"] != doc["start_files"]:
                    raise ValueError("the prepared copies are not this test's arms")    # a caller's bug
            atts = self._attempts(sealed_id)
            wealth = self._wealth(atts)
            if not ai.can_bid(wealth):
                raise _problem("AN-15", "alpha", f"the alpha-investing wealth of {what} is spent",
                               "nothing more can be tested on the regression sets; close the campaign")
            digest = self._store_campaign_registration(campaign_id, sealed_id, reg)
            if gen is not None:
                self.inference.ready(gen)      # image, daemon, script, time bound, GPU wait: last before the grant
            att = self._grant(None, sealed_id, digest, base_sha, cand_sha, wealth, len(atts) + 1, reg, ev,
                              files=files, campaign={"owner": {"kind": "campaign", "id": campaign_id},
                                                     "purpose": purpose, "round": n})
            try:
                self._score(att, reg, found, fn, runs["baseline"], runs["candidate"], ev, copies, batch=gen,
                            keep_copies=not own)
            except Exception:                   # after the grant: settles as not passed (records missing)
                pass
            return self._settle(att)
        finally:
            if own:
                self._discard_copies(copies)

    def _finish_regression(self, campaign_id: str, rnd: dict) -> None:
        """After the round's acceptance was committed: sign its final round result (unless the round notes the one
        already signed and stored) and move the chain head (`_sync_rounds`)."""
        pid, n = rnd["project_id"], rnd["n"]
        stored = self._read_json(self._round_result_rel(pid), SCHEMA_STORED_ROUND_RESULT)
        signed = rnd["regression"].get("round_result_sha256")
        if stored is not None and signed is not None and signing.envelope_sha256(stored["envelope"]) == signed:
            self._append_copy(pid, stored["envelope"])                  # lost by a stop, if so
            self.campaigns.append_record(campaign_id, stored["envelope"])
        else:
            doc = self.campaigns.get(campaign_id)
            s_att = [a for a in self._attempts(doc["target_sealed_id"]) if a["attempt_id"] == rnd["attempt_id"]]
            env = self._put_round_result(pid, campaign_id, n, rnd["accepted"] is True,
                                         s_att[0]["settle"]["record"])
            self.campaigns.put_round(campaign_id, n, {
                **rnd, "regression": {**rnd["regression"], "round_result_sha256": signing.envelope_sha256(env)}})
        self._sync_rounds(campaign_id)

    def _settle_campaign_attempts(self) -> None:
        """At start: a campaign-owned attempt still open was cut off by a stop while it was tested;
        it settles as not passed (MISSING), whatever records it left, so a resumed check never tests the set again."""
        for campaign_id in self.campaigns.ids():
            doc = self.campaigns.get(campaign_id)              # the store holds whatever document it was given
            regs = doc.get("regression")
            sets = [r.get("sealed_id") for r in regs if isinstance(r, dict)] if isinstance(regs, list) else []
            for sealed_id in [*sets, doc.get("closing_sealed_id")]:
                if not (isinstance(sealed_id, str) and _SHA.fullmatch(sealed_id)):
                    continue
                for att in self._attempts(sealed_id):
                    if att.get("owner") is not None and att.get("settle") is None:
                        self._settle(att, crashed=True)

    # ---- closing a campaign: the closing test on C and R, the signed report (design section 5.2, 5.4, 5.6) -----------

    def _campaign_report_rel(self, campaign_id: str) -> str:
        return f"{self.campaigns._rel(campaign_id)}/report.json"

    def _stored_campaign_report(self, campaign_id: str) -> dict | None:
        stored = self._read_json(self._campaign_report_rel(campaign_id), SCHEMA_STORED_CAMPAIGN_REPORT)
        if stored is not None:
            signing.verify(stored["envelope"], self.key.public_key(), kind="campaign_report")
        return stored

    @staticmethod
    def _campaign_sets(doc: dict) -> list[str]:
        """S, C and every regression set of the campaign, in that order."""
        regs = doc["regression"] if isinstance(doc["regression"], list) else []
        return [doc["target_sealed_id"], doc["closing_sealed_id"], *(r["sealed_id"] for r in regs)]

    def _finish_close(self, campaign_id: str, env: dict) -> None:
        """After the report was stored (the commit point): every set closed, the campaign `closed`, the report in
        the campaign's records. Repeated safely (a stop between these steps, a second close, a restart)."""
        doc = self.campaigns.get(campaign_id)
        for sealed_id in self._campaign_sets(doc):
            self._close_set(sealed_id)
        if doc["status"] != "closed":
            self.campaigns.update(campaign_id, {**doc, "status": "closed"})
        self.campaigns.append_record(campaign_id, env)

    def _repair_campaign_reports(self) -> None:
        """At start: a campaign whose report was stored but whose close did not finish is finished now."""
        for campaign_id in self.campaigns.ids():
            if (self.dir / self._campaign_report_rel(campaign_id)).exists():
                self._finish_close(campaign_id, self._stored_campaign_report(campaign_id)["envelope"])

    @staticmethod
    def _declared_files(record: dict) -> list[list[str]] | None:
        """A model record's declared `[name, sha256]` pairs (a check before anything is copied; the copy's hashes
        decide later), or None when it lists no files."""
        files = record.get("files")
        if not (isinstance(files, list) and files and all(isinstance(f, dict) and isinstance(f.get("path"), str)
                                                          for f in files)):
            return None
        return sorted([os.path.basename(f["path"]), f.get("sha256")] for f in files)

    def _closing_attempts(self, campaign_id: str, sealed_id: str) -> list[dict]:
        """The campaign's closing test of the set (at most one), settled (one left open by a stop settles as not
        passed, MISSING)."""
        mine = [a for a in self._attempts(sealed_id)
                if (a.get("owner") or {}).get("id") == campaign_id and a.get("purpose") == "closing"]
        return [self._settle(a, crashed=True) if a.get("settle") is None else a for a in mine]

    @staticmethod
    def _closing_registration(doc: dict, source: dict, base_sha: str) -> dict:
        """The campaign's registration of its closing test on C: one superiority clause at the confirmed closing
        margin, planned at closing margin + round MDE (the size C was sealed for, design section 5.2 change 5), the
        claim's scorer, the campaign's deployment and generator (from the round registration `source`) and model_0's
        reference `base_sha` as the base."""
        claim = doc["claim"]
        spec = scorers.resolve(claim["scorer"])
        evaluator = scorers.evaluator_entry(spec, claim["scorer_params"])
        dep = _deployment(source)
        seeds = list(dep["eval_seeds"] or [])
        margin = claim["closing_margin"]
        clause = {"type": "superiority", "metric": spec.name, "direction": claim["direction"], "margin": margin,
                  "alpha": PLANNING_ALPHA, "power": sealed_eval.DEFAULT_POWER,
                  "planning_effect": margin + doc["round_mde"], "sigma_plan": "fixed", "unit": "item",
                  "samples_per_item": dep["samples_per_item"] if dep["samples_per_item"] is not None else len(seeds),
                  "eval_seeds": seeds, "interval": "cluster_bootstrap", "blocking": True}
        v = {"scorer": spec.name, "direction": claim["direction"], "margin": margin, "alpha": PLANNING_ALPHA}
        return _registration(v, doc["closing_sealed_id"], {"sampler": dep["sampler"], "eval_seeds": seeds}, base_sha,
                             registered_generator(source), evaluator, KEEPER_SIGNED_BY, clause=clause)

    def campaign_close(self, campaign_id: str, final: dict | None = None, baseline: dict | None = None, *,
                       abandon_pending: bool = False, skip_closing_test: bool = False,
                       peer_uid: int | None = None) -> dict:
        """Close the campaign and sign its report (`campaign_report`); free at any time (no cap, approval or
        admission applies; only the closing tests spend, on their own sets). A closed campaign returns its stored
        report, whatever is sent.

        Before anything else: an open round attempt on S settles (as on any op on the set: gated when its records
        were stored, else not passed); a round whose round test passed and whose regression check has not run
        refuses the close (AN-37: run `campaign_check_regression` first, its R alpha was reserved at round open),
        unless the person (owner uid only, AN-18, as `campaign_confirm`) sends `abandon_pending` true: then each such
        round is final as not accepted (reason class `regression_not_checked`, a signed `round_result` with
        `accepted` false, the chain head unchanged), so a check that can never complete (its candidate's files gone,
        its generator removed) never makes the close impossible.
        With no accepted round the headline is `no_gain_found` and nothing is tested. Otherwise the closing tests run
        on the records the keeper kept at `evaluate` (`_model_0` and `_final_model`: model_0 and the last accepted
        round's candidate); `final` and `baseline`, when sent, must list the chain head's and the start files (AN-8)
        and are used only for a campaign whose records were not kept. Before the campaign turns `closing` every
        check a closing test makes before its grant runs: each closing registration, the generator and evaluator
        (`_test_plan`), and both models copied into the keeper and checked by the copies' hashes (`_copy_arms`); a
        refusal there leaves the campaign `open`. Then the campaign turns `closing` (no round opens, no set is tested
        by a round from here), planned rounds are abandoned, C is tested once (final vs model_0, superiority at the
        closing margin, C's own ledger) and each regression set once (non-inferiority vs model_0 at its margin; not
        tested when its ledger cannot bid), all on those copies.

        When the closing test can never run (the chain head's files deleted, the pack removed), the person (owner
        uid only, AN-18) sends `skip_closing_test` true: nothing more is tested, the headline is
        `closing_test_not_run` (never PASS) and the report's `closing_test` states the reason class
        (`CLOSING_SKIP_REASONS`, found without copying the models). Tests a stopped close already made stay in the
        exported ledgers.

        The report is signed, every set closed, the report stored (the commit point), the campaign `closed` and the
        report appended to its records. Idempotent: the same request again (a client that gave up waiting) returns
        the stored report. Returns `{report}`."""
        for key, flag in (("abandon_pending", abandon_pending), ("skip_closing_test", skip_closing_test)):
            if not isinstance(flag, bool):
                raise _problem(CAMPAIGN_RULE, key, f"{key} is not true or false", "send true or false, or leave it out")
            if flag and peer_uid != self.owner_uid:
                raise _problem("AN-18", "peer", f"only the person (the owner uid) can close with {key}",
                               f"ask the person to close the campaign with {key}")
        with self._mutex:
            doc = self.campaigns.get(campaign_id)
            stored = self._stored_campaign_report(campaign_id)
            if stored is not None:
                self._finish_close(campaign_id, stored["envelope"])
                return {"report": stored["envelope"]}
            if final is not None:
                self._arm_args("final", final)
            if baseline is not None:
                self._arm_args("baseline", baseline)
            self._check_set(doc["target_sealed_id"])
            self._settle_open(doc["target_sealed_id"])          # an open round attempt settles
            doc = self._sync_rounds(campaign_id)
            for r in self.campaigns.rounds(campaign_id):        # a stop before a final round result was signed
                if isinstance(r.get("regression"), dict) and isinstance(r["regression"].get("held"), bool) and \
                        r["regression"].get("round_result_sha256") is None:
                    self._finish_regression(campaign_id, r)
            doc = self.campaigns.get(campaign_id)
            rounds = self.campaigns.rounds(campaign_id)
            pending = [r["n"] for r in rounds if r["state"] == "passed" and r.get("accepted") is None]
            if pending and not abandon_pending:
                raise _problem(CAMPAIGN_RULE, "round", f"round {pending[0]} passed its round test and waits for its "
                               "regression check", "run the round's regression check (`campaign_check_regression`), "
                               "then close the campaign; if it can never complete, the person may close with "
                               "abandon_pending")
            head = [r for r in rounds if r.get("accepted") is True]
            head = head[-1] if head else None
            regs = doc["regression"] if isinstance(doc["regression"], list) else []
            plan: dict = {}
            skipped = None
            arms = None
            copies = None
            try:
                if head is not None and skip_closing_test:
                    skipped = self._skip_reason(campaign_id, doc, head, final, baseline, regs)
                elif head is not None:
                    plan = self._closing_plan(campaign_id, doc, head, final, baseline, regs)
                    if plan["to_test"]:                      # copied and hashed before the campaign turns closing
                        copies = self.dir / MODELS_DIR / secrets.token_hex(16)
                        runs, files = self._copy_arms(doc, plan["baseline"]["record"], plan["final"]["record"],
                                                      doc["chain_head"], copies)
                        self._seal_copies(copies)
                        arms = (runs, files, copies)
                # the close's own mode for the report and its closing claims; AN-28 only when it will spend
                self._campaign_ready(doc, peer_uid, enforce=bool(plan.get("to_test")))
                for r in rounds:                                 # the person's abandon_pending: final, not accepted
                    if r["n"] in pending:
                        r = {**r, "accepted": False, "regression": {"held": False, "attempts": [None] * len(regs),
                                                                    "not_checked": True}}
                        self.campaigns.put_round(campaign_id, r["n"], r)          # the commit point of the round
                        self._finish_regression(campaign_id, r)                   # its round result, accepted false
                doc = self.campaigns.get(campaign_id)
                rounds = self.campaigns.rounds(campaign_id)
                if doc["status"] == "open":                      # the commit point: no round opens from here
                    doc = {**doc, "status": "closing"}
                    self.campaigns.update(campaign_id, doc)
                for r in rounds:
                    if r["state"] == "planned":                  # nothing was granted: abandoned, free
                        self.campaigns.put_round(campaign_id, r["n"], {**r, "state": "abandoned", "accepted": False,
                                                                       "abandoned_at_close": True})
                c_att, r_atts = None, []
                if head is not None and skipped is None:
                    c_att, r_atts = self._closing_tests(campaign_id, doc, plan, regs, arms)
                elif skipped is not None:                        # a stopped close's C test stays visible
                    c_att = next(iter(self._closing_attempts(campaign_id, doc["closing_sealed_id"])), None)
                report = self._build_campaign_report(campaign_id, self.campaigns.get(campaign_id), head, plan, c_att,
                                                     r_atts, skipped=skipped)
            finally:
                if copies is not None:
                    self._discard_copies(copies)
            env = signing.sign(self.key, "campaign_report", report)
            for sealed_id in self._campaign_sets(doc):           # never a stored report on an open set
                self._close_set(sealed_id)
            self._write_json(self._campaign_report_rel(campaign_id), {
                "schema": SCHEMA_STORED_CAMPAIGN_REPORT, "schema_version": STATE_SCHEMA_VERSION,
                "campaign_id": campaign_id, "envelope": env})          # the commit point of the close
            self._finish_close(campaign_id, env)
            return {"report": env}

    def _final_model(self, campaign_id: str, doc: dict, head: dict, final: Any) -> dict:
        """The final model's `{record, sha256}` for the closing tests: the candidate record the keeper kept at the
        last accepted round's `evaluate` (`round-<n>`). A sent `final` must list the chain head's files (AN-8); it is
        used only when no record is kept, and only when it is the very record that round's sealed attempt tested."""
        sent = None
        if final is not None:
            sent = self._arm_args("final", final)
            if self._declared_files(sent[0]) != doc["chain_head"]:
                raise _problem("AN-8", "final.record.files", "the final model's files are not the campaign's chain "
                               f"head (the candidate of round {head['n']}, the last accepted round)",
                               "send the chain head's record (`campaign_status` names its files), or leave it out")
        kept = self._campaign_model(campaign_id, f"round-{head['n']}")
        if kept is not None:
            return kept
        tested = [a.get("candidate_model_sha256") for a in self._attempts(doc["target_sealed_id"])
                  if a["attempt_id"] == head.get("attempt_id")]
        if sent is not None and tested == [sent[1]]:
            return {"record": sent[0], "sha256": sent[1]}
        raise _problem("AN-8", "final", "a round was accepted, and the keeper holds no record of its candidate, so "
                       "the closing test needs the final model", "send final: the record of the last accepted "
                       "round's candidate, unchanged (its sealed attempt tested it)")

    def _closing_plan(self, campaign_id: str, doc: dict, head: dict, final: Any, baseline: Any,
                      regs: list[dict]) -> dict:
        """Before anything is spent or the campaign turns `closing`: the final model and model_0 (`_final_model`,
        `_model_0`), the head round's registration (the deployment and generator every closing test uses), and for
        every closing test still to run its registration checked and its generator and evaluator served
        (`_test_plan`). Returns `{final, baseline, final_sha, base_sha, source, to_test}` (`to_test`: "c" and the
        regression set names still to test)."""
        final_arm = self._final_model(campaign_id, doc, head, final)
        model_0 = self._model_0(campaign_id, doc, baseline)
        if final_arm["sha256"] == model_0["sha256"]:
            raise _problem("AN-8", "final", "the final model and model_0 are the same model",
                           "close without a closing test needs no final model; check the campaign's records")
        s_att = [a for a in self._attempts(doc["target_sealed_id"]) if a["attempt_id"] == head["attempt_id"]]
        source = self._stored_registration(head["project_id"], s_att[0]["registration_hash"]) if s_att else None
        if source is None:
            raise _damaged(self.campaigns._round_rel(campaign_id, head["n"]))
        source = source["registration"]
        base_sha = model_0["sha256"]
        to_test = []
        if not self._closing_attempts(campaign_id, doc["closing_sealed_id"]):
            reg = self._closing_registration(doc, source, base_sha)
            rec = self._intake_record(doc["data_sha256"])
            self._check_registration({"project_id": None, "sealed_id": doc["closing_sealed_id"], "attempts": [],
                                      "latest_registration": None}, rec, reg, closing=doc)
            self._test_plan(reg, model_0["record"], final_arm["record"])
            to_test.append("c")
        for reg_set in regs:
            if not self._closing_attempts(campaign_id, reg_set["sealed_id"]) and \
                    ai.can_bid(self._wealth(self._attempts(reg_set["sealed_id"]))):
                reg = self._regression_registration(doc, reg_set, source, base_sha)
                self._check_registration(*self._regression_check_args(doc, reg_set), reg, regression=(doc, reg_set))
                self._test_plan(reg, model_0["record"], final_arm["record"])
                to_test.append(reg_set["name"])
        return {"final": final_arm, "baseline": model_0, "final_sha": final_arm["sha256"], "base_sha": base_sha,
                "source": source, "to_test": to_test}

    def _skip_reason(self, campaign_id: str, doc: dict, head: dict, final: Any, baseline: Any,
                     regs: list[dict]) -> str:
        """The reason class of a close without its closing test (`CLOSING_SKIP_REASONS`): the first check of
        `_closing_plan` that refuses, or a model file the keeper cannot see (`os.stat` only: nothing is copied or
        hashed), else `person_choice`. Never a path, a message or a sealed value."""
        try:
            plan = self._closing_plan(campaign_id, doc, head, final, baseline, regs)
        except Refused as exc:
            first = exc.problems[0] if exc.problems else Problem("", "", "", "")
            if first.rule == "AN-12":
                return "keeper_state_damaged"
            if first.field.endswith("generator"):
                return "generator_not_served"
            if first.field.startswith("registration."):
                return "registration_refused"
            if first.field.endswith("record.files"):
                return "model_files_mismatch"
            return "model_records_not_available"
        for arm_ in (plan["final"], plan["baseline"]):
            for entry in arm_["record"].get("files") or []:
                path = entry.get("path") if isinstance(entry, dict) else None
                try:
                    if not (isinstance(path, str) and os.path.isfile(path)):
                        return "model_files_unavailable"
                    os.stat(path)
                except OSError:
                    return "model_files_unavailable"
        return "person_choice"

    def _closing_tests(self, campaign_id: str, doc: dict, plan: dict, regs: list[dict],
                       arms: tuple[dict, dict, Path] | None) -> tuple[dict, list[dict | None]]:
        """The closing test on C and on each regression set, on the copies `campaign_close` checked (`arms`); one
        already made (a close that stopped) is reused, a regression set whose ledger cannot bid is not tested
        (None)."""
        c_att = self._closing_attempts(campaign_id, doc["closing_sealed_id"])
        if c_att:
            c_att = c_att[0]
        else:
            reg = self._closing_registration(doc, plan["source"], plan["base_sha"])
            c_att = self._campaign_test(campaign_id, doc["closing_sealed_id"], reg, purpose="closing", n=None,
                                        baseline=plan["baseline"], candidate=plan["final"],
                                        candidate_files=doc["chain_head"], what="the closing set", arms=arms)
        r_atts: list[dict | None] = []
        for reg_set in regs:
            mine = self._closing_attempts(campaign_id, reg_set["sealed_id"])
            if mine:
                r_atts.append(mine[0])
            elif not ai.can_bid(self._wealth(self._attempts(reg_set["sealed_id"]))):
                r_atts.append(None)                       # the guard cannot be completed: never PASS
            else:
                r_atts.append(self._regression_test(campaign_id, reg_set, purpose="closing", n=None,
                                                    baseline=plan["baseline"], candidate=plan["final"],
                                                    candidate_files=doc["chain_head"], source=plan["source"],
                                                    arms=arms))
        return c_att, r_atts

    def _export_ledger(self, sealed_id: str) -> list[dict]:
        """A set's attempts in ledger order for the report (`campaign verify` replays them): the signed claim, grant,
        gate summary and settle, and the file-hash sets the keeper recorded. Never a gate record (it stays in the
        keeper, like the per-item records)."""
        out = []
        for a in self._attempts(sealed_id):
            if a.get("settle") is None:                  # every attempt settled before the report is built
                raise _damaged(self._attempt_rel(sealed_id, a["j"]))
            out.append({"attempt_id": a["attempt_id"], "j": a["j"], "baseline_files": a.get("baseline_files"),
                        "candidate_files": a.get("candidate_files"),
                        "envelopes": {k: a[k] for k in ("claim", "grant", "summary", "settle")}})
        return out

    @staticmethod
    def _test_row(att: dict) -> dict:
        settle = att["settle"]["record"]
        return {"attempt_id": att["attempt_id"], "status": att["summary"]["record"]["status"],
                "passed": settle["passed"], "alpha": settle["alpha"], "alpha_spent": settle["cost"],
                "alpha_earned": settle["earned"], "wealth_after": settle["wealth_after"]}

    def _build_campaign_report(self, campaign_id: str, doc: dict, head: dict | None, plan: dict,
                               c_att: dict | None, r_atts: list[dict | None], *, skipped: str | None = None) -> dict:
        """The campaign report (design section 5.2, 5.4, 5.5, 5.6): the headline (PASS only when the
        closing test on C and every regression set's closing test passed; `closing_test_not_run` when the person
        closed without it, `skipped` its reason class, stated in `closing_test`), every round with its state and reason
        class and its alpha, the closing tests (effect, interval and power of C's: the report is the only place
        they appear), every set's ledger exported, GPU time from the keeper's signed records, the decoding (the
        pinned deployment, whether the confirmation or the first round pinned it, and its estimand line) and the known
        limits. Never a sealed item's text. The keeper mode (AN-27): `keeper_mode` is the campaign's mode for the
        close's peer (`_campaign_mode`: the weakest of its own record, its sets' records and their signed claims),
        `modes_seen` every mode recorded for the campaign and its sets with the first time it was seen, and the
        guarantee text and the headline's qualifier (`HEADLINE_SUFFIX_SAME_USER`) follow that mode, as a project
        report's do."""
        regs = doc["regression"] if isinstance(doc["regression"], list) else []
        waived = doc["regression"] == "waived"
        s_atts = {a["attempt_id"]: a for a in self._attempts(doc["target_sealed_id"])}
        r_by_id = {a["attempt_id"]: a for reg_set in regs for a in self._attempts(reg_set["sealed_id"])}
        rounds = []
        for r in self.campaigns.rounds(campaign_id):
            att = s_atts.get(r.get("attempt_id")) if r["state"] != "abandoned" else None
            settle = att["settle"]["record"] if att is not None and att.get("settle") is not None else None
            accepted = r.get("accepted") is True
            if r["state"] == "abandoned":
                reason, by = "abandoned", None
            elif r["state"] == "crashed":
                reason, by = "crashed", "round_test"
            elif accepted:
                reason, by = "accepted", None
            elif (r.get("regression") or {}).get("not_checked") is True:
                reason, by = "regression_not_checked", "regression"
            else:
                reason, by = "not_accepted", "regression" if r["state"] == "passed" else "round_test"
            checked = r.get("regression") if isinstance(r.get("regression"), dict) else None
            rounds.append({
                "round": r["n"], "project_id": r["project_id"], "state": r["state"], "accepted": accepted,
                "reason": reason, "not_accepted_by": by, "abandoned_at_close": bool(r.get("abandoned_at_close")),
                "attempt_id": att["attempt_id"] if att is not None else None,
                "alpha": settle["alpha"] if settle else 0.0, "alpha_spent": settle["cost"] if settle else 0.0,
                "alpha_earned": settle["earned"] if settle else 0.0,
                "wealth_after": settle["wealth_after"] if settle else None,
                "start_files": r.get("start_files"), "candidate_files": r.get("candidate_files"),
                "regression": None if checked is None else [
                    {"name": reg_set["name"], "tested": aid is not None,
                     **(self._test_row(r_by_id[aid]) if aid is not None else {})}
                    for reg_set, aid in zip(regs, checked.get("attempts") or [None] * len(regs))]})
        intake = self._intake_record(doc["data_sha256"])
        power = intake["power"]
        c_block = None
        if c_att is not None:
            gate = c_att["gate_record"]["record"]["result"]
            c_block = {**self._test_row(c_att), "sealed_id": doc["closing_sealed_id"],
                       "margin": doc["claim"]["closing_margin"],
                       "registration_hash": c_att["registration_hash"], "gate_result": gate,
                       "display": {k: sealed_eval.round_display(gate.get(g)) for k, g in (
                           ("effect", "delta_hat_natural"), ("ci_lower", "ci_lower_natural"),
                           ("ci_upper", "ci_upper_natural"), ("ci_level", "ci_level"),
                           ("baseline_score", "baseline_score"), ("candidate_score", "candidate_score"))},
                       # the target intake's one power plan: S and C were sealed alike (`n_sealed` items each,
                       # C planned at closing margin + round MDE, which keeps n), so it is C's plan too
                       "power": {"sized_for": "S and C alike", "n_sealed": power["n_sealed"],
                                 "mde_planned": power["mde"],
                                 "round_mde": doc["round_mde"], "closing_margin": doc["claim"]["closing_margin"],
                                 "planning_effect": doc["claim"]["closing_margin"] + doc["round_mde"],
                                 "planning_alpha": PLANNING_ALPHA, "alpha": c_att["grant"]["record"]["alpha"],
                                 "power": power["power"], "conclusive_expected": power["conclusive_expected"]}}
        r_block = []
        if head is not None and skipped is None:
            for reg_set, att in zip(regs, r_atts):
                row = {"name": reg_set["name"], "sealed_id": reg_set["sealed_id"], "margin": reg_set["margin"],
                       "tested": att is not None, "held": None if att is None else att["settle"]["record"]["passed"],
                       "not_tested": "alpha_spent" if att is None else None}
                if att is not None:
                    gate = att["gate_record"]["record"]["result"]
                    row.update(self._test_row(att), display={
                        "effect": sealed_eval.round_display(gate.get("delta_hat_natural")),
                        "ci_lower": sealed_eval.round_display(gate.get("ci_lower_natural")),
                        "ci_upper": sealed_eval.round_display(gate.get("ci_upper_natural"))})
                r_block.append(row)
        if head is None:
            headline = "no_gain_found"
        elif skipped is not None:
            headline = "closing_test_not_run"
        elif not c_att["settle"]["record"]["passed"]:
            headline = "closing_test_not_passed"
        elif any(row["held"] is None for row in r_block):
            headline = "regression_guard_not_completed"
        elif not all(row["held"] for row in r_block):
            headline = "regression_not_held"
        else:
            headline = "PASS"
        sets = self._campaign_sets(doc)
        keeper_mode = self._campaign_mode(campaign_id, sets, self._peer_uid)
        guarantee = texts.sealed_guarantee(self.keeper_uid, self.owner_uid,
                                           root_docker=any(self.root_docker_seen(x) is not None for x in sets),
                                           mode=keeper_mode)
        first: dict[str, str] = {}                  # each mode once, with the first time any record saw it
        for m in [*self.campaign_modes_seen(campaign_id), *(m for x in sets for m in self.modes_seen(x))]:
            if m["mode"] not in first or m["first_utc"] < first[m["mode"]]:
                first[m["mode"]] = m["first_utc"]
        mode_rows = [{"mode": m, "first_utc": t} for m, t in sorted(first.items(), key=lambda kv: kv[1])]
        ledgers = {"s": {"sealed_id": doc["target_sealed_id"],
                         "attempts": self._export_ledger(doc["target_sealed_id"])},
                   "c": {"sealed_id": doc["closing_sealed_id"],
                         "attempts": self._export_ledger(doc["closing_sealed_id"])},
                   "regression": [{"name": x["name"], "sealed_id": x["sealed_id"], "margin": x["margin"],
                                   "attempts": self._export_ledger(x["sealed_id"])} for x in regs]}
        registrations, seen = [], set()
        for lg in [ledgers["c"], *ledgers["regression"]]:
            for a in lg["attempts"]:
                digest = a["envelopes"]["claim"]["record"]["registration_hash"]
                if digest not in seen:
                    seen.add(digest)
                    stored = self._campaign_registration(campaign_id, digest)
                    if stored is None:
                        raise _damaged(self._campaign_registration_rel(campaign_id, digest))
                    registrations.append(stored["envelope"])
        settled = [a for x in sets for a in self._attempts(x) if a.get("gate_record") is not None]
        keeper = _keeper_compute(settled)
        s_count = len(ledgers["s"]["attempts"])
        limits_r = None if waived else [
            {"name": lg["name"], "tests": len(lg["attempts"]),
             "alphas": [a["envelopes"]["grant"]["record"]["alpha"] for a in lg["attempts"]]}
            for lg in ledgers["regression"]]
        summary = ([texts.REGRESSION_WAIVED] if waived else []) + [
            texts.HEADLINE_TEXTS[headline] + (texts.HEADLINE_SUFFIX_SAME_USER if keeper_mode == modes.SAME_USER
                                              else "")]
        closing_test = None if skipped is None else {"run": False, "skipped_by": "person", "reason": skipped}
        dep = doc.get("deployment")
        decoding = {"deployment": dep, "text": texts.decoding_report_line(dep),
                    "pinned_by": "confirmation" if self._created_deployment(doc) is not None else
                    "first_round" if dep is not None else None}
        return {"schema": SCHEMA_CAMPAIGN_REPORT, "schema_version": CAMPAIGN_REPORT_SCHEMA_VERSION,
                "campaign_id": campaign_id, "headline": headline, "summary": summary,
                "regression_guard": "waived" if waived else "checked",
                "claim": doc["claim"], "caps": doc["caps"], "round_mde": doc["round_mde"],
                "accept_inconclusive": doc["accept_inconclusive"], "decoding": decoding,
                "model_0": {"files": doc["start_files"], "model_ref_sha256": plan.get("base_sha")},
                "final": None if head is None else {"files": doc["chain_head"],
                                                    "model_ref_sha256": plan.get("final_sha")},
                "rounds": rounds,
                "closing": {"c": c_block, "regression": r_block}, "closing_test": closing_test,
                "ledgers": ledgers, "registrations": registrations,
                "gpu": {"keeper": keeper, "keeper_gpu_hours": keeper["gpu_seconds"] / 3600.0,
                        "driver_reported": self._driver_reported(campaign_id), "budget_gpu_hours": doc["gpu_hours"]},
                "sealed_guarantee": guarantee,
                "keeper_mode": keeper_mode, "modes_seen": mode_rows, "require_keeper_mode": self._campaign_require(doc),
                "known_limits": texts.campaign_known_limits(guarantee, s_attempts=s_count, regression=limits_r,
                                                            deployment=dep, closing_skipped=skipped,
                                                            closing_c_tested=c_att is not None),
                "alpha_rule": {"rule": ai.RULE, "initial_wealth": ai.INITIAL_WEALTH, "payout": ai.PAYOUT,
                               "min_bid": ai.MIN_BID, "planning_alpha": PLANNING_ALPHA, "guarantee": ai.GUARANTEE},
                "keeper": {"fingerprint": signing.fingerprint(self.key),
                           "environment_sha256": self.environment_sha256},
                "utc": _utc_now()}

    def _driver_reported(self, campaign_id: str) -> dict | None:
        """The driver's GPU seconds per round (`campaign_account_gpu`) as the campaign report lists them, under the
        label `driver-reported` (AN-10: cooperative, not checked by the keeper); None when no round reported any."""
        rows = [{"round": r["n"], "gpu_seconds": int(r["driver_gpu_seconds"])}
                for r in self.campaigns.rounds(campaign_id) if r.get("driver_gpu_seconds") is not None]
        if not rows:
            return None
        total = sum(r["gpu_seconds"] for r in rows)
        return {"label": DRIVER_REPORTED, "source": texts.COMPUTE_BACKEND_SOURCE, "rounds": rows,
                "gpu_seconds": total, "gpu_hours": total / 3600.0}

    @staticmethod
    def _report_status(status: str, post_hoc: bool, full: dict, told: str | None = None) -> str:
        """The report's status: the effective status, and for a registration with guards the one of PASS, NOT_PASSED
        and CRASHED the driver was told (`told`: the head attempt's signed summary status; the clause lines carry the
        detail). A post hoc PASS is not a pass."""
        shown = sealed_eval.effective_status(status, post_hoc)
        if not is_multi(full):
            return shown
        return told if told == guards.CRASHED else guards.driver_status(shown)

    def _build_report(self, project_id: str, rec: dict, atts: list[dict], mine: list[dict],
                      backend: dict | None = None) -> dict:
        passed = [a for a in mine if a["summary"]["record"]["status"] == gates.PASS]
        head = passed[0] if passed else mine[-1]
        stored = self._stored_registration(project_id, head["registration_hash"])
        reg_record = signing.verify(stored["envelope"], self.key.public_key(), kind="registration")
        if reg_record.get("registration") != stored["registration"]:
            raise _damaged(self._registration_rel(project_id, head["registration_hash"]))
        full = stored["registration"]
        clause = guards.first_clause(full)
        evs = full.get("evaluators")
        found = scorers.spec_for_evaluator(evs[0] if isinstance(evs, list) and evs and isinstance(evs[0], dict)
                                           else {})
        if found is None:
            raise _problem("AN-10", "registration.evaluators[0]", "the registered evaluator is not a scorer the "
                           "keeper runs, so the metric's unit is unknown", "register again with a scorer it serves")
        gate = head["gate_record"]["record"]["result"]
        power = dict(rec["power"])
        guarantee = self._guarantee(rec["sealed_id"])
        keeper_mode = self.set_mode(rec["sealed_id"], self._peer_uid)
        seen = [{"mode": m["mode"], "first_utc": m["first_utc"]} for m in self.modes_seen(rec["sealed_id"])]
        registration = {"hash": head["registration_hash"], "scorer": clause.get("metric"),
                        "direction": clause.get("direction"), "margin": clause.get("margin"),
                        "alpha": clause.get("alpha"),
                        "item_set_hash": (full.get("eval_distribution") or {}).get("item_set_hash"),
                        "post_hoc": bool(full.get("post_hoc", False)), "amends": full.get("amends")}
        ledger = [{k: a["settle"]["record"][k] for k in ("attempt_id", "j", "project_id", "alpha", "passed", "cost",
                                                         "earned", "wealth_after")} for a in atts]
        attempts = [{"attempt_id": a["attempt_id"], "j": a["j"], "candidate_model_sha256": a["candidate_model_sha256"],
                     "alpha": a["grant"]["record"]["alpha"], "status": a["summary"]["record"]["status"],
                     "utc": a["claim"]["record"]["utc"],
                     "keeper_mode": a["claim"]["record"].get("keeper_mode", keeper_mode)} for a in mine]
        extra = self._report_features(rec, full, reg_record, gate, keeper_mode)
        report = {"schema": SCHEMA_REPORT, "schema_version": REPORT_SCHEMA_VERSION,
                "status": self._report_status(gate["status"], registration["post_hoc"], full,
                                              head["summary"]["record"]["status"]),
                "metric": {"scorer": clause.get("metric"), "unit": found[0].unit},
                "n_sealed": power["n_sealed"],
                "registration": registration,
                "power": power,
                "gate_result": gate,
                "display": sealed_eval.display_block(gate, power),
                "ledger": ledger, "attempts": attempts,
                "sealed_guarantee": guarantee,
                "keeper_mode": keeper_mode, "modes_seen": seen,
                "require_keeper_mode": self._require(project_id),
                "known_limits": texts.known_limits(guarantee, len(atts)),
                "alpha_rule": {"rule": ai.RULE, "initial_wealth": ai.INITIAL_WEALTH, "payout": ai.PAYOUT,
                               "min_bid": ai.MIN_BID, "planning_alpha": PLANNING_ALPHA, "guarantee": ai.GUARANTEE},
                "keeper": {"fingerprint": signing.fingerprint(self.key),
                           "environment_sha256": self.environment_sha256},
                "compute": {"keeper": _keeper_compute(mine), "backend": backend}}
        if extra:                       # design 05 §18.13.6: a project that used a revision-31 capability is version 4
            report = {**report, "schema_version": sealed_eval.FEATURE_REPORT_SCHEMA_VERSION, **extra}
            report["known_limits"] = [*report["known_limits"], *report4.limits(report)]
        return report

    def _report_features(self, rec: dict, full: dict, reg_record: dict, gate: dict, keeper_mode: str) -> dict:
        """The fields report schema 4 adds for the capabilities this registration uses (`report4`), or {} for a
        project that uses none (its report stays version 3, byte for byte). Read from the signed records only."""
        feats = report4.features(full)
        if not feats:
            return {}
        served = registered_generator(full)
        assets = kind = label_free = guard_clauses = training = None
        if report4.ASSETS in feats:
            names = tuple(full["generator_assets"])
            held = self.inference.asset_records(list(names)) if self.inference is not None and \
                hasattr(self.inference, "asset_records") else [{"name": n, "manifest_sha256": h}
                                                               for n, h in full["generator_assets"].items()]
            assets = {"assets": held, "environment_sha256": full.get("environment_sha256"),
                      "text": texts.ASSETS_HASHED}
        if report4.KIND in feats:
            found = scenario_sampler_schemas().get(full["sampler"]["kind"])
            kind = {"kind": full["sampler"]["kind"], "sampler_schema_sha256": full.get("sampler_schema_sha256"),
                    "determinism": found[1]["determinism"] if found else None,
                    "samples_per_item": len(guards.first_clause(full).get("eval_seeds") or [])}
        if report4.LABEL_FREE in feats:
            spec = scorers.spec_for_evaluator((full.get("evaluators") or [{}])[0])[0]
            label_free = {"statement": spec.label_free_statement, "pack": served[0] if served else None,
                          "allowed_by": texts.LABEL_FREE_ALLOWED_SAME_USER if keeper_mode == modes.SAME_USER
                          else texts.LABEL_FREE_ALLOWED_SEPARATE}
        if report4.GUARDS in feats:
            plan = self._guard_plan({"sealed_id": rec["sealed_id"]}, full)
            rows = []
            for i, (c, ev, res) in enumerate(zip(full["clauses"], full["evaluators"], gate["clauses"])):
                spec = scorers.spec_for_evaluator(ev)[0]
                rows.append(report4.clause_record(c["name"], "superiority" if i == 0 else "guard", spec.name, spec.unit,
                                                  c["margin"], res, plan["clauses"][i], spec.resolution,
                                                  spec.continuous or spec.source == "library", spec.planning_sd_provenance))
            guard_clauses = {"clauses": rows, "planning": plan, "cluster_key": guards.first_clause(full).get("cluster_key"),
                             "min_clusters": guards.MIN_CLUSTERS,
                             "accepted_inconclusive": reg_record.get("accept_inconclusive") is True}
        if report4.TRAINING in feats:
            training = {**{k: full["training_data"][k] for k in ("manifest_sha256", "size", "n_files")},
                        "overlap": dict(rec["overlap"]), "items_public": rec["items_public"] is True,
                        "released_input_hashes": list(rec.get("released_input_hashes") or [])}
        return report4.build(features_=feats, assets=assets, kind=kind, label_free=label_free,
                             guard_clauses=guard_clauses, training=training)


MAX_COMPUTE = 2 ** 53 - 1
COMPUTE_KEYS = frozenset({"jobs", "seconds", "gpu_seconds"})


def _backend_compute(compute: Any) -> dict | None:
    """AN-10: the driver's backend totals as the report states them (marked as the driver's), None when not sent. The
    optional `images` (IMG-8) are the driver's declaration of the trainer images, checked against the keeper's own lock."""
    if compute is None:
        return None
    images = compute.get("images") if isinstance(compute, dict) else None
    totals = {k: v for k, v in compute.items() if k != "images"} if isinstance(compute, dict) else compute
    if not (isinstance(totals, dict) and set(totals) == COMPUTE_KEYS and all(
            isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= MAX_COMPUTE for v in totals.values())):
        raise _problem("AN-10", "compute", "compute is not {jobs, seconds, gpu_seconds}, each a whole number >= 0",
                       "send the backend's job totals, or leave compute out")
    out = {"jobs": totals["jobs"], "seconds": totals["seconds"], "gpu_seconds": totals["gpu_seconds"],
           "source": texts.COMPUTE_BACKEND_SOURCE}
    if isinstance(compute, dict) and "images" in compute:
        # IMG-8: the keeper's own shipped lock; the hash is of the same bytes the entries were checked against
        out["images"], out[image_provenance.LOCK_SHA_KEY] = image_provenance.checked_images(images)
    return out


def _keeper_compute(mine: list[dict]) -> dict:
    """AN-10: the containers, seconds and GPU seconds of the project's sealed evaluations, from the signed gate
    records (settled attempts only, which `report` ensures)."""
    rows = [r for a in mine for r in (a["gate_record"]["record"].get("inference") or [])]
    return {"containers": len(rows), "seconds": sum(int(r.get("seconds") or 0) for r in rows),
            "gpu_seconds": sum(int(r.get("gpu_seconds") or 0) for r in rows)}


_MISSING = object()
# the identity every envelope of an attempt repeats: a project's attempt names its project, a campaign's its owner,
# purpose and round (absent keys are None, so a project's attempt is checked exactly as before)
_IDENT_KEYS = ("attempt_id", "j", "project_id", "owner", "purpose", "round")


def _deployment(reg: dict) -> dict:
    """A registration's deployment settings that a campaign pins across its rounds (spec section 5.3)."""
    clause = reg.get("clause") or {}
    sampler = reg.get("sampler")
    return {"sampler": dict(sampler) if isinstance(sampler, dict) else {}, "eval_seeds": clause.get("eval_seeds"),
            "samples_per_item": clause.get("samples_per_item")}


def _canonical_output(fn: Any) -> Any:
    """The generator with its output checked: a value canonical JSON cannot encode is a crash (ValueError), so the
    attempt settles as not passed."""
    def generate(*args: Any, **kwargs: Any) -> Any:
        out = fn(*args, **kwargs)
        try:
            canonical_json(out)
        except (ValueError, TypeError, RecursionError):
            raise ValueError("the generator returned a value that is not canonical JSON") from None
        return out
    return generate


def _takes(spec: scorers.ScorerSpec, label: Any) -> bool:
    """Whether the scorer takes the label; a `label_ok` that raises counts as not taken (it is never shown)."""
    try:
        return bool(spec.label_ok(label))
    except Exception:
        return False
