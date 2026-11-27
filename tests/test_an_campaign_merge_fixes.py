"""Fixes from the two reviews of the 0.8.0 merge (keeper core).

- A campaign id and a project id share one namespace (the `sha256:` ids of the keeper): a campaign whose id is an
  open project's id is refused at `campaign_open`, and a project whose id is a campaign's at `open_project`, both
  before anything is stored (AN-36).
- One predicate for the file names of a chain head (`campaign_rules.plain_file_name`): the keeper refuses at
  `campaign_open`, before anything is stored, a start file name that the client's `chain_head` would later refuse (a
  tab, a newline, any control character, a path, `.`/`..`, more than 255 characters), and a round candidate whose file
  name it could not hand on as the chain head, before the grant.
- Constants named once: the `sha256:` id pattern (`protocol.SHA256_ID`), `ROUND_RESULT_KEYS` (`trust_stages`), the
  file-name rule and the AN-28 refusal of a requirement that is not one of `modes.REQUIREMENTS`.
- `campaign_open` bounds `gpu_hours`, `round_gpu_hours` and `closing_gpu_hours` from above by the GPU-hour ceiling of
  0.7.1's host file (`launch.MAX_GPU_CAP_H`): a larger value is refused before anything is stored.
- `campaign_approve_round` and `campaign_round_open` settle an attempt on S that a crash left open (as `evaluate`,
  `gate` and `report` do), so the crashed round is finished and the next round is approved and opened without the
  crashed project's `report`. Each settles only after the checks that do not need the settled round, so an op refused
  for one of those leaves the attempt open.
- `root_docker_for` of a campaign whose set counts as rootful without a readable record answers rootful with no
  reasons instead of raising `StopIteration` out of `hello`.
- `campaign verify` surfaces each round project's own `verify` warnings (`round_warnings`, one line per round with a
  warning that the campaign's own lines do not already state, no per-set data), and such a round keeps the exit at 1.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_an_campaign_close import Close
from test_an_campaign_regression import HOLD
from test_an_campaign_enrol import approval, approval_sentence
from test_an_campaign_ops import CID, START, TARGET, raw_open
from test_an_keeper_attempts import arm
from test_an_keeper_intake import project_id
from gatedtrain.ainative import campaign_rules, keeper_trust, signing, verify, verify_campaign
from gatedtrain.canonical import sha256_bytes
from gatedtrain.ext import launch
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.errors import Refused

SRC = Path(__file__).resolve().parents[1] / "src" / "gatedtrain"
CAMPAIGN_SOURCES = ("ainative/keeper/state.py", "ainative/keeper/campaigns.py", "ainative/keeper/protocol.py",
                    "ainative/keeper_trust.py", "ainative/campaign_client.py", "ainative/campaign_rules.py",
                    "ainative/verify_campaign.py")


class StateCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "state"
        self.dir.mkdir(mode=0o700)
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def refused(self, fn, *a, **kw):
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        self.assertEqual(len(cm.exception.problems), 1, cm.exception.problems)
        return cm.exception.problems[0]

    def listing(self, name: str) -> list[str]:
        d = self.dir / name
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


class IdNamespaceTest(StateCase):
    def test_a_campaign_id_that_is_a_project_id_is_refused_before_anything_is_stored(self) -> None:
        self.st.open_project(CID)
        p = self.refused(raw_open, self.st, CID, TARGET)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "campaign"))
        self.assertIn("project", p.message)
        self.assertEqual((self.listing("intakes"), self.listing("sets"), self.listing("campaigns")), ([], [], []))

    def test_a_project_id_that_is_a_campaign_id_is_refused(self) -> None:
        raw_open(self.st, CID, TARGET)
        p = self.refused(self.st.open_project, CID)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "project"))
        self.assertIn("campaign", p.message)
        self.assertEqual(self.listing("projects"), [])
        self.assertEqual(raw_open(self.st, CID, TARGET)["campaign_id"], CID)       # the campaign itself still opens


BAD_NAMES = ("conf\tig.json", "conf\nig.json", "conf\x00ig.json", "conf\x1fig.json", "conf\x7fig.json", "a/b.json",
             ".", "..", "", "x" * (campaign_rules.MAX_FILE_NAME_CHARS + 1))


class FileNameTest(StateCase):
    def test_the_keeper_and_the_client_share_one_predicate(self) -> None:
        self.assertIs(keeper_trust.plain_file_name, campaign_rules.plain_file_name)
        for name in BAD_NAMES:
            self.assertFalse(campaign_rules.plain_file_name(name), repr(name))
        for name in ("model.safetensors", "x" * campaign_rules.MAX_FILE_NAME_CHARS, "tokenizer config.json"):
            self.assertTrue(campaign_rules.plain_file_name(name), name)

    def test_a_start_file_the_client_would_refuse_is_refused_at_the_open_before_anything_is_stored(self) -> None:
        for name in BAD_NAMES:
            start = [{**START[0], "name": name}, START[1]]
            p = self.refused(raw_open, self.st, CID, TARGET, start_files=start)
            self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "start_files.name"), repr(name))
            self.assertEqual((self.listing("intakes"), self.listing("sets"), self.listing("campaigns")),
                             ([], [], []), repr(name))


class CandidateFileNameTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def test_a_candidate_whose_file_name_cannot_be_a_chain_head_is_refused_before_the_grant(self) -> None:
        self.campaign(prefixes=("q",))
        pid = self.round(1, self.model0)
        cand = self.candidate()
        d = Path(cand["files"][1]["path"]).parent
        bad = d / "conf\tig.json"
        bad.write_bytes(b"tabbed")
        cand = {**cand, "files": [cand["files"][0], {"path": str(bad), "sha256": sha256_bytes(b"tabbed")}]}
        p = self.refused(self.st.evaluate, pid, self.reg_hash, arm(self.model0), arm(cand))
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "candidate.record.files"))
        self.assertEqual(self.set_attempts(self.s_id), [])                      # nothing granted


class GpuBoundTest(StateCase):
    def test_gpu_hours_above_the_ceiling_are_refused_before_anything_is_stored(self) -> None:
        top = launch.MAX_GPU_CAP_H
        for field, kw in (("gpu_hours", {"gpu_hours": top + 1}),
                          ("gpu_hours", {"gpu_hours": 1e308}),
                          ("round_gpu_hours", {"gpu_hours": top, "round_gpu_hours": top + 1}),
                          ("closing_gpu_hours", {"gpu_hours": top, "closing_gpu_hours": top + 1})):
            p = self.refused(raw_open, self.st, CID, TARGET, **kw)
            self.assertEqual((p.rule, p.field), (campaign_rules.RULE, field), kw)
            self.assertIn(f"{top:,}", p.message)
            self.assertEqual((self.listing("intakes"), self.listing("sets"), self.listing("campaigns")),
                             ([], [], []), kw)

    def test_the_ceiling_itself_is_taken(self) -> None:
        self.assertIs(KeeperState.__init__.__globals__["MAX_GPU_CAP_H"], launch.MAX_GPU_CAP_H)    # one constant
        out = raw_open(self.st, CID, TARGET, gpu_hours=float(launch.MAX_GPU_CAP_H))
        self.assertEqual(self.st.campaigns.get(out["campaign_id"])["gpu_hours"], launch.MAX_GPU_CAP_H)


class CrashedRoundTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def crash_round_1(self) -> str:
        self.campaign(prefixes=("q",))
        pid = self.round(1, self.model0)
        real = KeeperState._score

        def killed(state, att, *a, **kw):
            raise SystemExit("keeper killed while scoring")              # the attempt stays open
        KeeperState._score = killed
        try:
            with self.assertRaises(SystemExit):
                self.st.evaluate(pid, self.reg_hash, arm(self.model0), arm(self.candidate()))
        finally:
            KeeperState._score = real
        self.restart()                                                     # the keeper starts again
        (att,) = self.set_attempts(self.s_id)
        self.assertIsNone(att.get("settle"))
        self.assertEqual(self.st.campaigns.rounds(CID)[0]["state"], "submitted")
        return pid

    def assert_round_1_settled_and_round_2_planned(self, pid: str) -> None:
        (att,) = self.set_attempts(self.s_id)
        self.assertEqual(att["summary"]["record"]["status"], "MISSING")    # settled as not passed
        self.assertEqual([(r["n"], r["state"]) for r in self.st.campaigns.rounds(CID)],
                         [(1, "crashed"), (2, "planned")])
        self.assertIn(signing.envelope_sha256(att["settle"]),
                      {signing.envelope_sha256(e) for e in self.st.records(pid)})    # the crashed project holds it

    def assert_round_1_still_open(self) -> None:
        (att,) = self.set_attempts(self.s_id)
        self.assertIsNone(att.get("settle"))
        self.assertEqual([(r["n"], r["state"]) for r in self.st.campaigns.rounds(CID)], [(1, "submitted")])

    def test_approve_settles_an_attempt_left_open_by_a_crash(self) -> None:
        pid = self.crash_round_1()
        self.round(2, self.model0)              # the approval of round 2 settles round 1 first, then round 2 opens
        self.assert_round_1_settled_and_round_2_planned(pid)

    def test_round_open_itself_settles_an_attempt_left_open_by_a_crash(self) -> None:
        """Round 2's approval is put on record without `campaign_approve_round` (whose settle would run first), so
        the settle that finishes round 1 here is `campaign_round_open`'s own."""
        pid = self.crash_round_1()
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))
        self.assert_round_1_still_open()
        pid2 = project_id("round-2")
        self.st.open_project(pid2)
        self.assertEqual(self.st.campaign_round_open(CID, pid2)["round"], 2)
        self.assert_round_1_settled_and_round_2_planned(pid)

    def test_an_approve_refused_for_a_reason_independent_of_attempts_leaves_the_crashed_attempt_open(self) -> None:
        """The owner uid, the arguments, the sentence's campaign and round, the round on record, the campaign's state
        and its mode policy are checked before the settle; a refusal for any of them commits nothing."""
        self.crash_round_1()
        good = approval_sentence(self.st.campaign_round_plan(CID))
        for args, field in (((2, good, os.getuid() + 1), "peer"),            # not the owner uid
                            ((0, good, os.getuid()), "round"),               # not a round number
                            ((2, "", os.getuid()), "sentence"),              # no sentence
                            ((2, good.replace(CID, "x"), os.getuid()), "sentence"),   # names another campaign
                            ((2, good.replace("round 2", "round x"), os.getuid()), "sentence"),
                            ((1, good, os.getuid()), "round"),               # round 1 was opened already
                            ((3, good, os.getuid()), "round")):              # not the next round
            with self.subTest(args=args[:2]):
                self.assertEqual(self.refused(self.st.campaign_approve_round, CID, *args).field, field)
                self.assert_round_1_still_open()

    def test_a_round_open_refused_for_a_reason_independent_of_attempts_leaves_the_crashed_attempt_open(self) -> None:
        pid = self.crash_round_1()
        pid2 = project_id("round-2")
        self.st.open_project(pid2)
        p = self.refused(self.st.campaign_round_open, CID, pid2)          # round 2 is not approved
        self.assertEqual(p.field, "approval")
        self.assert_round_1_still_open()
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))
        p = self.refused(self.st.campaign_round_open, CID, pid)           # the crashed round's own project
        self.assertEqual(p.field, "project")
        self.assert_round_1_still_open()

    def test_a_refused_campaign_policy_leaves_the_crashed_attempt_open(self) -> None:
        self.crash_round_1()
        good = approval_sentence(self.st.campaign_round_plan(CID))
        with mock.patch.object(KeeperState, "_campaign_mode", return_value="same_user"), \
                mock.patch.object(KeeperState, "_campaign_require", return_value="separate_user"):
            p = self.refused(self.st.campaign_approve_round, CID, 2, good, os.getuid())
        self.assertEqual(p.field, "keeper_mode")
        self.assert_round_1_still_open()

    def test_a_round_open_refused_for_the_campaign_policy_leaves_the_crashed_attempt_open(self) -> None:
        """Round-open checks the mode policy before it settles (a check moved after the settle fails this test)."""
        self.crash_round_1()
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))
        pid2 = project_id("round-2")
        self.st.open_project(pid2)
        with mock.patch.object(KeeperState, "_campaign_mode", return_value="same_user"), \
                mock.patch.object(KeeperState, "_campaign_require", return_value="separate_user"):
            p = self.refused(self.st.campaign_round_open, CID, pid2)
        self.assertEqual(p.field, "keeper_mode")
        self.assert_round_1_still_open()

    def test_an_op_refused_because_the_campaign_is_not_open_leaves_the_crashed_attempt_open(self) -> None:
        """Approve and round-open check that the campaign is confirmed and open before they settle."""
        self.crash_round_1()
        good = approval_sentence(self.st.campaign_round_plan(CID))
        pid2 = project_id("round-2")
        self.st.open_project(pid2)
        self.st.campaigns.update(CID, {**self.st.campaigns.get(CID), "status": "closing"})   # as a stopped close
        p = self.refused(self.st.campaign_approve_round, CID, 2, good, os.getuid())
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "campaign"))
        self.assert_round_1_still_open()
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))       # round-open's own check
        p = self.refused(self.st.campaign_round_open, CID, pid2)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "campaign"))
        self.assert_round_1_still_open()

    def test_round_open_without_an_approval_names_the_approval_before_admission(self) -> None:
        """Round-open checks the approval of round len(rounds)+1 before admission: with round 1 still running and no
        approval of round 2, the refusal is `approval`, not round 1's `round` (nor `max_rounds` or `gpu_hours`)."""
        self.campaign(prefixes=("q",))
        self.round(1, self.model0)                                         # round 1 is planned, not finished
        pid2 = project_id("round-2")
        self.st.open_project(pid2)
        p = self.refused(self.st.campaign_round_open, CID, pid2)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "approval"))
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))
        p = self.refused(self.st.campaign_round_open, CID, pid2)          # approved: admission speaks next
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "round"))

    def test_the_round_plan_counts_an_open_attempts_gpu_time_so_its_sentence_stays_valid(self) -> None:
        """The plan and status count the GPU seconds an open attempt's containers already ran (the ones its settle
        will sign; a CPU-only container adds wall seconds but no GPU seconds), so the hours left the plan shows are
        those approve finds after it settles the crashed round."""
        self.crash_round_1()
        (att,) = self.set_attempts(self.s_id)
        path = self.dir / "sets" / self.s_id.removeprefix("sha256:") / "attempts" / f"{att['j']:06d}.json"
        doc = json.loads(path.read_bytes())
        doc["inference"] = [{"arm": "baseline", "seconds": 3600, "gpu_seconds": 3600},
                            {"arm": "candidate", "seconds": 1800, "gpu_seconds": 0}]     # what ran before the crash
        path.write_text(json.dumps(doc), encoding="utf-8")
        self.assertEqual(self.st.campaign_status(CID)["gpu_hours_used"], 1.0)    # GPU seconds, not wall seconds
        before = self.st.campaign_round_plan(CID)
        env = self.st.campaign_approve_round(CID, 2, approval_sentence(before), os.getuid())   # settles round 1
        self.assertIsNotNone(self.set_attempts(self.s_id)[0].get("settle"))
        after = self.st.campaign_round_plan(CID)
        self.assertEqual((before["gpu_hours_left"], before["keeper_gpu_hours"]),
                         (after["gpu_hours_left"], after["keeper_gpu_hours"]))
        self.assertEqual(before["keeper_gpu_hours"], 1.0)
        self.assertEqual(env["record"]["gpu_hours_left"], before["gpu_hours_left"])
        self.assertEqual(self.st.campaign_status(CID)["gpu_hours_used"], 1.0)    # unchanged by the settle

    def test_a_crash_in_the_middle_of_an_abandon_pending_close_is_finished_by_the_next_close(self) -> None:
        """The person's `abandon_pending` close stops after the round's final state was committed and before its
        round result was signed: the next close (without the flag) signs that round result once and closes."""
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        for f in cand["files"]:                                           # the check can never complete now
            os.unlink(f["path"])
        real = KeeperState._finish_regression

        def stopped(state, *a, **kw):
            raise SystemExit("keeper killed during the close")
        KeeperState._finish_regression = stopped
        try:
            with self.assertRaises(SystemExit):
                self.st.campaign_close(CID, abandon_pending=True, peer_uid=self.owner)
        finally:
            KeeperState._finish_regression = real
        self.restart()
        (r1,) = self.st.campaigns.rounds(CID)
        self.assertIs(r1["accepted"], False)                              # committed before the stop
        self.assertEqual([e for e in self.st.records(pid) if e["kind"] == "round_result" and
                          e["record"]["accepted"] is False], [])          # not signed yet
        rep = self.report(self.close())
        self.assertEqual([(r["round"], r["state"], r["accepted"], r["reason"]) for r in rep["rounds"]],
                         [(1, "passed", False, "regression_not_checked")])
        self.assertEqual([e["record"]["accepted"] for e in self.st.records(pid) if e["kind"] == "round_result"],
                         [False])                                         # signed once, by the finishing close
        self.assertEqual((self.r_attempts("q"), self.set_attempts(self.c_id())), ([], []))


class RootDockerForTest(StateCase):
    def test_a_rootful_set_without_its_record_answers_rootful_with_no_reasons(self) -> None:
        raw_open(self.st, CID, TARGET)
        with mock.patch.object(KeeperState, "_check_set", return_value=True):
            self.assertEqual(self.st.root_docker_for(CID, []), (True, []))


class RoundWarningsTest(unittest.TestCase):
    CLEAN = {"anchor": "fingerprint", "same_user": None, "root_docker": None, "projects_verified": [1, 2],
             "projects_not_found": [], "report_guarantees": [], "regression_guard": "checked",
             "effective_mode": "separate_user", "keeper_mode": "separate_user", "receipt_modes": ["separate_user"],
             "mode_unknown": False, "round_warnings": []}

    def test_one_line_per_round_with_a_warning_the_campaign_does_not_state(self) -> None:
        out = {**self.CLEAN, "round_warnings": [{"round": 2, "warnings": [verify.MODE_UNKNOWN, verify.OFFLINE_LIMIT]}]}
        warnings = verify_campaign.campaign_warnings(out)
        self.assertEqual([w for w in warnings if w.startswith("round ")], [f"round 2 project: {verify.MODE_UNKNOWN}"])
        self.assertFalse(verify_campaign.campaign_exit_ok(out))
        self.assertTrue(verify_campaign.campaign_exit_ok(self.CLEAN))
        self.assertEqual([w for w in verify_campaign.campaign_warnings(self.CLEAN) if w.startswith("round ")], [])


class NamedOnceTest(unittest.TestCase):
    def source(self, rel: str) -> str:
        return (SRC / rel).read_text(encoding="utf-8")

    def test_the_sha256_id_pattern_is_written_once_in_the_campaign_modules(self) -> None:
        hits = [rel for rel in CAMPAIGN_SOURCES for _ in re.finditer(re.escape('sha256:[0-9a-f]{64}'),
                                                                     self.source(rel))]
        self.assertEqual(hits, ["ainative/keeper/protocol.py"])

    def test_round_result_keys_are_defined_once(self) -> None:
        hits = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py")
                if re.search(r"^ROUND_RESULT_KEYS\s*=", p.read_text(encoding="utf-8"), re.M)]
        self.assertEqual(hits, ["ainative/trust_stages.py"])

    def test_no_review_label_in_the_source(self) -> None:
        """The source states each rule in words, not by the label of a private review item."""
        hits = [str(p.relative_to(SRC)) for p in SRC.rglob("*.py") if "Review Focus" in p.read_text(encoding="utf-8")]
        self.assertEqual(hits, [])

    def test_the_file_name_rule_and_the_requirement_refusal_are_written_once(self) -> None:
        self.assertEqual([rel for rel in CAMPAIGN_SOURCES if "<= 255" in self.source(rel)], [])
        self.assertEqual(self.source("ainative/keeper/state.py").count('"the requirement is not one of "'), 1)


if __name__ == "__main__":
    unittest.main()
