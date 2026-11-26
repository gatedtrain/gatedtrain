"""Plan and status texts the G3 dry run found wrong or silent (G3 findings 3, 5, 6 and the GPU estimate note).

- `intake_seal`'s plan in an enrolled round project shows the campaign's sets (S, C, every R set and the released
  rows, counts only, from the keeper's `campaign_round_sizes`), not the generic split of an ordinary project. Only a
  project whose receipts hold its signed `round_open` (`campaign round-open --project` syncs it) asks the keeper; an
  ordinary keeper project plans locally, as in 0.6.0 (only the `hello` every keeper stage makes), so a keeper that
  is busy does not touch its plan.
- `campaign approve --yes` prints the sentence it signs, and the GPU hours used split into the driver-reported and
  the keeper's own.
- `preregister` without `metric_confirmed` says what to do.
- `campaign create` says whether the GPU estimates were given or are the keeper's default split of the budget.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _keeper import skip_unless_linux

import test_an_campaign_cli as cli_tests
import test_an_campaign_round_result as rr
from test_an_campaign_cli import run, run_text
from test_an_campaign_enrol import approve, approve_in_process
from test_an_campaign_ops import CID, REGRESSION, TARGET, raw_open, raw_regression, sentence_for
from test_an_keeper_intake import project_id
from test_an_keeper_trust import KeeperProject
from gatedtrain.ainative import campaign_rules, machine, trust_stages
from gatedtrain.ainative.campaign_client import CampaignTrust
from gatedtrain.ainative.keeper import server
from gatedtrain.ainative.keeper.protocol import KeeperClient
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.ainative.keeper_trust import KeeperTrust, project_id as driver_project_id
from gatedtrain.ainative.stage import stage_registry
from gatedtrain.errors import Problem, Refused


class RoundSizesStateTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name) / "state"
        d.mkdir(mode=0o700)
        self.st = KeeperState(d, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def test_an_enrolled_project_gets_the_campaigns_counts(self) -> None:
        raw_open(self.st, CID, TARGET)
        raw_regression(self.st, CID, "math", REGRESSION)
        self.st.campaign_confirm(CID, sentence_for(self.st.campaigns.get(CID)), os.getuid())
        pid = project_id("round-1")
        self.st.open_project(pid)
        approve_in_process(self.st, CID, 1)
        self.st.campaign_round_open(CID, pid)
        self.assertEqual(self.st.campaign_round_sizes(pid), {
            "round": 1, "n_unique": 6380, "n_sealed_each": 1595, "train_rows": 3190,
            "regression": [{"name": "math", "n_sealed": 1595}]})
        other = project_id("plain")
        self.st.open_project(other)
        with self.assertRaises(Refused) as cm:
            self.st.campaign_round_sizes(other)
        self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field),
                         (campaign_rules.RULE, "project"))
        self.assertIn("campaign_round_sizes", server.OPS)


@skip_unless_linux
class IntakePlanTest(KeeperProject, unittest.TestCase):
    setUp = rr.RoundProjectTest.setUp
    open_campaign = rr.RoundProjectTest.open_campaign

    def plan(self, proj):
        return machine.plan_stage(proj, "intake_seal", registry=stage_registry())

    def test_an_enrolled_round_plans_the_campaigns_split(self) -> None:
        self.open_campaign()
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        self.assertIsNone(KeeperTrust(proj).round_sizes())     # its receipts do not hold the round_open yet
        KeeperTrust(proj).sync()                               # what `campaign round-open --project` does
        sizes = KeeperTrust(proj).round_sizes()
        p = self.plan(proj)
        s, train = sizes["n_sealed_each"], sizes["train_rows"]
        self.assertIn(f"campaign round 1: the keeper holds {s:,} rows of this file for the round tests (S) and {s:,} "
                      f"for the closing test (C); {train:,} rows are released for training", p.summary)
        self.assertEqual(p.choices, {"round": 1, "n_unique": sizes["n_unique"], "n_sealed": s, "n_closing": s,
                                     "n_train": train, "regression": []})
        self.assertIsNone(p.needs_user)
        generic = trust_stages._split(proj)
        self.assertNotIn(f"{generic['n_sealed']} will be sealed", p.summary)
        # after the intake the run used exactly the planned counts
        self.go(proj, "intake_seal")
        self.assertEqual(self.read(proj, "intake_seal", "sealed_summary")["n"], s)
        self.assertEqual(self.read(proj, "intake_seal", "train_part")["n"], train)

    def test_an_ordinary_keeper_project_keeps_the_generic_plan(self) -> None:
        proj = self.make("plain")
        self.assertIsNone(KeeperTrust(proj).round_sizes())
        self.assertIn("will be sealed for the final test", self.plan(proj).summary)

    def test_an_ordinary_project_plans_without_asking_the_keeper(self) -> None:
        """As in 0.6.0: the plan of a project outside a campaign is local. Its keeper is asked only the `hello` that
        every keeper project's stage makes (`machine.backends`); a keeper that is down or busy for anything else
        (every other op refused here, AN-12) changes nothing."""
        proj = self.make("plain")
        expected = self.plan(proj)
        calls = []
        real = KeeperClient.call

        def busy(client, op, *a, **kw):
            calls.append(op)
            if op == "hello":
                return real(client, op, *a, **kw)
            raise Refused([Problem("AN-12", "keeper", "the keeper did not answer in time", "try again")])
        with mock.patch.object(KeeperClient, "call", busy):
            p = self.plan(proj)
        self.assertEqual(calls, ["hello"])
        self.assertEqual((p.summary, p.choices, p.estimate, p.needs_user),
                         (expected.summary, expected.choices, expected.estimate, expected.needs_user))
        self.assertIn("will be sealed for the final test", p.summary)


class MetricConfirmedTextTest(unittest.TestCase):
    def test_the_refusal_says_what_to_do(self) -> None:
        with self.assertRaises(Refused) as cm:
            trust_stages.Preregister().run(None, {})
        p = cm.exception.problems[0]
        self.assertEqual((p.rule, p.field), ("AN-7", "decision.metric_confirmed"))
        for words in ('"metric_confirmed": true', "gatedtrain project plan ROOT preregister", "keeper confirm",
                      "campaign's confirmation"):
            self.assertIn(words, f"{p.message} {p.fix}")


@skip_unless_linux
class CampaignCliTextTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cli_tests.CampaignCliTest.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls) -> None:
        cli_tests.CampaignCliTest.tearDownClass.__func__(cls)

    data = cli_tests.CampaignCliTest.data
    root = cli_tests.CampaignCliTest.root
    create_args = cli_tests.CampaignCliTest.create_args
    make = cli_tests.CampaignCliTest.make
    confirmed = cli_tests.CampaignCliTest.confirmed

    def test_approve_yes_prints_the_sentence_it_signs(self) -> None:
        root = self.confirmed()
        code, out, err = run_text(["campaign", "approve", str(root), "--yes"])
        self.assertEqual(code, 0, err)
        trust = CampaignTrust(root)
        env = trust.client.call("campaign_records", trust.campaign_id, {})
        (signed,) = [e["record"]["sentence"] for e in env if e["kind"] == "round_open"]
        self.assertIn(signed, out)
        self.assertIn("approved", out)
        self.assertIn("driver-reported 0, not checked by the keeper; keeper 0", out)

    def test_interactive_approve_shows_the_sentence_once(self) -> None:
        root = self.confirmed()
        code, out, err = run_text(["campaign", "approve", str(root)], "yes\n")
        self.assertEqual(code, 0, err)
        trust = CampaignTrust(root)
        env = trust.client.call("campaign_records", trust.campaign_id, {})
        (signed,) = [e["record"]["sentence"] for e in env if e["kind"] == "round_open"]
        self.assertEqual((out + err).count(signed), 1)              # in the prompt, not again after the yes
        self.assertIn("round 1 approved", out)

    def test_one_given_estimate_is_labelled_alone(self) -> None:
        for flag, label, words in (("--round-gpu-hours", "round_given", "the round estimate as given"),
                                   ("--closing-gpu-hours", "closing_given", "the closing estimate as given")):
            with self.subTest(flag=flag):
                code, doc = run(self.create_args(self.root(), self.data(6380), "--no-regression-guard",
                                                 "--gpu-hours", "3.2", flag, "0.6"))
                self.assertEqual(code, 0, doc)
                self.assertEqual(doc["data"]["gpu_estimates"], label)
                code, out, err = run_text(self.create_args(self.root(), self.data(6380), "--no-regression-guard",
                                                           "--gpu-hours", "3.2", flag, "0.6"))
                self.assertEqual(code, 0, err)
                self.assertIn(f"{words} ({flag})", out)
                self.assertIn("the keeper's default split of the budget", out)
                self.assertNotIn("GPU estimates: as given (--round-gpu-hours, --closing-gpu-hours)", out)

    def test_create_says_where_the_gpu_estimates_come_from(self) -> None:
        code, out, err = run_text(self.create_args(self.root(), self.data(6380), "--no-regression-guard"))
        self.assertEqual(code, 0, err)
        self.assertIn("the keeper's default split of the budget", out)
        self.assertIn("--round-gpu-hours", out)
        self.assertIn("scenario pack", out)
        code, doc = run(self.create_args(self.root(), self.data(6380), "--no-regression-guard", "--gpu-hours", "3.2",
                                         "--round-gpu-hours", "1.4", "--closing-gpu-hours", "0.7"))
        self.assertEqual(code, 0, doc)
        self.assertEqual((doc["data"]["round_gpu_hours"], doc["data"]["closing_gpu_hours"]), (1.4, 0.7))
        self.assertEqual(doc["data"]["gpu_estimates"], "given")
        code, out, err = run_text(self.create_args(self.root(), self.data(6380), "--no-regression-guard",
                                                   "--gpu-hours", "3.2", "--round-gpu-hours", "1.4",
                                                   "--closing-gpu-hours", "0.7"))
        self.assertIn("GPU budget: 3.2 hours; about 1.4 hours per round and 0.7 hours for the closing test", out)
        self.assertIn("as given", out)


if __name__ == "__main__":
    unittest.main()
