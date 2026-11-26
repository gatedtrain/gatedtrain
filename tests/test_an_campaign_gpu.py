"""The driver's GPU hours of a campaign round reach the keeper (G3 finding 2) and every GPU view labels the keeper's own
hours and the driver-reported ones (G3 finding 4).

`RoundGpuTest` runs an enrolled round project through the stage machine against a keeper process, with backend job
records written as the local backend records them: the round project's `report` stage sends the sum of the recorded
job seconds as the round's running total (`campaign_account_gpu`), the same total again changes nothing, and a
larger one replaces it. A round whose driver GPU hours never reached the keeper (the report stage could not send
them, or the round never got that far) is listed by number in the round plan (`driver_gpu_not_reported`), in
`campaign status` (`gpu.driver_not_reported`) and in `campaign approve`, so an under-reported budget shows.
`AccountGpuCliTest` runs `gatedtrain campaign account-gpu`, `status`, `approve` and the report text.
"""

from __future__ import annotations

import contextlib
import io
import json
import unittest
from pathlib import Path
from unittest import mock

from _keeper import skip_unless_linux

import test_an_campaign_cli as cli_tests
import test_an_campaign_round_result as rr
from test_an_campaign_cli import run, run_text
from test_an_campaign_enrol import approve
from test_an_campaign_ops import CID
from test_an_keeper_trust import KeeperProject
from gatedtrain import cli
from gatedtrain.ainative import campaign_rules
from gatedtrain.ainative.backend import JOB_ATTEMPT_SCHEMA, JOB_SCHEMA, SCHEMA_VERSION
from gatedtrain.ainative.campaign_client import CampaignTrust
from gatedtrain.ainative.keeper.state import DRIVER_REPORTED
from gatedtrain.ainative.keeper_trust import KeeperTrust, project_id as driver_project_id


def fake_job(proj, seq: int, label: str, seconds: int, *, gpu: bool = True) -> None:
    """A finished backend job as the local backend records it: `jobs/<seq>-<label>/job.json` and one attempt's
    `start` and `end` rows; the end row carries the recorded seconds (GPU seconds for a GPU job)."""
    jid = f"{seq:04d}-{label}"
    d = proj.root / "jobs" / jid
    d.mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"schema": JOB_SCHEMA, "schema_version": SCHEMA_VERSION, "job_id": jid,
                                            "job": {"max_attempts": 1, "gpu": gpu}}), encoding="utf-8")
    meta = {"schema": JOB_ATTEMPT_SCHEMA, "schema_version": SCHEMA_VERSION, "utc": "2026-11-25T00:00:00Z"}
    rows = [{"event": "start", "attempt": 1, **meta},
            {"event": "end", "attempt": 1, "outcome": "ok", "rc": 0, "seconds": seconds,
             "gpu_seconds": seconds if gpu else 0, **meta}]
    (d / "attempts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@skip_unless_linux
class RoundGpuTest(KeeperProject, unittest.TestCase):
    setUp = rr.RoundProjectTest.setUp
    open_campaign = rr.RoundProjectTest.open_campaign
    run_all = rr.RoundProjectTest.run_all

    def plan(self) -> dict:
        return self.kp.client.call("campaign_round_plan", CID, {})

    def test_the_round_projects_report_sends_its_recorded_gpu_seconds(self) -> None:
        self.open_campaign()
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        fake_job(proj, 1, "find-weaknesses", 655)
        fake_job(proj, 2, "lora-full", 1998)
        fake_job(proj, 3, "export", 300, gpu=False)            # a CPU job: no GPU seconds
        self.run_all(proj, confirm=False)
        plan = self.plan()
        self.assertEqual(plan["driver_gpu_hours"], round(2653 / 3600, 2))
        self.assertEqual(plan["keeper_gpu_hours"], 0.0)          # the synthetic generator runs in the keeper process
        self.assertEqual(plan["gpu_hours_used"], plan["driver_gpu_hours"])
        trust = KeeperTrust(proj)
        out = trust.account_round_gpu()                     # the same total again: nothing changes
        self.assertEqual((out["round"], out["gpu_seconds"], out["source"]), (1, 2653, DRIVER_REPORTED))
        self.assertEqual(self.plan(), plan)
        fake_job(proj, 4, "late-eval", 47)                   # a job recorded later: the running total grows
        self.assertEqual(trust.account_round_gpu()["gpu_seconds"], 2700)
        self.assertEqual(self.plan()["driver_gpu_hours"], 0.75)

    def test_a_project_outside_any_campaign_sends_nothing(self) -> None:
        proj = self.make("plain")
        fake_job(proj, 1, "train", 100)
        self.assertIsNone(KeeperTrust(proj).account_round_gpu())

    def test_a_refused_account_does_not_block_the_report(self) -> None:
        """The keeper holds a larger total (a person's correction with `campaign account-gpu`): the report stage
        still writes the round result, and says on stderr that the round's GPU seconds were not taken."""
        self.open_campaign()
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        self.kp.client.call("campaign_account_gpu", CID, {"round": 1, "gpu_seconds": 5000})
        fake_job(proj, 1, "train", 100)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.run_all(proj, confirm=False)
        self.assertTrue((proj.root / "stages/report/report.json").is_file())
        self.assertIn("campaign account-gpu", err.getvalue())
        self.assertEqual(self.plan()["driver_gpu_hours"], round(5000 / 3600, 2))


    def test_a_round_without_driver_hours_is_listed(self) -> None:
        """The report stage could not send the round's GPU seconds (job records it cannot read): the round result is
        written, and the round plan lists the round as not reported until its hours arrive; a reported 0 counts."""
        self.open_campaign()
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        self.assertEqual(self.plan()["driver_gpu_not_reported"], [1])            # opened, nothing reported yet
        err = io.StringIO()
        with mock.patch.object(KeeperTrust, "account_round_gpu", side_effect=OSError("unreadable job records")), \
                contextlib.redirect_stderr(err):
            self.run_all(proj, confirm=False)
        self.assertTrue((proj.root / "stages/report/report.json").is_file())
        self.assertIn("campaign account-gpu", err.getvalue())
        self.assertEqual(self.plan()["driver_gpu_not_reported"], [1])
        self.kp.client.call("campaign_account_gpu", CID, {"round": 1, "gpu_seconds": 0})
        self.assertEqual(self.plan()["driver_gpu_not_reported"], [])              # a reported 0 is reported


@skip_unless_linux
class AccountGpuCliTest(unittest.TestCase):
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
    project_id = cli_tests.CampaignCliTest.project_id

    def opened_round(self):
        root = self.confirmed()
        code, doc = run(["campaign", "approve", str(root), "--yes"])
        self.assertEqual(code, 0, doc)
        code, doc = run(["campaign", "round-open", str(root), "--project-id", self.project_id(str(root))])
        self.assertEqual(code, 0, doc)
        return root

    def test_account_gpu_is_labelled_driver_reported(self) -> None:
        root = self.opened_round()
        code, doc = run(["campaign", "account-gpu", str(root), "--round", "1", "--seconds", "2914"])
        self.assertEqual(code, 0, doc)
        self.assertEqual((doc["data"]["round"], doc["data"]["gpu_seconds"], doc["data"]["source"]),
                         (1, 2914, DRIVER_REPORTED))
        code, out, _ = run_text(["campaign", "account-gpu", str(root), "--round", "1", "--seconds", "2914"])
        self.assertEqual(code, 0)
        self.assertIn(DRIVER_REPORTED, out)
        self.assertIn("not checked by the keeper", out)
        code, doc = run(["campaign", "account-gpu", str(root), "--round", "1", "--seconds", "10"])
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-10"))           # a running total only grows
        code, doc = run(["campaign", "account-gpu", str(root), "--round", "2", "--seconds", "10"])
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, campaign_rules.RULE))

    def test_status_labels_the_keepers_and_the_drivers_hours(self) -> None:
        root = self.opened_round()
        run(["campaign", "account-gpu", str(root), "--round", "1", "--seconds", "3600"])
        code, doc = run(["campaign", "status", str(root)])
        self.assertEqual(code, 0, doc)
        plan = CampaignTrust(Path(root)).round_plan()
        self.assertEqual((plan["gpu_hours"], plan["driver_gpu_hours"], plan["keeper_gpu_hours"]), (3.625, 1.0, 0.0))
        self.assertEqual(doc["data"]["gpu"], {"budget": 3.625, "used": 1.0, "driver_reported": 1.0, "keeper": 0.0,
                                              "left": plan["gpu_hours_left"], "driver_not_reported": []})
        self.assertEqual(doc["data"]["gpu_hours_used"], 1.0)
        code, out, _ = run_text(["campaign", "status", str(root)])
        self.assertIn("GPU hours: 1 used of 3.625 (driver-reported 1, not checked by the keeper; keeper 0, from its "
                      f"signed records); {plan['gpu_hours_left']:g} left", out)

    def test_status_and_approve_list_rounds_without_driver_hours(self) -> None:
        root = self.opened_round()
        code, doc = run(["campaign", "status", str(root)])
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["gpu"]["driver_not_reported"], [1])
        code, out, _ = run_text(["campaign", "status", str(root)])
        self.assertIn("round 1: driver GPU hours not reported", out)
        code, doc = run(["campaign", "abandon", str(root), "--round", "1"])     # abandoned, its hours never sent
        self.assertEqual(code, 0, doc)
        code, out, err = run_text(["campaign", "approve", str(root), "--yes"])
        self.assertEqual(code, 0, err)
        self.assertIn("round 1: driver GPU hours not reported", out)
        code, doc = run(["campaign", "approve", str(root), "--yes"])           # the same approval again
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["driver_gpu_not_reported"], [1])
        run(["campaign", "account-gpu", str(root), "--round", "1", "--seconds", "120"])
        code, out, _ = run_text(["campaign", "status", str(root)])
        self.assertNotIn("driver GPU hours not reported", out)

    def test_report_text_adds_the_drivers_hours_to_the_keepers(self) -> None:
        rec = {"headline": "regression_not_held", "summary": [], "rounds": [], "closing": {}, "closing_test": None,
               "gpu": {"keeper_gpu_hours": 1.7725, "budget_gpu_hours": 3.2,
                       "driver_reported": {"label": DRIVER_REPORTED, "gpu_seconds": 2914, "gpu_hours": 2914 / 3600}}}
        text = "\n".join(cli._report_lines(rec))
        self.assertIn("GPU hours: 2.58 used of 3.2 (driver-reported 0.81, not checked by the keeper; keeper 1.77, from "
                      "its signed records)", text)
        self.assertNotIn("keeper GPU hours: 1.77 of 3.2", text)
        rec["gpu"]["driver_reported"] = None
        self.assertIn("GPU hours: 1.77 used of 3.2 (driver-reported 0, not checked by the keeper; keeper 1.77",
                      "\n".join(cli._report_lines(rec)))


if __name__ == "__main__":
    unittest.main()
