"""The person's per-round approval and the campaign's GPU budget (design section 5.4, 5.10; K9).

`ApprovalTest` runs a campaign in this process (the `Campaign` helpers of the regression tests, with the regression
guard waived). The round approval is the person's keeper op (`campaign_approve_round`, owner uid only); its sentence
names the campaign, the round number, the round's GPU hours estimate and the GPU hours left that
`campaign_round_plan` shows. The GPU hours left are the confirmed budget minus the driver-reported GPU seconds of
every round (`campaign_account_gpu`, abandoned rounds too) and the keeper's own inference GPU seconds from its
signed gate records; a round is admitted only when the hours left cover one round plus the closing test.
"""

from __future__ import annotations

import base64
import os
import re
import unittest

from test_an_campaign_enrol import ROUND_MARGIN, Rounds, approval, approval_sentence
from test_an_campaign_ops import CID, sentence_for
from test_an_campaign_regression import TOY, Campaign
from test_an_keeper_intake import intake_args, project_id
from gatedtrain.ainative import signing
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Refused


class ApprovalTest(Campaign, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def open(self, *, gpu_hours: float = 4.0, max_rounds: int = 3, max_fails: int = 2, **gpu) -> None:
        self.prefixes = ()
        self.model0 = self.model("base", {})
        opened = self.st.campaign_open(
            CID, TOY, sha256_bytes(TOY),
            claim={"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                   "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
            caps={"max_rounds": max_rounds, "max_consecutive_fails": max_fails}, gpu_hours=gpu_hours,
            start_files=[{"name": os.path.basename(f["path"]), "sha256": f["sha256"]} for f in self.model0["files"]],
            accept_inconclusive=True, no_regression_guard=True, **gpu)
        self.s_id, self.train = opened["s_sealed_id"], opened["train_rows"]
        self.st.campaign_confirm(CID, sentence_for(self.st.campaigns.get(CID)), os.getuid())

    def approve(self, n: int, sentence: str | None = None, peer: int | None = None) -> dict:
        plan = self.st.campaign_round_plan(CID)
        return self.st.campaign_approve_round(CID, n, approval_sentence(plan) if sentence is None else sentence,
                                              os.getuid() if peer is None else peer)

    def open_round(self, n: int, approve: bool = True) -> str:
        pid = project_id(f"round-{n}")
        self.st.open_project(pid)
        if approve:
            self.approve(n)
        self.st.campaign_round_open(CID, pid)
        return pid

    def round(self, n: int, base: dict) -> str:            # `Campaign.submit` opens its rounds through this
        pid = self.open_round(n)
        a = intake_args(TOY)
        self.st.intake(pid, base64.b64decode(a["data_b64"]), a["data_sha256"])
        self.reg_hash = self.st.register(pid, Rounds.registration(self.s_id, base))["hash"]
        return pid

    def no_numbers(self, p) -> None:
        """A refusal in plain words: rule, field and fix, no score, wealth or alpha."""
        for text in (p.message, p.fix):
            self.assertIsNone(re.search(r"\d\.\d", text), text)

    # ---- approvals ---------------------------------------------------------------------------------------------

    def test_round_open_without_approval_refused(self) -> None:
        self.open(gpu_hours=3.625)                              # shown: 0.8 per round, 3.62 left
        pid = project_id("round-1")
        self.st.open_project(pid)
        p = self.refused(self.st.campaign_round_open, CID, pid)
        self.assertEqual((p.rule, p.field), ("AN-36", "approval"))
        self.assertEqual(self.st.campaigns.rounds(CID), [])
        plan = self.st.campaign_round_plan(CID)
        self.assertEqual((plan["campaign_id"], plan["round"]), (CID, 1))
        good = approval_sentence(plan)
        # the person only: another uid is refused, nothing is signed
        p = self.refused(self.st.campaign_approve_round, CID, 1, good, os.getuid() + 1)
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))
        # the sentence names the campaign, the round, the round's GPU estimate and the hours left
        for left_out in (CID, "round 1", f"{plan['round_gpu_hours']:g}", f"{plan['gpu_hours_left']:g}"):
            with self.subTest(left_out=left_out):
                p = self.refused(self.st.campaign_approve_round, CID, 1, good.replace(left_out, "x"), os.getuid())
                self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
        for bad in ("", 7, None):
            self.assertEqual(self.refused(self.st.campaign_approve_round, CID, 1, bad, os.getuid()).field,
                             "sentence")
        for bad in (0, True, "1", 1.0):
            self.assertEqual(self.refused(self.st.campaign_approve_round, CID, bad, good, os.getuid()).field,
                             "round")
        self.assertEqual([e for e in self.st.campaigns.records(CID) if e["kind"] == "round_open"], [])
        env = self.st.campaign_approve_round(CID, 1, good, os.getuid())
        rec = signing.verify(env, self.st.key.public_key(), kind="round_open")
        self.assertEqual((rec["step"], rec["round"], rec["campaign_id"], rec["sentence"], rec["peer_uid"]),
                         ("approval", 1, CID, good, os.getuid()))
        self.assertEqual((rec["round_gpu_hours"], rec["gpu_hours_left"]),
                         (plan["round_gpu_hours"], plan["gpu_hours_left"]))
        self.assertIn(env, self.st.campaigns.records(CID))
        out = self.st.campaign_round_open(CID, pid)
        opened = signing.verify(out["round_open"], self.st.key.public_key(), kind="round_open")
        self.assertEqual(opened["approval_sha256"], signing.envelope_sha256(env))

    def test_approval_is_per_round_not_reusable(self) -> None:
        self.open()
        # only the next round can be approved
        p = self.refused(self.approve, 2)
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))
        first = self.approve(1)
        self.assertEqual(self.approve(1), first)                                 # the same approval again (a retry)
        p = self.refused(self.approve, 1, "I approve round 1 of campaign " + CID + " again, whatever it costs.")
        self.assertEqual((p.rule, p.field), ("AN-36", "approval"))               # a second, other approval
        pid1 = self.open_round(1, approve=False)
        self.assertEqual(self.st.campaign_round_open(CID, pid1)["round"], 1)     # re-sent after a stop: the same
        # consumed: round 1's approval cannot be given again, nor serve round 2
        p = self.refused(self.approve, 1, approval_sentence({**self.st.campaign_round_plan(CID), "round": 1}))
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))
        self.st.campaign_round_abandon(CID, 1)
        pid2 = project_id("round-2")
        self.st.open_project(pid2)
        p = self.refused(self.st.campaign_round_open, CID, pid2)
        self.assertEqual((p.rule, p.field), ("AN-36", "approval"))
        p = self.refused(self.approve, 1, approval_sentence({**self.st.campaign_round_plan(CID), "round": 1}))
        self.assertEqual(p.field, "round")
        second = self.approve(2)
        self.assertNotEqual(second, first)
        out = self.st.campaign_round_open(CID, pid2)
        self.assertEqual(out["round"], 2)
        self.assertEqual(self.st.campaign_round_open(CID, pid2), out)
        # a round that is not finished: the next round cannot be approved yet
        p = self.refused(self.approve, 3)
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))
        approvals = [signing.verify(e, self.st.key.public_key(), kind="round_open")
                     for e in self.st.campaigns.records(CID) if e["kind"] == "round_open"]
        self.assertEqual([(r["step"], r["round"]) for r in approvals],
                         [("approval", 1), ("open", 1), ("approval", 2), ("open", 2)])

    # ---- GPU budget --------------------------------------------------------------------------------------------

    def test_gpu_estimates_default_from_the_budget_formula(self) -> None:
        # budget = (rounds x round + closing) x 1.25 at the plan's anchors (0.8 per round, 0.5 closing)
        self.open(gpu_hours=3.625)
        doc = self.st.campaigns.get(CID)
        self.assertAlmostEqual(doc["round_gpu_hours"], 0.8)
        self.assertAlmostEqual(doc["closing_gpu_hours"], 0.5)
        plan = self.st.campaign_round_plan(CID)
        self.assertEqual((plan["gpu_hours"], plan["gpu_hours_used"], plan["gpu_hours_left"]), (3.625, 0.0, 3.62))
        self.assertEqual((plan["round_gpu_hours"], plan["closing_gpu_hours"]), (0.8, 0.5))
        rec = signing.verify(next(e for e in self.st.campaigns.records(CID) if e["kind"] == "campaign_confirmation"),
                             self.st.key.public_key(), kind="campaign_confirmation")
        self.assertEqual((rec["gpu_hours"], rec["round_gpu_hours"], rec["closing_gpu_hours"]),
                         (3.625, doc["round_gpu_hours"], doc["closing_gpu_hours"]))

    def test_gpu_estimates_checked_at_open(self) -> None:
        self.prefixes = ()
        start = [{"name": "model.safetensors", "sha256": "sha256:" + "1" * 64}]
        for bad in (dict(round_gpu_hours=0), dict(closing_gpu_hours=-1.0), dict(round_gpu_hours=float("nan")),
                    dict(round_gpu_hours="1"), dict(round_gpu_hours=True), dict(round_gpu_hours=0.8,
                                                                                closing_gpu_hours=0.5)):
            with self.subTest(bad=bad):
                with self.assertRaises(Refused) as cm:
                    self.st.campaign_open(
                        CID, TOY, sha256_bytes(TOY),
                        claim={"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                               "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
                        caps={"max_rounds": 3, "max_consecutive_fails": 2}, gpu_hours=1.0, start_files=start,
                        accept_inconclusive=True, no_regression_guard=True, **bad)
                (p,) = cm.exception.problems
                self.assertEqual(p.rule, "AN-36")
                self.assertIn(p.field, ("round_gpu_hours", "closing_gpu_hours", "gpu_hours"))
        self.assertEqual(self.st.campaigns.ids(), [])

    def test_gpu_reserve_blocks_round_that_would_starve_closing(self) -> None:
        self.open(gpu_hours=1.0, round_gpu_hours=0.4, closing_gpu_hours=0.3)
        self.open_round(1)
        self.st.campaign_round_abandon(CID, 1)                  # free for alpha, not for GPU time
        # the driver's GPU seconds: a running total per round, checked and never lowered
        for bad in (-1, True, 1.5, "3", 2 ** 53):
            with self.subTest(bad=bad):
                p = self.refused(self.st.campaign_account_gpu, CID, 1, bad)
                self.assertEqual((p.rule, p.field), ("AN-10", "gpu_seconds"))
        self.assertEqual(self.refused(self.st.campaign_account_gpu, CID, 2, 10).field, "round")
        self.assertEqual(self.refused(self.st.campaign_account_gpu, CID, 0, 10).field, "round")
        self.st.campaign_account_gpu(CID, 1, 1000)
        out = self.st.campaign_account_gpu(CID, 1, 1440)
        self.assertEqual((out["round"], out["gpu_seconds"], out["source"]), (1, 1440, "driver-reported"))
        self.assertEqual(self.st.campaign_account_gpu(CID, 1, 1440), out)           # the same total again
        self.assertEqual(self.refused(self.st.campaign_account_gpu, CID, 1, 1000).field, "gpu_seconds")
        self.assertEqual(self.st.campaign_status(CID)["gpu_hours_used"], 0.4)
        plan = self.st.campaign_round_plan(CID)
        self.assertEqual((plan["round"], plan["gpu_hours_left"]), (2, 0.6))
        # 0.6 hours left < one round (0.4) + the closing test (0.3): round 2 is neither approved nor opened
        p = self.refused(self.approve, 2)
        self.assertEqual((p.rule, p.field), ("AN-36", "gpu_hours"))
        self.no_numbers(p)
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))       # an approval from before
        pid = project_id("round-2")
        self.st.open_project(pid)
        p = self.refused(self.st.campaign_round_open, CID, pid)
        self.assertEqual((p.rule, p.field), ("AN-36", "gpu_hours"))
        # the report lists the driver's numbers under their own label; after the close nothing more is taken
        env = self.st.campaign_close(CID)["report"]
        rep = signing.verify(env, self.st.key.public_key(), kind="campaign_report")
        driver = rep["gpu"]["driver_reported"]
        self.assertEqual((driver["label"], driver["rounds"], driver["gpu_seconds"]),
                         ("driver-reported", [{"round": 1, "gpu_seconds": 1440}], 1440))
        self.assertAlmostEqual(driver["gpu_hours"], 0.4)
        self.assertEqual(self.refused(self.st.campaign_account_gpu, CID, 1, 2000).field, "campaign")

    def test_keeper_inference_seconds_count_inside_budget(self) -> None:
        self.open(gpu_hours=1.0, round_gpu_hours=0.4, closing_gpu_hours=0.3)
        self.submit(1, self.model0, self.candidate())
        self.assertEqual(self.st.campaign_round_plan(CID)["gpu_hours_left"], 1.0)   # no container ran here
        real = self.st._attempts

        def with_runs(sealed_id: str) -> list[dict]:
            """The S attempt's signed gate record as a batch generator leaves it: one run per arm."""
            out = real(sealed_id)
            if sealed_id != self.s_id:
                return out
            runs = [{"arm": arm_, "image_id": "sha256:" + "e" * 64, "seconds": 800, "gpu_seconds": 720, "rc": 0}
                    for arm_ in ("baseline", "candidate")]
            return [{**a, "gate_record": {**a["gate_record"], "record": {**a["gate_record"]["record"],
                                                                         "inference": runs}}}
                    if a.get("gate_record") is not None else a for a in out]

        self.st._attempts = with_runs
        plan = self.st.campaign_round_plan(CID)
        self.assertEqual((plan["keeper_gpu_hours"], plan["driver_gpu_hours"], plan["gpu_hours_left"]),
                         (0.4, 0.0, 0.6))
        self.assertEqual(self.st.campaign_status(CID)["gpu_hours_used"], 0.4)
        p = self.refused(self.approve, 2)
        self.assertEqual((p.rule, p.field), ("AN-36", "gpu_hours"))

    # ---- caps --------------------------------------------------------------------------------------------------

    def test_consecutive_fail_cap_ends_campaign_with_message(self) -> None:
        self.open(max_rounds=3, max_fails=2)
        for n in (1, 2):
            _, passed = self.submit(n, self.model0, self.candidate(s_tokens=()))
            self.assertFalse(passed)
        p = self.refused(self.approve, 3)
        self.assertEqual((p.rule, p.field), ("AN-36", "max_consecutive_fails"))
        self.assertIn("did not pass", p.message)
        self.assertIn("close the campaign", p.fix)
        self.no_numbers(p)
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 3))
        pid = project_id("round-3")
        self.st.open_project(pid)
        p = self.refused(self.st.campaign_round_open, CID, pid)
        self.assertEqual((p.rule, p.field), ("AN-36", "max_consecutive_fails"))
        self.no_numbers(p)
        self.assertEqual(len(self.st.campaigns.rounds(CID)), 2)

    def test_max_rounds_counts_granted_attempts_not_abandoned_rounds(self) -> None:
        self.open(max_rounds=2, max_fails=2)
        self.open_round(1)
        self.st.campaign_round_abandon(CID, 1)                  # abandoned: no sealed attempt
        self.st.campaign_account_gpu(CID, 1, 360)                # but its GPU time counts
        cand = self.candidate()
        _, passed = self.submit(2, self.model0, cand)            # granted attempt 1 of 2
        self.assertTrue(passed)
        _, passed = self.submit(3, self.as_base(cand), self.candidate())   # granted attempt 2 of 2
        self.assertFalse(passed)
        status = self.st.campaign_status(CID)
        self.assertEqual([(r["n"], r["state"]) for r in status["rounds"]],
                         [(1, "abandoned"), (2, "settled"), (3, "settled")])
        self.assertEqual(status["gpu_hours_used"], 0.1)
        p = self.refused(self.approve, 4)
        self.assertEqual((p.rule, p.field), ("AN-36", "max_rounds"))
        self.no_numbers(p)


if __name__ == "__main__":
    unittest.main()
