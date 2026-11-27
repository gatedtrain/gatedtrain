"""Campaign fixes from the whole-branch review of 0.8.0 (rulings R1-R8 of the final fix wave).

- R1: a close runs every check a closing test makes before its grant (registrations, generator, evaluator, both models
  copied and hashed) before the campaign turns `closing`, so a refused close leaves it `open`; the person (owner uid)
  can close without the closing test (`skip_closing_test`): headline `closing_test_not_run`, never PASS.
- R2: the campaign rules are AN-37; the released greedy-decoding rule keeps AN-26.
- R4: a stop between storing a campaign or a round and appending its signed open envelope is repaired at start.
- R6: a confirmation signed before a stop is adopted by the next call and at start.
- R8: every campaign test runs on the model_0 record the keeper kept at `evaluate`, never on a sent one.

The campaigns run in this process with the helpers of `test_an_campaign_close` (synthetic pack, model records that
list real files, the toy target data, regression sets of their own tokens).
"""

from __future__ import annotations

import os
import re
import unittest

from test_an_campaign_close import Close
from test_an_campaign_ops import CID, sentence_for
from test_an_campaign_regression import HOLD, TOY, regression_data
from test_an_keeper_attempts import arm
from test_an_keeper_intake import project_id
from test_an_campaign_enrol import approve_in_process
from gatedtrain.ainative import campaign_rules, sealed_eval, signing, trust_stages
from gatedtrain.ainative.keeper import campaigns as campaigns_mod
from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.keeper.state import CLOSING_SKIP_REASONS, KeeperState
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Refused


class CloseRecoveryTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def skip(self, **kw) -> dict:
        return self.report(self.st.campaign_close(CID, skip_closing_test=True, peer_uid=os.getuid(), **kw)["report"])

    def assert_skipped(self, rep: dict, reason: str) -> None:
        self.assertEqual(rep["headline"], "closing_test_not_run")
        self.assertEqual(rep["closing_test"], {"run": False, "skipped_by": "person", "reason": reason})
        self.assertEqual(rep["closing"], {"c": None, "regression": []})
        self.assertEqual(rep["summary"], [texts.HEADLINE_TEXTS["closing_test_not_run"]      # a same-user keeper (D2)
                                          + texts.HEADLINE_SUFFIX_SAME_USER])
        (limit,) = [x for x in rep["known_limits"] if x["id"] == "closing_test_not_run"]
        self.assertEqual(limit["reason"], reason)
        for sealed_id in self.all_sets():
            self.assertTrue(self.closed(sealed_id))
        self.assertEqual(self.status()["state"], "closed")

    def test_chain_head_files_gone_refuses_before_closing_and_the_person_can_skip(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        for f in cand["files"]:                                   # the chain head's files are deleted
            os.unlink(f["path"])
        for _ in range(2):                                        # refused, and refused again: never stuck closing
            with self.assertRaises(Refused):
                self.st.campaign_close(CID)
            self.assertEqual(self.status()["state"], "open")
        self.assertEqual(self.set_attempts(self.c_id()), [])
        self.assertEqual(len(self.r_attempts("q")), 1)
        # only the person may skip, with a true/false value
        p = self.refused(self.st.campaign_close, CID, skip_closing_test=True, peer_uid=os.getuid() + 1)
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))
        p = self.refused(self.st.campaign_close, CID, skip_closing_test=True)
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))
        p = self.refused(self.st.campaign_close, CID, skip_closing_test="yes", peer_uid=os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-37", "skip_closing_test"))
        self.assertEqual(self.status()["state"], "open")
        rep = self.skip()
        self.assert_skipped(rep, "model_files_unavailable")
        self.assertEqual(self.set_attempts(self.c_id()), [])     # nothing tested by the close
        self.assertEqual(len(self.r_attempts("q")), 1)
        self.assertEqual(rep["final"]["files"], self.st.campaigns.get(CID)["chain_head"])
        self.assertNotIn(cand["files"][0]["path"], str(rep))      # a reason class, never a path

    def test_campaign_left_closing_by_an_older_keeper_recovers_with_skip(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        doc = self.st.campaigns.get(CID)
        self.st.campaigns.update(CID, {**doc, "status": "closing"})          # committed before the checks (an earlier candidate)
        for f in cand["files"]:
            os.unlink(f["path"])
        with self.assertRaises(Refused):
            self.st.campaign_close(CID)
        self.assertEqual(self.st.campaigns.get(CID)["status"], "closing")
        self.assert_skipped(self.skip(), "model_files_unavailable")

    def test_pack_removed_refuses_before_closing(self) -> None:
        self.campaign(prefixes=("q",))
        self.accepted_round()
        real = trust_stages._scenario_entry_points
        trust_stages._scenario_entry_points = lambda: []                     # the scenario pack is uninstalled
        trust_stages._reset_scenario_snapshot()
        try:
            p = self.refused(self.st.campaign_close, CID)
            self.assertEqual(p.rule, "AN-8")
            self.assertEqual(self.status()["state"], "open")
            self.assertEqual(self.set_attempts(self.c_id()), [])
            rep = self.skip()
        finally:
            trust_stages._scenario_entry_points = real
            trust_stages._reset_scenario_snapshot()
        self.assertIn(rep["closing_test"]["reason"], ("generator_not_served", "registration_refused"))
        self.assert_skipped(rep, rep["closing_test"]["reason"])

    def test_skip_when_the_test_could_run_is_the_persons_choice_and_never_pass(self) -> None:
        self.campaign(prefixes=("q",))
        self.accepted_round()
        self.assert_skipped(self.skip(), "person_choice")
        self.assertEqual(set(CLOSING_SKIP_REASONS) & {"person_choice", "model_files_unavailable"},
                         {"person_choice", "model_files_unavailable"})

    def test_skip_without_an_accepted_round_is_no_gain_found(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(s_tokens=())
        self.assertIs(self.submit(1, self.model0, cand)[1], False)
        rep = self.skip()
        self.assertEqual(rep["headline"], "no_gain_found")
        self.assertIsNone(rep["closing_test"])

    def test_a_close_checks_and_copies_before_closing_then_tests_on_those_copies(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        seen = []
        real_copy = KeeperState._copy_arms

        def copy_arms(state, *a, **kw):
            seen.append(state.campaigns.get(CID)["status"])
            return real_copy(state, *a, **kw)
        KeeperState._copy_arms = copy_arms
        try:
            rep = self.report(self.close(cand))
        finally:
            KeeperState._copy_arms = real_copy
        self.assertEqual(seen, ["open"])            # one copy for C and every R set, made while the campaign was open
        self.assertEqual(rep["headline"], "PASS")
        self.assertEqual(list((self.dir / "models").iterdir()), [])                # the copies are removed

    # ---- R8 -------------------------------------------------------------------------------------------------------

    def test_a_sent_baseline_never_reaches_the_generator(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        self.assertIs(self.submit(1, self.model0, cand)[1], True)
        sent = []
        real = KeeperState._score

        def score(state, att, full, found, fn, base_rec, cand_rec, *a, **kw):
            sent.append(base_rec)
            return real(state, att, full, found, fn, base_rec, cand_rec, *a, **kw)
        injected = {**self.model0, "injected": "agent field"}                 # same files, one more field
        KeeperState._score = score
        try:
            self.assertEqual(self.check(1, cand, injected), {"held": True})
            rep = self.report(self.close(cand, injected))
        finally:
            KeeperState._score = real
        self.assertEqual(len(sent), 3)                            # the round test on R, the closing tests on C, R
        for rec in sent:
            self.assertNotIn("injected", rec)
        self.assertEqual(rep["model_0"]["model_ref_sha256"], arm(self.model0)["sha256"])
        for att in [*self.set_attempts(self.c_id()), *self.r_attempts("q")]:
            self.assertEqual(att["baseline_model_sha256"], arm(self.model0)["sha256"])

    def test_a_sent_baseline_must_list_the_start_files(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        self.assertIs(self.submit(1, self.model0, cand)[1], True)
        p = self.refused(self.check, 1, cand, self.as_base(cand))
        self.assertEqual((p.rule, p.field), ("AN-8", "baseline.record.files"))
        self.assertEqual(self.r_attempts("q"), [])

    # ---- R4 -------------------------------------------------------------------------------------------------------

    def kinds(self) -> list[tuple[str, str | None]]:
        return [(e["kind"], e["record"].get("step")) for e in self.st.campaigns.records(CID)]

    def test_stop_before_the_campaign_open_envelope_is_appended_is_repaired_at_start(self) -> None:
        real = campaigns_mod.CampaignStore.append_record

        def stop(store, campaign_id, env):
            raise SystemExit("stopped after the campaign was stored")
        campaigns_mod.CampaignStore.append_record = stop
        try:
            with self.assertRaises(SystemExit):
                self.campaign(prefixes=("q",))
        finally:
            campaigns_mod.CampaignStore.append_record = real
        self.assertEqual(self.kinds(), [])
        self.restart()
        self.assertEqual(self.kinds(), [("campaign_open", None)])
        self.restart()
        self.assertEqual(self.kinds(), [("campaign_open", None)])          # repeated safely

    def test_stop_between_round_store_and_its_open_envelope_is_repaired_at_start(self) -> None:
        self.campaign(prefixes=("q",))
        pid = project_id("round-1")
        self.st.open_project(pid)
        approve_in_process(self.st, CID, 1)
        real = campaigns_mod.CampaignStore.append_record

        def stop(store, campaign_id, env):
            if env["kind"] == "round_open" and env["record"]["step"] == "open":
                raise SystemExit("stopped after the round was stored")
            return real(store, campaign_id, env)
        campaigns_mod.CampaignStore.append_record = stop
        try:
            with self.assertRaises(SystemExit):
                self.st.campaign_round_open(CID, pid)
        finally:
            campaigns_mod.CampaignStore.append_record = real
        self.assertNotIn(("round_open", "open"), self.kinds())
        self.assertIsNone(self.st._project(pid).get("enrolment"))
        self.restart()
        self.assertEqual(self.kinds().count(("round_open", "open")), 1)
        self.assertEqual(self.st._project(pid)["enrolment"], {"campaign_id": CID, "round": 1})
        opened = [e for e in self.st.records(pid) if e["kind"] == "round_open"]
        self.assertEqual(len(opened), 1)

    def test_stop_between_the_round_envelope_and_the_enrolment_is_repaired_at_start(self) -> None:
        self.campaign(prefixes=("q",))
        pid = project_id("round-1")
        self.st.open_project(pid)
        approve_in_process(self.st, CID, 1)
        real = KeeperState._enrol

        def stop(state, *a, **kw):
            raise SystemExit("stopped before the enrolment")
        KeeperState._enrol = stop
        try:
            with self.assertRaises(SystemExit):
                self.st.campaign_round_open(CID, pid)
        finally:
            KeeperState._enrol = real
        self.restart()
        self.assertEqual(self.st._project(pid)["enrolment"], {"campaign_id": CID, "round": 1})
        self.assertEqual(len([e for e in self.st.records(pid) if e["kind"] == "round_open"]), 1)

    # ---- R6 -------------------------------------------------------------------------------------------------------

    def test_confirmation_signed_before_a_stop_is_adopted_at_start(self) -> None:
        self.campaign(prefixes=("q",))
        doc = self.st.campaigns.get(CID)
        env = [e for e in self.st.campaigns.records(CID) if e["kind"] == "campaign_confirmation"][0]
        self.st.campaigns.update(CID, {**doc, "confirmation": None})     # stopped before the document update
        self.restart()
        self.assertEqual(self.st.campaigns.get(CID)["confirmation"], signing.envelope_sha256(env))
        self.assertEqual(self.st.campaign_round_plan(CID)["round"], 1)   # rounds may open
        # and without a restart: the next call adopts it, then refuses another sentence
        self.st.campaigns.update(CID, {**doc, "confirmation": None})
        p = self.refused(self.st.campaign_confirm, CID, sentence_for(doc) + " Again.", os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-37", "campaign"))
        self.assertEqual(self.st.campaigns.get(CID)["confirmation"], signing.envelope_sha256(env))
        raw = regression_data("p")
        p = self.refused(self.st.campaign_add_regression, CID, raw, sha256_bytes(raw), name="late")
        self.assertEqual((p.rule, p.field), ("AN-37", "regression"))

    def test_confirmation_plan_is_what_the_keeper_signs(self) -> None:
        self.campaign(prefixes=("q",))
        env = [e for e in self.st.campaigns.records(CID) if e["kind"] == "campaign_confirmation"][0]
        plan = self.st.campaign_confirmation_plan(CID)
        self.assertIs(plan.pop("confirmed"), True)
        self.assertEqual(plan, {k: v for k, v in env["record"].items() if k not in ("sentence", "peer_uid", "utc")})


class RuleIdsTest(unittest.TestCase):
    def test_campaign_rules_are_an_36_and_greedy_keeps_an_26(self) -> None:
        self.assertEqual(campaign_rules.RULE, "AN-37")
        # AN-26 (greedy, 0.6.0) and AN-27..AN-35 (keeper modes, setup and owner-side options, 0.7.x) belong to others
        self.assertNotIn(campaign_rules.RULE, {f"AN-{n}" for n in range(26, 36)})
        self.assertIs(campaigns_mod.RULE, campaign_rules.RULE)            # one definition, imported
        with self.assertRaises(Refused) as cm:                       # the greedy control seed (released in 0.6.0)
            sealed_eval._check_control({"clause": {"eval_seeds": [1, 2]}}, None)
        self.assertEqual(cm.exception.problems[0].rule, "AN-26")
        problems = campaign_rules.admit_round(
            rounds_submitted=3, consecutive_fails=0, caps=campaign_rules.Caps(), s_wealth=0.0475, r_wealths=[],
            gpu_hours_left=0.0, round_gpu_hours=1.0, closing_gpu_hours=1.0, any_passed=False)
        self.assertEqual({p.rule for p in problems}, {"AN-37"})

    def test_campaign_rule_id_is_written_once_in_the_source(self) -> None:
        """The campaign rule id is a string literal only where it is defined (`campaign_rules.RULE`); every other
        module imports the name, so a renumbering is one edit."""
        from pathlib import Path

        src = Path(campaign_rules.__file__).resolve().parents[1]
        literal = re.compile(r"""["']AN-37["']""")
        holders = sorted(str(p.relative_to(src)) for p in src.rglob("*.py")
                         if literal.search(p.read_text(encoding="utf-8")))
        self.assertEqual(holders, ["ainative/campaign_rules.py"])

    def test_named_campaign_constants(self) -> None:
        """Every non-trivial campaign constant, pinned where it is defined (a change is a decision, not an edit):
        trust constants (fixed, not settable by a user or an agent) and the configuration defaults."""
        from gatedtrain.ainative.keeper import protocol, state

        # trust constants
        self.assertEqual(campaign_rules.HARD_CEILING, 8)
        self.assertEqual(protocol.MAX_REGRESSION_SETS, 3)
        self.assertEqual(state.MAX_REGRESSION_SETS, protocol.MAX_REGRESSION_SETS)
        self.assertEqual(protocol.LONG_OP_TIMEOUT_S, 3900.0)
        self.assertEqual(protocol.sequential_op_timeout_s(), 3900.0 * 4)
        self.assertEqual(protocol.SEQUENTIAL_TEST_OPS, {"campaign_check_regression", "campaign_close", "report"})
        # configuration defaults (the person may confirm others)
        self.assertEqual((campaign_rules.DEFAULT_MAX_ROUNDS, campaign_rules.DEFAULT_MAX_CONSECUTIVE_FAILS), (3, 2))
        self.assertEqual(campaign_rules.Caps(), campaign_rules.Caps(3, 2, 8))
        self.assertEqual((state.DEFAULT_ROUND_MDE, state.DEFAULT_REGRESSION_MARGIN), (0.05, 0.05))
        self.assertEqual((state.ROUND_GPU_ANCHOR, state.CLOSING_GPU_ANCHOR, state.GPU_BUDGET_FACTOR), (0.8, 0.5, 1.25))
        self.assertEqual(state.CLOSING_SKIP_REASONS[-1], "person_choice")


if __name__ == "__main__":
    unittest.main()
