"""AN-41: checks that bind a guard registration to the clause set and the framework's clause fields.

(1) a superiority-only registration on a pack that requires guards or declares a cluster key is refused; (2) the clause-set
binding holds at `evaluate`; (3) the driver learns nothing about which clause failed, whatever the registration says; (4) the
bootstrap parameters are the framework's.
"""

from __future__ import annotations

import unittest

from _keeper import skip_unless_linux

import os

from test_an_guard_scoring import BAD_GUARD, BASE, EP, GOOD, SAME, Scoring, arm
from gatedtrain.ainative import guards as guards_mod
from test_an_sampler_kinds import install
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.errors import Refused


def pack_with(**attrs):
    class Ep(EP):
        def load(self):
            ns = super().load()
            for k, v in attrs.items():
                setattr(ns, k, v)
            return ns
    return Ep()


def singular(reg: dict) -> dict:
    """The superiority-only form of a multi registration (what an agent that skips the guards registers)."""
    single = {k: v for k, v in reg.items() if k not in ("clauses", "multiplicity")}
    single["clause"] = {k: v for k, v in reg["clauses"][0].items() if k not in ("name", "evaluator", "cluster_key", "bootstrap_variant")}
    single["evaluators"] = [reg["evaluators"][0]]
    single["sigma_pilot"] = reg["sigma_pilot"]["superiority"]
    single["multiplicity"] = {"plan": "single_gate", "family": None}
    return single


@skip_unless_linux
class H1SingularFormTest(Scoring):
    def refused(self, reg):
        before = self.state.alpha(self.pid)
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41", cm.exception.problems[0])
        self.assertEqual(self.state.alpha(self.pid), before)
        return cm.exception.problems[0]

    def test_a_superiority_only_registration_on_a_pack_that_requires_a_guard_is_refused(self):
        install(self, pack_with(guards_required=["intelligibility"]))
        p = self.refused(singular(self.reg()))
        self.assertIn("intelligibility", p.message)

    def test_a_pack_with_a_cluster_key_needs_the_clauses_form_that_carries_it(self):
        self.refused(singular(self.reg()))                      # the harness pack declares cluster_key `spk`

    def test_a_pack_that_declares_nothing_still_registers_the_singular_form(self):
        install(self, pack_with(cluster_key=None))
        reg = singular(self.reg())
        self.assertTrue(self.state.register(self.pid, reg)["hash"])


@skip_unless_linux
class H2BindingAtEvaluateTest(Scoring):
    """The binding holds when the attempt is granted, not only when a registration is made: registration is free, so a weak
    set registered before the first attempt must not be evaluable after the strong set failed."""

    def second_project(self, margin: float):
        from gatedtrain.canonical import sha256_bytes
        from test_an_guard_clauses import clause_rows, confirm_clauses
        from test_an_keeper_intake import project_id
        pid = project_id("weak")
        self.state.open_project(pid)
        self.state.intake(pid, self.raw, sha256_bytes(self.raw))
        confirm_clauses(self.state, pid, clause_rows(("g1",), {"g1": margin}))
        reg = self.reg()
        reg["clauses"][1]["margin"] = margin
        return pid, reg

    def test_a_weaker_set_registered_before_the_first_attempt_cannot_be_evaluated_afterwards(self):
        strong = self.state.register(self.pid, self.reg())["hash"]            # guard margin 0.05 (the harness default)
        pid2, weak_reg = self.second_project(0.04)                           # another clause set, registered first
        self.assertEqual(weak_reg["clauses"][1]["margin"], 0.04)
        weak = self.state.register(pid2, weak_reg)["hash"]                   # nothing is bound yet: accepted
        att = self.state.evaluate(self.pid, strong, arm(BASE), arm(BAD_GUARD))
        self.assertEqual(self.state.gate(self.pid, att["attempt_id"])["summary"]["record"]["status"], "NOT_PASSED")
        before = self.state.alpha(pid2)
        with self.assertRaises(Refused) as cm:
            self.state.evaluate(pid2, weak, arm(BASE), arm(BAD_GUARD))
        self.assertNotIsInstance(cm.exception, RefusedAfterSpend)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("clause set", cm.exception.problems[0].message)
        self.assertEqual(self.state.alpha(pid2), before)                     # before the grant: nothing spent

    def test_the_same_set_in_a_second_project_is_evaluated(self):
        strong = self.state.register(self.pid, self.reg())["hash"]
        pid2, same = self.second_project(0.05)
        weak = self.state.register(pid2, same)["hash"]
        self.state.gate(self.pid, self.state.evaluate(self.pid, strong, arm(BASE), arm(SAME))["attempt_id"])
        self.assertTrue(self.state.evaluate(pid2, weak, arm(BASE), arm(SAME))["attempt_id"])

    def test_a_post_hoc_registration_of_another_set_is_still_evaluated(self):
        strong = self.state.register(self.pid, self.reg())["hash"]
        pid2, weak_reg = self.second_project(0.04)
        weak_reg["post_hoc"] = True
        weak = self.state.register(pid2, weak_reg)["hash"]
        self.state.gate(self.pid, self.state.evaluate(self.pid, strong, arm(BASE), arm(SAME))["attempt_id"])
        att = self.state.evaluate(pid2, weak, arm(BASE), arm(GOOD))
        self.assertEqual(self.state.gate(pid2, att["attempt_id"])["summary"]["record"]["status"], "NOT_PASSED")  # cannot PASS


@skip_unless_linux
class H3ClauseFieldsTest(Scoring):
    """Every field of a clause that the framework does not choose is the framework's: an agent-chosen `estimator`,
    `bootstrap_variant`, seeds or the like could make one clause MISSING for every candidate, which made the combined status
    an oracle on the other clause (a reproduction), and gave a second project a choice of interval after a failure."""

    GAMES = {
        "sup ratio_of_sums": lambda r: r["clauses"][0].update(estimator="ratio_of_sums"),
        "guard ratio_of_sums": lambda r: r["clauses"][1].update(estimator="ratio_of_sums"),
        "guard seeds differ": lambda r: r["clauses"][1].update(eval_seeds=[999]),
        "guard same-length seeds": lambda r: r["clauses"][1].update(eval_seeds=[11, 99991]),
        "guard K=3": lambda r: r["clauses"][1].update(samples_per_item=3),
        "sup K=3": lambda r: r["clauses"][0].update(samples_per_item=3),
        "guard percentile": lambda r: r["clauses"][1].update(bootstrap_variant="percentile"),
        "sup percentile": lambda r: r["clauses"][0].update(bootstrap_variant="percentile"),
        "guard bogus variant": lambda r: r["clauses"][1].update(bootstrap_variant="bogus"),
        "guard not blocking": lambda r: r["clauses"][1].update(blocking=False),
        "guard unit": lambda r: r["clauses"][1].update(unit="prompt"),
        "guard interval": lambda r: r["clauses"][1].update(interval="bootstrap"),
        "guard alpha": lambda r: r["clauses"][1].update(alpha=0.4),
        "sup alpha": lambda r: r["clauses"][0].update(alpha=0.4),
        "an unknown key": lambda r: r["clauses"][1].update(note="x"),
        "guard type": lambda r: r["clauses"][1].update(type="equivalence"),
    }

    def test_each_clause_game_is_refused_at_register(self):
        for name, mut in self.GAMES.items():
            with self.subTest(name):
                reg = self.reg()
                mut(reg)
                before = self.state.alpha(self.pid)
                with self.assertRaises(Refused) as cm:
                    self.state.register(self.pid, reg)
                self.assertIn(cm.exception.problems[0].rule, ("AN-41", "REG-FIELD", "AN-7"), cm.exception.problems[0])
                self.assertEqual(self.state.alpha(self.pid), before)

    def test_the_honest_registration_is_still_accepted(self):
        self.assertTrue(self.state.register(self.pid, self.reg())["hash"])

    def test_every_clause_carries_the_studentized_interval(self):
        """Design revision 33: the guards' interval (and the superiority clause's, so the conjunction does not mix
        methods) is the studentized cluster interval; the keeper requires it on every clause."""
        reg = self.reg()
        self.assertEqual([c["bootstrap_variant"] for c in reg["clauses"]], ["studentized", "studentized"])
        for i in (0, 1):
            for what in ("bca", "percentile", None):
                bad = self.reg()
                if what is None:
                    del bad["clauses"][i]["bootstrap_variant"]
                else:
                    bad["clauses"][i]["bootstrap_variant"] = what
                with self.subTest(clause=i, variant=what), self.assertRaises(Refused) as cm:
                    self.state.register(self.pid, bad)
                self.assertEqual(cm.exception.problems[0].rule, "AN-41")

    def test_an_unclustered_guard_registration_has_no_variant(self):
        """A pack that declares no cluster key resamples items with the gate's default interval; the variant needs clusters."""
        from test_an_guard_clauses import multi_registration
        plain = multi_registration(("g1",), cluster_key=None)
        self.assertTrue(all("bootstrap_variant" not in c for c in plain["clauses"]))
        from gatedtrain.ainative import guards
        self.assertEqual([f for f, _ in guards.field_problems(plain, 0.02375) if "variant" in f], [])
        plain["clauses"][0]["bootstrap_variant"] = "studentized"                  # no clusters to resample
        self.assertTrue([f for f, _ in guards.field_problems(plain, 0.02375) if "variant" in f])

    def test_the_gate_runs_the_studentized_interval_on_every_clause(self):
        h = self.state.register(self.pid, self.reg())["hash"]
        att = self.state.evaluate(self.pid, h, arm(BASE), arm(GOOD))
        self.state.gate(self.pid, att["attempt_id"])
        res = self.stored()["gate_record"]["record"]["result"]
        self.assertEqual({c["bootstrap_variant"] for c in res["clauses"]}, {"studentized"})
        self.assertEqual(res["bootstrap_variant"], "studentized")

    def test_a_gate_missing_that_is_not_a_crash_looks_like_any_other_non_pass_to_the_driver(self):
        """Even if a clause were MISSING for a reason the framework did not foresee, the driver reads NOT_PASSED, so the
        status cannot tell the guard's failure from anything else; only a crash after the grant is CRASHED."""
        from unittest import mock
        from gatedtrain import gates
        from gatedtrain.ainative.keeper.state import KeeperState
        h = self.state.register(self.pid, self.reg())["hash"]
        att = self.state.evaluate(self.pid, h, arm(BASE), arm(BAD_GUARD))
        real = KeeperState._decide_clauses

        def missing(this, att_, full, *, missing=False):
            out = real(this, att_, full, missing=True)
            self.assertEqual(out["status"], gates.MISSING)
            return out
        with mock.patch.object(KeeperState, "_decide_clauses", missing):
            g = self.state.gate(self.pid, att["attempt_id"])
        self.assertEqual(g["summary"]["record"]["status"], "NOT_PASSED")
        self.assertEqual(self.state.report(self.pid)["report"]["record"]["status"], "NOT_PASSED")

    def test_the_driver_status_function(self):
        from gatedtrain.ainative import guards
        for s in ("FAIL", "INCONCLUSIVE", "MISSING"):
            self.assertEqual(guards.driver_status(s), "NOT_PASSED")
        self.assertEqual(guards.driver_status("PASS"), "PASS")
        self.assertEqual(guards.driver_status("MISSING", crashed=True), "CRASHED")
        self.assertEqual(guards.driver_status("PASS", crashed=True), "CRASHED")


@skip_unless_linux
class M1BootstrapTest(Scoring):
    def test_the_bootstrap_parameters_are_the_frameworks(self):
        for name, boot in (("100 replicates", {"replicates": 100}), ("seed", {"seed": 1}),
                           ("1000 replicates", {"replicates": 1000})):
            with self.subTest(name):
                reg = self.reg()
                reg["bootstrap"] = {**reg["bootstrap"], **boot}
                with self.assertRaises(Refused) as cm:
                    self.state.register(self.pid, reg)
                self.assertEqual(cm.exception.problems[0].rule, "AN-41", cm.exception.problems[0])
                self.assertIn("bootstrap", cm.exception.problems[0].field)

    def test_a_single_clause_registration_has_the_same_bootstrap_pin(self):
        """`bootstrap_singular_unpinned`: a plain project (a pack that declares nothing) is held to it too."""
        install(self, pack_with(cluster_key=None))
        reg = singular(self.reg())
        self.assertTrue(self.state.register(self.pid, reg)["hash"])                 # the framework's bootstrap
        for boot in ({"replicates": 100}, {"seed": 1}):
            bad = singular(self.reg())
            bad["bootstrap"] = {**bad["bootstrap"], **boot}
            with self.assertRaises(Refused) as cm:
                self.state.register(self.pid, bad)
            self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field),
                             ("AN-41", "registration.bootstrap"))

    def test_the_frameworks_bootstrap_is_accepted_and_is_what_preregister_writes(self):
        reg = self.reg()
        self.assertEqual(reg["bootstrap"]["replicates"], 10000)
        self.assertEqual(reg["bootstrap"]["seed"], int(self.sealed.removeprefix("sha256:")[:8], 16))
        self.assertTrue(self.state.register(self.pid, reg)["hash"])


@skip_unless_linux
class FurtherBindingsTest(Scoring):
    """Further bindings of a guard registration."""

    def test_attempts_two_and_three_are_tested_at_their_own_alpha_on_every_clause(self):
        """`decide_registered_alpha`: a spy on the gate sees the attempt's alpha_j for both clauses, three attempts."""
        from unittest import mock
        from gatedtrain import gates
        from gatedtrain.ainative import guards
        from test_an_guard_scoring import record
        seen = []
        real = gates.evaluate_items

        def spy(clause, *a, **k):
            seen.append((clause["name"], clause["alpha"]))
            return real(clause, *a, **k)
        h = self.state.register(self.pid, self.reg())["hash"]
        with mock.patch.object(gates, "evaluate_items", spy):
            for j in range(3):
                att = self.state.evaluate(self.pid, h, arm(BASE), arm(record(f"same{j}", z_pct=10)))
                self.state.gate(self.pid, att["attempt_id"])
        want = guards.attempt_alphas()
        self.assertEqual(seen, [(n, a) for a in want for n in ("superiority", "intelligibility")])

    def test_a_gate_that_raises_settles_the_attempt_as_not_passed(self):
        """`decide_exception_not_missing`: never leave a granted attempt unsettled, for any exception."""
        from unittest import mock
        from gatedtrain.ainative import sealed_eval
        h = self.state.register(self.pid, self.reg())["hash"]
        att = self.state.evaluate(self.pid, h, arm(BASE), arm(GOOD))
        real = sealed_eval.decide_clauses
        calls = []

        def boom(*a, **k):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("a defect")
            return real(*a, **k)
        with mock.patch.object(sealed_eval, "decide_clauses", boom):
            g = self.state.gate(self.pid, att["attempt_id"])
        self.assertEqual(g["summary"]["record"]["status"], "NOT_PASSED")
        self.assertEqual(len(calls), 2)                                   # retried as missing records

    def test_the_gate_takes_no_unpaired_items(self):
        """`decide_max_unpaired`: the library's allowance for missing items is not used (a scorer crash ends the attempt)."""
        from unittest import mock
        from gatedtrain import gates
        seen = []
        real = gates.evaluate_items

        def spy(clause, *a, **k):
            seen.append(k["max_unpaired"])
            return real(clause, *a, **k)
        h = self.state.register(self.pid, self.reg())["hash"]
        with mock.patch.object(gates, "evaluate_items", spy):
            self.state.gate(self.pid, self.state.evaluate(self.pid, h, arm(BASE), arm(GOOD))["attempt_id"])
        self.assertEqual(seen, [0, 0])

    def test_a_guard_clause_must_carry_the_name_its_scorer_declares(self):
        """`guard_view_name_unchecked`."""
        reg = self.reg()
        reg["clauses"][1]["name"] = "something-else"
        reg["sigma_pilot"]["something-else"] = reg["sigma_pilot"].pop("intelligibility")
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        self.assertIn("name", cm.exception.problems[0].field + cm.exception.problems[0].message)

    def test_an_enrolled_round_project_takes_no_guard_clauses(self):
        """`campaign_takes_guards`: the campaign's own tests keep their single clauses."""
        doc = {"sealed_id": self.sealed, "enrolment": {"campaign_id": "c"}, "project_id": self.pid}
        with self.assertRaises(Refused) as cm:
            self.state._check_registration(doc, {}, self.reg())
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("campaign", cm.exception.problems[0].message)


class PlanDesignEffectTest(unittest.TestCase):
    def test_n_required_is_the_least_item_count_that_reaches_the_per_clause_power(self):
        """`plan_n_required_no_de`: the smallest n whose studentized power reaches 0.8^(1/m), design effect included."""
        from gatedtrain import gates
        from gatedtrain.ainative import guards
        from test_an_guard_planning import GUARD, SUP
        plan = guards.plan([SUP, GUARD], 450)
        per = guards.REGISTERED_POWER ** 0.5
        for row, c in zip(plan["clauses"], (SUP, GUARD)):
            distance = gates.planning_distance(c)

            def power(n):
                return gates.studentized_power(distance, c["sigma"] * (c["design_effect"] / n) ** 0.5,
                                               plan["alphas"][0], guards.MIN_EFFECTIVE_CLUSTERS)
            self.assertGreaterEqual(power(row["n_required"]), per)
            self.assertLess(power(row["n_required"] - 1), per)
        self.assertGreater(plan["clauses"][1]["n_required"],
                           guards.plan([SUP, {**GUARD, "design_effect": 1.0}], 450)["clauses"][1]["n_required"])


from test_an_keeper_cli import CliProject


@skip_unless_linux
class VerifyRunsTheFeatureCheckTest(CliProject, unittest.TestCase):
    """`verify_features_skipped`: `verify` on a real signed project directory calls the schema-4 check, and a refusal of it
    is the project's refusal (the report of a plain project is version 3 and passes it)."""

    def setUp(self):
        self.start()

    def test_verify_calls_the_check_and_refuses_what_it_refuses(self):
        from unittest import mock
        from gatedtrain.ainative import verify as verify_mod
        from test_an_keeper_cli import run
        from gatedtrain.errors import Problem
        proj = self.create()
        self.to_report(proj)
        root = str(proj.root)
        code, doc = run(["verify", root, "--keeper", str(self.kp.socket)])
        self.assertEqual(doc["problems"], [], doc)                            # a version 3 report passes the check
        calls = []
        real = verify_mod._check_features

        def refusing(by_sha, rel, report):
            calls.append(rel)
            raise Refused([Problem("AN-14", f"{rel}.features", "refused by the test", "none")])
        with mock.patch.object(verify_mod, "_check_features", refusing):
            code, doc = run(["verify", root, "--keeper", str(self.kp.socket)])
        self.assertTrue(calls)
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-14"), doc)


class SignedLimitStatementsTest(unittest.TestCase):
    """What the signed report says about the level matches what was measured for the implemented interval
    (design revision 33): the studentized cluster interval, its
    measured range, the cells that were not measured, no "about 1.25"."""

    def test_the_interval_limit_states_the_measured_range_under_the_registration_rules(self):
        from gatedtrain.ainative.keeper import texts
        t = texts.LIMIT_GUARD_INTERVALS
        self.assertNotIn("1.25 times", t)                        # the old claim ("at most about 1.25 times alpha_j")
        self.assertNotIn("0.9 to 1.4", t)                        # the range before the cluster share cap
        self.assertNotIn("1.00 to 1.03", t)                      # the figures of the first, even-cluster simulation
        self.assertNotIn("so the level of the conjunction is about alpha_j", t)
        for gone in ("mFDR", "1.0 to 1.1 on average", "about alpha_j", "0.9 to 1.3 by cell", "up to about 1.7"):
            self.assertNotIn(gone, t)
        for part in ("studentized", "effective number of clusters", "at least 25", "more than 12% of the items",
                     "Two simulations", "from 0.8 to 1.8", "1.13 times alpha_j on average", "1.2 to 1.4", "is not held at alpha_j",
                     "heavy-tailed", "up to about 2",
                     "does not check", "alpha_j", "simulation", "fewer than 30 clusters", "not measured",
                     "the data the user supplied"):
            self.assertIn(part, t)

    def test_no_text_in_the_code_or_the_docs_claims_about_1_25(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        for rel in ("src/gatedtrain/ainative/keeper/texts.py", "src/gatedtrain/ainative/report4.py",
                    "src/gatedtrain/ainative/sealed_eval.py", "src/gatedtrain/ainative/guards.py", "docs/ai-native.md"):
            self.assertNotIn("1.25 times", (root / rel).read_text(), rel)


@skip_unless_linux
class M4BindingTest(H2BindingAtEvaluateTest):
    """The binding covers every field of a clause, not five: a second project that changes the evaluation seeds (or any
    other clause field) after the first attempt must be post hoc."""

    test_a_weaker_set_registered_before_the_first_attempt_cannot_be_evaluated_afterwards = None
    test_the_same_set_in_a_second_project_is_evaluated = None
    test_a_post_hoc_registration_of_another_set_is_still_evaluated = None

    def test_other_evaluation_seeds_in_a_second_project_are_another_clause_set(self):
        strong = self.state.register(self.pid, self.reg())["hash"]
        self.state.gate(self.pid, self.state.evaluate(self.pid, strong, arm(BASE), arm(SAME))["attempt_id"])
        pid2, reg2 = self.second_project(0.05)
        for c in reg2["clauses"]:
            c["eval_seeds"] = [21, 22]
        reg2["sampler"] = dict(reg2["sampler"])
        with self.assertRaises(Refused) as cm:
            self.state.register(pid2, reg2)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("clause set", cm.exception.problems[0].message)
        reg2["post_hoc"] = True
        self.assertTrue(self.state.register(pid2, reg2)["hash"])               # post hoc: allowed, cannot PASS

    def test_another_sampler_in_a_second_project_is_another_clause_set(self):
        """The sampler is bound with the clauses (design rev. 33 absorbs this)."""
        strong = self.state.register(self.pid, self.reg())["hash"]
        self.state.gate(self.pid, self.state.evaluate(self.pid, strong, arm(BASE), arm(SAME))["attempt_id"])
        pid2, reg2 = self.second_project(0.05)
        reg2["sampler"] = {**reg2["sampler"], "temperature": 0.5}
        with self.assertRaises(Refused) as cm:
            self.state.register(pid2, reg2)
        self.assertIn("clause set", cm.exception.problems[0].message)
        reg2["post_hoc"] = True
        self.assertTrue(self.state.register(pid2, reg2)["hash"])

    def test_the_clause_set_holds_every_field_of_every_clause(self):
        from gatedtrain.ainative import guards
        reg = self.reg()
        base = guards.clause_set(reg)
        for field, value in (("eval_seeds", [1, 2]), ("cluster_key", "other"), ("bootstrap_variant", "bca"),
                             ("alpha", 0.1), ("unit", "x")):
            other = self.reg()
            other["clauses"][1][field] = value
            with self.subTest(field):
                self.assertNotEqual(guards.clause_set(other), base)


@skip_unless_linux
class A7UntestedBranchesTest(Scoring):
    """The campaign exemption of the superiority-only refusal and the CRASHED branch of the report status."""

    def test_an_enrolled_round_project_is_not_held_to_the_singular_form_refusal(self):
        """A campaign's own tests keep their single clauses: the refusal of the singular form on a pack that declares guards or a
        cluster key does not apply to an enrolled round project (it is refused for other reasons, never for that one)."""
        doc = {"sealed_id": self.sealed, "enrolment": {"campaign_id": "c"}, "project_id": self.pid}
        try:
            self.state._check_registration(doc, {}, singular(self.reg()))
        except Refused as exc:
            for p in exc.problems:
                self.assertNotIn("declares guards or a cluster key", p.message)

    def test_an_ordinary_project_is_held_to_it(self):
        doc = {"sealed_id": self.sealed, "enrolment": None, "project_id": self.pid}
        with self.assertRaises(Refused) as cm:
            self.state._check_registration(doc, {}, singular(self.reg()))
        self.assertIn("declares guards or a cluster key", cm.exception.problems[0].message)

    def test_the_report_status_of_a_crashed_head_attempt_is_crashed(self):
        from gatedtrain import gates
        from gatedtrain.ainative.keeper.state import KeeperState
        multi = {"clauses": [{}, {}]}
        status = KeeperState._report_status
        self.assertEqual(status(gates.MISSING, False, multi, "CRASHED"), "CRASHED")        # a crash after the grant
        self.assertEqual(status(gates.MISSING, False, multi, "NOT_PASSED"), "NOT_PASSED")  # a gate MISSING is not a crash
        self.assertEqual(status(gates.PASS, False, multi, "PASS"), "PASS")
        self.assertEqual(status(gates.PASS, True, multi, "PASS"), "NOT_PASSED")            # a post hoc PASS is not a pass
        self.assertEqual(status(gates.FAIL, False, multi), "NOT_PASSED")
        self.assertEqual(status(gates.FAIL, False, {"clause": {}}), gates.FAIL)             # a single clause keeps its status


class A6ScorerStepTest(unittest.TestCase):
    """A scorer used by a clause of the `clauses` form declares its `resolution` or `continuous: true`;
    a pack scorer that declares neither is refused (the library's scorers are item-level shares and count as continuous)."""

    def setUp(self):
        from test_an_guard_clauses import SCORERS, decl, score_sup
        from test_an_sampler_kinds import _EP, install
        self.decl, self.score = decl, score_sup
        install(self, _EP("guardpack", None, scorers={**SCORERS, "r": {k: v for k, v in decl(score_sup, "r.t41@0.1", resolution=0.001).items() if k != "continuous"},
                                                      "c": decl(score_sup, "c.t41@0.1"),
                                                      "n": {k: v for k, v in decl(score_sup, "n.t41@0.1").items()
                                                            if k != "continuous"}}))

    def test_the_declaration_is_read_validated_and_hashed_only_when_given(self):
        from gatedtrain.ainative import scorers
        c, n, r = scorers.resolve("c"), scorers.resolve("n"), scorers.resolve("r")
        self.assertTrue(c.continuous)
        self.assertFalse(n.continuous)
        self.assertIs(scorers.manifest_document(c, {}).get("continuous"), True)
        self.assertNotIn("continuous", scorers.manifest_document(n, {}))              # absent: the hash is unchanged
        self.assertNotIn("continuous", scorers.manifest_document(r, {}))

    def test_a_bad_declaration_is_refused_when_the_pack_loads(self):
        from gatedtrain.ainative import scorers, trust_stages
        from test_an_sampler_kinds import _EP, install
        for bad in ("yes", 1, None):
            install(self, _EP("guardpack", None, scorers={"c": self.decl(self.score, "c.t41@0.1", continuous=bad)}))
            with self.subTest(bad=bad), self.assertRaises(Refused):
                scorers.resolve("c")

    def test_the_step_check(self):
        from gatedtrain.ainative import guards, scorers
        self.assertIsNone(guards.scorer_step_problem(scorers.resolve("exact_match")))        # a library scorer
        self.assertIsNone(guards.scorer_step_problem(scorers.resolve("c")))
        self.assertIsNone(guards.scorer_step_problem(scorers.resolve("r")))
        problem = guards.scorer_step_problem(scorers.resolve("n"))
        self.assertIn("resolution", problem)
        self.assertIn("continuous", problem)


@skip_unless_linux
class A6RegisterTest(Scoring):
    def test_a_clause_whose_scorer_declares_neither_is_refused_at_register(self):
        from test_an_guard_clauses import SCORERS
        from test_an_guard_scoring import SCORERS as SCORING_SCORERS
        stripped = {k: {kk: vv for kk, vv in v.items() if kk != "continuous"} for k, v in SCORING_SCORERS.items()}

        class Ep(EP):
            def load(self):
                ns = super().load()
                ns.scorers = stripped
                return ns
        install(self, Ep())
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, self.reg())
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-41")
        self.assertIn("resolution", p.message + p.fix)

    def test_a_declared_resolution_or_continuous_is_accepted(self):
        self.assertTrue(self.state.register(self.pid, self.reg())["hash"])               # the harness scorers are continuous


class A4OneClauseFormTest(unittest.TestCase):
    """The `clauses` form may hold one superiority clause and no guard, so a clustered pack that
    requires no guard registers in it (the keeper refuses the singular form on such a pack)."""

    def setUp(self):
        from test_an_sampler_kinds import install
        install(self, EP())                          # the harness pack: cluster key `spk`, no required guard

    def one_clause(self):
        from test_an_guard_clauses import multi_registration
        return multi_registration((), cluster_key="spk")

    def test_the_library_refuses_a_one_clause_form_unless_the_keeper_path_asks_for_it(self):
        from gatedtrain.registration import check_contents
        reg = self.one_clause()
        self.assertEqual(len(reg["clauses"]), 1)
        self.assertTrue([p for p in check_contents(reg, greedy_allowed=True) if "clauses" in p.field])          # revision 18
        self.assertEqual(check_contents(reg, greedy_allowed=True, one_clause_multi=True), [])

    def test_the_form_checker_takes_one_to_three_clauses_with_the_superiority_first(self):
        from gatedtrain.ainative import guards
        reg = self.one_clause()
        self.assertEqual(guards.shape_problems(reg), [])
        self.assertTrue(guards.shape_problems({**reg, "clauses": []}))
        self.assertTrue(guards.shape_problems({**reg, "clauses": reg["clauses"] * 4}))

    def test_the_driver_writes_the_one_clause_form_for_a_clustered_pack_without_required_guards(self):
        from gatedtrain.ainative import trust_stages
        from test_an_guard_clauses import multi_registration
        from gatedtrain.ainative import scorers
        from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
        from gatedtrain.testing import synthetic_pack as pack
        spec = scorers.resolve("sup")
        base = trust_stages._registration({"scorer": "sup", "direction": spec.direction, "margin": 0.05,
                                           "alpha": PLANNING_ALPHA}, "sha256:" + "a" * 64,
                                          {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)},
                                          "sha256:" + "b" * 64, ("guardpack", "guardpack_gen"),
                                          scorers.evaluator_entry(spec, {}))
        reg = trust_stages.with_guards(base, {"scorer": "sup", "margin": 0.05}, "guardpack")
        self.assertEqual([c["name"] for c in reg["clauses"]], ["superiority"])
        self.assertEqual(reg["clauses"][0]["cluster_key"], "spk")
        self.assertEqual(reg["clauses"][0]["bootstrap_variant"], "studentized")
        self.assertIs(trust_stages.with_guards(base, {"scorer": "sup", "margin": 0.05}, "otherpack"), base)  # declares nothing

    def test_the_confirmation_carries_the_clause_set_and_the_plan_for_such_a_pack(self):
        from gatedtrain.ainative import trust_stages
        decision = {"scorer": "sup", "margin": 0.05}
        (values, sentence), = trust_stages.keeper_confirmations(decision, 450, pack="guardpack")
        self.assertEqual((values["role"], values["clause"]), ("superiority", "superiority"))
        self.assertIn("The registered clauses are: superiority superiority", sentence)
        self.assertIn("Planning on 450 sealed items", sentence)
        (plain, plain_sentence), = trust_stages.keeper_confirmations(decision, 450)               # no pack: as before
        self.assertNotIn("role", plain)
        self.assertNotIn("registered clauses", plain_sentence)


@skip_unless_linux
class A4RegisterTest(Scoring):
    def one_clause_reg(self):
        from test_an_guard_clauses import multi_registration
        reg = multi_registration((), cluster_key="spk", base_sha=arm(BASE)["sha256"])
        reg["eval_distribution"] = {**reg["eval_distribution"], "item_set_hash": self.sealed}
        reg["bootstrap"] = {**reg["bootstrap"], "seed": guards_mod.bootstrap_seed(self.sealed)}
        reg["base_model"] = {**reg["base_model"], "scenario_pack": "guardpack", "generator": "guardpack_gen"}
        return reg

    def confirm_one(self, pid):
        from gatedtrain.ainative import trust_stages
        for values, sentence in trust_stages.keeper_confirmations(
                {"scorer": "sup", "margin": 0.05}, len(self.state._items(self.sealed)), pack="guardpack"):
            self.state.confirm_metric(pid, values, sentence, os.getuid())

    def test_a_clustered_pack_without_required_guards_registers_evaluates_and_reports_in_the_one_clause_form(self):
        from gatedtrain.ainative import trust_stages
        from gatedtrain.canonical import sha256_bytes
        from test_an_keeper_intake import project_id
        pid = project_id("oneclause")
        self.state.open_project(pid)
        self.state.intake(pid, self.raw, sha256_bytes(self.raw))
        self.confirm_one(pid)
        h = self.state.register(pid, self.one_clause_reg())["hash"]
        att = self.state.evaluate(pid, h, arm(BASE), arm(GOOD))
        self.assertEqual(self.state.gate(pid, att["attempt_id"])["summary"]["record"]["status"], "PASS")
        report = self.state.report(pid)["report"]["record"]
        self.assertEqual(report["schema_version"], 4)
        self.assertEqual([c["name"] for c in report["guard_clauses"]["clauses"]], ["superiority"])
        md = trust_stages.render_markdown(report)
        self.assertTrue(md.splitlines()[2].startswith("# PASS: the new model beats the base model by more than 5 points on sup"))
        self.assertNotIn("not worse than", md.splitlines()[2])

    def test_the_singular_form_is_still_refused_on_that_pack(self):
        from test_an_guard_registration_hardening import singular
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, singular(self.one_clause_reg()))
        self.assertIn("declares guards or a cluster key", cm.exception.problems[0].message)


class FollowUpStatementsTest(unittest.TestCase):
    """What the signed report and the person's sentence say."""

    def test_l1_the_limit_says_the_clusters_are_the_datas(self):
        from gatedtrain.ainative.keeper import texts
        self.assertIn("the data the user supplied", texts.LIMIT_GUARD_INTERVALS)
        self.assertIn("cannot check", texts.LIMIT_GUARD_INTERVALS)

    def test_l2_confirming_the_sentence_is_the_persons_acceptance_of_a_set_that_is_too_small(self):
        from gatedtrain.ainative import guards
        from gatedtrain.ainative.keeper import texts
        from test_an_guard_planning import GUARD, SUP
        small = texts.planning_sentence(guards.plan([SUP, GUARD], 50))
        self.assertIn("By confirming this sentence the person accepts", small)
        self.assertNotIn("By confirming this sentence", texts.planning_sentence(guards.plan([SUP, GUARD], 100000)))

    def test_l3_a_clause_line_states_the_scorers_resolution_or_that_it_is_continuous(self):
        from gatedtrain.ainative import guards, report4
        from test_an_guard_planning import GUARD, SUP
        row = {"name": "a", "role": "guard", "scorer": "s", "unit": "u", "margin": 0.1, "status": "PASS", "effect": 0.2,
               "ci_lower": 0.1, "ci_upper": 0.3, "ci_level": 0.9, "alpha": 0.02, "n_clusters": 30, "planned_power": 0.9,
               "achieved_power": 0.9, "planning_sd": 0.1, "observed_sd": 0.1, "design_effect": 1.2}
        report = {"guard_clauses": {"clauses": [{**row, "continuous": True}, {**row, "resolution": 0.01}], "cluster_key": "spk",
                                    "min_clusters": 30, "planning": guards.plan([SUP, GUARD], 450)}}
        lines = [x for x in report4.clause_lines(report) if x.startswith("- a ")]
        self.assertTrue(lines[0].endswith(", continuous"))
        self.assertTrue(lines[1].endswith("resolution 0.01"))
        self.assertNotIn("not declared", "".join(lines))


class ClusterBitLimitOnlyWhenGuardsAreUsedTest(unittest.TestCase):
    """The sentence that names the one bit a refused cluster structure answers is
    stated only in a report that uses guard clauses (where the oracle exists); a report that uses none, schema 3 included, is
    byte-identical to the one before this revision, so `LIMIT_ORACLES` stays as it was."""

    def test_the_oracles_text_is_the_one_of_before(self):
        from gatedtrain.ainative.keeper import texts
        self.assertNotIn("cluster", texts.LIMIT_ORACLES)
        self.assertTrue(texts.LIMIT_ORACLES.endswith("which reveals counts of label types in the sealed part"))
        ids = [x["id"] for x in texts.known_limits("g", 1)]
        self.assertNotIn("guard_cluster_bit", ids)

    def test_a_guard_report_states_the_bit_and_one_without_guards_does_not(self):
        from gatedtrain.ainative import report4
        from gatedtrain.ainative.keeper import texts
        guarded = report4.limits({report4.GUARDS: {"clauses": []}})
        bit = [x for x in guarded if x["id"] == "guard_cluster_bit"]
        self.assertEqual(len(bit), 1)
        for part in ("cluster structure", "one bit per sealed set", "sizes of the cluster values"):
            self.assertIn(part, bit[0]["text"])
        self.assertEqual(bit[0]["text"], texts.LIMIT_GUARD_CLUSTER_BIT)
        self.assertNotRegex(bit[0]["text"], r"\d")                         # a statement, not a figure of the set
        self.assertEqual([x for x in report4.limits({}) if x["id"] == "guard_cluster_bit"], [])

    def test_verify_knows_the_id(self):
        from gatedtrain.ainative import verify
        self.assertIn("guard_cluster_bit", verify._REPORT4_IDS)


if __name__ == "__main__":
    unittest.main()
