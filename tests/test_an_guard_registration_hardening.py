"""AN-41: checks that bind a guard registration to the clause set and the framework's clause fields.

(1) a superiority-only registration on a pack that requires guards or declares a cluster key is refused; (2) the clause-set
binding holds at `evaluate`; (3) the driver learns nothing about which clause failed, whatever the registration says; (4) the
bootstrap parameters are the framework's.
"""

from __future__ import annotations

import unittest

from _keeper import skip_unless_linux

from test_an_guard_scoring import BAD_GUARD, BASE, EP, GOOD, SAME, Scoring, arm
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
                                               plan["alphas"][0], guards.MIN_CLUSTERS)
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
    """What the signed report says about the level matches what was measured for the implemented gate
    (the simulation record): the clustered BCa interval, the measured range, no "about 1.25"."""

    def test_the_interval_limit_states_the_measured_range_of_the_implemented_gate(self):
        from gatedtrain.ainative.keeper import texts
        t = texts.LIMIT_GUARD_INTERVALS
        self.assertNotIn("1.25", t)
        self.assertNotIn("percentile or BCa", t)
        for part in ("BCa", "1.26 to 1.67", "38 clusters", "1.40 to 1.96", "30 clusters", "alpha_j", "not alpha_j",
                     "simulation"):
            self.assertIn(part, t)

    def test_no_text_in_the_code_or_the_docs_claims_about_1_25(self):
        import pathlib
        root = pathlib.Path(__file__).resolve().parent.parent
        for rel in ("src/gatedtrain/ainative/keeper/texts.py", "src/gatedtrain/ainative/report4.py",
                    "src/gatedtrain/ainative/sealed_eval.py", "src/gatedtrain/ainative/guards.py", "docs/ai-native.md"):
            self.assertNotIn("1.25 times", (root / rel).read_text(), rel)


if __name__ == "__main__":
    unittest.main()
