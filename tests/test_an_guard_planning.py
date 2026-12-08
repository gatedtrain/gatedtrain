"""AN-41 (design 05 §18.13.4), step 5: planning. For each clause the planned power and the smallest margin the
set can certify at the registered power, the joint planned power as the product (exact for independent clauses, possibly
too high for negatively associated ones), a guard's power at a true difference of 0 and of minus half its margin, the
joint power of the second and third attempts (tested at alpha_j below the planning alpha), and `conclusive_expected`.
"""

from __future__ import annotations

import math
import os
import unittest

from _keeper import skip_unless_linux

from test_an_guard_clauses import clause_rows, confirm_clauses
from test_an_guard_scoring import Scoring
from test_an_keeper_intake import confirm_args
from gatedtrain.ainative import alpha_investing as ai, guards, scorers, sealed_eval, trust_stages
from gatedtrain.ainative.keeper import texts
from gatedtrain.errors import Refused

# The planning recipe: 450 items, the superiority clause at a planning effect of 0.02 over a null
# at 0 with SD 0.140, the guard at margin 0.01 with the observed SD 0.0493 and design effect 1.506.
SUP = {"name": "superiority", "role": "superiority", "type": "superiority", "margin": 0.0, "planning_effect": 0.02,
       "sigma": 0.14, "design_effect": 1.0}
GUARD = {"name": "speaker", "role": "guard", "type": "non_inferiority", "margin": 0.01, "planning_effect": 0.0,
         "sigma": 0.0493, "design_effect": 1.506}


class AlphasTest(unittest.TestCase):
    def test_the_attempt_levels_are_the_bids_after_failures(self):
        got = guards.attempt_alphas()
        self.assertEqual(len(got), guards.PLANNED_ATTEMPTS)
        self.assertEqual(got[0], ai.PLANNING_ALPHA)
        wealth = ai.INITIAL_WEALTH
        for a in got:
            self.assertEqual(a, ai.bid(wealth))
            self.assertTrue(ai.can_bid(wealth))
            wealth = ai.settle(wealth, a, False)["wealth_after"]
        self.assertAlmostEqual(got[1], 0.0116, places=3)
        self.assertAlmostEqual(got[2], 0.0057, places=3)


class PlanTest(unittest.TestCase):
    def plan(self, clauses=(SUP, GUARD), n=450):
        return guards.plan(list(clauses), n)

    def test_the_plan_reproduces_the_simulated_power_of_the_studentized_interval(self):
        """SIM-GUARD-IMPLEMENTED-GATE-RESULTS.md, 30 clusters: the guard at a true difference of 0 passes 0.892, 0.818,
        0.730 at the three attempts' levels (the normal approximation of the plan table says 0.94, 0.89, 0.84)."""
        p = self.plan()
        guard = p["clauses"][1]
        for got, want in zip(guard["power"], (0.892, 0.818, 0.730)):
            self.assertAlmostEqual(got, want, delta=0.02)
        self.assertAlmostEqual(guard["power_at_zero"], guard["power"][0], places=12)
        for k, normal in enumerate((0.80, 0.69, 0.58)):
            self.assertLess(p["joint_power"][k], normal)                   # the t quantile plans less power

    def test_a_guards_power_at_zero_and_at_minus_half_its_margin_and_its_certifiable_margin(self):
        from scipy.stats import t
        guard = self.plan()["clauses"][1]
        self.assertLess(guard["power_at_half_margin_loss"], guard["power_at_zero"])
        self.assertGreater(guard["power_at_half_margin_loss"], 0.2)
        df = (guards.MIN_CLUSTERS - 1) * 0.5
        se = 0.0493 * math.sqrt(1.506 / 450)
        want = (t.ppf(1 - ai.PLANNING_ALPHA, df) + t.ppf(0.8 ** 0.5, df)) * se       # the t quantiles, per-clause power
        self.assertAlmostEqual(guard["certifiable_margin"], want, places=12)
        self.assertGreater(guard["certifiable_margin"], 0.0092)                    # above the normal approximation's
        self.assertNotIn("power_at_zero", self.plan()["clauses"][0])                  # a superiority clause has none

    def test_the_joint_power_is_the_product_of_each_attempts_clause_powers(self):
        p = self.plan()
        for k, joint in enumerate(p["joint_power"]):
            self.assertAlmostEqual(joint, math.prod(c["power"][k] for c in p["clauses"]), places=12)

    def test_the_per_clause_power_is_the_m_th_root_of_the_registered_power(self):
        p = self.plan()
        self.assertAlmostEqual(p["per_clause_power"], sealed_eval.DEFAULT_POWER ** 0.5)
        self.assertAlmostEqual(self.plan((SUP, GUARD, {**GUARD, "name": "x"}))["per_clause_power"],
                               sealed_eval.DEFAULT_POWER ** (1 / 3))

    def test_conclusive_expected_means_every_clause_has_the_items_its_power_needs(self):
        p = self.plan()
        self.assertEqual(p["conclusive_expected"], all(c["n_required"] <= p["n"] for c in p["clauses"]))
        big = self.plan(n=100000)
        self.assertTrue(big["conclusive_expected"])
        small = self.plan(n=50)
        self.assertFalse(small["conclusive_expected"])
        need = max(c["n_required"] for c in p["clauses"])
        self.assertTrue(self.plan(n=need)["conclusive_expected"])
        self.assertFalse(self.plan(n=need - 1)["conclusive_expected"])

    def test_the_plan_is_deterministic_plain_data(self):
        a, b = self.plan(), self.plan()
        self.assertEqual(a, b)
        import json
        self.assertEqual(json.loads(json.dumps(a)), a)

    def test_design_effect_lowers_power(self):
        base = self.plan()["clauses"][1]["power"][0]
        worse = self.plan((SUP, {**GUARD, "design_effect": 3.0}))["clauses"][1]["power"][0]
        self.assertLess(worse, base)


class PlanningSentenceTest(unittest.TestCase):
    def test_it_names_every_clause_its_power_the_joint_power_and_the_limits(self):
        text = texts.planning_sentence(guards.plan([SUP, GUARD], 450))
        for part in ("superiority", "speaker", "joint", "product", "independent", "negatively associated",
                     "second and third attempts", "minus half", "450"):
            self.assertIn(part, text)
        self.assertNotIn("conservative", text)

    def test_it_says_which_interval_and_how_many_clusters_the_figures_are_for(self):
        text = texts.planning_sentence(guards.plan([SUP, GUARD], 450))
        self.assertIn("studentized cluster interval at 30 clusters", text)
        self.assertIn("100 clusters", texts.planning_sentence(guards.plan([SUP, GUARD], 450, clusters=100)))

    def test_a_set_too_small_says_so(self):
        text = texts.planning_sentence(guards.plan([SUP, GUARD], 50))
        self.assertIn("too small", text)
        self.assertNotIn("too small", texts.planning_sentence(guards.plan([SUP, GUARD], 100000)))

    def test_the_sentence_is_a_function_of_the_plan(self):
        a = texts.planning_sentence(guards.plan([SUP, GUARD], 450))
        self.assertEqual(a, texts.planning_sentence(guards.plan([SUP, GUARD], 450)))
        self.assertNotEqual(a, texts.planning_sentence(guards.plan([SUP, GUARD], 451)))


@skip_unless_linux
class KeeperPlanningTest(Scoring):
    """The keeper plans the registered clause set, shows the person the figures (the superiority confirmation must carry
    the sentence it renders), refuses a set too small for the registered power unless the person accepts an inconclusive
    test, and answers with the figures."""

    def plan(self, n=None, pack="guardpack"):
        n = n if n is not None else len(self.state._items(self.sealed))
        return trust_stages.clause_plan([("superiority", "superiority", "sup", 0.05),
                                         ("guard", "intelligibility", "g1", 0.05)], n, pack)

    def refused(self, call, rule="AN-41"):
        with self.assertRaises(Refused) as cm:
            call()
        self.assertEqual(cm.exception.problems[0].rule, rule, cm.exception.problems[0])
        return cm.exception.problems[0]

    def test_the_reply_carries_the_figures(self):
        out = self.state.register(self.pid, self.reg())
        self.assertEqual(out["planning"], self.plan())
        self.assertTrue(out["planning"]["conclusive_expected"])
        record = out["envelope"]["record"]
        self.assertNotIn("accept_inconclusive", record)

    def test_a_confirmation_without_the_planning_sentence_does_not_count(self):
        pid = self.fresh_project()
        rows = clause_rows(("g1",), self.margins)
        confirm_clauses(self.state, pid, rows, planning=False)
        p = self.refused(lambda: self.state.register(pid, self.reg()))
        self.assertIn("planning", p.message)

    def test_a_planning_sentence_for_another_set_size_does_not_count(self):
        pid = self.fresh_project()
        sup = {k: v for k, v in confirm_args("sup").items() if k != "sentence"}
        sup.update(margin=0.05, role="superiority", clause="superiority")
        rows = [(r, n, w, m) for r, n, _, w, m in clause_rows(("g1",), self.margins)]
        sentence = ("I will count x. " + texts.clause_set_sentence(rows) + " "
                    + texts.planning_sentence(self.plan(n=len(self.state._items(self.sealed)) + 1)))
        self.state.confirm_metric(pid, sup, sentence, os.getuid())
        for name in ("g1",):
            spec = scorers.resolve(name)
            self.state.confirm_metric(pid, {"scorer": name, "scorer_params": {}, "direction": spec.direction,
                                            "margin": 0.05, "role": "guard", "clause": spec.guard["name"]},
                                      texts.guard_clause_sentence(spec.guard["name"], spec.what, 0.05, spec.planning_sd),
                                      os.getuid())
        self.refused(lambda: self.state.register(pid, self.reg()))

    def test_the_planning_inputs_are_the_keepers_not_the_agents(self):
        for field, value in (("planning_effect", 5.0), ("power", 0.5)):
            with self.subTest(field):
                reg = self.reg()
                reg["clauses"][0][field] = value
                self.refused(lambda reg=reg: self.state.register(self.pid, reg))
        reg = self.reg()
        reg["clauses"][1]["planning_effect"] = 1.0                       # a guard planned at a large true gain
        self.refused(lambda: self.state.register(self.pid, reg))

    def test_a_set_too_small_is_refused_unless_the_person_accepts_an_inconclusive_test(self):
        small = self.small_project()
        p = self.refused(lambda: self.state.register(small, self.reg_for(small)), "AN-6")
        self.assertIn("accept_inconclusive", p.field)
        self.assertEqual(self.state.alpha(small)["entries"], [])
        with self.assertRaises(Refused):
            self.state.register(small, self.reg_for(small), accept_inconclusive="yes")      # a bool only
        out = self.state.register(small, self.reg_for(small), accept_inconclusive=True)
        self.assertFalse(out["planning"]["conclusive_expected"])
        self.assertTrue(out["envelope"]["record"]["accept_inconclusive"])                  # the signed record says so

    def with_resolution(self, resolution):
        from test_an_guard_scoring import EP, SCORERS
        from test_an_sampler_kinds import install

        class Ep(EP):
            def load(self):
                ns = super().load()
                ns.scorers = {**SCORERS, "g1": {**SCORERS["g1"], "resolution": resolution}}
                return ns
        install(self, Ep())

    def test_a_scorers_resolution_may_not_exceed_a_tenth_of_the_margin_it_serves(self):
        self.with_resolution(0.005)                                             # margin 0.05: exactly one tenth
        self.assertTrue(self.state.register(self.pid, self.reg())["hash"])
        self.with_resolution(0.0051)
        p = self.refused(lambda: self.state.register(self.pid, self.reg()))
        self.assertIn("resolution", p.message)
        self.assertEqual(guards.RESOLUTION_SHARE, 0.1)

    def small_project(self):
        from gatedtrain.canonical import sha256_bytes
        from test_an_guard_clauses import clustered_rows
        from test_an_keeper_intake import project_id
        raw = clustered_rows(60, clusters=60, prefix="small")
        pid = project_id("small")
        self.state.open_project(pid)
        self.state.intake(pid, raw, sha256_bytes(raw), accept_inconclusive=True)
        self.small_sealed = self.state._taken_in(pid)[0]["sealed_id"]
        confirm_clauses(self.state, pid, clause_rows(("g1",), self.margins), n=len(self.state._items(self.small_sealed)))
        return pid

    def reg_for(self, pid):
        reg = self.reg()
        reg["eval_distribution"] = {**reg["eval_distribution"], "item_set_hash": self.small_sealed}
        reg["bootstrap"] = {**reg["bootstrap"], "seed": guards.bootstrap_seed(self.small_sealed)}
        return reg

    def fresh_project(self):
        from gatedtrain.canonical import sha256_bytes
        from test_an_keeper_intake import project_id
        pid = project_id("fresh")
        self.state.open_project(pid)
        self.state.intake(pid, self.raw, sha256_bytes(self.raw))
        return pid


class DriverSideTest(unittest.TestCase):
    def setUp(self):
        from test_an_guard_scoring import EP
        from test_an_sampler_kinds import install
        install(self, EP())

    def test_accept_inconclusive_is_a_bool_for_guard_projects_only(self):
        specs = [{"name": "intelligibility"}]
        self.assertFalse(trust_stages.accept_inconclusive_of({}, specs))
        self.assertTrue(trust_stages.accept_inconclusive_of({"accept_inconclusive": True}, specs))
        self.assertFalse(trust_stages.accept_inconclusive_of({"accept_inconclusive": False}, specs))
        for bad, sp in (("yes", specs), (1, specs), (True, []), (False, [])):
            with self.subTest(value=bad, guards=bool(sp)), self.assertRaises(Refused) as cm:
                trust_stages.accept_inconclusive_of({"accept_inconclusive": bad}, sp)
            self.assertEqual(cm.exception.problems[0].rule, "AN-41")

    def test_the_keeper_client_sends_the_flag_only_when_it_is_true(self):
        from gatedtrain.ainative.keeper_trust import KeeperTrust
        sent = []

        class Stub(KeeperTrust):
            def __init__(self):
                pass

            def _call(self, op, args=None):
                sent.append((op, args))
                raise RuntimeError("stop")
        for kw in ({}, {"accept_inconclusive": True}):
            with self.assertRaises(RuntimeError):
                Stub().register({"x": 1}, **kw)
        self.assertEqual(sent, [("register", {"registration": {"x": 1}}),
                                ("register", {"registration": {"x": 1}, "accept_inconclusive": True})])


class DesignEffectTest(unittest.TestCase):
    """The pack declares the design effect of its clustered items (`cluster_design_effect`); the plan uses it."""

    def install(self, **attrs):
        from test_an_guard_scoring import EP
        from test_an_sampler_kinds import install

        class Ep(EP):
            def load(self):
                ns = super().load()
                for k, v in attrs.items():
                    setattr(ns, k, v)
                return ns
        install(self, Ep())

    def test_a_declared_design_effect_is_read_and_checked(self):
        self.install(cluster_design_effect=1.5)
        self.assertEqual(trust_stages.scenario_guard_declarations()["guardpack"]["design_effect"], 1.5)
        for bad in (0.5, "x", True, 1000.0, float("nan")):
            with self.subTest(bad=bad):
                self.install(cluster_design_effect=bad)
                with self.assertRaises(Refused) as cm:
                    trust_stages.scenario_guard_declarations()
                self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.install(cluster_design_effect=1.5, cluster_key=None)               # only a clustered set has one
        with self.assertRaises(Refused):
            trust_stages.scenario_guard_declarations()

    def test_the_plan_uses_it(self):
        rows = [("superiority", "superiority", "sup", 0.05), ("guard", "intelligibility", "g1", 0.05)]
        self.install()
        plain = trust_stages.clause_plan(rows, 400, "guardpack")
        self.install(cluster_design_effect=2.0)
        worse = trust_stages.clause_plan(rows, 400, "guardpack")
        self.assertLess(worse["joint_power"][0], plain["joint_power"][0])
        self.assertEqual(worse["clauses"][0]["design_effect"], 2.0)


class StudentizedPlanTest(unittest.TestCase):
    """`guards.plan` plans with the same interval: the bound's critical value is a t quantile on a share of the
    clusters' degrees of freedom, fitted to the simulation (STUDENTIZED_DF_SHARE)."""

    SIM_G30_GUARD = (0.892, 0.818, 0.730)      # simulated through the gate, 30 clusters, guard at 0
    SIM_G30_SUP = (0.624, 0.498, 0.388)        # superiority at its planned gain (design effect applied)
    GUARD = {"name": "g", "role": "guard", "type": "non_inferiority", "margin": 0.01, "planning_effect": 0.0,
             "sigma": 0.0493, "design_effect": 1.506}
    SUP = {"name": "superiority", "role": "superiority", "type": "superiority", "margin": 0.0, "planning_effect": 0.02,
           "sigma": 0.14, "design_effect": 1.506}

    def test_the_plan_matches_the_simulated_power_of_the_studentized_interval(self):
        p = guards.plan([self.SUP, self.GUARD], 450)
        self.assertEqual(p["clusters"], guards.MIN_CLUSTERS)
        for got, want in zip(p["clauses"][1]["power"], self.SIM_G30_GUARD):
            self.assertAlmostEqual(got, want, delta=0.02)
        for got, want in zip(p["clauses"][0]["power"], self.SIM_G30_SUP):
            self.assertAlmostEqual(got, want, delta=0.03)

    def test_more_clusters_plan_more_power(self):
        few = guards.plan([self.SUP, self.GUARD], 450, clusters=30)["joint_power"][2]
        many = guards.plan([self.SUP, self.GUARD], 450, clusters=100)["joint_power"][2]
        self.assertGreater(many, few)

    def test_the_plan_is_lower_than_the_normal_approximation_it_replaces(self):
        from scipy.stats import norm
        p = guards.plan([self.SUP, self.GUARD], 450)
        se = 0.0493 * math.sqrt(1.506 / 450)
        normal = float(norm.cdf(0.01 / se - norm.ppf(1 - guards.attempt_alphas()[2])))
        self.assertLess(p["clauses"][1]["power"][2], normal - 0.03)


if __name__ == "__main__":
    unittest.main()
