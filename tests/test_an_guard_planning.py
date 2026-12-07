"""AN-41 (design 05 §18.13.4), step 5: planning. For each clause the planned power and the smallest margin the
set can certify at the registered power, the joint planned power as the product (exact for independent clauses, possibly
too high for negatively associated ones), a guard's power at a true difference of 0 and of minus half its margin, the
joint power of the second and third attempts (tested at alpha_j below the planning alpha), and `conclusive_expected`.
"""

from __future__ import annotations

import math
import unittest

from gatedtrain.ainative import alpha_investing as ai, guards, sealed_eval
from gatedtrain.ainative.keeper import texts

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

    def test_the_reviews_three_attempt_table_is_reproduced(self):
        p = self.plan()
        sup, guard = p["clauses"]
        for got, want in zip(sup["power"], (0.85, 0.78, 0.69)):
            self.assertAlmostEqual(got, want, delta=0.01)
        for got, want in zip(guard["power"], (0.94, 0.89, 0.84)):
            self.assertAlmostEqual(got, want, delta=0.01)
        for got, want in zip(p["joint_power"], (0.80, 0.69, 0.58)):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_a_guards_power_at_zero_and_at_minus_half_its_margin_and_its_certifiable_margin(self):
        guard = self.plan()["clauses"][1]
        self.assertAlmostEqual(guard["power_at_zero"], 0.94, delta=0.01)
        self.assertLess(guard["power_at_half_margin_loss"], guard["power_at_zero"])
        self.assertGreater(guard["power_at_half_margin_loss"], 0.2)
        # at the per-clause power 0.894 (0.0080 is at the whole conjunction's 0.8, which sizes no clause)
        self.assertAlmostEqual(guard["certifiable_margin"], 0.0092, delta=0.0003)
        self.assertLess(guard["certifiable_margin"], 0.01)                           # the margin is within reach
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

    def test_a_set_too_small_says_so(self):
        text = texts.planning_sentence(guards.plan([SUP, GUARD], 50))
        self.assertIn("too small", text)
        self.assertNotIn("too small", texts.planning_sentence(guards.plan([SUP, GUARD], 100000)))

    def test_the_sentence_is_a_function_of_the_plan(self):
        a = texts.planning_sentence(guards.plan([SUP, GUARD], 450))
        self.assertEqual(a, texts.planning_sentence(guards.plan([SUP, GUARD], 450)))
        self.assertNotEqual(a, texts.planning_sentence(guards.plan([SUP, GUARD], 451)))


if __name__ == "__main__":
    unittest.main()
