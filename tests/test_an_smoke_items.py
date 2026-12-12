"""Design 05 §18.13.4 (Items a scorer cannot score): a pack's scorers are total on the pack's smoke items, which the keeper
scores with every scorer of a clause before it grants an attempt, so a scorer defect costs no alpha.

Design 05 §18.13.4: the pack declares `smoke_items`: a list of `{prediction, label}` pairs of its own (never
sealed items; one to `MAX_SMOKE_ITEMS`), checked and frozen when the packs load. A scorer is total on them when it takes each
label, returns a finite value inside its range and does not raise. The keeper refuses a registration of the `clauses` form
whose pack declares none, and `register` and `evaluate` refuse, before any grant, a scorer that is not total on them.
"""

from __future__ import annotations

import math
import unittest

from _keeper import skip_unless_linux

from test_an_guard_scoring import BASE, CALLS, EP, GOOD, SMOKE, Scoring
from test_an_sampler_kinds import _EP, install
from gatedtrain.ainative import guards, scorers, trust_stages
from gatedtrain.errors import Refused

OK = {"prediction": "x", "label": "x"}


class ReadSmokeItemsTest(unittest.TestCase):
    def test_a_valid_list_is_read_as_independent_copies(self):
        got = guards.read_smoke_items("guardpack", [OK, {"prediction": {"a": [1, 2.5]}, "label": None}])
        self.assertEqual(len(got), 2)
        self.assertEqual(got[1]["prediction"], {"a": [1, 2.5]})

    def test_malformed_declarations_are_refused_without_echoing_them(self):
        bad = [[], "x", {}, [OK] * (guards.MAX_SMOKE_ITEMS + 1), [{"prediction": "x"}], [{"label": "x"}],
               [{**OK, "extra": 1}], ["x"], [{"prediction": {1, 2}, "label": "x"}],
               [{"prediction": float("nan"), "label": "x"}], [{"prediction": object(), "label": "x"}]]
        for b in bad:
            with self.subTest(bad=repr(b)[:40]):
                with self.assertRaises(Refused) as cm:
                    guards.read_smoke_items("guardpack", b)
                self.assertEqual(cm.exception.problems[0].rule, "AN-41")

    def test_the_limit_is_a_named_constant(self):
        self.assertEqual(guards.MAX_SMOKE_ITEMS, 100)
        self.assertEqual(len(guards.read_smoke_items("p", [OK] * 100)), 100)


class SmokeProblemTest(unittest.TestCase):
    def check(self, fn, items=(OK,), label_ok=lambda label: True, rng=(0.0, 1.0)):
        return guards.smoke_problem("s", fn, label_ok, rng, list(items))

    def test_a_total_scorer_passes(self):
        self.assertIsNone(self.check(lambda p, l: 1.0))

    def test_each_defect_is_a_problem_that_names_the_item_and_never_a_value(self):
        def boom(p, l):
            raise ValueError("secret-label")
        cases = {"raises": boom, "nan": lambda p, l: math.nan, "inf": lambda p, l: math.inf, "below": lambda p, l: -0.1,
                 "above": lambda p, l: 1.1, "text": lambda p, l: "1", "bool": lambda p, l: True}
        for name, fn in cases.items():
            with self.subTest(name):
                problem = self.check(fn, [OK, {"prediction": "q", "label": "secret-label"}])
                self.assertIsInstance(problem, str)
                self.assertIn("smoke item", problem)
                self.assertNotIn("secret-label", problem)

    def test_a_label_the_scorer_does_not_take_is_a_problem(self):
        self.assertIn("label", self.check(lambda p, l: 1.0, label_ok=lambda label: False))
        def raises(label):
            raise RuntimeError("x")
        self.assertIn("label", self.check(lambda p, l: 1.0, label_ok=raises))

    def test_the_scorer_gets_copies(self):
        item = {"prediction": ["a"], "label": ["b"]}
        def mutate(p, l):
            p.append("z")
            return 1.0
        items = guards.read_smoke_items("p", [item])
        self.check(mutate, items)
        self.check(mutate, items)
        self.assertEqual(items[0]["prediction"], ["a"])


class SnapshotTest(unittest.TestCase):
    def test_the_snapshot_holds_the_pack_items_by_pack_name(self):
        install(self, EP())
        self.assertEqual(len(trust_stages.scenario_smoke_items()["guardpack"]), len(SMOKE))

    def test_a_pack_with_a_bad_declaration_is_refused_when_it_loads(self):
        install(self, _EP("guardpack", None, smoke_items=[{"prediction": "x"}]))
        with self.assertRaises(Refused):
            trust_stages.scenario_smoke_items()

    def test_a_pack_without_the_attribute_has_none(self):
        install(self, _EP("guardpack", None))
        self.assertNotIn("guardpack", trust_stages.scenario_smoke_items())


def pack_with_smoke(items):
    class Ep(EP):
        def load(self):
            ns = super().load()
            if items is None:
                del ns.smoke_items
            else:
                ns.smoke_items = items
            return ns
    return Ep()


@skip_unless_linux
class KeeperTest(Scoring):
    def test_a_pack_that_declares_no_smoke_items_cannot_register_the_clauses_form(self):
        install(self, pack_with_smoke(None))
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, self.reg())
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-41")
        self.assertIn("smoke_items", p.message + p.fix)

    def test_register_refuses_a_scorer_that_is_not_total_on_the_smoke_items(self):
        install(self, pack_with_smoke([{"prediction": "wild", "label": "x"}]))       # the guard scorer returns NaN on `wild`
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, self.reg())
        self.assertIn("smoke item", cm.exception.problems[0].message)

    def test_evaluate_refuses_before_the_grant_so_no_alpha_is_spent(self):
        h = self.state.register(self.pid, self.reg())["hash"]
        install(self, pack_with_smoke([{"prediction": "boom", "label": "x"}]))      # the pack changed after the registration
        from test_an_guard_scoring import arm
        with self.assertRaises(Refused) as cm:
            self.state.evaluate(self.pid, h, arm(BASE), arm(GOOD))
        self.assertIn("smoke item", cm.exception.problems[0].message)
        self.assertEqual(self.state._attempts(self.sealed), [])          # nothing granted, nothing spent
        self.assertEqual(CALLS, [])                                      # and no sealed item was generated

    def test_a_total_scorer_set_registers_and_runs(self):
        _, att, g = self.run_attempt(GOOD)
        self.assertEqual(g["summary"]["record"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
