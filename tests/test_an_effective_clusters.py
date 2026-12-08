"""AN-41: a registration with guards is refused when the effective number of clusters
G_eff = (sum m)^2 / sum m^2 of the sealed set is below 25 (`guards.MIN_EFFECTIVE_CLUSTERS`), on top of the count rule
(`MIN_CLUSTERS` 30). With uneven cluster sizes the studentized interval is liberal (1.3 to 3.1 times alpha_j measured with
G_eff 8 to 15); with G_eff of 25 or more it is at about alpha_j (simulated through the gate).

The refusal is count-free: it names the rule and the threshold, never a number taken from the sealed set (not the clusters'
count, G_eff, a cluster's size or share), and it is a property of the whole set, so the same set always gives the same
answer. What it adds to the existing `MIN_CLUSTERS` refusal (which states the clusters' count) is one bit about the sizes.
"""

from __future__ import annotations

import re
import unittest

from _keeper import skip_unless_linux

from test_an_guard_clauses import confirm_clauses, clause_rows
from test_an_guard_scoring import Scoring
from test_an_keeper_intake import project_id
from gatedtrain.ainative import guards
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused


def rows(sizes: list[int], prefix: str) -> bytes:
    out, i = [], 0
    for c, m in enumerate(sizes):
        for _ in range(m):
            out.append(canonical_json({"input": {"id": f"{prefix}-{i}", "spk": f"s{c}"}, "label": "x"}) + b"\n")
            i += 1
    return b"".join(out)


class EffectiveClustersTest(unittest.TestCase):
    def test_the_formula(self):
        self.assertEqual(guards.effective_clusters([10] * 30), 30.0)
        self.assertEqual(guards.effective_clusters([1, 1]), 2.0)
        self.assertAlmostEqual(guards.effective_clusters([3, 1]), 16 / 10)
        self.assertAlmostEqual(guards.effective_clusters([100] + [1] * 99), 199 ** 2 / (10000 + 99))
        self.assertEqual(guards.effective_clusters([]), 0.0)

    def test_it_is_at_most_the_count_and_scale_free(self):
        sizes = [5, 9, 1, 30, 2]
        self.assertLessEqual(guards.effective_clusters(sizes), len(sizes))
        self.assertAlmostEqual(guards.effective_clusters(sizes), guards.effective_clusters([x * 7 for x in sizes]))

    def test_the_constants(self):
        self.assertEqual((guards.MIN_CLUSTERS, guards.MIN_EFFECTIVE_CLUSTERS), (30, 25))
        self.assertLessEqual(guards.MIN_EFFECTIVE_CLUSTERS, guards.MIN_CLUSTERS)


@skip_unless_linux
class RegisterRefusalTest(Scoring):
    """The keeper's check at `register`, on the sealed set it holds."""

    def sealed_project(self, name: str, sizes: list[int]):
        raw = rows(sizes, name)
        pid = project_id(name)
        self.state.open_project(pid)
        sealed = self.state.intake(pid, raw, sha256_bytes(raw), accept_inconclusive=True)["sealed_id"]
        confirm_clauses(self.state, pid, clause_rows(("g1",), self.margins))
        items = self.state._items(sealed)
        counts: dict = {}
        for it in items:
            counts[it["input"]["spk"]] = counts.get(it["input"]["spk"], 0) + 1
        reg = self.reg()
        reg["eval_distribution"] = {**reg["eval_distribution"], "item_set_hash": sealed}
        reg["bootstrap"] = {**reg["bootstrap"], "seed": guards.bootstrap_seed(sealed)}
        return pid, reg, sorted(counts.values())

    def refusal(self, pid, reg):
        before = self.state.alpha(pid)
        with self.assertRaises(Refused) as cm:
            self.state.register(pid, reg)
        self.assertEqual(self.state.alpha(pid), before)
        return cm.exception.problems[0]

    def test_an_even_set_is_accepted(self):
        pid, reg, counts = self.sealed_project("even", [60] * 40)
        self.assertGreaterEqual(guards.effective_clusters(counts), guards.MIN_EFFECTIVE_CLUSTERS)
        self.assertTrue(self.state.register(pid, reg)["hash"])

    def test_a_set_with_enough_clusters_but_a_few_giants_is_refused(self):
        pid, reg, counts = self.sealed_project("giants", [800, 800, 800] + [40] * 37)
        self.assertGreaterEqual(len(counts), guards.MIN_CLUSTERS)                 # the count rule alone passes it
        self.assertLess(guards.effective_clusters(counts), guards.MIN_EFFECTIVE_CLUSTERS)
        p = self.refusal(pid, reg)
        self.assertEqual((p.rule, p.field), ("AN-41", "registration.clauses[0].cluster_key"))
        self.assertIn("effective", p.message)

    def test_an_uneven_set_just_above_the_threshold_is_accepted(self):
        pid, reg, counts = self.sealed_project("lumpy", [150, 120, 100] + [40] * 45)
        geff = guards.effective_clusters(counts)
        self.assertTrue(guards.MIN_EFFECTIVE_CLUSTERS <= geff < 40, geff)
        self.assertTrue(self.state.register(pid, reg)["hash"])

    def test_too_few_clusters_is_still_the_count_refusal(self):
        pid, reg, counts = self.sealed_project("few", [60] * (guards.MIN_CLUSTERS - 1))
        p = self.refusal(pid, reg)
        self.assertIn("clusters", p.message)
        self.assertNotIn("effective", p.message)

    def test_the_refusal_is_count_free_and_the_same_for_every_such_set(self):
        """It reveals one bit about the whole set and no number taken from it: the two sets differ in every count
        (clusters, sizes, G_eff) and give the same problem, byte for byte, with only the constants as numbers."""
        a_pid, a_reg, a_counts = self.sealed_project("rA", [800, 800, 800] + [40] * 37)
        b_pid, b_reg, b_counts = self.sealed_project("rB", [1500, 600] + [30] * 44)
        a, b = self.refusal(a_pid, a_reg), self.refusal(b_pid, b_reg)
        self.assertNotEqual((len(a_counts), max(a_counts)), (len(b_counts), max(b_counts)))
        self.assertEqual((a.rule, a.field, a.message, a.fix), (b.rule, b.field, b.message, b.fix))
        numbers = set(re.findall(r"\d+(?:\.\d+)?", a.message + " " + a.fix))
        self.assertLessEqual(numbers, {str(guards.MIN_EFFECTIVE_CLUSTERS), str(guards.MIN_CLUSTERS)})
        for sealed_number in (len(a_counts), max(a_counts), round(guards.effective_clusters(a_counts))):
            if sealed_number not in (guards.MIN_EFFECTIVE_CLUSTERS, guards.MIN_CLUSTERS):
                self.assertNotIn(str(sealed_number), numbers)

    def test_the_answer_does_not_depend_on_the_registration_sent(self):
        """Nothing the agent sends moves the bit (it is the sealed set's property): the same refusal for another margin."""
        pid, reg, _ = self.sealed_project("g3", [800, 800, 800] + [40] * 37)
        first = self.refusal(pid, reg)
        reg2 = self.reg()
        reg2["eval_distribution"] = reg["eval_distribution"]
        reg2["bootstrap"] = reg["bootstrap"]
        self.assertEqual(self.refusal(pid, reg2).message, first.message)


if __name__ == "__main__":
    unittest.main()
