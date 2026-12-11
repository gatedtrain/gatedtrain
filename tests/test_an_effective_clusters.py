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
class SealedHelpers(Scoring):
    """Helpers: a project on a sealed set of given cluster sizes, and the problem a refused registration gives (no tests)."""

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


@skip_unless_linux
class RegisterRefusalTest(SealedHelpers):
    """The keeper's check at `register`, on the sealed set it holds."""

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

    def test_too_few_clusters_is_refused_with_the_one_text(self):
        pid, reg, counts = self.sealed_project("few", [60] * (guards.MIN_CLUSTERS - 1))
        p = self.refusal(pid, reg)
        self.assertEqual(p.message, guards.CLUSTER_STRUCTURE_MESSAGE)
        self.assertNotIn(str(len(counts)), re.findall(r"\d+", p.message + p.fix))     # no count taken from the set

    def test_the_refusal_is_count_free_and_the_same_for_every_such_set(self):
        """It reveals one bit about the whole set and no number taken from it: the two sets differ in every count
        (clusters, sizes, G_eff) and give the same problem, byte for byte, with only the constants as numbers."""
        a_pid, a_reg, a_counts = self.sealed_project("rA", [800, 800, 800] + [40] * 37)
        b_pid, b_reg, b_counts = self.sealed_project("rB", [1500, 600] + [30] * 44)
        a, b = self.refusal(a_pid, a_reg), self.refusal(b_pid, b_reg)
        self.assertNotEqual((len(a_counts), max(a_counts)), (len(b_counts), max(b_counts)))
        self.assertEqual((a.rule, a.field, a.message, a.fix), (b.rule, b.field, b.message, b.fix))
        numbers = set(re.findall(r"\d+(?:\.\d+)?", a.message + " " + a.fix))
        constants = {str(guards.MIN_EFFECTIVE_CLUSTERS), str(guards.MIN_CLUSTERS), f"{guards.MAX_CLUSTER_SHARE * 100:g}"}
        self.assertLessEqual(numbers, constants)
        for sealed_number in (len(a_counts), max(a_counts), round(guards.effective_clusters(a_counts))):
            if str(sealed_number) not in constants:
                self.assertNotIn(str(sealed_number), numbers)

    def test_the_answer_does_not_depend_on_the_registration_sent(self):
        """Nothing the agent sends moves the bit (it is the sealed set's property): the same refusal for another margin."""
        pid, reg, _ = self.sealed_project("g3", [800, 800, 800] + [40] * 37)
        first = self.refusal(pid, reg)
        reg2 = self.reg()
        reg2["eval_distribution"] = reg["eval_distribution"]
        reg2["bootstrap"] = reg["bootstrap"]
        self.assertEqual(self.refusal(pid, reg2).message, first.message)


@skip_unless_linux
class OneTextTest(SealedHelpers):
    """Design revision 35 (05 §18.13.4, "What the refusals reveal"): the three refusals of the cluster rule (fewer than
    `min_clusters` clusters, fewer than `MIN_EFFECTIVE_CLUSTERS` effective clusters, a largest cluster above
    `MAX_CLUSTER_SHARE`) are one refusal with one text for every set that fails any of them: it states the three constants and
    nothing taken from the sealed set, neither a count, G, G_eff, a share nor which rule failed."""

    SETS = {"count": [60] * (guards.MIN_CLUSTERS - 1),
            "effective": [800, 800, 800] + [40] * 37,
            "share": [100] + [10] * 60 + [20] * 4}

    def test_each_cause_gives_the_same_problem_byte_for_byte(self):
        problems = {}
        for cause, sizes in self.SETS.items():
            pid, reg, counts = self.sealed_project(cause, sizes)
            problems[cause] = self.refusal(pid, reg)
        first = problems["count"]
        for cause, p in problems.items():
            self.assertEqual((p.rule, p.field, p.message, p.fix), (first.rule, first.field, first.message, first.fix), cause)
        self.assertEqual(first.message, guards.CLUSTER_STRUCTURE_MESSAGE)
        self.assertEqual(first.fix, guards.CLUSTER_STRUCTURE_FIX)

    def test_the_text_states_the_three_constants_and_no_other_number(self):
        text = guards.CLUSTER_STRUCTURE_MESSAGE + " " + guards.CLUSTER_STRUCTURE_FIX
        numbers = set(re.findall(r"\d+(?:\.\d+)?", text))
        self.assertEqual(numbers, {str(guards.MIN_CLUSTERS), str(guards.MIN_EFFECTIVE_CLUSTERS),
                                   f"{guards.MAX_CLUSTER_SHARE * 100:g}"})
        for word in ("clusters", "effective", "share"):
            self.assertIn(word, text)

    def test_the_effective_number_alone_refuses_a_set_that_passes_the_count_and_the_cap(self):
        """With the cap in place the `effective` set above also breaks the cap, so deleting the G_eff rule passed
        every test. This sealed set (three clusters at about 11% each and many small ones) is refused by the G_eff rule only."""
        pid, reg, counts = self.sealed_project("geffonly", [100] * 4 + [14] * 44)
        self.assertGreaterEqual(len(counts), guards.MIN_CLUSTERS)                       # the count rule passes it
        self.assertLessEqual(guards.max_cluster_share(counts), guards.MAX_CLUSTER_SHARE)  # and so does the cap
        self.assertLess(guards.effective_clusters(counts), guards.MIN_EFFECTIVE_CLUSTERS)
        self.assertEqual(self.refusal(pid, reg).message, guards.CLUSTER_STRUCTURE_MESSAGE)

    def test_the_sets_really_fail_the_cause_they_stand_for(self):
        """Guard against a set that fails another rule than its name says (the three would then not be tested)."""
        counts = {k: sorted(v) for k, v in self.SETS.items()}
        self.assertLess(len(counts["count"]), guards.MIN_CLUSTERS)
        self.assertGreaterEqual(len(counts["effective"]), guards.MIN_CLUSTERS)
        self.assertLess(guards.effective_clusters(counts["effective"]), guards.MIN_EFFECTIVE_CLUSTERS)
        self.assertGreaterEqual(len(counts["share"]), guards.MIN_CLUSTERS)
        self.assertGreaterEqual(guards.effective_clusters(counts["share"]), guards.MIN_EFFECTIVE_CLUSTERS)
        self.assertGreater(guards.max_cluster_share(counts["share"]), guards.MAX_CLUSTER_SHARE)


class ClusterShareTest(unittest.TestCase):
    """AN-41: no cluster of the sealed set may hold more than `guards.MAX_CLUSTER_SHARE` of the
    items. The G_eff floor leaves sets in which one cluster holds 12% or more of the items, where the studentized interval is
    still liberal (about 1.3 times alpha_j for the guard); the cap was chosen from a simulation of the gate.
    """

    def test_the_share_of_the_largest_cluster(self):
        self.assertEqual(guards.max_cluster_share([10, 10, 10, 10]), 0.25)
        self.assertAlmostEqual(guards.max_cluster_share([30, 5, 5]), 0.75)
        self.assertEqual(guards.max_cluster_share([]), 0.0)
        self.assertEqual(guards.max_cluster_share([7]), 1.0)

    def test_the_constant_is_a_share_that_the_other_rules_allow(self):
        self.assertTrue(1.0 / guards.MIN_CLUSTERS < guards.MAX_CLUSTER_SHARE < 0.5)
        # a set at the cap with the rest even can still meet the effective-cluster floor, so the cap is not vacuous
        rest = (1 - guards.MAX_CLUSTER_SHARE)
        self.assertGreater(1 / (guards.MAX_CLUSTER_SHARE ** 2 + rest ** 2 / 60), guards.MIN_EFFECTIVE_CLUSTERS)


@skip_unless_linux
class ShareRefusalTest(SealedHelpers):
    """The keeper's check at `register` on the sealed set it holds: after the count rule and the effective-cluster rule."""

    def big_cluster_sizes(self, share: float, others: int = 80, per_other: int = 20) -> list[int]:
        """A set in which one cluster holds `share` of the rows and the rest are even: enough clusters, G_eff far above 25."""
        total = others * per_other
        return [round(share * total / (1 - share))] + [per_other] * others

    def sealed_share(self, counts):
        return guards.max_cluster_share(counts)

    def test_a_set_whose_largest_cluster_is_over_the_cap_is_refused_although_the_other_rules_pass_it(self):
        pid, reg, counts = self.sealed_project("big", self.big_cluster_sizes(guards.MAX_CLUSTER_SHARE + 0.04, 100, 15))
        self.assertGreaterEqual(len(counts), guards.MIN_CLUSTERS)
        self.assertGreaterEqual(guards.effective_clusters(counts), guards.MIN_EFFECTIVE_CLUSTERS)
        self.assertGreater(self.sealed_share(counts), guards.MAX_CLUSTER_SHARE)
        p = self.refusal(pid, reg)
        self.assertEqual((p.rule, p.field), ("AN-41", "registration.clauses[0].cluster_key"))
        self.assertIn("share", p.message)

    def test_a_set_under_the_cap_is_accepted(self):
        pid, reg, counts = self.sealed_project("fits", self.big_cluster_sizes(guards.MAX_CLUSTER_SHARE - 0.05))
        self.assertLessEqual(self.sealed_share(counts), guards.MAX_CLUSTER_SHARE)
        self.assertTrue(self.state.register(pid, reg)["hash"])

    def test_the_refusal_is_count_free_and_one_text_for_every_such_set(self):
        a_pid, a_reg, a_counts = self.sealed_project("sA", self.big_cluster_sizes(guards.MAX_CLUSTER_SHARE + 0.04, 100, 15))
        b_pid, b_reg, b_counts = self.sealed_project("sB", self.big_cluster_sizes(guards.MAX_CLUSTER_SHARE + 0.035, 90, 20))
        a, b = self.refusal(a_pid, a_reg), self.refusal(b_pid, b_reg)
        self.assertNotEqual(max(a_counts), max(b_counts))
        self.assertEqual((a.rule, a.field, a.message, a.fix), (b.rule, b.field, b.message, b.fix))
        numbers = set(re.findall(r"\d+(?:\.\d+)?", a.message + " " + a.fix))
        allowed = {f"{guards.MAX_CLUSTER_SHARE * 100:g}", str(guards.MIN_EFFECTIVE_CLUSTERS), str(guards.MIN_CLUSTERS)}
        self.assertLessEqual(numbers, allowed)
        for sealed_number in (len(a_counts), max(a_counts), round(self.sealed_share(a_counts) * 100)):
            self.assertNotIn(str(sealed_number), numbers - allowed)

    def test_a_set_that_fails_more_than_one_rule_gets_the_same_one_text(self):
        pid, reg, counts = self.sealed_project("both", [800, 800, 800] + [40] * 37)
        self.assertGreater(self.sealed_share(counts), guards.MAX_CLUSTER_SHARE)
        self.assertEqual(self.refusal(pid, reg).message, guards.CLUSTER_STRUCTURE_MESSAGE)


if __name__ == "__main__":
    unittest.main()
