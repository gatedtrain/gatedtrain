"""Design 05 §18.13.4: the report states the number of clusters and the effective number of clusters of the guard clauses.

The gate's result of a studentized clause carries `n_effective_clusters` (the formula of `gates.effective_clusters` on the
paired items' cluster sizes, the number the clause's achieved power uses); a clause record carries it into the report, and a
clause line states it next to the number of clusters. A clause of the library's default interval has no such field.
"""

from __future__ import annotations

import unittest

from test_an_studentized import clause, run, small

from gatedtrain import gates
from gatedtrain.ainative import guards, report4


class GateResultTest(unittest.TestCase):
    def test_a_studentized_clause_states_the_effective_number_of_the_paired_items_clusters(self):
        diffs, labels = small()
        out = run(clause(), diffs, labels)
        sizes = [labels.count(x) for x in sorted(set(labels))]
        self.assertEqual(out["n_clusters"], 12)
        self.assertAlmostEqual(out["n_effective_clusters"], gates.effective_clusters(sizes))
        self.assertAlmostEqual(out["n_effective_clusters"], 12.0)          # equal sizes: G_eff = G

    def test_uneven_clusters_lower_it(self):
        diffs, labels = small()
        labels = ["s0"] * 60 + [f"s{1 + i % 11}" for i in range(60)]
        out = run(clause(), diffs, labels)
        self.assertLess(out["n_effective_clusters"], out["n_clusters"])

    def test_a_clause_of_the_default_interval_has_no_such_field(self):
        diffs, labels = small()
        self.assertNotIn("n_effective_clusters", run(clause(variant=None), diffs, labels))


class ReportTest(unittest.TestCase):
    RES = {"status": "PASS", "delta_hat_natural": 0.2, "ci_lower_natural": 0.1, "ci_upper_natural": 0.3, "ci_level": 0.9,
           "alpha": 0.02, "n_clusters": 38, "n_effective_clusters": 31.4, "achieved_power": 0.9, "sd_diff": 0.1,
           "design_effect": 1.2}

    def test_the_clause_record_carries_it(self):
        row = report4.clause_record("a", "guard", "s", "u", 0.1, self.RES, {"planning_sd": 0.1, "power": [0.9]}, None, True)
        self.assertEqual(row["n_effective_clusters"], 31.4)
        res = {k: v for k, v in self.RES.items() if k != "n_effective_clusters"}
        self.assertNotIn("n_effective_clusters",
                         report4.clause_record("a", "guard", "s", "u", 0.1, res, {"planning_sd": 0.1, "power": [0.9]}, None, True))

    def test_the_clause_line_states_it_beside_the_number_of_clusters(self):
        from test_an_guard_planning import GUARD as G, SUP as S
        row = {"name": "a", "role": "guard", "scorer": "s", "unit": "u", "margin": 0.1, "status": "PASS", "effect": 0.2,
               "ci_lower": 0.1, "ci_upper": 0.3, "ci_level": 0.9, "alpha": 0.02, "n_clusters": 38,
               "n_effective_clusters": 31.4, "planned_power": 0.9, "achieved_power": 0.9, "planning_sd": 0.1,
               "observed_sd": 0.1, "design_effect": 1.2, "continuous": True}
        report = {"guard_clauses": {"clauses": [row], "cluster_key": "spk", "min_clusters": 30,
                                    "planning": guards.plan([S, G], 450)}}
        line = [x for x in report4.clause_lines(report) if x.startswith("- a ")][0]
        self.assertIn("(38 clusters, effective number 31.4)", line)
        del row["n_effective_clusters"]                       # a report written before this field: the old line
        line = [x for x in report4.clause_lines(report) if x.startswith("- a ")][0]
        self.assertIn("(38 clusters)", line)


if __name__ == "__main__":
    unittest.main()
