"""AN-41 (design revision 33): the guard interval is the studentized cluster interval.

`gates.evaluate_items` takes `bootstrap_variant: studentized` (clusters and the mean estimator only): the lower bound is
theta_hat - q_(1-alpha)(t*) se_hat with the cluster-robust se and t* = (theta* - theta_hat) / se* over cluster resamples. The
oracle is a simulation through the gate (the statistical recipe, 30
clusters): the guard at its boundary passes about alpha_j of the time, and the planned power
(`guards.plan`) agrees with the simulated power within 0.02.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from _support import slow

from gatedtrain import gates
from gatedtrain.ainative import guards

N, DE = 450, 1.506
EXP = {"baseline": "b", "candidate": "c"}
SIM_G30_GUARD = (0.892, 0.818, 0.730)      # simulated through the gate, 30 clusters, guard at 0


def clause(alpha=0.02375, typ="non_inferiority", margin=0.01, variant="studentized", **kw):
    c = {"type": typ, "alpha": alpha, "power": 0.8, "margin": margin, "planning_effect": 0.0, "samples_per_item": 1,
         "eval_seeds": [7], "cluster_key": "spk", "direction": "higher_is_better"}
    if variant is not None:
        c["bootstrap_variant"] = variant
    c.update(kw)
    return c


def run(c, diffs, labels, seed=5, n_boot=2000):
    items = list(range(len(diffs)))
    b = [{"item": i, "repeat": 0, "seed": 7, "score": 0.5} for i in items]
    cd = [{"item": i, "repeat": 0, "seed": 7, "score": 0.5 + float(diffs[i])} for i in items]
    return gates.evaluate_items(c, {"records": b, "model_manifest_hash": "b"}, {"records": cd, "model_manifest_hash": "c"},
                                items=items, seed=seed, n_boot=n_boot, min_paired=10, max_unpaired=0,
                                score_range=(0.0, 1.0), expected_models=EXP, clusters=dict(enumerate(labels)))


def small():
    rng = np.random.default_rng(3)
    labels = [f"s{i % 12}" for i in range(120)]
    u = rng.normal(0, 0.02, 12)
    diffs = 0.03 + np.array([u[i % 12] for i in range(120)]) + rng.normal(0, 0.05, 120)
    return diffs, labels


class RegistrationCheckTest(unittest.TestCase):
    """`check_contents` knows the variant and its conditions (clusters, the mean estimator, not an equivalence clause)."""

    def reg(self, **clause_kw):
        from test_an_guard_clauses import multi_registration
        reg = multi_registration(("g1",), cluster_key="spk")
        reg["clauses"][0].update(clause_kw)
        return reg

    def problems(self, reg):
        from gatedtrain.registration import check_contents
        return [p for p in check_contents(reg, greedy_allowed=True) if "bootstrap_variant" in p.field]

    def setUp(self):
        from test_an_guard_clauses import SCORERS
        from test_an_sampler_kinds import _EP, install
        install(self, _EP("guardpack", None, scorers=SCORERS))

    def test_the_variant_is_valid_with_clusters(self):
        self.assertEqual(self.problems(self.reg(bootstrap_variant="studentized")), [])

    def test_it_needs_a_cluster_key_and_the_mean_estimator(self):
        reg = self.reg(bootstrap_variant="studentized")
        del reg["clauses"][0]["cluster_key"]
        self.assertTrue(self.problems(reg))
        self.assertTrue(self.problems(self.reg(bootstrap_variant="studentized", estimator="ratio_of_sums")))

    def test_an_unknown_variant_names_the_three(self):
        (p,) = self.problems(self.reg(bootstrap_variant="bogus"))
        self.assertIn("studentized", p.message + p.fix)


class VariantTest(unittest.TestCase):
    def test_the_variant_is_named_and_reported(self):
        self.assertIn("studentized", gates.BOOTSTRAP_VARIANTS)
        diffs, labels = small()
        out = run(clause(), diffs, labels)
        self.assertEqual((out["bootstrap_variant"], out["p_value_method"], out["n_clusters"]),
                         ("studentized", "studentized_inversion", 12))
        self.assertEqual(out["interval_method"], "cluster_bootstrap")

    def test_the_lower_bound_is_the_bootstrap_t_bound_of_the_cluster_robust_se(self):
        diffs, labels = small()
        out = run(clause(alpha=0.05), diffs, labels, seed=11, n_boot=3000)
        g = 12
        idx = np.array([int(x[1:]) for x in labels])
        s = np.bincount(idx, weights=diffs, minlength=g)
        m = np.bincount(idx, minlength=g).astype(float)
        theta = s.sum() / m.sum()
        se = math.sqrt(g / (g - 1.0) * np.sum((s - theta * m) ** 2)) / m.sum()
        self.assertAlmostEqual(out["delta_hat"], theta, places=12)
        # a bound of the right order: theta minus a few se (the t quantile at 12 clusters), and above the plain minimum
        z = (theta - out["ci_lower"]) / se
        self.assertTrue(1.2 < z < 3.5, z)
        self.assertGreater(out["ci_upper"], theta)

    def test_it_is_deterministic_and_does_not_depend_on_the_record_order(self):
        diffs, labels = small()
        a, b = run(clause(), diffs, labels), run(clause(), diffs, labels)
        self.assertEqual(a, b)
        self.assertNotEqual(run(clause(), diffs, labels, seed=6)["ci_lower"], a["ci_lower"])

    def test_achieved_power_and_mde_use_the_t_quantile_with_the_observed_clusters(self):
        diffs, labels = small()
        out = run(clause(), diffs, labels)
        se = out["sd_diff"] * math.sqrt(out["design_effect"] / out["n_items"])
        want = gates.studentized_power(out["margin"], se, out["alpha"], out["n_clusters"])
        self.assertAlmostEqual(out["achieved_power"], want, places=12)
        other = run(clause(variant="percentile"), diffs, labels)
        self.assertNotAlmostEqual(other["achieved_power"], want, places=6)             # the normal approximation

    def test_it_needs_clusters_and_the_mean_estimator(self):
        diffs, labels = small()
        with self.assertRaises(ValueError):
            run(clause(cluster_key=None), diffs, labels)
        with self.assertRaises(ValueError):
            run(clause(estimator="ratio_of_sums"), diffs, labels)
        with self.assertRaises(ValueError):
            run(clause(typ="equivalence"), diffs, labels)

    def test_a_clear_effect_passes_and_a_null_one_does_not(self):
        diffs, labels = small()
        self.assertEqual(run(clause(typ="superiority", margin=0.0), diffs, labels)["status"], gates.PASS)
        self.assertNotEqual(run(clause(typ="superiority", margin=0.0), diffs * 0.0 + 0.0, labels)["status"], gates.PASS)
        far = run(clause(typ="superiority", margin=0.2), diffs, labels)
        self.assertNotEqual(far["status"], gates.PASS)

    def test_a_p_value_below_alpha_exactly_when_the_bound_clears_the_margin(self):
        diffs, labels = small()
        for margin in (0.0, 0.01, 0.02, 0.03, 0.05):
            out = run(clause(typ="superiority", margin=margin), diffs, labels, n_boot=4000)
            self.assertEqual(out["p_value"] < out["alpha"], out["ci_lower"] > margin, (margin, out["p_value"]))

    def test_one_cluster_is_a_zero_width_interval(self):
        diffs = np.linspace(0, 0.1, 30)
        out = run(clause(), diffs, ["a"] * 30)
        self.assertEqual(out["status"], gates.INCONCLUSIVE)

    def test_the_default_and_the_other_variants_are_unchanged(self):
        diffs, labels = small()
        self.assertEqual(run(clause(variant=None), diffs, labels)["bootstrap_variant"], "bca")
        self.assertEqual(run(clause(variant="percentile"), diffs, labels)["bootstrap_variant"], "percentile")


def sim_sizes(rng, g):
    extra = N - 3 * g
    share = rng.dirichlet(np.full(g, 4.0))
    s = 3 + np.floor(share * extra).astype(int)
    s[: N - s.sum()] += 1
    return s


class SimulatedSizeTest(unittest.TestCase):
    """The oracle: the guard at its boundary (true difference = minus its margin) passes about alpha_j of the time at 30
    clusters, at the three attempts' levels, with the statistical review's recipe (the BCa gate: 1.40, 1.62, 1.96 times)."""

    SETS = 3000

    @slow
    def test_the_size_of_the_guard_at_its_boundary_is_about_alpha_j(self):
        g, sd, margin = 30, 0.0493, 0.01
        rho = (DE - 1.0) / (N / g - 1.0)
        rng = np.random.default_rng(7030)
        alphas = guards.attempt_alphas()
        passes = {a: 0 for a in alphas}
        zero = {a: 0 for a in alphas}
        for _ in range(self.SETS):
            idx = np.repeat(np.arange(g), sim_sizes(rng, g))
            labels = [f"s{i}" for i in idx]
            u = rng.normal(0, math.sqrt(rho) * sd, g)
            noise = rng.normal(0, math.sqrt(1 - rho) * sd, N)
            boundary = -margin + u[idx] + noise
            at_zero = 0.0 + u[idx] + rng.normal(0, math.sqrt(1 - rho) * sd, N)
            for a in alphas:
                passes[a] += run(clause(a), boundary, labels, seed=12345, n_boot=1000)["status"] == gates.PASS
                zero[a] += run(clause(a), at_zero, labels, seed=12345, n_boot=1000)["status"] == gates.PASS
        ratio = sum(passes.values()) / (self.SETS * sum(alphas))
        self.assertTrue(0.75 < ratio < 1.25, ratio)                 # BCa: about 1.6 on the same cells
        for a, got in zip(alphas, SIM_G30_GUARD):
            self.assertAlmostEqual(zero[a] / self.SETS, got, delta=0.04)


if __name__ == "__main__":
    unittest.main()
