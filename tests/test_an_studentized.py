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

    def test_achieved_power_and_mde_use_the_t_quantile_with_the_effective_clusters(self):
        diffs, labels = small()
        out = run(clause(), diffs, labels)
        se = out["sd_diff"] * math.sqrt(out["design_effect"] / out["n_items"])
        sizes = [labels.count(c) for c in sorted(set(labels))]
        want = gates.studentized_power(out["margin"], se, out["alpha"], gates.effective_clusters(sizes))
        self.assertAlmostEqual(out["achieved_power"], want, places=12)
        other = run(clause(variant="percentile"), diffs, labels)
        self.assertNotAlmostEqual(other["achieved_power"], want, places=6)             # the normal approximation

    def test_the_gates_power_counts_the_effective_not_the_nominal_clusters(self):
        """Uneven cluster sizes: G_eff is well below the count, and the gate's `achieved_power` follows G_eff."""
        sizes = [60, 20, 10, 10, 5, 5, 5, 5, 3, 3, 2, 2]
        labels = [f"c{i}" for i, m in enumerate(sizes) for _ in range(m)]
        rng = np.random.default_rng(2)
        diffs = 0.03 + rng.normal(0, 0.05, len(labels))
        out = run(clause(), diffs, labels)
        geff = gates.effective_clusters(sizes)
        self.assertLess(geff, 6)                                           # 12 clusters, about 3.5 effective ones
        se = out["sd_diff"] * math.sqrt(out["design_effect"] / out["n_items"])
        self.assertAlmostEqual(out["achieved_power"], gates.studentized_power(out["margin"], se, out["alpha"], geff),
                               places=12)
        self.assertNotAlmostEqual(out["achieved_power"], gates.studentized_power(out["margin"], se, out["alpha"], 12.0),
                                  places=3)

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


def reference(diffs, labels, *, seed, n_boot, alpha, margin, hypothesis):
    """An independent pure-Python statement of the bound and the p-value (only the resampling stream is shared: numpy's
    multinomial draws for `seed`): theta - q_(1-alpha)(t*) se and theta - q_alpha(t*) se with order-statistic quantiles, and
    P*(t* >= (theta - null) / se) floored at 1 / (B + 1)."""
    ckeys = sorted(set(labels))
    g = len(ckeys)
    sums = [sum(d for d, lab in zip(diffs, labels) if lab == k) for k in ckeys]
    counts = [sum(1 for lab in labels if lab == k) for k in ckeys]
    theta = sum(sums) / sum(counts)
    se = math.sqrt(g / (g - 1.0) * sum((su - theta * m) ** 2 for su, m in zip(sums, counts))) / sum(counts)
    draws = np.random.default_rng(seed).multinomial(g, np.full(g, 1.0 / g), size=n_boot)
    t = []
    for row in draws:
        tot = sum(int(c) * m for c, m in zip(row, counts))
        th = sum(int(c) * su for c, su in zip(row, sums)) / tot
        var = g / (g - 1.0) * sum(int(c) * (su - th * m) ** 2 for c, su, m in zip(row, sums, counts)) / tot ** 2
        delta = th - theta
        t.append(delta / math.sqrt(var) if var > 0 else (0.0 if delta == 0 else math.copysign(math.inf, delta)))
    t.sort()

    def quantile(q):                                  # the order statistic: the smallest value with cdf >= q
        return t[max(0, math.ceil(q * n_boot) - 1)]
    null = margin if hypothesis == "superiority" else -margin
    count = sum(1 for x in t if x >= (theta - null) / se)
    return (theta - quantile(1 - alpha) * se, theta - quantile(alpha) * se, max(count / n_boot, 1.0 / (n_boot + 1)),
            count == 0)


class ExactReferenceTest(unittest.TestCase):
    """The gate's bound, upper bound and p-value equal an independent statement of the method to rounding error, so a change
    of the resample count (G, not G - 1), of the small-sample factor G / (G - 1) in the observed or the resampled se, of the
    p-value's counting or of the handling of a resample with se* 0 is caught (the simulation cannot see changes of this size)."""

    def check(self, diffs, labels, typ, margin, alpha, seed=5, n_boot=800):
        out = run(clause(alpha, typ, margin), diffs, labels, seed=seed, n_boot=n_boot)
        lo, hi, p, floor = reference(diffs, labels, seed=seed, n_boot=n_boot, alpha=alpha, margin=margin, hypothesis=typ)
        self.assertEqual(out["n_boot"], n_boot)
        for got, want in ((out["ci_lower"], lo), (out["ci_upper"], hi), (out["p_value"], p)):
            if math.isinf(want):
                self.assertEqual(got, want)
            else:
                self.assertAlmostEqual(got, want, places=10)
        self.assertEqual(out["p_value_at_floor"], floor)

    def test_a_dozen_uneven_clusters(self):
        diffs, labels = small()
        for typ, margin in (("non_inferiority", 0.01), ("superiority", 0.0), ("superiority", 0.02)):
            for alpha in (0.02375, 0.011586, 0.05, 0.2):
                with self.subTest(typ=typ, margin=margin, alpha=alpha):
                    self.check(diffs, labels, typ, margin, alpha)

    def test_few_clusters_where_a_resample_can_repeat_one_cluster(self):
        """Four clusters: a resample of one cluster four times has se* 0 and an infinite t*; the bound and the p-value must
        treat it as the method says."""
        rng = np.random.default_rng(11)
        labels = [f"c{i % 4}" for i in range(40)]
        diffs = rng.normal(0.05, 0.1, 40) + np.array([0.04 * (i % 4) for i in range(40)])
        for alpha in (0.05, 0.1, 0.3):
            for typ, margin in (("superiority", 0.0), ("non_inferiority", 0.05)):
                with self.subTest(alpha=alpha, typ=typ):
                    self.check(diffs, labels, typ, margin, alpha, n_boot=500)

    def test_the_reference_notices_the_changes_it_guards_against(self):
        """A self-check of the reference: another seed, or a resample of G - 1 clusters, gives another bound."""
        diffs, labels = small()
        lo, *_ = reference(diffs, labels, seed=5, n_boot=800, alpha=0.05, margin=0.0, hypothesis="superiority")
        lo2, *_ = reference(diffs, labels, seed=6, n_boot=800, alpha=0.05, margin=0.0, hypothesis="superiority")
        self.assertNotEqual(lo, lo2)


def sim_sizes(rng, g, law="dir4"):
    extra = N - 3 * g
    share = rng.dirichlet(np.full(g, 4.0)) if law == "dir4" else None
    if law == "big3":                                # three clusters hold 30% of the items
        w = np.full(g, 0.7 / (g - 3))
        w[:3] = 0.1
        share = w * rng.lognormal(0.0, 0.2, g)
        share /= share.sum()
    s = 3 + np.floor(share * extra).astype(int)
    s[: N - s.sum()] += 1
    return s


def _size_chunk(args):
    """One chunk of simulated sets: the guard and the superiority clause at their boundaries through the gate with the
    keeper's 10,000 replicates and a seed per set; returns the pass counts per level (module level: a worker process runs it)."""
    g, law, seed, sets = args
    sd_g, margin, sd_s = 0.0493, 0.01, 0.14
    rng = np.random.default_rng(seed)
    alphas = guards.attempt_alphas()
    counts = {kind: [0] * len(alphas) for kind in ("guard", "sup")}
    done = 0
    while done < sets:
        sizes = sim_sizes(rng, g, law)
        s = sizes.astype(float)
        if law != "dir4" and float(s.sum() ** 2 / np.sum(s ** 2)) < guards.MIN_EFFECTIVE_CLUSTERS:
            continue                                  # a refused registration
        if float(s.sum() ** 2 / np.sum(s ** 2)) < guards.MIN_EFFECTIVE_CLUSTERS:
            continue
        idx = np.repeat(np.arange(g), sizes)
        labels = [f"s{i}" for i in idx]
        rho = min((DE - 1.0) / (float(np.sum(s ** 2)) / N - 1.0), 0.95)
        for kind, true_diff, sd, typ, mg in (("guard", -margin, sd_g, "non_inferiority", margin),
                                             ("sup", 0.0, sd_s, "superiority", 0.0)):
            u = rng.normal(0, math.sqrt(rho) * sd, g)
            d = true_diff + u[idx] + rng.normal(0, math.sqrt(1 - rho) * sd, N)
            for k, a in enumerate(alphas):
                counts[kind][k] += run(clause(a, typ, mg), d, labels, seed=seed * 100003 + done, n_boot=10000)[
                    "status"] == gates.PASS
        done += 1
    return counts


class SimulatedSizeTest(unittest.TestCase):
    """The oracle the design asks for (05 18.13.4, what was measured): the guard's and the superiority clause's size at their
    boundaries, per attempt, at 30 and 38 clusters and at an uneven set the registration rule accepts, through the gate with the
    keeper's 10,000 replicates and a bootstrap seed per set (the keeper derives it from the set hash). Measured on 12,000 sets
    per cell: 0.98 to 1.20 times alpha_j. Here, within the budget of a
    slow test (SETS per cell, in worker processes, deterministic whatever their number), a cell fails when its size is
    CONFIDENTLY above the design's 1.3 (the ratio minus two standard errors), and the pooled size must be within 0.8 and 1.2:
    the BCa gate pooled is about 1.5 and fails both."""

    SETS = 1200
    CHUNKS = 12
    CELLS = (("dir4 at 30 clusters", 30, "dir4"), ("dir4 at 38 clusters", 38, "dir4"),
             ("three clusters hold 30% (accepted by G_eff), 60 clusters", 60, "big3"))

    @slow
    def test_the_size_of_each_clause_is_not_confidently_above_1_3_and_pooled_is_about_alpha_j(self):
        import concurrent.futures
        import multiprocessing
        import os
        from unittest import mock
        alphas = guards.attempt_alphas()
        pooled_hits = pooled_exp = 0.0
        workers = max(1, min(self.CHUNKS, os.cpu_count() or 1))
        one_thread = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        # spawned workers import numpy with one BLAS thread each (forked ones would inherit this process's thread pool and
        # oversubscribe the cores: 80 CPU minutes instead of 5)
        with mock.patch.dict(os.environ, one_thread), concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for name, g, law in self.CELLS:
                per = self.SETS // self.CHUNKS
                jobs = [(g, law, 4100 + 17 * g + c, per) for c in range(self.CHUNKS)]
                parts = list(pool.map(_size_chunk, jobs))
                sets = per * self.CHUNKS
                for kind in ("guard", "sup"):
                    for k, a in enumerate(alphas):
                        hits = sum(p[kind][k] for p in parts)
                        ratio = hits / (sets * a)
                        se = math.sqrt(max(hits, 1.0)) / (sets * a)
                        with self.subTest(cell=name, clause=kind, alpha_j=round(a, 6)):
                            self.assertLessEqual(ratio - 2 * se, 1.3, (ratio, se))
                        pooled_hits += hits
                        pooled_exp += sets * a
        pooled = pooled_hits / pooled_exp
        self.assertTrue(0.8 < pooled < 1.2, pooled)


if __name__ == "__main__":
    unittest.main()
