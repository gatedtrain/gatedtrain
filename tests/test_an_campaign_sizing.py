"""Campaign sizing (spec 5.4a): the S, C and regression sets are sized from the data file's rows.

S (round gates) and C (closing, tested once) are disjoint sealed sets of `n_needed` rows each, both capped so that
S + C is at most half of the distinct rows. A regression set is one sealed set sized with the non-inferiority plan.
"""

from __future__ import annotations

import json
import unittest

from gatedtrain import gates
from gatedtrain.ainative import alpha_investing, sealed_eval
from gatedtrain.canonical import canonical_json, sha256_bytes

ALPHA = alpha_investing.PLANNING_ALPHA
PILOT = {"sigma": sealed_eval.PILOT_SIGMA, "source": sealed_eval.PILOT_SOURCE}

# `split_data` on `rows(7000)` at the keeper's planning alpha, computed before `power_clause` gained parameters.
DEFAULT_COUNTS = {"n_unique": 7000, "n_removed": 0, "n_needed": 399, "n_sealed": 399, "mde": 0.09994854342627098,
                  "conclusive": True, "more": 0}
DEFAULT_SEALED_HASH = "sha256:09bf23eb03cfb8ae0976295730a8af36cb16804462b2306454a165e89deb0f18"
DEFAULT_TRAIN_HASH = "sha256:b9865e566f236a7c3efaeaafa3fa79e3bcb5148e570bd137d0a07905589a9df1"


def rows(n: int, prefix: str = "q") -> bytes:
    return "".join(json.dumps({"input": f"{prefix}{i}", "label": i % 3}) + "\n" for i in range(n)).encode()


def campaign(n: int, *, mde: float = 0.05, margin: float = 0.0, train_only: frozenset = frozenset(),
             raw: bytes | None = None) -> dict:
    raw = rows(n) if raw is None else raw
    return sealed_eval.split_campaign(raw, sha256_bytes(raw), planning_alpha=ALPHA, round_mde=mde,
                                      closing_margin=margin, train_only=train_only)


def regression(n: int, margin: float) -> dict:
    raw = rows(n)
    return sealed_eval.split_regression(raw, sha256_bytes(raw), planning_alpha=ALPHA, margin=margin)


def ihashes(items: list[dict]) -> set[str]:
    return {sha256_bytes(canonical_json(r["input"])) for r in items}


class CampaignSizingTests(unittest.TestCase):
    def test_n_required_at_mde_005_is_1595(self) -> None:
        plan = gates.plan(sealed_eval.power_clause(ALPHA, mde=0.05), PILOT, n_available=10 ** 6)
        self.assertEqual(plan["n_required"], 1595)

    def test_6380_rows_seal_1595_each_and_release_3190(self) -> None:
        r = campaign(6380)
        self.assertEqual((len(r["s"]), len(r["c"]), len(r["train"])), (1595, 1595, 3190))
        self.assertEqual((r["n_needed"], r["n_sealed_each"], r["conclusive"], r["more"]), (1595, 1595, True, 0))
        self.assertFalse(ihashes(r["s"]) & ihashes(r["c"]))
        self.assertFalse((ihashes(r["s"]) | ihashes(r["c"])) & ihashes(r["train"]))
        self.assertEqual(len(r["input_hashes"]), 6380)
        self.assertEqual(r["s_input_hashes"], [sha256_bytes(canonical_json(x["input"])) for x in r["s"]])
        self.assertEqual(r["c_input_hashes"], [sha256_bytes(canonical_json(x["input"])) for x in r["c"]])

    def test_more_is_2_needed_over_half_minus_n(self) -> None:
        for n in (1000, 2400, 6000, 6379):
            self.assertEqual(campaign(n)["more"], 6380 - n)
        self.assertEqual(campaign(6380)["more"], 0)

    def test_1834_rows_gives_458_each_mde_0933(self) -> None:
        r = campaign(1834)
        self.assertEqual(r["n_sealed_each"], 458)
        self.assertEqual(round(r["mde"], 3), 0.093)
        self.assertFalse(r["conclusive"])
        self.assertEqual((len(r["s"]), len(r["c"]), len(r["train"])), (458, 458, 918))

    def test_2400_rows_smallest_inconclusive_campaign(self) -> None:
        r = campaign(2400)
        self.assertEqual((r["n_sealed_each"], len(r["s"]), len(r["c"]), len(r["train"])), (600, 600, 600, 1200))
        # 0.08151 at the keeper's planning alpha (the spec's "about 0.081" is the same value truncated).
        self.assertAlmostEqual(r["mde"], 0.0815, delta=0.0005)
        self.assertFalse(r["conclusive"])

    def test_closing_margin_does_not_change_n(self) -> None:
        base, with_margin = campaign(6380), campaign(6380, margin=0.02)
        self.assertEqual(with_margin["n_needed"], base["n_needed"])
        self.assertEqual(with_margin["n_sealed_each"], base["n_sealed_each"])
        self.assertEqual(sealed_eval.power_clause(ALPHA, mde=0.05, margin=0.02)["planning_effect"], 0.02 + 0.05)

    def test_noninferiority_margin_005_needs_1595_and_003_needs_4429(self) -> None:
        a, b = regression(3190, 0.05), regression(8860, 0.03)
        self.assertEqual((a["n_needed"], a["n_sealed"], a["conclusive"], a["more"]), (1595, 1595, True, 0))
        self.assertEqual((b["n_needed"], b["n_sealed"], b["conclusive"], b["more"]), (4429, 4429, True, 0))
        self.assertEqual(len(a["train"]), 1595)
        short = regression(3000, 0.05)
        self.assertEqual((short["n_sealed"], short["conclusive"], short["more"]), (1500, False, 190))
        clause = sealed_eval.power_clause(ALPHA, mde=0.0, margin=0.05, kind="non_inferiority")
        self.assertEqual((clause["type"], clause["planning_effect"], clause["margin"]), ("non_inferiority", 0.0, 0.05))

    def test_train_only_inputs_never_sealed(self) -> None:
        raw = rows(6380)
        banned = frozenset(sha256_bytes(canonical_json(f"q{i}")) for i in range(0, 6380, 2))
        r = campaign(0, raw=raw, train_only=banned)
        sealed = ihashes(r["s"]) | ihashes(r["c"])
        self.assertFalse(sealed & banned)
        self.assertEqual(r["n_sealed_each"], 1595)
        self.assertEqual(len(r["s"]) + len(r["c"]) + len(r["train"]), 6380)

    def test_default_power_clause_unchanged(self) -> None:
        self.assertEqual(sealed_eval.power_clause(ALPHA), {
            "type": "superiority", "margin": 0.0, "planning_effect": 0.1, "alpha": ALPHA, "power": 0.8,
            "sigma_plan": "fixed"})
        raw = rows(7000)
        s = sealed_eval.split_data(raw, sha256_bytes(raw), planning_alpha=ALPHA)
        self.assertEqual({k: s[k] for k in DEFAULT_COUNTS}, DEFAULT_COUNTS)
        self.assertEqual(sha256_bytes(canonical_json(s["sealed"])), DEFAULT_SEALED_HASH)
        self.assertEqual(sha256_bytes(canonical_json(s["train"])), DEFAULT_TRAIN_HASH)


if __name__ == "__main__":
    unittest.main()
