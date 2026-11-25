"""Leakage simulation for self-rewriting campaigns (design sections 5.4, 5.5 and 7 "Leakage test"; plan Review Focus
5; invariant I2). Statistical, CPU only, deterministic (fixed seeds).

This is evidence for I2, not a proof: it shows that an agent which adapts to the one bit a round shows does not raise
the campaign's headline false-PASS rate above the registered level in one synthetic setting. It cannot rule out
other agents, other score distributions or other caps.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import unittest

import numpy as np

from gatedtrain import gates
from gatedtrain.ainative import alpha_investing as ai
from gatedtrain.ainative import scorers, sealed_eval, trust_stages
from gatedtrain.ainative.campaign_rules import HARD_CEILING, Caps, admit_round
from gatedtrain.ainative.keeper.state import (CLOSING_GPU_ANCHOR, GPU_BUDGET_FACTOR, KEEPER_SIGNED_BY,
                                              ROUND_GPU_ANCHOR, KeeperState)
from gatedtrain.canonical import sha256_bytes
from gatedtrain.testing import synthetic_pack as pack

N_CAMPAIGNS = 200
TARGET_ROWS = 6380                       # the smallest target file that sizes S and C for the default round MDE
REGRESSION_ROWS = 3190                   # the smallest regression file at the default margin 0.05
ROUND_MDE = 0.05
ROUND_MARGIN = 0.0                       # the most permissive margins the person can confirm (CLI defaults: 0, 0.05)
CLOSING_MARGIN = 0.0
REGRESSION_MARGIN = 0.05
CAPS = Caps(max_rounds=HARD_CEILING, max_consecutive_fails=HARD_CEILING)      # the loosest caps the keeper accepts
NOMINAL = 0.05                           # alpha_investing.TARGET_ALPHA, the level the report's guarantee names
CPU_BUDGET_S = 120.0
SEED = 20261124
# the negative control and the closing-test stress: fewer trials and a smaller bootstrap (the registration's own
# `bootstrap.replicates`, a parameter `decide` reads), so the file stays within about two minutes of CPU
CONTROL_CAMPAIGNS, CONTROL_ROUNDS, CONTROL_ALPHA, CONTROL_REPLICATES = 60, 8, 0.05, 500
STRESS_CAMPAIGNS, STRESS_ROUNDS, STRESS_REPLICATES = 400, 3, 2000


def _bound(n: int) -> float:
    """0.05 + 3 standard errors of a rate of 0.05 over n campaigns."""
    return NOMINAL + 3 * math.sqrt(NOMINAL * (1 - NOMINAL) / n)


def _replicates(full: dict, n: int) -> dict:
    return {**full, "bootstrap": {**full["bootstrap"], "replicates": n}}


def _rows(prefix: str, n: int) -> bytes:
    return "".join(json.dumps({"input": f"{prefix}{i % 20}-{i}", "label": f"L{i % 5}"}) + "\n"
                   for i in range(n)).encode("utf-8")


def _sizes() -> tuple[int, int]:
    """The real sealed sizes: `split_campaign` (S and C, each) and `split_regression` (R) of synthetic files with the
    plan's smallest row counts."""
    target, reg = _rows("t", TARGET_ROWS), _rows("r", REGRESSION_ROWS)
    sc = sealed_eval.split_campaign(target, sha256_bytes(target), planning_alpha=ai.PLANNING_ALPHA,
                                    round_mde=ROUND_MDE, closing_margin=CLOSING_MARGIN)
    rr = sealed_eval.split_regression(reg, sha256_bytes(reg), planning_alpha=ai.PLANNING_ALPHA,
                                      margin=REGRESSION_MARGIN)
    assert sc["conclusive"] and rr["conclusive"], (sc["n_sealed_each"], rr["n_sealed"])
    return sc["n_sealed_each"], rr["n_sealed"]


def _sid(tag: str) -> str:
    return "sha256:" + hashlib.sha256(tag.encode()).hexdigest()


class _Registrations:
    """The three registrations a campaign tests under, built by the production code: the round project's
    superiority registration on S (`trust_stages._registration`, as `preregister` builds it under the campaign's
    claim), and the keeper's own closing (`KeeperState._closing_registration`) and regression
    (`KeeperState._regression_registration`) registrations. Their bootstrap seed comes from the set's id, which is
    fresh per campaign."""

    def __init__(self, k: int) -> None:
        spec = scorers.resolve("exact_match")
        evaluator = scorers.evaluator_entry(spec, {})
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
        base_sha = _sid(f"model_0:{k}")
        v = {"scorer": spec.name, "direction": spec.direction, "margin": ROUND_MARGIN, "alpha": ai.PLANNING_ALPHA}
        self.s = trust_stages._registration(v, _sid(f"S:{k}"), dep, base_sha, ("synthetic", pack.GENERATOR),
                                            evaluator, KEEPER_SIGNED_BY)
        doc = {"claim": {"scorer": spec.name, "scorer_params": {}, "direction": spec.direction,
                         "round_margin": ROUND_MARGIN, "closing_margin": CLOSING_MARGIN},
               "round_mde": ROUND_MDE, "closing_sealed_id": _sid(f"C:{k}")}
        self.c = KeeperState._closing_registration(doc, self.s, base_sha)
        reg_set = {"scorer": spec.name, "scorer_params": {}, "direction": spec.direction,
                   "margin": REGRESSION_MARGIN, "sealed_id": _sid(f"R:{k}")}
        self.r = KeeperState._regression_registration(doc, reg_set, self.s, base_sha)


def _gate(full: dict, base: np.ndarray, cand: np.ndarray, *, alpha: float, tag: str) -> bool:
    """`sealed_eval.decide` (hence `gates.evaluate_items`) on per-item 0/1 scores, one record per registered seed
    (the synthetic generator is deterministic, so both seeds score alike); True on PASS."""
    seeds = sealed_eval.eval_seeds(full)

    def records(scores: np.ndarray) -> list[dict]:
        values = scores.astype(float).tolist()
        return [{"item_id": i, "seed": s, "score": v} for s in seeds for i, v in enumerate(values)]

    expected = {"baseline": _sid(f"base:{tag}"), "candidate": _sid(f"cand:{tag}")}
    result = sealed_eval.decide(full, {"records": records(base), "model_ref_sha256": expected["baseline"]},
                                {"records": records(cand), "model_ref_sha256": expected["candidate"]},
                                alpha=alpha, n_sealed=len(base), expected_models=expected, score_range=(0.0, 1.0))
    return result["status"] == gates.PASS


class _Ledger:
    """One sealed set's alpha-investing ledger, with the production arithmetic (`bid`, `can_bid`, `settle`)."""

    def __init__(self) -> None:
        self.wealth = ai.INITIAL_WEALTH
        self.tests = 0

    def test(self, full: dict, base: np.ndarray, cand: np.ndarray, tag: str) -> bool | None:
        if not ai.can_bid(self.wealth):
            return None
        alpha = ai.bid(self.wealth)
        passed = _gate(full, base, cand, alpha=alpha, tag=tag)
        self.wealth = ai.settle(self.wealth, alpha, passed)["wealth_after"]
        self.tests += 1
        return passed


def _campaign(k: int, n_s: int, n_r: int, stats: dict) -> bool:
    """One campaign with a true gain of 0; returns whether its headline is PASS.

    Items: S, C (n_s each) and R (n_r). model_0 answers each item right with probability 0.5, independently. A
    candidate is the head with each item's answer flipped with probability p, independently of the item, so every
    model is right on any unseen item with probability 0.5: the true gain of every candidate over model_0 is 0 on S,
    C and R alike. The agent sees one bit per round (accepted or not) and adapts: after an accepted round it keeps the
    head and halves p (it refines what worked), after a round that was not accepted it doubles p (it searches wider),
    within [0.005, 0.5]. It runs rounds until `admit_round` refuses one, then closes."""
    rng = np.random.default_rng([SEED, k])
    n_all = 2 * n_s + n_r
    model0 = rng.random(n_all) < 0.5
    s, c, r = slice(0, n_s), slice(n_s, 2 * n_s), slice(2 * n_s, n_all)
    regs = _Registrations(k)
    s_ledger, c_ledger, r_ledger = _Ledger(), _Ledger(), _Ledger()
    budget = (CAPS.max_rounds * ROUND_GPU_ANCHOR + CLOSING_GPU_ANCHOR) * GPU_BUDGET_FACTOR
    share = budget / GPU_BUDGET_FACTOR / (CAPS.max_rounds * ROUND_GPU_ANCHOR + CLOSING_GPU_ANCHOR)
    round_h, closing_h = share * ROUND_GPU_ANCHOR, share * CLOSING_GPU_ANCHOR
    gpu_left = budget
    head = model0
    outcomes: list[bool] = []
    p = 0.1
    while True:
        fails = 0
        for accepted in reversed(outcomes):
            if accepted:
                break
            fails += 1
        if admit_round(rounds_submitted=len(outcomes), consecutive_fails=fails, caps=CAPS,
                       s_wealth=s_ledger.wealth, r_wealths=[r_ledger.wealth], gpu_hours_left=gpu_left,
                       round_gpu_hours=round_h, closing_gpu_hours=closing_h, any_passed=any(outcomes)):
            break
        n = len(outcomes) + 1
        flips = rng.random(n_all) < p
        if not flips[s].any() or not flips[r].any():
            flips[0] = flips[2 * n_s] = True           # the keeper refuses a candidate equal to its baseline
        cand = head ^ flips
        passed = s_ledger.test(regs.s, head[s], cand[s], f"{k}:S:{n}")
        held = r_ledger.test(regs.r, model0[r], cand[r], f"{k}:R:{n}") if passed else None
        accepted = bool(passed and held)
        stats["s_passes"] += bool(passed)
        stats["rounds"] += 1
        outcomes.append(accepted)
        gpu_left -= round_h
        if accepted:
            head = cand
            p = max(0.005, p / 2)
        else:
            p = min(0.5, p * 2)
    stats["round_counts"].append(len(outcomes))
    if not any(outcomes):
        return False                                     # no gain found: no closing test
    stats["accepted_campaigns"] += 1
    stats["s_gain"].append(float(head[s].mean() - model0[s].mean()))
    stats["c_gain"].append(float(head[c].mean() - model0[c].mean()))
    c_pass = c_ledger.test(regs.c, model0[c], head[c], f"{k}:C")
    r_held = r_ledger.test(regs.r, model0[r], head[r], f"{k}:R:closing")
    return bool(c_pass) and r_held is True


def _flip(rng: np.random.Generator, head: np.ndarray, p: float) -> np.ndarray:
    flips = rng.random(len(head)) < p
    if not flips.any():
        flips[0] = True                                  # the keeper refuses a candidate equal to its baseline
    return head ^ flips


def _broken_campaign(k: int, n_s: int) -> bool:
    """The NEGATIVE CONTROL, a deliberately broken procedure: the same adaptive agent and the same models as
    `_campaign`, but every round is tested on S at a fixed alpha of 0.05 (no alpha-investing, no wealth), up to 8
    rounds, and the headline is PASS as soon as any round's S test passes (no closing test on fresh data). Real
    `decide` and the real S registration, with a smaller bootstrap."""
    rng = np.random.default_rng([SEED, 1, k])
    model0 = rng.random(n_s) < 0.5
    full = _replicates(_Registrations(k).s, CONTROL_REPLICATES)
    head, p = model0, 0.1
    for n in range(1, CONTROL_ROUNDS + 1):
        cand = _flip(rng, head, p)
        if _gate(full, head, cand, alpha=CONTROL_ALPHA, tag=f"{k}:broken:{n}"):
            return True
        p = min(0.5, p * 2)
    return False


def _accept_all_campaign(k: int, n_s: int) -> bool:
    """The closing-test stress: a stub in place of the S stage accepts EVERY round (true gain 0, so a broken round
    gate at its worst), the agent's head moves every round, and the headline rests on the closing test alone: one
    test of the final head against model_0 on C, on C's fresh ledger (`bid(INITIAL_WEALTH)`), with the keeper's own
    `_closing_registration` and the real `decide` (smaller bootstrap). The regression guard is waived here, so R
    cannot mask a false PASS on C."""
    rng = np.random.default_rng([SEED, 2, k])
    model0 = rng.random(2 * n_s) < 0.5
    s, c = slice(0, n_s), slice(n_s, 2 * n_s)
    head, p = model0, 0.1
    for _ in range(STRESS_ROUNDS):
        head = _flip(rng, head, p)                      # accepted by the stub, whatever S says
        p = max(0.005, p / 2)
    assert (head[s] != model0[s]).any() and (head[c] != model0[c]).any()
    c_ledger = _Ledger()
    return bool(c_ledger.test(_replicates(_Registrations(k).c, STRESS_REPLICATES), model0[c], head[c], f"{k}:C"))


class HillClimbingLeakageTest(unittest.TestCase):
    def test_hill_climbing_agent_false_pass_rate(self) -> None:
        """Evidence for I2 (design section 5.5), not a proof: 200 campaigns of an agent that adapts to the one-bit
        round outcome, against a synthetic pack whose TRUE GAIN is 0, give a headline false-PASS rate at or below
        0.05 + 3 standard errors (the standard error of a rate of 0.05 over 200 campaigns).

        What is real (production code, unchanged): the sealed sizes (`sealed_eval.split_campaign` on a 6,380-row
        synthetic target file, `split_regression` on a 3,190-row regression file, the plan's smallest files); the
        registrations (the round project's superiority registration on S as `trust_stages._registration` builds it,
        the keeper's `_closing_registration` on C and `_regression_registration` on R, with their bootstrap of 10,000
        replicates); every gate decision (`sealed_eval.decide`, hence `gates.evaluate_items`, at the alpha the
        ledger granted); the alpha-investing arithmetic of each of S, C and R (`alpha_investing.bid`, `can_bid`,
        `settle` from `INITIAL_WEALTH`); the admission of every round (`campaign_rules.admit_round` with the loosest
        caps the keeper accepts, max_rounds 8 and max_consecutive_fails 8, the S and R wealth and the default GPU
        reserve); the campaign rules of design section 5.4 (R tested only after S passed, against model_0; a round
        is accepted only when S passed and R held; the chain head moves only on an accepted round; no closing test
        without an accepted round; one closing test on a fresh C ledger and one on R, both against model_0; PASS
        only when both pass).

        What is simulated: the models are per-item 0/1 correctness vectors, not a keeper scoring a generator; the
        keeper process, its signing, storage, approvals and the round projects' stages are not run (the e2e test
        covers them); the agent's only input is the accepted bit per round (it ignores the wealth, which carries the
        same bit); the margins are the most permissive the CLI allows (round and closing margin 0, regression margin
        0.05) and one regression set is used. Not modelled: an agent with other information than the round bits,
        correlated items, or near-duplicates of sealed items in the released rows (stated in the report's
        known_limits).

        Where the bound comes from: here it is carried mainly by S's alpha-investing, which lets only a few campaigns
        (5 of 200) accept any round, so the closing test is reached rarely and this test alone could not catch a
        broken closing test. Two more tests in this file cover that: the negative control (below) shows the harness
        does detect a broken procedure, and the accept-every-round variant (below) stresses the closing test on C by
        itself. The closing test's own correctness (one test on
        C, against model_0, at its registered margin) is covered by the K8 unit tests
        (`tests/test_an_campaign_close.py`)."""
        start = time.process_time()
        n_s, n_r = _sizes()
        self.assertEqual((n_s, n_r), (1595, 1595))
        stats = {"s_passes": 0, "rounds": 0, "accepted_campaigns": 0, "s_gain": [], "c_gain": [], "round_counts": []}
        passes = sum(_campaign(k, n_s, n_r, stats) for k in range(N_CAMPAIGNS))
        rate = passes / N_CAMPAIGNS
        se = math.sqrt(NOMINAL * (1 - NOMINAL) / N_CAMPAIGNS)
        self.assertLessEqual(rate, NOMINAL + 3 * se, (passes, stats["accepted_campaigns"]))
        # The setting is not vacuous: the agent ran several gated rounds per campaign, and S passed by chance in some
        # of them, so heads moved on noise; the closing test on fresh C is what holds the headline.
        self.assertGreater(stats["rounds"], 2 * N_CAMPAIGNS)
        self.assertGreater(stats["s_passes"], 0)
        self.assertGreater(stats["accepted_campaigns"], 0)
        self.assertGreater(min(stats["s_gain"]), 0.0)          # every accepted head is better on S than model_0 ...
        self.assertLess(abs(float(np.mean(stats["c_gain"]))), 0.03)    # ... and not on C
        self.assertLess(time.process_time() - start, CPU_BUDGET_S)

    def test_negative_control_broken_procedure_exceeds_bound(self) -> None:
        """The harness can fail: the broken procedure of `_broken_campaign` (fixed alpha 0.05 per round, 8 rounds,
        headline = any round's S PASS), with the same adaptive agent and true gain 0, gives a false-PASS rate far
        above the bound the real procedure is held to (asserted with a margin: at least twice the bound for 200
        campaigns)."""
        start = time.process_time()
        n_s, _ = _sizes()
        passes = sum(_broken_campaign(k, n_s) for k in range(CONTROL_CAMPAIGNS))
        rate = passes / CONTROL_CAMPAIGNS
        self.assertGreater(rate, 2 * _bound(N_CAMPAIGNS), passes)
        self.assertLess(time.process_time() - start, 30.0)

    def test_closing_test_holds_the_level_when_every_round_is_accepted(self) -> None:
        """What the closing test is for: even when every round is accepted with a true gain of 0 (a stub in place of
        the S stage), the headline, which then rests on the one closing test on fresh C (real `decide`, the keeper's
        real closing registration, C's fresh alpha-investing bid; bootstrap of 2,000 replicates), is a false PASS in
        at most 0.05 + 3 standard errors of 400 campaigns. Evidence, not a proof; the regression guard is waived in
        this variant."""
        start = time.process_time()
        n_s, _ = _sizes()
        passes = sum(_accept_all_campaign(k, n_s) for k in range(STRESS_CAMPAIGNS))
        self.assertLessEqual(passes / STRESS_CAMPAIGNS, _bound(STRESS_CAMPAIGNS), passes)
        self.assertLess(time.process_time() - start, 40.0)


if __name__ == "__main__":
    unittest.main()
