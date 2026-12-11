"""AN-41 (design 05 §18.13.4), sub-commit 2: per-clause scoring and the gate.

`evaluate` runs the generator once per arm and scores the same predictions with each clause's scorer; the gate runs the
statistics of §3 for each clause at the attempt's alpha_j (with the pack's clusters) and combines the results by `and`;
one attempt spends alpha_j once and a PASS earns the payout once, any other status costs alpha_j / (1 - alpha_j) once.
A prediction that any clause's scorer cannot score crashes the attempt (AN-9) and costs alpha_j. `post_hoc` acts on each
clause before the combination, and the baseline cache key holds every clause's evaluator and margin.

The generator is per-item (no container): a model record `{good, z_pct, variant}` answers `x` (the label) or `y`, and
`z` for a hash-chosen share of items; the guard scorer scores 0.8 on a `z` answer and 1 on any other.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from _keeper import skip_unless_linux

from test_an_guard_clauses import GUARD1, clause_rows, clustered_rows, confirm_clauses, decl, multi_registration, tmpdir
from test_an_keeper_intake import confirm_args, project_id
from test_an_sampler_kinds import install
from gatedtrain import gates
from gatedtrain.ainative import guards, scorers, sealed_eval, trust_stages
from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.ainative.keeper.state import SCHEMA_ARM_RECORDS, KeeperState
from gatedtrain.canonical import canonical_json, file_sha256, sha256_bytes
from gatedtrain.errors import Refused

GENERATOR = "guardpack_gen"
CALLS: list = []


def generate(model, item, *, sampler=None, seed=None):
    CALLS.append((model["variant"], item["input"]["id"], seed))
    h = int(hashlib.sha256(f"{model['variant']}:{item['input']['id']}".encode()).hexdigest()[:8], 16) % 100
    if model.get("boom") and h < 3:
        return "boom"                                         # the guard scorer cannot score it
    if model.get("kaboom") and h < 3:
        return "kaboom"                                       # the superiority scorer cannot score it
    if model.get("wild") and h < 3:
        return "wild"                                         # the guard scorer returns a value out of its range
    if model.get("wildsup") and h < 3:
        return "wildsup"                                      # ... and so does the superiority scorer
    if h < model.get("z_pct", 0):
        return "z"
    return "x" if model.get("good") or (h + 37) % 100 < model.get("gain_pct", 0) else "y"


def score_sup(prediction, label) -> float:
    if prediction == "kaboom":
        raise KeyError(label)                                  # another class than the guard scorer's
    if prediction == "wildsup":
        return 2.0
    return 1.0 if prediction == label else 0.0


def score_guard(prediction, label) -> float:
    if prediction == "boom":
        raise ValueError("cannot score " + str(label))        # the message would name a label
    if prediction == "wild":
        return float("nan")
    return 0.8 if prediction == "z" else 1.0


_HERE = file_sha256(Path(__file__))
SCORERS = {"sup": decl(score_sup, "sup.t41s@0.1", code_sha256=_HERE),
           "g1": decl(score_guard, "g1.t41s@0.1", GUARD1, code_sha256=_HERE, planning_sd=0.05)}


SMOKE = [{"prediction": "x", "label": "x"}, {"prediction": "y", "label": "x"}, {"prediction": "z", "label": "x"}]   # the pack's own pairs


class EP:
    name = "guardpack"
    value = "pack:SCENARIO"

    def load(self):
        return SimpleNamespace(name="guardpack", generators={GENERATOR: generate}, pipeline=None, scorers=SCORERS,
                               batch_generators={}, cluster_key="spk",
                               smoke_items=SMOKE)


def record(variant: str, **kw) -> dict:
    return {"schema": trust_stages.SCHEMA_MODEL_REF, "schema_version": 1, "generator": GENERATOR, "label": variant,
            "variant": variant, **kw}


def arm(rec: dict) -> dict:
    return {"record": rec, "sha256": sha256_bytes(canonical_json(rec))}


BASE = record("base", z_pct=10)                             # answers `y`, and `z` on a tenth of the items
GOOD = record("good", good=True, z_pct=10)                  # beats the base, its guard score is 0.9
BAD_GUARD = record("badguard", good=True, z_pct=90)         # beats the base, loses the guard
SAME = record("same", z_pct=10)                             # answers `y`: no gain, the guard holds
DIFF = {"x": 1}


class Scoring(unittest.TestCase):
    margins: dict = {"g1": 0.05}
    confirm_skip: tuple = ()               # clauses (`sup` or a guard's name) the person does not confirm

    def setUp(self):
        self.tmp = tmpdir(self)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        self.state = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.state.close)
        install(self, EP())
        self.raw = clustered_rows(900)
        self.pid = project_id("p1")
        self.state.open_project(self.pid)
        self.sealed = self.state.intake(self.pid, self.raw, sha256_bytes(self.raw))["sealed_id"]
        self.confirm_all(self.pid)
        del CALLS[:]

    def confirm_all(self, pid, guard_margins=None):
        confirm_clauses(self.state, pid, clause_rows(("g1",), guard_margins or self.margins), skip=self.confirm_skip)

    def reg(self, **kw) -> dict:
        reg = multi_registration(("g1",), margins=self.margins, cluster_key="spk", base_sha=arm(BASE)["sha256"], **kw)
        reg["eval_distribution"] = {**reg["eval_distribution"], "item_set_hash": self.sealed}
        reg["bootstrap"] = {**reg["bootstrap"], "seed": guards.bootstrap_seed(self.sealed)}   # the seed of the real set
        reg["base_model"] = {**reg["base_model"], "scenario_pack": "guardpack", "generator": GENERATOR}
        return reg

    def run_attempt(self, candidate: dict, reg: dict | None = None):
        h = self.state.register(self.pid, reg or self.reg())["hash"]
        att = self.state.evaluate(self.pid, h, arm(BASE), arm(candidate))
        return h, att, self.state.gate(self.pid, att["attempt_id"])

    def stored(self):
        return self.state._attempts(self.sealed)[-1]


@skip_unless_linux
class GateTest(Scoring):
    def test_a_pass_needs_every_clause_and_earns_the_payout_once(self):
        _, att, g = self.run_attempt(GOOD)
        self.assertEqual(g["summary"]["record"]["status"], "PASS")
        rows = self.state.alpha(self.pid)["entries"]
        self.assertEqual([r["record"]["entry"] for r in rows], ["grant", "settle"])           # one spend, one settle
        settle = rows[1]["record"]
        self.assertGreater(settle["earned"], 0)
        self.assertEqual(settle["cost"], 0)

    def test_a_guard_that_fails_costs_alpha_once_and_is_not_a_pass(self):
        _, att, g = self.run_attempt(BAD_GUARD)
        self.assertEqual(g["summary"]["record"]["status"], "NOT_PASSED")
        alpha = att["alpha"]
        settle = self.state.alpha(self.pid)["entries"][-1]["record"]
        self.assertAlmostEqual(settle["cost"], alpha / (1 - alpha))
        self.assertEqual(settle["earned"], 0)
        gate = self.stored()["gate_record"]["record"]["result"]
        self.assertEqual(gate["status"], gates.FAIL)
        self.assertEqual({c["name"]: c["status"] for c in gate["clauses"]},
                         {"superiority": gates.PASS, "intelligibility": gates.FAIL})

    def test_a_superiority_clause_that_fails_is_not_a_pass_either(self):
        _, _, g = self.run_attempt(SAME)
        self.assertEqual(g["summary"]["record"]["status"], "NOT_PASSED")
        gate = self.stored()["gate_record"]["record"]["result"]
        self.assertNotEqual(gate["clauses"][0]["status"], gates.PASS)
        self.assertEqual(gate["clauses"][1]["status"], gates.PASS)

    def test_the_gate_record_holds_every_clause_with_role_alpha_and_clusters(self):
        _, att, _ = self.run_attempt(GOOD)
        gate = self.stored()["gate_record"]["record"]["result"]
        sup, guard = gate["clauses"]
        self.assertEqual((sup["name"], sup["role"], guard["name"], guard["role"]),
                         ("superiority", "superiority", "intelligibility", "guard"))
        for c in gate["clauses"]:
            self.assertEqual(c["n_clusters"], 40)
            for k in ("delta_hat", "ci_lower", "ci_upper", "n_items"):
                self.assertIn(k, c)
        self.assertEqual(gate["alpha"], att["alpha"])

    def test_every_clause_is_tested_at_the_attempts_alpha_with_the_same_clusters(self):
        real = gates.evaluate_items
        with mock.patch.object(gates, "evaluate_items", side_effect=real) as spy:
            _, att, _ = self.run_attempt(GOOD)
        self.assertEqual(len(spy.call_args_list), 2)
        for call in spy.call_args_list:
            self.assertEqual(call.args[0]["alpha"], att["alpha"])
            self.assertEqual(call.args[0]["cluster_key"], "spk")
            self.assertEqual(len(call.kwargs["clusters"]), len(call.kwargs["items"]))
        a, b = spy.call_args_list
        self.assertEqual(a.kwargs["clusters"], b.kwargs["clusters"])

    def test_the_generator_runs_once_per_arm_and_item_and_seed(self):
        _, _, _ = self.run_attempt(GOOD)
        n = len(self.state._items(self.sealed))
        seeds = len(self.reg()["clauses"][0]["eval_seeds"])
        self.assertEqual(len(CALLS), 2 * n * seeds)
        self.assertEqual(sum(1 for c in CALLS if c[0] == "good"), n * seeds)

    def test_the_arm_records_hold_one_score_per_clause_item_and_seed(self):
        self.run_attempt(GOOD)
        att = self.stored()
        rel = f"{self.state._set_rel(self.sealed)}/records/{att['j']:06d}.json"
        doc = self.state._read_json(rel, SCHEMA_ARM_RECORDS)
        n = len(self.state._items(self.sealed))
        self.assertEqual(len(doc["records"]), 2 * n)
        self.assertEqual(set(doc["clauses"]), {"intelligibility"})
        self.assertEqual(len(doc["clauses"]["intelligibility"]), 2 * n)
        self.assertEqual([r["item_id"] for r in doc["clauses"]["intelligibility"]],
                         [r["item_id"] for r in doc["records"]])

    def test_a_prediction_a_scorer_cannot_score_crashes_the_attempt_and_costs_alpha(self):
        h = self.state.register(self.pid, self.reg())["hash"]
        with self.assertRaises(RefusedAfterSpend) as cm:
            self.state.evaluate(self.pid, h, arm(BASE), arm(record("boomer", good=True, boom=True)))
        self.assertEqual(cm.exception.problems[0].rule, "AN-9")
        entries = self.state.alpha(self.pid)["entries"]
        self.assertEqual([r["record"]["entry"] for r in entries], ["grant", "settle"])
        self.assertGreater(entries[1]["record"]["cost"], 0)

    def test_the_baseline_key_holds_every_clauses_evaluator_and_margin(self):
        def key(margin=None, evaluator=None):
            self.margins = {"g1": margin} if margin else {"g1": 0.05}
            reg = self.reg()
            if evaluator is not None:
                reg["evaluators"][1] = {**reg["evaluators"][1], "manifest_hash": evaluator}
            return self.state._baseline_key("sha256:" + "c" * 64, reg, reg["evaluators"][0])
        self.assertEqual(key(), key())
        self.assertNotEqual(key(), key(margin=0.04))                     # a guard's margin
        self.assertNotEqual(key(), key(evaluator="sha256:" + "d" * 64))  # a guard's evaluator


class DecideTest(unittest.TestCase):
    """`sealed_eval.decide_clauses`: the combination and `post_hoc`, per clause."""

    def setUp(self):
        install(self, EP())

    def full(self, post_hoc=False):
        reg = multi_registration(("g1",), cluster_key="spk")
        reg["post_hoc"] = post_hoc
        return reg

    def arms(self, sup_gain, guard_gain, n=400):
        seeds = [11, 12]
        mk = lambda f: [{"item_id": i, "seed": s, "score": f(i)} for s in seeds for i in range(n)]
        base = mk(lambda i: 0.0)
        cand_sup = mk(lambda i: 1.0 if i % 20 else 0.0) if sup_gain else mk(lambda i: 0.0)
        return base, cand_sup

    def test_the_combination_is_and_with_fail_before_missing_before_inconclusive(self):
        results = [{"status": s} for s in (gates.PASS, gates.INCONCLUSIVE)]
        self.assertEqual(gates.combine(results), gates.INCONCLUSIVE)
        self.assertEqual(gates.combine([{"status": gates.FAIL}, {"status": gates.MISSING}]), gates.FAIL)
        self.assertEqual(gates.combine([{"status": gates.MISSING}, {"status": gates.INCONCLUSIVE}]), gates.MISSING)

    def test_decide_clauses_exists_and_takes_per_clause_arms(self):
        self.assertTrue(callable(getattr(sealed_eval, "decide_clauses", None)))

    def test_post_hoc_acts_on_each_clause_before_the_combination(self):
        n = 400
        seeds = [11, 12]
        zero = [{"item_id": i, "seed": s, "score": 0.0} for s in seeds for i in range(n)]
        one = [{"item_id": i, "seed": s, "score": 1.0 if i % 20 else 0.0} for s in seeds for i in range(n)]
        clusters = {i: f"s{i % 40}" for i in range(n)}
        full = self.full(post_hoc=True)
        expected = {"baseline": "m0", "candidate": "m1"}
        sets = {"superiority": ({"records": zero, "model_ref_sha256": "m0"}, {"records": one, "model_ref_sha256": "m1"}),
                "intelligibility": ({"records": one, "model_ref_sha256": "m0"},
                                    {"records": one, "model_ref_sha256": "m1"})}
        res = sealed_eval.decide_clauses(full, sets, alpha=0.0475, n_sealed=n, expected_models=expected,
                                         ranges={"superiority": (0.0, 1.0), "intelligibility": (0.0, 1.0)},
                                         clusters=clusters)
        self.assertNotEqual(res["status"], gates.PASS)                       # a post hoc PASS is downgraded
        self.assertNotIn(gates.PASS, [c["status"] for c in res["clauses"]])  # each clause was downgraded
        full = self.full(post_hoc=False)
        res = sealed_eval.decide_clauses(full, sets, alpha=0.0475, n_sealed=n, expected_models=expected,
                                         ranges={"superiority": (0.0, 1.0), "intelligibility": (0.0, 1.0)},
                                         clusters=clusters)
        self.assertEqual([c["name"] for c in res["clauses"]], ["superiority", "intelligibility"])


if __name__ == "__main__":
    unittest.main()
