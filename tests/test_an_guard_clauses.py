"""AN-41 (design 05 §18.13.4), sub-commit 1: the registration form and the scorer declarations.

Under the keeper a registration may hold one superiority clause and zero to two guard clauses in the `clauses` form
with `multiplicity: {plan: all_clauses_must_pass}`. A guard is a blocking `non_inferiority` clause with its own name,
its own evaluator (a library or pack scorer) and its own margin. The scenario pack declares each guard it supports
(`guard: {name, protects, max_margin}` on the scorer's entry, hashed with it), may declare `guards_required`, and
declares `cluster_key` (a field of its items): the keeper refuses a registration without it, and one with fewer than
`MIN_CLUSTERS` clusters.

extension of the registration form (listed in the report): `registration._check_multi` accepts a clause whose evaluator is a library or pack
scorer, where it knew only the evaluators of `items.EVALUATORS`.
"""

from __future__ import annotations

import copy
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from _keeper import skip_unless_linux

from test_an_keeper_intake import confirm_args, project_id
from test_an_sampler_kinds import _EP, install
from gatedtrain import registration as registration_mod
from gatedtrain.ainative import guards, guards as guards_mod, scorers, sealed_eval, trust_stages
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, file_sha256, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack


def score_sup(prediction, label) -> float:
    return 1.0 if prediction == label else 0.0


def score_g1(prediction, label) -> float:
    return 1.0 if prediction == label else 0.0


def decl(fn, sid, guard=None, **kw) -> dict:
    d = {"id": sid, "fn": fn, "code_sha256": file_sha256(Path(__file__)), "planning_sd": 0.5,
         "direction": "higher_is_better", "range": (0.0, 1.0), "what": "x", "unit": "share", "continuous": True,
         "planning_sd_provenance": {"source": "the pack's pilot run on its dev split", "n": 400, "date": "2026-11-30"}}
    if guard is not None:
        d["guard"] = guard
    d.update(kw)
    if d.get("resolution") is not None and "continuous" not in kw:
        del d["continuous"]                      # a scorer declares its resolution or continuous, not both
    return d


GUARD1 = {"name": "intelligibility", "protects": "the words stay understandable", "max_margin": 0.05}
GUARD2 = {"name": "speaker", "protects": "the voice stays the same", "max_margin": 0.1}
SCORERS = {"sup": decl(score_sup, "sup.t41@0.1"),
           "g1": decl(score_g1, "g1.t41@0.1", GUARD1, planning_sd=0.05),
           "g2": decl(score_g1, "g2.t41@0.1", GUARD2, planning_sd=0.05),
           "plain": decl(score_g1, "plain.t41@0.1")}                 # declares no guard
SMOKE = [{"prediction": "x", "label": "x"}, {"prediction": "y", "label": "x"}]       # the pack's own pairs (AN-41)
N_CLUSTERS = 40


def clustered_rows(n: int, clusters: int = N_CLUSTERS, field: str = "spk", prefix: str = "q") -> bytes:
    return b"".join(canonical_json({"input": {"id": f"{prefix}-{i}", field: f"s{i % clusters}"}, "label": "x"}) + b"\n"
                    for i in range(n))


def clause_rows(guards=("g1",), margins=None, sup_margin=0.05) -> list:
    """(role, name, scorer, what, margin) of the clauses of `multi_registration`: the superiority clause, then each
    guard (default margin 0.02, as `multi_registration`)."""
    margins = margins or {}
    rows = [("superiority", "superiority", "sup", scorers.resolve("sup").what, sup_margin)]
    for g in guards:
        spec = scorers.resolve(g)
        rows.append(("guard", spec.guard["name"], g, spec.what, margins.get(g, 0.02)))
    return rows


def confirm_clauses(state, pid, rows, *, skip=(), planning=True, n=None) -> None:
    """The person's confirmations of every clause (AN-18, AN-41): the superiority metric with the keeper-rendered
    clause set in its sentence, and each guard with its keeper-rendered sentence."""
    from gatedtrain.ainative.keeper import texts
    sup = confirm_args("sup")
    sentence = sup.pop("sentence")
    sup.update(margin=rows[0][4], role="superiority", clause="superiority")
    if "sup" not in skip:
        text = f"{sentence} {texts.clause_set_sentence([(r, nm, w, m) for r, nm, _, w, m in rows])}"
        if planning:                       # the keeper requires the figures it renders for the set (AN-41)
            size = n if n is not None else len(state._items(state._taken_in(pid)[0]["sealed_id"]))
            text += " " + texts.planning_sentence(trust_stages.clause_plan(
                [(r, nm, sc, m) for r, nm, sc, _, m in rows], size, "guardpack"))
        state.confirm_metric(pid, sup, text, os.getuid())
    for role, name, scorer, what, margin in rows[1:]:
        if name in skip:
            continue
        state.confirm_metric(pid, {"scorer": scorer, "scorer_params": {}, "direction": "higher_is_better",
                                   "margin": margin, "role": role, "clause": name},
                             texts.guard_clause_sentence(name, what, margin, scorers.resolve(scorer).planning_sd),
                             os.getuid())


def tmpdir(case) -> Path:
    d = Path(tempfile.mkdtemp(prefix="gk-guard-"))
    case.addCleanup(shutil.rmtree, d, True)
    return d


def multi_registration(guards=("g1",), *, margins=None, base_sha: str = "sha256:" + "b" * 64, **kw) -> dict:
    """A registration in the `clauses` form built by `guard_registration` on a single-clause one."""
    spec = scorers.resolve("sup")
    v = {"scorer": "sup", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
    dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
    base = trust_stages._registration(v, "sha256:" + "a" * 64, dep, base_sha,
                                      ("guardpack", "guardpack_gen"), scorers.evaluator_entry(spec, {}))
    margins = margins or {}
    specs = [{"name": scorers.resolve(g).guard["name"], "scorer": g, "margin": margins.get(g, 0.02)} for g in guards]
    reg = trust_stages.guard_registration(base, specs, cluster_key=kw.pop("cluster_key", None))
    reg.update(kw)
    return reg


class DeclarationTest(unittest.TestCase):
    def pack(self, **attrs):
        install(self, _EP("guardpack", None, scorers=SCORERS, smoke_items=SMOKE, **attrs))

    def test_a_guard_and_a_resolution_are_declared_on_the_scorer_entry(self):
        self.pack()
        g = scorers.resolve("g1")
        self.assertEqual(dict(g.guard), GUARD1)
        self.assertIsNone(scorers.resolve("sup").guard)
        self.assertIsNone(scorers.resolve("exact_match").guard)                 # a library scorer never is a guard
        install(self, _EP("guardpack", None, scorers={"r": decl(score_sup, "r.t41@0.1", resolution=0.001)}))
        self.assertEqual(scorers.resolve("r").resolution, 0.001)

    def test_bad_guard_and_resolution_declarations_are_refused(self):
        bads = [{"guard": {**GUARD1, "name": "bad name"}}, {"guard": {**GUARD1, "name": ""}},
                {"guard": {**GUARD1, "protects": "two\nlines"}}, {"guard": {**GUARD1, "max_margin": 0}},
                {"guard": {**GUARD1, "max_margin": 1.5}}, {"guard": {**GUARD1, "max_margin": True}},
                {"guard": {"name": "x", "protects": "y"}}, {"guard": {**GUARD1, "extra": 1}}, {"guard": "yes"},
                {"resolution": 0}, {"resolution": -1}, {"resolution": float("nan")}, {"resolution": True}]
        for bad in bads:
            with self.subTest(bad):
                d = decl(score_g1, "b.t41@0.1")
                d.update(bad)
                install(self, _EP("guardpack", None, scorers={"b": d}))
                with self.assertRaises(Refused) as cm:
                    scorers.resolve("b")
                self.assertEqual(cm.exception.problems[0].rule, "AN-17")

    def test_the_pack_declares_required_guards_and_a_cluster_key(self):
        self.pack(guards_required=["intelligibility"], cluster_key="spk")
        self.assertEqual(trust_stages.scenario_guard_declarations()["guardpack"],
                         {"guards_required": ("intelligibility",), "cluster_key": "spk"})
        self.pack()
        self.assertEqual(dict(trust_stages.scenario_guard_declarations()), {})
        for attrs in ({"guards_required": "intelligibility"}, {"guards_required": ["a", "a"]},
                      {"guards_required": ["Bad Name"]}, {"guards_required": ["a", "b", "c"]},
                      {"cluster_key": "Bad Key"}, {"cluster_key": 5}):
            with self.subTest(attrs):
                self.pack(**attrs)
                with self.assertRaises(Refused) as cm:
                    trust_stages.scenario_guard_declarations()
                self.assertEqual(cm.exception.problems[0].rule, "AN-41")
                self.assertIn("guardpack", cm.exception.problems[0].field)

    def test_constants_are_pinned(self):
        self.assertEqual((guards.MAX_GUARDS, guards.MIN_CLUSTERS, guards.RESOLUTION_SHARE),
                         (2, 30, 0.1))


class FormTest(unittest.TestCase):
    """`check_contents` of the `clauses` form with scorer evaluators (the `_check_multi` delta)."""

    def setUp(self):
        install(self, _EP("guardpack", None, scorers=SCORERS, smoke_items=SMOKE))

    def problems(self, reg):
        return registration_mod.check_contents(reg, greedy_allowed=True)

    def test_one_superiority_and_up_to_two_guards_are_well_formed(self):
        for gs in (("g1",), ("g1", "g2")):
            with self.subTest(gs):
                self.assertEqual(self.problems(multi_registration(gs)), [])

    def test_the_form_is_the_clauses_form_with_the_all_clauses_plan(self):
        reg = multi_registration(("g1",))
        self.assertNotIn("clause", reg)
        self.assertEqual(reg["multiplicity"], {"plan": "all_clauses_must_pass", "family": None})
        sup, guard = reg["clauses"]
        self.assertEqual((sup["type"], guard["type"], guard["blocking"]), ("superiority", "non_inferiority", True))
        self.assertEqual(guard["name"], "intelligibility")
        self.assertEqual([e["id"] for e in reg["evaluators"]], ["sup.t41@0.1", "g1.t41@0.1"])
        self.assertEqual(set(reg["sigma_pilot"]), {sup["name"], guard["name"]})

    def test_a_third_guard_a_second_superiority_and_an_equivalence_clause_are_refused_by_the_keeper_rule(self):
        reg = multi_registration(("g1", "g2"))
        reg3 = copy.deepcopy(reg)
        extra = copy.deepcopy(reg["clauses"][2])
        extra["name"], extra["evaluator"] = "third", "plain.t41@0.1"
        reg3["clauses"].append(extra)
        reg3["evaluators"].append({"id": "plain.t41@0.1", "manifest_hash": scorers.evaluator_entry(
            scorers.resolve("plain"), {})["manifest_hash"]})
        reg3["sigma_pilot"]["third"] = reg["sigma_pilot"]["speaker"]
        self.assertEqual(self.problems(reg3), [])                     # well formed in general (R18): the keeper's rule
        self.assertTrue(guards.shape_problems(reg3))                  # is the extra limit (design 05 §18.13.4)
        second_sup = copy.deepcopy(reg)
        second_sup["clauses"][1]["type"] = "superiority"
        self.assertTrue(guards.shape_problems(second_sup))
        equiv = copy.deepcopy(reg)
        equiv["clauses"][1]["type"] = "equivalence"
        self.assertTrue(guards.shape_problems(equiv))
        self.assertEqual(guards.shape_problems(reg), [])

    def test_the_general_rules_of_the_form_still_apply(self):
        reg = multi_registration(("g1",))
        same = copy.deepcopy(reg)
        same["clauses"][1]["evaluator"] = same["clauses"][0]["evaluator"]            # a guard needs its own evaluator
        self.assertTrue(self.problems(same))
        no_margin = copy.deepcopy(reg)
        del no_margin["clauses"][1]["margin"]
        self.assertTrue(self.problems(no_margin))
        nonblocking = copy.deepcopy(reg)
        nonblocking["clauses"][1]["blocking"] = False
        self.assertTrue(self.problems(nonblocking))
        unknown = copy.deepcopy(reg)
        unknown["clauses"][1]["evaluator"] = "ghost@0.1"
        unknown["evaluators"][1]["id"] = "ghost@0.1"
        self.assertTrue(self.problems(unknown))          # an id that is neither a scorer nor a known evaluator
        plan = copy.deepcopy(reg)
        plan["multiplicity"] = {"plan": "single_gate", "family": None}
        self.assertTrue(guards.shape_problems(plan))

    def test_single_clause_registrations_are_unchanged(self):
        spec = scorers.resolve("sup")
        v = {"scorer": "sup", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": [1]}
        reg = trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64,
                                         ("guardpack", "guardpack_gen"), scorers.evaluator_entry(spec, {}))
        self.assertEqual(self.problems(reg), [])
        self.assertEqual(guards.shape_problems(reg), [])
        self.assertFalse(registration_mod.is_multi(reg))


@skip_unless_linux
class KeeperRegisterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir(self)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        self.state = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.state.close)
        self.attrs = {"cluster_key": "spk"}
        self.install()
        self.raw = clustered_rows(900)
        self.pid = project_id("p1")
        self.state.open_project(self.pid)
        r = self.state.intake(self.pid, self.raw, sha256_bytes(self.raw))
        self.sealed = r["sealed_id"]

    def install(self):
        install(self, _EP("guardpack", None, pack.BATCH, scorers=SCORERS, smoke_items=SMOKE, **self.attrs))

    def confirm(self, scorer="sup"):
        args = confirm_args(scorer)
        sentence = args.pop("sentence")
        args["margin"] = 0.05
        self.state.confirm_metric(self.pid, args, sentence, os.getuid())

    def reg(self, guards=("g1",), **kw):
        kw.setdefault("cluster_key", "spk")
        reg = multi_registration(guards, **kw)
        try:                                       # the person confirms this clause set (a margin above a ceiling
            confirm_clauses(self.state, self.pid, clause_rows(guards, kw.get("margins")))     # is refused there too)
        except Refused:
            pass
        reg["eval_distribution"] = {**reg["eval_distribution"], "item_set_hash": self.sealed}
        reg["bootstrap"] = {**reg["bootstrap"], "seed": guards_mod.bootstrap_seed(self.sealed)}
        reg["base_model"] = {**reg["base_model"], "scenario_pack": "guardpack", "generator": "guardpack_gen"}
        return reg

    def refused(self, reg, text, rule="AN-41"):
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, rule, p)
        self.assertIn(text, p.field + p.message)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])           # before any alpha is spent

    def test_a_well_formed_registration_is_accepted_and_stored(self):
        h = self.state.register(self.pid, self.reg())["hash"]
        stored = self.state.registration(self.pid, h)
        full = stored["registration"] if "registration" in stored else stored
        self.assertEqual([c["name"] for c in full["clauses"]], ["superiority", "intelligibility"])
        self.state.register(self.pid, self.reg(("g1", "g2")))

    def test_a_guard_margin_above_the_scorers_max_margin_is_refused(self):
        self.refused(self.reg(margins={"g1": 0.06}), "max_margin")
        self.state.register(self.pid, self.reg(margins={"g1": 0.05}))          # equal to the ceiling is allowed

    def test_a_guard_whose_scorer_declares_none_is_refused(self):
        reg = self.reg()
        reg["clauses"][1]["evaluator"] = "plain.t41@0.1"
        reg["evaluators"][1] = {"id": "plain.t41@0.1", "manifest_hash": scorers.evaluator_entry(
            scorers.resolve("plain"), {})["manifest_hash"]}
        reg["clauses"][1]["metric"] = "plain"
        self.refused(reg, "guard")

    def test_a_required_guard_must_be_registered(self):
        self.attrs = {"cluster_key": "spk", "guards_required": ["speaker"]}
        self.install()
        self.refused(self.reg(("g1",)), "speaker")
        self.state.register(self.pid, self.reg(("g1", "g2")))

    def test_greedy_decoding_and_pairing_with_guards_are_refused(self):
        greedy = self.reg()
        greedy["sampler"] = {**greedy["sampler"], "decoding": "greedy"}
        greedy["clauses"] = [{**c, "eval_seeds": [1], "samples_per_item": 1} for c in greedy["clauses"]]
        with self.assertRaises(Refused):
            self.state.register(self.pid, greedy)
        paired = self.reg()
        paired["pairing"] = {"max_unpaired": 0}
        self.refused(paired, "pairing")

    def test_the_cluster_key_is_required_matched_and_counted(self):
        self.refused(self.reg(cluster_key=None), "cluster_key")                # the pack declares one
        self.refused(self.reg(cluster_key="id"), "cluster_key")                # not the pack's field
        self.attrs = {}
        self.install()
        self.refused(self.reg(cluster_key="spk"), "cluster_key")               # the pack declares none
        self.attrs = {"cluster_key": "spk"}
        self.install()
        few = clustered_rows(900, clusters=guards.MIN_CLUSTERS - 1, prefix="w")
        pid = project_id("few")
        self.state.open_project(pid)
        r = self.state.intake(pid, few, sha256_bytes(few))
        reg = self.reg()
        reg["eval_distribution"] = {**reg["eval_distribution"], "item_set_hash": r["sealed_id"]}
        reg["bootstrap"] = {**reg["bootstrap"], "seed": guards.bootstrap_seed(r["sealed_id"])}
        args = confirm_args("sup")
        sentence = args.pop("sentence")
        self.state.confirm_metric(pid, args, sentence, os.getuid())
        with self.assertRaises(Refused) as cm:
            self.state.register(pid, reg)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("clusters", cm.exception.problems[0].message)
        self.assertNotIn("s1", cm.exception.problems[0].message.replace("clusters", ""))   # a count, no value


if __name__ == "__main__":
    unittest.main()
