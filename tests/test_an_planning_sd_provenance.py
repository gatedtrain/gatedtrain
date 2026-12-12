"""Design 05 §18.13.4 (Planning): the pack declares each clause's planning SD with its provenance (source, n, date).

Design 05 §18.13.4: `planning_sd_provenance: {source, n, date}` on a pack scorer's entry, read and validated when
the pack loads, hashed with the scorer only when declared (no existing hash changes), refused at `register` for a pack scorer
of a clause that declares none (the library's scorers use the derived bound of §18.4 and need none), and stated in the report.
"""

from __future__ import annotations

import unittest

from _keeper import skip_unless_linux

from test_an_guard_scoring import EP, SCORERS, Scoring
from test_an_guard_clauses import decl, score_sup
from test_an_sampler_kinds import _EP, install
from gatedtrain.ainative import guards, report4, scorers
from gatedtrain.errors import Refused

PROV = {"source": "pilot run of the pack on its dev split", "n": 400, "date": "2026-11-30"}


def bare(sid):
    """A declaration without the provenance (`decl` of the guard tests carries one by default)."""
    return {k: v for k, v in decl(score_sup, sid).items() if k != "planning_sd_provenance"}


class ReadProvenanceTest(unittest.TestCase):
    def test_a_valid_declaration_is_read(self):
        got = guards.read_sd_provenance("f", dict(PROV))
        self.assertEqual(dict(got), PROV)

    def test_every_malformed_declaration_is_refused(self):
        bad = [None, "x", [], {}, {**PROV, "extra": 1}, {"source": PROV["source"], "n": 400},
               {**PROV, "source": ""}, {**PROV, "source": "two\nlines"}, {**PROV, "source": "x" * 201},
               {**PROV, "n": 0}, {**PROV, "n": -3}, {**PROV, "n": 1.5}, {**PROV, "n": True}, {**PROV, "n": "400"},
               {**PROV, "date": "30-11-2026"}, {**PROV, "date": "2026-13-01"}, {**PROV, "date": "2026-02-30"},
               {**PROV, "date": "2026-11-30T10:00"}, {**PROV, "date": 20261130}]
        for b in bad:
            with self.subTest(bad=b), self.assertRaises(ValueError):
                guards.read_sd_provenance("f", b)


class SpecTest(unittest.TestCase):
    def setUp(self):
        d = {**bare("p.t42@0.1"), "planning_sd_provenance": dict(PROV)}
        n = bare("n.t42@0.1")
        install(self, _EP("guardpack", None, scorers={"p": d, "n": n}))

    def test_read_and_hashed_only_when_given(self):
        p, n = scorers.resolve("p"), scorers.resolve("n")
        self.assertEqual(dict(p.planning_sd_provenance), PROV)
        self.assertIsNone(n.planning_sd_provenance)
        self.assertEqual(scorers.manifest_document(p, {})["planning_sd_provenance"], PROV)
        self.assertNotIn("planning_sd_provenance", scorers.manifest_document(n, {}))     # absent: the hash is unchanged
        self.assertNotEqual(scorers.manifest_hash(p, {}), scorers.manifest_hash(n, {}))

    def test_a_changed_provenance_changes_the_registered_identity(self):
        before = scorers.manifest_hash(scorers.resolve("p"), {})
        d = {**bare("p.t42@0.1"), "planning_sd_provenance": {**PROV, "n": 401}}
        install(self, _EP("guardpack", None, scorers={"p": d}))
        self.assertNotEqual(before, scorers.manifest_hash(scorers.resolve("p"), {}))

    def test_a_bad_declaration_is_refused_when_the_pack_loads(self):
        d = {**bare("p.t42@0.1"), "planning_sd_provenance": {**PROV, "n": 0}}
        install(self, _EP("guardpack", None, scorers={"p": d}))
        with self.assertRaises(Refused) as cm:
            scorers.resolve("p")
        self.assertIn("planning_sd_provenance.n", cm.exception.problems[0].message)

    def test_the_problem_check(self):
        self.assertIsNone(guards.scorer_provenance_problem(scorers.resolve("exact_match")))    # the derived bound
        self.assertIsNone(guards.scorer_provenance_problem(scorers.resolve("p")))
        problem = guards.scorer_provenance_problem(scorers.resolve("n"))
        self.assertIn("planning_sd_provenance", problem)
        self.assertIn("source", problem)


@skip_unless_linux
class RegisterTest(Scoring):
    def test_a_pack_refused_at_load_tells_the_owner_which_declaration_is_wrong(self):
        """`register` said "not a scorer the keeper resolves with that hash" and hid the reason."""
        bad = {k: ({**v, "resolution": 0.01, "continuous": True} if k == "g1" else v) for k, v in SCORERS.items()}

        class Ep(EP):
            def load(self):
                ns = super().load()
                ns.scorers = bad
                return ns
        install(self, Ep())
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, self.reg())
        self.assertIn("exclude each other", cm.exception.problems[0].message)

    def test_a_clause_whose_pack_scorer_declares_no_provenance_is_refused_at_register(self):
        stripped = {k: {kk: vv for kk, vv in v.items() if kk != "planning_sd_provenance"} for k, v in SCORERS.items()}

        class Ep(EP):
            def load(self):
                ns = super().load()
                ns.scorers = stripped
                return ns
        install(self, Ep())
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, self.reg())
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-41")
        self.assertIn("planning_sd_provenance", p.message + p.fix)

    def test_a_declared_provenance_is_accepted(self):
        self.assertTrue(self.state.register(self.pid, self.reg())["hash"])


class ResolutionAndContinuousTest(unittest.TestCase):
    """Design 05 §18.13.4: a pack entry that declares both `resolution` and `continuous: true` is refused when the
    pack loads."""

    def test_both_are_refused_at_pack_load(self):
        d = {**bare("b.t42@0.1"), "resolution": 0.01, "continuous": True}
        install(self, _EP("guardpack", None, scorers={"b": d}))
        with self.assertRaises(Refused) as cm:
            scorers.resolve("b")
        self.assertIn("resolution", cm.exception.problems[0].message)
        self.assertIn("continuous", cm.exception.problems[0].message)

    def test_the_pack_snapshot_itself_refuses_it_with_the_reason(self):
        """At load, not at first use (`resolve` and `spec_for_evaluator`, which hides the reason, come later)."""
        from gatedtrain.ainative import trust_stages
        d = {**bare("b.t42@0.1"), "resolution": 0.01, "continuous": True}
        install(self, _EP("guardpack", None, scorers={"b": d}))
        with self.assertRaises(Refused) as cm:
            trust_stages.scenario_scorers()
        self.assertIn("exclude each other", cm.exception.problems[0].message)

    def test_every_other_declaration_defect_is_refused_at_load_too(self):
        from gatedtrain.ainative import trust_stages
        for name, bad in {"provenance": {"planning_sd_provenance": {"source": "x", "n": 0, "date": "2026-01-01"}},
                          "resolution": {"resolution": -1}, "guard": {"guard": {"name": "x"}},
                          "sd": {"planning_sd": 0}}.items():
            with self.subTest(name):
                install(self, _EP("guardpack", None, scorers={"b": {**bare("b.t42@0.1"), **bad}}))
                with self.assertRaises(Refused):
                    trust_stages.scenario_scorers()

    def test_either_alone_loads(self):
        install(self, _EP("guardpack", None, scorers={"r": {**bare("r.t42@0.1"), "resolution": 0.01, "continuous": False},
                                                       "c": {**bare("c.t42@0.1"), "continuous": True}}))
        scorers.resolve("r"), scorers.resolve("c")


class ReportTest(unittest.TestCase):
    ROW = {"name": "a", "role": "guard", "scorer": "s", "unit": "u", "margin": 0.1, "status": "PASS", "effect": 0.2,
           "ci_lower": 0.1, "ci_upper": 0.3, "ci_level": 0.9, "alpha": 0.02, "n_clusters": 30, "planned_power": 0.9,
           "achieved_power": 0.9, "planning_sd": 0.1, "observed_sd": 0.1, "design_effect": 1.2, "continuous": True}

    def lines(self, row):
        from test_an_guard_planning import GUARD, SUP
        report = {"guard_clauses": {"clauses": [row], "cluster_key": "spk", "min_clusters": 30,
                                    "planning": guards.plan([SUP, GUARD], 450)}}
        return [x for x in report4.clause_lines(report) if x.startswith("- a ")]

    def test_a_clause_line_states_the_provenance_of_its_planning_sd(self):
        line = self.lines({**self.ROW, "planning_sd_provenance": PROV})[0]
        self.assertIn("planning SD 0.1 (source: pilot run of the pack on its dev split, n 400, 2026-11-30)", line)

    def test_a_library_scorer_has_no_provenance_and_the_line_says_so(self):
        line = self.lines(self.ROW)[0]
        self.assertIn("planning SD 0.1 (the framework's bound)", line)

    def test_clause_record_carries_it(self):
        res = {"status": "PASS", "delta_hat_natural": 0.2, "ci_lower_natural": 0.1, "ci_upper_natural": 0.3, "ci_level": 0.9, "alpha": 0.02,
               "n_clusters": 30, "achieved_power": 0.9, "sd_diff": 0.1, "design_effect": 1.2}
        row = report4.clause_record("a", "guard", "s", "u", 0.1, res, {"planning_sd": 0.1, "power": [0.9]}, None, True, PROV)
        self.assertEqual(row["planning_sd_provenance"], PROV)


if __name__ == "__main__":
    unittest.main()
