"""AN-41 (design 05 §18.13.4), step 4: the person's confirmation of every clause, and the binding of the
clause set to the sealed set.

The confirmation record gains `role` (`superiority` or `guard`) and `clause` (the name). A registration's clause
matches one confirmation by role, name, scorer, parameters, direction and margin, so a confirmation of a superiority
margin cannot carry a guard. The keeper renders each guard's sentence from the registered values (the scorer's `what`,
the margin and the margin in planning SDs) and the clause-set sentence (every clause with its role and name), and refuses
a confirmation whose sentence does not contain them. The clause set is bound to the sealed set at its first attempt: a
registration of any project on that set with a different clause set must be `post_hoc`.
"""

from __future__ import annotations

import os
import unittest

from _keeper import skip_unless_linux

from test_an_guard_clauses import clause_rows, confirm_clauses
from test_an_guard_scoring import BASE, GENERATOR, SAME, Scoring, arm
from test_an_keeper_intake import confirm_args, project_id
from gatedtrain.ainative import scorers, trust_stages
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.testing import synthetic_pack as pack
from gatedtrain.ainative.keeper import texts
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Refused


class TextsTest(unittest.TestCase):
    def test_the_guard_sentence_is_the_designs(self):
        self.assertEqual(
            texts.guard_clause_sentence("intelligibility", "the words that stay understandable", 0.02, 0.5),
            "intelligibility: the words that stay understandable; the new model may be worse than the base model by at "
            "most 2 points before this attempt fails (0.04 planning SDs); a PASS shows it is not worse than that, not "
            "that nothing changed.")

    def test_the_clause_set_sentence_names_every_clause_with_role_and_name(self):
        text = texts.clause_set_sentence([("superiority", "superiority", "a", 0.05), ("guard", "speaker", "b", 0.1)])
        for part in ("superiority superiority", "guard speaker", "5 points", "10 points", "every clause must pass"):
            self.assertIn(part, text)


@skip_unless_linux
class ConfirmBase(Scoring):
    def setUp(self):
        super().setUp()
        self.rows = clause_rows(("g1",), {"g1": 0.05})

    def confirm(self, values, sentence):
        return self.state.confirm_metric(self.pid, values, sentence, os.getuid())

    def guard_values(self, **kw):
        return {"scorer": "g1", "scorer_params": {}, "direction": "higher_is_better", "margin": 0.02,
                "role": "guard", "clause": "intelligibility", **kw}

    def guard_sentence(self, margin=0.02):
        return texts.guard_clause_sentence("intelligibility", scorers.resolve("g1").what, margin,
                                           scorers.resolve("g1").planning_sd)

    def refused(self, call, rule="AN-41"):
        with self.assertRaises(Refused) as cm:
            call()
        self.assertEqual(cm.exception.problems[0].rule, rule, cm.exception.problems[0])
        return cm.exception.problems[0]

    # ---- the confirmation of one clause --------------------------------------------------------------------------

    def fresh(self, name="p2"):
        pid = project_id(name)
        self.state.open_project(pid)
        self.state.intake(pid, self.raw, sha256_bytes(self.raw))
        return pid

    def register(self, pid=None, reg=None):
        return self.state.register(pid or self.pid, reg or self.reg())

    def attempt(self, pid, candidate):
        h = self.register(pid, self.reg_for(pid))["hash"]
        att = self.state.evaluate(pid, h, arm(BASE), arm(candidate))
        self.state.gate(pid, att["attempt_id"])

    def reg_for(self, pid, **kw):
        reg = self.reg(**kw)
        return reg


@skip_unless_linux
class ConfirmationTest(ConfirmBase):
    def test_a_guard_confirmation_carries_role_and_clause_and_the_rendered_sentences_hash(self):
        env = self.confirm(self.guard_values(), self.guard_sentence())
        rec = env["record"]
        self.assertEqual((rec["role"], rec["clause"]), ("guard", "intelligibility"))
        self.assertEqual(rec["rendered_sha256"], sha256_bytes(self.guard_sentence().encode("utf-8")))

    def test_a_confirmation_without_role_is_the_superiority_one_as_before(self):
        env = self.confirm({k: v for k, v in confirm_args("sup").items() if k != "sentence"} | {"margin": 0.05},
                           "I will count x; the new model must beat the base model by more than 5 points.")
        self.assertNotIn("role", env["record"])
        self.assertNotIn("clause", env["record"])

    def test_the_keeper_refuses_a_guard_sentence_it_did_not_render(self):
        p = self.refused(lambda: self.confirm(self.guard_values(), "intelligibility is fine, trust me"))
        self.assertIn("sentence", p.field + p.message)
        self.refused(lambda: self.confirm(self.guard_values(margin=0.03), self.guard_sentence(0.02)))   # another margin

    def test_a_guard_confirmation_needs_a_scorer_with_a_guard_its_name_and_a_margin_within_the_ceiling(self):
        self.refused(lambda: self.confirm(self.guard_values(scorer="sup"), self.guard_sentence()))
        self.refused(lambda: self.confirm(self.guard_values(clause="other"), self.guard_sentence()))
        self.refused(lambda: self.confirm(self.guard_values(margin=0.06), self.guard_sentence(0.06)))
        self.refused(lambda: self.confirm(self.guard_values(role="boss"), self.guard_sentence()))
        values = self.guard_values()
        del values["clause"]
        self.refused(lambda: self.confirm(values, self.guard_sentence()))

    
    def test_every_clause_confirmed_registers(self):
        self.assertTrue(self.register()["hash"])

    # ---- the clause set is bound to the sealed set ---------------------------------------------------------------

    def test_a_second_project_with_a_different_clause_set_must_be_post_hoc(self):
        self.attempt(self.pid, SAME)                                        # binds the clause set (margin 0.05)
        pid2 = self.fresh()
        self.margins = {"g1": 0.03}                                         # a weaker?: a different clause set
        confirm_clauses(self.state, pid2, clause_rows(("g1",), {"g1": 0.03}))
        p = self.refused(lambda: self.register(pid2, self.reg()))
        self.assertIn("clause set", p.message)
        self.assertNotIn("0.05", p.message)                                 # nothing about the bound set is shown
        weaker = self.reg()
        weaker["post_hoc"] = True
        self.assertTrue(self.register(pid2, weaker)["hash"])                # post_hoc: allowed, and it cannot PASS

    def test_the_same_clause_set_on_a_second_project_is_not_post_hoc(self):
        self.attempt(self.pid, SAME)
        pid2 = self.fresh()
        confirm_clauses(self.state, pid2, clause_rows(("g1",), {"g1": 0.05}))
        self.assertTrue(self.register(pid2, self.reg())["hash"])

    def test_dropping_the_guard_on_a_second_project_is_a_different_clause_set(self):
        self.attempt(self.pid, SAME)
        pid2 = self.fresh()
        spec = scorers.resolve("sup")
        single = trust_stages._registration(
            {"scorer": "sup", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA},
            self.sealed, {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}, arm(BASE)["sha256"],
            ("guardpack", GENERATOR), scorers.evaluator_entry(spec, {}))
        sup = {k: v for k, v in confirm_args("sup").items() if k != "sentence"} | {"margin": 0.05}
        self.state.confirm_metric(pid2, sup, "I will count x; the new model must beat the base model by more than 5 "
                                  "points.", os.getuid())
        from test_an_guard_registration_hardening import pack_with
        from test_an_sampler_kinds import install
        install(self, pack_with(cluster_key=None))             # a pack that declares nothing takes the singular form
        p = self.refused(lambda: self.register(pid2, single))
        self.assertIn("clause set", p.message)


@skip_unless_linux
class UnconfirmedGuardTest(ConfirmBase):
    confirm_skip = ("intelligibility",)

    def test_an_unconfirmed_guard_is_refused_before_any_alpha(self):
        p = self.refused(lambda: self.register())
        self.assertIn("intelligibility", p.message)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])

    def test_a_guard_confirmed_at_another_margin_is_refused(self):
        self.confirm(self.guard_values(margin=0.03), self.guard_sentence(0.03))
        self.refused(lambda: self.register(reg=self.reg()))                    # the registration says 0.05

    def test_a_confirmation_of_the_superiority_margin_cannot_carry_a_guard(self):
        values = {"scorer": "g1", "scorer_params": {}, "direction": "higher_is_better", "margin": 0.05}
        self.confirm(values, "I will count the guard; the new model must beat the base model by more than 5 points.")
        self.refused(lambda: self.register())

    def test_a_confirmation_with_the_superiority_role_cannot_carry_a_guard(self):
        values = self.guard_values(margin=0.05, role="superiority", clause="intelligibility")
        self.refused(lambda: self.confirm(values, "I will count the guard; the new model must beat the base model by "
                                          "more than 5 points."))              # the superiority clause has its own name


@skip_unless_linux
class UnconfirmedSuperiorityTest(ConfirmBase):
    confirm_skip = ("sup",)

    def test_a_guard_confirmation_cannot_stand_for_the_superiority_clause(self):
        self.refused(lambda: self.register(), "AN-18")

    def test_the_superiority_confirmation_must_show_the_whole_clause_set(self):
        values = {k: v for k, v in confirm_args("sup").items() if k != "sentence"} | {"margin": 0.05, "role": "superiority",
                                                                                      "clause": "superiority"}
        self.confirm(values, "I will count x; the new model must beat the base model by more than 5 points.")
        p = self.refused(lambda: self.register())
        self.assertIn("clause set", p.message)


if __name__ == "__main__":
    unittest.main()
