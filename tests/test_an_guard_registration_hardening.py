"""AN-41: checks that bind a guard registration to the clause set and the framework's clause fields.

(1) a superiority-only registration on a pack that requires guards or declares a cluster key is refused; (2) the clause-set
binding holds at `evaluate`; (3) the driver learns nothing about which clause failed, whatever the registration says; (4) the
bootstrap parameters are the framework's.
"""

from __future__ import annotations

import unittest

from _keeper import skip_unless_linux

from test_an_guard_scoring import BAD_GUARD, BASE, EP, GOOD, SAME, Scoring, arm
from test_an_sampler_kinds import install
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.errors import Refused


def pack_with(**attrs):
    class Ep(EP):
        def load(self):
            ns = super().load()
            for k, v in attrs.items():
                setattr(ns, k, v)
            return ns
    return Ep()


def singular(reg: dict) -> dict:
    """The superiority-only form of a multi registration (what an agent that skips the guards registers)."""
    single = {k: v for k, v in reg.items() if k not in ("clauses", "multiplicity")}
    single["clause"] = {k: v for k, v in reg["clauses"][0].items() if k not in ("name", "evaluator", "cluster_key")}
    single["evaluators"] = [reg["evaluators"][0]]
    single["sigma_pilot"] = reg["sigma_pilot"]["superiority"]
    single["multiplicity"] = {"plan": "single_gate", "family": None}
    return single


@skip_unless_linux
class H1SingularFormTest(Scoring):
    def refused(self, reg):
        before = self.state.alpha(self.pid)
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41", cm.exception.problems[0])
        self.assertEqual(self.state.alpha(self.pid), before)
        return cm.exception.problems[0]

    def test_a_superiority_only_registration_on_a_pack_that_requires_a_guard_is_refused(self):
        install(self, pack_with(guards_required=["intelligibility"]))
        p = self.refused(singular(self.reg()))
        self.assertIn("intelligibility", p.message)

    def test_a_pack_with_a_cluster_key_needs_the_clauses_form_that_carries_it(self):
        self.refused(singular(self.reg()))                      # the harness pack declares cluster_key `spk`

    def test_a_pack_that_declares_nothing_still_registers_the_singular_form(self):
        install(self, pack_with(cluster_key=None))
        reg = singular(self.reg())
        self.assertTrue(self.state.register(self.pid, reg)["hash"])


@skip_unless_linux
class H2BindingAtEvaluateTest(Scoring):
    """The binding holds when the attempt is granted, not only when a registration is made: registration is free, so a weak
    set registered before the first attempt must not be evaluable after the strong set failed."""

    def second_project(self, margin: float):
        from gatedtrain.canonical import sha256_bytes
        from test_an_guard_clauses import clause_rows, confirm_clauses
        from test_an_keeper_intake import project_id
        pid = project_id("weak")
        self.state.open_project(pid)
        self.state.intake(pid, self.raw, sha256_bytes(self.raw))
        confirm_clauses(self.state, pid, clause_rows(("g1",), {"g1": margin}))
        reg = self.reg()
        reg["clauses"][1]["margin"] = margin
        return pid, reg

    def test_a_weaker_set_registered_before_the_first_attempt_cannot_be_evaluated_afterwards(self):
        strong = self.state.register(self.pid, self.reg())["hash"]            # guard margin 0.05 (the harness default)
        pid2, weak_reg = self.second_project(0.04)                           # another clause set, registered first
        self.assertEqual(weak_reg["clauses"][1]["margin"], 0.04)
        weak = self.state.register(pid2, weak_reg)["hash"]                   # nothing is bound yet: accepted
        att = self.state.evaluate(self.pid, strong, arm(BASE), arm(BAD_GUARD))
        self.assertEqual(self.state.gate(self.pid, att["attempt_id"])["summary"]["record"]["status"], "NOT_PASSED")
        before = self.state.alpha(pid2)
        with self.assertRaises(Refused) as cm:
            self.state.evaluate(pid2, weak, arm(BASE), arm(BAD_GUARD))
        self.assertNotIsInstance(cm.exception, RefusedAfterSpend)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("clause set", cm.exception.problems[0].message)
        self.assertEqual(self.state.alpha(pid2), before)                     # before the grant: nothing spent

    def test_the_same_set_in_a_second_project_is_evaluated(self):
        strong = self.state.register(self.pid, self.reg())["hash"]
        pid2, same = self.second_project(0.05)
        weak = self.state.register(pid2, same)["hash"]
        self.state.gate(self.pid, self.state.evaluate(self.pid, strong, arm(BASE), arm(SAME))["attempt_id"])
        self.assertTrue(self.state.evaluate(pid2, weak, arm(BASE), arm(SAME))["attempt_id"])

    def test_a_post_hoc_registration_of_another_set_is_still_evaluated(self):
        strong = self.state.register(self.pid, self.reg())["hash"]
        pid2, weak_reg = self.second_project(0.04)
        weak_reg["post_hoc"] = True
        weak = self.state.register(pid2, weak_reg)["hash"]
        self.state.gate(self.pid, self.state.evaluate(self.pid, strong, arm(BASE), arm(SAME))["attempt_id"])
        att = self.state.evaluate(pid2, weak, arm(BASE), arm(GOOD))
        self.assertEqual(self.state.gate(pid2, att["attempt_id"])["summary"]["record"]["status"], "NOT_PASSED")  # cannot PASS


if __name__ == "__main__":
    unittest.main()
