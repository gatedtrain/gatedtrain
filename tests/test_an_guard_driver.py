"""AN-41 (design 05 §18.13.4), step 4, the driver's side: a `preregister` decision that names guards, one confirmation per
clause in `keeper confirm`, and the driver's reading of a registration in the `clauses` form.

The decision is `{"scorer", "margin", "guards": [{"scorer", "margin"}]}`: a guard's name is the one its scorer's pack
entry declares (the agent does not choose it), its margin is the person's to lower and at most the entry's `max_margin`.
The driver builds the registration with `guard_registration` and asks the person to confirm every clause: the
superiority confirmation carries the clause-set sentence, each guard its own rendered sentence, and the keeper accepts
exactly those.
"""

from __future__ import annotations

import io
import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest import mock

from _keeper import skip_unless_linux

from test_an_guard_clauses import tmpdir
from test_an_guard_scoring import BASE, EP, GENERATOR, Scoring, arm
from test_an_keeper_intake import confirm_args
from gatedtrain import cli
from gatedtrain.ainative import guards, scorers, trust_stages, verify
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper import texts
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack

DECISION = {"metric_confirmed": True, "scorer": "sup", "margin": 0.05, "guards": [{"scorer": "g1", "margin": 0.02}]}


class GuardSpecsTest(unittest.TestCase):
    """The decision's `guards`, checked before anything is registered."""

    def setUp(self):
        from test_an_sampler_kinds import install
        install(self, EP())

    def specs(self, guards, **kw):
        return trust_stages.guard_specs({**DECISION, "guards": guards, **kw})

    def refused(self, guards, text, **kw):
        with self.assertRaises(Refused) as cm:
            self.specs(guards, **kw)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-41", p)
        self.assertIn(text, p.field + p.message)

    def test_no_guards_is_no_specs_and_the_name_is_the_scorers_declared_one(self):
        self.assertEqual(trust_stages.guard_specs({"scorer": "sup", "margin": 0.05}), [])
        self.assertEqual(trust_stages.guard_specs({"scorer": "sup", "guards": []}), [])
        self.assertEqual(self.specs([{"scorer": "g1", "margin": 0.02}]),
                         [{"name": "intelligibility", "scorer": "g1", "params": {}, "margin": 0.02}])
        self.assertEqual(self.specs([{"scorer": "g1", "margin": 0.02, "name": "intelligibility"}])[0]["name"],
                         "intelligibility")

    def test_the_agent_does_not_choose_the_name_the_margin_ceiling_or_the_scorer(self):
        self.refused([{"scorer": "g1", "margin": 0.02, "name": "other"}], "name")
        self.refused([{"scorer": "g1", "margin": 0.06}], "max_margin")                  # above the pack's ceiling
        self.refused([{"scorer": "sup", "margin": 0.02}], "guard")                      # declares no guard
        self.refused([{"scorer": "exact_match", "margin": 0.02}], "guard")              # a library scorer never is
        self.refused([{"scorer": "nope", "margin": 0.02}], "scorer")

    def test_shape_and_count(self):
        self.refused("g1", "guards")                                                     # not a list
        self.refused([["g1", 0.02]], "guards")
        self.refused([{"scorer": "g1", "margin": 0.02, "extra": 1}], "extra")
        self.refused([{"scorer": "g1"}], "margin")
        for bad in (-0.01, True, "0.02", float("nan")):
            with self.subTest(margin=bad):
                self.refused([{"scorer": "g1", "margin": bad}], "margin")
        self.refused([{"scorer": "g1", "margin": 0.02}] * 2, "twice")                    # the same guard twice
        three = [{"scorer": s, "margin": 0.01} for s in ("g1", "g2", "g3")]
        self.refused(three, str(guards.MAX_GUARDS))

    def test_the_guards_scorer_parameters_are_bound_by_the_scorer(self):
        got = self.specs([{"scorer": "g1", "margin": 0.02, "scorer_params": {}}])
        self.assertEqual(got[0]["params"], {})
        with self.assertRaises(Refused) as cm:                                           # the scorer's own refusal
            self.specs([{"scorer": "g1", "margin": 0.02, "scorer_params": {"nope": 1}}])
        self.assertEqual(cm.exception.problems[0].rule, "AN-17")


class ConfirmationsTest(unittest.TestCase):
    def setUp(self):
        from test_an_sampler_kinds import install
        install(self, EP())

    def test_a_decision_without_guards_is_confirmed_exactly_as_before(self):
        plain = {"scorer": "sup", "margin": 0.05}
        self.assertEqual(trust_stages.keeper_confirmations(plain, 450), [trust_stages.keeper_confirmation(plain, 450)])
        values, _ = trust_stages.keeper_confirmations(plain, 450)[0]
        self.assertNotIn("role", values)
        self.assertNotIn("clause", values)

    def test_one_confirmation_per_clause_superiority_first(self):
        got = trust_stages.keeper_confirmations(DECISION, 450, pack="guardpack")
        self.assertEqual(len(got), 2)
        (sup, sup_sentence), (guard, guard_sentence) = got
        self.assertEqual((sup["role"], sup["clause"], sup["scorer"], sup["margin"]), ("superiority", "superiority", "sup", 0.05))
        self.assertEqual((guard["role"], guard["clause"], guard["scorer"], guard["margin"]),
                         ("guard", "intelligibility", "g1", 0.02))
        spec = scorers.resolve("g1")
        self.assertEqual(guard_sentence, texts.guard_clause_sentence("intelligibility", spec.what, 0.02, spec.planning_sd))
        self.assertIn(texts.clause_set_sentence([("superiority", "superiority", scorers.resolve("sup").what, 0.05),
                                                 ("guard", "intelligibility", spec.what, 0.02)]), sup_sentence)
        plan = trust_stages.clause_plan([("superiority", "superiority", "sup", 0.05),
                                         ("guard", "intelligibility", "g1", 0.02)], 450, "guardpack")
        self.assertIn(texts.planning_sentence(plan), sup_sentence)             # the person sees the planned power
        self.assertNotIn("planning", guard_sentence.replace("planning SDs", ""))

    def test_guards_without_a_pack_are_refused_because_the_figures_depend_on_it(self):
        with self.assertRaises(Refused) as cm:
            trust_stages.keeper_confirmations(DECISION, 450)
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("base model", cm.exception.problems[0].message)

    def test_a_bad_guard_is_refused_before_anything_is_shown(self):
        with self.assertRaises(Refused):
            trust_stages.keeper_confirmations({**DECISION, "guards": [{"scorer": "g1", "margin": 0.9}]}, 450)

    def test_the_sampling_clause_still_comes_with_the_superiority_confirmation(self):
        _, sentence = trust_stages.keeper_confirmations(DECISION, 450, sampling="every model answers with kind k",
                                                        pack="guardpack")[0]
        self.assertIn("every model answers with kind k", sentence)


@skip_unless_linux
class KeeperAcceptsTheDriversConfirmationsTest(Scoring):
    """The values and sentences the driver builds are the ones the keeper requires (a mismatch of one character would
    refuse every guard project)."""

    def reg_from_decision(self, decision=DECISION):
        base = trust_stages._registration(
            {"scorer": "sup", "direction": "higher_is_better", "margin": 0.05, "alpha": PLANNING_ALPHA}, self.sealed,
            {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}, arm(BASE)["sha256"],
            ("guardpack", GENERATOR), scorers.evaluator_entry(scorers.resolve("sup"), {}))
        return trust_stages.with_guards(base, decision, "guardpack")

    def confirmations(self, pid):
        return trust_stages.keeper_confirmations(DECISION, len(self.state._items(self.state._taken_in(pid)[0]["sealed_id"])),
                                                 pack="guardpack")

    def fresh(self):
        from test_an_keeper_intake import project_id
        from gatedtrain.canonical import sha256_bytes
        pid = project_id("drv")
        self.state.open_project(pid)
        self.state.intake(pid, self.raw, sha256_bytes(self.raw))
        return pid

    def test_confirm_every_clause_then_register(self):
        pid = self.fresh()
        for values, sentence in self.confirmations(pid):
            self.state.confirm_metric(pid, values, sentence, os.getuid())
        reg = self.reg_from_decision()
        self.assertEqual([c["name"] for c in reg["clauses"]], ["superiority", "intelligibility"])
        self.assertEqual(reg["clauses"][0]["cluster_key"], "spk")
        self.assertTrue(self.state.register(pid, reg)["hash"])

    def test_without_the_guards_confirmation_the_registration_is_refused(self):
        pid = self.fresh()
        values, sentence = self.confirmations(pid)[0]
        self.state.confirm_metric(pid, values, sentence, os.getuid())
        with self.assertRaises(Refused) as cm:
            self.state.register(pid, self.reg_from_decision())
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")

    def test_a_required_guard_the_decision_omits_is_refused_by_the_driver_and_the_keeper(self):
        install_required(self, ("intelligibility",))
        with self.assertRaises(Refused) as cm:
            self.reg_from_decision({**DECISION, "guards": []})
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        self.assertIn("intelligibility", cm.exception.problems[0].message)
        self.assertTrue(self.reg_from_decision())                                # naming it is accepted

    def test_the_cluster_key_is_the_packs(self):
        reg = self.reg_from_decision()
        self.assertEqual({c.get("cluster_key") for c in reg["clauses"]}, {"spk"})


def install_required(case, required):
    from test_an_sampler_kinds import install

    class Required(EP):
        def load(self):
            ns = super().load()
            ns.guards_required = tuple(required)
            return ns
    install(case, Required())


class InProcessTest(unittest.TestCase):
    def test_guards_exist_under_the_keeper_only(self):
        with self.assertRaises(Refused) as cm:
            trust_stages.refuse_guards_in_process([{"name": "g"}])
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")
        trust_stages.refuse_guards_in_process([])                                # nothing to refuse


class RegisteredFactsTest(Scoring):
    """The driver reads a registration in the `clauses` form: its facts are the superiority clause's."""

    def test_the_facts_and_the_evaluator_check_read_the_first_clause(self):
        reg = self.reg()
        clause = reg["clauses"][0]
        out = {"hash": "sha256:" + "1" * 64, "scorer": clause["metric"], "direction": clause["direction"],
               "margin": clause["margin"], "alpha": clause["alpha"],
               "item_set_hash": reg["eval_distribution"]["item_set_hash"], "post_hoc": False, "amends": None}
        trust = SimpleNamespace(latest_registration=lambda: out["hash"], registration=lambda h: reg)
        ctx = SimpleNamespace(project=SimpleNamespace(read_artifact=lambda ref: out), inputs={"registration": object()},
                              trust=trust)
        facts, full = trust_stages._registered(ctx, "AN-9")
        self.assertEqual((facts["scorer"], facts["margin"]), ("sup", 0.05))
        self.assertIsNone(trust_stages._evaluator_problem(full))

    def test_verify_compares_the_superiority_clause_of_a_multi_registration(self):
        reg = self.reg()
        clause = reg["clauses"][0]
        doc = {"hash": "sha256:" + "1" * 64, "scorer": clause["metric"], "direction": clause["direction"],
               "margin": clause["margin"], "alpha": clause["alpha"],
               "item_set_hash": reg["eval_distribution"]["item_set_hash"], "post_hoc": False, "amends": None}
        env = {"record": {"hash": doc["hash"], "registration": reg}}
        verify._check_registration("stages/preregister/registration.json", doc, env)
        with self.assertRaises(Refused):
            verify._check_registration("stages/preregister/registration.json", {**doc, "margin": 0.5}, env)


@skip_unless_linux
class ProtocolCarriesTheClauseTest(unittest.TestCase):
    """Through a real keeper process: `confirm_metric` takes `role` and `clause` (a state-level test does not see the
    op's argument list, which once dropped both)."""

    def setUp(self):
        from _keeper import KeeperProcess
        self.kp = KeeperProcess()
        self.kp.__enter__()
        self.addCleanup(self.kp.__exit__, None, None, None)

    def take_in(self, pid):
        from test_an_keeper_attempts import TOY
        from test_an_keeper_intake import intake_args
        self.kp.client.call("open_project", pid, {})
        self.kp.client.call("intake", pid, {**intake_args(TOY), "accept_inconclusive": True})

    def call(self, pid, **args):
        return self.kp.client.call("confirm_metric", pid, {**confirm_args("exact_match"), **args})

    def test_the_superiority_role_and_clause_reach_the_record(self):
        from test_an_keeper_intake import project_id
        pid = project_id("clause")
        self.take_in(pid)
        env = self.call(pid, role="superiority", clause="superiority")
        self.assertEqual((env["record"]["role"], env["record"]["clause"]), ("superiority", "superiority"))

    def test_a_guard_confirmation_reaches_the_guard_checks(self):
        from test_an_keeper_intake import project_id
        pid = project_id("clause2")
        self.take_in(pid)
        with self.assertRaises(Refused) as cm:
            self.call(pid, role="guard", clause="speaker")        # exact_match declares no guard: a rule, not "unknown arg"
        self.assertEqual(cm.exception.problems[0].rule, "AN-41")


class BasePackOfProjectTest(unittest.TestCase):
    """`base_pack_of_project` follows the pipeline's own binding of the `preregister` input `base_model` (the synthetic
    pipeline's base is the `base` output of `choose_task_and_base`; the first implementation looked for an output named
    `base_model` and so found no pack in any real project, which a mock of the function hid)."""

    def test_the_pack_is_found_from_the_stage_that_feeds_preregister(self):
        from test_an_synthetic_pack import DECISIONS, PackBase
        from gatedtrain.ainative.machine import run_stage
        from gatedtrain.ainative.stage import stage_registry

        class Case(PackBase):
            def runTest(self):
                pass
        case = Case()
        case.setUp()
        self.addCleanup(case.doCleanups)
        proj = case.make()
        self.assertIsNone(trust_stages.base_pack_of_project(proj))                 # nothing written yet
        for ref in ("intake_seal", "profile_data"):
            run_stage(proj, ref, dict(DECISIONS.get(ref, {})), registry=stage_registry())
        self.assertIsNone(trust_stages.base_pack_of_project(proj))                 # still no base model
        run_stage(proj, "choose_task_and_base", {}, registry=stage_registry())
        self.assertEqual(trust_stages.base_pack_of_project(proj), pack.SCENARIO.name)


class KeeperConfirmCommandTest(unittest.TestCase):
    """`gatedtrain keeper confirm` shows and takes one confirmation per clause, and records them only after every
    clause was confirmed (a refused guard leaves nothing half confirmed)."""

    def setUp(self):
        from test_an_sampler_kinds import install
        install(self, EP())
        self.tmp = tmpdir(self)
        self.decision = self.tmp / "decision.json"
        self.decision.write_text(json.dumps(DECISION))
        self.recorded = []
        recorded = self.recorded

        class FakeTrust:
            keeper_mode = "separate_user"

            def __init__(self, project):
                pass

            def sealed_summary(self):
                return {"n": 450}

            def confirm_metric(self, values, sentence):
                recorded.append((values, sentence))
                return {"record": {"project_id": "p"}, "signature": "s", "kind": "metric_confirmation"}
        self.FakeTrust = FakeTrust

    def run_command(self, stdin: str, yes: bool = False):
        args = SimpleNamespace(root=str(self.tmp), decision=str(self.decision), yes=yes, json=False, command="keeper", keeper_cmd="confirm")
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("gatedtrain.ainative.keeper_trust.KeeperTrust", self.FakeTrust), \
                mock.patch("gatedtrain.ainative.project.Project.load", lambda root: SimpleNamespace(
                    read_attempts=lambda: [])), \
                mock.patch("gatedtrain.ainative.trust_stages.base_pack_of_project", lambda project: "guardpack"), \
                mock.patch("sys.stdin", io.StringIO(stdin)), redirect_stdout(out), redirect_stderr(err), \
                mock.patch.object(cli, "_as_json", lambda a: False):
            code = cli.cmd_keeper_confirm(args)
        return code, out.getvalue(), err.getvalue()

    def test_each_clause_is_shown_and_answered_then_all_are_recorded(self):
        code, _, err = self.run_command("yes\nyes\n")
        self.assertEqual(code, 0, err)
        self.assertEqual([v.get("role") for v, _ in self.recorded], ["superiority", "guard"])
        self.assertEqual(err.count(cli.CONFIRM_PROMPT), 2)
        self.assertIn("intelligibility", err)

    def test_a_no_on_the_guard_records_nothing(self):
        code, _, _ = self.run_command("yes\nno\n")
        self.assertNotEqual(code, 0)
        self.assertEqual(self.recorded, [])

    def test_yes_flag_confirms_every_clause(self):
        code, _, err = self.run_command("", yes=True)
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.recorded), 2)

    def test_a_decision_without_guards_on_a_pack_that_declares_nothing_is_the_same_single_confirmation(self):
        self.decision.write_text(json.dumps({"scorer": "sup", "margin": 0.05}))
        with mock.patch("gatedtrain.ainative.trust_stages.scenario_guard_declarations", lambda: {}):
            code, _, err = self.run_command("yes\n")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.recorded), 1)
        self.assertNotIn("role", self.recorded[0][0])

    def test_a_decision_without_guards_on_a_clustered_pack_is_the_one_clause_form(self):
        """Design revision 33: the clause-set and planning sentences are shown for the one superiority clause too."""
        self.decision.write_text(json.dumps({"scorer": "sup", "margin": 0.05}))
        code, _, err = self.run_command("yes\n")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(self.recorded), 1)
        values, sentence = self.recorded[0]
        self.assertEqual((values["role"], values["clause"]), ("superiority", "superiority"))
        self.assertIn("The registered clauses are", sentence)


if __name__ == "__main__":
    unittest.main()
