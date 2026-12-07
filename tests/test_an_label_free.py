"""AN-40 (design 05 §18.13.3, revision 32): label-free items.

A pack may declare `label_policy: "none"`, and each of its scorers usable on label-free items declares `label_free:
true` with its own `label_free_statement`. The intake stage states the policy (its decision file), the keeper records it
in the intake record, refuses any non-null label under `none`, shows no label counts, and registers the set only when
the pack's policy equals the set's (both ways), the scorer declares `label_free`, the keeper was started with
`--allow-label-free <pack>` and the person's confirmation for this project carries the fixed sentence and the scorer's
statement. The setting is the keeper owner's: never read from a pack, a project or the environment.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from _keeper import skip_unless_linux

from test_an_keeper_intake import project_id
from test_an_sampler_kinds import _EP, install
from gatedtrain.ainative import scorers, sealed_eval, trust_stages
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper import server, texts
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, file_sha256, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack

STATEMENT = "how often the reply is a one-word acknowledgement; the training reward counts the same thing"
OTHER_STATEMENT = "the average length of the reply"


def score(prediction, label) -> float:
    return 1.0 if prediction == "x" else 0.0


def decl(statement=STATEMENT, **kw) -> dict:
    d = {"id": "lf_ack.t40@0.1", "fn": score, "code_sha256": file_sha256(Path(__file__)), "planning_sd": 0.5,
         "direction": "higher_is_better", "range": (0.0, 1.0), "what": "one-word replies", "unit": "share",
         "label_free": True, "label_free_statement": statement}
    d.update(kw)
    return d


def free_rows(n: int, prefix="q", null_label: bool = False) -> bytes:
    return b"".join(canonical_json({"input": f"{prefix}-{i}", **({"label": None} if null_label else {})}) + b"\n"
                    for i in range(n))


def labelled_rows(n: int, prefix="q") -> bytes:
    return b"".join(canonical_json({"input": f"{prefix}-{i}", "label": "x"}) + b"\n" for i in range(n))


def tmpdir(case) -> Path:
    d = Path(tempfile.mkdtemp(prefix="gk-lf-"))
    case.addCleanup(shutil.rmtree, d, True)
    return d


class ParseTest(unittest.TestCase):
    def test_none_accepts_rows_without_a_label_or_with_null(self):
        raw = b'{"input": "a"}\n{"input": "b", "label": null}\n'
        self.assertEqual(sealed_eval.parse_rows(raw, "none"), [(1, "a", None), (2, "b", None)])

    def test_none_refuses_any_label_naming_the_line_only(self):
        for label in ('"secret-answer"', "0", "[]", '""', "false"):
            with self.subTest(label), self.assertRaises(Refused) as cm:
                sealed_eval.parse_rows(b'{"input": "a"}\n{"input": "b", "label": %s}\n' % label.encode(), "none")
            p = cm.exception.problems[0]
            self.assertEqual((p.rule, p.field), ("AN-6", "data line 2"))
            self.assertNotIn("secret", p.message + p.fix)

    def test_a_labelled_file_offered_as_label_free_and_a_mixed_file_are_refused(self):
        with self.assertRaises(Refused):
            sealed_eval.parse_rows(labelled_rows(3), "none")
        with self.assertRaises(Refused):
            sealed_eval.parse_rows(b'{"input": "a", "label": "x"}\n{"input": "b"}\n', "none")

    def test_required_is_the_default_and_refuses_an_unlabelled_row_as_before(self):
        for kw in ({}, {"label_policy": "required"}):
            with self.assertRaises(Refused):
                sealed_eval.parse_rows(b'{"input": "a"}\n', **kw)
        with self.assertRaises(ValueError):
            sealed_eval.parse_rows(b'{"input": "a"}\n', "maybe")

    def test_split_keeps_null_labels_and_dedups_by_input(self):
        raw = free_rows(900) + free_rows(5, null_label=True)           # five repeated inputs
        s = sealed_eval.split_data(raw, sha256_bytes(raw), planning_alpha=PLANNING_ALPHA, label_policy="none")
        self.assertEqual(s["n_removed"], 5)
        self.assertTrue(all(r["label"] is None for r in s["sealed"] + s["train"]))


class DeclarationTest(unittest.TestCase):
    def resolve(self, **kw):
        install(self, _EP("lfpack", None, scorers={"lf_ack": decl(**kw)}))
        return scorers.resolve("lf_ack")

    def test_a_pack_scorer_declares_label_free_and_its_statement(self):
        spec = self.resolve()
        self.assertTrue(spec.label_free)
        self.assertEqual(spec.label_free_statement, STATEMENT)
        self.assertFalse(scorers.resolve("exact_match").label_free)               # a library scorer never has it
        self.assertIsNone(scorers.resolve("exact_match").label_free_statement)

    def test_bad_declarations_are_refused(self):
        for bad in ({"label_free": "yes"}, {"label_free_statement": ""}, {"label_free_statement": "two\nlines"},
                    {"label_free_statement": "x" * 501}, {"label_free_statement": 5},
                    {"label_free_statement": "esc\x1b[0m"}):
            with self.subTest(bad):
                install(self, _EP("lfpack", None, scorers={"lf_ack": decl(**bad)}))
                with self.assertRaises(Refused) as cm:
                    scorers.resolve("lf_ack")
                self.assertEqual(cm.exception.problems[0].rule, "AN-17")
        install(self, _EP("lfpack", None, scorers={"lf_ack": decl(label_free=False)}))     # a statement without the flag
        with self.assertRaises(Refused):
            scorers.resolve("lf_ack")
        d = decl()
        del d["label_free_statement"]
        install(self, _EP("lfpack", None, scorers={"lf_ack": d}))                 # the flag without a statement
        with self.assertRaises(Refused):
            scorers.resolve("lf_ack")

    def test_the_statement_of_exactly_500_characters_is_allowed(self):
        self.assertEqual(len(self.resolve(label_free_statement="s" * 500).label_free_statement), 500)

    def test_a_pack_label_policy_is_read_and_validated(self):
        install(self, _EP("lfpack", None, label_policy="none"))
        self.assertEqual(dict(trust_stages.scenario_label_policies()), {"lfpack": "none"})
        install(self, _EP("lfpack", None, label_policy="required"))
        self.assertEqual(dict(trust_stages.scenario_label_policies()), {})
        install(self, _EP("lfpack", None))
        self.assertEqual(dict(trust_stages.scenario_label_policies()), {})
        install(self, _EP("lfpack", None, label_policy="maybe"))
        with self.assertRaises(Refused) as cm:
            trust_stages.scenario_label_policies()
        self.assertEqual(cm.exception.problems[0].rule, "AN-40")
        self.assertIn("lfpack", cm.exception.problems[0].field)


class TextTest(unittest.TestCase):
    def test_the_fixed_sentence_is_one_text_with_the_statement_in_both_places(self):
        text = texts.label_free_sentence(STATEMENT)
        self.assertEqual(text, "No ground truth: these items have no correct answers. The deciding metric measures "
                               f"{STATEMENT}. A PASS means that {STATEMENT} improved on held-out inputs; it does not "
                               "mean that the outputs are correct or better.")
        self.assertEqual(texts.HEADLINE_NO_GROUND_TRUTH, "(no ground truth)")

    def test_the_client_confirmation_carries_it_only_for_a_label_free_scorer(self):
        install(self, _EP("lfpack", None, scorers={"lf_ack": decl()}))
        _, free = trust_stages.keeper_confirmation({"scorer": "lf_ack", "margin": 0.05}, 399)
        self.assertIn(texts.label_free_sentence(STATEMENT), free)
        _, plain = trust_stages.keeper_confirmation({"scorer": "exact_match", "margin": 0.05}, 399)
        self.assertNotIn("No ground truth", plain)


@skip_unless_linux
class KeeperHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir(self)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        self.state = KeeperState(self.dir, owner_uid=os.getuid())
        self.state.allow_label_free = frozenset({"lfpack"})
        self.addCleanup(self.state.close)
        self.pack_attrs = {"label_policy": "none", "scorers": {"lf_ack": decl()}}
        self.install()

    def install(self):
        install(self, _EP("lfpack", None, pack.BATCH, **self.pack_attrs))

    def intake(self, name, raw, policy="none", **kw):
        pid = project_id(name)
        self.state.open_project(pid)
        kw2 = {} if policy is None else {"label_policy": policy}
        return pid, self.state.intake(pid, raw, sha256_bytes(raw), **kw2, **kw)


class IntakeTest(KeeperHarness):
    def test_no_label_counts_and_the_policy_is_in_the_signed_intake_record(self):
        raw = free_rows(900)
        pid, r = self.intake("p1", raw)
        summary = r["sealed_summary"]
        self.assertNotIn("label_counts", summary)
        self.assertNotIn("label_counts_other", summary)
        self.assertEqual(summary["label_policy"], "none")
        rec = self.state._intake_record(sha256_bytes(raw))
        self.assertEqual(rec["label_policy"], "none")
        self.assertTrue(all(x["label"] is None for x in r["train_rows"]))
        self.assertEqual(self.state.sealed_summary(pid).get("label_policy"), "none")

    def test_a_labelled_set_is_unchanged(self):
        raw = labelled_rows(900)
        _, r = self.intake("p1", raw, policy=None)
        self.assertIn("label_counts", r["sealed_summary"])
        self.assertNotIn("label_policy", r["sealed_summary"])
        self.assertNotIn("label_policy", self.state._intake_record(sha256_bytes(raw)))

    def test_refusals_carry_no_input_or_label_text(self):
        with self.assertRaises(Refused) as cm:
            self.intake("p1", labelled_rows(900))
        p = cm.exception.problems[0]
        self.assertNotIn("q-", p.message + p.fix + p.field)
        with self.assertRaises(Refused) as cm:                                  # unlabelled under `required`
            self.intake("p2", free_rows(900), policy="required")
        self.assertNotIn("q-", cm.exception.problems[0].message)
        with self.assertRaises(Refused):
            self.intake("p3", free_rows(900), policy="maybe")

    def test_the_shared_intake_reuse_path_compares_the_policy_and_shows_no_counts(self):
        raw = free_rows(900)
        self.intake("p1", raw)
        _, again = self.intake("p2", raw)
        self.assertTrue(again["reused"])
        self.assertNotIn("label_counts", again["sealed_summary"])
        with self.assertRaises(Refused) as cm:
            self.intake("p3", raw, policy="required")
        self.assertEqual(cm.exception.problems[0].rule, "AN-40")
        lab = labelled_rows(900, prefix="w")
        self.intake("p4", lab, policy=None)
        with self.assertRaises(Refused) as cm:
            self.intake("p5", lab, policy="none")
        self.assertEqual(cm.exception.problems[0].rule, "AN-40")

    def test_the_op_takes_the_policy_and_nothing_else_is_a_policy(self):
        keeper = type("K", (), {"state": self.state})()
        pid = project_id("p1")
        self.state.open_project(pid)
        raw = free_rows(900)
        import base64
        out = server.OPS["intake"](keeper, pid, {"data_b64": base64.b64encode(raw).decode(),
                                                 "data_sha256": sha256_bytes(raw), "label_policy": "none"}, os.getuid())
        self.assertEqual(out["sealed_summary"]["label_policy"], "none")

    def test_a_campaign_refuses_a_label_free_file(self):
        raw = free_rows(2000)
        with self.assertRaises(Refused):
            self.state.campaign_open(
                "sha256:" + "c" * 64, raw, sha256_bytes(raw), claim={}, caps={}, gpu_hours=1, start_files=[])


class RegisterTest(KeeperHarness):
    def setUp(self):
        super().setUp()
        self.raw = free_rows(900)
        self.pid, r = self.intake("p1", self.raw)
        self.sealed = r["sealed_id"]

    def confirm(self, pid=None, scorer="lf_ack", sentence=None, statement=STATEMENT, margin=0.05):
        if sentence is None:
            sentence = "I will count one-word replies. " + texts.label_free_sentence(statement)
        return self.state.confirm_metric(pid or self.pid, {"scorer": scorer, "direction": "higher_is_better",
                                                           "margin": margin}, sentence, os.getuid())

    def registration(self, scorer="lf_ack", policy="none", **kw):
        spec = scorers.resolve(scorer)
        v = {"scorer": scorer, "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
        reg = trust_stages._registration(v, self.sealed, dep, "sha256:" + "b" * 64, ("lfpack", "lfpack_gen"),
                                         scorers.evaluator_entry(spec, {}), label_policy=policy, **kw)
        return reg

    def refused(self, reg, text, rule="AN-40"):
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, rule, p)
        self.assertIn(text, p.field + p.message)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])           # before any alpha is spent

    def test_a_complete_registration_is_accepted_and_records_the_policy(self):
        self.confirm()
        h = self.state.register(self.pid, self.registration())["hash"]
        stored = self.state.registration(self.pid, h)
        reg = stored["registration"] if "registration" in stored else stored
        self.assertEqual(reg["label_policy"], "none")

    def test_a_confirmation_record_holds_the_statement_hash_only_for_a_label_free_scorer(self):
        env = self.confirm()
        self.assertEqual(env["record"]["statement_sha256"], sha256_bytes(STATEMENT.encode("utf-8")))
        self.assertIn("No ground truth", env["record"]["sentence"])
        lab = labelled_rows(900, prefix="w")
        pid, _ = self.intake("plain", lab, policy=None)
        plain = self.confirm(pid, scorer="exact_match", sentence="I will count exact matches.")
        self.assertNotIn("statement_sha256", plain["record"])

    def test_the_keepers_setting_is_required_whatever_the_confirmation_says(self):
        self.confirm()
        self.state.allow_label_free = frozenset()
        self.refused(self.registration(), "allow-label-free")
        self.state.allow_label_free = frozenset({"another-pack"})
        self.refused(self.registration(), "allow-label-free")

    def test_a_confirmation_without_the_fixed_sentence_or_the_statement_does_not_count(self):
        self.refused(self.registration(), "confirm", rule="AN-18")               # none at all
        self.confirm(sentence="I will count one-word replies.")                  # no fixed sentence
        self.refused(self.registration(), "sentence")
        self.confirm(sentence=texts.label_free_sentence(OTHER_STATEMENT))        # another scorer's statement
        self.refused(self.registration(), "sentence")

    def test_a_confirmation_of_another_project_does_not_count(self):
        raw2 = free_rows(900, prefix="z")
        pid2, _ = self.intake("p2", raw2)
        self.confirm(pid2)
        self.refused(self.registration(), "confirm", rule="AN-18")

    def test_two_confirmations_one_with_the_sentence_and_one_without_register_only_the_first(self):
        self.confirm(margin=0.1)
        self.confirm(sentence="a plain sentence", margin=0.05)
        self.refused(self.registration(), "sentence")                           # margin 0.05 has no sentence
        reg = self.registration()
        reg["clause"] = {**reg["clause"], "margin": 0.1}
        self.state.register(self.pid, reg)

    def test_the_pack_and_the_set_must_agree_both_ways(self):
        self.confirm()
        self.pack_attrs = {"scorers": {"lf_ack": decl()}}                       # the pack requires labels
        self.install()
        self.refused(self.registration(), "label_policy")
        lab = labelled_rows(900, prefix="w")
        pid, r = self.intake("plain", lab, policy=None)
        self.pack_attrs = {"label_policy": "none", "scorers": {"lf_ack": decl()}}
        self.install()
        self.sealed = r["sealed_id"]
        self.pid = pid
        self.state.confirm_metric(pid, {"scorer": "exact_match", "direction": "higher_is_better", "margin": 0.05},
                                  "plain", os.getuid())
        self.refused(self.registration(scorer="exact_match", policy=None), "label_policy")

    def test_a_generator_of_another_pack_is_refused_at_register(self):
        """The registered pack and generator are one pair the keeper serves, as for a sampler kind."""
        install(self, _EP("lfpack", None, pack.BATCH, **self.pack_attrs), _EP("otherpack", None))
        self.confirm()
        reg = self.registration()
        reg["base_model"] = {**reg["base_model"], "generator": "otherpack_gen"}
        self.refused(reg, "generator")

    def test_a_scorer_must_match_the_policy_before_any_alpha_is_spent(self):
        self.state.confirm_metric(self.pid, {"scorer": "exact_match", "direction": "higher_is_better",
                                             "margin": 0.05}, "plain", os.getuid())
        self.refused(self.registration(scorer="exact_match"), "label_free")      # exact_match on a label-free set
        self.pack_attrs = {"label_policy": "none", "scorers": {"lf_plain": self.plain_decl()}}
        self.install()
        self.state.confirm_metric(self.pid, {"scorer": "lf_plain", "direction": "higher_is_better", "margin": 0.05},
                                  "plain", os.getuid())
        self.refused(self.registration(scorer="lf_plain"), "label_free")

    @staticmethod
    def plain_decl() -> dict:
        d = decl(id="lf_plain.t40@0.1")
        del d["label_free"], d["label_free_statement"]
        return d

    def test_a_label_free_scorer_is_refused_on_a_labelled_set(self):
        lab = labelled_rows(900, prefix="w")
        pid, r = self.intake("plain", lab, policy=None)
        self.pack_attrs = {"scorers": {"lf_ack": decl()}}
        self.install()
        self.pid, self.sealed = pid, r["sealed_id"]
        self.confirm(pid)
        self.refused(self.registration(policy=None), "label_free")

    def test_the_policy_key_in_the_registration_must_match_the_set(self):
        self.confirm()
        self.refused(self.registration(policy=None), "label_policy")


class SettingTest(unittest.TestCase):
    def test_the_environment_record_names_the_setting_only_when_set(self):
        from gatedtrain.ainative.keeper import envcheck
        self.assertEqual(envcheck.allow_label_free_record(frozenset()), None)
        self.assertEqual(envcheck.allow_label_free_record(frozenset({"b", "a"})), ["a", "b"])

    def test_the_option_is_repeatable_validated_and_read_from_no_other_source(self):
        from gatedtrain import cli
        parser_src = inspect.getsource(cli)
        self.assertIn("--allow-label-free", parser_src)
        import argparse
        ns = argparse.Namespace(allow_label_free=["lfpack", "other"])
        self.assertEqual(cli._allow_label_free(ns), frozenset({"lfpack", "other"}))
        for bad in (["Bad Pack"], [""], ["a/b"], ["x" * 200]):
            with self.assertRaises(Refused):
                cli._allow_label_free(argparse.Namespace(allow_label_free=bad))
        from gatedtrain.ainative.keeper import state as state_mod
        src = inspect.getsource(state_mod)
        self.assertNotIn("os.environ", src.split("def _check_label_free")[1].split("def ")[0])

    def test_serve_carries_the_setting_into_the_signed_environment_record(self):
        import threading, time
        from unittest import mock
        from test_an_keeper_inference import write_host_tree
        from gatedtrain.ainative.keeper import rootful, protocol, envcheck
        tmp = tmpdir(self)
        state, sock = tmp / "state", tmp / "keeper.sock"
        state.mkdir(mode=0o700)
        view = rootful.HostView(root=write_host_tree(tmp / "host"), root_uid=os.getuid())
        stop, errors = threading.Event(), []

        def run():
            try:
                server.serve(state, sock, os.getuid(), stop=stop, host_view=view,
                             allow_label_free=frozenset({"lfpack"}))
            except BaseException as exc:
                errors.append(exc)
        with mock.patch.object(envcheck, "environment_record", return_value={"stub": 1}):
            t = threading.Thread(target=run, daemon=True)
            t.start()
            try:
                deadline = time.monotonic() + 10
                while True:
                    self.assertFalse(errors, errors)
                    self.assertLess(time.monotonic(), deadline)
                    if sock.exists():
                        try:
                            hello = protocol.KeeperClient(sock, timeout=2).call("hello", None, {})
                            break
                        except Refused:
                            pass
                    time.sleep(0.01)
            finally:
                stop.set()
                t.join(10)
        plain = envcheck.environment_sha256({"stub": 1, **self._mode_part(state)})
        self.assertNotEqual(hello["environment_sha256"], plain)             # the setting changed the signed record

    @staticmethod
    def _mode_part(state):
        from gatedtrain.ainative.keeper import modes
        facts = modes.observe(os.geteuid(), os.getuid(), os.stat(state))
        f = dict(facts["facts"])
        f.pop("peer_uid")
        return {"mode": facts["mode"], "mode_facts": f}


class InProcessTest(unittest.TestCase):
    def test_in_process_trust_refuses_a_label_free_policy(self):
        from gatedtrain.ainative.stage import StageContext
        with self.assertRaises(Refused) as cm:
            trust_stages.refuse_label_free_in_process("none")
        self.assertEqual(cm.exception.problems[0].rule, "AN-40")
        trust_stages.refuse_label_free_in_process("required")                      # nothing to refuse


if __name__ == "__main__":
    unittest.main()
