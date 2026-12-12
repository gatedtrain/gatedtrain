"""Report schema 4 (design 05 §18.13.6): the fields, qualifiers and limits a project that registered a revision-31
capability adds; a project that registered none keeps its version 3 report, byte for byte.

`verify` accepts versions 3 and 4, and refuses a version 3 report of a project whose signed registration used a
capability (it would carry none of the qualifiers the design makes part of the rule).
"""

from __future__ import annotations

import copy
import hashlib
import os
import unittest

from _keeper import skip_unless_linux

from test_an_guard_clauses import clause_rows, confirm_clauses
from test_an_guard_scoring import BAD_GUARD, BASE, GENERATOR, GOOD, SAME, Scoring, arm
from test_an_keeper_intake import confirm_args
from gatedtrain.ainative import guards, report4, scorers, sealed_eval, trust_stages, verify
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper import texts
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack

# A version 3 report as the 0.8.1 code rendered it; its markdown hashes the same in the 0.8.1 code (`f056f1c`).
V3 = {'schema': 'x', 'schema_version': 3, 'status': 'PASS', 'metric': {'scorer': 'exact_match', 'unit': 'share'}, 'n_sealed': 400, 'registration': {'hash': 'sha256:1111111111111111111111111111111111111111111111111111111111111111', 'scorer': 'exact_match', 'direction': 'higher_is_better', 'margin': 0.05, 'alpha': 0.02375, 'item_set_hash': 'sha256:2222222222222222222222222222222222222222222222222222222222222222', 'post_hoc': False, 'amends': None}, 'power': {'n_sealed': 400, 'n_needed': 398, 'mde': 0.0999}, 'gate_result': {'alpha': 0.02375, 'n_items': 400, 'status_reasons': []}, 'display': {'effect': 0.2, 'ci_lower': 0.1, 'ci_upper': 0.3, 'ci_level': 0.9525, 'baseline_score': 0.5, 'candidate_score': 0.7, 'mde_planned': 0.0999}, 'ledger': [{'attempt_id': 'a.1', 'project_id': 'p', 'alpha': 0.02375, 'passed': True, 'cost': 0.0, 'earned': 0.05, 'wealth_after': 0.0975}], 'attempts': [{'attempt_id': 'a.1', 'j': 1, 'candidate_model_sha256': 'sha256:3333333333333333333333333333333333333333333333333333333333333333', 'alpha': 0.02375, 'status': 'PASS', 'utc': '2026-12-01T00:00:00Z', 'keeper_mode': 'separate_user'}], 'sealed_guarantee': 'g', 'keeper_mode': 'separate_user', 'modes_seen': [{'mode': 'separate_user', 'first_utc': '2026-12-01T00:00:00Z'}], 'require_keeper_mode': None, 'known_limits': [{'id': 'sealed_guarantee', 'text': 'g'}, {'id': 'oracles', 'text': 'o'}], 'alpha_rule': {'rule': 'foster-stine', 'initial_wealth': 0.0475, 'payout': 0.05, 'min_bid': 0.005, 'planning_alpha': 0.02375, 'guarantee': 'gg'}, 'keeper': {'fingerprint': 'sha256:4444444444444444444444444444444444444444444444444444444444444444', 'environment_sha256': 'sha256:5555555555555555555555555555555555555555555555555555555555555555'}, 'compute': {'keeper': {'containers': 1, 'seconds': 2, 'gpu_seconds': 0}, 'backend': None}}
GOLDEN_V3_MARKDOWN_SHA256 = "df96b27e7657c0920ed09e217a5fb379d4edeedc6447a2aaa3e4828ceec58332"

PLAIN = {"clause": {"type": "superiority"}, "sampler": {"name": "lookup"}}


class VersionThreeUnchangedTest(unittest.TestCase):
    def test_a_version_3_report_renders_as_in_0_8_1(self):
        md = trust_stages.render_markdown(copy.deepcopy(V3))
        self.assertEqual(hashlib.sha256(md.encode()).hexdigest(), GOLDEN_V3_MARKDOWN_SHA256)

    def test_the_versions_are_named_once(self):
        self.assertEqual(sealed_eval.REPORT_SCHEMA_VERSIONS, (2, 3, 4))
        self.assertEqual(sealed_eval.MODE_REPORT_VERSIONS, (3, 4))
        self.assertEqual(sealed_eval.REPORT_SCHEMA_VERSION, 3)            # what a project that uses nothing still gets

    def test_a_version_4_report_is_rendered_with_the_mode_line_not_through_the_legacy_path(self):
        doc = copy.deepcopy(V3)
        doc["schema_version"] = 4
        doc.update(report4.build(features_=[], assets=None, kind=None, label_free=None, guard_clauses=None,
                                 training=None))
        md = trust_stages.render_markdown(doc)
        self.assertTrue(md.startswith("keeper mode: separate-user"))
        self.assertIn("keeper mode separate_user", md)                      # each attempt's mode
        self.assertIn("## Sealed attempts of this project", md)


class FeaturesTest(unittest.TestCase):
    def test_a_registration_that_uses_nothing_has_no_features(self):
        self.assertEqual(report4.features(PLAIN), [])
        self.assertEqual(report4.features({**PLAIN, "sampler": {"kind": "llm"}}), [])
        self.assertEqual(report4.features({**PLAIN, "generator_assets": {}}), [])

    def test_each_capability_is_named_in_the_designs_order(self):
        self.assertEqual(report4.features({**PLAIN, "generator_assets": {"ocr": "sha256:" + "1" * 64}}),
                         ["generator_assets"])
        self.assertEqual(report4.features({**PLAIN, "sampler": {"kind": "diffusion"}}), ["sampler_kind"])
        self.assertEqual(report4.features({**PLAIN, "label_policy": "none"}), ["label_free"])
        self.assertEqual(report4.features({"clauses": [{}, {}]}), ["guard_clauses"])
        self.assertEqual(report4.features({**PLAIN, "training_data": {"manifest_sha256": "x"}}), ["training_data"])
        every = {"clauses": [{}, {}], "generator_assets": {"a": "h"}, "sampler": {"kind": "k"}, "label_policy": "none",
                 "training_data": {}}
        self.assertEqual(report4.features(every), list(report4.FEATURES))


class QualifiersAndLimitsTest(unittest.TestCase):
    TRAINING = {"manifest_sha256": "sha256:" + "1" * 64, "size": 10, "n_files": 2, "items_public": False,
                "overlap": {"key": "input", "n_checked": 5, "n_overlap": 0}, "released_input_hashes": []}

    def test_label_free_has_its_headline_qualifier_and_the_fixed_limit_with_the_statement(self):
        fields = report4.build(features_=["label_free"], assets=None, kind=None, guard_clauses=None, training=None,
                               label_free={"statement": "the reply length", "pack": "p", "allowed_by": "x"})
        self.assertEqual(fields["qualifiers"], [{"id": "label_free", "text": "(no ground truth)"}])
        self.assertEqual(fields["label_policy"], "none")
        [limit] = report4.limits(fields)
        self.assertEqual(limit["id"], "label_free")
        self.assertIn("the reply length", limit["text"])
        self.assertIn("No ground truth", limit["text"])
        self.assertIn("`gatedtrain keeper confirm`", limit["text"])          # repeats the metric_confirmation limit

    def test_training_data_by_reference_qualifies_every_headline_and_public_items_add_theirs(self):
        private = report4.build(features_=["training_data"], assets=None, kind=None, label_free=None,
                                guard_clauses=None, training=self.TRAINING)
        self.assertEqual([q["text"] for q in private["qualifiers"]], ["(training data not verified by the keeper)"])
        self.assertEqual([x["id"] for x in report4.limits(private)], ["overlap", "training_data"])
        public = report4.build(features_=["training_data"], assets=None, kind=None, label_free=None,
                               guard_clauses=None, training={**self.TRAINING, "items_public": True})
        self.assertEqual([q["text"] for q in public["qualifiers"]],
                         ["(training data not verified by the keeper)", "(public items)"])
        self.assertEqual([x["id"] for x in report4.limits(public)], ["public_items", "overlap", "training_data"])
        self.assertEqual(report4.limits(public)[0]["text"], texts.LIMIT_PUBLIC_ITEMS)

    def test_the_limit_texts_are_the_designs(self):
        self.assertTrue(texts.LIMIT_PUBLIC_ITEMS.startswith("Public items: the sealed items are published"))
        self.assertIn("exact key matches only", texts.LIMIT_TRAINING_DATA)
        self.assertIn("near-duplicates are not checked", texts.LIMIT_OVERLAP)
        self.assertIn("membership oracle", texts.LIMIT_OVERLAP)
        self.assertIn("not a measured tolerance", texts.LIMIT_GUARD_NONINFERIORITY)

    def test_a_sampler_kind_adds_the_limit_of_its_determinism(self):
        for determinism, want in (("sampled", "sampled_draws"), ("seed_free", "seed_free")):
            fields = report4.build(features_=["sampler_kind"], assets=None, label_free=None, guard_clauses=None,
                                   training=None, kind={"kind": "k", "determinism": determinism,
                                                        "sampler_schema_sha256": "sha256:" + "1" * 64,
                                                        "samples_per_item": 2})
            self.assertEqual([x["id"] for x in report4.limits(fields)], [want])

    def test_assets_are_listed_with_the_hashing_statement(self):
        fields = report4.build(features_=["generator_assets"], kind=None, label_free=None, guard_clauses=None,
                               training=None,
                               assets={"assets": [{"name": "ocr", "kind": "evaluator_model", "manifest_sha256": "sha256:a",
                                                   "licence": "MIT", "provenance": "owner", "independence": "none",
                                                   "user_added": True}],
                                       "environment_sha256": "sha256:" + "e" * 64, "text": texts.ASSETS_HASHED})
        md = "\n".join(report4.render_sections(fields))
        self.assertIn("hashed when the keeper started; a stat comparison before each run; not hashed again", md)
        for part in ("ocr", "evaluator_model", "sha256:a", "MIT", "provenance owner", "independence none", "user added"):
            self.assertIn(part, md)


@skip_unless_linux
class KeeperReportTest(Scoring):
    """The keeper's report of a project with guard clauses (design 05 §18.13.4, §18.13.6)."""

    def report(self, candidate):
        self.run_attempt(candidate)
        return self.state.report(self.pid)["report"]["record"]

    def test_a_pass_is_version_4_with_the_clause_records_and_the_clause_headline(self):
        rep = self.report(GOOD)
        self.assertEqual(rep["schema_version"], 4)
        self.assertEqual(rep["features"], ["guard_clauses"])
        self.assertEqual([c["name"] for c in rep["guard_clauses"]["clauses"]], ["superiority", "intelligibility"])
        for c in rep["guard_clauses"]["clauses"]:
            for key in ("status", "effect", "ci_lower", "ci_upper", "ci_level", "alpha", "n_clusters", "planned_power",
                        "achieved_power", "planning_sd", "observed_sd", "design_effect", "margin"):
                self.assertIn(key, c)
        self.assertEqual(rep["guard_clauses"]["planning"]["n"], rep["n_sealed"])
        self.assertEqual(rep["guard_clauses"]["cluster_key"], "spk")
        ids = [x["id"] for x in rep["known_limits"]]
        self.assertEqual(ids[-4:], ["guard_noninferiority", "guard_visibility", "guard_intervals", "guard_cluster_bit"])
        md = trust_stages.render_markdown(rep)
        self.assertTrue(md.splitlines()[2].startswith("# PASS: the new model beats the base model by more than 5 points"))
        self.assertIn("is not worse than the base model by more than 5 points on g1 (non-inferiority; this does not "
                      "show that nothing changed).", md)
        self.assertIn("## Clauses", md)
        self.assertIn("intelligibility (guard, g1, share): PASS", md)

    def test_a_guard_that_fails_gives_the_not_passed_headline_and_every_clause_line(self):
        rep = self.report(BAD_GUARD)
        self.assertEqual(rep["status"], "NOT_PASSED")
        md = trust_stages.render_markdown(rep)
        self.assertIn("# NOT PASSED: at least one registered clause did not pass; see the clause lines.", md)
        self.assertIn("superiority (superiority, sup, share): PASS", md)
        self.assertIn("intelligibility (guard, g1, share): FAIL (the interval does not clear the margin)", md)

    def test_an_inconclusive_clause_states_planned_and_achieved_power(self):
        rep = self.report(SAME)
        md = trust_stages.render_markdown(rep)
        self.assertIn("INCONCLUSIVE (the sample cannot decide; planned power", md)

    def test_the_markdown_is_rendered_from_the_report_alone_and_the_known_limits_are_rederived(self):
        rep = self.report(GOOD)
        self.assertEqual(rep["known_limits"][-4:], report4.limits(rep))
        self.assertEqual(trust_stages.render_markdown(rep), trust_stages.render_markdown(copy.deepcopy(rep)))

    def test_a_project_without_guards_keeps_its_version_3_report(self):
        from test_an_guard_registration_hardening import pack_with
        from test_an_sampler_kinds import install
        install(self, pack_with(cluster_key=None))             # a pack that declares nothing takes the singular form
        pid = self.fresh_plain()
        h = self.state.register(pid, self.plain_registration())["hash"]
        att = self.state.evaluate(pid, h, arm(BASE), arm(GOOD))
        self.state.gate(pid, att["attempt_id"])
        rep = self.state.report(pid)["report"]["record"]
        self.assertEqual(rep["schema_version"], 3)
        for key in ("features", "qualifiers", "guard_clauses", "label_free", "training_data", "sampler_kind",
                    "generator_assets", "label_policy"):
            self.assertNotIn(key, rep)
        self.assertEqual(len(rep["known_limits"]), 7)

    def fresh_plain(self):
        from gatedtrain.canonical import sha256_bytes
        from test_an_keeper_intake import project_id
        pid = project_id("plain")
        self.state.open_project(pid)
        sealed = self.state.intake(pid, self.raw, sha256_bytes(self.raw))["sealed_id"]
        spec = scorers.resolve("sup")
        values = {"scorer": "sup", "scorer_params": {}, "direction": spec.direction, "margin": 0.05}
        self.state.confirm_metric(pid, values, "I will count x; the new model must beat the base model by more than 5 "
                                  "points.", os.getuid())
        self.plain_sealed = sealed
        return pid

    def plain_registration(self):
        spec = scorers.resolve("sup")
        return trust_stages._registration(
            {"scorer": "sup", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}, self.plain_sealed,
            {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}, arm(BASE)["sha256"],
            ("guardpack", GENERATOR), scorers.evaluator_entry(spec, {}))


class KeeperFeatureFieldsTest(unittest.TestCase):
    """`KeeperState._report_features` reads each capability's fields from the signed registration and the intake record."""

    def setUp(self):
        import shutil
        import tempfile
        from pathlib import Path
        from gatedtrain.ainative.keeper.state import KeeperState
        tmp = Path(tempfile.mkdtemp(prefix="gk-rep4-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "state").mkdir(mode=0o700)
        self.state = KeeperState(tmp / "state", owner_uid=os.getuid())
        self.addCleanup(self.state.close)

    def fields(self, full, rec=None, mode="separate_user", reg_record=None, gate=None):
        return self.state._report_features(rec or {"sealed_id": "sha256:" + "9" * 64}, full, reg_record or {},
                                           gate or {}, mode)

    def test_a_plain_registration_adds_nothing(self):
        self.assertEqual(self.fields(PLAIN), {})

    def test_label_free_names_the_statement_the_pack_and_who_allowed_it(self):
        import test_an_label_free as lf
        from test_an_sampler_kinds import _EP, install
        install(self, _EP("lfpack", None, pack.BATCH, label_policy="none", scorers={"lf_ack": lf.decl()}))
        entry = scorers.evaluator_entry(scorers.resolve("lf_ack"), {})
        full = {**PLAIN, "label_policy": "none", "evaluators": [entry],
                "base_model": {"scenario_pack": "lfpack", "generator": "lfpack_gen"}}
        got = self.fields(full)
        self.assertEqual(got["label_free"], {"statement": lf.STATEMENT, "pack": "lfpack",
                                             "allowed_by": texts.LABEL_FREE_ALLOWED_SEPARATE})
        self.assertEqual(got["label_policy"], "none")
        self.assertEqual([q["text"] for q in got["qualifiers"]], ["(no ground truth)"])
        same = self.fields(full, mode="same_user")
        self.assertEqual(same["label_free"]["allowed_by"], texts.LABEL_FREE_ALLOWED_SAME_USER)
        self.assertIn("an agent in that account can set it", same["label_free"]["allowed_by"])

    def test_training_data_by_reference_reports_the_statement_the_overlap_and_the_public_flag(self):
        rec = {"sealed_id": "sha256:" + "9" * 64, "overlap": {"key": "input", "n_checked": 40, "n_overlap": 0},
               "items_public": True, "released_input_hashes": []}
        full = {**PLAIN, "training_data": {"manifest_sha256": "sha256:" + "1" * 64, "size": 99, "n_files": 3,
                                           "items_public": True}}
        got = self.fields(full, rec)
        self.assertEqual(got["training_data"], {"manifest_sha256": "sha256:" + "1" * 64, "size": 99, "n_files": 3,
                                                "overlap": {"key": "input", "n_checked": 40, "n_overlap": 0},
                                                "items_public": True, "released_input_hashes": []})
        self.assertEqual([q["id"] for q in got["qualifiers"]], ["training_data", "public_items"])
        md = "\n".join(report4.render_sections(got))
        self.assertIn("overlap check on input: 0 of 40 sealed inputs", md)
        self.assertIn("items public: yes", md)

    def test_a_sampler_kind_reports_its_determinism_from_the_installed_pack(self):
        from test_an_sampler_kinds import SAMPLED, SEED_FREE, _EP, install
        install(self, _EP("diffpack", {"diffusion": SAMPLED, "control": SEED_FREE}))
        for kind, determinism in (("diffusion", "sampled"), ("control", "seed_free")):
            full = {**PLAIN, "sampler": {"kind": kind}, "sampler_schema_sha256": "sha256:" + "1" * 64,
                    "clause": {"eval_seeds": [1, 2]}}
            got = self.fields(full)["sampler_kind"]
            self.assertEqual((got["kind"], got["determinism"], got["samples_per_item"]), (kind, determinism, 2))

    def test_assets_are_listed_from_the_registration_when_the_keeper_has_no_lock_view(self):
        full = {**PLAIN, "generator_assets": {"ocr": "sha256:" + "a" * 64}, "environment_sha256": "sha256:" + "e" * 64}
        got = self.fields(full)["generator_assets"]
        self.assertEqual(got["assets"], [{"name": "ocr", "manifest_sha256": "sha256:" + "a" * 64}])
        self.assertEqual(got["text"], texts.ASSETS_HASHED)

    def test_the_lock_entries_are_listed_when_the_keeper_holds_the_lock(self):
        full = {**PLAIN, "generator_assets": {"ocr": "sha256:" + "a" * 64}, "environment_sha256": "sha256:" + "e" * 64}
        records = [{"name": "ocr", "kind": "evaluator_model", "manifest_sha256": "sha256:" + "a" * 64, "licence": "MIT",
                    "provenance": "p", "independence": "i", "added_by": "o", "added_on": "2026-12-01",
                    "user_added": False}]

        class Held:
            def asset_records(self, names):
                self.names = names
                return records
        self.state.inference = Held()
        self.assertEqual(self.fields(full)["generator_assets"]["assets"], records)
        self.assertEqual(self.state.inference.names, ["ocr"])


class VerifyAcceptsBothVersionsTest(unittest.TestCase):
    """`verify` states the capabilities of the signed registration: version 3 for none, version 4 with exactly them."""

    def envs(self, registration):
        return {"sha": {"kind": "registration", "record": {"hash": "sha256:" + "1" * 64, "registration": registration}}}

    def doc(self, version, **extra):
        return {"schema_version": version, "registration": {"hash": "sha256:" + "1" * 64}, "known_limits": [], **extra}

    def test_a_version_3_report_of_a_plain_project_passes(self):
        verify._check_features(self.envs(PLAIN), "r", self.doc(3))

    def test_a_version_3_report_of_a_project_that_used_a_capability_is_refused(self):
        with self.assertRaises(Refused) as cm:
            verify._check_features(self.envs({**PLAIN, "label_policy": "none"}), "r", self.doc(3))
        self.assertEqual(cm.exception.problems[0].rule, "AN-14")
        self.assertIn("label_free", cm.exception.problems[0].message)

    def test_a_version_4_report_must_list_exactly_the_capabilities(self):
        reg = {**PLAIN, "label_policy": "none"}
        fields = report4.build(features_=["label_free"], assets=None, kind=None, guard_clauses=None, training=None,
                               label_free={"statement": "s", "pack": "p", "allowed_by": "x"})
        good = self.doc(4, **fields, known_limits=report4.limits(fields))
        verify._check_features(self.envs(reg), "r", good)
        for bad in ({**good, "features": []}, {**good, "qualifiers": []}, {**good, "known_limits": []}):
            with self.subTest(bad=sorted(set(bad) ^ set(good)) or "limits"), self.assertRaises(Refused):
                verify._check_features(self.envs(reg), "r", bad)

    def test_a_version_4_report_of_a_plain_project_is_refused(self):
        with self.assertRaises(Refused):
            verify._check_features(self.envs(PLAIN), "r", self.doc(4, features=[]))


if __name__ == "__main__":
    unittest.main()
