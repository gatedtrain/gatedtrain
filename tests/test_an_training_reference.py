"""AN-42 (design 05 §18.13.5): training data by reference.

A pack may declare `training_data: "reference"`. The project then holds a manifest of the user's training examples
(a sorted list of the sha256 of each example's key, hashed), the intake takes the sealed-item file only and seals all
of it, the keeper's own function intersects the sealed inputs with the hashed key list (an `int`, never a label),
a nonzero overlap refuses with no way to accept it, and `items_public` follows the pack's declared sha256.
The pack's declaration comes to the keeper through the intake stage's statement (the project's training record) and is
checked against the installed pack at registration in both directions (design revision 32: a project does not know
its pack at intake).
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from _keeper import skip_unless_linux

from test_an_keeper_intake import project_id
from test_an_sampler_kinds import _EP, install
from gatedtrain.ainative import limits, project as project_mod, scorers, sealed_eval, trust_stages, trainingref
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper import server
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack


def rows(n: int, prefix: str = "q", label: str = "x") -> bytes:
    return b"".join(canonical_json({"input": f"{prefix}-{i}", "label": label}) + b"\n" for i in range(n))


def keys_of(prefix: str, n: int, field: str | None = None) -> list[str]:
    return sorted(trainingref.key_hash(f"{prefix}-{i}", field) for i in range(n))


def training(keys: list[str], *, overlap_key=None, public=None, size=1234, n_files=3) -> dict:
    keys = sorted(keys)
    sha, _ = trainingref.manifest(keys)
    return {"manifest_sha256": sha, "size": size, "n_files": n_files, "overlap_key": overlap_key,
            "public_items_sha256": public, "key_hashes": keys}


def tmpdir(case) -> Path:
    d = Path(tempfile.mkdtemp(prefix="gk-ref-"))
    case.addCleanup(shutil.rmtree, d, True)
    return d


class ManifestTest(unittest.TestCase):
    def test_key_of_an_input_is_its_canonical_json_or_one_named_field(self):
        self.assertEqual(trainingref.key_hash("abc", None), "sha256:" + __import__("hashlib").sha256(b'"abc"').hexdigest())
        self.assertEqual(trainingref.key_hash({"id": "k1", "x": 1}, "id"), trainingref.key_hash("k1", None))
        with self.assertRaises(ValueError):
            trainingref.key_hash({"x": 1}, "id")                 # no such field
        with self.assertRaises(ValueError):
            trainingref.key_hash("text", "id")                   # a field of a non-object input

    def test_the_manifest_is_the_hash_of_the_sorted_key_list_and_changes_with_it(self):
        keys = keys_of("a", 5)
        sha, n = trainingref.manifest(keys)
        self.assertEqual((sha, n), (sha256_bytes(canonical_json(keys)), 5))
        self.assertNotEqual(trainingref.manifest(keys_of("a", 4))[0], sha)       # a changed directory differs
        with self.assertRaises(ValueError):
            trainingref.manifest(list(reversed(keys)))                          # not sorted
        with self.assertRaises(ValueError):
            trainingref.manifest(["sha256:zz"])
        self.assertNotIn("/", canonical_json(keys).decode().replace("sha256:", ""))   # hashes only, no path

    def test_the_overlap_is_a_count_of_inputs_only(self):
        n_checked, n_overlap = trainingref.overlap([f"q-{i}" for i in range(10)], keys_of("q", 3), None)
        self.assertEqual((n_checked, n_overlap), (10, 3))
        self.assertTrue(all(type(v) is int for v in (n_checked, n_overlap)))
        import inspect
        self.assertEqual(list(inspect.signature(trainingref.overlap).parameters), ["inputs", "key_hashes", "field"])

    def test_the_caps(self):
        self.assertEqual((limits.MAX_OVERLAP_KEYS, limits.MAX_OVERLAP_KEY_BYTES), (200_000, 16 * limits.MIB))
        with self.assertRaises(ValueError):
            trainingref.manifest(["sha256:" + "0" * 64] * (limits.MAX_OVERLAP_KEYS + 1))


class DeclarationTest(unittest.TestCase):
    def read(self, **attrs):
        install(self, _EP("refpack", None, **attrs))
        return trust_stages.scenario_training_declarations()

    def test_a_reference_declaration_is_read(self):
        decl = self.read(training_data="reference", overlap_key="id", public_items_sha256="sha256:" + "a" * 64)
        self.assertEqual(dict(decl["refpack"]), {"overlap_key": "id", "public_items_sha256": "sha256:" + "a" * 64})
        self.assertEqual(dict(self.read(training_data="reference")["refpack"]),
                         {"overlap_key": None, "public_items_sha256": None})

    def test_intake_and_nothing_declare_nothing(self):
        self.assertEqual(dict(self.read(training_data="intake")), {})
        self.assertEqual(dict(self.read()), {})

    def test_malformed_declarations_name_the_pack_and_the_field(self):
        for attrs, field in (({"training_data": "elsewhere"}, "training_data"),
                             ({"training_data": True}, "training_data"),
                             ({"training_data": "reference", "overlap_key": "Bad Key"}, "overlap_key"),
                             ({"training_data": "reference", "overlap_key": 5}, "overlap_key"),
                             ({"training_data": "reference", "public_items_sha256": "abc"}, "public_items_sha256"),
                             ({"overlap_key": "id"}, "overlap_key"),
                             ({"training_data": "intake", "public_items_sha256": "sha256:" + "a" * 64},
                              "public_items_sha256")):
            with self.subTest(attrs):
                install(self, _EP("refpack", None, **attrs))
                with self.assertRaises(Refused) as cm:
                    trust_stages.scenario_training_declarations()
                p = cm.exception.problems[0]
                self.assertEqual(p.rule, "AN-42")
                self.assertIn("refpack", p.field + p.message)
                self.assertIn(field, p.field + p.message)


class ProjectTest(unittest.TestCase):
    def make(self, tr=None):
        d = tmpdir(self)
        data = d / "sealed.jsonl"
        data.write_bytes(rows(5))
        return project_mod.create_project(d / "p", goal="g", data=data, pipeline="p.yaml",
                                          budget={"gpu_hours": 1, "llm_usd": 0}, training=tr), d

    def test_creation_holds_the_manifest_and_no_path_or_key(self):
        keys = keys_of("t", 6)
        proj, d = self.make(training(keys, overlap_key="id", public="sha256:" + "a" * 64))
        self.assertEqual(proj.training_data, {"manifest_sha256": trainingref.manifest(keys)[0], "size": 1234,
                                              "n_files": 3, "overlap_key": "id",
                                              "public_items_sha256": "sha256:" + "a" * 64})
        again = project_mod.Project.load(proj.root)
        self.assertEqual(again.training_data, proj.training_data)
        self.assertEqual(again.read_training_keys(), keys)
        self.assertNotIn("key_hashes", (proj.root / "project.yaml").read_text())

    def test_a_project_without_it_is_unchanged(self):
        proj, _ = self.make()
        self.assertIsNone(proj.training_data)
        self.assertNotIn("training", (proj.root / "project.yaml").read_text())

    def test_the_key_list_must_match_its_manifest(self):
        keys = keys_of("t", 4)
        bad = training(keys)
        bad["manifest_sha256"] = "sha256:" + "0" * 64
        with self.assertRaises(Refused):
            self.make(bad)
        proj, _ = self.make(training(keys))
        (proj.root / project_mod.TRAINING_KEYS_FILE).write_text(json.dumps(keys[:2]))     # edited after creation
        with self.assertRaises(Refused):
            project_mod.Project.load(proj.root).read_training_keys()


@skip_unless_linux
class KeeperHarness(unittest.TestCase):
    def setUp(self):
        self.tmp = tmpdir(self)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        self.state = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.state.close)

    def intake(self, name, raw, tr, **kw):
        pid = project_id(name)
        self.state.open_project(pid)
        return pid, self.state.intake(pid, raw, sha256_bytes(raw), training=tr, **kw)

    def needed(self, n_rows: int) -> int:
        return sealed_eval.seal_all(rows(n_rows), sha256_bytes(rows(n_rows)), planning_alpha=PLANNING_ALPHA)["n_needed"]


class IntakeTest(KeeperHarness):
    def test_the_whole_file_is_sealed_with_no_training_part(self):
        n = self.needed(400)
        raw = rows(n + 20)
        pid, r = self.intake("p1", raw, training(keys_of("t", 50)))
        self.assertEqual(r["train_rows"], [])
        self.assertEqual(r["sealed_summary"]["n"], n + 20)                      # all of it, no split
        self.assertEqual(r["power"]["n_sealed"], n + 20)
        self.assertEqual(r["power"]["n_unique"], n + 20)
        self.assertTrue(r["power"]["conclusive_expected"])
        self.assertEqual(r["sealed_summary"]["training_data"]["manifest_sha256"], training(keys_of("t", 50))["manifest_sha256"])
        self.assertIs(r["sealed_summary"]["items_public"], False)
        rec = self.state._intake_record(sha256_bytes(raw))
        self.assertEqual(rec["released_input_hashes"], [])
        self.assertEqual(rec["overlap"], {"key": "input", "n_checked": n + 20, "n_overlap": 0})
        self.assertEqual(rec["training_data"], {"manifest_sha256": training(keys_of("t", 50))["manifest_sha256"],
                                                "size": 1234, "n_files": 3})
        self.assertNotIn("key_hashes", json.dumps(rec))                         # the list is not kept in the record

    def test_the_power_statement_uses_the_files_size_and_a_small_file_needs_the_acceptance(self):
        raw = rows(30)
        with self.assertRaises(Refused) as cm:
            self.intake("p1", raw, training(keys_of("t", 5)))
        p = cm.exception.problems[0]
        self.assertEqual((p.rule, p.field), ("AN-6", "accept_inconclusive"))
        self.assertIn("30 sealed", p.message)                                   # the file's size, not a share of it
        _, r = self.intake("p2", raw, training(keys_of("t", 5)), accept_inconclusive=True)
        self.assertFalse(r["power"]["conclusive_expected"])
        self.assertEqual(r["power"]["n_sealed"], 30)

    def test_the_size_limit_applies_to_the_sealed_file_only(self):
        big_list = training(keys_of("t", 2000))                                  # a long list does not count against it
        self.intake("p1", rows(self.needed(400) + 1), big_list)
        self.state.open_project(project_id("p2"))
        with self.assertRaises(Refused) as cm:
            self.state.intake(project_id("p2"), b"x" * (limits.MAX_DATA_BYTES + 1), "sha256:" + "0" * 64,
                              training=big_list)
        self.assertEqual(cm.exception.problems[0].rule, "AN-6")

    def test_overlap_refuses_with_the_count_and_no_argument_accepts_it(self):
        n = self.needed(400)
        raw = rows(n + 5)
        tr = training(keys_of("q", 3) + keys_of("t", 40))
        tr["key_hashes"] = sorted(tr["key_hashes"])
        tr["manifest_sha256"] = trainingref.manifest(tr["key_hashes"])[0]
        for extra in ({}, {"accept_inconclusive": True}):
            with self.subTest(extra), self.assertRaises(Refused) as cm:
                self.intake("p1", raw, tr, **extra)
            p = cm.exception.problems[0]
            self.assertEqual(p.rule, "AN-42")
            self.assertIn("3 of the", p.message)
            self.assertNotIn("q-0", p.message + p.fix)                          # no input text
        self.assertIsNone(self.state._intake_record(sha256_bytes(raw)))         # nothing was stored
        with self.assertRaises(Refused) as cm:                                   # no accept-overlap argument exists
            server.OPS["intake"](type("K", (), {"state": self.state})(), project_id("p1"),
                                 {"data_b64": "", "data_sha256": "sha256:" + "0" * 64, "accept_overlap": True}, os.getuid())
        self.assertIn("accept_overlap", cm.exception.problems[0].field)

    def test_the_key_list_must_match_the_projects_manifest_and_the_caps(self):
        raw = rows(self.needed(400) + 5)
        tr = training(keys_of("t", 10))
        bad = dict(tr, manifest_sha256="sha256:" + "0" * 64)
        with self.assertRaises(Refused) as cm:
            self.intake("p1", raw, bad)
        self.assertEqual(cm.exception.problems[0].rule, "AN-42")
        unsorted = dict(tr, key_hashes=list(reversed(tr["key_hashes"])))
        with self.assertRaises(Refused):
            self.intake("p2", raw, unsorted)
        for broken in ({"size": -1}, {"n_files": True}, {"overlap_key": 3}, {"public_items_sha256": "x"},
                       {"extra": 1}):
            with self.subTest(broken), self.assertRaises(Refused):
                self.intake("p3", raw, dict(tr, **broken))
        with self.assertRaises(Refused):
            self.intake("p4", raw, {k: v for k, v in tr.items() if k != "key_hashes"})

    def test_an_overlap_key_field(self):
        n = self.needed(400)
        raw = b"".join(canonical_json({"input": {"id": f"q-{i}", "t": "z"}, "label": "x"}) + b"\n" for i in range(n + 5))
        keys = sorted(trainingref.key_hash(f"q-{i}", None) for i in range(2))
        tr = training(keys, overlap_key="id")
        with self.assertRaises(Refused) as cm:
            self.intake("p1", raw, tr)
        self.assertIn("2 of the", cm.exception.problems[0].message)
        ok = training(keys_of("t", 5), overlap_key="id")
        _, r = self.intake("p2", raw, ok)
        self.assertEqual(self.state._intake_record(sha256_bytes(raw))["overlap"]["key"], "field:id")

    def test_public_items_follow_the_declared_hash_and_no_caller_flag(self):
        raw = rows(self.needed(400) + 5)
        _, r = self.intake("p1", raw, training(keys_of("t", 5), public=sha256_bytes(raw)))
        self.assertIs(r["sealed_summary"]["items_public"], True)
        self.assertIs(self.state._intake_record(sha256_bytes(raw))["items_public"], True)
        raw2 = rows(self.needed(400) + 6, prefix="z")
        _, r2 = self.intake("p2", raw2, training(keys_of("t", 5), public="sha256:" + "a" * 64))
        self.assertIs(r2["sealed_summary"]["items_public"], False)
        with self.assertRaises(Refused):
            self.intake("p3", raw2, dict(training(keys_of("t", 5)), items_public=True))

    def test_a_reference_intake_after_an_ordinary_one_that_released_an_input_refuses_by_count(self):
        raw_a = rows(900)
        pid = project_id("first")
        self.state.open_project(pid)
        self.state.intake(pid, raw_a, sha256_bytes(raw_a))                       # an AN-6 intake releases training rows
        released = len(self.state._released)
        self.assertGreater(released, 0)
        raw_b = rows(900, label="y")                                             # same inputs, other bytes
        with self.assertRaises(Refused) as cm:
            self.intake("second", raw_b, training(keys_of("t", 5)))
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-16")
        self.assertIn(f"{released}", p.message)
        self.assertNotIn("q-", p.message)

    def test_a_reference_intake_of_only_released_inputs_refuses(self):
        """Inputs that were released as training (none sealed earlier) are refused on their own."""
        raw_a = rows(900)
        pid = project_id("first")
        self.state.open_project(pid)
        self.state.intake(pid, raw_a, sha256_bytes(raw_a))
        released_ids = [i for i in range(900) if sha256_bytes(canonical_json(f"q-{i}")) in self.state._released]
        self.assertTrue(released_ids)
        only_released = b"".join(canonical_json({"input": f"q-{i}", "label": "y"}) + b"\n" for i in released_ids)
        with self.assertRaises(Refused) as cm:
            self.intake("second", only_released, training(keys_of("t", 5)), accept_inconclusive=True)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-16")
        self.assertIn(f"{len(released_ids)} of the {len(released_ids)}", p.message)      # all released, none sealed

    def test_a_public_benchmark_is_sealed_once_and_the_second_sealing_is_refused(self):
        raw = rows(self.needed(400) + 5)
        self.intake("p1", raw, training(keys_of("t", 5), public=sha256_bytes(raw)))
        same_inputs = rows(self.needed(400) + 5, label="y")                      # a reordered or relabelled copy
        with self.assertRaises(Refused) as cm:
            self.intake("p2", same_inputs, training(keys_of("t", 5)))
        self.assertEqual(cm.exception.problems[0].rule, "AN-16")

    def test_the_same_file_by_a_second_project_is_reused_with_its_own_overlap_check(self):
        n = self.needed(400)
        raw = rows(n + 5)
        self.intake("p1", raw, training(keys_of("t", 5)))
        _, r = self.intake("p2", raw, training(keys_of("u", 7)))
        self.assertTrue(r["reused"])
        with self.assertRaises(Refused) as cm:                                   # another list that overlaps
            self.intake("p3", raw, training(keys_of("q", 2) + keys_of("v", 5)))
        self.assertEqual(cm.exception.problems[0].rule, "AN-42")

    def test_a_set_sealed_by_reference_is_not_reused_by_an_ordinary_intake_and_back(self):
        raw = rows(self.needed(400) + 5)
        self.intake("p1", raw, training(keys_of("t", 5)))
        pid = project_id("plain")
        self.state.open_project(pid)
        with self.assertRaises(Refused) as cm:
            self.state.intake(pid, raw, sha256_bytes(raw))
        self.assertEqual(cm.exception.problems[0].rule, "AN-42")


class RegisterTest(KeeperHarness):
    """The registration carries `training_data` and is checked against the pack's declaration in both directions."""

    def setUp(self):
        super().setUp()
        self.pack_attrs = {"training_data": "reference", "overlap_key": None}
        self.install()
        self.raw = rows(self.needed(400) + 5)
        self.tr = training(keys_of("t", 8))
        self.pid, r = self.intake("p1", self.raw, self.tr)
        self.sealed = r["sealed_id"]
        from test_an_keeper_intake import confirm_args
        args = confirm_args()
        sentence = args.pop("sentence")
        self.state.confirm_metric(self.pid, args, sentence, os.getuid())

    def install(self):
        install(self, _EP("refpack", None, pack.BATCH, **self.pack_attrs))

    def registration(self, **kw):
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
        td = {"manifest_sha256": self.tr["manifest_sha256"], "size": 1234, "n_files": 3, "items_public": False}
        kw.setdefault("training_data", td)
        return trust_stages._registration(v, self.sealed, dep, "sha256:" + "b" * 64, ("refpack", "refpack_gen"),
                                          scorers.evaluator_entry(spec, {}), **kw)

    def refused(self, reg, text):
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-42", p)
        self.assertIn(text, p.field + p.message)

    def test_a_matching_registration_is_accepted(self):
        self.state.register(self.pid, self.registration())

    def test_a_generator_of_another_pack_is_refused_at_register(self):
        """The registered pack and generator are one pair the keeper serves, as for a sampler kind."""
        install(self, _EP("refpack", None, pack.BATCH, **self.pack_attrs), _EP("otherpack", None))
        reg = self.registration()
        reg["base_model"] = {**reg["base_model"], "generator": "otherpack_gen"}
        self.refused(reg, "generator")

    def test_missing_wrong_and_surplus_training_data(self):
        self.refused(self.registration(training_data=None), "training_data")
        wrong = {"manifest_sha256": "sha256:" + "0" * 64, "size": 1234, "n_files": 3, "items_public": False}
        self.refused(self.registration(training_data=wrong), "training_data")
        self.refused(self.registration(training_data={**self.registration()["training_data"], "items_public": True}),
                     "items_public")

    def test_the_pack_and_the_set_must_agree_both_ways(self):
        self.pack_attrs = {"training_data": "intake"}                       # the pack has none, the set is a reference
        self.install()
        self.refused(self.registration(), "training_data")
        self.pack_attrs = {"training_data": "reference", "overlap_key": "id"}      # another key than the intake used
        self.install()
        self.refused(self.registration(), "overlap_key")

    def test_a_pack_that_wants_reference_refuses_a_set_sealed_with_a_split(self):
        raw = rows(900, prefix="w")
        pid = project_id("plain")
        self.state.open_project(pid)
        r = self.state.intake(pid, raw, sha256_bytes(raw))
        from test_an_keeper_intake import confirm_args
        args = confirm_args()
        sentence = args.pop("sentence")
        self.state.confirm_metric(pid, args, sentence, os.getuid())
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        reg = trust_stages._registration(v, r["sealed_id"], {"sampler": dict(pack.SAMPLER),
                                                             "eval_seeds": list(pack.EVAL_SEEDS)},
                                         "sha256:" + "b" * 64, ("refpack", "refpack_gen"),
                                         scorers.evaluator_entry(spec, {}))
        with self.assertRaises(Refused) as cm:
            self.state.register(pid, reg)
        self.assertEqual(cm.exception.problems[0].rule, "AN-42")

    def test_public_items_are_checked_against_the_packs_declared_hash(self):
        self.pack_attrs = {"training_data": "reference", "public_items_sha256": sha256_bytes(self.raw)}
        self.install()
        self.refused(self.registration(), "items_public")                  # the pack says public, the set says not

    def test_a_campaign_refuses_a_project_of_this_kind(self):
        reg = self.registration()
        doc = {"sealed_id": self.sealed, "enrolment": None, "project_id": self.pid}
        for kw in ({"regression": ({}, {})}, {"closing": {"claim": {}, "confirmation": None}}):
            with self.subTest(kw), self.assertRaises(Refused) as cm:
                self.state._check_registration(doc, {}, reg, **kw)
            self.assertEqual(cm.exception.problems[0].rule, "AN-42")

    def test_no_path_in_any_signed_record(self):
        self.state.register(self.pid, self.registration())
        blob = b"".join(p.read_bytes() for p in self.dir.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl"))
        self.assertNotIn(str(self.tmp).encode(), blob)


class InProcessTest(unittest.TestCase):
    def test_the_in_process_backend_refuses_a_project_with_training_data(self):
        d = tmpdir(self)
        data = d / "s.jsonl"
        data.write_bytes(rows(5))
        proj = project_mod.create_project(d / "p", goal="g", data=data, pipeline="p.yaml",
                                          budget={"gpu_hours": 1, "llm_usd": 0}, training=training(keys_of("t", 3)))
        with self.assertRaises(Refused) as cm:
            trust_stages.refuse_reference_in_process(proj)
        self.assertEqual(cm.exception.problems[0].rule, "AN-42")


if __name__ == "__main__":
    unittest.main()
