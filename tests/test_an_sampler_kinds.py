"""AN-39 (design 05 §18.13.2): sampler kinds declared by a scenario pack.

A pack declares `sampler_schemas = {kind: {keys, determinism, max_draws, seconds_per_item_seed, provenance}}`. The
registration holds `sampler: {kind, ...keys}` and `sampler_schema_sha256`; the keeper checks keys, types and bounds
against the installed pack, runs AN-26's control-seed check for a `seed_free` kind only, and refuses a registration
whose time budget cannot fit the generator's time limit. A sampler without `kind`, or with `kind: llm`, is today's.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from _keeper import skip_unless_linux
from _support import FIXTURES

from test_an_keeper_attempts import TOY, arm
from test_an_keeper_intake import confirm_args, project_id
from gatedtrain import registration as registration_mod
from gatedtrain.ainative import batch, limits, scorers, sealed_eval, trust_stages
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper.inference import InferenceConfig, KeeperInference
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack
from gatedtrain.testing.fake_runtime import FakeRuntime, subprocess_handler

IMAGE = "sha256:" + "1" * 64
ENV_SHA = "sha256:" + "e" * 64                  # the keeper's environment hash in the in-process tests
SEED_SCRIPT = FIXTURES / "ainative" / "seed_dependent_generate.py"
PROVENANCE = {"source": "owner measurement on the target GPU", "n": 20, "date": "2026-12-01"}
SAMPLED = {"keys": {"guidance": {"type": "number", "min": 0.0, "max": 20.0},
                    "steps": {"type": "int", "min": 1, "max": 100},
                    "scheduler": {"type": "enum", "values": ["ddim", "euler"]},
                    "fp16": {"type": "bool"}},
           "determinism": "sampled", "max_draws": 4, "seconds_per_item_seed": 0.25, "provenance": PROVENANCE}
SEED_FREE = {"keys": {"gain": {"type": "number", "min": 0.0, "max": 1.0}},
             "determinism": "seed_free", "max_draws": 1, "seconds_per_item_seed": 0.5, "provenance": PROVENANCE}
RESERVED = ("name", "kind", "decoding", "temperature", "max_new_tokens", "top_p", "enable_thinking", "seeds")
SAMPLER_OK = {"kind": "diffusion", "guidance": 7.5, "steps": 30, "scheduler": "ddim", "fp16": True}
CONTROL_OK = {"kind": "control", "gain": 0.5}


def tmpdir(case: unittest.TestCase) -> Path:
    d = Path(tempfile.mkdtemp(prefix="gk-kinds-"))
    case.addCleanup(shutil.rmtree, d, True)
    return d


def schema_hash(schema: dict) -> str:
    return sha256_bytes(canonical_json(schema))


class _EP:
    """An entry point whose pack carries `sampler_schemas` and one batch generator."""

    value = "pack:SCENARIO"

    def __init__(self, name: str, schemas, gen: batch.BatchGenerator | None = None, **extra) -> None:
        self.name = name
        self.schemas = schemas
        self.gen = gen or pack.BATCH
        self.extra = extra

    def load(self):
        attrs = {"name": self.name, "generators": {}, "pipeline": None, "scorers": {},
                 "batch_generators": {f"{self.name}_gen": self.gen}, **self.extra}
        ns = SimpleNamespace(**attrs)
        if self.schemas is not None:
            ns.sampler_schemas = self.schemas
        return ns


def install(case: unittest.TestCase, *eps) -> None:
    original = trust_stages._scenario_entry_points
    trust_stages._scenario_entry_points = lambda: list(eps)
    trust_stages._reset_scenario_snapshot()
    case.addCleanup(trust_stages._reset_scenario_snapshot)
    case.addCleanup(setattr, trust_stages, "_scenario_entry_points", original)


class DeclarationTest(unittest.TestCase):
    """The pack's `sampler_schemas` is read, frozen and validated when the packs load (pack and field named)."""

    def load(self, schemas, name="diffpack"):
        install(self, _EP(name, schemas))
        return trust_stages.scenario_sampler_schemas()

    def refused(self, schemas, text: str, name="diffpack") -> None:
        install(self, _EP(name, schemas))
        with self.assertRaises(Refused) as cm:
            trust_stages.scenario_sampler_schemas()
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-39")
        self.assertIn(name, p.field + p.message)               # the pack is named
        self.assertIn(text, p.field + p.message)               # and the field
        self.assertNotIn("Traceback", p.message)

    def test_a_valid_declaration_is_read_and_frozen(self):
        found = self.load({"diffusion": SAMPLED, "control": SEED_FREE})
        pack_name, schema = found["diffusion"]
        self.assertEqual(pack_name, "diffpack")
        self.assertEqual(schema["determinism"], "sampled")
        with self.assertRaises(TypeError):
            schema["determinism"] = "seed_free"
        with self.assertRaises(TypeError):
            schema["keys"]["steps"]["max"] = 10 ** 6

    def test_the_hash_is_the_canonical_json_of_the_declared_schema(self):
        self.load({"diffusion": SAMPLED})
        self.assertEqual(trust_stages.sampler_schema_sha256("diffusion"), schema_hash(SAMPLED))
        with self.assertRaises(KeyError):
            trust_stages.sampler_schema_sha256("nope")

    def test_a_pack_without_schemas_changes_nothing(self):
        self.assertEqual(dict(self.load(None)), {})
        self.assertEqual(dict(self.load({})), {})

    def test_reserved_names_and_the_kind_llm_are_refused(self):
        for name in RESERVED:
            with self.subTest(name):
                bad = copy.deepcopy(SAMPLED)
                bad["keys"][name] = {"type": "bool"}
                self.refused({"diffusion": bad}, name)
        self.refused({"llm": SAMPLED}, "llm")

    def test_a_key_named_decoding_cannot_switch_the_control_check(self):
        bad = copy.deepcopy(SEED_FREE)
        bad["keys"]["decoding"] = {"type": "enum", "values": ["greedy"]}
        self.refused({"control": bad}, "decoding")

    def test_types_bounds_and_shape(self):
        cases = {
            "string type": ("keys", {"x": {"type": "string"}}),
            "list type": ("keys", {"x": {"type": "list"}}),
            "int without bounds": ("keys", {"x": {"type": "int"}}),
            "int bounds reversed": ("keys", {"x": {"type": "int", "min": 5, "max": 1}}),
            "int float bounds": ("keys", {"x": {"type": "int", "min": 0.5, "max": 1}}),
            "number nan": ("keys", {"x": {"type": "number", "min": float("nan"), "max": 1}}),
            "number inf": ("keys", {"x": {"type": "number", "min": 0, "max": float("inf")}}),
            "number bool bound": ("keys", {"x": {"type": "number", "min": True, "max": 1}}),
            "enum empty": ("keys", {"x": {"type": "enum", "values": []}}),
            "enum not text": ("keys", {"x": {"type": "enum", "values": [1, 2]}}),
            "enum duplicates": ("keys", {"x": {"type": "enum", "values": ["a", "a"]}}),
            "bool with bounds": ("keys", {"x": {"type": "bool", "min": 0}}),
            "unknown spec field": ("keys", {"x": {"type": "bool", "default": True}}),
            "empty keys": ("keys", {}),
            "bad key name": ("keys", {"Bad Key": {"type": "bool"}}),
            "keys not a mapping": ("keys", ["a"]),
            "bad determinism": ("determinism", "random"),
            "draws zero": ("max_draws", 0),
            "draws bool": ("max_draws", True),
            "draws above the framework bound": ("max_draws", limits.MAX_SAMPLED_DRAWS + 1),
            "seconds zero": ("seconds_per_item_seed", 0),
            "seconds nan": ("seconds_per_item_seed", float("nan")),
            "seconds bool": ("seconds_per_item_seed", True),
            "provenance missing field": ("provenance", {"source": "x", "n": 1}),
            "provenance bad date": ("provenance", {"source": "x", "n": 1, "date": "2026-02-30"}),
            "provenance n zero": ("provenance", {"source": "x", "n": 0, "date": "2026-12-01"}),
            "provenance control char": ("provenance", {"source": "x\ny", "n": 1, "date": "2026-12-01"}),
        }
        for label, (field, value) in cases.items():
            with self.subTest(label):
                bad = copy.deepcopy(SAMPLED)
                bad[field] = value
                self.refused({"diffusion": bad}, field)

    def test_missing_and_unknown_top_level_fields(self):
        for field in ("keys", "determinism", "max_draws", "seconds_per_item_seed", "provenance"):
            with self.subTest(field):
                bad = copy.deepcopy(SAMPLED)
                del bad[field]
                self.refused({"diffusion": bad}, field)
        bad = copy.deepcopy(SAMPLED)
        bad["extra"] = 1
        self.refused({"diffusion": bad}, "extra")

    def test_seed_free_has_one_draw(self):
        bad = copy.deepcopy(SEED_FREE)
        bad["max_draws"] = 2
        self.refused({"control": bad}, "max_draws")

    def test_a_schemas_attribute_that_is_not_a_mapping_and_a_bad_kind_name(self):
        self.refused([SAMPLED], "sampler_schemas")
        self.refused({"Bad Kind": SAMPLED}, "Bad Kind")
        self.refused({"": SAMPLED}, "kind")

    def test_a_kind_declared_by_two_packs_is_refused(self):
        install(self, _EP("one", {"diffusion": SAMPLED}), _EP("two", {"diffusion": SAMPLED}))
        with self.assertRaises(Refused) as cm:
            trust_stages.scenario_sampler_schemas()
        self.assertEqual(cm.exception.problems[0].rule, "AN-39")

    def test_the_framework_constant_is_pinned(self):
        self.assertEqual(limits.MAX_SAMPLED_DRAWS, 8)


class GreedyIsTheLlmTestOnly(unittest.TestCase):
    def test_is_greedy_keys_on_the_llm_sampler(self):
        self.assertTrue(registration_mod.is_greedy({"name": "x", "decoding": "greedy"}))
        self.assertTrue(registration_mod.is_greedy({"kind": "llm", "decoding": "greedy"}))
        self.assertFalse(registration_mod.is_greedy({"kind": "diffusion", "decoding": "greedy"}))
        self.assertFalse(registration_mod.is_greedy({"kind": "diffusion"}))


class SentenceTest(unittest.TestCase):
    """AN-18 for a kind: the sentence names the kind, its determinism, every value and the samples per item."""

    def test_the_clause_names_everything(self):
        text = trust_stages.sampler_clause(SAMPLER_OK, SAMPLED, [11, 12])
        for part in ("diffusion", "sampled", "guidance 7.5", "steps 30", "scheduler ddim", "fp16 true",
                     "2 samples per item", "11, 12"):
            self.assertIn(part, text)
        free = trust_stages.sampler_clause(CONTROL_OK, SEED_FREE, [5])
        for part in ("control", "seed_free", "gain 0.5", "1 sample per item"):
            self.assertIn(part, free)

    def test_keeper_confirmation_carries_the_clause(self):
        decision = {"scorer": "exact_match", "margin": 0.05}
        _, plain = trust_stages.keeper_confirmation(decision, 399)
        _, with_kind = trust_stages.keeper_confirmation(decision, 399, sampling=trust_stages.sampler_clause(
            SAMPLER_OK, SAMPLED, [11, 12]))
        self.assertIn(plain.rstrip("."), with_kind)
        self.assertIn("guidance 7.5", with_kind)
        self.assertNotIn("guidance", plain)


class CheckContentsTest(unittest.TestCase):
    """The generic registration check: the LLM path is unchanged, a kind skips it and is checked by the keeper."""

    def reg(self, sampler, **extra):
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": sampler, "eval_seeds": [11, 12]}
        doc = trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64,
                                         ("synthetic", pack.BATCH_GENERATOR), scorers.evaluator_entry(spec, {}))
        doc.update(extra)
        return doc

    def problems(self, sampler, **extra):
        return registration_mod.check_contents(self.reg(sampler, **extra), greedy_allowed=True)

    def test_llm_sampler_without_kind_and_with_kind_llm_pass(self):
        self.assertEqual(self.problems(dict(pack.SAMPLER)), [])
        self.assertEqual(self.problems({**pack.SAMPLER, "kind": "llm"}), [])

    def test_kind_llm_with_a_schema_hash_is_refused(self):
        p = self.problems({**pack.SAMPLER, "kind": "llm"}, sampler_schema_sha256="sha256:" + "c" * 64)
        self.assertTrue(any("sampler_schema_sha256" in x.field for x in p))
        p = self.problems(dict(pack.SAMPLER), sampler_schema_sha256="sha256:" + "c" * 64)
        self.assertTrue(any("sampler_schema_sha256" in x.field for x in p))

    def test_a_kind_sampler_passes_the_generic_check_with_its_hash(self):
        self.assertEqual(self.problems(dict(SAMPLER_OK), sampler_schema_sha256="sha256:" + "c" * 64), [])

    def test_a_kind_sampler_without_a_hash_or_with_a_nested_value_is_refused(self):
        self.assertTrue(self.problems(dict(SAMPLER_OK)))
        self.assertTrue(self.problems({**SAMPLER_OK, "nested": {"a": 1}}, sampler_schema_sha256="sha256:" + "c" * 64))
        self.assertTrue(self.problems({**SAMPLER_OK, "lst": [1]}, sampler_schema_sha256="sha256:" + "c" * 64))
        self.assertTrue(self.problems({"kind": "", "x": 1}, sampler_schema_sha256="sha256:" + "c" * 64))

    def test_a_kind_sampler_does_not_run_the_llm_or_greedy_checks(self):
        p = self.problems({**SAMPLER_OK, "decoding": "greedy"}, sampler_schema_sha256="sha256:" + "c" * 64)
        self.assertFalse(any(x.rule == "REG-GREEDY" for x in p))


@skip_unless_linux
class KeeperHarness(unittest.TestCase):
    """An in-process keeper with a fake runtime and a pack that declares kinds; the generator is the seed-dependent
    script unless `script` says otherwise."""

    script: Path | None = SEED_SCRIPT
    time_limit_s = 600

    def setUp(self):
        self.tmp = tmpdir(self)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        self.out = self.tmp / "out"
        self.out.mkdir(mode=0o755)
        dsock = self.tmp / "dockerd"
        dsock.mkdir(mode=0o700)
        self.sock = dsock / "docker.sock"
        self.sock.write_bytes(b"")
        self.gen = dataclasses.replace(pack.BATCH, script=self.script or pack.BATCH.script,
                                       time_limit_s=self.time_limit_s)
        self.schemas = {"diffusion": SAMPLED, "control": SEED_FREE}
        self.install_pack()
        self.rt = FakeRuntime({IMAGE: subprocess_handler}, image_ids={IMAGE: IMAGE}, socket=str(self.sock))
        self.clock = _Clock()
        self.ki = KeeperInference(InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}"), self.rt, self.dir,
                                  probe=_Probe(), sleep=self.clock.sleep, clock=self.clock)
        self.ki._dist_files = frozenset({os.path.realpath(self.gen.script)})     # the test script stands for a pack file
        self.state = KeeperState(self.dir, owner_uid=os.getuid(), inference=self.ki)
        self.state.environment_sha256 = ENV_SHA                 # `serve` sets it from the signed environment record
        self.addCleanup(self.state.close)
        self.pid = project_id("p1")
        self.state.open_project(self.pid)
        r = self.state.intake(self.pid, TOY, sha256_bytes(TOY))
        self.sealed, self.train = r["sealed_id"], r["train_rows"]
        args = confirm_args()
        sentence = args.pop("sentence")
        self.state.confirm_metric(self.pid, args, sentence, os.getuid())
        self.base = self.model([self.write(self.out / "base", {})], "base")

    def install_pack(self) -> None:
        install(self, _EP("diffpack", self.schemas, self.gen))

    @staticmethod
    def write(where: Path, table: dict) -> dict:
        where.mkdir(parents=True, exist_ok=True)
        os.chmod(where, 0o755)
        data = json.dumps(table, sort_keys=True).encode()
        (where / "table.json").write_bytes(data)
        return {"path": str(where / "table.json"), "sha256": sha256_bytes(data)}

    @staticmethod
    def model(files, label, variant=None) -> dict:
        rec = {"schema": trust_stages.SCHEMA_MODEL_REF, "schema_version": 1, "generator": "diffpack_gen",
               "label": label, "files": files}
        if variant:
            rec["variant"] = variant
        return rec

    def registration(self, sampler=None, seeds=(11, 12), schema=None, **extra) -> dict:
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        sampler = dict(SAMPLER_OK if sampler is None else sampler)
        dep = {"sampler": sampler, "eval_seeds": list(seeds)}
        doc = trust_stages._registration(v, self.sealed, dep, arm(self.base)["sha256"], ("diffpack", "diffpack_gen"),
                                         scorers.evaluator_entry(spec, {}),
                                         environment_sha256=ENV_SHA if sampler.get("kind") not in (None, "llm") else None,
                                         sampler_schema_sha256=schema_hash(
                                             self.schemas[sampler["kind"]] if schema is None else schema)
                                         if sampler.get("kind") not in (None, "llm") else None)
        doc.update(extra)
        self.confirm_sampling(sampler, seeds)
        return doc

    def confirm_sampling(self, sampler: dict, seeds, *, with_clause: bool = True, margin: float = 0.05) -> None:
        """The owner's confirmation for this project: with the keeper's clause for the sampler, as `keeper confirm`
        shows it (AN-39)."""
        kind = sampler.get("kind")
        if kind in (None, "llm"):
            return
        try:
            schema = trust_stages.scenario_sampler_schemas()[kind][1]
            clause = trust_stages.sampler_clause(sampler, schema, list(seeds))
        except (KeyError, TypeError):             # an unknown kind or a missing key: register refuses it before this
            return
        sentence = "I will count exact matches" + (f"; {clause}." if with_clause else ".")
        args = confirm_args(margin=margin)
        args.pop("sentence")
        self.state.confirm_metric(self.pid, args, sentence, os.getuid())

    def refused_register(self, reg: dict, text: str, rule="AN-39") -> None:
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, rule, p)
        self.assertIn(text, p.field + p.message)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])           # nothing spent

    def candidate(self, variant="c") -> dict:
        return self.model([self.write(self.out / variant, {"x": "y"})], "candidate", variant)

    def evaluate(self, reg_hash: str, variant="c") -> dict:
        return self.state.evaluate(self.pid, reg_hash, arm(self.base), arm(self.candidate(variant)))


class _Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class _Probe:
    def used_mib(self):
        return 0


class RegisterTest(KeeperHarness):
    def test_a_declared_kind_registers_and_is_stored(self):
        h = self.state.register(self.pid, self.registration())["hash"]
        stored = self.state.registration(self.pid, h)
        reg = stored["registration"] if "registration" in stored else stored
        self.assertEqual(reg["sampler"], SAMPLER_OK)
        self.assertEqual(reg["sampler_schema_sha256"], schema_hash(SAMPLED))

    def test_unknown_missing_and_ill_typed_keys_are_refused_with_the_field_name(self):
        bad = {
            "unknown kind": ({**SAMPLER_OK, "kind": "ghost"}, "kind"),
            "unknown key": ({**SAMPLER_OK, "extra": 1}, "sampler.extra"),
            "missing key": ({k: v for k, v in SAMPLER_OK.items() if k != "steps"}, "sampler.steps"),
            "str for int": ({**SAMPLER_OK, "steps": "30"}, "sampler.steps"),
            "bool for int": ({**SAMPLER_OK, "steps": True}, "sampler.steps"),
            "float for int": ({**SAMPLER_OK, "steps": 30.5}, "sampler.steps"),
            "int for bool": ({**SAMPLER_OK, "fp16": 1}, "sampler.fp16"),
            "str for number": ({**SAMPLER_OK, "guidance": "7.5"}, "sampler.guidance"),
            "bool for number": ({**SAMPLER_OK, "guidance": True}, "sampler.guidance"),
            "enum value": ({**SAMPLER_OK, "scheduler": "heun"}, "sampler.scheduler"),
            "enum type": ({**SAMPLER_OK, "scheduler": 1}, "sampler.scheduler"),
            "int below": ({**SAMPLER_OK, "steps": 0}, "sampler.steps"),
            "int above": ({**SAMPLER_OK, "steps": 101}, "sampler.steps"),
            "number below": ({**SAMPLER_OK, "guidance": -0.1}, "sampler.guidance"),
            "number above": ({**SAMPLER_OK, "guidance": 20.5}, "sampler.guidance"),
            "nested": ({**SAMPLER_OK, "guidance": {"a": 1}}, "sampler.guidance"),
            "list": ({**SAMPLER_OK, "guidance": [1.0]}, "sampler.guidance"),
        }
        for label, (sampler, field) in bad.items():
            with self.subTest(label):
                reg = self.registration(sampler, schema=SAMPLED)
                if sampler["kind"] == "ghost":
                    reg["sampler_schema_sha256"] = schema_hash(SAMPLED)
                self._refuse_any(reg, field)

    def _refuse_any(self, reg: dict, field: str) -> None:
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        texts = " ".join(p.field + " " + p.message for p in cm.exception.problems)
        self.assertIn(field, texts)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])

    def test_a_non_finite_value_is_refused(self):
        from gatedtrain.ainative import samplerkinds
        for bad in (float("inf"), float("nan")):
            problems = samplerkinds.check_sampler({**SAMPLER_OK, "guidance": bad}, SAMPLED)
            self.assertEqual([p.field for p in problems], ["registration.sampler.guidance"])
        with self.assertRaises(Refused):                       # and no signed record can carry one
            self.state.register(self.pid, self.registration({**SAMPLER_OK, "guidance": float("inf")}))

    def test_a_schema_hash_that_differs_from_the_installed_pack_is_refused(self):
        widened = copy.deepcopy(SAMPLED)
        widened["keys"]["steps"]["max"] = 10 ** 6
        reg = self.registration(schema=widened)
        self.refused_register(reg, "sampler_schema_sha256")
        reg = self.registration()
        del reg["sampler_schema_sha256"]
        self._refuse_any(reg, "sampler_schema_sha256")

    def test_kind_and_greedy_decoding_together_are_refused(self):
        reg = self.registration()
        reg["sampler"] = {**reg["sampler"], "decoding": "greedy"}
        self._refuse_any(reg, "decoding")

    def test_seed_free_has_exactly_one_seed(self):
        self.state.register(self.pid, self.registration(CONTROL_OK, seeds=(5,)))
        self.refused_register(self.registration(CONTROL_OK, seeds=(5, 6)), "eval_seeds")

    def test_sampled_seed_count_is_bounded_by_max_draws(self):
        self.state.register(self.pid, self.registration(seeds=(1, 2, 3, 4)))
        self.refused_register(self.registration(seeds=(1, 2, 3, 4, 5)), "max_draws")

    def test_the_time_budget_is_checked_before_any_spend(self):
        n = len(self.state._items(self.sealed))
        slow = dict(SAMPLED, seconds_per_item_seed=(self.time_limit_s / n) * 0.6)      # 2 passes: 1.2 x the limit
        self.schemas["diffusion"] = slow
        self.install_pack()
        self.refused_register(self.registration(seeds=(1, 2), schema=slow), "seconds_per_item_seed")
        self.state.register(self.pid, self.registration(seeds=(1,), schema=slow))         # one pass fits

    def test_the_time_budget_counts_the_control_pass_of_a_seed_free_kind(self):
        n = len(self.state._items(self.sealed))
        edge = dict(SEED_FREE, seconds_per_item_seed=(self.time_limit_s / n) * 0.6)       # 1 seed + control = 2 passes
        self.schemas["control"] = edge
        self.install_pack()
        self.refused_register(self.registration(CONTROL_OK, seeds=(5,), schema=edge), "seconds_per_item_seed")

    def test_a_kind_registers_the_keepers_environment_hash_and_the_llm_sampler_does_not(self):
        """Design 05 §18.13.1: any project that uses a capability of this revision registers `environment_sha256`."""
        reg = self.registration()
        del reg["environment_sha256"]
        self.refused_register(reg, "environment_sha256", rule="AN-38")
        self.refused_register(self.registration(environment_sha256="sha256:" + "f" * 64), "environment_sha256",
                              rule="AN-38")
        llm = self.registration(dict(pack.SAMPLER))
        self.assertNotIn("environment_sha256", llm)               # a registration that uses nothing is unchanged

    def test_the_llm_sampler_is_checked_as_before(self):
        reg = self.registration(dict(pack.SAMPLER))
        self.assertNotIn("sampler_schema_sha256", reg)
        self.state.register(self.pid, reg)

    def test_a_kind_needs_a_batch_generator(self):
        install(self, _EP("diffpack", self.schemas, self.gen))
        reg = self.registration()
        reg["base_model"] = {"model_ref_sha256": reg["base_model"]["model_ref_sha256"]}      # names no generator
        self._refuse_any(reg, "generator")

    def test_a_campaign_refuses_a_pack_that_declares_a_kind(self):
        reg = self.registration()
        doc = {"sealed_id": self.sealed, "enrolment": None, "project_id": self.pid}
        for kw in ({"regression": ({}, {})}, {"closing": {"claim": {}, "confirmation": None}}):
            with self.subTest(kw), self.assertRaises(Refused) as cm:
                self.state._check_registration(doc, {}, reg, **kw)
            self.assertEqual(cm.exception.problems[0].rule, "AN-39")
        doc = {**doc, "enrolment": {"campaign_id": "c"}}
        with self.assertRaises(Refused) as cm:
            self.state._check_registration(doc, {}, reg)
        self.assertEqual(cm.exception.problems[0].rule, "AN-39")


class ConfirmationTest(KeeperHarness):
    """The agent chooses the values of a kind, so the owner's confirmation must show them and the
    keeper must refuse to register a kind without a confirmation that carries the clause it recomputes."""

    def refused_conf(self, reg):
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-39")
        self.assertIn("confirmation", p.field + p.message)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])

    def reg_without_confirming(self, sampler=None, seeds=(11, 12)):
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        s = dict(SAMPLER_OK if sampler is None else sampler)
        return trust_stages._registration(v, self.sealed, {"sampler": s, "eval_seeds": list(seeds)},
                                          arm(self.base)["sha256"], ("diffpack", "diffpack_gen"),
                                          scorers.evaluator_entry(spec, {}), environment_sha256=ENV_SHA,
                                          sampler_schema_sha256=schema_hash(SAMPLED))

    def test_a_kind_is_not_registered_without_the_clause_in_the_confirmation(self):
        self.refused_conf(self.reg_without_confirming())                       # no confirmation at all
        self.confirm_sampling(SAMPLER_OK, (11, 12), with_clause=False)         # the generic sentence only
        self.refused_conf(self.reg_without_confirming())

    def test_a_clause_for_other_values_or_seeds_does_not_count(self):
        self.confirm_sampling({**SAMPLER_OK, "steps": 5}, (11, 12))            # the owner saw steps 5, not 30
        self.refused_conf(self.reg_without_confirming())
        self.confirm_sampling(SAMPLER_OK, (11,))                               # one sample, not two
        self.refused_conf(self.reg_without_confirming())

    def test_a_prefix_of_the_confirmed_seed_list_does_not_count(self):
        """The clause is matched as a whole, so a seed list that is a prefix of the confirmed one (11, 1
        against 11, 12; 12 against 1234) is not what the owner saw."""
        self.confirm_sampling(SAMPLER_OK, (11, 12))
        self.refused_conf(self.reg_without_confirming(seeds=(11, 1)))
        self.confirm_sampling(SAMPLER_OK, (1234,))
        self.refused_conf(self.reg_without_confirming(seeds=(12,)))

    def test_the_clause_in_a_confirmation_of_another_margin_does_not_count(self):
        """The confirmation that shows the clause must be the one that matches the registration."""
        self.confirm_sampling(SAMPLER_OK, (11, 12), with_clause=False)                 # margin 0.05, no clause
        self.confirm_sampling(SAMPLER_OK, (11, 12), margin=0.10)                       # the clause, another margin
        self.refused_conf(self.reg_without_confirming())

    def test_the_exact_clause_registers(self):
        self.confirm_sampling(SAMPLER_OK, (11, 12))
        self.state.register(self.pid, self.reg_without_confirming())

    def test_the_llm_sampler_needs_no_clause(self):
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        reg = trust_stages._registration(v, self.sealed, {"sampler": dict(pack.SAMPLER), "eval_seeds": [11, 12]},
                                         arm(self.base)["sha256"], ("diffpack", "diffpack_gen"),
                                         scorers.evaluator_entry(spec, {}))
        args = confirm_args()
        sentence = args.pop("sentence")
        self.state.confirm_metric(self.pid, args, sentence, os.getuid())
        self.state.register(self.pid, reg)

    def test_keeper_confirm_shows_the_projects_clause(self):
        """The CLI path: the sentence `keeper confirm` records is built from the project's deployment."""
        from gatedtrain.ainative import project as project_mod
        d = tmpdir(self)
        data = d / "d.jsonl"
        data.write_bytes(b'{"input": "a", "label": "x"}\n')
        proj = project_mod.create_project(d / "p", goal="g", data=data, pipeline="p.yaml",
                                          budget={"gpu_hours": 1, "llm_usd": 0})
        self.assertIsNone(trust_stages.sampling_clause_of_project(proj))      # no deployment yet
        dep = {"schema": trust_stages.SCHEMA_DEPLOYMENT, "schema_version": 1, "sampler": dict(SAMPLER_OK),
               "eval_seeds": [11, 12]}
        ref = proj.write_artifact("choose", "deployment", dep, trust_stages.SCHEMA_DEPLOYMENT)
        proj.append_attempt({"stage": "choose", "attempt": 1, "key": "k", "event": "done",
                             "outputs": {"deployment": {"stage": ref.stage, "name": ref.name, "schema": ref.schema,
                                                        "sha256": ref.sha256, "path": ref.path}}})
        clause = trust_stages.sampling_clause_of_project(proj)
        self.assertEqual(clause, trust_stages.sampler_clause(SAMPLER_OK, trust_stages.scenario_sampler_schemas()
                                                              ["diffusion"][1], [11, 12]))
        self.assertIn("steps 30", clause)

    def _deployment_row(self, proj, sampler, seeds, attempt):
        dep = {"schema": trust_stages.SCHEMA_DEPLOYMENT, "schema_version": 1, "sampler": dict(sampler),
               "eval_seeds": list(seeds)}
        ref = proj.write_artifact("choose", f"deployment{attempt}", dep, trust_stages.SCHEMA_DEPLOYMENT)
        proj.append_attempt({"stage": "choose", "attempt": attempt, "key": f"k{attempt}", "event": "done",
                             "outputs": {"deployment": {"stage": ref.stage, "name": ref.name, "schema": ref.schema,
                                                        "sha256": ref.sha256, "path": ref.path}}})

    def _confirm_command(self, proj):
        """Run `gatedtrain keeper confirm --yes` in process with the keeper stubbed; return the sentence handed to it."""
        from unittest import mock
        from gatedtrain import cli
        from gatedtrain.ainative.keeper import modes
        seen = {}

        class _Trust:
            keeper_mode = modes.SAME_USER

            def __init__(self, project):
                pass

            def sealed_summary(self):
                return {"n": 40}

            def confirm_metric(self, values, sentence):
                seen["sentence"] = sentence
                return {"payload": {}, "signature": "s"}
        decision = tmpdir(self) / "decision.json"
        decision.write_text(json.dumps({"metric_confirmed": True, "scorer": "exact_match", "margin": 0.05}))
        args = SimpleNamespace(root=str(proj.root), decision=str(decision), yes=True, json=True, command="keeper confirm")
        with mock.patch("gatedtrain.ainative.keeper_trust.KeeperTrust", _Trust), \
                mock.patch("gatedtrain.ainative.signing.envelope_sha256", lambda env: "0" * 64), \
                mock.patch("sys.stdout"):
            code = cli.cmd_keeper_confirm(args)
        self.assertEqual(code, 0)
        return seen["sentence"]

    def test_the_keeper_confirm_command_hands_the_clause_to_the_keeper(self):
        """The command itself (not the helper) records a sentence that carries the project's clause."""
        from gatedtrain.ainative import project as project_mod
        d = tmpdir(self)
        data = d / "d.jsonl"
        data.write_bytes(b'{"input": "a", "label": "x"}\n')
        proj = project_mod.create_project(d / "p", goal="g", data=data, pipeline="p.yaml",
                                          budget={"gpu_hours": 1, "llm_usd": 0})
        self._deployment_row(proj, SAMPLER_OK, [11, 12], 1)
        want = trust_stages.sampler_clause(SAMPLER_OK, trust_stages.scenario_sampler_schemas()["diffusion"][1],
                                           [11, 12])
        self.assertIn(f"{want}.", self._confirm_command(proj))

    def test_the_clause_is_that_of_the_last_deployment(self):
        """With two deployment records the owner is shown the latest one, the one that gets registered."""
        from gatedtrain.ainative import project as project_mod
        d = tmpdir(self)
        data = d / "d.jsonl"
        data.write_bytes(b'{"input": "a", "label": "x"}\n')
        proj = project_mod.create_project(d / "p", goal="g", data=data, pipeline="p.yaml",
                                          budget={"gpu_hours": 1, "llm_usd": 0})
        self._deployment_row(proj, {**SAMPLER_OK, "steps": 5}, [11], 1)
        self._deployment_row(proj, SAMPLER_OK, [11, 12], 2)
        clause = trust_stages.sampling_clause_of_project(proj)
        self.assertIn("steps 30", clause)
        self.assertIn("seeds 11, 12", clause)
        self.assertIn(clause, self._confirm_command(proj))

    def test_a_pack_b_generator_cannot_run_under_pack_as_kind(self):
        """The generator must be a batch generator of the pack that declares the kind."""
        install(self, _EP("diffpack", self.schemas, self.gen), _EP("otherpack", None, self.gen))
        reg = self.reg_without_confirming()
        reg["base_model"] = {**reg["base_model"], "scenario_pack": "otherpack", "generator": "otherpack_gen"}
        self.confirm_sampling(SAMPLER_OK, (11, 12))
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        self.assertEqual(cm.exception.problems[0].rule, "AN-39")
        self.assertIn("generator", cm.exception.problems[0].field)


class SeedFreeFailClosedTest(unittest.TestCase):
    def test_a_kind_the_pack_no_longer_declares_is_treated_as_seed_free(self):
        """The control check is the safe default for a registered kind that has no schema now."""
        install(self, _EP("diffpack", {}))
        self.assertIs(KeeperState._seed_free({"sampler": {"kind": "ghost"}}), True)
        self.assertIsNone(KeeperState._seed_free({"sampler": dict(pack.SAMPLER)}))
        install(self, _EP("diffpack", {"diffusion": SAMPLED, "control": SEED_FREE}))
        self.assertIs(KeeperState._seed_free({"sampler": {"kind": "diffusion"}}), False)
        self.assertIs(KeeperState._seed_free({"sampler": {"kind": "control"}}), True)

    def test_the_control_failure_does_not_call_the_registration_greedy(self):
        """The wording for a seed_free kind says what the registration is."""
        try:
            sealed_eval._check_control({"clause": {"eval_seeds": [1, 2]}, "sampler": {"kind": "control"}}, None)
        except Refused as exc:
            self.assertNotIn("a greedy registration", exc.problems[0].message)
        else:
            self.fail("two seeds must be refused")


class SchemaBoundsTest(unittest.TestCase):
    """Bounds stay inside the canonical-JSON range, and a huge integer is a refusal, not an exception."""

    def test_check_sampler_does_not_raise_on_a_huge_integer(self):
        from gatedtrain.ainative import samplerkinds
        problems = samplerkinds.check_sampler({**SAMPLER_OK, "guidance": 10 ** 400}, SAMPLED)
        self.assertEqual([p.field for p in problems], ["registration.sampler.guidance"])

    def test_a_schema_bound_beyond_the_canonical_range_is_a_pack_load_refusal(self):
        for field, value in (("keys", {"x": {"type": "int", "min": 0, "max": 10 ** 20}}),
                             ("keys", {"x": {"type": "number", "min": -1e300, "max": 1e300}}),
                             ("seconds_per_item_seed", 10 ** 20)):
            with self.subTest(field, value=str(value)[:30]):
                bad = copy.deepcopy(SAMPLED)
                bad[field] = value
                install(self, _EP("diffpack", {"diffusion": bad}))
                with self.assertRaises(Refused) as cm:
                    trust_stages.scenario_sampler_schemas()
                self.assertEqual(cm.exception.problems[0].rule, "AN-39")


class ClauseBoundTest(unittest.TestCase):
    """A kind whose worst-case confirmation clause cannot fit the sentence cap is refused when the pack
    loads, not left to a registration that can never be confirmed."""

    def test_a_kind_whose_clause_can_exceed_the_cap_is_a_pack_load_refusal(self):
        from gatedtrain.ainative import samplerkinds
        text = "x" * (samplerkinds.MAX_TEXT - 2)
        wide = copy.deepcopy(SAMPLED)
        wide["keys"] = {f"k{i}": {"type": "enum", "values": [text + "a", text + "b"]} for i in range(32)}
        install(self, _EP("diffpack", {"diffusion": wide}))
        with self.assertRaises(Refused) as cm:
            trust_stages.scenario_sampler_schemas()
        self.assertEqual(cm.exception.problems[0].rule, "AN-39")
        self.assertIn("clause", cm.exception.problems[0].message)

    def test_the_worst_case_clause_of_a_normal_kind_is_far_inside_the_cap(self):
        from gatedtrain.ainative import samplerkinds
        from gatedtrain.ainative.keeper.state import MAX_SENTENCE_CHARS
        self.assertLessEqual(samplerkinds.MAX_CLAUSE_CHARS * 2, MAX_SENTENCE_CHARS)
        for schema in (SAMPLED, SEED_FREE):
            self.assertLess(samplerkinds.worst_clause_chars("diffusion", schema), samplerkinds.MAX_CLAUSE_CHARS // 4)

    def test_the_worst_case_is_at_least_every_real_clause(self):
        from gatedtrain.ainative import samplerkinds
        real = samplerkinds.clause({**SAMPLER_OK, "guidance": 12.3457, "steps": 100}, SAMPLED, [10 ** 15, -10 ** 15, 3, 4])
        self.assertGreaterEqual(samplerkinds.worst_clause_chars("diffusion", SAMPLED), len(real))


class EvaluateSeedDependentTest(KeeperHarness):
    """The generator's output depends on its seed."""

    def test_a_seed_dependent_generator_registered_seed_free_is_refused_at_its_first_evaluation(self):
        h = self.state.register(self.pid, self.registration(CONTROL_OK, seeds=(5,)))["hash"]
        with self.assertRaises(RefusedAfterSpend) as cm:                    # the check working: after the grant
            self.evaluate(h)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-26")
        self.assertNotRegex(p.message, r"\d+ of \d+")                        # no count of items that differ
        self.assertLess(self.state.alpha(self.pid)["wealth"], 0.0475)       # alpha was spent

    def test_the_same_generator_registered_sampled_passes_the_run(self):
        h = self.state.register(self.pid, self.registration(seeds=(1, 2)))["hash"]
        att = self.evaluate(h)
        self.assertIn("attempt_id", att)
        self.assertEqual(len(self.rt.runs), 2)                               # one container per arm, no control pass
        sent = json.loads(self.sampler_text)
        self.assertEqual(sent["seeds"], [1, 2])
        self.assertEqual(sent["sampler"], SAMPLER_OK)                        # the generator gets it unchanged

    def setUp(self):
        super().setUp()
        self.sampler_text = ""
        original = self.ki.run_batch

        def spy(gen, model, items, sampler, seeds):
            self.sampler_text = json.dumps({"sampler": sampler, "seeds": seeds})
            return original(gen, model, items, sampler, seeds)
        self.ki.run_batch = spy

    def test_a_changed_environment_refuses_evaluate_before_the_grant_and_costs_no_alpha(self):
        h = self.state.register(self.pid, self.registration(seeds=(1, 2)))["hash"]
        before = self.state.alpha(self.pid)
        self.state.environment_sha256 = "sha256:" + "d" * 64        # a pack upgrade: the schema may have changed
        with self.assertRaises(Refused) as cm:
            self.evaluate(h)
        self.assertNotIsInstance(cm.exception, RefusedAfterSpend)
        self.assertEqual(cm.exception.problems[0].rule, "AN-38")
        self.assertEqual(self.state.alpha(self.pid), before)
        self.assertEqual(self.rt.runs, [])

    def test_the_baseline_key_includes_the_sampler(self):
        h = self.state.register(self.pid, self.registration(seeds=(1, 2)))["hash"]
        full = self.state._stored_registration(self.pid, h)["registration"]
        ev = full["evaluators"][0]
        key = self.state._baseline_key(arm(self.base)["sha256"], full, ev)
        other = {**full, "sampler": {**full["sampler"], "steps": 31}}
        self.assertNotEqual(key, self.state._baseline_key(arm(self.base)["sha256"], other, ev))


class EvaluateSeedFreeTest(KeeperHarness):
    """A seed-free generator (the synthetic table script) passes AN-26's control pass for a `seed_free` kind."""

    script = None

    def test_a_seed_independent_generator_passes_and_the_control_runs_in_the_same_container(self):
        calls = []
        original = self.ki.run_batch

        def spy(gen, model, items, sampler, seeds):
            calls.append(list(seeds))
            return original(gen, model, items, sampler, seeds)
        self.ki.run_batch = spy
        h = self.state.register(self.pid, self.registration(CONTROL_OK, seeds=(5,)))["hash"]
        att = self.evaluate(h)
        self.assertIn("attempt_id", att)
        self.assertEqual(len(calls), 2)                                      # baseline and candidate
        for seeds in calls:
            self.assertEqual(len(seeds), 2)                                  # the registered seed and one control
            self.assertIn(5, seeds)


if __name__ == "__main__":
    unittest.main()
