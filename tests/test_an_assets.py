"""AN-38 (design 05 §18.13.1): generator assets, the owner-side asset lock and the keeper's check of them.

A batch generator may declare `assets`: read-only directories (an evaluator model's weights, base weights, a
simulator's code) that the keeper mounts at `/assets/<name>` and nothing else. The owner's lock holds each asset's
manifest hash with provenance; the keeper checks the directory's ownership, its manifest (at start) and a stat
fingerprint (before each run); the registration binds the assets and the keeper's environment hash.

The tests use `FakeRuntime` and an in-process `KeeperState`; no Docker, no GPU, no network.
"""

from __future__ import annotations

import dataclasses
import inspect
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from _keeper import skip_unless_linux

from test_an_keeper_attempts import TOY, arm
from test_an_keeper_intake import confirm_args, intake_args, project_id
from gatedtrain.ainative import assetlock, batch, scorers, trust_stages
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper import envcheck, server
from gatedtrain.ainative.keeper.inference import InferenceConfig, KeeperInference
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack
from gatedtrain.testing.fake_runtime import FakeRuntime, subprocess_handler

IMAGE = "sha256:" + "1" * 64
ENV_SHA = "sha256:" + "e" * 64                  # the keeper's environment hash in the in-process tests
HERE = Path(__file__).resolve().parent
DATE = "2026-12-04"
# The baseline cache key of `_baseline_key` for the fixed input of the test below, from the 0.8.1 code (`f056f1c`).
GOLDEN_BASELINE_KEY = "sha256:6773df7f35f1bcd8a328437fa736d805089759fb5ee8a864990777ab7b081126"


def tmpdir(case: unittest.TestCase) -> Path:
    d = Path(tempfile.mkdtemp(prefix="gk-assets-"))
    case.addCleanup(shutil.rmtree, d, True)
    return d


def docker_socket(root: Path) -> Path:
    d = root / "dockerd"
    d.mkdir(mode=0o700)
    sock = d / "docker.sock"
    sock.write_bytes(b"")
    return sock


class Clock:
    """A fake monotonic clock that `sleep` advances (the fake runtime's containers run on its time)."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.t += s


class Probe:
    def used_mib(self) -> int | None:
        return 0


def make_asset(base: Path, name: str, files: dict[str, bytes] | None = None) -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o755)
    for rel, data in (files or {"weights.bin": b"w" * 64, "cfg/config.json": b"{}"}).items():
        f = d / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        os.chmod(f, 0o644)
        os.chmod(f.parent, 0o755)
    return d


def manifest(d: Path) -> str:
    return envcheck.eval_tree_record(d)["files_sha256"]


def entry(name: str, kind: str, d: Path, **kw) -> dict:
    doc = {"name": name, "kind": kind, "manifest_sha256": manifest(d), "licence": "Apache-2.0",
           "provenance": "built by the owner from a public checkpoint", "independence": "built without the sealed items",
           "added_by": "owner", "added_on": DATE}
    doc.update(kw)
    return doc


def write_lock(path: Path, entries: list[dict], **kw) -> Path:
    doc = {"schema": assetlock.LOCK_SCHEMA, "schema_version": assetlock.SCHEMA_VERSION, "assets": entries}
    doc.update(kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    os.chmod(path, 0o644)
    return path


class LockTest(unittest.TestCase):
    """The lock file: schema, trust rule, no path, no widening."""

    def setUp(self):
        self.tmp = tmpdir(self)
        self.assets = self.tmp / "assets"
        self.d = make_asset(self.assets, "ocr")
        self.e = entry("ocr", "evaluator_model", self.d)
        self.path = self.tmp / "lock" / "assets.json"

    def load(self, doc=None, *, keeper_uid=None, mode=0o644):
        if doc is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
        os.chmod(self.path, mode)
        return assetlock.load_lock(self.path, keeper_uid=os.getuid() if keeper_uid is None else keeper_uid)

    def lock(self, entries=None, **kw) -> dict:
        return {"schema": assetlock.LOCK_SCHEMA, "schema_version": assetlock.SCHEMA_VERSION,
                "assets": [self.e] if entries is None else entries, **kw}

    def refused(self, doc, **kw) -> Refused:
        with self.assertRaises(Refused) as cm:
            self.load(doc, **kw)
        self.assertEqual({p.rule for p in cm.exception.problems}, {"AN-38"})
        return cm.exception

    def test_a_valid_lock(self):
        lk = self.load(self.lock())
        self.assertEqual(list(lk.entries), ["ocr"])
        self.assertEqual(lk.entries["ocr"].kind, "evaluator_model")
        self.assertEqual(lk.sha256, "sha256:" + __import__("hashlib").sha256(self.path.read_bytes()).hexdigest())
        self.assertFalse(lk.root_owned)                      # a file in the test user's account: `user_added`
        self.assertTrue(lk.user_added("ocr"))

    def test_the_three_kinds_only(self):
        for kind in ("evaluator_model", "base_weights", "environment_code"):
            self.load(self.lock([{**self.e, "kind": kind}]))
        self.refused(self.lock([{**self.e, "kind": "weights"}]))

    def test_schema_and_version(self):
        self.refused({**self.lock(), "schema": "gatedtrain.image-lock"})
        self.refused({**self.lock(), "schema_version": 2})
        self.refused({**self.lock(), "schema_version": True})
        self.refused({**self.lock(), "extra": 1})
        self.refused({"schema": assetlock.LOCK_SCHEMA, "schema_version": 1})

    def test_unknown_missing_and_path_fields(self):
        self.refused(self.lock([{**self.e, "note": "x"}]))
        self.refused(self.lock([{**self.e, "path": "/somewhere"}]))          # the lock holds no path
        gone = dict(self.e)
        del gone["independence"]
        self.refused(self.lock([gone]))

    def test_bad_dates(self):
        for bad in ("2026-02-30", "2026-1-1", "٢٠٢٦-٠١-٠١", "yesterday", 5):
            with self.subTest(bad=bad):
                self.refused(self.lock([{**self.e, "added_on": bad}]))

    def test_duplicate_names_and_bad_names(self):
        self.refused(self.lock([self.e, dict(self.e)]))
        for bad in ("", "A", "a/b", "../x", ".hidden", "a b", "x" * 80):
            with self.subTest(bad=bad):
                self.refused(self.lock([{**self.e, "name": bad}]))

    def test_manifest_hash_shape(self):
        for bad in ("abc", "sha256:" + "A" * 64, "sha256:" + "1" * 63, None):
            with self.subTest(bad=bad):
                self.refused(self.lock([{**self.e, "manifest_sha256": bad}]))

    def test_free_text_is_one_printable_line(self):
        for field in ("licence", "provenance", "independence", "added_by"):
            for bad in ("two\nlines", "esc\x1b[31m", "tab\there", "", "x" * 600, "bell\x07", "line sep"):
                with self.subTest(field=field, bad=bad):
                    self.refused(self.lock([{**self.e, field: bad}]))

    def test_duplicate_json_keys_and_garbage(self):
        self.refused('{"schema": "x", "schema": "y"}')
        self.refused("not json")
        self.refused("[" * 5000)
        self.refused(" " * (assetlock.MAX_FILE_BYTES + 1))

    def test_a_lock_not_written_by_the_keeper_or_root_is_refused(self):
        self.refused(self.lock(), keeper_uid=os.getuid() + 1)

    def test_a_group_or_world_writable_lock_is_refused(self):
        for mode in (0o664, 0o646, 0o666):
            with self.subTest(mode=oct(mode)):
                self.refused(self.lock(), mode=mode)

    def test_a_link_or_fifo_or_directory_is_not_a_lock(self):
        self.load(self.lock())
        real = self.path.with_name("real.json")
        self.path.rename(real)
        self.path.symlink_to(real)
        with self.assertRaises(Refused):
            assetlock.load_lock(self.path, keeper_uid=os.getuid())
        self.path.unlink()
        os.mkfifo(self.path)
        with self.assertRaises(Refused):
            assetlock.load_lock(self.path, keeper_uid=os.getuid())
        self.path.unlink()
        self.path.mkdir()
        with self.assertRaises(Refused):
            assetlock.load_lock(self.path, keeper_uid=os.getuid())
        with self.assertRaises(Refused):
            assetlock.load_lock(self.tmp / "missing.json", keeper_uid=os.getuid())

    def test_no_widening_from_the_environment(self):
        src = inspect.getsource(assetlock)
        for forbidden in ("os.environ", "getenv", "expanduser", "Path.home", "XDG_"):
            self.assertNotIn(forbidden, src)                   # the environment and the user's home are never a source
        with self.assertRaises(TypeError):
            assetlock.load_lock()                               # no default path

    def test_one_name_one_place_constants(self):
        self.assertEqual(assetlock.KINDS, ("evaluator_model", "base_weights", "environment_code"))
        self.assertEqual(assetlock.LOCK_SCHEMA, "gatedtrain.asset-lock")
        self.assertEqual(batch.CONTAINER_ASSETS, "/assets")

    def test_machine_facts_scan(self):
        parts = ("/ho" + "me/", "/Us" + "ers/", "/m" + "nt/", "/me" + "dia/")        # not spelled out: this file is scanned
        facts = re.compile("|".join(parts) + r"|@[a-z0-9-]+\.(com|org|net)")
        for f in (HERE / "test_an_assets.py", Path(assetlock.__file__)):
            self.assertIsNone(facts.search(f.read_text(encoding="utf-8")), f.name)
        self.assertNotIn(str(self.tmp), self.path.read_text() if self.path.exists() else "")


class DeclarationTest(unittest.TestCase):
    """`BatchGenerator.assets`: names, no duplicates; the default is none."""

    def test_default_none_and_valid_names(self):
        self.assertEqual(pack.BATCH.assets, ())
        self.assertIsNone(pack.BATCH.baseline_asset)
        gen = dataclasses.replace(pack.BATCH, assets=("ocr", "base-1"), baseline_asset="base-1")
        self.assertEqual(gen.assets, ("ocr", "base-1"))

    def test_bad_declarations(self):
        for bad in (("a", "a"), ("A",), ("a/b",), "ocr", (1,), ("",)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dataclasses.replace(pack.BATCH, assets=bad)
        with self.assertRaises(ValueError):
            dataclasses.replace(pack.BATCH, assets=("a",), baseline_asset="b")     # baseline_asset must be declared
        with self.assertRaises(ValueError):
            dataclasses.replace(pack.BATCH, baseline_asset="a")

    def test_the_command_line_is_unchanged_by_assets(self):
        gen = dataclasses.replace(pack.BATCH, assets=("ocr",))
        self.assertEqual(batch.container_argv(gen), batch.container_argv(pack.BATCH))


class AssetDirTest(unittest.TestCase):
    """The keeper's check: ownership rule, manifest against the lock at start, fingerprint before each run."""

    def setUp(self):
        self.tmp = tmpdir(self)
        self.assets = self.tmp / "assets"
        self.d = make_asset(self.assets, "ocr")
        self.lock = write_lock(self.tmp / "lock" / "assets.json", [entry("ocr", "evaluator_model", self.d)])

    def problems(self, lock=None):
        return envcheck.asset_problems(self.assets, assetlock.load_lock(lock or self.lock, keeper_uid=os.getuid()),
                                       os.getuid())

    def test_clean(self):
        self.assertEqual(self.problems(), [])

    def test_all_problems_carry_the_asset_rule(self):
        os.chmod(self.d / "cfg", 0o777)
        problems = self.problems()
        self.assertTrue(problems)
        self.assertEqual({p.rule for p in problems}, {"AN-38"})

    def test_group_or_world_writable_directory_or_file(self):
        os.chmod(self.d / "cfg", 0o777)
        self.assertTrue(any("writable by every user" in p.message for p in self.problems()))
        os.chmod(self.d / "cfg", 0o755)
        os.chmod(self.d / "weights.bin", 0o666)
        self.assertTrue(any("writable by every user" in p.message for p in self.problems()))

    def test_a_directory_owned_by_another_uid_is_refused(self):
        problems = envcheck.asset_problems(self.assets, assetlock.load_lock(self.lock, keeper_uid=os.getuid()),
                                           os.getuid() + 1)
        self.assertTrue(any("owned by uid" in p.message for p in problems))

    def test_a_link_that_leaves_the_configured_directories(self):
        outside = self.tmp / "outside.txt"
        outside.write_text("x")
        (self.d / "evil").symlink_to(outside)
        self.assertTrue(any("resolves outside" in p.message for p in self.problems()))

    def test_a_link_to_a_sealed_path_of_the_state_directory(self):
        state = self.tmp / "state"
        (state / "sets").mkdir(parents=True)
        (state / "sets" / "items.json").write_text("sealed")
        (self.d / "peek").symlink_to(state / "sets" / "items.json")
        self.assertTrue(any("resolves outside" in p.message for p in self.problems()))

    def test_a_link_inside_the_asset_directories_is_allowed_and_in_the_manifest(self):
        (self.d / "alias").symlink_to("weights.bin")
        self.assertEqual(self.problems(write_lock(self.tmp / "l2.json", [entry("ocr", "evaluator_model", self.d)])), [])
        self.assertIn(["alias", "link:weights.bin"], self._pairs(self.d))

    @staticmethod
    def _pairs(d: Path) -> list:
        pairs = []
        for p in sorted(d.rglob("*")):
            if p.is_symlink():
                pairs.append([p.relative_to(d).as_posix(), "link:" + os.readlink(p)])
        return pairs

    def test_a_missing_directory(self):
        shutil.rmtree(self.d)
        self.assertTrue(any("does not exist" in p.message for p in self.problems()))

    def test_the_asset_directory_must_not_be_a_link(self):
        real = self.assets / "real"
        self.d.rename(real)
        self.d.symlink_to(real)
        self.assertTrue(any("not a directory" in p.message for p in self.problems()))

    def test_a_fifo_is_refused(self):
        os.mkfifo(self.d / "pipe")
        self.assertTrue(any("not a regular file" in p.message for p in self.problems()))

    def test_manifest_against_the_lock(self):
        (self.d / "weights.bin").write_bytes(b"other")
        problems = self.problems()
        self.assertTrue(any("manifest" in p.message and "ocr" in p.message for p in problems), problems)

    def test_the_manifest_form_is_the_eval_tree_form(self):
        self.assertEqual(manifest(self.d), envcheck.eval_tree_record(self.d)["files_sha256"])
        (self.d / "emptydir").mkdir()                          # no empty directory, no mode bit in the manifest
        self.assertEqual(manifest(self.d), self.e_manifest())
        os.chmod(self.d / "weights.bin", 0o755)
        self.assertEqual(manifest(self.d), self.e_manifest())

    def e_manifest(self) -> str:
        return json.loads(self.lock.read_text())["assets"][0]["manifest_sha256"]

    def test_fingerprint_changes_with_size_time_inode_and_node_set(self):
        base = envcheck.asset_fingerprint(self.d)
        self.assertEqual(envcheck.asset_fingerprint(self.d), base)
        f = self.d / "weights.bin"
        st = f.stat()
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        self.assertNotEqual(envcheck.asset_fingerprint(self.d), base)
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
        # restoring the mtime still leaves a different change time (ctime), which a user cannot set
        self.assertNotEqual(envcheck.asset_fingerprint(self.d), base)

    def test_fingerprint_of_a_replaced_directory_differs(self):
        base = envcheck.asset_fingerprint(self.d)
        copy = self.assets / "ocr-copy"
        shutil.copytree(self.d, copy)
        shutil.rmtree(self.d)
        copy.rename(self.d)                                    # same names, same bytes, a new inode
        self.assertNotEqual(envcheck.asset_fingerprint(self.d), base)
        self.assertEqual(manifest(self.d), self.e_manifest())  # the manifest alone would not notice


@skip_unless_linux
class MountTest(unittest.TestCase):
    """`KeeperInference` with an asset lock: start, signed record, the run spec's mounts, the stat comparison."""

    def setUp(self):
        self.tmp = tmpdir(self)
        self.state = self.tmp / "state"
        self.state.mkdir(mode=0o700)
        self.sock = docker_socket(self.tmp)
        self.assets = self.tmp / "assets"
        self.ocr = make_asset(self.assets, "ocr")
        self.base = make_asset(self.assets, "base", {"w.safetensors": b"s" * 32})
        self.lock = write_lock(self.tmp / "lock" / "assets.json", [entry("ocr", "evaluator_model", self.ocr),
                                                                  entry("base", "base_weights", self.base)])
        self.rt = FakeRuntime({IMAGE: subprocess_handler}, image_ids={IMAGE: IMAGE}, socket=str(self.sock))
        self.model_dir = self.state / "models" / "abc" / "candidate"
        self.model_dir.mkdir(parents=True, mode=0o700)
        data = json.dumps({"a": "x"}).encode()
        (self.model_dir / "table.json").write_bytes(data)
        self.model = {"files": [{"path": str(self.model_dir / "table.json"), "sha256": sha256_bytes(data)}]}

    def config(self, **kw) -> InferenceConfig:
        kw.setdefault("asset_lock", self.lock)
        kw.setdefault("asset_dir", self.assets)
        return InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}", **kw)

    def ki(self, **kw) -> KeeperInference:
        clock = Clock()
        return KeeperInference(self.config(**kw), self.rt, self.state, probe=Probe(), sleep=clock.sleep, clock=clock)

    def run_gen(self, ki, gen):
        return ki.run_batch(gen, self.model, [{"input": "a"}], dict(pack.SAMPLER), list(pack.EVAL_SEEDS))

    def gen(self, *names) -> batch.BatchGenerator:
        return dataclasses.replace(pack.BATCH, assets=tuple(names))

    def test_config_needs_both_options_and_plain_absolute_paths(self):
        with self.assertRaises(ValueError):
            InferenceConfig(image_id=IMAGE, docker_host="unix:///x", asset_lock=self.lock)
        with self.assertRaises(ValueError):
            InferenceConfig(image_id=IMAGE, docker_host="unix:///x", asset_dir=self.assets)
        for bad in (Path("relative"), Path("/a:b"), Path("/a,b")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.config(asset_dir=bad)
        self.assertEqual(self.config().asset_dir, self.assets)

    def test_the_run_spec_mounts_each_declared_asset_read_only_and_nothing_else(self):
        ki = self.ki()
        self.assertEqual(ki.start_problems(), [])
        self.run_gen(ki, pack.BATCH)                                           # no assets declared: nothing new
        self.run_gen(ki, self.gen("ocr", "base"))
        plain, with_assets = self.rt.runs
        self.assertEqual(plain.argv, with_assets.argv)                     # the command line is unchanged
        before = {m.container for m in plain.mounts}
        added = {m.container: m for m in with_assets.mounts if m.container not in before}
        self.assertEqual(set(added), {"/assets/ocr", "/assets/base"})
        for name, m in (("ocr", added["/assets/ocr"]), ("base", added["/assets/base"])):
            self.assertEqual((m.host, m.read_only), (str(self.assets / name), True))
        self.assertEqual({m.container for m in with_assets.mounts} - set(added), before)
        self.assertEqual((with_assets.network, with_assets.read_only_root), ("none", True))
        writable = [m.container for m in with_assets.mounts if not m.read_only]
        self.assertEqual(writable, ["/out"])

    def test_no_label_and_no_sealed_path_reach_the_container(self):
        ki = self.ki()
        self.run_gen(ki, self.gen("ocr"))
        (spec,) = self.rt.runs
        for m in spec.mounts:
            self.assertFalse(m.host.startswith(str(self.state / "sets")), m.host)
            self.assertFalse(m.host.startswith(str(self.state / "sealed")), m.host)

    def test_start_record_has_manifests_fingerprints_and_user_added(self):
        ki = self.ki()
        self.assertEqual(ki.start_problems(), [])
        env = ki.environment()["assets"]
        self.assertEqual(env["lock_sha256"], assetlock.load_lock(self.lock, keeper_uid=os.getuid()).sha256)
        self.assertEqual(env["lock_root_owned"], False)
        rows = {r["name"]: r for r in env["assets"]}
        self.assertEqual(set(rows), {"ocr", "base"})
        self.assertEqual(rows["ocr"]["manifest_sha256"], manifest(self.ocr))
        self.assertEqual(rows["ocr"]["fingerprint_sha256"], envcheck.asset_fingerprint(self.ocr))
        self.assertEqual((rows["ocr"]["kind"], rows["ocr"]["user_added"]), ("evaluator_model", True))
        self.assertEqual(env["note"], assetlock.HASHED_AT_START)           # what the report says it is

    def test_no_asset_option_no_record_key(self):
        ki = KeeperInference(InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}"), self.rt, self.state)
        self.assertNotIn("assets", ki.environment())

    def test_start_refuses_a_directory_that_differs_from_the_lock(self):
        (self.ocr / "weights.bin").write_bytes(b"changed")
        problems = self.ki().start_problems()
        self.assertTrue(any(p.rule == "AN-38" and "manifest" in p.message for p in problems), problems)

    def test_start_refuses_a_missing_directory_and_a_bad_lock(self):
        shutil.rmtree(self.base)
        self.assertTrue(any(p.rule == "AN-38" for p in self.ki().start_problems()))
        os.chmod(self.lock, 0o666)
        self.assertTrue(any(p.rule == "AN-38" for p in self.ki().start_problems()))

    def test_ready_refuses_an_asset_the_lock_does_not_hold(self):
        ki = self.ki()
        ki.start_problems()
        with self.assertRaises(Refused) as cm:
            ki.ready(self.gen("nope"))
        self.assertEqual(cm.exception.problems[0].rule, "AN-38")

    def test_no_lock_configured_refuses_a_generator_with_assets(self):
        ki = KeeperInference(InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}"), self.rt, self.state)
        with self.assertRaises(Refused) as cm:
            ki.ready(self.gen("ocr"))
        self.assertEqual(cm.exception.problems[0].rule, "AN-38")

    def test_ready_refuses_a_changed_directory_before_the_grant(self):
        ki = self.ki()
        ki.start_problems()
        ki.ready(self.gen("ocr"))
        with open(self.ocr / "weights.bin", "ab") as f:
            f.write(b"x")                                                   # size, mtime and ctime change
        with self.assertRaises(Refused) as cm:
            ki.ready(self.gen("ocr"))
        self.assertEqual(cm.exception.problems[0].rule, "AN-38")
        self.assertNotIn(str(self.tmp), cm.exception.problems[0].message)

    def test_a_directory_replaced_after_start_is_refused(self):
        ki = self.ki()
        ki.start_problems()
        copy = self.assets / "ocr-copy"
        shutil.copytree(self.ocr, copy)
        shutil.rmtree(self.ocr)
        copy.rename(self.ocr)
        with self.assertRaises(Refused):
            ki.ready(self.gen("ocr"))
        self.assertEqual(self.rt.runs, [])

    def test_a_symlink_swap_is_refused(self):
        ki = self.ki()
        ki.start_problems()
        twin = self.assets / "twin"
        shutil.copytree(self.ocr, twin)
        shutil.rmtree(self.ocr)
        self.ocr.symlink_to(twin)                  # same manifest through the link; the directory itself is a link
        with self.assertRaises(Refused):
            ki.ready(self.gen("ocr"))

    def test_the_second_comparison_after_the_grant_is_a_crash(self):
        ki = self.ki()
        ki.start_problems()
        with open(self.ocr / "weights.bin", "ab") as f:
            f.write(b"x")
        with self.assertRaises(Refused) as cm:                              # run_batch is called after the grant
            self.run_gen(ki, self.gen("ocr"))
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-9")                                    # settles as a crash (AN-9)
        self.assertNotIn(str(self.tmp), p.message + p.fix)
        self.assertEqual(self.rt.runs, [])

    def test_last_run_names_the_manifests(self):
        ki = self.ki()
        self.run_gen(ki, self.gen("ocr"))
        self.assertEqual(ki.last_run["assets"], {"ocr": manifest(self.ocr)})
        self.run_gen(ki, pack.BATCH)
        self.assertNotIn("assets", ki.last_run)

    def test_same_user_keeper_is_user_added_in_the_record(self):
        # In a same-user keeper the lock is a file of the user's account: not root-owned, so `user_added`.
        ki = self.ki()
        ki.start_problems()
        self.assertTrue(all(r["user_added"] for r in ki.environment()["assets"]["assets"]))


@skip_unless_linux
class RegistrationTest(unittest.TestCase):
    """The registration binds `generator_assets` and `environment_sha256`; `evaluate` refuses before the grant."""

    NAMES = ("ocr",)

    def setUp(self):
        from test_an_keeper_inference import inject_batch
        self.tmp = tmpdir(self)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        self.out = self.tmp / "out"
        self.out.mkdir(mode=0o755)
        self.sock = docker_socket(self.tmp)
        self.assets = self.tmp / "assets"
        self.ocr = make_asset(self.assets, "ocr")
        self.base = make_asset(self.assets, "base", {"w.safetensors": b"s" * 32, "table.json": b"{}"})
        self.lock = write_lock(self.tmp / "lock" / "assets.json", [entry("ocr", "evaluator_model", self.ocr),
                                                                  entry("base", "base_weights", self.base)])
        self.gen = dataclasses.replace(pack.BATCH, assets=self.NAMES)
        inject_batch(self, self.gen)
        self.rt = FakeRuntime({IMAGE: subprocess_handler}, image_ids={IMAGE: IMAGE}, socket=str(self.sock))
        self.state = self.open()
        self.pid = project_id("p1")
        self.state.open_project(self.pid)
        r = self.state.intake(self.pid, TOY, sha256_bytes(TOY))
        self.train, self.sealed = r["train_rows"], r["sealed_id"]
        args = confirm_args()
        sentence = args.pop("sentence")
        self.state.confirm_metric(self.pid, args, sentence, os.getuid())
        self.base_model = self.model([self.write(self.out / "base", {})], "base")
        self.base_sha = arm(self.base_model)["sha256"]

    def open(self) -> KeeperState:
        cfg = InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}", asset_lock=self.lock,
                              asset_dir=self.assets)
        clock = Clock()
        ki = KeeperInference(cfg, self.rt, self.dir, probe=Probe(), sleep=clock.sleep, clock=clock)
        self.assertEqual(ki.start_problems(), [])
        self.ki = ki
        st = KeeperState(self.dir, owner_uid=os.getuid(), inference=ki)
        st.environment_sha256 = ENV_SHA                      # `serve` sets it from the signed environment record
        self.addCleanup(st.close)
        return st

    @staticmethod
    def write(where: Path, table: dict) -> dict:
        where.mkdir(parents=True, exist_ok=True)
        os.chmod(where, 0o755)
        data = json.dumps(table, sort_keys=True).encode()
        (where / "table.json").write_bytes(data)
        return {"path": str(where / "table.json"), "sha256": sha256_bytes(data)}

    @staticmethod
    def model(files: list[dict], label: str, variant: str | None = None) -> dict:
        rec = {"schema": trust_stages.SCHEMA_MODEL_REF, "schema_version": 1, "generator": pack.BATCH_GENERATOR,
               "label": label, "files": files}
        if variant:
            rec["variant"] = variant
        return rec

    def registration(self, **kw) -> dict:
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
        kw.setdefault("generator_assets", {n: manifest(self.assets / n) for n in self.NAMES})
        kw.setdefault("environment_sha256", ENV_SHA)
        return trust_stages._registration(v, self.sealed, dep, self.base_sha, ("synthetic", pack.BATCH_GENERATOR),
                                          scorers.evaluator_entry(spec, {}), **kw)

    def candidate(self, variant="c") -> dict:
        return self.model([self.write(self.out / variant, pack.fit(self.train, 0.0))], "candidate", variant)

    def refused_register(self, reg: dict, text: str) -> None:
        with self.assertRaises(Refused) as cm:
            self.state.register(self.pid, reg)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-38", p)
        self.assertIn(text, p.message + p.field)
        self.assertEqual(self.state.alpha(self.pid)["entries"], [])           # nothing spent

    # -- registration -------------------------------------------------------------------------------------------------

    def test_a_correct_registration_is_accepted_and_holds_the_assets(self):
        h = self.state.register(self.pid, self.registration())["hash"]
        stored = self.state.registration(self.pid, h)
        reg = stored["registration"] if "registration" in stored else stored
        self.assertEqual(reg["generator_assets"], {"ocr": manifest(self.ocr)})
        self.assertEqual(reg["environment_sha256"], ENV_SHA)

    def test_missing_surplus_wrong_and_unlocked_assets_are_refused(self):
        self.refused_register(self.registration(generator_assets=None), "generator_assets")      # missing
        self.refused_register(self.registration(generator_assets={}), "generator_assets")
        self.refused_register(self.registration(generator_assets={"ocr": manifest(self.ocr), "base": manifest(self.base)}),
                              "generator_assets")                                                   # surplus
        self.refused_register(self.registration(generator_assets={"ocr": "sha256:" + "0" * 64}), "manifest")
        self.refused_register(self.registration(generator_assets={"zzz": manifest(self.ocr)}), "generator_assets")

    def test_a_pack_that_declares_an_asset_the_owner_never_locked(self):
        from test_an_keeper_inference import inject_batch
        inject_batch(self, dataclasses.replace(pack.BATCH, assets=("ghost",)))
        self.refused_register(self.registration(generator_assets={"ghost": manifest(self.ocr)}), "ghost")

    def test_the_environment_hash_is_required_and_must_equal_the_keepers(self):
        self.refused_register(self.registration(environment_sha256=None), "environment_sha256")
        self.refused_register(self.registration(environment_sha256="sha256:" + "f" * 64), "environment_sha256")

    def test_a_generator_without_assets_registers_as_before(self):
        from test_an_keeper_inference import inject_batch
        inject_batch(self, pack.BATCH)
        reg = self.registration(generator_assets=None, environment_sha256=None)
        self.assertNotIn("generator_assets", reg)
        self.assertNotIn("environment_sha256", reg)
        self.state.register(self.pid, reg)
        self.refused_register(self.registration(generator_assets={"ocr": manifest(self.ocr)}), "generator_assets")
        self.refused_register(self.registration(generator_assets=None), "environment_sha256")

    def test_a_registration_without_the_new_keys_hashes_as_before(self):
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
        plain = trust_stages._registration(v, self.sealed, dep, self.base_sha, ("synthetic", pack.BATCH_GENERATOR),
                                           scorers.evaluator_entry(spec, {}))
        self.assertEqual(set(plain), {"registration_version", "registration_id", "signed_by", "workflow", "gate",
                                      "clause", "margin_justification", "sigma_pilot", "eval_distribution",
                                      "sampler", "base_model", "evaluators", "multiplicity", "analysis_code_version",
                                      "bootstrap"})

    def test_baseline_asset_identifies_the_base_model(self):
        from test_an_keeper_inference import inject_batch
        gen = dataclasses.replace(pack.BATCH, assets=("base",), baseline_asset="base")
        inject_batch(self, gen)
        m = manifest(self.base)
        self.base_sha = m                                      # the base model is the asset's manifest hash
        reg = self.registration(generator_assets={"base": m}, baseline_asset="base")
        self.assertEqual(reg["baseline_asset"], "base")
        self.assertEqual(reg["base_model"]["model_ref_sha256"], m)
        self.state.register(self.pid, reg)
        bad = self.registration(generator_assets={"base": m}, baseline_asset="base")
        bad["base_model"] = {**bad["base_model"], "model_ref_sha256": "sha256:" + "0" * 64}
        self.refused_register(bad, "baseline_asset")
        wrong_kind = self.registration(generator_assets={"base": m}, baseline_asset="ocr")
        self.refused_register(wrong_kind, "baseline_asset")

    def test_a_campaign_refuses_a_generator_with_assets_at_register(self):
        """The register-time refusal, not only the evaluate-time one."""
        reg = self.registration()
        doc = {"sealed_id": self.sealed, "enrolment": None, "project_id": self.pid}
        for kw in ({"regression": ({}, {})}, {"closing": {"claim": {}, "confirmation": None}}):
            with self.subTest(kw), self.assertRaises(Refused) as cm:
                self.state._check_registration(doc, {}, reg, **kw)
            self.assertEqual(cm.exception.problems[0].rule, "AN-38")
            self.assertIn("campaign", cm.exception.problems[0].message)

    # -- evaluate -----------------------------------------------------------------------------------------------------

    def evaluate(self, reg_hash: str, variant="c") -> dict:
        return self.state.evaluate(self.pid, reg_hash, arm(self.base_model), arm(self.candidate(variant)))

    def register(self, **kw) -> str:
        return self.state.register(self.pid, self.registration(**kw))["hash"]

    def refused_evaluate(self, h: str, text: str) -> None:
        before = self.state.alpha(self.pid)
        with self.assertRaises(Refused) as cm:
            self.evaluate(h)
        self.assertNotIsInstance(cm.exception, RefusedAfterSpend)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-38")
        self.assertIn(text, p.message)
        self.assertEqual(self.state.alpha(self.pid), before)                  # before the grant: nothing spent
        self.assertEqual(self.rt.runs, [])

    def test_evaluate_runs_with_the_mount_and_records_the_manifests(self):
        h = self.register()
        att = self.evaluate(h)
        claim = att["claim"]["record"]
        self.assertEqual(claim["generator_assets"], {"ocr": manifest(self.ocr)})
        self.assertEqual(claim["environment_sha256"], ENV_SHA)
        self.assertEqual(len(self.rt.runs), 2)
        for spec in self.rt.runs:
            self.assertIn("/assets/ocr", {m.container for m in spec.mounts})
        self.state.gate(self.pid, att["attempt_id"])
        f = next((self.dir / "sets").rglob("attempts/000001.json"))
        rows = json.loads(f.read_text())["gate_record"]["record"]["inference"]
        for r in rows:
            self.assertEqual(r["assets"], {"ocr": manifest(self.ocr)})
            self.assertEqual(r["environment_sha256"], ENV_SHA)

    def test_a_changed_asset_after_registration_is_refused_before_the_grant(self):
        h = self.register()
        with open(self.ocr / "weights.bin", "ab") as f:
            f.write(b"x")
        self.refused_evaluate(h, "changed")

    def test_the_lock_manifest_differing_from_the_registered_one_is_refused(self):
        h = self.register()
        self.state.inference._assets["ocr"] = dataclasses.replace(self.state.inference._assets["ocr"],
                                                                  manifest_sha256="sha256:" + "9" * 64)
        self.refused_evaluate(h, "registered")

    def test_a_changed_environment_hash_refuses_evaluate_and_costs_no_alpha(self):
        h = self.register()
        self.state.environment_sha256 = "sha256:" + "d" * 64        # a pack upgrade or a changed script
        self.refused_evaluate(h, "environment_sha256")
        self.state.environment_sha256 = ENV_SHA                      # the project can register again
        self.evaluate(h)

    def test_the_baseline_cache_key_includes_assets_and_the_environment_hash(self):
        h = self.register()
        full = self.state._stored_registration(self.pid, h)["registration"]
        ev = full["evaluators"][0]
        key = self.state._baseline_key(self.base_sha, full, ev)
        self.assertNotEqual(key, self.state._baseline_key(self.base_sha, {**full, "generator_assets": {"ocr": "sha256:" + "1" * 64}}, ev))
        self.assertNotEqual(key, self.state._baseline_key(self.base_sha, {**full, "environment_sha256": "sha256:" + "2" * 64}, ev))
        plain = {k: v for k, v in full.items() if k not in ("generator_assets", "environment_sha256")}
        self.assertEqual(self.state._baseline_key(self.base_sha, plain, ev),
                         sha256_bytes(__import__("gatedtrain.canonical", fromlist=["x"]).canonical_json(
                             {"baseline_model_sha256": self.base_sha, "sampler": plain.get("sampler"),
                              "eval_seeds": plain["clause"].get("eval_seeds"), "evaluator": ev})))   # as in 0.8.1

    # -- the baseline arm from a base_weights asset (design 05 §18.13.1, revision 32) --------------------------------------

    def baseline_asset_project(self):
        """A registration whose base model is the `base` asset; a handler that records what each container was given and
        answers the baseline arm from `/assets/base/table.json` (the generator reads base weights from the asset and
        applies the candidate's files on top when `/in/model` holds any)."""
        import stat as stat_mod
        from test_an_keeper_inference import inject_batch
        gen = dataclasses.replace(pack.BATCH, assets=("base",), baseline_asset="base")
        inject_batch(self, gen)
        self.seen = []

        def handler(spec, host_path):
            mounts = {m.container: m for m in spec.mounts}
            model = Path(host_path("/in/model"))
            st = model.stat()
            self.seen.append({"files": sorted(os.listdir(model)), "mode": stat_mod.S_IMODE(st.st_mode),
                              "uid": st.st_uid, "read_only": mounts["/in/model"].read_only,
                              "assets": sorted(c for c in mounts if c.startswith("/assets/")),
                              "argv": list(spec.argv)})
            table_dir = model
            if not (model / "table.json").exists():                    # the baseline arm: the base weights
                table_dir = Path(host_path("/assets/base"))
            argv = [sys.executable, str(pack.BATCH.script), "--items", str(host_path("/in/items.jsonl")),
                    "--sampler", str(host_path("/in/sampler.json")), "--model", str(table_dir),
                    "--out", str(host_path("/out"))]
            proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
            sys.stdout.write(proc.stdout.decode("utf-8", "replace"))
            self.seen[-1]["log"] = proc.stdout.decode("utf-8", "replace")
            return proc.returncode
        self.rt.handlers[IMAGE] = handler
        m = manifest(self.base)
        self.base_sha = m
        h = self.state.register(self.pid, self.registration(generator_assets={"base": m}, baseline_asset="base"))["hash"]
        return h, m

    def baseline_arm(self, **kw) -> dict:
        """The baseline arm of a baseline_asset registration: a model record that lists no files."""
        return arm({**self.model([], "base"), **kw})

    def test_a_baseline_asset_runs_the_baseline_from_an_empty_model_directory(self):
        h, m = self.baseline_asset_project()
        att = self.state.evaluate(self.pid, h, self.baseline_arm(), arm(self.candidate()))
        base_run, cand_run = self.seen
        self.assertEqual(base_run["files"], [])                         # an empty directory, nothing copied for it
        self.assertTrue(base_run["read_only"])
        self.assertEqual(base_run["uid"], os.getuid())                   # keeper-owned
        self.assertEqual(base_run["mode"] & 0o222, 0)                    # nobody can write to it
        self.assertEqual(cand_run["files"], ["table.json"])             # the keeper's copy of the candidate's files
        self.assertEqual(base_run["assets"], ["/assets/base"])           # every arm sees the declared assets
        self.assertEqual(cand_run["assets"], ["/assets/base"])
        self.assertEqual(base_run["argv"][1:], cand_run["argv"][1:])     # the command line names no arm
        self.assertEqual(att["claim"]["record"]["baseline_model_sha256"], m)     # the asset's hash is the baseline
        g = self.state.gate(self.pid, att["attempt_id"])
        self.assertEqual(g["summary"]["record"]["status"], "PASS")

    def test_the_baseline_cache_key_and_the_run_record_carry_the_assets_manifest(self):
        h, m = self.baseline_asset_project()
        att = self.state.evaluate(self.pid, h, self.baseline_arm(), arm(self.candidate()))
        full = self.state._stored_registration(self.pid, h)["registration"]
        self.state.gate(self.pid, att["attempt_id"])
        f = next((self.dir / "sets").rglob("attempts/000001.json"))
        stored = json.loads(f.read_text())
        self.assertEqual(stored["baseline_key"], self.state._baseline_key(m, full, full["evaluators"][0]))
        rows = stored["gate_record"]["record"]["inference"]
        self.assertEqual({r["assets"]["base"] for r in rows}, {m})

    def test_the_baseline_is_the_asset_whatever_record_the_driver_sends(self):
        h, m = self.baseline_asset_project()
        a = self.state.evaluate(self.pid, h, self.baseline_arm(label="one"), arm(self.candidate()))
        self.assertEqual(a["claim"]["record"]["baseline_model_sha256"], m)

    def test_a_baseline_that_lists_files_is_refused_before_the_grant(self):
        h, m = self.baseline_asset_project()
        before = self.state.alpha(self.pid)
        with self.assertRaises(Refused) as cm:
            self.state.evaluate(self.pid, h, arm(self.base_model), arm(self.candidate()))   # lists a table.json
        self.assertNotIsInstance(cm.exception, RefusedAfterSpend)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-8")
        self.assertIn("baseline", p.field)
        self.assertEqual(self.state.alpha(self.pid), before)
        self.assertEqual(self.rt.runs, [])

    def test_a_candidate_must_still_list_model_files(self):
        h, m = self.baseline_asset_project()
        with self.assertRaises(Refused) as cm:
            self.state.evaluate(self.pid, h, self.baseline_arm(), self.baseline_arm(label="cand"))
        self.assertEqual(cm.exception.problems[0].rule, "AN-8")
        self.assertIn("candidate", cm.exception.problems[0].field)
        self.assertEqual(self.rt.runs, [])

    def test_a_record_cannot_name_the_empty_directory_for_another_arm(self):
        """The keeper's marker is the keeper's: a record that carries it is not a way to give a candidate no files."""
        h, m = self.baseline_asset_project()
        forged = arm({**self.model([], "cand"), "empty_model_dir": str(self.out)})
        with self.assertRaises(Refused):
            self.state.evaluate(self.pid, h, self.baseline_arm(), forged)
        self.assertEqual(self.rt.runs, [])

    def test_a_registration_without_a_baseline_asset_still_needs_a_baseline_with_files(self):
        h = self.register()
        with self.assertRaises(Refused) as cm:
            self.state.evaluate(self.pid, h, self.baseline_arm(), arm(self.candidate()))
        self.assertIn(cm.exception.problems[0].rule, ("AN-8",))
        self.assertEqual(self.rt.runs, [])

    # -- the read-only keeper op --------------------------------------------------------------------------------------

    def test_the_generator_assets_op_reports_the_keepers_hashes(self):
        keeper = SimpleNamespace(state=self.state)
        out = server.OPS["generator_assets"](keeper, None, {"names": ["ocr"]}, os.getuid())
        self.assertEqual(out["generator_assets"], {"ocr": manifest(self.ocr)})
        self.assertEqual(out["environment_sha256"], ENV_SHA)
        with self.assertRaises(Refused):
            server.OPS["generator_assets"](keeper, None, {"names": ["nope"]}, os.getuid())
        with self.assertRaises(Refused):
            server.OPS["generator_assets"](keeper, None, {"names": "ocr"}, os.getuid())
        none = server.OPS["generator_assets"](keeper, None, {"names": []}, os.getuid())     # a kind-only project
        self.assertEqual((none["generator_assets"], none["environment_sha256"]), ({}, ENV_SHA))
        with self.assertRaises(Refused):
            server.OPS["generator_assets"](keeper, None, {"names": ["ocr"], "extra": 1}, os.getuid())


class PreregisterTest(unittest.TestCase):
    """`preregister` writes the hashes the keeper reports (a stub trust backend stands for the keeper)."""

    def test_registration_builder_adds_the_keys_only_when_given(self):
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}
        reg = trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64,
                                         ("synthetic", pack.BATCH_GENERATOR), scorers.evaluator_entry(spec, {}),
                                         generator_assets={"ocr": "sha256:" + "c" * 64}, environment_sha256=ENV_SHA)
        self.assertEqual(reg["generator_assets"], {"ocr": "sha256:" + "c" * 64})
        self.assertEqual(reg["environment_sha256"], ENV_SHA)
        from gatedtrain.registration import check_contents
        self.assertEqual(check_contents(reg, greedy_allowed=True), [])

    def test_check_contents_validates_the_shapes(self):
        from gatedtrain.registration import check_contents
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": dict(pack.SAMPLER), "eval_seeds": list(pack.EVAL_SEEDS)}

        def reg(**kw):
            doc = trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64,
                                             ("synthetic", pack.BATCH_GENERATOR), scorers.evaluator_entry(spec, {}))
            doc.update(kw)
            return doc
        for bad in ({"generator_assets": {"ocr": "nope"}, "environment_sha256": ENV_SHA},
                    {"generator_assets": {"A": "sha256:" + "c" * 64}, "environment_sha256": ENV_SHA},
                    {"generator_assets": ["ocr"], "environment_sha256": ENV_SHA},
                    {"generator_assets": {"ocr": "sha256:" + "c" * 64}, "environment_sha256": "x"}):
            with self.subTest(bad=bad):
                self.assertTrue(check_contents(reg(**bad), greedy_allowed=True))


class CapabilityHashesTest(unittest.TestCase):
    """`preregister` asks the keeper for the hashes it holds (`trust_stages.capability_registration`)."""

    class Trust:
        mode = "keeper"

        def __init__(self):
            self.asked = []

        def generator_assets(self, names):
            self.asked.append(list(names))
            return {"generator_assets": {n: "sha256:" + format(i + 1, "x") * 64 for i, n in enumerate(names)},
                    "environment_sha256": ENV_SHA}

    def ctx(self, keeper=True):
        trust = self.Trust()
        if not keeper:
            trust.mode = "in_process"
        return SimpleNamespace(trust=trust)

    def test_assets_ask_the_keeper_and_the_baseline_asset_names_the_base(self):
        gen = dataclasses.replace(pack.BATCH, assets=("ocr", "base"), baseline_asset="base")
        ctx = self.ctx()
        base, extra = trust_stages.capability_registration(ctx, gen, {"name": "lookup"}, "sha256:" + "b" * 64)
        self.assertEqual(ctx.trust.asked, [["ocr", "base"]])
        self.assertEqual(extra["environment_sha256"], ENV_SHA)
        self.assertEqual(extra["baseline_asset"], "base")
        self.assertEqual(base, extra["generator_assets"]["base"])

    def test_a_generator_without_assets_and_no_kind_asks_nothing(self):
        ctx = self.ctx()
        base, extra = trust_stages.capability_registration(ctx, pack.BATCH, {"name": "lookup"}, "sha256:" + "b" * 64)
        self.assertEqual((base, extra, ctx.trust.asked), ("sha256:" + "b" * 64, {}, []))

    def test_in_process_trust_refuses_assets(self):
        gen = dataclasses.replace(pack.BATCH, assets=("ocr",))
        with self.assertRaises(Refused) as cm:
            trust_stages.capability_registration(self.ctx(keeper=False), gen, {"name": "x"}, "sha256:" + "b" * 64)
        self.assertEqual(cm.exception.problems[0].rule, "AN-38")

    def test_a_kind_asks_for_the_environment_hash_only_and_in_process_refuses_it(self):
        from test_an_sampler_kinds import SAMPLED, install, _EP
        install(self, _EP("diffpack", {"diffusion": SAMPLED}))
        sampler = {"kind": "diffusion"}
        ctx = self.ctx()
        _, extra = trust_stages.capability_registration(ctx, pack.BATCH, sampler, "sha256:" + "b" * 64)
        self.assertEqual(ctx.trust.asked, [[]])
        self.assertEqual(set(extra), {"environment_sha256", "sampler_schema_sha256"})
        with self.assertRaises(Refused) as cm:
            trust_stages.capability_registration(self.ctx(keeper=False), pack.BATCH, sampler, "sha256:" + "b" * 64)
        self.assertEqual(cm.exception.problems[0].rule, "AN-39")
        with self.assertRaises(Refused):
            trust_stages.capability_registration(ctx, pack.BATCH, {"kind": "ghost"}, "sha256:" + "b" * 64)


class BaselineAssetDriverTest(unittest.TestCase):
    """The driver's side of a `baseline_asset` registration: the base model is the asset, not the base model reference's
    file, so `evaluate_sealed` does not require the reference to hash to the registered base, and the receipts name the
    asset's manifest hash as the baseline's identity (the keeper's claim does)."""

    ASSET = "sha256:" + "a" * 64
    REF = "sha256:" + "b" * 64

    def full(self, **kw):
        return {"base_model": {"model_ref_sha256": self.ASSET}, **kw}

    def test_the_identity_is_the_assets_manifest_for_a_baseline_asset_and_the_reference_otherwise(self):
        self.assertEqual(trust_stages.baseline_identity(self.full(baseline_asset="base"), self.REF), self.ASSET)
        self.assertEqual(trust_stages.baseline_identity(self.full(), self.ASSET), self.ASSET)

    def test_a_reference_that_is_not_the_registered_base_is_refused_unless_the_base_is_an_asset(self):
        self.assertTrue(trust_stages.baseline_is_registered(self.full(baseline_asset="base"), self.REF))
        self.assertTrue(trust_stages.baseline_is_registered(self.full(), self.ASSET))
        self.assertFalse(trust_stages.baseline_is_registered(self.full(), self.REF))

    def test_the_receipt_of_the_baseline_names_the_assets_manifest(self):
        asked = {}

        class Trust:
            mode = "keeper"

            def evaluate(self, reg_hash, base, cand, *, baseline_identity=None):
                asked["base"], asked["cand"], asked["identity"] = base, cand, baseline_identity
                return {"attempt_id": "a.1"}

            def receipt(self, kind, **kw):
                return {"record": {}}
        written = {}
        project = SimpleNamespace(
            read_artifact=lambda ref: {"generator": "g", "files": []},
            write_artifact=lambda stage, name, doc, schema: written.setdefault(name, doc))
        ctx = SimpleNamespace(trust=Trust(), project=project, stage="evaluate_sealed",
                              inputs={"baseline_model": SimpleNamespace(sha256=self.REF),
                                      "candidate_model": SimpleNamespace(sha256="sha256:" + "c" * 64)})
        trust_stages.EvaluateSealed()._run_keeper(ctx, {"hash": "sha256:" + "1" * 64}, "g", "sha256:" + "2" * 64,
                                                  self.ASSET)
        self.assertEqual(written["baseline_records"]["model_ref_sha256"], self.ASSET)
        self.assertEqual(written["candidate_records"]["model_ref_sha256"], "sha256:" + "c" * 64)
        self.assertEqual(asked["base"][1], self.REF)               # the keeper is sent the reference as it is
        self.assertEqual(asked["identity"], self.ASSET)            # and the driver checks the claim against the asset


class FingerprintCoverageTest(unittest.TestCase):
    """Fingerprint ordering and coverage of generator assets and scripts."""

    def setUp(self):
        self.tmp = tmpdir(self)
        self.state = self.tmp / "state"
        self.state.mkdir(mode=0o700)
        self.sock = docker_socket(self.tmp)
        self.assets = self.tmp / "assets"
        self.ocr = make_asset(self.assets, "ocr")
        self.lock = write_lock(self.tmp / "lock" / "assets.json", [entry("ocr", "evaluator_model", self.ocr)])
        self.model_dir = self.state / "models" / "abc" / "candidate"
        self.model_dir.mkdir(parents=True, mode=0o700)
        data = json.dumps({"a": "x"}).encode()
        (self.model_dir / "table.json").write_bytes(data)
        self.model = {"files": [{"path": str(self.model_dir / "table.json"), "sha256": sha256_bytes(data)}]}
        self.script = self.tmp / "gen.py"                       # a copy of the pack's script: the test may edit it
        shutil.copy(pack.BATCH.script, self.script)
        self.gen = dataclasses.replace(pack.BATCH, script=self.script, assets=("ocr",))

    def rt(self, handler=subprocess_handler):
        return FakeRuntime({IMAGE: handler}, image_ids={IMAGE: IMAGE}, socket=str(self.sock))

    def ki(self, rt=None) -> KeeperInference:
        clock = Clock()
        cfg = InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}", asset_lock=self.lock,
                              asset_dir=self.assets)
        ki = KeeperInference(cfg, rt or self.rt(), self.state, probe=Probe(), sleep=clock.sleep, clock=clock)
        ki._dist_files = frozenset({os.path.realpath(self.script)})
        return ki

    def run_gen(self, ki):
        return ki.run_batch(self.gen, self.model, [{"input": "a"}], dict(pack.SAMPLER), list(pack.EVAL_SEEDS))

    # -- an asset edited between the keeper's hashing and its fingerprinting -----------------------------------

    def test_an_edit_during_the_start_hashing_is_refused(self):
        real = envcheck.asset_manifest

        def hash_then_edit(directory):
            digest = real(directory)
            with open(Path(directory) / "weights.bin", "ab") as f:      # after the hash, before the fingerprint
                f.write(b"x")
            return digest
        from unittest import mock
        with mock.patch.object(envcheck, "asset_manifest", hash_then_edit):
            problems = self.ki().start_problems()
        self.assertTrue(any(p.rule == "AN-38" and "while" in p.message for p in problems), problems)

    def test_an_unedited_start_is_unchanged(self):
        self.assertEqual(self.ki().start_problems(), [])

    # -- the generator script is covered by a stat fingerprint --------------------------------------------------

    def test_a_script_edited_after_the_first_look_is_refused_before_the_grant(self):
        ki = self.ki()
        ki.start_problems()
        ki.ready(self.gen)
        with open(self.script, "ab") as f:
            f.write(b"\n# another version\n")
        with self.assertRaises(Refused) as cm:
            ki.ready(self.gen)
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, "AN-38")
        self.assertIn("script", p.message)
        self.assertNotIn(str(self.tmp), p.message + p.fix)

    def test_the_script_is_fingerprinted_at_start_for_every_installed_batch_generator(self):
        from test_an_sampler_kinds import _EP, install
        install(self, _EP("scriptpack", None, self.gen))
        ki = self.ki()
        ki.start_problems()
        with open(self.script, "ab") as f:
            f.write(b"\n# edited after start\n")
        with self.assertRaises(Refused):
            ki.ready(self.gen)

    def test_a_script_edited_after_the_grant_is_a_crash(self):
        rt = self.rt()
        ki = self.ki(rt)
        ki.start_problems()
        ki.ready(self.gen)
        with open(self.script, "ab") as f:
            f.write(b"\n# edited after the grant\n")
        with self.assertRaises(Refused) as cm:
            self.run_gen(ki)
        self.assertEqual(cm.exception.problems[0].rule, "AN-9")
        self.assertIn("after the grant", cm.exception.problems[0].message)
        self.assertEqual(rt.runs, [])                      # the container was never started

    def test_a_script_edited_while_the_container_runs_is_a_crash(self):
        """The script half of the comparison after the run, with the assets unchanged."""
        def edits_the_script(spec, host_path):
            with open(self.script, "ab") as f:
                f.write(b"\n# edited during the run\n")
            return subprocess_handler(spec, host_path)
        ki = self.ki(self.rt(edits_the_script))
        ki.start_problems()
        with self.assertRaises(Refused) as cm:
            self.run_gen(ki)
        self.assertEqual(cm.exception.problems[0].rule, "AN-9")
        self.assertIn("changed while the container ran", cm.exception.problems[0].message)

    def test_each_field_of_the_script_fingerprint_counts(self):
        """Size, mtime, ctime, inode and device each change the fingerprint."""
        from unittest import mock
        base = KeeperInference._script_fingerprint(self.script)
        real = os.lstat
        target = os.path.realpath(self.script)           # resolved before lstat is patched
        st = real(self.script)
        for field, value in (("st_size", st.st_size + 1), ("st_mtime_ns", st.st_mtime_ns + 1),
                             ("st_ctime_ns", st.st_ctime_ns + 1), ("st_ino", st.st_ino + 1), ("st_dev", st.st_dev + 1)):
            class Changed:
                def __init__(self, s):
                    self._s = s

                def __getattr__(self, name, field=field, value=value):
                    return value if name == field else getattr(self._s, name)

            def lstat(path, *a, _c=Changed, **k):
                s = real(path, *a, **k)
                return _c(s) if os.fspath(path) == target else s
            with self.subTest(field), mock.patch.object(os, "lstat", lstat):
                self.assertNotEqual(KeeperInference._script_fingerprint(self.script), base)

    def test_a_script_link_repointed_after_the_first_look_is_refused(self):
        """The fingerprint is keyed by the path the pack declares and covers the link, so a repoint
        between two files of the environment is a change, not a first look."""
        other = self.tmp / "other.py"
        shutil.copy(pack.BATCH.script, other)
        link = self.tmp / "link.py"
        link.symlink_to(self.script)
        gen = dataclasses.replace(self.gen, script=link)
        ki = self.ki()
        ki._dist_files = frozenset({os.path.realpath(self.script), os.path.realpath(other)})
        ki.start_problems()
        ki.ready(gen)
        link.unlink()
        link.symlink_to(other)
        with self.assertRaises(Refused) as cm:
            ki.ready(gen)
        self.assertIn("script", cm.exception.problems[0].message)

    def test_the_script_of_a_generator_without_assets_is_covered_too(self):
        gen = dataclasses.replace(pack.BATCH, script=self.script)
        ki = self.ki()
        ki._dist_files = frozenset({os.path.realpath(self.script)})
        ki.ready(gen)
        with open(self.script, "ab") as f:
            f.write(b"\n# edited\n")
        with self.assertRaises(Refused):
            ki.ready(gen)

    # -- a third comparison after the container exits -----------------------------------------------------------

    def test_an_asset_changed_during_the_run_is_a_crash(self):
        target = self.ocr / "weights.bin"

        def edits_the_asset(spec, host_path):
            with open(target, "ab") as f:
                f.write(b"x")
            return subprocess_handler(spec, host_path)
        ki = self.ki(self.rt(edits_the_asset))
        ki.start_problems()
        with self.assertRaises(Refused) as cm:
            self.run_gen(ki)
        self.assertEqual(cm.exception.problems[0].rule, "AN-9")
        self.assertNotIn(str(self.tmp), cm.exception.problems[0].message)

    # -- each field of the fingerprint counts -----------------------------------------------------------------

    def fingerprint_with(self, node: Path, **override):
        from unittest import mock
        real = os.lstat

        class Changed:
            def __init__(self, st):
                self._st = st

            def __getattr__(self, name):
                return override[name] if name in override else getattr(self._st, name)

        def lstat(path, *a, **k):
            st = real(path, *a, **k)
            return Changed(st) if os.fspath(path) == os.fspath(node) else st
        with mock.patch.object(envcheck.os, "lstat", lstat):
            return envcheck.asset_fingerprint(self.ocr)

    def test_inode_size_mtime_ctime_and_type_each_change_the_fingerprint(self):
        base = envcheck.asset_fingerprint(self.ocr)
        node = self.ocr / "weights.bin"
        st = os.lstat(node)
        for field, value in (("st_ino", st.st_ino + 1), ("st_size", st.st_size + 1),
                             ("st_mtime_ns", st.st_mtime_ns + 1), ("st_ctime_ns", st.st_ctime_ns + 1),
                             ("st_dev", st.st_dev + 1), ("st_mode", 0o120777)):
            with self.subTest(field):
                self.assertNotEqual(self.fingerprint_with(node, **{field: value}), base)

    def test_the_directory_chain_counts_and_its_times_do_not(self):
        base = envcheck.asset_fingerprint(self.ocr)
        parent = self.assets
        st = os.lstat(parent)
        for field, value in (("st_ino", st.st_ino + 1), ("st_dev", st.st_dev + 1), ("st_uid", st.st_uid + 1)):
            with self.subTest(field):
                self.assertNotEqual(self.fingerprint_with(parent, **{field: value}), base)
        self.assertEqual(self.fingerprint_with(parent, st_mtime_ns=st.st_mtime_ns + 5, st_ctime_ns=st.st_ctime_ns + 5,
                                               st_size=st.st_size + 5), base)

    # -- the signed environment record of a real `serve` --------------------------------------------------------

    def test_serve_signs_the_asset_record_into_the_environment_hash(self):
        import threading
        import time
        from unittest import mock
        from test_an_keeper_inference import write_host_tree
        from gatedtrain.ainative.keeper import protocol, rootful
        state, sock = self.tmp / "serve-state", self.tmp / "keeper.sock"
        state.mkdir(mode=0o700)
        cfg = InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}", asset_lock=self.lock,
                              asset_dir=self.assets)
        view = rootful.HostView(root=write_host_tree(self.tmp / "host"), root_uid=os.getuid())
        stop, errors = threading.Event(), []

        def run():
            try:
                server.serve(state, sock, os.getuid(), stop=stop, host_view=view, inference=cfg, runtime=self.rt())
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
        lock = assetlock.load_lock(self.lock, keeper_uid=os.getuid())
        record = {"stub": 1, "mode": None, "mode_facts": None, "inference": {
            "image_id": IMAGE, "docker_host": f"unix://{self.sock}", "eval_trees": [], "docker_cli_sha256": None,
            "assets": {"lock_sha256": lock.sha256, "lock_root_owned": False, "note": assetlock.HASHED_AT_START,
                       "assets": [{"name": "ocr", "kind": "evaluator_model", "manifest_sha256": manifest(self.ocr),
                                   "fingerprint_sha256": envcheck.asset_fingerprint(self.ocr), "user_added": True}]}}}
        from gatedtrain.ainative.keeper import modes
        facts = modes.observe(os.geteuid(), os.getuid(), os.stat(state))
        f = dict(facts["facts"])
        f.pop("peer_uid")
        record["mode"], record["mode_facts"] = facts["mode"], f
        self.assertEqual(hello["environment_sha256"], envcheck.environment_sha256(record))
        record["inference"]["assets"]["assets"][0]["manifest_sha256"] = "sha256:" + "0" * 64
        self.assertNotEqual(hello["environment_sha256"], envcheck.environment_sha256(record))     # it is in the hash

    def test_a_script_edited_while_the_environment_record_is_hashed_is_refused_at_start(self):
        """The script's fingerprint is taken before the environment record hashes the distribution files,
        so an edit during that hashing differs from the baseline and the keeper does not start."""
        from unittest import mock
        from test_an_sampler_kinds import _EP, install
        from test_an_keeper_inference import write_host_tree
        from gatedtrain.ainative.keeper import rootful
        install(self, _EP("scriptpack", None, self.gen))
        state = self.tmp / "serve-state"
        state.mkdir(mode=0o700)
        cfg = InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}", asset_lock=self.lock,
                              asset_dir=self.assets)
        view = rootful.HostView(root=write_host_tree(self.tmp / "host"), root_uid=os.getuid())

        def hash_then_edit():
            with open(self.script, "ab") as f:                 # during the keeper's hashing of its own code
                f.write(b"\n# edited while the environment was recorded\n")
            return {"stub": 1}
        with mock.patch.object(envcheck, "environment_record", hash_then_edit), \
                mock.patch.object(KeeperInference, "_dist_files", frozenset({os.path.realpath(self.script)}),
                                  create=True):
            import threading
            stop = threading.Event()
            stop.set()                                 # a keeper that does start returns at once instead of serving
            with self.assertRaises(Refused) as cm:
                server.serve(state, self.tmp / "keeper.sock", os.getuid(), stop=stop, host_view=view, inference=cfg,
                             runtime=self.rt())
        self.assertTrue(any(p.rule == "AN-38" and "script" in p.message for p in cm.exception.problems),
                        cm.exception.problems)
        self.assertNotIn(str(self.tmp), "".join(p.message + p.fix for p in cm.exception.problems))

    def test_two_generators_with_two_scripts_are_fingerprinted_apart(self):
        """The fingerprint is kept per script, so a second generator is not refused for the first's."""
        second = self.tmp / "gen2.py"
        second.write_bytes(self.script.read_bytes() + b"\n# the second script\n")
        gen2 = dataclasses.replace(self.gen, script=second)
        ki = self.ki()
        ki._dist_files = frozenset({os.path.realpath(self.script), os.path.realpath(second)})
        ki.start_problems()
        ki.ready(self.gen)
        ki.ready(gen2)
        ki.ready(self.gen)

    def test_the_names_of_a_generator_assets_request_are_capped(self):
        """More names than the lock can hold are refused before the keeper looks at any."""
        from types import SimpleNamespace
        called = []
        keeper = SimpleNamespace(state=SimpleNamespace(generator_assets=lambda names: called.append(names) or {}))
        op = server.OPS["generator_assets"]
        op(keeper, None, {"names": ["a"] * server.MAX_ASSET_NAMES}, 0)
        with self.assertRaises(Refused):
            op(keeper, None, {"names": ["a"] * (server.MAX_ASSET_NAMES + 1)}, 0)
        self.assertEqual(len(called), 1)

    # -- hygiene --------------------------------------------------------------------------------------------

    def test_the_file_hash_follows_no_link_and_does_not_block_on_a_fifo(self):
        import threading
        fifo = self.tmp / "pipe"
        os.mkfifo(fifo)
        link = self.tmp / "link"
        link.symlink_to(self.ocr / "weights.bin")
        for path in (fifo, link):
            out: list = []

            def attempt(p=path):
                try:
                    out.append(envcheck._file_sha256(p))
                except OSError as exc:
                    out.append(exc)
            t = threading.Thread(target=attempt, daemon=True)
            t.start()
            t.join(3)
            self.assertFalse(t.is_alive(), f"hashing {path.name} blocked")
            self.assertIsInstance(out[0], OSError)

    def test_the_generator_assets_op_limits_the_names(self):
        keeper = SimpleNamespace(state=KeeperState(self.state, owner_uid=os.getuid()))
        self.addCleanup(keeper.state.close)
        with self.assertRaises(Refused):
            server.OPS["generator_assets"](keeper, None, {"names": ["a"] * (assetlock.MAX_ASSETS + 1)}, os.getuid())

    # -- a project that uses nothing keeps its 0.8.1 records -------------------------------------------------

    def test_the_baseline_key_of_a_project_that_uses_nothing_is_the_0_8_1_value(self):
        full = {"sampler": {"name": "lookup", "temperature": 1.0, "max_new_tokens": 1},
                "clause": {"eval_seeds": [11, 12]}}
        ev = {"id": "exact_match.ainative@0.1", "manifest_hash": "sha256:" + "a" * 64}
        self.assertEqual(KeeperState._baseline_key(None, "sha256:" + "b" * 64, full, ev), GOLDEN_BASELINE_KEY)

    def test_the_signed_records_of_a_project_that_uses_nothing_keep_their_keys(self):
        clock = Clock()
        run = KeeperInference(InferenceConfig(image_id=IMAGE, docker_host=f"unix://{self.sock}"), self.rt(), self.state,
                              probe=Probe(), sleep=clock.sleep, clock=clock)
        run._dist_files = frozenset({os.path.realpath(self.script)})
        gen = dataclasses.replace(pack.BATCH, script=self.script)
        run.ready(gen)
        run.run_batch(gen, self.model, [{"input": "a"}], dict(pack.SAMPLER), list(pack.EVAL_SEEDS))
        self.assertEqual(set(run.last_run), {"arm", "image_id", "seconds", "gpu_seconds", "rc"})
        self.assertNotIn("assets", run.environment())


class CliOptionTest(unittest.TestCase):
    """`keeper serve --asset-lock --asset-dir`: both or neither, and only with the inference image."""

    def parse(self, *extra):
        import argparse
        from gatedtrain import cli
        ns = argparse.Namespace(inference_image=IMAGE, inference_ref=None, eval_tree=None, docker_host="unix:///x",
                                docker=None, nvidia_smi=None, gpu_wait_s=None, gpu_busy_mib=None, eval_python=None,
                                asset_lock=None, asset_dir=None)
        for k, v in zip(extra[::2], extra[1::2]):
            setattr(ns, k, v)
        return cli._inference_config(ns)

    def test_both_options_reach_the_config(self):
        cfg = self.parse("asset_lock", "/locks/a.json", "asset_dir", "/assets")
        self.assertEqual((cfg.asset_lock, cfg.asset_dir), (Path("/locks/a.json"), Path("/assets")))

    def test_one_alone_is_refused_naming_the_flag(self):
        for k, flag in (("asset_lock", "--asset-lock"), ("asset_dir", "--asset-dir")):
            with self.subTest(k), self.assertRaises(Refused) as cm:
                self.parse(k, "/x")
            self.assertEqual(cm.exception.problems[0].rule, "AN-13")
            self.assertTrue(cm.exception.problems[0].field in ("--asset-lock", "--asset-dir"))

    def test_without_the_image_is_refused(self):
        import argparse
        from gatedtrain import cli
        ns = argparse.Namespace(inference_image=None, inference_ref=None, eval_tree=None, docker_host=None, docker=None,
                                nvidia_smi=None, gpu_wait_s=None, gpu_busy_mib=None, eval_python=None,
                                asset_lock="/x", asset_dir="/y")
        with self.assertRaises(Refused):
            cli._inference_config(ns)


if __name__ == "__main__":
    unittest.main()
