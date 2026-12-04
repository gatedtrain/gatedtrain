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
        self.base = make_asset(self.assets, "base", {"w.safetensors": b"s" * 32})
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

    def test_a_baseline_asset_registration_cannot_be_evaluated_yet(self):
        from test_an_keeper_inference import inject_batch
        gen = dataclasses.replace(pack.BATCH, assets=("base",), baseline_asset="base")
        inject_batch(self, gen)
        m = manifest(self.base)
        self.base_sha = m
        h = self.state.register(self.pid, self.registration(generator_assets={"base": m}, baseline_asset="base"))["hash"]
        self.refused_evaluate(h, "baseline arm from a base_weights asset")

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
