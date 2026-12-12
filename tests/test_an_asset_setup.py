"""AN-38 (design 05 §18.13.1, "Owner-side asset lock"): `setup keeper` prints the keeper owner's `--asset-lock FILE
--asset-dir DIR` into the unit's `ExecStart=` (both modes), and the layout file has the keys for them (AN-34, AN-35, as
for the eval trees), so the owner's lock and directory are part of the printed, reviewable install and not flags added by
hand. The lock and the directory come together or not at all, and need `--inference-image`, as `keeper serve` demands.
Without them nothing changes.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from test_an_keeper_cli import no_processes, run
from test_an_layout import VERSION
from test_an_setup_user import user_setup

from gatedtrain.ainative import layout
from gatedtrain.ainative.keeper import setup, setup_user
from gatedtrain.errors import Refused

IMAGE = "sha256:" + "a" * 64
LOCK, ADIR = "/etc/gatedtrain/assets.lock.json", "/srv/gatedtrain/assets"


def exec_line(unit: str) -> str:
    return next(x for x in unit.splitlines() if x.startswith("ExecStart="))


class ServeArgvTest(unittest.TestCase):
    ARGS = (setup.PurePosixPath("/v"), setup.PurePosixPath("/s"), setup.PurePosixPath("/k.sock"), 1000)

    def test_without_the_options_the_command_is_the_one_of_before(self):
        self.assertEqual(setup.serve_argv(*self.ARGS, inference_image=IMAGE),
                         setup.serve_argv(*self.ARGS, inference_image=IMAGE, asset_lock=None, asset_dir=None))
        self.assertNotIn("--asset-lock", setup.serve_argv(*self.ARGS, inference_image=IMAGE))

    def test_the_pair_is_printed_before_the_label_free_packs(self):
        argv = setup.serve_argv(*self.ARGS, inference_image=IMAGE, eval_python="/e/python", asset_lock=LOCK,
                                asset_dir=ADIR, allow_label_free=("p",))
        self.assertEqual(argv[-8:], ["--eval-python", "/e/python", "--asset-lock", LOCK, "--asset-dir", ADIR,
                                     "--allow-label-free", "p"])


class CheckAssetsTest(unittest.TestCase):
    def check(self, lock, adir, image=IMAGE, **kw):
        return setup.check_assets(lock, adir, image, **kw)

    def test_a_valid_pair_is_returned_as_is_and_none_means_none(self):
        self.assertEqual(self.check(LOCK, ADIR), (LOCK, ADIR))
        self.assertEqual(self.check(None, None), (None, None))
        self.assertEqual(self.check(None, None, image=None), (None, None))

    def test_one_without_the_other_is_refused_naming_the_missing_one(self):
        for lock, adir, missing in ((LOCK, None, "--asset-dir"), (None, ADIR, "--asset-lock")):
            with self.subTest(missing=missing), self.assertRaises(Refused) as cm:
                self.check(lock, adir)
            p = cm.exception.problems[0]
            self.assertEqual(p.field, missing)
            self.assertIn("together", p.message)

    def test_the_pair_needs_the_inference_image(self):
        with self.assertRaises(Refused) as cm:
            self.check(LOCK, ADIR, image=None)
        self.assertEqual(cm.exception.problems[0].field, "--asset-lock")
        self.assertIn("needs --inference-image", cm.exception.problems[0].message)

    def test_a_path_a_unit_or_a_docker_mount_cannot_carry_is_refused(self):
        bad = ["rel/lock", "", "/a b", "/a:b", "/a,b", "/a%b", "/a$b", "/a\nb", '/a"b', "/a\\b", 5, "/../x", "/a//b/.."]
        for value in bad:
            for which in (0, 1):
                args = [LOCK, ADIR]
                args[which] = value
                with self.subTest(value=value, which=which), self.assertRaises(Refused) as cm:
                    self.check(*args)
                self.assertEqual(cm.exception.problems[0].field, ("--asset-lock", "--asset-dir")[which])

    def test_the_rule_is_the_callers(self):
        with self.assertRaises(Refused) as cm:
            self.check(LOCK, None, rule="AN-31")
        self.assertEqual(cm.exception.problems[0].rule, "AN-31")


class SeparateUserTest(unittest.TestCase):
    def commands(self, **kw):
        return setup.setup_commands(owner_uid=1234, packages=["p==1"], **kw)

    def test_the_pair_reaches_exec_start(self):
        out = self.commands(inference_image=IMAGE, asset_lock=LOCK, asset_dir=ADIR)
        line = exec_line(out["unit"])
        self.assertIn(f"--asset-lock {LOCK} --asset-dir {ADIR}", line)
        self.assertNotIn("--asset-lock", exec_line(self.commands(inference_image=IMAGE)["unit"]))

    def test_every_refusal_is_the_setup_rule(self):
        for kw in ({"asset_lock": LOCK}, {"asset_dir": ADIR}, {"asset_lock": "x", "asset_dir": ADIR}):
            with self.subTest(kw=kw), self.assertRaises(Refused) as cm:
                self.commands(inference_image=IMAGE, **kw)
            self.assertEqual(cm.exception.problems[0].rule, setup.RULE)
        with self.assertRaises(Refused):
            self.commands(asset_lock=LOCK, asset_dir=ADIR)             # no image


class SameUserTest(unittest.TestCase):
    def test_the_pair_reaches_exec_start(self):
        out = user_setup(inference_image=IMAGE, asset_lock=LOCK, asset_dir=ADIR)
        self.assertIn(f"--asset-lock {LOCK} --asset-dir {ADIR}", exec_line(out["unit"]))
        self.assertNotIn("--asset-lock", exec_line(user_setup(inference_image=IMAGE)["unit"]))

    def test_a_refusal_is_under_this_modes_rule(self):
        with self.assertRaises(Refused) as cm:
            user_setup(inference_image=IMAGE, asset_lock=LOCK)
        self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field),
                         (setup_user.RULE, "--asset-dir"))


class LayoutAndCommandTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        cwd = os.getcwd()
        os.chdir(self.tmp)
        self.addCleanup(os.chdir, cwd)

    def layout(self, body: str, name="layout.toml") -> str:
        path = self.tmp / name
        path.write_text(VERSION + body)
        return str(path)

    def test_the_layout_keys_exist_for_both_modes(self):
        for name, flag in (("asset_lock", "--asset-lock"), ("asset_dir", "--asset-dir")):
            key = next(k for k in layout.LAYOUT_KEYS if (k.table, k.name) == ("inference", name))
            self.assertEqual(key.kind, "str")
            self.assertEqual(key.flags, {layout.SEPARATE: flag, layout.SAME: flag})

    def test_the_flags_reach_the_unit_in_both_modes(self):
        for mode, extra in (("separate-user", ["--packages", "p==1"]), ("same-user", [])):
            with self.subTest(mode=mode), no_processes():
                code, doc = run(["setup", "keeper", "--mode", mode, "--owner-uid", "1234", *extra,
                                 "--inference-image", IMAGE, "--asset-lock", LOCK, "--asset-dir", ADIR])
                self.assertEqual(code, 0, doc)
                self.assertIn(f"--asset-lock {LOCK} --asset-dir {ADIR}", exec_line(doc["data"]["unit"]))

    def test_the_layout_file_gives_them_and_the_flag_wins(self):
        for mode, extra in (("separate-user", ["--packages", "p==1"]), ("same-user", [])):
            path = self.layout(f"[inference]\nasset_lock = '{LOCK}'\nasset_dir = '{ADIR}'\n", f"{mode}.toml")
            with self.subTest(mode=mode), no_processes():
                code, doc = run(["setup", "keeper", "--mode", mode, "--owner-uid", "1234", "--layout", path, *extra,
                                 "--inference-image", IMAGE])
                self.assertEqual(code, 0, doc)
                self.assertIn(f"--asset-lock {LOCK} --asset-dir {ADIR}", exec_line(doc["data"]["unit"]))
                keys = doc["data"]["layout"]["keys"]
                self.assertEqual((keys["inference.asset_lock"], keys["inference.asset_dir"]), ("layout", "layout"))
                code, doc = run(["setup", "keeper", "--mode", mode, "--owner-uid", "1234", "--layout", path, *extra,
                                 "--inference-image", IMAGE, "--asset-dir", "/other/assets"])
                self.assertIn(f"--asset-lock {LOCK} --asset-dir /other/assets", exec_line(doc["data"]["unit"]))
                self.assertEqual(doc["data"]["layout"]["keys"]["inference.asset_dir"], "flag")

    def test_a_bad_layout_value_or_a_lone_key_is_refused(self):
        for body in (f"[inference]\nasset_lock = '{LOCK}'\n", f"[inference]\nasset_dir = '{ADIR}'\n",
                     f"[inference]\nasset_lock = 'rel'\nasset_dir = '{ADIR}'\n",
                     f"[inference]\nasset_lock = '/a:b'\nasset_dir = '{ADIR}'\n",
                     f"[inference]\nasset_lock = 5\nasset_dir = '{ADIR}'\n"):
            path = self.layout(body)
            with self.subTest(body=body), no_processes():
                code, doc = run(["setup", "keeper", "--mode", "same-user", "--owner-uid", "1234", "--layout", path,
                                 "--inference-image", IMAGE])
                self.assertNotEqual(code, 0, doc)

    def test_the_keys_do_not_apply_to_setup_host(self):
        path = self.layout(f"[inference]\nasset_lock = '{LOCK}'\nasset_dir = '{ADIR}'\n")
        with no_processes():
            code, doc = run(["setup", "host", "--layout", path])
        self.assertNotEqual(code, 0, doc)
        self.assertIn("does not apply", str(doc["problems"]))

    def test_without_them_the_unit_is_unchanged(self):
        with no_processes():
            code, doc = run(["setup", "keeper", "--mode", "same-user", "--owner-uid", "1234",
                             "--inference-image", IMAGE])
        self.assertEqual(code, 0, doc)
        self.assertNotIn("asset", doc["data"]["unit"])


if __name__ == "__main__":
    unittest.main()
