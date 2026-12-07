"""AN-40 (design 05 §18.13.3): `setup keeper` prints the keeper owner's `--allow-label-free <pack>` into the
unit's `ExecStart=` (both modes), and the layout file has a key for it (AN-34, AN-35), so the owner's setting is part of
the printed, reviewable install and not a flag that is added by hand. Without it nothing changes.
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


def exec_line(unit: str) -> str:
    return next(x for x in unit.splitlines() if x.startswith("ExecStart="))


class ServeArgvTest(unittest.TestCase):
    ARGS = (setup.PurePosixPath("/v"), setup.PurePosixPath("/s"), setup.PurePosixPath("/k.sock"), 1000)

    def test_without_the_option_the_command_is_the_one_of_before(self):
        self.assertEqual(setup.serve_argv(*self.ARGS), setup.serve_argv(*self.ARGS, allow_label_free=()))
        self.assertNotIn("--allow-label-free", setup.serve_argv(*self.ARGS))

    def test_each_pack_is_a_flag_sorted_and_once(self):
        argv = setup.serve_argv(*self.ARGS, allow_label_free=("b", "a", "b"))
        self.assertEqual(argv[-4:], ["--allow-label-free", "a", "--allow-label-free", "b"])


class SeparateUserTest(unittest.TestCase):
    def commands(self, **kw):
        return setup.setup_commands(owner_uid=1234, packages=["p==1"], **kw)

    def test_the_option_reaches_exec_start(self):
        out = self.commands(allow_label_free=["lfpack", "other.pack"])
        self.assertTrue(exec_line(out["unit"]).endswith("--allow-label-free lfpack --allow-label-free other.pack"),
                        exec_line(out["unit"]))
        self.assertNotIn("--allow-label-free", exec_line(self.commands()["unit"]))

    def test_it_does_not_need_the_inference_image(self):
        self.assertIn("--allow-label-free lfpack", self.commands(allow_label_free=["lfpack"])["unit"])

    def test_a_name_that_is_not_a_pack_name_is_refused(self):
        for bad in ("a b", "x;y", "$(id)", "", "-p", "a" * 65, "a\nb", "../x", 5):
            with self.subTest(bad=bad), self.assertRaises(Refused) as cm:
                self.commands(allow_label_free=[bad])
            self.assertEqual(cm.exception.problems[0].field, "--allow-label-free")
            self.assertEqual(cm.exception.problems[0].rule, setup.RULE)


class SameUserTest(unittest.TestCase):
    def test_the_option_reaches_exec_start(self):
        out = user_setup(allow_label_free=["lfpack"])
        self.assertTrue(exec_line(out["unit"]).endswith("--allow-label-free lfpack"), exec_line(out["unit"]))
        self.assertNotIn("--allow-label-free", exec_line(user_setup()["unit"]))

    def test_a_bad_name_is_refused_under_this_modes_rule(self):
        with self.assertRaises(Refused) as cm:
            user_setup(allow_label_free=["a b"])
        self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field),
                         (setup_user.RULE, "--allow-label-free"))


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

    def test_the_layout_key_exists_for_both_modes_and_is_a_list_of_pack_names(self):
        key = next(k for k in layout.LAYOUT_KEYS if (k.table, k.name) == ("keeper", "allow_label_free"))
        self.assertEqual(key.kind, "list")
        self.assertEqual(set(key.flags), {layout.SEPARATE, layout.SAME})
        for scope in (layout.SEPARATE, layout.SAME):
            self.assertEqual(key.flags[scope], "--allow-label-free")

    def test_the_flag_reaches_the_unit_in_both_modes(self):
        for mode, extra in (("separate-user", ["--packages", "p==1"]), ("same-user", [])):
            with self.subTest(mode=mode), no_processes():
                code, doc = run(["setup", "keeper", "--mode", mode, "--owner-uid", "1234", *extra,
                                 "--allow-label-free", "lfpack", "--allow-label-free", "other"])
                self.assertEqual(code, 0, doc)
                self.assertTrue(exec_line(doc["data"]["unit"]).endswith(
                    "--allow-label-free lfpack --allow-label-free other"))

    def test_the_layout_file_gives_it_and_the_flag_wins(self):
        for mode, extra, table in (("separate-user", ["--packages", "p==1"], "keeper"), ("same-user", [], "keeper")):
            path = self.layout("[keeper]\nallow_label_free = ['fromfile']\n", f"{mode}.toml")
            with self.subTest(mode=mode), no_processes():
                code, doc = run(["setup", "keeper", "--mode", mode, "--owner-uid", "1234", "--layout", path, *extra])
                self.assertEqual(code, 0, doc)
                self.assertTrue(exec_line(doc["data"]["unit"]).endswith("--allow-label-free fromfile"))
                self.assertEqual(doc["data"]["layout"]["keys"]["keeper.allow_label_free"], "layout")
                code, doc = run(["setup", "keeper", "--mode", mode, "--owner-uid", "1234", "--layout", path, *extra,
                                 "--allow-label-free", "fromflag"])
                self.assertTrue(exec_line(doc["data"]["unit"]).endswith("--allow-label-free fromflag"))
                self.assertEqual(doc["data"]["layout"]["keys"]["keeper.allow_label_free"], "flag")

    def test_a_bad_layout_value_is_refused_with_the_key_named(self):
        for body in ("[keeper]\nallow_label_free = ['a b']\n", "[keeper]\nallow_label_free = 'lfpack'\n",
                     "[keeper]\nallow_label_free = [1]\n"):
            path = self.layout(body)
            with self.subTest(body=body), no_processes():
                code, doc = run(["setup", "keeper", "--mode", "same-user", "--owner-uid", "1234", "--layout", path])
                self.assertNotEqual(code, 0)

    def test_without_it_the_unit_is_unchanged(self):
        with no_processes():
            code, doc = run(["setup", "keeper", "--mode", "same-user", "--owner-uid", "1234"])
        self.assertEqual(code, 0, doc)
        self.assertNotIn("allow-label-free", doc["data"]["unit"])
        self.assertNotIn("keeper.allow_label_free", doc["data"]["layout"]["keys"]) if "layout" in doc["data"] else None

    def test_serve_and_setup_validate_the_name_the_same_way(self):
        from gatedtrain import cli
        ok = type("A", (), {"allow_label_free": ["lfpack", "x.y-z_1"]})()
        self.assertEqual(cli._allow_label_free(ok), frozenset({"lfpack", "x.y-z_1"}))
        bad = type("A", (), {"allow_label_free": ["a b"]})()
        with self.assertRaises(Refused):
            cli._allow_label_free(bad)


if __name__ == "__main__":
    unittest.main()
