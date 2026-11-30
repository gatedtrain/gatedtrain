"""`gatedtrain setup guide --pack NAME`: the ordered next steps for the observed host and the pack's pipeline file with
the parameters it can discover filled in. Print-only (AN-19): it reads the host through a `HostProbe` and writes nothing.
Every value it fills is a fact it was given or read (a flag, the host file's key, the venv's own `pyvenv.cfg`, the
daemon's answer), never a default of its own."""

from __future__ import annotations

import json
import re
import stat
import unittest
from unittest import mock

import yaml

from test_an_setup_check import FakeProbe, RT, SECURITY_OPTIONS_ROOTLESS
from gatedtrain.ainative import setup_check as sc
from gatedtrain.ainative import setup_guide as sg

HEADER = "# A pack's pipeline header comment that must survive.\n"
PIPELINE = HEADER + """name: demo
stages:
  - {name: intake_seal, stage: intake_seal}
  - {name: choose, stage: demo_choose, params: {base_model_dirs: null, decoding: greedy}, inputs: {a: b}}
  - {name: smoke, stage: demo_smoke, params: {image: null, runtime_dir: null, python_dir: null, cuda_arch: null}}
  - {name: train, stage: demo_train, params: {image: null, runtime_dir: null, python_dir: null, cuda_arch: "8.9"}}
"""
RUNTIME = "/srv/rt"
TREE = "/srv/py/cpython-3.12.16-linux-x86_64-gnu"
IMAGE = "registry.example/cuda@sha256:" + "a" * 64
HUB = "/srv/models/Qwen3-0.6B"


def dir_mode() -> tuple[int, int]:
    return (4321, stat.S_IFDIR | 0o755)


def host() -> FakeProbe:
    """A healthy host plus a runtime dir with a venv linked to an interpreter tree, a model dir, a local image."""
    p = FakeProbe()
    p.files[f"{RUNTIME}/.venv/pyvenv.cfg"] = f"home = {TREE}/bin\nversion = 3.12.16\n"
    p.stats.update({RUNTIME: dir_mode(), HUB: dir_mode(), "/srv/py": dir_mode(), f"{RUNTIME}/.venv/bin/python": (4321, stat.S_IFLNK | 0o777)})
    p.runs[("docker", "image", "inspect")] = (0, "sha256:" + "b" * 64)
    return p


def build(probe=None, **kw):
    args = dict(pack="demo", pipeline_text=PIPELINE, runtime_dir_setting=RUNTIME, base_dirs={"qwen3-0.6b": HUB},
                image=IMAGE, gpu=True)
    args.update(kw)
    return sg.build_guide(probe or host(), **args)


def params(text: str) -> dict:
    return {s["name"]: s.get("params", {}) for s in yaml.safe_load(text)["stages"]}


class FilledPipelineTest(unittest.TestCase):
    def test_every_discoverable_param_is_filled_and_nothing_else_changes(self) -> None:
        g = build()
        self.assertEqual(g["unresolved"], [])
        got, want = params(g["pipeline_yaml"]), params(PIPELINE)
        self.assertEqual(got["choose"], {"base_model_dirs": {"qwen3-0.6b": HUB}, "decoding": "greedy"})
        for stage in ("smoke", "train"):
            self.assertEqual((got[stage]["image"], got[stage]["runtime_dir"], got[stage]["python_dir"]),
                             (IMAGE, RUNTIME, "/srv/py"))
        self.assertIsNone(got["smoke"]["cuda_arch"])                        # not a param the guide knows
        self.assertEqual(got["train"]["cuda_arch"], "8.9")                  # a set value is never overwritten
        self.assertEqual(got["intake_seal"], {})
        self.assertTrue(g["pipeline_yaml"].startswith(HEADER))              # the pack's comments are kept
        self.assertEqual(yaml.safe_load(g["pipeline_yaml"])["name"], "demo")

    def test_every_absolute_path_in_the_output_was_given_or_read(self) -> None:
        text = build()["pipeline_yaml"]
        allowed = {RUNTIME, HUB, "/srv/py", IMAGE}
        for token in re.findall(r"(?<![\w.])/[\w./-]+", text.split("\n", 1)[1]):
            self.assertIn(token.rstrip(",}"), allowed, token)

    def test_what_cannot_be_discovered_stays_null_with_a_named_reason(self) -> None:
        g = build(runtime_dir_setting=None, base_dirs={}, image=None)
        got = params(g["pipeline_yaml"])
        self.assertIsNone(got["smoke"]["image"])
        self.assertIsNone(got["smoke"]["runtime_dir"])
        self.assertIsNone(got["smoke"]["python_dir"])
        self.assertIsNone(got["choose"]["base_model_dirs"])
        reasons = {(u["stage"], u["param"]): u["reason"] for u in g["unresolved"]}
        self.assertEqual(len(reasons), 1 + 3 * 2)
        self.assertIn("--base-dir", reasons[("choose", "base_model_dirs")])
        self.assertIn("[packs.demo]", reasons[("smoke", "runtime_dir")])
        self.assertIn("--image", reasons[("train", "image")])

    def test_an_image_the_daemon_does_not_hold_is_not_filled_and_the_pull_is_printed_not_run(self) -> None:
        p = host()
        p.runs[("docker", "image", "inspect")] = (1, "Error: No such image")
        g = build(p)
        self.assertIsNone(params(g["pipeline_yaml"])["smoke"]["image"])
        self.assertTrue(any(f"docker pull {IMAGE}" in s for s in g["steps"]["user"]))
        ran = [c[1] for c in p.calls if c[0] == "run"]
        self.assertTrue(all(argv[:3] == ("docker", "image", "inspect") or argv[:2] == ("docker", "info") or argv[0] in
                            ("getcap", "systemctl") for argv in ran), ran)
        self.assertFalse(any("pull" in a for argv in ran for a in argv))

    def test_a_runtime_dir_without_a_venv_is_filled_but_its_build_is_a_user_step(self) -> None:
        p = host()
        del p.files[f"{RUNTIME}/.venv/pyvenv.cfg"]
        g = build(p)
        got = params(g["pipeline_yaml"])
        self.assertEqual(got["smoke"]["runtime_dir"], RUNTIME)
        self.assertIsNone(got["smoke"]["python_dir"])
        self.assertTrue(any("venv" in s for s in g["steps"]["user"]))

    def test_bad_values_are_refused_not_written(self) -> None:
        for kw in ({"base_dirs": {"q": "relative/dir"}}, {"base_dirs": {"q": "/does/not/exist"}},
                   {"base_dirs": {"q": "/srv/models/a\nb"}}, {"base_dirs": {"Bad Id": HUB}},
                   {"runtime_dir_setting": "relative"}, {"image": "has space"}, {"image": "x\ny"}, {"image": "-rm"},
                   {"image": "ubuntu:latest"}, {"image": "sha256:" + "b" * 12}):
            with self.subTest(kw=kw):
                g = build(**kw)
                text = g["pipeline_yaml"]
                self.assertNotIn("relative", text)
                self.assertTrue(g["unresolved"], kw)
                yaml.safe_load(text)

    def test_a_venv_of_a_system_python_gives_no_python_dir(self) -> None:
        for home in ("/usr/bin", "/usr/local/bin", "/bin", "/opt/py/bin"):
            p = host()
            p.files[f"{RUNTIME}/.venv/pyvenv.cfg"] = f"home = {home}\n"
            g = build(p)
            self.assertIsNone(params(g["pipeline_yaml"])["smoke"]["python_dir"], home)
            self.assertNotIn('"/"', g["pipeline_yaml"])
            self.assertTrue(any(u["param"] == "python_dir" for u in g["unresolved"]))

    def test_the_image_is_asked_of_the_rootless_daemon_of_the_user_only(self) -> None:
        seen = []

        class Spy(FakeProbe):
            def run(self, argv, timeout, env=None):
                seen.append((tuple(argv[:3]), env))
                return super().run(argv, timeout, env)
        p = Spy()
        p.files.update(host().files)
        p.stats.update(host().stats)
        p.runs.update(host().runs)
        build(p)
        asked = [env for argv, env in seen if argv == ("docker", "image", "inspect")]
        self.assertEqual(asked, [{"DOCKER_HOST": f"unix://{RT}/docker.sock"}])
        p.stats.pop(f"{RT}/docker.sock")                       # no socket of yours: not asked, not filled
        seen.clear()
        g = build(p)
        self.assertEqual([a for a, _ in seen if a == ("docker", "image", "inspect")], [])
        self.assertIsNone(params(g["pipeline_yaml"])["smoke"]["image"])

    def test_the_output_is_valid_yaml_whatever_the_values(self) -> None:
        weird = '/srv/models/q"uote: {x}'
        p = host()
        p.stats[weird] = dir_mode()
        g = build(p, base_dirs={"qwen3-0.6b": weird})
        self.assertEqual(params(g["pipeline_yaml"])["choose"]["base_model_dirs"], {"qwen3-0.6b": weird})

    def test_a_pipeline_that_is_not_a_pack_pipeline_is_refused(self) -> None:
        for text in ("not: [valid", "- a\n- b\n", "name: x\n"):
            with self.subTest(text=text), self.assertRaises(sg.GuideError):
                build(pipeline_text=text)


class StepsTest(unittest.TestCase):
    def test_a_healthy_host_has_no_administrator_step(self) -> None:
        g = build()
        self.assertEqual(g["steps"]["administrator"], [])
        self.assertEqual(g["needs_administrator"], [])

    def test_missing_rootless_docker_lists_the_administrator_steps_first(self) -> None:
        p = host()
        p.binaries.pop("docker")
        p.runs.pop(("docker", "info"))
        g = build(p)
        self.assertTrue(g["steps"]["administrator"])
        self.assertIn("rootless_docker", g["needs_administrator"])
        flat = g["steps"]["administrator"] + g["steps"]["user"]
        self.assertEqual(flat[: len(g["steps"]["administrator"])], g["steps"]["administrator"])
        self.assertIn("administrator", g["steps"]["administrator"][0])

    def test_user_steps_come_from_failing_user_checks_and_unresolved_params(self) -> None:
        p = host()
        p.files.pop(f"{sc.LINGER_DIR}/alice", None)
        g = build(p, base_dirs={})
        self.assertTrue(any("base_model_dirs" in s for s in g["steps"]["user"]))

    def test_the_probe_only_reads(self) -> None:
        p = host()
        build(p)
        names = {c[0] for c in p.calls}
        self.assertLessEqual(names, {"system", "uid", "username", "env", "read_text", "listdir", "stat", "which",
                                     "memlock", "run"})


class CommandTest(unittest.TestCase):
    def run_cli(self, *argv, probe=None, entry=None, host_setting=RUNTIME):
        import contextlib
        import io

        from gatedtrain import cli, cli_setup_guide

        out, err = io.StringIO(), io.StringIO()
        scen = entry or mock.Mock(pipeline=None)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(cli_setup_guide, "make_probe", lambda: probe or host()), \
                mock.patch.object(cli_setup_guide, "load_pack_pipeline", lambda name: PIPELINE if name == "demo" else None), \
                mock.patch.object(cli_setup_guide, "pack_runtime_setting", lambda name: host_setting):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def test_json_envelope(self) -> None:
        code, out, err = self.run_cli("--json", "setup", "guide", "--pack", "demo", "--base-dir", f"qwen3-0.6b={HUB}",
                                      "--image", IMAGE)
        doc = json.loads(out)
        self.assertEqual((code, err, doc["command"]), (0, "", "setup guide"))
        self.assertEqual(set(doc["data"]), {"checks", "gpu", "failing", "needs_administrator", "steps", "unresolved",
                                            "pipeline_yaml", "pack"})
        self.assertEqual(doc["data"]["unresolved"], [])

    def test_human_output_has_the_steps_then_the_yaml(self) -> None:
        code, out, _ = self.run_cli("setup", "guide", "--pack", "demo", "--base-dir", f"qwen3-0.6b={HUB}",
                                    "--image", IMAGE)
        self.assertEqual(code, 0)
        self.assertLess(out.index("next steps"), out.index("name: demo"))
        self.assertIn("pipeline.yaml", out)
        yaml.safe_load(out[out.index("name: demo") - len(HEADER):])

    def test_unknown_pack_is_refused(self) -> None:
        code, out, _ = self.run_cli("--json", "setup", "guide", "--pack", "nope")
        self.assertNotEqual(code, 0)
        self.assertEqual(json.loads(out)["problems"][0]["rule"], "AN-19")

    def test_bad_base_dir_argument_is_refused(self) -> None:
        for arg in ("noequals", "=x", "a="):
            code, out, err = self.run_cli("--json", "setup", "guide", "--pack", "demo", "--base-dir", arg)
            self.assertNotEqual(code, 0, arg)
            self.assertEqual(json.loads(out)["problems"][0]["rule"], "AN-19", arg)
        code, out, _ = self.run_cli("--json", "setup", "guide", "--pack", "demo", "--base-dir", f"a={HUB}",
                                    "--base-dir", f"a={HUB}")
        self.assertNotEqual(code, 0)

    def test_writes_nothing(self) -> None:
        import builtins
        real_open = builtins.open
        opened = []

        def watching(file, mode="r", *a, **k):
            if any(c in mode for c in "wax+"):
                opened.append((file, mode))
            return real_open(file, mode, *a, **k)
        with mock.patch.object(builtins, "open", watching), mock.patch("os.write") as w, \
                mock.patch("os.mkdir") as mk, mock.patch("os.unlink") as un:
            self.run_cli("setup", "guide", "--pack", "demo", "--image", IMAGE)
        self.assertEqual((opened, w.called, mk.called, un.called), ([], False, False, False))


if __name__ == "__main__":
    unittest.main()
