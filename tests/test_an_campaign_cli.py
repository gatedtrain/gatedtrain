"""`gatedtrain campaign ...` and the driver side `CampaignTrust` against a real keeper process (K10; design
sections 5.5, 5.10, 5.11). The person-only steps (create, add-regression, confirm, approve) read `yes` from stdin or
take `--yes`; `status` shows no score; nothing sealed is printed."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _keeper import KeeperProcess, skip_unless_linux

from gatedtrain import cli
from gatedtrain.ainative import campaign_client
from gatedtrain.ainative.campaign_client import CampaignTrust
from gatedtrain.ainative.keeper import protocol, texts
from gatedtrain.ainative.keeper.protocol import KeeperClient
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Problem, Refused


def rows(n: int, tag: str) -> bytes:
    return "".join(json.dumps({"input": f"{tag}-question-{i}", "label": str(i % 7)}) + "\n"
                   for i in range(n)).encode("utf-8")


def run(argv: list[str], stdin: str | None = None) -> tuple[int, dict]:
    """`gatedtrain --json <argv>` in this process: (exit code, the envelope); stderr stays empty (AN-1)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            mock.patch("sys.stdin", io.StringIO(stdin if stdin is not None else "")):
        code = cli.main(["--json", *argv])
    doc = json.loads(out.getvalue())
    assert doc["exit"] == code, doc
    assert err.getvalue() == "", f"stderr under --json: {err.getvalue()!r}"
    return code, doc


def run_text(argv: list[str], stdin: str = "") -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch("sys.stdin", io.StringIO(stdin)):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


@skip_unless_linux
class CampaignCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kp = KeeperProcess()
        cls.kp.__enter__()
        tmp = tempfile.TemporaryDirectory()
        cls.tmp = tmp
        cls.base = Path(tmp.name)
        model = cls.base / "model"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"weights")
        (model / "config.json").write_bytes(b"{}")
        cls.model = model
        cls.counter = 0

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kp.__exit__(None, None, None)
        cls.tmp.cleanup()

    # ---- helpers --------------------------------------------------------------------------------------------------

    def data(self, n: int, tag: str | None = None) -> Path:
        type(self).counter += 1
        tag = tag or f"d{self.counter}"
        path = self.base / f"{tag}-{n}.jsonl"
        path.write_bytes(rows(n, tag))
        return path

    def root(self) -> Path:
        type(self).counter += 1
        return self.base / f"campaign{self.counter}"

    def create_args(self, root: Path, data: Path, *extra: str) -> list[str]:
        return ["campaign", "create", str(root), "--keeper", str(self.kp.socket), "--data", str(data),
                "--scorer", "exact_match", "--round-margin", "0", "--closing-margin", "0",
                "--start-model", str(self.model), *extra]

    def make(self, *extra: str, n: int = 6380, regression: bool = False) -> tuple[Path, dict]:
        root, data = self.root(), self.data(n)
        args = list(extra)
        if regression:
            args += ["--regression-data", str(self.data(3190)), "--regression-name", "math"]
        elif "--no-regression-guard" not in args:
            args.append("--no-regression-guard")
        code, doc = run(self.create_args(root, data, *args))
        self.assertEqual(code, 0, doc)
        return root, doc

    def confirmed(self, **kw) -> Path:
        root, _ = self.make(**kw)
        code, doc = run(["campaign", "confirm", str(root), "--yes"])
        self.assertEqual(code, 0, doc)
        return root

    def sealed_inputs(self) -> set[str]:
        found = set()
        for items in (self.kp.state / "sets").glob("*/items.json"):
            found |= {i["input"] for i in json.loads(items.read_bytes())}
        return found

    def project_id(self, name: str) -> str:
        pid = "sha256:" + hashlib.sha256(name.encode()).hexdigest()
        self.kp.client.call("open_project", pid, {})
        return pid

    # ---- create ---------------------------------------------------------------------------------------------------

    def test_create_json_envelope(self) -> None:
        root, doc = self.make(regression=True)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["command"], "campaign create")
        d = doc["data"]
        self.assertTrue(d["campaign_id"].startswith("sha256:"))
        self.assertEqual(d["state"], "awaiting_confirmation")
        self.assertEqual(d["n_sealed_each"], 1595)
        self.assertEqual([r["name"] for r in d["regression"]], ["math"])
        self.assertEqual(d["gpu_hours"], 3.625)                       # (3 rounds x 0.8 + 0.5) x 1.25
        self.assertEqual((d["round_gpu_hours"], d["closing_gpu_hours"]), (0.8, 0.5))
        self.assertIn(d["campaign_id"], d["sentence"])
        self.assertIn("1,595", d["sentence"])
        self.assertTrue((root / "campaign.json").is_file())
        self.assertTrue((root / "keeper.pub").is_file())

    def test_create_text_shows_budget_and_sentence(self) -> None:
        root, data = self.root(), self.data(6380)
        code, out, err = run_text(self.create_args(root, data, "--no-regression-guard"))
        self.assertEqual(code, 0, err)
        for part in ("3.625", "0.8", "0.5", "I confirm", "no-regression-guard", "campaign confirm"):
            self.assertIn(part, out)

    def test_create_too_little_data_message_names_rows_and_options(self) -> None:
        root, data = self.root(), self.data(1834)
        code, out, err = run_text(self.create_args(root, data, "--no-regression-guard"))
        self.assertEqual(code, 3)
        for part in ("6,380", "1,834", "accept_inconclusive"):
            self.assertIn(part, err)
        self.assertEqual(out, "")
        code, doc = run(self.create_args(root, data, "--no-regression-guard"))
        self.assertEqual(code, 3)
        self.assertEqual(doc["problems"][0]["rule"], "AN-6")
        code, doc = run(self.create_args(root, data, "--no-regression-guard", "--accept-inconclusive"))
        self.assertEqual(code, 0, doc)
        self.assertIn("accept_inconclusive", doc["data"]["sentence"])

    def test_create_resumes_with_the_same_id(self) -> None:
        root, data = self.root(), self.data(6380)
        _, first = run(self.create_args(root, data, "--no-regression-guard"))
        _, again = run(self.create_args(root, data, "--no-regression-guard"))
        self.assertEqual(first["data"]["campaign_id"], again["data"]["campaign_id"])

    # ---- confirm --------------------------------------------------------------------------------------------------

    def test_confirm_requires_yes(self) -> None:
        root, _ = self.make()
        for stdin in ("", "no\n", "y\n"):
            code, _out, err = run_text(["campaign", "confirm", str(root)], stdin)
            self.assertEqual(code, 3, stdin)
            self.assertIn("AN-18", err)
        code, doc = run(["campaign", "confirm", str(root)])             # --json cannot prompt
        self.assertEqual(code, 3)
        self.assertEqual(doc["problems"][0]["field"], "--yes")
        _, status = run(["campaign", "status", str(root)])
        self.assertEqual(status["data"]["state"], "awaiting_confirmation")
        code, out, _err = run_text(["campaign", "confirm", str(root)], "yes\n")
        self.assertEqual(code, 0)
        self.assertIn("confirmed: sha256:", out)
        _, status = run(["campaign", "status", str(root)])
        self.assertEqual(status["data"]["state"], "open")

    def test_confirm_with_regression_set(self) -> None:
        root = self.confirmed(regression=True)
        _, status = run(["campaign", "status", str(root)])
        self.assertEqual(status["data"]["state"], "open")
        self.assertIs(status["data"]["wealth"]["r_can_fund"], True)

    def test_confirm_without_guard_or_regression_set_is_refused(self) -> None:
        root, data = self.root(), self.data(6380)
        code, _ = run(self.create_args(root, data))
        self.assertEqual(code, 0)
        code, doc = run(["campaign", "confirm", str(root), "--yes"])
        self.assertEqual(code, 3)
        self.assertEqual(doc["problems"][0]["field"], "regression")
        code, doc = run(["campaign", "add-regression", str(root), "--regression-data", str(self.data(3190)),
                         "--regression-name", "math", "--regression-margin", "0.05"])
        self.assertEqual(code, 0, doc)
        self.assertIn("math", doc["data"]["sentence"])
        code, doc = run(["campaign", "confirm", str(root), "--yes"])
        self.assertEqual(code, 0, doc)

    def test_confirm_sentence_comes_from_the_keeper_not_from_setup_json(self) -> None:     # R3
        root, created = self.make(regression=True)
        setup = json.loads((root / "setup.json").read_text())
        setup["claim"] = {**setup["claim"], "closing_margin": 0.3, "direction": "lower_is_better"}
        setup.update(gpu_hours=99.0, caps={"max_rounds": 7, "max_consecutive_fails": 7},
                     start_files=[["model.safetensors", "sha256:" + "e" * 64]], n_sealed_each=12)
        (root / "setup.json").write_text(json.dumps(setup))                  # edited after create
        code, doc = run(["campaign", "confirm", str(root), "--yes"])
        self.assertEqual(code, 0, doc)
        sentence = doc["data"]["sentence"]
        self.assertEqual(sentence, created["data"]["sentence"])
        for part in ("exact_match (higher_is_better)", "closing margin 0;", "GPU budget 3.625 hours",
                     "at most 3 rounds", "after 2 rounds", "1,595 items",
                     campaign_client.file_sha256(self.model / "model.safetensors")):
            self.assertIn(part, sentence)
        for edited in ("99 hours", "margin 0.3", "lower_is_better", "e" * 64, "7 rounds", " 12 items"):
            self.assertNotIn(edited, sentence)

    def test_create_refused_by_the_keeper_leaves_no_bound_directory(self) -> None:
        root, data = self.root(), self.data(1834)
        code, doc = run(self.create_args(root, data, "--no-regression-guard"))
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-6"))
        self.assertFalse(root.exists())
        root.mkdir(mode=0o700)                                         # an empty directory the person made stays
        code, doc = run(self.create_args(root, data, "--no-regression-guard"))
        self.assertEqual(code, 3)
        self.assertEqual(list(root.iterdir()), [])

    def test_create_refuses_a_root_other_users_can_reach(self) -> None:
        root = self.root()
        root.mkdir(mode=0o755)
        os.chmod(root, 0o755)
        code, doc = run(self.create_args(root, self.data(6380), "--no-regression-guard"))
        self.assertEqual(code, 3)
        self.assertEqual((doc["problems"][0]["rule"], doc["problems"][0]["field"]), ("AN-14", "root"))
        self.assertEqual(list(root.iterdir()), [])

    def test_unreadable_model_file_is_a_plain_refusal(self) -> None:
        model = self.base / f"locked-model-{self.counter}"
        model.mkdir()
        (model / "model.safetensors").write_bytes(b"w")
        os.chmod(model / "model.safetensors", 0)
        self.addCleanup(os.chmod, model / "model.safetensors", 0o600)
        if os.access(model / "model.safetensors", os.R_OK):
            self.skipTest("this user reads a mode 000 file (root)")
        args = self.create_args(self.root(), self.data(6380), "--no-regression-guard")
        args[args.index(str(self.model))] = str(model)
        code, out, err = run_text(args)
        self.assertEqual(code, 3)
        self.assertIn("PermissionError", err)
        self.assertNotIn("Traceback", err)

    def test_an_older_keeper_gets_a_plain_hint(self) -> None:
        root = self.confirmed()
        trust = CampaignTrust(root)
        unknown = Refused([Problem("AN-12", "op", "unknown op", "send hello")])
        with mock.patch.object(trust.client, "call", side_effect=unknown):
            with self.assertRaises(Refused) as cm:
                trust._call("campaign_status")
        self.assertIn(f"gatedtrain {campaign_client.CAMPAIGN_KEEPER_VERSION} keeper", cm.exception.problems[0].fix)

    def test_close_waivers_need_the_persons_yes(self) -> None:
        """`--skip-closing-test` and `--abandon-pending` are the person's waivers (AN-18), with the convention of
        `confirm` and `approve`: `--yes`, or `yes` typed after the prompt; no answer, another answer, or `--json`
        without `--yes` refuses before the keeper is asked."""
        root = self.confirmed()
        for flag in ("--skip-closing-test", "--abandon-pending"):
            with mock.patch.object(CampaignTrust, "close", autospec=True) as close:
                code, doc = run(["campaign", "close", str(root), flag])
                self.assertEqual((code, doc["problems"][0]["rule"], doc["problems"][0]["field"]), (3, "AN-18", "--yes"))
                for stdin, field in (("", "stdin"), ("no\n", "stdin")):
                    code, _out, err = run_text(["campaign", "close", str(root), flag], stdin)
                    self.assertEqual(code, 3, err)
                    self.assertIn("AN-18", err)
                    self.assertIn(cli.CLOSE_WAIVERS[flag], err)                  # the prompt names the waiver
                close.assert_not_called()
        code, out, err = run_text(["campaign", "close", str(root), "--skip-closing-test"], "yes\n")
        self.assertEqual(code, 0, err)
        self.assertIn(cli.CLOSE_WAIVERS["--skip-closing-test"], err)
        code, doc = run(["campaign", "close", str(root), "--abandon-pending", "--yes"])   # closed: the stored report
        self.assertEqual(code, 0, doc)

    def test_close_skip_closing_test_flag_reaches_the_keeper(self) -> None:
        root = self.confirmed()
        with mock.patch.object(CampaignTrust, "close", autospec=True,
                               side_effect=CampaignTrust.close) as close:
            code, doc = run(["campaign", "close", str(root), "--skip-closing-test", "--yes"])
        self.assertEqual(code, 0, doc)
        self.assertIs(close.call_args.kwargs["skip_closing_test"], True)
        self.assertEqual(doc["data"]["report"]["headline"], "no_gain_found")      # no accepted round: nothing to skip
        self.assertIsNone(doc["data"]["report"]["closing_test"])

    def test_report_text_names_each_closing_row(self) -> None:                          # B3
        rec = {"headline": "regression_not_held", "summary": ["not passed"],
               "rounds": [{"round": 1, "state": "passed", "accepted": True, "reason": "accepted"}],
               "closing": {"c": {"status": "PASS", "display": {"effect": 0.1, "ci_lower": 0.02, "ci_upper": 0.2}},
                           "regression": [{"name": "math", "tested": True, "held": False, "status": "FAIL"},
                                          {"name": "code", "tested": False, "held": None,
                                           "not_tested": "alpha_spent"}]},
               "closing_test": None, "gpu": {"keeper_gpu_hours": 0.25, "budget_gpu_hours": 4.0}}
        text = "\n".join(cli._report_lines(rec))
        self.assertIn("closing test on C: PASS, effect 0.1, interval [0.02, 0.2]", text)
        self.assertIn("regression set math: FAIL, not held", text)
        self.assertIn("regression set code: not tested (alpha_spent)", text)
        self.assertNotIn("None", text)
        skipped = {**rec, "headline": "closing_test_not_run", "closing": {"c": None, "regression": []},
                   "closing_test": {"run": False, "skipped_by": "person", "reason": "model_files_unavailable"}}
        text = "\n".join(cli._report_lines(skipped))
        self.assertIn("closing test: not run (closed by the person, reason model_files_unavailable)", text)

    # ---- status, report -------------------------------------------------------------------------------------------

    def test_status_json_has_no_scores(self) -> None:
        root = self.confirmed(regression=True)
        code, doc = run(["campaign", "status", str(root)])
        self.assertEqual(code, 0)
        data = doc["data"]
        self.assertEqual(set(data), {"state", "chain_head", "rounds", "caps", "wealth", "gpu_hours_used", "gpu",
                                     "keeper_mode", "modes_seen"})
        self.assertEqual(set(data["gpu"]), {"budget", "used", "driver_reported", "keeper", "left",
                                            "driver_not_reported"})

        def keys(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    yield k
                    yield from keys(v)
            elif isinstance(x, list):
                for v in x:
                    yield from keys(v)

        for key in keys(data):
            for banned in ("score", "effect", "interval", "p_value", "power", "reason", "status_reason"):
                self.assertNotIn(banned, key)
        code, out, _ = run_text(["campaign", "status", str(root)])
        self.assertEqual(code, 0)
        for banned in ("score", "effect", "interval"):
            self.assertNotIn(banned, out.lower())
        self.assertIn("open", out)

    def test_cli_never_prints_sealed_item(self) -> None:
        outputs: list[str] = []

        def both(argv, stdin=""):
            code, doc = run(argv, stdin)
            outputs.append(json.dumps(doc))
            c2, out, err = run_text(argv, stdin)
            outputs.extend([out, err])
            return code, c2

        root, data = self.root(), self.data(6380)
        both(self.create_args(root, data, "--no-regression-guard"))
        both(["campaign", "status", str(root)])
        both(["campaign", "confirm", str(root), "--yes"])
        both(["campaign", "status", str(root)])
        both(["campaign", "approve", str(root)], "yes\n")
        both(["campaign", "close", str(root)])
        both(["campaign", "report", str(root)])
        sealed = self.sealed_inputs()
        self.assertGreater(len(sealed), 3000)
        text = "\n".join(outputs)
        self.assertNotIn("question", text)
        self.assertFalse([i for i in sealed if i in text])

    # ---- approve, round-open, abandon, close ----------------------------------------------------------------------

    def test_approve_requires_yes_and_names_the_numbers(self) -> None:
        root = self.confirmed()
        code, _out, err = run_text(["campaign", "approve", str(root)], "")
        self.assertEqual(code, 3)
        self.assertIn("AN-18", err)
        code, doc = run(["campaign", "approve", str(root)])
        self.assertEqual(code, 3)
        self.assertEqual(doc["problems"][0]["field"], "--yes")
        code, out, err = run_text(["campaign", "approve", str(root)], "yes\n")
        self.assertEqual(code, 0, err)
        for part in ("round 1", "0.8", "3.62"):
            self.assertIn(part, err + out)
        code, doc = run(["campaign", "approve", str(root), "--yes"])    # the same approval again: the one on record
        self.assertEqual(code, 0, doc)
        d = doc["data"]
        self.assertEqual((d["round"], d["round_gpu_hours"]), (1, 0.8))
        self.assertTrue(d["envelope_sha256"].startswith("sha256:"))

    def test_round_open_abandon_close_paths(self) -> None:
        root = self.confirmed()
        pid = self.project_id("p-lifecycle")
        code, doc = run(["campaign", "round-open", str(root), "--project-id", pid])
        self.assertEqual(code, 3)                                       # not approved yet
        self.assertEqual(doc["problems"][0]["rule"], "AN-36")
        self.assertEqual(run(["campaign", "approve", str(root), "--yes"])[0], 0)
        code, doc = run(["campaign", "round-open", str(root), "--project-id", pid])
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["round"], 1)
        self.assertEqual(doc["data"]["start_files"], [list(f) for f in
                                                       json.loads((root / "setup.json").read_text())["start_files"]])
        _, status = run(["campaign", "status", str(root)])
        self.assertEqual(status["data"]["rounds"][0]["state"], "planned")
        code, doc = run(["campaign", "abandon", str(root), "--round", "1"])
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"], {"round": 1, "state": "abandoned", "keeper_mode": "same_user"})
        code, doc = run(["campaign", "abandon", str(root), "--round", "7"])
        self.assertEqual(code, 3)
        code, doc = run(["campaign", "close", str(root)])
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["report"]["headline"], "no_gain_found")
        code, doc = run(["campaign", "close", str(root), "--abandon-pending", "--yes"])   # closed: the stored report
        self.assertEqual(code, 0, doc)
        code, doc = run(["campaign", "approve", str(root), "--yes"])
        self.assertEqual(code, 3)
        code, doc = run(["campaign", "report", str(root)])
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["report"]["headline"], "no_gain_found")
        code, out, _ = run_text(["campaign", "report", str(root)])
        self.assertEqual(code, 0)
        for part in ("no_gain_found", "round 1"):
            self.assertIn(part, out)

    # ---- the observed keeper mode (AN-27, AN-29; owner decision D4) -----------------------------------------------

    def assert_mode(self, doc: dict, mode: str = "same_user") -> None:
        """A campaign command's JSON states the observed mode (`data.keeper_mode`) and, for a same-user keeper, the
        mode line in its warnings (as the project commands do); the test keeper runs as the test user."""
        self.assertEqual(doc["data"]["keeper_mode"], mode, doc)
        self.assertEqual(texts.MODE_LINE[mode] in doc["warnings"], mode == "same_user", doc)

    def test_every_campaign_command_states_the_observed_mode(self) -> None:
        root, doc = self.make()
        self.assert_mode(doc)
        steps = [["campaign", "add-regression", str(self.root()), "--regression-data", str(self.data(10)),
                  "--regression-name", "x"]]                   # refused (no campaign there): nothing to state
        self.assertEqual(run(steps[0])[0], 3)
        for argv in (["campaign", "confirm", str(root), "--yes"], ["campaign", "status", str(root)],
                     ["campaign", "approve", str(root), "--yes"]):
            code, doc = run(argv)
            self.assertEqual(code, 0, doc)
            self.assert_mode(doc)
        pid = self.project_id("p-mode")
        code, doc = run(["campaign", "round-open", str(root), "--project-id", pid])
        self.assert_mode(doc)
        code, doc = run(["campaign", "account-gpu", str(root), "--round", "1", "--seconds", "0"])
        self.assert_mode(doc)
        code, doc = run(["campaign", "abandon", str(root), "--round", "1"])
        self.assert_mode(doc)
        code, doc = run(["campaign", "status", str(root)])
        self.assertEqual(doc["data"]["modes_seen"], ["same_user"])
        for argv in (["campaign", "close", str(root)], ["campaign", "report", str(root)]):
            code, doc = run(argv)
            self.assertEqual(code, 0, doc)
            self.assert_mode(doc)
            self.assertEqual(doc["data"]["report"]["keeper_mode"], "same_user")
        code, out, _ = run_text(["campaign", "status", str(root)])
        self.assertEqual(out.splitlines()[0], texts.MODE_LINE["same_user"])
        code, out, _ = run_text(["campaign", "report", str(root)])
        lines = out.splitlines()
        self.assertEqual(lines[0], f"{texts.MODE_LINE['same_user']} {cli.STATED_BY_REPORT}")   # not asked now
        self.assertEqual(lines[1], "headline: no_gain_found" + texts.HEADLINE_SUFFIX_SAME_USER)
        code, out, _ = run_text(["campaign", "close", str(root)])               # the keeper was asked
        self.assertEqual(out.splitlines()[0], texts.MODE_LINE["same_user"])

    def test_the_stated_mode_is_weakened_by_this_clients_check(self) -> None:          # AN-29
        """`campaign status` states the weakest of the keeper's statement and this client's check of its listener:
        a keeper whose `campaign_status` says separate-user while the check shows the test keeper's same-user mode
        is stated same-user."""
        root, _doc = self.make()
        real = KeeperClient.call

        def call(client, op, project, args):
            out = real(client, op, project, args)
            return {**out, "keeper_mode": "separate_user"} if op == "campaign_status" else out
        with mock.patch.object(KeeperClient, "call", call):
            code, doc = run(["campaign", "status", str(root)])
        self.assertEqual(code, 0, doc)
        self.assert_mode(doc, "same_user")

    def test_create_with_a_requirement_the_keeper_cannot_meet_is_refused_before_anything_is_made(self) -> None:
        root, data = self.root(), self.data(6380)
        code, doc = run(self.create_args(root, data, "--no-regression-guard", "--require-keeper-mode", "separate-user"))
        self.assertEqual((code, doc["problems"][0]["rule"], doc["problems"][0]["field"]),
                         (3, "AN-28", "--require-keeper-mode"), doc)
        self.assertFalse(root.exists())
        code, doc = run(self.create_args(root, data, "--no-regression-guard", "--require-keeper-mode", "banana"))
        self.assertEqual(code, 2)

    def test_the_keeper_holds_the_requirement_when_the_client_is_misled(self) -> None:
        """A client that believes a separate-user keeper (its claim and the kernel's answer injected) sends the
        requirement; the keeper observes the test user's peer as same-user and refuses the open itself (AN-28), so
        the directory is not left bound."""
        root, data = self.root(), self.data(6380)
        real = KeeperClient.call

        def call(client, op, project, args):
            out = real(client, op, project, args)
            return {**out, "same_user": False, "keeper_mode": "separate_user"} if op == "hello" else out
        with mock.patch.object(KeeperClient, "call", call), \
                mock.patch.object(protocol, "attested_listener_uid", lambda sock: os.geteuid() + 1):
            code, doc = run(self.create_args(root, data, "--no-regression-guard", "--require-keeper-mode",
                                             "separate-user"))
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-28"), doc)
        self.assertFalse((root / "campaign.json").exists())

    def test_report_before_close_is_refused_and_does_not_close(self) -> None:
        root = self.confirmed()
        code, doc = run(["campaign", "report", str(root)])
        self.assertEqual(code, 3)
        self.assertEqual(doc["problems"][0]["rule"], "AN-36")
        _, status = run(["campaign", "status", str(root)])
        self.assertEqual(status["data"]["state"], "open")

    # ---- exit codes, verify ---------------------------------------------------------------------------------------

    def test_exit_codes(self) -> None:
        root = self.confirmed()
        self.assertEqual(run(["campaign", "status", str(root)])[0], 0)
        code, _ = run(["campaign", "status", str(self.base / "nothing-here")])      # no campaign: refused
        self.assertEqual(code, 3)
        code, doc = run(["campaign", "status"])                                      # usage error
        self.assertEqual((code, doc["problems"][0]["rule"]), (2, "USAGE"))
        code, doc = run(["campaign", "create", str(self.root()), "--keeper", str(self.base / "no.sock"),
                         "--data", str(self.data(10)), "--scorer", "exact_match", "--start-model", str(self.model),
                         "--no-regression-guard"])
        self.assertEqual(code, 3)                                                    # an unreachable keeper
        self.assertEqual(doc["problems"][0]["rule"], "AN-12")
        code, doc = run(["campaign", "create", str(self.root()), "--keeper", str(self.kp.socket),
                         "--data", str(self.base / "missing.jsonl"), "--scorer", "exact_match",
                         "--start-model", str(self.model), "--no-regression-guard"])
        self.assertEqual(code, 3)
        code, doc = run(["campaign", "close", str(root), "--final", str(self.base / "missing.json")])
        self.assertEqual(code, 3)

    def test_verify_before_close_is_refused(self) -> None:
        root = self.confirmed()
        code, doc = run(["campaign", "verify", str(root), "--keeper", str(self.kp.socket)])
        self.assertEqual(code, 3)
        self.assertFalse(doc["ok"])
        self.assertEqual((doc["problems"][0]["rule"], doc["problems"][0]["field"]), ("AN-36", "report.json"))

    def test_verify_exit_codes_follow_verify(self) -> None:
        root = self.confirmed()
        calls = []
        clean = {"anchor": "keeper", "fingerprint": "sha256:" + "0" * 64, "same_user": False, "root_docker": False,
                 "campaign_id": "sha256:" + "1" * 64, "checked": 4, "headline": "PASS", "regression_guard": "checked",
                 "rounds": 1, "projects_verified": [1], "projects_not_found": [], "report_guarantees": [],
                 "keeper_mode": "separate_user", "effective_mode": "separate_user",
                 "gpu": {"keeper": {"label": "keeper", "gpu_hours": 0.5, "source": "s"},
                         "driver_reported": {"label": "driver-reported", "gpu_hours": 1.0, "source": "d"},
                         "budget_gpu_hours": 4.0}}

        def fake(out):
            def verify_campaign(root_, *, keeper, fingerprint):
                calls.append((root_, keeper, fingerprint))
                return out
            return verify_campaign

        cases = [(clean, 0), ({**clean, "anchor": "fingerprint", "same_user": None, "root_docker": None}, 0),
                 ({**clean, "same_user": True}, 1), ({**clean, "root_docker": True}, 1),
                 ({**clean, "anchor": "none"}, 1), ({**clean, "projects_not_found": [2]}, 1),
                 ({**clean, "report_guarantees": ["an unknown guarantee"]}, 1),
                 ({**clean, "regression_guard": "waived"}, 0),
                 ({**clean, "effective_mode": "same_user"}, 1), ({**clean, "effective_mode": None}, 1)]
        for out, want in cases:
            with mock.patch("gatedtrain.ainative.verify_campaign.verify_campaign", fake(out)):
                code, doc = run(["campaign", "verify", str(root), "--keeper", str(self.kp.socket), "--fingerprint",
                                 "abc"])
            self.assertEqual((code, doc["ok"]), (want, want == 0), out)
            self.assertEqual(doc["data"]["checked"], 4)
        self.assertEqual(calls[0], (root, self.kp.socket, "abc"))
        with mock.patch("gatedtrain.ainative.verify_campaign.verify_campaign", fake(clean)):
            code, out, _err = run_text(["campaign", "verify", str(root), "--keeper", str(self.kp.socket)])
        self.assertEqual(code, 0)
        for part in ("verified against the keeper", "GPU hours, keeper: 0.5", "GPU hours, driver-reported"):
            self.assertIn(part, out)

    def test_campaign_directory_is_private(self) -> None:
        root = self.confirmed()
        self.assertEqual(stat.S_IMODE(os.stat(root).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(root / "records.jsonl").st_mode), 0o600)

    # ---- CampaignTrust --------------------------------------------------------------------------------------------

    def test_campaign_trust_ops(self) -> None:
        root = self.confirmed()
        trust = CampaignTrust(root)
        self.assertEqual(trust.chain_head(), [{"name": "config.json", "sha256": campaign_client.file_sha256(
            self.model / "config.json")}, {"name": "model.safetensors", "sha256": campaign_client.file_sha256(
                self.model / "model.safetensors")}])
        plan = trust.round_plan()
        self.assertEqual(plan["round"], 1)
        env = trust.approve_round(1, campaign_client.approval_sentence(trust.campaign_id, plan))
        self.assertEqual(env["kind"], "round_open")
        pid = self.project_id("p-trust")
        self.assertEqual(trust.round_open(pid)["round"], 1)
        self.assertEqual(trust.account_gpu(1, 3600)["round"], 1)
        self.assertEqual(trust.status()["gpu_hours_used"], 1.0)
        kinds = [json.loads(line)["kind"] for line in (root / "records.jsonl").read_text().splitlines()]
        self.assertEqual(kinds, ["campaign_confirmation", "round_open", "round_open"])
        self.assertEqual(trust.round_abandon(1)["state"], "abandoned")
        report = trust.close()
        self.assertEqual(report["kind"], "campaign_report")
        self.assertEqual(trust.stored_report(), report)

    def test_another_key_is_refused(self) -> None:
        root = self.confirmed()
        with KeeperProcess() as other:
            trust = CampaignTrust(root, client=other.client)
            with self.assertRaises(Refused) as cm:
                trust.status()
            self.assertEqual(cm.exception.problems[0].rule, "AN-14")


if __name__ == "__main__":
    unittest.main()
