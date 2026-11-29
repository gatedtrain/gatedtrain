"""The PyPI smoke check (design of the AI-native slice 2, milestone M0, item D1).

`tests/fixtures/ainative/pypi_smoke.py` walks the synthetic scenario pack from `project create` to `project report` with
the `gatedtrain` that the running interpreter imports, and `.github/workflows/pypi-smoke.yml` runs it in a clean virtual
environment that holds only what `pip install gatedtrain` brings from PyPI. These tests run the driver on the checkout
(CPU, a few seconds per run) and read the workflow as text: they cannot install from PyPI themselves.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from _support import FIXTURES

ROOT = Path(__file__).resolve().parents[1]
DRIVER = FIXTURES / "ainative" / "pypi_smoke.py"
WORKFLOW = ROOT / ".github" / "workflows" / "pypi-smoke.yml"
STAGES = ["intake_seal", "profile_data", "choose_task_and_base", "preregister", "build_train_set", "write_recipe",
          "smoke", "train", "evaluate_sealed", "gate", "report"]


def run_driver(work: Path, *args: str) -> subprocess.CompletedProcess:
    """The driver as the workflow runs it: a fresh process with no inherited import path of the checkout."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONHASHSEED"] = "0"
    return subprocess.run([sys.executable, str(DRIVER), "--work", str(work), *args], env=env, capture_output=True,
                          text=True, timeout=600)


def summary_of(proc: subprocess.CompletedProcess) -> dict:
    """The driver's last stdout line is one JSON object."""
    return json.loads(proc.stdout.strip().splitlines()[-1])


class DriverTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_walks_the_pack_to_a_passing_report(self) -> None:
        proc = run_driver(self.tmp / "a")
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        doc = summary_of(proc)
        self.assertEqual(doc["stages"], STAGES)
        self.assertEqual(doc["gate"], "PASS")
        report = Path(doc["report"])
        self.assertTrue(report.is_file(), report)
        self.assertIn("PASS", report.read_text(encoding="utf-8"))
        # Step 1 has no keeper: the report must say so (claims match the mode, standards 7).
        self.assertIn("unsealed (step 1)", report.read_text(encoding="utf-8"))

    def test_two_runs_give_the_same_result(self) -> None:
        first, second = (summary_of(run_driver(self.tmp / n)) for n in ("a", "b"))
        for key in ("gate", "delta_hat", "ci", "n_items"):
            self.assertEqual(first[key], second[key], key)

    def test_reports_the_package_it_ran(self) -> None:
        doc = summary_of(run_driver(self.tmp / "a"))
        self.assertRegex(doc["gatedtrain_version"], r"^\d+\.\d+\.\d+")
        self.assertTrue(Path(doc["gatedtrain_file"]).is_file())

    def test_require_installed_refuses_a_source_checkout(self) -> None:
        """The dev environment holds an editable install of the checkout: not what a PyPI user gets."""
        proc = run_driver(self.tmp / "a", "--require-installed")
        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        self.assertIn("not an installed distribution", proc.stderr)

    def test_expected_version_must_match(self) -> None:
        proc = run_driver(self.tmp / "a", "--expect-version", "0.0.1")
        self.assertEqual(proc.returncode, 3, proc.stdout + proc.stderr)
        self.assertIn("0.0.1", proc.stderr)

    def test_a_non_empty_work_directory_is_refused(self) -> None:
        work = self.tmp / "a"
        work.mkdir()
        (work / "leftover").write_text("x")
        proc = run_driver(work)
        self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)


class WorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        # PyYAML reads the key `on` as True.
        cls.triggers = cls.doc.get("on", cls.doc.get(True))
        cls.job = cls.doc["jobs"]["pypi-smoke"]
        cls.steps = cls.job["steps"]
        cls.runs = "\n".join(s.get("run", "") for s in cls.steps)

    def test_triggers_cover_pull_requests_main_schedule_and_manual(self) -> None:
        for key in ("pull_request", "push", "schedule", "workflow_dispatch"):
            self.assertIn(key, self.triggers)

    def test_it_installs_from_pypi_in_a_clean_venv_not_from_the_checkout(self) -> None:
        self.assertIn("-m venv", self.runs)
        self.assertRegex(self.runs, r"pip install[^\n]*\bgatedtrain\b")
        self.assertNotRegex(self.runs, r"pip install[^\n]*(\s-e\b|\s\.(\[|\s|$)|--editable)")
        self.assertNotIn("PYTHONPATH", self.text)

    def test_it_runs_the_driver_with_the_venv_python_and_requires_an_installed_distribution(self) -> None:
        self.assertIn("pypi_smoke.py", self.runs)
        self.assertIn("--require-installed", self.runs)
        self.assertRegex(self.runs, r"\.venv/bin/python|\$VENV/bin/python|venv/bin/python")

    def test_the_version_input_reaches_the_shell_only_through_the_environment(self) -> None:
        for step in self.steps:
            self.assertNotIn("${{", step.get("run", ""), step.get("name"))

    def test_actions_are_pinned_by_sha_and_permissions_are_read_only(self) -> None:
        self.assertEqual(self.doc["permissions"], {"contents": "read"})
        for step in self.steps:
            uses = step.get("uses")
            if uses:
                self.assertRegex(uses, r"@[0-9a-f]{40}$", uses)

    def test_the_pins_match_the_test_workflow(self) -> None:
        other = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
        for step in self.steps:
            if step.get("uses"):
                self.assertIn(step["uses"], other, step["uses"])

    def test_no_secrets_and_no_network_beyond_pypi(self) -> None:
        self.assertNotIn("secrets.", self.text)
        self.assertNotRegex(self.text, r"git clone|curl |wget |download\.pytorch")
        self.assertNotIn("--index-url", self.text)
        self.assertNotIn("--extra-index-url", self.text)

    def test_it_is_cpu_only_and_bounded(self) -> None:
        self.assertEqual(self.job["runs-on"], "ubuntu-24.04")
        self.assertLessEqual(self.job["timeout-minutes"], 30)


if __name__ == "__main__":
    unittest.main()
