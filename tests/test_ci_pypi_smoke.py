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

from gatedtrain.ainative.trust import UNSEALED_GUARANTEE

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
        # Step 1 has no keeper: the structured report states exactly the library's unsealed text (standards 7), and
        # the driver imports that text instead of keeping a copy of it.
        self.assertEqual(doc["sealed_guarantee"], UNSEALED_GUARANTEE)
        self.assertIn(UNSEALED_GUARANTEE, report.read_text(encoding="utf-8"))
        self.assertEqual(doc["report_status"], "PASS")
        # The driver also keeps its own literal words of that text, so a change of the library's text that drops the
        # unsealed statement still fails the walk (the library's constant alone would follow the change).
        source = DRIVER.read_text(encoding="utf-8")
        for phrase in ("unsealed (step 1)", "can read the sealed items"):
            self.assertIn(f'"{phrase}"', source)
            self.assertIn(phrase, UNSEALED_GUARANTEE)
            self.assertIn(phrase, doc["sealed_guarantee"])

    def test_the_driver_docstring_makes_no_claim_about_another_project(self) -> None:
        self.assertNotRegex(DRIVER.read_text(encoding="utf-8"), r"as `do` does")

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
    """The workflow is read as data, one step at a time: a property that holds only over all `run` texts joined would
    still pass when the right command sits in the wrong step."""

    VENV_PYTHON = '"$RUNNER_TEMP/smoke-venv/bin/python"'

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = WORKFLOW.read_text(encoding="utf-8")
        cls.doc = yaml.safe_load(cls.text)
        # PyYAML reads the key `on` as True.
        cls.triggers = cls.doc.get("on", cls.doc.get(True))
        cls.job = cls.doc["jobs"]["pypi-smoke"]
        cls.steps = cls.job["steps"]

    def step(self, name: str) -> dict:
        found = [s for s in self.steps if s.get("name") == name]
        self.assertEqual(len(found), 1, name)
        return found[0]

    @staticmethod
    def command(step: dict) -> str:
        """The step's script with line continuations joined, one command per line."""
        return re.sub(r"\\\n\s*", " ", step["run"])

    def test_triggers_cover_pull_requests_main_schedule_and_manual(self) -> None:
        for key in ("pull_request", "push", "schedule", "workflow_dispatch"):
            self.assertIn(key, self.triggers)
        self.assertNotIn("pull_request_target", self.triggers)
        self.assertNotIn("pull_request_target", self.text)

    def test_the_venv_is_created_and_gatedtrain_is_installed_by_that_venvs_python_from_pypi(self) -> None:
        install = self.step("Install gatedtrain from PyPI")
        lines = [ln.strip() for ln in self.command(install).splitlines() if ln.strip()]
        self.assertIn('python -m venv "$RUNNER_TEMP/smoke-venv"', lines)
        self.assertIn(f'{self.VENV_PYTHON} -m pip install "gatedtrain${{VERSION:+==$VERSION}}"', lines)
        # Nothing in the install step reads the checkout or another index.
        for line in lines:
            if "pip install" in line:
                self.assertNotRegex(line, r"(\s-e\b|--editable|\s\.(\[|\s|$)|-r |--index-url|--extra-index-url|--find-links)")

    def test_the_driver_runs_with_exactly_the_venv_python_and_requires_an_installed_distribution(self) -> None:
        walk = self.step("Walk the synthetic pack to a report")
        lines = [ln.strip() for ln in self.command(walk).splitlines() if "pypi_smoke.py" in ln]
        self.assertEqual(len(lines), 1, lines)
        self.assertEqual(lines[0], f'{self.VENV_PYTHON} tests/fixtures/ainative/pypi_smoke.py "${{args[@]}}"')
        base = [ln.strip() for ln in walk["run"].splitlines() if ln.strip().startswith("args=(")]
        self.assertEqual(base, ['args=(--work "$RUNNER_TEMP/smoke-work" --require-installed)'])

    def test_no_import_path_back_door(self) -> None:
        self.assertNotIn("PYTHONPATH", self.text)
        self.assertNotIn("PYTHONHOME", self.text)
        for step in self.steps:
            self.assertNotIn("working-directory", step)

    def test_the_version_input_reaches_the_shell_only_through_the_environment(self) -> None:
        for step in self.steps:
            self.assertNotIn("${{", step.get("run", ""), step.get("name"))
        for name in ("Install gatedtrain from PyPI", "Walk the synthetic pack to a report"):
            self.assertEqual(self.step(name)["env"], {"VERSION": "${{ inputs.version }}"})

    def test_the_expected_version_is_passed_as_one_argument_not_split_by_the_shell(self) -> None:
        run = self.step("Walk the synthetic pack to a report")["run"]
        self.assertNotRegex(run, r"\$expect\b|\$\{expect\}")                  # an unquoted word-split variable
        self.assertIn('"${args[@]}"', run)
        self.assertIn('args+=(--expect-version "$VERSION")', run)

    def test_permissions_are_read_only_at_the_workflow_and_the_job_and_no_token_or_secret_is_used(self) -> None:
        self.assertEqual(self.doc["permissions"], {"contents": "read"})
        self.assertEqual(self.job.get("permissions", {"contents": "read"}), {"contents": "read"})
        self.assertNotRegex(self.text, r"(?i)(secrets\.|GITHUB_TOKEN|id-token|: *write)")
        self.assertNotIn("environment", self.job)

    def test_every_action_is_pinned_by_sha_to_a_pin_the_test_workflow_also_uses(self) -> None:
        other = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
        uses = [s["uses"] for s in self.steps if "uses" in s]
        self.assertEqual(len(uses), 2)
        for ref in uses:
            self.assertRegex(ref, r"@[0-9a-f]{40}$", ref)
            self.assertIn(ref, other, ref)
        checkout = next(s for s in self.steps if s.get("uses", "").startswith("actions/checkout@"))
        self.assertIs(checkout["with"]["persist-credentials"], False)

    def test_no_network_beyond_pypi(self) -> None:
        self.assertNotRegex(self.text, r"git clone|curl |wget |download\.pytorch")
        self.assertNotIn("--index-url", self.text)
        self.assertNotIn("--extra-index-url", self.text)

    def test_it_is_cpu_only_and_bounded(self) -> None:
        self.assertEqual(self.job["runs-on"], "ubuntu-24.04")
        self.assertLessEqual(self.job["timeout-minutes"], 30)


if __name__ == "__main__":
    unittest.main()
