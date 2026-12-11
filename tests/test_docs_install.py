"""A stranger who finds gatedtrain on PyPI can install it and reach the first command from the README and the quickstart
alone (AI-native M1b, CPU dry-run findings F1 to F4, F5, F7, F8, F10, F12).

The documents are read as text, like `test_docs_onboarding.py`. Every command the pages give was run in a fresh
environment when this test was written; the test pins the sentences so a later edit cannot drop one silently.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST_PATH = re.compile(r"(/home/|/Users/|/mnt/)")


def _read(*parts: str) -> str:
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^{re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert match, f"no section {heading!r}"
    return match.group(1)


class ReadmeInstallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.readme = _read("README.md")
        cls.section = _section(cls.readme, "## Install")
        cls.flat = _flat(cls.section)

    def test_install_comes_before_try_it(self) -> None:
        self.assertLess(self.readme.index("\n## Install\n"), self.readme.index("\n## Try it\n"))

    def test_a_pypi_install_line_in_a_virtual_environment(self) -> None:
        self.assertIn("python3.12 -m venv .venv", self.section)
        self.assertIn(". .venv/bin/activate", self.section)
        self.assertRegex(self.section, r"(?m)^python -m pip install gatedtrain$")

    def test_says_which_pythons_work_and_what_the_failure_looks_like(self) -> None:
        self.assertRegex(self.flat, r"Python 3\.12 or 3\.13")
        self.assertIn("No matching distribution found", self.section)       # what 3.14 or newer prints (F1)
        self.assertIn("python3 --version", self.section)

    def test_stock_ubuntu_without_the_venv_module(self) -> None:
        self.assertIn("ensurepip is not available", self.section)           # the error text a reader will see (F2)
        self.assertIn("sudo apt install python3.12-venv", self.section)
        self.assertRegex(self.flat, r"(?i)administrator")
        self.assertIn("rm -rf .venv", self.section)                         # the failed attempt leaves a broken .venv
        self.assertIn("externally-managed-environment", self.section)       # PEP 668: do not install system-wide

    def test_uv_alternative_needs_no_administrator(self) -> None:
        self.assertIn("uv venv --python 3.12 .venv", self.section)
        self.assertIn("uv pip install gatedtrain", self.section)
        self.assertRegex(self.flat, r"(?i)uv venv[^.]*no pip|no `?pip`?|does not (?:put|install) `?pip`?")

    def test_first_check_and_version(self) -> None:
        self.assertIn("gatedtrain --version", self.section)
        self.assertIn("gatedtrain setup check", self.section)
        self.assertIn("pip show gatedtrain-agent", self.section)            # the agent has no --version (F12)

    def test_the_packs_and_the_agent_are_not_on_pypi(self) -> None:
        self.assertRegex(self.flat, r"not on PyPI")
        self.assertIn("gatedtrain-agent", self.section)
        self.assertIn("gatedtrain-pack-text-task", self.section)
        self.assertRegex(self.flat, r"(?i)git tag")

    def test_demo_install_is_separate_from_the_library(self) -> None:
        self.assertIn("gatedtrain[tier-a]", self.section)
        self.assertIn("PyTorch", self.section)

    def test_no_machine_facts(self) -> None:
        self.assertNotRegex(self.section, HOST_PATH)


class QuickstartOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.page = _read("docs", "sudo-free-quickstart.md")
        cls.flat = _flat(cls.page)
        cls.start = _flat(_section(cls.page, "## Start here").split("**Mode:")[0])

    def test_own_labelled_task_starts_with_the_text_task_pack(self) -> None:
        """F5: the page steered a reader to the GSM8K-only pack."""
        self.assertIn("gatedtrain-pack-text-task", self.start)
        self.assertLess(self.start.index("gatedtrain-pack-text-task"), self.start.index("gatedtrain-pack-text-gsm8k"))
        self.assertRegex(self.start, r"(?i)your own labelled")
        self.assertNotIn("github.com", self.start)

    def test_packs_are_not_on_pypi_and_the_page_points_to_their_readme(self) -> None:
        self.assertRegex(self.start, r"(?i)not on PyPI")
        self.assertRegex(self.start, r"(?i)README")

    def test_the_order_section_exists_and_comes_before_the_keeper(self) -> None:
        self.assertLess(self.page.index("## The order of the steps"), self.page.index("## Set up the keeper"))

    def test_a_project_made_before_the_model_download_is_dead(self) -> None:
        """F8: a null base_model_dirs refuses at choose_task_and_base and the pipeline file can no longer be edited."""
        order = _flat(_section(self.page, "## The order of the steps"))
        self.assertIn("AN-5", order)
        self.assertRegex(order, r"(?i)download the base model[^.]*before")
        self.assertRegex(order, r"(?i)new project")
        self.assertRegex(order, r"(?i)cannot be repaired|dead|cannot be edited")

    def test_the_guide_output_is_cut_into_a_pipeline_file_with_a_command(self) -> None:
        """F7: `setup guide` has no --out; the page gives a command that writes the file."""
        self.assertIn("setup guide --pack", self.page)
        self.assertIn("pipeline.yaml", self.page)
        self.assertRegex(self.page, r"(?m)^sed .*pipeline\.yaml")

    def test_uv_is_a_prerequisite_with_an_install_line(self) -> None:
        """F10."""
        self.assertRegex(self.flat, r"(?i)`?uv`? is needed")
        self.assertIn("python -m pip install uv", self.page)

    def test_no_machine_facts(self) -> None:
        self.assertNotRegex(self.page, HOST_PATH)


if __name__ == "__main__":
    unittest.main()
