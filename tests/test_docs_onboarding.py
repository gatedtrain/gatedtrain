"""The onboarding page says, before anything else, which pack to start with, which keeper mode to use for what, and which
claim each mode supports (AI-native slice 2, milestone M0, item C1). The claims are the ones the keeper prints
(`docs/ai-native.md` "Guarantee"); a mode is never described with the words of a stronger one (engineering standards 7).

The documents are read as text, like `test_an_campaign_docs.py`.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOST_PATH = re.compile(r"(/home/|/Users/|/mnt/)")


def _read(*parts: str) -> str:
    return " ".join(ROOT.joinpath(*parts).read_text(encoding="utf-8").split())


def _section(text: str, heading: str) -> str:
    match = re.search(rf"{re.escape(heading)} (.*?)(?= ## |\Z)", text, re.S)
    assert match, f"no section {heading!r}"
    return match.group(1)


class StartHereTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.page = _read("docs", "sudo-free-quickstart.md")
        cls.section = _section(cls.page, "## Start here")

    def test_the_section_comes_before_the_prerequisites(self) -> None:
        self.assertLess(self.page.index("## Start here"), self.page.index("## Prerequisites"))

    def test_text_pack_first_and_the_vlm_pack_is_advanced(self) -> None:
        text = self.section
        self.assertIn("gatedtrain-pack-text-gsm8k", text)
        self.assertRegex(text, r"(?i)text pack first")
        self.assertRegex(text, r"(?i)gatedtrain-pack-vlm-clevr[^.]*advanced|advanced[^.]*gatedtrain-pack-vlm-clevr")
        self.assertRegex(text, r"(?i)NeMo")

    def test_it_says_what_the_text_pack_is_today(self) -> None:
        """Honest about scope: the published text pack is one task, and each pack names the versions it needs."""
        self.assertRegex(self.section, r"(?i)GSM8K")
        self.assertRegex(self.section, r"(?i)README")

    def test_same_user_is_the_quick_start_and_separate_user_is_recommended_for_an_agent(self) -> None:
        text = self.section
        self.assertRegex(text, r"(?i)same-user[^.]*quick start|quick start[^.]*same-user")
        self.assertRegex(text, r"(?i)agent operates[^.]*separate-user|separate-user[^.]*agent operates")
        self.assertRegex(text, r"(?i)recommend")

    def test_every_mode_names_its_claim_and_what_it_does_not_support(self) -> None:
        text = self.section
        for mode in ("no keeper", "same-user", "separate-user"):
            self.assertIn(mode, text.lower())
        # What each mode supports, in the words of the keeper's guarantee texts.
        self.assertIn("procedure was followed", text)
        self.assertIn("sealed data stayed unseen", text)
        self.assertRegex(text, r"(?i)does not (protect|support|seal)")
        # The weakest claims are stated as weaker, never as the stronger one.
        self.assertIn("It does not seal anything", text)
        self.assertIn("sudo", text)

    def test_the_agent_must_not_confirm_and_the_limits_of_separate_user_are_named(self) -> None:
        text = self.section
        self.assertIn("keeper confirm", text)
        self.assertRegex(text, r"(?i)root|sudo")
        self.assertRegex(text, r"(?i)cooperative|only as strong as")

    def test_it_links_to_the_pypi_smoke_check_scope(self) -> None:
        """What CI proves about this path, and what it does not (no Docker, no keeper, no GPU)."""
        self.assertIn("pypi-smoke", _read("docs", "development.md"))

    def test_no_host_paths_or_machine_facts(self) -> None:
        self.assertIsNone(HOST_PATH.search(self.section))


class ChangelogTest(unittest.TestCase):
    def test_unreleased_entry_names_the_ci_job_and_the_docs_change(self) -> None:
        text = _read("CHANGELOG.md")
        entry = _section(text, "## Unreleased")
        self.assertIn("pypi-smoke", entry)
        self.assertIn("quickstart", entry.lower())
        self.assertRegex(entry, r"(?i)gatedtrain-agent")           # what the CI job does not cover


if __name__ == "__main__":
    unittest.main()
