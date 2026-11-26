"""The campaign feature is documented where a reader looks for it, honestly, and without host paths (design
revision 29, 05 section 18 campaigns).

The documents are read as text: the README section lists the person's steps and the limits, the changelog has an
0.8.0 entry for the behaviour changes, the guide quotes the keeper's current guarantee, and CI and the
development guide name the same design revision.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(*parts: str) -> str:
    return " ".join((ROOT.joinpath(*parts)).read_text(encoding="utf-8").split())


def _section(text: str, heading: str) -> str:
    match = re.search(rf"^{re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    assert match, f"no section {heading!r}"
    return match.group(1)


STEPS = ("campaign create", "campaign add-regression", "campaign confirm", "campaign approve",
         "campaign round-open", "campaign close", "campaign report", "campaign verify")
LIMITS = ("0.08", "0.0815", "600", "zero-width", "INCONCLUSIVE", "cooperative", "offline", "open attempt",
          "driver-reported", "1.5", "decoding")
HOST_PATH = re.compile(r"(/home/|/Users/|/mnt/)")                    # generic host-path prefixes, no names


class CampaignDocsTest(unittest.TestCase):
    def test_readme_has_a_campaign_section_with_steps_and_limits(self):
        raw = (ROOT / "README.md").read_text(encoding="utf-8")
        section = " ".join(_section(raw, "## Campaigns (preview)").split())
        for step in STEPS:
            self.assertIn(step, section)
        for word in LIMITS:
            self.assertIn(word, section, word)
        for word in ("per-round approval", "max-rounds", "max-consecutive-fails", "regression"):
            self.assertIn(word, section, word)

    def test_changelog_has_a_0_7_0_entry_for_the_campaign_work(self):
        raw = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertLess(raw.index("## Changes in 0.8.0"), raw.index("## Changes in 0.6.0"))
        entry = " ".join(_section(raw, "## Changes in 0.8.0").split())
        for text in ("gatedtrain campaign", "registration.clause.type", "non_inferiority", "equivalence",
                     "campaign_check_regression", "after the close", "report", "FAIL", "INCONCLUSIVE",
                     "under the campaign root", "LONG_OPS", "design revision 29", "AN-36", "0.0815", "OFFLINE_ROUND_LIMIT"):
            self.assertIn(text, entry, text)

    def test_guide_has_a_campaign_section_and_quotes_the_current_guarantee(self):
        from gatedtrain.ainative.keeper import texts

        guide = _read("docs", "ai-native.md")
        self.assertIn("## Campaigns", guide)
        self.assertIn(f'"{texts.KEEPER_GUARANTEE}"', guide)
        self.assertIn("campaign", _read("docs", "commands.md"))

    def test_no_host_paths_or_attribution_in_the_new_texts(self):
        for name in ("README.md", "CHANGELOG.md", "docs/ai-native.md", "docs/commands.md", "docs/development.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIsNone(HOST_PATH.search(text), name)
            self.assertNotIn("Co-Authored-By", text, name)
            self.assertNotIn("Generated with", text, name)

    def test_ci_and_the_development_guide_name_the_same_design_revision(self):
        ci = (ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
        # since 0.7.1 the workflow names the revision once (`DESIGN_REVISION`) and clones `--branch "$DESIGN_REVISION"`
        branch = re.search(r"^\s*DESIGN_REVISION: rev-(\d+)\s*$", ci, re.M)
        self.assertIn('--branch "$DESIGN_REVISION"', ci)
        self.assertIsNotNone(branch)
        dev = _read("docs", "development.md")
        self.assertIn(f"design set at `rev-{branch.group(1)}`", dev)
        self.assertIn(f"implements revision {branch.group(1)} of", dev)


if __name__ == "__main__":
    unittest.main()
