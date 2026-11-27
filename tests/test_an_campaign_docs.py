"""The campaign feature is documented where a reader looks for it, honestly, and without host paths (design
revision 30, 05 section 18 campaigns; the owner tags `rev-30` of the design set when this is released).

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

    def test_the_campaign_docs_state_the_keeper_mode(self):
        """Claims match the observed mode: the README's campaign section states the separate-user guarantee
        only for a separate-user keeper and says what same-user mode gives and how each surface states it; the guide
        has the campaign keeper mode section; the changelog names the new fields and options."""
        from gatedtrain.ainative.keeper import texts

        readme = " ".join(_section((ROOT / "README.md").read_text(encoding="utf-8"), "## Campaigns (preview)").split())
        self.assertNotIn("held and scored by the keeper under its own OS user", readme)
        for word in ("separate-user mode", "same-user mode", "--accept-mode same-user", "--require-keeper-mode",
                     "keeper_mode", texts.HEADLINE_SUFFIX_SAME_USER.strip(" ()")):
            self.assertIn(word, readme, word)
        guide = (ROOT / "docs" / "ai-native.md").read_text(encoding="utf-8")
        section = " ".join(_section(guide, "### Campaign keeper mode").split())
        for word in ("mode_seen", "require_keeper_mode", "keeper_mode", "modes_seen", "--accept-mode same-user",
                     "--require-keeper-mode", "AN-29"):
            self.assertIn(word, section, word)
        self.assertNotIn("the driver sees the released rows only.", " ".join(guide.split()))
        entry = " ".join(_section((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), "## Changes in 0.8.0").split())
        for word in ("0.5.0 to 0.7.x", "mode_seen.json", "require_keeper_mode", "schema_version` 2",
                     "--accept-mode same-user", "--require-keeper-mode separate-user", "report_keeper_mode"):
            self.assertIn(word, entry, word)
        self.assertNotIn("0.5.0 and 0.6.0 reports", entry)

    def test_changelog_has_a_0_7_0_entry_for_the_campaign_work(self):
        raw = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        self.assertLess(raw.index("## Changes in 0.8.0"), raw.index("## Changes in 0.6.0"))
        entry = " ".join(_section(raw, "## Changes in 0.8.0").split())
        for text in ("gatedtrain campaign", "registration.clause.type", "non_inferiority", "equivalence",
                     "campaign_check_regression", "after the close", "report", "FAIL", "INCONCLUSIVE",
                     "under the campaign root", "LONG_OPS", "design revision 30", "AN-37", "0.0815", "OFFLINE_ROUND_LIMIT"):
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
        self.assertEqual(branch.group(1), "30")          # the campaign design is revision 30
        self.assertNotIn("CI stays at", dev)
        self.assertNotIn("not in a published", dev)


INTERNAL_IDS = re.compile(r"\b(D[2-4]|G[1-4]|K-?[0-9]+[a-z]?|AG[0-9]+|V1b)\b")   # work ids of the private plan


def _campaign_texts() -> dict[str, str]:
    """The public campaign texts: the README section, the 0.8.0 changelog entry, the guide's Campaigns section and
    the test reference's campaign section."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    guide = (ROOT / "docs" / "ai-native.md").read_text(encoding="utf-8")
    tests = (ROOT / "tests" / "README.md").read_text(encoding="utf-8")
    return {"README": _section(readme, "## Campaigns (preview)"), "CHANGELOG": _section(changelog, "## Changes in 0.8.0"),
            "guide": _section(guide, "## Campaigns"), "tests/README": tests[tests.index("## 16. Campaigns"):]}


class CampaignReleaseNotesTest(unittest.TestCase):
    """What the 0.8.0 release says about itself: no private work ids, the design revision not claimed as published,
    every known limit found in review, the rules the campaign uses, and the changes an ordinary user meets."""

    def test_no_internal_work_ids(self):
        for name, text in _campaign_texts().items():
            self.assertEqual(INTERNAL_IDS.findall(text), [], name)

    def test_the_design_revision_is_not_claimed_as_published(self):
        """The campaign design is revision 30 of the design set; no text says that revision is published, and every
        campaign text says in the same words that the owner tags `rev-30` when this is released."""
        said = "the owner tags `rev-30` of the design set when this is released"
        for name, text in _campaign_texts().items():
            flat = " ".join(text.split())
            self.assertNotIn("published with this release", flat, name)
            self.assertNotIn("prepared in the release notes", flat, name)
            self.assertNotIn("proposed separately", flat, name)
            self.assertNotIn("revision 29 (", flat, name)            # the pre-release wording
            if name != "README":                       # the README's campaign section names no design revision
                self.assertIn(said, flat, name)
        entry = " ".join(_campaign_texts()["CHANGELOG"].split())
        self.assertIn(f"design revision 30 ({said})", entry)

    def test_known_limits_found_in_review(self):
        texts = {k: " ".join(v.split()) for k, v in _campaign_texts().items() if k != "tests/README"}
        for name, flat in texts.items():
            for word in ("1,200 s", "1,211 s", "1.4 to 1.8 times", "--gpu-wait-s", "second OS user",
                         "per-round GPU budget", "driver-reported hours",
                         # the kill is not put on the trained model alone: a root job shared the GPU (observed)
                         "base model, and a root job was also running on the same GPU (when it started and how "
                         "much it slowed the arm were not measured)"):
                self.assertIn(word, flat, (name, word))
            self.assertNotIn("inferred", flat, name)
            self.assertNotIn("several times too low", flat, name)
        self.assertIn("about twice", texts["CHANGELOG"])

    def test_the_sampled_measurement_is_stated_for_the_text_pack_only_in_the_guide_and_the_known_limits(self):
        """The signed `decoding` limit is generic (`texts.SAMPLED_NOT_REPRODUCIBLE`, no count); the one measurement
        behind it is stated, as measured for the text pack, in the guide and the 0.8.0 known limits, and nowhere else
        in the public campaign texts."""
        measured = ("Measured for the text pack (its base model, Qwen3-0.6B, on 1,595 items that are not sealed, "
                    "temperature 0.7, 4 samples per item under 4 seeds): two runs of one sampled evaluation in two "
                    "containers gave bitwise identical prediction lines for 3,404 of 6,380 samples (every sample of "
                    "the first seed and about 600 of each other seed's), per-item means that differ on 384 of 1,595 "
                    "items, and accuracies within sampling error. Another pack, model or sampler may differ")
        flat = {k: " ".join(v.split()) for k, v in _campaign_texts().items()}
        self.assertIn(measured, flat["guide"])
        changelog = flat["CHANGELOG"]
        self.assertIn(measured, changelog[changelog.index("Known limits (read before running a campaign):"):])
        self.assertEqual(changelog.count("3,404"), 1)                          # the known limits only
        self.assertEqual(flat["guide"].count("3,404"), 1)
        for name in ("README", "tests/README"):
            self.assertNotIn("3,404", flat[name], name)
        generic = ("not guaranteed to be bitwise reproducible across runs (one repeated sampled evaluation in a second "
                   "container differed")
        for name in ("README", "CHANGELOG", "guide"):
            self.assertIn(generic, flat[name], name)

    def test_the_approval_refusal_order_of_round_open_is_stated(self):
        """A caller that reads the refusal field learns that round-open names a missing approval before any admission
        field, so it approves first and then meets the admission refusal."""
        said = ("`campaign round-open` without the person's approval of the next round is refused with the field "
                "`approval` before any admission field (`round`, `max_rounds`, `max_consecutive_fails`, `s_wealth`, "
                "`r_wealth`, `gpu_hours`)")
        flat = {k: " ".join(v.split()) for k, v in _campaign_texts().items()}
        for name in ("CHANGELOG", "guide"):
            self.assertIn(said, flat[name], name)

    def test_the_rules_lines_name_the_mode_rules(self):
        for name in ("CHANGELOG", "guide"):
            rules = re.search(r"^Rules: (.*?)(?:\n\n|\Z)", _campaign_texts()[name], re.S | re.M).group(1)
            for rule in ("AN-21", "AN-27", "AN-28", "AN-29", "AN-37"):
                self.assertIn(rule, rules, (name, rule))

    def test_changes_an_ordinary_user_meets(self):
        entry = " ".join(_campaign_texts()["CHANGELOG"].split())
        for word in ("15,600 s", "0.7.x", "does not know: its separate-user claim is not established",
                     "non_inferiority"):
            self.assertIn(word, entry, word)

    def test_the_verify_exit_paragraph_names_the_mode_exits(self):
        section = " ".join(_section((ROOT / "docs" / "ai-native.md").read_text(encoding="utf-8"),
                                    "## Campaigns").split())
        for word in ("same-user from any source", "unknown", "round_warnings"):
            self.assertIn(word, section, word)

    def test_new_lines_fit_120_columns(self):
        for name, text in _campaign_texts().items():
            if name == "tests/README":
                continue                                          # one table row per area
            long = [line for line in text.splitlines() if len(line) > 120 and "http" not in line
                    and not line.startswith("|")]
            self.assertEqual(long, [], name)


if __name__ == "__main__":
    unittest.main()
