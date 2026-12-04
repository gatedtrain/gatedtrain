"""The onboarding page says, before anything else, which pack to start with, which keeper mode to use for what, and which
claim each mode supports (AI-native slice 2, milestone M0, item C1). The claims are the ones the keeper prints; a mode
is never described with the words of a stronger one (engineering standards 7). So the quoted phrases are asserted
against the library's own text constants, not only against the page: when the library changes a guarantee, this test
fails until the page follows.

The documents are read as text, like `test_an_campaign_docs.py`.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.trust import UNSEALED_GUARANTEE
from gatedtrain.ainative.verify import CONSISTENCY_ONLY
from gatedtrain.ainative.verify_mode import ACCEPT_SAME_USER, ACCEPTED_WEAKER_MODE

ROOT = Path(__file__).resolve().parents[1]
HOST_PATH = re.compile(r"(/home/|/Users/|/mnt/)")


def _read(*parts: str) -> str:
    return " ".join(ROOT.joinpath(*parts).read_text(encoding="utf-8").split())


def _section(text: str, heading: str) -> str:
    match = re.search(rf"{re.escape(heading)} (.*?)(?= ## |\Z)", text, re.S)
    assert match, f"no section {heading!r}"
    return match.group(1)


def _row(section: str, start: str) -> str:
    """One row of the claim table in the (whitespace-normalised) section, from its first cell up to the next row."""
    match = re.search(rf"\| {re.escape(start)}.*?(?= \| (?:No keeper|Same-user keeper|Separate-user keeper)\b|$)",
                      section)
    assert match, f"no table row starting {start!r}"
    return match.group(0)


# Fragments of the separate-user guarantee (texts.KEEPER_GUARANTEE) that the page must quote as they are.
GUARANTEE_HELD = "held by a separate OS user running code the user's account cannot change"
GUARANTEE_CONDITION = ("the keeper found no rootful Docker or containerd access by the user's account, nor the account "
                       "in the docker, lxd, incus-admin or disk group, when this was stated or at any earlier check on "
                       "this sealed set (sudo is not checked)")
GUARANTEE_PER_ITEM = "a scenario pack's per-item generator runs the candidate inside the keeper process"
GUARANTEE_ROOT = "a root user, also one reached through sudo, or the keeper's own account can break all of it"
DOWNGRADED = "nothing is sealed from the user's account"      # texts.KEEPER_ROOT_DOCKER_GUARANTEE and the same-user text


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
        self.assertIn("rootless-nemo-rl.md", text)

    def test_packs_are_named_not_linked_by_org_or_repo_url(self) -> None:
        """Standards 1: no org or repo URLs in docs; a pack is referred to by its distribution name."""
        self.assertNotRegex(self.section, r"https?://")
        self.assertNotIn("github.com", self.section)

    def test_claims_about_other_repositories_are_limited_to_what_this_repository_can_check(self) -> None:
        """The text pack's image, trainer and version pins are its own README's to state."""
        for word in ("TRL", "CUDA", "digest", "0.6", "pinned image", "derived"):
            self.assertNotIn(word, self.section)
        self.assertRegex(self.section, r"(?i)README")
        self.assertRegex(self.section, r"(?i)GSM8K")

    def test_same_user_is_the_quick_start_and_separate_user_is_recommended_for_an_agent(self) -> None:
        text = self.section
        self.assertRegex(text, r"(?i)same-user[^.]*quick start|quick start[^.]*same-user")
        self.assertRegex(text, r"(?i)agent operates[^.]*separate-user|separate-user[^.]*agent operates")
        self.assertRegex(text, r"(?i)recommend")

    def test_every_mode_has_a_row(self) -> None:
        for start in ("No keeper", "Same-user keeper", "Separate-user keeper"):
            self.assertIn(f"| {start}", self.section)

    def test_the_no_keeper_row_says_nothing_is_sealed_and_names_the_library_text(self) -> None:
        row = _row(self.section, "No keeper")
        self.assertIn("It does not seal anything", row)
        self.assertIn(UNSEALED_GUARANTEE.split(":")[0], row)         # "unsealed (step 1)", the report's own words

    def test_the_same_user_row_is_the_weaker_claim_in_the_keepers_words(self) -> None:
        row = _row(self.section, "Same-user keeper")
        self.assertIn("The procedure was followed", row)
        self.assertIn("does not show that the sealed data stayed unseen", row)
        for phrase in ("followed the procedure", "does not protect the sealed items, the labels, the alpha ledger"):
            self.assertIn(phrase, texts.KEEPER_OWNER_RUN_GUARANTEE)
        self.assertIn("An agent with your shell can read them", row)

    def test_the_separate_user_row_quotes_the_guarantee_with_its_condition_and_its_limits(self) -> None:
        for phrase in (GUARANTEE_HELD, GUARANTEE_CONDITION, GUARANTEE_PER_ITEM, GUARANTEE_ROOT):
            self.assertIn(phrase, texts.KEEPER_GUARANTEE, "the page quotes a phrase the library no longer states")
            self.assertIn(phrase, _row(self.section, "Separate-user keeper"), phrase)

    def test_the_separate_user_row_says_what_a_rootful_docker_finding_does(self) -> None:
        """The condition has a consequence: the keeper states the downgraded text and `verify` exits 1."""
        row = _row(self.section, "Separate-user keeper")
        self.assertIn(DOWNGRADED, texts.KEEPER_ROOT_DOCKER_GUARANTEE)
        self.assertIn(DOWNGRADED, row)
        self.assertRegex(row, r"verify[^.]*exits? 1|exit 1")

    def test_the_separate_user_row_does_not_claim_more_than_the_guarantee(self) -> None:
        row = _row(self.section, "Separate-user keeper")
        self.assertNotIn("stayed unseen", row)                        # the row quotes the guarantee, it adds no claim

    def test_verify_is_described_for_no_keeper_and_for_same_user_with_the_exact_flag_and_line(self) -> None:
        text = self.section
        self.assertIn(CONSISTENCY_ONLY, text)
        self.assertRegex(text, r"consistent: \d* ?records|`consistent:")
        self.assertIn(f"--accept-mode {ACCEPT_SAME_USER}", text)
        self.assertIn(ACCEPTED_WEAKER_MODE.split(":")[0], text)        # "ACCEPTED WEAKER MODE"
        self.assertRegex(text, r"(?i)exits? 1")

    def test_the_page_says_what_ci_covers_and_where_that_is_written(self) -> None:
        """The link to the CI check lives on this page, so this page is what is tested."""
        self.assertIn("pypi-smoke", self.section)
        self.assertIn("development.md", self.section)
        self.assertRegex(self.section, r"(?i)no keeper")

    def test_no_host_paths_or_machine_facts(self) -> None:
        self.assertIsNone(HOST_PATH.search(self.section))


class ClaimDisciplineTest(unittest.TestCase):
    """Each exit statement, and the limits on the agent, are asserted in their own sentence, so changing one of them
    (exit 1 to exit 0, "not for an agent" removed) fails a test, and the page makes no claim stronger than the keeper's
    own text."""

    @classmethod
    def setUpClass(cls) -> None:
        section = _section(_read("docs", "sudo-free-quickstart.md"), "## Start here")
        cls.section = section
        cls.sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z`*])", section)

    def sentence(self, start: str) -> str:
        found = [x for x in self.sentences if start in x]
        self.assertEqual(len(found), 1, f"{start!r}: {found}")
        return found[0]

    def test_no_keeper_verify_exits_1(self) -> None:
        sentence = self.sentence("Without a keeper and without `--fingerprint`")
        self.assertIn("exits 1", sentence)
        self.assertNotIn("exits 0", sentence)

    def test_same_user_keeper_verify_exits_1_in_its_own_sentence(self) -> None:
        self.assertEqual(self.sentence("Against a same-user keeper"), "Against a same-user keeper it also exits 1.")

    def test_accepting_the_weaker_mode_is_the_only_exit_0_and_names_the_flag(self) -> None:
        sentence = self.sentence("To accept that weaker mode for one call")
        self.assertIn(f"--accept-mode {ACCEPT_SAME_USER}", sentence)
        self.assertIn("exits 0", sentence)
        self.assertEqual(len(re.findall(r"exits 0", self.section)), 1)

    def test_the_rootful_finding_makes_verify_exit_1_in_the_separate_user_row(self) -> None:
        row = _row(self.section, "Separate-user keeper")
        sentence = next(x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", row) if "did find such access" in x)
        self.assertIn("`gatedtrain verify` exits 1", sentence)

    def test_keeper_confirm_is_a_step_for_the_person_not_for_an_agent(self) -> None:
        sentence = next(x for x in self.sentences if "keeper confirm" in x)
        self.assertIn("`keeper confirm` is a step for you, not for an agent", sentence)

    def test_no_claim_stronger_than_the_guarantee(self) -> None:
        for pattern in (r"only mode that (guarantees|ensures|proves|seals)", r"\b(guarantees|ensures|proves) (that )?(the )?(sealed|data|labels)",
                        r"cannot be (read|seen|tampered)", r"fully (sealed|secure)", r"tamper-?proof", r"\bsecure\b",
                        r"(?<!not )show(s)? that the sealed data stayed unseen"):
            self.assertNotRegex(self.section, rf"(?i){pattern}")
        # The only mode named as able to support a claim is qualified by its conditions in the same sentence.
        sentence = self.sentence("Separate-user needs one sudo")
        self.assertRegex(sentence, r"only mode that can support a claim")
        self.assertIn("under the conditions below", sentence)


class DevelopmentNotesTest(unittest.TestCase):
    def test_the_smoke_check_limits_are_documented(self) -> None:
        text = _read("docs", "development.md")
        self.assertIn("pypi-smoke", text)
        self.assertRegex(text, r"(?i)not (be )?a required check|must not be a required check")
        self.assertRegex(text, r"(?i)latest")
        self.assertRegex(text, r"(?i)no notif|nobody is notified|not notified")
        self.assertRegex(text, r"(?i)weekly")


class ChangelogTest(unittest.TestCase):
    def test_release_entry_names_the_ci_job_and_the_docs_change(self) -> None:
        text = _read("CHANGELOG.md")
        entry = _section(text, "## Changes in 0.8.1")
        self.assertIn("pypi-smoke", entry)
        self.assertIn("quickstart", entry.lower())
        self.assertRegex(entry, r"(?i)gatedtrain-agent")           # what the CI job does not cover


if __name__ == "__main__":
    unittest.main()
