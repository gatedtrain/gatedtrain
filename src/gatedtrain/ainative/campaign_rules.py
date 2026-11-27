"""AN-37 (campaign): pure admission rules for the next round of a self-rewriting campaign (design section 5.4), and
the one predicate for the file names of a campaign's chain head (`plain_file_name`), which the keeper and the client
both apply.

No I/O. Refusals carry the rule, the field and a fix; they never quote sealed-derived values (wealth, scores).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..errors import Problem
from .alpha_investing import bid, can_bid, settle

# The campaign rule id, defined here only; every campaign module imports it. AN-26 is the released greedy-decoding
# rule (0.6.0), AN-27..AN-34 are the keeper mode and setup rules of 0.7.0 and AN-35 is the keeper's owner-side options
# rule of 0.7.1 (design revision 28) and AN-36 is `setup eval-tree` of 0.7.2, so the campaign takes AN-37.
RULE = "AN-37"
# Trust constant (not configurable): the most rounds any campaign may confirm (design section 5.4). Each round spends
# S alpha and up to one test per regression set; past eight rounds S's alpha-investing bids are too small to pass.
HARD_CEILING = 8
# Configuration defaults (the person may confirm other caps within 1..HARD_CEILING; design section 5.4).
DEFAULT_MAX_ROUNDS = 3
DEFAULT_MAX_CONSECUTIVE_FAILS = 2
# The longest file name of a start file or a chain-head file, in characters. The usual file-name limit of Linux file
# systems (NAME_MAX, 255) counts bytes, not characters: a name with characters outside ASCII can pass this check and
# still be too long for a file, so the check bounds the name's size but does not promise that it fits the file system.
MAX_FILE_NAME_CHARS = 255


def plain_file_name(name: object) -> bool:
    """A file name of 1 to `MAX_FILE_NAME_CHARS` characters without a path separator, not `.` or `..`, and without a
    control character (NUL, tab, newline and the rest of 0-31, and DEL). The keeper checks the start files at
    `campaign_open` and a round candidate's files before the grant with it (they become the chain head), and the
    client's `KeeperTrust.chain_head` checks the keeper's answer with it, so the keeper never stores a name the client
    would refuse later."""
    return isinstance(name, str) and 0 < len(name) <= MAX_FILE_NAME_CHARS and "/" not in name and \
        name not in (".", "..") and not any(ord(c) < 32 or ord(c) == 127 for c in name)


@dataclass(frozen=True)
class Caps:
    max_rounds: int = DEFAULT_MAX_ROUNDS
    max_consecutive_fails: int = DEFAULT_MAX_CONSECUTIVE_FAILS
    ceiling: int = HARD_CEILING


def failed_bids(wealth: float) -> list[float]:
    """The bids of consecutive non-pass attempts from `wealth`, until no bid is allowed (the planning bids)."""
    out: list[float] = []
    while can_bid(wealth):
        alpha = bid(wealth)
        out.append(alpha)
        wealth = settle(wealth, alpha, False)["wealth_after"]
    return out


def r_can_fund(wealth: float) -> bool:
    """A regression set's ledger can fund the next round's test and, after that test fails, still the closing test
    (the reserve `admit_round` keeps; design section 5.4)."""
    if not can_bid(wealth):
        return False
    return can_bid(settle(wealth, bid(wealth), False)["wealth_after"])


def _problem(field: str, message: str, fix: str) -> Problem:
    return Problem(RULE, field, message, fix)


def admit_round(*, rounds_submitted: int, consecutive_fails: int, caps: Caps, s_wealth: float,
                r_wealths: list[float], gpu_hours_left: float, round_gpu_hours: float,
                closing_gpu_hours: float, any_passed: bool) -> list[Problem]:
    """Problems that forbid starting another round; an empty list means the round is admitted.

    `any_passed` does not relax any check: the round about to start may itself be the first pass, so the closing
    reserves (R wealth, GPU hours) are always required."""
    problems: list[Problem] = []
    limit = min(caps.max_rounds, caps.ceiling, HARD_CEILING)
    if rounds_submitted >= limit:
        problems.append(_problem("max_rounds", "the campaign has used all the sealed round attempts it allows",
                                 "close the campaign with the closing test, or stop"))
    if consecutive_fails >= caps.max_consecutive_fails:
        problems.append(_problem("max_consecutive_fails", "the last rounds did not pass, so the campaign must stop",
                                 "close the campaign; a new campaign needs new sealed data"))
    if not can_bid(s_wealth):
        problems.append(_problem("s_wealth", "the round set's alpha wealth cannot fund another attempt",
                                 "close the campaign; the alpha ledger of this set has run out"))
    for wealth in r_wealths:
        if not r_can_fund(wealth):
            problems.append(_problem("r_wealth", "a regression set could not fund the closing test after a failed "
                                     "round test", "close the campaign without starting another round"))
            break
    if gpu_hours_left < round_gpu_hours + closing_gpu_hours:
        problems.append(_problem("gpu_hours", "the remaining GPU budget does not cover one more round plus the "
                                 "closing test", "close the campaign; the GPU budget was fixed when the campaign was "
                                 "confirmed, so a larger budget needs a new campaign"))
    return problems
