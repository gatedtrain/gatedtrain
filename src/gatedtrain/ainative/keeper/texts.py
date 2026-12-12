"""The keeper's guarantee and known-limit texts (design 05 §18.9; spec §5.2, §5.3, §5.7).

`sealed_guarantee` picks the text a keeper states: `KEEPER_OWNER_RUN_GUARANTEE` in same-user mode (AN-27: the observed
mode, else the uids), since then nothing is sealed from the user's account, whatever the rootful-access detection
says; else `KEEPER_ROOT_DOCKER_GUARANTEE` when the detection (AN-21) is positive now or was at any check on the sealed
set; else `KEEPER_GUARANTEE`. `KEEPER_SAME_USER_GUARANTEE` is the same-user text of keepers before 0.7.0.
`KEEPER_GUARANTEE_V1` is the revision 23 text (gatedtrain 0.4.0), stated before rootful access was checked: no keeper
states it any more, and `verify` exits 1 on a report that carries it (AN-14). `KEEPER_GUARANTEE_V2` is the revision 25
text, from before campaigns, which every separate-user keeper of gatedtrain 0.5.0 to 0.7.x states (0.7.x names it
`KEEPER_GUARANTEE`): no keeper of this version states it, but `verify` still accepts it (`ACCEPTED_GUARANTEES`), since
it was true of every set such a keeper served, and reads the separate-user mode from it (`SEPARATE_USER_TEXTS`).

The campaign report's texts (design section 5.2, 5.4, 5.5, 5.6, 6) are at the end: `campaign_known_limits` and
`REGRESSION_WAIVED`, and the campaign's decoding texts (SAMPLED-CAMPAIGN-DESIGN section 2.2): the confirmation clause
and the phrases the sentence must name (`decoding_confirmation_clause`, `decoding_tokens`), the report line and the
known limit that state the estimand (`decoding_report_line`, `decoding_limit_text`).
"""

from __future__ import annotations

from ...registration import is_greedy
from .modes import SAME_USER, SEPARATE_USER
from ..alpha_investing import TARGET_ALPHA

KEEPER_GUARANTEE_V1 = ("the sealed items, registrations, claims, ledger and per-item records are held by a separate OS "
                       "user running code the user's account cannot change, and every record is signed; the candidate "
                       "runs inside the keeper process, not in a container (a model format that executes code is "
                       "refused); the original data file and the metric confirmation are only as strong as the user's "
                       "own account; a root user or the keeper's own account can break all of it.")

# design 05 §18.9 (revision 25), verbatim: the separate-user text, with the rootful-access check and the keeper's
# inference container, stated by every separate-user keeper of gatedtrain 0.5.0 to 0.7.x. A report that states it is
# still a valid separate-user report: `verify` accepts it beside `KEEPER_GUARANTEE` (`ACCEPTED_GUARANTEES`).
KEEPER_GUARANTEE_V2 = ("the sealed items, registrations, claims, ledger and per-item records are held by a separate OS "
                       "user running code the user's account cannot change, and every record is signed; the keeper "
                       "found no rootful Docker or containerd access by the user's account, nor the account in the "
                       "docker, lxd, incus-admin or disk group, when this was stated or at any earlier check on this "
                       "sealed set (sudo is not checked); a scenario pack's per-item generator runs the candidate "
                       "inside the keeper process, and a batch generator runs it in a container of the keeper's own "
                       "rootless Docker with no network, a read-only root file system and the predictions as its only "
                       "output; either way the candidate is a copy of the model files the keeper hashed, and a model "
                       "format that executes code is refused; an escape from that container through a bug in the "
                       "inference code or the kernel gives the keeper's account; the original data file and the metric "
                       "confirmation are only as strong as the user's own account; a root user, also one reached "
                       "through sudo, or the keeper's own account can break all of it.")

# The keeper that serves campaigns (design section 5.2 change 6): the revision 25 text with a campaign's own sealed
# sets and the person's campaign steps named. The new keeper states it for every set, campaign or not.
KEEPER_GUARANTEE = ("the sealed items, registrations, claims, ledger and per-item records are held by a separate OS "
                    "user running code the user's account cannot change, and every record is signed; the keeper "
                    "found no rootful Docker or containerd access by the user's account, nor the account in the "
                    "docker, lxd, incus-admin or disk group, when this was stated or at any earlier check on this "
                    "sealed set (sudo is not checked); a scenario pack's per-item generator runs the candidate "
                    "inside the keeper process, and a batch generator runs it in a container of the keeper's own "
                    "rootless Docker with no network, a read-only root file system and the predictions as its only "
                    "output; either way the candidate is a copy of the model files the keeper hashed, and a model "
                    "format that executes code is refused; an escape from that container through a bug in the "
                    "inference code or the kernel gives the keeper's account; a campaign's round set is scored only "
                    "for the round projects it enrolled and its closing and regression sets only by its own "
                    "operations, within the caps the person confirmed, and the closing set only once, at its close; "
                    "the original data file, the metric confirmation, a campaign's confirmation and its round "
                    "approvals are only as strong as the user's own account; a root user, also one reached through "
                    "sudo, or the keeper's own account can break all of it.")

# The separate-user texts `verify` accepts in a report without a warning (AN-14): the current one and the revision 25
# one (the reports of 0.5.0 to 0.7.x keepers stay valid).
ACCEPTED_GUARANTEES = (KEEPER_GUARANTEE, KEEPER_GUARANTEE_V2)

KEEPER_ROOT_DOCKER_GUARANTEE = ("the keeper runs as a separate OS user, but the user's account can reach a rootful "
                                "Docker or containerd daemon or holds a root-equivalent group (docker, lxd, "
                                "incus-admin or disk), or did at a check while this sealed set was in use, and through "
                                "that can read the keeper's state and signing key: the records are signed, but nothing "
                                "is sealed from the user's account; remove the user from those groups, end the "
                                "sessions that still carry them, and take in new data")

KEEPER_SAME_USER_GUARANTEE = ("the keeper runs as the owner's own OS user, so anything running as the user can read "
                              "its state and signing key: the records are signed, but nothing is sealed (a test or "
                              "development setup)")

# AN-27 (the same-user mode as a supported tier): what a keeper under the owner's own OS user states from now on. It
# says what is still true (the procedure) and what is not (the data is not sealed from the user's account). The
# text above stays a recognised legacy text, so reports made before this one still verify and still warn.
KEEPER_OWNER_RUN_GUARANTEE = (
    "the keeper ran under the same OS user as the owner (same-user mode). It followed the procedure: the "
    "registration was signed before training, every sealed attempt spent its alpha before it was scored, and a "
    "batch generator's model ran in a container without network access that was given the inputs only, never the "
    "labels (a per-item generator runs inside the keeper process, without that confinement). It does not protect "
    "the sealed items, the labels, the alpha ledger or its signing key from anything running as that user, such as "
    "an agent with a shell, so these records show that the procedure was followed, not that the sealed data stayed "
    "unseen. Run the keeper under a separate OS user (`gatedtrain setup keeper --mode separate-user`, one sudo) for "
    "that guarantee.")

# AN-27: the signed guarantee texts that state each keeper mode, named once (`modes.mode_of_text` reads the mode of a
# report from them; `verify` and `verify_mode` sort report texts with them). Separate-user: the accepted texts (this
# version's and `KEEPER_GUARANTEE_V2`, which every separate-user keeper of 0.5.0 to 0.7.x states), the rootful-access
# text (its rootful flag is separate, see `verify`) and the revision 23 text. Same-user: the legacy text and the one a
# same-user keeper states from 0.7.0 on.
SEPARATE_USER_TEXTS = (*ACCEPTED_GUARANTEES, KEEPER_ROOT_DOCKER_GUARANTEE, KEEPER_GUARANTEE_V1)
SAME_USER_TEXTS = (KEEPER_SAME_USER_GUARANTEE, KEEPER_OWNER_RUN_GUARANTEE)

# The one line every surface prints for the observed mode (AN-27); a surface never words a weaker mode like a stronger.
MODE_LINE = {
    SEPARATE_USER: "keeper mode: separate-user (the sealed data and the signing key are held by another OS user)",
    SAME_USER: "keeper mode: same-user (NOT sealed from the user's account: the procedure is followed, the sealed "
               "data is not protected from anything running as the user; to harden: gatedtrain setup keeper --mode "
               "separate-user)"}

# The limit of any statement of the mode that is read without the keeper listening: "separate-user" is then what the key
# holder states (AN-27), and on a same-user keeper the holder is the user's own account.
MODE_STATED_NOTE = ("note: the mode is as stated by the holder of the key (a same-user keeper's key is readable by the "
                    "user, and a signature proves only who wrote the records); the kernel's check of the listener "
                    "(AN-29) holds for the reader's own account and the account that owns the project files; a reader "
                    "under a third account must anchor with a fingerprint taken from the real keeper")

# Appended to a report headline in same-user mode, so "PASS" is never read next to "sealed" without the qualifier.
HEADLINE_SUFFIX_SAME_USER = " (same-user keeper: procedure followed; sealed data not protected from the user's account)"

# Appended to the intake plan's "will be sealed" sentence in same-user mode: the plan must not promise a seal the mode does
# not give.
PLAN_SEALED_SAME_USER = ("The keeper is in same-user mode: the sealed part is kept apart by the procedure only, not "
                         "protected from anything running as your user.")

COMPUTE_BACKEND_SOURCE = "the driver's job records (cooperative, not checked by the keeper)"   # AN-10 `compute`

# The limit of the image provenance in a report and in `verify` (IMG-7): the keeper recognises an image ID, it never saw
# which image ran.
LIMIT_IMAGES_NOT_OBSERVED = ("not observed: job records are the driver's (agent-writable); the keeper recognises an image "
                             "ID but never saw which image ran")

LIMIT_ORIGINAL_DATA = ("the original data file is the user's and stays readable to anything running as the user; run "
                       "intake before handing the project to an agent and keep the original out of its reach")

LIMIT_KEEPER_CONFIRMATION = ("an agent with the user's shell can run `gatedtrain keeper confirm` too; the keeper "
                             "records that the confirmation came from the owner uid, not that a human typed it")


def sealed_guarantee(keeper_uid: int, owner_uid: int, *, root_docker: bool = False, mode: str | None = None) -> str:
    """The guarantee a keeper running as `keeper_uid` for the user `owner_uid` states; `root_docker`: the rootful-access
    detection (AN-21) is positive now or was at a check on the sealed set. `mode` (AN-27): the observed mode; when
    given it decides same-user or not (a same-user keeper's text takes precedence over the rootful one); without it
    the uids decide, as before."""
    same_user = (keeper_uid == owner_uid) if mode is None else mode == SAME_USER
    if same_user:
        return KEEPER_OWNER_RUN_GUARANTEE
    return KEEPER_ROOT_DOCKER_GUARANTEE if root_docker else KEEPER_GUARANTEE


# ---- report v2 known limits (spec §5.4) ---------------------------------------------------------------------------

LIMIT_KEEPER_MODEL_REFERENCE = ("a model reference must content-address its weights: the keeper copies the files a "
                                "reference lists (`files`) into its own state, hashes the copy and runs only the copy, "
                                "so the hash in the claim is the hash of what ran; weights the reference reaches in "
                                "any other way are not covered")

LIMIT_ALPHA_RULE = ("the test level of each attempt is set by alpha-investing (Foster-Stine) over every sealed "
                    "evaluation on this sealed set, from every project that uses it; the guarantee is the marginal "
                    f"false discovery rate (mFDR) at level {TARGET_ALPHA:g} over those attempts, not an error rate "
                    "per attempt, assuming each test is valid given the earlier outcomes; the sealed items are reused "
                    "across attempts and only each attempt's status is revealed")

LIMIT_ORACLES = ("the keeper answers some requests about sealed data with counts, and does not limit how often they are "
                 "asked: opening a project is free and a refused intake stores nothing, so anything running as the "
                 "user can send candidate data files to new projects and learn from the refusals how many of their "
                 "inputs were sealed before (repeated, this narrows down which); a registration refused for its scorer "
                 "names how many sealed labels that scorer cannot take, which reveals counts of label types in the "
                 "sealed part")

# Design 05 §18.9 and §18.13.4: the one bit a refused cluster structure answers. Stated only in a report that uses guard clauses
# (where the oracle exists), as its own known limit, so a report that uses none stays byte-identical.
LIMIT_GUARD_CLUSTER_BIT = ("a guard registration refused for its cluster structure (too few clusters, too few effective "
                           "clusters or too large a largest cluster, one text) answers one bit per sealed set about the "
                           "sizes of the cluster values of its items")


def sealed_evaluations_text(n: int) -> str:
    return (f"the sealed set was scored in {n} sealed evaluation{'' if n == 1 else 's'} across the projects that use "
            "it (crashed ones included); each spent its alpha before it was scored, and this report closes the set")


def known_limits(guarantee: str, n_attempts: int) -> list[dict]:
    """The known limits of a keeper report (`schema_version` 2)."""
    return [{"id": "sealed_guarantee", "text": guarantee},
            {"id": "original_data", "text": LIMIT_ORIGINAL_DATA},
            {"id": "oracles", "text": LIMIT_ORACLES},
            {"id": "metric_confirmation", "text": LIMIT_KEEPER_CONFIRMATION},
            {"id": "model_reference", "text": LIMIT_KEEPER_MODEL_REFERENCE},
            {"id": "alpha_rule", "text": LIMIT_ALPHA_RULE},
            {"id": "sealed_evaluations", "attempts": n_attempts, "text": sealed_evaluations_text(n_attempts)}]


# ---- the campaign report (design section 5.2, 5.4, 5.5, 5.6, 6) -------------------------------------------------

# The campaign report's headline (design section 5.4, 5.6): PASS only when the closing test on C and every
# regression set's closing test passed, each run by the keeper.
HEADLINE_TEXTS = {
    "PASS": "PASS: the final model beats the start model on the closing set by more than the confirmed closing margin, "
            "and every regression set held",
    "no_gain_found": "no gain found: no round was accepted, so there was no closing test",
    "closing_test_not_passed": "not passed: the closing test did not show that the final model beats the start model "
                               "by more than the confirmed closing margin",
    "regression_guard_not_completed": "regression guard not completed: a regression set's alpha was spent, so its "
                                      "closing test could not run; this is never a PASS",
    "regression_not_held": "not passed: the final model did not hold every regression set against the start model",
    "closing_test_not_run": "closing test not run: the person closed the campaign without running (or completing) "
                            "the closing test, so nothing shows that the final model beats the start model; this is "
                            "never a PASS",
}

REGRESSION_WAIVED = ("other abilities were not checked: the person waived the regression guard when the campaign was "
                     "created, so nothing tested whether the final model lost abilities outside the target data")

LIMIT_NEAR_DUPLICATES = ("seal tracking matches inputs by the hash of their exact text: a reworded or near-duplicate "
                         "copy of a sealed item in the training rows or in another data file is not detected")

LIMIT_CAMPAIGN_APPROVALS = ("the campaign's confirmation and each round's approval are recorded as coming from the "
                            "owner uid, not that a human gave them: an agent with the user's shell can make them too "
                            "(cooperative)")

LIMIT_CAMPAIGN_GPU = ("the keeper's own inference time comes from its signed records; GPU hours the driver reports and "
                      "the GPU budget its backend enforces are the driver's (cooperative, not checked by the keeper); "
                      "the GPU hours `campaign_status` and `campaign_round_plan` show the agent include the keeper's "
                      "own, which grow when the keeper tests the regression sets, so they reveal that a round passed "
                      "its round test, as the alpha numbers do")

LIMIT_CAMPAIGN_STATISTICS = ("across a campaign's rounds the keeper pins the sampler, the evaluation seeds and the "
                             "samples per item (the deployment confirmed at the open, else the first granted round's); "
                             "the other statistical fields of a round registration (alpha, interval, planning effect, "
                             "bootstrap settings) are checked per registration only and may differ between rounds")


# The campaign's decoding mode (SAMPLED-CAMPAIGN-DESIGN section 2.2): built from a pinned deployment `{sampler,
# eval_seeds, samples_per_item}` (`state._deployment`), or None when nothing is pinned yet. The confirmation sentence
# must name the `decoding_tokens` (whole phrases, so a stray number elsewhere does not stand in for them).
DECODING_NOT_PINNED = "decoding mode not pinned until round 1"


def _samples(k: int) -> str:
    return f"{k} sample{'' if k == 1 else 's'} per item"


# Below this size an integral float is shown as a plain whole number (1.0 as "1"), as the design wording does; above
# it the shortest round-trip form (for example 1e+16) stays short.
_WHOLE_BELOW = 1e16


def _exact(x: float | int) -> str:
    """A sampler number as the person confirms it: the shortest text that reads back as the same number (`repr`,
    never rounded to six digits as `:g` would), with a whole number shown without `.0` (0.7, 1, 0, 1e-07,
    0.30000000000000004)."""
    if isinstance(x, float) and x.is_integer() and abs(x) < _WHOLE_BELOW:
        return str(int(x))
    return repr(x)


def decoding_tokens(dep: dict | None) -> list[tuple[str, str]]:
    """(what, phrase) the campaign confirmation sentence must name for the deployment `dep`: the decoding mode, the
    temperature and the samples per item; or that the mode is not pinned until round 1."""
    if dep is None:
        return [("that the decoding mode is not pinned until round 1", DECODING_NOT_PINNED)]
    sampler = dep["sampler"]
    greedy = is_greedy(sampler)
    return [("the decoding mode", "greedy decoding" if greedy else "sampled decoding"),
            ("the decoding temperature", f"temperature {_exact(sampler['temperature'])}"),
            ("the samples per item", "one sample per item" if greedy else _samples(dep["samples_per_item"]))]


def decoding_confirmation_clause(dep: dict | None) -> str:
    """The clause the campaign confirmation sentence carries for the deployment `dep` (SAMPLED-CAMPAIGN-DESIGN
    section 2.2, verbatim for the text pack's sampled and greedy deployments)."""
    if dep is None:
        return (f"{DECODING_NOT_PINNED}: the first granted round's registration fixes the sampler, the evaluation "
                "seeds and the samples per item for every round")
    sampler = dep["sampler"]
    temperature = _exact(sampler["temperature"])
    if is_greedy(sampler):
        return (f"every model answers with greedy decoding (temperature {temperature}, one sample per item); each "
                "score is the greedy decoder's score")
    k, seeds = dep["samples_per_item"], dep["eval_seeds"]
    top_p = f", top_p {_exact(sampler['top_p'])}" if "top_p" in sampler else ""
    mean = f"the mean over the {k} samples" if k != 1 else "one sample's score"
    return (f"every model answers with sampled decoding (temperature {temperature}{top_p}, at most "
            f"{sampler['max_new_tokens']:,} new tokens, {_samples(k)} under seed{'' if len(seeds) == 1 else 's'} "
            f"{', '.join(str(s) for s in seeds)}); each score is {mean}, an estimate of the expected score under this "
            "sampler, not a greedy score")


def decoding_report_line(dep: dict | None) -> str:
    """The campaign report's `decoding.text` (SAMPLED-CAMPAIGN-DESIGN section 2.2 for sampled, GREEDY-FOLLOWUPS-0.6
    section 1 for greedy): the pinned deployment `dep`, or that no round pinned one."""
    if dep is None:
        return "decoding: not pinned (no round registered a deployment)"
    sampler = dep["sampler"]
    if is_greedy(sampler):
        return f"decoding: greedy, temperature {_exact(sampler['temperature'])}, one sample per item"
    seeds = dep["eval_seeds"]
    top_p = f", top_p {_exact(sampler['top_p'])}" if "top_p" in sampler else ""
    return (f"decoding: sampled, temperature {_exact(sampler['temperature'])}{top_p}, max_new_tokens "
            f"{sampler['max_new_tokens']}, {_samples(dep['samples_per_item'])} (seed{'' if len(seeds) == 1 else 's'} "
            f"{', '.join(str(s) for s in seeds)}); scores estimate the expected score under this sampler")


# Two clauses of the sampled `decoding` limit. The first is SAMPLED-CAMPAIGN-DESIGN section 2.2's "the samples are not
# bitwise reproducible", worded as no guarantee rather than a universal claim, with what was observed, in words true
# for any pack and sampler: every sampled campaign report signs it, so it names no one pack's numbers (those are in
# docs/ai-native.md, measured for the text pack). The
# second states the design's risk 5, which the section 2.2 wording omits: the sampled baseline is one frozen draw (the
# keeper scores a baseline once and reuses it).
SAMPLED_NOT_REPRODUCIBLE = ("the samples are not guaranteed to be bitwise reproducible across runs (one repeated "
                            "sampled evaluation in a second container differed), so another run may draw a different "
                            "sample of the same quantity")
SAMPLED_BASELINE_CACHED = "the sampled baseline's draw is cached by file hash and reused across rounds"


def decoding_limit_text(dep: dict | None) -> str:
    """The campaign known limit `decoding`: the estimand of the pinned deployment `dep` (SAMPLED-CAMPAIGN-DESIGN
    section 2.2 for sampled, with `SAMPLED_NOT_REPRODUCIBLE` and `SAMPLED_BASELINE_CACHED`; GREEDY-FOLLOWUPS-0.6
    section 1 item 3 for greedy), or that no mode was pinned."""
    if dep is None:
        return ("no decoding mode was pinned: no round registered a deployment and none was confirmed, so no sealed "
                "test was scored under one")
    sampler = dep["sampler"]
    if is_greedy(sampler):
        return ("greedy decoding: the score is the greedy decoder's score on the sealed items, not comparable with a "
                "sampled score; determinism was checked by one control seed in the same container (AN-26), not across "
                "processes")
    k = dep["samples_per_item"]
    each = f"the mean of {_samples(k)}" if k != 1 else f"from {_samples(k)}"
    return (f"sampled decoding: each score is {each} at temperature {_exact(sampler['temperature'])} and estimates the "
            "expected score under that sampler as the keeper's inference engine runs it; it is not a greedy score and "
            f"must not be compared with one; {SAMPLED_NOT_REPRODUCIBLE}; the interval includes this sampling noise "
            f"because each item's score already contains it; {SAMPLED_BASELINE_CACHED}")


def closing_skipped_text(reason: str, c_tested: bool = False) -> str:
    """`c_tested`: a close that stopped had already run the closing test on C (its result is in `closing.c`)."""
    if c_tested:
        return (f"the closing tests were not completed: the person closed the campaign without them (reason class "
                f"{reason}) after a close that stopped had run the closing test on C, whose result is in closing.c; "
                "this close ran no further closing test, so this report is never a PASS")
    return (f"the closing test was not run: the person closed the campaign without it (reason class {reason}); "
            "nothing in this report shows that the final model beats the start model")

LIMIT_START_MODEL = ("the start model (model_0) is the set of file hashes declared when the campaign was created; the "
                     "keeper does not verify where it came from")

LIMIT_CAMPAIGN_ALPHA = ("alpha-investing runs on each sealed set separately (the round set S, the closing set C, each "
                        "regression set); the marginal false discovery rate statement holds per set, and across sets "
                        "only the intersection rule is claimed: the headline PASS needs the closing test and every "
                        "regression test to pass, each at its own level")

LIMIT_AGENT_STILL_CAN = ("within the caps the agent can still overfit its dev set (the sealed sets catch that), choose "
                         "weak but honest targets (their tests end not passed) and use the one bit each round shows "
                         "(whether it was accepted) to steer later rounds")


def round_set_uses_text(k: int) -> str:
    return (f"the round set S was used for {k} sealed attempt{'' if k == 1 else 's'}; the agent saw whether each "
            "round was accepted, so later rounds may depend on earlier outcomes, and a round test after a round that "
            "did not pass ran at a lower alpha than S was sized for (lower power); the headline rests on the closing "
            "set C, which no round touched, and on the regression sets, not on S")


def regression_tests_text(sets: list[dict]) -> str:
    if not sets:
        return "no regression set was tested"
    parts = [f"{s['name']}: {s['tests']} test{'' if s['tests'] == 1 else 's'}"
             + (f" at alpha {', '.join(f'{a:.4g}' for a in s['alphas'])}" if s["alphas"] else "") for s in sets]
    return ("each regression set's tests ran at its own ledger's bids, so later tests were weaker than the set was "
            "sized for (" + "; ".join(parts) + ")")


def campaign_known_limits(guarantee: str, *, s_attempts: int, regression: list[dict] | None, deployment: dict | None,
                          closing_skipped: str | None = None, closing_c_tested: bool = False) -> list[dict]:
    """The known limits of a campaign report. `regression`: `[{name, tests, alphas}]` per regression set, None when
    the person waived the guard; `deployment`: the pinned deployment, None when no round pinned one (the `decoding`
    limit states its estimand); `closing_skipped`: the reason class of a close without its closing test;
    `closing_c_tested`: that close shows the C test a stopped close had run."""
    out = [{"id": "sealed_guarantee", "text": guarantee},
           {"id": "round_set_uses", "attempts": s_attempts, "text": round_set_uses_text(s_attempts)},
           {"id": "near_duplicates", "text": LIMIT_NEAR_DUPLICATES},
           {"id": "approvals", "text": LIMIT_CAMPAIGN_APPROVALS},
           {"id": "gpu_hours", "text": LIMIT_CAMPAIGN_GPU},
           {"id": "round_statistics", "text": LIMIT_CAMPAIGN_STATISTICS},
           {"id": "decoding", "text": decoding_limit_text(deployment)},
           {"id": "start_model", "text": LIMIT_START_MODEL},
           {"id": "alpha_rule", "text": LIMIT_CAMPAIGN_ALPHA},
           {"id": "agent", "text": LIMIT_AGENT_STILL_CAN},
           {"id": "original_data", "text": LIMIT_ORIGINAL_DATA},
           {"id": "oracles", "text": LIMIT_ORACLES}]
    if regression is None:
        out.append({"id": "regression_waived", "text": REGRESSION_WAIVED})
    else:
        out.append({"id": "regression_tests", "sets": regression, "text": regression_tests_text(regression)})
    if closing_skipped is not None:
        out.append({"id": "closing_test_not_run", "reason": closing_skipped,
                    "text": closing_skipped_text(closing_skipped, closing_c_tested)})
    return out


# AN-40 (design 05 §18.13.3): the framework's fixed sentence for a label-free set; a pack cannot change it. The
# person's confirmation must contain it with the registered scorer's statement in place of `{property}`, and the report
# repeats it. One source (engineering standard 2).
LABEL_FREE_SENTENCE = ("No ground truth: these items have no correct answers. The deciding metric measures {property}. "
                       "A PASS means that {property} improved on held-out inputs; it does not mean that the outputs "
                       "are correct or better.")
HEADLINE_NO_GROUND_TRUTH = "(no ground truth)"


def label_free_sentence(statement: str) -> str:
    """The fixed sentence with the scorer's statement given verbatim as the property."""
    return LABEL_FREE_SENTENCE.format(property=statement)


def _points(margin: float) -> str:
    return f"{margin * 100:g} points"


def guard_clause_sentence(name: str, what: str, margin: float, planning_sd: float) -> str:
    """The sentence the keeper renders for a guard clause (AN-41, design 05 §18.13.4): what the scorer counts, the
    margin the new model may lose and that margin in planning SDs. The person's confirmation of the guard must carry it
    verbatim."""
    return (f"{name}: {what}; the new model may be worse than the base model by at most {_points(margin)} before this "
            f"attempt fails ({margin / planning_sd:.2g} planning SDs); a PASS shows it is not worse than that, not that "
            "nothing changed.")


def clause_set_sentence(clauses: list[tuple[str, str, str, float]]) -> str:
    """The sentence naming every clause of a registration with guards, with role, name, what its scorer counts and its
    margin, which the superiority confirmation must carry (AN-41): `clauses` is `(role, name, what, margin)`, the
    superiority clause first."""
    each = "; ".join(f"{role} {name} ({what}, margin {_points(margin)})" for role, name, what, margin in clauses)
    return f"The registered clauses are: {each}; every clause must pass for the attempt to pass."


def planning_sentence(plan: dict) -> str:
    """The planning figures of a registration with guard clauses as the person is shown them (AN-41, design 05 §18.13.4,
    design 05 §18.13.4): per clause its planned power at the first attempt and the smallest margin or gain the set certifies at
    the registered power, a guard's power at a true difference of 0 and of minus half its margin, the joint planned power
    as the product, what the product is and is not, the joint power of the second and third attempts, and whether the set
    is too small. Rendered from `guards.plan` only, so the keeper and the driver cannot disagree about it."""
    def pct(x: float) -> str:
        return f"{x * 100:.0f}%"
    each = []
    for c in plan["clauses"]:
        part = (f"{c['name']}: planned power {pct(c['power'][0])}, smallest margin the set certifies at the registered "
                f"power {c['certifiable_margin']:.3g}")
        if "power_at_zero" in c:
            part += (f"; power {pct(c['power_at_zero'])} at a true difference of 0 and "
                     f"{pct(c['power_at_half_margin_loss'])} at minus half its margin")
        each.append(part)
    later = ", ".join(pct(p) for p in plan["joint_power"][1:])
    text = (f"Planning on {plan['n']} sealed items, for the studentized cluster interval at {plan['clusters']:g} effective "
            "clusters (the registration's minimum, so a lower bound of the power the gate "
            "has on any accepted set; simulated within 0.02): " + "; ".join(each) + f". Joint planned power at the first attempt "
            f"{pct(plan['joint_power'][0])}, the product of the clauses' powers: exact if the clauses are independent, "
            "and possibly too high if they are negatively associated (a guard exists because a trade-off is possible). "
            f"At the second and third attempts, tested at a lower level after a non-pass, the joint planned power is "
            f"{later}.")
    if not plan["conclusive_expected"]:
        text += (" The set is too small for the registered power: the test will most likely be inconclusive, and the "
                 "registration is accepted only if the person accepts an inconclusive test. By confirming this sentence "
                 "the person accepts that the test will most likely be inconclusive and that an attempt costs alpha.")
    return text


# ---- report schema 4 (design 05 §18.13.6): qualifiers and known limits of the revision-31 rules ----------------------

HEADLINE_TRAINING_NOT_VERIFIED = "(training data not verified by the keeper)"          # AN-42
HEADLINE_PUBLIC_ITEMS = "(public items)"                                                # AN-42

ASSETS_HASHED = "hashed when the keeper started; a stat comparison before each run; not hashed again"       # AN-38
LABEL_FREE_ALLOWED_SEPARATE = "label-free allowed by the keeper's setting for this pack"                    # AN-40
LABEL_FREE_ALLOWED_SAME_USER = ("label-free allowed by a setting of a keeper started by the user's own account; an "
                                "agent in that account can set it")

LIMIT_PUBLIC_ITEMS = ("Public items: the sealed items are published, so that something trained on them is not excluded; "
                      "the seal protects the choice among candidates (AN-8, §18.5), not the secrecy of the items.")
LIMIT_TRAINING_DATA = ("The keeper holds only a hash of the user's statement of the training directory; it cannot see what "
                       "training read, the directory may have changed after the statement, and the overlap check finds "
                       "exact key matches only.")
LIMIT_OVERLAP = ("The overlap check compares the sha256 of each sealed input's key with the hashed key list the user "
                 "stated and refused a nonzero count; near-duplicates are not checked. Because the count answers a "
                 "question about the sealed items for any list the caller sends, it is a membership oracle in the sense "
                 "of the known limit `oracles`; hashing the keys makes a guess cost the key's entropy, which is low for "
                 "names and ids and high for text.")
LIMIT_SAMPLED_DRAWS = ("The sampler kind is `sampled`: the draws are not guaranteed to be bitwise reproducible across "
                       "runs, and the baseline's draw is cached by file hash and reused, so the tests of later attempts "
                       "are dependent through one shared baseline draw, which the alpha-investing argument does not "
                       "assume (§18.5).")
LIMIT_SEED_FREE = ("The sampler kind is `seed_free`: the control pass runs in the same container as the registered pass, "
                   "so an output that depends on wall-clock time or on GPU reduction order passes the check and may "
                   "differ in another process, where a cached baseline is reused.")
LIMIT_GUARD_NONINFERIORITY = ("A guard shows that the difference is not below minus the margin at the stated level; the "
                              "margin is a judgement confirmed under AN-18, not a measured tolerance.")
LIMIT_GUARD_VISIBILITY = ("The driver was told PASS, NOT_PASSED or CRASHED for each attempt, not which clause failed; "
                          "that limits what one attempt tells the agent and does not prevent it from learning about a "
                          "guard: a second project with another clause set on the same sealed set (which shares the "
                          "wealth) is post hoc and cannot PASS, but its status still differs for one more bid, so the "
                          "bound on what can be learned is the alpha ledger, and in same-user keeper mode the signed "
                          "gate record is readable by the agent's own account.")
LIMIT_GUARD_INTERVALS = ("Each clause's interval over the pack's clusters is a studentized cluster bootstrap interval (the "
                         "bootstrap-t with the cluster-robust standard error) at the one-sided level alpha_j of the "
                         "attempt, not a fixed 95%. The registration needs at least 30 clusters, an effective number of "
                         "clusters, (sum of the cluster sizes) squared over the sum of the squared sizes, of at least 25, "
                         "and no cluster with more than 12% of the items. Two simulations through this gate (450 items, design "
                         "effect 1.5, the planning recipe) measured the size of a guard or superiority clause "
                         "at its boundary, in multiples of alpha_j at the three attempts' levels: one over 370,000 sets of "
                         "many cluster-size laws with normal scores; an independent one over "
                         "215,000 sets of fresh laws and of sets at the edge of the rules gave 1.13 times alpha_j on "
                         "average, and 1.2 to 1.4 where the largest cluster held 10.5% to 12% of the items or the "
                         "effective number was near 25. By cell the size ranged from 0.8 to 1.8 (Monte Carlo error up "
                         "to 0.3), so the level of the conjunction is not held at alpha_j: the measured excess is about "
                         "10% to 40% on average and larger in single cells, for scores like these. For heavy-tailed scores "
                         "(t with 3 degrees of freedom) it was about 1.3 on average and up to about 2 times alpha_j in "
                         "single cells at the later "
                         "attempts, whatever the cluster sizes; skewed scores gave 0.9. The keeper does not check the "
                         "tails of the scores, so with heavy-tailed scores the level is not controlled at alpha_j. A given "
                         "sealed set can be worse than the average. With fewer than 30 clusters, other effective numbers "
                         "below 25, a larger cluster or other scores it was not measured; a pack that declares no cluster "
                         "key resamples items, which ignores any dependence between them. The cluster of an item is the "
                         "value of the pack's cluster field in the data the user supplied, and the keeper cannot check "
                         "that it is the true source of dependence.")

GUARD_HEADLINE_PASS = ("# PASS: the new model beats the base model by more than {sup} on {sup_metric}, and is not worse "
                       "than the base model by more than {guards} (non-inferiority; this does not show that nothing "
                       "changed).")
GUARD_HEADLINE_NOT_PASSED = "# NOT PASSED: at least one registered clause did not pass; see the clause lines."
GUARD_HEADLINE_CRASHED = "# CRASHED: the sealed records are incomplete, so no verdict"
GUARD_CLAUSE_STATUS = {"PASS": "PASS", "FAIL": "FAIL (the interval does not clear the margin)",
                       "MISSING": "MISSING (the sealed records are incomplete)"}
