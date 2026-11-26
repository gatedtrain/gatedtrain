"""Minor campaign fixes from the re-review of the final fix wave (K15b).

- The close's shared model copies are read-only while the closing tests score them (files 0400, directories 0500),
  so an in-process generator cannot change what a later closing test reads; the copies are still removed after the
  close and by the sweep at start.
- A close without the closing test (`skip_closing_test`) after a stopped close that already tested C shows C's
  result (`closing.c`); `campaign verify` checks that row. The headline stays `closing_test_not_run` (never PASS).
- A signed confirmation is adopted only when it holds the campaign's current values; `campaign confirm` refuses an
  envelope whose values are not the ones the sentence was built from.
- The fix texts name the configuration defaults from their constants; the AN-6 text for a target too small to split
  names the rows the sizing plan needs for this campaign's round_mde and closing margin.
- `campaign create` removes the binding it made only when the keeper refused the open itself, and never leaves half
  a binding behind.
"""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from _keeper import KeeperProcess, skip_unless_linux

import test_an_campaign_verify as tv
from test_an_campaign_cli import rows, run
from test_an_campaign_close import Close
from test_an_campaign_ops import CID, sentence_for
from test_an_campaign_enrol import Rounds, approve_in_process
from test_an_campaign_regression import TOY
from test_an_keeper_attempts import arm
from test_an_keeper_intake import project_id
from gatedtrain.ainative import campaign_client, campaign_rules, sealed_eval, signing
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.campaign_client import CampaignTrust
from gatedtrain.ainative.keeper import state as state_mod
from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Problem, Refused

ROOT = Path(__file__).resolve().parents[1]


def modes(top: Path) -> dict[str, tuple[bool, int]]:
    """`{relative path: (is a directory, mode)}` of a tree, its top included (as ".")."""
    out = {}
    for p in [top, *sorted(top.rglob("*"))]:
        st = os.lstat(p)
        out[str(p.relative_to(top))] = (stat.S_ISDIR(st.st_mode), stat.S_IMODE(st.st_mode))
    return out


class ClosingCopiesTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def test_closing_copies_are_read_only_while_scored_and_removed_after(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        seen = []
        real = KeeperState._score

        def score(state, att, full, found, fn, base_rec, cand_rec, ev, copies, **kw):
            if kw.get("keep_copies"):                              # the close's shared copies
                seen.append(modes(copies))
                files = [p for p in copies.rglob("*") if p.is_file()]
                self.assertTrue(files)
                if os.geteuid() != 0:                               # root ignores the mode bits
                    for path in files:
                        with self.assertRaises(PermissionError):
                            open(path, "ab").close()
            return real(state, att, full, found, fn, base_rec, cand_rec, ev, copies, **kw)
        KeeperState._score = score
        try:
            rep = self.report(self.close(cand))
        finally:
            KeeperState._score = real
        self.assertEqual(rep["headline"], "PASS")
        self.assertEqual(len(seen), 2)                              # C and the one regression set
        for found in seen:
            self.assertIn("baseline", found)
            for rel, (is_dir, mode) in found.items():
                self.assertEqual(mode, 0o500 if is_dir else 0o400, rel)
        self.assertEqual(list((self.dir / "models").iterdir()), [])

    def test_the_start_sweep_removes_read_only_copies(self) -> None:
        self.campaign(prefixes=("q",))
        left = self.dir / "models" / ("0" * 32) / "baseline"         # a close that stopped while scoring
        left.mkdir(parents=True)
        (left / "model.safetensors").write_bytes(b"w")
        os.chmod(left / "model.safetensors", 0o400)
        os.chmod(left, 0o500)
        os.chmod(left.parent, 0o500)
        self.restart()
        self.assertFalse((self.dir / "models").exists())


class SkipAfterCTest(Close, unittest.TestCase):
    """A close that stopped after its C test, then closed by the person without the rest."""

    write_root = tv.InProcessVerifyTest.write_root
    fp = tv.InProcessVerifyTest.fp
    offline = tv.InProcessVerifyTest.offline
    forge_report = tv.InProcessVerifyTest.forge_report

    OWNER = os.getuid() + 1          # a separate-user keeper: its report states the separate-user mode (AN-27)

    def setUp(self) -> None:
        self.setUp_campaign()

    def stopped_after_c(self) -> dict:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        real = KeeperState._regression_test

        def stop(state, *a, **kw):
            if kw.get("purpose") == "closing":
                raise SystemExit("stopped after the closing test on C")
            return real(state, *a, **kw)
        KeeperState._regression_test = stop
        try:
            with self.assertRaises(SystemExit):
                self.close(cand)
        finally:
            KeeperState._regression_test = real
        self.restart()
        return cand

    def test_skip_after_c_ran_shows_the_c_result_and_verifies(self) -> None:
        self.stopped_after_c()
        (c_att,) = self.set_attempts(self.c_id())
        self.assertEqual(self.r_attempts("q")[-1]["purpose"], "round")             # R's closing test never ran
        env = self.st.campaign_close(CID, skip_closing_test=True, peer_uid=self.owner)["report"]
        rep = self.report(env)
        self.assertEqual(rep["headline"], "closing_test_not_run")
        self.assertEqual(rep["closing_test"], {"run": False, "skipped_by": "person", "reason": "person_choice"})
        c = rep["closing"]["c"]
        self.assertIsNotNone(c)
        settle = c_att["settle"]["record"]
        self.assertEqual((c["attempt_id"], c["passed"], c["alpha"], c["sealed_id"]),
                         (c_att["attempt_id"], settle["passed"], settle["alpha"], self.c_id()))
        self.assertEqual(rep["closing"]["regression"], [])
        (limit,) = [x for x in rep["known_limits"] if x["id"] == "closing_test_not_run"]
        self.assertEqual(limit["text"], texts.closing_skipped_text("person_choice", c_tested=True))
        self.assertIn("closing.c", limit["text"])
        self.assertEqual(len(self.r_attempts("q")), 1)                             # nothing more tested
        self.root = self.write_root(env)
        self.assertEqual(self.offline()["headline"], "closing_test_not_run")
        # the C row must be there and be C's
        for edit in (lambda rec: rec["closing"].update(c=None), lambda rec: rec["closing"]["c"].update(alpha=0.5)):
            self.forge_report(edit)
            with self.assertRaises(Refused) as cm:
                self.offline()
            p = cm.exception.problems[0]
            self.assertEqual(p.rule, "AN-14")
            self.assertIn("closing", p.field)
            shutil.rmtree(self.root)
            self.root = self.write_root(env)

    def test_skip_after_a_crashed_c_test(self) -> None:
        """A C test left open by a stop while scoring settles as not passed at start; the skip close shows it."""
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        c_id = self.c_id()
        real = KeeperState._score

        def crash(state, att, *a, **kw):
            if att.get("sealed_id") == c_id:
                raise SystemExit("stopped while scoring C")
            return real(state, att, *a, **kw)
        KeeperState._score = crash
        try:
            with self.assertRaises(SystemExit):
                self.close(cand)
        finally:
            KeeperState._score = real
        (open_att,) = self.set_attempts(c_id)
        self.assertIsNone(open_att.get("settle"))                   # left open by the stop
        self.restart()
        env = self.st.campaign_close(CID, skip_closing_test=True, peer_uid=self.owner)["report"]
        rep = self.report(env)
        (c_att,) = self.set_attempts(c_id)
        self.assertIs(c_att["settle"]["record"]["passed"], False)
        self.assertEqual(rep["headline"], "closing_test_not_run")
        self.assertEqual((rep["closing"]["c"]["attempt_id"], rep["closing"]["c"]["passed"]),
                         (c_att["attempt_id"], False))
        self.root = self.write_root(env)
        self.assertEqual(self.offline()["headline"], "closing_test_not_run")

    def test_skip_without_c_keeps_no_closing_row(self) -> None:       # unchanged: nothing tested, no row
        self.campaign(prefixes=("q",))
        self.accepted_round()
        rep = self.report(self.st.campaign_close(CID, skip_closing_test=True, peer_uid=self.owner)["report"])
        self.assertEqual(rep["closing"], {"c": None, "regression": []})
        (limit,) = [x for x in rep["known_limits"] if x["id"] == "closing_test_not_run"]
        self.assertEqual(limit["text"], texts.closing_skipped_text("person_choice"))


class AdoptionTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def test_a_signed_confirmation_with_other_values_is_not_adopted(self) -> None:
        self.campaign(prefixes=("q",))
        doc = self.st.campaigns.get(CID)
        self.st.campaigns.update(CID, {**doc, "confirmation": None, "train_rows": doc["train_rows"] + 1})
        for fn, args in ((self.st.campaign_confirmation_plan, (CID,)),
                         (self.st.campaign_confirm, (CID, sentence_for(doc), os.getuid()))):
            p = self.refused(fn, *args)
            self.assertEqual(p.rule, "AN-12", p)
            self.assertIn("campaign", p.field)
        self.assertIsNone(self.st.campaigns.get(CID)["confirmation"])
        self.restart()                                              # the start leaves the damaged campaign alone
        self.assertIsNone(self.st.campaigns.get(CID)["confirmation"])
        self.st.campaigns.update(CID, {**self.st.campaigns.get(CID), "train_rows": doc["train_rows"]})
        self.assertIs(self.st.campaign_confirmation_plan(CID)["confirmed"], True)    # the same values: adopted


class DefaultTextsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name) / "state"
        d.mkdir(mode=0o700)
        self.st = KeeperState(d, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def fix_of(self, fn, *a, **kw) -> Problem:
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        return cm.exception.problems[0]

    def test_cap_and_margin_fixes_name_the_default_constants(self) -> None:
        with mock.patch.object(state_mod, "DEFAULT_MAX_ROUNDS", 5), \
                mock.patch.object(state_mod, "DEFAULT_MAX_CONSECUTIVE_FAILS", 4):
            p = self.fix_of(KeeperState._campaign_caps, {"max_rounds": "3"})
            self.assertIn("(default 5)", p.fix)
            self.assertIn("(default 4)", p.fix)
            p = self.fix_of(KeeperState._campaign_caps, {"max_rounds": 99, "max_consecutive_fails": 1})
            self.assertIn("(default 5)", p.fix)
            p = self.fix_of(KeeperState._campaign_caps, {"max_rounds": 3, "max_consecutive_fails": 9})
            self.assertIn("(default 4)", p.fix)
        self.assertEqual((state_mod.DEFAULT_MAX_ROUNDS, state_mod.DEFAULT_MAX_CONSECUTIVE_FAILS),
                         (campaign_rules.DEFAULT_MAX_ROUNDS, campaign_rules.DEFAULT_MAX_CONSECUTIVE_FAILS))

    def test_round_mde_and_regression_margin_fixes_name_the_default_constants(self) -> None:
        claim = {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better", "round_margin": 0.05,
                 "closing_margin": 0.0}
        with mock.patch.object(state_mod, "DEFAULT_ROUND_MDE", 0.07):
            p = self.fix_of(self.st.campaign_open, CID, TOY, sha256_bytes(TOY), claim=claim,
                            caps={"max_rounds": 3, "max_consecutive_fails": 2}, gpu_hours=4.0,
                            start_files=[{"name": "m", "sha256": sha256_bytes(b"m")}], round_mde=2.0)
            self.assertEqual(p.field, "round_mde")
            self.assertIn("default 0.07", p.fix)
        self.st.campaign_open(CID, TOY, sha256_bytes(TOY), claim=claim, caps={"max_rounds": 3,
                              "max_consecutive_fails": 2}, gpu_hours=4.0,
                              start_files=[{"name": "m", "sha256": sha256_bytes(b"m")}], accept_inconclusive=True)
        raw = rows(50, "r")
        with mock.patch.object(state_mod, "DEFAULT_REGRESSION_MARGIN", 0.08):
            p = self.fix_of(self.st.campaign_add_regression, CID, raw, sha256_bytes(raw), name="math", margin=0)
            self.assertEqual(p.field, "margin")
            self.assertIn("default 0.08, 8 points", p.fix)

    def test_too_small_target_names_the_rows_of_this_campaign(self) -> None:
        self.assertEqual(KeeperState._campaign_rows(state_mod.DEFAULT_ROUND_MDE, 0.0), 6380)
        for mde, margin, n in ((0.05, 0.0, 6000), (0.1, 0.02, 100)):
            raw = rows(n, f"s{n}")
            s = sealed_eval.split_campaign(raw, sha256_bytes(raw), planning_alpha=PLANNING_ALPHA, round_mde=mde,
                                           closing_margin=margin)
            self.assertEqual(KeeperState._campaign_rows(mde, margin), n + s["more"])       # the sizing plan's
        raw = rows(1, "tiny")
        claim = {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better", "round_margin": 0.05,
                 "closing_margin": 0.02}
        p = self.fix_of(self.st.campaign_open, CID, raw, sha256_bytes(raw), claim=claim,
                        caps={"max_rounds": 3, "max_consecutive_fails": 2}, gpu_hours=4.0,
                        start_files=[{"name": "m", "sha256": sha256_bytes(b"m")}], round_mde=0.1)
        self.assertEqual((p.rule, p.field), ("AN-6", "data"))
        self.assertIn(f"{KeeperState._campaign_rows(0.1, 0.02):,} distinct rows", p.fix)
        self.assertNotIn("6,380", p.fix)


@skip_unless_linux
class CreateUnbindTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.kp = KeeperProcess()
        cls.kp.__enter__()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.model = cls.base / "model"
        cls.model.mkdir()
        (cls.model / "model.safetensors").write_bytes(b"weights")
        cls.counter = 0

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kp.__exit__(None, None, None)
        cls.tmp.cleanup()

    def args(self, n: int) -> tuple[Path, list[str]]:
        type(self).counter += 1
        root, data = self.base / f"campaign{self.counter}", self.base / f"data{self.counter}.jsonl"
        data.write_bytes(rows(n, f"u{self.counter}"))
        return root, ["campaign", "create", str(root), "--keeper", str(self.kp.socket), "--data", str(data),
                      "--scorer", "exact_match", "--start-model", str(self.model), "--no-regression-guard"]

    def test_a_client_side_refusal_after_the_keeper_stored_keeps_the_binding(self) -> None:
        root, argv = self.args(6380)
        anchor = Refused([Problem("AN-14", "setup.json", "the campaign's setup record is malformed", "restore it")])
        with mock.patch.object(CampaignTrust, "_save_setup", side_effect=anchor):
            code, doc = run(argv)
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-14"))
        trust = CampaignTrust(root)                                  # still bound to the stored campaign
        self.assertEqual(trust.status()["state"], "awaiting_confirmation")
        code, doc = run(argv)                                        # create again resumes it
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["campaign_id"], trust.campaign_id)

    def test_a_failed_removal_never_leaves_half_a_binding(self) -> None:
        root, argv = self.args(1834)                                 # the keeper refuses (AN-6)
        real = Path.unlink

        def unlink(path, *a, **kw):
            if path.name == campaign_client.BINDING:
                raise PermissionError("cannot remove")
            return real(path, *a, **kw)
        with mock.patch.object(Path, "unlink", unlink):
            code, doc = run(argv)
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-6"))
        self.assertEqual(sorted(p.name for p in root.iterdir()), [campaign_client.BINDING, campaign_client.PUBLIC_KEY])
        CampaignTrust(root)                                          # a whole binding: create again resumes it

    def test_a_keeper_refusal_still_removes_the_binding(self) -> None:
        root, argv = self.args(1834)
        code, doc = run(argv)
        self.assertEqual((code, doc["problems"][0]["rule"]), (3, "AN-6"))
        self.assertFalse(root.exists())

    def test_confirm_refuses_an_envelope_with_other_values_than_shown(self) -> None:
        root, argv = self.args(6380)
        self.assertEqual(run(argv)[0], 0)
        real = CampaignTrust.confirmation_plan

        def shown(trust):
            plan = real(trust)
            plan["target"] = {**plan["target"], "train_rows": plan["target"]["train_rows"] + 1}   # not in the sentence
            return plan
        with mock.patch.object(CampaignTrust, "confirmation_plan", shown):
            code, doc = run(["campaign", "confirm", str(root), "--yes"])
        self.assertEqual(code, 3, doc)
        p = doc["problems"][0]
        self.assertEqual((p["rule"], p["field"]), ("AN-14", "campaign_confirmation"))
        code, doc = run(["campaign", "confirm", str(root), "--yes"])            # the values as signed: confirmed
        self.assertEqual(code, 0, doc)


# ---- fix round 1 of the K15 review --------------------------------------------------------------------------------


class DamagedCampaignTest(Close, unittest.TestCase):
    """A campaign whose signed confirmation cannot be adopted (it disagrees with the campaign document, is signed
    twice, or its signature fails): the keeper starts, `campaign_status` says `damaged`, and every op that would use
    the campaign refuses with AN-12 before anything is spent."""

    def setUp(self) -> None:
        self.setUp_campaign()

    def damage(self, how: str) -> str:
        self.campaign(prefixes=("q",))
        pid = self.round(1, self.model0)                            # round 1 opened, intake and registration done
        doc = self.st.campaigns.get(CID)
        rel = self.dir / self.st.campaigns._rel(CID) / "records.jsonl"
        envs = self.st.campaigns.records(CID)
        (conf,) = [e for e in envs if e["kind"] == "campaign_confirmation"]
        if how == "mismatch":
            doc = {**doc, "train_rows": doc["train_rows"] + 1}
        elif how == "duplicate":
            twin = signing.sign(self.st.key, "campaign_confirmation", {**conf["record"], "utc": "2026-11-25T00:00:00Z"})
            envs = [*envs, twin]
        else:                                                       # bad signature: the record was edited
            envs = [{**e, "record": {**e["record"], "sentence": e["record"]["sentence"] + " Edited."}}
                    if e is conf else e for e in envs]
        rel.write_bytes(b"".join(canonical_json(e) + b"\n" for e in envs))
        self.st.campaigns.update(CID, {**doc, "confirmation": None})
        self.restart()                                              # the keeper still starts
        return pid

    def assert_damaged(self, p: Problem) -> None:
        self.assertEqual(p.rule, "AN-12", p)
        self.assertIn("records", p.message)
        self.assertIn("campaign document", p.message)
        self.assertIn("backup", p.fix)

    def check(self, how: str) -> None:
        pid = self.damage(how)
        status = self.status()
        self.assertEqual(status["state"], "damaged")
        self.assertEqual(set(status), {"state", "chain_head", "rounds", "caps", "wealth", "gpu_hours_used",
                                       "keeper_mode", "modes_seen"})
        s_before = len(self.set_attempts(self.s_id))
        self.assert_damaged(self.refused(self.st.campaign_round_plan, CID))
        self.assert_damaged(self.refused(approve_in_process, self.st, CID, 2))
        other = project_id("round-x")
        self.st.open_project(other)
        self.assert_damaged(self.refused(self.st.campaign_round_open, CID, other))
        self.assert_damaged(self.refused(self.st.campaign_round_base, pid))
        self.assert_damaged(self.refused(self.st.register, pid, Rounds.registration(self.s_id, self.model0)))
        self.assert_damaged(self.refused(self.st.evaluate, pid, self.reg_hash, arm(self.model0),
                                         arm(self.candidate())))
        self.assertEqual(len(self.set_attempts(self.s_id)), s_before)              # nothing granted
        self.assertIsNone(self.st.campaigns.get(CID)["confirmation"])
        # every other op of the campaign and of its round project refuses too, before anything is spent or changed
        owner = self.owner
        others = {
            "close": lambda: self.st.campaign_close(CID),
            "close skip_closing_test": lambda: self.st.campaign_close(CID, skip_closing_test=True, peer_uid=owner),
            "close abandon_pending": lambda: self.st.campaign_close(CID, abandon_pending=True, peer_uid=owner),
            "check_regression": lambda: self.st.campaign_check_regression(CID, 1, arm(self.model0),
                                                                          arm(self.candidate())),
            "account_gpu": lambda: self.st.campaign_account_gpu(CID, 1, 10),
            "round_abandon": lambda: self.st.campaign_round_abandon(CID, 1),
            "add_regression": lambda: self.st.campaign_add_regression(CID, b"x", sha256_bytes(b"x"), name="z"),
            "confirm": lambda: self.st.campaign_confirm(CID, "I confirm.", owner),
            "report of the enrolled project": lambda: self.st.report(pid)}
        rounds = self.st.campaigns.rounds(CID)
        for name, op in others.items():
            with self.subTest(name):
                self.assert_damaged(self.refused(op))
        self.assertEqual(self.st.campaigns.rounds(CID), rounds)                    # no round changed
        self.assertEqual(len(self.set_attempts(self.s_id)), s_before)
        self.assertEqual([self.set_attempts(r) for r in self.r_ids.values()], [[] for _ in self.r_ids])
        self.assertEqual(self.status()["state"], "damaged")
        # these answer: the records (read only) and the same open again (its stored result, nothing spent)
        self.assertTrue(self.st.campaign_records(CID))
        self.assertEqual(self.reopen()["campaign_id"], CID)

    def reopen(self) -> dict:
        doc = self.st.campaigns.get(CID)
        return self.st.campaign_open(CID, TOY, sha256_bytes(TOY), claim={k: doc["claim"][k] for k in (
            "scorer", "scorer_params", "direction", "round_margin", "closing_margin")}, caps=doc["caps"],
            gpu_hours=doc["gpu_hours"], start_files=[{"name": n, "sha256": s} for n, s in doc["start_files"]],
            accept_inconclusive=True)

    def test_gate_of_an_attempt_granted_before_the_damage(self) -> None:
        """The settle of an attempt granted before the damage is committed (as `gate` always does); the first `gate`
        then refuses (AN-12, the round cannot be updated), a later one answers with the stored settle."""
        self.campaign(prefixes=("q",))
        pid = self.round(1, self.model0)
        att = self.st.evaluate(pid, self.reg_hash, arm(self.model0), arm(self.candidate()))
        doc = self.st.campaigns.get(CID)
        self.st.campaigns.update(CID, {**doc, "train_rows": doc["train_rows"] + 1, "confirmation": None})
        self.restart()
        self.assertEqual(self.status()["state"], "damaged")
        self.assert_damaged(self.refused(self.st.gate, pid, att["attempt_id"]))
        (settled,) = self.set_attempts(self.s_id)
        self.assertIsNotNone(settled["settle"])
        self.assertEqual(set(self.st.gate(pid, att["attempt_id"])), {"ledger", "round"})
        self.assert_damaged(self.refused(self.st.report, pid))

    def test_the_documented_campaign_states(self) -> None:
        self.assertEqual(state_mod.CAMPAIGN_STATES, ("awaiting_confirmation", "open", "closing", "closed", "damaged"))
        self.campaign(prefixes=("q",))
        self.assertIn(self.status()["state"], state_mod.CAMPAIGN_STATES)

    def test_mismatching_confirmation(self) -> None:
        self.check("mismatch")

    def test_duplicate_confirmation(self) -> None:
        self.check("duplicate")

    def test_bad_signature(self) -> None:
        self.check("signature")


class SharedSizingTest(unittest.TestCase):
    def test_one_sizing_function_per_kind(self) -> None:
        c = sealed_eval.campaign_size(PLANNING_ALPHA, round_mde=0.05, closing_margin=0.0)
        self.assertEqual(c, {"n_needed": 1595, "rows": 6380})
        self.assertEqual(KeeperState._campaign_rows(0.05, 0.0), c["rows"])
        r = sealed_eval.regression_size(PLANNING_ALPHA, margin=0.05)
        self.assertEqual(r["rows"], 3190)
        self.assertEqual(KeeperState._regression_rows(0.05), r["rows"])
        raw = rows(1000, "z")
        s = sealed_eval.split_campaign(raw, sha256_bytes(raw), planning_alpha=PLANNING_ALPHA, round_mde=0.1,
                                       closing_margin=0.02)
        size = sealed_eval.campaign_size(PLANNING_ALPHA, round_mde=0.1, closing_margin=0.02)
        self.assertEqual((s["n_needed"], s["more"]), (size["n_needed"], max(0, size["rows"] - 1000)))


class ChangelogTest(unittest.TestCase):
    def test_the_0_8_0_intro_is_one_wrapped_paragraph(self) -> None:
        raw = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        intro = raw.split("## Changes in 0.8.0\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
        self.assertTrue(all(len(line) > 80 for line in intro[:-1]), intro)    # no line broken early


if __name__ == "__main__":
    unittest.main()
