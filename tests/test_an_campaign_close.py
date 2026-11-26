"""Closing a campaign: the closing test on C, the closing non-inferiority test of each regression set and the signed
campaign report (design section 4 AG1-AG6, 5.2, 5.4, 5.5, 5.6; K8).

`CloseTest` runs campaigns in this process with the `Campaign` helpers of `test_an_campaign_regression` (synthetic
pack, model records that list real files, the toy target data, regression sets of their own tokens). model_0 knows
none of the target's tokens, so a candidate that knows them beats it on S and on C; on a regression set model_0
knows 15 of 20 tokens and a candidate that knows all 20 holds the set.

`CloseSocketTest` runs the `campaign_close` op through the keeper process.
"""

from __future__ import annotations

import base64
import json
import os
import unittest

from _keeper import skip_unless_linux

from test_an_campaign_enrol import ROUND_MARGIN, Rounds, approval, approve, files_of
from test_an_campaign_ops import CID, sentence_for
from test_an_campaign_regression import (HOLD, NAMES, PREFIXES, REGRESS, TOY, Campaign, regression_data)
from test_an_keeper_attempts import arm
from test_an_keeper_intake import intake_args, project_id
from gatedtrain import gates
from gatedtrain.ainative import alpha_investing as ai
from gatedtrain.ainative import signing
from gatedtrain.ainative.alpha_investing import INITIAL_WEALTH
from gatedtrain.ainative.keeper import protocol, texts
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.ainative.verify import UNCHECKED_GUARANTEE_REPORT, report_warnings
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack

REASONS = {"accepted", "not_accepted", "abandoned", "crashed", "regression_not_checked"}
ROUND_KEYS = {"round", "project_id", "state", "accepted", "reason", "not_accepted_by", "abandoned_at_close",
              "attempt_id", "alpha", "alpha_spent", "alpha_earned", "wealth_after", "start_files", "candidate_files",
              "regression"}
# design 05 §18.9 as the keeper that serves campaigns states it (K8)
NEW_GUARANTEE = (
    "the sealed items, registrations, claims, ledger and per-item records are held by a separate OS user running code "
    "the user's account cannot change, and every record is signed; the keeper found no rootful Docker or containerd "
    "access by the user's account, nor the account in the docker, lxd, incus-admin or disk group, when this was "
    "stated or at any earlier check on this sealed set (sudo is not checked); a scenario pack's per-item generator "
    "runs the candidate inside the keeper process, and a batch generator runs it in a container of the keeper's own "
    "rootless Docker with no network, a read-only root file system and the predictions as its only output; either way "
    "the candidate is a copy of the model files the keeper hashed, and a model format that executes code is refused; "
    "an escape from that container through a bug in the inference code or the kernel gives the keeper's account; a "
    "campaign's round set is scored only for the round projects it enrolled and its closing and regression sets only "
    "by its own operations, within the caps the person confirmed, and the closing set only once, at its close; the "
    "original data file, the metric confirmation, a campaign's confirmation and its round approvals are only as "
    "strong as the user's own account; a root user, also one reached through sudo, or the keeper's own account can "
    "break all of it.")


class Close(Campaign):
    """Close helpers over the in-process campaign."""

    def close(self, final: dict | None = None, base: dict | None = None) -> dict:
        out = self.st.campaign_close(CID, arm(final) if final is not None else None,
                                     arm(base or self.model0) if final is not None else None)
        self.assertEqual(set(out), {"report"})
        return out["report"]

    def report(self, env: dict) -> dict:
        return signing.verify(env, self.st.key.public_key(), kind="campaign_report")

    def set_attempts(self, sealed_id: str) -> list[dict]:
        d = self.dir / "sets" / sealed_id.removeprefix("sha256:") / "attempts"
        return [json.loads(p.read_bytes()) for p in sorted(d.glob("*.json"))] if d.is_dir() else []

    def c_id(self) -> str:
        return self.st.campaigns.get(CID)["closing_sealed_id"]

    def closed(self, sealed_id: str) -> bool:
        return (self.dir / "sets" / sealed_id.removeprefix("sha256:") / "closed").exists()

    def all_sets(self) -> list[str]:
        return [self.s_id, self.c_id(), *self.r_ids.values()]

    def accepted_round(self, n: int = 1, **r) -> dict:
        """Round n, accepted (S passes, every regression set holds); returns its candidate."""
        cand = self.candidate(**{p: HOLD for p in self.prefixes}, **r)
        head = self.st.campaigns.get(CID)["chain_head"]
        base = self.model0 if head == self.st.campaigns.get(CID)["start_files"] else self.head_model
        self.assertIs(self.submit(n, self.as_base(base), cand)[1], True)
        if self.prefixes:
            self.assertEqual(self.check(n, cand), {"held": True})
        self.head_model = cand
        return cand

    def sealed_text(self) -> list[str]:
        """Every sealed input of the campaign's sets (none may appear in a report)."""
        out = []
        for sealed_id in self.all_sets():
            items = json.loads((self.dir / "sets" / sealed_id.removeprefix("sha256:") / "items.json").read_bytes())
            out += [i["input"] for i in items]
        return out


class CloseTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def test_no_round_passed_is_no_gain_found_and_no_attempt_on_c(self) -> None:
        self.campaign()
        cand = self.candidate(s_tokens=())                                 # as model_0 on S: not a pass
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, False)
        rep = self.report(self.close())
        self.assertEqual(rep["headline"], "no_gain_found")
        self.assertIsNone(rep["closing"]["c"])
        self.assertEqual(rep["closing"]["regression"], [])
        self.assertEqual(self.set_attempts(self.c_id()), [])               # no attempt on C
        for prefix in PREFIXES:
            self.assertEqual(self.r_attempts(prefix), [])                  # nor on any R set
        self.assertEqual([(r["round"], r["reason"], r["not_accepted_by"]) for r in rep["rounds"]],
                         [(1, "not_accepted", "round_test")])
        for sealed_id in self.all_sets():
            self.assertTrue(self.closed(sealed_id))
        self.assertIsNone(rep["final"])
        # a final model sent when no round was accepted changes nothing: the stored report comes back
        self.assertEqual(self.st.campaign_close(CID, arm(cand), arm(self.model0))["report"],
                         self.st.campaign_close(CID)["report"])
        self.assertEqual(self.set_attempts(self.c_id()), [])

    def closed_campaign(self, crash_on: str | None = None) -> dict:
        """A campaign with both regression sets whose round 1 was accepted, closed with the chain head as the final
        model; `crash_on` ("c" or a prefix): that set's closing test crashes while scoring."""
        self.setUp_campaign()
        self.campaign()
        cand = self.accepted_round()
        target = None if crash_on is None else self.c_id() if crash_on == "c" else self.r_ids[crash_on]
        real = KeeperState._score

        def crashing(state, att, *a, **kw):
            if att.get("sealed_id") == target:
                raise RuntimeError("scoring failed")
            return real(state, att, *a, **kw)
        KeeperState._score = crashing
        try:
            return self.report(self.close(cand))
        finally:
            KeeperState._score = real

    def test_closing_pass_requires_c_and_every_r(self) -> None:
        rep = self.closed_campaign()
        self.assertEqual(rep["headline"], "PASS")
        c = rep["closing"]["c"]
        self.assertEqual((c["status"], c["passed"]), (gates.PASS, True))
        for key in ("effect", "ci_lower", "ci_upper"):                     # allowed in the closing report only
            self.assertIn(key, c["display"])
        self.assertGreater(c["display"]["effect"], 0)
        self.assertEqual(c["power"]["closing_margin"], 0.0)
        self.assertEqual([(r["name"], r["tested"], r["held"]) for r in rep["closing"]["regression"]],
                         [("math", True, True), ("code", True, True)])
        # this keeper serves its own uid (same-user mode): the headline carries the qualifier (AN-27, D2)
        self.assertEqual(rep["summary"][0], texts.HEADLINE_TEXTS["PASS"] + texts.HEADLINE_SUFFIX_SAME_USER)
        # the exported ledgers (K11): every envelope verifies; each set's ledger replays
        pub = self.st.key.public_key()
        ledgers = [rep["ledgers"]["s"], rep["ledgers"]["c"], *rep["ledgers"]["regression"]]
        self.assertEqual([lg["sealed_id"] for lg in ledgers], self.all_sets())
        for lg in ledgers:
            settles = []
            for a in lg["attempts"]:
                for key, kind in (("claim", "claim"), ("grant", "ledger_entry"), ("summary", "gate_summary"),
                                  ("settle", "ledger_entry")):
                    signing.verify(a["envelopes"][key], pub, kind=kind)
                settles.append(a["envelopes"]["settle"]["record"])
                self.assertNotIn("gate_record", a["envelopes"])            # gate records never leave the keeper
            ai.replay(settles)
        c_att, = rep["ledgers"]["c"]["attempts"]
        self.assertEqual(c_att["envelopes"]["claim"]["record"]["purpose"], "closing")
        self.assertEqual(c_att["baseline_files"], self.st.campaigns.get(CID)["start_files"])
        self.assertEqual(c_att["candidate_files"], self.st.campaigns.get(CID)["chain_head"])
        for lg in rep["ledgers"]["regression"]:
            self.assertEqual([a["envelopes"]["claim"]["record"]["purpose"] for a in lg["attempts"]],
                             ["round", "closing"])
        regs = {signing.envelope_sha256(e) for e in rep["registrations"]}
        for e in rep["registrations"]:
            signing.verify(e, pub, kind="registration")
        self.assertEqual(len(regs), 3)                                     # C's and each R set's registration
        for env in rep["registrations"]:
            if env["record"]["sealed_id"] == self.c_id():
                clause = env["record"]["registration"]["clause"]
                self.assertEqual((clause["type"], clause["margin"]), ("superiority", 0.0))

        rep = self.closed_campaign(crash_on="c")
        self.assertEqual(rep["headline"], "closing_test_not_passed")
        self.assertEqual(rep["closing"]["c"]["status"], gates.MISSING)
        rep = self.closed_campaign(crash_on="p")
        self.assertEqual(rep["headline"], "regression_not_held")
        self.assertEqual(rep["closing"]["c"]["status"], gates.PASS)
        self.assertEqual([(r["name"], r["held"]) for r in rep["closing"]["regression"]],
                         [("math", True), ("code", False)])

    def test_c_is_tested_once_and_never_by_a_round(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        self.assertEqual(self.set_attempts(self.c_id()), [])               # rounds never touch C
        # a round project whose document names C (no intake gives it C) is refused before anything is spent
        pid = self.round(2, self.as_base(cand))
        rel = self.dir / "projects" / pid.removeprefix("sha256:") / "project.json"
        doc = json.loads(rel.read_bytes())
        rel.write_text(json.dumps({**doc, "sealed_id": self.c_id()}))
        p = self.refused(self.st.evaluate, pid, self.reg_hash, arm(self.as_base(cand)), arm(self.candidate()))
        self.assertEqual((p.rule, p.field), ("AN-8", "project"))
        self.assertEqual(self.set_attempts(self.c_id()), [])
        rel.write_text(json.dumps(doc))
        self.st.campaign_round_abandon(CID, 2)
        rep = self.report(self.close(cand))
        atts = self.set_attempts(self.c_id())
        self.assertEqual([(a["purpose"], a["round"], a["owner"]) for a in atts],
                         [("closing", None, {"kind": "campaign", "id": CID})])
        self.assertEqual(rep["closing"]["c"]["attempt_id"], atts[0]["attempt_id"])
        self.assertEqual(atts[0]["grant"]["record"]["alpha"], ai.bid(INITIAL_WEALTH))    # C's own fresh ledger
        self.close(cand)
        self.restart()
        self.close(cand)
        self.assertEqual(len(self.set_attempts(self.c_id())), 1)           # tested once

    def test_closing_baseline_is_declared_start_files(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        # the chain head as the baseline: refused before anything is spent, the campaign stays open
        p = self.refused(self.st.campaign_close, CID, arm(cand), arm(self.as_base(cand)))
        self.assertEqual((p.rule, p.field), ("AN-8", "baseline.record.files"))
        # a final model that is not the chain head: refused, nothing spent
        other = self.candidate()
        p = self.refused(self.st.campaign_close, CID, arm(other), arm(self.model0))
        self.assertEqual((p.rule, p.field), ("AN-8", "final.record.files"))
        self.assertEqual(self.set_attempts(self.c_id()), [])
        self.assertEqual(len(self.r_attempts("q")), 1)
        self.assertEqual(self.status()["state"], "open")
        # model_0 under another reference (another job id): its files are checked, but the closing tests run on the
        # records the keeper kept at round 1's evaluate (model_0 and the round's candidate), never on a sent one
        model0 = {**self.model0, "job_id": "closing"}
        rep = self.report(self.close(cand, model0))
        start = self.st.campaigns.get(CID)["start_files"]
        self.assertEqual(rep["model_0"], {"files": start, "model_ref_sha256": arm(self.model0)["sha256"]})
        self.assertEqual(rep["final"], {"files": files_of(cand), "model_ref_sha256": arm(cand)["sha256"]})
        for att in [*self.set_attempts(self.c_id()), self.r_attempts("q")[-1]]:
            self.assertEqual(att["baseline_files"], start)
            self.assertEqual(att["candidate_files"], files_of(cand))
            self.assertEqual(att["baseline_model_sha256"], arm(self.model0)["sha256"])
            reg = self.st._attempt_registration(att)["registration"]
            self.assertEqual(reg["base_model"]["model_ref_sha256"], arm(self.model0)["sha256"])

    def test_r_exhausted_headline_not_completed(self) -> None:
        """A regression set whose ledger can no longer bid at close. The round path cannot reach this (round open
        keeps a closing reserve on every R ledger, `admit_round`), so the test spends R's wealth with the
        campaign's own round tests directly."""
        self.campaign(prefixes=("q",), max_rounds=8, max_fails=8)
        cand = self.accepted_round()
        (reg_set,) = self.st.campaigns.get(CID)["regression"]
        rnd = self.st.campaigns.rounds(CID)[0]
        s_att = [a for a in self.set_attempts(self.s_id) if a["attempt_id"] == rnd["attempt_id"]][0]
        source = self.st._stored_registration(rnd["project_id"], s_att["registration_hash"])["registration"]
        n = 2
        while ai.can_bid(self.st._wealth(self.st._attempts(self.r_ids["q"]))):
            bad = self.candidate(q=REGRESS)
            att = self.st._regression_test(CID, reg_set, purpose="round", n=n, baseline=arm(self.model0),
                                           candidate=arm(bad), candidate_files=files_of(bad), source=source)
            self.assertIs(att["settle"]["record"]["passed"], False)
            n += 1
        before = len(self.r_attempts("q"))
        rep = self.report(self.close(cand))
        self.assertEqual(rep["headline"], "regression_guard_not_completed")
        self.assertEqual(rep["closing"]["c"]["status"], gates.PASS)
        (r,) = rep["closing"]["regression"]
        self.assertEqual((r["name"], r["tested"], r["held"], r["not_tested"]), ("math", False, None, "alpha_spent"))
        self.assertEqual(len(self.r_attempts("q")), before)               # nothing spent on R at close
        self.assertTrue(self.closed(self.r_ids["q"]))

    def test_all_sets_closed_after_close_and_second_close_returns_stored(self) -> None:
        self.campaign()
        cand = self.accepted_round()
        pid2 = self.round(2, self.as_base(cand))                           # planned at close: abandoned by it
        env = self.close(cand)
        for sealed_id in self.all_sets():
            self.assertTrue(self.closed(sealed_id))
        self.assertEqual(self.status()["state"], "closed")
        self.assertEqual(self.st.campaign_close(CID)["report"], env)       # the stored report
        self.restart()
        self.assertEqual(self.st.campaign_close(CID, arm(cand), arm(self.model0))["report"], env)
        self.assertEqual([e for e in self.st.campaigns.records(CID) if e["kind"] == "campaign_report"], [env])
        rep = self.report(env)
        self.assertEqual([(r["round"], r["state"], r["reason"], r["abandoned_at_close"]) for r in rep["rounds"]],
                         [(1, "passed", "accepted", False), (2, "abandoned", "abandoned", True)])
        # nothing more is tested on any of the sets
        p = self.refused(self.st.evaluate, pid2, self.reg_hash, arm(self.as_base(cand)), arm(self.candidate()))
        self.assertIn(p.rule, ("AN-8", "AN-16"))
        p = self.refused(self.check, 1, cand)
        self.assertEqual(p.rule, "AN-36")
        pid3 = project_id("round-3")
        self.st.open_project(pid3)
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 3))
        p = self.refused(self.st.campaign_round_open, CID, pid3)
        self.assertEqual((p.rule, p.field), ("AN-36", "campaign"))
        (reg_set, _) = self.st.campaigns.get(CID)["regression"]
        p = self.refused(self.st._regression_test, CID, reg_set, purpose="closing", n=None, baseline=arm(self.model0),
                         candidate=arm(cand), candidate_files=files_of(cand), source={})
        self.assertIn(p.rule, ("AN-16", "AN-36"))
        self.assertEqual(len(self.set_attempts(self.c_id())), 1)
        self.assertEqual([len(self.r_attempts(x)) for x in PREFIXES], [2, 2])

    def test_report_lists_abandoned_and_crashed_rounds(self) -> None:          # AG5
        self.campaign(max_rounds=3, max_fails=2)
        self.round(1, self.model0)
        self.st.campaign_round_abandon(CID, 1)
        pid = self.round(2, self.model0)
        real = KeeperState._score

        def crashing(state, att, *a, **kw):
            if att.get("sealed_id") == self.s_id:
                raise RuntimeError("scoring failed")
            return real(state, att, *a, **kw)
        KeeperState._score = crashing
        try:
            with self.assertRaises(RefusedAfterSpend):
                self.st.evaluate(pid, self.reg_hash, arm(self.model0), arm(self.candidate()))
        finally:
            KeeperState._score = real
        self.assertIs(self.submit(3, self.model0, self.candidate(s_tokens=()))[1], False)
        rep = self.report(self.close())
        self.assertEqual(rep["headline"], "no_gain_found")
        rows = rep["rounds"]
        self.assertEqual([(r["round"], r["state"], r["reason"]) for r in rows],
                         [(1, "abandoned", "abandoned"), (2, "crashed", "crashed"), (3, "inconclusive", "not_accepted")])
        for r in rows:
            self.assertEqual(set(r), ROUND_KEYS)
            self.assertIn(r["reason"], REASONS)
        self.assertEqual((rows[0]["alpha_spent"], rows[0]["attempt_id"]), (0.0, None))
        for r in rows[1:]:
            self.assertGreater(r["alpha_spent"], 0.0)
            self.assertEqual(r["alpha_earned"], 0.0)
        self.assertEqual(rep["known_limits"][1]["attempts"], 2)            # S used for 2 sealed attempts
        ids = {lim["id"] for lim in rep["known_limits"]}
        self.assertTrue({"sealed_guarantee", "round_set_uses", "near_duplicates", "approvals", "gpu_hours",
                         "start_model", "regression_tests"} <= ids)
        text = json.dumps(rep)
        for item in self.sealed_text():                                    # never a sealed item's text
            self.assertNotIn(json.dumps(item), text)
        self.assertEqual(rep["gpu"]["driver_reported"], None)
        self.assertEqual(set(rep["gpu"]["keeper"]), {"containers", "seconds", "gpu_seconds"})

    def test_close_is_free_at_any_time_before_cap(self) -> None:
        self.campaign()
        status = self.status()
        rep = self.report(self.close())                                    # no round, no approval, no cap check
        self.assertEqual(rep["headline"], "no_gain_found")
        self.assertEqual(rep["rounds"], [])
        for sealed_id in self.all_sets():
            self.assertEqual(self.set_attempts(sealed_id), [])
            self.assertTrue(self.closed(sealed_id))
        self.assertEqual(status["wealth"], {"s": INITIAL_WEALTH, "c": INITIAL_WEALTH, "r_can_fund": True})
        # before the confirmation, and with a round planned (abandoned at close, nothing spent)
        self.setUp_campaign()
        self.campaign()
        self.round(1, self.model0)
        rep = self.report(self.close())
        self.assertEqual([(r["state"], r["abandoned_at_close"]) for r in rep["rounds"]], [("abandoned", True)])
        self.assertEqual(self.set_attempts(self.s_id), [])
        self.setUp_campaign()
        raw = regression_data("q")
        self.st.campaign_open(CID, TOY, sha256_bytes(TOY), claim={
            "scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
            "round_margin": ROUND_MARGIN, "closing_margin": 0.0}, caps={"max_rounds": 3, "max_consecutive_fails": 2},
            gpu_hours=4.0, start_files=[{"name": "model.safetensors", "sha256": sha256_bytes(raw)}],
            accept_inconclusive=True)
        self.assertEqual(self.report(self.close())["headline"], "no_gain_found")
        self.assertEqual(self.st.campaign_status(CID)["state"], "closed")          # not confirmed, closed

    def test_close_settles_an_open_round_attempt_and_refuses_a_pending_check(self) -> None:
        self.campaign(prefixes=("q",))
        pid = self.round(1, self.model0)
        real = KeeperState._score

        def killed(state, att, *a, **kw):
            raise SystemExit("keeper killed while scoring")              # the attempt stays open
        KeeperState._score = killed
        try:
            with self.assertRaises(SystemExit):
                self.st.evaluate(pid, self.reg_hash, arm(self.model0), arm(self.candidate()))
        finally:
            KeeperState._score = real
        rep = self.report(self.close())                                    # settled as not passed (MISSING)
        self.assertEqual([(r["state"], r["reason"]) for r in rep["rounds"]], [("crashed", "crashed")])
        # a round whose S passed and whose regression check has not run: refused, nothing changes
        self.setUp_campaign()
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        self.assertIs(self.submit(1, self.model0, cand)[1], True)
        p = self.refused(self.st.campaign_close, CID)
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))
        self.assertEqual(self.status()["state"], "open")
        self.assertEqual(self.check(1, cand), {"held": True})
        self.assertEqual(self.report(self.close(cand))["headline"], "PASS")

    def test_pending_regression_check_closes_only_with_the_persons_abandon_pending(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        for path in cand["files"]:                                        # the check can never complete now
            os.unlink(path["path"])
        with self.assertRaises(Refused):                                   # one problem per missing file
            self.check(1, cand)
        self.assertEqual(self.r_attempts("q"), [])
        p = self.refused(self.st.campaign_close, CID)                      # without the flag: refused
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))
        self.assertIn("abandon_pending", p.fix)
        p = self.refused(self.st.campaign_close, CID, abandon_pending=True, peer_uid=os.getuid() + 1)
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))             # an agent peer cannot pass it
        p = self.refused(self.st.campaign_close, CID, abandon_pending=True)  # no peer named: not the owner
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))
        p = self.refused(self.st.campaign_close, CID, abandon_pending="yes", peer_uid=os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-36", "abandon_pending"))
        self.assertEqual(self.status()["state"], "open")
        start = self.st.campaigns.get(CID)["start_files"]
        rep = self.report(self.st.campaign_close(CID, abandon_pending=True, peer_uid=os.getuid())["report"])
        self.assertEqual(rep["headline"], "no_gain_found")                 # its only passing round was not accepted
        self.assertEqual([(r["round"], r["state"], r["accepted"], r["reason"], r["not_accepted_by"])
                          for r in rep["rounds"]], [(1, "passed", False, "regression_not_checked", "regression")])
        self.assertEqual(self.st.campaigns.get(CID)["chain_head"], start)  # the head did not move
        self.assertIs(self.round_result(pid)["accepted"], False)          # a signed final round result
        kinds = [e["record"]["accepted"] for e in self.st.records(pid) if e["kind"] == "round_result"]
        self.assertEqual(kinds, [False])                                   # signed by the close (no provisional one: no report ran)
        self.assertEqual(self.r_attempts("q"), [])                         # nothing spent on R
        self.assertEqual(self.set_attempts(self.c_id()), [])

    def test_client_waits_per_op(self) -> None:
        client = protocol.KeeperClient(self.tmp / "unused.sock")
        for op in ("campaign_check_regression", "campaign_close", "report"):   # several sealed tests in sequence
            self.assertEqual(client.timeout_for(op), protocol.LONG_OP_TIMEOUT_S * (1 + protocol.MAX_REGRESSION_SETS))
        for op in ("campaign_open", "campaign_add_regression", "intake", "evaluate", "gate"):
            self.assertEqual(client.timeout_for(op), protocol.LONG_OP_TIMEOUT_S)
        for op in ("hello", "campaign_status", "campaign_confirm", "campaign_round_open"):
            self.assertEqual(client.timeout_for(op), protocol.SOCKET_TIMEOUT_S)
        self.assertEqual(KeeperState.__init__.__globals__["MAX_REGRESSION_SETS"], protocol.MAX_REGRESSION_SETS)

    def test_closing_set_takes_one_test_even_outside_the_close(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        self.close(cand)
        doc = self.st.campaigns.get(CID)
        rnd = self.st.campaigns.rounds(CID)[0]
        s_att = [a for a in self.set_attempts(self.s_id) if a["attempt_id"] == rnd["attempt_id"]][0]
        source = self.st._stored_registration(rnd["project_id"], s_att["registration_hash"])["registration"]
        reg = self.st._closing_registration(doc, source, arm(self.model0)["sha256"])
        for purpose in ("closing", "round"):
            p = self.refused(self.st._campaign_test, CID, self.c_id(), reg, purpose=purpose, n=None,
                             baseline=arm(self.model0), candidate=arm(cand), candidate_files=files_of(cand),
                             what="the closing set")
            self.assertEqual((p.rule, p.field), ("AN-36", "closing"))
        self.assertEqual(len(self.set_attempts(self.c_id())), 1)

    def test_waived_regression_report_says_other_abilities_not_checked(self) -> None:
        self.prefixes = ()
        self.model0 = self.model("base", {})
        opened = self.st.campaign_open(
            CID, TOY, sha256_bytes(TOY),
            claim={"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                   "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
            caps={"max_rounds": 3, "max_consecutive_fails": 2}, gpu_hours=4.0,
            start_files=[{"name": os.path.basename(f["path"]), "sha256": f["sha256"]} for f in self.model0["files"]],
            accept_inconclusive=True, no_regression_guard=True)
        self.s_id, self.train, self.r_ids = opened["s_sealed_id"], opened["train_rows"], {}
        self.st.campaign_confirm(CID, sentence_for(self.st.campaigns.get(CID)), os.getuid())
        cand = self.accepted_round()
        rep = self.report(self.close(cand))
        self.assertEqual(rep["headline"], "PASS")
        self.assertEqual(rep["summary"][0], texts.REGRESSION_WAIVED)       # at the top
        self.assertTrue(rep["summary"][0].startswith("other abilities were not checked"))
        self.assertEqual(rep["regression_guard"], "waived")
        self.assertEqual(rep["closing"]["regression"], [])
        self.assertEqual(rep["ledgers"]["regression"], [])

    def test_old_guarantee_text_still_known_to_verify(self) -> None:
        self.assertEqual(texts.KEEPER_GUARANTEE, NEW_GUARANTEE)
        self.assertNotEqual(texts.KEEPER_GUARANTEE_V2, texts.KEEPER_GUARANTEE)
        self.assertEqual(texts.sealed_guarantee(1001, 1000), NEW_GUARANTEE)
        self.assertIn(texts.KEEPER_GUARANTEE_V2, texts.ACCEPTED_GUARANTEES)
        self.assertEqual(report_warnings({"report_guarantees": [texts.KEEPER_GUARANTEE_V2]}), [])
        self.assertEqual(report_warnings({"report_guarantees": [texts.KEEPER_GUARANTEE,
                                                                texts.KEEPER_GUARANTEE_V2]}), [])
        self.assertEqual(report_warnings({"report_guarantees": [texts.KEEPER_GUARANTEE_V1]}),
                         [UNCHECKED_GUARANTEE_REPORT])


@skip_unless_linux
class CloseSocketTest(Rounds, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_rounds()

    def test_close_op_returns_the_signed_report(self) -> None:
        self.campaign()                                                    # waived, confirmed
        pid = self.round(1, "r1", self.base(self.start_files))
        cand = self.cand(pack.fit(self.train[pid], 0.0), "clean")
        self.assertIs(self.gate(pid, self.evaluate(pid, cand, baseline=self.base(self.start_files)))["passed"],
                      True)
        exc = self.refused("campaign_close", CID, {"final": arm(cand), "model": arm(cand)})
        self.assertEqual(exc.problems[0].field, "args.model")
        out = self.call("campaign_close", CID, {"final": arm(cand), "baseline": arm(self.base(self.start_files))})
        rep = signing.verify(out["report"], self.public(), kind="campaign_report")
        self.assertEqual((rep["headline"], rep["regression_guard"]), ("PASS", "waived"))
        self.kp.restart()
        self.assertEqual(self.call("campaign_close", CID, {}), out)
        self.assertEqual(self.status()["state"], "closed")


if __name__ == "__main__":
    unittest.main()
