"""`gatedtrain campaign verify`: a closed campaign's signed records checked against a trust anchor (design section 5.2
(a)-(f); K11).

`InProcessVerifyTest` runs a campaign with two regression sets in this process (`test_an_campaign_close.Close`):
round 1 does not pass, round 2 is accepted, then the campaign closes. Its campaign directory is written from the
keeper's own records (`campaign.json`, `keeper.pub`, `records.jsonl`, `report.json`), and `--keeper` asks the same
`KeeperState` served on a socket in a thread (`serving`): as another uid than the owner's (an anchor) or as the
owner's own (consistency only). The in-process round projects have no directory, so those rounds are reported as not
found. Several tests forge a report with the keeper's own key (a keeper bug, or records mixed from elsewhere): the
signature then holds and only the campaign checks can refuse it.

`RoundProjectsVerifyTest` runs a waived campaign through `CampaignTrust` and the stage machine against a keeper
process (`test_an_campaign_round_result`'s file pack), so its round project exists and passes `verify_project`, and
`gatedtrain campaign verify` finds nothing wrong; its keeper process runs as the test user, so the report states the
same-user guarantee and the exit is 1 with that warning, as `gatedtrain verify` gives for such a report.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import shutil
import stat
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from _keeper import skip_unless_linux, write_host_tree

from test_an_campaign_close import Close
from test_an_campaign_enrol import ROUND_MARGIN, files_of
from test_an_campaign_ops import CID
from test_an_campaign_round_result import STAGES, _FilesBase, _FilesTrain, inject_file_pack
from test_an_keeper_attempts import DEP, arm
from test_an_keeper_trust import KeeperProject
from gatedtrain import cli
from gatedtrain.ainative import alpha_investing as ai
from gatedtrain.ainative import signing
from gatedtrain.ainative.campaign_client import (BINDING_SCHEMA, PROJECTS_SCHEMA, CampaignTrust, approval_sentence,
                                                 confirmation_sentence)
from gatedtrain.ainative.keeper import protocol, rootful, server, texts
from gatedtrain.ainative.keeper.protocol import KeeperClient
from gatedtrain.ainative.keeper.state import KEY_FILE, KeeperState
from gatedtrain.ainative.keeper_trust import project_id as driver_project_id
from gatedtrain.ainative.verify import (CONSISTENCY_ONLY, OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT, OWNER_RUN_REPORT,
                                       SAME_USER_KEEPER, SAME_USER_RECORDS, verify_project)
from gatedtrain.ainative.verify_campaign import (CAMPAIGN_OFFLINE_LIMIT, ROUND_PROJECT_NOT_FOUND, campaign_exit_ok,
                                                 campaign_warnings, verify_campaign)
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Problem, Refused
from _support import FIXTURES

TOY = (FIXTURES / "ainative" / "toy.jsonl").read_bytes()


def cli_json(*argv: str) -> tuple[int, dict]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(["--json", *argv])
    assert err.getvalue() == "", err.getvalue()
    return code, json.loads(out.getvalue())


def lines_of(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_bytes().decode("utf-8").splitlines() if x]


def write_lines(path: Path, envs: list[dict]) -> None:
    path.write_bytes(b"".join(canonical_json(e) + b"\n" for e in envs))


OTHER_UID = os.geteuid() + 1
STRONG_HELLO = {"same_user": False, "keeper_mode": "separate_user", "owner_has_root_docker": False}


@contextlib.contextmanager
def keeper_claims(attested: int | None, **hello):
    """The keeper's `hello` says `hello` (a claim), and the kernel's answer about its listener is `attested`: a test
    keeper runs as the test user, so its peer has the keeper's uid and it is same-user; a separate-user listener is
    injected, as `test_an_mode_verify.strong_keeper` does for a project (AN-29)."""
    real = KeeperClient.call

    def call(client, op, project, args):
        out = real(client, op, project, args)
        return {**out, **hello} if op == "hello" else out
    with mock.patch.object(KeeperClient, "call", call), \
            mock.patch.object(protocol, "attested_listener_uid", lambda sock: attested):
        yield


@contextlib.contextmanager
def serving(st: KeeperState, *, same_user: bool):
    """`st` behind a keeper socket in a thread. `same_user` False: the keeper states another owner uid than its own
    (the test process is the keeper's uid, so its requests are still allowed)."""
    tmp = Path(tempfile.mkdtemp(prefix="gk-v-"))
    sock = tmp / "keeper.sock"
    owner = os.getuid() if same_user else os.getuid() + 1
    view = rootful.HostView(root=write_host_tree(tmp / "host", owner_uid=owner), root_uid=os.getuid())
    keeper = server.Keeper(st.dir, owner, key=st.key, state=st, host_view=view)
    stop = threading.Event()
    thread = threading.Thread(target=server._serve_loop, args=(keeper, sock, stop), daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while True:
            try:
                KeeperClient(sock, timeout=2.0).call("hello", None, {})
                break
            except Refused:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        yield sock
    finally:
        stop.set()
        thread.join(10)
        shutil.rmtree(tmp, True)


class InProcessVerifyTest(Close, unittest.TestCase):
    OWNER = os.getuid() + 1          # a separate-user keeper: its report states the separate-user mode (AN-27)

    def setUp(self) -> None:
        self.setUp_campaign()

    # ---- the campaign and its directory ------------------------------------------------------------------------

    def run_campaign(self, *, late_round_test: bool = False, accept: bool = True,
                     deployment: dict | None = None) -> dict:
        """Round 1 not passed, round 2 accepted (both regression sets hold), closed. `late_round_test`: the close
        runs one more round test on the first regression set after its closing test (a keeper bug). `accept`
        False: closed after round 1, no round accepted (no closing test). `deployment`: given at the open (K-1)."""
        self.campaign(deployment=deployment)
        self.loser = self.candidate(s_tokens=())
        self.assertIs(self.submit(1, self.model0, self.loser)[1], False)
        self.st.campaign_account_gpu(CID, 1, 120)                    # the driver's own GPU seconds of round 1
        if not accept:
            env = self.close()
            self.root = self.write_root(env)
            return env
        cand = self.accepted_round(2)
        self.cand = cand
        real = KeeperState._build_campaign_report
        test = self

        def late(state, cid, doc, head, plan, c_att, r_atts, **kw):
            state._regression_test(cid, doc["regression"][0], purpose="round", n=2, baseline=arm(test.model0),
                                   candidate=arm(cand), candidate_files=files_of(cand), source=plan["source"])
            return real(state, cid, doc, head, plan, c_att, r_atts)
        if late_round_test:
            KeeperState._build_campaign_report = late
        try:
            env = self.close(cand)
        finally:
            KeeperState._build_campaign_report = real
        self.root = self.write_root(env)
        return env

    def write_root(self, env: dict, socket: str = "/nonexistent/keeper.sock") -> Path:
        root = self.tmp / "campaign"
        root.mkdir(mode=0o700)
        (root / "keeper.pub").write_bytes(signing.public_pem(self.st.key))
        (root / "campaign.json").write_bytes(canonical_json({
            "schema": BINDING_SCHEMA, "schema_version": 1, "socket": socket,
            "fingerprint": signing.fingerprint(self.st.key), "campaign_id": CID}))
        write_lines(root / "records.jsonl", self.st.campaigns.records(CID))
        (root / "report.json").write_bytes(canonical_json(env))
        return root

    def fp(self) -> str:
        return signing.fingerprint(self.st.key)

    def offline(self) -> dict:
        return verify_campaign(self.root, keeper=None, fingerprint=self.fp())

    def refused(self, fn=None, *a, **kw):            # noqa: D401  (Campaign.refused with a default target)
        fn = fn or self.offline
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        return cm.exception.problems[0]

    def forge_report(self, edit) -> None:
        """Re-sign the report with the keeper's key after `edit(record)`, in report.json and in the records."""
        old = json.loads((self.root / "report.json").read_bytes())
        rec = copy.deepcopy(old["record"])
        edit(rec)
        new = signing.sign(self.st.key, "campaign_report", rec)
        (self.root / "report.json").write_bytes(canonical_json(new))
        write_lines(self.root / "records.jsonl",
                    [new if e == old else e for e in lines_of(self.root / "records.jsonl")])

    def resign(self, env: dict, **changes) -> dict:
        return signing.sign(self.st.key, env["kind"], {**env["record"], **changes})

    def resign_records(self, pick, **changes) -> None:
        """Re-sign the records `pick(env)` selects with `changes`, in records.jsonl."""
        write_lines(self.root / "records.jsonl", [self.resign(e, **changes) if pick(e) else e
                                                  for e in lines_of(self.root / "records.jsonl")])

    def relink(self, lg: dict) -> None:
        """Re-sign a ledger's attempts in list order so that it replays: each attempt numbered, granted the bid of
        the replayed wealth and settled with its own passed bit (a keeper-signed ledger with attempts added)."""
        settles: list[dict] = []
        for i, a in enumerate(lg["attempts"], 1):
            envs = a["envelopes"]
            wealth = ai.replay(settles)
            alpha = ai.bid(wealth)
            row = ai.settle(wealth, alpha, envs["settle"]["record"]["passed"])
            ident = {"attempt_id": a["attempt_id"], "j": i}
            a["j"] = i
            a["envelopes"] = {
                "claim": self.resign(envs["claim"], **ident, alpha=alpha),
                "grant": self.resign(envs["grant"], **ident, alpha=alpha, wealth_before=wealth),
                "summary": self.resign(envs["summary"], **ident, alpha=alpha, alpha_spent=row["cost"],
                                       alpha_earned=row["earned"], wealth_after=row["wealth_after"]),
                "settle": self.resign(envs["settle"], **ident, **row)}
            settles.append(a["envelopes"]["settle"]["record"])

    def dup(self, att: dict, tag: str, **ident) -> dict:
        """A copy of an exported attempt under a new attempt id with `ident` changed in every envelope."""
        out = copy.deepcopy(att)
        out["attempt_id"] = f"{att['attempt_id']}{tag}"
        out["envelopes"] = {k: self.resign(e, attempt_id=out["attempt_id"], **ident)
                            for k, e in att["envelopes"].items()}
        return out

    def refused_after(self, edit, *words: str, rule: str = "AN-14") -> Problem:
        self.forge_report(edit)
        p = self.refused()
        self.assertEqual(p.rule, rule, p)
        for w in words:
            self.assertIn(w, f"{p.field} {p.message}", p)
        return p

    # ---- tests ---------------------------------------------------------------------------------------------------

    def test_verify_accepts_clean_campaign(self) -> None:
        self.run_campaign()
        out = self.offline()
        self.assertEqual((out["anchor"], out["fingerprint"], out["campaign_id"]), ("fingerprint", self.fp(), CID))
        self.assertEqual((out["headline"], out["regression_guard"]), ("PASS", "checked"))
        self.assertEqual(out["rounds"], 2)
        self.assertEqual(out["projects_verified"], [])
        self.assertEqual(out["projects_not_found"], [1, 2])          # in-process rounds have no project directory
        self.assertGreater(out["checked"], 20)
        gpu = out["gpu"]
        self.assertEqual(gpu["keeper"]["label"], "keeper")
        self.assertEqual(gpu["driver_reported"]["label"], "driver-reported")
        self.assertEqual(out["report_guarantees"], [texts.KEEPER_GUARANTEE])
        self.assertEqual((out["effective_mode"], out["mode_basis"]), ("separate_user", "signed_records"))
        warnings = campaign_warnings(out)
        self.assertEqual(warnings[0], CAMPAIGN_OFFLINE_LIMIT)
        self.assertEqual(warnings[1:], [f"{ROUND_PROJECT_NOT_FOUND}: round(s) 1, 2",       # offline, the mode is the
                                        texts.MODE_STATED_NOTE])                            # key holder's statement
        self.assertFalse(campaign_exit_ok(out))                      # a round project not found: exit 1
        self.assertTrue(campaign_exit_ok({**out, "projects_not_found": []}))
        # the keeper as the anchor: the test keeper's peer has the keeper's uid, so a separate-user listener is
        # injected (its claim and the kernel's answer, AN-29), as for a project's `verify`
        with serving(self.st, same_user=False) as sock, keeper_claims(OTHER_UID, **STRONG_HELLO):
            out = verify_campaign(self.root, keeper=sock, fingerprint=None)
            self.assertEqual((out["anchor"], out["same_user"], out["root_docker"], out["mode_basis"]),
                             ("keeper", False, False, "kernel_attestation"))
            self.assertNotIn(CAMPAIGN_OFFLINE_LIMIT, campaign_warnings(out))
            self.assertTrue(campaign_exit_ok({**out, "projects_not_found": []}))
            self.assertEqual(verify_campaign(self.root, keeper=sock, fingerprint=self.fp())["anchor"], "keeper")
        with serving(self.st, same_user=False) as sock:              # without the injection: same-user, no anchor
            out = verify_campaign(self.root, keeper=sock, fingerprint=None)
            self.assertEqual((out["same_user"], out["effective_mode"]), (True, "same_user"))
            self.assertFalse(campaign_exit_ok({**out, "projects_not_found": []}))
        out = verify_campaign(self.root, keeper=None, fingerprint=None)
        self.assertEqual(out["anchor"], "none")
        self.assertIn(CONSISTENCY_ONLY, campaign_warnings(out))

    def test_confirmation_of_another_deployment_than_the_open_refused(self) -> None:   # K-1
        self.run_campaign()
        dep = {"sampler": {"name": "lookup", "temperature": 1.0, "max_new_tokens": 1}, "eval_seeds": [11],
               "samples_per_item": 1}
        self.resign_records(lambda e: e["kind"] == "campaign_confirmation", deployment=dep)
        p = self.refused()
        self.assertEqual((p.rule, p.field), ("AN-14", "campaign_confirmation"))

    def test_campaign_opened_with_a_deployment_verifies(self) -> None:            # K-1, K-2
        self.run_campaign(deployment=DEP)
        rep = json.loads((self.root / "report.json").read_bytes())["record"]
        self.assertEqual((rep["decoding"]["pinned_by"], rep["decoding"]["deployment"]["eval_seeds"]),
                         ("confirmation", DEP["eval_seeds"]))
        out = self.offline()
        self.assertEqual((out["headline"], out["rounds"]), ("PASS", 2))

    def test_report_decoding_other_than_the_opens_refused(self) -> None:          # K-1, K-2
        """The open and its confirmation (re-signed with the keeper's key: records mixed from elsewhere) pin another
        deployment than the one every test registered and the report states: only the `opened` comparison of the
        decoding check can see it."""
        self.run_campaign(deployment=DEP)
        other = {"sampler": {**DEP["sampler"], "temperature": 0.5}, "eval_seeds": list(DEP["eval_seeds"]),
                 "samples_per_item": len(DEP["eval_seeds"])}
        self.resign_records(lambda e: e["kind"] in ("campaign_open", "campaign_confirmation"), deployment=other)
        p = self.refused()
        self.assertEqual((p.rule, p.field), ("AN-14", "report.json.decoding"))

    def test_report_decoding_is_recomputed(self) -> None:                          # K-2
        self.run_campaign()
        self.assertEqual(self.offline()["headline"], "PASS")
        saved = {name: (self.root / name).read_bytes() for name in ("report.json", "records.jsonl")}
        greedy = {"sampler": {"name": "greedy", "decoding": "greedy", "temperature": 0, "max_new_tokens": 1},
                  "eval_seeds": [11], "samples_per_item": 1}

        def limit(rec: dict, text: str) -> None:
            for x in rec["known_limits"]:
                if x["id"] == "decoding":
                    x["text"] = text

        def other_text(rec: dict) -> None:
            rec["decoding"]["text"] = texts.decoding_report_line(greedy)

        def other_limit(rec: dict) -> None:
            limit(rec, texts.decoding_limit_text(greedy))

        def other_deployment(rec: dict) -> None:               # stated consistently, but not what the tests ran
            dep = rec["decoding"]["deployment"]
            dep["sampler"]["temperature"] = 0.5
            rec["decoding"]["text"] = texts.decoding_report_line(dep)
            limit(rec, texts.decoding_limit_text(dep))

        def nothing_pinned(rec: dict) -> None:
            rec["decoding"] = {"deployment": None, "pinned_by": None, "text": texts.decoding_report_line(None)}
            limit(rec, texts.decoding_limit_text(None))

        def confirmed(rec: dict) -> None:                      # the open carried no deployment
            rec["decoding"]["pinned_by"] = "confirmation"

        def dropped(rec: dict) -> None:
            del rec["decoding"]

        def no_limit(rec: dict) -> None:
            rec["known_limits"] = [x for x in rec["known_limits"] if x["id"] != "decoding"]

        for edit in (other_text, other_limit, other_deployment, nothing_pinned, confirmed, dropped, no_limit):
            with self.subTest(edit=edit.__name__):
                p = self.refused_after(edit, "decoding")
                self.assertEqual(p.rule, "AN-14")
                for name, raw in saved.items():
                    (self.root / name).write_bytes(raw)
        self.assertEqual(self.offline()["headline"], "PASS")

    def test_deleted_record_detected_with_keeper(self) -> None:
        self.run_campaign()
        records = lines_of(self.root / "records.jsonl")
        kept = [e for e in records if e["kind"] != "round_result"]
        self.assertEqual(len(records) - len(kept), 1)                # round 2's final round result
        write_lines(self.root / "records.jsonl", kept)
        out = self.offline()                                          # offline: cannot be seen (stated)
        self.assertIn(CAMPAIGN_OFFLINE_LIMIT, campaign_warnings(out))
        with serving(self.st, same_user=False) as sock:
            p = self.refused(verify_campaign, self.root, keeper=sock, fingerprint=None)
            self.assertEqual(p.rule, "AN-14")
            self.assertIn("missing", p.message)
            write_lines(self.root / "records.jsonl", records)        # restored
            verify_campaign(self.root, keeper=sock, fingerprint=None)

    def test_forged_envelope_refused(self) -> None:
        self.run_campaign()
        records = lines_of(self.root / "records.jsonl")
        other = Ed25519PrivateKey.generate()
        approval = next(e for e in records if e["kind"] == "round_open")
        cases = [
            [signing.sign(other, "round_open", approval["record"]) if e == approval else e for e in records],
            [{**e, "record": {**e["record"], "round": 3}} if e == approval else e for e in records],
        ]
        for forged in cases:
            write_lines(self.root / "records.jsonl", forged)
            self.assertEqual(self.refused().rule, "AN-14")
        write_lines(self.root / "records.jsonl", records)
        report = (self.root / "report.json").read_bytes()
        doc = json.loads(report)
        doc["record"]["headline"] = "PASS" if doc["record"]["headline"] != "PASS" else "no_gain_found"
        (self.root / "report.json").write_bytes(canonical_json(doc))
        self.assertEqual(self.refused().rule, "AN-14")
        (self.root / "report.json").write_bytes(report)
        self.offline()

    def test_chain_break_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            att = rec["ledgers"]["s"]["attempts"][1]                  # round 2's attempt on S
            att["baseline_files"] = files_of(self.loser)             # as if it started from round 1's candidate
        self.forge_report(edit)
        p = self.refused()
        self.assertEqual(p.rule, "AN-14")
        self.assertIn("chain head", p.message)

    def test_attempt_after_close_refused(self) -> None:
        self.run_campaign(late_round_test=True)
        p = self.refused()
        self.assertEqual(p.rule, "AN-14")
        self.assertIn("after its closing test", p.message)

    def test_offline_limit_stated(self) -> None:
        self.run_campaign()
        self.assertIn(CAMPAIGN_OFFLINE_LIMIT, campaign_warnings(self.offline()))

    def test_same_user_keeper_is_consistency_only(self) -> None:
        self.run_campaign()
        with serving(self.st, same_user=True) as sock:
            out = verify_campaign(self.root, keeper=sock, fingerprint=None)
        self.assertEqual((out["anchor"], out["same_user"]), ("keeper", True))
        self.assertIn(SAME_USER_KEEPER, campaign_warnings(out))
        self.assertFalse(campaign_exit_ok({**out, "projects_not_found": []}))

    def test_tampered_ledger_wealth_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            att = rec["ledgers"]["s"]["attempts"][0]
            settle = att["envelopes"]["settle"]
            att["envelopes"]["settle"] = self.resign(settle, wealth_after=settle["record"]["wealth_after"] + 0.01)
        self.forge_report(edit)
        p = self.refused()
        self.assertEqual(p.rule, "AN-15")
        self.assertIn("ledgers.s", p.field)

    def test_regression_set_missing_for_held_round_refused(self) -> None:
        self.run_campaign()

        def edit(rec):                                                # bound by the signed round field only
            lg = rec["ledgers"]["regression"][1]
            att = lg["attempts"][0]
            self.assertEqual(att["envelopes"]["claim"]["record"]["round"], 2)
            att["envelopes"] = {k: self.resign(e, round=3) for k, e in att["envelopes"].items()}
        self.forge_report(edit)
        p = self.refused()
        self.assertEqual(p.rule, "AN-14")
        self.assertIn("round 2", p.message)
        self.assertIn("code", p.field)

    def test_closing_baseline_not_start_files_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            rec["ledgers"]["c"]["attempts"][0]["baseline_files"] = files_of(self.cand)
        self.forge_report(edit)
        p = self.refused()
        self.assertEqual(p.rule, "AN-14")
        self.assertIn("start files", p.message)

    def test_round_result_from_another_campaign_refused(self) -> None:
        self.run_campaign()
        records = lines_of(self.root / "records.jsonl")
        mine = [e for e in records if e["kind"] == "round_result"][-1]
        # another campaign's round 2 on this keeper, signed earlier with the same numbers: only utc differs
        foreign = signing.sign(self.st.key, "round_result", {**mine["record"], "utc": "2026-01-01T00:00:00Z"})
        write_lines(self.root / "records.jsonl", records + [foreign])
        p = self.refused()
        self.assertEqual(p.rule, "AN-14")
        self.assertIn("round result", p.message)
        with serving(self.st, same_user=False) as sock:
            p = self.refused(verify_campaign, self.root, keeper=sock, fingerprint=None)
        self.assertIn("did not sign", p.message)

    # ---- fix round 1: one forged record per check ---------------------------------------------------------------

    def caps(self, max_rounds: int, max_fails: int) -> None:
        caps = {"max_rounds": max_rounds, "max_consecutive_fails": max_fails}
        self.resign_records(lambda e: e["kind"] in ("campaign_open", "campaign_confirmation"), caps=caps)

        def edit(rec):
            rec["caps"] = caps
        self.forge_report(edit)

    def test_round_opened_past_max_rounds_refused(self) -> None:
        self.run_campaign()
        self.caps(1, 1)                       # both caps would refuse round 2: max_rounds is checked first
        p = self.refused()
        self.assertIn("round 2 was opened past max_rounds", p.message)

    def test_round_opened_past_consecutive_fails_refused(self) -> None:
        self.run_campaign()
        self.caps(3, 1)                       # max_rounds allows round 2; one round not accepted stops it
        self.assertIn("round 2 was opened past max_consecutive_fails", self.refused().message)

    def test_resigned_headline_refused(self) -> None:
        self.run_campaign()
        self.refused_after(lambda rec: rec.update(headline="regression_not_held"), "headline", "PASS")

    def test_closing_set_tested_twice_or_by_a_round_refused(self) -> None:
        self.run_campaign()

        def twice(rec):
            lg = rec["ledgers"]["c"]
            lg["attempts"].append(self.dup(lg["attempts"][0], "x"))
            self.relink(lg)
        self.refused_after(twice, "ledgers.c", "more than once")
        self.tearDown_root()
        self.run_campaign()

        def by_round(rec):
            att = rec["ledgers"]["c"]["attempts"][0]
            att["envelopes"] = {k: self.resign(e, purpose="round", round=2) for k, e in att["envelopes"].items()}
        self.refused_after(by_round, "ledgers.c", "by a round")

    def tearDown_root(self) -> None:
        """A fresh campaign in a fresh state for the next case of one test."""
        self.st.close()
        self.setUp_campaign()

    def test_regression_set_over_its_caps_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            lg = rec["ledgers"]["regression"][0]
            first = lg["attempts"][0]
            lg["attempts"][1:1] = [self.dup(first, f"x{i}", round=2) for i in range(3)]   # 4 round tests, cap 3
            self.relink(lg)
        self.refused_after(edit, "ledgers.regression.math", "more often than the caps")

    def test_regression_test_for_a_round_never_opened_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            lg = rec["ledgers"]["regression"][1]
            lg["attempts"].insert(1, self.dup(lg["attempts"][0], "x", round=9))
            self.relink(lg)
        self.refused_after(edit, "ledgers.regression.code", "round 9", "did not open")

    def test_closing_candidate_not_chain_head_refused(self) -> None:
        self.run_campaign()
        self.refused_after(lambda rec: rec["ledgers"]["c"]["attempts"][0].update(
            candidate_files=files_of(self.loser)), "ledgers.c", "not the chain head")

    def test_registration_mismatch_and_unused_registration_refused(self) -> None:
        for change in ({"margin": 0.3}, {"metric": "f1"}, {"type": "non_inferiority"}):
            if hasattr(self, "root"):
                self.tearDown_root()
            self.run_campaign()

            def edit(rec, change=change):
                c_att = rec["ledgers"]["c"]["attempts"][0]
                old = c_att["envelopes"]["claim"]["record"]["registration_hash"]
                env = next(e for e in rec["registrations"] if e["record"]["hash"] == old)
                reg = copy.deepcopy(env["record"]["registration"])
                reg["clause"].update(change)
                digest = sha256_bytes(canonical_json(reg))
                rec["registrations"] = [self.resign(e, registration=reg, hash=digest) if e is env else e
                                        for e in rec["registrations"]]
                c_att["envelopes"]["claim"] = self.resign(c_att["envelopes"]["claim"], registration_hash=digest)
            self.refused_after(edit, "ledgers.c", "superiority registration")
        self.tearDown_root()
        self.run_campaign()

        def r_margin(rec):                   # the round test of regression set code under another margin
            att = rec["ledgers"]["regression"][1]["attempts"][0]
            old = att["envelopes"]["claim"]["record"]["registration_hash"]
            env = next(e for e in rec["registrations"] if e["record"]["hash"] == old)
            reg = copy.deepcopy(env["record"]["registration"])
            self.assertEqual(reg["clause"]["type"], "non_inferiority")
            reg["clause"]["margin"] = 0.3
            digest = sha256_bytes(canonical_json(reg))
            rec["registrations"].append(self.resign(env, registration=reg, hash=digest))
            att["envelopes"]["claim"] = self.resign(att["envelopes"]["claim"], registration_hash=digest)
        self.refused_after(r_margin, "ledgers.regression.code", "non_inferiority registration")
        self.tearDown_root()
        self.run_campaign()

        def unused(rec):
            env = rec["registrations"][0]
            reg = copy.deepcopy(env["record"]["registration"])
            reg["clause"]["margin"] = 0.3
            rec["registrations"].append(self.resign(env, registration=reg,
                                                    hash=sha256_bytes(canonical_json(reg))))
        self.refused_after(unused, "registrations", "not those of the campaign's tests")

    def test_round_without_its_approval_refused(self) -> None:
        self.run_campaign()
        records = lines_of(self.root / "records.jsonl")
        approvals = [e for e in records if e["kind"] == "round_open" and e["record"]["step"] == "approval"]
        write_lines(self.root / "records.jsonl", [e for e in records if e is not approvals[0]])
        self.assertIn("round 1 was not opened with the person's approval", self.refused().message)
        write_lines(self.root / "records.jsonl", records)
        other = signing.envelope_sha256(approvals[0])                 # round 2's open names round 1's approval
        self.resign_records(lambda e: e["kind"] == "round_open" and e["record"]["step"] == "open" and
                            e["record"]["round"] == 2, approval_sha256=other)
        self.assertIn("round 2 was not opened with the person's approval", self.refused().message)

    def test_round_set_attempt_of_no_round_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            lg = rec["ledgers"]["s"]
            lg["attempts"].append(self.dup(lg["attempts"][0], "x", project_id="sha256:" + "7" * 64))
            self.relink(lg)
        self.refused_after(edit, "ledgers.s", "belongs to no round")

    def test_record_or_attempt_signed_after_the_report_refused(self) -> None:
        self.run_campaign()
        records = lines_of(self.root / "records.jsonl")
        self.resign_records(lambda e: e["kind"] == "campaign_confirmation", utc="2999-01-01T00:00:00Z")
        self.assertIn("signed after the campaign's report", self.refused().message)
        write_lines(self.root / "records.jsonl", records)

        def edit(rec):
            att = rec["ledgers"]["regression"][0]["attempts"][-1]
            att["envelopes"]["claim"] = self.resign(att["envelopes"]["claim"], utc="2999-01-01T00:00:00Z")
        self.refused_after(edit, "signed after the campaign's report")

    def test_round_set_attempt_after_the_closing_test_refused(self) -> None:
        self.run_campaign()

        def edit(rec):
            att = rec["ledgers"]["c"]["attempts"][0]
            att["envelopes"]["claim"] = self.resign(att["envelopes"]["claim"], utc="2000-01-01T00:00:00Z")
        self.refused_after(edit, "ledgers.s", "came after the closing test")

    def test_report_naming_another_key_refused(self) -> None:
        self.run_campaign()
        self.refused_after(lambda rec: rec["keeper"].update(fingerprint="sha256:" + "0" * 64),
                           "keeper.fingerprint", "another key")

    def test_gpu_hours_that_do_not_add_up_refused(self) -> None:
        self.run_campaign()
        self.refused_after(lambda rec: rec["gpu"].update(keeper_gpu_hours=rec["gpu"]["keeper_gpu_hours"] + 1.0),
                           "gpu", "do not add up")
        self.tearDown_root()
        self.run_campaign()
        self.refused_after(lambda rec: rec["gpu"]["driver_reported"].update(label="keeper"), "gpu")

    def test_closing_row_without_passed_refused(self) -> None:
        self.run_campaign()
        self.refused_after(lambda rec: rec["closing"]["c"].pop("passed"), "closing.c")

    def test_regression_closing_test_without_an_accepted_round_refused(self) -> None:
        self.run_campaign(accept=False)

        def edit(rec):                       # a closing test on R although no round was accepted
            lg = rec["ledgers"]["regression"][0]
            self.assertEqual(lg["attempts"], [])
            lg["attempts"].append(self.dup(rec["ledgers"]["s"]["attempts"][0], "x", sealed_id=lg["sealed_id"],
                                           project_id=None, owner={"kind": "campaign", "id": CID},
                                           purpose="closing", round=None))
            self.relink(lg)
        self.refused_after(edit, "ledgers.c", "no round was accepted")

    def test_closing_rows_without_an_accepted_round_refused(self) -> None:
        rec = signing.verify(self.run_campaign(accept=False), self.st.key.public_key(), kind="campaign_report")
        self.assertEqual((rec["headline"], rec["closing"]["regression"]), ("no_gain_found", []))
        self.offline()
        self.refused_after(lambda rec: rec["closing"].update(regression=[{"name": "math", "tested": False}]),
                           "ledgers.c", "no round was accepted")

    def test_close_without_the_closing_test_verifies_and_is_never_pass(self) -> None:   # R1
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        for f in cand["files"]:
            os.unlink(f["path"])
        env = self.st.campaign_close(CID, skip_closing_test=True, peer_uid=self.owner)["report"]
        self.root = self.write_root(env)
        out = self.offline()
        self.assertEqual(out["headline"], "closing_test_not_run")
        self.refused_after(lambda rec: rec.update(headline="PASS"), "headline")
        self.forge_report(lambda rec: rec.update(headline="closing_test_not_run"))         # restore
        self.refused_after(lambda rec: rec["closing_test"].update(reason="anything"), "closing_test")
        self.forge_report(lambda rec: rec["closing_test"].update(reason="model_files_unavailable"))
        self.refused_after(lambda rec: rec.update(closing_test=None), "ledgers.c")
        self.forge_report(lambda rec: rec.update(closing_test={"run": False, "skipped_by": "person",
                                                               "reason": "model_files_unavailable"}))
        self.assertEqual(self.offline()["headline"], "closing_test_not_run")

    def test_round_check_on_a_set_that_cannot_bid_is_not_held_and_verifies(self) -> None:   # R7
        """The keeper tests no regression set whose ledger cannot bid (the round is not held, nothing is spent); the
        round path keeps a reserve (`admit_round`), so admission is lifted here to drain the set's ledger."""
        from gatedtrain.ainative.keeper import state as state_mod
        from test_an_campaign_regression import HOLD, REGRESS

        real = state_mod.admit_round
        state_mod.admit_round = lambda **kw: []
        self.addCleanup(setattr, state_mod, "admit_round", real)
        self.campaign(prefixes=("q",), max_rounds=8, max_fails=8)
        n = 0
        while ai.can_bid(self.st._wealth(self.st._attempts(self.r_ids["q"]))):
            n += 1
            cand = self.candidate(q=REGRESS)
            self.assertIs(self.submit(n, self.model0, cand)[1], True)
            self.assertEqual(self.check(n, cand), {"held": False})
        tested = len(self.r_attempts("q"))
        cand = self.candidate(q=HOLD)
        self.assertIs(self.submit(n + 1, self.model0, cand)[1], True)
        self.assertEqual(self.check(n + 1, cand), {"held": False})                 # cannot bid: not held
        self.assertEqual(len(self.r_attempts("q")), tested)                         # nothing spent
        env = self.close()
        rep = self.report(env)
        self.assertEqual(rep["rounds"][-1]["regression"], [{"name": "math", "tested": False}])
        self.root = self.write_root(env)
        out = self.offline()
        self.assertEqual((out["headline"], out["rounds"]), ("no_gain_found", n + 1))

    def test_not_closed_campaign_refused(self) -> None:
        self.run_campaign()
        os.unlink(self.root / "report.json")
        p = self.refused()
        self.assertEqual((p.rule, p.field), ("AN-37", "report.json"))


@skip_unless_linux
class RoundProjectsVerifyTest(KeeperProject, unittest.TestCase):
    """A waived campaign with one accepted round run through the stage machine, closed by `CampaignTrust`."""

    def setUp(self) -> None:
        self.start()
        inject_file_pack(self)
        start = self.tmp / "models" / "start"
        start.mkdir(parents=True)
        files = []
        for name in ("model.safetensors", "config.json"):
            (start / name).write_bytes(f"start:{name}".encode())
            files.append({"path": str(start / name), "sha256": sha256_bytes(f"start:{name}".encode())})
        _FilesBase.start = files
        _FilesTrain.where = self.tmp / "models"
        self.addCleanup(setattr, _FilesBase, "start", [])
        self.addCleanup(setattr, _FilesTrain, "where", None)
        self.start_files = files

    def run_campaign(self) -> Path:
        root = self.tmp / "campaign"
        trust = CampaignTrust.bind(root, self.kp.socket)
        trust.open(TOY, claim={"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                               "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
                   caps={"max_rounds": 3, "max_consecutive_fails": 2}, gpu_hours=4.0,
                   start_files=[{"name": os.path.basename(f["path"]), "sha256": f["sha256"]}
                                for f in self.start_files],
                   accept_inconclusive=True, no_regression_guard=True)
        trust.confirm(confirmation_sentence(trust.confirmation_plan()))
        trust.approve_round(1, approval_sentence(trust.campaign_id, trust.round_plan()))
        proj = self.make("campaign/round1")                   # round projects live inside the campaign directory
        trust.round_open(driver_project_id(proj), project=proj.root)
        for ref in STAGES:
            self.go(proj, ref)
        self.proj = proj
        final, base = self.read(proj, "train", "model"), self.read(proj, "choose_task_and_base", "base")
        time.sleep(1.1)                       # the report is signed in a later second than the round result
        report = trust.close(arm(final), arm(base))
        self.assertEqual(report["record"]["headline"], "PASS")
        return root

    def fp(self) -> str:
        return signing.fingerprint(self.public())

    def test_verify_accepts_clean_campaign(self) -> None:
        root = self.run_campaign()
        held = {signing.envelope_sha256(e) for e in self.kp.client.call("campaign_records", CID_OF(root), {})}
        self.assertEqual({signing.envelope_sha256(e) for e in lines_of(root / "records.jsonl")}, held)
        out = verify_campaign(root, keeper=None, fingerprint=self.fp())
        self.assertEqual(out["projects_verified"], [1])
        self.assertEqual(out["projects_not_found"], [])
        self.assertEqual(out["regression_guard"], "waived")
        code, doc = cli_json("campaign", "verify", str(root), "--fingerprint", self.fp())
        self.assertEqual((code, doc["problems"]), (1, []), doc)          # the same-user test keeper's report
        self.assertEqual(doc["warnings"], [CAMPAIGN_OFFLINE_LIMIT, OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT,
                                           OWNER_RUN_REPORT, texts.REGRESSION_WAIVED, texts.MODE_STATED_NOTE,
                                           f"round 1 project: {SAME_USER_RECORDS}"])     # the round's own warning
        self.assertEqual(doc["data"]["round_warnings"], [{"round": 1, "warnings": [SAME_USER_RECORDS]}])
        self.assertEqual((doc["data"]["keeper_mode"], doc["data"]["mode_sources"]["round_projects"]),
                         ("same_user", ["same_user"]))
        self.assertNotIn("accepted_weaker_mode", doc["data"])
        # D3: the reader's own decision accepts exactly this same-user result, every round project verified
        code, doc = cli_json("campaign", "verify", str(root), "--fingerprint", self.fp(), "--accept-mode", "same-user")
        self.assertEqual((code, doc["ok"], doc["data"]["accepted_weaker_mode"]), (0, True, True), doc)
        self.assertIn(OWNER_RUN_REPORT, doc["warnings"])                 # the mode warning stays
        code, doc = cli_json("campaign", "verify", str(root), "--keeper", str(self.kp.socket),
                             "--accept-mode", "same-user")
        self.assertEqual((code, doc["data"]["accepted_weaker_mode"], doc["data"]["mode_basis"]),
                         (0, True, "kernel_attestation"), doc)
        self.assertIn(SAME_USER_KEEPER, doc["warnings"])
        # the round project's round result must be the campaign's: an edited one is refused
        path = self.proj.root / "stages/report/report.json"
        path.write_bytes(canonical_json({**json.loads(path.read_bytes()), "accepted": False}))
        code, doc = cli_json("campaign", "verify", str(root), "--fingerprint", self.fp())
        self.assertEqual(code, 3)
        self.assertEqual(doc["problems"][0]["rule"], "AN-14")

    def test_project_round_result_must_be_the_campaigns_latest(self) -> None:
        """K11's own cross-check: the project holds its round result, which `verify_project` accepts, but the
        campaign's records hold a later keeper-signed round result of the same round (same numbers)."""
        root = self.run_campaign()
        key = signing.load_private_key(self.kp.state / KEY_FILE)
        records = lines_of(root / "records.jsonl")
        mine = [e for e in records if e["kind"] == "round_result"][-1]
        rep = json.loads((root / "report.json").read_bytes())["record"]
        self.assertGreater(rep["utc"], mine["record"]["utc"])
        later = signing.sign(key, "round_result", {**mine["record"], "utc": rep["utc"]})
        write_lines(root / "records.jsonl", records + [later])
        verify_project(self.proj.root, keeper=None, fingerprint=self.fp())     # the project alone is consistent
        with self.assertRaises(Refused) as cm:
            verify_campaign(root, keeper=None, fingerprint=self.fp())
        p = cm.exception.problems[0]
        self.assertEqual((p.rule, p.field), ("AN-14", "round 1 project"))
        self.assertIn("latest round result", p.message)

    def test_project_hints_are_never_trusted(self) -> None:
        root = self.run_campaign()
        pid = driver_project_id(self.proj)
        outside = self.tmp / "round1-outside"                 # the real round project, moved out of the root
        shutil.move(str(self.proj.root), str(outside))
        (root / "link").symlink_to(outside)                   # a link below the root leading out of it
        locked = root / "locked"
        locked.mkdir()
        os.chmod(locked, 0)
        self.addCleanup(os.chmod, locked, 0o700)
        for hint in (str(outside), "../round1-outside", "link", str(root / "link"), "relative/nowhere"):
            (root / "projects.json").write_bytes(canonical_json({"schema": PROJECTS_SCHEMA, "schema_version": 1,
                                                                 "projects": {pid: hint}}))
            out = verify_campaign(root, keeper=None, fingerprint=self.fp())
            self.assertEqual((out["projects_verified"], out["projects_not_found"]), ([], [1]), hint)
            self.assertFalse(campaign_exit_ok(out))
        (root / "projects.json").write_bytes(b"not json")
        code, doc = cli_json("campaign", "verify", str(root), "--fingerprint", self.fp())
        self.assertEqual((code, doc["problems"]), (1, []))
        self.assertTrue(any(w.startswith(ROUND_PROJECT_NOT_FOUND) for w in doc["warnings"]))
        shutil.move(str(outside), str(root / "round1"))      # back inside the root: found again by its hint
        (root / "projects.json").write_bytes(canonical_json({"schema": PROJECTS_SCHEMA, "schema_version": 1,
                                                             "projects": {pid: "round1"}}))
        self.assertEqual(verify_campaign(root, keeper=None, fingerprint=self.fp())["projects_verified"], [1])

    def test_root_under_a_symlinked_parent_finds_its_projects(self) -> None:
        root = self.run_campaign()
        via = self.tmp.parent / f"{self.tmp.name}-via"
        via.symlink_to(self.tmp)                              # like macOS /tmp -> /private/tmp
        self.addCleanup(os.unlink, via)
        out = verify_campaign(via / root.name, keeper=None, fingerprint=self.fp())
        self.assertEqual((out["projects_verified"], out["projects_not_found"]), ([1], []))
        (root / "projects.json").unlink()                     # found by the scan of the root alone
        out = verify_campaign(via / root.name, keeper=None, fingerprint=self.fp())
        self.assertEqual(out["projects_verified"], [1])

    def test_same_user_keeper_is_consistency_only(self) -> None:
        root = self.run_campaign()
        out = verify_campaign(root, keeper=self.kp.socket, fingerprint=None)
        self.assertEqual((out["anchor"], out["same_user"]), ("keeper", True))   # the test keeper is the owner's uid
        code, doc = cli_json("campaign", "verify", str(root), "--keeper", str(self.kp.socket))
        self.assertEqual(code, 1)
        self.assertFalse(doc["ok"])
        self.assertIn(SAME_USER_KEEPER, doc["warnings"])

    def test_offline_limit_stated(self) -> None:
        root = self.run_campaign()
        code, doc = cli_json("campaign", "verify", str(root))
        self.assertEqual(code, 1)
        self.assertIn(CONSISTENCY_ONLY, doc["warnings"])
        self.assertIn(CAMPAIGN_OFFLINE_LIMIT, doc["warnings"])

    def test_campaign_files_are_private(self) -> None:
        root = self.run_campaign()
        self.assertEqual(stat.S_IMODE(os.stat(root).st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(os.stat(root / "records.jsonl").st_mode), 0o600)


def CID_OF(root: Path) -> str:                                        # noqa: N802
    return json.loads((root / "campaign.json").read_bytes())["campaign_id"]


if __name__ == "__main__":
    unittest.main()
