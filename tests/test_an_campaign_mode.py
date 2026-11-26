"""AN-27, AN-28 for campaigns: every campaign operation states the keeper mode it observed for its own peer, and a
campaign records it like a project (owner decisions D2-D4 of the 0.8.0 merge; tests/README.md section 16).

`KeeperModeTest` runs a campaign in this process (`test_an_campaign_close.Close`) on a separate-user `KeeperState`:
the owner uid it serves is not the test user's, so a call that names no peer, or the owner as its peer, is served in
separate-user mode, and a peer with the keeper's own uid (the test user, `WEAK`) is served in same-user mode, as the
server sees an agent that runs as the keeper's user. Uids are derived from the running process.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from _keeper import skip_unless_linux, write_host_tree

import test_an_campaign_verify as tv
from test_an_campaign_close import Close
from test_an_campaign_enrol import approval_sentence
from test_an_campaign_ops import CID
from test_an_campaign_regression import HOLD
from test_an_keeper_attempts import arm
from test_an_keeper_intake import intake_args, project_id
from gatedtrain.ainative.keeper import modes, rootful, server, texts
from gatedtrain.ainative.keeper import state as state_mod
from gatedtrain.canonical import canonical_json
from gatedtrain.ainative.verify_campaign import (campaign_accepted_weaker, campaign_exit_ok, campaign_warnings,
                                                 verify_campaign)
from gatedtrain.ainative import verify_campaign as vc
from gatedtrain.errors import Refused

KEEPER = os.getuid()
OWNER = KEEPER + 1               # the user the keeper serves: any uid that is not the keeper's
STRONG = OWNER                   # a peer that is not the keeper's own uid
WEAK = KEEPER                    # a peer with the keeper's own uid: same-user mode for that connection


class SeparateUserCampaign(Close):
    OWNER = OWNER

    def set_modes(self, sealed_id: str) -> list[str]:
        return [m["mode"] for m in self.st.modes_seen(sealed_id)]

    def campaign_modes(self) -> list[str]:
        return [m["mode"] for m in self.st.campaign_modes_seen(CID)]

    def sets(self) -> list[str]:
        return self.all_sets()

    def every_set_modes(self) -> dict[str, list[str]]:
        return {s: self.set_modes(s) for s in self.sets()}

    def claims(self, sealed_id: str) -> list[dict]:
        return [a["claim"]["record"] for a in self.set_attempts(sealed_id)]


@skip_unless_linux
class KeeperModeTest(SeparateUserCampaign, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def test_the_campaign_and_each_of_its_sets_record_the_observed_mode(self) -> None:
        self.campaign()
        self.assertEqual(self.campaign_modes(), ["separate_user"])
        self.assertEqual(set(map(tuple, self.every_set_modes().values())), {("separate_user",)})
        entry = self.st.campaign_modes_seen(CID)[0]
        self.assertEqual(set(entry), {"mode", "first_utc", "fingerprint"})
        stored = json.loads((self.dir / "campaigns" / CID.removeprefix("sha256:") / "mode_seen.json").read_bytes())
        self.assertEqual((stored["schema"], stored["campaign_id"]), ("gatedtrain.keeper.mode_seen", CID))
        pid = project_id("round-1")
        self.st.open_project(pid)
        self.st.campaign_approve_round(CID, 1, approval_sentence(self.st.campaign_round_plan(CID)), STRONG)
        self.st.campaign_round_open(CID, pid, peer_uid=WEAK)            # an agent with the keeper's uid opens it
        self.assertEqual(self.campaign_modes(), ["separate_user", "same_user"])
        for sealed_id, seen in self.every_set_modes().items():          # S, C and every R: a set only gets weaker
            self.assertEqual(seen, ["separate_user", "same_user"], sealed_id)
        status = self.st.campaign_status(CID, peer_uid=STRONG)
        self.assertEqual((status["keeper_mode"], status["modes_seen"]), ("same_user", ["separate_user", "same_user"]))

    def test_a_campaign_op_never_states_the_previous_ops_mode(self) -> None:
        """A strong op on another project leaves the keeper's per-op mode at separate-user; the regression check that
        follows comes from a same-user peer, and its claims on R state same-user (no stale peer)."""
        self.campaign()
        cand = self.candidate(**{p: HOLD for p in self.prefixes})
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        self.st.sealed_summary(pid, STRONG)
        self.st.campaign_check_regression(CID, 1, arm(self.model0), arm(cand), peer_uid=WEAK)
        for prefix in self.prefixes:
            (att,) = self.r_attempts(prefix)
            self.assertEqual(att["claim"]["record"]["keeper_mode"], "same_user", prefix)
            self.assertIn("same_user", self.set_modes(self.r_ids[prefix]))
        self.assertIn("same_user", self.campaign_modes())

    def test_closing_claims_carry_the_mode_of_the_close(self) -> None:
        self.campaign()
        self.accepted_round(1)
        self.assertEqual({c["keeper_mode"] for s in self.sets() for c in self.claims(s)}, {"separate_user"})
        self.st.campaign_close(CID, peer_uid=WEAK)
        (c_claim,) = self.claims(self.c_id())
        self.assertEqual(c_claim["keeper_mode"], "same_user")
        for prefix in self.prefixes:
            self.assertEqual(self.r_attempts(prefix)[-1]["claim"]["record"]["keeper_mode"], "same_user")

    def test_the_open_signs_its_mode_and_requirement(self) -> None:
        self.campaign()
        (opened,) = [e["record"] for e in self.st.campaign_records(CID) if e["kind"] == "campaign_open"]
        self.assertEqual((opened["keeper_mode"], opened["require_keeper_mode"]), ("separate_user", "any"))
        self.assertNotIn("keeper_mode", self.st.campaigns.get(CID))    # the document keeps no stale mode

    def test_a_refused_op_records_no_mode(self) -> None:
        self.campaign()
        before = (self.campaign_modes(), self.every_set_modes())
        plan = self.st.campaign_round_plan(CID)
        p = self.refused(self.st.campaign_approve_round, CID, 1, approval_sentence(plan), WEAK)   # not the owner
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))
        p = self.refused(self.st.campaign_round_open, CID, project_id("never-opened"), peer_uid=WEAK)
        self.assertEqual((self.campaign_modes(), self.every_set_modes()), before)

    def test_the_server_passes_each_connections_peer_to_campaign_ops(self) -> None:
        self.campaign()
        tmp = Path(tempfile.mkdtemp(prefix="gk-cm-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        view = rootful.HostView(root=write_host_tree(tmp / "host", owner_uid=OWNER), root_uid=os.getuid())
        keeper = server.Keeper(self.st.dir, OWNER, key=self.st.key, state=self.st, host_view=view)
        line = canonical_json({"op": "campaign_status", "project": CID, "args": {}})
        self.assertEqual(keeper.handle(line, WEAK)["result"]["keeper_mode"], "same_user")    # stated, not recorded
        self.assertEqual(self.campaign_modes(), ["separate_user"])
        pid = project_id("round-1")
        self.st.open_project(pid)
        self.st.campaign_approve_round(CID, 1, approval_sentence(self.st.campaign_round_plan(CID)), STRONG)
        line = canonical_json({"op": "campaign_round_open", "project": CID, "args": {"project_id": pid}})
        self.assertTrue(keeper.handle(line, WEAK)["ok"])
        self.assertEqual(self.campaign_modes(), ["separate_user", "same_user"])
        hello = keeper.handle(canonical_json({"op": "hello", "project": CID, "args": {}}), STRONG)["result"]
        self.assertEqual((hello["keeper_mode"], hello["modes_seen"], hello["same_user"]),
                         ("same_user", ["separate_user", "same_user"], True))

    def test_hello_for_a_campaign_states_rootful_access_recorded_on_any_of_its_sets(self) -> None:   # AN-21
        self.campaign()
        tmp = Path(tempfile.mkdtemp(prefix="gk-cm-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        view = rootful.HostView(root=write_host_tree(tmp / "host", owner_uid=OWNER), root_uid=os.getuid())
        keeper = server.Keeper(self.st.dir, OWNER, key=self.st.key, state=self.st, host_view=view)
        line = canonical_json({"op": "hello", "project": CID, "args": {}})
        hello = keeper.handle(line, STRONG)["result"]
        self.assertEqual((hello["owner_has_root_docker"], hello["sealed_guarantee"]), (False, texts.KEEPER_GUARANTEE))
        self.st.record_root_docker(["a check while the campaign's sets were in use"])
        hello = keeper.handle(line, STRONG)["result"]                  # the detection is clean now, the record stays
        self.assertEqual((hello["owner_has_root_docker"], hello["sealed_guarantee"]),
                         (True, texts.KEEPER_ROOT_DOCKER_GUARANTEE))
        self.assertIn("a check while the campaign's sets were in use", hello["root_docker_reasons"][0])


@skip_unless_linux
class CampaignReportModeTest(SeparateUserCampaign, unittest.TestCase):
    """D2, report side: the signed campaign report states the mode of the close (`keeper_mode`, `modes_seen`,
    `require_keeper_mode`), its guarantee text is the one of that mode, and a same-user headline carries the
    qualifier the 0.7 project reports use (`HEADLINE_SUFFIX_SAME_USER`)."""

    def setUp(self) -> None:
        self.setUp_campaign()

    def closed_report(self, peer: int | None = None, require: str | None = None) -> dict:
        self.campaign(require=require)
        cand = self.accepted_round(1)
        return self.report(self.st.campaign_close(CID, arm(cand), arm(self.model0), peer_uid=peer)["report"])

    def test_a_separate_user_close_states_its_mode(self) -> None:
        rep = self.closed_report()
        self.assertEqual(rep["schema_version"], 2)
        self.assertEqual((rep["headline"], rep["keeper_mode"], rep["require_keeper_mode"]),
                         ("PASS", "separate_user", "any"))
        self.assertEqual([m["mode"] for m in rep["modes_seen"]], ["separate_user"])
        self.assertEqual(set(rep["modes_seen"][0]), {"mode", "first_utc"})
        self.assertEqual(rep["sealed_guarantee"], texts.KEEPER_GUARANTEE)
        self.assertEqual(rep["summary"], [texts.HEADLINE_TEXTS["PASS"]])

    def test_a_same_user_close_states_same_user_and_qualifies_the_headline(self) -> None:
        rep = self.closed_report(peer=WEAK)
        self.assertEqual((rep["headline"], rep["keeper_mode"]), ("PASS", "same_user"))
        self.assertEqual([m["mode"] for m in rep["modes_seen"]], ["separate_user", "same_user"])
        self.assertEqual(rep["sealed_guarantee"], texts.KEEPER_OWNER_RUN_GUARANTEE)
        self.assertEqual(rep["known_limits"][0], {"id": "sealed_guarantee", "text": texts.KEEPER_OWNER_RUN_GUARANTEE})
        self.assertEqual(rep["summary"], [texts.HEADLINE_TEXTS["PASS"] + texts.HEADLINE_SUFFIX_SAME_USER])

    def test_a_round_project_op_in_same_user_mode_weakens_the_report(self) -> None:
        """S's own record counts: a round project's op from a same-user peer (recorded on S only) makes the
        campaign report same-user, though the close itself came from a strong peer."""
        self.campaign()
        cand = self.accepted_round(1)
        (pid,) = [r["project_id"] for r in self.st.campaigns.rounds(CID)]
        self.st.sealed_summary(pid, WEAK)
        rep = self.report(self.st.campaign_close(CID, arm(cand), arm(self.model0), peer_uid=STRONG)["report"])
        self.assertEqual((rep["keeper_mode"], rep["sealed_guarantee"]),
                         ("same_user", texts.KEEPER_OWNER_RUN_GUARANTEE))

    def test_the_policy_is_in_the_report(self) -> None:
        self.assertEqual(self.closed_report(require="separate_user")["require_keeper_mode"], "separate_user")


@skip_unless_linux
class SameUserCampaignReportTest(Close, unittest.TestCase):
    """A keeper that serves its own uid (the default fixture: a test or development setup) states same-user."""

    def setUp(self) -> None:
        self.setUp_campaign()

    def test_a_same_user_keeper_states_same_user(self) -> None:
        self.campaign()
        cand = self.accepted_round(1)
        rep = self.report(self.st.campaign_close(CID, arm(cand), arm(self.model0))["report"])
        self.assertEqual((rep["keeper_mode"], rep["sealed_guarantee"]),
                         ("same_user", texts.KEEPER_OWNER_RUN_GUARANTEE))
        self.assertTrue(rep["summary"][-1].endswith(texts.HEADLINE_SUFFIX_SAME_USER))


OTHER_UID, STRONG_HELLO, keeper_claims = tv.OTHER_UID, tv.STRONG_HELLO, tv.keeper_claims


@skip_unless_linux
class CampaignVerifyModeTest(SeparateUserCampaign, unittest.TestCase):
    """D3: `campaign verify` states the mode as `verify` does: the anchor takes the kernel's attestation (AN-29), the
    signed report's mode is checked against its text and the signed claims (AN-14), the campaign's policy holds
    (AN-28) and `--accept-mode same-user` accepts exactly a same-user result."""

    write_root = tv.InProcessVerifyTest.write_root
    fp = tv.InProcessVerifyTest.fp
    offline = tv.InProcessVerifyTest.offline
    forge_report = tv.InProcessVerifyTest.forge_report
    resign = tv.InProcessVerifyTest.resign
    resign_records = tv.InProcessVerifyTest.resign_records

    def setUp(self) -> None:
        self.setUp_campaign()

    def closed_root(self, peer: int | None = None) -> Path:
        self.campaign()
        cand = self.accepted_round(1)
        env = self.st.campaign_close(CID, arm(cand), arm(self.model0), peer_uid=peer)["report"]
        self.root = self.write_root(env)
        return self.root

    def refused_rule(self, fn=None, **kw) -> Refused:
        with self.assertRaises(Refused) as cm:
            (fn or self.offline)(**kw)
        return cm.exception.problems[0]

    def test_the_anchor_takes_the_kernels_attestation(self) -> None:               # AN-29
        self.closed_root()
        with tv.serving(self.st, same_user=False) as sock, keeper_claims(OTHER_UID, **STRONG_HELLO):
            out = verify_campaign(self.root, keeper=sock, fingerprint=None)
        self.assertEqual((out["anchor"], out["same_user"], out["effective_mode"], out["keeper_mode"],
                          out["mode_basis"]), ("keeper", False, "separate_user", "separate_user", "kernel_attestation"))
        self.assertEqual({k: out["mode_sources"][k] for k in ("keeper_claim", "kernel_attestation", "report")},
                         {"keeper_claim": "separate_user", "kernel_attestation": "separate_user",
                          "report": ["separate_user"]})
        self.assertEqual(set(out["receipt_modes"]), {"separate_user"})
        self.assertEqual((out["require_keeper_mode"], out["mode_unknown"]), ("any", False))
        self.assertTrue(campaign_exit_ok({**out, "projects_not_found": []}))
        self.assertNotIn(texts.MODE_STATED_NOTE, campaign_warnings(out))

    def test_exit_0_needs_a_separate_user_effective_mode(self) -> None:              # AN-27
        """A result whose only same-user source is a round project's own evidence (`mode_sources.round_projects`,
        hence `effective_mode`), or whose mode is unknown, never exits 0 without `--accept-mode`."""
        self.closed_root()
        with tv.serving(self.st, same_user=False) as sock, keeper_claims(OTHER_UID, **STRONG_HELLO):
            out = {**verify_campaign(self.root, keeper=sock, fingerprint=None), "projects_not_found": []}
        self.assertTrue(campaign_exit_ok(out))
        weak = {**out, "effective_mode": "same_user", "keeper_mode": "same_user",
                "mode_sources": {**out["mode_sources"], "round_projects": ["same_user"]}}
        self.assertFalse(campaign_exit_ok(weak))
        self.assertFalse(campaign_exit_ok({**out, "effective_mode": None, "keeper_mode": None}))

    def test_the_campaign_directory_writer_counts_as_the_readers_own_account(self) -> None:   # AN-29
        """A reader under a third account (its euid injected) and a listener of the uid that wrote the campaign
        directory: that writer is not separate from the records, so its separate-user claim is refused."""
        self.closed_root()
        writer = os.lstat(self.root).st_uid
        with tv.serving(self.st, same_user=False) as sock, keeper_claims(writer, **STRONG_HELLO), \
                mock.patch("os.geteuid", return_value=writer + 7):
            p = self.refused_rule(verify_campaign, root=self.root, keeper=sock, fingerprint=None)
        self.assertEqual(p.rule, modes.RULE_ATTESTATION)

    def round_project(self, **fake) -> dict:
        """`verify_campaign` of the closed campaign with round 1's project found and verified as `fake` says (its own
        `verify` result)."""
        rep = json.loads((self.root / "report.json").read_bytes())["record"]
        pid = rep["rounds"][0]["project_id"]
        out = {"fingerprint": self.fp(), "report_guarantees": [], "checked": 0, "same_user": None,
               "mode_unknown": False, "receipt_modes": [], "effective_mode": "separate_user",
               "require_keeper_mode": "any", **fake}
        with mock.patch.object(vc, "_project_dirs", lambda root: {pid: self.root / "round1"}), \
                mock.patch.object(vc, "verify_project", lambda path, **kw: dict(out)), \
                mock.patch.object(vc, "_round_result_file", lambda path: None):
            return self.offline()

    def test_a_round_projects_own_mode_counts_in_the_effective_mode(self) -> None:
        self.closed_root()
        self.assertEqual(self.round_project()["effective_mode"], "separate_user")
        out = self.round_project(effective_mode="same_user")             # the only same-user source
        self.assertEqual((out["effective_mode"], out["mode_sources"]["round_projects"]),
                         ("same_user", ["same_user"]))
        self.assertFalse(campaign_exit_ok(out))

    def test_a_round_projects_own_policy_holds_at_campaign_level(self) -> None:       # AN-28
        self.closed_root()
        with self.assertRaises(Refused) as cm:
            self.round_project(effective_mode="same_user", require_keeper_mode="separate_user")
        p = cm.exception.problems[0]
        self.assertEqual(p.rule, modes.RULE_POLICY)
        self.assertIn("a round project's registration requires", p.message)

    def test_a_separate_user_claim_from_the_readers_own_uid_is_refused(self) -> None:   # AN-29
        self.closed_root()
        with tv.serving(self.st, same_user=False) as sock, keeper_claims(os.geteuid(), **STRONG_HELLO):
            p = self.refused_rule(verify_campaign, root=self.root, keeper=sock, fingerprint=None)
        self.assertEqual(p.rule, modes.RULE_ATTESTATION)

    def test_the_test_keeper_is_same_user_and_never_an_anchor(self) -> None:
        self.closed_root()
        with tv.serving(self.st, same_user=False) as sock:          # the peer has the keeper's own uid
            out = verify_campaign(self.root, keeper=sock, fingerprint=None)
        self.assertEqual((out["same_user"], out["effective_mode"]), (True, "same_user"))
        self.assertIn(tv.SAME_USER_KEEPER, campaign_warnings(out))
        self.assertFalse(campaign_exit_ok({**out, "projects_not_found": []}))

    def test_offline_the_mode_is_as_stated_by_the_key_holder(self) -> None:          # AN-27
        self.closed_root()
        out = self.offline()
        self.assertEqual((out["effective_mode"], out["mode_basis"]), ("separate_user", "signed_records"))
        self.assertIn(texts.MODE_STATED_NOTE, campaign_warnings(out))

    def test_a_report_whose_mode_contradicts_its_text_or_claims_is_refused(self) -> None:   # AN-14
        self.closed_root()
        cases = {
            "contradicts the guarantee text": lambda rec: rec.update(keeper_mode="same_user"),
            "not one of": lambda rec: rec.update(keeper_mode="banana"),
            "require_keeper_mode": lambda rec: rec.update(require_keeper_mode="separate_user"),
            "qualifier": lambda rec: rec.update(summary=[rec["summary"][0] + texts.HEADLINE_SUFFIX_SAME_USER]),
        }
        saved = {name: (self.root / name).read_bytes() for name in ("report.json", "records.jsonl")}
        for words, edit in cases.items():
            with self.subTest(words):
                self.forge_report(edit)
                p = self.refused_rule()
                self.assertEqual(p.rule, "AN-14", p)
                self.assertIn(words, f"{p.field} {p.message}")
                for name, raw in saved.items():
                    (self.root / name).write_bytes(raw)
        self.offline()

    def test_a_report_stronger_than_its_claims_is_refused(self) -> None:             # AN-14
        self.closed_root(peer=WEAK)                                  # the closing claims state same-user
        self.assertEqual(self.offline()["effective_mode"], "same_user")

        def strong(rec: dict) -> None:
            rec.update(keeper_mode="separate_user", sealed_guarantee=texts.KEEPER_GUARANTEE,
                       modes_seen=[m for m in rec["modes_seen"] if m["mode"] == "separate_user"],
                       summary=[texts.HEADLINE_TEXTS["PASS"]])
            rec["known_limits"][0]["text"] = texts.KEEPER_GUARANTEE
        self.forge_report(strong)
        p = self.refused_rule()
        self.assertEqual(p.rule, "AN-14", p)
        self.assertIn("receipt", p.message)

    def test_the_campaigns_requirement_refuses_a_same_user_result_whatever_the_option(self) -> None:   # AN-28
        self.closed_root(peer=WEAK)
        self.resign_records(lambda e: e["kind"] == "campaign_open", require_keeper_mode="separate_user")
        self.forge_report(lambda rec: rec.update(require_keeper_mode="separate_user"))
        p = self.refused_rule()
        self.assertEqual(p.rule, modes.RULE_POLICY)
        self.assertIn("the campaign requires", p.message)                  # the campaign's policy, named as such
        self.assertNotIn("registration", p.message)
        for extra in ([], ["--accept-mode", "same-user"]):
            code, doc = tv.cli_json("campaign", "verify", str(self.root), "--fingerprint", self.fp(), *extra)
            self.assertEqual((code, doc["problems"][0]["rule"]), (3, modes.RULE_POLICY), doc)

    def test_accept_mode_same_user_accepts_exactly_a_same_user_result(self) -> None:
        self.closed_root(peer=WEAK)
        out = {**self.offline(), "projects_not_found": []}
        self.assertFalse(campaign_exit_ok(out))
        self.assertTrue(campaign_accepted_weaker(out, "same-user"))
        self.assertFalse(campaign_accepted_weaker(out, None))
        self.assertFalse(campaign_accepted_weaker({**out, "projects_not_found": [1]}, "same-user"))
        self.assertFalse(campaign_accepted_weaker({**out, "report_guarantees": [texts.KEEPER_ROOT_DOCKER_GUARANTEE]},
                                                  "same-user"))
        code, doc = tv.cli_json("campaign", "verify", str(self.root), "--fingerprint", self.fp(),
                                "--accept-mode", "same-user")
        self.assertEqual((code, doc["data"].get("accepted_weaker_mode")), (1, None), doc)   # rounds not found here
        self.assertEqual(doc["data"]["keeper_mode"], "same_user")
        code, doc = tv.cli_json("campaign", "verify", str(self.root), "--accept-mode", "separate-user")
        self.assertEqual(code, 2)                                      # no such value, as for `verify`

    def test_only_a_version_2_report_is_read(self) -> None:
        """Version 1 (the unreleased reports from before keeper modes, which state no mode) is not read: such a report
        also fails the decoding check, and no released keeper wrote one."""
        self.closed_root()
        self.assertEqual(state_mod.CAMPAIGN_REPORT_VERSIONS, (2,))

        def v1(rec: dict) -> None:
            rec["schema_version"] = 1
            for k in ("keeper_mode", "modes_seen", "require_keeper_mode"):
                del rec[k]
        for edit in (v1, lambda rec: rec.update(schema_version=3)):
            self.forge_report(edit)
            p = self.refused_rule()
            self.assertEqual((p.rule, p.field), ("AN-14", "report.json"))
            self.assertIn("version", p.message)


@skip_unless_linux
class CampaignPolicyTest(SeparateUserCampaign, unittest.TestCase):
    """AN-28: `require_keeper_mode: separate_user`, fixed and signed at the open, holds for every op on the
    campaign's sets, its round projects' included."""

    def setUp(self) -> None:
        self.setUp_campaign()

    def test_a_same_user_peer_cannot_open_a_campaign_that_requires_separate_user(self) -> None:
        for require, peer in (("banana", STRONG), ("separate_user", WEAK)):
            with self.subTest(require=require):
                p = self.refused(self.open_args_call, require, peer)
                self.assertEqual(p.rule, modes.RULE_POLICY)
                self.assertFalse((self.dir / "campaigns").exists() and any((self.dir / "campaigns").iterdir()))
                self.assertFalse((self.dir / "intakes").exists() and any((self.dir / "intakes").iterdir()))
        self.campaign(require="separate_user")
        (opened,) = [e["record"] for e in self.st.campaign_records(CID) if e["kind"] == "campaign_open"]
        self.assertEqual(opened["require_keeper_mode"], "separate_user")
        self.assertEqual(self.st.campaigns.get(CID)["require_keeper_mode"], "separate_user")

    def open_args_call(self, require: str, peer: int) -> None:
        from test_an_campaign_regression import TOY
        from gatedtrain.canonical import sha256_bytes

        self.st.campaign_open(CID, TOY, sha256_bytes(TOY), claim={
            "scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better", "round_margin": 0.05,
            "closing_margin": 0.0}, caps={"max_rounds": 3, "max_consecutive_fails": 2}, gpu_hours=4.0,
            start_files=[{"name": "model.safetensors", "sha256": "sha256:" + "1" * 64}], accept_inconclusive=True,
            require_keeper_mode=require, peer_uid=peer)

    def test_the_requirement_refuses_a_same_user_peer_before_anything_is_recorded(self) -> None:
        self.campaign(require="separate_user")
        before = (self.campaign_modes(), self.every_set_modes())
        pid = project_id("round-1")
        self.st.open_project(pid)
        self.st.campaign_approve_round(CID, 1, approval_sentence(self.st.campaign_round_plan(CID)), STRONG)
        p = self.refused(self.st.campaign_round_open, CID, pid, peer_uid=WEAK)
        self.assertEqual((p.rule, p.field), (modes.RULE_POLICY, "keeper_mode"))
        self.assertEqual((self.campaign_modes(), self.every_set_modes()), before)
        self.st.campaign_round_open(CID, pid, peer_uid=STRONG)
        a = intake_args(self.toy())
        p = self.refused(self.st.intake, pid, base64.b64decode(a["data_b64"]), a["data_sha256"],
                         peer_uid=WEAK)                                          # the round project too
        self.assertEqual(p.rule, modes.RULE_POLICY)
        self.assertIn(f"campaign {CID} requires", p.message)                # the policy is the campaign's

    def test_an_enrolled_round_project_signs_the_campaigns_requirement(self) -> None:
        self.campaign(require="separate_user")
        pid = self.round(1, self.model0)
        (reg,) = [e["record"] for e in self.st.records(pid) if e["kind"] == "registration"]
        self.assertEqual((reg["keeper_mode"], reg["require_keeper_mode"]), ("separate_user", "separate_user"))

    def test_another_requirement_at_a_repeated_open_is_refused(self) -> None:
        self.campaign(require="separate_user")
        p = self.refused(self.reopen)
        self.assertIn("other settings", p.message)

    def reopen(self) -> None:
        from test_an_campaign_regression import TOY
        from gatedtrain.canonical import sha256_bytes

        doc = self.st.campaigns.get(CID)
        self.st.campaign_open(CID, TOY, sha256_bytes(TOY), claim={k: doc["claim"][k] for k in (
            "scorer", "scorer_params", "direction", "round_margin", "closing_margin")}, caps=doc["caps"],
            gpu_hours=doc["gpu_hours"], start_files=[{"name": n, "sha256": s} for n, s in doc["start_files"]],
            accept_inconclusive=True)

    def toy(self) -> bytes:
        from test_an_campaign_regression import TOY
        return TOY


if __name__ == "__main__":
    unittest.main()
