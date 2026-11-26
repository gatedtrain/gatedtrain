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
from pathlib import Path

from _keeper import skip_unless_linux, write_host_tree

from test_an_campaign_close import Close
from test_an_campaign_enrol import approval_sentence
from test_an_campaign_ops import CID
from test_an_campaign_regression import HOLD, NAMES
from test_an_keeper_attempts import arm
from test_an_keeper_intake import intake_args, project_id
from gatedtrain.ainative import signing
from gatedtrain.ainative.keeper import modes, rootful, server, texts
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json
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
