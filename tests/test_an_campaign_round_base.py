"""The chain head of a round, addressed by the round's enrolled project (K15a, design section 5.2 change 3, 5.5).

- `campaign_round_base` (keeper op): an enrolled project's planned round of an open campaign -> `{round, files}`, the
  files the round's baseline must list (round 1: the start files; later: the last accepted round's candidate files);
  refused (AN-37) for a project that is not enrolled and for a round that is no longer planned. Read-only, and only
  what `campaign_status` already shows (file names and hashes).
- `KeeperTrust.chain_head()`: that list for the project's own round; the in-process trust backend refuses.
- The campaign root keeps `--start-model DIR` as a driver-side hint (`CampaignTrust.start_model_dir`); the bytes are
  checked by sha256 against the keeper's list, so the hint is data, not an anchor.

`RoundBaseStateTest` runs campaigns in this process with the helpers of `test_an_campaign_close`; the socket and
driver tests run a keeper process (`tests/_keeper.py`).
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path

from _keeper import KeeperProcess, skip_unless_linux

from test_an_campaign_cli import run
from test_an_campaign_close import Close
from test_an_campaign_enrol import approve, approve_in_process, files_of
from test_an_campaign_ops import CID, sentence_for
from test_an_campaign_regression import HOLD, TOY
from test_an_keeper_intake import project_id
from test_an_keeper_trust import KeeperProject
from gatedtrain.ainative import campaign_client
from gatedtrain.ainative.campaign_client import SETUP, CampaignTrust
from gatedtrain.ainative.keeper import protocol, server
from gatedtrain.ainative.keeper_trust import KeeperTrust
from gatedtrain.ainative.keeper_trust import project_id as driver_project_id
from gatedtrain.ainative.trust import InProcessTrust
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused


def as_files(pairs: list[list[str]]) -> list[dict]:
    return [{"name": name, "sha256": sha} for name, sha in pairs]


class RoundBaseStateTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def opened(self, n: int) -> str:
        """Round n opened for a new project (planned: nothing evaluated yet)."""
        pid = project_id(f"round-{n}")
        self.st.open_project(pid)
        approve_in_process(self.st, CID, n)
        self.st.campaign_round_open(CID, pid)
        return pid

    def test_round_1_is_based_on_the_start_files(self) -> None:
        self.campaign(prefixes=("q",))
        pid = self.opened(1)
        out = self.st.campaign_round_base(pid)
        self.assertEqual(out, {"round": 1, "files": as_files(files_of(self.model0))})
        self.assertEqual(out["files"], as_files(self.st.campaigns.get(CID)["start_files"]))

    def test_round_2_is_based_on_the_accepted_candidate(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.accepted_round()
        pid = self.opened(2)
        out = self.st.campaign_round_base(pid)
        self.assertEqual(out, {"round": 2, "files": as_files(files_of(cand))})
        self.assertNotEqual(out["files"], as_files(files_of(self.model0)))
        self.assertEqual(out["files"], as_files(self.status()["chain_head"]))

    def test_a_round_that_was_not_accepted_leaves_the_base(self) -> None:
        self.campaign(prefixes=("q",))
        self.assertIs(self.submit(1, self.model0, self.candidate(s_tokens=()))[1], False)
        pid = self.opened(2)
        self.assertEqual(self.st.campaign_round_base(pid)["files"], as_files(files_of(self.model0)))

    def test_a_project_that_is_not_enrolled_is_refused(self) -> None:
        self.campaign(prefixes=("q",))
        pid = project_id("standalone")
        self.st.open_project(pid)
        p = self.refused(self.st.campaign_round_base, pid)
        self.assertEqual((p.rule, p.field), ("AN-37", "project"))
        self.assertNotIn(CID, f"{p.message} {p.fix}")
        p = self.refused(self.st.campaign_round_base, project_id("never-opened"))
        self.assertEqual((p.rule, p.field), ("AN-12", "project"))

    def test_a_round_that_is_not_planned_is_refused(self) -> None:
        self.campaign(prefixes=("q",))
        pid, passed = self.submit(1, self.model0, self.candidate(q=HOLD))        # evaluated: no longer planned
        self.assertIs(passed, True)
        p = self.refused(self.st.campaign_round_base, pid)
        self.assertEqual((p.rule, p.field), ("AN-37", "round"))
        self.assertNotIn("pass", p.message.lower())                            # no status reason is shown

    def test_an_abandoned_round_and_a_closed_campaign_are_refused(self) -> None:
        self.campaign(prefixes=("q",))
        pid = self.opened(1)
        self.st.campaign_round_abandon(CID, 1)
        self.assertEqual(self.refused(self.st.campaign_round_base, pid).field, "round")
        pid2 = self.opened(2)
        self.close()
        self.assertEqual(self.refused(self.st.campaign_round_base, pid2).field, "round")

    def test_the_result_holds_no_sealed_or_per_set_data(self) -> None:
        self.campaign(prefixes=("q",))
        pid = self.opened(1)
        before = sorted(p.relative_to(self.dir) for p in self.dir.rglob("*") if p.is_file())
        out = self.st.campaign_round_base(pid)
        self.assertEqual(set(out), {"round", "files"})
        for f in out["files"]:
            self.assertEqual(set(f), {"name", "sha256"})
        text = json.dumps(out)
        for secret in (self.s_id, self.c_id(), *self.r_ids.values(), CID, "wealth", "alpha", "status"):
            self.assertNotIn(secret, text)
        for item in self.sealed_text():
            self.assertNotIn(json.dumps(item), text)
        after = sorted(p.relative_to(self.dir) for p in self.dir.rglob("*") if p.is_file())
        self.assertEqual(before, after)                                        # read-only: no file written


class RoundBaseOpTest(unittest.TestCase):
    def test_registered_as_a_short_state_op(self) -> None:
        self.assertIn("campaign_round_base", server.OPS)
        self.assertNotIn("campaign_round_base", protocol.LONG_OPS)
        self.assertNotIn("campaign_round_base", protocol.SEQUENTIAL_TEST_OPS)
        self.assertEqual(protocol.KeeperClient(Path("unused.sock")).timeout_for("campaign_round_base"),
                         protocol.SOCKET_TIMEOUT_S)

    def test_in_process_trust_refuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trust = InProcessTrust(Path(tmp))
            with self.assertRaises(Refused) as cm:
                trust.chain_head()
        p = cm.exception.problems[0]
        self.assertEqual((p.rule, p.field), ("AN-37", "chain_head"))
        self.assertIn("keeper", p.message)


START = [{"name": "config.json", "sha256": sha256_bytes(b"{}")},
         {"name": "model.safetensors", "sha256": sha256_bytes(b"weights")}]


@skip_unless_linux
class KeeperTrustChainHeadTest(KeeperProject, unittest.TestCase):
    """`campaign_round_base` through the keeper process, as `KeeperTrust.chain_head` asks it for a bound project."""

    def setUp(self) -> None:
        self.start()
        c = self.kp.client
        c.call("campaign_open", CID, {
            "data_b64": base64.b64encode(TOY).decode("ascii"), "data_sha256": sha256_bytes(TOY),
            "claim": {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                      "round_margin": 0.05, "closing_margin": 0.0},
            "caps": {"max_rounds": 3, "max_consecutive_fails": 2}, "gpu_hours": 4.0, "start_files": START,
            "accept_inconclusive": True, "no_regression_guard": True})
        c.call("campaign_confirm", CID, {"sentence": sentence_for(c.call("campaign_confirmation_plan", CID, {}))})

    def test_chain_head_of_an_enrolled_round_project(self) -> None:
        proj = self.make("round1")
        trust = KeeperTrust(proj)
        with self.assertRaises(Refused) as cm:                       # bound, not enrolled yet
            trust.chain_head()
        self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field), ("AN-37", "project"))
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        self.assertEqual(trust.chain_head(), START)
        op = self.kp.client.call("campaign_round_base", driver_project_id(proj), {})
        self.assertEqual(op, {"round": 1, "files": START})
        with self.assertRaises(Refused) as cm:                       # the op takes no argument
            self.kp.client.call("campaign_round_base", driver_project_id(proj), {"campaign": CID})
        self.assertEqual(cm.exception.problems[0].field, "args.campaign")

    def test_an_answer_other_than_the_signed_round_open_is_refused(self) -> None:
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        trust = KeeperTrust(proj)
        other = [{"name": "model.safetensors", "sha256": sha256_bytes(b"other weights")}]
        for bad in ({"round": 1, "files": other}, {"round": 2, "files": START}):
            real = trust.client.call
            trust.client.call = lambda op, pr, args, bad=bad: bad if op == "campaign_round_base" else real(op, pr, args)
            try:
                with self.assertRaises(Refused) as cm:
                    trust.chain_head()
            finally:
                trust.client.call = real
            p = cm.exception.problems[0]
            self.assertEqual((p.rule, p.field), ("AN-14", "campaign_round_base"), bad)
            self.assertIn("round_open", p.message)
        self.assertEqual(trust.chain_head(), START)                  # the signed one agrees

    def test_a_chain_head_without_the_projects_signed_round_open_is_refused(self) -> None:
        """The keeper answers the right chain head, but the project's records never get the signed `round_open` it
        must agree with (the keeper's record list leaves it out): refused (AN-14), nothing to check it against."""
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        trust = KeeperTrust(proj)
        real = trust.client.call

        def call(op, pr, args):
            out = real(op, pr, args)
            return [e for e in out if e.get("kind") != "round_open"] if op == "records" else out
        trust.client.call = call
        try:
            with self.assertRaises(Refused) as cm:
                trust.chain_head()
        finally:
            trust.client.call = real
        p = cm.exception.problems[0]
        self.assertEqual((p.rule, p.field), ("AN-14", "campaign_round_base"))
        self.assertIn("round_open", p.message)

    def test_a_malformed_answer_is_refused(self) -> None:
        proj = self.make("round1")
        trust = KeeperTrust(proj)
        for bad in ({"round": 1, "files": [{"name": "x"}]}, {"round": 0, "files": START}, [], {"files": START},
                    {"round": 1, "files": [{"name": "a/b", "sha256": START[0]["sha256"]}]},
                    {"round": 1, "files": []}, {"round": 1, "files": [START[0], START[0]]},
                    {"round": 1, "files": [{"name": "a\nb", "sha256": START[0]["sha256"]}]},
                    {"round": 1, "files": [{"name": "a\x00b", "sha256": START[0]["sha256"]}]}):
            real = trust.client.call
            trust.client.call = lambda op, pr, args, bad=bad: bad if op == "campaign_round_base" else real(op, pr, args)
            try:
                with self.assertRaises(Refused) as cm:
                    trust.chain_head()
            finally:
                trust.client.call = real
            self.assertEqual(cm.exception.problems[0].rule, "AN-14", bad)


@skip_unless_linux
class StartModelHintTest(unittest.TestCase):
    """`campaign create --start-model DIR` notes the directory in the campaign root (a hint for the pack's
    `use_chain_head` stage, which checks every byte by sha256 against the keeper's list)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.kp = KeeperProcess()
        cls.kp.__enter__()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        cls.model = cls.base / "model"
        cls.model.mkdir()
        (cls.model / "model.safetensors").write_bytes(b"weights")
        (cls.model / "config.json").write_bytes(b"{}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.kp.__exit__(None, None, None)
        cls.tmp.cleanup()

    def create(self, root: Path, model: str) -> None:
        """`campaign create` on target data of the root's own (one campaign per target set)."""
        data = self.base / f"{root.name}.jsonl"
        if not data.exists():
            data.write_bytes(b"".join(json.dumps({"input": f"{root.name}-q-{i}", "label": str(i % 7)}).encode()
                                      + b"\n" for i in range(6380)))
        code, doc = run(["campaign", "create", str(root), "--keeper", str(self.kp.socket), "--data", str(data),
                         "--scorer", "exact_match", "--start-model", model, "--no-regression-guard"])
        self.assertEqual(code, 0, doc)

    def test_create_records_the_absolute_start_model_directory(self) -> None:
        root = self.base / "campaign-abs"
        self.create(root, str(self.model))
        self.assertEqual(CampaignTrust(root).start_model_dir(), self.model.absolute())
        setup = json.loads((root / SETUP).read_bytes())
        self.assertEqual(setup["start_model_dir"], str(self.model.absolute()))
        self.create(root, str(self.model))                          # create again resumes; the hint stays
        self.assertEqual(CampaignTrust(root).start_model_dir(), self.model.absolute())

    def test_a_relative_directory_is_recorded_absolute(self) -> None:
        root = self.base / "campaign-rel"
        cwd = os.getcwd()
        os.chdir(self.base)
        try:
            self.create(root, "model")
        finally:
            os.chdir(cwd)
        self.assertEqual(CampaignTrust(root).start_model_dir(), self.model.absolute())

    def test_an_older_root_has_no_hint(self) -> None:
        root = self.base / "campaign-old"
        self.create(root, str(self.model))
        setup = json.loads((root / SETUP).read_bytes())
        del setup["start_model_dir"]                                 # as a root made before the hint existed
        (root / SETUP).write_bytes(canonical_json(setup))
        self.assertIsNone(CampaignTrust(root).start_model_dir())
        (root / SETUP).unlink()                                      # no setup record at all
        self.assertIsNone(CampaignTrust(root).start_model_dir())

    def test_a_malformed_hint_is_refused(self) -> None:
        root = self.base / "campaign-bad"
        self.create(root, str(self.model))
        setup = json.loads((root / SETUP).read_bytes())
        for bad in ("model", 7, "", "/a\x00b", "/a\nb"):
            (root / SETUP).write_bytes(canonical_json({**setup, "start_model_dir": bad}))
            with self.assertRaises(Refused) as cm:
                CampaignTrust(root).start_model_dir()
            self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field),
                             ("AN-14", f"{SETUP}.start_model_dir"))

    def test_the_hint_is_not_a_trust_anchor(self) -> None:
        """The confirmation sentence and the keeper's start files come from the hashes, never from the hint."""
        root = self.base / "campaign-anchor"
        self.create(root, str(self.model))
        trust = CampaignTrust(root)
        plan = trust.confirmation_plan()
        self.assertEqual(plan["start_files"], sorted([f.name, campaign_client.file_sha256(f)]
                                                     for f in self.model.iterdir()))
        self.assertNotIn(str(self.model), json.dumps(plan))


if __name__ == "__main__":
    unittest.main()
