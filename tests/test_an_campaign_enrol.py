"""Enrolment of round projects, the chain-head check by file hash and the content-addressed baseline cache (design
section 5.2 changes 1, 3 and 4, 5.3, 5.4; K5).

`EnrolStateTest` calls `KeeperState` directly (no generator is needed); `EnrolRoundsTest` runs a campaign on the toy
data through `KeeperProcess` with the synthetic pack, model records that list real files, and the generator switch of
`tests/fixtures/ainative/run_cli.py` to count scoring calls.

The person's per-round approval is created by `approve`, a test-only stand-in that signs the `round_open` approval
record with the keeper's key and appends it to the campaign's records; K9's `campaign_approve_round` op replaces it.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from _keeper import KeeperProcess, skip_unless_linux

from test_an_campaign_ops import CID, REGRESSION, TARGET, raw_open, raw_regression, sentence_for
from test_an_keeper_attempts import BASE, DEP, Attempts, arm, model
from test_an_keeper_intake import confirm_args, intake_args, project_id
from gatedtrain.ainative import scorers, signing, trust_stages
from gatedtrain.ainative.alpha_investing import PLANNING_ALPHA
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack
from _support import FIXTURES

TOY = (FIXTURES / "ainative" / "toy.jsonl").read_bytes()
ROUND_MARGIN = 0.05


def approval(key, campaign: str, n: int) -> dict:
    """The person's approval of round `n` (K9 signs it in `campaign_approve_round`)."""
    return signing.sign(key, "round_open", {"campaign_id": campaign, "round": n, "step": "approval",
                                            "sentence": f"I approve round {n} of the campaign.",
                                            "peer_uid": os.getuid(), "utc": "2026-11-24T00:00:00Z"})


def approval_sentence(plan: dict) -> str:
    """The sentence the person's CLI step shows: every value the keeper requires, from `campaign_round_plan`."""
    return (f"I approve round {plan['round']} of campaign {plan['campaign_id']}: about {plan['round_gpu_hours']:g} "
            f"GPU hours for the round, {plan['gpu_hours_left']:g} GPU hours left of the budget.")


def approve(client, campaign: str, n: int) -> dict:
    """The person's approval of round `n` through the keeper op (`campaign_approve_round`, as the owner uid)."""
    plan = client.call("campaign_round_plan", campaign, {})
    return client.call("campaign_approve_round", campaign, {"round": n, "sentence": approval_sentence(plan)})


def approve_in_process(st: KeeperState, campaign: str, n: int, owner: int | None = None) -> dict:
    """`approve` on a `KeeperState` in this process, as `owner` (default: the test user)."""
    return st.campaign_approve_round(campaign, n, approval_sentence(st.campaign_round_plan(campaign)),
                                     os.getuid() if owner is None else owner)


def files_of(record: dict) -> list[list[str]]:
    return sorted([os.path.basename(f["path"]), f["sha256"]] for f in record["files"])


# ---- in process ------------------------------------------------------------------------------------------------


class EnrolStateTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "state"
        self.dir.mkdir(mode=0o700)
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)
        self.opened = raw_open(self.st, CID, TARGET)
        self.reg = raw_regression(self.st, CID, "math", REGRESSION)
        self.st.campaign_confirm(CID, sentence_for(self.st.campaigns.get(CID)), os.getuid())

    def refused(self, fn, *a, **kw):
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        self.assertEqual(len(cm.exception.problems), 1)
        return cm.exception.problems[0]

    def attempts(self, sealed_id: str) -> list:
        return sorted((self.dir / "sets" / sealed_id.removeprefix("sha256:")).glob("attempts/*.json"))

    def test_standalone_project_on_campaign_data_refused_at_intake_and_evaluate(self) -> None:   # Review Focus 1
        pid = project_id("standalone")
        self.st.open_project(pid)
        for raw in (TARGET, REGRESSION):
            a = intake_args(raw)
            p = self.refused(self.st.intake, pid, base64.b64decode(a["data_b64"]), a["data_sha256"])
            self.assertEqual((p.rule, p.field), ("AN-16", "data"))
            self.assertIn(CID, p.message)
            self.assertIn("campaign_round_open", p.fix)
        self.assertIsNone(self.st._project(pid)["data_sha256"])
        # a project that holds the campaign's data anyway (taken in before the guard existed) is refused at evaluate
        for raw, sealed in ((TARGET, self.opened["s_sealed_id"]), (REGRESSION, self.reg["regression_sealed_id"])):
            with self.subTest(sealed=sealed):
                legacy = project_id(f"legacy-{sealed}")
                self.st.open_project(legacy)
                doc = self.st._project(legacy)
                self.st._save_project({**doc, "data_sha256": sha256_bytes(raw), "sealed_id": sealed, "reused": True})
                p = self.refused(self.st.evaluate, legacy, "sha256:" + "1" * 64, arm(BASE), arm(model({}, "c")))
                self.assertEqual((p.rule, p.field), ("AN-8", "project"))
                self.assertIn(CID, p.message)
                self.assertEqual(self.attempts(sealed), [])                     # no ledger spend
        for sealed in (self.opened["s_sealed_id"], self.opened["c_sealed_id"], self.reg["regression_sealed_id"]):
            self.assertEqual(self.attempts(sealed), [])

    def test_round_open_needs_the_persons_approval(self) -> None:
        pid = project_id("round-1")
        self.st.open_project(pid)
        p = self.refused(self.st.campaign_round_open, CID, pid)
        self.assertEqual((p.rule, p.field), ("AN-37", "approval"))
        self.assertEqual(self.st.campaigns.rounds(CID), [])
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 2))        # another round's approval
        self.assertEqual(self.refused(self.st.campaign_round_open, CID, pid).field, "approval")
        signing.generate_key(self.dir.parent / "other.key")                        # signed by another key
        self.st.campaigns.append_record(CID, approval(signing.load_private_key(self.dir.parent / "other.key"), CID, 1))
        self.assertEqual(self.refused(self.st.campaign_round_open, CID, pid).field, "approval")
        self.st.campaigns.append_record(CID, approval(self.st.key, CID, 1))
        out = self.st.campaign_round_open(CID, pid)
        self.assertEqual((out["round"], out["start_files"]), (1, self.st.campaigns.get(CID)["start_files"]))
        env = signing.verify(out["round_open"], self.st.key.public_key(), kind="round_open")
        self.assertEqual((env["step"], env["round"], env["project_id"]), ("open", 1, pid))
        self.assertEqual(self.st.campaign_round_open(CID, pid), out)               # the same open again
        self.assertEqual(self.st.campaign_status(CID)["rounds"], [{"n": 1, "state": "planned", "accepted": False}])
        # an enrolled project takes in the campaign's target data (S) and nothing else
        a = intake_args(REGRESSION)
        self.assertEqual(self.refused(self.st.intake, pid, base64.b64decode(a["data_b64"]), a["data_sha256"]).rule,
                         "AN-16")
        a = intake_args(TARGET)
        got = self.st.intake(pid, base64.b64decode(a["data_b64"]), a["data_sha256"])
        self.assertEqual(got["sealed_id"], self.opened["s_sealed_id"])
        # a second project cannot open the same round, nor a round open while round 1 is planned
        p2 = project_id("round-1-other")
        self.st.open_project(p2)
        self.assertEqual(self.refused(self.st.campaign_round_open, CID, p2).field, "round")

    def test_round_open_before_confirmation_refused(self) -> None:
        cid = "sha256:" + "c" * 64
        from test_an_campaign_ops import data
        raw_open(self.st, cid, data(6380, "u"), no_regression_guard=True)
        pid = project_id("early")
        self.st.open_project(pid)
        self.st.campaigns.append_record(cid, approval(self.st.key, cid, 1))
        p = self.refused(self.st.campaign_round_open, cid, pid)
        self.assertEqual((p.rule, p.field), ("AN-37", "campaign"))

    def test_abandon_before_submit_spends_nothing(self) -> None:
        pid = project_id("round-1")
        self.st.open_project(pid)
        approve_in_process(self.st, CID, 1)
        self.st.campaign_round_open(CID, pid)
        out = self.st.campaign_round_abandon(CID, 1)
        self.assertEqual(out, {"round": 1, "state": "abandoned"})
        self.assertEqual(self.st.campaign_round_abandon(CID, 1), out)              # again: the same
        self.assertEqual(self.attempts(self.opened["s_sealed_id"]), [])
        status = self.st.campaign_status(CID)
        self.assertEqual(status["rounds"], [{"n": 1, "state": "abandoned", "accepted": False}])
        self.assertEqual(status["wealth"]["s"], 0.0475)
        a = intake_args(TARGET)
        self.st.intake(pid, base64.b64decode(a["data_b64"]), a["data_sha256"])
        p = self.refused(self.st.evaluate, pid, "sha256:" + "1" * 64, arm(BASE), arm(model({}, "c")))
        self.assertEqual((p.rule, p.field), ("AN-8", "round"))
        # the abandoned round's project cannot be enrolled again; round 2 needs a new project and approval
        approve_in_process(self.st, CID, 2)
        self.assertEqual(self.refused(self.st.campaign_round_open, CID, pid).field, "project")
        p2 = project_id("round-2")
        self.st.open_project(p2)
        self.assertEqual(self.st.campaign_round_open(CID, p2)["round"], 2)
        self.assertEqual(self.refused(self.st.campaign_round_abandon, CID, 3).field, "round")
        for bad in (True, "1", 1.0, 0):
            self.assertEqual(self.refused(self.st.campaign_round_abandon, CID, bad).field, "round")


# ---- through the keeper process ---------------------------------------------------------------------------------


class Rounds(Attempts):
    """Helpers for campaign rounds over one keeper subprocess; a test case mixes it in and calls `setUp_rounds`."""

    def setUp_rounds(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gk-enrol-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.n_files = 0

    def gate(self, pid: str, attempt: dict | str) -> dict:
        """An enrolled round project's gate: the signed ledger settle only (design section 5.5: no gate summary,
        so no status); returns the verified settle record."""
        aid = attempt if isinstance(attempt, str) else attempt["attempt_id"]
        out = self.call("gate", pid, {"attempt_id": aid})
        self.assertEqual(set(out), {"ledger", "round"})
        return signing.verify(out["ledger"], self.public(), kind="ledger_entry")

    # model records that list real files
    def files(self, tag: str) -> list[dict]:
        d = self.tmp / "models" / tag
        d.mkdir(parents=True, exist_ok=True)
        out = []
        for name in ("model.safetensors", "config.json"):
            body = f"{tag}:{name}".encode()
            (d / name).write_bytes(body)
            out.append({"path": str(d / name), "sha256": sha256_bytes(body)})
        return out

    def base(self, files: list[dict], **extra) -> dict:
        return {**BASE, "files": files, **extra}

    def cand(self, table: dict, variant: str) -> dict:
        return {**model(table, variant), "files": self.files(f"cand-{variant}")}

    def campaign(self, env: dict | None = None, deployment: dict | None = None) -> None:
        self.start(env)
        self.start_files = self.files("start")
        args = {"data_b64": base64.b64encode(TOY).decode("ascii"), "data_sha256": sha256_bytes(TOY),
                "claim": {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                          "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
                "caps": {"max_rounds": 3, "max_consecutive_fails": 2}, "gpu_hours": 4.0,
                "start_files": [{"name": os.path.basename(f["path"]), "sha256": f["sha256"]}
                                for f in self.start_files],
                "accept_inconclusive": True, "no_regression_guard": True}
        if deployment is not None:
            args["deployment"] = deployment
        opened = self.call("campaign_open", CID, args)
        self.s_id = opened["s_sealed_id"]
        self.toy_train = opened["train_rows"]
        self.call("campaign_confirm", CID, {"sentence": sentence_for(self.call("campaign_confirmation_plan", CID,
                                                                                 {}))})

    def round(self, n: int, name: str, base: dict, dep: dict | None = None) -> str:
        """Open round n for a new project, take in the target data and register against `base`."""
        pid = project_id(name)
        self.call("open_project", pid)
        approve(self.kp.client, CID, n)
        self.call("campaign_round_open", CID, {"project_id": pid})
        r = self.call("intake", pid, intake_args(TOY))
        self.train[pid], self.sealed[pid] = r["train_rows"], r["sealed_id"]
        self.reg[pid] = self.call("register", pid,
                                  {"registration": self.registration(r["sealed_id"], base, dep=dep)})["hash"]
        return pid

    @staticmethod
    def registration(sealed_id: str, base: dict, margin: float = ROUND_MARGIN, dep: dict | None = None) -> dict:
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": margin, "alpha": PLANNING_ALPHA}
        return trust_stages._registration(v, sealed_id, dep or DEP, arm(base)["sha256"],
                                          ("synthetic", pack.GENERATOR), scorers.evaluator_entry(spec, {}))

    def status(self) -> dict:
        return self.call("campaign_status", CID, {})

    def entries(self, pid: str) -> list:
        return self.alpha(pid)["entries"]

    def attempt_doc(self, j: int) -> dict:
        path = self.kp.state / "sets" / self.s_id.removeprefix("sha256:") / "attempts" / f"{j:06d}.json"
        return json.loads(path.read_bytes())


@skip_unless_linux
class EnrolRoundsTest(Rounds, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_rounds()

    # ---- tests ---------------------------------------------------------------------------------------------------

    def test_second_attempt_in_round_project_refused(self) -> None:
        self.campaign()
        base = self.base(self.start_files)
        pid = self.round(1, "r1", base)
        first = self.cand(pack.fit(self.train[pid], 1.0), "noise")
        a1 = self.evaluate(pid, first, baseline=base)
        self.assertEqual(self.evaluate(pid, first, baseline=base), a1)            # the same request: stored claim
        self.assertIs(self.gate(pid, a1)["passed"], False)
        before = self.entries(pid)
        exc = self.refused("evaluate", pid, {"registration_hash": self.reg[pid], "baseline": arm(base),
                                             "candidate": arm(self.cand(pack.fit(self.train[pid], 0.0), "clean"))})
        self.assertEqual((exc.problems[0].rule, exc.problems[0].field), ("AN-8", "project"))
        self.assertEqual(self.entries(pid), before)
        doc = self.attempt_doc(1)
        self.assertEqual(doc["baseline_files"], files_of(base))
        self.assertEqual(doc["candidate_files"], files_of(first))
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "settled", "accepted": False}])
        round_doc = json.loads((self.kp.state / "campaigns" / CID.removeprefix("sha256:") / "rounds" /
                                "1.json").read_bytes())
        self.assertEqual(round_doc["round"]["state"], "inconclusive")                # kept in the keeper only

    def test_baseline_with_other_files_refused_no_spend(self) -> None:      # Review Focus 2
        self.campaign()
        base = self.base(self.start_files)
        pid = self.round(1, "r1", base)
        cand = self.cand(pack.fit(self.train[pid], 0.0), "clean")
        # an agent-supplied directory: same record shape, other files; registered so only the hashes differ
        other = self.base(self.files("agent-dir"))
        self.reg[pid] = self.call("register", pid, {"registration": self.registration(self.s_id, other)})["hash"]
        exc = self.refused("evaluate", pid, {"registration_hash": self.reg[pid], "baseline": arm(other),
                                             "candidate": arm(cand)})
        self.assertNotIsInstance(exc, RefusedAfterSpend)
        self.assertEqual((exc.problems[0].rule, exc.problems[0].field), ("AN-8", "baseline.record.files"))
        self.assertNotIn(self.start_files[0]["sha256"], exc.problems[0].message)
        self.assertEqual(self.entries(pid), [])
        self.assertEqual(self.status()["rounds"][0]["state"], "planned")
        # a candidate without files cannot become the chain head
        self.reg[pid] = self.call("register", pid, {"registration": self.registration(self.s_id, base)})["hash"]
        exc = self.refused("evaluate", pid, {"registration_hash": self.reg[pid], "baseline": arm(base),
                                             "candidate": arm(model(pack.fit(self.train[pid], 0.0), "nofiles"))})
        self.assertEqual((exc.problems[0].rule, exc.problems[0].field), ("AN-8", "candidate.record.files"))
        self.assertEqual(self.entries(pid), [])
        self.assertEqual(self.evaluate(pid, cand, baseline=base)["j"], 1)        # the chain head is accepted

    def test_round2_baseline_must_equal_round1_candidate_files(self) -> None:
        self.campaign()
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base)
        winner = self.cand(pack.fit(self.train[p1], 0.0), "clean")
        self.assertIs(self.gate(p1, self.evaluate(p1, winner, baseline=base))["passed"], True)
        status = self.status()
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": True}])
        self.assertEqual(status["chain_head"], files_of(winner))
        # round 2 from the old start model: refused, nothing spent
        p2 = self.round(2, "r2", base)
        cand2 = self.cand(pack.fit(self.train[p2], 1.0), "noise")
        exc = self.refused("evaluate", p2, {"registration_hash": self.reg[p2], "baseline": arm(base),
                                            "candidate": arm(cand2)})
        self.assertEqual((exc.problems[0].rule, exc.problems[0].field), ("AN-8", "baseline.record.files"))
        self.assertEqual(len(self.entries(p2)), 2)                                 # round 1's grant and settle
        # from round 1's candidate files (a new record for the same files): granted
        head = {**winner, "label": "base", "job_id": "round-2"}
        self.reg[p2] = self.call("register", p2, {"registration": self.registration(self.s_id, head)})["hash"]
        a2 = self.evaluate(p2, cand2, baseline=head)
        self.assertEqual(a2["j"], 2)
        self.assertEqual(self.attempt_doc(2)["baseline_files"], files_of(winner))

    def test_baseline_cache_hits_across_rounds_with_new_model_ref(self) -> None:
        counts = self.tmp / "calls"
        self.campaign({"GATEDTRAIN_TEST_GENERATOR": f"count:{counts}"})
        base1 = self.base(self.start_files, job_id="job-1")
        p1 = self.round(1, "r1", base1)
        self.gate(p1, self.evaluate(p1, self.cand(pack.fit(self.train[p1], 1.0), "noise-a"), baseline=base1))
        first = counts.read_bytes()
        self.assertGreater(first.count(b"b"), 0)
        base2 = self.base(self.start_files, job_id="job-2")                         # same files, new reference
        self.assertNotEqual(arm(base1)["sha256"], arm(base2)["sha256"])
        p2 = self.round(2, "r2", base2)
        self.gate(p2, self.evaluate(p2, self.cand(pack.fit(self.train[p2], 1.0, noise_seed=1), "noise-b"),
                                    baseline=base2))
        calls = counts.read_bytes()
        self.assertEqual(calls.count(b"b"), first.count(b"b"))                     # one baseline scoring run
        self.assertEqual(calls.count(b"c"), 2 * first.count(b"c"))
        self.assertEqual(self.attempt_doc(1)["baseline_key"], self.attempt_doc(2)["baseline_key"])

    def test_failed_round_keeps_chain_head(self) -> None:
        self.campaign()
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base)
        loser = self.cand(pack.fit(self.train[p1], 1.0), "noise")
        self.assertIs(self.gate(p1, self.evaluate(p1, loser, baseline=base))["passed"], False)
        status = self.status()
        self.assertEqual(status["chain_head"], files_of(base))
        self.assertEqual(status["rounds"][0]["accepted"], False)
        p2 = self.round(2, "r2", base)
        head = {**loser, "label": "base"}
        self.reg[p2] = self.call("register", p2, {"registration": self.registration(self.s_id, head)})["hash"]
        exc = self.refused("evaluate", p2, {"registration_hash": self.reg[p2], "baseline": arm(head),
                                            "candidate": arm(self.cand(pack.fit(self.train[p2], 0.0), "clean"))})
        self.assertEqual(exc.problems[0].field, "baseline.record.files")
        self.kp.restart()                                                        # the head survives a restart
        self.assertEqual(self.status()["chain_head"], files_of(base))

    def test_abandon_after_grant_refused(self) -> None:
        self.campaign()
        base = self.base(self.start_files)
        pid = self.round(1, "r1", base)
        a1 = self.evaluate(pid, self.cand(pack.fit(self.train[pid], 1.0), "noise"), baseline=base)
        self.assertEqual(self.status()["rounds"][0]["state"], "submitted")
        exc = self.refused("campaign_round_abandon", CID, {"round": 1})
        self.assertEqual((exc.problems[0].rule, exc.problems[0].field), ("AN-37", "round"))
        self.gate(pid, a1)
        self.assertEqual(self.refused("campaign_round_abandon", CID, {"round": 1}).problems[0].field, "round")
        self.assertNotEqual(self.status()["rounds"][0]["state"], "abandoned")

    def test_campaign_confirmation_covers_enrolled_registration(self) -> None:
        self.campaign()
        base = self.base(self.start_files)
        pid = self.round(1, "r1", base)                       # registered with no confirm_metric of its own
        self.assertNotIn("metric_confirmation", [e["kind"] for e in self.call("records", pid)])
        exc = self.refused("register", pid, {"registration": self.registration(self.s_id, base, margin=0.0)})
        self.assertEqual(exc.problems[0].rule, "AN-18")
        # the project's own confirmation of another margin does not stand in for the campaign's
        self.call("confirm_metric", pid, confirm_args(margin=0.0))
        exc = self.refused("register", pid, {"registration": self.registration(self.s_id, base, margin=0.0)})
        self.assertEqual(exc.problems[0].rule, "AN-18")

    def register_refused(self, pid: str, base: dict, dep: dict):
        exc = self.refused("register", pid, {"registration": self.registration(self.s_id, base, dep=dep)})
        self.assertEqual(len(exc.problems), 1)
        return exc.problems[0]

    def test_sampler_and_seeds_pinned_across_rounds(self) -> None:          # spec section 5.3
        self.campaign()
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base)
        loser = self.cand(pack.fit(self.train[p1], 1.0), "noise")
        self.gate(p1, self.evaluate(p1, loser, baseline=base))
        p2 = self.round(2, "r2", base)
        before = self.entries(p2)
        hotter = {**DEP, "sampler": {**DEP["sampler"], "temperature": 0.7}}
        seeds = {**DEP, "eval_seeds": [21, 22]}
        p = self.register_refused(p2, base, hotter)
        self.assertEqual((p.rule, p.field), ("AN-8", "registration.sampler.temperature"))
        self.assertNotIn("0.7", p.message)
        p = self.register_refused(p2, base, seeds)
        self.assertEqual((p.rule, p.field), ("AN-8", "registration.clause.eval_seeds"))
        self.assertEqual(self.entries(p2), before)                              # nothing spent
        self.kp.restart()                                                       # the pin survives a restart
        self.assertEqual(self.register_refused(p2, base, hotter).field, "registration.sampler.temperature")
        self.reg[p2] = self.call("register", p2, {"registration": self.registration(self.s_id, base)})["hash"]
        self.assertEqual(self.evaluate(p2, self.cand(pack.fit(self.train[p2], 1.0, noise_seed=2), "n2"),
                                       baseline=base)["j"], 2)                  # identical settings: granted

    def test_greedy_round_one_pins_greedy(self) -> None:
        self.campaign()
        greedy = {"sampler": {"name": "greedy", "decoding": "greedy", "temperature": 0, "max_new_tokens": 1},
                  "eval_seeds": [11]}
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base, dep=greedy)
        self.gate(p1, self.evaluate(p1, self.cand(pack.fit(self.train[p1], 1.0), "noise"), baseline=base))
        p2 = self.round(2, "r2", base, dep=greedy)                               # greedy again: accepted
        p3_dep = {**DEP}
        p = self.register_refused(p2, base, p3_dep)
        self.assertEqual(p.rule, "AN-8")
        self.assertIn("sampler.decoding", p.message)
        self.assertIn("clause.eval_seeds", p.message)
        self.assertEqual(self.evaluate(p2, self.cand(pack.fit(self.train[p2], 1.0, noise_seed=3), "n3"),
                                       baseline=base)["j"], 2)

    def test_pre_campaign_projects_unchanged(self) -> None:
        self.start()
        pid = self.ready("plain")                                      # an ordinary project, no campaign
        a1 = self.evaluate(pid, self.one_token(pid))
        doc = json.loads((self.kp.state / "sets" / self.sealed[pid].removeprefix("sha256:") / "attempts" /
                          "000001.json").read_bytes())
        full = self.call("registration", pid, {"hash": self.reg[pid]})["registration"]
        old_key = sha256_bytes(canonical_json({"baseline_model_sha256": arm(BASE)["sha256"],
                                               "sampler": full.get("sampler"),
                                               "eval_seeds": full["clause"]["eval_seeds"],
                                               "evaluator": full["evaluators"][0]}))
        self.assertEqual(doc["baseline_key"], old_key)
        self.assertNotIn("baseline_files", doc)
        self.assertNotIn("candidate_files", doc)
        project = json.loads((self.kp.state / "projects" / pid.removeprefix("sha256:") / "project.json").read_bytes())
        self.assertNotIn("enrolment", project)
        self.assertEqual(a1["j"], 1)


if __name__ == "__main__":
    unittest.main()
