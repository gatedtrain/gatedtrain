"""The regression guard: a campaign-owned non-inferiority test of each regression set R after a round's S pass
(design section 5.2, 5.6; plan Review Focus 3 and 5; K7).

`RegressionTest` runs a campaign in this process (`KeeperState` with the synthetic pack injected, model records that
list real files). The target file is the toy data (S and C sealed with accept_inconclusive); each regression file
holds 20 tokens of its own (`q0`..`q19` or `p0`..`p19`), so a lookup table decides how a model does on R:
model_0 (the start model) knows 15 of a set's 20 tokens. A candidate that knows all 20 holds the set (PASS of the
non-inferiority test), one that knows 5 regresses (FAIL), and one that knows exactly model_0's 15 has a zero-width
interval (INCONCLUSIVE, which counts as not held).

`RegressionSocketTest` runs the `campaign_check_regression` op through the keeper process.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import stat
import tempfile
import time
import unittest
from pathlib import Path

from _keeper import skip_unless_linux

from test_an_campaign_enrol import ROUND_MARGIN, Rounds, approve, approve_in_process, files_of
from test_an_campaign_ops import CID, sentence_for
from test_an_keeper_attempts import BASE, DEP, arm
from test_an_keeper_intake import confirm_args, intake_args, project_id
from test_an_synthetic_pack import _ScenarioEP
from gatedtrain import gates
from gatedtrain.ainative import scorers, signing, trust_stages
from gatedtrain.ainative.alpha_investing import INITIAL_WEALTH, PLANNING_ALPHA
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Problem, Refused
from gatedtrain.testing import synthetic_pack as pack
from _support import FIXTURES

TOY = (FIXTURES / "ainative" / "toy.jsonl").read_bytes()
R_MARGIN = 0.2
PREFIXES = ("q", "p")
NAMES = {"q": "math", "p": "code"}


def regression_data(prefix: str, n: int = 400) -> bytes:
    return "".join(json.dumps({"input": f"{prefix}{i % 20}-{NAMES[prefix]}-{i}", "label": f"A{i % 20}"}) + "\n"
                   for i in range(n)).encode("utf-8")


def r_table(prefix: str, tokens) -> dict:
    return {f"{prefix}{k}": f"A{k}" for k in tokens}


# R behaviour of a candidate on one set
HOLD, REGRESS, SAME = range(20), range(5), range(15)


def s_table(train: list[dict], tokens=range(20)) -> dict:
    full = pack.fit(train, 0.0)
    return {t: lab for t, lab in full.items() if t in {f"tok{k}" for k in tokens}}


def ni_clause(margin: float = 0.05) -> dict:
    return {"type": "non_inferiority", "metric": "exact_match", "direction": "higher_is_better", "margin": margin,
            "alpha": PLANNING_ALPHA, "power": 0.8, "planning_effect": 0.0, "sigma_plan": "fixed", "unit": "item",
            "samples_per_item": len(DEP["eval_seeds"]), "eval_seeds": list(DEP["eval_seeds"]),
            "interval": "cluster_bootstrap", "blocking": True}


def inject(case: unittest.TestCase) -> None:
    real = trust_stages._scenario_entry_points
    trust_stages._scenario_entry_points = lambda: [_ScenarioEP()]
    case.addCleanup(setattr, trust_stages, "_scenario_entry_points", real)
    trust_stages._reset_scenario_snapshot()
    case.addCleanup(trust_stages._reset_scenario_snapshot)


class Campaign:
    """A campaign over one `KeeperState` in this process; a test case mixes it in. `OWNER`: the owner uid the keeper
    serves (None: the test user's own, a same-user keeper; another uid makes the state a separate-user keeper for
    calls that name no peer, AN-27), the uid the person's steps come from."""

    OWNER: int | None = None

    @property
    def owner(self) -> int:
        return os.getuid() if self.OWNER is None else self.OWNER

    def setUp_campaign(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.dir = self.tmp / "state"
        self.dir.mkdir(mode=0o700)
        inject(self)
        if self.OWNER is not None:              # the model files must be reachable by the owner uid (AN-13)
            os.chmod(self.tmp, 0o755)
        self.st = KeeperState(self.dir, owner_uid=self.owner)
        self.addCleanup(lambda: self.st.close())
        self.models = 0

    def restart(self) -> None:
        self.st.close()
        self.st = KeeperState(self.dir, owner_uid=self.owner)

    def refused(self, fn, *a, **kw):
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        self.assertEqual(len(cm.exception.problems), 1)
        return cm.exception.problems[0]

    # models
    def model(self, label: str, table: dict) -> dict:
        self.models += 1
        d = self.tmp / "models" / f"m{self.models}"
        d.mkdir(parents=True)
        files = []
        for name in ("model.safetensors", "config.json"):
            body = f"{self.models}:{name}".encode()
            (d / name).write_bytes(body)
            files.append({"path": str(d / name), "sha256": sha256_bytes(body)})
        return {**BASE, "label": label, "variant": f"m{self.models}", "table": table, "files": files}

    def candidate(self, s_tokens=range(20), **r) -> dict:
        table = s_table(self.train, s_tokens)
        for prefix in self.prefixes:
            table.update(r_table(prefix, r.get(prefix, HOLD)))
        return self.model("candidate", table)

    @staticmethod
    def as_base(rec: dict) -> dict:
        return {**rec, "label": "base"}

    # the campaign
    def campaign(self, prefixes=PREFIXES, max_rounds: int = 3, max_fails: int = 2, deployment: dict | None = None,
                 dep: dict | None = None, require: str | None = None) -> None:
        """`deployment`: given at the open (K-1); `dep`: the deployment the rounds register (default `DEP`);
        `require`: the campaign's `require_keeper_mode` (AN-28)."""
        self.prefixes = prefixes
        self.dep = dep
        table = {}
        for prefix in prefixes:
            table.update(r_table(prefix, SAME))
        self.model0 = self.model("base", table)
        opened = self.st.campaign_open(
            CID, TOY, sha256_bytes(TOY),
            claim={"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                   "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
            caps={"max_rounds": max_rounds, "max_consecutive_fails": max_fails}, gpu_hours=4.0,
            start_files=[{"name": os.path.basename(f["path"]), "sha256": f["sha256"]} for f in self.model0["files"]],
            accept_inconclusive=True, **({} if deployment is None else {"deployment": deployment}),
            **({} if require is None else {"require_keeper_mode": require}))
        self.s_id, self.train = opened["s_sealed_id"], opened["train_rows"]
        self.r_ids = {}
        for prefix in prefixes:
            raw = regression_data(prefix)
            self.r_ids[prefix] = self.st.campaign_add_regression(CID, raw, sha256_bytes(raw), name=NAMES[prefix],
                                                                 margin=R_MARGIN)["regression_sealed_id"]
        self.st.campaign_confirm(CID, sentence_for(self.st.campaigns.get(CID)), self.owner)

    def round(self, n: int, base: dict) -> str:
        pid = project_id(f"round-{n}")
        self.st.open_project(pid)
        approve_in_process(self.st, CID, n, self.owner)
        self.st.campaign_round_open(CID, pid)
        a = intake_args(TOY)
        self.st.intake(pid, base64.b64decode(a["data_b64"]), a["data_sha256"])
        reg = Rounds.registration(self.s_id, base, dep=getattr(self, "dep", None))
        self.reg_hash = self.st.register(pid, reg)["hash"]
        return pid

    def submit(self, n: int, base: dict, cand: dict) -> tuple[str, bool]:
        """Round n: evaluate and gate on S; returns (project, S passed)."""
        pid = self.round(n, base)
        att = self.st.evaluate(pid, self.reg_hash, arm(base), arm(cand))
        out = self.st.gate(pid, att["attempt_id"])
        return pid, out["ledger"]["record"]["passed"]

    def check(self, n: int, cand: dict, base: dict | None = None) -> dict:
        return self.st.campaign_check_regression(CID, n, arm(base or self.model0), arm(cand))

    # what the keeper holds
    def r_attempts(self, prefix: str) -> list[dict]:
        d = self.dir / "sets" / self.r_ids[prefix].removeprefix("sha256:") / "attempts"
        return [json.loads(p.read_bytes()) for p in sorted(d.glob("*.json"))] if d.is_dir() else []

    def r_status(self, prefix: str) -> str:
        (att,) = self.r_attempts(prefix)
        return att["summary"]["record"]["status"]

    def round_result(self, pid: str) -> dict:
        env = self.st.report(pid)["report"]
        return signing.verify(env, self.st.key.public_key(), kind="round_result")

    def status(self) -> dict:
        return self.st.campaign_status(CID)


class RegressionTest(Campaign, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def test_s_pass_r_fail_round_not_accepted_head_unchanged(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=REGRESS)
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "submitted", "accepted": False}])  # pending R
        self.assertEqual(self.check(1, cand), {"held": False})
        self.assertEqual(self.r_status("q"), gates.FAIL)
        status = self.status()
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": False}])
        self.assertEqual(status["chain_head"], self.st.campaigns.get(CID)["start_files"])
        self.assertIs(self.round_result(pid)["accepted"], False)
        self.assertIs(self.st.campaigns.rounds(CID)[0]["accepted"], False)

    def test_s_pass_r_hold_round_accepted_head_moves(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        final = self.round_result(pid)               # K12b: `report` runs the round's regression check first
        self.assertIs(final["accepted"], True)
        self.assertEqual(self.check(1, cand), {"held": True})               # by hand afterwards: the stored result
        self.assertEqual(self.r_status("q"), gates.PASS)
        status = self.status()
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": True}])
        self.assertEqual(status["chain_head"], files_of(cand))
        self.assertEqual(self.round_result(pid), final)
        kinds = [e["record"].get("accepted") for e in self.st.records(pid) if e["kind"] == "round_result"]
        self.assertEqual(kinds, [True])                                     # no provisional result any more
        # the same request again: the stored result, nothing spent, no new round result
        self.assertEqual(self.check(1, cand), {"held": True})
        self.assertEqual(len(self.r_attempts("q")), 1)
        self.assertEqual(self.round_result(pid), final)

    def test_r_not_evaluated_when_s_fails(self) -> None:
        self.campaign()
        cand = self.candidate(s_tokens=())                                 # S as model_0: not a pass
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, False)
        p = self.refused(self.check, 1, cand)
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))
        for word in ("FAIL", "INCONCLUSIVE", "inconclusive", "failed"):
            self.assertNotIn(word, f"{p.message} {p.fix}")
        for prefix in PREFIXES:
            self.assertEqual(self.r_attempts(prefix), [])                  # no R ledger entry
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "settled", "accepted": False}])
        self.assertIs(self.status()["wealth"]["r_can_fund"], True)
        # a round that is still planned or submitted is refused too, before anything is spent
        p = self.refused(self.st.campaign_check_regression, CID, 2, arm(self.model0), arm(cand))
        self.assertEqual((p.rule, p.field), ("AN-36", "round"))

    def test_r_inconclusive_counts_as_not_held(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=SAME)                                      # model_0's R answers: zero-width interval
        self.assertIs(self.submit(1, self.model0, cand)[1], True)
        self.assertEqual(self.check(1, cand), {"held": False})
        self.assertEqual(self.r_status("q"), gates.INCONCLUSIVE)
        (att,) = self.r_attempts("q")
        settle = att["settle"]["record"]
        self.assertIs(settle["passed"], False)
        self.assertGreater(settle["cost"], 0.0)                            # costs R wealth
        self.assertLess(settle["wealth_after"], INITIAL_WEALTH)
        self.assertEqual(set(self.status()["wealth"]), {"s", "c", "r_can_fund"})    # one bit, no R wealth shown
        self.assertEqual(self.status()["rounds"][0]["accepted"], False)

    def test_registration_with_nonferiority_refused_outside_campaign(self) -> None:
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        pid = project_id("standalone")
        self.st.open_project(pid)
        a = intake_args(TOY)
        sealed = self.st.intake(pid, base64.b64decode(a["data_b64"]), a["data_sha256"],
                                accept_inconclusive=True)["sealed_id"]
        c = confirm_args(margin=0.05)
        self.st.confirm_metric(pid, {k: c[k] for k in ("scorer", "scorer_params", "direction", "margin")},
                               c["sentence"], os.getuid())
        reg = trust_stages._registration(v, sealed, DEP, arm(BASE)["sha256"], ("synthetic", pack.GENERATOR),
                                         scorers.evaluator_entry(spec, {}), clause=ni_clause())
        p = self.refused(self.st.register, pid, reg)
        self.assertEqual((p.rule, p.field), ("AN-7", "registration.clause.type"))
        self.assertIsNone(self.st.latest_registration(pid))
        # the superiority registration of the same values is taken
        ok = trust_stages._registration(v, sealed, DEP, arm(BASE)["sha256"], ("synthetic", pack.GENERATOR),
                                        scorers.evaluator_entry(spec, {}))
        self.assertTrue(self.st.register(pid, ok)["hash"].startswith("sha256:"))

    def test_enrolled_project_cannot_register_nonferiority(self) -> None:
        self.campaign(prefixes=("q",))
        pid = self.round(1, self.model0)
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": ROUND_MARGIN, "alpha": PLANNING_ALPHA}
        reg = trust_stages._registration(v, self.s_id, DEP, arm(self.model0)["sha256"],
                                         ("synthetic", pack.GENERATOR), scorers.evaluator_entry(spec, {}),
                                         clause=ni_clause(ROUND_MARGIN))
        p = self.refused(self.st.register, pid, reg)
        self.assertEqual((p.rule, p.field), ("AN-7", "registration.clause.type"))

    def test_default_registration_bytes_unchanged(self) -> None:
        spec = scorers.resolve("exact_match")
        v = {"scorer": "exact_match", "direction": spec.direction, "margin": 0.05, "alpha": PLANNING_ALPHA}
        dep = {"sampler": {"name": "lookup", "temperature": 1.0, "max_new_tokens": 1}, "eval_seeds": [11, 12]}
        keeper = trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64,
                                            ("synthetic", "synthetic.lookup"), scorers.evaluator_entry(spec, {}),
                                            trust_stages.KEEPER_SIGNED_BY)
        plain = trust_stages._registration(v, "sha256:" + "a" * 64, dep, "sha256:" + "b" * 64)
        # golden hashes of the superiority registration before the clause override existed (campaign-m1 c13b820)
        self.assertEqual(sha256_bytes(canonical_json(keeper)),
                         "sha256:fc45498406fb4035c9cda080ec915d9e672b49b6cd987944de9baa380aa8f9b1")
        self.assertEqual(sha256_bytes(canonical_json(plain)),
                         "sha256:af9cb8e4f660f16dc477c3628401d7030e49ba20294c09c4a609182384ed89db")
        self.assertEqual(keeper["clause"]["type"], "superiority")

    def test_every_r_test_uses_model0_as_baseline(self) -> None:
        self.campaign(prefixes=("q",))
        cand1 = self.candidate(s_tokens=range(10), q=HOLD)
        self.assertIs(self.submit(1, self.model0, cand1)[1], True)
        self.assertEqual(self.check(1, cand1), {"held": True})
        self.assertEqual(self.status()["chain_head"], files_of(cand1))     # the head moved to round 1's candidate
        head = self.as_base(cand1)
        cand2 = self.candidate(q=HOLD)
        self.assertIs(self.submit(2, head, cand2)[1], True)                # S: round 2 against the chain head
        # R against the chain head instead of model_0: refused before anything is spent
        p = self.refused(self.check, 2, cand2, head)
        self.assertEqual((p.rule, p.field), ("AN-8", "baseline.record.files"))
        self.assertEqual(len(self.r_attempts("q")), 1)
        # model_0 under a new reference (another job id): granted, same baseline cache key
        model0 = {**self.model0, "job_id": "round-2"}
        self.assertEqual(self.check(2, cand2, model0), {"held": True})
        atts = self.r_attempts("q")
        start = self.st.campaigns.get(CID)["start_files"]
        self.assertEqual([a["baseline_files"] for a in atts], [start, start])
        self.assertEqual([a["candidate_files"] for a in atts], [files_of(cand1), files_of(cand2)])
        self.assertEqual(atts[0]["baseline_key"], atts[1]["baseline_key"])
        cached = list((self.dir / "sets" / self.r_ids["q"].removeprefix("sha256:") / "baseline").glob("*.json"))
        self.assertEqual(len(cached), 1)                                   # model_0 scored once per set and key
        for att in atts:
            claim = att["claim"]["record"]
            self.assertEqual(claim["baseline_model_sha256"], att["baseline_model_sha256"])
            reg = self.st._attempt_registration(att)["registration"]
            self.assertEqual(reg["clause"]["type"], "non_inferiority")
            self.assertEqual(reg["clause"]["margin"], R_MARGIN)
            self.assertEqual(reg["base_model"]["model_ref_sha256"], att["baseline_model_sha256"])

    def test_r_cap_max_rounds_plus_one(self) -> None:
        self.campaign(prefixes=("q",), max_rounds=1, max_fails=1)
        cand = self.candidate(q=HOLD)
        pid, _ = self.submit(1, self.model0, cand)
        self.assertEqual(self.check(1, cand), {"held": True})
        doc = self.st.campaigns.get(CID)
        (reg_set,) = doc["regression"]
        s_full = self.st._stored_registration(pid, self.reg_hash)["registration"]

        def closing():
            return self.st._regression_test(CID, reg_set, purpose="closing", n=None, baseline=arm(self.model0),
                                            candidate=arm(cand), candidate_files=files_of(cand), source=s_full)
        att = closing()                                                    # max_rounds + 1 = 2: the closing test
        self.assertEqual((att["purpose"], att["round"], att["owner"]),
                         ("closing", None, {"kind": "campaign", "id": CID}))
        self.assertEqual(len(self.r_attempts("q")), 2)
        p = self.refused(closing)
        self.assertEqual((p.rule, p.field), ("AN-36", "regression"))
        self.assertEqual(len(self.r_attempts("q")), 2)                     # nothing spent
        self.assertNotIn(NAMES["q"], f"{p.message} {p.fix}")

    def test_restart_with_open_campaign_attempt_settles_not_passed(self) -> None:   # Review Focus 3
        self.campaign()
        cand = self.candidate(q=HOLD, p=HOLD)
        pid, _ = self.submit(1, self.model0, cand)
        real = KeeperState._score
        crash_on = self.r_ids["p"]

        def crashing(state, att, *a, **kw):
            if att.get("sealed_id") == crash_on:
                raise SystemExit("keeper killed while scoring")          # not caught: the attempt stays open
            return real(state, att, *a, **kw)
        KeeperState._score = crashing
        try:
            with self.assertRaises(SystemExit):
                self.check(1, cand)
        finally:
            KeeperState._score = real
        self.assertIsNone(self.r_attempts("p")[0]["settle"])                 # open at the crash
        self.assertIs(self.r_attempts("q")[0]["settle"]["record"]["passed"], True)
        self.restart()
        (att,) = self.r_attempts("p")                                      # settled at start, not passed
        self.assertIs(att["settle"]["record"]["passed"], False)
        self.assertEqual(att["summary"]["record"]["status"], gates.MISSING)
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "submitted", "accepted": False}])
        # the check resumes: no new attempt on either set, the crashed set counts as not held
        self.assertEqual(self.check(1, cand), {"held": False})
        self.assertEqual(self.check(1, cand), {"held": False})
        self.assertEqual([len(self.r_attempts(x)) for x in PREFIXES], [1, 1])
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "settled", "accepted": False}])
        self.assertIs(self.round_result(pid)["accepted"], False)
        self.restart()                                                     # again: nothing changes
        self.assertEqual([len(self.r_attempts(x)) for x in PREFIXES], [1, 1])
        self.assertEqual(self.check(1, cand), {"held": False})

    def test_two_regression_sets_both_must_hold(self) -> None:
        self.campaign()
        cand1 = self.candidate(q=HOLD, p=REGRESS)
        self.assertIs(self.submit(1, self.model0, cand1)[1], True)
        self.assertEqual(self.check(1, cand1), {"held": False})
        self.assertEqual((self.r_status("q"), self.r_status("p")), (gates.PASS, gates.FAIL))
        self.assertEqual(self.status()["chain_head"], self.st.campaigns.get(CID)["start_files"])
        cand2 = self.candidate(q=HOLD, p=HOLD)
        self.assertIs(self.submit(2, self.model0, cand2)[1], True)
        self.assertEqual(self.check(2, cand2), {"held": True})
        self.assertEqual([len(self.r_attempts(x)) for x in PREFIXES], [2, 2])
        status = self.status()
        self.assertEqual([r["accepted"] for r in status["rounds"]], [False, True])
        self.assertEqual(status["chain_head"], files_of(cand2))

    def test_response_has_no_per_set_result(self) -> None:
        self.campaign()
        cand = self.candidate(q=HOLD, p=REGRESS)
        pid, _ = self.submit(1, self.model0, cand)
        out = self.check(1, cand)
        self.assertEqual(out, {"held": False})
        # nothing the agent can read holds a regression set's test: no R registration, claim, ledger entry, gate
        # record or summary in any records file (the confirmation names the sets, which is no result)
        envelopes = [*self.st.records(pid), *self.st.campaigns.records(CID)]
        r_ids = set(self.r_ids.values())
        self.assertEqual([e for e in envelopes if e["record"].get("sealed_id") in r_ids], [])
        shown = json.dumps([envelopes, self.status(), out])
        for prefix in PREFIXES:
            self.assertNotIn(self.r_ids[prefix].removeprefix("sha256:")[:16] + ".", shown)   # attempt ids
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "settled", "accepted": False}])
        for word in ("FAIL", "INCONCLUSIVE", "status", "effect", "interval", "math", "code"):
            self.assertNotIn(word, json.dumps(out))


@skip_unless_linux
class RegressionSocketTest(Rounds, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_rounds()

    def test_check_regression_op_returns_one_bit(self) -> None:
        self.start()
        start = self.files("start")
        model0 = self.base(start, table=r_table("q", SAME))
        raw = regression_data("q")
        args = {"data_b64": base64.b64encode(TOY).decode("ascii"), "data_sha256": sha256_bytes(TOY),
                "claim": {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                          "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
                "caps": {"max_rounds": 3, "max_consecutive_fails": 2}, "gpu_hours": 4.0,
                "start_files": [{"name": os.path.basename(f["path"]), "sha256": f["sha256"]} for f in start],
                "accept_inconclusive": True}
        opened = self.call("campaign_open", CID, args)
        self.s_id = opened["s_sealed_id"]
        added = self.call("campaign_add_regression", CID, {
            "name": "math", "data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": sha256_bytes(raw),
            "margin": R_MARGIN})
        plan = self.call("campaign_confirmation_plan", CID, {})
        self.assertEqual([(x["name"], x["n_sealed"]) for x in plan["regression"]],
                         [("math", added["power"]["n_sealed"])])
        self.call("campaign_confirm", CID, {"sentence": sentence_for(plan)})
        pid = self.round(1, "r1", model0)
        cand = {**self.cand({**pack.fit(self.train[pid], 0.0), **r_table("q", HOLD)}, "clean")}
        self.assertIs(self.gate(pid, self.evaluate(pid, cand, baseline=model0))["passed"], True)
        out = self.call("campaign_check_regression", CID, {"round": 1, "baseline": arm(model0),
                                                            "candidate": arm(cand)})
        self.assertEqual(out, {"held": True})
        self.assertEqual(self.status()["rounds"], [{"n": 1, "state": "settled", "accepted": True}])
        self.kp.restart()
        self.assertEqual(self.call("campaign_check_regression", CID, {"round": 1, "baseline": arm(model0),
                                                                       "candidate": arm(cand)}), {"held": True})
        exc = self.refused("campaign_check_regression", CID, {"round": 1, "candidate": arm(cand)})
        self.assertEqual(exc.problems[0].field, "args.baseline")


class ReportRunsTheCheckTest(Campaign, unittest.TestCase):
    """K12b: `report` of an enrolled round runs the round's regression check itself, on the records the keeper kept at
    `evaluate` (model_0 when the baseline's files are the start files, and the round's candidate); nobody sends it."""

    def setUp(self) -> None:
        self.setUp_campaign()

    def kept_dir(self) -> Path:
        return self.dir / "campaigns" / CID.removeprefix("sha256:") / "models"

    def kept(self, name: str) -> dict:
        return json.loads((self.kept_dir() / f"{name}.json").read_bytes())["arm"]

    def test_check_runs_once_per_round_even_when_report_is_asked_again(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        self.assertEqual((self.kept("model_0"), self.kept("round-1")), (arm(self.model0), arm(cand)))
        for path in self.kept_dir().iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        first = self.round_result(pid)
        self.assertIs(first["accepted"], True)
        for _ in range(2):
            self.assertEqual(self.round_result(pid), first)
        self.assertEqual(self.check(1, cand), {"held": True})               # by hand: the stored result
        self.assertEqual(len(self.r_attempts("q")), 1)
        self.assertEqual([e["record"]["accepted"] for e in self.st.records(pid) if e["kind"] == "round_result"],
                         [True])
        self.assertEqual(self.status()["chain_head"], files_of(cand))

    def test_s_fail_report_tests_no_regression_set(self) -> None:
        self.campaign()
        cand = self.candidate(s_tokens=())                                 # S as model_0: not a pass
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, False)
        self.assertIs(self.round_result(pid)["accepted"], False)
        for prefix in PREFIXES:
            self.assertEqual(self.r_attempts(prefix), [])
        shown = json.dumps([self.st.records(pid), self.status()])
        self.assertNotIn("keeper_campaign_model", shown)                    # the kept records are never shown
        self.assertNotIn(json.dumps(cand["table"]), shown)

    def test_r_fail_report_not_accepted(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=REGRESS)
        pid, passed = self.submit(1, self.model0, cand)
        self.assertIs(passed, True)
        self.assertIs(self.round_result(pid)["accepted"], False)
        self.assertEqual(self.r_status("q"), gates.FAIL)
        self.assertEqual(self.status()["chain_head"], self.st.campaigns.get(CID)["start_files"])
        self.assertEqual([e["record"]["accepted"] for e in self.st.records(pid) if e["kind"] == "round_result"],
                         [False])                                           # final at once: no provisional one

    def test_round_on_the_chain_head_checks_against_the_kept_model0(self) -> None:
        self.campaign(prefixes=("q",))
        cand1 = self.candidate(s_tokens=range(10), q=HOLD)
        pid1, _ = self.submit(1, self.model0, cand1)
        self.assertIs(self.round_result(pid1)["accepted"], True)
        head = self.as_base(cand1)
        cand2 = self.candidate(q=HOLD)
        pid2, passed = self.submit(2, head, cand2)                          # S against the chain head
        self.assertIs(passed, True)
        self.assertEqual(self.kept("model_0"), arm(self.model0))            # kept once, at round 1
        self.assertIs(self.round_result(pid2)["accepted"], True)
        start = self.st.campaigns.get(CID)["start_files"]
        atts = self.r_attempts("q")
        self.assertEqual([a["baseline_files"] for a in atts], [start, start])
        self.assertEqual({a["baseline_model_sha256"] for a in atts}, {arm(self.model0)["sha256"]})
        self.assertEqual([a["candidate_files"] for a in atts], [files_of(cand1), files_of(cand2)])

    def test_missing_model0_record_refused(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid, _ = self.submit(1, self.model0, cand)
        (self.kept_dir() / "model_0.json").unlink()                         # e.g. state from before the store
        p = self.refused(self.round_result, pid)
        self.assertEqual((p.rule, p.field), ("AN-36", "regression"))
        self.assertIn("model_0", p.message)
        self.assertIn("campaign_check_regression", p.fix)
        self.assertEqual(self.r_attempts("q"), [])
        self.assertEqual([e for e in self.st.records(pid) if e["kind"] == "round_result"], [])
        self.assertEqual(self.check(1, cand), {"held": True})               # the fix: model_0 sent by hand, by hash
        self.assertIs(self.round_result(pid)["accepted"], True)

    def test_refused_evaluate_keeps_no_record(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid = self.round(1, self.model0)
        real = KeeperState._grant

        def refuse(state, *a, **kw):
            raise Refused([Problem("AN-15", "alpha", "test: refused before the grant", "none")])
        KeeperState._grant = refuse
        try:
            self.refused(self.st.evaluate, pid, self.reg_hash, arm(self.model0), arm(cand))
        finally:
            KeeperState._grant = real
        self.assertFalse(self.kept_dir().exists())                          # nothing pinned by a refusal
        att = self.st.evaluate(pid, self.reg_hash, arm(self.model0), arm(cand))
        self.st.gate(pid, att["attempt_id"])
        self.assertEqual((self.kept("model_0"), self.kept("round-1")), (arm(self.model0), arm(cand)))

    def test_stop_between_acceptance_and_round_result_signs_it_once(self) -> None:
        self.campaign(prefixes=("q",))
        cand = self.candidate(q=HOLD)
        pid, _ = self.submit(1, self.model0, cand)
        real = KeeperState._finish_regression

        def stop(state, *a, **kw):                     # the acceptance is committed, its round result not signed
            raise RuntimeError("test: a stop")
        KeeperState._finish_regression = stop
        try:
            with self.assertRaises(RuntimeError):
                self.check(1, cand)
        finally:
            KeeperState._finish_regression = real
        self.assertIs(self.round_result(pid)["accepted"], True)
        time.sleep(1.1)                     # a later second: a second signing would differ (utc), not deduplicate
        self.assertIs(self.round_result(pid)["accepted"], True)
        self.assertEqual(self.check(1, cand), {"held": True})
        self.assertEqual([e["record"]["accepted"] for e in self.st.records(pid) if e["kind"] == "round_result"],
                         [True])                                             # signed once
        self.assertEqual(len(self.r_attempts("q")), 1)

if __name__ == "__main__":
    unittest.main()
