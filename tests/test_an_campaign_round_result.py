"""A signed round result in place of the report for an enrolled round project (design section 5.2 change 2, 5.5;
plan Review Focus 3 and 5; K6).

`RoundResultTest` drives the keeper subprocess op by op (`test_an_campaign_enrol.Rounds`): the `report` op of an
enrolled project returns a `round_result` envelope whose record holds exactly `ROUND_RESULT_KEYS`, stores no
`report.json`, never closes the set, also not after a restart, and no op output, record or refusal of the project tells
FAIL from INCONCLUSIVE or holds a status, a status reason, an effect, an interval or exception text.

`RoundProjectTest` runs the stage machine in this process (the synthetic pack, with test-only stages whose model
references list real files) for a round project bound to the keeper, then `verify_project` on it, and on an ordinary
keeper project, which keeps its report.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import threading
import time
import unittest
from pathlib import Path

from _keeper import skip_unless_linux

from test_an_campaign_enrol import ROUND_MARGIN, Rounds, approve, files_of
from test_an_campaign_ops import CID, CID2, data, sentence_for
from test_an_keeper_attempts import BASE, arm, model
from test_an_keeper_intake import intake_args, project_id as keeper_project_id
from test_an_keeper_trust import KeeperProject
from test_an_synthetic_pack import _ScenarioEP, _StageEP
from gatedtrain.ainative import signing, stage as stage_mod, trust_stages
from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.ainative.keeper_trust import RECEIPTS, project_id as driver_project_id
from gatedtrain.ainative.verify import OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT, SAME_USER_RECORDS, verify_project
from gatedtrain.cli import main as cli_main
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack
from _support import FIXTURES

TOY = (FIXTURES / "ainative" / "toy.jsonl").read_bytes()
ROUND_RESULT_KEYS = {"round", "accepted", "alpha_spent", "alpha_earned", "wealth_after", "utc"}
# words that would tell the agent more than one bit per round (design section 5.5)
FORBIDDEN = ("status", "reason", "effect", "interval", "power", "gate_result", "INCONCLUSIVE", "FAIL", "inconclusive",
             "failed", "underpowered", "min_paired", "zero_width_interval", "MISSING", "crashed", "ci_lower")


def cli_json(*argv: str) -> tuple[int, dict]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli_main(["--json", *argv])
    return code, json.loads(out.getvalue())


def toy_inputs() -> set[str]:
    return {json.loads(line)["input"] for line in TOY.decode("utf-8").splitlines() if line.strip()}


# ---- the keeper op by op -------------------------------------------------------------------------------------------


@skip_unless_linux
class RoundResultTest(Rounds, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_rounds()

    def report(self, pid: str) -> dict:
        out = self.call("report", pid)
        self.assertEqual(set(out), {"report"})
        self.assertEqual(out["report"]["kind"], "round_result")
        return out["report"]

    def closed(self) -> bool:
        return (self.kp.state / "sets" / self.s_id.removeprefix("sha256:") / "closed").exists()

    def kinds(self, pid: str) -> list[str]:
        return [e["kind"] for e in self.call("records", pid)]

    def shown_records(self, pid: str) -> list[dict]:
        """The project's records except its registration (the agent's own plan, which names `power` and
        `planning_effect` by design)."""
        return [e for e in self.call("records", pid) if e["kind"] != "registration"]

    def assert_no_leak(self, *values) -> None:
        text = json.dumps(values)
        for word in FORBIDDEN:
            self.assertNotIn(word, text)

    def test_round_result_keys_are_an_allowlist(self) -> None:          # Review Focus 5
        self.campaign()
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base)
        winner = self.cand(pack.fit(self.train[p1], 0.0), "clean")
        a1 = self.evaluate(p1, winner, baseline=base)
        gate_out = self.call("gate", p1, {"attempt_id": a1["attempt_id"]})
        self.assertEqual(set(gate_out), {"ledger", "round"})                # no gate summary for a round project
        settle = signing.verify(gate_out["ledger"], self.public(), kind="ledger_entry")
        env = self.report(p1)
        rec = signing.verify(env, self.public(), kind="round_result")
        self.assertEqual(set(rec), ROUND_RESULT_KEYS)
        self.assertEqual((rec["round"], rec["accepted"]), (1, True))       # S passed, regression guard waived
        self.assertEqual((rec["alpha_spent"], rec["alpha_earned"], rec["wealth_after"]),
                         (settle["cost"], settle["earned"], settle["wealth_after"]))
        self.assertEqual(self.report(p1), env)                              # stored: the same envelope again
        # round 2 does not pass; FAIL and INCONCLUSIVE look the same from outside the keeper
        head = {**winner, "label": "base", "job_id": "round-2"}
        p2 = self.round(2, "r2", head)
        loser = self.cand(pack.fit(self.train[p2], 1.0, noise_seed=4), "noise")
        a2 = self.evaluate(p2, loser, baseline=head)
        self.assertIs(self.gate(p2, a2)["passed"], False)
        rec2 = signing.verify(self.report(p2), self.public(), kind="round_result")
        self.assertEqual(set(rec2), ROUND_RESULT_KEYS)
        self.assertEqual((rec2["round"], rec2["accepted"]), (2, False))
        status = self.status()
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": True},
                                            {"n": 2, "state": "settled", "accepted": False}])
        for pid in (p1, p2):
            self.assertNotIn("gate_summary", self.kinds(pid))
            self.assertNotIn("report", self.kinds(pid))
            self.assertEqual(self.kinds(pid).count("round_result"), 1)
            self.assertFalse((self.kp.state / "projects" / pid.removeprefix("sha256:") / "report.json").exists())
            self.assert_no_leak(self.shown_records(pid))
        self.assert_no_leak(gate_out, env, status, self.call("gate", p2, {"attempt_id": a2["attempt_id"]}))
        lines = (self.kp.state / "campaigns" / CID.removeprefix("sha256:") / "records.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(x)["kind"] for x in lines].count("round_result"), 2)

    def test_report_does_not_close_the_set(self) -> None:
        self.campaign()
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base)
        loser = self.cand(pack.fit(self.train[p1], 1.0), "noise")
        self.gate(p1, self.evaluate(p1, loser, baseline=base))
        self.report(p1)
        self.assertFalse(self.closed())
        p2 = self.round(2, "r2", base)
        a2 = self.evaluate(p2, self.cand(pack.fit(self.train[p2], 0.0), "clean"), baseline=base)
        self.assertEqual(a2["j"], 2)
        self.assertIs(self.gate(p2, a2)["passed"], True)
        self.report(p2)
        self.assertFalse(self.closed())

    def test_repair_after_restart_does_not_close_set(self) -> None:          # Review Focus 3
        self.campaign()
        base = self.base(self.start_files)
        p1 = self.round(1, "r1", base)
        winner = self.cand(pack.fit(self.train[p1], 0.0), "clean")
        self.gate(p1, self.evaluate(p1, winner, baseline=base))
        env = self.report(p1)
        self.kp.kill()                                                       # a crash after the round result
        self.kp.start()
        self.assertFalse(self.closed())
        self.assertEqual(self.report(p1), env)
        self.assertEqual(self.kinds(p1).count("round_result"), 1)
        self.assertFalse(self.closed())
        # round 2 is killed while its candidate is scored: after the restart it settles as not passed
        head = {**winner, "label": "base", "job_id": "round-2"}
        p2 = self.round(2, "r2", head)
        marker = self.tmp / "scoring"
        self.kp.stop()
        self.kp.env = {"GATEDTRAIN_TEST_GENERATOR": f"block:{marker}"}
        self.kp.start()
        cand2 = self.cand(pack.fit(self.train[p2], 0.0, noise_seed=5), "clean-2")
        t = threading.Thread(target=lambda: self.assertRaises(Refused, self.evaluate, p2, cand2, baseline=head))
        t.start()
        deadline = time.monotonic() + 60
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(marker.exists())
        self.kp.kill()
        t.join(60)
        self.kp.env = {}
        self.kp.start()
        self.assertEqual(self.status()["rounds"][1]["state"], "submitted")
        rec = signing.verify(self.report(p2), self.public(), kind="round_result")
        self.assertEqual((rec["round"], rec["accepted"]), (2, False))
        self.assertEqual(self.status()["rounds"][1], {"n": 2, "state": "settled", "accepted": False})
        self.assertEqual(self.status()["chain_head"], files_of(winner))
        self.assertFalse(self.closed())
        self.kp.restart()
        self.assertFalse(self.closed())
        self.assertEqual(self.kinds(p2).count("round_result"), 1)
        # a new round project after the restart is evaluated
        p3 = self.round(3, "r3", head)
        self.assertEqual(self.evaluate(p3, self.cand(pack.fit(self.train[p3], 0.0, noise_seed=6), "c3"),
                                       baseline=head)["j"], 3)

    def test_crash_after_grant_round_result_has_no_exception_text(self) -> None:      # Review Focus 5
        self.campaign({"GATEDTRAIN_TEST_GENERATOR": "raise"})
        base = self.base(self.start_files)
        pid = self.round(1, "r1", base)
        with self.assertRaises(RefusedAfterSpend) as cm:
            self.evaluate(pid, self.cand(pack.fit(self.train[pid], 0.0), "clean"), baseline=base)
        exc = cm.exception
        self.assertIn("ValueError", " ".join(p.message for p in exc.problems))
        self.assertNotIn("summary", exc.result)
        self.assertEqual(set(exc.result), {"attempt_id", "j", "alpha", "claim", "ledger", "settle"})
        rec = signing.verify(self.report(pid), self.public(), kind="round_result")
        self.assertEqual(set(rec), ROUND_RESULT_KEYS)
        self.assertIs(rec["accepted"], False)
        sealed = toy_inputs() - {r["input"] for r in self.train[pid]}
        self.assertGreater(len(sealed), 100)
        shown = json.dumps([[p.line() for p in exc.problems], exc.result, rec, self.call("records", pid),
                            self.status(), self.call("gate", pid, {"attempt_id": exc.result["attempt_id"]})])
        for s in sealed:
            self.assertNotIn(json.dumps(s), shown)
        self.assert_no_leak(exc.result, rec, self.shown_records(pid), self.status())


# ---- the stage machine and verify ----------------------------------------------------------------------------------


class _FilesBase(pack.ChooseTaskAndBase):
    """Test only: the empty table whose model reference lists the campaign's start files."""

    start: list[dict] = []

    def run(self, ctx, decision):
        out = super().run(ctx, decision)
        base = {**ctx.project.read_artifact(out["base"]), "files": list(type(self).start)}
        out["base"] = ctx.project.write_artifact(ctx.stage or self.name, "base", base, trust_stages.SCHEMA_MODEL_REF)
        return out


class _FilesTrain(pack.Train):
    """Test only: the fitted table, its model reference listing one file written for it."""

    where: Path | None = None

    def run(self, ctx, decision):
        out = super().run(ctx, decision)
        model = ctx.project.read_artifact(out["model"])
        body = canonical_json(model["table"])
        d = type(self).where / sha256_bytes(body).removeprefix("sha256:")[:16]
        d.mkdir(parents=True, exist_ok=True)
        (d / "table.json").write_bytes(body)
        model = {**model, "files": [{"path": str(d / "table.json"), "sha256": sha256_bytes(body)}]}
        out["model"] = ctx.project.write_artifact(ctx.stage or self.name, "model", model,
                                                  trust_stages.SCHEMA_MODEL_REF)
        return out


def inject_file_pack(case: unittest.TestCase) -> None:
    """The synthetic pack with the two stages above in place of their parents (same names)."""
    classes = (pack.ProfileData, _FilesBase, pack.BuildTrainSet, pack.WriteRecipe, pack.Smoke, _FilesTrain)
    eps = [_StageEP(c.name, c) for c in classes]
    for mod, attr, value in ((stage_mod, "_plugin_entry_points", lambda: list(eps)),
                             (trust_stages, "_scenario_entry_points", lambda: [_ScenarioEP()])):
        real = getattr(mod, attr)
        setattr(mod, attr, value)
        case.addCleanup(setattr, mod, attr, real)
    trust_stages._reset_scenario_snapshot()
    case.addCleanup(trust_stages._reset_scenario_snapshot)


STAGES = ("intake_seal", "profile_data", "choose_task_and_base", "preregister", "build_train_set", "write_recipe",
          "smoke", "train", "evaluate_sealed", "gate", "report")


@skip_unless_linux
class RoundProjectTest(KeeperProject, unittest.TestCase):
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

    def open_campaign(self) -> None:
        c = self.kp.client
        args = {"data_b64": base64.b64encode(TOY).decode("ascii"), "data_sha256": sha256_bytes(TOY),
                "claim": {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                          "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
                "caps": {"max_rounds": 3, "max_consecutive_fails": 2}, "gpu_hours": 4.0,
                "start_files": [{"name": os.path.basename(f["path"]), "sha256": f["sha256"]}
                                for f in self.start_files],
                "accept_inconclusive": True, "no_regression_guard": True}
        c.call("campaign_open", CID, args)
        c.call("campaign_confirm", CID, {"sentence": sentence_for(c.call("campaign_confirmation_plan", CID, {}))})

    def run_all(self, proj, *, confirm: bool = True) -> None:
        for ref in STAGES:
            if ref == "preregister" and confirm:            # a round project registers under the campaign's
                self.confirm(proj)
            self.go(proj, ref)

    def stage_doc(self, proj, rel: str) -> dict:
        return json.loads((proj.root / rel).read_bytes())

    def foreign_round_result(self) -> dict:
        """Round 1 of another campaign (other data) on this keeper, passed by its op-level flow; its round result
        envelope, signed by the same key with the same alpha numbers as a first passing round anywhere."""
        c = self.kp.client
        raw = data(800, "b")
        args = {"data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": sha256_bytes(raw),
                "claim": {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better",
                          "round_margin": ROUND_MARGIN, "closing_margin": 0.0},
                "caps": {"max_rounds": 3, "max_consecutive_fails": 2}, "gpu_hours": 4.0,
                "start_files": [{"name": os.path.basename(f["path"]), "sha256": f["sha256"]}
                                for f in self.start_files],
                "accept_inconclusive": True, "no_regression_guard": True}
        c.call("campaign_open", CID2, args)
        c.call("campaign_confirm", CID2, {"sentence": sentence_for(c.call("campaign_confirmation_plan", CID2, {}))})
        pid = keeper_project_id("foreign-round-1")
        c.call("open_project", pid, {})
        approve(self.kp.client, CID2, 1)
        c.call("campaign_round_open", CID2, {"project_id": pid})
        got = c.call("intake", pid, intake_args(raw))
        base = {**BASE, "files": self.start_files}
        reg = c.call("register", pid, {"registration": Rounds.registration(got["sealed_id"], base)})["hash"]
        d = self.tmp / "models" / "foreign"
        d.mkdir(parents=True)
        (d / "table.json").write_bytes(b"foreign")
        cand = {**model(pack.fit(got["train_rows"], 0.0), "foreign"),
                "files": [{"path": str(d / "table.json"), "sha256": sha256_bytes(b"foreign")}]}
        a = c.call("evaluate", pid, {"registration_hash": reg, "baseline": arm(base), "candidate": arm(cand)})
        self.assertIs(c.call("gate", pid, {"attempt_id": a["attempt_id"]})["ledger"]["record"]["passed"], True)
        return c.call("report", pid, {})["report"]

    def test_status_of_a_round_project_qualifies_its_one_bit_in_same_user_mode(self) -> None:    # AN-27, D4
        """`project status` of an enrolled round project states the one bit like a gate line (`_gate_line`): in
        same-user mode (the test keeper) the line carries the headline qualifier."""
        self.open_campaign()
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        self.run_all(proj, confirm=False)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            cli_main(["project", "status", str(proj.root)])
        (line,) = [x for x in out.getvalue().splitlines() if x.startswith("gate: round 1")]
        self.assertEqual(line, "gate: round 1 settled; accepted" + texts.HEADLINE_SUFFIX_SAME_USER)

    def test_verify_project_accepts_enrolled_shape(self) -> None:
        self.open_campaign()
        proj = self.make("round1")
        pid = driver_project_id(proj)
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": pid})
        self.run_all(proj, confirm=False)
        power = self.stage_doc(proj, "stages/intake_seal/power.json")
        train = self.stage_doc(proj, "stages/intake_seal/train_part.json")
        sealed = self.stage_doc(proj, "stages/intake_seal/sealed_summary.json")
        self.assertEqual(train["n"] + sealed["n"] + power["n_held_out"], power["n_unique"])    # C is held out
        gate = self.stage_doc(proj, "stages/gate/gate_result.json")
        self.assertEqual(set(gate), {"schema", "schema_version", "attempt_id", "round", "registration_hash",
                                     "post_hoc", "envelope_sha256"})
        report = self.stage_doc(proj, "stages/report/report.json")
        self.assertEqual(report["schema"], trust_stages.SCHEMA_ROUND_RESULT)
        self.assertEqual(set(report) - {"schema", "schema_version", "envelope_sha256"}, ROUND_RESULT_KEYS)
        self.assertEqual((report["round"], report["accepted"]), (1, True))
        self.assertFalse((proj.root / "stages/report/report.md").exists())
        kinds = [r["kind"] for r in self.receipts(proj)]
        self.assertNotIn("gate_summary", kinds)
        self.assertNotIn("report", kinds)
        self.assertEqual(kinds.count("round_result"), 1)
        project_text = "".join(p.read_text(errors="replace") for p in proj.root.rglob("*.json*") if p.is_file())
        for word in ("INCONCLUSIVE", "status_reasons", "ci_lower", "\"effect\"", "gate_summary"):
            self.assertNotIn(word, project_text)
        self.assertFalse((self.kp.state / "sets" / report_set(proj)).joinpath("closed").exists())
        out = verify_project(proj.root, keeper=self.kp.socket, fingerprint=None)
        self.assertEqual(out["anchor"], "keeper")
        self.assertEqual(out["report_guarantees"], [])
        fp = signing.fingerprint(self.public())
        self.assertEqual(verify_project(proj.root, keeper=None, fingerprint=fp)["anchor"], "fingerprint")
        # the command line shows the one bit: `project report` exits 0 for an accepted round, `project status` says so
        code, doc = cli_json("project", "report", str(proj.root))
        self.assertEqual((code, doc["data"]["report"]["accepted"]), (0, True))
        code, doc = cli_json("project", "status", str(proj.root))
        self.assertEqual((doc["data"]["gate"], doc["data"]["round_accepted"]), (None, True))
        # the test keeper runs as the test user: the project's signed records state same-user mode, so `verify` exits
        # 1 and says so (0.7's rule for any project), with the offline limits of an enrolled project; the reader's
        # own `--accept-mode same-user` turns exactly that into exit 0
        code, doc = cli_json("verify", str(proj.root), "--fingerprint", fp)
        self.assertEqual((code, doc["warnings"]), (1, [OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT, SAME_USER_RECORDS,
                                                       texts.MODE_STATED_NOTE]), doc)
        self.assertEqual((doc["data"]["effective_mode"], doc["data"]["round_results"]), ("same_user", 1))
        code, doc = cli_json("verify", str(proj.root), "--fingerprint", fp, "--accept-mode", "same-user")
        self.assertEqual((code, doc["data"]["accepted_weaker_mode"]), (0, True), doc)
        self.assertEqual(doc["warnings"], [OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT, SAME_USER_RECORDS,
                                           texts.MODE_STATED_NOTE])      # the round's offline limits stay stated
        # an edited round result, and a report.json where a round result belongs, are refused
        path = proj.root / "stages/report/report.json"
        original = path.read_bytes()
        path.write_bytes(canonical_json({**report, "accepted": False}))
        for anchor in ({"keeper": self.kp.socket, "fingerprint": None}, {"keeper": None, "fingerprint": fp}):
            with self.assertRaises(Refused) as cm:
                verify_project(proj.root, **anchor)
            self.assertEqual(cm.exception.problems[0].rule, "AN-14")
        path.write_bytes(original)
        gate_path = proj.root / "stages/gate/gate_result.json"
        gate_original = gate_path.read_bytes()
        gate_path.write_bytes(canonical_json({**gate, "status": "PASS"}))
        with self.assertRaises(Refused):
            verify_project(proj.root, keeper=None, fingerprint=fp)
        gate_path.write_bytes(gate_original)
        verify_project(proj.root, keeper=None, fingerprint=fp)               # restored

    def test_foreign_round_result_refused_offline(self) -> None:
        foreign = self.foreign_round_result()                 # another campaign's round 1, signed before ours
        time.sleep(1.1)                                       # utc has one-second resolution
        self.open_campaign()
        proj = self.make("round1")
        approve(self.kp.client, CID, 1)
        self.kp.client.call("campaign_round_open", CID, {"project_id": driver_project_id(proj)})
        self.run_all(proj, confirm=False)
        report = self.stage_doc(proj, "stages/report/report.json")
        body = {k: v for k, v in report.items() if k not in ("schema", "schema_version", "envelope_sha256")}
        mine = {k: v for k, v in body.items() if k != "utc"}
        self.assertEqual({k: v for k, v in foreign["record"].items() if k != "utc"}, mine)   # only utc differs
        fp = signing.fingerprint(self.public())
        verify_project(proj.root, keeper=None, fingerprint=fp)
        # the foreign envelope copied in: the receipts and report.json name it
        with (proj.root / RECEIPTS).open("ab") as f:
            f.write(canonical_json(foreign) + b"\n")
        (proj.root / "stages/report/report.json").write_bytes(canonical_json({
            **report, **foreign["record"], "envelope_sha256": signing.envelope_sha256(foreign)}))
        for anchor, why in (({"keeper": None, "fingerprint": fp}, "older than the settle"),
                            ({"keeper": self.kp.socket, "fingerprint": None}, "did not sign the receipt")):
            with self.assertRaises(Refused) as cm:
                verify_project(proj.root, **anchor)
            self.assertEqual(cm.exception.problems[0].rule, "AN-14")
            self.assertIn(why, cm.exception.problems[0].message)

    def test_verify_project_unchanged_for_normal_project(self) -> None:
        proj = self.make("plain")
        self.run_all(proj)
        gate = self.stage_doc(proj, "stages/gate/gate_result.json")
        self.assertEqual(gate["status"], "PASS")
        report = self.stage_doc(proj, "stages/report/report.json")
        self.assertEqual((report["schema"], report["status"]), (trust_stages.SCHEMA_REPORT, "PASS"))
        self.assertTrue((proj.root / "stages/report/report.md").exists())
        self.assertNotIn("n_held_out", self.stage_doc(proj, "stages/intake_seal/power.json"))
        kinds = [r["kind"] for r in self.receipts(proj)]
        self.assertIn("gate_summary", kinds)
        self.assertIn("report", kinds)
        self.assertNotIn("round_result", kinds)
        out = verify_project(proj.root, keeper=self.kp.socket, fingerprint=None)
        self.assertEqual(out["anchor"], "keeper")
        self.assertEqual(len(out["report_guarantees"]), 1)
        self.assertTrue((self.kp.state / "sets" / report_set(proj)).joinpath("closed").exists())


def report_set(proj) -> str:
    rec = json.loads((proj.root / "stages/intake_seal/sealed_summary.json").read_bytes())
    return rec["manifest_sha256"].removeprefix("sha256:")


if __name__ == "__main__":
    unittest.main()
