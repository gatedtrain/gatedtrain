"""A whole campaign on the synthetic pack, end to end on the CPU (design sections 5.2-5.5, 5.10, 7; plan Review
Focus 4 and 5; K12).

The keeper runs as a subprocess of the test user (`tests/_keeper.py`, the synthetic pack injected, no Docker): its
"runtime" is the pack's in-process lookup generator. The person's steps go through `gatedtrain campaign ...` (create
with a 6,380-row target file and a 3,190-row regression set, confirm, approve, round-open, status, close, report,
verify); each round is an ordinary project bound to the keeper, run through the stage machine in this process, inside
the campaign directory. Nobody calls the regression check by hand: the round project's `report` stage asks the
keeper's `report`, which runs the round's check on the records the keeper kept at `evaluate` (K12b).

Models are lookup tables (`token -> label`) written to files, so the keeper checks the chain head by file hash. The
target rows are `t<k>-<i>` and the regression rows `r<k>-<i>` (k = i mod 20), labelled `L<k mod 5>`, except one row in
four, labelled `odd`; a table that knows a token answers its rows right three times in four.

- model_0 knows t0..t9 and r0..r9;
- round 1 knows t0..t4: worse on S, so its round test FAILs (not accepted, the chain head stays);
- round 2 knows t0..t14 and r0..r11: better on S, and R holds (accepted, the head moves);
- round 3 knows t0..t19 but only r0..r4: better on S than round 2, but R does not hold (not accepted);
- round 4 (max_rounds is 4 for it) is the crash path: the keeper's generator raises while it scores the candidate,
  with the sealed item's input as the exception's message; the attempt settles as not passed;
- the close tests round 2's model against model_0 on C and R: PASS.

Every round's regression check runs exactly once (R attempts by round in the closing report: none for rounds 1 and 4,
one each for rounds 2 and 3), also when `report` is asked again; round 3's baseline is the chain head (round 2's
model), and its check still runs against the model_0 the keeper kept at round 1. A check sent by hand afterwards
(`campaign_check_regression`) returns the stored result and tests nothing.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import stat
import unittest
from pathlib import Path
from unittest import mock

from _keeper import skip_unless_linux

from test_an_campaign_round_result import FORBIDDEN, ROUND_RESULT_KEYS, STAGES
from test_an_keeper_attempts import arm
from test_an_keeper_trust import KeeperProject
from test_an_synthetic_pack import _ScenarioEP, _StageEP
from gatedtrain import cli
from gatedtrain.ainative import machine, signing, stage as stage_mod, trust_stages
from gatedtrain.ainative.campaign_client import CampaignTrust
from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.keeper_trust import RECEIPTS, bind_project, project_id as driver_project_id
from gatedtrain.ainative.project import create_project
from gatedtrain.ainative.verify import (OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT, OWNER_RUN_REPORT, SAME_USER_KEEPER,
                                       SAME_USER_RECORDS)
from gatedtrain.ainative.verify_campaign import (CAMPAIGN_OFFLINE_LIMIT, campaign_exit_ok, campaign_warnings,
                                                 verify_campaign)
from gatedtrain.canonical import canonical_json, sha256_bytes
from gatedtrain.errors import Refused
from gatedtrain.testing import synthetic_pack as pack

ROUND_MARGIN = 0.05
TARGET_ROWS = 6380
REGRESSION_ROWS = 3190
# Review Focus 5: what a signed round record, an agent-visible keeper output or a refusal must never name (whole
# words, so the confirmed `accept_inconclusive` setting is no hit). An exception shows its class only, never its text.
LEAK_WORDS = ("effect", "interval", "ci_lower", "ci_upper", "p_value", "status", "status_reasons", "reason",
              "underpowered", "min_paired", "zero_width_interval", "INCONCLUSIVE", "inconclusive", "FAIL", "MISSING",
              "gate_result", "gate_summary", "power")
LEAK = re.compile(r"(?<![A-Za-z_.])(" + "|".join(LEAK_WORDS) + r")(?![A-Za-z_])")


def rows(prefix: str, n: int) -> bytes:
    return "".join(json.dumps({"input": f"{prefix}{i % 20}-{i}",
                               "label": "odd" if (i // 20) % 4 == 3 else f"L{(i % 20) % 5}"}) + "\n"
                   for i in range(n)).encode("utf-8")


def table(s_tokens: range, r_tokens: range) -> dict[str, str]:
    return {**{f"t{k}": f"L{k % 5}" for k in s_tokens}, **{f"r{k}": f"L{k % 5}" for k in r_tokens}}


MODEL_0 = table(range(10), range(10))
ROUNDS = {1: table(range(5), range(10)), 2: table(range(15), range(12)), 3: table(range(20), range(5)),
          4: table(range(20), range(12))}


class _ChainBase(pack.ChooseTaskAndBase):
    """Test only: the base model is the campaign's chain head (its table and its files), as the pack's chain-head
    stage would hand it over."""

    files: list[dict] = []
    table: dict = {}

    def run(self, ctx, decision):
        out = super().run(ctx, decision)
        base = {**ctx.project.read_artifact(out["base"]), "table": dict(type(self).table),
                "files": list(type(self).files)}
        out["base"] = ctx.project.write_artifact(ctx.stage or self.name, "base", base, trust_stages.SCHEMA_MODEL_REF)
        return out

    def check(self, ctx, outputs):
        return []


class _TableTrain(pack.Train):
    """Test only: the round's candidate is the table the test chose for it, written to a file."""

    table: dict = {}
    where: Path | None = None

    def run(self, ctx, decision):
        out = super().run(ctx, decision)
        model = {**ctx.project.read_artifact(out["model"]), "table": dict(type(self).table)}
        model["files"] = write_model(type(self).where, type(self).table)
        out["model"] = ctx.project.write_artifact(ctx.stage or self.name, "model", model,
                                                  trust_stages.SCHEMA_MODEL_REF)
        return out


def write_model(where: Path, tab: dict, name: str | None = None) -> list[dict]:
    body = canonical_json(tab)
    d = where / (name or sha256_bytes(body).removeprefix("sha256:")[:16])
    d.mkdir(parents=True, exist_ok=True)
    (d / "table.json").write_bytes(body)
    return [{"path": str(d / "table.json"), "sha256": sha256_bytes(body)}]


def files_of(record: dict) -> list[list[str]]:
    return sorted([os.path.basename(f["path"]), f["sha256"]] for f in record["files"])


@skip_unless_linux
class CampaignEndToEndTest(KeeperProject, unittest.TestCase):
    def setUp(self) -> None:
        self.start()
        classes = (pack.ProfileData, _ChainBase, pack.BuildTrainSet, pack.WriteRecipe, pack.Smoke, _TableTrain)
        eps = [_StageEP(c.name, c) for c in classes]
        for mod, attr, value in ((stage_mod, "_plugin_entry_points", lambda: list(eps)),
                                 (trust_stages, "_scenario_entry_points", lambda: [_ScenarioEP()])):
            real = getattr(mod, attr)
            setattr(mod, attr, value)
            self.addCleanup(setattr, mod, attr, real)
        trust_stages._reset_scenario_snapshot()
        self.addCleanup(trust_stages._reset_scenario_snapshot)
        for cls, attr in ((_ChainBase, "files"), (_ChainBase, "table"), (_TableTrain, "table"),
                          (_TableTrain, "where")):
            self.addCleanup(setattr, cls, attr, getattr(cls, attr))
        _TableTrain.where = self.tmp / "models"
        self.data_dir = self.tmp / "data"                 # the person's files: outside the campaign directory
        self.data_dir.mkdir()
        self.outputs: list[str] = []                      # everything the CLI printed
        self.refusals: list[dict] = []                    # every refusal the CLI or the driver got

    # ---- helpers --------------------------------------------------------------------------------------------------

    def cli(self, *argv: str, want: int | None = 0) -> dict:
        """`gatedtrain --json <argv>` in this process; stderr must stay empty (AN-1)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch("sys.stdin", io.StringIO("")):
            code = cli.main(["--json", *argv])
        self.assertEqual(err.getvalue(), "", argv)
        doc = json.loads(out.getvalue())
        self.assertEqual(doc["exit"], code)
        if want is not None:
            self.assertEqual(code, want, doc)
        self.outputs.append(out.getvalue())
        if doc.get("problems"):
            self.refusals.append(doc["problems"])
        return doc

    def cli_text(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch("sys.stdin", io.StringIO("")):
            code = cli.main(list(argv))
        self.outputs += [out.getvalue(), err.getvalue()]
        if code == 0:
            self.assertEqual(err.getvalue(), "", argv)          # a command that succeeds writes nothing to stderr
        return code, out.getvalue(), err.getvalue()

    def file(self, name: str, raw: bytes) -> Path:
        path = self.data_dir / name
        path.write_bytes(raw)
        return path

    def listing(self, name: str) -> list[str]:
        d = self.kp.state / name
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []

    def sealed_inputs(self) -> set[str]:
        found: set[str] = set()
        for items in (self.kp.state / "sets").glob("*/items.json"):
            found |= {i["input"] for i in json.loads(items.read_bytes())}
        return found

    def assert_no_leak_words(self, value, what: str) -> None:
        text = json.dumps(value)
        self.assertEqual(LEAK.findall(text), [], f"{what}: {text[:2000]}")

    def round(self, root: Path, n: int, head: tuple[list[dict], dict], upto: str = "gate"):
        """Approve and open round n through the CLI, then run its project through the stage machine up to `upto`.
        Returns the project."""
        doc = self.cli("campaign", "approve", str(root), "--yes")
        self.assertEqual(doc["data"]["round"], n)
        # the goal names the round: a project's id hashes its document, whose creation time has one-second
        # resolution, so two round projects made in one second with one goal would share an id
        proj = create_project(root / f"round{n}", goal=f"lookup, round {n}", data=self.target,
                              pipeline=str(pack.SCENARIO.pipeline), budget={"gpu_hours": 1, "llm_usd": 1})
        bind_project(proj, self.kp.socket)
        doc = self.cli("campaign", "round-open", str(root), "--project", str(proj.root))
        self.assertEqual(doc["data"]["round"], n)
        self.assertEqual(doc["data"]["start_files"], files_of({"files": head[0]}))
        # round-open brought the signed round_open into the project's receipts, so its intake plan is the campaign's
        plan = machine.plan_stage(proj, "intake_seal", registry=stage_mod.stage_registry())
        self.assertTrue(plan.summary.startswith(f"campaign round {n}: "), plan.summary)
        _ChainBase.files, _ChainBase.table = head
        _TableTrain.table = ROUNDS[n]
        for ref in STAGES[:STAGES.index(upto) + 1]:
            self.go(proj, ref)
        return proj

    def status(self, root: Path) -> dict:
        data = self.cli("campaign", "status", str(root))["data"]
        self.assert_no_leak_words(data, "campaign status")
        return data

    # ---- the test -------------------------------------------------------------------------------------------------

    def test_three_round_campaign_cpu(self) -> None:
        start_dir = self.tmp / "models" / "start"
        model0_files = write_model(self.tmp / "models", MODEL_0, "start")
        regression = self.file("regression.jsonl", rows("r", REGRESSION_ROWS))

        # Review Focus 4: too little data is refused before anything is stored, with the row counts and the option.
        small_root = self.tmp / "small-campaign"
        small = self.file("small.jsonl", rows("s", 1834))
        create = ("campaign", "create", "--keeper", str(self.kp.socket), "--scorer", "exact_match", "--round-margin",
                  str(ROUND_MARGIN), "--start-model", str(start_dir), "--max-rounds", "4")
        doc = self.cli(*create, str(small_root), "--data", str(small), "--regression-data", str(regression),
                       "--regression-name", "math", want=3)
        p = doc["problems"][0]
        self.assertEqual((p["rule"], p["field"]), ("AN-6", "accept_inconclusive"))
        for part in ("6,380", "1,834", "458", "4,546", "accept_inconclusive"):
            self.assertIn(part, f"{p['message']} {p['fix']}")
        code, out, err = self.cli_text(*create, str(small_root), "--data", str(small), "--no-regression-guard")
        self.assertEqual((code, out), (3, ""))
        for part in ("6,380", "1,834", "accept_inconclusive"):
            self.assertIn(part, err)
        self.assertEqual((self.listing("intakes"), self.listing("sets"), self.listing("campaigns")), ([], [], []))
        self.assertFalse(small_root.exists())       # a refused create leaves no directory bound to no campaign
        self.refusals.clear()           # the sizing refusal names the plannable effect by design (no sealed set yet)

        # create (6,380 rows and a 3,190-row regression set), confirm
        root = self.tmp / "campaign"
        self.target = self.file("target.jsonl", rows("t", TARGET_ROWS))
        doc = self.cli(*create, str(root), "--data", str(self.target), "--regression-data", str(regression),
                       "--regression-name", "math")
        d = doc["data"]
        self.assertEqual((d["state"], d["n_sealed_each"], [r["n_sealed"] for r in d["regression"]]),
                         ("awaiting_confirmation", 1595, [1595]))
        cid = d["campaign_id"]
        self.cli("campaign", "round-open", str(root), "--project-id", "sha256:" + "0" * 64, want=3)  # not confirmed
        self.cli("campaign", "confirm", str(root), "--yes")
        self.assertEqual(self.status(root)["state"], "open")
        trust = CampaignTrust(root)
        head = (model0_files, MODEL_0)

        # round 1: the round test FAILs (worse on S); no regression test; the head stays
        p1 = self.round(root, 1, head)
        model0 = self.read(p1, "choose_task_and_base", "base")
        self.assertEqual(files_of(model0), files_of({"files": model0_files}))
        self.go(p1, "report")
        self.assertEqual(self.status(root)["rounds"], [{"n": 1, "state": "settled", "accepted": False}])
        with self.assertRaises(Refused) as cm:                   # no regression check after a round that failed
            trust.check_regression(1, arm(model0), arm(self.read(p1, "train", "model")))
        self.assertEqual((cm.exception.problems[0].rule, cm.exception.problems[0].field), ("AN-36", "round"))
        self.refusals.append([pr.line() for pr in cm.exception.problems])

        models = self.kp.state / "campaigns" / cid.removeprefix("sha256:") / "models"
        self.assertEqual(sorted(p.name for p in models.iterdir()), ["model_0.json", "round-1.json"])
        for path in models.iterdir():
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        kept = json.loads((models / "model_0.json").read_bytes())["arm"]
        self.assertEqual(kept, arm(model0))

        # round 2: S passes, R holds: accepted, the head moves. The report stage runs the check in the keeper.
        p2 = self.round(root, 2, head)
        cand2 = self.read(p2, "train", "model")
        self.go(p2, "report")
        again = self.kp.client.call("report", driver_project_id(p2), {})["report"]      # asked again: the same
        self.assertEqual(again, json.loads((p2.root / RECEIPTS).read_text().splitlines()[-1]))
        self.assertEqual(trust.check_regression(2, arm(model0), arm(cand2)), {"held": True})  # by hand: stored
        self.assertEqual(self.status(root)["rounds"][1], {"n": 2, "state": "settled", "accepted": True})
        self.assertEqual(self.status(root)["chain_head"], files_of(cand2))
        head = (cand2["files"], ROUNDS[2])

        # round 3: S passes against round 2's model, R does not hold: not accepted, the head stays at round 2
        p3 = self.round(root, 3, head)
        cand3 = self.read(p3, "train", "model")
        self.assertEqual(files_of(self.read(p3, "choose_task_and_base", "base")), files_of(cand2))
        self.go(p3, "report")
        self.assertEqual(json.loads((models / "model_0.json").read_bytes())["arm"], kept)     # stored once
        status = self.status(root)
        self.assertEqual(status["rounds"], [{"n": 1, "state": "settled", "accepted": False},
                                            {"n": 2, "state": "settled", "accepted": True},
                                            {"n": 3, "state": "settled", "accepted": False}])
        self.assertEqual(status["chain_head"], files_of(cand2))

        # round 4 crashes while the keeper scores its candidate (the test generator raises with the item's input as
        # its message): the attempt settles as not passed, and nothing of the exception leaves the keeper
        self.kp.stop()
        self.kp.env = {"GATEDTRAIN_TEST_GENERATOR": "raise"}
        self.kp.start()
        p4 = self.round(root, 4, head, upto="train")
        with self.assertRaises(Refused) as cm:
            self.go(p4, "evaluate_sealed")
        crash = [pr.line() for pr in cm.exception.problems]
        self.assertIn("(ValueError)", " ".join(crash))                         # the class, not the message
        self.refusals.append(crash)
        self.kp.stop()
        self.kp.env = {}
        self.kp.start()
        self.assertEqual(self.status(root)["rounds"][3], {"n": 4, "state": "settled", "accepted": False})
        doc = self.cli("campaign", "approve", str(root), "--yes", want=3)      # max_rounds and consecutive fails
        self.assertEqual({p["field"] for p in doc["problems"]}, {"max_rounds", "max_consecutive_fails"})

        # close: round 2's model against model_0 on C and R
        final = self.file("final.json", canonical_json(cand2))
        baseline = self.file("baseline.json", canonical_json(model0))
        wrong = self.file("wrong-final.json", canonical_json(model0))
        self.cli("campaign", "close", str(root), "--final", str(wrong), want=3)  # a sent final must be the head
        self.assertEqual(self.status(root)["state"], "open")                    # a refused close stays open
        doc = self.cli("campaign", "close", str(root), "--final", str(final), "--baseline", str(baseline))
        rep = doc["data"]["report"]
        self.assertEqual((rep["headline"], rep["regression_guard"]), ("PASS", "checked"))
        rows_ = [(r["round"], r["state"], r["accepted"], r["reason"], r["not_accepted_by"]) for r in rep["rounds"]]
        self.assertEqual(rows_, [(1, "failed", False, "not_accepted", "round_test"),
                                 (2, "passed", True, "accepted", None),
                                 (3, "passed", False, "not_accepted", "regression"),
                                 (4, "crashed", False, "crashed", "round_test")])
        self.assertIs(rep["closing"]["c"]["passed"], True)
        self.assertEqual([(r["name"], r["held"]) for r in rep["closing"]["regression"]], [("math", True)])
        self.assertEqual(rep["final"]["files"], files_of(cand2))
        r_tests = [a["envelopes"]["claim"]["record"] for a in rep["ledgers"]["regression"][0]["attempts"]]
        self.assertEqual([(c["purpose"], c["round"]) for c in r_tests],
                         [("round", 2), ("round", 3), ("closing", None)])      # once per checked round, then close
        self.assertEqual([r["regression"] is None for r in rep["rounds"]], [True, False, False, True])
        self.assertEqual(self.cli("campaign", "report", str(root))["data"]["report"], rep)
        self.cli_text("campaign", "report", str(root))
        self.cli_text("campaign", "status", str(root))

        # verify: every round project is found and verified; the test keeper runs as the test user, so the report and
        # every signed claim state the same-user mode and the exit is 1 for that reason (as `gatedtrain verify` gives),
        # unless the reader accepts that mode (`--accept-mode same-user`, D3)
        fp = signing.fingerprint(self.public())
        out = verify_campaign(root, keeper=None, fingerprint=fp)
        self.assertEqual((out["anchor"], out["campaign_id"], out["headline"], out["rounds"]),
                         ("fingerprint", cid, "PASS", 4))
        self.assertEqual((out["projects_verified"], out["projects_not_found"]), ([1, 2, 3, 4], []))
        self.assertEqual(out["report_guarantees"], [texts.KEEPER_OWNER_RUN_GUARANTEE])
        self.assertEqual((rep["keeper_mode"], out["effective_mode"]), ("same_user", "same_user"))
        self.assertFalse(campaign_exit_ok(out))
        # the separate-user text alone would not do: the signed claims state same-user too (SAME_USER_RECORDS)
        self.assertFalse(campaign_exit_ok({**out, "report_guarantees": [texts.KEEPER_GUARANTEE]}))
        self.assertIn(SAME_USER_RECORDS, campaign_warnings({**out, "report_guarantees": [texts.KEEPER_GUARANTEE]}))
        doc = self.cli("campaign", "verify", str(root), "--fingerprint", fp, want=1)
        self.assertEqual(doc["problems"], [])
        self.assertEqual(doc["warnings"], [CAMPAIGN_OFFLINE_LIMIT, OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT,
                                           OWNER_RUN_REPORT, texts.MODE_STATED_NOTE,
                                           *(f"round {n} project: {SAME_USER_RECORDS}" for n in (1, 2, 3, 4))])
        doc = self.cli("campaign", "verify", str(root), "--keeper", str(self.kp.socket), want=1)
        self.assertEqual(doc["problems"], [])
        self.assertIn(SAME_USER_KEEPER, doc["warnings"])
        doc = self.cli("campaign", "verify", str(root), "--keeper", str(self.kp.socket), "--accept-mode", "same-user")
        self.assertIs(doc["data"]["accepted_weaker_mode"], True)
        self.cli_text("campaign", "verify", str(root), "--fingerprint", fp)

        # Review Focus 5 on the saved outputs: every signed round record holds exactly the allowlisted keys and no
        # status, reason, effect, interval or exception text; nor do the agent-visible keeper outputs or a refusal
        projects = {1: p1, 2: p2, 3: p3}
        pub = self.public()
        campaign_records = [json.loads(x) for x in (root / "records.jsonl").read_text().splitlines()]
        round_results = [e for e in campaign_records if e["kind"] == "round_result"]
        self.assertEqual([signing.verify(e, pub, kind="round_result")["round"] for e in round_results],
                         [1, 2, 3])
        for n, proj in projects.items():
            receipts = [json.loads(x) for x in (proj.root / RECEIPTS).read_text().splitlines()]
            round_results += [e for e in receipts if e["kind"] == "round_result"]
            self.assertNotIn("gate_summary", [e["kind"] for e in receipts])
            self.assertNotIn("report", [e["kind"] for e in receipts])
            report = json.loads((proj.root / "stages/report/report.json").read_bytes())
            self.assertEqual(set(report) - {"schema", "schema_version", "envelope_sha256"}, ROUND_RESULT_KEYS)
            self.assertEqual(report["round"], n)
            self.assertFalse((proj.root / "stages/report/report.md").exists())
            shown = [e for e in self.kp.client.call("records", driver_project_id(proj), {})
                     if e["kind"] != "registration"]           # the agent's own plan names power by design
            self.assert_no_leak_words(shown, f"round {n} records")
            self.assert_no_leak_words(json.loads((proj.root / "stages/gate/gate_result.json").read_bytes()),
                                      f"round {n} gate record")
        for env in round_results:
            rec = signing.verify(env, pub, kind="round_result")
            self.assertEqual(set(rec), ROUND_RESULT_KEYS)
            text = json.dumps(env)
            for word in FORBIDDEN:
                self.assertNotIn(word, text)
        self.assert_no_leak_words([e for e in self.kp.client.call("campaign_records", cid, {})
                                   if e["kind"] != "campaign_report"],      # the report at close shows them by design
                                  "campaign records")
        self.assertTrue(self.refusals)
        self.assert_no_leak_words(self.refusals, "refusals")

        # no sealed input (S, C or R) in any file of the campaign directory, round projects included, in any keeper
        # output the agent can read, or in anything the CLI printed
        sealed = self.sealed_inputs()
        self.assertGreater(len(sealed), 3 * 1595 - 1)
        # raw strings, whole tokens: `t3-17` is found in any text (JSON, markdown, plain CLI output), `t3-170` is not it
        found = re.compile(r"(?<![\w-])(?:" + "|".join(map(re.escape, sorted(sealed))) + r")(?![\w-])").findall
        one = sorted(sealed)[0]
        self.assertEqual((found(f"a {one}."), found(f"{one}0 x{one}")), ([one], []))
        visible = [*self.outputs, json.dumps(self.refusals)]
        visible.append(json.dumps([self.kp.client.call("records", driver_project_id(p), {})
                                   for p in projects.values()]))
        visible.append(json.dumps(self.kp.client.call("campaign_records", cid, {})))
        visible.append(json.dumps(self.kp.client.call("campaign_status", cid, {})))
        for i, text in enumerate(visible):
            self.assertEqual(found(text), [], f"output {i} holds a sealed input")
        scanned = 0
        for path in root.rglob("*"):                   # every file: JSON, JSONL, YAML, markdown, logs
            if path.is_file():
                text = path.read_text(encoding="utf-8", errors="replace")
                self.assertEqual(found(text), [], f"{path.relative_to(root)} holds a sealed input")
                scanned += 1
        self.assertGreater(scanned, 40)


if __name__ == "__main__":
    unittest.main()
