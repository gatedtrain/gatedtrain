"""Campaign ops of the keeper: open (S and C sealed from one target file), regression sets, the person's confirmation
and the status view (design section 5.2, 5.4a, 5.5; K4).

Most tests call `KeeperState` directly; `CampaignOpsSocketTest` runs the ops through `KeeperProcess`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from _keeper import KeeperProcess, skip_unless_linux

from gatedtrain import gates
from gatedtrain.ainative import sealed_eval, signing
from gatedtrain.ainative.keeper import texts
from gatedtrain.ainative.alpha_investing import INITIAL_WEALTH, PLANNING_ALPHA
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Refused

CID = "sha256:" + hashlib.sha256(b"campaign-1").hexdigest()
CID2 = "sha256:" + hashlib.sha256(b"campaign-2").hexdigest()
START = [{"name": "model.safetensors", "sha256": "sha256:" + "1" * 64},
         {"name": "config.json", "sha256": "sha256:" + "2" * 64}]
CLAIM = {"scorer": "exact_match", "scorer_params": {}, "direction": "higher_is_better", "round_margin": 0.0,
         "closing_margin": 0.0}


def data(n: int, tag: str = "t") -> bytes:
    return "".join(json.dumps({"input": f"{tag}-question-{i}", "label": str(i % 7)}) + "\n"
                   for i in range(n)).encode("utf-8")


def open_args(raw: bytes, **kw) -> dict:
    args = {"data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": sha256_bytes(raw),
            "claim": dict(CLAIM), "caps": {"max_rounds": 3, "max_consecutive_fails": 2}, "gpu_hours": 4.0,
            "start_files": [dict(f) for f in START]}
    args.update(kw)
    return args


def reg_args(name: str, raw: bytes, **kw) -> dict:
    return {"name": name, "data_b64": base64.b64encode(raw).decode("ascii"), "data_sha256": sha256_bytes(raw), **kw}


def plan_mde(n: int, mde: float = 0.05) -> float:
    pilot = {"sigma": sealed_eval.PILOT_SIGMA, "source": sealed_eval.PILOT_SOURCE}
    return gates.plan(sealed_eval.power_clause(PLANNING_ALPHA, mde=mde), pilot, n_available=n)["mde"]


def raw_open(st: KeeperState, campaign: str, raw: bytes, **kw) -> dict:
    """`campaign_open` with the args as the socket op passes them."""
    a = open_args(raw, **kw)
    return st.campaign_open(campaign, base64.b64decode(a.pop("data_b64")), **a)


def raw_regression(st: KeeperState, campaign: str, name: str, raw: bytes, **kw) -> dict:
    a = reg_args(name, raw, **kw)
    return st.campaign_add_regression(campaign, base64.b64decode(a.pop("data_b64")), **a)


def sentence_for(doc: dict) -> str:
    """A confirmation sentence that names every value the keeper requires; `doc` is the keeper's campaign document
    before its first round, or its `campaign_confirmation_plan` (the target's values under `target`)."""
    claim, caps = doc["claim"], doc["caps"]
    target = doc.get("target", doc)
    parts = [f"target {target['data_sha256']} with S and C of {target['n_sealed_each']:,} items each, scorer "
             f"{claim['scorer']} ({claim['direction']}), round margin {claim['round_margin']:g} and closing margin "
             f"{claim['closing_margin']:g}",
             f"at most {caps['max_rounds']} rounds, a stop after {caps['max_consecutive_fails']} failed in a row",
             f"GPU budget {doc['gpu_hours']:g} hours",
             "start files " + ", ".join(f"{name} {sha}" for name, sha in doc["start_files"])]
    if doc["accept_inconclusive"]:
        parts.append("the sets may be too small (accept_inconclusive)")
    if doc["regression"] == "waived":
        parts.append("other abilities are not checked (no-regression-guard)")
    else:
        for x in doc["regression"]:
            parts.append(f"regression set {x['name']} {x['data_sha256']} with {x['n_sealed']:,} items, scorer "
                         f"{x['scorer']}, margin {x['margin']:g}")
    parts.append(texts.decoding_confirmation_clause(doc.get("deployment")))     # K-1: the decoding mode
    return "I confirm " + "; ".join(parts) + "."


TARGET = data(6380)
REGRESSION = data(3190, "r")


class CampaignOpsTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "state"
        self.dir.mkdir(mode=0o700)
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def reopen(self) -> None:
        self.st.close()
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def refused(self, fn, *a, **kw):
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        return cm.exception.problems[0]

    def listing(self, name: str) -> list[str]:
        d = self.dir / name
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []

    def sealed_inputs(self, sealed_id: str) -> set[str]:
        items = json.loads((self.dir / "sets" / sealed_id.removeprefix("sha256:") / "items.json").read_bytes())
        return {i["input"] for i in items}

    # ---- open -----------------------------------------------------------------------------------------------------

    def test_too_little_data_refused_before_storing(self) -> None:        # Review Focus 4
        p = self.refused(raw_open, self.st, CID, data(1834))
        self.assertEqual(p.rule, "AN-6")
        self.assertEqual(p.field, "accept_inconclusive")
        text = f"{p.message} {p.fix}"
        for part in ("6,380", "458", "accept_inconclusive", "1,834", "4,546"):
            self.assertIn(part, text)
        self.assertIn(f"{plan_mde(458) * 100:.1f}", text)
        self.assertEqual(self.listing("intakes"), [])
        self.assertEqual(self.listing("sets"), [])
        self.assertEqual(self.listing("campaigns"), [])

    def test_too_few_rows_to_split_refused_before_storing(self) -> None:   # K1: 2-3 rows leave 0 per set
        for n in (2, 3):
            p = self.refused(raw_open, self.st, CID, data(n), accept_inconclusive=True)
            self.assertEqual(p.rule, "AN-6")
            self.assertIn(str(n), p.message)
        self.assertEqual(self.listing("intakes"), [])
        self.assertEqual(self.listing("sets"), [])

    def test_bad_args_refused_before_storing(self) -> None:
        bad = [dict(caps={"max_rounds": 9, "max_consecutive_fails": 2}),
               dict(caps={"max_rounds": 3}),
               dict(gpu_hours=0),
               dict(start_files=[]),
               dict(start_files=[START[0], START[0]]),
               dict(start_files=[{"name": "x", "sha256": "abc"}]),
               dict(claim={**CLAIM, "direction": "lower_is_better"}),
               dict(claim={**CLAIM, "closing_margin": 0.9}),
               dict(claim={k: v for k, v in CLAIM.items() if k != "round_margin"}),
               dict(round_mde=0),
               dict(accept_inconclusive="yes")]
        for kw in bad:
            with self.subTest(kw=kw):
                self.refused(raw_open, self.st, CID, TARGET, **kw)
        self.assertEqual(self.listing("intakes"), [])
        self.assertEqual(self.listing("sets"), [])
        self.assertEqual(self.listing("campaigns"), [])

    def test_accept_inconclusive_plans_largest_effect(self) -> None:
        r = raw_open(self.st, CID, data(2400), accept_inconclusive=True)
        power = r["power"]
        self.assertEqual(power["n_sealed"], 600)
        self.assertFalse(power["conclusive_expected"])
        self.assertAlmostEqual(power["mde"], plan_mde(600))
        self.assertAlmostEqual(power["mde"], 0.0815, delta=0.0005)
        self.assertEqual(len(self.sealed_inputs(r["s_sealed_id"])), 600)
        self.assertEqual(len(self.sealed_inputs(r["c_sealed_id"])), 600)
        self.assertEqual(len(r["train_rows"]), 1200)
        self.assertTrue(self.st.campaigns.get(CID)["accept_inconclusive"])

    def test_6380_rows_seal_two_sets(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        self.assertEqual(set(r), {"campaign_id", "s_sealed_id", "c_sealed_id", "train_rows", "sealed_summary",
                                  "power", "reused"})
        self.assertEqual(r["campaign_id"], CID)
        self.assertIs(r["reused"], False)
        self.assertNotEqual(r["s_sealed_id"], r["c_sealed_id"])
        self.assertEqual(r["power"]["n_sealed"], 1595)
        self.assertEqual(r["power"]["n_needed"], 1595)
        self.assertTrue(r["power"]["conclusive_expected"])
        self.assertEqual(r["power"]["target_mde"], 0.05)
        self.assertEqual(r["sealed_summary"]["n"], 1595)
        self.assertEqual(r["sealed_summary"]["manifest_sha256"], r["s_sealed_id"])
        self.assertEqual(r["sealed_summary"]["closing"]["n"], 1595)
        self.assertEqual(r["sealed_summary"]["closing"]["manifest_sha256"], r["c_sealed_id"])
        self.assertEqual(len(r["train_rows"]), 6380 - 2 * 1595)
        self.assertEqual(self.listing("intakes"), [sha256_bytes(TARGET).removeprefix("sha256:") + ".json"])
        self.assertEqual(len(self.listing("sets")), 2)
        doc = self.st.campaigns.get(CID)
        self.assertEqual(doc["target_sealed_id"], r["s_sealed_id"])
        self.assertEqual(doc["closing_sealed_id"], r["c_sealed_id"])
        self.assertEqual(doc["chain_head"], sorted([f["name"], f["sha256"]] for f in START))
        self.assertEqual(doc["status"], "open")
        self.assertIsNone(doc["confirmation"])
        kinds = [e["kind"] for e in self.st.campaigns.records(CID)]
        self.assertEqual(kinds, ["campaign_open"])
        # the same open again returns the same result; it survives a restart
        self.assertEqual(raw_open(self.st, CID, TARGET), r)
        self.reopen()
        self.assertEqual(raw_open(self.st, CID, TARGET), r)

    def test_train_rows_exclude_c(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        train = {row["input"] for row in r["train_rows"]}
        s, c = self.sealed_inputs(r["s_sealed_id"]), self.sealed_inputs(r["c_sealed_id"])
        self.assertEqual(train & s, set())
        self.assertEqual(train & c, set())
        self.assertEqual(s & c, set())
        self.assertEqual(len(train | s | c), 6380)

    def test_second_campaign_on_same_data_refused_open_and_closed(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        p = self.refused(raw_open, self.st, CID2, TARGET)
        self.assertEqual(p.rule, "AN-37")
        doc = self.st.campaigns.get(CID)
        self.st.campaigns.update(CID, {**doc, "status": "closed"})
        p = self.refused(raw_open, self.st, CID2, TARGET)
        self.assertEqual(p.rule, "AN-37")
        # the same rows in another order (another file) hold sealed inputs: refused by count
        reordered = b"".join(reversed(TARGET.splitlines(keepends=True)))
        p = self.refused(raw_open, self.st, CID2, reordered)
        self.assertEqual(p.rule, "AN-16")
        self.assertIn("3,190", p.message)
        self.assertEqual(len(self.listing("sets")), 2)
        self.assertEqual(self.st.campaigns.by_target_set(r["s_sealed_id"]), CID)

    def test_campaign_id_uniqueness_is_by_target_set_not_by_id(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        # another driver document (other caps) on the same data is another id: still refused, by the target set
        p = self.refused(raw_open, self.st, CID2, TARGET, caps={"max_rounds": 2, "max_consecutive_fails": 1})
        self.assertEqual(p.rule, "AN-37")
        self.assertEqual(self.st.campaigns.by_target_set(r["s_sealed_id"]), CID)
        # the same id with other settings is refused, not silently answered with the stored campaign
        p = self.refused(raw_open, self.st, CID, TARGET, gpu_hours=9.0)
        self.assertEqual(p.rule, "AN-37")
        # the same id on other data is refused before anything is stored
        p = self.refused(raw_open, self.st, CID, data(6380, "other"))
        self.assertEqual(p.rule, "AN-37")
        self.assertEqual(len(self.listing("intakes")), 1)
        self.assertEqual(len(self.listing("sets")), 2)

    def test_project_data_cannot_become_a_campaign(self) -> None:
        pid = "sha256:" + "9" * 64
        self.st.open_project(pid)
        self.st.intake(pid, TARGET, sha256_bytes(TARGET))
        p = self.refused(raw_open, self.st, CID, TARGET)
        self.assertEqual(p.rule, "AN-16")
        self.assertEqual(self.listing("campaigns"), [])

    # ---- regression sets -----------------------------------------------------------------------------------------

    def test_regression_set_sealed(self) -> None:
        raw_open(self.st, CID, TARGET)
        r = raw_regression(self.st, CID, "math", REGRESSION)
        self.assertEqual(set(r), {"regression_sealed_id", "train_rows", "power"})
        self.assertEqual(r["power"]["n_sealed"], 1595)
        self.assertEqual(len(r["train_rows"]), 1595)
        reg = self.st.campaigns.get(CID)["regression"]
        self.assertEqual([(x["name"], x["sealed_id"], x["margin"]) for x in reg],
                         [("math", r["regression_sealed_id"], 0.05)])
        self.assertEqual(raw_regression(self.st, CID, "math", REGRESSION), r)      # the same again

    def test_regression_too_small_refused_with_rows(self) -> None:
        raw_open(self.st, CID, TARGET)
        p = self.refused(raw_regression, self.st, CID, "math", data(3000, "r"))
        self.assertEqual(p.rule, "AN-6")
        self.assertIn("3,190", p.message)
        p = self.refused(raw_regression, self.st, CID, "math", REGRESSION, margin=0.03)
        self.assertEqual(p.rule, "AN-6")
        self.assertIn("8,858", p.message)
        self.assertEqual(len(self.listing("sets")), 2)

    def test_regression_inputs_overlapping_s_or_c_refused_count_only(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        sealed = sorted(self.sealed_inputs(r["s_sealed_id"]))[:3] + sorted(self.sealed_inputs(r["c_sealed_id"]))[:2]
        rows = [json.loads(line) for line in REGRESSION.decode().splitlines()]
        rows += [{"input": s, "label": "x"} for s in sealed]
        mixed = "".join(json.dumps(x) + "\n" for x in rows).encode("utf-8")
        p = self.refused(raw_regression, self.st, CID, "math", mixed)
        self.assertEqual(p.rule, "AN-16")
        self.assertIn("5 of the 3,195", p.message)
        for s in sealed:
            self.assertNotIn(s, f"{p.message} {p.fix}")
        self.assertEqual(len(self.listing("sets")), 2)
        self.assertEqual(self.st.campaigns.get(CID)["regression"], [])

    def test_fourth_regression_set_refused(self) -> None:
        raw_open(self.st, CID, TARGET)
        for k in range(3):
            raw_regression(self.st, CID, f"r{k}", data(3190, f"r{k}"))
        p = self.refused(raw_regression, self.st, CID, "r3", data(3190, "r3"))
        self.assertEqual((p.rule, p.field), ("AN-37", "regression"))
        self.assertEqual(len(self.listing("sets")), 5)

    def test_regression_name_unique(self) -> None:
        raw_open(self.st, CID, TARGET)
        raw_regression(self.st, CID, "math", REGRESSION)
        p = self.refused(raw_regression, self.st, CID, "math", data(3190, "r2"))
        self.assertEqual((p.rule, p.field), ("AN-37", "name"))
        self.assertEqual(len(self.listing("sets")), 3)

    def test_regression_scorer_is_per_set(self) -> None:
        raw_open(self.st, CID, TARGET)
        raw_regression(self.st, CID, "math", REGRESSION)
        raw_regression(self.st, CID, "num", data(3190, "n"), scorer="numeric_match",
                       scorer_params={"abs_tol": 0.5})
        reg = {x["name"]: x for x in self.st.campaigns.get(CID)["regression"]}
        self.assertEqual((reg["math"]["scorer"], reg["math"]["scorer_params"], reg["math"]["direction"]),
                         ("exact_match", {}, "higher_is_better"))
        self.assertEqual(reg["num"]["scorer"], "numeric_match")
        self.assertEqual(reg["num"]["scorer_params"], {"rel_tol": 0.0, "abs_tol": 0.5})
        # the same name with another scorer is another set: refused
        p = self.refused(raw_regression, self.st, CID, "math", REGRESSION, scorer="normalised_match")
        self.assertEqual((p.rule, p.field), ("AN-37", "name"))
        p = self.refused(raw_regression, self.st, CID, "x", data(3190, "x"), scorer="no_such_scorer")
        self.assertEqual(p.field, "scorer")
        self.assertEqual(len(self.listing("sets")), 4)

    # ---- crash recovery -------------------------------------------------------------------------------------------

    def crash_before_campaign_doc(self) -> None:
        """A keeper that stopped after the intake commit and before the campaign document."""
        self.st.close()
        shutil.rmtree(self.dir / "campaigns")
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def test_open_resume_requires_the_settings_the_sets_were_sized_with(self) -> None:
        raw = data(2400)
        r = raw_open(self.st, CID, raw, accept_inconclusive=True)
        self.crash_before_campaign_doc()
        p = self.refused(raw_open, self.st, CID, raw)                       # (reviewer repro)
        self.assertEqual((p.rule, p.field), ("AN-6", "accept_inconclusive"))
        p = self.refused(raw_open, self.st, CID, raw, accept_inconclusive=True, round_mde=0.1)
        self.assertEqual((p.rule, p.field), ("AN-16", "round_mde"))
        p = self.refused(raw_open, self.st, CID, raw, accept_inconclusive=True,
                         claim={**CLAIM, "closing_margin": 0.02})
        self.assertEqual((p.rule, p.field), ("AN-16", "claim.closing_margin"))
        self.assertEqual(self.listing("campaigns"), [])
        self.assertEqual(raw_open(self.st, CID, raw, accept_inconclusive=True), r)   # the same settings resume
        self.assertTrue(self.st.campaigns.get(CID)["accept_inconclusive"])

    def test_regression_resume_requires_the_same_margin(self) -> None:
        raw_open(self.st, CID, TARGET)
        reg = raw_regression(self.st, CID, "math", REGRESSION)
        doc = self.st.campaigns.get(CID)
        self.st.campaigns.update(CID, {**doc, "regression": []})        # stopped before the campaign update
        p = self.refused(raw_regression, self.st, CID, "math", REGRESSION, margin=0.1)
        self.assertEqual((p.rule, p.field), ("AN-16", "margin"))
        self.assertEqual(raw_regression(self.st, CID, "math", REGRESSION), reg)

    def test_confirmation_signed_before_a_crash_is_adopted(self) -> None:
        raw_open(self.st, CID, TARGET)
        raw_regression(self.st, CID, "math", REGRESSION)
        doc = self.st.campaigns.get(CID)
        env = self.st.campaign_confirm(CID, sentence_for(doc), os.getuid())
        self.st.campaigns.update(CID, {**doc, "confirmation": None})     # stopped before the document update
        p = self.refused(self.st.campaign_confirm, CID, sentence_for(doc) + " Yes.", os.getuid())
        self.assertEqual(p.rule, "AN-37")
        self.assertEqual(self.st.campaign_confirm(CID, sentence_for(doc), os.getuid()), env)
        kinds = [e["kind"] for e in self.st.campaigns.records(CID)]
        self.assertEqual(kinds.count("campaign_confirmation"), 1)
        self.assertEqual(self.st.campaigns.get(CID)["confirmation"], signing.envelope_sha256(env))

    # ---- confirmation --------------------------------------------------------------------------------------------

    def test_confirmation_sentence_names_hashes_and_sizes(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        reg = raw_regression(self.st, CID, "math", REGRESSION)
        doc = self.st.campaigns.get(CID)
        good = sentence_for(doc)
        # leaving out any required value is refused
        for left_out in (doc["data_sha256"], sha256_bytes(REGRESSION), "exact_match", " math", "0.05"):
            with self.subTest(left_out=left_out):
                p = self.refused(self.st.campaign_confirm, CID, good.replace(left_out, " "), os.getuid())
                self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
        p = self.refused(self.st.campaign_confirm, CID, good, os.getuid() + 1)
        self.assertEqual((p.rule, p.field), ("AN-18", "peer"))
        env = self.st.campaign_confirm(CID, good, os.getuid())
        self.assertEqual(env["kind"], "campaign_confirmation")
        rec = signing.verify(env, self.st.key.public_key(), kind="campaign_confirmation")
        self.assertEqual(rec["claim"], CLAIM)
        self.assertEqual(rec["caps"], {"max_rounds": 3, "max_consecutive_fails": 2})
        self.assertEqual(rec["gpu_hours"], 4.0)
        self.assertIs(rec["no_regression_guard"], False)
        self.assertEqual(rec["target"], {"data_sha256": sha256_bytes(TARGET), "n_unique": 6380,
                                         "s_sealed_id": r["s_sealed_id"], "c_sealed_id": r["c_sealed_id"],
                                         "n_sealed_each": 1595, "train_rows": 3190, "round_mde": 0.05})
        self.assertEqual(rec["regression"], [{"name": "math", "data_sha256": sha256_bytes(REGRESSION),
                                              "n_unique": 3190, "sealed_id": reg["regression_sealed_id"],
                                              "n_sealed": 1595, "margin": 0.05, "scorer": "exact_match",
                                              "scorer_params": {}, "direction": "higher_is_better"}])
        self.assertEqual(rec["start_files"], sorted([f["name"], f["sha256"]] for f in START))
        self.assertEqual(rec["sentence"], good)
        self.assertEqual(self.st.campaigns.get(CID)["confirmation"], signing.envelope_sha256(env))
        self.assertEqual(self.st.campaign_confirm(CID, good, os.getuid()), env)   # again: the one on record
        self.assertIn(env, self.st.campaigns.records(CID))
        # fixed from now on
        p = self.refused(raw_regression, self.st, CID, "late", data(3190, "late"))
        self.assertEqual(p.rule, "AN-37")

    def test_sizes_match_whole_tokens_only(self) -> None:
        raw_open(self.st, CID, TARGET)
        raw_regression(self.st, CID, "math", REGRESSION)
        doc = self.st.campaigns.get(CID)
        good = sentence_for(doc)
        # the sizes only inside longer numbers, and the zero margins only inside 0.05: refused
        tricky = good.replace("1,595", "11,5950").replace(" 0 ", " 0.05 ")
        p = self.refused(self.st.campaign_confirm, CID, tricky, os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
        hexed = f"{doc['data_sha256']} {sha256_bytes(REGRESSION)} math exact_match 0.05 0.0"
        for digest in (doc["data_sha256"], sha256_bytes(REGRESSION)):
            self.assertNotRegex(digest, "1595")      # (premise of the next check: a size inside a hash)
        p = self.refused(self.st.campaign_confirm, CID, hexed, os.getuid())
        self.assertIn("size", p.message)

    def test_size_inside_a_longer_grouped_number_is_not_named(self) -> None:
        named = KeeperState._named
        for sentence, value in (("x 1,458 y", 458), ("x 11,458", 458), ("S and C of 1,595 each", 595),
                                ("x 2,1,595 y", 1595), ("sizes 1,595,458", 1595)):
            with self.subTest(sentence=sentence, value=value):
                self.assertFalse(named(sentence, value))
        for sentence, value in (("S and C of 1,595 items.", 1595), ("1,595", 1595), ("sizes 1,595, 458", 458),
                                ("(458)", 458), ("x 1595 y", 1595),
                                ("margin 0.05, scorer", 0.05), ("margin 0", 0.0), ("set math,", "math"),
                                ("1,sha256:" + "a" * 64, "sha256:" + "a" * 64)):
            with self.subTest(sentence=sentence, value=value):
                self.assertTrue(named(sentence, value))

    def test_no_regression_set_needs_the_waiver(self) -> None:
        r = raw_open(self.st, CID, TARGET)
        doc = self.st.campaigns.get(CID)
        p = self.refused(self.st.campaign_confirm, CID, sentence_for(doc), os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-18", "regression"))
        self.assertIsNone(self.st.campaigns.get(CID)["confirmation"])
        self.assertEqual(r["campaign_id"], CID)

    def test_waiver_is_recorded_and_named(self) -> None:
        raw_open(self.st, CID, TARGET, no_regression_guard=True)
        doc = self.st.campaigns.get(CID)
        self.assertEqual(doc["regression"], "waived")
        p = self.refused(raw_regression, self.st, CID, "math", REGRESSION)
        self.assertEqual((p.rule, p.field), ("AN-37", "regression"))
        good = sentence_for(doc)
        self.assertIn("no-regression-guard", good)
        p = self.refused(self.st.campaign_confirm, CID, good.replace("no-regression-guard", "no guard"),
                         os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
        env = self.st.campaign_confirm(CID, good, os.getuid())
        rec = env["record"]
        self.assertEqual((rec["regression"], rec["no_regression_guard"]), ("waived", True))
        self.assertIsNone(self.st.campaign_status(CID)["wealth"]["r_can_fund"])
        # the waiver is a setting: the same id without it is another campaign document
        p = self.refused(raw_open, self.st, CID, TARGET)
        self.assertEqual(p.rule, "AN-37")

    def test_accept_inconclusive_must_be_named(self) -> None:
        raw_open(self.st, CID, data(2400), accept_inconclusive=True, no_regression_guard=True)
        doc = self.st.campaigns.get(CID)
        good = sentence_for(doc)
        p = self.refused(self.st.campaign_confirm, CID, good.replace("accept_inconclusive", "accepted"),
                         os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
        self.assertEqual(self.st.campaign_confirm(CID, good, os.getuid())["kind"], "campaign_confirmation")

    # ---- status ---------------------------------------------------------------------------------------------------

    def test_status_has_no_scores(self) -> None:
        raw_open(self.st, CID, TARGET)
        raw_regression(self.st, CID, "math", REGRESSION)
        raw_regression(self.st, CID, "other", data(3190, "o"))
        s = self.st.campaign_status(CID)
        self.assertEqual(set(s), {"state", "chain_head", "rounds", "caps", "wealth", "gpu_hours_used", "keeper_mode",
                                  "modes_seen"})                     # the mode (AN-27, D2): no score
        self.assertEqual(s["state"], "awaiting_confirmation")
        self.assertEqual(s["chain_head"], sorted([f["name"], f["sha256"]] for f in START))
        self.assertEqual(s["rounds"], [])
        self.assertEqual(s["caps"], {"max_rounds": 3, "max_consecutive_fails": 2})
        # one aggregate for the regression sets (their smallest wealth), so no set is singled out
        self.assertEqual(s["wealth"], {"s": INITIAL_WEALTH, "c": INITIAL_WEALTH, "r_can_fund": True})
        self.assertEqual(s["gpu_hours_used"], 0.0)
        self.st.campaigns.put_round(CID, 1, {"n": 1, "state": "failed", "accepted": False, "effect": 0.1,
                                             "interval": [0, 1], "status": "FAIL"})
        self.st.campaign_confirm(CID, sentence_for(self.st.campaigns.get(CID)), os.getuid())
        s = self.st.campaign_status(CID)
        self.assertEqual(s["state"], "open")
        self.assertEqual(s["rounds"], [{"n": 1, "state": "settled", "accepted": False}])    # never FAIL vs INCONCLUSIVE
        text = json.dumps(s)
        for word in ("effect", "interval", "score", "FAIL", "power", "mde", "failed"):
            self.assertNotIn(word, text)

    def test_unknown_campaign_refused(self) -> None:
        p = self.refused(self.st.campaign_status, CID)
        self.assertEqual(p.rule, "AN-37")


@skip_unless_linux
class CampaignOpsSocketTest(unittest.TestCase):
    """The ops through the keeper's socket (`OPS`)."""

    def setUp(self) -> None:
        self.kp = KeeperProcess()
        self.kp.__enter__()
        self.addCleanup(self.kp.__exit__, None, None, None)
        self.client = self.kp.client

    def test_ops_round_trip(self) -> None:
        r = self.client.call("campaign_open", CID, open_args(TARGET))
        self.assertEqual(r["campaign_id"], CID)
        reg = self.client.call("campaign_add_regression", CID, reg_args("math", REGRESSION, scorer="exact_match",
                                                                         scorer_params={}))
        self.assertEqual(reg["power"]["n_sealed"], 1595)
        plan = self.client.call("campaign_confirmation_plan", CID, {})
        self.assertIs(plan["confirmed"], False)
        self.assertEqual((plan["target"]["data_sha256"], plan["target"]["n_sealed_each"]), (sha256_bytes(TARGET), 1595))
        env = self.client.call("campaign_confirm", CID, {"sentence": sentence_for(plan)})
        self.assertEqual(env["kind"], "campaign_confirmation")
        s = self.client.call("campaign_status", CID, {})
        self.assertEqual(s["state"], "open")
        with self.assertRaises(Refused) as cm:
            self.client.call("campaign_status", CID, {"extra": 1})
        self.assertEqual(cm.exception.problems[0].field, "args.extra")
        with self.assertRaises(Refused) as cm:
            self.client.call("campaign_open", CID2, open_args(data(1834, "small")))
        self.assertEqual(cm.exception.problems[0].rule, "AN-6")
        waived = self.client.call("campaign_open", CID2, open_args(data(6380, "w"), no_regression_guard=True))
        self.assertEqual(waived["campaign_id"], CID2)
        self.kp.restart()
        self.client = self.kp.client
        self.assertEqual(self.client.call("campaign_status", CID, {}), s)


if __name__ == "__main__":
    unittest.main()
