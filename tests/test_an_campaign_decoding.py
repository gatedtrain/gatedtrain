"""The campaign states its decoding mode (SAMPLED-CAMPAIGN-DESIGN section 2.2, K-1): `campaign_open` may carry the
deployment (`{sampler, eval_seeds}`, checked with the registration's own sampler and seed rules), which the keeper
pins from the start; the confirmation sentence must then name the decoding mode, the temperature and the samples per
item, and every round must register that deployment (AN-8). Without a deployment the sentence says that the mode is
not pinned until round 1, and round 1 pins it as before.

`DecodingTextTest` pins the wording; `DeploymentStateTest` runs `KeeperState` in this process;
`DeploymentRoundsTest` runs rounds through the keeper process; `DeploymentCliTest` runs `campaign create
--deployment`.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import unittest
from pathlib import Path

from _keeper import skip_unless_linux

import test_an_campaign_cli as cli_tests
from test_an_campaign_cli import run
from test_an_campaign_enrol import Rounds, approve
from test_an_campaign_ops import CID, REGRESSION, TARGET, raw_open, raw_regression, sentence_for
from test_an_keeper_attempts import DEP
from test_an_keeper_intake import intake_args, project_id
from gatedtrain.ainative import campaign_rules, signing
from gatedtrain.ainative.campaign_client import confirmation_sentence
from gatedtrain.ainative.keeper import texts
from gatedtrain import cli
from gatedtrain.ainative.keeper.state import KeeperState, _deployment as state_deployment
from test_an_campaign_close import Close
from gatedtrain.errors import Refused

# the text pack's round deployment (test data only: gatedtrain itself knows no pack's sampler)
SAMPLED = {"sampler": {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024,
                       "enable_thinking": False}, "eval_seeds": [11, 12, 13, 14]}
GREEDY = {"sampler": {"name": "vllm", "decoding": "greedy", "temperature": 0, "max_new_tokens": 1024,
                      "enable_thinking": False}, "eval_seeds": [11]}
# SAMPLED-CAMPAIGN-DESIGN section 2.2, verbatim
SAMPLED_CLAUSE = ("every model answers with sampled decoding (temperature 0.7, top_p 1, at most 1,024 new tokens, 4 "
                  "samples per item under seeds 11, 12, 13, 14); each score is the mean over the 4 samples, an "
                  "estimate of the expected score under this sampler, not a greedy score")
GREEDY_CLAUSE = ("every model answers with greedy decoding (temperature 0, one sample per item); each score is the "
                 "greedy decoder's score")
NOT_PINNED = "decoding mode not pinned until round 1"


def pinned(dep: dict) -> dict:
    """The keeper's stored form of a deployment (as `_deployment` of a registration gives it)."""
    return {"sampler": dict(dep["sampler"]), "eval_seeds": list(dep["eval_seeds"]),
            "samples_per_item": len(dep["eval_seeds"])}


class DecodingTextTest(unittest.TestCase):
    def test_confirmation_clause_is_the_design_wording(self) -> None:
        self.assertEqual(texts.decoding_confirmation_clause(pinned(SAMPLED)), SAMPLED_CLAUSE)
        self.assertEqual(texts.decoding_confirmation_clause(pinned(GREEDY)), GREEDY_CLAUSE)
        self.assertTrue(texts.decoding_confirmation_clause(None).startswith(NOT_PINNED))

    def test_tokens_name_mode_temperature_and_samples(self) -> None:
        self.assertEqual([v for _, v in texts.decoding_tokens(pinned(SAMPLED))],
                         ["sampled decoding", "temperature 0.7", "4 samples per item"])
        self.assertEqual([v for _, v in texts.decoding_tokens(pinned(GREEDY))],
                         ["greedy decoding", "temperature 0", "one sample per item"])
        self.assertEqual([v for _, v in texts.decoding_tokens(None)], [NOT_PINNED])
        for dep in (pinned(SAMPLED), pinned(GREEDY), None):          # the clause always names its own tokens
            clause = texts.decoding_confirmation_clause(dep)
            for _, value in texts.decoding_tokens(dep):
                self.assertIn(value, clause)

    def test_numbers_are_shown_exactly(self) -> None:
        """The person confirms the exact sampler numbers the keeper pins: the shortest text that reads back as the
        same number (never rounded to six digits), without a trailing `.0`, so the design wording stays."""
        for temperature, top_p, shown_t, shown_p in ((0.123456789, 0.987654321, "0.123456789", "0.987654321"),
                                                     (0.1 + 0.2, 1.0, "0.30000000000000004", "1"),
                                                     (2, 1, "2", "1"), (1e-07, 0.5, "1e-07", "0.5")):
            with self.subTest(temperature=temperature):
                dep = pinned({"sampler": {**SAMPLED["sampler"], "temperature": temperature, "top_p": top_p},
                              "eval_seeds": [11, 12]})
                self.assertEqual(float(shown_t), temperature)
                self.assertIn(f"temperature {shown_t}", [v for _, v in texts.decoding_tokens(dep)])
                for text in (texts.decoding_confirmation_clause(dep), texts.decoding_report_line(dep),
                             texts.decoding_limit_text(dep)):
                    self.assertIn(f"temperature {shown_t}", text)
                for text in (texts.decoding_confirmation_clause(dep), texts.decoding_report_line(dep)):
                    self.assertIn(f"top_p {shown_p}", text)

    def test_sampler_without_top_p_and_one_sample(self) -> None:
        one = {"sampler": {"name": "lookup", "temperature": 1.0, "max_new_tokens": 1}, "eval_seeds": [5]}
        clause = texts.decoding_confirmation_clause(pinned(one))
        self.assertNotIn("top_p", clause)
        self.assertIn("1 sample per item under seed 5", clause)
        self.assertIn("1 sample per item", [v for _, v in texts.decoding_tokens(pinned(one))])


class DeploymentStateTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "state"
        self.dir.mkdir(mode=0o700)
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)

    def refused(self, fn, *a, **kw):
        with self.assertRaises(Refused) as cm:
            fn(*a, **kw)
        return cm.exception.problems[0]

    def listing(self, name: str) -> list[str]:
        d = self.dir / name
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []

    def opened(self, dep: dict | None) -> dict:
        raw_open(self.st, CID, TARGET, **({} if dep is None else {"deployment": dep}))
        raw_regression(self.st, CID, "math", REGRESSION)
        return self.st.campaign_confirmation_plan(CID)

    def test_open_stores_the_deployment_and_the_plan_names_it(self) -> None:
        plan = self.opened(SAMPLED)
        self.assertEqual(plan["deployment"], pinned(SAMPLED))
        self.assertEqual(self.st.campaigns.get(CID)["deployment"], pinned(SAMPLED))     # pinned from the start
        sentence = confirmation_sentence(plan)
        self.assertIn(SAMPLED_CLAUSE, sentence)
        env = self.st.campaign_confirm(CID, sentence, os.getuid())
        rec = signing.verify(env, self.st.key.public_key(), kind="campaign_confirmation")
        self.assertEqual(rec["deployment"], pinned(SAMPLED))
        self.assertEqual(signing.verify(self.st.campaigns.records(CID)[0], self.st.key.public_key(),
                                        kind="campaign_open")["deployment"], pinned(SAMPLED))

    def test_confirmation_without_the_decoding_tokens_refused(self) -> None:
        for dep, clause, tokens in ((SAMPLED, SAMPLED_CLAUSE, ("sampled decoding", "temperature 0.7",
                                                                "4 samples per item")),
                                    (GREEDY, GREEDY_CLAUSE, ("greedy decoding", "temperature 0",
                                                              "one sample per item"))):
            with self.subTest(dep=dep["sampler"].get("decoding", "sampled")):
                self.setUp()
                plan = self.opened(dep)
                good = confirmation_sentence(plan)
                self.assertIn(clause, good)
                p = self.refused(self.st.campaign_confirm, CID, good.replace("; " + clause, ""), os.getuid())
                self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
                self.assertIn("decoding", p.message)
                for token in tokens:
                    p = self.refused(self.st.campaign_confirm, CID, good.replace(token, "x"), os.getuid())
                    self.assertEqual((p.rule, p.field), ("AN-18", "sentence"), token)
                self.st.campaign_confirm(CID, good, os.getuid())

    def test_without_a_deployment_the_sentence_says_it_is_not_pinned(self) -> None:
        plan = self.opened(None)
        self.assertNotIn("deployment", plan)
        self.assertNotIn("deployment", self.st.campaigns.get(CID))
        good = confirmation_sentence(plan)
        self.assertIn(NOT_PINNED, good)
        p = self.refused(self.st.campaign_confirm, CID, good.replace(NOT_PINNED, "x"), os.getuid())
        self.assertEqual((p.rule, p.field), ("AN-18", "sentence"))
        env = self.st.campaign_confirm(CID, good, os.getuid())
        self.assertNotIn("deployment", env["record"])

    def test_bad_deployments_refused_before_storing(self) -> None:
        sampler = SAMPLED["sampler"]
        bad = [("not an object", "deployment"),
               ({"sampler": sampler}, "deployment"),
               ({**SAMPLED, "samples_per_item": 4}, "deployment"),
               ({"sampler": "vllm", "eval_seeds": [1]}, "deployment.sampler"),
               ({"sampler": {**sampler, "temperature": 0}, "eval_seeds": [1]}, "deployment.sampler.temperature"),
               ({"sampler": {**sampler, "decoding": "beam"}, "eval_seeds": [1]}, "deployment.sampler.decoding"),
               ({"sampler": {**sampler, "seed": 3}, "eval_seeds": [1]}, "deployment.sampler.seed"),
               ({"sampler": {**sampler, "enable_thinking": True}, "eval_seeds": [1]},
                "deployment.sampler.enable_thinking"),
               ({"sampler": {k: v for k, v in sampler.items() if k != "name"}, "eval_seeds": [1]},
                "deployment.sampler.name"),
               ({"sampler": sampler, "eval_seeds": []}, "deployment.eval_seeds"),
               ({"sampler": sampler, "eval_seeds": [1, 1]}, "deployment.eval_seeds"),
               ({"sampler": sampler, "eval_seeds": "11"}, "deployment.eval_seeds"),
               ({"sampler": GREEDY["sampler"], "eval_seeds": [11, 12]}, "deployment.eval_seeds"),
               ({"sampler": {**GREEDY["sampler"], "temperature": 0.5}, "eval_seeds": [11]},
                "deployment.sampler.temperature"),
               ({"sampler": {**sampler, "temperature": float("inf")}, "eval_seeds": [1]},   # JSON 1e400, Infinity
                "deployment.sampler.temperature"),
               ({"sampler": {**sampler, "temperature": float("nan")}, "eval_seeds": [1]},
                "deployment.sampler.temperature"),
               ({"sampler": {**sampler, "top_p": float("inf")}, "eval_seeds": [1]}, "deployment.sampler.top_p"),
               ({"sampler": {**sampler, "max_new_tokens": float("inf")}, "eval_seeds": [1]},
                "deployment.sampler.max_new_tokens")]
        for dep, field in bad:
            with self.subTest(dep=dep):
                p = self.refused(raw_open, self.st, CID, TARGET, deployment=dep)
                self.assertEqual(p.rule, campaign_rules.RULE)
                self.assertEqual(p.field, field)
        self.assertEqual(self.listing("intakes"), [])
        self.assertEqual(self.listing("campaigns"), [])

    def test_an_infinite_temperature_is_refused_as_not_finite(self) -> None:
        """An infinite temperature passes "temperature > 0", but no JSON record can carry it: the keeper refuses it
        at the open, before the seal, and says why (it used to fail at signing, after the intake was stored)."""
        dep = {"sampler": {**SAMPLED["sampler"], "temperature": float("inf")}, "eval_seeds": [11]}
        p = self.refused(raw_open, self.st, CID, TARGET, deployment=dep)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "deployment.sampler.temperature"))
        self.assertIn("finite", p.message)
        self.assertEqual((self.listing("intakes"), self.listing("campaigns"), self.listing("sets")), ([], [], []))
        raw_open(self.st, CID, TARGET, deployment=SAMPLED)              # the same data open with a good one

    def test_the_same_open_again_with_another_deployment_refused(self) -> None:
        raw_open(self.st, CID, TARGET, deployment=SAMPLED)
        self.assertEqual(raw_open(self.st, CID, TARGET, deployment=SAMPLED)["campaign_id"], CID)
        p = self.refused(raw_open, self.st, CID, TARGET, deployment=GREEDY)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "campaign"))

    def test_a_confirmation_signed_before_the_decoding_clause_is_still_adopted(self) -> None:
        """An old campaign (no deployment, confirmed by a keeper that did not ask for the decoding clause) keeps
        working: the signed confirmation is adopted at the next start, and round 1 still pins the deployment."""
        plan = self.opened(None)
        old = {k: v for k, v in plan.items() if k != "confirmed"}
        env = signing.sign(self.st.key, "campaign_confirmation",
                           {**old, "sentence": sentence_for(plan).replace(NOT_PINNED, "x"), "peer_uid": os.getuid(),
                            "utc": "2026-11-24T00:00:00Z"})
        self.st.campaigns.append_record(CID, env)
        self.st.close()
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)
        self.assertEqual(self.st.campaign_status(CID)["state"], "open")
        self.assertEqual(self.st.campaigns.get(CID)["confirmation"], signing.envelope_sha256(env))


@skip_unless_linux
class DeploymentRoundsTest(Rounds, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_rounds()

    def test_round_one_must_register_the_confirmed_deployment(self) -> None:
        hotter = {"sampler": {**DEP["sampler"], "temperature": 0.7}, "eval_seeds": list(DEP["eval_seeds"])}
        self.campaign(deployment=hotter)
        plan = self.call("campaign_confirmation_plan", CID, {})
        self.assertEqual(plan["deployment"], pinned(hotter))
        base = self.base(self.start_files)
        pid = project_id("r1")
        self.call("open_project", pid)
        approve(self.kp.client, CID, 1)
        self.call("campaign_round_open", CID, {"project_id": pid})
        r = self.call("intake", pid, intake_args(self.toy()))
        self.train[pid], self.sealed[pid] = r["train_rows"], r["sealed_id"]
        p = self.register_refused(pid, base, DEP)            # round 1 differs from the confirmed deployment
        self.assertEqual((p.rule, p.field), ("AN-8", "registration.sampler.temperature"))
        self.assertIn("confirmed", p.message)
        self.assertEqual(self.entries(pid), [])               # nothing spent
        self.reg[pid] = self.call("register", pid,
                                  {"registration": self.registration(r["sealed_id"], base, dep=hotter)})["hash"]
        from gatedtrain.testing import synthetic_pack as pack
        a1 = self.evaluate(pid, self.cand(pack.fit(self.train[pid], 1.0), "noise"), baseline=base)
        self.gate(pid, a1)
        # the first grant verified the pin and kept it
        doc = json.loads(next((self.kp.state / "campaigns").glob("*/campaign.json")).read_bytes())["campaign"]
        self.assertEqual(doc["deployment"], pinned(hotter))
        self.assertEqual(self.call("campaign_confirmation_plan", CID, {})["deployment"], pinned(hotter))

    def register_refused(self, pid: str, base: dict, dep: dict):
        exc = self.refused("register", pid, {"registration": self.registration(self.sealed[pid], base, dep=dep)})
        self.assertEqual(len(exc.problems), 1)
        return exc.problems[0]

    @staticmethod
    def toy() -> bytes:
        from test_an_campaign_enrol import TOY
        return TOY


@skip_unless_linux
class DeploymentCliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cli_tests.CampaignCliTest.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls) -> None:
        cli_tests.CampaignCliTest.tearDownClass.__func__(cls)

    data = cli_tests.CampaignCliTest.data
    root = cli_tests.CampaignCliTest.root
    create_args = cli_tests.CampaignCliTest.create_args

    def deployment_file(self, doc) -> Path:
        type(self).counter += 1
        path = self.base / f"deployment{self.counter}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def test_create_with_a_deployment_file(self) -> None:
        # a pack's deployment record (with its schema keys) is taken as it is written
        record = {"schema": "gatedtrain.ainative.deployment", "schema_version": 1, **SAMPLED}
        root = self.root()
        code, doc = run(self.create_args(root, self.data(6380), "--no-regression-guard",
                                         "--deployment", str(self.deployment_file(record))))
        self.assertEqual(code, 0, doc)
        self.assertEqual(doc["data"]["deployment"], pinned(SAMPLED))
        self.assertIn(SAMPLED_CLAUSE, doc["data"]["sentence"])
        code, doc = run(["campaign", "confirm", str(root), "--yes"])
        self.assertEqual(code, 0, doc)
        self.assertIn(SAMPLED_CLAUSE, doc["data"]["sentence"])

    def test_create_without_a_deployment_says_not_pinned(self) -> None:
        code, doc = run(self.create_args(self.root(), self.data(6380), "--no-regression-guard"))
        self.assertEqual(code, 0, doc)
        self.assertIsNone(doc["data"]["deployment"])
        self.assertIn(NOT_PINNED, doc["data"]["sentence"])

    def test_bad_deployment_file_refused_before_binding(self) -> None:
        record = {"schema": "gatedtrain.ainative.deployment", **SAMPLED}
        too_big = json.dumps(SAMPLED) + " " * cli.DEPLOYMENT_FILE_MAX_BYTES
        sampler = json.dumps(SAMPLED["sampler"])

        def hot(value: str) -> str:                           # the sampled deployment at temperature `value`
            text = sampler.replace('"temperature": 0.7', f'"temperature": {value}')
            return '{"sampler": %s, "eval_seeds": [11]}' % text
        bad = [("[1]", "--deployment"), ("{", "--deployment"), (json.dumps({**SAMPLED, "extra": 1}), "--deployment"),
               (json.dumps({"sampler": {**SAMPLED["sampler"], "temperature": 0}, "eval_seeds": [1]}),
                "deployment.sampler.temperature"),
               # an infinite temperature (JSON 1e400 or Infinity) passes "temperature > 0"; refused as not finite
               (hot("1e400"), "deployment.sampler.temperature"), (hot("Infinity"), "deployment.sampler.temperature"),
               (json.dumps({**record, "schema_version": 2}), "--deployment"),
               (json.dumps({**record, "schema_version": "1"}), "--deployment"),
               (json.dumps({**record, "schema_version": True}), "--deployment"),
               (too_big, "--deployment")]
        intakes = sorted(p.name for p in (self.kp.state / "intakes").iterdir()) \
            if (self.kp.state / "intakes").is_dir() else []
        for content, field in bad:
            with self.subTest(content=content[:80]):
                path = self.base / "bad-deployment.json"
                path.write_text(content, encoding="utf-8")
                root = self.root()
                code, doc = run(self.create_args(root, self.data(6380), "--no-regression-guard",
                                                 "--deployment", str(path)))
                self.assertEqual(code, 3, doc)
                self.assertEqual((doc["problems"][0]["rule"], doc["problems"][0]["field"]),
                                 (campaign_rules.RULE, field))
                self.assertFalse(root.exists())                       # refused before binding or sending
        self.assertIn("bytes", run(self.create_args(self.root(), self.data(6380), "--no-regression-guard",
                                                    "--deployment", str(path)))[1]["problems"][0]["message"])
        after = sorted(p.name for p in (self.kp.state / "intakes").iterdir()) \
            if (self.kp.state / "intakes").is_dir() else []
        self.assertEqual(after, intakes)                              # the keeper stored nothing


# ---- K-2: the campaign report and its known limits state the estimand ----------------------------------------------

# SAMPLED-CAMPAIGN-DESIGN section 2.2 (report line and known limit, sampled) and GREEDY-FOLLOWUPS-0.6 section 1 (the
# greedy report line and known limit), verbatim but for the sampled limit (below)
SAMPLED_LINE = ("decoding: sampled, temperature 0.7, top_p 1, max_new_tokens 1024, 4 samples per item (seeds 11, 12, "
                "13, 14); scores estimate the expected score under this sampler")
GREEDY_LINE = "decoding: greedy, temperature 0, one sample per item"
# The sampled limit says that the samples are not guaranteed to be bitwise reproducible, with what was observed in
# words true for any pack and sampler (one repeated evaluation differed; one pack's numbers are in docs/ai-native.md),
# and states the design's risk 5 (the sampled baseline's draw is cached and reused).
SAMPLED_LIMIT = ("sampled decoding: each score is the mean of 4 samples per item at temperature 0.7 and estimates the "
                 "expected score under that sampler as the keeper's inference engine runs it; it is not a greedy score "
                 "and must not be compared with one; the samples are not guaranteed to be bitwise reproducible across "
                 "runs (one repeated sampled evaluation in a second container differed), so another run may draw a "
                 "different sample of the same quantity; the interval includes this sampling noise because each "
                 "item's score already contains it; the sampled baseline's draw is cached by file hash and reused across rounds")
GREEDY_LIMIT = ("greedy decoding: the score is the greedy decoder's score on the sealed items, not comparable with a "
                "sampled score; determinism was checked by one control seed in the same container (AN-26), not across "
                "processes")
# the synthetic pack's greedy deployment (one seed, temperature 0)
SYN_GREEDY = {"sampler": {"name": "greedy", "decoding": "greedy", "temperature": 0, "max_new_tokens": 1},
              "eval_seeds": [11]}


class DecodingReportTextTest(unittest.TestCase):
    def test_report_line_and_limit_are_the_design_wording(self) -> None:
        self.assertEqual(texts.decoding_report_line(pinned(SAMPLED)), SAMPLED_LINE)
        self.assertEqual(texts.decoding_report_line(pinned(GREEDY)), GREEDY_LINE)
        self.assertEqual(texts.decoding_limit_text(pinned(SAMPLED)), SAMPLED_LIMIT)
        self.assertEqual(texts.decoding_limit_text(pinned(GREEDY)), GREEDY_LIMIT)
        self.assertIn("not pinned", texts.decoding_report_line(None))
        self.assertIn("no decoding mode was pinned", texts.decoding_limit_text(None))

    def test_the_signed_sampled_limit_holds_no_pack_measurement(self) -> None:
        """Every sampled campaign report signs this text, whatever its pack and sampler: no count of one pack's
        measurement may be in it (they are in docs/ai-native.md, measured for the text pack)."""
        self.assertIsNone(re.search(r"\d", texts.SAMPLED_NOT_REPRODUCIBLE), texts.SAMPLED_NOT_REPRODUCIBLE)
        self.assertIn(texts.SAMPLED_NOT_REPRODUCIBLE, texts.decoding_limit_text(pinned(SAMPLED)))
        self.assertIn(texts.SAMPLED_NOT_REPRODUCIBLE, texts.decoding_limit_text(pinned(DEP)))

    def test_campaign_known_limits_state_the_decoding_in_both_modes(self) -> None:
        for dep, text in ((pinned(SAMPLED), SAMPLED_LIMIT), (pinned(GREEDY), GREEDY_LIMIT),
                          (None, texts.decoding_limit_text(None))):
            limits = texts.campaign_known_limits("g", s_attempts=1, regression=None, deployment=dep)
            self.assertEqual([x for x in limits if x["id"] == "decoding"], [{"id": "decoding", "text": text}])


class DecodingReportTest(Close, unittest.TestCase):
    def setUp(self) -> None:
        self.setUp_campaign()

    def decoding(self, rep: dict) -> tuple[dict, str]:
        (limit,) = [x for x in rep["known_limits"] if x["id"] == "decoding"]
        return rep["decoding"], limit["text"]

    def test_report_states_the_confirmed_sampled_deployment(self) -> None:
        self.campaign(deployment=DEP)
        rep = self.report(self.close(self.accepted_round()))
        line = ("decoding: sampled, temperature 1, max_new_tokens 1, 2 samples per item (seeds 11, 12); scores "
                "estimate the expected score under this sampler")
        self.assertEqual(self.decoding(rep), ({"deployment": pinned(DEP), "pinned_by": "confirmation", "text": line},
                                              texts.decoding_limit_text(pinned(DEP))))
        self.assertIn("the mean of 2 samples per item at temperature 1 ", self.decoding(rep)[1])
        # the regression and closing tests ran under the confirmed deployment
        self.assertEqual(len(rep["registrations"]), 3)
        for env in rep["registrations"]:
            self.assertEqual(state_deployment(env["record"]["registration"]), pinned(DEP))
        self.assertIn(line, cli._report_lines(rep))

    def test_an_old_campaign_states_the_deployment_round_one_pinned(self) -> None:
        self.campaign()
        rep = self.report(self.close(self.accepted_round()))
        dec, limit = self.decoding(rep)
        self.assertEqual((dec["deployment"], dec["pinned_by"]), (pinned(DEP), "first_round"))
        self.assertEqual(limit, texts.decoding_limit_text(pinned(DEP)))

    def test_greedy_campaign_states_the_greedy_estimand(self) -> None:
        self.campaign(deployment=SYN_GREEDY, dep=SYN_GREEDY)
        rep = self.report(self.close(self.accepted_round()))
        self.assertEqual(rep["headline"], "PASS")
        self.assertEqual(self.decoding(rep), ({"deployment": pinned(SYN_GREEDY), "pinned_by": "confirmation",
                                               "text": GREEDY_LINE}, GREEDY_LIMIT))

    def test_nothing_pinned_when_no_round_was_granted(self) -> None:
        self.campaign()
        rep = self.report(self.close())
        self.assertEqual(rep["headline"], "no_gain_found")
        self.assertEqual(self.decoding(rep), ({"deployment": None, "pinned_by": None,
                                               "text": texts.decoding_report_line(None)},
                                              texts.decoding_limit_text(None)))


if __name__ == "__main__":
    unittest.main()
