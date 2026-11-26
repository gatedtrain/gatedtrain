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
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.errors import Refused

# the text pack's round deployment (test data only: gatedtrain itself knows no pack's sampler)
SAMPLED = {"sampler": {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024,
                       "enable_thinking": False}, "eval_seeds": [11, 12, 13, 14]}
GREEDY = {"sampler": {"name": "vllm", "decoding": "greedy", "temperature": 0, "max_new_tokens": 1024,
                      "enable_thinking": False}, "eval_seeds": [11]}
# SAMPLED-CAMPAIGN-DESIGN section 2.2, verbatim
SAMPLED_CLAUSE = ("every model answers with sampled decoding (temperature 0.7, top_p 1, at most 1,024 new tokens, 4 "
                  "samples per item under seeds 11, 12, 13, 14); each score is the mean over the 4 samples, an estimate "
                  "of the expected score under this sampler, not a greedy score")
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
                "deployment.sampler.temperature")]
        for dep, field in bad:
            with self.subTest(dep=dep):
                p = self.refused(raw_open, self.st, CID, TARGET, deployment=dep)
                self.assertEqual(p.rule, campaign_rules.RULE)
                self.assertEqual(p.field, field)
        self.assertEqual(self.listing("intakes"), [])
        self.assertEqual(self.listing("campaigns"), [])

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
        for content in ("[1]", "{", json.dumps({**SAMPLED, "extra": 1}),
                        json.dumps({"sampler": {**SAMPLED["sampler"], "temperature": 0}, "eval_seeds": [1]})):
            with self.subTest(content=content):
                path = self.base / "bad-deployment.json"
                path.write_text(content, encoding="utf-8")
                root = self.root()
                code, doc = run(self.create_args(root, self.data(6380), "--no-regression-guard",
                                                 "--deployment", str(path)))
                self.assertEqual(code, 3, doc)
                self.assertEqual(doc["problems"][0]["rule"], campaign_rules.RULE)
                self.assertFalse((root / "campaign.json").exists())


if __name__ == "__main__":
    unittest.main()
