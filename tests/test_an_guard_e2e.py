"""AN-41 and report schema 4 (design 05 §18.13.4, §18.13.6): a project with a guard clause, end to end through the command
line against a real keeper process, then `verify` on the real project directory (not stub envelopes).

Every call is a subprocess of `tests/fixtures/ainative/run_cli.py --json ...` with `GATEDTRAIN_TEST_PACK=guard`, which serves
the guard fixture pack (`tests/fixtures/ainative/guard_pack.py`: a superiority scorer, a guard scorer with a declared planning
SD provenance, a cluster key and smoke items). The keeper is a subprocess of the test user (`tests/_keeper.py`), so `verify
--keeper` exits 1 with the same-user warning, as in `test_an_keeper_e2e.py`; the fingerprint anchor is used for the tampering
cases because the keeper's own record list would refuse a re-signed record first.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _keeper import KeeperProcess, skip_unless_linux
from _support import FIXTURES, cli_env

sys.path.insert(0, str(FIXTURES / "ainative"))
import guard_pack                                                           # noqa: E402  (the fixture pack)

from gatedtrain.ainative import report4, signing                            # noqa: E402
from gatedtrain.ainative.keeper_trust import RECEIPTS                       # noqa: E402

WRAPPER = FIXTURES / "ainative" / "run_cli.py"
EXIT_OK, EXIT_NOT_PASS, EXIT_REFUSED = 0, 1, 3
SUP_MARGIN, GUARD_MARGIN = 0.05, 0.02
DECISION = {"metric_confirmed": True, "scorer": "sup", "margin": SUP_MARGIN,
            "guards": [{"scorer": "g1", "margin": GUARD_MARGIN}]}
STAGES = ("intake_seal", "profile_data", "choose_task_and_base")
AFTER = ("preregister", "train", "evaluate_sealed", "gate", "report")
REPORT_JSON = "stages/report/report.json"
REPORT_MD = "stages/report/report.md"


@skip_unless_linux
class GuardProjectEndToEndTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="gk-e2e-")
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.env = {**cli_env(), "GATEDTRAIN_TEST_PACK": "guard"}
        self.kp = KeeperProcess(env={"GATEDTRAIN_TEST_PACK": "guard"})
        self.kp.__enter__()
        self.addCleanup(self.kp.__exit__, None, None, None)
        self.data = self.tmp / "data.jsonl"
        self.data.write_bytes(guard_pack.rows())
        self._n = 0

    def cli(self, *args: str, expect: int | None = EXIT_OK) -> dict:
        proc = subprocess.run([sys.executable, str(WRAPPER), "--json", *args], cwd=self.tmp, env=self.env,
                              capture_output=True, text=True, timeout=600)
        where = f"{args!r}\nstdout: {proc.stdout[-3000:]}\nstderr: {proc.stderr[-3000:]}"
        self.assertEqual(proc.stderr, "", where)
        doc = json.loads(proc.stdout)
        if expect is not None:
            self.assertEqual(proc.returncode, expect, where)
        return doc

    def decision(self, doc: dict) -> str:
        self._n += 1
        path = self.tmp / f"decision-{self._n}.json"
        path.write_text(json.dumps(doc))
        return str(path)

    def stage(self, root: Path, ref: str, decision: dict | None = None, expect: int | None = EXIT_OK) -> dict:
        if decision is None:
            decision = {"intake_seal": {"accept_inconclusive": True}, "preregister": DECISION}.get(ref)
        extra = ["--decision", self.decision(decision)] if decision else []
        return self.cli("project", "run", str(root), ref, *extra, expect=expect)

    def project(self) -> Path:
        root = self.tmp / "proj"
        self.cli("project", "create", str(root), "--goal", "lookup", "--data", str(self.data),
                 "--pipeline", str(guard_pack.PIPELINE), "--keeper", str(self.kp.socket))
        for ref in STAGES:
            self.stage(root, ref)
        self.cli("keeper", "confirm", str(root), "--decision", self.decision(DECISION), "--yes")
        for ref in AFTER:
            self.stage(root, ref)
        return root

    def fingerprint(self) -> str:
        return signing.fingerprint(signing.load_public_pem(
            self.kp.client.call("hello", None, {})["public_pem"].encode("ascii")))

    @staticmethod
    def read(root: Path, rel: str) -> dict:
        return json.loads((root / rel).read_text())

    # tests ------------------------------------------------------------------------------------------------------------
    def test_a_guard_project_passes_and_its_directory_verifies(self):
        root = self.project()
        report = self.read(root, REPORT_JSON)
        self.assertEqual((report["schema_version"], report["status"]), (4, "PASS"))
        self.assertEqual(report["features"], [report4.GUARDS])
        clauses = report[report4.GUARDS]["clauses"]
        self.assertEqual([(c["name"], c["role"], c["status"]) for c in clauses],
                         [("superiority", "superiority", "PASS"), ("intelligibility", "guard", "PASS")])
        self.assertEqual(clauses[1]["planning_sd_provenance"], guard_pack.SCORERS["g1"]["planning_sd_provenance"])
        self.assertTrue(all(c["n_effective_clusters"] <= c["n_clusters"] for c in clauses), clauses)
        md = (root / REPORT_MD).read_text()
        self.assertIn("source: the fixture's own simulation, n 900, 2026-12-01", md)
        doc = self.cli("verify", str(root), "--keeper", str(self.kp.socket), expect=EXIT_NOT_PASS)
        self.assertEqual(doc["problems"], [], doc)              # every signed record checks; the same-user keeper is a warning
        self.assertEqual((doc["data"]["anchor"], doc["data"]["fingerprint"]), ("keeper", self.fingerprint()))
        doc = self.cli("verify", str(root), "--fingerprint", self.fingerprint(), expect=EXIT_NOT_PASS)
        self.assertEqual((doc["problems"], doc["data"]["anchor"]), ([], "fingerprint"))

    def resign_report(self, root: Path, edit) -> None:
        """Replace the report with `edit(report)` re-signed by the keeper's key, in the receipts and in report.json (what
        an owner-uid attacker could do in a same-user keeper)."""
        key = signing.load_private_key(self.kp.state / "keeper.key")
        lines = [json.loads(x) for x in (root / RECEIPTS).read_bytes().splitlines() if x]
        out = []
        for env in lines:
            if env["kind"] == "report":
                env = signing.sign(key, "report", edit(dict(env["record"])))      # the report is its own signed record
                (root / REPORT_JSON).write_text(json.dumps(env["record"]))
            out.append(env)
        (root / RECEIPTS).write_bytes(b"".join(json.dumps(e).encode() + b"\n" for e in out))

    def verify_refused(self, root: Path, field: str) -> None:
        doc = self.cli("verify", str(root), "--fingerprint", self.fingerprint(), expect=EXIT_REFUSED)
        self.assertEqual(doc["problems"][0]["rule"], "AN-14", doc)
        self.assertIn(field, doc["problems"][0]["field"], doc)

    def test_a_report_that_hides_the_guard_capability_is_refused(self):
        root = self.project()
        self.resign_report(root, lambda r: {**r, "features": []})
        self.verify_refused(root, ".features")

    def test_a_report_without_a_known_limit_of_its_fields_is_refused(self):
        root = self.project()
        self.resign_report(root, lambda r: {**r, "known_limits": [x for x in r["known_limits"]
                                                                  if x["id"] != "guard_intervals"]})
        self.verify_refused(root, ".known_limits")

    def test_a_report_that_edits_a_clause_text_of_the_limits_is_refused(self):
        root = self.project()
        self.resign_report(root, lambda r: {**r, "known_limits": [{**x, "text": x["text"] + " (fine)"}
                                                                  if x["id"] == "guard_visibility" else x
                                                                  for x in r["known_limits"]]})
        self.verify_refused(root, ".known_limits")


if __name__ == "__main__":
    unittest.main()
