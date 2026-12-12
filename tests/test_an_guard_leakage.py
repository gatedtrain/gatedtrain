"""AN-41 (design 05 §18.13.4), step 3: what the driver can learn from one attempt of a project with guards.

The driver is told PASS, NOT_PASSED or CRASHED. FAIL, INCONCLUSIVE and MISSING are not told apart, and which clause
failed is observable through nothing the driver reads: not the status, not the crash text, not any field of the signed
records the keeper appends to the project's records (the pattern of `tests/test_an_campaign_leakage.py`: the bytes
after an attempt that failed on the guard equal those after an attempt that failed on the superiority clause).
The signed gate record, which holds each clause, is not among them (in same-user keeper mode the agent's own account can
read the keeper's state; the report states that limit).
"""

from __future__ import annotations

import copy
import json
import os
import unittest

from _keeper import skip_unless_linux

from test_an_guard_scoring import BASE, BAD_GUARD, GOOD, SAME, Scoring, arm, record
from gatedtrain.ainative import guards, trust_stages
from gatedtrain.ainative.keeper.protocol import RefusedAfterSpend
from gatedtrain.errors import Refused

EDGE = {**record("clone", good=True, z_pct=10), "variant": "base"}    # the guard's scores equal the base's: zero width
SMALL_GAIN = record("smallgain", gain_pct=3, z_pct=10)      # a gain of 0.02 against the margin 0.05: FAIL
BOTH_FAIL = record("bothfail", z_pct=90)                    # no gain and a lost guard
NON_PASS = {"guard FAIL": BAD_GUARD, "guard INCONCLUSIVE": EDGE, "superiority INCONCLUSIVE": SAME,
            "superiority FAIL (small gain)": SMALL_GAIN, "both FAIL": BOTH_FAIL}
STRIP = {"utc", "candidate_model_sha256", "wealth_before", "key_fingerprint"}    # a key per keeper state


def strip(x):
    """A record without the fields that differ between two candidates by construction: the candidate's own hash and
    the clock."""
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in STRIP and k not in ("signature", "sig")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


@skip_unless_linux
class DriverSeesThreeStatuses(Scoring):
    def visible(self, candidate: dict):
        """Everything the driver can read after `evaluate` and `gate` of one candidate: the claim response, the gate
        summary and settle, and every record of the project's records file."""
        h = self.state.register(self.pid, self.reg())["hash"]
        att = self.state.evaluate(self.pid, h, arm(BASE), arm(candidate))
        g = self.state.gate(self.pid, att["attempt_id"])
        return strip({"claim": att, "gate": g, "records": self.state.records(self.pid)})

    def test_every_non_pass_gives_the_driver_the_same_bytes(self):
        seen = {}
        for name, cand in NON_PASS.items():
            self.tearDown_state()
            self.setUp()
            seen[name] = self.visible(cand)
            self.assertEqual(seen[name]["gate"]["summary"]["record"]["status"], "NOT_PASSED", name)
        first = next(iter(seen.values()))
        for name, v in seen.items():
            self.assertEqual(v, first, name)

    def tearDown_state(self):
        self.state.close()

    def test_the_gate_record_the_clauses_and_the_failed_status_are_not_in_what_the_driver_reads(self):
        for name, cand in NON_PASS.items():
            self.tearDown_state()
            self.setUp()
            seen = self.visible(cand)
            # the registration and the confirmation are the driver's own words; the keeper's answers are not
            answers = [r for r in seen["records"] if r["kind"] not in ("registration", "metric_confirmation")]
            text = json.dumps({"claim": seen["claim"], "gate": seen["gate"], "records": answers})
            for secret in ("intelligibility", "superiority", "FAIL", "INCONCLUSIVE", "MISSING", "clauses",
                           "gate_record", "ci_lower", "delta_hat"):
                self.assertNotIn(secret, text, f"{name}: {secret}")

    def test_the_statuses_are_pass_not_passed_and_crashed_only(self):
        self.assertEqual(self.visible(GOOD)["gate"]["summary"]["record"]["status"], "PASS")
        self.assertEqual({guards.driver_status(s, crashed) for s in ("PASS", "FAIL", "INCONCLUSIVE", "MISSING")
                          for crashed in (False, True)}, {"PASS", "NOT_PASSED", "CRASHED"})
        self.assertEqual(guards.driver_status("FAIL"), guards.driver_status("INCONCLUSIVE"))
        self.assertEqual(guards.driver_status("MISSING"), "NOT_PASSED")
        self.assertEqual(guards.driver_status("MISSING", crashed=True), "CRASHED")

    def crash(self, candidate: dict):
        h = self.state.register(self.pid, self.reg())["hash"]
        with self.assertRaises(RefusedAfterSpend) as cm:
            self.state.evaluate(self.pid, h, arm(BASE), arm(candidate))
        e = cm.exception
        answers = [r for r in self.state.records(self.pid) if r["kind"] not in ("registration", "metric_confirmation")]
        return strip({"problems": [(p.rule, p.field, p.message, p.fix) for p in e.problems],
                      "result": e.result, "records": answers})

    def test_the_crash_is_the_same_for_each_scorer_and_names_no_clause(self):
        guard = self.crash(record("c1", good=True, boom=True))
        self.tearDown_state()
        self.setUp()
        sup = self.crash(record("c2", good=True, kaboom=True))
        self.assertEqual(guard, sup)                              # the scorers raise ValueError and KeyError
        text = json.dumps(guard)
        for secret in ("ValueError", "KeyError", "intelligibility", "superiority", "g1.t41s", "sup.t41s", "boom"):
            self.assertNotIn(secret, text)
        self.assertEqual(guard["result"]["summary"]["record"]["status"], "CRASHED")

    def test_a_value_out_of_a_scorers_range_crashes_alike_for_each_scorer(self):
        guard = self.crash(record("w1", good=True, wild=True))
        self.tearDown_state()
        self.setUp()
        sup = self.crash(record("w2", good=True, wildsup=True))
        self.assertEqual(guard, sup)

    def test_the_report_status_is_the_one_the_driver_was_told_and_the_clauses_are_in_the_gate_result(self):
        _, att, g = self.run_attempt(BAD_GUARD)
        rep = self.state.report(self.pid)["report"]["record"]
        self.assertEqual(rep["status"], g["summary"]["record"]["status"])      # the driver's own check compares them
        self.assertEqual(rep["status"], "NOT_PASSED")
        self.assertEqual([c["name"] for c in rep["gate_result"]["clauses"]], ["superiority", "intelligibility"])

    def test_the_driver_check_takes_the_three_statuses_for_a_registration_with_guards_and_four_otherwise(self):
        multi = self.reg()
        single = {k: v for k, v in multi.items() if k not in ("clauses",)}
        single["clause"] = multi["clauses"][0]
        self.assertEqual(trust_stages.gate_statuses(multi), ("PASS", "NOT_PASSED", "CRASHED"))
        self.assertEqual(trust_stages.gate_statuses(single), ("PASS", "FAIL", "INCONCLUSIVE", "MISSING"))


if __name__ == "__main__":
    unittest.main()
