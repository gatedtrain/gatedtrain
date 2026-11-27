import unittest

from gatedtrain.ainative import campaign_rules as cr
from gatedtrain.ainative.alpha_investing import INITIAL_WEALTH


def admit(**over):
    args = dict(rounds_submitted=0, consecutive_fails=0, caps=cr.Caps(), s_wealth=INITIAL_WEALTH,
                r_wealths=[INITIAL_WEALTH], gpu_hours_left=10.0, round_gpu_hours=1.0, closing_gpu_hours=1.0,
                any_passed=False)
    args.update(over)
    return cr.admit_round(**args)


class CampaignRulesTest(unittest.TestCase):
    def test_failed_bids_from_fresh_wealth(self):
        got = cr.failed_bids(0.0475)
        self.assertEqual(len(got), 3)
        for a, b in zip(got, [0.02375, 0.01159, 0.00573]):
            self.assertAlmostEqual(a, b, places=5)

    def test_after_a_pass_four_more(self):
        self.assertEqual(len(cr.failed_bids(0.0975)), 4)

    def test_the_campaign_rule_id_is_not_the_eval_tree_rule_id(self):
        from gatedtrain.ainative import evaltree

        self.assertEqual(cr.RULE, "AN-37")
        self.assertNotEqual(cr.RULE, evaltree.RULE)

    def test_admitted_when_all_clear(self):
        self.assertEqual(admit(), [])

    def test_refuse_when_max_rounds_reached(self):
        problems = admit(rounds_submitted=3)
        self.assertEqual([p.rule for p in problems], ["AN-37"])
        self.assertEqual(problems[0].field, "max_rounds")

    def test_refuse_after_two_consecutive_fails(self):
        problems = admit(consecutive_fails=2)
        self.assertEqual(problems[0].field, "max_consecutive_fails")

    def test_refuse_when_r_could_not_fund_closing_after_worst_case_fail(self):
        self.assertEqual(admit(r_wealths=[0.0475]), [])
        self.assertEqual(admit(r_wealths=[0.0475, 0.0104])[0].field, "r_wealth")

    def test_refuse_when_gpu_below_round_plus_closing_reserve(self):
        self.assertEqual(admit(gpu_hours_left=2.0), [])
        self.assertEqual(admit(gpu_hours_left=1.9)[0].field, "gpu_hours")

    def test_refuse_when_s_cannot_bid(self):
        self.assertEqual(admit(s_wealth=0.005)[0].field, "s_wealth")

    def test_ceiling_8_cannot_be_raised(self):
        caps = cr.Caps(max_rounds=20, ceiling=20)
        self.assertEqual(admit(rounds_submitted=8, caps=caps)[0].field, "max_rounds")
        self.assertEqual(admit(rounds_submitted=7, caps=caps, s_wealth=0.0975), [])

    def test_problem_text_has_no_numbers_from_sealed_data(self):
        problems = admit(rounds_submitted=3, consecutive_fails=2, s_wealth=0.0051, r_wealths=[0.0104],
                         gpu_hours_left=0.5)
        self.assertGreaterEqual(len(problems), 4)
        for p in problems:
            text = f"{p.message} {p.fix}"
            for secret in ("0.0051", "0.0104", "0.5"):
                self.assertNotIn(secret, text)
            self.assertTrue(p.fix)
            self.assertEqual(p.rule, "AN-37")


if __name__ == "__main__":
    unittest.main()
