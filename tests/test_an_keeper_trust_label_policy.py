"""AN-40: `KeeperTrust.intake` sends the label policy the stage states (it took no such argument)."""

import unittest

from gatedtrain.ainative.keeper_trust import KeeperTrust


class IntakeArgsTest(unittest.TestCase):
    def sent(self, **kw):
        seen = {}
        trust = KeeperTrust.__new__(KeeperTrust)
        trust._call = lambda op, args=None: seen.update(op=op, args=args) or {}
        trust.intake(b"x", "sha256:" + "0" * 64, **kw)
        return seen

    def test_the_policy_is_sent_when_given_and_absent_otherwise(self):
        self.assertEqual(self.sent(label_policy="none")["args"]["label_policy"], "none")
        self.assertNotIn("label_policy", self.sent()["args"])


if __name__ == "__main__":
    unittest.main()
