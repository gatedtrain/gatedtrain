"""Fixes from the two reviews of the 0.8.0 merge (keeper core).

- A campaign id and a project id share one namespace (the `sha256:` ids of the keeper): a campaign whose id is an
  open project's id is refused at `campaign_open`, and a project whose id is a campaign's at `open_project`, both
  before anything is stored (AN-36).
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from test_an_campaign_ops import CID, TARGET, raw_open
from gatedtrain.ainative import campaign_rules
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.errors import Refused


class StateCase(unittest.TestCase):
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
        self.assertEqual(len(cm.exception.problems), 1, cm.exception.problems)
        return cm.exception.problems[0]

    def listing(self, name: str) -> list[str]:
        d = self.dir / name
        return sorted(p.name for p in d.iterdir()) if d.is_dir() else []


class IdNamespaceTest(StateCase):
    def test_a_campaign_id_that_is_a_project_id_is_refused_before_anything_is_stored(self) -> None:
        self.st.open_project(CID)
        p = self.refused(raw_open, self.st, CID, TARGET)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "campaign"))
        self.assertIn("project", p.message)
        self.assertEqual((self.listing("intakes"), self.listing("sets"), self.listing("campaigns")), ([], [], []))

    def test_a_project_id_that_is_a_campaign_id_is_refused(self) -> None:
        raw_open(self.st, CID, TARGET)
        p = self.refused(self.st.open_project, CID)
        self.assertEqual((p.rule, p.field), (campaign_rules.RULE, "project"))
        self.assertIn("campaign", p.message)
        self.assertEqual(self.listing("projects"), [])
        self.assertEqual(raw_open(self.st, CID, TARGET)["campaign_id"], CID)       # the campaign itself still opens


if __name__ == "__main__":
    unittest.main()
