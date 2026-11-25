"""CampaignStore: signed campaign records and the campaign files under the keeper state directory (K3)."""

from __future__ import annotations

import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path

from gatedtrain.ainative import signing
from gatedtrain.ainative.keeper.campaigns import CampaignStore
from gatedtrain.ainative.keeper.state import KeeperState
from gatedtrain.errors import Refused

CID = "sha256:" + "a" * 64
CID2 = "sha256:" + "b" * 64
SET_S = "sha256:" + "5" * 64
SET_S2 = "sha256:" + "6" * 64


def doc(sealed: str = SET_S) -> dict:
    return {"target_sealed_id": sealed, "status": "open", "max_rounds": 3}


class TestCampaignStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name) / "state"
        self.dir.mkdir(mode=0o700)
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)
        self.store = CampaignStore(self.st)

    def reopen(self) -> CampaignStore:
        self.st.close()
        self.st = KeeperState(self.dir, owner_uid=os.getuid())
        self.addCleanup(self.st.close)
        return CampaignStore(self.st)

    def test_campaign_roundtrip_and_modes(self) -> None:
        self.assertEqual(self.store.open(CID, doc()), doc())
        self.store.put_round(CID, 2, {"state": "planned"})
        self.store.put_round(CID, 1, {"state": "passed"})
        env = signing.sign(self.st.key, "campaign_open", {"campaign_id": CID})
        self.store.append_record(CID, env)
        self.store.append_record(CID, env)          # already there: not appended twice
        self.assertEqual(self.store.get(CID), doc())
        self.assertEqual(self.store.rounds(CID), [{"state": "passed"}, {"state": "planned"}])
        self.assertEqual(self.store.records(CID), [env])
        self.assertTrue(self.st.has_record(signing.envelope_sha256(env)))
        base = self.dir / "campaigns" / ("a" * 64)
        for path in (base, base / "rounds"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700, path)
        for path in (base / "campaign.json", base / "rounds" / "1.json", base / "records.jsonl"):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path)
        again = self.reopen()
        self.assertEqual(again.get(CID), doc())
        self.assertEqual(again.by_target_set(SET_S), CID)
        self.assertTrue(self.st.has_record(signing.envelope_sha256(env)))

    def test_torn_last_record_line_is_dropped_at_start(self) -> None:
        self.store.open(CID, doc())
        env = signing.sign(self.st.key, "round_open", {"n": 1})
        self.store.append_record(CID, env)
        rec = self.dir / "campaigns" / ("a" * 64) / "records.jsonl"
        with open(rec, "ab") as f:
            f.write(b'{"schema": "gatedtrain.ainative.sig')
        again = self.reopen()
        self.assertEqual(again.records(CID), [env])
        self.assertTrue(rec.read_bytes().endswith(b"\n"))

    def test_one_campaign_per_target_set(self) -> None:
        self.assertIsNone(self.store.by_target_set(SET_S))
        self.store.open(CID, doc())
        self.assertEqual(self.store.by_target_set(SET_S), CID)
        with self.assertRaises(Refused) as cm:
            self.store.open(CID2, doc())
        self.assertEqual(cm.exception.problems[0].rule, "AN-35")
        self.assertIsNone(self.store.by_target_set(SET_S2))
        self.store.open(CID2, doc(SET_S2))
        self.assertEqual(self.store.open(CID, doc(SET_S2)), doc())    # same id: the stored one, no change

    def test_unknown_campaign_and_bad_ids_refused(self) -> None:
        with self.assertRaises(Refused):
            self.store.get(CID)
        with self.assertRaises(Refused):
            self.store.open("not-a-sha", doc())
        self.store.open(CID, doc())
        with self.assertRaises(Refused):
            self.store.put_round(CID, 0, {})

    def test_unfinished_open_is_dropped_at_start(self) -> None:
        # a crash between making the campaign folder and renaming campaign.json into place
        empty = self.dir / "campaigns" / ("c" * 64)
        empty.mkdir(mode=0o700, parents=True)
        temp = self.dir / "campaigns" / ("d" * 64)
        temp.mkdir(mode=0o700)
        (temp / ".campaign.json.k2x9.tmp").write_bytes(b'{"schema"')
        again = self.reopen()
        self.assertFalse(empty.exists())
        self.assertFalse(temp.exists())
        self.assertIsNone(again.by_target_set(SET_S))
        again.open(CID, doc())
        self.assertEqual(again.get(CID), doc())

    def test_campaign_files_without_document_refused_at_start(self) -> None:
        for name in ("records.jsonl", "rounds", "other.txt"):
            with self.subTest(name=name):
                base = self.dir / "campaigns" / ("e" * 64)
                base.mkdir(mode=0o700, parents=True)
                if name == "rounds":
                    (base / name).mkdir()
                else:
                    (base / name).write_bytes(b"x\n")
                self.st.close()
                with self.assertRaises(Refused):
                    KeeperState(self.dir, owner_uid=os.getuid())
                shutil.rmtree(base)
                self.st = KeeperState(self.dir, owner_uid=os.getuid())
                self.addCleanup(self.st.close)

    def test_round_file_names_are_plain_numbers(self) -> None:
        self.store.open(CID, doc())
        self.store.put_round(CID, 1, {"state": "passed"})
        rounds = self.dir / "campaigns" / ("a" * 64) / "rounds"
        (rounds / "01.json").write_bytes((rounds / "1.json").read_bytes())
        (rounds / "0.json").write_bytes((rounds / "1.json").read_bytes())
        self.assertEqual(self.store.rounds(CID), [{"state": "passed"}])

    def test_links_refused(self) -> None:
        self.store.open(CID, doc())
        base = self.dir / "campaigns" / ("a" * 64)
        target = Path(self._tmp.name) / "elsewhere"
        target.mkdir()
        os.symlink(target / "r.jsonl", base / "records.jsonl")
        env = signing.sign(self.st.key, "round_open", {"n": 1})
        with self.assertRaises(OSError):
            self.store.append_record(CID, env)
        self.assertEqual(list(target.iterdir()), [])
        os.symlink(target, base / "rounds")
        with self.assertRaises(Refused):
            self.store.put_round(CID, 1, {})
        self.assertEqual(list(target.iterdir()), [])
        (base / "campaign.json").unlink()
        os.symlink(target / "c.json", base / "campaign.json")
        with self.assertRaises(Refused):
            self.store.get(CID)


if __name__ == "__main__":
    unittest.main()
