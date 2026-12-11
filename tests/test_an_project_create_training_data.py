"""AN-42: `gatedtrain project create --training-data STATEMENT.json` creates a
by-reference project from the statement a pack's tool prints (`{manifest_sha256, size, n_files, overlap_key,
public_items_sha256, key_hashes}`); `create_project` already took it, the command line had no way to pass it."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from test_an_keeper_cli import run

from gatedtrain.ainative import trainingref
from gatedtrain.ainative.project import Project
from gatedtrain.canonical import sha256_bytes
from gatedtrain.testing import synthetic_pack as pack


def statement(n: int = 3) -> dict:
    keys = sorted(trainingref.key_hash(f"ex{i}", None) for i in range(n))
    sha, count = trainingref.manifest(keys)
    return {"manifest_sha256": sha, "size": 1234, "n_files": 2, "overlap_key": trainingref.INPUT_KEY,
            "public_items_sha256": None, "key_hashes": keys}


class CreateWithStatementTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.data = self.tmp / "d.jsonl"
        self.data.write_text('{"input": "a", "label": "x"}\n')

    def create(self, stmt, name="p", raw=None):
        f = self.tmp / f"{name}.json"
        f.write_text(raw if raw is not None else json.dumps(stmt))
        return run(["project", "create", str(self.tmp / name), "--goal", "g", "--data", str(self.data),
                    "--pipeline", str(pack.SCENARIO.pipeline), "--training-data", str(f)])

    def test_the_statement_is_held_and_the_key_list_kept(self):
        code, doc = self.create(statement())
        self.assertEqual(code, 0, doc)
        proj = Project.load(self.tmp / "p")
        self.assertEqual(proj.training_data["size"], 1234)
        self.assertEqual(proj.read_training_keys(), statement()["key_hashes"])

    def test_a_bad_statement_creates_nothing(self):
        bad = {**statement(), "manifest_sha256": "sha256:" + "0" * 64}
        for name, (stmt, raw) in {"wrong_hash": (bad, None), "not_json": (None, "{"), "not_object": (None, "[1]"),
                                  "missing": (None, "{}")}.items():
            with self.subTest(name):
                code, doc = self.create(stmt, name, raw)
                self.assertEqual(code, 3, doc)
                self.assertFalse((self.tmp / name / "project.yaml").exists())

    def test_a_missing_file_is_refused(self):
        code, doc = run(["project", "create", str(self.tmp / "q"), "--goal", "g", "--data", str(self.data),
                         "--pipeline", str(pack.SCENARIO.pipeline), "--training-data", str(self.tmp / "none.json")])
        self.assertEqual(code, 3, doc)

    def test_without_the_flag_nothing_changes(self):
        code, doc = run(["project", "create", str(self.tmp / "r"), "--goal", "g", "--data", str(self.data),
                         "--pipeline", str(pack.SCENARIO.pipeline)])
        self.assertEqual(code, 0, doc)
        self.assertIsNone(Project.load(self.tmp / "r").training_data)


if __name__ == "__main__":
    unittest.main()
