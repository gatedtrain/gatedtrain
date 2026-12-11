"""AN-40 (label-free items): `intake_seal` with `{"label_policy": "none"}` through the command line and a real keeper process
(found with a video pack). The driver's `KeeperTrust.intake` had no `label_policy` parameter (a TypeError),
and after the keeper sealed the set the stage parsed the file again without the policy and refused the null labels."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _keeper import KeeperProcess, skip_unless_linux
from _support import FIXTURES, cli_env

WRAPPER = FIXTURES / "ainative" / "run_cli.py"


@skip_unless_linux
class LabelFreeIntakeTest(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(prefix="gt-lf-")
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.kp = KeeperProcess()
        self.kp.__enter__()
        self.addCleanup(self.kp.__exit__, None, None, None)
        self.data = self.tmp / "data.jsonl"
        self.data.write_bytes(b"".join(json.dumps({"input": f"tok{i % 20}-{i}", "label": None}).encode() + b"\n"
                                       for i in range(1000)))

    def cli(self, *args, expect=0):
        p = subprocess.run([sys.executable, str(WRAPPER), "--json", *args], cwd=self.tmp, env=cli_env(),
                           capture_output=True, text=True, timeout=600)
        self.assertEqual((p.returncode, p.stderr), (expect, ""), p.stdout[-2000:] + self.kp.output()[-1500:])
        return json.loads(p.stdout)

    def test_a_label_free_file_is_taken_in_and_sealed_through_the_keeper(self):
        root = self.tmp / "proj"
        from gatedtrain.testing import synthetic_pack as pack
        self.cli("project", "create", str(root), "--goal", "lookup", "--data", str(self.data),
                 "--pipeline", str(pack.SCENARIO.pipeline), "--keeper", str(self.kp.socket))
        d = self.tmp / "d.json"
        d.write_text(json.dumps({"accept_inconclusive": True, "label_policy": "none"}))
        self.cli("project", "run", str(root), "intake_seal", "--decision", str(d))
        train = json.loads((root / "stages/intake_seal/train_part.json").read_text())
        self.assertGreater(train["n"], 0)
        self.assertTrue(all(r["label"] is None for r in train["rows"]))


if __name__ == "__main__":
    unittest.main()
