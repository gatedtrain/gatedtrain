"""AN-38 (design 05 §18.13.1, "Baseline from a pack-locked policy or base weights", design revision 32): a project whose base
model is a `base_weights` asset runs end to end through the command line against a real keeper process, then `verify`.

Every call is a subprocess of `tests/fixtures/ainative/run_cli.py --json ...` with `GATEDTRAIN_TEST_PACK=asset`
(`tests/fixtures/ainative/asset_pack.py`: the synthetic batch generator declared with `baseline_asset`, a base model reference
without files, a candidate that is one table file). The keeper is a subprocess of the test user with the owner's asset lock and
asset directory (`--asset-lock`, `--asset-dir`) and inference containers on a fake runtime that reads the base table from the
asset mount. No Docker, no GPU.

The two defects that a baseline-asset pack found are reproduced here:
`preregister` compared the registered base model (the asset's manifest hash) with the hash of the base model input, and the
driver compared the keeper's signed claim (the baseline identity is the asset's hash) with the baseline reference's hash.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from _keeper import KeeperProcess, skip_unless_linux
from _support import FIXTURES, cli_env

sys.path.insert(0, str(FIXTURES / "ainative"))
import asset_pack                                                           # noqa: E402  (the fixture pack)

from gatedtrain.ainative import assetlock, signing                          # noqa: E402
from gatedtrain.ainative.keeper import envcheck                             # noqa: E402
from gatedtrain.canonical import canonical_json, sha256_bytes              # noqa: E402

WRAPPER = FIXTURES / "ainative" / "run_cli.py"
EXIT_OK, EXIT_NOT_PASS, EXIT_REFUSED = 0, 1, 3
MARGIN = 0.05
IMAGE = "sha256:" + "1" * 64
TOY = FIXTURES / "ainative" / "toy.jsonl"
BEFORE_CONFIRM = ("intake_seal", "profile_data", "choose_task_and_base")


@skip_unless_linux
class BaselineAssetProjectTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(os.path.realpath(tempfile.mkdtemp(prefix="gt-asset-e2e-")))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        os.chmod(self.tmp, 0o755)
        assets = self.tmp / "assets"
        base = assets / asset_pack.ASSET
        base.mkdir(parents=True)
        for d in (assets, base):
            os.chmod(d, 0o755)
        (base / "table.json").write_bytes(asset_pack.table_bytes({}))        # the base weights: the empty table
        os.chmod(base / "table.json", 0o644)
        lock = self.tmp / "assets.lock.json"
        lock.write_text(json.dumps({
            "schema": assetlock.LOCK_SCHEMA, "schema_version": assetlock.SCHEMA_VERSION,
            "assets": [{"name": asset_pack.ASSET, "kind": "base_weights",
                        "manifest_sha256": envcheck.eval_tree_record(base)["files_sha256"], "licence": "Apache-2.0",
                        "provenance": "the fixture's empty table", "independence": "built without the sealed items",
                        "added_by": "owner", "added_on": "2026-12-01"}]}))
        os.chmod(lock, 0o644)
        fake = self.tmp / "fake-keeper"
        fake.mkdir()
        sock_dir = self.tmp / "dockerd"
        sock_dir.mkdir(mode=0o700)
        (sock_dir / "docker.sock").write_bytes(b"")
        self.env = {**cli_env(), "GATEDTRAIN_TEST_PACK": "asset"}
        self.kp = KeeperProcess(env={"GATEDTRAIN_TEST_PACK": "asset",
                                     "GATEDTRAIN_TEST_KEEPER_RUNTIME": f"fake:{IMAGE}:{fake}"},
                                args=["--inference-image", IMAGE, "--docker-host", f"unix://{sock_dir / 'docker.sock'}",
                                      "--asset-lock", str(lock), "--asset-dir", str(assets)])
        self.kp.__enter__()
        self.addCleanup(self.kp.__exit__, None, None, None)
        self.data = self.tmp / "data.jsonl"
        self.data.write_bytes(TOY.read_bytes())
        self._n = 0

    def cli(self, *args: str, expect: int | None = EXIT_OK) -> dict:
        proc = subprocess.run([sys.executable, str(WRAPPER), "--json", *args], cwd=self.tmp, env=self.env,
                              capture_output=True, text=True, timeout=600)
        where = f"{args!r}\nstdout: {proc.stdout[-3000:]}\nstderr: {proc.stderr[-3000:]}\nkeeper: {self.kp.output()[-2000:]}"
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
        extra = ["--decision", self.decision(decision)] if decision else []
        return self.cli("project", "run", str(root), ref, *extra, expect=expect)

    def to_preregister(self, root: Path) -> None:
        self.cli("project", "create", str(root), "--goal", "lookup", "--data", str(self.data),
                 "--pipeline", str(asset_pack.PIPELINE), "--keeper", str(self.kp.socket))
        for ref in BEFORE_CONFIRM:
            self.stage(root, ref, {"accept_inconclusive": True} if ref == "intake_seal" else None)
        self.cli("keeper", "confirm", str(root), "--decision",
                 self.decision({"metric_confirmed": True, "scorer": "exact_match", "margin": MARGIN}), "--yes")
        self.stage(root, "preregister", {"metric_confirmed": True, "margin": MARGIN})

    def to_report(self, root: Path) -> None:
        self.to_preregister(root)
        for ref in ("train", "evaluate_sealed", "gate", "report"):
            self.stage(root, ref)

    def fingerprint(self) -> str:
        return signing.fingerprint(signing.load_public_pem(
            self.kp.client.call("hello", None, {})["public_pem"].encode("ascii")))

    def test_preregister_accepts_a_registration_whose_base_is_the_assets_manifest(self):
        root = self.tmp / "proj"
        self.to_preregister(root)
        reg = json.loads((root / "stages/preregister/registration.json").read_text())
        held = self.kp.client.call("records", json.loads((root / "trust/keeper.json").read_text())["project_id"], {})
        full = next(e["record"]["registration"] for e in held if e["kind"] == "registration")
        self.assertEqual(full["baseline_asset"], asset_pack.ASSET)
        self.assertEqual(full["base_model"]["model_ref_sha256"], full["generator_assets"][asset_pack.ASSET])
        self.assertEqual(reg["hash"], sha256_bytes(canonical_json(full)))
        base = json.loads((root / "stages/choose_task_and_base/base.json").read_text())
        self.assertNotIn("files", base)                                                 # the base reference lists no files

    def test_a_baseline_asset_project_evaluates_passes_and_verifies(self):
        root = self.tmp / "proj"
        self.to_report(root)
        status = self.cli("project", "status", str(root))
        self.assertEqual({v["status"] for v in status["data"]["stages"].values()}, {"done"})
        report = json.loads((root / "stages/report/report.json").read_text())
        self.assertEqual(report["status"], "PASS")
        self.assertIn("generator_assets", report["features"])
        doc = self.cli("verify", str(root), "--keeper", str(self.kp.socket), expect=EXIT_NOT_PASS)
        self.assertEqual(doc["problems"], [], doc)
        self.assertEqual(doc["data"]["fingerprint"], self.fingerprint())


if __name__ == "__main__":
    unittest.main()
