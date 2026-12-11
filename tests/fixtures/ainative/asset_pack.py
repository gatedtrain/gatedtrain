"""Test-only scenario pack whose base model is an AN-38 `base_weights` asset (a `baseline_asset` generator), for the
end-to-end tests of a baseline-asset project through the command line and a real keeper process.

Like `guard_pack.py` it is injected by `run_cli.py` (`GATEDTRAIN_TEST_PACK=asset`) and is not registered through entry points.
It is the synthetic batch generator (a lookup table in `table.json`) declared with the asset `base` as its baseline: the base
model's reference lists no files, the keeper runs the baseline arm from an empty model directory, and the generator reads the
base table from `/assets/base` (`asset_handler`, the fake keeper runtime's container). The candidate is a table fitted on the
train rows and listed as one file of the project.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from gatedtrain.ainative.project import ArtifactRef
from gatedtrain.ainative.stage import Proposal, StageContext
from gatedtrain.ainative.trust_stages import SCHEMA_DEPLOYMENT, SCHEMA_MODEL_REF, SCHEMA_TRAIN_PART
from gatedtrain.canonical import sha256_bytes
from gatedtrain.errors import Problem
from gatedtrain.testing import synthetic_pack as syn

ASSET = "base"
PIPELINE = Path(__file__).with_name("asset_pack.yaml")
BATCH = dataclasses.replace(syn.BATCH, assets=(ASSET,), baseline_asset=ASSET)
CANDIDATE_DIR = "candidate"


def scenario():
    base = syn.SCENARIO
    return syn.Scenario(base.name, {}, PIPELINE, base.scorers, {syn.BATCH_GENERATOR: BATCH})


def table_bytes(table: dict) -> bytes:
    return syn._table_bytes(table)


def asset_handler(spec, host_path) -> int:
    """The keeper's inference container on the fake runtime: the synthetic batch generator; the baseline arm's model
    directory is empty, so it reads the base table from the asset mounted at `/assets/base`."""
    import subprocess
    from pathlib import Path as P

    model = P(host_path("/in/model"))
    table_dir = model if (model / "table.json").exists() else P(host_path("/assets/" + ASSET))
    argv = [sys.executable, str(syn.BATCH.script), "--items", str(host_path("/in/items.jsonl")),
            "--sampler", str(host_path("/in/sampler.json")), "--model", str(table_dir), "--out", str(host_path("/out"))]
    proc = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    sys.stdout.write(proc.stdout.decode("utf-8", "replace"))
    return proc.returncode


class AssetChooseTaskAndBase(syn.ChooseTaskAndBase):
    """The base model is the asset: its reference names the batch generator and lists no files."""

    name = "asset_choose_task_and_base"

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        syn._read(ctx, "profile")
        deployment = {**syn._meta(SCHEMA_DEPLOYMENT), "sampler": dict(syn.SAMPLER), "eval_seeds": list(syn.EVAL_SEEDS)}
        base = {**syn._meta(SCHEMA_MODEL_REF), "generator": syn.BATCH_GENERATOR, "label": "base"}
        return {"deployment": ctx.project.write_artifact(ctx.stage or self.name, "deployment", deployment, SCHEMA_DEPLOYMENT),
                "base": ctx.project.write_artifact(ctx.stage or self.name, "base", base, SCHEMA_MODEL_REF)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        base = ctx.project.read_artifact(outputs["base"])
        if base.get("generator") != syn.BATCH_GENERATOR or "files" in base:
            return [Problem("SYN-1", "base", "the base model is not the asset's record without files", "rerun the stage")]
        return []


class AssetTrain(syn._Base):
    """The candidate: a lookup table fitted on the train rows (no noise), written as one file under the project."""

    name = "asset_train"
    inputs = {"train_part": SCHEMA_TRAIN_PART}
    outputs = {"model": SCHEMA_MODEL_REF}
    trains = True

    def plan(self, ctx: StageContext):
        return Proposal(self.name, "fit the lookup table on the train rows (CPU)", {}, {})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        rows = syn._rows(syn._read(ctx, "train_part"), "train_part")
        data = table_bytes(syn.fit(rows, 0.0))
        out = Path(ctx.project.root) / CANDIDATE_DIR
        out.mkdir(exist_ok=True)
        path = out / "table.json"
        path.write_bytes(data)
        path.chmod(0o644)
        model = {**syn._meta(SCHEMA_MODEL_REF), "generator": syn.BATCH_GENERATOR, "label": "candidate",
                 "files": [{"path": str(path), "sha256": sha256_bytes(data)}]}
        return {"model": ctx.project.write_artifact(ctx.stage or self.name, "model", model, SCHEMA_MODEL_REF)}


STAGES = (syn.ProfileData, AssetChooseTaskAndBase, AssetTrain)


class StageEP:
    def __init__(self, cls: type) -> None:
        self.name, self.value, self._cls = cls.name, f"asset_pack:{cls.__name__}", cls

    def load(self) -> type:
        return self._cls


class ScenarioEP:
    name = syn.SCENARIO.name
    value = "asset_pack:scenario"

    def load(self):
        return scenario()
