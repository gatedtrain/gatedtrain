"""Test-only scenario pack with a guard scorer, a cluster key and smoke items (AN-41), for the end-to-end tests of the
`clauses` form through a real keeper process and a real project directory.

Like `gatedtrain.testing.synthetic_pack` it is not registered through entry points: `tests/fixtures/ainative/run_cli.py`
injects it into the keeper and CLI subprocesses when `GATEDTRAIN_TEST_PACK=guard`, and `inject_guard_pack` does the same in
the test process. Its items are `{"id", "spk"}` inputs with the label `x`; a model record carries the behaviour of its
generator (`good`: answers the label; `z_pct`: share of items answered `z`, which the guard scorer scores 0.8).

The pipeline is the synthetic one without the training stages: the base model and the candidate are records, not trained.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

from gatedtrain.ainative.project import ArtifactRef
from gatedtrain.ainative.stage import StageContext
from gatedtrain.ainative.trust_stages import SCHEMA_MODEL_REF
from gatedtrain.canonical import file_sha256
from gatedtrain.errors import Problem
from gatedtrain.testing import synthetic_pack as syn

NAME = "guardpack"
GENERATOR = "guardpack.lookup"
PIPELINE = Path(__file__).with_name("guard_pack.yaml")
N_CLUSTERS = 40
GUARD = {"name": "intelligibility", "protects": "the words stay understandable", "max_margin": 0.05}


def rows(n: int = 900, clusters: int = N_CLUSTERS) -> bytes:
    """The project's data file: `n` items over `clusters` clusters (field `spk`), every label `x`."""
    import json
    return b"".join(json.dumps({"input": {"id": f"q-{i}", "spk": f"s{i % clusters}"}, "label": "x"}).encode() + b"\n"
                    for i in range(n))


def generate(model_ref: dict, item: dict, *, sampler=None, seed=None):
    h = int(hashlib.sha256(f"{model_ref['label']}:{item['input']['id']}".encode()).hexdigest()[:8], 16) % 100
    if h < model_ref.get("z_pct", 0):
        return "z"
    return "x" if model_ref.get("good") else "y"


def score_sup(prediction, label) -> float:
    return 1.0 if prediction == label else 0.0


def score_guard(prediction, label) -> float:
    return 0.8 if prediction == "z" else 1.0


_PROVENANCE = {"source": "the fixture's own simulation", "n": 900, "date": "2026-12-01"}


def _decl(fn, sid, **kw) -> dict:
    return {"id": sid, "fn": fn, "code_sha256": file_sha256(Path(__file__)), "planning_sd": 0.5,
            "direction": "higher_is_better", "range": (0.0, 1.0), "what": "exact answers", "unit": "share",
            "continuous": True, "planning_sd_provenance": _PROVENANCE, **kw}


SCORERS = {"sup": _decl(score_sup, "sup.guardpack@0.1"),
           "g1": _decl(score_guard, "g1.guardpack@0.1", guard=GUARD, planning_sd=0.05, what="intact words")}
SMOKE = [{"prediction": "x", "label": "x"}, {"prediction": "y", "label": "x"}, {"prediction": "z", "label": "x"}]


def scenario():
    return SimpleNamespace(name=NAME, generators={GENERATOR: generate}, pipeline=PIPELINE, scorers=SCORERS,
                           batch_generators={}, cluster_key="spk", smoke_items=SMOKE)


class GuardChooseTaskAndBase(syn.ChooseTaskAndBase):
    name = "guard_choose_task_and_base"

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        out = super().run(ctx, decision)
        base = {**syn._meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "base", "z_pct": 10}
        out["base"] = ctx.project.write_artifact(ctx.stage or self.name, "base", base, SCHEMA_MODEL_REF)
        return out

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        return []


class GuardTrain(syn._Base):
    """The candidate: a record that answers every label and loses what the base loses on the guard scorer (nothing)."""

    name = "guard_train"
    inputs = {"train_part": syn.SCHEMA_TRAIN_PART}
    outputs = {"model": SCHEMA_MODEL_REF}
    trains = True

    def plan(self, ctx: StageContext):
        return syn.Proposal(self.name, "make the candidate record (no training)", {}, {})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        model = {**syn._meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "candidate", "good": True, "z_pct": 10}
        return {"model": ctx.project.write_artifact(ctx.stage or self.name, "model", model, SCHEMA_MODEL_REF)}


STAGES = (syn.ProfileData, GuardChooseTaskAndBase, GuardTrain)


class StageEP:
    def __init__(self, cls: type) -> None:
        self.name, self.value, self._cls = cls.name, f"guard_pack:{cls.__name__}", cls

    def load(self) -> type:
        return self._cls


class ScenarioEP:
    name = NAME
    value = "guard_pack:scenario"

    def load(self):
        return scenario()
