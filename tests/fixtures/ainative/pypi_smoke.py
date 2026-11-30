"""Walk the synthetic scenario pack from `project create` to `project report` with the installed `gatedtrain`.

The CI job `pypi-smoke` (`.github/workflows/pypi-smoke.yml`) runs this file with the Python of a clean virtual
environment that holds only what `pip install gatedtrain` brought from PyPI, so a packaging fault (a missing data file,
a missing dependency, a broken entry point) or a wording drift in a printed result fails there and not for a user.

What it does: it injects the synthetic pack the way `run_cli.py` does (the pack is deliberately not registered as an
entry point), then runs, as `--json` subprocesses, the stages of the pack's pipeline in order, `project status` and
`project report`, and checks the exit codes, the gate and the report text. It needs the CPU only and no network, no
keeper, no container and no GPU: it is step 1 of the AI-native path ("Without a keeper" in docs/ai-native.md), so what it
proves is that the stage machine, the gate and the report work from the published package, not anything about sealing.

Not covered: `gatedtrain-agent do` (the agent is a separate project that this job does not install; the stages are walked
with `project run`, one by one), Docker, a keeper, a GPU.

The last stdout line is one JSON object (the summary). Exit codes: 0 ok; 1 a stage or a check failed; 2 usage (work
directory not empty); 3 the environment is not the one required (`--require-installed`, `--expect-version`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN_CLI = HERE / "run_cli.py"
TOY = HERE / "toy.jsonl"
DECISIONS = {"preregister": {"metric_confirmed": True}}   # the person's metric confirmation (a step-1 flag)
# Words the step 1 report must state, kept here as literals next to the library's own text: a change of the library's
# constant that dropped the unsealed statement would otherwise pass, since the walk compares with that constant.
UNSEALED_PHRASES = ("unsealed (step 1)", "can read the sealed items")
STAGE_TIMEOUT_S = 300                                    # one CLI call; the whole walk takes seconds on a CPU


class SmokeError(Exception):
    """A stage or a check failed (exit 1)."""


def installed_distribution_problem() -> str | None:
    """None when `gatedtrain` comes from site-packages as a regular installed distribution, else why not."""
    import gatedtrain

    dist = metadata.distribution("gatedtrain")
    where = Path(gatedtrain.__file__).resolve()
    purelib = {Path(sysconfig.get_path(k)).resolve() for k in ("purelib", "platlib")}
    if where.parent.parent not in purelib:
        return f"gatedtrain is imported from {where.parent}, not an installed distribution in site-packages"
    direct = dist.read_text("direct_url.json")
    if direct and json.loads(direct).get("dir_info", {}).get("editable"):
        return "gatedtrain is an editable install, not an installed distribution"
    return None


def cli(*args: str) -> dict:
    """One `--json` call of the real CLI with the pack injected; returns the envelope, raises on a nonzero exit."""
    proc = subprocess.run([sys.executable, str(RUN_CLI), "--json", *args], capture_output=True, text=True,
                          timeout=STAGE_TIMEOUT_S, env=_clean_env())
    where = f"gatedtrain {' '.join(args)}\nstdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
    if proc.returncode != 0:
        raise SmokeError(f"exit {proc.returncode}: {where}")
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise SmokeError(f"not one JSON object ({exc}): {where}") from exc
    if doc.get("schema") != "gatedtrain.cli_result" or not doc.get("ok"):
        raise SmokeError(f"unexpected envelope: {where}")
    return doc


def _clean_env() -> dict[str, str]:
    """The parent's environment without an import path that could put a checkout in front of the installed package."""
    import os

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env["PYTHONHASHSEED"] = "0"
    return env


def walk(work: Path) -> dict:
    import yaml

    from gatedtrain.testing import synthetic_pack as pack

    work.mkdir(parents=True, exist_ok=True)
    pipeline = work / "pipeline.yaml"
    pipeline.write_text(pack.SCENARIO.pipeline.read_text(encoding="utf-8"), encoding="utf-8")
    stages = [s["name"] for s in yaml.safe_load(pipeline.read_text(encoding="utf-8"))["stages"]]
    root = work / "proj"
    cli("project", "create", str(root), "--goal", "lookup task", "--data", str(TOY), "--pipeline", str(pipeline))
    for stage in stages:
        args = ["project", "run", str(root), stage]
        if stage in DECISIONS:
            decision = work / f"{stage}.json"
            decision.write_text(json.dumps(DECISIONS[stage]), encoding="utf-8")
            args += ["--decision", str(decision)]
        if cli(*args)["data"].get("stage") != stage:
            raise SmokeError(f"the result of {stage} names another stage")
    status = cli("project", "status", str(root))["data"]
    not_done = {k: v["status"] for k, v in status["stages"].items() if v["status"] != "done"}
    if not_done:
        raise SmokeError(f"stages not done: {not_done}")
    if status["gate"] != "PASS":
        raise SmokeError(f"the gate is {status['gate']}, expected PASS on the noise-free synthetic pack")
    from gatedtrain.ainative.trust import UNSEALED_GUARANTEE       # the library's own text, not a copy of it

    report_doc = cli("project", "report", str(root))["data"]["report"]
    if report_doc.get("status") != "PASS":
        raise SmokeError(f"the report status is {report_doc.get('status')!r}, expected 'PASS'")
    if report_doc.get("sealed_guarantee") != UNSEALED_GUARANTEE:
        raise SmokeError(f"the report states another guarantee than the step 1 text: {report_doc.get('sealed_guarantee')!r}")
    report = root / "stages" / "report" / "report.md"
    text = report.read_text(encoding="utf-8") if report.is_file() else ""
    for phrase in UNSEALED_PHRASES:
        if phrase not in report_doc["sealed_guarantee"] or phrase not in text:
            raise SmokeError(f"the report does not say {phrase!r}")
    if UNSEALED_GUARANTEE not in text:
        raise SmokeError(f"{report} is missing or does not state the step 1 guarantee")
    gate = _gate_result(root)
    return {"stages": stages, "gate": status["gate"], "report": str(report), "report_status": report_doc["status"],
            "sealed_guarantee": report_doc["sealed_guarantee"], "delta_hat": gate["delta_hat"], "ci": gate["ci"],
            "n_items": gate["n_items"]}


def _gate_result(root: Path) -> dict:
    found = sorted((root / "stages" / "gate").rglob("gate_result*.json"))
    if len(found) != 1:
        raise SmokeError(f"expected one gate result file under {root / 'stages' / 'gate'}, found {len(found)}")
    doc = json.loads(found[0].read_text(encoding="utf-8"))
    return {"delta_hat": doc["delta_hat"], "ci": [doc["ci_lower"], doc["ci_upper"]], "n_items": doc["n_items"]}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work", required=True, type=Path, help="a new or empty directory for the project")
    parser.add_argument("--require-installed", action="store_true",
                        help="refuse unless gatedtrain is an installed distribution (not a checkout or editable)")
    parser.add_argument("--expect-version", help="refuse unless the installed gatedtrain has this version")
    args = parser.parse_args(argv)
    if args.work.exists() and any(args.work.iterdir()):
        print(f"{args.work} is not empty", file=sys.stderr)
        return 2
    if args.require_installed and (problem := installed_distribution_problem()):
        print(f"refused: {problem} (--require-installed)", file=sys.stderr)
        return 3
    version = metadata.version("gatedtrain")
    if args.expect_version and version != args.expect_version:
        print(f"refused: installed gatedtrain is {version}, expected {args.expect_version}", file=sys.stderr)
        return 3
    import gatedtrain

    try:
        result = walk(args.work)
    except SmokeError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1
    result |= {"gatedtrain_version": version, "gatedtrain_file": gatedtrain.__file__}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
