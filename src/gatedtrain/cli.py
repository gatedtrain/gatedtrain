"""`gatedtrain` command line (tests/README.md section 2).

Exit codes: 0 success (for `run`, the gate passed); 1 `run` completed but the
gate is FAIL, INCONCLUSIVE or MISSING, and `verify` checked consistency only (no
keeper and no fingerprint as anchor); 2 usage error; 3 refused (spec or
registration error, hash mismatch, existing `--out`, unknown impact target, a
bad signature or a record that differs from the anchor in `verify`).
Under the top-level `--json` an argparse usage error is the envelope with exit 2 (rule `USAGE`) and an uncaught
exception is the envelope with exit 1 (rule `INTERNAL`, the exception class only; no traceback), the code the text
mode gives for a traceback. Without `--json` both behave as argparse and Python always did.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

from . import STUB_MARK, __version__
from .errors import Problem, Refused, printable
from .output import Result, emit, notice_scope
from .paths import resolve

EXIT_OK, EXIT_NOT_PASS, EXIT_USAGE, EXIT_REFUSED = 0, 1, 2, 3
EXT_COMMAND_PREFIX = "ext-"      # the commands that read the host layout and name its overrides (EXT-85)


def _as_json(args) -> bool:
    return bool(getattr(args, "json", False))


def _finish(args, data: dict, human: str = "", *, ok: bool = True, exit_code: int = EXIT_OK,
            warnings: list[str] | None = None) -> int:
    """Emit a finished command: `human` on stdout in text mode, one JSON object with `--json`."""
    return emit(Result(args.command, ok, exit_code, data, [], list(warnings or [])), as_json=_as_json(args), human=human)


def _refuse(args, problems: list[Problem], warnings: list[str] | None = None) -> int:
    return emit(Result(args.command, False, EXIT_REFUSED, {}, list(problems), list(warnings or [])),
                as_json=_as_json(args), human="")


def _gate_result(args, run_dir, report, text, warnings: list[str] | None = None) -> int:
    ok = report["status"] == "PASS"
    return _finish(args, {"run_dir": str(run_dir), "report": report}, f"run_dir: {run_dir}\n{text}", ok=ok,
                   exit_code=EXIT_OK if ok else EXIT_NOT_PASS, warnings=warnings)


def cmd_validate(args) -> int:
    from .spec import load_spec

    try:
        load_spec(Path(args.spec))
    except Refused as exc:
        return _refuse(args, exc.problems)
    return _finish(args, {}, "ok\n")


def cmd_run(args) -> int:
    from .runner import run

    try:
        run_dir, report, text = run(Path(args.spec), Path(args.runs_root))
    except Refused as exc:
        return _refuse(args, exc.problems)
    return _gate_result(args, run_dir, report, text)


def cmd_warmup(args) -> int:
    from .stubs import trainer

    out = resolve(args.out)
    if out.exists():
        return _refuse(args, [Problem("WARMUP-OUT", "--out", f"{out} already exists; a warm-up never overwrites",
                                      "pass a new --out directory")])
    try:
        trainer.load_config(Path(args.config), kind="warmup")
        trainer.warmup(Path(args.config), out)
    except trainer.ConfigError as exc:
        return _refuse(args, [Problem("TRAINER-CONFIG", exc.field, exc.message, exc.fix)])
    return _finish(args, {"baseline": str(out)}, f"baseline: {out} ({STUB_MARK} warm-up checkpoint)\n")


def cmd_impact(args) -> int:
    from .impact import UnknownTarget, impact_counts, impact_orphaned, impact_query, impact_ranges, resolve_target

    try:
        target = resolve_target(args.shard)
        where = {"run_dir": Path(args.run_dir) if args.run_dir else None,
                 "runs_root": Path(args.runs_root) if args.runs_root else None}
        results = impact_query(target, **where)
        counts = impact_counts(target, **where)
        ranges = impact_ranges(target, **where)
        orphaned = impact_orphaned(target, **where)
    except (UnknownTarget, FileNotFoundError) as exc:
        return _refuse(args, [Problem("IMPACT-TARGET", "shard", str(exc),
                                      "pass sha256:<64 hex> or the path of an existing shard file, and a run directory")])
    query = {"shard": args.shard, "shard_sha256": target, "run_dir": args.run_dir, "runs_root": args.runs_root,
             "outcome": "consumed", "include_exposed": False}
    obj = {"query": query, "results": results, "counts": counts, "ranges": ranges}
    if orphaned:                                             # EXT-RES-5: only a resumed ext run's orphaned rows
        obj["orphaned"] = orphaned
    if _as_json(args):                                       # the AN-1 envelope; `data` is the impact object
        return _finish(args, obj)
    lines: list[str] = []
    if args.impact_json:                                     # the legacy `impact ... --json` object (R10A-9, R11A-19)
        lines.append(json.dumps(obj, indent=1, sort_keys=True))
    else:
        if not results:
            lines.append("no checkpoint consumed this shard")
        for r in results:
            lines.append(f"{r['answer']}: {r['checkpoint_hash']} run {r['run_id']} stage {r['stage_id']} "
                         f"last_step_included {r['last_step_included']} (first step {r['first_step'] if r['first_step'] is not None else 'null'}, "
                         f"precision {r['precision']}, derivation {r['derivation'] or 'null'})")
        lines.append(f"orphaned: {counts['orphaned']}, superseded: {counts['superseded']}")
        for kind in ("orphaned", "superseded"):              # R11A-19: ranges for the membership question
            if not ranges[kind]:
                lines.append(f"{kind}_ranges: none")
            for g in ranges[kind]:
                lines.append(f"{kind}_range: attempt {g['attempt_id']} shard {g['shard']} steps "
                             f"{g['first_step']}-{g['last_step']}")
        for attempt_id, runs in (orphaned.get("attempts") or {}).items():   # EXT-RES-5: the JSON section's runs
            lines.append(f"orphaned_steps: attempt {attempt_id} steps "
                         + ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs))
    return _finish(args, obj, "".join(line + "\n" for line in lines))


def _tierb_call(args, fn, warnings: list[str] | None = None) -> int:
    """Run `fn() -> (data, human)`; a refusal becomes the refusal result. An `ext-*` command carries the host-layout
    override warnings (`_ext_warnings`) without its caller passing them."""
    if warnings is None and _is_ext(args):
        warnings = _ext_warnings(args)
    try:
        data, human = fn()
    except Refused as exc:
        return _refuse(args, exc.problems, warnings)
    return _finish(args, data, human, warnings=warnings)


def cmd_export(args) -> int:
    from .tierb import DEFAULT_ROWS_PER_SHARD, export_gsm8k

    def go():
        out = export_gsm8k(Path(args.out), source=Path(args.source) if args.source else None,
                           revision=args.revision,
                           rows_per_shard=DEFAULT_ROWS_PER_SHARD if args.rows_per_shard is None else args.rows_per_shard)
        return {"export": str(out)}, f"export: {out}\n"
    return _tierb_call(args, go)


def cmd_verify_export(args) -> int:
    from .tierb import verify_export

    def go():
        verify_export(Path(args.dir))
        return {}, "ok\n"
    return _tierb_call(args, go)


def cmd_merge_eval(args) -> int:
    from .tierb import merge_eval

    def go():
        merged = merge_eval(Path(args.registration), Path(args.out), [Path(r) for r in args.runs])
        return {"merged": str(merged)}, f"merged: {merged}\n"
    return _tierb_call(args, go)


def cmd_nel_config(args) -> int:
    from .tierb import nel_configs

    def go():
        paths = list(nel_configs(Path(args.registration), model_url=args.model_url, model_id=args.model_id,
                                 eval_root=args.eval_root, out=Path(args.out)))
        return {"configs": [str(p) for p in paths]}, "".join(f"{p}\n" for p in paths)
    return _tierb_call(args, go)


def cmd_tierb_collect(args) -> int:
    from .tierb import collect

    try:
        run_dir, report, text = collect(Path(args.spec), stage_out=Path(args.stage_out),
                                        eval_baseline=Path(args.eval_baseline), eval_candidate=Path(args.eval_candidate),
                                        image_id=args.image_id, nemo_rl_commit=args.nemo_rl_commit,
                                        runs_root=Path(args.runs_root),
                                        nemo_rl_modified={"yes": True, "no": False, None: "unknown"}[args.nemo_rl_modified],
                                        image_build_notes=args.image_build_notes)
    except Refused as exc:
        return _refuse(args, exc.problems)
    return _gate_result(args, run_dir, report, text)


def _is_ext(args) -> bool:
    return str(getattr(args, "command", "")).startswith(EXT_COMMAND_PREFIX)


def _ext_warnings(args) -> list[str]:
    """EXT-85: a line per active `GATEDTRAIN_EXT_*` host-layout override. In text mode they go to stderr at once,
    before anything else the command prints (as before AN-1), and an empty list is returned so `emit` does not print
    them again; with `--json` they are returned for the envelope's `warnings`. Either way they are kept on `args`, so
    `main` puts them in the envelope of an uncaught exception too."""
    from .ext.launch import override_warnings

    if hasattr(args, "ext_warnings"):                    # once per command: `main` primes it for every `ext-*` command
        return list(args.ext_warnings) if _as_json(args) else []
    warnings = list(override_warnings())
    args.ext_warnings = warnings
    if _as_json(args):
        return warnings
    for line in warnings:
        print(line, file=sys.stderr)
    return []


def cmd_ext_collect(args) -> int:
    from .ext.collect import collect

    warnings = _ext_warnings(args)
    try:
        run_dir, report, text = collect(Path(args.spec), adapter=args.adapter, stage_out=Path(args.stage_out),
                                        launch_record=Path(args.launch_record), smoke_record=Path(args.smoke_record),
                                        eval_baseline=[Path(a) for a in args.eval_baseline],
                                        eval_candidate=[Path(a) for a in args.eval_candidate],
                                        runs_root=Path(args.runs_root),
                                        sources_root=Path(args.sources_root).absolute() if args.sources_root else None)
    except Refused as exc:
        return _refuse(args, exc.problems, warnings)
    return _gate_result(args, run_dir, report, text, warnings)


def cmd_ext_merge_eval(args) -> int:
    from .ext.merge import merge_eval

    def go():
        merged = merge_eval(Path(args.registration), Path(args.out), [Path(r) for r in args.runs])
        return {"merged": str(merged)}, f"merged: {merged}\n"
    return _tierb_call(args, go)


def cmd_ext_launch(args) -> int:
    from .ext.launch import ext_launch, recheck

    warnings = _ext_warnings(args)
    spec = Path(args.spec) if args.spec else None
    if args.recheck:                                     # EXT-69: re-validate a record right before the command
        try:
            checked = recheck(adapter=args.adapter, record_path=Path(args.recheck), spec=spec)
        except Refused as exc:
            return _refuse(args, exc.problems, warnings)
        return _finish(args, {"recheck": checked}, f"{checked}\n", warnings=warnings)
    missing = [f"--{n.replace('_', '-')}" for n in ("profile", "request", "gpu_log", "out_record")
               if getattr(args, n) is None]
    if missing:
        message = f"{', '.join(missing)} required (or --recheck RECORD)"
        if _as_json(args):
            problem = Problem("USAGE", ", ".join(missing), message, "pass the missing options, or --recheck RECORD")
            return emit(Result(args.command, False, EXIT_USAGE, {}, [problem], warnings), as_json=True, human="")
        print(f"gatedtrain ext-launch: error: {message}", file=sys.stderr)
        return EXIT_USAGE
    try:
        command = ext_launch(adapter=args.adapter, profile=args.profile, request=Path(args.request),
                             gpu_log=Path(args.gpu_log), out_record=Path(args.out_record),
                             smoke_record=Path(args.smoke_record) if args.smoke_record else None, spec=spec,
                             allow_network=args.allow_network)
    except Refused as exc:
        return _refuse(args, exc.problems, warnings)
    return _finish(args, {"command": command}, f"{command}\n", warnings=warnings)   # stdout is exactly the command (EXT-22, EXT-24)


def cmd_ext_from_nel(args) -> int:
    from .ext.from_nel import from_nel

    def go():
        arm = from_nel(registration=Path(args.registration), adapter=args.adapter, evaluator=args.evaluator,
                       items=Path(args.items), checkpoint=Path(args.checkpoint), out=Path(args.out),
                       runs=[Path(r) for r in args.runs])
        return {"arm": str(arm)}, f"arm: {arm}\n"
    return _tierb_call(args, go)


def cmd_ext_arm_fill(args) -> int:
    """EXT-110: fill an external arm's model_hash, item_set_hash and sampler_hash, or verify them."""
    from .ext.fill import arm_fill

    def go():
        out = arm_fill(adapter=args.adapter, arm=Path(args.arm), checkpoint=Path(args.checkpoint),
                       items=Path(args.items), base=Path(args.base) if args.base else None)
        lines = []
        for key, value in out["values"].items():
            how = "filled" if key in out["filled"] else "converted" if key in out["converted"] else "verified"
            lines.append(f"{how} {key}: {value}\n")
        return {"filled": dict(out["values"])}, "".join(lines)

    return _tierb_call(args, go)


# AN-11: `gatedtrain project ...`, thin wrappers over `ainative.machine` and `ainative.project`.

_GATE_STAGE = "gate"


def _project_command(args) -> str:
    if args.project_cmd == "job":
        return f"project job {args.job_cmd}"
    return f"project {args.project_cmd}"


def _pfinish(args, data: dict, human: str = "", *, ok: bool = True, exit_code: int = EXIT_OK,
             warnings: list[str] | None = None) -> int:
    warnings = list(warnings or [])
    if not _as_json(args):                  # the human text already carries the mode line: not a second time on stderr
        from .ainative.keeper import texts

        warnings = [w for w in warnings if w not in texts.MODE_LINE.values()]
    return emit(Result(_project_command(args), ok, exit_code, data, [], warnings), as_json=_as_json(args), human=human)


def _prefuse(args, problems: list[Problem]) -> int:
    return emit(Result(_project_command(args), False, EXIT_REFUSED, {}, list(problems), []),
                as_json=_as_json(args), human="")


def _ref_data(refs: dict) -> dict:
    return {name: {"schema": r.schema, "sha256": r.sha256, "path": r.path} for name, r in sorted(refs.items())}


def _load_decision(path: str | None) -> dict:
    if path is None:
        return {}
    try:
        doc = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise Refused([Problem("AN-11", "--decision", f"cannot read the decision file ({type(exc).__name__})",
                               "pass a JSON file holding one object")]) from None
    if not isinstance(doc, dict):
        raise Refused([Problem("AN-11", "--decision", "the decision file must hold one JSON object",
                               "pass a JSON file holding one object, e.g. {\"metric_confirmed\": true}")])
    return doc


def _keeper_modes():
    from .ainative.keeper import modes

    return modes


def _keeper_hello(socket: Path) -> dict:
    """The keeper's `hello`, its key checked (AN-14). It waits with the long-op deadline: on a keeper busy with another
    client's evaluation the wait is queueing; a keeper that is not running fails at the connect (AN-12)."""
    from .ainative.keeper import protocol
    from .ainative.keeper_trust import _hello_key

    from .ainative.keeper import modes

    asking = protocol.KeeperClient(socket, timeout=protocol.LONG_OP_TIMEOUT_S)
    hello = asking.call("hello", None, {})
    _hello_key(hello)
    # AN-29: the mode to state is the keeper's claim weakened by the kernel's answer; a contradiction is refused
    mode, note = modes.effective_client_mode(modes.claimed_mode(hello), asking.last_attested_uid, os.geteuid())
    return {**hello, "effective_mode": mode, "mode_note": note}


def _required_mode_hello(socket: Path, flag_value: str) -> dict:
    """`--require-keeper-mode` of the create commands (`project create`, `campaign create`; AN-28): the keeper's
    `hello` with this client's effective mode (`_keeper_hello`), refused before anything is made when the keeper
    states no mode while a requirement is asked, or when its effective mode does not meet the requirement."""
    from .ainative.keeper import modes

    require = flag_value.replace("-", "_")
    hello = _keeper_hello(socket)                                # an unreachable keeper: nothing is created
    if require != modes.REQUIRE_ANY and "keeper_mode" not in hello:   # a keeper before AN-27 cannot hold a policy
        raise Refused([Problem(modes.RULE_POLICY, "--require-keeper-mode", "the keeper does not state a mode "
                               "and cannot enforce a requirement: keeper predates AN-28; upgrade it",
                               "upgrade the keeper (`gatedtrain setup keeper`, then restart it), or leave out "
                               "--require-keeper-mode")])
    if not modes.satisfies(hello["effective_mode"], require):         # AN-28: refuse before anything is made
        raise Refused([Problem(modes.RULE_POLICY, "--require-keeper-mode", "the bound keeper is in "
                               f"{hello['effective_mode'].replace('_', '-')} mode, which does not meet the "
                               f"requirement {flag_value}", "bind a keeper under a separate OS "
                               "user (`gatedtrain setup keeper --mode separate-user`), or leave out "
                               "--require-keeper-mode")])
    return hello


def _remove_unbound_project(root: Path, existed: bool) -> None:
    """Undo `create_project` after a binding that failed: everything in `root` was written by it (it refuses a root
    that holds anything), so the contents go, and the directory too when it did not exist before."""
    for child in list(root.iterdir()):
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    if not existed:
        root.rmdir()


MAX_TRAINING_STATEMENT_BYTES = 64 * 1024 * 1024     # the statement holds the hashed key list (AN-42: bounded by MAX_OVERLAP_KEY_BYTES)


def _read_training_statement(path: str) -> dict:
    """AN-42: the training-data statement a pack's tool printed, from a file; Refused when it cannot be read or is not a JSON
    object (`create_project` checks its fields and that the key list hashes to the manifest)."""
    import json

    try:
        with open(path, "rb") as f:
            raw = f.read(MAX_TRAINING_STATEMENT_BYTES + 1)
        if len(raw) > MAX_TRAINING_STATEMENT_BYTES:
            raise ValueError("too large")
        doc = json.loads(raw)
    except (OSError, ValueError):
        raise Refused([Problem("AN-42", "--training-data", "the statement file cannot be read as JSON",
                               "pass the file the pack's tool printed")]) from None
    if not isinstance(doc, dict):
        raise Refused([Problem("AN-42", "--training-data", "the statement is not a JSON object",
                               "pass the file the pack's tool printed")])
    return doc


def cmd_project_create(args) -> int:
    from .ainative.keeper import modes, texts
    from .ainative.keeper_trust import bind_project
    from .ainative.pipeline import load_pipeline
    from .ainative.project import create_project

    pipeline = Path(args.pipeline).absolute()
    socket = Path(args.keeper).absolute() if args.keeper else None
    require = args.require_keeper_mode.replace("-", "_")
    hello = None
    try:
        load_pipeline(pipeline)                                  # syntax only; stage types are checked on `plan`/`run`
        if socket is not None:
            hello = _required_mode_hello(socket, args.require_keeper_mode)     # unreachable or unmet: nothing made
        elif require != modes.REQUIRE_ANY:
            raise Refused([Problem(modes.RULE_POLICY, "--require-keeper-mode", "a keeper requirement needs a keeper",
                                   "pass --keeper SOCKET, or leave out --require-keeper-mode")])
        training = _read_training_statement(args.training_data) if args.training_data else None
        root = Path(args.root).absolute()
        existed = root.exists()                                  # create_project accepts only an empty existing root
        project = create_project(root, goal=args.goal, data=Path(args.data).absolute(),
                                 pipeline=str(pipeline), budget={"gpu_hours": args.gpu_hours, "llm_usd": 0},
                                 pipeline_bytes=pipeline.read_bytes(),     # the project keeps its own copy
                                 training=training)
        try:
            binding = bind_project(project, socket, require) if socket is not None else None
        except BaseException:
            _remove_unbound_project(root, existed)               # a refused binding leaves no half-made project
            raise
    except Refused as exc:
        return _prefuse(args, exc.problems)
    data = {"root": str(project.root), "pipeline": project.pipeline, "pipeline_sha256": project.pipeline_sha256,
            "budget": project.budget}
    human = f"project: {project.root}\n"
    warnings: list[str] = []
    if binding is not None:
        mode = hello["effective_mode"]
        warnings = _same_user_warnings(mode)
        data["keeper"] = {"fingerprint": binding.fingerprint, "project_id": binding.project_id, "keeper_mode": mode,
                          "mode_facts": hello.get("mode_facts"), "require_keeper_mode": require}
        human += (f"keeper: {binding.socket} (key {binding.fingerprint})\n{texts.MODE_LINE[mode]}\n"
                  + (f"requirement: {args.require_keeper_mode}\n" if require != modes.REQUIRE_ANY else ""))
    return _pfinish(args, data, human, warnings=warnings)


def cmd_project_plan(args) -> int:
    from .ainative.machine import plan_stage
    from .ainative.project import Project

    try:
        project = Project.load(Path(args.root))
        proposal = plan_stage(project, args.stage)
        mode, mode_warnings = _mode_surface(project)
    except Refused as exc:
        return _prefuse(args, exc.problems)
    data = {"stage": proposal.stage, "summary": proposal.summary, "choices": proposal.choices,
            "estimate": proposal.estimate, "needs_user": proposal.needs_user}
    human = f"{proposal.stage}: {proposal.summary}\n" + (f"needs_user: {proposal.needs_user}\n" if proposal.needs_user else "")
    human = _with_mode(data, human, mode)
    return _pfinish(args, data, human, warnings=mode_warnings)


def _effective_mode(project, stated: str | None, *, tolerate_unreachable: bool = False) -> tuple[str | None, str | None]:
    """AN-27, AN-29: `(mode, warning)` to print for a keeper project: the weakest of the keeper's stated mode (from
    its summary or report) and this client's own check of the keeper (`KeeperTrust.keeper_mode`: its claim weakened
    by the kernel's answer), never the keeper's statement alone. A keeper that contradicts the kernel is refused
    (AN-29); with `tolerate_unreachable` an unreachable keeper leaves the stated mode and a warning. Without a stated
    mode (a stage that is not the intake, `status`, `plan`) a keeper-bound project is judged by the check alone;
    a project without a keeper has no mode (None)."""
    from .ainative.keeper import modes
    from .ainative.keeper_trust import KeeperTrust, load_binding

    if stated is None and load_binding(project) is None:        # no keeper: there is no mode to state
        return None, None
    known = [stated] if stated in modes.MODES else []
    try:
        known.append(KeeperTrust(project).keeper_mode)
    except Refused as exc:
        if not tolerate_unreachable or any(p.rule == modes.RULE_ATTESTATION for p in exc.problems):
            raise
        return (modes.weakest(*known) if known else modes.SAME_USER,
                "the keeper could not be asked for its mode now; the mode shown is the one the records state, read "
                "from the project files and not verified against the keeper: "
                + exc.problems[0].line())
    return modes.weakest(*known) if known else modes.SAME_USER, None


def _same_user_warnings(mode: str | None) -> list[str]:
    """AN-27: one warning with the mode line for a same-user result, so a consumer of the JSON envelope that reads
    only `ok` and `warnings` still sees that the data are not sealed from the user's account."""
    from .ainative.keeper import modes, texts

    return [texts.MODE_LINE[mode]] if mode == modes.SAME_USER else []


def _mode_surface(project, stated: str | None = None) -> tuple[str | None, list[str]]:
    """`(mode, warnings)` for a command that prints a result for `project`: `_effective_mode` (an unreachable keeper
    leaves a warning and the weaker mode), plus the same-user warning. `(None, [])` for a project without a keeper."""
    mode, warning = _effective_mode(project, stated, tolerate_unreachable=True)
    return mode, ([warning] if warning else []) + _same_user_warnings(mode)


def _with_mode(data: dict, human: str, mode: str | None, *, first: bool = False, note: str = "") -> str:
    """Put the mode in the JSON data and its line (AN-27) in the human text, after it or `first`; `note` follows the
    line (`STATED_BY_REPORT`)."""
    if mode is None:
        return human
    from .ainative.keeper import texts

    data["keeper_mode"] = mode
    line = texts.MODE_LINE[mode] + (f" {note}" if note else "")
    return f"{line}\n{human}" if first else f"{human}{line}\n"


def _stated_mode_lines(stated: str | None, mode: str) -> str:
    """The mode line of a signed report shown to the user, and `_checked_weaker_line` (AN-27)."""
    from .ainative.keeper import texts

    return f"{texts.MODE_LINE[mode]}\n" + _checked_weaker_line(stated, mode)


# The words after the mode line of a signed report shown without asking the keeper now (`campaign report` of a stored
# report): the mode is the report's statement, not an observation of this command (AN-27).
STATED_BY_REPORT = "(as the report states)"


def _checked_weaker_line(stated: str | None, mode: str) -> str:
    """When this client's check of the keeper shows another (weaker) mode than a signed report states (a project's or
    a campaign's), a line that says so; else nothing."""
    return f"(the report states {stated or 'no mode'}; this check of the keeper shows {mode})\n" if mode != stated \
        else ""


def _gate_line(status: str, mode: str | None) -> str:
    """The gate result line; in same-user mode it carries the headline qualifier (AN-27), as the report's does."""
    from .ainative.keeper import modes, texts

    return f"gate: {status}" + (texts.HEADLINE_SUFFIX_SAME_USER if mode == modes.SAME_USER else "") + "\n"


def cmd_project_run(args) -> int:
    from .ainative.machine import run_stage
    from .ainative.project import Project

    try:
        project = Project.load(Path(args.root))
        result = run_stage(project, args.stage, _load_decision(args.decision))
        data = {"stage": result.stage, "key": result.key, "attempt": result.attempt, "reused": result.reused,
                "outputs": _ref_data(result.outputs)}
        status = None
        if result.stage == _GATE_STAGE and "gate_result" in result.outputs:
            status = project.read_artifact(result.outputs["gate_result"]).get("status")
            data["status"] = status
        summary = project.read_artifact(result.outputs["sealed_summary"]) if "sealed_summary" in result.outputs \
            else None
        # AN-27: every stage of a keeper project states the mode: the intake's own statement, weakened by this client's check
        mode, mode_warnings = _mode_surface(project, summary.get("keeper_mode") if isinstance(summary, dict) else None)
    except Refused as exc:
        return _prefuse(args, exc.problems)
    human = f"{result.stage}: {'reused' if result.reused else 'done'}\n" + (_gate_line(status, mode) if status else "")
    human = _with_mode(data, human, mode)
    if result.stage == _GATE_STAGE:                              # `run` of the gate: EXIT_OK on PASS only
        ok = status == "PASS"
        return _pfinish(args, data, human, ok=ok, exit_code=EXIT_OK if ok else EXIT_NOT_PASS, warnings=mode_warnings)
    return _pfinish(args, data, human, warnings=mode_warnings)


def _recorded_gate(project) -> tuple[str | None, list | None, list[str]]:
    """(gate status recorded in the attempt log or None, the alpha ledger's entries of this project, warnings):
    evidence apart from the pipeline state, so a stale or unreadable derived state never hides a recorded verdict.
    The ledger is read through `machine.backends` (the keeper's for a bound project); when it cannot be read (an
    unreachable keeper, AN-12) the entries are None and a warning says why."""
    from .ainative.machine import backends, recorded_output

    rec = recorded_output(project, _GATE_STAGE, "gate_result")
    recorded = rec.get("status") if isinstance(rec, dict) else None
    try:
        _, ledger = backends(project)
        project_entries = getattr(ledger, "project_entries", None)     # the keeper's ledger spans the sealed set
        entries = project_entries() if project_entries is not None else ledger.entries()
    except Refused as exc:
        return recorded, None, [f"the alpha ledger cannot be read: {p.line()}" for p in exc.problems]
    return recorded, entries, []


def cmd_project_status(args) -> int:
    from .ainative.machine import done_output, status
    from .ainative.project import Project

    try:
        project = Project.load(Path(args.root))
        stages = status(project)
        gate = done_output(project, _GATE_STAGE, "gate_result")
        round_result = done_output(project, "report", "report") if isinstance(gate, dict) and "round" in gate \
            else None
        recorded, ledger, warnings = _recorded_gate(project)
        mode, mode_warnings = _mode_surface(project)
        warnings = [*warnings, *mode_warnings]
    except Refused as exc:
        return _prefuse(args, exc.problems)
    gate_status = gate.get("status") if isinstance(gate, dict) else None
    data = {"goal": project.goal, "stages": {n: {"status": s["status"],
                                                 "last_event": (s["last_attempt"] or {}).get("event"),
                                                 "last_refusal": s["last_refusal"]}
                                             for n, s in stages.items()},
            "gate": gate_status, "passed": gate_status == "PASS", "gate_recorded": recorded,
            "alpha_ledger": ledger}
    lines = []
    for n, s in data["stages"].items():
        ref = s["last_refusal"]
        note = f" (last attempt refused: {', '.join(ref['rules'] or [])} {ref['reason']})" if ref else ""
        lines.append(f"{n}: {s['status']}{note}\n")
    if gate_status:
        lines.append(_gate_line(gate_status, mode))
    elif isinstance(gate, dict) and "round" in gate:          # a campaign round project: no status, by design
        accepted = round_result.get("accepted") if isinstance(round_result, dict) else None
        data["round_accepted"] = accepted
        lines.append(_gate_line(f"round {gate['round']} settled; " + ("no round result yet (run report)"
                                if accepted is None else "accepted" if accepted else "not accepted"), mode))
    elif recorded:
        lines.append(_gate_line(f"recorded {recorded}, but the gate stage is {stages[_GATE_STAGE]['status']}", mode))
    elif ledger:
        lines.append("gate: alpha spent, no gate result recorded\n")
    elif ledger is None:
        lines.append("gate: no gate result recorded; the alpha ledger cannot be read\n")
    else:
        lines.append("gate: no gate result recorded and no alpha spent\n")
    return _pfinish(args, data, _with_mode(data, "".join(lines), mode, first=True), warnings=warnings)


def cmd_project_report(args) -> int:
    from .ainative.machine import done_output, status
    from .ainative.project import Project

    try:
        project = Project.load(Path(args.root))
        warnings = _sync_receipts(project)
        report = done_output(project, "report", "report")
        if report is None:
            state = status(project)["report"]["status"]
            recorded, ledger, _ = _recorded_gate(project)
    except Refused as exc:
        return _prefuse(args, exc.problems)
    if report is None:
        count = f"has {len(ledger)} entries" if ledger is not None else "cannot be read"
        evidence = (f"a gate result is recorded ({recorded}) and the alpha ledger {count}"
                    if recorded else f"no gate result is recorded; the alpha ledger {count}")
        return _prefuse(args, [Problem("AN-11", "report", f"there is no current report: the report stage is {state}; "
                                       f"{evidence}", "run the stages in order up to `report`; `project status` "
                                       "shows where it stopped")])
    if "accepted" in report and "status" not in report:      # a campaign round project's signed round result
        ok = report["accepted"] is True
        return _pfinish(args, {"report": report}, f"round {report.get('round')}: "
                        f"{'accepted' if ok else 'not accepted'}\n", ok=ok, exit_code=EXIT_OK if ok else EXIT_NOT_PASS,
                        warnings=warnings)
    ok = report.get("status") == "PASS"
    md = project.root / "stages" / "report" / "report.md"
    human = md.read_text(encoding="utf-8") if md.is_file() else f"status: {report.get('status')}\n"
    stated = report.get("keeper_mode")                           # AN-27: a keeper report (version 3) names its mode
    try:
        mode, mode_warnings = _mode_surface(project, stated)
    except Refused as exc:
        return _prefuse(args, exc.problems)
    warnings = [*warnings, *mode_warnings]
    if mode is not None and (mode != stated or not human.startswith("keeper mode:")):
        human = _stated_mode_lines(stated, mode) + human
    return _pfinish(args, {"report": report, "report_md": str(md), "keeper_mode": mode, "report_keeper_mode": stated},
                    human, ok=ok, exit_code=EXIT_OK if ok else EXIT_NOT_PASS, warnings=warnings)


def _job_call(args, op):
    """AN-24: run `op(backend)` on the project's backend (`machine.compute_backend`); a refusal, or a daemon error
    (the operation and exit code only), is the refusal envelope."""
    from .ainative.machine import compute_backend
    from .ainative.project import Project
    from .ainative.runtime import RuntimeFailure

    try:
        return op(compute_backend(Project.load(Path(args.root)))), None
    except Refused as exc:
        return None, _prefuse(args, exc.problems)
    except RuntimeFailure as exc:
        return None, _prefuse(args, [Problem("AN-22", "daemon", str(exc),
                                             "check that the daemon runs: `docker --context gatedtrain info`")])


def _job_line(j) -> str:
    return (f"{j.job_id} {j.state} attempt {j.attempt} rc {j.rc} gpu_seconds {j.gpu_seconds}"
            + (f" ({j.reason})" if j.reason else "") + "\n")


def cmd_project_job_list(args) -> int:
    import dataclasses

    jobs, refused = _job_call(args, lambda b: b.jobs())          # the records only; no runtime
    if refused is not None:
        return refused
    return _pfinish(args, {"jobs": [dataclasses.asdict(j) for j in jobs]},
                    "".join(_job_line(j) for j in jobs) or "no jobs\n")


def cmd_project_job_logs(args) -> int:
    log, refused = _job_call(args, lambda b: b.logs(args.job_id, tail=args.tail))
    if refused is not None:
        return refused
    return _pfinish(args, {"job_id": args.job_id, "log": log}, log)


def cmd_project_job_cancel(args) -> int:
    import dataclasses

    job, refused = _job_call(args, lambda b: b.cancel(args.job_id))
    if refused is not None:
        return refused
    return _pfinish(args, {"job": dataclasses.asdict(job)}, _job_line(job))


def _sync_receipts(project) -> list[str]:
    """A keeper project's receipts get every envelope the keeper signed for it that they lack (`KeeperTrust.sync`);
    the report is printed either way, with a warning when the keeper cannot be asked."""
    from .ainative.keeper_trust import KeeperTrust, load_binding

    try:
        if load_binding(project) is None:
            return []
        KeeperTrust(project).sync()
    except Refused as exc:
        return [f"the receipts were not synced with the keeper: {p.line()}" for p in exc.problems]
    return []


def _gpu_hours(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} must be a finite number, at least 0")
    return value


def _add_project(sub) -> None:
    p = sub.add_parser("project", help="AI-native project (step 1 preview): create, plan, run, status, report, job")
    ps = p.add_subparsers(dest="project_cmd", required=True)

    c = ps.add_parser("create", help="create a project directory for one goal")
    c.add_argument("root", help="a new or empty directory")
    c.add_argument("--goal", required=True, help="what the project is for, in words")
    c.add_argument("--data", required=True, help="the labelled data (a file or directory); its hash is recorded")
    c.add_argument("--pipeline", required=True, metavar="FILE",
                   help="the pipeline spec: the path of a pipeline YAML (the loader resolves a path, not a registry "
                        "name). The project keeps a copy and its sha256; a changed copy is refused, and another "
                        "pipeline needs a new project with new sealed data")
    c.add_argument("--training-data", metavar="FILE",
                   help="by reference (AN-42): the training-data statement a pack's tool printed (manifest, size, files, "
                        "overlap key, the hashed key list); then --data is the sealed-item file. The project keeps the "
                        "hashes only")
    c.add_argument("--gpu-hours", type=_gpu_hours, default=0.0, metavar="H",
                   help="the GPU-hour budget; step 1 only records it in project.yaml and does not enforce it")
    c.add_argument("--keeper", metavar="SOCKET",
                   help="bind the project to the keeper at this socket (trust/keeper.json, trust/keeper.pub); the "
                        "keeper then seals, scores and gates (sealed from your account only in separate-user mode) "
                        "(AN-12, AN-14)")
    c.add_argument("--require-keeper-mode", choices=[m.replace("_", "-") for m in _keeper_modes().REQUIREMENTS],
                   default=_keeper_modes().REQUIRE_ANY, help=REQUIRE_KEEPER_MODE_HELP.format(what="project"))
    c.set_defaults(func=cmd_project_create)

    c = ps.add_parser("plan", help="show what a stage would do, without running it")
    c.add_argument("root")
    c.add_argument("stage", help="a stage name of the pipeline")
    c.set_defaults(func=cmd_project_plan)

    c = ps.add_parser("run", help="run one stage; `gate` exits 0 on PASS and 1 otherwise")
    c.add_argument("root")
    c.add_argument("stage", help="a stage name of the pipeline")
    c.add_argument("--decision", metavar="FILE", help="a JSON object with the decision for this stage")
    c.set_defaults(func=cmd_project_run)

    c = ps.add_parser("status", help="the status of every stage and the gate result, if any")
    c.add_argument("root")
    c.set_defaults(func=cmd_project_status)

    c = ps.add_parser("report", help="print the report; refused when the report stage is not done")
    c.add_argument("root")
    c.set_defaults(func=cmd_project_report)

    c = ps.add_parser("job", help="the project's backend jobs (AN-24): list, logs, cancel")
    js = c.add_subparsers(dest="job_cmd", required=True)
    j = js.add_parser("list", help="every job's state, from the job records only")
    j.add_argument("root")
    j.set_defaults(func=cmd_project_job_list)
    j = js.add_parser("logs", help="a job's current attempt log")
    j.add_argument("root")
    j.add_argument("job_id", help="a job id from `project job list`")
    j.add_argument("--tail", type=int, default=200, metavar="N", help="the last N lines (default 200)")
    j.set_defaults(func=cmd_project_job_logs)
    j = js.add_parser("cancel", help="cancel a job: stop its running container; the end is recorded `cancelled`")
    j.add_argument("root")
    j.add_argument("job_id", help="a job id from `project job list`")
    j.set_defaults(func=cmd_project_job_cancel)


# AN-12, AN-14, AN-18, AN-19: `gatedtrain keeper ...`, `gatedtrain setup keeper`, `gatedtrain verify`.

def _command_name(args) -> str:
    if args.command == "project":
        return _project_command(args)
    sub = {"keeper": "keeper_cmd", "setup": "setup_cmd", "campaign": "campaign_cmd",
           "image": "image_cmd"}.get(args.command)
    return f"{args.command} {getattr(args, sub)}" if sub else args.command


def _kfinish(args, data: dict, human: str = "", *, ok: bool = True, exit_code: int = EXIT_OK,
             warnings: list[str] | None = None) -> int:
    return emit(Result(_command_name(args), ok, exit_code, data, [], list(warnings or [])), as_json=_as_json(args),
                human=human)


def _krefuse(args, problems: list[Problem]) -> int:
    return emit(Result(_command_name(args), False, EXIT_REFUSED, {}, list(problems), []), as_json=_as_json(args),
                human="")


def _inference_field_flags() -> dict[str, tuple[str, str]]:
    """`InferenceConfig` field -> (the flag that sets it, the fix to name for a bad value)."""
    from .ainative.keeper import protocol
    from .ainative.runtime import MAX_GPU_BUSY_MIB

    absolute = "an absolute path without `:` or `,`"
    return {"image_id": ("--inference-image", "pass the inference image ID, sha256:<64 hex>"),
            "image_ref": ("--inference-ref", "pass a reference pinned by digest (name@sha256:<64 hex>)"),
            "docker_host": ("--docker-host", "pass a Docker host URL that does not start with `-`"),
            "eval_trees": ("--eval-tree", f"pass {absolute}"), "docker": ("--docker", f"pass {absolute}"),
            "nvidia_smi": ("--nvidia-smi", f"pass {absolute}"), "eval_python": ("--eval-python", f"pass {absolute}"),
            "gpu_wait_s": ("--gpu-wait-s", f"pass a number of seconds above 0 and at most {protocol.MAX_GPU_WAIT_S:g}"),
            "gpu_busy_mib": ("--gpu-busy-mib", f"pass a whole number of MiB from 0 to {MAX_GPU_BUSY_MIB}"),
            "asset_lock": ("--asset-lock", f"pass {absolute}, and --asset-dir with it"),
            "asset_dir": ("--asset-dir", f"pass {absolute}, and --asset-lock with it")}


_INFERENCE_FIELD_FLAGS = _inference_field_flags()


def _inference_config(args):
    """AN-25: the keeper's inference options as an `InferenceConfig`, None without `--inference-image`; Refused
    (AN-13) for a malformed value or an inference option without the image."""
    from .ainative.keeper.inference import DEFAULT_DOCKER, DEFAULT_NVIDIA_SMI, InferenceConfig, InferenceConfigError
    from .ext.launch import rootless_docker_host

    given = [name for name, value in (("--inference-ref", args.inference_ref), ("--eval-tree", args.eval_tree),
                                      ("--docker-host", args.docker_host), ("--docker", args.docker),
                                      ("--nvidia-smi", args.nvidia_smi), ("--gpu-wait-s", args.gpu_wait_s),
                                      ("--gpu-busy-mib", args.gpu_busy_mib), ("--eval-python", args.eval_python),
                                      ("--asset-lock", args.asset_lock), ("--asset-dir", args.asset_dir))
             if value not in (None, [])]
    if args.inference_image is None:
        if given:
            raise Refused([Problem("AN-13", "inference_image", f"{given[0]} needs --inference-image",
                                   "pass the inference image ID (sha256:<64 hex>) the keeper's daemon holds")])
        return None
    try:
        return InferenceConfig(image_id=args.inference_image,
                               docker_host=args.docker_host or rootless_docker_host(os.geteuid()),
                               eval_trees=tuple(Path(t) for t in args.eval_tree or ()), image_ref=args.inference_ref,
                               docker=Path(args.docker) if args.docker else DEFAULT_DOCKER,
                               nvidia_smi=Path(args.nvidia_smi) if args.nvidia_smi else DEFAULT_NVIDIA_SMI,
                               **{k: v for k, v in (("gpu_wait_s", args.gpu_wait_s), ("gpu_busy_mib", args.gpu_busy_mib),
                                                    ("eval_python", Path(args.eval_python) if args.eval_python else None),
                                                    ("asset_lock", Path(args.asset_lock) if args.asset_lock else None),
                                                    ("asset_dir", Path(args.asset_dir) if args.asset_dir else None))
                                  if v is not None})
    except InferenceConfigError as exc:
        flag, fix = _INFERENCE_FIELD_FLAGS[exc.field]
        raise Refused([Problem("AN-13", flag, str(exc), fix)]) from None


def _allow_label_free(args) -> frozenset:
    """AN-40: the keeper's `--allow-label-free` pack names (repeatable), validated as entry point names. The owner's
    setting only: never read from a pack, a project or the environment."""
    from .ainative.keeper.setup import check_pack_names

    return frozenset(check_pack_names(list(getattr(args, "allow_label_free", None) or []), rule="AN-40"))


def _add_keeper_gpu_options(c, where: str) -> None:
    """The keeper's owner-side GPU and eval-interpreter options (AN-23, AN-25), on `keeper serve` and `setup keeper`."""
    from .ainative.runtime import GPU_BUSY_MIB, GPU_WAIT_S

    c.add_argument("--gpu-wait-s", type=float, metavar="S",
                   help=f"how long to wait for a free GPU before a GPU generator is refused (default {GPU_WAIT_S:g}) {where}")
    c.add_argument("--gpu-busy-mib", type=int, metavar="MIB",
                   help=f"GPU memory in use that still counts as a free GPU (default {GPU_BUSY_MIB}) {where}")
    c.add_argument("--eval-python", metavar="PATH",
                   help=f"the eval venv's python that replaces the one a pack declares for an eval-tree generator {where}")


def cmd_keeper_serve(args) -> int:
    from .ainative.keeper.server import serve

    try:
        inference = _inference_config(args)
        code = serve(Path(args.state).absolute(), Path(args.socket).absolute(), args.owner_uid, inference=inference,
                     allow_label_free=_allow_label_free(args))
    except Refused as exc:                               # AN-12, AN-13: the keeper does not start
        return _krefuse(args, exc.problems)
    return _kfinish(args, {}, exit_code=code)


def cmd_keeper_fingerprint(args) -> int:
    try:
        hello = _keeper_hello(Path(args.socket).absolute())
    except Refused as exc:
        return _krefuse(args, exc.problems)
    from .ainative.keeper import modes, texts

    mode = hello["effective_mode"]
    data = {"fingerprint": hello["fingerprint"], "sealed_guarantee": hello.get("sealed_guarantee"),
            "owner_has_root_docker": hello.get("owner_has_root_docker"),
            "root_docker_reasons": hello.get("root_docker_reasons"), "keeper_mode": mode,
            "mode_facts": hello.get("mode_facts")}
    reasons = "".join(f"  {r}\n" for r in data["root_docker_reasons"] or [])
    harden = "harden: gatedtrain setup keeper --mode separate-user (one sudo)\n" if mode == modes.SAME_USER else ""
    return _kfinish(args, data, f"fingerprint: {data['fingerprint']}\n{texts.MODE_LINE[mode]}\n{harden}{texts.MODE_STATED_NOTE}\n"
                                f"guarantee: {data['sealed_guarantee']}\n"
                                f"owner has rootful access (AN-21): {data['owner_has_root_docker']}\n{reasons}")


CONFIRM_PROMPT = "Type yes to record this confirmation in the keeper: "


def cmd_keeper_confirm(args) -> int:
    """AN-18: show the plan sentence of the decision's scorer, scorer_params and margin, take `yes` on stdin (or
    `--yes`), then record the confirmation in the keeper. The prompt goes to stderr, so stdout stays the result."""
    from .ainative import signing
    from .ainative.keeper import texts
    from .ainative.keeper_trust import KeeperTrust
    from .ainative.project import Project
    from .ainative.trust_stages import base_pack_of_project, keeper_confirmations, sampling_clause_of_project

    try:
        project = Project.load(Path(args.root))
        trust = KeeperTrust(project)
        decision = _load_decision(args.decision)
        summary = trust.sealed_summary()
        # AN-39: the agent chose the sampler's values, so the owner is shown them (the keeper checks the clause)
        # AN-41: one confirmation per clause, each shown and answered; nothing is recorded until every one is `yes`
        clauses = keeper_confirmations(decision, summary.get("n"), sampling=sampling_clause_of_project(project),
                                       pack=base_pack_of_project(project))
        if not args.yes and _as_json(args):          # AN-1: under --json stdout is one object and stderr stays empty
            raise Refused([Problem("AN-18", "--yes", "--json cannot prompt; the sentences to confirm are: "
                                   + " | ".join(text for _, text in clauses),
                                   "rerun without --json to read the sentences and type yes, or pass --yes")])
        if not args.yes:
            print(texts.MODE_LINE[trust.keeper_mode], file=sys.stderr)       # AN-27: before the sentence
            for _, text in clauses:
                print(text, file=sys.stderr)
                print(CONFIRM_PROMPT, end="", file=sys.stderr, flush=True)
                answer = sys.stdin.readline()
                if answer == "":                     # EOF: nothing was typed (stdin ended before an answer)
                    raise Refused([Problem("AN-18", "stdin", "no answer was read: stdin ended before an answer",
                                           "read the sentence above and rerun with --yes to confirm it")])
                if answer.strip() != "yes":
                    raise Refused([Problem("AN-18", "stdin", "the confirmation was not given (the answer was not "
                                           "`yes`)", "read the sentence and answer yes to confirm it, or change "
                                           "--decision first")])
        envs = [trust.confirm_metric(values, text) for values, text in clauses]
        env = envs[0]
        sentence = " ".join(text for _, text in clauses)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    sha = signing.envelope_sha256(env)
    data = {"sentence": sentence, "envelope_sha256": sha, "keeper_mode": trust.keeper_mode}
    if len(envs) > 1:                                # AN-41: one signed confirmation per clause, superiority first
        data["clause_confirmations"] = [{"clause": v.get("clause"), "envelope_sha256": signing.envelope_sha256(e)}
                                        for (v, _), e in zip(clauses, envs)]
    return _kfinish(args, data,
                    f"{texts.MODE_LINE[trust.keeper_mode]}\n{sentence}\nconfirmed: {sha}\n",
                    warnings=_same_user_warnings(trust.keeper_mode) if _as_json(args) else None)   # the text has the line


def cmd_setup_keeper(args) -> int:
    """AN-19: print the privileged commands and the systemd unit; run and write nothing."""
    import os

    from .ainative import layout
    from .ainative.keeper import setup_user
    from .ainative.keeper.setup import installed_packs, setup_commands

    owner = os.getuid() if args.owner_uid is None else args.owner_uid
    defaulted = args.mode is None                         # the default changed in 0.7.0: say so when it was not chosen
    args.mode = args.mode or "same-user"
    try:                                                  # an empty value is a typo in both modes, never the default
        setup_user.refuse_empty(user=args.user, state=args.state, socket=args.socket, venv=args.venv,
                                executable=args.executable)
        lay = layout.resolve(args.mode, args, args.layout)           # AN-34: flag > layout file > default
    except Refused as exc:
        return _krefuse(args, exc.problems)
    if args.mode == "same-user":                          # AN-30, AN-31: the default, user-level commands only
        return _cmd_setup_keeper_same_user(args, owner, lay, [setup_user.DEFAULT_MODE_WARNING] if defaulted else [])
    try:
        if args.executable is not None:
            raise setup_user.executable_mode_problem()
        out = setup_commands(user=lay.values["user"], state=lay.values["state"], socket=lay.values["socket"],
                             venv=lay.values["venv"], owner_uid=owner,
                             packages=args.packages, inference_image=args.inference_image,
                             eval_trees=lay.values["eval_trees"], docker_host=args.docker_host,
                             gpu_wait_s=lay.values["wait_s"], gpu_busy_mib=lay.values["busy_mib"],
                             eval_python=lay.values["keeper_eval_python"],
                             asset_lock=lay.values["asset_lock"], asset_dir=lay.values["asset_dir"],
                             allow_label_free=lay.values["allow_label_free"])
    except Refused as exc:
        return _krefuse(args, exc.problems)
    out["commands"] = [*lay.header, *out["commands"]]
    warnings = []
    if args.packages is None and not installed_packs():
        warnings.append("no scenario pack is installed here; pass --packages NAME==VERSION for each pack the keeper "
                        "must run")
    human = printable("# run these once, as a user who may use sudo; gatedtrain runs none of them\n"
                      + "".join(c + "\n" for c in out["commands"]), keep="\n\t")
    return _kfinish(args, {**out, "mode": "separate_user", **({"layout": lay.info} if lay.info else {})}, human,
                    warnings=warnings)


def _cmd_setup_keeper_same_user(args, owner: int, lay, warnings: list[str]) -> int:
    """AN-30, AN-31: print user-level commands and a systemd user unit; no sudo, run and write nothing."""
    from .ainative.keeper import setup_user

    try:
        for field in ("user", "venv"):
            if getattr(args, field) is not None:
                raise setup_user.mode_option_problem(f"--{field}")
        out = setup_user.setup_commands_same_user(owner_uid=owner, state=lay.values["state"],
                                                  socket=lay.values["socket"], executable=lay.values["executable"],
                                                  inference_image=args.inference_image,
                                                  eval_trees=lay.values["eval_trees"], docker_host=args.docker_host,
                                                  gpu_wait_s=lay.values["wait_s"], gpu_busy_mib=lay.values["busy_mib"],
                                                  eval_python=lay.values["keeper_eval_python"],
                                                  asset_lock=lay.values["asset_lock"], asset_dir=lay.values["asset_dir"],
                                                  allow_label_free=lay.values["allow_label_free"])
    except Refused as exc:
        return _krefuse(args, exc.problems)
    if args.packages is not None:
        warnings = [*warnings, "--packages is ignored in same-user mode: the keeper runs from the current "
                    "environment, with the packs installed here"]
    out["commands"] = [*lay.header, *out["commands"]]
    # Defence in depth: the validators refuse non-printable values; whatever slips through is shown escaped.
    human = printable(setup_user.HEADER + "\n" + "".join(c + "\n" for c in out["commands"]), keep="\n\t")
    return _kfinish(args, {**out, **({"layout": lay.info} if lay.info else {})}, human, warnings=warnings)


def cmd_setup_eval_tree(args) -> int:
    """AN-36: print the user-level script that builds a same-user keeper's eval tree (runs and writes nothing), or with
    `--check` verify a built tree (read-only)."""
    import os

    from .ainative import evaltree, layout
    from .ainative.keeper import setup_user

    RULE = evaltree.RULE
    try:
        setup_user.refuse_empty(root=args.root, executable=args.executable)
        lay = layout.resolve(layout.EVAL, args, args.layout)         # AN-34: flag > layout file > default
        root = lay.values["root"]
        uid = os.getuid()
        if args.check:
            out = evaltree.check(root if root is not None else evaltree.default_root(os.environ, None, uid))
            return _kfinish(args, out, f"eval tree ok as uid {out['checked_as_uid']}: {', '.join(out['trees'])}\n"
                                           f"applies to {out['applies_to']}\n")
        missing = [(flag, fix) for flag, value, fix in (
            ("--requirements", lay.values["eval_requirements"], "pass the pack's hash-pinned eval-requirements.txt "
             "(in the installed package; the pack's README names it)"),
            ("--python-version", args.python_version, "pass the CPython version the pack's eval lock names, such as "
             "3.12")) if value is None]
        if missing:
            raise Refused([Problem(RULE, flag, f"{flag} is required to print the build script", fix)
                           for flag, fix in missing])
        try:
            requirements = Path(lay.values["eval_requirements"]).read_bytes()
        except OSError as exc:
            raise Refused([Problem(RULE, "--requirements", f"the requirements file cannot be read "
                                   f"({type(exc).__name__})", "pass a readable requirements file")]) from None
        exe = args.executable if args.executable is not None else setup_user.keeper_executable()
        if exe is None:
            raise setup_user._no_executable()
        out = evaltree.eval_tree_script(requirements=requirements, python_version=args.python_version, root=root,
                                        env=os.environ, home=None, owner_uid=uid, executable=exe)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    if lay.info:                                   # the header goes after the shebang
        first, _, rest = out["script"].partition("\n")
        out = {**out, "script": first + "\n" + "".join(h + "\n" for h in lay.header) + rest, "layout": lay.info}
    return _kfinish(args, out, printable(out["script"], keep="\n\t"))


def cmd_setup_host(args) -> int:
    """AN-20: print the root script that sets up rootless Docker for the owner and the keeper; run and write
    nothing. Plain mode prints the script only, so stdout is the file."""
    import os
    import pwd

    from .ainative import layout
    from .ainative.hostsetup import RULE, host_script

    try:
        lay = layout.resolve("host", args, args.layout)             # AN-34: flag > layout file > default
        v = lay.values
        if args.owner is None:
            owner, uid = pwd.getpwuid(os.getuid()).pw_name, os.getuid() if args.owner_uid is None else args.owner_uid
        else:
            owner, uid = args.owner, args.owner_uid
            if uid is None:
                try:
                    uid = pwd.getpwnam(owner).pw_uid
                except KeyError:
                    raise Refused([Problem(RULE, "--owner-uid", f"there is no user {owner!r} on this host to take "
                                           "the uid from", "pass --owner-uid")]) from None
        requirements = None
        if v["eval_requirements"] is not None:
            try:
                requirements = Path(v["eval_requirements"]).read_bytes()
            except OSError as exc:
                raise Refused([Problem(RULE, "--eval-requirements", f"the requirements file cannot be read "
                                       f"({type(exc).__name__})", "pass a readable requirements file")]) from None
        out = host_script(owner=owner, owner_uid=uid, keeper_user=v["user"], keeper_home=v["keeper_home"],
                          keeper_data_root=v["keeper_data_root"], owner_data_root=v["owner_data_root"],
                          handoff=v["handoff"], state=v["state"], socket=v["socket"], venv=v["venv"],
                          inference_ref=v["image"], eval_requirements=requirements,
                          eval_python=v["eval_python"], eval_venv=v["eval_venv"],
                          eval_python_root=v["eval_python_root"], confirm_group_removal=args.confirm_group_removal)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    if lay.info:                                   # the header goes after the shebang
        first, _, rest = out["script"].partition("\n")
        out = {**out, "script": first + "\n" + "".join(h + "\n" for h in lay.header) + rest, "layout": lay.info}
    return _kfinish(args, out, printable(out["script"], keep="\n\t"))


def cmd_verify(args) -> int:
    """AN-14: exit 0 when the project's signed records check against an anchor (the keeper's key or --fingerprint),
    1 when there is no anchor and only their consistency was checked (no anchor given, a keeper that runs as the
    owner's own uid, or one whose owner reaches a rootful daemon (AN-21), either of which can read its key), 1 also
    under any anchor when a report states any guarantee but the separate-user one (`report_warnings`), 3 on a bad
    signature or a mismatch. A result without the keeper as the anchor says its mode is as stated by the holder of
    the key (`MODE_STATED_NOTE`, a warning, never the exit code)."""
    from .ainative import image_provenance, verify_mode
    from .ainative.keeper import texts
    from .ainative.verify import (CONSISTENCY_ONLY, MODE_UNKNOWN_HEADLINE, NO_REPORT_IMAGES, OFFLINE_LIMIT,
                                  OFFLINE_ROUND_LIMIT, ROOT_DOCKER_KEEPER, SAME_USER_KEEPER, report_warnings,
                                  verify_project)

    try:
        out = verify_project(Path(args.root), keeper=Path(args.keeper) if args.keeper else None,
                             fingerprint=args.fingerprint)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    reports = report_warnings(out)
    offline = [OFFLINE_LIMIT, OFFLINE_ROUND_LIMIT] if out.get("round_results") else [OFFLINE_LIMIT]
    has_report = bool(out.get("report_guarantees"))
    if has_report:
        img_warn, img_fail = image_provenance.image_check(out, args.require_maintainer_images)      # IMG-9
    else:               # a project with no report states no image: the flag cannot be met (it must not pass vacuously)
        img_warn, img_fail = ([NO_REPORT_IMAGES] if args.require_maintainer_images else []), args.require_maintainer_images
    mode = out.get("effective_mode")
    stated = [texts.MODE_STATED_NOTE] if out["anchor"] != "keeper" and mode is not None else []     # AN-27

    def fin(args, data, human="", *, ok=True, exit_code=EXIT_OK, warnings=None):
        """User-added or undeclared trainer images warn; with --require-maintainer-images they also make the exit 1."""
        if img_fail and ok:
            ok, exit_code = False, EXIT_NOT_PASS
        limit = f"{texts.LIMIT_IMAGES_NOT_OBSERVED}\n" if has_report and out.get("images_undeclared") == \
            image_provenance.IMAGES_STATED else ""
        return _kfinish(args, data, human + image_provenance.lock_line(out) + limit, ok=ok, exit_code=exit_code,
                        warnings=[*(warnings or []), *stated, *img_warn])

    if verify_mode.accepted_weaker(out, args.accept_mode):          # AN-27: the reader's own, per-call decision
        mode_warnings = [w for w in (SAME_USER_KEEPER if out["same_user"] else None,
                                     *(offline if out["anchor"] != "keeper" else []), *reports) if w]
        return fin(args, {**out, "accepted_weaker_mode": True},
                   f"accepted (weaker mode): {out['checked']} records under key {out['fingerprint']} checked against "
                   f"the {out['anchor']}\n{verify_mode.ACCEPTED_WEAKER_MODE}\n", warnings=mode_warnings)
    if out["anchor"] == "none":
        return fin(args, out, f"consistent: {out['checked']} records under key {out['fingerprint']}\n",
                        ok=False, exit_code=EXIT_NOT_PASS, warnings=[CONSISTENCY_ONLY, *offline, *reports])
    if out["anchor"] == "keeper" and out["same_user"]:
        return fin(args, out, f"consistent with a same-user keeper: {out['checked']} records under key "
                                   f"{out['fingerprint']}\n", ok=False, exit_code=EXIT_NOT_PASS,
                        warnings=[SAME_USER_KEEPER, *reports])
    if out["anchor"] == "keeper" and out["root_docker"]:
        return fin(args, out, f"consistent with a keeper whose owner reaches a rootful daemon: {out['checked']} "
                                   f"records under key {out['fingerprint']}\n", ok=False, exit_code=EXIT_NOT_PASS,
                        warnings=[ROOT_DOCKER_KEEPER, *reports])
    warnings = [] if out["anchor"] == "keeper" else offline       # only the keeper sees a deleted record
    if out.get("mode_unknown"):               # no mode in any record (a project written before 0.7.0): not a report fault
        return fin(args, out, f"verified against the {out['anchor']}, but {MODE_UNKNOWN_HEADLINE}: {out['checked']} "
                                   f"records under key {out['fingerprint']}\n", ok=False, exit_code=EXIT_NOT_PASS,
                        warnings=[*warnings, *reports])
    if reports:
        return fin(args, out, f"verified against the {out['anchor']}, but the report's guarantee does not hold: "
                                   f"{out['checked']} records under key {out['fingerprint']}\n", ok=False,
                        exit_code=EXIT_NOT_PASS, warnings=[*warnings, *reports])
    return fin(args, out, f"verified against the {out['anchor']}: {out['checked']} records under key "
                               f"{out['fingerprint']}\n{_verified_mode_line(out)}", warnings=warnings)


def _verified_mode_line(out: dict) -> str:
    """The mode line of a verified result (`verify`, `campaign verify`): the observed mode's line when the keeper is
    the anchor, else the mode as the signed records state it (AN-27); nothing when no mode is known."""
    from .ainative.keeper import texts

    mode = out.get("effective_mode")
    if mode is None:
        return ""
    return (texts.MODE_LINE[mode] if out["anchor"] == "keeper" else f"mode as stated in the signed records: {mode}") \
        + "\n"


def verify_mode_choices() -> list[str]:
    from .ainative.verify_mode import ACCEPT_MODES

    return list(ACCEPT_MODES)


# `--require-keeper-mode` of `project create` and `campaign create` (AN-28): the same flag, named once.
REQUIRE_KEEPER_MODE_HELP = ("the weakest keeper mode this {what} accepts, fixed now and signed into its registration "
                            "(AN-28); `separate-user` refuses a same-user keeper")

# `--accept-mode` of `verify` and `campaign verify` (AN-27, AN-28): one value, the same meaning for both.
ACCEPT_MODE_HELP = ("accept a same-user result (exit 0, stated in the output); a stricter project or campaign policy "
                    "still refuses it (AN-27, AN-28)")


# `gatedtrain campaign ...`, the person's campaign steps and the read-only views (design sections 5.5, 5.10, 5.11).

def _campaign_mode(trust, stated: str | None) -> str:
    """The mode a campaign command states: the weakest of what the keeper stated for the campaign (`stated`, from
    `campaign_status`) and this client's check of the keeper (`CampaignTrust.keeper_mode`, AN-29)."""
    from .ainative.keeper import modes

    return modes.weakest(trust.keeper_mode, *([stated] if stated in modes.MODES else []))


def _campaign_finish(args, mode: str | None, data: dict, human: str = "", *, warnings: list[str] | None = None,
                     note: str = "", **kw) -> int:
    """A campaign command's result with the observed keeper mode (AN-27), as the project commands state it: the
    mode in `data.keeper_mode`, its line first in the text, and for a same-user mode the line among the JSON warnings
    too (`_same_user_warnings`; the text carries it once). `mode` None (no keeper was asked): unchanged."""
    from .ainative.keeper import texts

    warnings = [*(warnings or []), *_same_user_warnings(mode)]
    if not _as_json(args):
        warnings = [w for w in warnings if w not in texts.MODE_LINE.values()]
    return _kfinish(args, data, _with_mode(data, human, mode, first=True, note=note), warnings=warnings, **kw)
# create, add-regression, confirm and approve are person-only: the keeper checks the owner uid, and no MCP tool wraps
# them.

def _campaign_file(path: str, field: str) -> bytes:
    from .ainative.campaign_rules import RULE

    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise Refused([Problem(RULE, field, f"cannot read the file ({type(exc).__name__})",
                               "pass the path of a readable file")]) from None


def _campaign_json(text: str, field: str) -> dict:
    from .ainative.campaign_rules import RULE

    try:
        doc = json.loads(text)
    except ValueError:
        doc = None
    if not isinstance(doc, dict):
        raise Refused([Problem(RULE, field, "the value is not a JSON object", "pass a JSON object, e.g. {}")])
    return doc


# `--deployment FILE` holds a sampler mapping and a few seeds (a few hundred bytes); the cap keeps a wrong path (a
# model file, a data file) from being read into memory and sent on.
DEPLOYMENT_FILE_MAX_BYTES = 64 * 1024


def _campaign_deployment(path: str | None) -> dict | None:
    """`--deployment FILE`: `{sampler, eval_seeds}`, as a scenario pack documents it for its round decoding; a
    pack's deployment record (`gatedtrain.ainative.deployment` at `schema_version` 1, the version the packs write)
    is taken as written, and another schema version is refused. A file above `DEPLOYMENT_FILE_MAX_BYTES` is refused
    unread. The sampler and the seeds are checked here with the keeper's own check
    (`registration.check_deployment`), so a bad one is refused before the directory is bound or anything is sent;
    the keeper checks them again."""
    from .ainative.campaign_rules import RULE
    from .ainative.trust_stages import SCHEMA_DEPLOYMENT, SCHEMA_VERSION
    from .registration import check_deployment

    if path is None:
        return None
    try:
        size = Path(path).stat().st_size
    except OSError:
        size = 0                                    # _campaign_file names the read error
    if size > DEPLOYMENT_FILE_MAX_BYTES:
        raise Refused([Problem(RULE, "--deployment", f"the file has {size:,} bytes, more than a deployment's "
                               f"{DEPLOYMENT_FILE_MAX_BYTES:,}", "pass the deployment file your scenario pack "
                               "documents for its round decoding")])
    doc = _campaign_json(_campaign_file(path, "--deployment").decode("utf-8", "replace"), "--deployment")
    version = doc.get("schema_version", SCHEMA_VERSION)
    if not {"sampler", "eval_seeds"} <= set(doc) <= {"sampler", "eval_seeds", "schema", "schema_version"} or \
            doc.get("schema", SCHEMA_DEPLOYMENT) != SCHEMA_DEPLOYMENT or \
            not (isinstance(version, int) and not isinstance(version, bool) and version == SCHEMA_VERSION):
        raise Refused([Problem(RULE, "--deployment", "the file is not a deployment {sampler, eval_seeds} (a scenario "
                               f"pack's {SCHEMA_DEPLOYMENT} record at schema_version {SCHEMA_VERSION} may also carry "
                               "its schema keys)",
                               "pass the deployment file your scenario pack documents for its round decoding")])
    dep = {"sampler": doc["sampler"], "eval_seeds": doc["eval_seeds"]}
    problems = check_deployment(dep)
    if problems:                                    # as the keeper's open refuses it (`state._campaign_deployment`)
        p = problems[0]
        raise Refused([Problem(RULE, p.field, f"{p.message} ({p.rule})", p.fix)])
    return dep


def _campaign_start_files(model_dir: str) -> list[dict]:
    """The start model's files (the plain files of the directory) as `{name, sha256}`."""
    from .ainative.campaign_client import file_sha256
    from .ainative.campaign_rules import RULE

    path = Path(model_dir)
    try:
        files = sorted(p for p in path.iterdir() if p.is_file() and not p.is_symlink())
    except OSError as exc:
        raise Refused([Problem(RULE, "--start-model", f"cannot read the model directory ({type(exc).__name__})",
                               "pass the start model's directory")]) from None
    if not files:
        raise Refused([Problem(RULE, "--start-model", "the directory holds no model file",
                               "pass the directory of the start model (its files are hashed)")])
    return [{"name": p.name, "sha256": file_sha256(p)} for p in files]


def _campaign_os_problem(exc: OSError) -> Problem:
    """A file system error of a campaign command as a plain refusal (its class and the system's message, no
    traceback)."""
    from .ainative.campaign_rules import RULE

    return Problem(RULE, "file", f"a file operation failed ({type(exc).__name__}: {exc.strerror or exc})",
                   "check the paths given and their permissions, then run the command again")


def _unbind(made: list[Path]) -> None:
    """Remove what a `campaign create` made when the keeper refused the open itself (it stored nothing under the new
    id): the binding `campaign.json` first, so the directory is no longer a campaign, then the key copy and the
    directory. When the binding cannot be removed nothing else is: the directory keeps a whole binding, which the next
    `create` resumes. The rest is best effort."""
    from .ainative.campaign_client import BINDING

    try:
        for path in made:
            if path.name == BINDING:
                path.unlink()
    except OSError:
        return
    for path in reversed([p for p in made if p.name != BINDING]):
        try:
            if path.is_dir() and not path.is_symlink():
                path.rmdir()
            else:
                path.unlink()
        except OSError:
            pass


# The person's waivers of `campaign close` (AN-18, design section 5.2): the words the yes prompt shows for each flag.
CLOSE_WAIVERS = {
    "--skip-closing-test": "close without the closing test (the headline is closing_test_not_run, never PASS)",
    "--abandon-pending": "close past a round whose regression check cannot complete (it is not accepted)"}


def _campaign_yes(args, sentence: str, shown: str, what: str) -> None:
    """The person's yes (AN-18): `--yes`, or `yes` on stdin after the prompt (stderr, so stdout stays the result)."""
    if args.yes:
        return
    if _as_json(args):                           # AN-1: under --json stdout is one object and stderr stays empty
        raise Refused([Problem("AN-18", "--yes", f"--json cannot prompt; the sentence to confirm is: {sentence}",
                               "rerun without --json to read the sentence and type yes, or pass --yes")])
    print(shown, file=sys.stderr)
    print(f"Type yes to record {what} in the keeper: ", end="", file=sys.stderr, flush=True)
    answer = sys.stdin.readline()
    if answer == "":
        raise Refused([Problem("AN-18", "stdin", "no answer was read: stdin ended before an answer",
                               "read the sentence above and rerun with --yes to confirm it")])
    if answer.strip() != "yes":
        raise Refused([Problem("AN-18", "stdin", f"{what} was not given (the answer was not `yes`)",
                               "read the sentence and answer yes to confirm it")])


def _campaign_summary(trust, values: dict) -> dict:
    """What `create` and `add-regression` show, from the keeper's `campaign_confirmation_plan` (`values`)."""
    from .ainative.keeper.state import _shown_hours

    regs = values["regression"] if isinstance(values["regression"], list) else []
    return {"campaign_id": trust.campaign_id,
            "regression": [{k: r[k] for k in ("name", "data_sha256", "n_sealed", "margin", "scorer")} for r in regs],
            "gpu_hours": values["gpu_hours"], "round_gpu_hours": _shown_hours(values["round_gpu_hours"]),
            "closing_gpu_hours": _shown_hours(values["closing_gpu_hours"]),
            "n_sealed_each": values["target"]["n_sealed_each"],
            "accept_inconclusive": values["accept_inconclusive"],
            "no_regression_guard": values["no_regression_guard"], "deployment": values.get("deployment")}


# `campaign create`'s `gpu_estimates` when one of the two estimates was given: (the given one, its flag, the other one,
# which is the keeper's default split of the budget). Both given: "given"; neither: "default_split".
GPU_ESTIMATE_ONE_GIVEN = {"round_given": ("round", "--round-gpu-hours", "closing"),
                          "closing_given": ("closing", "--closing-gpu-hours", "round")}


def _gpu_estimates_label(round_hours: float | None, closing_hours: float | None) -> str:
    """Where `campaign create`'s GPU estimates come from: "given", "default_split", or the one that was given."""
    if round_hours is not None and closing_hours is not None:
        return "given"
    if round_hours is not None:
        return "round_given"
    return "closing_given" if closing_hours is not None else "default_split"


def _campaign_human(root, summary: dict, sentence: str, extra: str = "") -> str:
    from .ainative.keeper import texts

    lines = [f"campaign: {root}", f"campaign id: {summary['campaign_id']}"]
    if summary.get("n_sealed_each") is not None:
        lines.append(f"sealed sets: S and C of {summary['n_sealed_each']:,} items each")
    if summary.get("gpu_hours") is not None:
        lines.append(f"GPU budget: {summary['gpu_hours']:g} hours; about {summary['round_gpu_hours']:g} hours per "
                     f"round and {summary['closing_gpu_hours']:g} hours for the closing test")
    split = ("the keeper's default split of the budget, which knows no scenario pack; take the per-round and closing "
             "GPU hours from your scenario pack's README for the decoding you use and create with --round-gpu-hours "
             "and --closing-gpu-hours (and --gpu-hours)")
    estimates = summary.get("gpu_estimates")
    if estimates == "given":
        lines.append("GPU estimates: as given (--round-gpu-hours, --closing-gpu-hours)")
    elif estimates == "default_split":
        lines.append(f"GPU estimates: {split}")
    elif estimates in GPU_ESTIMATE_ONE_GIVEN:
        given, flag, other = GPU_ESTIMATE_ONE_GIVEN[estimates]
        lines.append(f"GPU estimates: the {given} estimate as given ({flag}); the {other} estimate is {split}")
    for reg in summary["regression"]:
        lines.append(f"regression set {reg['name']}: {reg['n_sealed']:,} items, scorer {reg['scorer']}, margin "
                     f"{reg['margin']:g}")
    if summary.get("deployment") is not None:
        lines.append("decoding: " + ", ".join(v for _, v in texts.decoding_tokens(summary["deployment"])))
    elif "deployment" in summary:
        lines.append(f"decoding: {texts.DECODING_NOT_PINNED} (create with --deployment FILE, from your scenario "
                     "pack, to confirm it now)")
    if summary.get("no_regression_guard"):
        lines.append("regression guard: waived (no-regression-guard)")
    lines += [extra, "To confirm, read this sentence and run `gatedtrain campaign confirm <root>`:", sentence]
    return "\n".join(x for x in lines if x) + "\n"


def cmd_campaign_create(args) -> int:
    from .ainative import scorers
    from .ainative.campaign_client import CampaignTrust, OpenRefused, confirmation_sentence
    from .ainative.campaign_rules import RULE
    from .ainative.keeper import state as keeper_state

    try:
        raw = _campaign_file(args.data, "--data")
        reg_raw = None
        if args.regression_data is not None:
            if args.no_regression_guard:
                raise Refused([Problem(RULE, "--no-regression-guard", "a regression set and the waiver of the "
                                       "regression guard exclude each other", "pass one of them")])
            if args.regression_name is None:
                raise Refused([Problem(RULE, "--regression-name", "a regression set needs a name",
                                       "pass --regression-name NAME")])
            reg_raw = _campaign_file(args.regression_data, "--regression-data")
        spec = scorers.resolve(args.scorer)
        claim = {"scorer": args.scorer, "scorer_params": _campaign_json(args.scorer_params, "--scorer-params"),
                 "direction": spec.direction, "round_margin": args.round_margin,
                 "closing_margin": args.closing_margin}
        caps = {"max_rounds": args.max_rounds, "max_consecutive_fails": args.max_consecutive_fails}
        gpu_hours = args.gpu_hours if args.gpu_hours is not None else round(
            (args.max_rounds * keeper_state.ROUND_GPU_ANCHOR + keeper_state.CLOSING_GPU_ANCHOR)
            * keeper_state.GPU_BUDGET_FACTOR, 4)
        start = _campaign_start_files(args.start_model)
        deployment = _campaign_deployment(args.deployment)
        root = Path(args.root)
        require = args.require_keeper_mode.replace("-", "_")
        _required_mode_hello(Path(args.keeper).absolute(), args.require_keeper_mode)   # AN-28 before anything is made
        made = [p for p in (root, root / "campaign.json", root / "keeper.pub") if not p.exists()]
        trust = CampaignTrust.bind(root, Path(args.keeper))
        try:
            trust.open(raw, claim=claim, caps=caps, gpu_hours=gpu_hours, start_files=start,
                       round_mde=args.round_mde, accept_inconclusive=args.accept_inconclusive,
                       no_regression_guard=args.no_regression_guard, round_gpu_hours=args.round_gpu_hours,
                       closing_gpu_hours=args.closing_gpu_hours, start_model_dir=Path(args.start_model),
                       deployment=deployment, require_keeper_mode=require)
        except OpenRefused:
            # the keeper refused the open itself and stored nothing under this call's new id: undo the binding this
            # call made, so the directory is not left bound to a campaign that does not exist (never after a
            # transport or state refusal, or a refusal on this side after the keeper stored the campaign)
            _unbind(made)
            raise
        if reg_raw is not None:
            trust.add_regression(reg_raw, name=args.regression_name, margin=args.regression_margin,
                                 scorer=args.regression_scorer,
                                 scorer_params=(_campaign_json(args.regression_scorer_params,
                                                               "--regression-scorer-params")
                                                if args.regression_scorer_params else None))
        values = trust.confirmation_plan()
        sentence = confirmation_sentence(values)
        status = trust.status()
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    summary = {**_campaign_summary(trust, values),
               "gpu_estimates": _gpu_estimates_label(args.round_gpu_hours, args.closing_gpu_hours)}
    data = {**summary, "root": str(trust.root), "state": status["state"], "sentence": sentence,
            "keeper": {"socket": trust.socket, "fingerprint": trust.fingerprint, "require_keeper_mode": require}}
    extra = "" if args.no_regression_guard or reg_raw is not None else \
        "no regression set yet: add one with `gatedtrain campaign add-regression`, or create with --no-regression-guard"
    if require != _keeper_modes().REQUIRE_ANY:
        extra = f"requirement: {args.require_keeper_mode}\n{extra}"
    return _campaign_finish(args, _campaign_mode(trust, status.get("keeper_mode")), data,
                            _campaign_human(args.root, summary, sentence, extra))


def cmd_campaign_add_regression(args) -> int:
    from .ainative.campaign_client import CampaignTrust, confirmation_sentence
    from .ainative.campaign_rules import RULE

    try:
        for flag, value in (("--regression-data", args.regression_data), ("--regression-name", args.regression_name)):
            if value is None:
                raise Refused([Problem(RULE, flag, "a regression set needs its data and its name",
                                       "pass --regression-data FILE --regression-name NAME")])
        trust = CampaignTrust(Path(args.root))
        trust.add_regression(_campaign_file(args.regression_data, "--regression-data"), name=args.regression_name,
                             margin=args.regression_margin, scorer=args.regression_scorer,
                             scorer_params=(_campaign_json(args.regression_scorer_params, "--regression-scorer-params")
                                            if args.regression_scorer_params else None))
        values = trust.confirmation_plan()
        sentence = confirmation_sentence(values)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    summary = _campaign_summary(trust, values)
    return _campaign_finish(args, trust.keeper_mode, {**summary, "sentence": sentence},
                            _campaign_human(args.root, summary, sentence))


def cmd_campaign_confirm(args) -> int:
    """The person confirms the campaign: the sentence, built from the values the keeper will sign
    (`campaign_confirmation_plan`, never from a file in the campaign directory), names the data, sizes, the claim,
    margins, regression sets, caps, GPU budget and start files; `yes` on stdin or `--yes` records it in the keeper."""
    from .ainative import signing
    from .ainative.campaign_client import CampaignTrust, confirmation_sentence

    try:
        trust = CampaignTrust(Path(args.root))
        plan = trust.confirmation_plan()
        sentence = confirmation_sentence(plan)
        _campaign_yes(args, sentence, sentence, "this campaign confirmation")
        env = trust.confirm(sentence)
        if env["record"].get("sentence") != sentence:
            raise Refused([Problem("AN-14", "campaign_confirmation", "the keeper's signed confirmation holds another "
                                   "sentence than the one shown (the campaign was confirmed before)",
                                   "a confirmed campaign is fixed; open a new campaign to change it")])
        signed = {k: v for k, v in env["record"].items() if k not in ("sentence", "peer_uid", "utc")}
        if signed != {k: v for k, v in plan.items() if k != "confirmed"}:
            raise Refused([Problem("AN-14", "campaign_confirmation", "the keeper's signed confirmation holds other "
                                   "campaign values than the ones the sentence was built from",
                                   "do not run rounds on this campaign; check the keeper and its records "
                                   "(`gatedtrain campaign verify`)")])
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    sha = signing.envelope_sha256(env)
    return _campaign_finish(args, trust.keeper_mode, {"sentence": sentence, "envelope_sha256": sha},
                            f"{sentence}\nconfirmed: {sha}\n")


def cmd_campaign_approve(args) -> int:
    """The person approves the next round: shows its number, GPU estimate and the hours left, then records the
    approval with a sentence that names them (`campaign_round_plan`, `campaign_approve_round`)."""
    from .ainative import signing
    from .ainative.campaign_client import CampaignTrust, approval_sentence

    try:
        trust = CampaignTrust(Path(args.root))
        plan = trust.round_plan()
        sentence = approval_sentence(trust.campaign_id, plan)
        shown = "\n".join([
            f"round {plan['round']}: about {plan['round_gpu_hours']:g} GPU hours; {plan['gpu_hours_left']:g} of "
            f"{plan['gpu_hours']:g} GPU hours are left, and the closing test needs {plan['closing_gpu_hours']:g}",
            _gpu_line(plan["gpu_hours_used"], plan["gpu_hours"], plan["driver_gpu_hours"], plan["keeper_gpu_hours"]),
            *_not_reported_lines(plan["driver_gpu_not_reported"]), sentence])
        _campaign_yes(args, sentence, shown, f"the approval of round {plan['round']}")
        env = trust.approve_round(plan["round"], sentence)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    sha = signing.envelope_sha256(env)
    data = {"round": plan["round"], "round_gpu_hours": plan["round_gpu_hours"],
            "closing_gpu_hours": plan["closing_gpu_hours"], "gpu_hours_left": plan["gpu_hours_left"],
            "driver_gpu_not_reported": plan["driver_gpu_not_reported"], "sentence": sentence, "envelope_sha256": sha}
    # under --yes no prompt showed the plan and the sentence the keeper signed, so they are printed here;
    # after a typed yes the prompt showed them once already
    head = f"{shown}\n" if args.yes else ""
    return _campaign_finish(args, trust.keeper_mode, data, f"{head}round {plan['round']} approved "
                            f"({plan['round_gpu_hours']:g} GPU hours, {plan['gpu_hours_left']:g} left): {sha}\n")


def cmd_campaign_round_open(args) -> int:
    from .ainative import signing
    from .ainative.campaign_client import CampaignTrust
    from .ainative.project import Project

    try:
        trust = CampaignTrust(Path(args.root))
        project_id = args.project_id
        project_dir = None
        if project_id is None:
            from .ainative.keeper_trust import load_binding

            binding = load_binding(Project.load(Path(args.project)))
            if binding is None:
                raise Refused([Problem("AN-14", "--project", "the project has no keeper binding",
                                       "create it with `gatedtrain project create --keeper SOCKET`")])
            if binding.fingerprint != trust.fingerprint:
                raise Refused([Problem("AN-14", "--project", "the project is bound to another keeper key than the "
                                       "campaign", "bind the project to the campaign's keeper")])
            project_id = binding.project_id
            project_dir = Path(args.project)
        result = trust.round_open(project_id, project=project_dir)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    # the round project's receipts get its signed round_open, so its stages (the intake plan first) know it is
    # enrolled without asking the keeper; the round is open either way
    try:
        warnings = [] if project_dir is None else _sync_receipts(Project.load(project_dir))
    except OSError as exc:
        warnings = [f"the receipts were not synced with the keeper: {type(exc).__name__}"]
    sha = signing.envelope_sha256(result["round_open"])
    data = {"round": result["round"], "start_files": result["start_files"], "envelope_sha256": sha}
    return _campaign_finish(args, trust.keeper_mode, data, f"round {result['round']} opened for project {project_id}\n",
                            warnings=warnings)


def cmd_campaign_abandon(args) -> int:
    from .ainative.campaign_client import CampaignTrust

    try:
        trust = CampaignTrust(Path(args.root))
        result = trust.round_abandon(args.round)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    return _campaign_finish(args, trust.keeper_mode, result, f"round {result['round']} abandoned\n")


def _gpu_line(used: float, budget: float, driver: float, keeper: float) -> str:
    """The campaign's GPU hours with each part labelled: the keeper's own from its signed records and
    the driver-reported ones, which the keeper does not check, against the whole budget."""
    return (f"GPU hours: {used:g} used of {budget:g} (driver-reported {driver:g}, not checked by the keeper; keeper "
            f"{keeper:g}, from its signed records)")


def _not_reported_lines(rounds: list[int]) -> list[str]:
    """One line per round whose driver GPU hours never reached the keeper (`driver_gpu_not_reported` of the round
    plan): the hours used count them as 0, so the budget shown is under-reported by those rounds."""
    return [f"round {n}: driver GPU hours not reported" for n in rounds]


def cmd_campaign_status(args) -> int:
    """The agent-visible view only (design section 5.5): states, caps, wealth and GPU hours, never a score. The GPU
    hours are split into the driver-reported and the keeper's own (`campaign_round_plan`), against the budget; a
    damaged campaign shows its state without them."""
    from .ainative.campaign_client import CampaignTrust

    try:
        trust = CampaignTrust(Path(args.root))
        status = trust.status()
        plan = trust.round_plan() if status["state"] != "damaged" else None
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    gpu = None if plan is None else {"budget": plan["gpu_hours"], "used": plan["gpu_hours_used"],
                                     "driver_reported": plan["driver_gpu_hours"], "keeper": plan["keeper_gpu_hours"],
                                     "left": plan["gpu_hours_left"],
                                     "driver_not_reported": plan["driver_gpu_not_reported"]}
    lines = [f"state: {status['state']}",
             f"GPU hours used (driver-reported plus the keeper's own): {status['gpu_hours_used']:g}" if gpu is None
             else _gpu_line(gpu["used"], gpu["budget"], gpu["driver_reported"], gpu["keeper"])
             + f"; {gpu['left']:g} left",
             *([] if gpu is None else _not_reported_lines(gpu["driver_not_reported"])),
             f"caps: {status['caps']['max_rounds']} rounds, stop after {status['caps']['max_consecutive_fails']} "
             "that did not pass in a row"]
    for r in status["rounds"]:
        lines.append(f"round {r['n']}: {r['state']}, {'accepted' if r['accepted'] else 'not accepted'}")
    w = status["wealth"]
    lines.append("alpha wealth: S " + f"{w['s']:g}, C {w['c']:g}" + (
        "" if w["r_can_fund"] is None else
        f"; regression sets {'can' if w['r_can_fund'] else 'cannot'} fund another round and the closing test"))
    lines.append("chain head: " + ", ".join(f"{n} {s}" for n, s in status["chain_head"]))
    return _campaign_finish(args, _campaign_mode(trust, status.get("keeper_mode")), {**status, "gpu": gpu},
                            "\n".join(lines) + "\n")


def cmd_campaign_account_gpu(args) -> int:
    """The driver's GPU seconds of round N so far, as a running total from its backend's job records (AN-10:
    driver-reported, cooperative, not checked by the keeper). A round project's `report` stage sends this itself;
    the command is for a correction or a round whose project did not reach its report. A total below the one on
    record is refused."""
    from .ainative.campaign_client import CampaignTrust

    try:
        trust = CampaignTrust(Path(args.root))
        out = trust.account_gpu(args.round, args.seconds)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    return _campaign_finish(args, trust.keeper_mode, out, f"round {out['round']}: {out['gpu_seconds']} GPU seconds, "
                            f"{out['source']} (not checked by the keeper); the campaign has used "
                            f"{out['gpu_hours_used']:g} GPU hours, {out['gpu_hours_left']:g} left\n")


def _campaign_arm(path: str | None, field: str) -> dict | None:
    """A model record file for the closing test: `{record, sha256}`, or a bare record whose sha256 is computed."""
    from .canonical import canonical_json, sha256_bytes

    if path is None:
        return None
    doc = _campaign_json(_campaign_file(path, field).decode("utf-8", "replace"), field)
    if set(doc) == {"record", "sha256"}:
        return doc
    return {"record": doc, "sha256": sha256_bytes(canonical_json(doc))}


def _report_lines(rec: dict, mode: str | None = None) -> list[str]:
    """The campaign report as text; `mode`: the mode to state (AN-27), which a same-user headline line carries as
    its qualifier, as a project report's headline does (default: the report's own `keeper_mode`)."""
    from .ainative.keeper import modes, texts

    mode = mode if mode is not None else rec.get("keeper_mode")
    suffix = texts.HEADLINE_SUFFIX_SAME_USER if mode == modes.SAME_USER else ""
    lines = [f"headline: {rec['headline']}{suffix}", *rec.get("summary", [])]
    if isinstance(rec.get("decoding"), dict):                 # the estimand the scores state
        lines.append(rec["decoding"].get("text"))
    for r in rec.get("rounds", []):
        lines.append(f"round {r['round']}: {r['state']}, {'accepted' if r['accepted'] else 'not accepted'} "
                     f"({r['reason']})")
    closing = (rec.get("closing") or {}).get("c")
    if closing:
        shown = closing.get("display") or {}
        lines.append(f"closing test on C: {closing.get('status')}, effect {shown.get('effect')}, interval "
                     f"[{shown.get('ci_lower')}, {shown.get('ci_upper')}]")
    skipped = rec.get("closing_test")
    if skipped:
        lines.append(f"closing test: not run (closed by the person, reason {skipped.get('reason')})")
    for reg in (rec.get("closing") or {}).get("regression") or []:
        if reg.get("tested"):
            lines.append(f"regression set {reg.get('name')}: {reg.get('status')}, "
                         f"{'held' if reg.get('held') else 'not held'}")
        else:
            lines.append(f"regression set {reg.get('name')}: not tested ({reg.get('not_tested')})")
    gpu = rec.get("gpu") or {}
    if gpu.get("keeper_gpu_hours") is not None:
        from .ainative.keeper.state import _shown_hours

        keeper, driver = gpu["keeper_gpu_hours"], (gpu.get("driver_reported") or {}).get("gpu_hours", 0.0)
        lines.append(_gpu_line(_shown_hours(keeper + driver), gpu.get("budget_gpu_hours"), _shown_hours(driver),
                               _shown_hours(keeper)))
    return lines


def _campaign_report_result(args, env: dict, trust=None) -> int:
    """The signed campaign report: the mode it states (`keeper_mode`; else the mode of its guarantee text), weakened
    by this client's check of the keeper when the command asked the keeper (`trust` checked: `close`, or `report` of
    a report not kept yet); a weaker check is said in a line before the report. Without a check (a stored report)
    the mode line says the mode is the report's (`STATED_BY_REPORT`)."""
    from .ainative import signing
    from .ainative.keeper import modes

    rec = env["record"]
    stated = rec.get("keeper_mode") if rec.get("keeper_mode") in modes.MODES else \
        modes.mode_of_text(rec.get("sealed_guarantee"))
    checked = trust._keeper_mode if trust is not None else None
    known = [m for m in (stated, checked) if m in modes.MODES]
    mode = modes.weakest(*known) if known else None
    data = {"report": rec, "envelope_sha256": signing.envelope_sha256(env), "report_keeper_mode": stated}
    human = ("" if mode is None else _checked_weaker_line(stated, mode)) + "\n".join(_report_lines(rec, mode)) + "\n"
    return _campaign_finish(args, mode, data, human, note=STATED_BY_REPORT if checked is None else "")


def cmd_campaign_close(args) -> int:
    """Close the campaign and print its signed report. `--skip-closing-test` and `--abandon-pending` are the person's
    waivers (AN-18): each needs `--yes` or `yes` typed after the prompt that names it (`CLOSE_WAIVERS`), as `confirm`
    and `approve` do, before the keeper is asked; the keeper also takes them from the owner uid only."""
    from .ainative.campaign_client import CampaignTrust

    try:
        trust = CampaignTrust(Path(args.root))
        waivers = [CLOSE_WAIVERS[flag] for flag, on in (("--skip-closing-test", args.skip_closing_test),
                                                        ("--abandon-pending", args.abandon_pending)) if on]
        if waivers:
            sentence = f"I {' and '.join(waivers)} for campaign {trust.campaign_id}."
            _campaign_yes(args, sentence, sentence, "this waiver")
        env = trust.close(_campaign_arm(args.final, "--final"), _campaign_arm(args.baseline, "--baseline"),
                          abandon_pending=args.abandon_pending, skip_closing_test=args.skip_closing_test)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    return _campaign_report_result(args, env, trust)


def cmd_campaign_report(args) -> int:
    """Print the closed campaign's signed report. A campaign that is not closed is refused here; this command never
    closes it (`close` does)."""
    from .ainative.campaign_client import CampaignTrust
    from .ainative.campaign_rules import RULE

    try:
        trust = CampaignTrust(Path(args.root))
        env = trust.stored_report()
        if env is None:
            if trust.status()["state"] != "closed":
                raise Refused([Problem(RULE, "campaign", "the campaign is not closed, so it has no report yet",
                                       "close it with `gatedtrain campaign close`")])
            env = trust.close()                   # a closed campaign: the keeper returns its stored report
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    return _campaign_report_result(args, env, trust)


def cmd_campaign_verify(args) -> int:
    """AN-14 for a closed campaign, with the exit codes of `gatedtrain verify`: 0 when every check passes against an
    anchor (the keeper's key or --fingerprint) and every submitted round's project was found and verified; 1 when
    only consistency was checked (no anchor, a same-user keeper or one whose owner reaches a rootful daemon), a
    report or the records state another guarantee or a same-user mode, or a round project was not found; 3 on a bad
    signature or a mismatch (and on a campaign that is not closed, a policy the evidence does not meet, AN-28, or a
    keeper whose claim the kernel contradicts, AN-29). `--accept-mode same-user` turns exactly a same-user result
    with every round project verified into exit 0 and says so. A waived regression guard is stated as a
    warning."""
    from .ainative import verify_mode
    from .ainative.verify_campaign import (campaign_accepted_weaker, campaign_exit_ok, campaign_warnings,
                                           verify_campaign)

    try:
        out = verify_campaign(Path(args.root).absolute(), keeper=Path(args.keeper) if args.keeper else None,
                              fingerprint=args.fingerprint)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except OSError as exc:
        return _krefuse(args, [_campaign_os_problem(exc)])
    gpu = out["gpu"]
    lines = [f"headline: {out['headline']}; {out['rounds']} round(s); regression guard {out['regression_guard']}",
             f"GPU hours, {gpu['keeper']['label']}: {gpu['keeper']['gpu_hours']}"]
    if gpu["driver_reported"] is not None:
        lines.append(f"GPU hours, {gpu['driver_reported']['label']} (not checked): "
                     f"{gpu['driver_reported']['gpu_hours']}")
    if campaign_accepted_weaker(out, args.accept_mode):          # AN-27: the reader's own, per-call decision
        head = (f"accepted (weaker mode): {out['checked']} records under key {out['fingerprint']} checked against the "
                f"{out['anchor']}")
        return _kfinish(args, {**out, "accepted_weaker_mode": True},
                        "\n".join([head, *lines, verify_mode.ACCEPTED_WEAKER_MODE]) + "\n",
                        warnings=campaign_warnings(out))
    ok = campaign_exit_ok(out)
    head = (f"verified against the {out['anchor']}" if ok else f"consistent ({out['anchor']} anchor, see warnings)") \
        + f": {out['checked']} records under key {out['fingerprint']}"
    return _kfinish(args, out, "\n".join([head, *lines]) + "\n" + _verified_mode_line(out), ok=ok,
                    exit_code=EXIT_OK if ok else EXIT_NOT_PASS, warnings=campaign_warnings(out))


def _add_campaign(sub) -> None:
    from .ainative import campaign_rules
    from .ainative.keeper import state as keeper_state

    p = sub.add_parser("campaign", help="self-rewriting campaigns: create, confirm, approve rounds, close, report")
    cs = p.add_subparsers(dest="campaign_cmd", required=True)

    def regression_options(c) -> None:
        c.add_argument("--regression-data", metavar="FILE", help="a regression set's labelled rows (JSONL)")
        c.add_argument("--regression-name", metavar="NAME", help="the regression set's name")
        c.add_argument("--regression-margin", type=float, default=None, metavar="M",
                       help="the largest drop that still counts as held "
                            f"(default {keeper_state.DEFAULT_REGRESSION_MARGIN:g})")
        c.add_argument("--regression-scorer", metavar="S", help="the regression set's scorer (default: the claim's)")
        c.add_argument("--regression-scorer-params", metavar="JSON", help="the regression scorer's parameters")

    c = cs.add_parser("create", help="open a campaign on a target data file and show what to confirm")
    c.add_argument("--require-keeper-mode", choices=[m.replace("_", "-") for m in _keeper_modes().REQUIREMENTS],
                   default=_keeper_modes().REQUIRE_ANY, help=REQUIRE_KEEPER_MODE_HELP.format(what="campaign"))
    c.add_argument("root", help="the campaign directory to create")
    c.add_argument("--keeper", required=True, metavar="SOCKET", help="the keeper's socket")
    c.add_argument("--data", required=True, metavar="FILE", help="the target data (JSONL of input and label)")
    c.add_argument("--scorer", required=True, metavar="NAME", help="the deciding scorer")
    c.add_argument("--scorer-params", default="{}", metavar="JSON", help="the scorer's parameters (a JSON object)")
    c.add_argument("--round-margin", type=float, default=0.0, metavar="M",
                   help="the gain a round must show on S to pass (default 0)")
    c.add_argument("--closing-margin", type=float, default=0.0, metavar="M",
                   help="the gain the final model must show on C, more than this (default 0: any gain)")
    c.add_argument("--round-mde", type=float, default=None, metavar="M",
                   help=f"the smallest round gain the sets are sized for (default {keeper_state.DEFAULT_ROUND_MDE:g})")
    c.add_argument("--start-model", required=True, metavar="DIR", help="the start model's directory (files are hashed)")
    c.add_argument("--max-rounds", type=int, default=campaign_rules.DEFAULT_MAX_ROUNDS,
                   help=f"rounds at most (default {campaign_rules.DEFAULT_MAX_ROUNDS}, "
                        f"at most {campaign_rules.HARD_CEILING})")
    c.add_argument("--max-consecutive-fails", type=int, default=campaign_rules.DEFAULT_MAX_CONSECUTIVE_FAILS,
                   help="stop after this many rounds in a row that were not accepted "
                        f"(default {campaign_rules.DEFAULT_MAX_CONSECUTIVE_FAILS})")
    c.add_argument("--gpu-hours", type=float, default=None, metavar="H",
                   help=f"the campaign's GPU budget (default: --max-rounds rounds at {keeper_state.ROUND_GPU_ANCHOR:g} "
                        f"hours and the closing test at {keeper_state.CLOSING_GPU_ANCHOR:g} hours, plus "
                        f"{(keeper_state.GPU_BUDGET_FACTOR - 1) * 100:g} percent)")
    c.add_argument("--round-gpu-hours", type=float, default=None, metavar="H", help="one round's GPU estimate")
    c.add_argument("--closing-gpu-hours", type=float, default=None, metavar="H", help="the closing test's GPU estimate")
    c.add_argument("--deployment", metavar="FILE",
                   help="the round decoding (JSON {sampler, eval_seeds}, as your scenario pack documents it): pinned "
                        "now and named in the confirmation (default: pinned by round 1)")
    c.add_argument("--accept-inconclusive", action="store_true",
                   help="go on although the data are smaller than the plan needs (the tests will most likely be "
                        "INCONCLUSIVE)")
    c.add_argument("--no-regression-guard", action="store_true",
                   help="waive the regression guard: nothing tests whether the model loses other abilities")
    regression_options(c)
    c.set_defaults(func=cmd_campaign_create)

    c = cs.add_parser("add-regression", help="add a regression set before the campaign is confirmed")
    c.add_argument("root")
    regression_options(c)
    c.set_defaults(func=cmd_campaign_add_regression)

    c = cs.add_parser("confirm", help="show the campaign sentence and record the person's confirmation")
    c.add_argument("root")
    c.add_argument("--yes", action="store_true", help="confirm without reading `yes` from stdin")
    c.set_defaults(func=cmd_campaign_confirm)

    c = cs.add_parser("approve", help="show the next round's cost and record the person's approval of it")
    c.add_argument("root")
    c.add_argument("--yes", action="store_true", help="approve without reading `yes` from stdin")
    c.set_defaults(func=cmd_campaign_approve)

    c = cs.add_parser("round-open", help="open the approved next round for a project")
    c.add_argument("root")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--project", metavar="DIR", help="the round's project directory, bound to the campaign's keeper")
    g.add_argument("--project-id", metavar="ID", help="the round project's id (sha256:<64 hex>)")
    c.set_defaults(func=cmd_campaign_round_open)

    c = cs.add_parser("abandon", help="abandon a round that was not submitted")
    c.add_argument("root")
    c.add_argument("--round", required=True, type=int, metavar="N")
    c.set_defaults(func=cmd_campaign_abandon)

    c = cs.add_parser("status", help="the campaign's state, rounds, caps and GPU hours (never a score)")
    c.add_argument("root")
    c.set_defaults(func=cmd_campaign_status)

    c = cs.add_parser("account-gpu", help="report the driver's GPU seconds of a round so far (driver-reported, not "
                      "checked by the keeper)")
    c.add_argument("root")
    c.add_argument("--round", required=True, type=int, metavar="N")
    c.add_argument("--seconds", required=True, type=int, metavar="S",
                   help="the round's GPU seconds so far from the backend's job records (a running total)")
    c.set_defaults(func=cmd_campaign_account_gpu)

    c = cs.add_parser("close", help="close the campaign and print its signed report")
    c.add_argument("root")
    c.add_argument("--final", metavar="FILE", help="the final model's record (JSON; optional: the keeper uses the "
                   "record it kept; checked to list the chain head's files)")
    c.add_argument("--baseline", metavar="FILE", help="the start model's record (JSON; optional: the keeper uses the "
                   "record it kept; checked to list the start files)")
    c.add_argument("--abandon-pending", action="store_true",
                   help="the person's choice: close past a round whose regression check cannot complete")
    c.add_argument("--skip-closing-test", action="store_true",
                   help="the person's choice: close without the closing test when it can never run (headline "
                        "closing_test_not_run, never PASS)")
    c.add_argument("--yes", action="store_true", help="give a waiver above without reading `yes` from stdin")
    c.set_defaults(func=cmd_campaign_close)

    c = cs.add_parser("report", help="print the closed campaign's signed report")
    c.add_argument("root")
    c.set_defaults(func=cmd_campaign_report)

    c = cs.add_parser("verify", help="check a campaign's signed records against the keeper or a fingerprint")
    c.add_argument("root")
    c.add_argument("--keeper", metavar="SOCKET")
    c.add_argument("--fingerprint", metavar="FP")
    c.add_argument("--accept-mode", choices=verify_mode_choices(), help=ACCEPT_MODE_HELP)
    c.set_defaults(func=cmd_campaign_verify)


def _add_keeper(sub) -> None:
    from .ainative.keeper import setup

    p = sub.add_parser("keeper", help="AI-native keeper (Linux only): serve, fingerprint, confirm")
    ks = p.add_subparsers(dest="keeper_cmd", required=True)
    c = ks.add_parser("serve", help="serve the keeper on a Unix socket until SIGTERM")
    c.add_argument("--state", required=True, metavar="DIR", help="the keeper's state directory")
    c.add_argument("--socket", required=True, metavar="PATH", help="the Unix socket path (at most 107 bytes)")
    c.add_argument("--owner-uid", required=True, type=int, metavar="UID",
                   help="the uid allowed to connect besides the keeper's own")
    c.add_argument("--inference-image", metavar="ID",
                   help="run batch generators in containers of this image ID (sha256:<64 hex>) on the keeper's own "
                        "rootless Docker daemon (AN-25); without it a batch generator is refused")
    c.add_argument("--inference-ref", metavar="REF",
                   help="the reference (pinned by digest) the daemon holds the image under (default: the ID)")
    c.add_argument("--eval-tree", action="append", metavar="DIR",
                   help="a tree mounted read-only at its own path into the container, owned by the keeper uid or root and writable by no one else (repeatable)")
    c.add_argument("--docker-host", metavar="URL",
                   help="the keeper's rootless daemon (default unix:///run/user/<keeper uid>/docker.sock)")
    c.add_argument("--docker", metavar="PATH", help="the Docker CLI's absolute path (default /usr/bin/docker)")
    c.add_argument("--nvidia-smi", metavar="PATH",
                   help="nvidia-smi's absolute path, for a GPU batch generator (default /usr/bin/nvidia-smi)")
    _add_keeper_gpu_options(c, "(needs --inference-image)")
    c.add_argument("--allow-label-free", action="append", metavar="PACK",
                   help="register label-free sets (items without a ground truth, AN-40) for this installed scenario "
                        "pack (repeatable); the keeper owner's setting only, recorded in the signed environment record")
    c.add_argument("--asset-lock", metavar="FILE",
                   help="the owner's lock of generator assets (AN-38), a regular file owned by the keeper uid or root "
                        "that no one else can write; needs --asset-dir and --inference-image")
    c.add_argument("--asset-dir", metavar="DIR",
                   help="the directory with one subdirectory per locked asset name, mounted read-only at "
                        "/assets/<name> into a generator that declares the asset (AN-38); needs --asset-lock")
    c.set_defaults(func=cmd_keeper_serve)

    c = ks.add_parser("fingerprint", help="print the fingerprint of the key the keeper serves; keep it out of band")
    c.add_argument("--socket", required=True, metavar="PATH")
    c.set_defaults(func=cmd_keeper_fingerprint)

    c = ks.add_parser("confirm", help="show the deciding metric's sentence and record its confirmation (AN-18)")
    c.add_argument("root", help="the project directory, bound to a keeper")
    c.add_argument("--decision", metavar="FILE",
                   help="the preregister decision (JSON): its scorer, scorer_params and margin are confirmed")
    c.add_argument("--yes", action="store_true", help="confirm without reading `yes` from stdin")
    c.set_defaults(func=cmd_keeper_confirm)

    p = sub.add_parser("setup", help="print the commands that install a component; runs nothing (AN-19)")
    ss = p.add_subparsers(dest="setup_cmd", required=True)
    c = ss.add_parser("keeper", help="print the commands and the systemd unit that install the keeper")
    c.add_argument("--mode", choices=("same-user", "separate-user"), default=None,
                   help="same-user (the default since 0.7.0, with a warning when left out): your own user, no sudo, "
                        "no sealing from your account; separate-user: a keeper user, sudo commands, the sealed-data "
                        "guarantee")
    from . import cli_layout

    cli_layout.add_layout_option(c)
    c.add_argument("--user", help=f"separate-user: the keeper's system user (default {setup.DEFAULT_USER})")
    c.add_argument("--state", metavar="DIR", help="the keeper's state directory (default: per mode)")
    c.add_argument("--socket", metavar="PATH", help="the keeper's socket (default: per mode)")
    c.add_argument("--venv", metavar="DIR", help=f"separate-user: the root-owned virtual environment (default "
                                                f"{setup.DEFAULT_VENV})")
    c.add_argument("--executable", metavar="PATH",
                   help="same-user: the gatedtrain command the unit runs (default: the one next to this Python; give "
                        "a link at a plain path when that path holds a space, `%%` or `$`)")
    c.add_argument("--owner-uid", type=int, metavar="UID", help="the user the keeper serves (default: yours)")
    c.add_argument("--packages", nargs="+", metavar="SPEC",
                   help="scenario packs as NAME==VERSION (default: the installed packs at their versions)")
    c.add_argument("--inference-image", metavar="ID",
                   help="the inference image ID (sha256:<64 hex>) printed into ExecStart= (AN-25)")
    c.add_argument("--eval-tree", action="append", metavar="DIR",
                   help="an eval tree printed into ExecStart=: owned by the keeper's uid or root, writable by no one else "
                        "(repeatable; needs --inference-image)")
    c.add_argument("--docker-host", metavar="URL",
                   help="the keeper's rootless daemon printed into ExecStart= (needs --inference-image)")
    _add_keeper_gpu_options(c, "printed into ExecStart= (needs --inference-image)")
    c.add_argument("--asset-lock", metavar="FILE",
                   help="the owner's lock of generator assets (AN-38) printed into ExecStart=: a regular file owned by "
                        "the keeper's uid or root that no one else can write; needs --asset-dir and --inference-image")
    c.add_argument("--asset-dir", metavar="DIR",
                   help="the directory with one subdirectory per locked asset name (AN-38) printed into ExecStart=; "
                        "needs --asset-lock and --inference-image")
    c.add_argument("--allow-label-free", action="append", metavar="PACK",
                   help="register label-free sets (items without a ground truth, AN-40) for this installed scenario "
                        "pack: printed into ExecStart= (repeatable); the keeper owner's setting")
    c.set_defaults(func=cmd_setup_keeper)

    from .ainative import hostsetup

    c = ss.add_parser("host", help="print the root script that sets up rootless Docker for you and the keeper "
                                   "(AN-20); runs nothing")
    c.add_argument("--owner", metavar="NAME", help="the user the keeper serves (default: you)")
    c.add_argument("--owner-uid", type=int, metavar="UID", help="the owner's uid (default: the owner's uid here)")
    cli_layout.add_layout_option(c)
    c.add_argument("--keeper-user", metavar="NAME", help="the keeper's system user")
    c.add_argument("--keeper-home", metavar="DIR")
    c.add_argument("--keeper-data-root", metavar="DIR",
                   help="the keeper's rootless Docker data root")
    c.add_argument("--owner-data-root", metavar="DIR",
                   help="the owner's rootless Docker data root")
    c.add_argument("--handoff", metavar="DIR",
                   help="the hand-off directory (the owner's output_root)")
    c.add_argument("--state", metavar="DIR", help="the keeper's state (as setup keeper)")
    c.add_argument("--socket", metavar="PATH", help="the keeper's socket (as setup "
                                                                                  "keeper)")
    c.add_argument("--venv", metavar="DIR", help="the keeper's venv (as setup keeper)")
    c.add_argument("--inference-image", metavar="REF@sha256:...",
                   help="the inference base image, pinned by digest, the keeper's daemon pulls; its ID goes into a "
                        "drop-in of the keeper's unit")
    c.add_argument("--eval-requirements", metavar="FILE",
                   help="hash-pinned requirements of the keeper's eval venv (needs --eval-python)")
    c.add_argument("--eval-python", metavar="PATH",
                   help=f"the interpreter the eval venv is created from, under {hostsetup.DEFAULT_EVAL_PYTHON_ROOT}")
    c.add_argument("--eval-venv", metavar="DIR",
                   help="the keeper's root-owned eval venv")
    c.add_argument("--confirm-group-removal", action="store_true",
                   help="pause before removing you from the docker group")
    c.set_defaults(func=cmd_setup_host)

    c = ss.add_parser("eval-tree", help="print the user-level script that builds a same-user keeper's eval tree "
                                        "(AN-36), or --check a built one; runs nothing",
                       description="Prints a script you run as yourself (no sudo) that builds the eval tree a "
                                   "same-user keeper mounts for a pack's batch generator. Same-user keeper only: a "
                                   "separate-user keeper refuses a tree you own (use `setup host` for that).")
    c.add_argument("--requirements", metavar="FILE",
                   help="the pack's hash-pinned eval requirements (eval-requirements.txt in the installed package)")
    c.add_argument("--python-version", metavar="X.Y",
                   help="the CPython version the pack's eval lock names, such as 3.12; uv installs it")
    cli_layout.add_layout_option(c)
    c.add_argument("--root", metavar="DIR",
                   help="where the tree is built (default: beside the keeper's state directory under your XDG data "
                        "directory); same-user keeper only: a separate-user keeper refuses a tree you own")
    c.add_argument("--executable", metavar="PATH",
                   help="the gatedtrain command the script's final check runs (default: the one next to this Python)")
    c.add_argument("--check", action="store_true",
                   help="read-only: verify the tree under --root with the keeper's own rule (AN-13) and exit")
    c.set_defaults(func=cmd_setup_eval_tree)

    from . import cli_setup_check, cli_setup_guide

    cli_setup_check.add_parser(ss)
    cli_setup_guide.add_parser(ss)
    cli_layout.add_parser(ss)

    p = sub.add_parser("verify", help="check a keeper project's signed records against the keeper or a fingerprint "
                                      "(AN-14)")
    p.add_argument("root", help="the project directory")
    p.add_argument("--keeper", metavar="SOCKET", help="anchor on the key the keeper at this socket serves")
    p.add_argument("--fingerprint", metavar="FP", help="anchor on a key fingerprint held out of band")
    p.add_argument("--accept-mode", choices=verify_mode_choices(), help=ACCEPT_MODE_HELP)
    p.add_argument("--require-maintainer-images", action="store_true",
                   help="exit 1 unless a report states its trainer images and every one is in the maintainer lock: a "
                        "project with no report, a report with no image list (undeclared) or a user-added image "
                        "fails (IMG-9)")
    p.set_defaults(func=cmd_verify)


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """Under the top-level `--json`, a usage error is raised (and wrapped by `main`) instead of printed and exited."""

    json_errors = False

    def error(self, message: str):
        if _Parser.json_errors:
            raise _UsageError(message)
        super().error(message)


def _json_requested(argv: list[str]) -> tuple[bool, str]:
    """(top-level `--json` given, the subcommand token): only options before the first positional count."""
    as_json = False
    for tok in argv:
        if tok == "--json":
            as_json = True
        elif not tok.startswith("-"):
            return as_json, tok
    return as_json, "gatedtrain"


DEFAULT_RUNS_ROOT = "runs"          # where `run` writes its run directories and the other commands look


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="gatedtrain", description=f"walking-skeleton prototype {__version__} "
                                 f"(prototype, unpromotable; Tier A stand-ins are {STUB_MARK})")
    ap.add_argument("--version", action="version", version=f"gatedtrain {__version__}")
    ap.add_argument("--json", action="store_true",
                    help="print one JSON object (schema gatedtrain.cli_result) instead of text; goes before the "
                         "subcommand (AN-1)")
    sub = ap.add_subparsers(dest="command", required=True)

    from . import cli_image                              # IMG-5, IMG-6: `gatedtrain image list|check|add`
    cli_image.register(sub)

    p = sub.add_parser("validate", help="check a spec and its registration")
    p.add_argument("spec")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("run", help="run the whole path and print the gate report")
    p.add_argument("spec")
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("warmup", help="train the baseline checkpoint (skeleton-stub)")
    p.add_argument("config")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_warmup)

    p = sub.add_parser("impact", help="checkpoints that possibly consumed a shard (05 section 11.3)")
    p.add_argument("shard", help="sha256:<hex> or a shard file path")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir")
    g.add_argument("--runs-root")
    p.add_argument("--json", action="store_true", dest="impact_json",
                   help="the legacy impact object (after the subcommand); with the top-level --json, the AN-1 object")
    p.set_defaults(func=cmd_impact)

    # Tier B helpers (TIER-B-SPEC H-1 to H-4, H-6). They never launch a GPU job.
    p = sub.add_parser("export-gsm8k", help="Tier B: export GSM8K to shard files under a manifest (H-1)")
    p.add_argument("--out", required=True)
    p.add_argument("--source", help="local copy with train.jsonl and test.jsonl (openai/gsm8k main rows)")
    p.add_argument("--revision", help="Hugging Face dataset commit hash (required with --source; a download needs a full 40-hex commit "
                   "and defaults to tierb.DATASET_REVISION; G-17)")
    p.add_argument("--rows-per-shard", type=int, default=None, metavar="N",
                   help="rows per shard (default: tierb.DEFAULT_ROWS_PER_SHARD)")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("verify-export", help="Tier B: re-check an export's hashes (H-2)")
    p.add_argument("dir")
    p.set_defaults(func=cmd_verify_export)

    p = sub.add_parser("merge-eval", help="Tier B: merge K single-seed NeMo Evaluator runs (H-3)")
    p.add_argument("--registration", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=cmd_merge_eval)

    p = sub.add_parser("nel-config", help="Tier B: write K NeMo Evaluator configs from the registration (H-4)")
    p.add_argument("--registration", required=True)
    p.add_argument("--model-url", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--eval-root", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_nel_config)

    p = sub.add_parser("tierb-collect", help="Tier B: recorded outputs to a gate report and ledger (H-6)")
    p.add_argument("spec")
    p.add_argument("--stage-out", required=True)
    p.add_argument("--eval-baseline", required=True)
    p.add_argument("--eval-candidate", required=True)
    p.add_argument("--image-id", required=True)
    p.add_argument("--nemo-rl-commit", required=True)
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    # R10A-11: whether the NeMo RL image carries a local modification; absent is recorded as "unknown".
    p.add_argument("--nemo-rl-modified", choices=("yes", "no"),
                   help="the NeMo RL image carries a local modification (yes) or none (no); absent: unknown")
    p.add_argument("--image-build-notes", help="free text on how the image was built (recorded in the lockfile)")
    p.set_defaults(func=cmd_tierb_collect)

    # External-run adapters (MULTIMODAL-SPEC MM-5, MM-9, MM-31; tests/README.md section 11.18). They never launch a
    # process: ext-launch prints the command for the operator.
    p = sub.add_parser("ext-collect", help="external run: recorded outputs to a gate report and ledger (MM-9)")
    p.add_argument("spec")
    p.add_argument("--adapter", required=True)
    p.add_argument("--stage-out", required=True)
    p.add_argument("--launch-record", required=True)
    p.add_argument("--smoke-record", required=True)
    # Design revision 18 (R18-1): once per clause, in the order of the gate's evaluators.
    p.add_argument("--eval-baseline", required=True, action="append",
                   help="the baseline arm; with several clauses, once per clause in the gate's evaluator order")
    p.add_argument("--eval-candidate", required=True, action="append",
                   help="the candidate arm; with several clauses, once per clause in the gate's evaluator order")
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--sources-root", help="the directory a merged arm's sources (merge.json) must lie under "
                   "(MM-5); default: the host's output root")
    p.set_defaults(func=cmd_ext_collect)

    p = sub.add_parser("ext-merge-eval", help="external run: merge per-item arm runs into one arm (MM-5)")
    p.add_argument("--registration", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=cmd_ext_merge_eval)

    p = sub.add_parser("ext-launch", help="external run: write the launch record and print the command (MM-31)")
    p.add_argument("--adapter", required=True)
    p.add_argument("--profile", choices=("smoke", "full"), help="required unless --recheck")
    p.add_argument("--request", help="required unless --recheck")
    p.add_argument("--gpu-log", help="<HOST_WORK>/gpu-log.md (its last running total); required unless --recheck")
    p.add_argument("--smoke-record", help="the PASS smoke.json; required with --profile full")
    p.add_argument("--out-record", help="required unless --recheck")
    p.add_argument("--spec", help="the spec: its base and export directories must be read-only mounts (EXT-65); "
                                  "required when the adapter binds them (EXT-84)")
    p.add_argument("--allow-network", action="store_true",
                   help="allow the request's named network other than none and host, recorded with its reason "
                        "(EXT-81)")
    p.add_argument("--recheck", metavar="RECORD",
                   help="re-validate a launch record against the filesystem now; run it right before the printed "
                        "command (EXT-69)")
    p.set_defaults(func=cmd_ext_launch)

    p = sub.add_parser("ext-from-nel", help="external run: K NeMo Evaluator runs to one per-item arm (EXT-35)")
    p.add_argument("--registration", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--evaluator", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=cmd_ext_from_nel)

    p = sub.add_parser("ext-arm-fill", help="external run: fill and verify an arm's gatedtrain hashes (EXT-110)")
    p.add_argument("--adapter", required=True)
    p.add_argument("--checkpoint", required=True, help="the evaluated cut directory")
    p.add_argument("--items", required=True, help="the item set directory the arm evaluated")
    p.add_argument("--base", help="the plain base directory a LoRA cut was trained on (EXT-126, MM-18)")
    p.add_argument("arm", help="the arm directory (items.jsonl, eval_meta.json); eval_meta.json is rewritten")
    p.set_defaults(func=cmd_ext_arm_fill)

    _add_project(sub)
    _add_keeper(sub)
    _add_campaign(sub)
    return ap


def main(argv: list[str] | None = None) -> int:
    from . import runner

    argv = list(sys.argv[1:] if argv is None else argv)
    as_json, first = _json_requested(argv)
    _Parser.json_errors = as_json
    try:
        args = build_parser().parse_args(argv)
    except _UsageError as exc:                           # AN-1: a usage error is the envelope too (exit 2)
        problem = Problem("USAGE", "argv", str(exc), "see `gatedtrain --help`")
        return emit(Result(first, False, EXIT_USAGE, {}, [problem], []), as_json=True, human="")
    finally:
        _Parser.json_errors = False
    runner.QUIET = _as_json(args)                        # AN-1: no progress lines on stderr under --json
    try:
        with notice_scope():          # warnings raised below the command are queued for `emit` (also for INTERNAL)
            try:
                if _is_ext(args):                        # every `ext-*` command, a new one included, names the overrides
                    _ext_warnings(args)
                return args.func(args)
            except Exception as exc:
                if not _as_json(args):
                    raise
                name = _command_name(args)
                problem = Problem("INTERNAL", "", f"unexpected {type(exc).__name__}; this is a bug", "report it")
                return emit(Result(name, False, EXIT_NOT_PASS, {}, [problem],
                                   list(getattr(args, "ext_warnings", []))), as_json=True, human="")
    finally:
        runner.QUIET = False


if __name__ == "__main__":                                # EXT-89: `python -m gatedtrain.cli` runs the CLI
    sys.exit(main())
