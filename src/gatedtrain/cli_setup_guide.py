"""AN-19: the `gatedtrain setup guide` command (kept out of cli.py; the logic is in ainative/setup_guide.py)."""

from __future__ import annotations

import argparse
from importlib import metadata
from pathlib import Path

from .ainative import setup_check as sc
from .ainative import setup_guide as sg
from .ainative.trust_stages import SCENARIO_ENTRY_POINT_GROUP
from .errors import Problem, Refused

RULE = "AN-19"


def make_probe() -> sc.HostProbe:
    return sc.SystemProbe()


def load_pack_pipeline(name: str) -> str | None:
    """The text of the pipeline file of the installed scenario pack `name`, or None when there is no such pack or it
    names no pipeline."""
    for ep in metadata.entry_points(group=SCENARIO_ENTRY_POINT_GROUP):
        if ep.name == name:
            try:
                path = getattr(ep.load(), "pipeline", None)
                return Path(path).read_text(encoding="utf-8") if path else None
            except Exception as exc:                        # noqa: BLE001 - a pack that fails to import is a refusal
                raise Refused([Problem(RULE, "--pack", f"the scenario pack {name!r} could not be loaded "
                                       f"({type(exc).__name__})", "reinstall the pack")]) from None
    return None


def pack_runtime_setting(name: str) -> str | None:
    """The host file's `[packs.<name>] runtime_dir`, or None (also for a malformed file: the guide then says what is
    missing)."""
    from .ext import launch

    try:
        return launch.pack_setting(name, "runtime_dir")
    except Refused:
        return None


def _base_dirs(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        ident, sep, directory = item.partition("=")
        if not (sep and ident and directory) or ident in out:
            raise Refused([Problem(RULE, "--base-dir", "a --base-dir is not ID=DIR (each id once)",
                                   "write --base-dir <id>=<absolute directory>")])
        out[ident] = directory
    return out


def human(guide: dict) -> str:
    lines = [f"setup guide for the pack {guide['pack']}", "", "next steps (administrator items first):"]
    steps = guide["steps"]
    for s in steps["administrator"] + steps["user"]:
        lines.append(f"  - {s}")
    if not (steps["administrator"] or steps["user"]):
        lines.append("  - nothing to do before creating a project")
    if guide["unresolved"]:
        lines += ["", "not filled in the pipeline below (left null):"]
        lines += [f"  {u['stage']}.{u['param']}: {u['reason']}" for u in guide["unresolved"]]
    lines += ["", sc.CLOSING_LINE, "",
              "pipeline.yaml (save this text, to the end of the output, to a file and pass it to "
              "`gatedtrain project create --pipeline`):", "", guide["pipeline_yaml"].rstrip("\n")]
    return "\n".join(lines) + "\n"


def cmd_setup_guide(args) -> int:
    from .cli import EXIT_OK, _kfinish, _krefuse

    try:
        text = load_pack_pipeline(args.pack)
        if text is None:
            raise Refused([Problem(RULE, "--pack", f"no installed scenario pack named {args.pack!r} with a pipeline "
                                   "file", "install the pack, or check its name (`gatedtrain` lists none: see its README)")])
        base_dirs = _base_dirs(args.base_dir)
        guide = sg.build_guide(make_probe(), pack=args.pack, pipeline_text=text,
                               runtime_dir_setting=pack_runtime_setting(args.pack), base_dirs=base_dirs,
                               image=args.image, gpu=args.gpu)
    except Refused as exc:
        return _krefuse(args, exc.problems)
    except sg.GuideError as exc:
        return _krefuse(args, [Problem(RULE, "pipeline", str(exc), "the pack's pipeline file writes a param in a form "
                                       "the guide cannot place (a `~`, a quoted key, or a value inside a string): fill that "
                                       "param by hand")])
    return _kfinish(args, guide, human(guide), ok=True, exit_code=EXIT_OK)


def add_parser(ss) -> None:
    c = ss.add_parser("guide", help="print the next steps for this host and a pack's pipeline file with the "
                                    "discoverable parameters filled in; changes nothing")
    c.add_argument("--pack", required=True, help="the name of an installed scenario pack")
    c.add_argument("--base-dir", action="append", default=[], metavar="ID=DIR",
                   help="a base model directory you downloaded (repeatable)")
    c.add_argument("--image", help="the digest-pinned image reference the pack names; filled when your daemon holds it")
    c.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=None,
                   help="check the NVIDIA driver and CDI spec (default: when /proc/driver/nvidia exists)")
    c.set_defaults(func=cmd_setup_guide)
