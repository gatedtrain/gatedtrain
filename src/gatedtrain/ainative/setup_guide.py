"""AN-19 `gatedtrain setup guide`: the ordered next steps for the observed host, and a pack's pipeline file with the
parameters that can be discovered filled in.

Print-only, like every `setup` command. The guide reads the host through a `HostProbe` and writes nothing: a missing
image is a `docker pull` line for the person to run, a missing venv is a step, never an action. A parameter is filled
only from a fact it was given or read: a `--base-dir` argument, a `--image` reference the daemon holds, the host file's
`[packs.<pack>] runtime_dir`, and the interpreter tree a runtime venv's own `pyvenv.cfg` names. It has no defaults of
its own and widens nothing: an image, a path or a model the person did not name is never added. Each value is checked
(absolute path of an existing directory, a plain image reference, a base id of the pack's own form) and written as a
JSON string, so no value can add a key or a line to the YAML; the filled text is parsed again and must equal the
original with exactly the discovered values replaced, else the guide refuses (GuideError).
"""

from __future__ import annotations

import json
import os
import re
import stat
from typing import Any, Mapping

import yaml

from . import setup_check as sc

# The pipeline params the guide knows how to fill (a pack names them the same way in every pipeline file).
FILL_KEYS = ("image", "runtime_dir", "python_dir", "base_model_dirs")
_BASE_ID = re.compile(r"[a-z0-9.\-]{1,32}")
# A digest-pinned reference: the pack refuses any other, and a tag or an image-ID prefix would let the daemon answer for
# a different image than the one the pack pins.
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]{0,200}@sha256:[0-9a-f]{64}")
_UV_TREE = re.compile(r"cpython-[0-9]+\.[0-9]+\.[0-9]+[A-Za-z0-9._+-]*")
MAX_PATH = 4096
DAEMON_TIMEOUT_S = 30


class GuideError(ValueError):
    """The pipeline text is not a pack pipeline, or the filled text is not the original plus the discovered values."""


def _path_problem(value: Any) -> str | None:
    if not isinstance(value, str) or not value or len(value) > MAX_PATH:
        return "is not a path"
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        return "holds a control character"
    if not os.path.isabs(value):
        return "is not an absolute path"
    return None


def _is_dir(probe: sc.HostProbe, path: str) -> bool:
    st = probe.stat(path)
    return st is not None and stat.S_ISDIR(st[1])


def discover(probe: sc.HostProbe, *, pack: str, runtime_dir_setting: str | None, base_dirs: Mapping[str, str],
             image: str | None) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    """`(facts, reasons, user_steps)`: the discovered values by param name, why a param has none, and the commands or
    actions that are the person's (printed, never run)."""
    facts: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    steps: list[str] = []
    # runtime_dir: the host file's key, a directory that exists
    if runtime_dir_setting is None:
        reasons["runtime_dir"] = f"set `runtime_dir` in the [packs.{pack}] table of the host file"
    elif (why := _path_problem(runtime_dir_setting)) or not _is_dir(probe, runtime_dir_setting):
        reasons["runtime_dir"] = (f"the host file's [packs.{pack}] runtime_dir {why or 'is not an existing directory'}")
    else:
        facts["runtime_dir"] = runtime_dir_setting
    # python_dir: the directory above the interpreter tree the runtime venv was made from
    if "runtime_dir" not in facts:
        reasons["python_dir"] = "needs runtime_dir first"
    else:
        cfg = probe.read_text(f"{facts['runtime_dir']}/.venv/pyvenv.cfg")
        home = None
        for line in (cfg or "").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "home" and value.strip():
                home = value.strip()
        tree = os.path.dirname(home) if home and not _path_problem(home) else None
        # Only a uv-managed interpreter tree (`<dir>/cpython-<version>-<platform>`) names a python_dir: a venv made from
        # a system python has `home = /usr/bin`, whose parent directories are not an interpreter directory to mount.
        python_dir = (os.path.dirname(tree) if tree and not _path_problem(tree)
                      and _UV_TREE.fullmatch(os.path.basename(tree)) else None)
        if python_dir and _is_dir(probe, python_dir):
            facts["python_dir"] = python_dir
        else:
            reasons["python_dir"] = ("the runtime directory has no venv made from a uv-managed interpreter "
                                     "(.venv/pyvenv.cfg names no `cpython-<version>-<platform>` tree)")
            steps.append(f"build the runtime venv in the runtime directory {facts['runtime_dir']} as the pack's README says "
                         "(a build downloads packages: your action)")
    # base_model_dirs: only the ids and directories the person named
    bases: dict[str, str] = {}
    base_notes = []
    for ident, directory in base_dirs.items():
        if not _BASE_ID.fullmatch(ident or ""):
            base_notes.append("a --base-dir id is not 1 to 32 characters of a-z, 0-9, dot and hyphen")
        elif (why := _path_problem(directory)) or not _is_dir(probe, directory):
            base_notes.append(f"--base-dir {ident}: the directory {why or 'is not an existing directory'}")
        else:
            bases[ident] = directory
    if bases:
        facts["base_model_dirs"] = bases
    if base_notes or not bases:
        reasons["base_model_dirs"] = "; ".join(base_notes) or ("pass --base-dir ID=DIR for each base model directory "
                                                              "you downloaded (the pack's README names the ids)")
        if base_notes:
            steps.append("fix the --base-dir arguments: " + "; ".join(base_notes))
        else:
            steps.append("download the base model at the commit the pack's lock names and pass --base-dir ID=DIR (it fills "
                         "the stage param base_model_dirs)")
    # image: a reference the daemon holds
    if image is None:
        reasons["image"] = "pass --image REF with the digest-pinned reference the pack's README names"
    elif not _IMAGE.fullmatch(image):
        reasons["image"] = "the --image reference is not digest-pinned (name@sha256:<64 hex>)"
        steps.append("fix the --image argument")
    else:
        # Ask the rootless daemon `setup check` validates (the socket of yours), never the ambient context or DOCKER_HOST.
        uid = probe.uid()
        owned = [s for s in sc.docker_socket_candidates(probe, uid)
                 if (st := probe.stat(s)) is not None and stat.S_ISSOCK(st[1]) and st[0] == uid]
        got = (probe.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], DAEMON_TIMEOUT_S,
                         env={"DOCKER_HOST": f"unix://{owned[0]}"}) if owned else None)
        if got is not None and got[0] == 0:
            facts["image"] = image
        elif not owned:
            reasons["image"] = "no rootless Docker socket of yours was found, so the image cannot be checked"
        else:
            reasons["image"] = "your rootless Docker daemon does not hold this image"
            steps.append(f"docker pull {image}   (printed, not run: a pull is your action)")
    return facts, reasons, steps


def _null_params(raw: Any) -> list[tuple[str, str]]:
    """`(stage name, param)` of every param of a FILL_KEYS name that is null in the pipeline."""
    if not isinstance(raw, dict) or not isinstance(raw.get("stages"), list):
        raise GuideError("the pipeline file is not a mapping with a `stages` list")
    out = []
    for stage in raw["stages"]:
        if not isinstance(stage, dict) or not isinstance(stage.get("name"), str):
            raise GuideError("a stage of the pipeline file has no name")
        params = stage.get("params") or {}
        if not isinstance(params, dict):
            raise GuideError(f"the params of stage {stage['name']!r} are not a mapping")
        out += [(stage["name"], k) for k in FILL_KEYS if k in params and params[k] is None]
    return out


def fill_pipeline(text: str, facts: Mapping[str, Any]) -> tuple[str, list[tuple[str, str]]]:
    """The pipeline text with each null param of a discovered fact replaced by it (comments and layout kept), and the
    `(stage, param)` pairs still null. GuideError when the result is not the original with exactly those values."""
    try:
        before = yaml.safe_load(text)
    except yaml.YAMLError:
        raise GuideError("the pipeline file is not valid YAML") from None
    nulls = _null_params(before)
    lines = text.split("\n")
    for key, value in facts.items():
        pattern = re.compile(rf"(?<![\w-]){re.escape(key)}:\s*null(?![\w-])")
        rendered = f"{key}: {json.dumps(value, ensure_ascii=True)}"
        lines = [line if line.lstrip().startswith("#") else pattern.sub(lambda _m, r=rendered: r, line)
                 for line in lines]
    filled = "\n".join(lines)
    expected = yaml.safe_load(text)
    for stage in expected["stages"]:
        params = stage.get("params") or {}
        for key, value in facts.items():
            if key in params and params[key] is None:
                params[key] = value
    try:
        after = yaml.safe_load(filled)
    except yaml.YAMLError:
        raise GuideError("the filled pipeline is not valid YAML") from None
    if after != expected:
        raise GuideError("the filled pipeline differs from the original in more than the discovered values")
    return filled, [(s, k) for s, k in nulls if k not in facts]


def build_guide(probe: sc.HostProbe, *, pack: str, pipeline_text: str, runtime_dir_setting: str | None,
                base_dirs: Mapping[str, str], image: str | None, gpu: bool | None = None) -> dict:
    """The guide as data: `{pack, checks, gpu, failing, needs_administrator, steps: {administrator, user},
    unresolved: [{stage, param, reason}], pipeline_yaml}`."""
    if gpu is None:
        gpu = sc.gpu_default(probe)
    checks = sc.run_checks(probe, gpu=gpu)
    failing = sc.failing_ids(checks)
    facts, reasons, discovered_steps = discover(probe, pack=pack, runtime_dir_setting=runtime_dir_setting,
                                                base_dirs=base_dirs, image=image)
    filled, still_null = fill_pipeline(pipeline_text, facts)
    unresolved = [{"stage": s, "param": k, "reason": reasons.get(k, "no fact was given")} for s, k in still_null]
    admin = [c for c in checks if c["id"] in failing and c["owner"] == "administrator"]
    user = [c for c in checks if c["id"] in failing and c["owner"] != "administrator"]
    steps = {"administrator": [f"{c['id']} (administrator): {c['fix']}" for c in admin],
             "user": [f"{c['id']}: {c['fix']}" for c in user] + discovered_steps}
    return {"pack": pack, "checks": checks, "gpu": gpu, "failing": failing,
            "needs_administrator": [c["id"] for c in admin], "steps": steps, "unresolved": unresolved,
            "pipeline_yaml": filled}
