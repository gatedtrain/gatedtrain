"""Keeper serve loop and op dispatch (AN-12).

`serve` binds the Unix socket (mode 0666: the `SO_PEERCRED` uid check is the gate, not the file mode) and handles one
connection at a time, one request per connection. The peer's uid is checked before any byte is read; a refused peer
gets one problem line and the connection closes. Each request must arrive whole within `SOCKET_TIMEOUT_S` and within
`MAX_REQUEST_BYTES`. Nothing a peer sends is logged. `SIGTERM` stops the loop, closes and unlinks the socket.

Before it binds, `serve` checks its own environment, its state directory and the socket's directory (AN-13,
`envcheck`) and refuses to start on any problem; on a clean start it opens the keeper state (`state.KeeperState`: the state lock, so a second keeper on
one state directory is refused, and the Ed25519 signing key `keeper.key`, created on first start) and signs the
environment record once.

`OPS` maps an op name to its handler `(keeper, project, args, peer_uid) -> result`: `hello`, and the state ops
`open_project`, `intake` (optional `accept_inconclusive`), `sealed_summary`, `confirm_metric`, `register`,
`registration`, `latest_registration`, `records`, `has_record`, and the attempt ops `alpha`, `evaluate`
(`registration_hash`, `baseline`, `candidate`), `gate` (`attempt_id`) and `report` (optional `compute`, AN-10), each
taking exactly the args it names; and the campaign ops `campaign_open` (`data_b64`, `data_sha256`, `claim`, `caps`,
`gpu_hours`, `start_files`, optional `round_mde`, `accept_inconclusive`, `no_regression_guard`, `round_gpu_hours`,
`closing_gpu_hours` and `deployment`),
`campaign_add_regression` (`name`, `data_b64`, `data_sha256`, optional `margin`, `scorer` and `scorer_params`),
`campaign_confirmation_plan` (the values the confirmation sentence must name, as the keeper signs them),
`campaign_confirm` (`sentence`, owner uid only), `campaign_status`, `campaign_round_plan`,
`campaign_approve_round` (`round`, `sentence`, owner uid only), `campaign_account_gpu` (`round`, `gpu_seconds`),
`campaign_records` (every envelope signed for the campaign, which `campaign verify --keeper` compares),
`campaign_round_open` (`project_id`: the round's new project, enrolled by the op), `campaign_round_abandon`
(`round`) and `campaign_check_regression` (`round`, `baseline`: model_0's record, `candidate`: the round's; returns
`{held}` only) and `campaign_close` (optional `final`: the chain head's record, `baseline`: model_0's, both used
only when the keeper kept no record of them; `abandon_pending`: the person's (owner uid) close past a regression
check that cannot complete; `skip_closing_test`: the person's close without the closing test; returns `{report}`,
the signed campaign report), whose request carries the campaign id in its `project` field; and
`campaign_round_base` and `campaign_round_sizes` (no args), whose `project` field is an enrolled round project's id:
the chain head its round's baseline must list (`{round, files}`), and the campaign's set sizes (counts only, for the
round's `intake_seal` plan). A refusal after a spend
(`RefusedAfterSpend`) carries the spend's signed envelopes in `result`.

`hello` also states the rootful-access detection (AN-21, `rootful.owner_root_docker` on `Keeper.host_view`, run per
call): `owner_has_root_docker` and `root_docker_reasons`, and the guarantee that follows. For a project (the request
names one) these are the project's sealed set's (positive when the detection is positive now or was recorded on the
set); without a project, the current host state. A positive result is recorded on every sealed
set not yet closed, with or without a project (so `keeper fingerprint` records it too).

A request whose client has already closed its end (it gave up waiting behind another connection) is dropped unread,
so a sealed evaluation is never granted to a client that is no longer there to receive the claim.
"""

from __future__ import annotations

import base64
import binascii
import os
import signal
import socket
import stat
import sys
import threading
import time
import types
from collections.abc import Callable
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ... import __version__
from ...errors import Problem, Refused
from .. import signing
from ..assetlock import MAX_ASSETS
from . import envcheck, modes, protocol, rootful, texts
from .protocol import RefusedAfterSpend
from ..runtime import DockerCLIRuntime, Runtime
from .inference import InferenceConfig, KeeperInference
from .state import KEY_FILE, KeeperState  # noqa: F401  (KEY_FILE: the key's name in the state directory)
from .state import DEFAULT_REGRESSION_MARGIN, DEFAULT_ROUND_MDE

_ACCEPT_POLL_S = 0.2             # how often the idle loop checks for a stop request
MAX_START_PROBLEMS = 20          # start-up problems printed; the rest are counted in one more line


class Keeper:
    def __init__(self, state_dir: Path, owner_uid: int, *, key: Ed25519PrivateKey | None = None,
                 environment: dict | None = None, state: KeeperState | None = None,
                 host_view: rootful.HostView | None = None) -> None:
        self.state_dir = Path(state_dir)
        self.owner_uid = owner_uid
        self.keeper_uid = os.geteuid()
        self.key = key
        self.environment = environment       # the signed environment envelope (kind `environment`)
        self.state = state
        self.host_view = rootful.HostView() if host_view is None else host_view

    def observe_mode(self, peer_uid: int | None = None) -> dict:
        """AN-27: `modes.observe` of this keeper for `peer_uid`; a state directory that cannot be read counts as
        same-user (fail toward the weaker mode)."""
        try:
            return modes.observe(self.keeper_uid, self.owner_uid, os.stat(self.state_dir), peer_uid)
        except OSError:
            seen = modes.observe(self.keeper_uid, self.owner_uid, types.SimpleNamespace(st_uid=-1, st_mode=0), peer_uid)
            return {"mode": modes.SAME_USER, "facts": {**seen["facts"], "reasons": [
                *seen["facts"]["reasons"], "the state directory cannot be read"]}}

    def handle(self, line: bytes, peer: int) -> dict:
        """The response to one request line. Never raises: an unexpected exception becomes a problem with rule
        `INTERNAL` that names the exception class only (its message may hold a sealed input)."""
        try:
            op, project, args = protocol.parse_request(line)
            handler = OPS.get(op)
            if handler is None:
                raise protocol.refused("op", "unknown op", "send `hello` to see the keeper version; check the "
                                       "client and the keeper are the same gatedtrain version")
            return protocol.ok_response(handler(self, project, args, peer))
        except RefusedAfterSpend as exc:
            return protocol.problem_response(exc.problems, exc.result)
        except Refused as exc:
            return protocol.problem_response(exc.problems)
        except Exception as exc:
            return protocol.problem_response([_internal(exc)])


def _internal(exc: BaseException) -> Problem:
    return Problem("INTERNAL", "op", f"unexpected {type(exc).__name__}; this is a bug", "report it")


def _hello(keeper: Keeper, project: str | None, args: dict, peer: int) -> dict:
    key, env = keeper.key, keeper.environment
    reasons = rootful.owner_root_docker(keeper.owner_uid, keeper.host_view)
    root_docker = bool(reasons)
    if keeper.state is not None:
        keeper.state.record_root_docker(reasons)      # a host-level fact: every open set
        if project is not None:
            root_docker, reasons = keeper.state.root_docker_for(project, reasons)
    observed = keeper.observe_mode(peer)
    seen = []
    if keeper.state is not None and project is not None:     # a project's set, or a campaign's sets
        seen = keeper.state.project_modes(project) or keeper.state.campaign_modes(project)
    keeper_mode = modes.weakest(observed["mode"], *seen)
    return {
        "keeper_version": __version__,
        "fingerprint": signing.fingerprint(key) if key is not None else None,
        "public_pem": signing.public_pem(key).decode("ascii") if key is not None else None,
        "sealed_guarantee": texts.sealed_guarantee(keeper.keeper_uid, keeper.owner_uid, root_docker=root_docker,
                                                   mode=keeper_mode),
        "environment_sha256": envcheck.environment_sha256(env["record"]) if env is not None else None,
        "same_user": keeper_mode == modes.SAME_USER,
        "keeper_mode": keeper_mode,
        "mode_facts": observed["facts"],
        "modes_seen": seen,
        "owner_has_root_docker": root_docker,
        "root_docker_reasons": reasons,
    }


def _args(args: dict, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> dict:
    """The op's args, refused (AN-12) when one is missing or unknown (named by key only)."""
    unknown = sorted(set(args) - set(required) - set(optional))
    if unknown:
        raise protocol.refused(f"args.{unknown[0]}", "the op takes no such argument",
                               f"send only: {', '.join(required + optional) or 'no arguments'}")
    for key in required:
        if key not in args:
            raise protocol.refused(f"args.{key}", "a required argument is missing", f"send {key}")
    return args


def _state_op(fn: Callable[[KeeperState, str, dict, int], object], required: tuple[str, ...] = (),
              optional: tuple[str, ...] = ()) -> Callable[[Keeper, str | None, dict, int], object]:
    def handler(keeper: Keeper, project: str | None, args: dict, peer: int) -> object:
        if keeper.state is None:
            raise protocol.refused("state", "this keeper serves no state", "start the keeper with `keeper serve`")
        if project is None:
            raise protocol.refused("project", "the op needs a project id", "send the project id the driver computes")
        return fn(keeper.state, project, _args(args, required, optional), peer)
    return handler


def _data(args: dict) -> bytes:
    text = args["data_b64"]
    try:
        if not isinstance(text, str):
            raise ValueError("not text")
        return base64.b64decode(text.encode("ascii"), validate=True)
    except (ValueError, binascii.Error, UnicodeEncodeError):
        raise protocol.refused("args.data_b64", "the data are not standard base64 text",
                               "send the data file's bytes in standard base64") from None


def _intake(state: KeeperState, project: str, args: dict, peer: int) -> dict:
    return state.intake(project, _data(args), args["data_sha256"],
                        accept_inconclusive=args.get("accept_inconclusive", False), training=args.get("training"),
                        label_policy=args.get("label_policy", "required"), peer_uid=peer)


def _campaign_open(state: KeeperState, campaign: str, args: dict, peer: int) -> dict:
    return state.campaign_open(campaign, _data(args), args["data_sha256"], claim=args["claim"], caps=args["caps"],
                               gpu_hours=args["gpu_hours"], start_files=args["start_files"],
                               round_mde=args.get("round_mde", DEFAULT_ROUND_MDE),
                               accept_inconclusive=args.get("accept_inconclusive", False),
                               no_regression_guard=args.get("no_regression_guard", False),
                               round_gpu_hours=args.get("round_gpu_hours"),
                               closing_gpu_hours=args.get("closing_gpu_hours"),
                               deployment=args.get("deployment"),
                               require_keeper_mode=args.get("require_keeper_mode"), peer_uid=peer)


def _campaign_add_regression(state: KeeperState, campaign: str, args: dict, peer: int) -> dict:
    return state.campaign_add_regression(campaign, _data(args), args["data_sha256"], name=args["name"],
                                         margin=args.get("margin", DEFAULT_REGRESSION_MARGIN),
                                         scorer=args.get("scorer"), scorer_params=args.get("scorer_params"),
                                         peer_uid=peer)


def _confirm(state: KeeperState, project: str, args: dict, peer: int) -> dict:
    values = {k: args[k] for k in ("scorer", "scorer_params", "direction", "margin", "role", "clause") if k in args}
    return state.confirm_metric(project, values, args["sentence"], peer)


MAX_ASSET_NAMES = MAX_ASSETS       # the lock holds at most this many entries: there are no more names to ask


def _generator_assets(keeper: Keeper, project: str | None, args: dict, peer: int) -> dict:
    """AN-38: the keeper's manifest hash of each named asset and its environment hash (read only, no project)."""
    if keeper.state is None:
        raise protocol.refused("state", "this keeper serves no state", "start the keeper with `keeper serve`")
    names = _args(args, ("names",))["names"]
    if not (isinstance(names, list) and len(names) <= MAX_ASSET_NAMES and all(isinstance(n, str) for n in names)):
        raise protocol.refused("args.names", "names is not a list of asset names (empty: a project with no assets "
                               "asks for the environment hash only)", "send the asset names the generator declares")
    return keeper.state.generator_assets(names)


OPS: dict[str, Callable[[Keeper, str | None, dict, int], object]] = {
    "hello": _hello,
    "open_project": _state_op(lambda st, pr, a, peer: st.open_project(pr, a.get("require_keeper_mode"), peer), (),
                              ("require_keeper_mode",)),
    "intake": _state_op(_intake, ("data_b64", "data_sha256"), ("accept_inconclusive", "training", "label_policy")),
    "generator_assets": _generator_assets,
    "sealed_summary": _state_op(lambda st, pr, a, peer: st.sealed_summary(pr, peer)),
    "confirm_metric": _state_op(_confirm, ("scorer", "direction", "margin", "sentence"),
                                ("scorer_params", "role", "clause")),     # AN-41: one confirmation per clause
    "register": _state_op(lambda st, pr, a, peer: st.register(pr, a["registration"], peer,
                                                               accept_inconclusive=a.get("accept_inconclusive", False)),
                          ("registration",), ("accept_inconclusive",)),
    "registration": _state_op(lambda st, pr, a, peer: st.registration(pr, a["hash"]), ("hash",)),
    "latest_registration": _state_op(lambda st, pr, a, peer: st.latest_registration(pr)),
    "records": _state_op(lambda st, pr, a, peer: st.records(pr)),
    "has_record": _state_op(lambda st, pr, a, peer: st.has_record(a["sha256"]), ("sha256",)),
    "alpha": _state_op(lambda st, pr, a, peer: st.alpha(pr)),
    "evaluate": _state_op(lambda st, pr, a, peer: st.evaluate(pr, a["registration_hash"], a["baseline"],
                                                               a["candidate"], peer),
                          ("registration_hash", "baseline", "candidate")),
    "gate": _state_op(lambda st, pr, a, peer: st.gate(pr, a["attempt_id"], peer), ("attempt_id",)),
    "report": _state_op(lambda st, pr, a, peer: st.report(pr, a.get("compute"), peer), (), ("compute",)),
    # campaigns: the request's `project` field carries the campaign id
    "campaign_open": _state_op(_campaign_open, ("data_b64", "data_sha256", "claim", "caps", "gpu_hours",
                                                "start_files"), ("round_mde", "accept_inconclusive",
                                                                "no_regression_guard", "round_gpu_hours",
                                                                "closing_gpu_hours", "deployment",
                                                                "require_keeper_mode")),
    "campaign_add_regression": _state_op(_campaign_add_regression, ("name", "data_b64", "data_sha256"),
                                         ("margin", "scorer", "scorer_params")),
    "campaign_confirm": _state_op(lambda st, pr, a, peer: st.campaign_confirm(pr, a["sentence"], peer),
                                  ("sentence",)),
    "campaign_status": _state_op(lambda st, pr, a, peer: st.campaign_status(pr, peer)),
    "campaign_confirmation_plan": _state_op(lambda st, pr, a, peer: st.campaign_confirmation_plan(pr)),
    "campaign_records": _state_op(lambda st, pr, a, peer: st.campaign_records(pr)),
    "campaign_round_plan": _state_op(lambda st, pr, a, peer: st.campaign_round_plan(pr)),
    # the person's step (owner uid only, checked by the state): the CLI calls it, no MCP tool wraps it
    "campaign_approve_round": _state_op(lambda st, pr, a, peer: st.campaign_approve_round(
        pr, a["round"], a["sentence"], peer), ("round", "sentence")),
    "campaign_account_gpu": _state_op(lambda st, pr, a, peer: st.campaign_account_gpu(pr, a["round"],
                                                                                    a["gpu_seconds"], peer),
                                      ("round", "gpu_seconds")),
    "campaign_round_open": _state_op(lambda st, pr, a, peer: st.campaign_round_open(pr, a["project_id"], peer),
                                     ("project_id",)),
    "campaign_round_abandon": _state_op(lambda st, pr, a, peer: st.campaign_round_abandon(pr, a["round"], peer),
                                        ("round",)),
    # addressed by the round's enrolled project (the `project` field is its project id), not by the campaign
    "campaign_round_base": _state_op(lambda st, pr, a, peer: st.campaign_round_base(pr)),
    "campaign_round_sizes": _state_op(lambda st, pr, a, peer: st.campaign_round_sizes(pr)),
    "campaign_check_regression": _state_op(lambda st, pr, a, peer: st.campaign_check_regression(
        pr, a["round"], a["baseline"], a["candidate"], peer), ("round", "baseline", "candidate")),
    "campaign_close": _state_op(lambda st, pr, a, peer: st.campaign_close(
        pr, a.get("final"), a.get("baseline"), abandon_pending=a.get("abandon_pending", False),
        skip_closing_test=a.get("skip_closing_test", False), peer_uid=peer),
        (), ("final", "baseline", "abandon_pending", "skip_closing_test")),
}


# ---- transport ----------------------------------------------------------------------------------------------------

def _send(conn: socket.socket, data: bytes) -> None:
    try:
        conn.sendall(data)
    except OSError:                          # the peer left or stopped reading: nothing more to do for it
        pass


def _send_problem(conn: socket.socket, problem: Problem) -> None:
    _send(conn, protocol.encode_response(protocol.problem_response([problem])))


def _peer_gone(conn: socket.socket) -> bool:
    """True when the client already closed its end (EOF waiting after its request line)."""
    conn.settimeout(0)                       # non-blocking: a socket with a timeout would wait for data first
    try:
        return conn.recv(1, socket.MSG_PEEK) == b""
    except BlockingIOError:
        return False
    except OSError:
        return True


def _respond(keeper: Keeper, line: bytes, peer: int) -> bytes:
    resp = keeper.handle(line, peer)
    try:
        data = protocol.encode_response(resp)
    except (TypeError, ValueError, RecursionError) as exc:      # a handler result that is not JSON
        return protocol.encode_response(protocol.problem_response([_internal(exc)]))
    if len(data) - 1 > protocol.MAX_RESPONSE_BYTES:
        return protocol.encode_response(protocol.problem_response([Problem(
            protocol.RULE, "response", f"the response is longer than the cap of {protocol.MAX_RESPONSE_BYTES} bytes",
            "report it; the keeper never sends a response over the cap")]))
    return data


def _serve_connection(keeper: Keeper, conn: socket.socket) -> None:
    timeout = protocol.SOCKET_TIMEOUT_S
    conn.settimeout(timeout)
    deadline = time.monotonic() + timeout
    try:
        uid = protocol.peer_uid(conn)
    except OSError:
        return
    if not protocol.peer_allowed(uid, owner_uid=keeper.owner_uid, keeper_uid=keeper.keeper_uid):
        _send_problem(conn, Problem(protocol.RULE, "peer", "the connecting uid is neither the owner uid nor the "
                                    "keeper's uid", "connect as the user the keeper was set up for"))
        return
    try:
        line = protocol.read_line(conn, protocol.MAX_REQUEST_BYTES, deadline=deadline)
    except Refused as exc:                   # over the cap, or EOF before the newline
        _send(conn, protocol.encode_response(protocol.problem_response(exc.problems)))
        return
    except TimeoutError:
        _send_problem(conn, Problem(protocol.RULE, "request", f"no complete request line within {timeout} s",
                                    "send the whole request at once, followed by a newline"))
        return
    except OSError:
        return
    if _peer_gone(conn):                     # gave up while queued: never act on it
        return
    conn.settimeout(timeout)                 # the reply gets its own full timeout
    _send(conn, _respond(keeper, line, uid))


def _socket_is_live(path: Path) -> bool:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        try:
            probe.connect(str(path))
        except OSError:
            return False
    return True


def _prepare_socket_path(socket_path: Path) -> None:
    """Refuse a path that is too long or holds something other than a socket; remove a stale socket (left by a
    keeper that crashed), but never one a live keeper still listens on."""
    if len(os.fsencode(socket_path)) > protocol.MAX_SOCKET_PATH:
        raise protocol.refused("socket", f"the socket path is longer than {protocol.MAX_SOCKET_PATH} bytes",
                               "use a shorter path, such as a directory under /run")
    try:
        st = os.lstat(socket_path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(st.st_mode):
        raise protocol.refused("socket", "the socket path exists and is not a socket",
                               "remove it or choose another socket path")
    if _socket_is_live(socket_path):
        raise protocol.refused("socket", "another keeper is serving on the socket path",
                               "stop that keeper first or choose another socket path")
    os.unlink(socket_path)


def _capped(problems: list[Problem]) -> list[Problem]:
    if len(problems) <= MAX_START_PROBLEMS:
        return problems
    rest = len(problems) - MAX_START_PROBLEMS
    return problems[:MAX_START_PROBLEMS] + [Problem(
        envcheck.RULE, "environment", f"and {rest} more problems of the same kind",
        "fix the ones above and start again to see the rest")]


def check_start(state_dir: Path, keeper_uid: int, socket_dir: Path | None = None) -> None:
    """AN-13: refuse a state directory, a socket directory or a code path that another uid could change (at most
    `MAX_START_PROBLEMS` problems, then a count). A socket directory another uid can write lets it replace the socket
    with its own and answer the driver in the keeper's place."""
    state_dir = Path(os.path.abspath(state_dir))
    problems = envcheck.state_dir_problems(state_dir, keeper_uid)
    problems += envcheck.path_problems([state_dir.parent], keeper_uid)
    if socket_dir is not None:
        problems += envcheck.path_problems([socket_dir], keeper_uid)
    problems += envcheck.path_problems(envcheck.keeper_code_paths(), keeper_uid)
    if problems:
        raise Refused(_capped(problems))


def serve(state_dir: Path, socket_path: Path, owner_uid: int, *, stop: threading.Event | None = None,
          host_view: rootful.HostView | None = None, inference: InferenceConfig | None = None,
          runtime: Runtime | None = None, allow_label_free: frozenset[str] = frozenset()) -> int:
    """Serve until SIGTERM (or until `stop` is set, for an in-process server); 0 on a clean stop. A start that cannot
    proceed raises Refused (AN-12; AN-13 for the environment and the state directory). `host_view` is the tree the
    rootful-access detection reads (AN-21; the real host by default, a fake tree in tests).

    With `inference` (AN-25) the keeper runs batch generators in its inference container on `runtime` (default: the
    Docker CLI at `inference.docker` on `inference.docker_host`): once it holds its state lock it removes leftover
    run directories, checks the Docker CLI and the socket without calling Docker, then removes leftover containers,
    refuses to start on any of those problems or any `KeeperInference.start_problems`, and adds
    `KeeperInference.environment()` to its environment record as `inference`. Without it a batch generator is
    refused before the grant (AN-8).

    `allow_label_free` (AN-40, the keeper's `--allow-label-free`): the packs whose label-free sets this keeper
    registers; the owner's setting only (never read from a pack, a project or the environment), part of the signed
    environment record."""
    if sys.platform != "linux":
        raise protocol.refused("platform", "the keeper runs on Linux only (Unix socket, SO_PEERCRED)",
                               "run the keeper on a Linux host")
    socket_path = Path(socket_path)
    check_start(state_dir, os.geteuid(), Path(os.path.abspath(socket_path)).parent)
    view = rootful.HostView() if host_view is None else host_view
    runner = None
    if inference is not None:
        if runtime is None:
            runtime = DockerCLIRuntime(host=inference.docker_host, docker=str(inference.docker))
        runner = KeeperInference(inference, runtime, Path(os.path.abspath(state_dir)), owner_uid=owner_uid)
    state = KeeperState(state_dir, owner_uid=owner_uid,       # refuses a second keeper on this state (AN-12)
                        root_docker=lambda: rootful.owner_root_docker(owner_uid, view), inference=runner)
    state.allow_label_free = frozenset(allow_label_free)
    try:
        if runner is not None:
            runner.record_scripts()      # before the environment record hashes the files; `start_problems` compares
        record = envcheck.environment_record()
        observed = state.observe_mode()           # AN-27: the mode and its facts at start, signed once (no peer yet)
        record["mode"] = observed["mode"]
        record["mode_facts"] = {k: v for k, v in observed["facts"].items() if k != "peer_uid"}
        if allow_label_free:                      # AN-40: signed, so the report can state it
            record["allow_label_free"] = envcheck.allow_label_free_record(allow_label_free)
        if runner is not None:
            # the run directories, then the checks that need no Docker call, and only then any Docker call
            problems = runner.remove_leftovers() or runner.start_problems()
            if problems:
                raise Refused(_capped(problems))
            record["inference"] = runner.environment()
        _prepare_socket_path(socket_path)
        stop = stop if stop is not None else threading.Event()
        environment = signing.sign(state.key, "environment", record)
        state.environment_sha256 = envcheck.environment_sha256(environment["record"])
        keeper = Keeper(state_dir, owner_uid, key=state.key, environment=environment, state=state, host_view=view)
        return _serve_loop(keeper, socket_path, stop)
    finally:
        state.close()


def _serve_loop(keeper: Keeper, socket_path: Path, stop: threading.Event) -> int:
    previous = None
    if threading.current_thread() is threading.main_thread():
        previous = signal.signal(signal.SIGTERM, lambda _sig, _frame: stop.set())
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    bound = None
    try:
        try:
            listener.bind(str(socket_path))
        except OSError as exc:
            raise protocol.refused("socket", f"cannot bind the socket ({type(exc).__name__})",
                                   "create the socket's directory, writable by the keeper user") from None
        bound = os.lstat(socket_path)
        os.chmod(socket_path, 0o666)
        listener.listen(16)
        listener.settimeout(_ACCEPT_POLL_S)
        while not stop.is_set():
            try:
                conn, _ = listener.accept()
            except TimeoutError:
                continue
            except InterruptedError:
                continue
            with conn:
                try:
                    _serve_connection(keeper, conn)
                except Exception:            # one bad connection never stops the keeper; nothing it sent is logged
                    pass
    finally:
        listener.close()
        if bound is not None:
            try:
                st = os.lstat(socket_path)
                if (st.st_dev, st.st_ino) == (bound.st_dev, bound.st_ino):
                    os.unlink(socket_path)
            except OSError:
                pass
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    return 0
