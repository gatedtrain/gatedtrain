"""The asset lock: which generator assets the keeper accepts, as data (AN-38, design 05 §18.13.1).

An asset is a read-only directory a batch generator needs besides the model under test: the weights of an evaluator
model, base weights, or a simulator's code and data. The owner locks each one by name with the hash of its manifest
and its provenance. The lock holds no path: the directory of an asset comes from the owner's own keeper setting
(`--asset-dir`, one subdirectory per asset name), never from a pack, a project or the environment.

Trust rule (as the image lock's, IMG-1 to IMG-4): the file is read from the location the keeper option names, opened
without following a link, a regular file that the keeper's uid or root owns and that no one else can write. No
environment variable, home or configuration directory is ever a source, and there is no default path. An entry from a
lock that root does not own is `user_added`: a file in the user's account is no boundary against an agent in that
account, so the label states false provenance as a possibility and the ownership rule of the keeper (not this file)
decides whether a directory may be mounted. Every free-text field is one printable line (no control character, no
newline, no escape), so a file cannot forge a line of the report or of the person's terminal.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..errors import Problem, Refused, printable
from ..imagelock import DATE_RE, ID_RE, is_text_line

RULE = "AN-38"
LOCK_SCHEMA = "gatedtrain.asset-lock"
SCHEMA_VERSION = 1
KINDS = ("evaluator_model", "base_weights", "environment_code")      # design 05 §18.13.1: exactly these three
MAX_FILE_BYTES = 256 * 1024          # a lock is a short list; a larger file is not one of ours
MAX_ASSETS = 64
MAX_TEXT = 512                       # one free-text field is one short line
NAME_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")      # one directory name: no slash, no leading dot
# What the report says the keeper's check is (design 05 §18.13.1); fixed text, rendered from the signed record.
HASHED_AT_START = "hashed when the keeper started; a stat comparison before each run; not hashed again"

_ENTRY_KEYS = frozenset({"name", "kind", "manifest_sha256", "licence", "provenance", "independence", "added_by",
                         "added_on"})
_TEXT_FIELDS = ("licence", "provenance", "independence", "added_by")


@dataclass(frozen=True)
class AssetEntry:
    name: str
    kind: str
    manifest_sha256: str
    licence: str
    provenance: str
    independence: str
    added_by: str
    added_on: str


@dataclass(frozen=True)
class AssetLock:
    """The validated lock: its entries by name, the sha256 of the bytes that were parsed, and whether root owns the
    file (an entry of a lock that root does not own is `user_added`)."""

    entries: Mapping[str, AssetEntry]
    sha256: str
    root_owned: bool

    def user_added(self, name: str) -> bool:
        if name not in self.entries:
            raise KeyError(name)
        return not self.root_owned


def valid_name(name: Any) -> bool:
    return isinstance(name, str) and NAME_RE.fullmatch(name) is not None


def _refuse(field: str, message: str, fix: str) -> Refused:
    return Refused([Problem(RULE, field, message, fix)])


def _no_dup_keys(pairs: list) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate key {k!r}")
        out[k] = v
    return out


def _is_date(v: Any) -> bool:
    if not (isinstance(v, str) and DATE_RE.fullmatch(v)):
        return False
    try:
        datetime.date.fromisoformat(v)
    except ValueError:
        return False
    return True


def _read(path: Path, keeper_uid: int) -> tuple[bytes, bool]:
    """The lock's bytes and whether root owns the file; refused unless a regular file, owned by the keeper's uid or
    root, that group and others cannot write."""
    where = printable(str(path))
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)   # a FIFO must not block
    except OSError as exc:
        raise _refuse(where, f"the asset lock cannot be opened without following links ({type(exc).__name__})",
                      "name a regular file, not a link, as the keeper's --asset-lock") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _refuse(where, "the asset lock is not a regular file", "name a regular file as --asset-lock")
        if st.st_uid not in (keeper_uid, 0):
            raise _refuse(where, f"the asset lock is owned by uid {st.st_uid}, not the keeper (uid {keeper_uid}) or "
                          "root", "the owner writes the lock; make the keeper user or root its owner")
        if st.st_mode & 0o022:
            raise _refuse(where, "the asset lock is writable by group or others", "remove the write bits: chmod go-w")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            data = fh.read(MAX_FILE_BYTES + 1)
        return data, st.st_uid == 0
    finally:
        os.close(fd)


def _entry(doc: Any, index: int) -> AssetEntry:
    field = f"assets[{index}]"
    if not isinstance(doc, dict):
        raise _refuse(field, "is not an object", "restore the lock")
    if set(doc) != _ENTRY_KEYS:
        extra = sorted(printable(str(k)) for k in set(doc) - _ENTRY_KEYS)
        missing = sorted(_ENTRY_KEYS - set(doc))
        raise _refuse(field, f"unknown fields {extra} / missing fields {missing}; the lock holds no path",
                      "an entry has exactly: " + ", ".join(sorted(_ENTRY_KEYS)))
    if not valid_name(doc["name"]):
        raise _refuse(field + ".name", "is not a directory name (lowercase letters, digits, `.`, `_`, `-`; at most "
                      "64; no slash)", "name the asset as its directory is named")
    if doc["kind"] not in KINDS:
        raise _refuse(field + ".kind", f"is not one of {', '.join(KINDS)}", "use one of the three kinds")
    if not (isinstance(doc["manifest_sha256"], str) and ID_RE.fullmatch(doc["manifest_sha256"])):
        raise _refuse(field + ".manifest_sha256", "is not sha256:<64 lowercase hex>",
                      "give the manifest hash the check of the directory prints")
    for key in _TEXT_FIELDS:
        if not is_text_line(doc[key], maximum=MAX_TEXT):
            raise _refuse(f"{field}.{key}", f"must be one printable line of at most {MAX_TEXT} characters",
                          "state it in one line without control characters")
    if not _is_date(doc["added_on"]):
        raise _refuse(field + ".added_on", "is not a real YYYY-MM-DD date", "fix the value")
    return AssetEntry(**{k: doc[k] for k in _ENTRY_KEYS})


def load_lock(path: str | os.PathLike, *, keeper_uid: int) -> AssetLock:
    """The asset lock at `path` (named by the keeper's own option), validated; Refused (AN-38) for an untrusted file,
    a malformed document or a bad entry. Never returns a partial lock."""
    p = Path(path)
    data, root_owned = _read(p, keeper_uid)
    where = printable(str(p))
    if len(data) > MAX_FILE_BYTES:
        raise _refuse(where, f"the asset lock is larger than {MAX_FILE_BYTES} bytes", "it is not an asset lock")
    try:
        doc = json.loads(data.decode("utf-8"), object_pairs_hook=_no_dup_keys)
    except RecursionError:
        raise _refuse(where, "the asset lock is nested too deeply for JSON", "restore the file") from None
    except (UnicodeDecodeError, ValueError) as exc:
        raise _refuse(where, f"the asset lock is not valid JSON without duplicate keys ({type(exc).__name__})",
                      "restore the file") from None
    if not isinstance(doc, dict) or set(doc) != {"schema", "schema_version", "assets"}:
        raise _refuse(where, "the asset lock must be an object with exactly schema, schema_version and assets",
                      "restore the file")
    if doc["schema"] != LOCK_SCHEMA:
        raise _refuse("schema", f"is not {LOCK_SCHEMA!r}", "this is not an asset lock")
    v = doc["schema_version"]
    if not (isinstance(v, int) and not isinstance(v, bool) and v == SCHEMA_VERSION):
        raise _refuse("schema_version", f"this gatedtrain reads exactly version {SCHEMA_VERSION}",
                      "use the gatedtrain release that wrote the file; there is no silent up- or downgrade")
    if not isinstance(doc["assets"], list) or len(doc["assets"]) > MAX_ASSETS:
        raise _refuse("assets", f"is not a list of at most {MAX_ASSETS} entries", "trim the list")
    entries: dict[str, AssetEntry] = {}
    for i, raw in enumerate(doc["assets"]):
        e = _entry(raw, i)
        if e.name in entries:
            raise _refuse(f"assets[{i}].name", f"{e.name!r} is listed twice", "one name, one entry")
        entries[e.name] = e
    return AssetLock(entries=entries, sha256="sha256:" + hashlib.sha256(data).hexdigest(), root_owned=root_owned)
