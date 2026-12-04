"""Training data by reference (AN-42, design 05 §18.13.5).

A project of a pack that declares `training_data: "reference"` holds the manifest of the user's training examples: the
sha256 of the canonical JSON of the sorted list of each example's key hash, where a key is an example's canonical JSON
or one named field of an object example (the pack's `overlap_key`). The list travels with the `intake` op and the
keeper's own function (`overlap`) intersects it with the sealed inputs: a set intersection that takes inputs only, never
labels, and returns two `int`s. The keeper holds only a hash of the user's statement: it cannot see what training read.

This module also reads a pack's declaration (`training_data`, `overlap_key`, `public_items_sha256`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ..canonical import canonical_json, sha256_bytes
from ..errors import Problem, Refused, printable
from .limits import MAX_OVERLAP_KEY_BYTES, MAX_OVERLAP_KEYS

RULE = "AN-42"
INTAKE, REFERENCE = "intake", "reference"
FIELD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")      # the one field of an object example that is the key
SHA_RE = re.compile(r"sha256:[0-9a-f]{64}")
INPUT_KEY = "input"                                         # the record's name of the whole-input key


def key_name(field: str | None) -> str:
    """How the intake record names the key: `input`, or `field:<name>`."""
    return INPUT_KEY if field is None else f"field:{field}"


def key_hash(example: Any, field: str | None) -> str:
    """`sha256:<hex>` of the canonical JSON of the example's key: the example itself, or its field `field`. ValueError
    for an example that has no such field or cannot be written as canonical JSON."""
    if field is not None:
        if not (isinstance(example, dict) and field in example):
            raise ValueError("the example has no such key field")
        example = example[field]
    return sha256_bytes(canonical_json(example))


def manifest(key_hashes: Any) -> tuple[str, int]:
    """`(sha256 of the canonical JSON of the sorted key list, its length)`. ValueError unless the list is sorted
    `sha256:<64 hex>` strings within `MAX_OVERLAP_KEYS` entries and `MAX_OVERLAP_KEY_BYTES` bytes."""
    if not (isinstance(key_hashes, list) and len(key_hashes) <= MAX_OVERLAP_KEYS):
        raise ValueError(f"the key list is not a list of at most {MAX_OVERLAP_KEYS} entries")
    if not all(isinstance(k, str) and SHA_RE.fullmatch(k) for k in key_hashes):
        raise ValueError("a key is not sha256:<64 hex>")
    if key_hashes != sorted(key_hashes):
        raise ValueError("the key list is not sorted")
    data = canonical_json(key_hashes)
    if len(data) > MAX_OVERLAP_KEY_BYTES:
        raise ValueError(f"the key list is larger than {MAX_OVERLAP_KEY_BYTES} bytes")
    return sha256_bytes(data), len(key_hashes)


def overlap(inputs: list, key_hashes: list[str], field: str | None) -> tuple[int, int]:
    """`(n_checked, n_overlap)`: how many of the sealed `inputs` there are and how many have a key in `key_hashes`.
    Inputs only; the result is two `int`s in `[0, n_checked]`. ValueError for an input without the key field."""
    held = frozenset(key_hashes)
    return len(inputs), sum(1 for x in inputs if key_hash(x, field) in held)


def _bad(pack: str, field: str, message: str) -> Refused:
    return Refused([Problem(RULE, f"entry point {printable(pack)}: {field}", message,
                            "fix the scenario pack's training data declaration (design 05 §18.13.5)")])


def read_declaration(pack_name: str, pack: Any) -> Mapping | None:
    """A pack's declaration `{overlap_key, public_items_sha256}` when it declares `training_data: "reference"`, else
    None (default `intake`); Refused (AN-42) naming the pack and the field for a malformed one."""
    mode = getattr(pack, "training_data", INTAKE)
    key = getattr(pack, "overlap_key", None)
    public = getattr(pack, "public_items_sha256", None)
    if mode not in (INTAKE, REFERENCE) or not isinstance(mode, str):
        raise _bad(pack_name, "training_data", f"must be {INTAKE!r} or {REFERENCE!r}")
    if key is not None and not (isinstance(key, str) and FIELD_RE.fullmatch(key)):
        raise _bad(pack_name, "overlap_key", "must be a field name or None")
    if public is not None and not (isinstance(public, str) and SHA_RE.fullmatch(public)):
        raise _bad(pack_name, "public_items_sha256", "must be sha256:<64 hex> or None")
    if mode == INTAKE:
        for name, value in (("overlap_key", key), ("public_items_sha256", public)):
            if value is not None:
                raise _bad(pack_name, name, f"is declared without training_data {REFERENCE!r}")
        return None
    return MappingProxyType({"overlap_key": key, "public_items_sha256": public})
