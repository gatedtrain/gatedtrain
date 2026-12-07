"""Sampler kinds declared by a scenario pack (AN-39, design 05 §18.13.2).

A pack declares `sampler_schemas = {kind: {keys, determinism, max_draws, seconds_per_item_seed, provenance}}`:

- `keys`: a closed set of names, each `{"type": "int", "min", "max"}`, `{"type": "number", "min", "max"}` (finite),
  `{"type": "bool"}` or `{"type": "enum", "values": [text, ...]}` and nothing else (no nested value, no free text);
- `determinism`: `seed_free` (the output does not depend on the seed; AN-26's control-seed check runs, one evaluation
  seed) or `sampled` (it does; one to `max_draws` seeds, no control check);
- `max_draws`: the pack's bound on evaluation seeds, itself at most `limits.MAX_SAMPLED_DRAWS` (1 for `seed_free`);
- `seconds_per_item_seed`: a measured upper bound of one item under one seed for the pack's generator, with its
  `provenance` `{source, n, date}`, which the keeper multiplies out against the generator's time limit.

The registration holds `sampler: {kind, ...the kind's keys}` and `sampler_schema_sha256`, the hash of the canonical JSON
of the declared schema, so a pack cannot widen its keys after a registration. This module reads and validates a pack's
declaration (refused naming the pack and the field, AN-39), checks a registered sampler against a schema and renders
the part of the person's confirmation sentence that names the kind, its determinism, every value and the samples per
item. The keeper checks keys and does not interpret them: the generator receives the sampler unchanged.
"""

from __future__ import annotations

import datetime
import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ..canonical import canonical_json, sha256_bytes
from ..errors import Problem, Refused, printable
from ..imagelock import DATE_RE, is_text_line
from .limits import MAX_SAMPLED_DRAWS

RULE = "AN-39"
# Names a kind's keys may not use: the LLM sampler's own keys, `kind` and `seeds` (the generator's seeds file key).
RESERVED_KEYS = ("name", "kind", "decoding", "temperature", "max_new_tokens", "top_p", "enable_thinking", "seeds")
LLM_KIND = "llm"
KEY_TYPES = ("int", "number", "bool", "enum")
SEED_FREE, SAMPLED = "seed_free", "sampled"
DETERMINISMS = (SEED_FREE, SAMPLED)
NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,31}")          # a kind or a key: one lowercase identifier
MAX_KEYS = 32
MAX_ENUM_VALUES = 32
MAX_TEXT = 128                                          # an enum value or a provenance source is one short line
# The confirmation sentence the owner signs is capped at 4000 characters (`keeper.state.MAX_SENTENCE_CHARS`); the clause
# shares it with the scorer's own text, so a kind's worst-case clause may use half. Checked when the pack loads,
# because a registration whose clause cannot be confirmed is refused for good. A trust constant: not a setting.
MAX_CLAUSE_CHARS = 2000
WORST_NUMBER = -1.23457e+15                              # the longest text `{:g}` gives a number (12 characters)
_TOP_KEYS = frozenset({"keys", "determinism", "max_draws", "seconds_per_item_seed", "provenance"})
_PROVENANCE_KEYS = frozenset({"source", "n", "date"})


def _bad(pack: str, field: str, message: str) -> Refused:
    return Refused([Problem(RULE, f"entry point {printable(pack)}: sampler_schemas.{printable(field)}", message,
                            "fix the scenario pack's `sampler_schemas` (design 05 §18.13.2)")])


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


MAX_SAFE = 2 ** 53 - 1        # canonical JSON's integer range: a bound or a value beyond it cannot be signed


def _is_number(v: Any) -> bool:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v) and abs(v) <= MAX_SAFE if isinstance(v, int) else math.isfinite(v)
    except OverflowError:                       # an integer too large for a float
        return False


def _is_int_in_range(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and abs(v) <= MAX_SAFE


def _key_spec(pack: str, field: str, spec: Any) -> dict:
    if not isinstance(spec, Mapping) or "type" not in spec:
        raise _bad(pack, field, "is not a mapping with a `type`")
    kind = spec["type"]
    if kind not in KEY_TYPES:
        raise _bad(pack, field, f"has type {printable(str(kind))}; the types are {', '.join(KEY_TYPES)}")
    want = {"int": {"type", "min", "max"}, "number": {"type", "min", "max"}, "bool": {"type"},
            "enum": {"type", "values"}}[kind]
    if set(spec) != want:
        raise _bad(pack, field, f"a {kind} key has exactly the fields {', '.join(sorted(want))}")
    if kind in ("int", "number"):
        ok = _is_int_in_range if kind == "int" else _is_number
        lo, hi = spec["min"], spec["max"]
        if kind == "number" and not all(abs(b) <= 1e15 for b in (lo, hi) if _is_number(b)):
            raise _bad(pack, field, "min and max must lie within +/- 1e15")
        if not (ok(lo) and ok(hi)):
            raise _bad(pack, field, f"min and max must be finite {'whole ' if kind == 'int' else ''}numbers")
        if lo > hi:
            raise _bad(pack, field, "min is above max")
        return {"type": kind, "min": lo, "max": hi}
    if kind == "enum":
        values = spec["values"]
        if not (isinstance(values, (list, tuple)) and 0 < len(values) <= MAX_ENUM_VALUES
                and all(is_text_line(v, maximum=MAX_TEXT) for v in values) and len(set(values)) == len(values)):
            raise _bad(pack, field, f"values must be 1 to {MAX_ENUM_VALUES} distinct one-line texts")
        return {"type": "enum", "values": list(values)}
    return {"type": "bool"}


def _provenance(pack: str, field: str, doc: Any) -> dict:
    if not (isinstance(doc, Mapping) and set(doc) == _PROVENANCE_KEYS):
        raise _bad(pack, field, "must be {source, n, date}")
    if not is_text_line(doc["source"], maximum=MAX_TEXT):
        raise _bad(pack, field, "source must be one printable line")
    if not (_is_int(doc["n"]) and doc["n"] >= 1):
        raise _bad(pack, field, "n must be a whole number of at least 1")
    date = doc["date"]
    try:
        if not (isinstance(date, str) and DATE_RE.fullmatch(date)):
            raise ValueError
        datetime.date.fromisoformat(date)
    except ValueError:
        raise _bad(pack, field, "date must be a real YYYY-MM-DD date") from None
    return {"source": doc["source"], "n": doc["n"], "date": date}


def read_schema(pack: str, kind: Any, raw: Any) -> dict:
    """One declared kind as a plain, validated dict (the form that is hashed); Refused (AN-39) naming the pack and
    the field otherwise."""
    field = str(kind)
    if not (isinstance(kind, str) and NAME_RE.fullmatch(kind)):
        raise _bad(pack, field if kind != "" else "kind", "is not a kind name (a lowercase identifier)")
    if kind == LLM_KIND:
        raise _bad(pack, kind, "the kind `llm` is the registry's own sampler and cannot be declared")
    if not isinstance(raw, Mapping):
        raise _bad(pack, kind, "is not a mapping")
    missing, extra = sorted(_TOP_KEYS - set(raw)), sorted(set(raw) - _TOP_KEYS)
    if missing:
        raise _bad(pack, f"{kind}.{missing[0]}", "is missing")
    if extra:
        raise _bad(pack, f"{kind}.{printable(str(extra[0]))}", "is not a field of a sampler kind")
    keys = raw["keys"]
    if not (isinstance(keys, Mapping) and 0 < len(keys) <= MAX_KEYS):
        raise _bad(pack, f"{kind}.keys", f"must be a mapping of 1 to {MAX_KEYS} keys")
    plain_keys = {}
    for name, spec in keys.items():
        where = f"{kind}.keys.{printable(str(name))}"
        if not (isinstance(name, str) and NAME_RE.fullmatch(name)):
            raise _bad(pack, where, "is not a key name (a lowercase identifier)")
        if name in RESERVED_KEYS:
            raise _bad(pack, where, f"is reserved ({', '.join(RESERVED_KEYS)})")
        plain_keys[name] = _key_spec(pack, where, spec)
    if raw["determinism"] not in DETERMINISMS:
        raise _bad(pack, f"{kind}.determinism", f"must be one of {', '.join(DETERMINISMS)}")
    draws = raw["max_draws"]
    if not (_is_int(draws) and 1 <= draws <= MAX_SAMPLED_DRAWS):
        raise _bad(pack, f"{kind}.max_draws", f"must be a whole number from 1 to {MAX_SAMPLED_DRAWS} (the framework's "
                   "bound on sampled draws)")
    if raw["determinism"] == SEED_FREE and draws != 1:
        raise _bad(pack, f"{kind}.max_draws", "a seed_free kind has exactly one evaluation seed, so max_draws is 1")
    seconds = raw["seconds_per_item_seed"]
    if not (_is_number(seconds) and 0 < seconds <= 1e9):
        raise _bad(pack, f"{kind}.seconds_per_item_seed", "must be a finite number of seconds above 0")
    plain = {"keys": plain_keys, "determinism": raw["determinism"], "max_draws": draws,
             "seconds_per_item_seed": seconds, "provenance": _provenance(pack, f"{kind}.provenance",
                                                                         raw["provenance"])}
    if worst_clause_chars(kind, plain) > MAX_CLAUSE_CHARS:
        raise _bad(pack, kind, f"its confirmation clause could exceed {MAX_CLAUSE_CHARS} characters, more than the "
                   "owner's confirmation can carry (fewer keys, or shorter enum values)")
    return plain


def worst_clause_chars(kind: str, schema: Mapping) -> int:
    """The length of the longest confirmation clause a registration of this kind could need: every key at its longest
    shown value, `max_draws` seeds of the widest canonical-JSON integer. Built with `clause` itself, so it cannot drift."""
    worst = {"kind": kind}
    for name, spec in schema["keys"].items():
        if spec["type"] == "enum":
            worst[name] = max(spec["values"], key=len)
        elif spec["type"] == "bool":
            worst[name] = False
        elif spec["type"] == "int":
            worst[name] = max((spec["min"], spec["max"]), key=lambda v: len(str(v)))
        else:
            worst[name] = WORST_NUMBER
    return len(clause(worst, schema, [-MAX_SAFE] * schema["max_draws"]))


def freeze(value: Any) -> Any:
    """A read-only view of a plain schema: mappings as `MappingProxyType`, lists as tuples."""
    if isinstance(value, dict):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(freeze(v) for v in value)
    return value


def schema_sha256(schema: Mapping) -> str:
    """The hash that goes into a registration: the sha256 of the canonical JSON of the declared (plain) schema."""
    return sha256_bytes(canonical_json(thaw(schema)))


def thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(v) for v in value]
    return value


def check_sampler(sampler: Mapping, schema: Mapping) -> list[Problem]:
    """The registered `sampler` (`{kind, ...keys}`) against its kind's schema: a missing or unknown key, a value of the
    wrong type (a bool is no number, a whole-valued float is no int), outside its bounds, not finite, nested or not in
    the enum. Fields are `registration.sampler.<key>`."""
    out: list[Problem] = []

    def bad(key: str, message: str) -> None:
        out.append(Problem(RULE, f"registration.sampler.{printable(key)}", message,
                           "register the values of the kind's schema (the pack documents them)"))
    keys = schema["keys"]
    for name in sorted(k for k in sampler if k != "kind" and k not in keys):
        bad(str(name), "is not a key of this sampler kind")
    for name, spec in keys.items():
        if name not in sampler:
            bad(name, "is missing")
            continue
        v, kind = sampler[name], spec["type"]
        if kind == "bool":
            if type(v) is not bool:
                bad(name, "must be true or false")
        elif kind == "enum":
            if not (isinstance(v, str) and v in spec["values"]):
                bad(name, f"must be one of {', '.join(spec['values'])}")
        elif kind == "int":
            if not _is_int_in_range(v):
                bad(name, "must be a whole number")
            elif not spec["min"] <= v <= spec["max"]:
                bad(name, f"is outside {spec['min']} to {spec['max']}")
        else:
            if not _is_number(v):
                bad(name, "must be a finite number")
            elif not spec["min"] <= v <= spec["max"]:
                bad(name, f"is outside {spec['min']:g} to {spec['max']:g}")
    return out


def _show(v: Any) -> str:
    return "true" if v is True else "false" if v is False else f"{v:g}" if isinstance(v, float) else str(v)


def clause(sampler: Mapping, schema: Mapping, seeds: list) -> str:
    """The part of the person's confirmation sentence that names the kind, its determinism, every value (in the
    schema's key order) and the samples per item with their seeds (AN-18, AN-39)."""
    values = ", ".join(f"{name} {_show(sampler[name])}" for name in schema["keys"])
    n = len(seeds)
    return (f"every model answers with the pack's sampler kind {sampler['kind']} (determinism {schema['determinism']}; "
            f"{values}), {n} {'sample' if n == 1 else 'samples'} per item under seeds {', '.join(map(str, seeds))}")
