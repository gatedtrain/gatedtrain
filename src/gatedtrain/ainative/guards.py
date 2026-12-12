"""Guard clauses (AN-41, design 05 §18.13.4): constants, the pack's declarations and the shape rule.

Under the keeper a project's registration may hold one superiority clause and zero to two guard clauses in the
`clauses` form (§3.1, §3.5) with `multiplicity: {plan: all_clauses_must_pass}`. A guard is a blocking `non_inferiority`
clause with its own name, its own evaluator (a library or pack scorer) and its own margin. This module holds the
limits (trust constants, one place each, pinned in `tests/test_single_source.py`), reads a scenario pack's declarations
(`guards_required`, `cluster_key`) and a scorer's `guard` entry, and checks the shape of a registration that has guards.
"""

from __future__ import annotations

import copy
import datetime
import json
import math
import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from scipy.stats import norm

from .. import gates
from ..errors import Problem, Refused, printable
from ..imagelock import is_text_line
from . import alpha_investing as ai

RULE = "AN-41"
MAX_GUARDS = 2                 # design 05 §18.13.4: one superiority clause and at most two guards
MIN_CLUSTERS = 30              # resampling fewer clusters gives intervals that are too short in the tail
MIN_EFFECTIVE_CLUSTERS = 25    # G_eff = (sum m)^2 / sum m^2 of the sealed set
                               # is at least this, on top of `MIN_CLUSTERS`; with uneven cluster sizes the studentized interval is
                               # liberal (1.3 to 3.1 times alpha_j at G_eff 8 to 15), at about alpha_j from 25 (simulated)
MAX_CLUSTER_SHARE = 0.12       # no cluster of the sealed set holds more than this share of the
                               # items, on top of the two rules above. Chosen from the through-the-gate simulation of
                               # simulated through the gate: up to 14% the size is 0.9 to 1.3 times alpha_j
                               # (pooled 0.95 to 1.17), from 14% it reaches 1.25 to 1.7; 12% is the loosest tested cap under that
# Design revision 35 (05 §18.13.4, "What the refusals reveal"): the three cluster refusals are one refusal with one text for every
# set that fails any of them. It states the three constants and nothing taken from the sealed set (no count, G, G_eff, share, and not
# which rule failed), so the refusal is one bit about the whole set.
CLUSTER_STRUCTURE_MESSAGE = (
    "the cluster structure of the sealed set does not meet the rule of a registration with guards: it needs at least "
    f"{MIN_CLUSTERS} clusters, an effective number of clusters (the sum of the cluster sizes squared over the sum of their "
    f"squares) of at least {MIN_EFFECTIVE_CLUSTERS}, and no cluster with a share of the items above "
    f"{MAX_CLUSTER_SHARE * 100:g}%")
CLUSTER_STRUCTURE_FIX = "take in data with more clusters, and clusters that are more even in size"
RESOLUTION_SHARE = 0.1         # a scorer's resolution must not exceed one tenth of the smallest margin it serves
PLAN = "all_clauses_must_pass"
CLAUSE_INTERVAL = "studentized"   # design revision 33: the interval of every clause of a guard registration
BOOTSTRAP_REPLICATES = 10000   # the gate's bootstrap size: a registration's `bootstrap.replicates` is this, never the agent's
PLANNED_ATTEMPTS = 3           # design 05 §18.13.4: the joint power of the first three attempts is stated (about three
                               # attempts fit the ledger of a sealed set, §18.5)
REGISTERED_POWER = 0.8         # the power the registration plans for the whole conjunction (`sealed_eval.DEFAULT_POWER`)
NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")
FIELD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")      # a field of the pack's item set (the cluster key)
NOT_PASSED = "NOT_PASSED"      # what the driver is told for FAIL and INCONCLUSIVE (design 05 §18.13.4)
CRASHED = "CRASHED"            # ... for MISSING
_GUARD_KEYS = frozenset({"name", "protects", "max_margin"})
_PROVENANCE_KEYS = frozenset({"source", "n", "date"})
MAX_SMOKE_ITEMS = 100          # a pack's own smoke items: a handful of pairs that exercise every scorer, never a data set
MAX_PROVENANCE_SOURCE = 200    # one printable line, as a guard's `protects`
MAX_DESIGN_EFFECT = 100.0      # a pack's declared design effect for its clustered items: 1 (no clustering) up to this


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def read_guard(field: str, doc: Any) -> Mapping:
    """A scorer's `guard: {name, protects, max_margin}`, or a ValueError naming what is wrong (the caller adds the
    pack and scorer)."""
    if not (isinstance(doc, dict) and set(doc) == _GUARD_KEYS):
        raise ValueError(f"{field} is not {{name, protects, max_margin}}")
    if not (isinstance(doc["name"], str) and NAME_RE.fullmatch(doc["name"])):
        raise ValueError(f"{field}.name is not a name of letters, digits, `_`, `.` or `-`")
    if not is_text_line(doc["protects"], maximum=200):
        raise ValueError(f"{field}.protects is not one printable line of at most 200 characters")
    if not (_is_num(doc["max_margin"]) and 0 < doc["max_margin"] <= 1):
        raise ValueError(f"{field}.max_margin is not a number in (0, 1]")
    return MappingProxyType(dict(doc))


def read_resolution(field: str, value: Any) -> float:
    if not (_is_num(value) and value > 0):
        raise ValueError(f"{field} is not a finite number above 0")
    return float(value)


def read_sd_provenance(field: str, doc: Any) -> Mapping:
    """A pack scorer's `planning_sd_provenance: {source, n, date}` (design 05 §18.13.4, Planning): where the planning SD
    comes from (one printable line), how many items it was measured on, and when (an ISO date). A ValueError names what is
    wrong (the caller adds the pack and scorer)."""
    if not (isinstance(doc, dict) and set(doc) == _PROVENANCE_KEYS):
        raise ValueError(f"{field} is not {{source, n, date}}")
    if not is_text_line(doc["source"], maximum=MAX_PROVENANCE_SOURCE):
        raise ValueError(f"{field}.source is not one printable line of at most {MAX_PROVENANCE_SOURCE} characters")
    if not (isinstance(doc["n"], int) and not isinstance(doc["n"], bool) and doc["n"] > 0):
        raise ValueError(f"{field}.n is not a whole number above 0")
    date = doc["date"]
    try:
        ok = isinstance(date, str) and len(date) == 10 and datetime.date.fromisoformat(date).isoformat() == date
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"{field}.date is not an ISO date (YYYY-MM-DD)")
    return MappingProxyType(dict(doc))


def scorer_provenance_problem(spec: Any) -> str | None:
    """Design 05 §18.13.4: a pack scorer used by a clause of the `clauses` form declares the provenance of its planning SD
    (hashed with the scorer). The library's scorers use the framework's derived bound (§18.4) and need none. None when the
    scorer is fine, else the refusal's text."""
    if spec.source == "library" or spec.planning_sd_provenance is not None:
        return None
    return (f"the scorer {spec.name} declares no `planning_sd_provenance`, so the planning SD of its clause "
            f"({spec.planning_sd:g}) has no stated source")


def read_smoke_items(pack_name: str, raw: Any) -> tuple:
    """The pack's `smoke_items` (design 05 §18.13.4): one to `MAX_SMOKE_ITEMS` `{prediction, label}` pairs of the pack's
    own, as plain JSON (never sealed items). Returned as an immutable tuple of copies; a Refused (without echoing a value)
    when malformed."""
    def bad(why: str) -> Refused:
        return Refused([Problem(RULE, f"entry point {printable(pack_name)}: smoke_items", why,
                                "declare `smoke_items = [{'prediction': ..., 'label': ...}, ...]` of the pack's own, "
                                f"one to {MAX_SMOKE_ITEMS} (design 05 §18.13.4)")])
    if not (isinstance(raw, (list, tuple)) and 1 <= len(raw) <= MAX_SMOKE_ITEMS):
        raise bad(f"must be a list of one to {MAX_SMOKE_ITEMS} pairs")
    out = []
    for item in raw:
        if not (isinstance(item, dict) and set(item) == {"prediction", "label"}):
            raise bad("every item is {prediction, label}")
        try:
            out.append(json.loads(json.dumps(item, allow_nan=False)))    # plain JSON only: a set, NaN or an object is refused
        except (TypeError, ValueError):
            raise bad("every prediction and label is plain JSON") from None
    return tuple(out)


def smoke_problem(name: str, fn: Any, label_ok: Any, score_range: tuple[float, float], items: Any) -> str | None:
    """Design 05 §18.13.4: a scorer is total on the smoke items when it takes each label, does not raise and returns a
    finite number inside its range. None when it is, else a text naming the scorer and the item's position (never a
    value: an exception's message may hold one)."""
    lo, hi = score_range
    for i, item in enumerate(items):
        where = f"the scorer {name} on smoke item {i}"
        try:
            takes = bool(label_ok(copy.deepcopy(item["label"])))
        except Exception:
            takes = False
        if not takes:
            return f"{where} does not take the item's label"
        try:
            value = fn(copy.deepcopy(item["prediction"]), copy.deepcopy(item["label"]))
        except Exception:
            return f"{where} raises"
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return f"{where} returns something that is not a finite number"
        if not lo <= value <= hi:
            return f"{where} returns a value outside the scorer's range [{lo:g}, {hi:g}]"
    return None


def scorer_step_problem(spec: Any) -> str | None:
    """Design revision 33: a scorer used by a clause of the `clauses` form declares its `resolution` or `continuous: true`
    (a pack's declaration, hashed with the scorer); one that declares neither is refused. The library's scorers are item-level
    shares and count as continuous. None when the scorer is fine, else the refusal's text."""
    if spec.source == "library" or spec.resolution is not None or spec.continuous:
        return None
    return (f"the scorer {spec.name} declares neither a `resolution` nor `continuous: true`, so the keeper cannot tell whether "
            "its values sit on a grid coarse against the margin (paired differences would tie and the bound could not clear "
            "it)")


def read_declaration(pack_name: str, pack: Any) -> Mapping | None:
    """The pack's `guards_required` (names, at most `MAX_GUARDS`) and `cluster_key`; None when it declares neither."""
    required = getattr(pack, "guards_required", None)
    key = getattr(pack, "cluster_key", None)

    def bad(field: str, message: str) -> Refused:
        return Refused([Problem(RULE, f"entry point {printable(pack_name)}: {field}", message,
                                "fix the scenario pack's guard declarations (design 05 §18.13.4)")])
    if required is not None:
        if not (isinstance(required, (list, tuple)) and len(required) <= MAX_GUARDS and len(set(required)) == len(required)
                and all(isinstance(n, str) and NAME_RE.fullmatch(n) for n in required)):
            raise bad("guards_required", f"must be at most {MAX_GUARDS} distinct guard names")
    if key is not None and not (isinstance(key, str) and FIELD_RE.fullmatch(key)):
        raise bad("cluster_key", "must be a field name of the pack's items")
    effect = getattr(pack, "cluster_design_effect", None)
    if effect is not None and not (key is not None and _is_num(effect) and 1 <= effect <= MAX_DESIGN_EFFECT):
        raise bad("cluster_design_effect", f"must be a number from 1 to {MAX_DESIGN_EFFECT:g}, and only a pack that "
                  "declares a cluster_key has one")
    if required is None and key is None:
        return None
    return MappingProxyType({"guards_required": tuple(required or ()), "cluster_key": key,
                             **({"design_effect": float(effect)} if effect is not None else {})})


def shape_problems(reg: Any) -> list[Problem]:
    """The keeper's limits on a registration in the `clauses` form (empty for the singular form): the
    first clause is the one superiority clause and the others are none, one or two `non_inferiority` guards (no second
    superiority clause, no equivalence clause, no third guard), and the plan is `all_clauses_must_pass`."""
    if not (isinstance(reg, dict) and "clauses" in reg and "clause" not in reg):
        return []
    out: list[Problem] = []

    def bad(field: str, message: str) -> None:
        out.append(Problem(RULE, f"registration.{field}", message, "register one superiority clause and one or two "
                           "non_inferiority guard clauses, combined by all_clauses_must_pass"))
    clauses = reg["clauses"]
    if not (isinstance(clauses, list) and 1 <= len(clauses) <= 1 + MAX_GUARDS and all(isinstance(c, dict) for c in clauses)):
        bad("clauses", f"a project registers one superiority clause and up to {MAX_GUARDS} guards")
        return out
    if clauses[0].get("type") != "superiority":
        bad("clauses[0].type", "the first clause is the superiority clause")
    for i, c in enumerate(clauses[1:], 1):
        if c.get("type") != "non_inferiority":
            bad(f"clauses[{i}].type", "a guard is a non_inferiority clause (no second superiority clause, no "
                "equivalence clause)")
    if (reg.get("multiplicity") or {}).get("plan") != PLAN:
        bad("multiplicity.plan", f"the plan of a registration with guards is {PLAN}")
    return out


def driver_status(status: str, crashed: bool = False) -> str:
    """The one of PASS, NOT_PASSED and CRASHED the driver is told. FAIL, INCONCLUSIVE and a gate MISSING are not told apart
    (a MISSING that is not a crash can only come from the keeper or from a registration, and under the `and` precedence it
    would tell the clauses apart); only an attempt that crashed after the grant (`crashed`) is CRASHED."""
    if crashed:
        return CRASHED
    return "PASS" if status == "PASS" else NOT_PASSED


def first_clause(reg: dict) -> dict:
    """The superiority clause of a registration in the `clauses` form, or the one clause of the singular form."""
    return reg.get("clause") or (reg.get("clauses") or [{}])[0]


def clause_set(reg: dict) -> list:
    """The clause set of a registration, which is bound to its sealed set at the first attempt (AN-41): per clause the
    role, name, evaluator entry (id, manifest hash, parameters), direction and margin, the superiority clause first, and
 every field of the clause, then the bootstrap and the sampler: a second project may not change the
    evaluation seeds, the clusters, the interval or the sampler without being post hoc. A singular registration is the one
    superiority clause."""
    evs = reg.get("evaluators") or []
    clauses = reg["clauses"] if "clauses" in reg and "clause" not in reg else [reg.get("clause") or {}]
    rows: list = [["superiority" if i == 0 else "guard", c.get("name", "superiority"), evs[i] if i < len(evs) else None,
                   c.get("direction"), c.get("margin"), c] for i, c in enumerate(clauses)]
    return [*rows, ["bootstrap", reg.get("bootstrap")], ["sampler", reg.get("sampler")]]


def attempt_alphas(attempts: int = PLANNED_ATTEMPTS) -> list[float]:
    """The test level alpha_j of the first attempts of a sealed set if each fails (§18.5): the bid of the wealth, then the
    bid after the cost of a non-pass. The first is the planning alpha; the later ones are what the plan's power drops to."""
    wealth, out = ai.INITIAL_WEALTH, []
    for _ in range(attempts):
        if not ai.can_bid(wealth):
            break
        alpha = ai.bid(wealth)
        out.append(alpha)
        wealth = ai.settle(wealth, alpha, False)["wealth_after"]
    return out


def _power(distance: float, sigma: float, design_effect: float, n: int, alpha: float, clusters: float) -> float:
    """Power of a clause whose planning distance from its null is `distance` for the studentized bound the guard
    registrations use (`gates.studentized_power`: a t quantile, not the normal approximation, which is 0.04 to 0.1 too
    high at 30 clusters)."""
    return gates.studentized_power(distance, sigma * math.sqrt(design_effect / n), alpha, clusters)


def _items_for(distance: float, sigma: float, design_effect: float, alpha: float, power: float, clusters: float) -> int:
    """The smallest item count whose studentized power reaches `power` (power increases with n; bisection)."""
    lo, hi = 1, 1
    while _power(distance, sigma, design_effect, hi, alpha, clusters) < power:
        lo, hi = hi, hi * 2
        if hi > 10 ** 12:
            return hi
    while lo < hi:
        mid = (lo + hi) // 2
        if _power(distance, sigma, design_effect, mid, alpha, clusters) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def plan(clauses: list[dict], n: int, clusters: float = MIN_EFFECTIVE_CLUSTERS) -> dict:
    """The planning figures of a registration's clause set on `n` sealed items (design 05 §18.13.4; revision 33).
    Each clause is `{name, role, type, margin, planning_effect, sigma, design_effect}`. The gate's bound is the
    studentized cluster interval, so every figure uses its t quantile on `clusters` effective clusters (default: the
    registration's minimum `MIN_EFFECTIVE_CLUSTERS`, which every accepted sealed set meets or exceeds, so the planned power
    is a lower bound of the gate's). Each clause is sized at the per-clause power
    `REGISTERED_POWER ** (1 / m)`, m the number of clauses (`n_required`); `power` is its power at its planning effect at
    the first attempts' levels (`attempt_alphas`); `certifiable_margin` is the smallest margin or gain the set certifies at
    the per-clause power at the planning alpha; a guard also has its power at a true difference of 0 and of minus half its
    margin (the planning alpha). `joint_power` is the product over the clauses for each attempt: exact for independent
    clauses, and it may be too high when they are negatively associated. `conclusive_expected` is true when every clause
    has the items its per-clause power needs. Plain data, deterministic."""
    from scipy.stats import t as student

    m = len(clauses)
    per_clause = REGISTERED_POWER ** (1.0 / m)
    alphas = attempt_alphas()
    first = alphas[0]
    df = gates.studentized_df(clusters)
    out = []
    for c in clauses:
        de = c["design_effect"]
        distance = gates.planning_distance(c)
        se = c["sigma"] * math.sqrt(de / n)
        row = {"name": c["name"], "role": c["role"], "margin": c["margin"], "planning_sd": c["sigma"],
               "design_effect": de,
               "n_required": _items_for(distance, c["sigma"], de, first, per_clause, clusters),
               "power": [_power(distance, c["sigma"], de, n, a, clusters) for a in alphas],
               "certifiable_margin": float((student.ppf(1 - first, df) + student.ppf(per_clause, df)) * se)}
        if c["role"] == "guard":
            row["power_at_zero"] = _power(c["margin"], c["sigma"], de, n, first, clusters)
            row["power_at_half_margin_loss"] = _power(c["margin"] / 2.0, c["sigma"], de, n, first, clusters)
        out.append(row)
    joint = [math.prod(r["power"][k] for r in out) for k in range(len(alphas))]
    return {"n": n, "clusters": clusters, "per_clause_power": per_clause, "alphas": alphas, "clauses": out,
            "joint_power": joint, "conclusive_expected": all(r["n_required"] <= n for r in out)}


def planned_clauses(rows: list[tuple], design_effect: float, mde: float) -> list[dict]:
    """The clauses `plan` takes, from `(role, name, margin, planning_sd)` rows: the planning inputs are the framework's,
    never the registration's. A superiority clause is planned at its margin plus `mde` (over a null at its margin), a guard
    at a true difference of 0 (its distance from the null is its margin)."""
    out = []
    for role, name, margin, sigma in rows:
        sup = role == "superiority"
        out.append({"name": name, "role": role, "type": "superiority" if sup else "non_inferiority", "margin": margin,
                    "planning_effect": margin + mde if sup else 0.0, "sigma": sigma, "design_effect": design_effect})
    return out


_CLAUSE_KEYS = frozenset({"type", "metric", "direction", "margin", "alpha", "power", "planning_effect", "sigma_plan", "unit",
                          "samples_per_item", "eval_seeds", "interval", "blocking", "name", "evaluator", "cluster_key",
                          "bootstrap_variant"})
_CLAUSE_REQUIRED = _CLAUSE_KEYS - {"cluster_key", "bootstrap_variant"}   # the pack's cluster key, and the interval it brings


def effective_clusters(sizes) -> float:
    """The effective number of clusters of items grouped into clusters of the given sizes: (sum m)^2 / sum m^2 (see
    `gates.effective_clusters`)."""
    return gates.effective_clusters(sizes)


def max_cluster_share(sizes) -> float:
    """The share of the items that the largest cluster holds; 0 for no clusters."""
    sizes = [float(m) for m in sizes]
    total = sum(sizes)
    return max(sizes) / total if total > 0 else 0.0


def bootstrap_seed(item_set_hash: str) -> int:
    """The gate's bootstrap seed: the first eight hex digits of the item set hash (what `preregister` writes)."""
    return int(item_set_hash.removeprefix("sha256:")[:8], 16)


def field_problems(reg: dict, planning_alpha: float) -> list[tuple[str, str]]:
    """AN-41: every field of a registration in the `clauses` form that the framework chooses is the
    framework's, as `(field, message)` pairs. A clause has exactly the keys `preregister` writes (an extra `estimator` or
    `bootstrap_variant` could make one clause MISSING for every candidate, which turned the combined status into an
    oracle on the other clause, or choose the interval after a failure), the same evaluation seeds and sampling as the
    superiority clause, the item unit, the cluster bootstrap, blocking, the planning alpha; and the bootstrap is the
    gate's own size with the seed of the set hash (a few replicates make the test liberal)."""
    out: list[tuple[str, str]] = []
    clauses = reg["clauses"]
    sup = clauses[0]
    for i, c in enumerate(clauses):
        f = f"registration.clauses[{i}]"
        keys = set(c)
        if not _CLAUSE_REQUIRED <= keys or not keys <= _CLAUSE_KEYS:
            odd = sorted(keys - _CLAUSE_KEYS) or sorted(_CLAUSE_REQUIRED - keys)
            out.append((f, f"a clause has exactly the fields preregister writes ({odd[0]!r} is not one of them or is missing)"))
            continue
        want = {"type": "superiority" if i == 0 else "non_inferiority", "unit": "item", "interval": "cluster_bootstrap",
                "blocking": True, "alpha": planning_alpha}
        for key, value in want.items():
            if c.get(key) != value or type(c.get(key)) is not type(value):
                out.append((f"{f}.{key}", f"{key} is {value!r} for this clause"))
        # revision 33: clustered items are tested with the studentized cluster interval, unclustered ones (a pack that
        # declares no cluster key) by item resampling with the gate's default interval
        if (c.get("bootstrap_variant") == CLAUSE_INTERVAL) is not (c.get("cluster_key") is not None) or \
                ("bootstrap_variant" in c and c["bootstrap_variant"] != CLAUSE_INTERVAL):
            out.append((f"{f}.bootstrap_variant", f"a clause that resamples clusters has bootstrap_variant "
                        f"{CLAUSE_INTERVAL!r} and one that does not has none"))
        if c.get("eval_seeds") != sup.get("eval_seeds"):
            out.append((f"{f}.eval_seeds", "every clause scores the same evaluation seeds"))
        seeds = c.get("eval_seeds")
        if not (isinstance(seeds, list) and c.get("samples_per_item") == len(seeds)):
            out.append((f"{f}.samples_per_item", "samples_per_item is the number of evaluation seeds"))
    out += bootstrap_problems(reg)
    return out


def bootstrap_problems(reg: dict) -> list[tuple[str, str]]:
    """The bootstrap of any registration the keeper takes under a project is the gate's own: 10,000
    replicates and the seed of the item set hash, as `preregister` writes. An agent that picks few replicates makes the
    test liberal (up to 4.3 times alpha_j at 100 replicates, simulated) and, with the seed, moves the interval."""
    hash_ = (reg.get("eval_distribution") or {}).get("item_set_hash")
    expect = {"replicates": BOOTSTRAP_REPLICATES, "seed": bootstrap_seed(hash_)} if isinstance(hash_, str) else None
    if reg.get("bootstrap") == expect:
        return []
    return [("registration.bootstrap", f"the gate's bootstrap is {BOOTSTRAP_REPLICATES} replicates with the seed of the "
             "item set hash")]
