"""Report schema 4 (design 05 §18.13.6): what the report of a project that registered a revision-31 capability adds.

A report of a project that registered none of generator assets, a sampler kind, label-free items, guard clauses or
training data by reference stays `schema_version` 3, unchanged. A report of one that did is version 4 and adds, each only
when it applies, `generator_assets`, `sampler_kind`, `label_policy`, `guard_clauses` and `training_data`, a `features` list
naming them, and the headline `qualifiers` the design makes part of the rule ("(no ground truth)", "(training data not
verified by the keeper)", "(public items)"). The known limits are entries with fixed ids (`label_free`, `public_items`,
`sampled_draws`, `seed_free`, `overlap`, `training_data`, `guard_noninferiority`, plus `guard_visibility` and
`guard_intervals`), derived from the report's own fields by `limits`, so the keeper that writes them, the driver that
checks them and `verify` that compares them read one function. Pure functions over records: no I/O.
"""

from __future__ import annotations

from typing import Any

from . import guards
from .keeper import texts

ASSETS, KIND, LABEL_FREE, GUARDS, TRAINING = ("generator_assets", "sampler_kind", "label_free", "guard_clauses",
                                              "training_data")
FEATURES = (ASSETS, KIND, LABEL_FREE, GUARDS, TRAINING)        # the order a report lists them in


def features(registration: dict) -> list[str]:
    """The revision-31 capabilities a registration uses, in `FEATURES` order (empty for a project that uses none, whose
    report stays at version 3). From the registration only, so `verify` can recompute it from the signed one."""
    sampler = registration.get("sampler")
    kind = sampler.get("kind") if isinstance(sampler, dict) else None
    used = {ASSETS: bool(registration.get("generator_assets")),
            KIND: kind not in (None, "llm"),
            LABEL_FREE: registration.get("label_policy") == "none",
            GUARDS: "clauses" in registration and "clause" not in registration,
            TRAINING: registration.get("training_data") is not None}
    return [f for f in FEATURES if used[f]]


def qualifiers(fields: dict) -> list[dict]:
    """The headline qualifiers, in the order the design lists the rules: no ground truth, training data not verified,
    public items."""
    out = []
    if LABEL_FREE in fields.get("features", ()):
        out.append({"id": "label_free", "text": texts.HEADLINE_NO_GROUND_TRUTH})
    td = fields.get(TRAINING)
    if td is not None:
        out.append({"id": "training_data", "text": texts.HEADLINE_TRAINING_NOT_VERIFIED})
        if td.get("items_public") is True:
            out.append({"id": "public_items", "text": texts.HEADLINE_PUBLIC_ITEMS})
    return out


def limits(report: dict) -> list[dict]:
    """The known limits a version 4 report adds after the keeper's own, from its fields alone, in a fixed order."""
    out: list[dict] = []
    lf = report.get("label_free")
    if lf is not None:
        out.append({"id": "label_free", "text": f"{texts.label_free_sentence(lf['statement'])} "
                                                f"{texts.LIMIT_KEEPER_CONFIRMATION}"})
    td = report.get(TRAINING)
    if td is not None and td.get("items_public") is True:
        out.append({"id": "public_items", "text": texts.LIMIT_PUBLIC_ITEMS})
    kind = report.get(KIND)
    if kind is not None:
        out.append({"id": "sampled_draws", "text": texts.LIMIT_SAMPLED_DRAWS} if kind["determinism"] == "sampled"
                    else {"id": "seed_free", "text": texts.LIMIT_SEED_FREE})
    if td is not None:
        out += [{"id": "overlap", "text": texts.LIMIT_OVERLAP}, {"id": "training_data", "text": texts.LIMIT_TRAINING_DATA}]
    if report.get(GUARDS) is not None:
        out += [{"id": "guard_noninferiority", "text": texts.LIMIT_GUARD_NONINFERIORITY},
                {"id": "guard_visibility", "text": texts.LIMIT_GUARD_VISIBILITY},
                {"id": "guard_intervals", "text": texts.LIMIT_GUARD_INTERVALS},
                {"id": "guard_cluster_bit", "text": texts.LIMIT_GUARD_CLUSTER_BIT}]
    return out


def _effective(c: dict) -> str:
    """`, effective number <G_eff>` for a clause that carries it (a report written before the field has none)."""
    return f", effective number {_r(c['n_effective_clusters'])}" if c.get("n_effective_clusters") is not None else ""


def _sd_source(c: dict) -> str:
    """The provenance of a clause's planning SD: a pack scorer's declaration, or the framework's derived bound."""
    p = c.get("planning_sd_provenance")
    if p is None:
        return " (the framework's bound)"
    return f" (source: {p['source']}, n {p['n']}, {p['date']})"


def clause_record(name: str, role: str, scorer: str, unit: str, margin: float, result: dict, plan_row: dict | None,
                  resolution: float | None, continuous: bool = False, planning_sd_provenance: Any = None) -> dict:
    """One clause of `guard_clauses`: the gate's result for it and the planning figures, as numbers (the markdown
    renders them; no text is made here)."""
    row = {"name": name, "role": role, "scorer": scorer, "unit": unit, "margin": margin, "status": result["status"],
           "effect": result["delta_hat_natural"], "ci_lower": result["ci_lower_natural"],
           "ci_upper": result["ci_upper_natural"], "ci_level": result["ci_level"], "alpha": result["alpha"],
           "n_clusters": result.get("n_clusters"), "planned_power": plan_row["power"][0] if plan_row else None,
           "achieved_power": result.get("achieved_power"), "planning_sd": plan_row["planning_sd"] if plan_row else None,
           "observed_sd": result.get("sd_diff"), "design_effect": result.get("design_effect")}
    if result.get("n_effective_clusters") is not None:      # a studentized clause: stated beside the number of clusters
        row["n_effective_clusters"] = result["n_effective_clusters"]
    if resolution is not None:
        row["resolution"] = resolution
    elif continuous:
        row["continuous"] = True
    if planning_sd_provenance is not None:
        row["planning_sd_provenance"] = dict(planning_sd_provenance)
    return row


def build(*, features_: list[str], assets: dict | None, kind: dict | None, label_free: dict | None,
          guard_clauses: dict | None, training: dict | None) -> dict:
    """The fields a version 4 report adds (each only when it applies), `features` and `qualifiers` included."""
    fields: dict[str, Any] = {"features": list(features_)}
    for key, value in ((ASSETS, assets), (KIND, kind), ("label_free", label_free), (GUARDS, guard_clauses),
                       (TRAINING, training)):
        if value is not None:
            fields[key] = value
    if label_free is not None:
        fields["label_policy"] = "none"
    fields["qualifiers"] = qualifiers(fields)
    return fields


def guard_headline(report: dict) -> str:
    """The first line of a guard project's report (`status` is PASS, NOT_PASSED or CRASHED, rendered from the report's
    own clause records)."""
    status = report["status"]
    if status == "PASS":
        rows = report[GUARDS]["clauses"]
        sup = rows[0]
        if len(rows) == 1:                       # a clustered pack that requires no guard: one superiority clause
            return (f"# PASS: the new model beats the base model by more than {sup['margin'] * 100:g} points on "
                    f"{sup['scorer']}.")
        guards_text = " and by more than ".join(f"{r['margin'] * 100:g} points on {r['scorer']}" for r in rows[1:])
        return texts.GUARD_HEADLINE_PASS.format(sup=f"{sup['margin'] * 100:g} points", sup_metric=sup["scorer"],
                                                guards=guards_text)
    return texts.GUARD_HEADLINE_NOT_PASSED if status == guards.NOT_PASSED else texts.GUARD_HEADLINE_CRASHED


def clause_lines(report: dict) -> list[str]:
    """The `## Clauses` section of a guard project's report: one line per clause (design 05 §18.13.4), then the plan."""
    g = report[GUARDS]
    lines = ["", "## Clauses"]
    for c in g["clauses"]:
        status = texts.GUARD_CLAUSE_STATUS.get(c["status"]) or (
            f"INCONCLUSIVE (the sample cannot decide; planned power {c['planned_power']:.2f}, achieved "
            f"{c['achieved_power']})")
        lines.append(f"- {c['name']} ({c['role']}, {c['scorer']}, {c['unit']}): {status}; effect {_r(c['effect'])}, "
                     f"interval {_r(c['ci_lower'])} to {_r(c['ci_upper'])} at the one-sided level {c['alpha']:g} "
                     f"({c['n_clusters']} clusters{_effective(c)}), margin {c['margin']}, planned power {_r(c['planned_power'])}, "
                     f"achieved power {_r(c['achieved_power'])}, planning SD {_r(c['planning_sd'])}{_sd_source(c)}, observed SD "
                     f"{_r(c['observed_sd'])}, design effect {_r(c['design_effect'])}"
                     + (f", resolution {c['resolution']:g}" if "resolution" in c else
                        ", continuous" if c.get("continuous") else ""))
    lines.append(f"- cluster key: {g['cluster_key']}; at least {g['min_clusters']} clusters are required")
    if g.get("accepted_inconclusive"):
        lines.append("- the person accepted a set too small for the registered power; the test was expected to be "
                     "inconclusive")
    lines.append(f"- {texts.planning_sentence(g['planning'])}")
    return lines


def _r(x: Any) -> Any:
    return round(x, 4) if isinstance(x, float) else x


def render_sections(report: dict) -> list[str]:
    """The markdown the version 4 fields add, each section only when its field is present."""
    lines: list[str] = []
    a = report.get(ASSETS)
    if a is not None:
        lines += ["", "## Generator assets", f"- {a['text']}", f"- environment: {a['environment_sha256']}"]
        for r in a["assets"]:
            lines.append(f"- {r['name']} ({r.get('kind')}): manifest {r['manifest_sha256']}, licence {r.get('licence')}, "
                         f"provenance {r.get('provenance')}, independence {r.get('independence')}, "
                         f"{'user added' if r.get('user_added') else 'locked by root'}")
    k = report.get(KIND)
    if k is not None:
        lines += ["", "## Sampler kind", f"- kind: {k['kind']} ({k['determinism']}), schema {k['sampler_schema_sha256']}",
                  f"- samples per item: {k['samples_per_item']}"]
    if report.get("label_free") is not None:
        lf = report["label_free"]
        lines += ["", "## Label-free items", "- label_policy: none", f"- {lf['allowed_by']}",
                  f"- {texts.label_free_sentence(lf['statement'])}"]
    if report.get(GUARDS) is not None:
        lines += clause_lines(report)
    td = report.get(TRAINING)
    if td is not None:
        ov = td["overlap"]
        lines += ["", "## Training data by reference",
                  f"- manifest: {td['manifest_sha256']} ({td['n_files']} files, {td['size']} bytes), stated by the user",
                  f"- overlap check on {ov['key']}: {ov['n_overlap']} of {ov['n_checked']} sealed inputs",
                  f"- items public: {'yes' if td['items_public'] else 'no'}",
                  f"- released input hashes tracked: {len(td['released_input_hashes'])}"]
    return lines
