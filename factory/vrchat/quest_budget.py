"""Quest performance budgets WITH their citation attached.

WHY THIS EXISTS. Official mobile limits and this project's Quest build
target lived as bare numbers in `factory/motion/gates.py` (the
`quest_good_budget` gate's `10000` / `1` / `1` / `90`). The rules
snapshot already carries those values as cited rows. This module is
the consumer that refuses to hand a caller a ceiling without the URL,
retrieval date, confidence class and snapshot binding that make the
ceiling falsifiable.

WHAT IT DOES NOT DO. It does not invent rows the snapshot does not
contain. Mobile material and texture budgets are still folklore in the
docs and in the gate; they are ABSENT here until a Lead-authored
snapshot cites them. It also never reports an ENGINEERING_POLICY or
DERIVED row as a published VRChat limit -- `compliance_claim` says so
by name.

TARGETS

  commercial   this project's Quest Good shipping target (triangles
               from `policy.quest.commercial_target.triangles`, bones
               and skinned meshes from the OFFICIAL Good ladder).
  visibility   the largest triangle count a default mobile viewer will
               still render (`mobile.design_target.triangles`, DERIVED).
  rank         one published mobile rank ladder for the metrics the
               snapshot actually carries.
"""
from __future__ import annotations

from typing import Any

from factory.vrchat import rules as R

PASS = "PASS"
FAIL = "FAIL"

#: Metrics a Quest budget pack may carry when the snapshot has them.
KNOWN_METRICS = ("triangles", "bones", "skinned_meshes", "materials")

#: Official mobile rank names the snapshot may define a ladder for.
RANKS = ("excellent", "good", "medium", "poor", "very_poor")

#: A rank at or below which a default mobile viewer renders nothing.
#: Poor is a published rank and a real number; it is not a build target.
UNUSABLE_BUILD_RANKS = frozenset({"poor", "very_poor"})

#: What the commercial Quest target cites, metric by metric. Triangles
#: come from ENGINEERING_POLICY (stricter than the visibility floor);
#: bones and skinned meshes come from the OFFICIAL Good ladder. Materials
#: are deliberately omitted -- inventing them would be folklore.
COMMERCIAL_RULES = {
    "triangles": "policy.quest.commercial_target.triangles",
    "bones": "mobile.bones.good",
    "skinned_meshes": "mobile.skinned_meshes.good",
}

#: Visibility is a conclusion about triangles. Other metrics are only
#: included when the snapshot has a Medium (or better) official row;
#: inventing Medium skinned-mesh limits that were never authored is
#: refused by absence rather than by a guessed number.
VISIBILITY_RULES = {
    "triangles": "mobile.design_target.triangles",
    "bones": "mobile.bones.medium",
}


class QuestBudgetError(R.RulesError):
    """A Quest budget that cannot be cited or evaluated honestly."""


def _absent(metric: str, rank: str | None = None) -> str:
    if rank is None:
        return (f"no rule mobile.{metric}.* (or policy equivalent) in "
                f"this snapshot; inventing a ceiling would be folklore")
    return (f"no rule mobile.{metric}.{rank} in this snapshot; "
            f"inventing a ceiling would be folklore")


def _pack(snapshot: R.RulesSnapshot, mapping: dict[str, str],
          *, kind: str, rank: str | None = None) -> dict[str, Any]:
    """Resolve every mapped metric to a `Rule`, and name the absences.

    The pack is a dict, not a dataclass, so a report can JSON-serialise
    the provenance without a custom encoder. Metric values are `Rule`
    objects -- deliberately not numbers.
    """
    out: dict[str, Any] = {
        "kind": kind,
        "rank": rank,
        "rules_binding": R.binding(snapshot),
        "absent_metrics": {},
    }
    for metric in KNOWN_METRICS:
        rule_id = mapping.get(metric)
        if rule_id is None:
            out["absent_metrics"][metric] = _absent(metric, rank)
            continue
        try:
            out[metric] = R.rule(snapshot, rule_id)
        except R.RulesError:
            out["absent_metrics"][metric] = (
                f"snapshot defines no rule {rule_id!r}")
    return out


def commercial_target(snapshot: R.RulesSnapshot) -> dict[str, Any]:
    """This project's Quest Good shipping target, cited.

    Triangles are ENGINEERING_POLICY. Bones and skinned meshes are the
    OFFICIAL mobile Good ceilings. Materials are absent until cited.
    """
    return _pack(snapshot, COMMERCIAL_RULES, kind="commercial",
                 rank="good")


def commercial_target_at(repo_root) -> dict[str, Any]:
    """`commercial_target` against the newest snapshot on disk."""
    return commercial_target(R.latest(repo_root))


def visibility_ceiling(snapshot: R.RulesSnapshot) -> dict[str, Any]:
    """The largest triangle count a default mobile viewer still sees.

    DERIVED, not OFFICIAL -- see `mobile.design_target.triangles`.
    """
    return _pack(snapshot, VISIBILITY_RULES, kind="visibility",
                 rank="medium")


def rank_budget(snapshot: R.RulesSnapshot, rank: str) -> dict[str, Any]:
    """One published mobile rank, for every metric the snapshot has."""
    rank = str(rank).strip().lower()
    if rank not in RANKS:
        raise QuestBudgetError(
            f"unknown mobile rank {rank!r}; known ranks are "
            f"{list(RANKS)}", None)
    mapping = {metric: f"mobile.{metric}.{rank}"
               for metric in ("triangles", "bones", "skinned_meshes")}
    return _pack(snapshot, mapping, kind="rank", rank=rank)


def compliance_claim(pack: dict[str, Any]) -> dict[str, Any]:
    """May this pack be reported as a published VRChat limit?

    Only when every present metric is OFFICIAL. One ENGINEERING_POLICY
    or DERIVED row in the pack makes the whole claim non-citable -- a
    report that mixed classes would launder our target as their rule.
    """
    present = [pack[m] for m in KNOWN_METRICS if m in pack]
    if not present:
        return {
            "citable_as_vrchat_limit": False,
            "why_not": "pack cites no metrics",
            "confidences": [],
        }
    confidences = sorted({r.confidence for r in present})
    if confidences == ["OFFICIAL"]:
        return {
            "citable_as_vrchat_limit": True,
            "why_not": None,
            "confidences": confidences,
        }
    return {
        "citable_as_vrchat_limit": False,
        "why_not": (
            f"pack includes non-OFFICIAL confidence(s) "
            f"{confidences}; only OFFICIAL rows may be reported as a "
            f"published VRChat limit"),
        "confidences": confidences,
    }


def assert_usable_build_target(pack: dict[str, Any]) -> None:
    """Refuse ranks a default mobile viewer will not render."""
    rank = pack.get("rank")
    if rank in UNUSABLE_BUILD_RANKS:
        raise QuestBudgetError(
            f"mobile rank {rank!r} is not a usable build target: a "
            f"default-configured mobile viewer does not render avatars "
            f"ranked Poor or Very Poor (see "
            f"mobile.min_displayed_rank.default). Prefer the commercial "
            f"target (Good) or the visibility ceiling (Medium).",
            None)


def limits_dict(pack: dict[str, Any]) -> dict[str, Any]:
    """Numeric ceilings PLUS the citations they came from.

    A helper that returned only `{metric: max}` would be a bare-number
    factory wearing a function name. The citations travel with the
    values, and so does the snapshot binding.
    """
    values = {}
    citations = {}
    for metric in KNOWN_METRICS:
        rule = pack.get(metric)
        if rule is None:
            continue
        if not rule.is_bound or rule.unbounded:
            raise QuestBudgetError(
                f"{rule.rule_id} is not a finite bound; a Quest budget "
                f"pack cannot expose it as a numeric ceiling", None)
        values[metric] = rule.maximum
        citations[metric] = rule.provenance()
    return {
        "values": values,
        "citations": citations,
        "rules_binding": dict(pack["rules_binding"]),
        "kind": pack.get("kind"),
        "rank": pack.get("rank"),
        "absent_metrics": dict(pack.get("absent_metrics") or {}),
    }


def evaluate(pack: dict[str, Any], measured: dict[str, Any]) -> dict[str, Any]:
    """Compare measured counts to a cited pack. Fail closed.

    Every key in `measured` must be a metric the pack cites. Every
    metric the pack cites must be present in `measured`. Asking about
    an absent metric (materials, today) is a hard error, not a skip --
    a skip would look like a pass.
    """
    if not isinstance(measured, dict) or not measured:
        raise QuestBudgetError(
            "evaluate requires a non-empty dict of measured counts",
            None)

    cited = {m: pack[m] for m in KNOWN_METRICS if m in pack}
    asked = set(measured)
    unknown = sorted(asked - set(cited))
    if unknown:
        raise QuestBudgetError(
            f"measured metrics {unknown} have no cited ceiling in this "
            f"pack (absent: {sorted((pack.get('absent_metrics') or {}))}); "
            f"refusing to score folklore", None)
    missing = sorted(set(cited) - asked)
    if missing:
        raise QuestBudgetError(
            f"measured counts missing required cited metrics {missing}",
            None)

    checks = {}
    failed = []
    for metric, rule in cited.items():
        if not rule.is_bound:
            raise QuestBudgetError(
                f"{rule.rule_id} is not a bound; cannot evaluate a "
                f"budget against it", None)
        if rule.unbounded:
            raise QuestBudgetError(
                f"{rule.rule_id} is unbounded; a Quest build target "
                f"must be a finite ceiling", None)
        try:
            value = float(measured[metric])
        except (TypeError, ValueError) as exc:
            raise QuestBudgetError(
                f"measured {metric}={measured[metric]!r} is not a "
                f"number", None) from exc
        limit = float(rule.maximum)
        status = PASS if value <= limit else FAIL
        if status == FAIL:
            failed.append(metric)
        checks[metric] = {
            "status": status,
            "measured": value,
            "limit": limit,
            "unit": rule.value.get("unit"),
            "rule_id": rule.rule_id,
            "confidence": rule.confidence,
            "source_url": rule.source_url,
            "retrieved_utc": rule.retrieved_utc,
            "citable": rule.citable,
        }

    return {
        "status": FAIL if failed else PASS,
        "failed": failed,
        "checks": checks,
        "rules_binding": dict(pack["rules_binding"]),
        "kind": pack.get("kind"),
        "rank": pack.get("rank"),
        "compliance_claim": compliance_claim(pack),
    }
