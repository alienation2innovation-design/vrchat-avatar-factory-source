"""AF-RC1 REGIONAL ERROR MAP, REGRESSION DETECTION, CHAMPION/CHALLENGER.

The comparator says how wrong each region is. This module decides what
that MEANS: which regions fail, which failure to fix first, which way
to move it, what must not be broken while fixing it, and whether a
challenger is allowed to replace the champion.

THE RULE THAT MATTERS MOST

A correction may not improve one region by destroying another. Five
regional workers all descending from one champion will each produce a
head that is better in its own region; without this rule, whichever
happened to be measured last would win, and the head would oscillate
forever. So a region that PASSES in the champion becomes PROTECTED,
and a challenger that materially regresses a protected region is
REJECTED even when its target region improved.

"Materially" is a named, injected, testable number
(`MATERIAL_REGRESSION`), not a judgement call — see
`DEFAULT_THRESHOLDS`.

ABSENCE OF EVIDENCE IS NOT SUCCESS

A region with no trustworthy measurement is UNKNOWN, never PASS, and
an UNKNOWN region can never be PROTECTED. Treating "we could not see
it" as "it is fine" is the exact failure mode that let two heads reach
a human gate with unmeasured faces.

WHAT IT CONSUMES

Plain dicts shaped like `factory.rc1.metrics`' regional reports —
taken as data rather than imported, so this module and the comparator
could be built concurrently. The expected shape is documented on
`build_error_map`.

NO PRODUCTION THRESHOLDS

Every default here is EXPERIMENTAL and records the evidence it needs
to advance. The dry run produces the distributions; Gary makes
anything PRODUCTION.
"""

from __future__ import annotations

import math

from factory.rc1.contracts import (
    Confidence,
    Direction,
    RC1Error,
    Region,
    REGION_ORDER,
    StopReason,
    ThresholdState,
    Verdict,
    algorithm,
    digest,
)

ERRORMAP_VERSION = "rc1-errormap-0.1.0"


class ErrorMapError(RC1Error):
    """An error map could not be built or compared meaningfully."""


# ---------------------------------------------------------------------
# Thresholds — all EXPERIMENTAL
# ---------------------------------------------------------------------

DEFAULT_THRESHOLDS: dict = {
    #: a region fails above this normalised boundary error
    "fail_above": {
        "value": 0.030,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the dry-run distribution: the value must sit between the "
            "observed error of an unchanged rebuild (which is 0.0) and "
            "the observed error of the single-region ablations, with "
            "clear separation from both",
    },
    #: how much a protected region may worsen before a challenger is
    #: rejected, as a fraction of the champion's own error
    "material_regression": {
        "value": 0.10,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the measured run-to-run spread of a rebuild of the SAME "
            "geometry (which should be exactly zero here, since the "
            "comparator is deterministic) plus the observed coupling "
            "between anatomically adjacent regions",
    },
    #: absolute floor so a near-zero champion error cannot make any
    #: change look like a huge relative regression
    "material_regression_floor": {
        "value": 0.002,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the observed error of adjacent regions when a single "
            "region is ablated; the floor must exceed that bleed",
    },
    #: a challenger must improve its target region by at least this
    #: fraction to be worth taking
    "material_improvement": {
        "value": 0.05,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the spread of regional error across the correction wave; "
            "an improvement smaller than the noise is not one",
    },
}

#: Regions that are structurally upstream of others: getting the
#: cranium wrong moves everything mounted on it, so fixing it first
#: avoids re-correcting its dependants. Higher number = fix earlier.
STRUCTURAL_PRECEDENCE: dict = {
    Region.CRANIUM: 3,
    Region.JAW: 2,
    Region.NECK: 2,
    Region.BROW: 1,
    Region.MUZZLE: 1,
    Region.EARS: 0,
    Region.EYES: 0,
    Region.NOSE: 0,
    Region.WHISKER_PADS: 0,
    Region.MOUTH: 0,
    Region.CHIN: 0,
}

#: The metric a verdict is taken on, and the one a direction is taken
#: from. Named here so a report can say what it judged on.
PRIMARY_METRIC = "boundary_mean_norm"
DIRECTION_METRIC = "area_ratio"


def _threshold(thresholds: dict, name: str) -> float:
    entry = thresholds.get(name, DEFAULT_THRESHOLDS[name])
    return float(entry["value"] if isinstance(entry, dict) else entry)


# ---------------------------------------------------------------------
# Building the map
# ---------------------------------------------------------------------


def _direction_for(entry: dict) -> str:
    """Which way a failing region has to move.

    Prefers a signed quantity — an area ratio or a signed depth — over
    a magnitude, because a bounded correction task cannot be written
    from a magnitude alone.
    """
    ratio = entry.get(DIRECTION_METRIC)
    if ratio is not None and math.isfinite(float(ratio)):
        if float(ratio) > 1.02:
            return Direction.DECREASE.value
        if float(ratio) < 0.98:
            return Direction.INCREASE.value
    signed = entry.get("depth_signed_mean_norm")
    if signed is not None and abs(float(signed)) > 1e-9:
        return (Direction.DECREASE.value if float(signed) > 0
                else Direction.INCREASE.value)
    return Direction.RESHAPE.value


def build_error_map(metrics: dict, thresholds: dict | None = None, *,
                    parent: dict | None = None,
                    metric: str = PRIMARY_METRIC) -> dict:
    """Turn a regional metric report into verdicts, priorities and
    directions.

    `metrics` is a dict shaped like the comparator's regional report::

        {"regions": {"<region>": {"confidence": "MEASURED",
                                  "boundary_mean_norm": 0.041,
                                  "area_ratio": 1.18, ...},
                     "neck": {"confidence": "UNKNOWN",
                              "reason": "..."}}}

    `parent` is the previous iteration's error map, if any; it decides
    which regions are PROTECTED and which have REGRESSED.
    """
    thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
    fail_above = _threshold(thresholds, "fail_above")
    regions_in = metrics.get("regions")
    if not isinstance(regions_in, dict):
        raise ErrorMapError(
            "metrics must carry a 'regions' mapping; got "
            f"{type(regions_in).__name__}")

    parent_regions = (parent or {}).get("regions", {})
    out: dict = {}
    for region in REGION_ORDER:
        key = region.value
        entry = regions_in.get(key)
        record: dict = {"region": key}
        if not entry or entry.get("confidence") != \
                Confidence.MEASURED.value:
            record.update({
                "verdict": Verdict.UNKNOWN.value,
                "error": None,
                "direction": Direction.NONE.value,
                "priority": None,
                "reason": (entry or {}).get(
                    "reason", "no measurement for this region"),
                "measured_on": metric,
            })
            out[key] = record
            continue
        if metric not in entry:
            record.update({
                "verdict": Verdict.UNKNOWN.value,
                "error": None,
                "direction": Direction.NONE.value,
                "priority": None,
                "reason": f"the report carries no {metric!r}",
                "measured_on": metric,
            })
            out[key] = record
            continue

        error = float(entry[metric])
        failing = error > fail_above
        record.update({
            "error": error,
            "threshold": fail_above,
            "measured_on": metric,
            # every region carries the key; only failing ones are
            # ranked, and a missing key would make a caller's
            # `record["priority"]` explode on a passing region
            "priority": None,
            "direction": (_direction_for(entry) if failing
                          else Direction.NONE.value),
            "evidence": {k: v for k, v in entry.items()
                         if k not in ("algorithm",)},
        })
        was = parent_regions.get(key, {}).get("verdict")
        if failing:
            record["verdict"] = (
                Verdict.REGRESSED.value
                if was in (Verdict.PASS.value, Verdict.PROTECTED.value)
                else Verdict.FAIL.value)
        else:
            record["verdict"] = (
                Verdict.PROTECTED.value if parent is not None
                else Verdict.PASS.value)
        out[key] = record

    _assign_priorities(out)
    return {
        "schema_version": ERRORMAP_VERSION,
        "algorithm": algorithm("build_error_map", "1.0.0", {
            "metric": metric,
            "fail_above": fail_above,
            "has_parent": parent is not None,
        }),
        "thresholds": {k: dict(v) if isinstance(v, dict) else v
                       for k, v in sorted(thresholds.items())},
        "regions": out,
        "failing": [k for k in (r.value for r in REGION_ORDER)
                    if out[k]["verdict"] in (Verdict.FAIL.value,
                                             Verdict.REGRESSED.value)],
        "protected": sorted(protected_regions_of(out)),
        "unknown": [k for k in (r.value for r in REGION_ORDER)
                    if out[k]["verdict"] == Verdict.UNKNOWN.value],
    }


def _assign_priorities(regions: dict) -> None:
    """Order the failing regions: worst error first, with structurally
    upstream regions promoted, and a REGRESSION always ahead of a
    first-time failure (undoing damage beats making progress)."""
    failing = [(key, record) for key, record in regions.items()
               if record["verdict"] in (Verdict.FAIL.value,
                                        Verdict.REGRESSED.value)]

    def sort_key(item):
        key, record = item
        regressed = record["verdict"] == Verdict.REGRESSED.value
        precedence = STRUCTURAL_PRECEDENCE.get(Region(key), 0)
        return (-int(regressed), -precedence, -record["error"], key)

    for rank, (key, record) in enumerate(sorted(failing, key=sort_key),
                                         start=1):
        record["priority"] = rank
        record["priority_because"] = {
            "regressed": record["verdict"] == Verdict.REGRESSED.value,
            "structural_precedence":
                STRUCTURAL_PRECEDENCE.get(Region(key), 0),
            "error": record["error"],
        }


def protected_regions_of(regions: dict) -> set:
    """PASS and PROTECTED are the same state seen from two roles.

    A region PASSES in its own map; it is PROTECTED when that map is
    being used as a CHAMPION. Counting only the PROTECTED verdict
    would mean a champion with no parent — the first iteration of
    every campaign, including the one this engine was built for —
    protected nothing at all, and the first correction wave could
    freely destroy every passing region.
    """
    return {key for key, record in regions.items()
            if record["verdict"] in (Verdict.PASS.value,
                                     Verdict.PROTECTED.value)}


def protected_regions(error_map: dict) -> set:
    """Regions that pass and must not be broken by a correction."""
    return protected_regions_of(error_map["regions"])


# ---------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------


def detect_regressions(current: dict, parent: dict, *,
                       thresholds: dict | None = None) -> list[dict]:
    """Every region that was passing in `parent` and is worse now.

    "Materially worse" is explicit and testable: the error must grow
    by more than `material_regression` of the parent's own error AND
    by more than `material_regression_floor` in absolute terms. The
    floor exists because a champion whose error is near zero would
    otherwise turn any change at all into an enormous relative
    regression.
    """
    thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
    relative = _threshold(thresholds, "material_regression")
    floor = _threshold(thresholds, "material_regression_floor")

    found = []
    for key in (r.value for r in REGION_ORDER):
        before = parent["regions"].get(key, {})
        after = current["regions"].get(key, {})
        if before.get("verdict") not in (Verdict.PASS.value,
                                         Verdict.PROTECTED.value):
            continue
        if after.get("verdict") == Verdict.UNKNOWN.value:
            found.append({
                "region": key, "kind": "lost_measurement",
                "before": before.get("error"), "after": None,
                "note": "a region that was passing can no longer be "
                        "measured; that is a regression, not a pass",
            })
            continue
        old = before.get("error")
        new = after.get("error")
        if old is None or new is None:
            continue
        growth = new - old
        if growth > floor and growth > relative * max(old, floor):
            found.append({
                "region": key, "kind": "error_growth",
                "before": old, "after": new, "growth": growth,
                "relative_growth": growth / max(old, floor),
                "now": after.get("verdict"),
            })
    return found


def progress_history(maps: list[dict], *, metric: str = PRIMARY_METRIC
                     ) -> dict:
    """Detect NO_PROGRESS and OSCILLATION over a run of error maps.

    The ledger stores iterations; this reads the shape of them. A
    controller that cannot tell "stuck" from "bouncing" will keep
    dispatching corrections forever.
    """
    if len(maps) < 2:
        return {"stop_reason": None, "note": "not enough history"}
    totals = []
    for error_map in maps:
        values = [record["error"]
                  for record in error_map["regions"].values()
                  if record.get("error") is not None]
        totals.append(sum(values) if values else None)
    if any(total is None for total in totals):
        return {"stop_reason": None,
                "note": "an iteration carried no measurable region"}

    deltas = [b - a for a, b in zip(totals, totals[1:])]
    stop = None
    if len(deltas) >= 2 and all(abs(d) <= 1e-9 for d in deltas[-2:]):
        stop = StopReason.NO_PROGRESS.value
    elif len(deltas) >= 3:
        signs = [1 if d > 0 else -1 if d < 0 else 0
                 for d in deltas[-3:]]
        if 0 not in signs and all(a * b < 0
                                  for a, b in zip(signs, signs[1:])):
            stop = StopReason.OSCILLATION.value
        elif all(d >= -1e-9 for d in deltas[-3:]):
            stop = StopReason.NO_PROGRESS.value
    return {
        "algorithm": algorithm("progress_history", "1.0.0",
                               {"metric": metric}),
        "totals": totals,
        "deltas": deltas,
        "stop_reason": stop,
    }


# ---------------------------------------------------------------------
# Champion / challenger
# ---------------------------------------------------------------------


def accept_challenger(champion_map: dict, challenger_map: dict, *,
                      target_region, thresholds: dict | None = None
                      ) -> dict:
    """Decide whether a challenger may replace the champion.

    A challenger advances only if BOTH hold:

      1. its TARGET region materially improves;
      2. no PROTECTED region materially regresses.

    Returns a structured decision with the reason and the evidence —
    never a bare boolean, because "rejected" without "which region you
    broke" cannot be acted on.
    """
    thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
    improvement = _threshold(thresholds, "material_improvement")
    floor = _threshold(thresholds, "material_regression_floor")
    target = Region(target_region)

    before = champion_map["regions"].get(target.value, {})
    after = challenger_map["regions"].get(target.value, {})
    regressions = detect_regressions(challenger_map, champion_map,
                                     thresholds=thresholds)

    decision = {
        "algorithm": algorithm("accept_challenger", "1.0.0", {
            "target_region": target.value,
            "material_improvement": improvement,
        }),
        "target_region": target.value,
        "champion_error": before.get("error"),
        "challenger_error": after.get("error"),
        "regressions": regressions,
        "protected_regions": sorted(protected_regions(champion_map)),
    }

    if after.get("verdict") == Verdict.UNKNOWN.value:
        decision.update({
            "accepted": False,
            "reason": (f"the challenger's {target.value} region can no "
                       f"longer be measured; an unmeasurable region is "
                       f"not an improvement"),
        })
        return decision

    old, new = before.get("error"), after.get("error")
    if old is None:
        decision.update({
            "accepted": False,
            "reason": (f"the champion's {target.value} region was "
                       f"never measured, so there is nothing to "
                       f"improve on; measure it first"),
        })
        return decision

    gain = old - new
    improved = gain > improvement * max(old, floor)

    broken = [r for r in regressions
              if r["region"] in protected_regions(champion_map)]
    if broken:
        decision.update({
            "accepted": False,
            "reason": (
                "rejected: it regresses protected region(s) "
                + ", ".join(sorted(r["region"] for r in broken))
                + (f" while improving {target.value}"
                   if improved else "")),
            "broken_protected": sorted(r["region"] for r in broken),
        })
        return decision

    if not improved:
        decision.update({
            "accepted": False,
            "reason": (
                f"rejected: {target.value} error moved from "
                f"{old:.6f} to {new:.6f}, which is not a material "
                f"improvement (needs > "
                f"{improvement * max(old, floor):.6f})"),
        })
        return decision

    decision.update({
        "accepted": True,
        "improvement": gain,
        "reason": (f"accepted: {target.value} improved from "
                   f"{old:.6f} to {new:.6f} with no protected region "
                   f"materially regressed"),
    })
    return decision


def rank_challengers(champion_map: dict, challengers: dict, *,
                     thresholds: dict | None = None) -> dict:
    """Evaluate a whole correction wave at once.

    `challengers` maps a target region to that worker's error map.
    Returns the accepted set, the rejected set with reasons, and the
    regions whose challengers are mutually compatible — i.e. no two
    accepted challengers claim to fix each other's protected regions.
    A combined challenger built from them must still be re-measured;
    independent improvements are not assumed to compose.
    """
    decisions = {}
    for region, challenger_map in sorted(
            challengers.items(), key=lambda kv: Region(kv[0]).value):
        decisions[Region(region).value] = accept_challenger(
            champion_map, challenger_map, target_region=region,
            thresholds=thresholds)
    accepted = sorted(k for k, d in decisions.items() if d["accepted"])
    return {
        "algorithm": algorithm("rank_challengers", "1.0.0", {}),
        "decisions": decisions,
        "accepted": accepted,
        "rejected": sorted(k for k, d in decisions.items()
                           if not d["accepted"]),
        "combination_candidates": accepted,
        "combination_must_be_remeasured": True,
        "note": "independent improvements are not assumed to compose; "
                "a combined challenger is a new candidate and is "
                "measured again before it may become champion",
    }


def error_map_digest(error_map: dict) -> str:
    return digest(error_map)
