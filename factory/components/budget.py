"""The 70,000 as controlled TARGETS, not twelve irreversible guesses.

Area, curvature and silhouette produce an initial allocation. None of
them proves a region will LOOK sufficient at its number -- only Gary
does, and only after he sees it. So a target is revisable by `transfer`,
which moves triangles between regions, always preserves the total, and
requires BOTH a verified board-evidence manifest and a verified
measured-fact envelope. The CEILING is not revisable by anything here.

WHAT transfer PROVES AND WHAT IT DOES NOT. It proves arithmetic and
provenance: the source holds enough, the sum is unchanged, the
comparison images exist and went through matching cameras, and the
number behind the move was measured by a named instrument on this
candidate in this operation. It proves NOTHING about whether Gary saw
those images or agreed with them. Final budget acceptability is part of
his whole-character review.

TWO CLOSED ROUTES, which exist only to raise. Additive budgeting into
whatever is left over -- the existing body is 69,686 triangles and the
remaining 314 is not a budget for a garment. And one global decimation
ratio, closed by Gary's standing ruling in
builds/_work/lord-z-showcase/GLOBAL-DECIMATION-CLOSED.json.
"""
from __future__ import annotations

import math

CEILING = 70000

#: Exactly the three facts the master-region inventory measures.
#: Deformation demand is NOT measured in Phase 1 and is not a term here;
#: if it is ever wanted it is measured first and the formula changes
#: then, rather than the formula claiming an input nothing produced.
ALLOCATION_INPUTS = ("surface_area_m2", "mean_abs_curvature",
                     "silhouette_share")

#: Relative weight of each measured input. Silhouette carries the most
#: because a wrong silhouette is the defect a viewer sees first.
INPUT_WEIGHTS = {"surface_area_m2": 0.30, "mean_abs_curvature": 0.25,
                 "silhouette_share": 0.45}

#: No region may fall below this, whatever the arithmetic says. A region
#: with a hundred triangles is not a cheap region; it is a hole.
MINIMUM_PER_REGION = 300

#: A transfer names both, and both are VERIFIED, not described.
TRANSFER_EVIDENCE = ("board_evidence", "measured_fact")

#: Gary, 2026-09-18. The master is one continuous closed surface. Upper
#: garments, trousers and accessories are VISUAL AND SEMANTIC FEATURES
#: embedded in it, not independently measurable source shells. They are
#: therefore not allocation owners -- and they are not discarded either.
#: Each is a MANDATORY APPEARANCE OBLIGATION carried by the geometric
#: region whose surface actually reproduces it.
EMBEDDED_FEATURES = {
    "upper-garments": {
        "reproduced_by": ("torso-back-pelvis", "neck-shoulders",
                          "upper-arms-elbows"),
        "surfaces": ("vest", "shoulder-drape", "leaf-back-motif"),
    },
    "trousers-sash-panels": {
        "reproduced_by": ("thighs-knees", "torso-back-pelvis",
                          "lower-legs-ankles-feet"),
        "surfaces": ("trousers", "sash", "side-panels"),
    },
    "accessories": {
        "reproduced_by": ("forearms-wrists", "neck-shoulders",
                          "head-face-ears", "lower-legs-ankles-feet"),
        "surfaces": ("forearm-cuffs", "armbands", "jewellery", "ankle-bands"),
    },
}

FEATURE_STATUS = "MANDATORY_APPEARANCE_OBLIGATION"
FEATURE_REASON = "FUSED_SOURCE_HAS_NO_GARMENT_BOUNDARY"


class BudgetError(ValueError):
    """An allocation or transfer this module refuses."""


def _normalised(inventory):
    """Each input scaled to its own maximum, so the weights mean what
    they say rather than being dominated by whichever unit is largest."""
    peaks = {}
    for name in ALLOCATION_INPUTS:
        values = []
        for component_id, row in inventory.items():
            if name not in row:
                raise BudgetError(
                    f"region {component_id!r} carries no {name!r}; "
                    f"allocate reads exactly {list(ALLOCATION_INPUTS)} and "
                    f"refuses to guess a missing one")
            values.append(float(row[name]))
        peaks[name] = max(values) or 1.0
    scores = {}
    for component_id, row in inventory.items():
        scores[component_id] = sum(
            INPUT_WEIGHTS[name] * (float(row[name]) / peaks[name])
            for name in ALLOCATION_INPUTS)
    return scores


def allocate(inventory, ceiling=CEILING) -> dict:
    """An initial per-region target. Revisable; the ceiling is not."""
    if not inventory:
        raise BudgetError("an allocation over no regions is not an allocation")
    scores = _normalised(inventory)
    total_score = sum(scores.values()) or 1.0
    floor_total = MINIMUM_PER_REGION * len(inventory)
    if floor_total > ceiling:
        raise BudgetError(
            f"{len(inventory)} regions at a {MINIMUM_PER_REGION}-triangle "
            f"floor need {floor_total}, which is over the {ceiling} ceiling")
    spare = ceiling - floor_total
    allocation = {}
    for component_id, score in scores.items():
        share = spare * (score / total_score)
        allocation[component_id] = MINIMUM_PER_REGION + int(math.floor(share))
    return dict(sorted(allocation.items()))


def refusals(allocation, ceiling=CEILING) -> list:
    """Every reason this allocation is not usable, or []."""
    problems = []
    total = sum(int(v) for v in allocation.values())
    if total > ceiling:
        problems.append(
            f"the allocation totals {total}, over the ratified "
            f"{ceiling:,} triangle ceiling")
    for component_id, value in allocation.items():
        if int(value) <= 0:
            problems.append(
                f"region {component_id!r} is allocated {value}, which is a "
                f"hole rather than a cheap region")
    return problems


def transfer(allocation, *, frm, to, triangles, board_evidence,
             measured_fact, reason, repo_root, operation_id,
             candidate_sha256) -> dict:
    """Move triangles between regions. Total preserved, ceiling untouched.

    Both envelopes are VERIFIED here, by the modules that read bytes. A
    string describing a board is the caller marking its own homework and
    is refused.
    """
    from factory.qa import boardevidence
    from factory.qa import measuredfacts

    triangles = int(triangles)
    if triangles <= 0:
        raise BudgetError("a transfer moves a positive number of triangles")
    if frm not in allocation or to not in allocation:
        raise BudgetError(f"transfer names {frm!r} -> {to!r}; the allocation "
                          f"holds {sorted(allocation)}")
    if frm == to:
        raise BudgetError("a transfer between one region and itself is a no-op")
    if not str(reason or "").strip():
        raise BudgetError(
            "a transfer records WHY; an unexplained move cannot be reviewed")
    if allocation[frm] - triangles < MINIMUM_PER_REGION:
        raise BudgetError(
            f"{frm!r} holds {allocation[frm]} and cannot give {triangles} "
            f"without falling below the {MINIMUM_PER_REGION} floor")

    problems = measuredfacts.verify(
        measured_fact, repo_root=repo_root, operation_id=operation_id,
        candidate_sha256=candidate_sha256)
    if problems:
        raise BudgetError(
            "the measured fact behind this transfer does not verify: "
            + "; ".join(problems))
    board_problems = boardevidence.verify(
        [], board_evidence, repo_root=repo_root, operation_id=operation_id,
        candidate_sha256=candidate_sha256)
    if board_problems:
        raise BudgetError(
            "the board evidence behind this transfer does not verify: "
            + "; ".join(board_problems))

    moved = dict(allocation)
    moved[frm] -= triangles
    moved[to] += triangles
    if sum(moved.values()) != sum(allocation.values()):
        raise BudgetError("a transfer must preserve the total exactly")
    return moved


def transfer_record(allocation, *, frm, to, triangles, reason,
                    **kwargs) -> dict:
    """The durable row. It proves arithmetic and provenance, not consent."""
    moved = transfer(allocation, frm=frm, to=to, triangles=triangles,
                     reason=reason, **kwargs)
    return {
        "schema": "af-budget-transfer/1",
        "from": frm, "to": to, "triangles": int(triangles),
        "reason": str(reason),
        "total_before": sum(allocation.values()),
        "total_after": sum(moved.values()),
        "ceiling": CEILING,
        "allocation_after": moved,
        "approves": "NOTHING",
        "visual_sufficiency": "UNDECIDED_UNTIL_GARYS_REVIEW",
        "what_this_proves": ("the arithmetic and the provenance: the images "
                             "exist and share a camera, and the number was "
                             "measured by a named instrument on this "
                             "candidate in this operation"),
        "what_this_does_not_prove": ("that Gary saw those images, or that he "
                                     "agreed with the move"),
    }


def allocate_additively(*, existing, ceiling=CEILING):
    """CLOSED ROUTE. Exists only to raise."""
    raise BudgetError(
        f"additive budgeting is closed: the existing body is {existing:,} "
        f"triangles and the remaining {ceiling - existing} is not a budget "
        f"for a garment. The whole {ceiling:,} is re-measured and "
        f"reallocated, never added to.")


def allocate_by_global_ratio(*, total, ceiling=CEILING):
    """CLOSED ROUTE. Exists only to raise."""
    raise BudgetError(
        f"a single global decimation ratio ({ceiling}/{total:,}) is closed "
        f"by Gary's standing ruling in GLOBAL-DECIMATION-CLOSED.json: one "
        f"global modifier cannot allocate Lord Z's geometry correctly.")


def feature_ownership(allocation) -> list:
    """Map every embedded feature to the regions that must reproduce it.

    A vest fused into the torso is budgeted INSIDE the torso surface and
    keeps an explicit vest appearance requirement. No triangle count is
    fabricated for it, because none was measured.
    """
    rows = []
    for feature, spec in sorted(EMBEDDED_FEATURES.items()):
        owners = [r for r in spec["reproduced_by"] if r in allocation]
        rows.append({
            "feature": feature,
            "status": FEATURE_STATUS,
            "independent_source_geometry": False,
            "reason": FEATURE_REASON,
            "source_triangles": None,
            "why_no_source_triangles": (
                "none were measured: the feature has no independent shell "
                "in the master, and fabricating a count would invent the "
                "measurement this whole phase exists to avoid"),
            "geometric_allocation_owners": owners,
            "owner_triangles": {r: int(allocation[r]) for r in owners},
            "surfaces_that_must_be_reproduced": list(spec["surfaces"]),
            "separate_shell": "NOT_JUSTIFIED_BY_ANY_MEASUREMENT_YET",
            "when_a_separate_shell_becomes_justified": (
                "only where visible silhouette, actual depth, motion or "
                "deformation requires one, measured in Phase 2"),
        })
    return rows


def document(allocation, ceiling=CEILING, *, inventory=None,
             operation_id=None) -> dict:
    """The contract body, with the arithmetic shown per region."""
    problems = refusals(allocation, ceiling)
    if problems:
        raise BudgetError("; ".join(problems))
    scores = _normalised(inventory) if inventory else {}
    rows = []
    for component_id, value in sorted(allocation.items()):
        row = {"component_id": component_id, "triangles": int(value)}
        if inventory and component_id in inventory:
            source = inventory[component_id]
            row["measured"] = {name: source[name]
                               for name in ALLOCATION_INPUTS
                               if name in source}
            row["weighted_score"] = round(scores.get(component_id, 0.0), 6)
        rows.append(row)
    return {
        "schema": "af-avatar-component-budget/1",
        "avatar_id": "lord-z",
        "operation_id": operation_id,
        "ceiling": ceiling,
        "ceiling_source": ("contracts/components/lord-z/assembly.json "
                           "budgets.triangles; contracts/vrchat/"
                           "rules-2026-09-03.json pc.triangles.good"),
        "total": sum(int(v) for v in allocation.values()),
        "allocation_inputs": list(ALLOCATION_INPUTS),
        "input_weights": dict(INPUT_WEIGHTS),
        "minimum_per_region": MINIMUM_PER_REGION,
        "rows": rows,
        "geometric_allocation_owners": sorted(allocation),
        "embedded_visual_features": feature_ownership(allocation),
        "three_kinds_this_document_distinguishes": {
            "geometric allocation owner": (
                "a region with measured source geometry that carries a "
                "triangle target"),
            "embedded visual feature": (
                "a mandatory appearance obligation with NO independent "
                "source geometry, budgeted inside the region whose surface "
                "reproduces it"),
            "genuinely separate shell": (
                "none yet. One is created only where later measurement "
                "shows silhouette, depth, motion or deformation requires "
                "it"),
        },
        "targets_are_revisable": True,
        "ceiling_is_revisable": False,
        "how_to_revise": ("factory.components.budget.transfer moves "
                          "triangles between regions. It preserves the "
                          "total exactly, cannot touch the ceiling, and "
                          "requires a VERIFIED board-evidence manifest and "
                          "a VERIFIED measured-fact envelope plus a "
                          "recorded reason. A prose description of a board "
                          "is refused."),
        "closed_routes": [
            "allocate_additively -- the leftover after the existing body is "
            "not a budget",
            "allocate_by_global_ratio -- one global modifier cannot "
            "allocate this geometry correctly",
        ],
        "approves": "NOTHING.",
        "visual_sufficiency": "UNDECIDED_UNTIL_GARYS_REVIEW",
    }
