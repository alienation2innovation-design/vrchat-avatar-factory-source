"""Deterministic cage-level skin weights (pure math, no bpy).

Weights are authored per cage vertex from its grid position and body
region, then interpolated through Catmull-Clark subdivision exactly
like positions — giving smooth joint blends without Blender's
non-authoritative automatic weights. Invariants (unit-tested and
re-checked in the built scene): weights sum to 1, are non-negative,
reference only existing v2 bones, and use at most MAX_INFLUENCES per
vertex. Finger bones are intentionally unweighted in M1A (mitt hands);
toe bones ARE weighted (the cage has toe geometry).
"""

from __future__ import annotations

from builder.v2.cage import PART_PRIORITY

MAX_INFLUENCES = 4
WEIGHT_EPSILON = 1e-6


def _primary_part(parts: set[str]) -> str:
    for part in PART_PRIORITY:
        if part in parts:
            return part
    raise ValueError(f"vertex with unknown parts {sorted(parts)}")


def _side_suffix(gx: int) -> str:
    return ".L" if gx > 0 else ".R"


def cage_vertex_weights(grid: tuple[int, int, int], parts: set[str]) -> dict[str, float]:
    """Bone->weight dict for one cage vertex. Sums to exactly 1."""
    gx, gy, gz = grid
    part = _primary_part(parts)

    if part == "torso":
        if gz == 5:
            if gx == 0:
                return {"Hips": 0.70, "UpperLeg.L": 0.15, "UpperLeg.R": 0.15}
            side = _side_suffix(gx)
            return {"Hips": 0.5, "UpperLeg" + side: 0.5}
        if gz == 6:
            return {"Hips": 1.0}
        if gz == 7:
            return {"Spine": 0.6, "Hips": 0.4}
        if gz == 8:
            return {"Chest": 0.7, "Spine": 0.3}
        if gz == 9:
            if abs(gx) == 2 and "arms" in parts:
                side = _side_suffix(gx)
                return {"UpperChest": 0.45, "Shoulder" + side: 0.30, "UpperArm" + side: 0.25}
            return {"UpperChest": 0.75, "Chest": 0.25}
        if gz == 10:
            if abs(gx) == 2:
                side = _side_suffix(gx)
                return {"UpperChest": 0.40, "Shoulder" + side: 0.35, "UpperArm" + side: 0.25}
            return {"Neck": 0.5, "UpperChest": 0.5}
        if gz == 11:
            return {"Head": 0.55, "Neck": 0.45}
        raise ValueError(f"torso weight rule missing plane {gz}")

    if part == "legs":
        side = _side_suffix(gx)
        table = {
            1: {"LowerLeg" + side: 0.5, "Foot" + side: 0.5},
            2: {"LowerLeg" + side: 1.0},
            3: {"LowerLeg" + side: 0.5, "UpperLeg" + side: 0.5},
            4: {"UpperLeg" + side: 1.0},
        }
        return table[gz]

    if part in ("arms", "hands"):
        side = _side_suffix(gx)
        table = {
            3: {"UpperArm" + side: 0.85, "Shoulder" + side: 0.15},
            4: {"UpperArm" + side: 0.5, "LowerArm" + side: 0.5},
            5: {"LowerArm" + side: 1.0},
            6: {"LowerArm" + side: 0.5, "Hand" + side: 0.5},
            7: {"Hand" + side: 1.0},
        }
        return table[abs(gx)]

    if part == "head":
        return {"Head": 1.0}

    if part == "feet":
        side = _side_suffix(gx)
        if gz == 1:  # toe-top edge verts (gy == -1)
            return {"Toe" + side: 0.8, "Foot" + side: 0.2}
        table = {
            1: {"Foot" + side: 1.0},
            0: {"Foot" + side: 0.75, "Toe" + side: 0.25},
            -1: {"Toe" + side: 0.85, "Foot" + side: 0.15},
        }
        return table[gy]

    raise ValueError(f"no weight rule for part {part!r}")  # pragma: no cover


def cage_weights(grid_verts: list, vert_parts: list) -> list[dict[str, float]]:
    return [
        cage_vertex_weights(grid, parts)
        for grid, parts in zip(grid_verts, vert_parts)
    ]


def finalize_weights(weight_dicts: list[dict[str, float]]) -> list[dict[str, float]]:
    """Post-subdivision cleanup: drop dust, cap influences, renormalize.

    Deterministic: influence capping keeps the top-MAX_INFLUENCES
    entries ordered by (weight desc, bone name asc).
    """
    result = []
    for weights in weight_dicts:
        entries = [(w, name) for name, w in weights.items() if w > WEIGHT_EPSILON]
        entries.sort(key=lambda item: (-item[0], item[1]))
        if len(entries) > MAX_INFLUENCES:
            # Cap by whole tie-groups: a group of equal weights is kept
            # only if it fits entirely. Dropping half of a tied L/R pair
            # would break mirror symmetry, so ties never straddle the cap.
            kept: list[tuple[float, float]] = []
            index = 0
            while index < len(entries):
                group_end = index
                while (
                    group_end < len(entries)
                    and abs(entries[group_end][0] - entries[index][0]) <= 1e-12
                ):
                    group_end += 1
                group = entries[index:group_end]
                if len(kept) + len(group) > MAX_INFLUENCES:
                    break
                kept.extend(group)
                index = group_end
            if not kept:
                raise ValueError(
                    "cannot cap influences without breaking a weight tie; "
                    "weight rules produced an unresolvable tie group"
                )
            entries = kept
        total = sum(w for w, _ in entries)
        if total <= 0.0:
            raise ValueError("vertex lost all skin weights during finalize")
        result.append({name: w / total for w, name in entries})
    return result
