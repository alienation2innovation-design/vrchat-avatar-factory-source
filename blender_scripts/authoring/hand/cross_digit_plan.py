"""The cross-digit weight repair RULE, with no Blender in it.

`no_cross_digit_weights`: a vertex OWNED by a digit (its dominant group
is a digit bone) may not carry `floor` (0.05) or more of ANOTHER digit's
weight, per bone, on the same hand. This module says which groups to
delete from which vertices and what the survivors are scaled by; the
stage `hr_weights.py` applies it to a mesh and proves nothing else moved.

Deleting and renormalising (rather than crediting the removed mass to the
palm) keeps every touched vertex's dominant group where it was, so the
repair cannot pass the gate by demoting a digit vertex to a palm vertex.
"""
from __future__ import annotations

WEIGHT_FLOOR = 0.05


def plan_vertex(raw, own, bone_digit, bone_side, floor=WEIGHT_FLOOR):
    """One vertex. `raw` is {group: raw weight}; `own` is (side, digit).

    Returns None when the vertex is clean, else
    {"drop": [groups], "scale": survivors' multiplier, "dominant": group}.
    """
    total = sum(raw.values())
    if total <= 0.0:
        return None
    drop = []
    for group, weight in raw.items():
        key = bone_digit.get(group)
        if (key is not None and key != own
                and bone_side.get(group) == own[0]
                and weight / total >= floor):
            drop.append(group)
    if not drop:
        return None
    kept = total - sum(raw[g] for g in drop)
    if kept <= 0.0:
        raise ValueError("a vertex carrying only other digits' weight "
                         "has no owner to renormalise onto")
    return {"drop": sorted(drop), "scale": total / kept,
            "dominant": max(raw, key=raw.get)}


def apply_vertex(raw, plan):
    """The vertex's weights after the plan."""
    return {g: w * plan["scale"] for g, w in raw.items()
            if g not in plan["drop"]}


def cross_digit_after(weights, own, bone_digit, bone_side,
                      floor=WEIGHT_FLOOR):
    """What the gate reads for this vertex: the summed other-digit
    weight counted at or above `floor` (the deform.py rule)."""
    total = sum(weights.values())
    if total <= 0.0:
        return 0.0
    out = 0.0
    for group, weight in weights.items():
        w = weight / total
        key = bone_digit.get(group)
        if (w >= floor and key is not None and key != own
                and bone_side.get(group) == own[0]):
            out += w
    return out


# ---------------------------------------------------------------------------
# MODE "palm": the crotch band belongs to the palm.
#
# Deleting the neighbour digit's weight (`plan_vertex`) is the literal
# reading of the gate, and on arm-v4 it TEARS: the 124 offenders are the
# Ring/Little crossover band behind the finger roots, where a Ring-owned
# vertex legitimately carries Little weight and vice versa. Cutting both
# sides to pure makes a step between neighbours, and the worst posed edge
# stretch went 1.9958 -> 5.4978 (curl), 2.07 -> 7.17 (gestures).
#
# The anatomical answer is q10's: a vertex behind the roots that two
# digits pull is a PALM vertex. This mode moves the least weight onto the
# palm bone that makes it dominant (by `margin`), leaving the digits'
# mutual ratios and the smooth crossover intact. It is a RECLASSIFICATION
# of ownership, not a de-mixing, and is refused for any vertex that is not
# behind its own digit's root.
# ---------------------------------------------------------------------------

def plan_vertex_palm(raw, own, bone_digit, bone_side, palm_bone,
                     fraction_along_own, floor=WEIGHT_FLOOR, margin=1.05):
    """Minimal palm takeover. Returns None when the vertex is clean.

    Raises ValueError for a vertex that is not behind its digit's root
    (fraction_along_own >= 0): that mixing is real and belongs to the
    de-mixing mode.
    """
    if plan_vertex(raw, own, bone_digit, bone_side, floor) is None:
        return None
    if fraction_along_own is None or fraction_along_own >= 0.0:
        raise ValueError("cross-digit weight at or above the finger "
                         "root is not palm crossover")
    total = sum(raw.values())
    hand = raw.get(palm_bone, 0.0)
    biggest = max(w for g, w in raw.items() if g != palm_bone)
    if hand > biggest:
        return None
    rest = total - hand
    t = margin * biggest * total / (rest + margin * biggest)
    return {"palm_bone": palm_bone, "new_palm": t,
            "scale_others": (total - t) / rest, "dominant": palm_bone}


def apply_vertex_palm(raw, plan):
    out = {g: w * plan["scale_others"] for g, w in raw.items()
           if g != plan["palm_bone"]}
    out[plan["palm_bone"]] = plan["new_palm"]
    return out
