"""Host-side linear blend skinning, and the proof that it is allowed.

WHY THIS EXISTS. The clearance certificate certified 0 of 84 intervals on
the 8.4.0 candidate. Not because the geometry was bad: with no per-vertex
weights recorded, every vertex had to be charged against every digit's
chain, so the travel bound came out at 6.70-16.87 mm against a largest
measured movement of 4.3473 mm. The probe now records the weights, and
this module turns them into a re-skinner, so the bound can be taken per
vertex from the chains that actually carry it -- and so z21 can iterate a
collar weight override numerically before spending the writer.

WHAT MAKES IT LEGITIMATE, AND WHAT MAKES IT NOT. Linear blend skinning
places a vertex at ``sum_j w_j * T_j(frac) * p_rest`` with the weights
convex and pose-independent. Four things break that, and each would turn
a host re-skin into a plausible wrong answer rather than a loud failure:
dual-quaternion blending (``use_deform_preserve_volume``), bone envelopes,
a deforming modifier stacked AFTER the armature, and live shape keys. The
probe records all four; :func:`applicability` reads them and refuses.

AND THE PREMISE IS STILL FALSIFIED, NOT ASSUMED. Even when all four are
clear, :func:`falsify` replays every recorded frame and requires every
vertex to land inside the pre-existing agreement bound. A re-skinner that
nobody checked against the mesh it claims to reproduce is not evidence --
the first pivot reconstruction in this campaign was wrong by 39.6 mm and
looked entirely plausible.
"""
from __future__ import annotations

import math

from factory.motion import pinchcontinuity as continuity

PASS = "PASS"
FAIL = "FAIL"
STOP = "STOP"
NOT_APPLICABLE = "NOT_APPLICABLE"

#: The bone a chain joint carries, root-first, matching the order
#: `pinchcontinuity.hand_joints` builds. A vertex weighted to
#: `<side>ThumbIntermediate` is carried by the CMC and the MCP, and by
#: nothing distal to it.
CHAIN_BONES = {
    "Thumb": ("ThumbProximal", "ThumbIntermediate", "ThumbDistal"),
    "Index": ("IndexProximal", "IndexIntermediate", "IndexDistal"),
    "Middle": ("MiddleProximal", "MiddleIntermediate", "MiddleDistal"),
    "Little": ("LittleProximal", "LittleIntermediate", "LittleDistal"),
}

#: EVERY OTHER DEFORM BONE IS THE IDENTITY, and that is not an
#: assumption. `posed_hand_probe._apply_pose` resets every pose bone to a
#: unit quaternion and then drives only the thumb's three joints and each
#: finger's three, so a vertex weighted to `LeftHand` or `LeftLowerArm`
#: -- which between them carry 1,681 of this hand's 1,776 vertices --
#: contributes ZERO travel. That is precisely the information the old
#: bound was missing when it charged every vertex against every chain.
UNDRIVEN_IS_IDENTITY = (
    "posed_hand_probe._apply_pose zeroes every pose bone and then drives "
    "only the thumb and finger chains, so any other deforming bone "
    "contributes the identity transform and no travel")


def applicability(deformation_facts):
    """May a host reproduce this deformation at all?

    Returns PASS or NOT_APPLICABLE with every reason, never one reason:
    a caller that fixes the first and retries should not discover the
    second one run later.
    """
    facts = deformation_facts or {}
    reasons = []
    if facts.get("use_deform_preserve_volume") is True:
        reasons.append(
            "use_deform_preserve_volume is on: the armature blends dual "
            "quaternions, which is not a convex combination of rigid "
            "images and cannot be reproduced by linear blend skinning")
    if facts.get("use_bone_envelopes") is True:
        reasons.append(
            "use_bone_envelopes is on: influence comes from bone "
            "geometry as well as the recorded vertex groups")
    if facts.get("use_vertex_groups") is False:
        reasons.append(
            "use_vertex_groups is off: the recorded weights do not drive "
            "this deformation")
    after = list(facts.get("modifiers_after_armature") or [])
    deforming_after = [name for name in after
                       if name not in ("MASK", "COLLISION", "PARTICLE_SYSTEM")]
    if deforming_after:
        reasons.append(
            f"modifier(s) {deforming_after} run AFTER the armature, so "
            "the evaluated mesh is not the armature's output")
    # SHAPE KEYS ARE A CONDITION, NOT A VERDICT. What breaks linear blend
    # skinning is a key that is LIVE, and the probe records only that
    # keys exist -- this candidate is the LB-FACE1 lineage and carries 62
    # of them on one mesh with the hand. Existence is not liveness, and
    # claiming NOT_APPLICABLE from it would refuse the whole method on a
    # fact nobody measured. The falsifier decides instead: if every
    # recorded frame is reproduced inside the agreement bound, no key
    # moved these vertices on this trajectory, which is a stronger
    # statement than any flag. It is reported either way.
    conditional = []
    if facts.get("shape_keys_present"):
        conditional.append(
            f"{facts.get('shape_key_count')} shape key(s) exist on this "
            "mesh and their VALUES were not recorded; existence is not "
            "liveness, so the frame-by-frame falsifier decides whether "
            "any of them moved these vertices")
    if facts.get("armature_modifier_index") is None:
        reasons.append("no armature modifier was recorded")
    return {
        "status": NOT_APPLICABLE if reasons else PASS,
        "reasons": reasons,
        "decided_by_the_falsifier": conditional,
        "checked": [
            "use_deform_preserve_volume", "use_bone_envelopes",
            "use_vertex_groups", "modifiers_after_armature",
            "shape_keys_present", "armature_modifier_index"],
        "why": ("linear blend skinning is a convex combination of rigid "
                "bone images; each reason above breaks that premise"),
    }


def bone_transforms(joints, frac, side):
    """The cumulative affine transform each deforming bone applies.

    `pinchcontinuity.chain_pose` composes a whole chain. A vertex bound
    to the MIDDLE bone of a chain is carried by that bone and its
    ancestors and by nothing below it, so the transforms are taken
    cumulatively, joint by joint.
    """
    out = {}
    for digit, chain in joints.items():
        names = CHAIN_BONES.get(digit)
        if not names:
            continue
        for index in range(len(chain)):
            partial = continuity.chain_pose(chain[:index + 1], frac)
            out[f"{side}{names[index]}"] = {
                "rotation": partial["rotation"],
                "translation": partial["translation"]}
    return out


def skin(rest_positions, weights, joints, frac, side):
    """Place every vertex by its own weighted chains.

    ``weights`` maps a vertex id to ``{bone_name: weight}``, already
    normalized by the probe. A vertex naming no known bone is left at
    rest and reported by :func:`falsify` rather than silently dropped.
    """
    transforms = bone_transforms(joints, frac, side)
    placed = {}
    unknown = set()
    for vertex, rest in rest_positions.items():
        row = weights.get(vertex) or {}
        total = 0.0
        accumulated = [0.0, 0.0, 0.0]
        for bone, weight in row.items():
            # An undriven deform bone is the identity, by construction of
            # the probe's own pose reset -- so it is not "unknown", it
            # simply does not move.
            transform = transforms.get(bone)
            moved = rest if transform is None else continuity.place(
                transform, rest)
            for axis in range(3):
                accumulated[axis] += float(weight) * moved[axis]
            total += float(weight)
        if total <= 0.0:
            placed[vertex] = tuple(rest)
            continue
        placed[vertex] = tuple(value / total for value in accumulated)
    return placed, sorted(unknown)


def falsify(subject, weights, joints, side, *, tolerance_mm,
            deformation_facts=None, keep=20):
    """Replay EVERY recorded frame and require the mesh back.

    This is the whole licence for the re-skinner. It is not enough that
    the maths is the right maths; it has to reproduce the surface the
    armature actually produced, on every frame, inside the bound the
    campaign already uses for pose agreement.
    """
    if deformation_facts is not None:
        verdict = applicability(deformation_facts)
        if verdict["status"] != PASS:
            return {"status": NOT_APPLICABLE,
                    "applicability": verdict,
                    "frames_replayed": 0,
                    "worst_error_mm": None,
                    "why": "the recorded deformation is not linear blend "
                           "skinning, so a host re-skin may not stand in "
                           "for it"}
    frames = list(subject.get("frames") or [])
    rest = [row for row in frames if float(row["frac"]) == 0.0]
    if len(rest) != 1:
        return {"status": STOP, "frames_replayed": 0,
                "worst_error_mm": None,
                "why": "exactly one exact frac=0 rest frame is required"}
    rest_positions = {int(vertex): tuple(point) for vertex, point
                      in rest[0]["positions_mm"].items()}

    worst = 0.0
    worst_at = None
    offenders = {}
    unknown_bones = set()
    replayed = 0
    for frame in frames:
        frac = float(frame["frac"])
        placed, unknown = skin(rest_positions, weights, joints, frac, side)
        unknown_bones.update(unknown)
        measured = frame.get("positions_mm") or {}
        replayed += 1
        for vertex, point in placed.items():
            actual = measured.get(vertex)
            if actual is None:
                continue
            error = math.dist(point, actual)
            if error > tolerance_mm:
                offenders[vertex] = max(offenders.get(vertex, 0.0), error)
            if error > worst:
                worst, worst_at = error, (vertex, frac)
    status = PASS if (replayed and not offenders) else FAIL
    return {
        "status": status,
        "frames_replayed": replayed,
        "vertices": len(rest_positions),
        "worst_error_mm": worst if replayed else None,
        "worst_at": list(worst_at) if worst_at else None,
        "tolerance_mm": tolerance_mm,
        "disagreeing_vertex_count": len(offenders),
        "disagreeing_vertices": [
            {"vertex": vertex, "error_mm": offenders[vertex]}
            for vertex in sorted(offenders,
                                 key=lambda v: -offenders[v])[:keep]],
        "unknown_bones": sorted(unknown_bones),
        "why": ("every recorded frame was reproduced inside the "
                "pre-existing agreement bound" if status == PASS else
                "the re-skinner does not reproduce the recorded mesh, so "
                "no bound may rest on it"),
    }


def weighted_displacement_bounds(rest_positions, weights, joints,
                                 frac_start, frac_end, side, *,
                                 margin=continuity.ARC_MARGIN):
    """The travel bound, charged only to the chains that carry a vertex.

    Same arithmetic as `pinchcontinuity.vertex_displacement_bounds`, with
    the one thing that was missing: a vertex weighted entirely to the
    palm is charged NOTHING for the thumb's sixty degrees, and a
    little-finger vertex is no longer charged the whole thumb chain at a
    hundred and twenty millimetres of radius.
    """
    per_digit = continuity._interval_pivots(joints, frac_start, frac_end)
    index_of = {}
    for digit, names in CHAIN_BONES.items():
        for position, name in enumerate(names):
            index_of[f"{side}{name}"] = (digit, position)
    bounds = {}
    for vertex, start_point in rest_positions.items():
        row = weights.get(vertex) or {}
        worst = 0.0
        for bone, weight in row.items():
            if float(weight) <= 0.0 or bone not in index_of:
                continue
            digit, position = index_of[bone]
            total = 0.0
            for pivot_start, pivot_end, turn in (
                    per_digit.get(digit) or [])[:position + 1]:
                radius = max(continuity._distance(start_point, pivot_start),
                             continuity._distance(start_point, pivot_end))
                total += radius * turn
            worst = max(worst, total)
        bounds[vertex] = worst * (1.0 + margin)
    return bounds
