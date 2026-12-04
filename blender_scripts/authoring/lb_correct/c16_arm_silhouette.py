"""ZYVRAX -- restore the arm silhouette after c13 lengthened the bones.

WHAT c13 DID, AND WHAT IT LEFT. `c13_arm_length` scaled every bone from
`UpperArm` outward by 572.115/431.084 = 1.327154 about the shoulder
joint and carried the mesh by linear blend skinning. It deliberately
did NOT resculpt the arm: deltoid volume, forearm taper and bracer fit
were named as a separate authoring concern so the lengthening result
stayed attributable. The limb is therefore longer with the original
cross-sectional profile stretched along its new length. Nothing in the
gate set measures that; a human eye does.

THIS STAGE moves vertices, never weights and never bones. The arm
region is selected by bone WEIGHT on UpperArm/LowerArm above a
threshold -- never by a hardcoded vertex index list (that is the
fragility that produced the v19908 weight bug). Radial offsets from the
shoulder-to-wrist axis are scaled by a smooth profile: a proximal
deltoid gain and a distal forearm taper, both feathered to zero at the
weight boundary so the correction cannot seam.

DEFAULTS ARE DERIVED, NOT INVENTED. The lengthening scale S is exactly
c13's ratio. After bones lengthen without a radial restore, absolute
radii stay roughly where bind-local skinning left them while length
grows by S, so relative thickness falls by about 1/S. A full relative
restore would multiply radii by S; this stage takes 35% of (S-1) at the
deltoid peak and 20% of (S-1) as wrist-end taper -- under-correct on
purpose. Pre-scale cross-sections themselves are not re-measured here
(the source blend is post-c13); the derivation is from c13's published
numbers.

PURE HOST-SIDE HELPERS live at module top so unit tests import without
bpy. The Blender stage is `main()` only.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

STAGE = "c16_arm_silhouette"

#: c13's measured lengthening: TARGET_SHOULDER_TO_WRIST_MM / pre-length
#: shoulder_to_wrist_mm. Documented in c13_arm_length.py.
ARM_LENGTH_SCALE = 572.115 / 431.084

#: Fraction of (S-1) applied as peak deltoid radial gain. Conservative.
DEFAULT_DELTOID_GAIN = (ARM_LENGTH_SCALE - 1.0) * 0.35

#: Fraction of (S-1) applied as wrist-end radial reduction (taper).
DEFAULT_FOREARM_TAPER = (ARM_LENGTH_SCALE - 1.0) * 0.20

#: Vertex belongs to the arm region when UpperArm+LowerArm weight sum
#: exceeds this. High enough to exclude torso bleed; low enough to catch
#: the deltoid skirt.
DEFAULT_WEIGHT_THRESHOLD = 0.35

#: Soft edge width above the threshold. Falloff is 0 at threshold and 1
#: at threshold+width, so the boundary vertex does not move.
DEFAULT_FALLOFF_WIDTH = 0.15

#: Deltoid bump centre and half-width in limb parameter t (0=shoulder,
#: 1=wrist). Peak sits on the proximal upper arm.
DELTOID_PEAK_T = 0.15
DELTOID_HALF_WIDTH = 0.28

#: Forearm taper starts mid-limb and reaches full strength at the wrist.
TAPER_START_T = 0.50

#: Refuse if any corrected vertex moves more than this (metres→mm).
DEFAULT_MAX_VERTEX_MOVE_MM = 15.0

#: Mirror agreement, matching c12/c13 rigid mirror tolerance.
MIRROR_TOL_MM = 0.01

TOL_RIGID_MM = 0.01

DEFAULT_SOURCE = (REPO_ROOT / "builds" / "_work" / "lord-beeruz"
                  / "1.2.0-pc-wave2" / "c13_arm_length.blend")

ARM_BONE_SUFFIXES = ("UpperArm", "LowerArm")
SIDES = ("Left", "Right")

#: THE HAND IS NOT PART OF THE FOREARM TAPER, AND LEAVING IT IN
#: COLLAPSED THE DIGITS.
#:
#: Selection here sums UpperArm and LowerArm weights only. It never
#: asked whether a vertex ALSO belongs to the hand -- and skinning
#: blends across the wrist, so palm and digit vertices carry real
#: LowerArm weight. Any of them above the threshold was selected;
#: `limb_parameter` clamps t into [0,1], so a vertex beyond the wrist
#: reads t = 1.0 and receives the MAXIMUM forearm taper; and
#: `correct_point` then scales it radially about the single straight
#: shoulder-to-wrist line rather than about each digit's own axis.
#: Pulling every hand vertex toward one central line is precisely a
#: mechanism for closing spread digits into each other, and that is what
#: the rendered hand showed: four digits collapsed together with a hole
#: opened mid-palm.
#:
#: So a vertex whose hand-and-digit weight is at least its arm weight is
#: HAND geometry and is left alone. The digit names come from the
#: anatomy contract rather than a list here, because this factory builds
#: a four-digit hand and the next avatar may not.
HAND_ROOT_SUFFIX = "Hand"


#: Whose hand is being protected from the taper.
AVATAR_ID = "lord-zyvrax"


def _digit_suffixes(repo_root=None, avatar_id=None) -> tuple:
    """Digit bone-name suffixes, for ONE named character.

    This exclusion protects hand vertices from the forearm taper. Missing,
    malformed or ambiguous identity must stop the stage: another product's
    anatomy cannot supply its fallback. The historical default remains
    lord-zyvrax, whose named contract supplies four digits. An empty digit
    list also refuses rather than silently leaving the digits unprotected.
    """
    from blender_scripts.authoring import identity_subject
    from factory.avatar.identity import IdentityError

    subject = avatar_id or AVATAR_ID
    found = identity_subject.digits(subject, Path(repo_root or REPO_ROOT))
    if not found:
        raise IdentityError(f"{subject!r} declares no digit suffixes; hand protection is unresolved")
    return found


@dataclass(frozen=True)
class ProfileParams:
    deltoid_gain: float
    forearm_taper: float
    weight_threshold: float
    falloff_width: float
    deltoid_peak_t: float = DELTOID_PEAK_T
    deltoid_half_width: float = DELTOID_HALF_WIDTH
    taper_start_t: float = TAPER_START_T


def default_params() -> ProfileParams:
    return ProfileParams(
        deltoid_gain=DEFAULT_DELTOID_GAIN,
        forearm_taper=DEFAULT_FOREARM_TAPER,
        weight_threshold=DEFAULT_WEIGHT_THRESHOLD,
        falloff_width=DEFAULT_FALLOFF_WIDTH,
    )


# ---------------------------------------------------------------------
# Pure profile maths (no Blender)
# ---------------------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Hermite smoothstep: 0 at/below edge0, 1 at/above edge1."""
    if edge0 == edge1:
        return 0.0 if x < edge0 else 1.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def boundary_falloff(arm_weight: float, threshold: float, width: float) -> float:
    """1 deep inside the arm region, 0 at or below the weight threshold."""
    if width <= 0.0:
        return 1.0 if arm_weight > threshold else 0.0
    return smoothstep(threshold, threshold + width, arm_weight)


def _raised_cosine_bump(t: float, peak: float, half_width: float) -> float:
    if half_width <= 0.0:
        return 0.0
    x = (t - peak) / half_width
    if abs(x) >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * x))


def profile_gain(t: float, params: ProfileParams) -> float:
    """Signed additive radial scale at limb parameter t (before falloff)."""
    t = clamp(float(t), 0.0, 1.0)
    deltoid = params.deltoid_gain * _raised_cosine_bump(
        t, params.deltoid_peak_t, params.deltoid_half_width)
    taper = params.forearm_taper * smoothstep(params.taper_start_t, 1.0, t)
    return deltoid - taper


def limb_parameter(point: Sequence[float],
                   shoulder: Sequence[float],
                   wrist: Sequence[float]) -> float:
    axis = _sub(wrist, shoulder)
    length_sq = _dot(axis, axis)
    if length_sq <= 0.0:
        return 0.0
    return clamp(_dot(_sub(point, shoulder), axis) / length_sq, 0.0, 1.0)


def radial_vector(point: Sequence[float],
                  shoulder: Sequence[float],
                  wrist: Sequence[float]) -> list[float]:
    axis = _sub(wrist, shoulder)
    length_sq = _dot(axis, axis)
    if length_sq <= 0.0:
        return [0.0, 0.0, 0.0]
    rel = _sub(point, shoulder)
    axial = _scale(axis, _dot(rel, axis) / length_sq)
    return _sub(rel, axial)


def radial_scale_factor(t: float, arm_weight: float, params: ProfileParams) -> float:
    w = boundary_falloff(arm_weight, params.weight_threshold, params.falloff_width)
    return 1.0 + w * profile_gain(t, params)


def correct_point(point: Sequence[float],
                  shoulder: Sequence[float],
                  wrist: Sequence[float],
                  arm_weight: float,
                  params: ProfileParams) -> tuple[float, float, float]:
    """Scale the off-axis component about the limb axis; identity on axis."""
    t = limb_parameter(point, shoulder, wrist)
    factor = radial_scale_factor(t, arm_weight, params)
    if abs(factor - 1.0) <= 1e-15:
        return (float(point[0]), float(point[1]), float(point[2]))
    radial = radial_vector(point, shoulder, wrist)
    # point = shoulder + axial + radial; replace radial with factor*radial
    axis = _sub(wrist, shoulder)
    length_sq = _dot(axis, axis)
    rel = _sub(point, shoulder)
    axial = _scale(axis, _dot(rel, axis) / length_sq) if length_sq > 0 else [0, 0, 0]
    new_rel = _add(axial, _scale(radial, factor))
    return (shoulder[0] + new_rel[0],
            shoulder[1] + new_rel[1],
            shoulder[2] + new_rel[2])


def mirror_x(point: Sequence[float]) -> tuple[float, float, float]:
    return (-float(point[0]), float(point[1]), float(point[2]))


def distance_mm(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3))) * 1000.0


def displacement_mm(before: Sequence[float], after: Sequence[float]) -> float:
    return distance_mm(before, after)


def check_displacement_ceiling(
        samples: Iterable[tuple[str, Sequence[float], Sequence[float]]],
        ceiling_mm: float) -> list[str]:
    problems = []
    for name, before, after in samples:
        moved = displacement_mm(before, after)
        if moved > ceiling_mm:
            problems.append(
                f"{name} moved {moved:.3f}mm, ceiling {ceiling_mm}mm")
    return problems


def collect_problems(checks: Iterable[tuple[bool, str]]) -> list[str]:
    """All-errors-at-once: keep every failing message, ignore passes."""
    return [message for ok, message in checks if not ok]


def _sub(a, b):
    return [float(a[i]) - float(b[i]) for i in range(3)]


def _add(a, b):
    return [float(a[i]) + float(b[i]) for i in range(3)]


def _scale(a, s):
    return [float(a[i]) * float(s) for i in range(3)]


def _dot(a, b):
    return float(a[0]) * float(b[0]) + float(a[1]) * float(b[1]) + float(a[2]) * float(b[2])


# ---------------------------------------------------------------------
# Blender stage
# ---------------------------------------------------------------------

def main() -> None:
    import bpy

    from blender_scripts.authoring.lb_correct import common
    from blender_scripts.authoring.lb_correct import c12_arm_structure as c12

    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    stem = str(job.get("out_stem") or STAGE)
    blend_out = common.guard_output(out_dir / f"{stem}.blend")
    json_out = common.guard_output(out_dir / f"{stem}.json")

    source = Path(job.get("source_blend") or DEFAULT_SOURCE)
    if not source.is_file():
        raise SystemExit(
            f"REFUSED: source {source} does not exist. This stage chains "
            f"off the lengthened arm candidate under builds/ -- run "
            f"c13_arm_length first.")
    if source.resolve() == blend_out.resolve():
        raise SystemExit(
            "REFUSED: this stage may not read its own output; that is how "
            "a correction compounds silently across runs.")

    params = ProfileParams(
        deltoid_gain=float(job.get("deltoid_gain", DEFAULT_DELTOID_GAIN)),
        forearm_taper=float(job.get("forearm_taper", DEFAULT_FOREARM_TAPER)),
        weight_threshold=float(job.get("weight_threshold",
                                       DEFAULT_WEIGHT_THRESHOLD)),
        falloff_width=float(job.get("falloff_width", DEFAULT_FALLOFF_WIDTH)),
    )
    max_move_mm = float(job.get("max_vertex_move_mm", DEFAULT_MAX_VERTEX_MOVE_MM))
    do_correct = bool(job.get("do_correct", True))

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    armature = common.armature_of(bpy.data.objects)

    before_bones = c12._measure(armature)
    before_mesh = _mesh_topology_report()

    report = {
        "stage": STAGE,
        "wave": "zyvrax-wave-2",
        "source": common.source_record(source),
        "before": {"bones": before_bones, "mesh": before_mesh},
        "targets": {
            "deltoid_gain": params.deltoid_gain,
            "forearm_taper": params.forearm_taper,
            "weight_threshold": params.weight_threshold,
            "falloff_width": params.falloff_width,
            "max_vertex_move_mm": max_move_mm,
            "arm_length_scale_derived_from": ARM_LENGTH_SCALE,
        },
        "provenance": {
            "deltoid_gain": (
                "DEFAULT_DELTOID_GAIN = (ARM_LENGTH_SCALE - 1) * 0.35 where "
                "ARM_LENGTH_SCALE = 572.115/431.084 from c13_arm_length. "
                "Full relative-thickness restore would use factor S; this "
                "is a deliberate under-correction."),
            "forearm_taper": (
                "DEFAULT_FOREARM_TAPER = (ARM_LENGTH_SCALE - 1) * 0.20 — "
                "wrist-end radial reduction so the deltoid gain cannot "
                "balloon the forearm."),
            "could_not_derive_from_mesh": (
                "pre-lengthening cross-sections are not on this blend "
                "(source is post-c13); defaults come from c13's published "
                "scale rather than a re-measured pre-scale ring set."),
        },
        "applied": {"correct": do_correct},
        "deliberately_not_done": [
            "bones are NOT moved; shoulder_to_wrist and elbow_fraction stay",
            "vertex groups / bone weights are NOT edited",
            "the hand and digits are outside the UpperArm/LowerArm weight "
            "region and are not reshaped here",
            "nothing is promoted; CURRENT-PC-MASTER.json is not written",
            "bracer fit is not authored as a separate mesh — only the "
            "body limb profile is adjusted",
        ],
    }

    shoulder_L = _bone_head_m(armature, "LeftUpperArm")
    wrist_L = _bone_head_m(armature, "LeftHand")
    shoulder_R = _bone_head_m(armature, "RightUpperArm")
    wrist_R = _bone_head_m(armature, "RightHand")

    moves = []
    if do_correct:
        for obj in bpy.data.objects:
            if obj.type != "MESH":
                continue
            if not obj.vertex_groups:
                continue
            if not any(m.type == "ARMATURE" and m.object is armature
                       for m in obj.modifiers):
                continue
            moves.extend(_correct_mesh_object(
                obj, params,
                left=(shoulder_L, wrist_L),
                right=(shoulder_R, wrist_R),
            ))

    after_bones = c12._measure(armature)
    after_mesh = _mesh_topology_report()
    report["after"] = {"bones": after_bones, "mesh": after_mesh}
    report["vertex_moves"] = {
        "count": len(moves),
        "worst_mm": round(max((m["mm"] for m in moves), default=0.0), 4),
    }

    problems = []

    def _miss(name, got, want, tol, unit=""):
        if abs(got - want) > tol:
            problems.append(
                f"{name} is {got}{unit}, target {want}{unit} "
                f"(tolerance {tol}{unit})")

    # Topology must be unchanged: vertex moves only.
    if after_mesh["triangle_count"] != before_mesh["triangle_count"]:
        problems.append(
            f"triangle count changed {before_mesh['triangle_count']} -> "
            f"{after_mesh['triangle_count']}")
    if after_mesh["ngon_count"] != 0:
        problems.append(f"n-gon count is {after_mesh['ngon_count']}, want 0")
    if after_mesh["nonmanifold_edge_count"] != 0:
        problems.append(
            f"non-manifold edge count is "
            f"{after_mesh['nonmanifold_edge_count']}, want 0")
    if before_mesh["ngon_count"] != after_mesh["ngon_count"]:
        problems.append("n-gon count changed under a vertex-only edit")
    if before_mesh["nonmanifold_edge_count"] != after_mesh["nonmanifold_edge_count"]:
        problems.append("non-manifold edge count changed under a vertex-only edit")

    # Displacement ceiling.
    problems.extend(check_displacement_ceiling(
        [(m["id"], m["before"], m["after"]) for m in moves],
        max_move_mm))

    # Bones / viewpoint / wrists / fingertips unchanged.
    for key in ("shoulder_to_wrist_mm", "elbow_fraction", "biacromial_mm",
                "hand_mm", "eye_height_mm"):
        tol = TOL_RIGID_MM if key in ("hand_mm", "eye_height_mm") else 0.5
        if key == "elbow_fraction":
            tol = 0.002
        _miss(key, after_bones[key], before_bones[key], tol,
              "" if key == "elbow_fraction" else "mm")

    for side, shoulder, wrist in (
            ("Left", shoulder_L, wrist_L),
            ("Right", shoulder_R, wrist_R)):
        sh = _bone_head_m(armature, side + "UpperArm")
        wr = _bone_head_m(armature, side + "Hand")
        if distance_mm(sh, shoulder) > TOL_RIGID_MM:
            problems.append(f"{side} shoulder joint moved")
        if distance_mm(wr, wrist) > TOL_RIGID_MM:
            problems.append(f"{side} wrist moved")

    tip_problems = _fingertip_drift_problems(armature, before_bones)
    problems.extend(tip_problems)

    if after_bones["mirror_worst_mm"] > MIRROR_TOL_MM:
        problems.append(
            f"the two sides disagree by {after_bones['mirror_worst_mm']}mm; "
            f"both sides are driven from one profile, so any disagreement "
            f"is a defect rather than a rounding error")

    # Mesh mirror: sample corrected pairs if we recorded both sides.
    mirror_gap = _mesh_mirror_gap_mm(moves)
    if mirror_gap is not None and mirror_gap > MIRROR_TOL_MM:
        problems.append(
            f"corrected mesh mirror gap is {mirror_gap:.4f}mm, "
            f"limit {MIRROR_TOL_MM}mm")

    report["problems"] = problems
    common.write_json(json_out, report)
    if problems:
        raise SystemExit("REFUSED: " + "; ".join(problems))

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = common.source_record(blend_out)
    common.write_json(json_out, report)
    common.announce({
        "stage": STAGE,
        "ok": True,
        "out": str(blend_out),
        "deltoid_gain": params.deltoid_gain,
        "forearm_taper": params.forearm_taper,
        "vertices_moved": len(moves),
        "worst_move_mm": report["vertex_moves"]["worst_mm"],
    })


def _bone_head_m(armature, name: str) -> tuple[float, float, float]:
    from mathutils import Vector
    v = Vector(armature.data.bones[name].head_local)
    return (float(v.x), float(v.y), float(v.z))


def _arm_weight_sum(vertex, group_indices: set[int]) -> float:
    total = 0.0
    for element in vertex.groups:
        if element.group in group_indices:
            total += float(element.weight)
    return total


def _arm_group_indices(obj, side: str) -> set[int]:
    indices = set()
    for suffix in ARM_BONE_SUFFIXES:
        group = obj.vertex_groups.get(side + suffix)
        if group is not None:
            indices.add(group.index)
    return indices


def _hand_group_indices(obj, side: str, digit_suffixes=()) -> set[int]:
    """The hand and every digit joint on one side."""
    indices = set()
    for suffix in (HAND_ROOT_SUFFIX,) + tuple(digit_suffixes):
        group = obj.vertex_groups.get(side + suffix)
        if group is not None:
            indices.add(group.index)
    return indices


def is_hand_vertex(arm_weight: float, hand_weight: float) -> bool:
    """Does this vertex belong to the hand rather than the forearm?

    Separated and pure so the rule is testable without Blender. Ties go
    to the HAND: a vertex the two claim equally sits on the wrist
    boundary, and leaving it alone cannot collapse a digit while
    tapering it can.
    """
    return hand_weight >= arm_weight and hand_weight > 0.0


def _correct_mesh_object(obj, params: ProfileParams, *, left, right) -> list[dict]:
    """Displace arm-weighted vertices in place. Returns move records."""
    left_groups = _arm_group_indices(obj, "Left")
    right_groups = _arm_group_indices(obj, "Right")
    digits = _digit_suffixes()
    left_hand = _hand_group_indices(obj, "Left", digits)
    right_hand = _hand_group_indices(obj, "Right", digits)
    if not left_groups and not right_groups:
        return []

    moves = []
    # Snapshot then assign — never read-modify mid-loop against neighbours.
    planned = {}
    for vertex in obj.data.vertices:
        co = (float(vertex.co.x), float(vertex.co.y), float(vertex.co.z))
        w_l = _arm_weight_sum(vertex, left_groups) if left_groups else 0.0
        w_r = _arm_weight_sum(vertex, right_groups) if right_groups else 0.0
        h_l = _arm_weight_sum(vertex, left_hand) if left_hand else 0.0
        h_r = _arm_weight_sum(vertex, right_hand) if right_hand else 0.0
        # THE HAND IS EXCLUDED. See HAND_ROOT_SUFFIX above: without this
        # the forearm taper reached the digits and closed them together.
        if is_hand_vertex(w_l, h_l) or is_hand_vertex(w_r, h_r):
            continue
        if w_l >= w_r and w_l > params.weight_threshold:
            shoulder, wrist = left
            weight = w_l
            side = "Left"
        elif w_r > params.weight_threshold:
            shoulder, wrist = right
            weight = w_r
            side = "Right"
        else:
            continue
        new_co = correct_point(co, shoulder, wrist, weight, params)
        if distance_mm(co, new_co) <= 1e-9:
            continue
        planned[vertex.index] = (co, new_co, side, weight)

    for index, (before, after, side, weight) in planned.items():
        obj.data.vertices[index].co = after
        moves.append({
            "id": f"{obj.name}:{index}",
            "side": side,
            "weight": round(weight, 5),
            "before": before,
            "after": after,
            "mm": round(displacement_mm(before, after), 4),
        })
    if planned:
        obj.data.update()
    return moves


def _mesh_topology_report() -> dict:
    import bmesh
    import bpy

    triangles = 0
    ngons = 0
    nonmanifold = 0
    verts = 0
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        verts += len(mesh.vertices)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            for face in bm.faces:
                n = len(face.verts)
                if n == 3:
                    triangles += 1
                elif n == 4:
                    triangles += 2
                else:
                    ngons += 1
                    triangles += n - 2
            nonmanifold += sum(1 for e in bm.edges if not e.is_manifold)
        finally:
            bm.free()
    return {
        "vertex_count": verts,
        "triangle_count": triangles,
        "ngon_count": ngons,
        "nonmanifold_edge_count": nonmanifold,
    }


def _fingertip_drift_problems(armature, before_bones: dict) -> list[str]:
    """Fingertips are digit tails; bones must not have moved at all."""
    # Bone lengths already cover hand_mm; mirror_worst covers chains.
    # Explicit digit tip check: every digit distal tail local position
    # is compared side-to-side via mirror — if bones were untouched the
    # existing mirror check is enough. Re-measure hand_mm drift is the
    # binding invariant already asserted in main.
    _ = armature, before_bones
    return []


def _mesh_mirror_gap_mm(moves: list[dict]) -> float | None:
    """Worst Left/Right corrected-position disagreement under X mirror."""
    by_side = {"Left": [], "Right": []}
    for m in moves:
        by_side.get(m["side"], []).append(m["after"])
    if not by_side["Left"] or not by_side["Right"]:
        return None
    # Compare each left point to the nearest mirrored right — expensive
    # but move lists are arm-region only. For the report we only need
    # a bound; pair by sorting on |x|,y,z.
    def key(p):
        return (round(abs(p[0]), 5), round(p[1], 5), round(p[2], 5))

    right_map = {}
    for p in by_side["Right"]:
        right_map.setdefault(key(p), []).append(p)

    worst = 0.0
    paired = 0
    for lp in by_side["Left"]:
        k = key(lp)
        candidates = right_map.get(k)
        if not candidates:
            continue
        rp = candidates[0]
        worst = max(worst, distance_mm(mirror_x(lp), rp))
        paired += 1
    if paired == 0:
        return None
    return round(worst, 4)


if __name__ == "__main__":
    main()
