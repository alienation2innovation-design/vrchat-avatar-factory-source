"""Z3 — evidence-backed shoulder candidates for Lord Zyvrax.

    blender --background --python shoulder_candidates.py -- --job survey ...

WHAT THIS IS. Gary ruled on 2026-09-03 that the low / stuck-looking
shoulder is a DEFECT, and that it is **not** to be fixed by moving the
girdle up to the generic humanoid offset of 243.427 mm. That number is
diagnostic evidence, not artistic authority. This module produces
SEVERAL evidence-backed candidates plus a NULL candidate, renders them
identically in five poses, and reports each of the eleven acceptance
criteria per candidate. It decides nothing: Gary is the visual gate.

WHAT IT REUSES RATHER THAN REBUILDS. `limb_silhouette_probe` for the
section-6 silhouette, `region_contract` for classification, the
strengthened freeze and the identity record, `rescued/p3_silhouette`'s
hang pose (re-implemented from the file, never imported, so the pose
this module measures in is the pose every committed `sil_*` record was
measured in). A second silhouette instrument or a second freeze would
be a defect.

THREE TRAPS THIS MODULE IS BUILT AROUND.

1.  `blender --background --python X` EXITS 0 WHEN X RAISES. Measured on
    this pin by Z2-A: a crashed probe that wrote no file at all was
    recorded `exit_code: 0, outcome: PASSED`. Every entry point here
    exits through `os._exit` with an explicit status, past Blender's
    teardown, and every run is additionally guarded by the runner's
    `--expect-output`.

2.  A POSE IS NEVER SAVED INTO A FILE. Poses are applied in memory,
    measured or rendered through the depsgraph, and cleared. Rendering a
    rest pose while labelling it "forward raise" has happened here.

3.  EVERY COMMITTED `sil_*` NUMBER IS HANG POSE; the probe measures at
    REST, and on the shipped master the difference is 50.370 mm of
    bideltoid in the direction of the defect being chased. Every
    silhouette this module records carries its pose, and any two-number
    comparison goes through `probe.compare_poses` first.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT. Blender puts the SCRIPT's directory
# on sys.path, not the repository's, so `blender_scripts.*` is not
# importable until this happens. `arm_sweep` records the same thing and
# the reason it records it is that the documented direct invocation had
# never actually been run.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except Exception:                                 # pragma: no cover
    bpy = None
    Matrix = Quaternion = Vector = None

from blender_scripts.authoring.motion import limb_silhouette_probe as probe  # noqa: E402
from blender_scripts.authoring.motion import region_contract as rc  # noqa: E402

SCHEMA = "af-shoulder-candidates/1"
MODULE_VERSION = "1.0.0"
AVATAR_ID = "lord-zyvrax"

#: The promoted master, RELATIVE TO A BUILDS ROOT. READ ONLY.
#: `_work/lord-beeruz/7.0.0-pc-shoulder/` belongs permanently to the
#: retired `z-shoulder-1` lane and is forbidden to this one; candidates
#: are written to 7.1.0.
#:
#: NOT relative to `REPO_ROOT`, and that is load-bearing. `builds/` is
#: gitignored, so a git worktree does not have one at all -- resolving
#: this against the checkout that holds the code makes every lane
#: worker fail on a path that reads as a missing master. The builds root
#: is passed in with `--builds-root` and defaults to the checkout's own,
#: which is right for the main repo and wrong-and-loud for a worktree.
MASTER_UNDER_BUILDS = "_work/lord-beeruz/5.0.0-pc-chainrepair/c15_solved.blend"
CANDIDATE_DIR_UNDER_BUILDS = "_work/lord-beeruz/7.1.0-pc-shoulder-candidates"
REVIEW_DIR_UNDER_BUILDS = "_review/z3-shoulder"
MASTER_SHA256 = ("7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4"
                 "ec9b3d648d9f5c")

# ---------------------------------------------------------------------
# THE NUMBERS THAT BIND, each with the authority that set it.
# ---------------------------------------------------------------------

#: Gary's ruling of 2026-09-03. PRIMARY first; the lower value is a
#: BOUNDARY, not a second target, and there is deliberately no midpoint
#: between them -- a midpoint is a shape neither authority contains.
BIDELTOID_PRIMARY_MM = 534.2
BIDELTOID_LOWER_BOUNDARY_MM = 523.5

#: The generic canonical-humanoid deficit T2 measured. Recorded so the
#: report can name it, and REFUSED as a translation magnitude by
#: `refuse_forbidden_operation`.
GENERIC_HUMANOID_DEFICIT_MM = 243.427

#: Z2-A T4, measured on three builds and both sides: translating the
#: clavicle root by dz raises the shoulder cap surface by this fraction
#: of dz. Perfectly linear over 10/25/50/100 mm.
ROOT_TO_CAP_GAIN = (0.9390, 1.0000)

#: Z2-A T3. The glenohumeral joint sits this far below the top of its
#: own shoulder cap, against a one-and-a-half cap radius limit of
#: 190-195 mm. It is not collapsed into the cap.
JOINT_BELOW_CAP_MM = (103.800, 128.784)

#: The committed deviation from `vrchat-humanoid-v2`'s own co-location
#: convention. NOT A DEFECT AND NOT TO BE "FIXED": skeleton2.py:161-167
#: gives Shoulder.head and UpperArm.head the same z by construction, so
#: the canonical separation is 0.000 mm and 1.4265 is a deviation FROM
#: co-location, not evidence of a collapsed girdle.
SHOULDER_UPPERARM_GAP_MM = 1.4265

#: The eight elements Gary's ruling names. Every candidate states a
#: value for every one of them, including "0" -- an element left out of
#: a candidate is an element nobody decided about.
ELEMENTS = (
    "clavicle_root_placement",
    "clavicle_endpoint",
    "shoulder_joint_height",
    "chest_back_integration",
    "shoulder_joint_lateral_position",
    "deltoid_surface_construction",
    "axilla_construction",
    "shoulder_upper_arm_weights",
)

#: The eleven acceptance criteria, verbatim in meaning from the ruling.
#: NOT ONE OF THEM IS A DISTANCE, and the ruling says so explicitly:
#: "do not certify shoulder height from one distance measurement alone".
CRITERIA = (
    ("C1", "the character no longer reads low-shouldered or stuck", "VISUAL"),
    ("C2", "the deltoid apex visually matches the reference", "VISUAL"),
    ("C3", "the axilla sits naturally", "VISUAL"),
    ("C4", "chest -> deltoid -> upper arm is one continuous anatomical "
           "surface", "VISUAL"),
    ("C5", "the upper back -> deltoid transition is clean", "VISUAL"),
    ("C6", "arm-down looks natural", "VISUAL"),
    ("C7", "T-pose does not collapse or stretch the shoulder", "DEFORMATION"),
    ("C8", "90-degree abduction preserves volume", "DEFORMATION"),
    ("C9", "forward raise preserves volume", "DEFORMATION"),
    ("C10", "weights do not pull unrelated central torso geometry", "FREEZE"),
    ("C11", "head and protected regions remain unchanged", "FREEZE"),
)

#: Which frame shows which criterion. A criterion reported without the
#: frame that shows it is an opinion.
CRITERION_FRAME = {
    "C1": ("arms_down", "body_front"),
    "C2": ("tpose", "shoulder_front"),
    "C3": ("abduction_45", "shoulder_front"),
    "C4": ("tpose", "shoulder_front"),
    "C5": ("tpose", "shoulder_back"),
    "C6": ("arms_down", "body_front"),
    "C7": ("tpose", "shoulder_front"),
    "C8": ("abduction_45", "shoulder_front"),
    "C9": ("forward_raise", "body_side"),
    "C10": ("tpose", "hip_front"),
    "C11": ("tpose", "body_front"),
}

# ---------------------------------------------------------------------
# THE FORBIDDEN OPERATIONS. Refused in code, not only in prose.
# ---------------------------------------------------------------------

FORBIDDEN_OPERATIONS = {
    "uniform_radial_redistribution": (
        "r_new = R_target * clamp(r_old / R_ref). Committed as a NEGATIVE "
        "CONTROL at rescued/s3_armvolume.py:226-227 precisely so it is "
        "never rerun."),
    "uniform_chain_stretch": (
        "scaling the whole arm chain by one factor; "
        "rescued/c13_arm_length.py:205-211."),
    "translate_by_generic_humanoid_deficit": (
        f"applying {GENERIC_HUMANOID_DEFICIT_MM} mm as a translation. The "
        f"generic humanoid offset is diagnostic evidence, not artistic "
        f"authority, and at a root-to-cap gain of {ROOT_TO_CAP_GAIN} a "
        f"move that size overshoots enormously."),
    "midpoint_two_authorities": (
        "a midpoint is a shape neither artefact contains, asserted with "
        "more confidence than either earned."),
    "relabel_anatomy_prior_as_reference_pixel": (
        "criterion 7 of the reference-grounding gate, untouched by any "
        "ruling."),
}


class ShoulderCandidateError(RuntimeError):
    """This module could not do what it was asked, and says so."""


def refuse_forbidden_operation(name):
    """Raise if `name` is one of the operations the brief forbids."""
    if name in FORBIDDEN_OPERATIONS:
        raise ShoulderCandidateError(
            f"REFUSED forbidden operation {name!r}: "
            f"{FORBIDDEN_OPERATIONS[name]}")
    return name


def refuse_translation_magnitude(dz_mm, limit_mm=120.0):
    """Refuse a girdle translation of the generic-humanoid size.

    The limit is not a taste threshold. Z2-A measured the root-to-cap
    gain at 0.939-1.000, so a translation is very nearly a rigid lift of
    the cap surface, and T3 measured the joint at 103.8-128.8 mm below
    its own cap top -- already inside where a glenohumeral joint belongs.
    A move of the full 243.427 mm would put the cap above the ear line.
    `limit_mm` is the largest move any candidate here proposes, rounded
    up; a candidate that needs more than this needs a new argument, not
    a bigger number.
    """
    if abs(float(dz_mm)) > limit_mm:
        raise ShoulderCandidateError(
            f"REFUSED: a girdle translation of {dz_mm} mm exceeds the "
            f"{limit_mm} mm bound. "
            f"{FORBIDDEN_OPERATIONS['translate_by_generic_humanoid_deficit']}")
    return float(dz_mm)


def bideltoid_verdict(value_mm):
    """Where a bideltoid sits against Gary's target and boundary.

    Reports a BAND, never a distance-to-midpoint, because there is no
    midpoint: the ruling says author toward 534.2 first and that a
    candidate near the boundary which reads and deforms better is
    reported with its evidence rather than forced upward.
    """
    if value_mm is None:
        return {"band": "UNMEASURED", "value_mm": None,
                "primary_mm": BIDELTOID_PRIMARY_MM,
                "lower_boundary_mm": BIDELTOID_LOWER_BOUNDARY_MM,
                "delta_to_primary_mm": None,
                "note": "no number; an absent measurement is not a pass"}
    value = float(value_mm)
    if value < BIDELTOID_LOWER_BOUNDARY_MM:
        band = "BELOW_LOWER_BOUNDARY"
    elif value <= BIDELTOID_PRIMARY_MM:
        band = "IN_BAND"
    else:
        band = "ABOVE_PRIMARY"
    return {
        "band": band,
        "value_mm": round(value, 3),
        "primary_mm": BIDELTOID_PRIMARY_MM,
        "lower_boundary_mm": BIDELTOID_LOWER_BOUNDARY_MM,
        "delta_to_primary_mm": round(value - BIDELTOID_PRIMARY_MM, 3),
        "delta_to_lower_boundary_mm": round(
            value - BIDELTOID_LOWER_BOUNDARY_MM, 3),
        "no_midpoint": ("534.2 and 523.5 are a target and a boundary, not "
                        "two authorities to average"),
    }


# ---------------------------------------------------------------------
# THE POSES. Five, per the ruling, applied identically to every
# candidate and to the null.
# ---------------------------------------------------------------------

#: The committed hang, re-implemented from `rescued/p3_silhouette.py`
#: lines 38-58 rather than imported: UpperArm 75 deg and LowerArm 6 deg
#: about ARMATURE +Y, sign-mirrored per side, converted into each bone's
#: own rest frame. A pose bone's rotation is expressed in its own rest
#: frame where local Y runs ALONG the bone, so rotating about local Y
#: twists the arm instead of lowering it -- the first run of the rescued
#: script produced a silhouette identical to the T-pose that way.
HANG_ARMATURE_AXIS = (0.0, 1.0, 0.0)

POSE_LIBRARY = {
    "arms_down": {
        "label": "arms down (the committed hang)",
        "provenance": "rescued/p3_silhouette.py:38-58, verbatim angles",
        "moves": (("UpperArm", HANG_ARMATURE_AXIS, 75.0),
                  ("LowerArm", HANG_ARMATURE_AXIS, 6.0)),
        "silhouette_pose": "hang",
    },
    "tpose": {
        "label": "T-pose (the rig's rest)",
        "provenance": ("arm_sweep.POSES['arm.tpose'] is empty: this rig's "
                       "REST IS THE T-POSE, and that is measured in the "
                       "survey rather than assumed"),
        "moves": (),
        "silhouette_pose": "rest",
    },
    "abduction_45": {
        "label": "45-degree abduction (mid-abduction, the loaded one)",
        "provenance": (
            "MEASURED, NOT ASSUMED, AND IT REPLACES A DEGENERATE POSE. "
            "The survey measures LeftUpperArm elevation at REST as exactly "
            "0.000 deg: THIS RIG'S REST IS THE T-POSE, and on a T-rest rig "
            "'90-degree abduction' and 'the T-pose' are the SAME joint "
            "transform -- the identity. Gary's pose 3 would therefore have "
            "rendered a byte-identical duplicate of pose 2 and would have "
            "tested nothing, because a rest pose is undeformed by "
            "definition and criterion 8 asks whether abduction PRESERVES "
            "VOLUME. 45 degrees is mid-travel between the hang (15 deg of "
            "abduction) and the T (90 deg) and is where linear blend "
            "skinning pinches a deltoid if it is going to."),
        "moves": (("UpperArm", HANG_ARMATURE_AXIS, 45.0),),
        "silhouette_pose": "abduction45",
        "replaces": "abduction_90",
    },
    "forward_raise": {
        "label": "forward raise to horizontal",
        "provenance": (
            "the arm points +X at rest, and FRONT is -Y (c11_boards._camera "
            "at yaw 0 sits at -Y looking toward +Y). Rotating the left arm "
            "-90 deg about the ARMATURE +Z axis carries +X to -Y; the "
            "per-side sign in `_apply_pose` gives the right arm +90, which "
            "carries -X to -Y as well. Struck about an armature axis rather "
            "than a local one because `arm_sweep` records that a named "
            "local axis on this rig bends something that is not the joint "
            "it is named for."),
        "moves": (("UpperArm", (0.0, 0.0, 1.0), -90.0),),
        "silhouette_pose": "forward",
    },
    "elbow_90": {
        "label": "elbow 90 degrees",
        "provenance": ("struck from the hang so the forearm is loaded "
                       "against a shoulder that is bearing weight, which "
                       "is where a shoulder deformation defect shows"),
        "moves": (("UpperArm", HANG_ARMATURE_AXIS, 75.0),
                  ("LowerArm", "FLEXION", 90.0)),
        "silhouette_pose": "elbow90",
    },
}

POSE_ORDER = ("arms_down", "tpose", "abduction_45", "forward_raise",
              "elbow_90")

#: What Gary's ruling asked for, and what this lane rendered instead,
#: recorded so the substitution is visible rather than quiet.
POSE_SUBSTITUTION = {
    "asked_for": ("arms down", "T-pose", "90-degree abduction",
                  "forward raise", "elbow 90 degrees"),
    "rendered": POSE_ORDER,
    "change": ("`abduction_90` -> `abduction_45`. On this rig REST IS THE "
               "T-POSE (LeftUpperArm elevation measured at 0.000 deg), so "
               "90-degree abduction and the T-pose are the same joint "
               "transform. Rendering both would have produced two "
               "identical frames and criterion 8 -- '90-degree abduction "
               "preserves volume' -- would have been assessed on an "
               "undeformed rest pose, which cannot fail it."),
    "consequence": ("the T-pose column IS the 90-degree abduction column; "
                    "criterion 8 is assessed on abduction_45, which is the "
                    "only abduction angle on this rig that loads the "
                    "deltoid at all"),
}

#: Both sides, every pose, same camera, same scale, same lighting.
#: `body_*` frames the whole figure, which is what "reads low-shouldered"
#: is a statement about; `shoulder_*` is the same camera pushed in, which
#: is where the deltoid apex, the axilla and the seam are actually
#: legible at 640 px.
#: `hip_front` is not decoration and was not in the first render pass.
#: It was added because the lane's largest finding -- that the clavicle
#: carries a front-of-torso panel all the way to the hips, so a girdle
#: elevation flares the hem outward and upward by up to 30.75 mm -- had
#: a measurement and no picture, and criterion 10 is Gary's to judge.
VIEW_ORDER = ("body_front", "body_back", "body_side",
              "shoulder_front", "shoulder_back", "hip_front")

#: (yaw_deg, ortho span in m, target z in m). ONE table, so every
#: candidate and the null are framed identically by construction rather
#: than by care.
VIEWS = {
    "body_front": (0.0, 2.00, 0.95),
    "body_back": (180.0, 2.00, 0.95),
    "body_side": (90.0, 2.00, 0.95),
    "shoulder_front": (0.0, 0.75, 1.30),
    "shoulder_back": (180.0, 0.75, 1.30),
    "hip_front": (0.0, 0.75, 1.02),
}


def pose_ids():
    return tuple(POSE_ORDER)


def render_key(candidate_id, pose_id, view):
    """The one filename shape every frame in this lane uses."""
    if pose_id not in POSE_LIBRARY:
        raise ShoulderCandidateError(f"unknown pose {pose_id!r}")
    if view not in VIEW_ORDER:
        raise ShoulderCandidateError(f"unknown view {view!r}")
    return f"z3_{candidate_id}_{pose_id}_{view}.png"


def expected_frames(candidate_ids, poses=POSE_ORDER, views=VIEW_ORDER):
    """Every frame the board must contain, in a fixed order.

    `builds/` is gitignored: an unindexed render does not exist, and a
    board with a hole in it is a board that answered a question nobody
    can check.
    """
    out = []
    for cid in candidate_ids:
        for pose_id in poses:
            for view in views:
                out.append(render_key(cid, pose_id, view))
    return out


# ---------------------------------------------------------------------
# THE OPERATOR. Pure: plain numbers in, plain numbers out, no bpy.
#
# WHAT IT IS. One coronal rotation of the clavicle ABOUT ITS OWN ROOT,
# per side, with the arm chain counter-translated so it keeps its rest
# direction. Nothing else. The mesh follows through the rig's own
# weights.
#
# WHY THIS AND NOT SOMETHING ELSE.
#
#   The clavicle root is NOT misplaced -- Z2-A's T3 measured the joint
#   at 103.8-128.8 mm below the top of its own cap against a 190-195 mm
#   limit, on three builds and both sides -- so the root is the PIVOT
#   here and never the thing that moves. T4 measured the same root as a
#   0.939-1.000 gain lever on the cap surface, which is why a rotation
#   about it is worth anything at all.
#
#   The counter-translation is not decoration. Rotating the whole girdle
#   rigidly swings the arm chain up with it, and this rig's REST IS THE
#   T-POSE: a rigid girdle rotation leaves the character resting in a
#   V, which is a different rig, not a corrected shoulder. Candidate
#   `c4-swing` deliberately omits the counter-translation so the board
#   shows what that family of correction actually looks like.
#
#   It is NOT `r_new = R_target * clamp(r_old / R_ref)`. That operator is
#   committed as a negative control and is refused by name. This one has
#   no target radius, does not rescale anything, and reduces to the
#   identity at theta = 0.
# ---------------------------------------------------------------------


def identity4():
    return [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


def matmul4(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
            for i in range(4)]


def apply4(m, p):
    return tuple(m[i][0] * p[0] + m[i][1] * p[1] + m[i][2] * p[2] + m[i][3]
                 for i in range(3))


def apply_linear(m, v):
    """The linear part only — for a direction or a shape-key delta."""
    return tuple(m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]
                 for i in range(3))


def coronal_rotation(theta_deg, side_sign):
    """Rotation in the x-z (coronal) plane that RAISES the lateral end.

    `side_sign` is +1 for the character's left (+x) and -1 for the
    right. About the armature +Y axis a positive angle carries +x
    DOWNWARD, so the left needs the negative sense and the right the
    positive one; getting this backwards produces a candidate that
    lowers the shoulder it was asked to raise, and the build job
    asserts the joint actually rose.
    """
    t = math.radians(float(theta_deg)) * (-1.0 if side_sign >= 0 else 1.0)
    c, s = math.cos(t), math.sin(t)
    return [[c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def about_pivot(rot3, pivot):
    """`rot3` applied about `pivot` instead of the origin."""
    m = [row[:] for row in rot3]
    for i in range(3):
        m[i][3] = pivot[i] - sum(rot3[i][k] * pivot[k] for k in range(3))
    return m


def translation4(t):
    m = identity4()
    for i in range(3):
        m[i][3] = t[i]
    return m


def lever(pivot, joint):
    """The clavicle as the coronal-plane lever the rotation actually uses.

    NOT THE BONE'S 3D LENGTH, and the difference is not academic. The
    rotation is about the armature's Y axis, so only the x-z projection
    of the clavicle turns: this clavicle is 127.3791 mm long in three
    dimensions and 126.6459 mm in the coronal plane, and it does not
    start horizontal -- it already sits 0.645 deg BELOW the horizontal,
    which is the 1.4265 mm Shoulder/UpperArm separation seen sideways.
    Using the 3D length and assuming a horizontal start puts the joint
    0.87 mm away from where it was asked to go, and the build job
    measures the rise back and would have reported the discrepancy
    without ever explaining it.

    Returns `(radius_xz, start_angle_rad)` in the units of the inputs.
    """
    lateral = abs(joint[0] - pivot[0])
    vertical = joint[2] - pivot[2]
    radius = math.hypot(lateral, vertical)
    if radius <= 0.0:
        raise ShoulderCandidateError("a clavicle of no length is no lever")
    return radius, math.atan2(vertical, lateral)


def max_rise_for_lever(pivot, joint):
    """The highest the joint can go: the clavicle straight up."""
    radius, start = lever(pivot, joint)
    return radius * (1.0 - math.sin(start))


def elevation_deg_for_rise(rise_mm, pivot_mm, joint_mm):
    """The clavicle angle that lifts the glenohumeral joint by `rise_mm`.

    THE CLAVICLE IS A LEVER OF FIXED LENGTH, and that is the whole
    reason the generic-humanoid number cannot be an instruction. This
    clavicle's coronal radius is 126.6459 mm, so no rotation about its
    root can lift the joint past 128.072 mm however hard it is turned --
    and at that point the clavicle is vertical, which is a shrug and not
    a shoulder. 243.427 mm is not merely excessive; it is UNREACHABLE by
    the mechanism, and this function refuses it as such.
    """
    rise = float(rise_mm)
    radius, start = lever(pivot_mm, joint_mm)
    sine = math.sin(start) + rise / radius
    if not -1.0 <= sine <= 1.0:
        raise ShoulderCandidateError(
            f"REFUSED: a {rise} mm rise is unreachable by rotating this "
            f"clavicle about its root. The coronal lever is "
            f"{radius:.4f} mm starting {math.degrees(start):.4f} deg below "
            f"horizontal, so the arc tops out at "
            f"{max_rise_for_lever(pivot_mm, joint_mm):.4f} mm with the "
            f"clavicle vertical")
    return math.degrees(math.asin(sine) - start)


def arm_chord_mm(theta_deg, pivot_mm, joint_mm):
    """How far the joint travels — a chord, not the rise.

    The chord is what the region contract bounds, because it is what a
    buffer vertex carried by the arm is actually displaced by.
    """
    radius, _start = lever(pivot_mm, joint_mm)
    return 2.0 * radius * abs(math.sin(math.radians(theta_deg) / 2.0))


def girdle_transforms(theta_deg, pivot_mm, joint_mm, side_sign,
                      counter_translate=True):
    """The two rigid transforms a candidate applies, in mm space.

    Returns `{"shoulder": M, "arm": M}`. `shoulder` rotates about the
    clavicle root. `arm` is that same rotation when the girdle swings
    rigidly, or the PURE TRANSLATION that carries the joint to the same
    place while leaving the arm's rest direction alone.
    """
    rot = about_pivot(coronal_rotation(theta_deg, side_sign), pivot_mm)
    if not counter_translate:
        return {"shoulder": rot, "arm": rot}
    moved = apply4(rot, joint_mm)
    return {"shoulder": rot,
            "arm": translation4([moved[i] - joint_mm[i] for i in range(3)])}


def rigid_displacement_mm(matrix, point_mm):
    moved = apply4(matrix, point_mm)
    return math.sqrt(sum((moved[i] - point_mm[i]) ** 2 for i in range(3)))


def lbs_blend(transforms, weights):
    """Linear blend skinning, as a weighted sum of affine matrices.

    This is what Blender's armature modifier does, so a vertex fully
    weighted to one moved bone gets exactly that bone's transform and a
    vertex with no weight on any moved bone gets the identity. Weights
    that do not sum to one are completed with the identity rather than
    renormalised: renormalising would move a vertex that only PARTLY
    belongs to the girdle as if it belonged entirely.
    """
    out = [[0.0] * 4 for _ in range(4)]
    total = 0.0
    for name, weight in weights.items():
        matrix = transforms.get(name)
        if matrix is None or weight == 0.0:
            continue
        total += weight
        for i in range(4):
            for j in range(4):
                out[i][j] += weight * matrix[i][j]
    rest = 1.0 - total
    if rest:
        identity = identity4()
        for i in range(4):
            for j in range(4):
                out[i][j] += rest * identity[i][j]
    return out


#: The gate that keeps the frozen torso frozen.
#:
#: Pure LBS is NOT freeze-clean and the arithmetic says so before any
#: run does: a vertex carrying a limb weight of 0.019 is IMMUTABLE by
#: the region contract and allowed 0.01 mm, but under a 24 mm girdle
#: move plain skinning displaces it 0.019 * 24 = 0.46 mm. Z2-A measured
#: exactly this class of vertex -- 85 immutable vertices moved up to
#: 0.285 mm on limb weights of 0.0197 and below, and the weaker
#: explainability test reported 0 unexplained while it happened.
#:
#: So the LBS displacement is multiplied by a ramp that is EXACTLY zero
#: at and below the contract's buffer floor and EXACTLY one at and above
#: its mutable threshold. SMOOTHERSTEP rather than a linear ramp, and
#: for a specific reason: the freeze also checks vertex NORMALS in the
#: immutable region against a 1e-6 dot tolerance, and a frozen vertex
#: sharing a face with a moved one has its normal changed however small
#: the move is. Smootherstep leaves the ramp flat to second order at
#: both ends, so the first moving vertices move by ~1e-4 mm and the
#: normal perturbation they hand their frozen neighbours falls under the
#: tolerance instead of over it.
GATE_FLOOR = rc.BUFFER_LIMB_WEIGHT_FLOOR
GATE_FULL = rc.MUTABLE_LIMB_WEIGHT

#: How far BELOW the contract's allowance a clamped vertex is placed.
#:
#: MEASURED, NOT GUESSED, AND IT IS NOT AN EPSILON ADDED TO A GATE.
#: Clamping to the allowance exactly produced 116 buffer "violations" on
#: candidate c2 at displacements like 31.534405 mm against an allowance
#: of 31.534366 -- over by 0.000039 mm. **Blender stores mesh
#: coordinates as float32.** At a coordinate magnitude of ~1.1 m that is
#: ~1.3e-4 mm of storage precision, so a value written exactly at a
#: bound reads back on either side of it at random.
#:
#: The instrument is right and is not touched: `verify_freeze` compares
#: `>` against the allowance with no tolerance, and it should, because a
#: freeze that forgives is not a freeze. The correction belongs on the
#: authoring side -- aim inside the bound by a margin an order above the
#: storage noise and two below the contract's own 0.01 mm immutable
#: tolerance.
CONTRACT_MARGIN_MM = 0.005

#: RETIRED. NOT RE-TUNED, AND THE DIFFERENCE IS THE WHOLE ENTRY.
#:
#: The reasoning this constant was written under -- "the
#: shoulder-to-wrist chain is 695 mm, so 420 mm reaches past the elbow
#: and still cannot reach the hips, the spine or the legs" -- was
#: measured against the two populations the rule must separate, and it
#: is backwards. From Z3's own probe record for `c2-crest` and the
#: joint that record names (205.4502, 52.619, 1196.2385):
#:
#:   the class criterion 10 exists to CATCH -- the clavicle's
#:   hip-height garment panel, 651 vertices -- lies
#:   **219.060 to 319.547 mm** from the nearer glenohumeral joint;
#:
#:   the class it must IGNORE -- the fingers and the hand -- lies
#:   **705.943 to 752.771 mm** from the same joint.
#:
#: The defect is NEARER than the legitimate geometry. The rule counts a
#: vertex when `distance > T`, so it orders the two classes backwards.
#: `T >= 319.547` catches none of the defect. `T < 219.060` catches the
#: defect and also every arm vertex beyond `T`, because the arm is a
#: connected 695 mm chain rooted at that same joint and occupies the
#: interval continuously -- a `T` low enough to reach the hip panel cuts
#: the arm at mid-humerus. **NO VALUE OF THIS CONSTANT SEPARATES THEM.**
#:
#: The other half of the argument needs no sample at all. Z4 measured
#: this metric on the shipped master and on its own corrected subject --
#: a subject on which `no_limb_weight_outside_envelope` went 2 112 -> 0
#: and `moved_below_the_arm_band` went 651 -> 0 -- and got **3 739 on
#: both**. Two inputs differing by the entire defect, one output. In
#: `factory/motion/controls.py`'s own vocabulary that is a
#: DISCRIMINATION CONTROL FAILED BY CONSTRUCTION.
#:
#: THE VALUE IS KEPT AND THE NAME IS KEPT. A superseded rule is the
#: record of what was measured and when -- the doctrine
#: `gates.SUPERSEDED_GATES` already applies -- and
#: `tests/unit/motion/test_gate_register.py`
#: ::test_the_constant_the_ruling_is_about_still_reads_420 asserts this
#: literal is still in this source, because a ruling against a number
#: that moved is a ruling about nothing. What is removed is the
#: INTEGER: nothing computes a count from it any more, so no reader has
#: to be told again why 3 739 means nothing.
#:
#: Ruled by `z5-gate-register` in `docs/r14/ZYVRAX-GATE-REGISTER.md`
#: section 4; retired here by `z8-findings-cleanup`, which owns no file
#: under `blender_scripts/` and delivers this module as a proposal.
FAR_FROM_SHOULDER_MM = 420.0

#: What replaces it, and what is honestly still uncovered.
#:
#:   1. `moved_below_the_arm_band`, which already exists in the same
#:      function. `ARM_BAND_HALF_MM` is derived from the rig's own
#:      measured z-profile, and it HAS the discriminative power the
#:      radial rule lacks: 651 on the master, 0 on the corrected
#:      subject, on exactly the two inputs the radial rule could not
#:      tell apart. It covers the vertical direction: hips, legs,
#:      lower torso.
#:
#:   2. A residual gap that is UNMEASURED and must be reported as
#:      UNMEASURED, never as covered. Unrelated geometry at ARM HEIGHT
#:      is invisible to a z-band by construction, and it is real: Z4
#:      records the `Neck` group receiving 0.0203 of surrendered
#:      clavicle weight, the same order as the 0.0197 that broke the
#:      Z2-A freeze. The instrument for it is a CHAIN-PERPENDICULAR
#:      distance -- distance from the polyline `Shoulder.head ->
#:      UpperArm.head -> LowerArm.head -> Hand.head -> Hand.tail` --
#:      which, unlike distance-from-joint, does not grow along the arm:
#:      the hand sits at ~0 under it and the neck does not. Its radius
#:      must be MEASURED on the rig and no lane has held the geometry
#:      lease to do it, so it is named and left unmeasured rather than
#:      given a number. One hazard for whoever measures it: the radius
#:      must NOT be calibrated from vertices weighted by the `Shoulder`
#:      bone, which is the known carrier of the hip garment panel --
#:      335 vertices at hip height at 0.82-0.86 `Shoulder` -- and would
#:      inflate the envelope with the very defect it must find.
CRITERION10_SUPERSEDED_BY = (
    "moved_below_the_arm_band",
    "moved_off_the_arm_chain (SPECIFIED, UNMEASURED -- no lane has held "
    "the geometry lease to measure its radius)",
)

#: The refusal this metric now emits in place of an integer. It is a
#: string and not a number ON PURPOSE: a number printed beside a
#: verdict gets read, and this one cannot be.
CRITERION10_RETIREMENT = (
    "RETIRED: this metric cannot separate the class it exists to catch "
    "(219.060-319.547 mm from the nearer glenohumeral joint) from the "
    "class it must ignore (705.943-752.771 mm); the defect is NEARER "
    "than the legitimate geometry, so a greater-than rule orders them "
    "backwards and no threshold separates them. It reported 3 739 on "
    "the shipped master AND 3 739 on Z4's corrected subject -- two "
    "inputs differing by the entire defect, one output. See "
    "docs/r14/ZYVRAX-GATE-REGISTER.md section 4 and "
    "docs/r14/ZYVRAX-FINDINGS-CLEANUP.md section 2.")

#: Half-thickness of the band the horizontal rest arm occupies. The
#: survey's z-profile shows the arm filling z 1131-1240 at rest about a
#: joint at 1196.2385, so 120 mm clears the whole limb with room and
#: anything moving below it is not the arm.
ARM_BAND_HALF_MM = 120.0


def gate_factor(limb_share):
    """Smootherstep from 0 at the buffer floor to 1 at the mutable line."""
    span = GATE_FULL - GATE_FLOOR
    if span <= 0.0:
        return 1.0 if limb_share >= GATE_FULL else 0.0
    u = (float(limb_share) - GATE_FLOOR) / span
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def shoulder_guard_factor(z_mm, lo_mm, hi_mm):
    """How much of the CLAVICLE's influence a vertex at `z_mm` keeps.

    THE DEFECT THIS EXISTS FOR, measured on the shipped master by this
    module's own survey and not inherited from anywhere:

        every arm bone -- UpperArm, LowerArm, Hand and all twelve digit
        bones, both sides -- holds its weight-0.5-and-above vertices in a
        tight band around the arm (z 1133 to 1320). `LeftShoulder` and
        `RightShoulder` do not. They run CONTINUOUSLY from z 1319 down
        to z 984, and 335 vertices at hip height carry 0.82 to 0.86 of
        their weight on the clavicle, outweighing Hips, Spine and Chest
        combined. There is no gap in the histogram, so this is not a
        stray island: it is a front-of-torso panel skinned to the
        clavicle along its whole length.

    The consequence is not theoretical. Rotating the clavicle 10.91 deg
    swings that hem outward and upward, and the region contract cannot
    stop it -- the contract classifies by limb weight, so a limb share
    of 0.86 puts a piece of HIP in the TRANSITION BUFFER with a ~30 mm
    allowance, and the contract's geometric guard can only demote
    mutable to buffer, never buffer to immutable.

    `lo_mm` and `hi_mm` are read from the rig's OWN landmarks --
    `Hips.head` and `Spine.head` -- rather than chosen, and the ramp is
    smootherstep for the same normals reason as `gate_factor`.

    NOTE WHAT THIS IS NOT. It does not edit a single weight, and the
    arm chain's influence is not touched at all: only the clavicle
    bone's contribution is faded, so the axilla and the whole limb still
    receive the full move. It restricts where this lane authors; it does
    not repair the rig, which is not this lane's to repair.
    """
    if hi_mm <= lo_mm:                            # pragma: no cover
        return 1.0
    u = (float(z_mm) - lo_mm) / (hi_mm - lo_mm)
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def gated_displacement(matrix, point, limb_share, max_magnitude=None):
    """The move a vertex actually gets: LBS, gated, and CONTRACT-BOUNDED.

    `max_magnitude` is the region contract's own graded allowance for
    this vertex, in the same units as `point`. `None` means unbounded,
    which only the mutable region gets.

    THE CLAMP IS AUTHORING INSIDE THE DECLARED BOUND, NOT TUNING A GATE.
    The brief's instruction is to author only inside the mutable region
    and the declared transition buffer; the contract states what the
    buffer permits at each limb weight; this respects it per vertex
    rather than hoping a global angle happens to. The gate alone does
    not guarantee it -- smootherstep runs ABOVE the contract's linear
    grading through the middle of the buffer, and at limb share 0.66 a
    24 mm candidate lands 23.766 mm against an allowance of 23.333.
    That is a real 0.43 mm overrun and it was found by this module's own
    unit test before any mesh was touched.

    The consequence is stated rather than hidden: because the buffer's
    position check is satisfied by construction, a PASS on it is not
    independent evidence. The build job reports how many vertices were
    clamped and by how much, because a candidate that clamps thousands
    of vertices is a candidate fighting the contract, and that is the
    number worth reading.
    """
    factor = gate_factor(limb_share)
    if factor == 0.0:
        return (0.0, 0.0, 0.0)
    moved = apply4(matrix, point)
    d = [(moved[i] - point[i]) * factor for i in range(3)]
    if max_magnitude is not None:
        if max_magnitude <= 0.0:
            return (0.0, 0.0, 0.0)
        magnitude = math.sqrt(sum(c * c for c in d))
        if magnitude > max_magnitude:
            scale = max_magnitude / magnitude
            d = [c * scale for c in d]
    return tuple(d)


def max_rise_under_contract(pivot_mm, joint_mm,
                            buffer_max_mm=rc.BUFFER_MAX_DISPLACEMENT_MM):
    """The largest joint rise the region contract's own bound permits.

    DERIVED, not chosen, and it lands where it does for a satisfying
    reason. A buffer vertex fully carried by the arm receives the arm's
    rigid displacement, which for the counter-translated operator is the
    chord `2 r sin(theta/2)`; the contract's largest buffer allowance is
    `BUFFER_MAX_DISPLACEMENT_MM`, so the chord may not exceed it.

    `BUFFER_MAX_DISPLACEMENT_MM` is itself `(598.646 - 534.2) / 2 =
    32.223` rounded up -- the crest correction the shipped master
    implies against Gary's primary bideltoid target. **The bound that
    caps how far the girdle may rise is the same number that says how
    much too wide the crest already is.**
    """
    radius, start = lever(pivot_mm, joint_mm)
    half = float(buffer_max_mm) / (2.0 * radius)
    if half >= 1.0:                                # pragma: no cover
        return max_rise_for_lever(pivot_mm, joint_mm)
    theta = 2.0 * math.asin(half)
    return radius * (math.sin(start + theta) - math.sin(start))


# ---------------------------------------------------------------------
# THE CANDIDATES. Every one states a value for all eight elements.
# ---------------------------------------------------------------------

#: Measured in the survey, on the shipped master, LEFT SIDE, in mm.
#: The right side mirrors these to the sign the survey recorded. They
#: are carried here so the candidate table can state an angle without a
#: Blender session, and the build job RE-MEASURES them from the opened
#: rig and refuses a candidate whose measured rise disagrees.
CLAVICLE_ROOT_MM = (78.8123, 38.9715, 1197.665)
JOINT_MM = (205.4502, 52.619, 1196.2385)
CLAVICLE_LENGTH_MM = 127.3791
CLAVICLE_ROOT_Z_MM = CLAVICLE_ROOT_MM[2]
JOINT_Z_MM = JOINT_MM[2]


def _elevation_candidate(cid, label, rise_mm, evidence,
                         counter_translate=True, extra_unchanged=()):
    theta = elevation_deg_for_rise(rise_mm, CLAVICLE_ROOT_MM, JOINT_MM)
    radius, start = lever(CLAVICLE_ROOT_MM, JOINT_MM)
    lateral = radius * (math.cos(math.radians(theta) + start)
                        - math.cos(start))
    unchanged = [
        "the clavicle ROOT, which Z2-A's T3 measured as correctly placed "
        "on three builds and both sides; it is the pivot, never the thing "
        "that moves",
        f"the {SHOULDER_UPPERARM_GAP_MM} mm Shoulder/UpperArm separation, "
        f"which is a deviation FROM vrchat-humanoid-v2's own co-location "
        f"convention and not a collapse",
        "every vertex weight, and every vertex group; the mesh follows the "
        "rig through the skinning it already has",
        "the head, the face, all 61 shape-key deltas and the Basis",
        "the hand, the four digits and the wrist",
        "the torso below the transition buffer",
    ]
    unchanged.extend(extra_unchanged)
    return {
        "id": cid,
        "label": label,
        "rise_mm": round(rise_mm, 4),
        "theta_deg": round(theta, 5),
        "counter_translate": counter_translate,
        "moves": {
            "clavicle_root_placement": {
                "dz_mm": 0.0,
                "why": "the pivot; Z2-A proved it is not misplaced"},
            "clavicle_endpoint": {
                "rotation_deg": round(theta, 5),
                "dz_mm": round(rise_mm, 4),
                "dx_mm": round(lateral, 4),
                "why": ("one coronal rotation about the root raises the "
                        "acromial end and draws it very slightly medial")},
            "shoulder_joint_height": {
                "dz_mm": round(rise_mm, 4),
                "why": "carried by the clavicle endpoint it sits on"},
            "shoulder_joint_lateral_position": {
                "dx_mm": round(lateral, 4),
                "why": ("the cosine term of the same rotation; not "
                        "authored separately and not tunable on its own")},
            "deltoid_surface_construction": {
                "amount_mm": round(rise_mm, 4),
                "method": ("follows the rig through the mesh's own weights "
                           "(gated LBS); NO independent vertex authoring, "
                           "NO radial rescale, NO target radius"),
                "why": ("MINIMUM. A deltoid authored by hand on top of a "
                        "moved joint is two changes where the board can "
                        "only attribute one")},
            "axilla_construction": {
                "amount_mm": round(rise_mm, 4),
                "method": "rises with the joint; nothing authored",
                "why": ("axilla_shape is a DECLARED REFERENCE GAP -- no "
                        "authoritative primary view exists -- and the "
                        "authority hierarchy says derive the minimum "
                        "anatomically necessary and FLAG it, not author a "
                        "preferred shape and call it necessary")},
            "chest_back_integration": {
                "amount_mm": round(rise_mm, 4),
                "method": ("smootherstep gate across the declared "
                           "transition buffer, zero at the contract's 0.02 "
                           "floor and one at its 0.98 line"),
                "why": ("the seam is blended by the contract's own band, "
                        "and the buffer is not widened to make room")},
            "shoulder_upper_arm_weights": {
                "amount_mm": 0.0,
                "why": ("DELIBERATELY UNCHANGED. Re-weighting is a second, "
                        "larger change, and the freeze checks every "
                        "per-vertex weight: a weight edit would make the "
                        "board unable to say which change did what")},
        },
        "evidence": evidence,
        "deliberately_unchanged": unchanged,
    }


def build_candidates():
    """The board. A NULL, three elevations, and one deliberate contrast."""
    contract_cap = max_rise_under_contract(CLAVICLE_ROOT_MM, JOINT_MM)
    null = {
        "id": "n0-null",
        "label": "NULL — the shipped master, rendered identically",
        "rise_mm": 0.0,
        "theta_deg": 0.0,
        "counter_translate": True,
        "is_null": True,
        "moves": {e: {"dz_mm": 0.0, "why": "nothing is moved"}
                  for e in ELEMENTS},
        "evidence": {
            "kind": "CONTROL",
            "statement": (
                "doing nothing, on the same camera, scale, lighting and "
                "framing as every other column. If a change cannot beat "
                "this board it is not an improvement, and the null is the "
                "only column that can establish that."),
            "sources": ["the shipped master 5.0.0-pc-chainrepair/c15_solved"],
        },
        "deliberately_unchanged": ["everything"],
    }

    c1 = _elevation_candidate(
        "c1-minimum", "MINIMUM — joint +12 mm", 12.0,
        {"kind": "MINIMUM_CHANGE_PROBE",
         "statement": (
             "the smallest elevation worth rendering. MINIMUM IS A "
             "REQUIREMENT, so the board has to contain a move small "
             "enough to lose: at 12 mm the clavicle turns 5.409 deg, "
             "which is inside the range a real clavicle elevates through "
             "without reading as a shrug, and the whole move is a third "
             "of the contract's buffer allowance. If this already changes "
             "the read, nothing larger is justified."),
         "sources": ["region_contract.BUFFER_MAX_DISPLACEMENT_MM = 35.0",
                     "Z2-A T4 root-to-cap gain 0.939-1.000"]})

    c2 = _elevation_candidate(
        "c2-crest", "CREST RESIDUAL — joint +24 mm", 24.0,
        {"kind": "REFERENCE_SILHOUETTE_RESIDUAL",
         "statement": (
             "sized from the reference silhouette's own residual, in the "
             "pose the reference is defined in. In HANG the subject "
             "measures 299.323 mm of crest half-width against the concept "
             "sheet's 267.0 (+32.32) and 234.284 at deltoid-rising "
             "against 247.0 (-12.72), while the acromion row is exact "
             "(+0.60). The shoulder is TOO WIDE LOW and TOO NARROW HIGH: "
             "the mass is in the wrong place, not the wrong amount. A "
             "coronal rotation is the one rigid move that takes width off "
             "the low row and carries it upward, and 24 mm is where the "
             "clavicle chord (24.1 mm) matches the -32.32/+12.72 residual "
             "pair without exceeding either."),
         "sources": [
             "limb_silhouette_probe.SPEC_SILHOUETTE_ROWS (docs/r10 s6, the "
             "concept sheet at the rig's 1741.38 mm stature)",
             "survey_master.json#/silhouette_hang",
             "ZYVRAX-AUTHORITY-HIERARCHY: the concept sheet is PRIMARY for "
             "shoulder cap and deltoid volume"]})

    c3 = _elevation_candidate(
        "c3-contract-cap", f"CONTRACT CAP — joint +{contract_cap:.1f} mm",
        round(contract_cap, 3),
        {"kind": "CONTRACT_BOUND",
         "statement": (
             "the largest elevation Z2-A's region contract permits without "
             "a single seam violation, computed from the contract rather "
             "than chosen: the arm's rigid chord 2 L sin(theta/2) may not "
             "exceed BUFFER_MAX_DISPLACEMENT_MM = 35.0 mm, which is itself "
             "(598.646 - 534.2) / 2 = 32.223 rounded up. The bound that "
             "caps how far the girdle may rise is the same number that "
             "says how much too wide the crest already is. This column "
             "exists so the board contains the ceiling, not so the ceiling "
             "is recommended."),
         "sources": ["region_contract.BUFFER_MAX_DISPLACEMENT_MM",
                     "the contract's own derivation comment"]})

    c4 = _elevation_candidate(
        "c4-swing", "CONTRAST — girdle swings rigidly, joint +24 mm", 24.0,
        {"kind": "DELIBERATE_CONTRAST",
         "statement": (
             "C2's elevation with the counter-translation REMOVED, so the "
             "whole arm chain swings up with the clavicle. This is what "
             "'raise the girdle' does when it is read as a rigid move, "
             "and Gary's ruling asks for candidates rather than an "
             "assumed translation -- so the board should contain one. Its "
             "predictable cost is that the rest pose stops being a T-pose: "
             "the arms come to rest 10.87 deg above horizontal, which is a "
             "different rig rather than a corrected shoulder. Rendered so "
             "that cost is visible instead of argued."),
         "sources": ["Gary's ruling: do not assume the discrepancy is a "
                     "translation",
                     "survey: LeftUpperArm rest elevation 0.000 deg"]},
        counter_translate=False,
        extra_unchanged=["nothing counteracts the swing; that is the point "
                         "of this column"])

    c5 = _elevation_candidate(
        "c5-guarded", "GUARDED — C2 with the clavicle's hip reach faded",
        24.0,
        {"kind": "MEASURED_RIG_DEFECT",
         "statement": (
             "C2 exactly, with ONE difference, so the board can attribute "
             "it. The survey measured that `LeftShoulder` and "
             "`RightShoulder` are the only bones in the whole arm chain "
             "whose influence leaves the arm: they run continuously from "
             "z 1319 down to z 984, and 335 vertices at HIP height carry "
             "0.82-0.86 of their weight on the clavicle -- more than "
             "Hips, Spine and Chest combined. So every elevation "
             "candidate above also flares the front hem of the torso "
             "outward and upward at the hips, which is criterion 10 "
             "failing for a reason that has nothing to do with the "
             "shoulder. This column fades the CLAVICLE's contribution "
             "alone between the rig's own Hips.head and Spine.head, "
             "leaving the arm chain's influence untouched, and asks "
             "whether the shoulder correction still reads once the rig "
             "defect is held still."),
         "sources": ["survey_master.json#/limb_bone_reach",
                     "the rig's own Hips.head and Spine.head landmarks"]},
        extra_unchanged=["not one vertex weight; the clavicle's influence "
                         "is faded in THIS OPERATOR, and the rig is left "
                         "exactly as it was found"])
    c5["shoulder_guard"] = "HIPS_HEAD_TO_SPINE_HEAD"

    c6 = _elevation_candidate(
        "c6-guarded-cap",
        f"GUARDED CAP — joint +{contract_cap:.1f} mm, hip reach faded",
        round(contract_cap, 3),
        {"kind": "BEST_AVAILABLE_ELEVATION",
         "statement": (
             "C3's magnitude with C5's guard, and it exists because "
             "leaving it out would have been a hole in the board. C3 has "
             "the best pair of reference-silhouette residuals of any "
             "column -- deltoid-rising +11.81 and deltoid-crest +20.29 "
             "against the concept sheet, both the smallest measured -- "
             "and it also has the worst clamp count, 1116 vertices held "
             "back by the contract. Both facts have the same cause: the "
             "clamping is concentrated on the clavicle-weighted torso "
             "panel, not on the shoulder. Fading the clavicle's hip reach "
             "should remove most of the clamping AND the hip flare while "
             "keeping the silhouette, so this column asks whether the "
             "largest elevation the contract permits can be taken "
             "cleanly."),
         "sources": ["build_c3-contract-cap.json#/applied",
                     "build_c5-guarded.json#/freeze",
                     "survey_master.json#/limb_bone_reach"]},
        extra_unchanged=["not one vertex weight, exactly as c5-guarded"])
    c6["shoulder_guard"] = "HIPS_HEAD_TO_SPINE_HEAD"

    return [null, c1, c2, c3, c4, c5, c6]


CANDIDATES = None


def candidates():
    global CANDIDATES
    if CANDIDATES is None:
        CANDIDATES = build_candidates()
    return CANDIDATES


def candidate_by_id(cid):
    for candidate in candidates():
        if candidate["id"] == cid:
            return candidate
    raise ShoulderCandidateError(f"no candidate {cid!r}")


def candidate_document(candidate):
    """One candidate as a plain document, ready to hash and to read."""
    missing = [e for e in ELEMENTS if e not in candidate.get("moves", {})]
    if missing:
        raise ShoulderCandidateError(
            f"candidate {candidate.get('id')!r} says nothing about "
            f"{missing}; an element left out of a candidate is an element "
            f"nobody decided about")
    return {
        "schema": SCHEMA,
        "module_version": MODULE_VERSION,
        "id": candidate["id"],
        "label": candidate["label"],
        "moves": {e: candidate["moves"][e] for e in ELEMENTS},
        "evidence": candidate["evidence"],
        "deliberately_unchanged": list(candidate["deliberately_unchanged"]),
        "is_null": bool(candidate.get("is_null")),
    }


def total_move_magnitude_mm(candidate):
    """The largest single translation a candidate applies, in mm.

    MINIMUM IS A REQUIREMENT, not a preference, so the size of a
    candidate is reported beside its result and the candidates are
    ordered by it.
    """
    worst = 0.0
    for element, move in candidate.get("moves", {}).items():
        if isinstance(move, dict):
            for key in ("dz_mm", "dx_mm", "dy_mm", "amount_mm"):
                if move.get(key) is not None:
                    worst = max(worst, abs(float(move[key])))
    return round(worst, 4)


def _sha256_bytes(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()


def digest_document(document):
    """Canonical-JSON sha256, the same way the rest of the repo hashes."""
    payload = json.dumps(document, sort_keys=True, separators=(",", ":"))
    return _sha256_bytes(payload.encode("utf-8"))


# =====================================================================
# BLENDER SIDE. Everything below needs bpy and is excluded from unit
# coverage; the pure layer above is what the unit suite exercises.
# =====================================================================


def _sha256_file(path):                           # pragma: no cover
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _open_verified(src, expect_sha=None):         # pragma: no cover
    """Open a blend and prove WHICH FILE and WHICH CHARACTER it is.

    `factory/avatar/identity.py` on every file this module opens: a red
    test names a defect, not a subject, and `KeyError: 'Ring1.R'` was
    once the procedural body rather than Zyvrax.
    """
    src = Path(src)
    if not src.is_file():
        raise ShoulderCandidateError(f"no such blend: {src}")
    got = _sha256_file(src)
    if expect_sha and got != expect_sha:
        raise ShoulderCandidateError(
            f"sha256 mismatch on {src}: expected {expect_sha}, got {got}")
    bpy.ops.wm.open_mainfile(filepath=str(src))
    identity = rc._identity_record(AVATAR_ID)
    return {"path": str(src), "sha256": got, "identity": identity}


def _evaluated_points():                          # pragma: no cover
    """Every mesh vertex in world space, with its object, evaluated."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    rows = []
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ob.matrix_world
        for i, v in enumerate(me.vertices):
            w = mw @ v.co
            rows.append((ob.name, i, (w.x, w.y, w.z)))
        ev.to_mesh_clear()
    return rows


def _apply_pose(armature, pose_id, anatomy_flexion=None):  # pragma: no cover
    """Strike one named pose. IN MEMORY. Nothing is ever saved posed."""
    entry = POSE_LIBRARY[pose_id]
    bones = armature.data.bones

    def local_axis(bone_name, armature_axis):
        m = bones[bone_name].matrix_local.to_3x3().inverted()
        return (m @ Vector(armature_axis)).normalized()

    previous = {}
    for pb in armature.pose.bones:
        previous[pb.name] = (pb.rotation_mode,
                             tuple(pb.rotation_quaternion),
                             tuple(pb.rotation_euler))
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        for stem, axis, degrees in entry["moves"]:
            name = side + stem
            if name not in armature.pose.bones:
                continue
            if axis == "FLEXION":
                resolved = anatomy_flexion.get(side) if anatomy_flexion else None
                if resolved is None:
                    continue
                vec, flex_sign = resolved
                pb = armature.pose.bones[name]
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion(
                    Vector(vec), math.radians(degrees) * flex_sign)
                continue
            pb = armature.pose.bones[name]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion(
                local_axis(name, axis), math.radians(degrees) * sign)

    bpy.context.view_layer.update()
    return previous


def _clear_pose(armature, previous):              # pragma: no cover
    for pb in armature.pose.bones:
        saved = previous.get(pb.name)
        if saved is None:
            continue
        mode, quat, euler = saved
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = quat
        pb.rotation_mode = mode
        if mode not in ("QUATERNION", "AXIS_ANGLE"):
            pb.rotation_euler = euler
    bpy.context.view_layer.update()


def _flexion_axes(armature):                      # pragma: no cover
    """Which local axis CLOSES this elbow, discovered rather than assumed.

    `arm_sweep` records that local X bends Zyvrax's forearm SIDEWAYS and
    that four sweeps named `elbow` were bending something that is not
    the elbow. The axis that goes on closing wrist-to-shoulder distance
    as the angle rises is the flexion axis.
    """
    out = {}
    for side in ("Left", "Right"):
        upper = armature.pose.bones.get(side + "UpperArm")
        lower = armature.pose.bones.get(side + "LowerArm")
        hand = armature.pose.bones.get(side + "Hand")
        if not (upper and lower and hand):
            continue
        mw = armature.matrix_world
        rest_d = (mw @ hand.head - mw @ upper.head).length
        best = None
        for index, name in enumerate("XYZ"):
            for sign in (1.0, -1.0):
                vec = [0.0, 0.0, 0.0]
                vec[index] = 1.0
                closes = []
                for degrees in (30.0, 60.0, 90.0, 120.0, 150.0):
                    lower.rotation_mode = "QUATERNION"
                    lower.rotation_quaternion = Quaternion(
                        Vector(vec), math.radians(degrees) * sign)
                    bpy.context.view_layer.update()
                    closes.append((mw @ hand.head - mw @ upper.head).length)
                lower.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                bpy.context.view_layer.update()
                monotone = all(b <= a + 1e-6 for a, b in
                               zip(closes, closes[1:]))
                score = rest_d - closes[-1]
                if monotone and (best is None or score > best[0]):
                    best = (score, tuple(vec), sign, name,
                            round(closes[-1] * 1000, 3))
        if best is not None:
            out[side] = (best[1], best[2])
            out[side + "_evidence"] = {
                "axis": best[3], "sign": best[2],
                "closes_wrist_to_shoulder_mm": round(best[0] * 1000, 3),
                "at_150_deg_mm": best[4]}
    return out


def _silhouette(points_xyz, sole_z, pose_label):   # pragma: no cover
    """The section-6 table plus the cap-depth record, POSE CARRIED."""
    rows = probe.half_width_rows(points_xyz, sole_z, probe.RIG_STATURE_MM)
    sep = probe._armature_joint_separation()
    rec = probe.cap_depth_record(rows, sep)
    rec["pose"] = pose_label
    rec["rows"] = rows
    rec["stature_datum_mm"] = probe.RIG_STATURE_MM
    rec["sole_z_m"] = round(sole_z, 5)
    return rec


def _z_profile(rows, z_lo_mm, z_hi_mm, step_mm=5.0, band_mm=3.0):  # pragma: no cover
    """Half-width against height, finely, WITH the object that produced it.

    The section-6 table has nine rows and the shoulder is two of them.
    A defect described as "reads low and stuck" is a defect in the SHAPE
    of this curve, and nine samples cannot show a shape.
    """
    out = []
    z = z_lo_mm
    while z <= z_hi_mm + 1e-9:
        target = z / 1000.0
        best = 0.0
        best_row = None
        n = 0
        for name, index, (x, y, pz) in rows:
            if abs((pz - target) * 1000.0) <= band_mm:
                n += 1
                if abs(x) > best:
                    best = abs(x)
                    best_row = (name, index, round(x * 1000, 3),
                                round(y * 1000, 3), round(pz * 1000, 3))
        out.append({"z_mm": round(z, 3), "samples": n,
                    "half_width_mm": round(best * 1000, 3),
                    "widest": best_row})
        z += step_mm
    return out


def _bone_table(armature):                        # pragma: no cover
    mw = armature.matrix_world
    out = {}
    for bone in armature.data.bones:
        head = mw @ bone.head_local
        tail = mw @ bone.tail_local
        out[bone.name] = {
            "parent": bone.parent.name if bone.parent else None,
            "head_mm": [round(c * 1000, 4) for c in head],
            "tail_mm": [round(c * 1000, 4) for c in tail],
            "length_mm": round((tail - head).length * 1000, 4),
        }
    return out


def _survey_job(args):                            # pragma: no cover
    """Measure the subject before proposing anything about it."""
    opened = _open_verified(args.src, args.expect_sha256 or MASTER_SHA256)
    armature = rc._armature()
    mesh_obj, why = rc._body_mesh()

    rows = _evaluated_points()
    pts = [r[2] for r in rows]
    sole = min(p[2] for p in pts)
    top = max(p[2] for p in pts)

    bones = _bone_table(armature)
    joint_z = bones["LeftUpperArm"]["head_mm"][2]

    regions, shares, totals, inside = rc._classify(mesh_obj)
    counts = rc.region_counts(regions)

    rest_sil = _silhouette(pts, sole, "rest")

    previous = _apply_pose(armature, "arms_down")
    hang_rows = _evaluated_points()
    hang_pts = [r[2] for r in hang_rows]
    hang_sole = min(p[2] for p in hang_pts)
    hang_sil = _silhouette(hang_pts, hang_sole, "hang")
    _clear_pose(armature, previous)

    flexion = _flexion_axes(armature)

    profile = _z_profile(rows, joint_z - 260.0, joint_z + 260.0)

    # Where does the crest number actually come from? The brief's own
    # premise -- that the crest station is measured through jewellery --
    # did not survive Z2-A, and the answer decides what a candidate can
    # possibly move.
    crest = probe.crest_row(rest_sil["rows"])
    crest_z = crest["z_m"]
    provenance = []
    for name, index, (x, y, z) in rows:
        if abs((z - crest_z) * 1000.0) <= probe.BAND_MM:
            provenance.append((abs(x), name, index, x, y, z))
    provenance.sort(reverse=True)
    top_provenance = []
    groups = {g.index: g.name for g in mesh_obj.vertex_groups}
    for absx, name, index, x, y, z in provenance[:12]:
        entry = {"object": name, "vertex": index,
                 "x_mm": round(x * 1000, 3), "y_mm": round(y * 1000, 3),
                 "z_mm": round(z * 1000, 3),
                 "half_width_mm": round(absx * 1000, 3)}
        if name == mesh_obj.name and index < len(mesh_obj.data.vertices):
            v = mesh_obj.data.vertices[index]
            weights = sorted(((g.weight, groups.get(g.group, "?"))
                              for g in v.groups), reverse=True)
            entry["dominant_groups"] = [
                {"group": g, "weight": round(w, 5)} for w, g in weights[:4]]
            entry["region"] = regions[index]
            entry["limb_share"] = round(shares[index], 5)
            entry["distance_from_joint_mm"] = round(math.sqrt(
                sum((a - b / 1000.0) ** 2 for a, b in zip(
                    (x, y, z), bones["LeftUpperArm"]["head_mm"]))) * 1000, 3)
        top_provenance.append(entry)

    # WHERE DOES EACH LIMB BONE'S INFLUENCE ACTUALLY REACH? Asked of the
    # UNTOUCHED MASTER, because the answer is a property of the rig and
    # not of anything this lane did to it. It was asked at all because a
    # candidate's freeze reported 44 frozen vertices whose normals turned
    # at HIP height, 210 mm below the glenohumeral joint, on a girdle
    # edit -- and a shoulder correction has no business being visible
    # there.
    weights = rc._vertex_weights(mesh_obj)
    reach = {}
    for name in sorted(set(rc.limb_bones())
                       & {b.name for b in armature.data.bones}):
        held = [(i, w) for i, row in enumerate(weights)
                if (w := row.get(name, 0.0)) >= 0.5]
        if not held:
            continue
        zs = [rows[i][2][2] * 1000.0 for i, _w in held]
        below = [(i, w) for i, w in held
                 if rows[i][2][2] * 1000.0 < joint_z - ARM_BAND_HALF_MM]
        entry = {"vertices_at_weight_ge_0.5": len(held),
                 "z_min_mm": round(min(zs), 3),
                 "z_max_mm": round(max(zs), 3),
                 "below_the_arm_band": len(below)}
        if below:
            histogram = {}
            for i, _w in held:
                bucket = int(rows[i][2][2] * 1000.0 // 20) * 20
                histogram[bucket] = histogram.get(bucket, 0) + 1
            entry["z_histogram_20mm"] = {
                str(k): histogram[k] for k in sorted(histogram)}
            empty = []
            keys = sorted(histogram)
            for a, b in zip(keys, keys[1:]):
                if b - a > 20:
                    empty.append([a + 20, b])
            entry["empty_z_bands_mm"] = empty
            sample = sorted(below, key=lambda pair: rows[pair[0]][2][2])[:6]
            entry["deepest"] = [
                {"vertex": i,
                 "weight": round(w, 5),
                 "position_mm": [round(c * 1000, 3) for c in rows[i][2]],
                 "mm_below_joint": round(joint_z - rows[i][2][2] * 1000, 3),
                 "region": regions[i],
                 "limb_share": round(shares[i], 5),
                 "all_groups": sorted(weights[i])}
                for i, w in sample]
        reach[name] = entry

    record = {
        "schema": SCHEMA,
        "job": "survey",
        "limb_bone_reach": reach,
        "module_version": MODULE_VERSION,
        "subject": opened,
        "body_mesh": {"name": mesh_obj.name, "why": why,
                      "vertices": len(mesh_obj.data.vertices),
                      "modifiers": [m.type for m in mesh_obj.modifiers],
                      "shape_keys": (len(mesh_obj.data.shape_keys.key_blocks)
                                     if mesh_obj.data.shape_keys else 0)},
        "mesh_extent_mm": {"sole_z": round(sole * 1000, 3),
                           "top_z": round(top * 1000, 3)},
        "region_counts": counts,
        "bones": bones,
        "silhouette_rest": rest_sil,
        "silhouette_hang": hang_sil,
        "pose_comparison": probe.compare_poses("rest", "hang"),
        "flexion_axes": {k: v for k, v in flexion.items()
                         if k.endswith("_evidence")},
        "z_profile": profile,
        "crest_provenance": top_provenance,
        "notes": {
            "rest_is_tpose": ("arm_sweep.POSES['arm.tpose'] is empty, so "
                              "the rig's rest is claimed to be the T-pose; "
                              "the UpperArm direction below is the "
                              "measurement of that claim"),
        },
    }
    for side in ("Left", "Right"):
        head = Vector(bones[side + "UpperArm"]["head_mm"])
        tail = Vector(bones[side + "UpperArm"]["tail_mm"])
        direction = (tail - head).normalized()
        record["notes"][side + "UpperArm_direction"] = [
            round(c, 5) for c in direction]
        record["notes"][side + "UpperArm_elevation_deg"] = round(
            math.degrees(math.asin(max(-1.0, min(1.0, direction.z)))), 3)

    _write(args.out, record)
    return 0


def _limb_group_transforms(armature, candidate):  # pragma: no cover
    """Vertex-group name -> the rigid transform that group receives.

    In METRES, world space, which is the space the mesh is in. The
    reported millimetres are derived from these, never the other way
    round.
    """
    mw = armature.matrix_world
    transforms = {}
    landmarks = {}
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        shoulder = armature.data.bones.get(side + "Shoulder")
        upper = armature.data.bones.get(side + "UpperArm")
        if shoulder is None or upper is None:
            raise ShoulderCandidateError(
                f"{side}Shoulder / {side}UpperArm absent; this is not the "
                f"rig this module was written for")
        pivot = mw @ shoulder.head_local
        joint = mw @ upper.head_local
        pivot_m = (pivot.x, pivot.y, pivot.z)
        joint_m = (joint.x, joint.y, joint.z)
        # RE-DERIVED FROM THIS RIG, not inherited from the table. The
        # table's angle is a statement about the landmarks the survey
        # measured; this one is a statement about the file that is open.
        theta = (0.0 if candidate.get("is_null") else
                 elevation_deg_for_rise(candidate["rise_mm"] / 1000.0,
                                        pivot_m, joint_m))
        pair = girdle_transforms(
            theta, pivot_m, joint_m, sign,
            counter_translate=bool(candidate["counter_translate"]))
        transforms[side + "Shoulder"] = pair["shoulder"]
        for name in rc.limb_bones(sides=(side,)):
            if name == side + "Shoulder":
                continue
            transforms[name] = pair["arm"]
        moved_joint = apply4(pair["shoulder"], joint_m)
        landmarks[side] = {
            "theta_deg_remeasured": round(theta, 6),
            "theta_deg_from_table": candidate["theta_deg"],
            "pivot_mm": [round(c * 1000, 4) for c in pivot_m],
            "joint_before_mm": [round(c * 1000, 4) for c in joint_m],
            "joint_after_mm": [round(c * 1000, 4) for c in moved_joint],
            "joint_rise_mm": round((moved_joint[2] - joint_m[2]) * 1000, 4),
            "joint_lateral_mm": round(
                (abs(moved_joint[0]) - abs(joint_m[0])) * 1000, 4),
            "arm_chord_mm": round(
                rigid_displacement_mm(pair["arm"], joint_m) * 1000, 4),
            "clavicle_length_mm": round(
                (joint - pivot).length * 1000, 4),
        }
    return transforms, landmarks


def _apply_candidate(mesh_obj, armature, candidate, shares,
                     regions):                    # pragma: no cover
    """Move the mesh and the rig by the SAME transform.

    T3 measured that this mesh and this rig agree with each other. That
    agreement is an asset and this function is written to preserve it:
    the armature's edit bones and the mesh's vertices receive the same
    rigid transform, so the corrected subject is as internally
    consistent as the one it came from.
    """
    transforms, landmarks = _limb_group_transforms(armature, candidate)
    if not transforms or candidate.get("is_null"):
        return {"landmarks": landmarks, "moved": 0, "max_move_mm": 0.0,
                "max_move_by_region": {}, "shape_key_blocks": 0}

    mesh = mesh_obj.data
    mw = mesh_obj.matrix_world
    mw_inv = mw.inverted()
    names = {g.index: g.name for g in mesh_obj.vertex_groups}

    # The guard band, READ FROM THE RIG'S OWN LANDMARKS.
    guard = None
    if candidate.get("shoulder_guard") == "HIPS_HEAD_TO_SPINE_HEAD":
        amw = armature.matrix_world
        hips = armature.data.bones.get("Hips")
        spine = armature.data.bones.get("Spine")
        if hips is None or spine is None:
            raise ShoulderCandidateError(
                "the guard band is defined by Hips.head and Spine.head and "
                "this rig has no such bones")
        guard = ((amw @ hips.head_local).z * 1000.0,
                 (amw @ spine.head_local).z * 1000.0)

    deltas = []
    moved = 0
    worst = 0.0
    worst_by_region = {}
    moved_by_region = {}
    clamped = 0
    worst_clamp_mm = 0.0
    extent = [[float("inf"), float("-inf")] for _ in range(3)]
    # `far` is gone with `moved_far_from_shoulder`; see
    # FAR_FROM_SHOULDER_MM.
    low = []
    guarded = 0
    for i, v in enumerate(mesh.vertices):
        weights = {}
        for element in v.groups:
            name = names.get(element.group)
            if name in transforms:
                weights[name] = weights.get(name, 0.0) + element.weight
        if not weights:
            deltas.append(None)
            continue
        world = mw @ v.co
        point = (world.x, world.y, world.z)
        if guard is not None:
            factor = shoulder_guard_factor(world.z * 1000.0, *guard)
            if factor < 1.0:
                weights = {name: (w * factor if name.endswith("Shoulder")
                                  else w)
                           for name, w in weights.items()}
                guarded += 1
        blended = lbs_blend(transforms, weights)
        region = regions[i]
        allowed_mm = rc.allowed_displacement_mm(region, shares[i])
        limit = (None if allowed_mm is None else
                 max(0.0, allowed_mm - CONTRACT_MARGIN_MM) / 1000.0)
        d = gated_displacement(blended, point, shares[i], limit)
        if d == (0.0, 0.0, 0.0):
            deltas.append(None)
            continue
        if limit is not None:
            free = gated_displacement(blended, point, shares[i])
            wanted = math.sqrt(sum(c * c for c in free)) * 1000.0
            got = math.sqrt(sum(c * c for c in d)) * 1000.0
            if wanted - got > 1e-9:
                clamped += 1
                worst_clamp_mm = max(worst_clamp_mm, wanted - got)
        deltas.append(Vector(d))
        moved += 1
        # CRITERION 10 IS A MEASUREMENT, NOT AN OPINION: "weights do not
        # pull unrelated central torso geometry". The way to answer it is
        # to record WHERE the moved vertices are, not to look at a
        # picture and feel reassured.
        position_mm = tuple(c * 1000.0 for c in point)
        for axis in range(3):
            extent[axis][0] = min(extent[axis][0], position_mm[axis])
            extent[axis][1] = max(extent[axis][1], position_mm[axis])
        # `from_joint` -- Euclidean distance to the nearer glenohumeral
        # joint -- IS NO LONGER COMPUTED. It fed `moved_far_from_
        # shoulder` and nothing else, and that metric is RETIRED (see
        # FAR_FROM_SHOULDER_MM). Retiring a metric while still
        # accumulating its rows leaves the number one edit away from
        # being printed again.
        if position_mm[2] < JOINT_MM[2] - ARM_BAND_HALF_MM:
            low.append({"vertex": i,
                        "position_mm": [round(c, 3) for c in position_mm],
                        "limb_share": round(shares[i], 6),
                        "region": region,
                        "mm_below_joint": round(JOINT_MM[2] - position_mm[2],
                                                3),
                        "moved_mm": round(math.sqrt(
                            sum(c * c for c in d)) * 1000.0, 6),
                        "groups": sorted(weights)})
        magnitude = math.sqrt(sum(c * c for c in d)) * 1000.0
        worst = max(worst, magnitude)
        worst_by_region[region] = max(worst_by_region.get(region, 0.0),
                                      magnitude)
        moved_by_region[region] = moved_by_region.get(region, 0) + 1

    # THE BASE MESH AND EVERY SHAPE KEY GET THE SAME DISPLACEMENT.
    # Adding one translation to the Basis and to all 61 deltas leaves
    # every delta EXACTLY unchanged, which is the correct answer for a
    # facial key at a shoulder vertex and is the only answer that cannot
    # silently re-base the other sixty.
    blocks = (mesh.shape_keys.key_blocks if mesh.shape_keys else [])
    for i, delta in enumerate(deltas):
        if delta is None:
            continue
        world = mw @ mesh.vertices[i].co
        mesh.vertices[i].co = mw_inv @ (world + delta)
        for block in blocks:
            bw = mw @ block.data[i].co
            block.data[i].co = mw_inv @ (bw + delta)
    mesh.update()

    # The rig, by the same transform, in the same space.
    previous_mode = bpy.context.object.mode if bpy.context.object else "OBJECT"
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    amw = armature.matrix_world
    amw_inv = amw.inverted()
    for name, matrix in transforms.items():
        bone = armature.data.edit_bones.get(name)
        if bone is None:
            continue
        world_matrix = Matrix([row[:] for row in matrix])
        bone.matrix = amw_inv @ world_matrix @ amw @ bone.matrix
    bpy.ops.object.mode_set(mode="OBJECT")
    if previous_mode not in ("OBJECT",):            # pragma: no cover
        pass

    low.sort(key=lambda row: -row["mm_below_joint"])
    return {"landmarks": landmarks, "moved": moved,
            "shoulder_guard": (
                None if guard is None else
                {"band_mm": [round(guard[0], 4), round(guard[1], 4)],
                 "from": "the rig's own Hips.head and Spine.head",
                 "vertices_faded": guarded,
                 "scope": ("the clavicle bone's contribution only; the arm "
                           "chain's influence is untouched and no weight "
                           "is edited")}),
            "moved_below_the_arm_band": {
                "threshold_mm_below_joint": ARM_BAND_HALF_MM,
                "count": len(low),
                "deepest_mm_below_joint": (round(low[0]["mm_below_joint"], 3)
                                           if low else 0.0),
                "vertices": low[:32],
                "why": ("at rest this arm is horizontal, so anything the "
                        "arm chain carries sits in a band about the joint "
                        "height. A moved vertex well below that band is "
                        "either a stray weight or a garment, and the two "
                        "are very different findings.")},
            "moved_extent_mm": {
                "x": [round(extent[0][0], 3), round(extent[0][1], 3)],
                "y": [round(extent[1][0], 3), round(extent[1][1], 3)],
                "z": [round(extent[2][0], 3), round(extent[2][1], 3)]},
            # THE FIELD NAME SURVIVES; THE INTEGER DOES NOT. Keeping the
            # key means a reader who goes looking for criterion 10's
            # radial answer finds the retirement instead of an absence,
            # and an absence is what a stale consumer reads as "not
            # measured yet". `count` is a STRING so that anything which
            # tries to compare, sum or threshold it fails loudly rather
            # than carrying a number that means nothing.
            "moved_far_from_shoulder": {
                "retired": True,
                "verdict": "NOT_A_MEASURE",
                "threshold_mm": FAR_FROM_SHOULDER_MM,
                "count": CRITERION10_RETIREMENT,
                "superseded_by": list(CRITERION10_SUPERSEDED_BY),
                "why": ("criterion 10 -- 'weights do not pull unrelated "
                        "central torso geometry' -- is answered by "
                        "`moved_below_the_arm_band` in the vertical "
                        "direction. Distance from the glenohumeral "
                        "joint cannot answer it in any direction: the "
                        "arm is a connected 695 mm chain rooted at that "
                        "joint, so distance-from-joint grows along the "
                        "LEGITIMATE geometry and the defect sits nearer "
                        "the joint than the hand does.")},
            "criterion10_residual_gap": {
                "status": "UNMEASURED",
                "what": ("unrelated geometry at ARM HEIGHT is invisible "
                         "to a z-band by construction, and it is real: "
                         "Z4 records the `Neck` group receiving 0.0203 "
                         "of surrendered clavicle weight, the same "
                         "order as the 0.0197 that broke the Z2-A "
                         "freeze."),
                "instrument": ("a CHAIN-PERPENDICULAR distance from the "
                               "polyline Shoulder.head -> UpperArm.head "
                               "-> LowerArm.head -> Hand.head -> "
                               "Hand.tail, which does not grow along "
                               "the arm"),
                "why_unmeasured": ("its radius must be measured on the "
                                   "rig and no lane has held the "
                                   "capacity-1 geometry lease to do "
                                   "it. An unmeasured radius is "
                                   "reported as UNMEASURED and never "
                                   "as covered."),
                "hazard": ("the radius must NOT be calibrated from "
                           "vertices weighted by the `Shoulder` bone. "
                           "That bone carries the hip garment panel -- "
                           "335 vertices at hip height at 0.82-0.86 "
                           "`Shoulder` -- and calibrating from it would "
                           "inflate the envelope with the very defect "
                           "the instrument must find.")},
            "moved_by_region": moved_by_region,
            "max_move_mm": round(worst, 6),
            "max_move_by_region": {k: round(v, 6)
                                   for k, v in worst_by_region.items()},
            "clamped_to_contract_allowance": clamped,
            "worst_clamp_mm": round(worst_clamp_mm, 6),
            "clamp_note": ("a vertex clamped here is one the contract's "
                           "graded buffer allowance would not let move as "
                           "far as the rigid transform asked. A large "
                           "count means the candidate is fighting the "
                           "contract, and the freeze's buffer position "
                           "check cannot be independent evidence because "
                           "this clamp satisfies it by construction."),
            "shape_key_blocks": len(blocks),
            "vertex_groups_driven": sorted(transforms)}


def _measure_all(armature, flexion):              # pragma: no cover
    """Rest and hang silhouettes, both labelled with their pose."""
    rows = _evaluated_points()
    pts = [r[2] for r in rows]
    rest = _silhouette(pts, min(p[2] for p in pts), "rest")

    previous = _apply_pose(armature, "arms_down", flexion)
    hang_rows = _evaluated_points()
    hang_pts = [r[2] for r in hang_rows]
    hang = _silhouette(hang_pts, min(p[2] for p in hang_pts), "hang")
    _clear_pose(armature, previous)
    return rest, hang


def _build_job(args):                             # pragma: no cover
    """Author one candidate, freeze-verify it, measure it, save it."""
    candidate = candidate_by_id(args.candidate)
    refuse_forbidden_operation("shoulder_girdle_coronal_rotation_about_root")
    refuse_translation_magnitude(candidate["rise_mm"])

    opened = _open_verified(args.src, args.expect_sha256 or MASTER_SHA256)
    armature = rc._armature()
    mesh_obj, why = rc._body_mesh()
    regions, shares, totals, inside = rc._classify(mesh_obj)

    before = rc.capture_mesh(mesh_obj)
    applied = _apply_candidate(mesh_obj, armature, candidate, shares,
                               regions)
    after = rc.capture_mesh(mesh_obj)
    freeze = rc.verify_freeze(before, after, regions, shares)
    # WHERE the frozen normals turned, not only how many. A count says a
    # freeze failed; an identity with a position says whether it is a
    # seam artefact at the shoulder or the torso being reshaped, and
    # those are completely different findings.
    joint_m = tuple(c / 1000.0 for c in JOINT_MM)
    context = []
    for row in freeze["checks"]["normals"]["violating_vertices"]:
        index = row["vertex"]
        position = before["positions"][index]
        context.append({
            "vertex": index,
            "angle_deg": row["angle_deg"],
            "position_mm": [round(c * 1000, 3) for c in position],
            "limb_share": round(shares[index], 6),
            "moved_mm": round(rc._dist_mm(position, after["positions"][index]),
                              6),
            "mm_from_glenohumeral_joint": round(1000.0 * math.sqrt(sum(
                (position[k] - (joint_m[k] if k != 0
                                else math.copysign(joint_m[0], position[0])))
                ** 2 for k in range(3))), 3),
        })
    freeze["checks"]["normals"]["context"] = context
    freeze["checks"]["normals"]["interpretation"] = (
        "these vertices did NOT move -- the immutable position count is "
        "zero -- their SHADING NORMALS turned because a neighbour they "
        "share a face with moved. THE FIRST READING OF THIS WAS WRONG "
        "AND IS RECORDED SO IT IS NOT REPEATED: it looked like an "
        "unavoidable seam artefact, on the argument that a surface "
        "cannot be edited without tilting the faces at its boundary. It "
        "is not. Every one of these vertices sits at HIP height, and "
        "`c5-guarded` -- the same 24 mm correction with the clavicle's "
        "measured hip reach faded out -- returns ZERO of them. The check "
        "was right, it can pass, and what it was pointing at was a rig "
        "defect rather than an over-tight threshold. Nothing in the "
        "shared base was changed.")
    del before, after

    flexion = _flexion_axes(armature)
    rest, hang = _measure_all(armature, flexion)

    bones = _bone_table(armature)
    joint_z = bones["LeftUpperArm"]["head_mm"][2]
    rise = joint_z - JOINT_Z_MM
    if candidate["rise_mm"] > 0.0 and rise <= 0.0:
        raise ShoulderCandidateError(
            f"REFUSED: candidate {candidate['id']} asked to RAISE the joint "
            f"by {candidate['rise_mm']} mm and the measured change is "
            f"{rise:.4f} mm. A sign error that lowers the shoulder it was "
            f"asked to raise must not reach a board.")

    out_blend = Path(args.builds_root) / CANDIDATE_DIR_UNDER_BUILDS / (
        candidate["id"] + ".blend")
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    if out_blend.exists():
        out_blend.unlink()
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)

    document = candidate_document(candidate)
    record = {
        "schema": SCHEMA,
        "job": "build",
        "module_version": MODULE_VERSION,
        "candidate": document,
        "candidate_digest": digest_document(document),
        "max_single_move_mm": total_move_magnitude_mm(candidate),
        "source": opened,
        "body_mesh": {"name": mesh_obj.name, "why": why},
        "applied": applied,
        "measured_joint_rise_mm": round(rise, 4),
        "measured_clavicle_root_z_mm": bones["LeftShoulder"]["head_mm"][2],
        "measured_joint_z_mm": joint_z,
        "root_stayed_put": abs(
            bones["LeftShoulder"]["head_mm"][2] - CLAVICLE_ROOT_Z_MM) < 1e-3,
        "freeze": freeze,
        "silhouette_rest": rest,
        "silhouette_hang": hang,
        "bideltoid_hang": bideltoid_verdict(hang["bideltoid_mm"]),
        "bideltoid_rest": bideltoid_verdict(rest["bideltoid_mm"]),
        "pose_comparison_rest_vs_hang": probe.compare_poses("rest", "hang"),
        "output_blend": {"path": str(out_blend),
                         "sha256": _sha256_file(out_blend)},
        "region_counts": rc.region_counts(regions),
        "contract_version": rc.CONTRACT_VERSION,
    }
    _write(args.out, record)
    return 0


# ---------------------------------------------------------------------
# THE BOARD. Same camera, same scale, same lighting, same framing, every
# candidate and every pose, or it is not a comparison.
# ---------------------------------------------------------------------

TILE = 640
CLAY = (0.72, 0.70, 0.68)


def _setup_render():                              # pragma: no cover
    from blender_scripts.authoring.lb_correct import c11_boards as boards

    scene = bpy.context.scene
    boards._setup([o for o in bpy.data.objects if o.type == "MESH"])
    # CLAY, NOT TEXTURE. c11's boards are about colour; this board is
    # about FORM -- a deltoid apex, an axilla and a chest-to-arm seam are
    # exactly what a texture hides.
    shading = scene.display.shading
    shading.color_type = "SINGLE"
    shading.single_color = CLAY
    shading.light = "STUDIO"
    for attribute, value in (("show_cavity", True),
                             ("cavity_type", "BOTH"),
                             ("show_shadows", True),
                             ("show_object_outline", False)):
        try:
            setattr(shading, attribute, value)
        except Exception:
            pass
    return boards


def _render_view(boards, view, out_path):         # pragma: no cover
    yaw, span, target_z = VIEWS[view]
    boards._camera(Vector((0.0, 0.0, target_z)), yaw, span)
    return boards._render(out_path)


def _render_job(args):                            # pragma: no cover
    """Every candidate, every pose, every view, one process, one camera."""
    columns = json.loads(Path(args.columns).read_text(encoding="utf-8"))
    out_dir = Path(args.builds_root) / REVIEW_DIR_UNDER_BUILDS / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = {}
    grid = {}
    for cid in [c["id"] for c in candidates()]:
        blend = columns.get(cid)
        if blend is None:
            raise ShoulderCandidateError(f"no blend column for {cid!r}")
        opened = _open_verified(blend, None)
        boards = _setup_render()
        armature = rc._armature()
        flexion = _flexion_axes(armature)
        for pose_id in POSE_ORDER:
            previous = _apply_pose(armature, pose_id, flexion)
            for view in VIEW_ORDER:
                name = render_key(cid, pose_id, view)
                path = out_dir / name
                _render_view(boards, view, path)
                frames[name] = {
                    "candidate": cid, "pose": pose_id, "view": view,
                    "path": str(path), "sha256": _sha256_file(path),
                    "subject_sha256": opened["sha256"]}
                if view == "shoulder_front":
                    grid[(cid, pose_id)] = str(path)
            _clear_pose(armature, previous)

    sheets = {}
    sheet_dir = Path(args.builds_root) / REVIEW_DIR_UNDER_BUILDS
    cids = [c["id"] for c in candidates()]
    for view in VIEW_ORDER:
        cells = {(cid, pose_id): str(out_dir / render_key(cid, pose_id, view))
                 for cid in cids for pose_id in POSE_ORDER}
        path = sheet_dir / f"z3_sheet_{view}.png"
        sheets[view] = boards._compose(cells, list(POSE_ORDER), cids, path)
        sheets[view]["sha256"] = _sha256_file(path)
        sheets[view]["rows"] = list(POSE_ORDER)
        sheets[view]["columns"] = cids

    expected = expected_frames(cids)
    missing = [name for name in expected if name not in frames]
    record = {
        "schema": SCHEMA,
        "job": "render",
        "module_version": MODULE_VERSION,
        "engine": "BLENDER_WORKBENCH",
        "tile_px": TILE,
        "clay_colour": list(CLAY),
        "views": {k: {"yaw_deg": v[0], "ortho_scale_m": v[1],
                      "target_z_m": v[2]} for k, v in VIEWS.items()},
        "poses": {k: {"label": v["label"],
                      "moves": [[m[0], list(m[1]) if isinstance(m[1], tuple)
                                 else m[1], m[2]] for m in v["moves"]],
                      "provenance": v["provenance"]}
                  for k, v in POSE_LIBRARY.items() if k in POSE_ORDER},
        "pose_substitution": POSE_SUBSTITUTION,
        "columns": columns,
        "frames": frames,
        "frame_count": len(frames),
        "expected_frame_count": len(expected),
        "missing_frames": missing,
        "sheets": sheets,
        "approves": ("nothing. These are pictures. Gary is the visual "
                     "gate and no visual approval is recorded here."),
    }
    _write(args.out, record)
    return 1 if missing else 0


#: The deltoid set: vertices this fully driven by the upper arm, this
#: close to the joint. FIXED AT REST and reused unchanged in every pose,
#: which is what makes the comparison mean anything.
DELTOID_WEIGHT_MIN = 0.9
DELTOID_RADIUS_MM = 150.0
AXILLA_TORSO_RADIUS_MM = 220.0


def _gyration_mm(points):                         # pragma: no cover
    """Radius of gyration: a shape scale INVARIANT UNDER RIGID MOTION.

    This is the property that makes it the right instrument. A candidate
    that merely carries the deltoid to a new place returns exactly
    1.000; anything that moves the number is the skinning changing the
    SHAPE, which is what "preserves volume" is asking about. A
    cross-section area is not invariant that way, and the first version
    of this job proved it the hard way -- see `rejected_instrument`.
    """
    n = len(points)
    if n < 2:
        return None
    cx = sum(p[0] for p in points) / n
    cy = sum(p[1] for p in points) / n
    cz = sum(p[2] for p in points) / n
    total = sum((p[0] - cx) ** 2 + (p[1] - cy) ** 2 + (p[2] - cz) ** 2
                for p in points)
    return math.sqrt(total / n) * 1000.0


def _deform_job(args):                            # pragma: no cover
    """Criteria 7, 8 and 9 as a MEASUREMENT, on a FIXED material set.

    THE FIRST INSTRUMENT WAS REJECTED, AND THE REASON IS RECORDED RATHER
    THAN QUIETLY FIXED. `station_extents` cuts a 5 mm slab
    perpendicular to the arm axis and keeps the connected cluster
    nearest that axis. Near the shoulder the same slab also crosses the
    torso and the garment, and WHICH cluster is nearest the axis changes
    between poses -- so the same station reported hull-area ratios of
    17.3, 47.5 and 0.002 against its own rest pose, and returned EMPTY
    at half the stations. Those are not deformation numbers, they are
    the instrument changing its mind about what it is measuring. It was
    not retuned; it was replaced with one that cannot do that.

    A FIXED SET OF VERTICES, chosen once at rest by weight and distance,
    is followed through every pose. Two numbers come off it:

      radius of gyration -- invariant under rigid motion, so a rigid
      carry scores exactly 1.000 and only real deformation moves it

      the axilla gap -- the minimum distance from that set to the frozen
      torso, which is what closes when a shoulder collapses into the
      armpit
    """
    columns = json.loads(Path(args.columns).read_text(encoding="utf-8"))
    from mathutils import kdtree

    out = {}
    for cid in [c["id"] for c in candidates()]:
        opened = _open_verified(columns[cid], None)
        armature = rc._armature()
        mesh_obj, _why = rc._body_mesh()
        _regions, shares, _totals, _inside = rc._classify(mesh_obj)
        flexion = _flexion_axes(armature)
        mw = armature.matrix_world
        mesh_mw = mesh_obj.matrix_world
        names = {g.index: g.name for g in mesh_obj.vertex_groups}

        # THE FIXED SETS, chosen once, at rest.
        sets = {}
        for side in ("Left", "Right"):
            joint = mw @ armature.data.bones[side + "UpperArm"].head_local
            deltoid, torso = [], []
            for i, v in enumerate(mesh_obj.data.vertices):
                world = mesh_mw @ v.co
                distance = (world - joint).length * 1000.0
                weight = 0.0
                for element in v.groups:
                    if names.get(element.group) == side + "UpperArm":
                        weight = element.weight
                if (weight >= DELTOID_WEIGHT_MIN
                        and distance <= DELTOID_RADIUS_MM):
                    deltoid.append(i)
                elif shares[i] < rc.BUFFER_LIMB_WEIGHT_FLOOR:
                    # NO RADIUS. The first version restricted the frozen
                    # torso to 220 mm of the joint and found TWELVE
                    # qualifying vertices on the right side, then none at
                    # all once a candidate moved the joint 24 mm -- the
                    # gap silently became unmeasurable for four of the six
                    # columns. The reason is the same clavicle
                    # contamination this lane found: almost nothing near
                    # this shoulder has a limb share below 0.02. A
                    # k-d tree finds the nearest frozen vertex without
                    # needing to be told where to look.
                    torso.append(i)
            sets[side] = (deltoid, torso)

        per_pose = {}
        for pose_id in POSE_ORDER:
            previous = _apply_pose(armature, pose_id, flexion)
            rows = _evaluated_points()
            by_index = {index: xyz for name, index, xyz in rows
                        if name == mesh_obj.name}
            sides = {}
            for side, (deltoid, torso) in sets.items():
                dpts = [by_index[i] for i in deltoid if i in by_index]
                tpts = [by_index[i] for i in torso if i in by_index]
                tree = kdtree.KDTree(len(tpts))
                for j, p in enumerate(tpts):
                    tree.insert(Vector(p), j)
                tree.balance()
                gap = None
                for p in dpts:
                    _co, _index, distance = tree.find(Vector(p))
                    if gap is None or distance < gap:
                        gap = distance
                sides[side] = {
                    "deltoid_vertices": len(dpts),
                    "torso_vertices": len(tpts),
                    "gyration_mm": (round(_gyration_mm(dpts), 5)
                                    if dpts else None),
                    "axilla_gap_mm": (round(gap * 1000.0, 5)
                                      if gap is not None else None)}
            per_pose[pose_id] = sides
            _clear_pose(armature, previous)

        rest = per_pose["tpose"]
        for pose_id, sides in per_pose.items():
            for side, row in sides.items():
                base = rest[side]["gyration_mm"]
                row["gyration_ratio_to_rest"] = (
                    round(row["gyration_mm"] / base, 5)
                    if row["gyration_mm"] and base else None)
                row["axilla_gap_rest_mm"] = rest[side]["axilla_gap_mm"]
        out[cid] = {"subject": opened, "per_pose": per_pose,
                    "set_sizes": {s: [len(a), len(b)]
                                  for s, (a, b) in sets.items()}}

    record = {
        "schema": SCHEMA,
        "job": "deform",
        "module_version": MODULE_VERSION,
        "baseline_pose": "tpose",
        "set_definition": {
            "deltoid": (f"UpperArm weight >= {DELTOID_WEIGHT_MIN} and within "
                        f"{DELTOID_RADIUS_MM} mm of the rest joint"),
            "torso": (f"limb share < {rc.BUFFER_LIMB_WEIGHT_FLOOR}, the "
                      f"contract's whole immutable region, with NO radius "
                      f"restriction"),
            "fixed_at": "rest, then followed unchanged through every pose"},
        "rejected_instrument": {
            "name": "limb_silhouette_probe.station_extents hull area",
            "why": ("its connected-cluster choice flips between the arm, "
                    "the torso and the garment as the pose changes, so it "
                    "reported ratios of 17.3, 47.5 and 0.002 against a "
                    "candidate's OWN rest pose and EMPTY at half the "
                    "stations. Replaced rather than retuned; nothing in "
                    "the probe was modified."),
            "evidence": "builds/_agents/z3-shoulder-candidates/logs/"
                        "deform-stations.log"},
        "baseline_note": (
            "THE BASELINE IS THE REST POSE AND THAT MAKES CRITERION 7 "
            "UNFALSIFIABLE HERE. This rig's rest IS the T-pose, so every "
            "T-pose ratio is exactly 1.000 by construction, not by "
            "quality. Criterion 7 -- 'the T-pose does not collapse or "
            "stretch the shoulder' -- cannot fail on this rig, for the "
            "same reason Gary's 90-degree abduction could not: an "
            "undeformed pose deforms nothing. Said rather than scored."),
        "candidates": out,
    }
    _write(args.out, record)
    return 0


def _write(path, record):                         # pragma: no cover
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print("WROTE", path)


JOBS = {"survey": _survey_job, "build": _build_job, "render": _render_job,
        "deform": _deform_job}


def _argv(argv=None):                             # pragma: no cover
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="shoulder_candidates")
    p.add_argument("--job", required=True, choices=sorted(JOBS))
    p.add_argument("--builds-root", default=str(REPO_ROOT / "builds"))
    p.add_argument("--src", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--expect-sha256", default=None)
    p.add_argument("--label", default=None)
    p.add_argument("--candidate", default=None)
    p.add_argument("--columns", default=None)
    args = p.parse_args(argv)
    if args.src is None:
        args.src = str(Path(args.builds_root) / MASTER_UNDER_BUILDS)
    return args


def _run():                                       # pragma: no cover
    """Exit through os._exit past Blender's teardown.

    `blender --background --python X` EXITS 0 WHEN X RAISES -- measured
    on this pin, and a crashed probe that wrote nothing was recorded
    PASSED. Nothing about that is theoretical.
    """
    try:
        args = _argv()
        status = JOBS[args.job](args)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(status))


if __name__ == "__main__":                        # pragma: no cover
    _run()
