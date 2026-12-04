"""S2 production weighting engine (pure math, no bpy).

Deterministic skin weights for the frozen S1 canonical production body
against the frozen `vrchat-humanoid-v2` skeleton fit (digit list from
`skeleton2.FINGERS` / the anatomy contract — four digits, no Ring). This
is the ONLY canonical weighting path — Blender automatic weights and
interactive/MCP edits are never canonical input (they may only inform
reviewed `weight_overrides.json` entries, which re-enter through this
pipeline).

Pipeline (fixed order, every step deterministic):

  1. region masks   — landmark/field-derived body regions gate which
                      bones each vertex may bind to (no cross-limb or
                      cross-digit bleed by construction); every boundary
                      bone carries a taper CEILING falling continuously
                      to 0 at its mask boundary (weights3-1.1.0 — the
                      S2 deformation matrix proved hard cutoffs leave
                      one-edge weight cliffs)
  2. seed           — point-to-bone-segment falloff over allowed bones
  3. smooth         — fixed-iteration Laplacian smoothing over the mesh
                      one-ring, masks re-imposed every pass
  4. overrides      — versioned reviewed corrections from
                      `weight_overrides.json`, applied in listed order
  5. symmetry       — exact bilateral enforcement under the frozen
                      symmetry map with .L/.R bone-name swapping
  6. cap + norm     — dust drop, tie-group-safe cap at <= 4 influences,
                      exact normalization
  7. quantize       — largest-remainder rounding to 1e-6 units so each
                      vertex's decimal weights sum to exactly 1.000000
                      while staying exactly mirrored

Every threshold that shapes a region is DERIVED from the frozen
landmark contract / skeleton fit (so future S3 morphs regenerate
weights that follow the body), or is a frozen constant below. The
generator is a pure function of the four committed canonical inputs
plus `weight_overrides.json`; regenerating twice is byte-identical.

Eye.L / Eye.R intentionally carry no body-mesh weights: production eye
GEOMETRY is not ingested in S1 (see provenance.json); the eye bones
drive the future eyeball meshes (M1B), never the body skin.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from builder.v2 import base_data, symmetry
from builder.v2.skeleton2 import (
    BONE_NAMES_V2, DEFAULT_AVATAR, DIGITS_BY_AVATAR, FINGERS,
    digits_for as skeleton_digits_for,
)
from builder.v2.skeleton_fit import (
    SKELETON_FIT_VERSION,
    fit_hash,
    fit_skeleton,
)

# The skeleton-fit revision the weights are generated against: the
# Gary-approved skelfit-2.0.0 (R1 — anatomical finger joints, thumb
# CMC metacarpal, posterior knee pivot). Upgraded from skelfit-1.0.0
# in R2 together with the knee hinge profile and the thenar rule.
WEIGHTS_FIT_VERSION = SKELETON_FIT_VERSION

# 2.1.0: the m1a-r6 canonical promotion — the knee profile becomes an
# explicit generation input recorded in provenance, and the canonical
# default is "r6-plate" (the dense-knee patellar plate + tendon
# handover approved at GATE-T2); "r4-drop" remains available for the
# historical r4 chain.
# 2.2.0: the m1a-r7 axilla promotion — the axilla profile becomes an
# explicit generation input recorded in provenance, and the canonical
# default is "r7-recess" (GATE-AXILLA); "none" remains for the
# historical r6 chain.
# 2.3.0: the m1b-r8 face promotion (GATE-M1B-TOPO) — no new generator
# rule: the same pipeline regenerates over the r8 mouth topology
# (+21 verts). Every vertex outside the mouth smoothing halo is
# byte-identical to 2.2.0; inside the halo the Head/Neck ramp
# micro-redistributes by <= 0.005 per bone (measured; evidence in
# builds/_review/m1b-r8-face/r8-summary.json).
# 2.4.0: the lb1-r9-body promotion (GATE-LB-TOPO) — no new generator
# rule: the same pipeline regenerates over the reinforced body
# topology (+344 verts: thigh/shin/waist-abdomen/hip-glute rings).
# Hands/fingers, feet, head, neck interface and the entire arm
# components are byte-identical to 2.3.0 on original vertices;
# the smoothing halo around the inserted rings redistributes torso
# weights by <= 0.077 and leg weights by <= 0.0095 per bone (knee
# zone <= 0.002; the r6 hinge and r7 recess contracts re-proven —
# evidence in builds/_review/lb1b0-topology/lb1b0-summary.json).
WEIGHTS_VERSION = "weights3-2.4.0"
OVERRIDES_SCHEMA_VERSION = "weight-overrides-1.0.0"
SKELETON_NAME = "vrchat-humanoid-v2"

# ---- frozen generator constants -------------------------------------
MAX_INFLUENCES = 4            # our production ceiling (Quest-forward)
WEIGHT_EPSILON = 1e-6         # dust threshold before capping
MICRO_UNITS = 1_000_000       # quantization: weights are n/1e6 exactly
SEED_FALLOFF_POWER = 2.0      # inverse-distance falloff exponent
SEED_SOFTENING_M = 0.01       # distance softening (metres)
SMOOTH_PASSES = 12            # fixed Laplacian iterations
SMOOTH_LAMBDA = 0.5           # per-pass blend toward one-ring average
JAW_Y_MARGIN_M = 0.01         # forward of the throat by this much = jaw
FOOT_SIDE_MIN_X = 0.02        # feet are strictly lateral on this body
MCP_ALLOWANCE_RINGS = 2       # hand verts this close to a digit's MCP
                              # set may bind that digit's proximal bone
CHAIN_BLEND_MARGIN_M = 0.10   # near-vertical chains (spine, leg): a bone
                              # is allowed only within its segment's
                              # z-range expanded by this margin
HEAD_NECK_BLEND_FRACTION = 0.3  # head verts blend Neck only below this
                                # fraction of the Head bone's length
# A vertex may carry bones of BOTH sides only near the centerline
# (crotch Hips/UpperLeg blend, sterno-clavicular band). Measured on the
# canonical base and frozen; the contract battery enforces it.
BOTH_SIDE_LIMB_MAX_ABS_X = 0.06
# Mask-boundary tapering (weights3-1.1.0, S2 slice-2 deformation QA
# refinement): a hard mask cutoff puts a full-strength bone one edge
# away from a vertex where that bone is forbidden — a weight CLIFF that
# the slice-2 deformation matrix measured as 7.4x edge stretch at the
# armpit band boundary and ~2.6x at the hip crease. Every boundary bone
# therefore carries a per-vertex CEILING that falls continuously to 0
# at its mask boundary; ceilings scale the seed and cap every smoothing
# pass, so the weight field reaches each boundary at exactly zero.
ARMPIT_FIELD_TAPER_M = 0.09   # inner-armpit arm-bone taper width along
                              # the geodesic field toward the arm/torso
                              # boundary (the armpit crease); calibrated
                              # so the gradient spans several edge rings
                              # of the canonical topology (~2 cm edges)
# ---- weights3-2.0.0 (R2) — knee hinge profile + thenar metacarpal --
# The knee is a HINGE: after smoothing, the UpperLeg/LowerLeg split of
# every leg vertex is redistributed by an axial smoothstep centred on
# the (approved, posterior) skelfit-2.0.0 knee pivot, replacing the
# broad distance-falloff blend (measured 114 mm at 0.8->0.2) with a
# designed anatomical transition. The hinge centre is LOWERED on the
# anterior face (patellar drop): the kneecap/front contour stays
# UpperLeg-dominant and rides the femur, while the posterior tissue
# hinges at the pivot and can compress naturally.
KNEE_HINGE_HALFWIDTH_M = 0.055   # profile window = pivot +/- this
KNEE_PATELLAR_DROP_M = 0.025     # anterior hinge-centre drop
KNEE_ANTERIOR_RAMP_M = 0.05      # y-ramp width for 'how anterior'
# Thenar/first-metacarpal articulation: hand-region vertices near the
# Thumb1 (CMC->MCP metacarpal) segment may bind Thumb1 with a ceiling
# tapering to 0 at this radius — CMC opposition then moves the thenar
# mass, not just the free thumb.
THENAR_RADIUS_M = 0.025
# ---- T2: opt-in "r6-plate" knee profile ----------------------------
# Used ONLY when generating against the m1a-r6 loop-inserted knee
# topology (knee_profile="r6-plate"); the canonical r4 weights keep the
# default "r4-drop" profile byte-for-byte. On the dense knee the
# anterior face carries real patellar anatomy across three dedicated
# loops, so instead of merely dropping the hinge centre the anterior
# UpperLeg share holds a near-rigid PATELLAR PLATE (the kneecap rides
# the femur as one mass) and hands over to LowerLeg across a
# patellar-tendon ramp. The handover is WIDER than R2b's 58 mm: the
# dense knee edges sample the profile's peak slope that the sparse r4
# mesh aliased away (58 mm measured stretch 3.26 at 130 deg on the r6
# mesh); 90 mm measures 2.40 against the frozen 2.8 ceiling while
# keeping the plate fully rigid. Posterior/lateral profile is the
# proven 2.0.0 smoothstep.
KNEE_R6_PLATE_SHARE = 0.90       # UpperLeg share on the plate
KNEE_R6_PLATE_BELOW_M = 0.010    # plate extends this far below the pivot
KNEE_R6_HANDOVER_M = 0.090       # tendon handover width below the plate
KNEE_PROFILES = ("r4-drop", "r6-plate")
# The canonical revision's knee profile (m1a-r6 promotion, GATE-T2).
CANONICAL_KNEE_PROFILE = "r6-plate"
# ---- m1a-r7: opt-in "r7-recess" axilla profile ---------------------
# Used ONLY when generating against the axilla loop-inserted +
# recessed geometry (axilla_profile="r7-recess"); the canonical r6
# weights keep the default "none" byte-for-byte. The T-pose web
# investigation measured torso-flank skin 5-13 cm below the shoulder
# carrying 40-92% arm-follow — the membrane. On the r6 mesh a
# depth-ramped ceiling broke the frozen 2.8 stretch ceiling (measured
# 2.92 at the first visible improvement) because the flat pit gave the
# steeper transition no rest length; the r7 recess + fold rings
# provide the slack. TORSO-region vertices get their combined
# arm-bone ceiling ramped from 1.0 (at shoulder_head_z - Z0) down to
# MIN (below shoulder_head_z - Z1); imposed BEFORE smoothing so the
# 12 passes spread the gradient over the (now denser) rings.
# Frozen from the bounded m1a-r7 sweep: min 0.27 with the 25->100 mm
# ramp is the deepest cut that keeps the approved shoulder envelope
# green (overhead 2.64 vs the 2.7 pin; min 0.22 measured 2.74 and
# min 0.15 broke the frozen 2.8 ceiling at 3.26).
AXILLA_RECESS_Z0_M = 0.025
AXILLA_RECESS_Z1_M = 0.10
AXILLA_RECESS_MIN = 0.27
AXILLA_ARM_BONES = ("Shoulder", "UpperArm", "LowerArm", "Hand")
AXILLA_PROFILES = ("none", "r7-recess")
# The canonical revision's axilla profile (m1a-r7 promotion,
# GATE-AXILLA); "none" remains available for the historical r6 chain.
CANONICAL_AXILLA_PROFILE = "r7-recess"
# weights3-1.2.0 (GATE-S2 visual-refinement pass): the 1.1.0 crease
# taper let arm-bone ceilings fall to ~0 on arm skin near the crease —
# that skin stayed with the chest while the raised arm swept away,
# caving a visible V-pinch into the axilla (measured -12 mm local
# collapse at 130 deg overhead). Two deterministic changes:
#  1. the crease profile is a SMOOTHSTEP (3t^2-2t^3), which narrows the
#     half-weight LBS-collapse shelf while keeping both ends smooth;
#  2. the arm-side ceiling is FLOORED at the same z-ramp the torso-side
#     shoulder band uses, so skin on the arm always follows the arm at
#     least as strongly as the adjacent torso skin does — the fold
#     relocates to the chest wall where it reads as anatomy, and the
#     two sides of the crease stay continuous by construction.

# Lowercase landmark keys for the product digit list. Literal so
# AST-based invariant tests can read the binding.
#
# PER AVATAR, like `skeleton2.DIGITS_BY_AVATAR`. `_DIGITS` is
# DEFAULT_AVATAR's list and `digits_for()` answers for any avatar, so a
# character with a different hand does not need this module edited --
# and, more to the point, cannot break it on import.
_DIGIT_BONE = {
    "thumb": "Thumb", "index": "Index", "middle": "Middle",
    "ring": "Ring", "little": "Little",
}
_DIGITS = ("thumb", "index", "middle", "little")


def digits_for(avatar_id: str = DEFAULT_AVATAR) -> tuple[str, ...]:
    """This module's lowercase landmark keys for one avatar."""
    bone_to_key = {bone: key for key, bone in _DIGIT_BONE.items()}
    missing = [b for b in skeleton_digits_for(avatar_id)
               if b not in bone_to_key]
    if missing:
        raise KeyError(
            f"weights3 has no landmark key for {missing!r}; add it to "
            f"_DIGIT_BONE")
    return tuple(bone_to_key[b] for b in skeleton_digits_for(avatar_id))


# LITERAL AGAINST LITERAL. `DIGITS_BY_AVATAR` is a literal in
# skeleton2 and `_DIGITS` is a literal here, so this touches no
# contract file. Whether either matches the CONTRACT is checked when
# that avatar is selected -- calling `digits_for()` here would read
# lord-zyvrax's contract at import and take the whole chain down with
# it, which is the defect this parameterisation exists to remove.
assert _DIGITS == tuple(
    b.lower() for b in DIGITS_BY_AVATAR[DEFAULT_AVATAR]), (
    f"weights3._DIGITS {_DIGITS!r} diverges from "
    f"skeleton2.DIGITS_BY_AVATAR[{DEFAULT_AVATAR!r}] "
    f"{DIGITS_BY_AVATAR[DEFAULT_AVATAR]!r}"
)
_SIDES = (".L", ".R")

ARM_BONES = tuple(
    prefix + side
    for side in _SIDES
    for prefix in ("Shoulder", "UpperArm", "LowerArm", "Hand")
) + tuple(
    f"{finger}{i}{side}" for side in _SIDES for finger in FINGERS for i in (1, 2, 3)
)
LEG_BONES = tuple(
    prefix + side
    for side in _SIDES
    for prefix in ("UpperLeg", "LowerLeg", "Foot", "Toe")
)
EYE_BONES = ("Eye.L", "Eye.R")

# Human-readable register of every mask rule the generator can apply;
# provenance records rule ids per vertex, `--explain` prints these.
MASK_RULES = {
    "digit-ball": "vertex lies in the BFS digit ball (9 rings) of this "
                  "digit's fingertip -> bind only this digit's 3 bones + Hand",
    "hand-field": "geodesic field from the middle fingertip <= the mean "
                  "field over the wrist landmark ring -> hand region "
                  "(Hand + LowerArm)",
    "hand-mcp-allowance": "hand vertex within 2 BFS rings of a digit's "
                          "MCP landmark set -> additionally allow that "
                          "digit's proximal phalanx bone",
    "thenar-metacarpal": "hand vertex within the thenar radius of the "
                         "Thumb1 (CMC->MCP) metacarpal segment -> "
                         "additionally allow Thumb1 with a ceiling "
                         "tapering smoothly to 0 at the radius, so CMC "
                         "opposition articulates the thenar mass",
    "knee-hinge-profile": "leg vertex carrying UpperLeg/LowerLeg weight "
                          "-> after smoothing, the UpperLeg:LowerLeg "
                          "split is redistributed by an axial smoothstep "
                          "centred on the posterior knee pivot (window "
                          "pivot +/- halfwidth), with the hinge centre "
                          "lowered on the anterior face so the patellar "
                          "contour stays with the femur while the "
                          "posterior tissue compresses at the pivot",
    "arm-field": "geodesic field <= the mean field over the shoulder "
                 "landmark ring -> arm region (Shoulder/UpperArm/"
                 "LowerArm/Hand)",
    "armpit-upperchest": "arm vertex in the armpit/deltoid band (field "
                         "within the taper width of the arm/torso "
                         "boundary, or above the shoulder-ring minimum) "
                         "-> additionally allow UpperChest",
    "armpit-crease-taper": "inner-armpit arm vertex (below the "
                           "UpperChest bone head, inboard of the "
                           "shoulder joint, within the field taper width "
                           "of the arm/torso boundary) -> arm-chain "
                           "bone ceilings follow a smoothstep toward the "
                           "crease but never drop below the shoulder-"
                           "band z-ramp (the torso side's own arm-bone "
                           "ceiling), so arm skin always follows the arm "
                           "at least as strongly as the adjacent torso "
                           "skin — no caved axilla, no one-edge cliff",
    "head-z": "z >= the Head bone head (head_base centroid) -> head "
              "region: Head, plus Neck only in the lower blend band "
              "(below head_base + 0.3x the Head bone length) — the "
              "skull/face above it is rigid to Head",
    "jaw-forward": "vertex in the neck z-band but forward of the throat "
                   "(y < min y over neck_base - margin) is jaw/chin -> "
                   "head region (Head + Neck)",
    "neck-z": "neck_base <= z < head_base -> neck region (Neck + Head + "
              "UpperChest)",
    "shoulder-band": "torso/neck vertex near a shoulder (per-side "
                     "geodesic field below the clavicle-ring mean, z "
                     "above the Chest bone head) -> additionally allow "
                     "that side's Shoulder + UpperArm with a ceiling "
                     "that tapers to 0 toward the clavicle field cut "
                     "and down toward the Spine bone head (arm raises "
                     "drag side-rib skin; no band-edge cliff)",
    "foot-z": "z <= the Foot bone head (ankle centroid) -> foot region "
              "(Foot + LowerLeg + Toe), side by x sign",
    "toes-ball-y": "foot vertex with y <= the Toe bone head (ball "
                   "centroid) -> toes region (Toe + Foot)",
    "crotch-centerline": "z <= hip and |x| <= the centerline band -> "
                         "crotch region (Hips + both UpperLegs, ceilings "
                         "by the shared z-window/centerline-band "
                         "formulas, so the crotch blends seamlessly into "
                         "both inner thighs)",
    "leg-z": "z <= the UpperLeg bone head (hip centroid) -> leg region "
             "(UpperLeg/LowerLeg/Foot + Hips), side by x sign; each "
             "bone's ceiling tapers to 0 across its segment z-window "
             "margin, and the OPPOSITE UpperLeg is allowed near the "
             "centerline with a ceiling tapering to 0 at the both-side "
             "band edge (smooth inner-thigh/crotch continuity)",
    "torso-default": "remaining vertices -> torso region (Hips/Spine/"
                     "Chest/UpperChest/Neck); each spine bone's ceiling "
                     "tapers to 0 across its segment z-window margin",
    "pelvis-upperleg": "torso vertex within the UpperLeg segment "
                       "z-window -> additionally allow UpperLeg bones "
                       "with ceilings tapering to 0 at the window top "
                       "(hip crease) and at the opposite side's "
                       "centerline-band edge",
}


# ---- small geometry helpers -----------------------------------------

def mirror_bone(name: str) -> str:
    if name.endswith(".L"):
        return name[:-2] + ".R"
    if name.endswith(".R"):
        return name[:-2] + ".L"
    return name


def point_segment_distance(p, a, b) -> float:
    """Distance from point p to segment a-b (exact-mirror-safe)."""
    ax, ay, az = a
    abx, aby, abz = b[0] - ax, b[1] - ay, b[2] - az
    apx, apy, apz = p[0] - ax, p[1] - ay, p[2] - az
    denom = abx * abx + aby * aby + abz * abz
    if denom <= 0.0:
        return math.sqrt(apx * apx + apy * apy + apz * apz)
    t = (apx * abx + apy * aby + apz * abz) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = apx - t * abx
    dy = apy - t * aby
    dz = apz - t * abz
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _mean_field(field, indices) -> float:
    return sum(field[i] for i in indices) / len(indices)


# ---- stage 1: region masks ------------------------------------------

def build_masks(base: dict, landmarks: dict, sym: dict, layout: dict) -> dict:
    """Deterministic per-vertex region masks with taper CEILINGS.

    Returns {"regions": [str], "rules": [[rule ids]], "allowed":
    [sorted bone lists], "ceilings": [{bone: ceiling}], "cuts": {...}}.
    A bone is allowed where its ceiling > 0; the ceiling (0, 1] falls
    continuously to 0 at every mask boundary so the weight field can
    never form a one-edge cliff. Every threshold derives from the
    frozen landmark/skeleton-fit data (left side only, so both sides
    compare against bitwise-identical cuts and the masks mirror
    exactly); every vertex keeps at least one ceiling-1 bone.
    """
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    sets = landmarks["sets"]
    bones = layout["bones"]
    adjacency = symmetry.vertex_adjacency(len(verts), faces)

    tips = symmetry.find_fingertips(verts, adjacency, landmarks)
    field = {
        ".L": symmetry.geodesic_field(verts, adjacency, tips["left"]["middle"]),
        ".R": symmetry.geodesic_field(verts, adjacency, tips["right"]["middle"]),
    }

    # All cuts derive from LEFT-side data: the right-side field values
    # are bitwise mirror-identical, so one shared cut keeps the masks
    # exactly symmetric (a per-side mean would differ by float ulps).
    wrist_cut = _mean_field(field[".L"], sets["wrist.L"])
    arm_cut = _mean_field(field[".L"], sets["shoulder.L"])
    armpit_lo = min(field[".L"][i] for i in sets["shoulder.L"])
    clavicle_cut = _mean_field(field[".L"], sets["clavicle.L"])
    head_base_z = bones["Head"]["head"][2]
    neck_base_z = bones["Neck"]["head"][2]
    jaw_y_cut = min(verts[i][1] for i in sets["neck_base"]) - JAW_Y_MARGIN_M
    ankle_z = bones["Foot.L"]["head"][2]
    ball_y = bones["Toe.L"]["head"][1]
    hip_z = bones["UpperLeg.L"]["head"][2]
    center_band = symmetry.CENTERLINE_MAX_ABS_X
    head_neck_blend_max_z = bones["Head"]["head"][2] + HEAD_NECK_BLEND_FRACTION * (
        bones["Head"]["tail"][2] - bones["Head"]["head"][2]
    )
    spine_head_z = bones["Spine"]["head"][2]
    upperchest_head_z = bones["UpperChest"]["head"][2]
    shoulder_joint_x = bones["Shoulder.L"]["tail"][0]
    armpit_taper_lo = arm_cut - ARMPIT_FIELD_TAPER_M
    upperchest_allow_lo = min(armpit_lo, armpit_taper_lo)
    band_x = BOTH_SIDE_LIMB_MAX_ABS_X

    def clamp01(v: float) -> float:
        return 0.0 if v <= 0.0 else (1.0 if v >= 1.0 else v)

    def smoothstep01(v: float) -> float:
        t = clamp01(v)
        return t * t * (3.0 - 2.0 * t)

    def band_z_ramp(z: float) -> float:
        """The shoulder-band z factor — shared by the torso band and
        the arm-side crease floor so both sides of the crease agree."""
        return clamp01((z - spine_head_z) / (upperchest_head_z - spine_head_z))

    def z_window(bone_name: str):
        head_z = bones[bone_name]["head"][2]
        tail_z = bones[bone_name]["tail"][2]
        lo = min(head_z, tail_z) - CHAIN_BLEND_MARGIN_M
        hi = max(head_z, tail_z) + CHAIN_BLEND_MARGIN_M
        return lo, hi

    spine_windows = {name: z_window(name) for name in
                     ("Hips", "Spine", "Chest", "UpperChest", "Neck")}
    lowerleg_window = z_window("LowerLeg.L")
    foot_window = z_window("Foot.L")
    upperleg_window = z_window("UpperLeg.L")

    def window_taper(z: float, window) -> float:
        """1 over the bone's own segment span, falling linearly to 0
        across the CHAIN_BLEND_MARGIN_M overhang at each end."""
        lo, hi = window
        return clamp01(min(
            (z - lo) / CHAIN_BLEND_MARGIN_M, (hi - z) / CHAIN_BLEND_MARGIN_M
        ))

    def upperleg_ceilings(x: float, z: float) -> dict[str, float]:
        """Both UpperLegs near the centerline, the far side tapering to
        0 at the both-side band edge; exactly mirror-symmetric in x."""
        wz = window_taper(z, upperleg_window)
        if wz <= 0.0:
            return {}
        out = {}
        left = wz * clamp01((band_x + x) / band_x)
        right = wz * clamp01((band_x - x) / band_x)
        if left > 0.0:
            out["UpperLeg.L"] = left
        if right > 0.0:
            out["UpperLeg.R"] = right
        return out

    digit_ball: dict[tuple[str, str], set[int]] = {}
    for side_key, side in (("left", ".L"), ("right", ".R")):
        for digit in _DIGITS:
            digit_ball[(digit, side)] = symmetry.bfs_ball(
                adjacency, tips[side_key][digit], symmetry.DIGIT_BALL_RINGS
            )
    vertex_digit: dict[int, tuple[str, str]] = {}
    for key, ball in sorted(digit_ball.items()):
        for v in ball:
            vertex_digit[v] = key

    # Hand-region MCP allowance balls (grown from the landmark sets).
    mcp_ball: dict[tuple[str, str], set[int]] = {}
    for side in _SIDES:
        for digit in _DIGITS:
            grown = set(sets[f"{digit}_mcp{side}"])
            for _ in range(MCP_ALLOWANCE_RINGS):
                nxt: set[int] = set()
                for v in grown:
                    nxt.update(adjacency[v])
                grown |= nxt
            mcp_ball[(digit, side)] = grown

    regions: list[str] = []
    rules: list[list[str]] = []
    allowed: list[list[str]] = []
    ceilings: list[dict[str, float]] = []

    for i, (x, y, z) in enumerate(verts):
        fl, fr = field[".L"][i], field[".R"][i]
        side = ".L" if fl < fr else ".R"
        f_side = fl if side == ".L" else fr
        vrules: list[str] = []
        ceil: dict[str, float] = {}

        if i in vertex_digit:
            digit, dside = vertex_digit[i]
            region = f"digit-{digit}{dside}"
            vrules.append("digit-ball")
            prefix = _DIGIT_BONE[digit]
            ceil = {f"{prefix}{n}{dside}": 1.0 for n in (1, 2, 3)}
            ceil["Hand" + dside] = 1.0
        elif f_side <= wrist_cut:
            region = "hand" + side
            vrules.append("hand-field")
            ceil = {"Hand" + side: 1.0, "LowerArm" + side: 1.0}
            for digit in _DIGITS:
                if i in mcp_ball[(digit, side)]:
                    vrules.append("hand-mcp-allowance")
                    ceil[f"{_DIGIT_BONE[digit]}1{side}"] = 1.0
            thumb1 = bones["Thumb1" + side]
            thenar_d = point_segment_distance(
                (x, y, z), tuple(thumb1["head"]), tuple(thumb1["tail"])
            )
            if thenar_d < THENAR_RADIUS_M:
                vrules.append("thenar-metacarpal")
                factor = smoothstep01(
                    (THENAR_RADIUS_M - thenar_d) / THENAR_RADIUS_M
                )
                key = "Thumb1" + side
                ceil[key] = max(ceil.get(key, 0.0), factor)
        elif f_side <= arm_cut:
            region = "arm" + side
            vrules.append("arm-field")
            x_side = x if side == ".L" else -x
            crease = 1.0
            if (
                f_side > armpit_taper_lo
                and z < upperchest_head_z
                and x_side < shoulder_joint_x
            ):
                vrules.append("armpit-crease-taper")
                ramp = smoothstep01(
                    (arm_cut - f_side) / ARMPIT_FIELD_TAPER_M
                )
                crease = max(ramp, band_z_ramp(z))
            for prefix in ("Shoulder", "UpperArm", "LowerArm", "Hand"):
                if crease > 0.0:
                    ceil[prefix + side] = crease
            if f_side >= upperchest_allow_lo:
                vrules.append("armpit-upperchest")
                ceil["UpperChest"] = 1.0
        elif z >= head_base_z:
            region = "head"
            vrules.append("head-z")
            ceil = {"Head": 1.0}
            if z < head_neck_blend_max_z:
                ceil["Neck"] = 1.0
        elif z >= neck_base_z and y < jaw_y_cut:
            region = "head"
            vrules.append("jaw-forward")
            ceil = {"Head": 1.0, "Neck": 1.0}
        elif z >= neck_base_z:
            region = "neck"
            vrules.append("neck-z")
            ceil = {"Neck": 1.0, "Head": 1.0, "UpperChest": 1.0}
        elif z <= ankle_z:
            if abs(x) <= FOOT_SIDE_MIN_X:  # pragma: no cover - geometry guard
                raise ValueError(
                    f"vertex {i} at z <= ankle but |x| <= {FOOT_SIDE_MIN_X}; "
                    "the foot side split no longer holds on this geometry"
                )
            fside = ".L" if x > 0.0 else ".R"
            if y <= ball_y:
                region = "toes" + fside
                vrules.append("toes-ball-y")
                ceil = {"Toe" + fside: 1.0, "Foot" + fside: 1.0}
            else:
                region = "foot" + fside
                vrules.append("foot-z")
                ceil = {"Foot" + fside: 1.0, "LowerLeg" + fside: 1.0,
                        "Toe" + fside: 1.0}
        elif z <= hip_z:
            if abs(x) <= center_band:
                region = "crotch"
                vrules.append("crotch-centerline")
            else:
                region = "leg" + (".L" if x > 0.0 else ".R")
                vrules.append("leg-z")
            lside = ".L" if x > 0.0 else ".R"
            ceil = dict(upperleg_ceilings(x, z))
            for bone, window in (
                ("LowerLeg" + lside, lowerleg_window),
                ("Foot" + lside, foot_window),
                ("Hips", spine_windows["Hips"]),
            ):
                t = window_taper(z, window)
                if t > 0.0:
                    ceil[bone] = t
            # exactly-centered vertices keep both lower legs symmetric
            if x == 0.0:  # pragma: no cover - no such verts below hip_z
                t = window_taper(z, lowerleg_window)
                if t > 0.0:
                    ceil["LowerLeg.L"] = ceil["LowerLeg.R"] = t
        else:
            region = "torso"
            vrules.append("torso-default")
            for name, window in spine_windows.items():
                t = window_taper(z, window)
                if t > 0.0:
                    ceil[name] = t
            ul = upperleg_ceilings(x, z)
            if ul:
                vrules.append("pelvis-upperleg")
                ceil.update(ul)

        if region in ("torso", "neck"):
            band_zf = band_z_ramp(z)
            if band_zf > 0.0:
                for band_side in _SIDES:
                    band_ff = clamp01(
                        (clavicle_cut - field[band_side][i])
                        / (clavicle_cut - arm_cut)
                    )
                    factor = band_zf * band_ff
                    if factor > 0.0:
                        vrules.append("shoulder-band")
                        ceil["Shoulder" + band_side] = factor
                        ceil["UpperArm" + band_side] = factor

        if not ceil:  # pragma: no cover - rule bug guard
            raise ValueError(f"vertex {i} received an empty bone mask")
        if max(ceil.values()) < 1.0:
            raise ValueError(
                f"vertex {i} has no full-strength bone (ceilings {ceil}) — "
                "the taper rules left it without an anchor"
            )
        regions.append(region)
        rules.append(vrules)
        allowed.append(sorted(ceil))
        ceilings.append(ceil)

    # Hard guarantee: masks AND ceilings mirror exactly under the map.
    partner = sym["partner"]
    for i, p in enumerate(partner):
        mirrored = {mirror_bone(b): c for b, c in ceilings[i].items()}
        if mirrored != ceilings[p]:
            raise ValueError(
                f"mask symmetry violation at vertex {i} <-> {p}: "
                f"{ceilings[i]} vs {ceilings[p]}"
            )

    cuts = {
        "wrist_field_cut": wrist_cut,
        "arm_field_cut": arm_cut,
        "armpit_field_lo": armpit_lo,
        "armpit_taper_lo": armpit_taper_lo,
        "upperchest_allow_lo": upperchest_allow_lo,
        "clavicle_field_cut": clavicle_cut,
        "head_base_z": head_base_z,
        "neck_base_z": neck_base_z,
        "jaw_y_cut": jaw_y_cut,
        "ankle_z": ankle_z,
        "ball_y": ball_y,
        "hip_z": hip_z,
        "centerline_band_x": center_band,
        "both_side_band_x": band_x,
        "head_neck_blend_max_z": head_neck_blend_max_z,
        "shoulder_band_z_lo": spine_head_z,
        "shoulder_band_z_hi": upperchest_head_z,
        "shoulder_joint_x": shoulder_joint_x,
        "chain_blend_margin_m": CHAIN_BLEND_MARGIN_M,
        "armpit_field_taper_m": ARMPIT_FIELD_TAPER_M,
    }
    return {
        "regions": regions,
        "rules": rules,
        "allowed": allowed,
        "ceilings": ceilings,
        "cuts": cuts,
        "adjacency": adjacency,
        "digit_ball": digit_ball,
    }


# ---- stage 2: seed ---------------------------------------------------

def seed_weights(verts, ceilings, layout: dict) -> list[dict[str, float]]:
    """Inverse-distance falloff to each allowed bone's segment, scaled
    by the mask ceiling so every boundary is approached at zero."""
    bones = layout["bones"]
    segments = {
        name: (tuple(info["head"]), tuple(info["tail"]))
        for name, info in bones.items()
    }
    result: list[dict[str, float]] = []
    for i, p in enumerate(verts):
        raw: dict[str, float] = {}
        for name, ceiling in ceilings[i].items():
            head, tail = segments[name]
            d = point_segment_distance(p, head, tail)
            value = ceiling * (1.0 / (d + SEED_SOFTENING_M)) ** SEED_FALLOFF_POWER
            if value > 0.0:
                raw[name] = value
        total = sum(raw.values())
        if total <= 0.0:  # pragma: no cover - anchor bone is full strength
            raise ValueError(f"vertex {i} seeded zero total weight")
        result.append({name: value / total for name, value in raw.items()})
    return result


# ---- stage 3: smoothing ---------------------------------------------

def smooth_weights(weights, adjacency, ceilings) -> list[dict[str, float]]:
    """Fixed-iteration Laplacian smoothing; the mask ceilings are
    re-imposed every pass (a hard mask is a 0/1 ceiling), so smoothing
    can neither re-grow a cliff at a boundary nor leak past it."""
    current = weights
    for _ in range(SMOOTH_PASSES):
        nxt: list[dict[str, float]] = []
        for v, own in enumerate(current):
            ring = adjacency[v]
            inv = 1.0 / len(ring)
            mixed: dict[str, float] = {}
            for name, ceiling in ceilings[v].items():
                acc = 0.0
                for n in ring:
                    acc += current[n].get(name, 0.0)
                value = (1.0 - SMOOTH_LAMBDA) * own.get(name, 0.0) \
                    + SMOOTH_LAMBDA * acc * inv
                if value > ceiling:
                    value = ceiling
                if value > 0.0:
                    mixed[name] = value
            total = sum(mixed.values())
            if total <= 0.0:  # pragma: no cover - own-weight term is positive
                raise ValueError(f"vertex {v} lost all weight during smoothing")
            nxt.append({name: w / total for name, w in mixed.items()})
        current = nxt
    return current


# ---- stage 3.5: knee hinge profile (weights3-2.0.0) -----------------

def _smoothstep01(t: float) -> float:
    t = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


def _knee_posterior_share(z: float, kz: float) -> float:
    """The proven 2.0.0 posterior/lateral hinge: smoothstep centred at
    the pivot over the +/- halfwidth window."""
    return _smoothstep01(
        (z - (kz - KNEE_HINGE_HALFWIDTH_M)) / (2.0 * KNEE_HINGE_HALFWIDTH_M)
    )


def _knee_anterior_share_r6(z: float, kz: float) -> float:
    """r6-plate anterior profile: rigid patellar plate + compact tendon
    handover. Continuous everywhere:
      z >= plate_lo : max(plate share, posterior profile) — the plate,
                      merging smoothly into the rigid thigh above,
      below plate_lo: plate share ramping to 0 across the handover
                      width (the patellar-tendon / tuberosity ledge).
    """
    plate_lo = kz - KNEE_R6_PLATE_BELOW_M
    if z >= plate_lo:
        post = _knee_posterior_share(z, kz)
        return post if post > KNEE_R6_PLATE_SHARE else KNEE_R6_PLATE_SHARE
    return KNEE_R6_PLATE_SHARE * _smoothstep01(
        (z - (plate_lo - KNEE_R6_HANDOVER_M)) / KNEE_R6_HANDOVER_M
    )


def apply_knee_hinge(weights, verts, layout, ceilings,
                     profile: str = "r4-drop") -> tuple[list[dict[str, float]], list[bool]]:
    """Redistribute each vertex's UpperLeg:LowerLeg split by the axial
    hinge profile around the (posterior) knee pivot.

    "r4-drop" (default, canonical): the UpperLeg share becomes
    s * smoothstep(u) with u the normalized height above the hinge
    window bottom; the hinge centre is lowered on the anterior face by
    the patellar drop (kneecap follows the femur).

    "r6-plate" (m1a-r6 dense knee only): the share y-blends between the
    ANTERIOR plate+handover profile and the POSTERIOR smoothstep — the
    three patella loops move as one femur-riding mass and hand over to
    the shin across the tendon.

    Other bones are untouched; above/below the window the split becomes
    exactly rigid, cutting the old distance-falloff tails. All
    constants derive from the LEFT fit and apply to both sides with
    y/z-only formulas, so the result stays exactly mirror-symmetric.
    Returns (new_weights, applied_flags)."""
    if profile not in KNEE_PROFILES:
        raise ValueError(f"unknown knee profile {profile!r}")
    pivot = layout["bones"]["LowerLeg.L"]["head"]
    kz, ky = pivot[2], pivot[1]
    result = []
    applied = [False] * len(weights)
    for i, wdict in enumerate(weights):
        out = wdict
        for side in _SIDES:
            ul, ll = "UpperLeg" + side, "LowerLeg" + side
            s = wdict.get(ul, 0.0) + wdict.get(ll, 0.0)
            if s <= 0.0:
                continue
            if ul not in ceilings[i] or ll not in ceilings[i]:
                # mask discipline: the hinge only redistributes where
                # BOTH bones are allowed (e.g. an inner-thigh vertex
                # carrying the OPPOSITE side's UpperLeg through the
                # centerline band has no matching LowerLeg — untouched)
                continue
            x, y, z = verts[i]
            anterior = _smoothstep01((ky - y) / KNEE_ANTERIOR_RAMP_M)
            if profile == "r6-plate":
                share = (
                    anterior * _knee_anterior_share_r6(z, kz)
                    + (1.0 - anterior) * _knee_posterior_share(z, kz)
                )
            else:
                kz_eff = kz - KNEE_PATELLAR_DROP_M * anterior
                u = (z - (kz_eff - KNEE_HINGE_HALFWIDTH_M)) / (
                    2.0 * KNEE_HINGE_HALFWIDTH_M
                )
                share = _smoothstep01(u)
            new_ul = s * share
            new_ll = s * (1.0 - share)
            if (
                abs(new_ul - wdict.get(ul, 0.0)) <= 1e-12
                and abs(new_ll - wdict.get(ll, 0.0)) <= 1e-12
            ):
                continue  # outside the hinge's influence — untouched
            if out is wdict:
                out = dict(wdict)
            out.pop(ul, None)
            out.pop(ll, None)
            if new_ul > 0.0:
                out[ul] = new_ul
            if new_ll > 0.0:
                out[ll] = new_ll
            applied[i] = True
        result.append(out)
    return result, applied


# ---- stage 4: overrides ---------------------------------------------

_OVERRIDE_TOP_KEYS = {"schema_version", "asset", "skeleton", "entries"}
_ENTRY_KEYS = {
    "id", "status", "reviewed_date", "reason", "authored_by",
    "discovered_by", "symmetry", "justification_one_sided",
    "selector", "operation",
}
_ENTRY_REQUIRED = _ENTRY_KEYS - {"justification_one_sided"}
_SELECTOR_TYPES = {"landmark_set", "vertices", "region"}
_OPERATION_TYPES = {"blend_toward_bone", "scale_bone", "set_weights"}

KNOWN_REGIONS = (
    ["head", "neck", "torso", "crotch"]
    + [base + side for base in ("arm", "hand", "leg", "foot", "toes") for side in _SIDES]
    + [f"digit-{d}{side}" for d in _DIGITS for side in _SIDES]
)


def validate_overrides(doc: dict, landmarks: dict, vert_count: int) -> None:
    """Full structural validation of a weight-overrides document.

    Raises ValueError listing EVERY violation (all-errors-at-once, the
    factory validator convention). Malformed override data is always
    refused — never repaired or partially applied.
    """
    errors: list[str] = []

    if not isinstance(doc, dict):
        raise ValueError("overrides document must be a JSON object")
    unknown = sorted(set(doc) - _OVERRIDE_TOP_KEYS)
    if unknown:
        errors.append(f"unknown top-level keys: {unknown}")
    if doc.get("schema_version") != OVERRIDES_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {OVERRIDES_SCHEMA_VERSION!r}, "
            f"got {doc.get('schema_version')!r}"
        )
    if doc.get("skeleton") != SKELETON_NAME:
        errors.append(f"skeleton must be {SKELETON_NAME!r}, got {doc.get('skeleton')!r}")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        errors.append("entries must be a list")
        entries = []

    known_bones = set(BONE_NAMES_V2)
    seen_ids: set[str] = set()
    for pos, entry in enumerate(entries):
        where = f"entries[{pos}]"
        if not isinstance(entry, dict):
            errors.append(f"{where}: must be an object")
            continue
        unknown = sorted(set(entry) - _ENTRY_KEYS)
        if unknown:
            errors.append(f"{where}: unknown keys {unknown}")
        missing = sorted(_ENTRY_REQUIRED - set(entry))
        if missing:
            errors.append(f"{where}: missing required keys {missing}")
            continue
        eid = entry["id"]
        if not isinstance(eid, str) or not eid or eid in seen_ids:
            errors.append(f"{where}: id must be a unique non-empty string")
        else:
            seen_ids.add(eid)
        if entry["status"] != "reviewed":
            errors.append(
                f"{where}: status must be 'reviewed' — unreviewed corrections "
                "are refused, never applied"
            )
        for key in ("reviewed_date", "reason", "authored_by", "discovered_by"):
            if not isinstance(entry[key], str) or not entry[key].strip():
                errors.append(f"{where}: {key} must be a non-empty string")
        sym_mode = entry["symmetry"]
        if sym_mode not in ("mirror", "one_sided"):
            errors.append(f"{where}: symmetry must be 'mirror' or 'one_sided'")
        if sym_mode == "one_sided":
            just = entry.get("justification_one_sided")
            if not isinstance(just, str) or not just.strip():
                errors.append(
                    f"{where}: a one-sided override is refused without a "
                    "non-empty justification_one_sided — exact bilateral "
                    "symmetry is the default contract"
                )
        elif "justification_one_sided" in entry:
            errors.append(
                f"{where}: justification_one_sided is only meaningful with "
                "symmetry='one_sided'"
            )

        selector = entry["selector"]
        if not isinstance(selector, dict) or selector.get("type") not in _SELECTOR_TYPES:
            errors.append(f"{where}: selector.type must be one of {sorted(_SELECTOR_TYPES)}")
        else:
            stype = selector["type"]
            if stype == "landmark_set":
                name = selector.get("set")
                if set(selector) != {"type", "set"} or name not in landmarks["sets"]:
                    errors.append(f"{where}: selector must name an existing landmark set")
            elif stype == "region":
                if set(selector) != {"type", "region"} or selector.get("region") not in KNOWN_REGIONS:
                    errors.append(f"{where}: selector must name a known region")
            else:  # vertices
                idx = selector.get("indices")
                ok = (
                    set(selector) == {"type", "indices"}
                    and isinstance(idx, list) and idx
                    and all(isinstance(i, int) and 0 <= i < vert_count for i in idx)
                    and idx == sorted(set(idx))
                )
                if not ok:
                    errors.append(
                        f"{where}: selector.indices must be a sorted unique "
                        f"non-empty list of vertex indices in [0, {vert_count})"
                    )

        operation = entry["operation"]
        if not isinstance(operation, dict) or operation.get("type") not in _OPERATION_TYPES:
            errors.append(f"{where}: operation.type must be one of {sorted(_OPERATION_TYPES)}")
        else:
            otype = operation["type"]
            if otype == "blend_toward_bone":
                factor = operation.get("factor")
                if (
                    set(operation) != {"type", "bone", "factor"}
                    or operation.get("bone") not in known_bones
                    or not isinstance(factor, (int, float)) or not 0.0 < factor <= 1.0
                ):
                    errors.append(
                        f"{where}: blend_toward_bone needs a known bone and "
                        "a factor in (0, 1]"
                    )
            elif otype == "scale_bone":
                factor = operation.get("factor")
                if (
                    set(operation) != {"type", "bone", "factor"}
                    or operation.get("bone") not in known_bones
                    or not isinstance(factor, (int, float)) or not 0.0 < factor <= 10.0
                ):
                    errors.append(
                        f"{where}: scale_bone needs a known bone and a factor in (0, 10]"
                    )
            else:  # set_weights
                table = operation.get("weights")
                ok = (
                    set(operation) == {"type", "weights"}
                    and isinstance(table, dict) and table
                    and len(table) <= MAX_INFLUENCES
                    and all(name in known_bones for name in table)
                    and all(
                        isinstance(w, (int, float)) and w > 0.0 for w in table.values()
                    )
                    and abs(sum(table.values()) - 1.0) <= 1e-6
                )
                if not ok:
                    errors.append(
                        f"{where}: set_weights needs 1..{MAX_INFLUENCES} known "
                        "bones with positive weights summing to 1"
                    )
                elif (
                    isinstance(entry.get("selector"), dict)
                    and entry["symmetry"] == "mirror"
                    and any(name != mirror_bone(name) for name in table)
                ):
                    stype = entry["selector"].get("type")
                    sname = entry["selector"].get("set") or entry["selector"].get("region")
                    if stype in ("landmark_set", "region") and isinstance(sname, str) \
                            and not (sname.endswith(".L") or sname.endswith(".R")):
                        errors.append(
                            f"{where}: set_weights with side-suffixed bones on a "
                            "self-mirrored selector cannot be mirror-applied "
                            "coherently — split it into .L/.R entries"
                        )

    if errors:
        raise ValueError(
            "weight_overrides.json refused:\n  " + "\n  ".join(errors)
        )


def load_overrides(path=None) -> dict:
    """Read + fully validate the committed overrides document."""
    directory = base_data.PRODUCTION_BASE_DIR if path is None else path
    doc = json.loads(
        (Path(directory) / "weight_overrides.json").read_text(encoding="utf-8")
    )
    landmarks = base_data.load_landmarks()
    validate_overrides(doc, landmarks, base_data.EXPECTED_VERTS)
    return doc


def _resolve_selector(selector: dict, landmarks: dict, regions: list[str]) -> list[int]:
    if selector["type"] == "landmark_set":
        return list(landmarks["sets"][selector["set"]])
    if selector["type"] == "region":
        return [i for i, r in enumerate(regions) if r == selector["region"]]
    return list(selector["indices"])


def _apply_operation(weights: dict[str, float], operation: dict) -> dict[str, float]:
    otype = operation["type"]
    if otype == "blend_toward_bone":
        f = float(operation["factor"])
        out = {name: w * (1.0 - f) for name, w in weights.items()}
        out[operation["bone"]] = out.get(operation["bone"], 0.0) + f
        return out
    if otype == "scale_bone":
        bone = operation["bone"]
        if bone not in weights:
            return dict(weights)  # recorded no-op on this vertex
        out = dict(weights)
        out[bone] = out[bone] * float(operation["factor"])
        total = sum(out.values())
        return {name: w / total for name, w in out.items()}
    # set_weights
    return {name: float(w) for name, w in operation["weights"].items()}


def _mirror_operation(operation: dict) -> dict:
    out = {k: v for k, v in operation.items()}
    if "bone" in out:
        out["bone"] = mirror_bone(out["bone"])
    if "weights" in out:
        out["weights"] = {mirror_bone(n): w for n, w in out["weights"].items()}
    return out


def apply_overrides(
    weights, overrides: dict, landmarks: dict, regions, partner
) -> tuple[list[dict[str, float]], list[list[str]]]:
    """Apply reviewed override entries in listed order.

    'mirror' entries auto-apply the .L/.R-swapped operation to the
    symmetry-map image of the selector; 'one_sided' entries (which
    validation only admits with an explicit justification) apply as
    listed — the later global symmetry enforcement still runs, so a
    one-sided correction ends up mirror-averaged, never asymmetric.

    Returns (new_weights, applied_entry_ids_per_vertex).
    """
    current = [dict(w) for w in weights]
    applied: list[list[str]] = [[] for _ in current]
    for entry in overrides["entries"]:
        selected = _resolve_selector(entry["selector"], landmarks, regions)
        if not selected:
            raise ValueError(
                f"override {entry['id']!r} selects no vertices — dead entries "
                "are refused"
            )
        for v in selected:
            current[v] = _apply_operation(current[v], entry["operation"])
            applied[v].append(entry["id"])
        if entry["symmetry"] == "mirror":
            mirrored_op = _mirror_operation(entry["operation"])
            for v in selected:
                p = partner[v]
                current[p] = _apply_operation(current[p], mirrored_op)
                applied[p].append("mirror:" + entry["id"])
    return current, applied


# ---- stage 5: symmetry enforcement ----------------------------------

def enforce_symmetry(weights, partner) -> list[dict[str, float]]:
    """Exact bilateral weights: each pair averaged with its mirrored
    partner; self-paired centerline vertices get exactly balanced
    .L/.R values. Output is exactly mirrored by construction."""
    n = len(weights)
    result: list[dict[str, float] | None] = [None] * n
    for i in range(n):
        p = partner[i]
        if p < i:
            continue
        if p == i:
            own = weights[i]
            names = sorted(set(own) | {mirror_bone(b) for b in own})
            balanced = {}
            for name in names:
                value = 0.5 * (own.get(name, 0.0) + own.get(mirror_bone(name), 0.0))
                if value > 0.0:
                    balanced[name] = value
            result[i] = balanced
            continue
        wi, wp = weights[i], weights[p]
        names = sorted(set(wi) | {mirror_bone(b) for b in wp})
        rep: dict[str, float] = {}
        for name in names:
            value = 0.5 * (wi.get(name, 0.0) + wp.get(mirror_bone(name), 0.0))
            if value > 0.0:
                rep[name] = value
        result[i] = rep
        result[p] = {mirror_bone(name): value for name, value in rep.items()}
    return [r for r in result]  # type: ignore[misc]


# ---- stage 6: cap + normalize ---------------------------------------

def cap_and_normalize(weights) -> tuple[list[dict[str, float]], list[list[str]]]:
    """Dust drop, tie-group-safe cap at MAX_INFLUENCES, normalize.

    Tie groups (exactly equal weights — e.g. a centerline vertex's
    balanced .L/.R pair) are kept or dropped whole, so capping can
    never break mirror symmetry. Returns (weights, dropped_per_vertex).
    """
    result: list[dict[str, float]] = []
    dropped_all: list[list[str]] = []
    for v, wdict in enumerate(weights):
        entries = [(w, name) for name, w in wdict.items() if w > WEIGHT_EPSILON]
        if any(w < 0.0 for w in wdict.values()):
            raise ValueError(f"vertex {v} has a negative weight — refused")
        entries.sort(key=lambda item: (-item[0], item[1]))
        if not entries:
            raise ValueError(f"vertex {v} has no weight above the dust threshold")
        dropped = sorted(set(wdict) - {name for _, name in entries})
        if len(entries) > MAX_INFLUENCES:
            kept: list[tuple[float, str]] = []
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
                    f"vertex {v}: cannot cap influences without breaking a "
                    "weight tie group"
                )
            dropped = sorted(set(dropped) | {name for _, name in entries[len(kept):]})
            entries = kept
        total = sum(w for w, _ in entries)
        result.append({name: w / total for w, name in entries})
        dropped_all.append(dropped)
    return result, dropped_all


# ---- stage 7: exact-decimal quantization ----------------------------

def _quantize_free(wdict: dict[str, float]) -> dict[str, int]:
    """Largest-remainder rounding to MICRO_UNITS (sum exact)."""
    names = sorted(wdict)
    units = {}
    fracs = []
    for name in names:
        exact = wdict[name] * MICRO_UNITS
        fl = math.floor(exact)
        units[name] = fl
        fracs.append((-(exact - fl), name))
    remainder = MICRO_UNITS - sum(units.values())
    fracs.sort()
    guard = 0
    while remainder > 0:
        for _, name in fracs:
            if remainder <= 0:
                break
            units[name] += 1
            remainder -= 1
        guard += 1
        if guard > 8:  # pragma: no cover - arithmetic guard
            raise ValueError("quantization failed to converge")
    return units


def _quantize_center(wdict: dict[str, float]) -> dict[str, int]:
    """Centerline quantization: .L/.R pairs move in lock-step (2-unit
    grants split equally) so the vertex stays exactly self-mirrored."""
    pairs: list[str] = []   # the .L member names
    singles: list[str] = []
    for name in sorted(wdict):
        twin = mirror_bone(name)
        if twin == name:
            singles.append(name)
        elif twin not in wdict or wdict[twin] != wdict[name]:
            raise ValueError(
                f"centerline vertex not balanced on {name}/{twin} before "
                "quantization"
            )
        elif name.endswith(".L"):
            pairs.append(name)
    units: dict[str, int] = {}
    slots: list[tuple[float, int, str]] = []  # (-frac, grant_cost, name)
    for name in pairs:
        exact = wdict[name] * MICRO_UNITS
        fl = math.floor(exact)
        units[name] = fl
        units[mirror_bone(name)] = fl
        slots.append((-(exact - fl), 2, name))
    for name in singles:
        exact = wdict[name] * MICRO_UNITS
        fl = math.floor(exact)
        units[name] = fl
        slots.append((-(exact - fl), 1, name))
    remainder = MICRO_UNITS - sum(units.values())
    slots.sort()
    guard = 0
    while remainder > 0:
        progressed = False
        for _, cost, name in slots:
            if remainder < cost:
                continue
            if cost == 2:
                units[name] += 1
                units[mirror_bone(name)] += 1
            else:
                units[name] += 1
            remainder -= cost
            progressed = True
            if remainder <= 0:
                break
        if not progressed:  # pragma: no cover - parity guard (see docstring)
            raise ValueError(
                "centerline quantization cannot place the last unit without "
                "breaking self-mirror balance"
            )
        guard += 1
        if guard > 8:  # pragma: no cover - arithmetic guard
            raise ValueError("centerline quantization failed to converge")
    return units


def quantize(weights, partner) -> list[dict[str, float]]:
    """Exact-sum decimal weights (n/1e6), exactly mirrored: each pair's
    representative is quantized once and mirrored wholesale; centerline
    vertices use the lock-step pair scheme."""
    n = len(weights)
    result: list[dict[str, float] | None] = [None] * n
    for i in range(n):
        p = partner[i]
        if p < i:
            continue
        if p == i:
            units = _quantize_center(weights[i])
        else:
            mirrored_names = sorted(mirror_bone(b) for b in weights[p])
            if mirrored_names != sorted(weights[i]):
                raise ValueError(
                    f"pair {i} <-> {p} lost mirror correspondence before "
                    "quantization"
                )
            units = _quantize_free(weights[i])
        if sum(units.values()) != MICRO_UNITS:  # pragma: no cover - guard
            raise ValueError(f"vertex {i} quantized units do not sum to 1e6")
        final = {
            name: count / MICRO_UNITS for name, count in units.items() if count > 0
        }
        result[i] = final
        if p != i:
            result[p] = {mirror_bone(name): w for name, w in final.items()}
    return [r for r in result]  # type: ignore[misc]


# ---- full generation -------------------------------------------------

def _apply_axilla_recess_ceiling(ceilings, regions, verts, layout) -> int:
    """Impose the r7-recess depth-ramped arm ceiling on TORSO-region
    vertices (see the constants block). Returns the touched count."""
    shz = layout["bones"]["UpperArm.L"]["head"][2]
    hi, lo = shz - AXILLA_RECESS_Z0_M, shz - AXILLA_RECESS_Z1_M
    touched = 0
    for i, ceil in enumerate(ceilings):
        if regions[i] != "torso":
            continue
        z = verts[i][2]
        if z >= hi:
            continue
        if z > lo:
            t = (z - lo) / (hi - lo)
            m = AXILLA_RECESS_MIN + (1.0 - AXILLA_RECESS_MIN) * (
                t * t * (3.0 - 2.0 * t))
        else:
            m = AXILLA_RECESS_MIN
        hit = False
        for bone in list(ceil):
            if bone[:-2] in AXILLA_ARM_BONES:
                if ceil[bone] > m:
                    ceil[bone] = m
                    hit = True
        if hit:
            touched += 1
    return touched


def generate(
    base: dict, landmarks: dict, sym: dict, overrides: dict,
    knee_profile: str = CANONICAL_KNEE_PROFILE,
    axilla_profile: str = CANONICAL_AXILLA_PROFILE,
    version: str | None = None,
) -> dict:
    """The complete deterministic pipeline. Returns
    {"weights_doc": ..., "provenance_doc": ..., "layout": ...} where the
    two docs are the exact objects serialized to weights.json /
    weight_provenance.json.

    knee_profile: "r6-plate" (the m1a-r6 canonical default) or
    "r4-drop" (the historical r4 chain). axilla_profile: "none"
    (canonical default — committed weights byte-identical) or
    "r7-recess" (m1a-r7 axilla evaluation). Both recorded in the
    generated provenance (axilla only when non-default)."""
    if axilla_profile not in AXILLA_PROFILES:
        raise ValueError(f"unknown axilla profile {axilla_profile!r}")
    # `version` labels the emitted docs: the current production
    # version by default; historical stage replays (the promotion
    # chain's archive byte-verifications) pass the stage's version.
    doc_version = version if version is not None else WEIGHTS_VERSION
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    validate_overrides(overrides, landmarks, len(verts))

    layout = fit_skeleton(base, landmarks, WEIGHTS_FIT_VERSION)
    masks = build_masks(base, landmarks, sym, layout)
    allowed = masks["allowed"]
    ceilings = masks["ceilings"]
    adjacency = masks["adjacency"]
    if axilla_profile == "r7-recess":
        _apply_axilla_recess_ceiling(ceilings, masks["regions"], verts, layout)

    seeded = seed_weights(verts, ceilings, layout)
    smoothed = smooth_weights(seeded, adjacency, ceilings)
    hinged, hinge_applied = apply_knee_hinge(
        smoothed, verts, layout, ceilings, knee_profile
    )
    overridden, applied_ids = apply_overrides(
        hinged, overrides, landmarks, masks["regions"], partner
    )
    for v, wdict in enumerate(overridden):
        unknown = sorted(set(wdict) - set(BONE_NAMES_V2))
        if unknown:
            raise ValueError(f"vertex {v} carries unknown bones {unknown}")
        if any(w < 0.0 for w in wdict.values()):
            raise ValueError(f"vertex {v} carries a negative weight")
    mirrored = enforce_symmetry(overridden, partner)
    capped, dropped = cap_and_normalize(mirrored)
    final = quantize(capped, partner)

    inputs = {
        "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
        "landmark_hash": base_data.landmark_hash(landmarks),
        "symmetry_map_hash": base_data.symmetry_map_hash(sym),
        "skeleton_fit_hash": fit_hash(layout),
        "overrides_hash": base_data.sha256_of_canonical(overrides),
    }
    weights_doc = {
        "asset": "production-base-body weights",
        "version": doc_version,
        "skeleton": SKELETON_NAME,
        "max_influences": MAX_INFLUENCES,
        "inputs": inputs,
        "weights": final,
    }

    vertices_prov = []
    for v in range(len(verts)):
        smooth_delta = 0.0
        for name in allowed[v]:
            delta = abs(smoothed[v].get(name, 0.0) - seeded[v].get(name, 0.0))
            if delta > smooth_delta:
                smooth_delta = delta
        tapered = {
            n: round(c, 4) for n, c in sorted(ceilings[v].items()) if c < 1.0
        }
        rules_v = masks["rules"][v]
        if hinge_applied[v]:
            rules_v = rules_v + ["knee-hinge-profile"]
        record = {
            "region": masks["regions"][v],
            "rules": rules_v,
            "allowed": allowed[v],
            "seed": {n: round(w, 6) for n, w in sorted(seeded[v].items())},
            "smooth_delta": round(smooth_delta, 6),
            "overrides": applied_ids[v],
            "sym": "center" if partner[v] == v else partner[v],
            "capped": dropped[v],
        }
        if tapered:
            record["tapers"] = tapered
        vertices_prov.append(record)

    provenance_doc = {
        "asset": "production-base-body weight provenance",
        "version": doc_version,
        "skeleton": SKELETON_NAME,
        "generator": {
            "stages": [
                "region-masks", "segment-distance-seed",
                f"laplacian-smooth-x{SMOOTH_PASSES}",
                "knee-hinge-profile", "reviewed-overrides",
                "exact-symmetry-enforcement",
                f"influence-cap-<={MAX_INFLUENCES}",
                "normalize", "micro-quantize-sum-exact",
            ],
            "constants": {
                "max_influences": MAX_INFLUENCES,
                "weight_epsilon": WEIGHT_EPSILON,
                "micro_units": MICRO_UNITS,
                "seed_falloff_power": SEED_FALLOFF_POWER,
                "seed_softening_m": SEED_SOFTENING_M,
                "smooth_passes": SMOOTH_PASSES,
                "smooth_lambda": SMOOTH_LAMBDA,
                "jaw_y_margin_m": JAW_Y_MARGIN_M,
                "foot_side_min_x": FOOT_SIDE_MIN_X,
                "mcp_allowance_rings": MCP_ALLOWANCE_RINGS,
                "both_side_limb_max_abs_x": BOTH_SIDE_LIMB_MAX_ABS_X,
                "armpit_field_taper_m": ARMPIT_FIELD_TAPER_M,
                "chain_blend_margin_m": CHAIN_BLEND_MARGIN_M,
                "knee_hinge_halfwidth_m": KNEE_HINGE_HALFWIDTH_M,
                "knee_patellar_drop_m": KNEE_PATELLAR_DROP_M,
                "knee_anterior_ramp_m": KNEE_ANTERIOR_RAMP_M,
                "thenar_radius_m": THENAR_RADIUS_M,
                "knee_profile": knee_profile,
                "knee_r6_plate_share": KNEE_R6_PLATE_SHARE,
                "knee_r6_plate_below_m": KNEE_R6_PLATE_BELOW_M,
                "knee_r6_handover_m": KNEE_R6_HANDOVER_M,
            },
            "derived_cuts": {k: round(v, 9) for k, v in masks["cuts"].items()},
            "mask_rules": MASK_RULES,
        },
        "inputs": inputs,
        "outputs": {"weights_hash": base_data.sha256_of_canonical({"weights": final})},
        "vertices": vertices_prov,
    }
    if axilla_profile != "none":
        # non-default: recorded explicitly (the canonical "none" path
        # emits byte-identical provenance)
        constants = provenance_doc["generator"]["constants"]
        constants["axilla_profile"] = axilla_profile
        constants["axilla_recess_z0_m"] = AXILLA_RECESS_Z0_M
        constants["axilla_recess_z1_m"] = AXILLA_RECESS_Z1_M
        constants["axilla_recess_min"] = AXILLA_RECESS_MIN
    return {
        "weights_doc": weights_doc,
        "provenance_doc": provenance_doc,
        "layout": layout,
        "digit_ball": masks["digit_ball"],
    }


# ---- contract validation --------------------------------------------

def validate_weights(base: dict, sym: dict, weights_doc: dict,
                     landmarks: dict | None = None) -> list[dict]:
    """The S2 weights contract battery; [{name, ok, expected, actual}].

    Every check must pass before weights.json may be committed.
    `landmarks` (optional) selects the FROZEN fingertip vertices for
    the digit checks — required for morphed DERIVED bodies, where the
    landmark-free geodesic detector can flip a tip to a neighboring
    vertex and disagree with the masks the weights were built from
    (the LB-1B1 instrument lesson); canonical behavior is identical
    either way (same tips)."""
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    partner = sym["partner"]
    weights = weights_doc["weights"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    check("vertex_count", len(weights) == len(verts), len(verts), len(weights))
    if len(weights) != len(verts):
        return checks

    empty = [v for v, w in enumerate(weights) if not w]
    check("every_vertex_weighted", not empty, [], empty[:8])

    negative = [v for v, w in enumerate(weights) if any(x < 0.0 for x in w.values())]
    check("no_negative_weights", not negative, [], negative[:8])

    known = set(BONE_NAMES_V2)
    unknown = [v for v, w in enumerate(weights) if set(w) - known]
    check("known_bones_only", not unknown, [], unknown[:8])

    over = [v for v, w in enumerate(weights) if len(w) > MAX_INFLUENCES]
    check("max_influences", not over, f"<= {MAX_INFLUENCES}", over[:8])

    bad_sum = [
        v for v, w in enumerate(weights)
        if sum(round(x * MICRO_UNITS) for x in w.values()) != MICRO_UNITS
        or abs(sum(w.values()) - 1.0) > 1e-6
    ]
    check("weights_sum_to_one_exact_micro", not bad_sum, [], bad_sum[:8])

    asym = []
    for v, p in enumerate(partner):
        mirrored = {mirror_bone(n): w for n, w in weights[p].items()}
        if mirrored != weights[v]:
            asym.append(v)
    check("exact_mirror_under_frozen_map", not asym, [], asym[:8])

    center_bad = [
        v for v, p in enumerate(partner)
        if p == v and any(
            weights[v].get(n, 0.0) != weights[v].get(mirror_bone(n), 0.0)
            for n in weights[v]
        )
    ]
    check("centerline_lr_balanced", not center_bad, [], center_bad[:8])

    eye_used = [v for v, w in enumerate(weights) if set(w) & set(EYE_BONES)]
    check("eye_bones_unweighted_by_design", not eye_used, [], eye_used[:8])

    arm_set, leg_set = set(ARM_BONES), set(LEG_BONES)
    mixed = [
        v for v, w in enumerate(weights) if (set(w) & arm_set) and (set(w) & leg_set)
    ]
    check("no_arm_leg_mixing", not mixed, [], mixed[:8])

    limb = arm_set | leg_set
    cross = []
    for v, w in enumerate(weights):
        sides = {n[-2:] for n in w if n in limb}
        if len(sides) == 2 and abs(verts[v][0]) > BOTH_SIDE_LIMB_MAX_ABS_X:
            cross.append(v)
    check(
        "both_side_limb_bones_only_near_centerline",
        not cross, f"|x| <= {BOTH_SIDE_LIMB_MAX_ABS_X}", cross[:8],
    )

    adjacency = symmetry.vertex_adjacency(len(verts), faces)
    tips = symmetry.find_fingertips(verts, adjacency, landmarks)
    finger_bad = []
    for side_key, side in (("left", ".L"), ("right", ".R")):
        for digit in _DIGITS:
            ball = symmetry.bfs_ball(
                adjacency, tips[side_key][digit], symmetry.DIGIT_BALL_RINGS
            )
            own = {f"{_DIGIT_BONE[digit]}{i}{side}" for i in (1, 2, 3)}
            own.add("Hand" + side)
            for v in sorted(ball):
                if set(weights[v]) - own:
                    finger_bad.append((digit + side, v, sorted(set(weights[v]) - own)))
    check("no_cross_finger_bleed", not finger_bad, [], finger_bad[:8])

    usage: dict[str, int] = {name: 0 for name in BONE_NAMES_V2}
    for w in weights:
        for name in w:
            usage[name] += 1
    unweighted_fingers = [
        f"{finger}{i}{side}"
        for side in _SIDES for finger in FINGERS for i in (1, 2, 3)
        if usage[f"{finger}{i}{side}"] == 0
    ]
    check("fingers_weighted", not unweighted_fingers, [], unweighted_fingers)
    check(
        "toes_weighted",
        usage["Toe.L"] > 0 and usage["Toe.R"] > 0,
        "> 0",
        {"Toe.L": usage["Toe.L"], "Toe.R": usage["Toe.R"]},
    )
    unused = sorted(
        name for name, count in usage.items()
        if count == 0 and name not in EYE_BONES
    )
    check("all_non_eye_bones_used", not unused, [], unused)

    return checks


def validate_provenance(provenance_doc: dict, weights_doc: dict) -> list[dict]:
    """Provenance completeness battery: every vertex fully explained."""
    weights = weights_doc["weights"]
    vertices = provenance_doc["vertices"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    check("provenance_vertex_count", len(vertices) == len(weights), len(weights), len(vertices))
    if len(vertices) != len(weights):
        return checks

    incomplete = [
        v for v, rec in enumerate(vertices)
        if not rec.get("region") or not rec.get("rules") or not rec.get("allowed")
        or not rec.get("seed") or "sym" not in rec
    ]
    check("every_vertex_has_full_trail", not incomplete, [], incomplete[:8])

    bad_rules = [
        v for v, rec in enumerate(vertices)
        if any(r not in MASK_RULES for r in rec["rules"])
    ]
    check("rules_are_registered", not bad_rules, [], bad_rules[:8])

    # Final bones are always explained: inside the mask, or introduced
    # by a recorded override.
    unexplained = [
        v for v, rec in enumerate(vertices)
        if not rec["overrides"] and set(weights[v]) - set(rec["allowed"])
    ]
    check("final_bones_explained_by_mask_or_override", not unexplained, [], unexplained[:8])

    check(
        "weights_hash_matches",
        provenance_doc["outputs"]["weights_hash"]
        == base_data.sha256_of_canonical({"weights": weights}),
        provenance_doc["outputs"]["weights_hash"],
        "recomputed",
    )
    return checks


# ---- explain ---------------------------------------------------------

def explain_vertex(
    weights_doc: dict, provenance_doc: dict, index: int
) -> str:
    """Human-readable derivation trail for one vertex."""
    weights = weights_doc["weights"]
    if not 0 <= index < len(weights):
        raise ValueError(f"vertex index {index} out of range 0..{len(weights) - 1}")
    rec = provenance_doc["vertices"][index]
    gen = provenance_doc["generator"]
    lines = [
        f"vertex {index} — final weights (exact decimal, sum 1.000000):",
    ]
    for name, w in sorted(weights[index].items(), key=lambda i: (-i[1], i[0])):
        lines.append(f"  {name:<14} {w:.6f}")
    lines.append(f"region: {rec['region']}")
    lines.append("mask rules applied:")
    for rule in rec["rules"]:
        lines.append(f"  [{rule}] {gen['mask_rules'][rule]}")
    lines.append(f"allowed bones: {', '.join(rec['allowed'])}")
    if rec.get("tapers"):
        lines.append(
            "mask-boundary taper ceilings (weight forced to 0 at the "
            "region boundary): "
            + ", ".join(f"{n} <= {c}" for n, c in sorted(rec["tapers"].items()))
        )
    lines.append(
        "seed (inverse segment-distance falloff, power "
        f"{gen['constants']['seed_falloff_power']}, softening "
        f"{gen['constants']['seed_softening_m']} m):"
    )
    for name, w in sorted(rec["seed"].items(), key=lambda i: (-i[1], i[0])):
        lines.append(f"  {name:<14} {w:.6f}")
    lines.append(
        f"smoothing: {gen['constants']['smooth_passes']} Laplacian passes "
        f"(lambda {gen['constants']['smooth_lambda']}), max per-bone change "
        f"{rec['smooth_delta']:.6f}"
    )
    if rec["overrides"]:
        lines.append(f"reviewed overrides applied (in order): {', '.join(rec['overrides'])}")
    else:
        lines.append("reviewed overrides applied: none")
    if rec["sym"] == "center":
        lines.append(
            "symmetry: centerline self-pair — .L/.R weights balanced exactly"
        )
    else:
        lines.append(
            f"symmetry: mirror-averaged with partner vertex {rec['sym']} "
            "(.L/.R swapped) under the frozen symmetry map"
        )
    if rec["capped"]:
        lines.append(
            f"influence cap (<= {gen['constants']['max_influences']}): dropped "
            + ", ".join(rec["capped"])
        )
    else:
        lines.append(
            f"influence cap (<= {gen['constants']['max_influences']}): nothing dropped"
        )
    lines.append(
        "normalization: exact micro-unit quantization "
        f"(weights are n/{gen['constants']['micro_units']}, sum exactly 1)"
    )
    return "\n".join(lines)
