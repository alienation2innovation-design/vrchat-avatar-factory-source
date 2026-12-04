"""S2 slice 3 — deterministic A-pose -> valid T-pose calibration.

Pure math, no bpy. The canonical body stays in its A-pose (bind/rest
geometry is NEVER rewritten); the T-pose exists as a deterministic set
of per-bone rotations (`calibration.json`) applied to the approved
weighted rig — a POSE, not a remesh or rebind. Unity Humanoid
configuration expects a T-pose ("arms straight out to the sides,
forming a 'T'"; a mis-posed rig raises "Character not in T-Pose" and
offers Pose > Enforce T-Pose); this calibration hands U1 a rig that is
already valid so enforcement is a no-op. Unity's actual import /
bone-mapping / bind-pose behavior and current VRChat SDK validation
remain authoritative in U1 — S2 only produces and validates the
calibration.

CONVENTION (deliberate, documented — OUR production standard):
- Arms: UpperArm/LowerArm/Hand aligned exactly to +/-X (horizontal),
  elbow straight. Rotations are the MINIMAL rotations aligning each
  fitted A-pose bone axis to its target down the chain, so the arm
  keeps its natural roll until the wrist.
- Palms: DOWN (back of hand up, +Z) — the standard Unity humanoid
  calibration hand, also sensible for VRChat controller wrist
  alignment (production standard, not an official VRChat quote).
- Fingers: laid straight along +/-X (parallel, no curl, natural
  knuckle spacing); thumb straight along the horizontal 45-degree
  forward diagonal (+/-X toward -Y) — deliberate and mirror-exact.
- Legs/spine/hips/feet/toes: IDENTITY — the canonical A-pose stance is
  already calibration-valid: pelvis->thigh 176.5 deg (VRChat FBT
  guidance says "close to 180", explicitly a guidance value on a page
  marked out of date, not a verified hard requirement; our frozen
  production floor is >= 172), knees straight within 5.7 deg and
  consistently forward, feet grounded and neutral. Rotating the legs
  to exactly 180 would lift the feet for no calibration benefit.
- Eye bones: untouched (their frozen axis contract is rest data).

Byte-contract: calibration.json is canonical generated data — sorted
keys, 6-decimal rounding, newline-terminated; regeneration is
byte-identical for the same committed inputs and happens HOST-side
only (the alignment math uses libm like the other host-side canonical
generators). `authoring/propose_tpose.py` is the only writer.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, deform_checks, poses, skeleton_fit
from builder.v2.skeleton2 import (
    BONE_NAMES_V2, DEFAULT_AVATAR, DIGITS_BY_AVATAR, FINGERS,
    digits_for as skeleton_digits_for,
)

# 1.1.0 (GATE-S2-TPOSE reopened by Gary — warped hands + armpit
# bulge): the 1.0.0 calibration over-constrained the hand (every
# phalanx forced onto +/-X, thumb forced into the palm plane, the
# whole pronation twist at the wrist) and lifted the arm 72 deg at the
# glenohumeral joint alone. 1.1.0 distributes: the clavicle carries a
# fixed share of the lift (matching every APPROVED raise pose), the
# forearm carries the pronation twist, the fingers keep their natural
# rest fan (only capped, never forced parallel), and the thumb rides
# the hand to its natural forward-down direction.
TPOSE_CALIBRATION_VERSION = "tpose-calibration-1.1.0"

# ---- frozen targets + tolerances (production standards) -------------
ARM_TARGET_L = (1.0, 0.0, 0.0)          # left arm chain -> +X
BACK_OF_HAND_TARGET = (0.0, 0.0, 1.0)   # palm faces DOWN
CLAVICLE_LIFT_DEG = 12.0       # clavicle share of the arm lift (the
                               # approved raise poses use 8-20 deg; 12
                               # measured best armpit mass distribution
                               # without stressing the trapezius)
FINGER_NATURAL_CAP_DEG = 30.0  # fingers keep their rest fan; a finger
                               # is straightened only by the amount its
                               # column deviates BEYOND this cap from
                               # the arm line. Frozen from the bounded
                               # candidate sweep {none, 30, 25, 20}:
                               # 25/20 break the 1.30 hand-stretch
                               # regression ceiling (1.333/1.385); 30
                               # passes (1.280) and only nudges the
                               # little finger 9.4 deg — the smallest
                               # passing cap, silhouette natural.
ARM_ALIGN_TOL_DEG = 0.1        # constructed alignment: near-exact
ELBOW_BEND_TOL_DEG = 0.1
PALM_ALIGN_TOL_DEG = 0.1
FINGER_MAX_DEV_TOL_DEG = FINGER_NATURAL_CAP_DEG + 0.1
THUMB_DERIVATION_TOL_DEG = 0.1
PELVIS_THIGH_MIN_DEG = 172.0   # our floor for the untouched A-pose legs
ROUND_DECIMALS = 6

# regression floors frozen from the repaired calibration (the 1.0.0
# defect measured: hand stretch 1.596, thenar area 0.596, armpit area
# 0.575 — these gates keep the repair from regressing):
HAND_MAX_STRETCH = 1.30        # hand-region max edge stretch ceiling
THENAR_MIN_AREA_RATIO = 0.80   # thenar min face-area ratio floor
# Shoulder-ball min face-area floor. RE-BASELINED at the m1a-r7 axilla
# promotion (GATE-AXILLA): the 1.1.0 floor (0.62) guarded the WEBBED
# geometry; the approved underarm deliberately concentrates fold
# compression at the inserted crease ring (measured 0.587 on the
# promoted canonical — a fold, not a defect; frozen deformation
# thresholds are untouched and far away at 0.02 fail / 0.30 warn).
ARMPIT_MIN_AREA_RATIO = 0.55

_ARM_CHAIN = ("UpperArm.L", "LowerArm.L", "Hand.L")
# Non-thumb digits only — thumb has its own calibration path below.
# Literal for DEFAULT_AVATAR so AST-based invariant tests can read the
# binding; `fingers_for()` answers for any avatar, so a character with
# a different hand neither needs this edited nor breaks it on import.
_FINGERS = ("Index", "Middle", "Little")


def fingers_for(avatar_id: str = DEFAULT_AVATAR) -> tuple[str, ...]:
    """One avatar's non-thumb digits, in contract order."""
    return tuple(f for f in skeleton_digits_for(avatar_id) if f != "Thumb")


# LITERAL AGAINST LITERAL -- no contract is read at import. See the
# note in weights3: calling `fingers_for()` here would make this
# module refuse to import because of another avatar's contract.
assert _FINGERS == tuple(
    f for f in DIGITS_BY_AVATAR[DEFAULT_AVATAR] if f != "Thumb"), (
    f"tpose_calibration._FINGERS {_FINGERS!r} diverges from the "
    f"non-thumb part of skeleton2.DIGITS_BY_AVATAR[{DEFAULT_AVATAR!r}]"
)


# ---- small vector/matrix helpers (host-side; libm allowed) ----------

def _norm(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _angle_deg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(_norm(a), _norm(b))))))


def _rot3(axis, deg):
    x, y, z = _norm(axis)
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    C = 1.0 - c
    return ((c + x * x * C, x * y * C - z * s, x * z * C + y * s),
            (y * x * C + z * s, c + y * y * C, y * z * C - x * s),
            (z * x * C - y * s, z * y * C + x * s, c + z * z * C))


def _matmul(A, B):
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


def _transpose(M):
    return tuple(tuple(M[j][i] for j in range(3)) for i in range(3))


def _apply(M, v):
    return tuple(sum(M[i][k] * v[k] for k in range(3)) for i in range(3))


def _axis_angle_of(M):
    tr = M[0][0] + M[1][1] + M[2][2]
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))
    ax = (M[2][1] - M[1][2], M[0][2] - M[2][0], M[1][0] - M[0][1])
    n = math.sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2])
    if n < 1e-12:
        return (1.0, 0.0, 0.0), 0.0
    return (ax[0] / n, ax[1] / n, ax[2] / n), angle


def _rot_between(a, b):
    """Minimal rotation taking direction a to direction b (axis, deg)."""
    a, b = _norm(a), _norm(b)
    ax = _cross(a, b)
    n = math.sqrt(sum(c * c for c in ax))
    if n < 1e-12:
        return (1.0, 0.0, 0.0), 0.0
    return (ax[0] / n, ax[1] / n, ax[2] / n), _angle_deg(a, b)


def _bone_dir(bones, name):
    head, tail = bones[name]["head"], bones[name]["tail"]
    return _norm(tuple(tail[i] - head[i] for i in range(3)))


def _hand_frame(bones):
    """The measured left-hand frame (same derivation the fist uses)."""
    hand = _bone_dir(bones, "Hand.L")
    row = _norm(tuple(bones["Little1.L"]["head"][i] - bones["Index1.L"]["head"][i]
                      for i in range(3)))
    back = _norm(_cross(hand, row))
    if back[0] < 0:
        back = tuple(-c for c in back)
    return hand, back


def _round_rot(axis, angle):
    return {"axis": [round(c, ROUND_DECIMALS) for c in axis],
            "angle_deg": round(angle, ROUND_DECIMALS)}


# ---- calibration ----------------------------------------------------

def compute_calibration(layout: dict) -> dict:
    """Per-bone T-pose rotations {bone: {axis, angle_deg}} in the
    deform_checks pose convention (world axis at rest, composed
    root-down). LEFT side computed from the fitted rig; RIGHT side is
    the exact mirror. Bones absent from the dict stay identity."""
    bones = layout["bones"]
    rotations: dict[str, dict] = {}

    # 1. clavicle share of the lift: the Shoulder rotates a fixed
    # fraction about the SAME axis the full lift would use (arm-lift
    # distribution, matching the approved raise poses)
    u_upper = _bone_dir(bones, "UpperArm.L")
    ax_lift, _ = _rot_between(u_upper, ARM_TARGET_L)
    rotations["Shoulder.L"] = _round_rot(ax_lift, CLAVICLE_LIFT_DEG)
    R_c = _rot3(ax_lift, CLAVICLE_LIFT_DEG)

    # 2. upper arm completes the lift to EXACT +X (pre-parent space)
    ax_u, ang_u = _rot_between(u_upper, _apply(_transpose(R_c), ARM_TARGET_L))
    rotations["UpperArm.L"] = _round_rot(ax_u, ang_u)
    R_u = _matmul(R_c, _rot3(ax_u, ang_u))

    # 3. lower arm: straighten the elbow AND carry the pronation — the
    # palm-down roll is anatomically forearm rotation, so the twist
    # component of the hand-frame requirement rides here (about the
    # forearm's own rest axis; the bone direction is unchanged, the
    # elbow stays exactly straight)
    u_lower = _bone_dir(bones, "LowerArm.L")
    ax_l0, ang_l0 = _rot_between(u_lower, _apply(_transpose(R_u), ARM_TARGET_L))
    R_l0 = _rot3(ax_l0, ang_l0)
    hand, back = _hand_frame(bones)
    rest = (hand, _cross(back, hand), back)          # right-handed
    tgt = (ARM_TARGET_L,
           _cross(BACK_OF_HAND_TARGET, ARM_TARGET_L),
           BACK_OF_HAND_TARGET)
    frame_rot = tuple(tuple(sum(tgt[k][i] * rest[k][j] for k in range(3))
                            for j in range(3)) for i in range(3))
    R_need = _matmul(_transpose(_matmul(R_u, R_l0)), frame_rot)
    ax_n, ang_n = _axis_angle_of(R_need)
    # swing-twist: the twist of the needed hand correction about the
    # forearm's REST axis is the pronation share; inserting it as a
    # roll about the forearm's ALIGNED direction (t_pre) preserves the
    # straight elbow exactly and leaves the wrist a pure swing
    # (R_h_new(tau) = R(u_lower, -tau) . R_h_full).
    half = math.radians(ang_n) / 2.0
    w, s = math.cos(half), math.sin(half)
    qv = (ax_n[0] * s, ax_n[1] * s, ax_n[2] * s)
    proj = sum(qv[i] * u_lower[i] for i in range(3))
    tn = math.sqrt(w * w + proj * proj)
    twist_deg = math.degrees(2.0 * math.atan2(abs(proj) / tn, w / tn))
    if proj < 0:
        twist_deg = -twist_deg
    t_pre = _apply(_transpose(R_u), ARM_TARGET_L)
    R_l = _matmul(_rot3(t_pre, twist_deg), R_l0)
    ax_l, ang_l = _axis_angle_of(R_l)
    rotations["LowerArm.L"] = _round_rot(ax_l, ang_l)
    R_ul = _matmul(R_u, _rot3(ax_l, ang_l))

    # 4. hand: the residual frame correction (swing only — the twist
    # went to the forearm)
    R_h = _matmul(_transpose(R_ul), frame_rot)
    ax_h, ang_h = _axis_angle_of(R_h)
    rotations["Hand.L"] = _round_rot(ax_h, ang_h)
    chain = _matmul(R_ul, _rot3(ax_h, ang_h))

    # 5. fingers keep their NATURAL rest fan: a finger is rotated only
    # by the amount its column deviates beyond the frozen cap from the
    # arm line (with the frame-aligned hand, only the little finger
    # exceeds the cap on this rig). Phalanges 2/3 ride phalanx 1
    # (skelfit-2.0.0 places PIP/DIP on the MCP->tip ray). The thumb is
    # NOT rotated at all — it rides the hand to its natural
    # forward-down direction.
    tgt_local = _apply(_transpose(chain), ARM_TARGET_L)
    for finger in _FINGERS:
        u = _bone_dir(bones, f"{finger}1.L")
        ax, dev = _rot_between(u, tgt_local)
        excess = dev - FINGER_NATURAL_CAP_DEG
        if excess > 1e-4:
            rotations[f"{finger}1.L"] = _round_rot(ax, excess)

    # 6. exact mirror for the right side (rounded left -> mirrored)
    left = dict(rotations)
    for name, spec in left.items():
        rotations[poses.mirror_bone(name)] = {
            "axis": [spec["axis"][0], -spec["axis"][1], -spec["axis"][2]],
            "angle_deg": spec["angle_deg"],
        }
    return rotations


def calibration_rotations_at(calibration: dict, t: float) -> dict:
    """The A->T transition at stage t in [0,1] (same axes, scaled
    angles) — used only for deterministic visual QA sequences."""
    out = {}
    for bone, spec in calibration["rotations"].items():
        angle = spec["angle_deg"] * t
        if angle > 0.0:
            out[bone] = {"axis": tuple(spec["axis"]), "angle_deg": angle}
    return out


def pose_rotations(calibration: dict) -> dict:
    return {bone: {"axis": tuple(spec["axis"]), "angle_deg": spec["angle_deg"]}
            for bone, spec in calibration["rotations"].items()}


# ---- validation -----------------------------------------------------

def validate_calibration(base: dict, sym: dict, layout: dict,
                         weights: list[dict], calibration: dict) -> list[dict]:
    """The slice-3 machine battery; [{name, ok, expected, actual}]."""
    bones = layout["bones"]
    rotations = calibration["rotations"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    known = set(BONE_NAMES_V2)
    unknown = sorted(set(rotations) - known)
    check("known_bones_only", not unknown, [], unknown)

    arm_bones = {f"{stem}{side}" for side in (".L", ".R")
                 for stem in ("Shoulder", "UpperArm", "LowerArm", "Hand")} | {
        f"{f}1{side}" for side in (".L", ".R") for f in _FINGERS}
    outside = sorted(set(rotations) - arm_bones)
    check("identity_outside_arm_chains", not outside, [], outside)
    # the natural hand: phalanges 2/3 and the whole thumb ride their
    # parents — they must never carry calibration rotations
    forced = sorted(n for n in rotations
                    if n[:-2].endswith(("2", "3")) or n.startswith("Thumb"))
    check("fingers_natural_no_forced_phalanges", not forced, [], forced)
    check("eye_bones_untouched",
          not ({"Eye.L", "Eye.R"} & set(rotations)), [],
          sorted({"Eye.L", "Eye.R"} & set(rotations)))

    # exact L/R mirror
    mirror_bad = []
    for name, spec in rotations.items():
        if not name.endswith(".L"):
            continue
        twin = rotations.get(poses.mirror_bone(name))
        want = {"axis": [spec["axis"][0], -spec["axis"][1], -spec["axis"][2]],
                "angle_deg": spec["angle_deg"]}
        if twin != want:
            mirror_bad.append(name)
    check("calibration_mirror_exact", not mirror_bad, [], mirror_bad)

    # pure rotations only: orthonormal, det +1 (no scale/shear)
    bad_rot = []
    for name, spec in rotations.items():
        M = _rot3(tuple(spec["axis"]), spec["angle_deg"])
        I = _matmul(_transpose(M), M)
        err = max(abs(I[i][j] - (1.0 if i == j else 0.0))
                  for i in range(3) for j in range(3))
        det = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
               - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
               + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]))
        if err > 1e-9 or abs(det - 1.0) > 1e-9:
            bad_rot.append(name)
    check("pure_rotations_no_scale_shear", not bad_rot, [], bad_rot)

    # posed bone directions vs the frozen targets
    mats = deform_checks.pose_bone_matrices(layout, pose_rotations(calibration))

    def posed_dir(name):
        head = deform_checks._mat_apply(mats[name], bones[name]["head"])
        tail = deform_checks._mat_apply(mats[name], bones[name]["tail"])
        return _norm(tuple(tail[i] - head[i] for i in range(3)))

    for side, sign in ((".L", 1.0), (".R", -1.0)):
        target = (sign, 0.0, 0.0)
        worst = max(_angle_deg(posed_dir(stem + side), target)
                    for stem in ("UpperArm", "LowerArm", "Hand"))
        check(f"arm_horizontal{side}", worst <= ARM_ALIGN_TOL_DEG,
              f"<= {ARM_ALIGN_TOL_DEG} deg", round(worst, 6))
        elbow = _angle_deg(posed_dir("UpperArm" + side), posed_dir("LowerArm" + side))
        check(f"elbow_straight{side}", elbow <= ELBOW_BEND_TOL_DEG,
              f"<= {ELBOW_BEND_TOL_DEG} deg", round(elbow, 6))
        # natural fan: every finger column within the frozen cap of the
        # arm line (nothing forced parallel, nothing splaying wild)
        finger_worst = max(
            _angle_deg(posed_dir(f"{f}1{side}"), target) for f in _FINGERS)
        check(f"fingers_within_natural_cap{side}",
              finger_worst <= FINGER_MAX_DEV_TOL_DEG,
              f"<= {FINGER_MAX_DEV_TOL_DEG} deg", round(finger_worst, 6))
        # thumb: natural forward-down (never a peg in the palm plane):
        # forward (-Y), below the palm plane (-Z), pointing outward
        tdir = posed_dir("Thumb1" + side)
        natural = tdir[0] * sign > 0.3 and tdir[1] < -0.2 and tdir[2] < -0.2
        check(f"thumb_natural_forward_down{side}", natural,
              "outward/forward/below-palm", tuple(round(c, 3) for c in tdir))

    # the thumb rides the hand exactly: its posed direction must equal
    # the hand-chain rotation applied to its rest direction
    thumb_rest = _bone_dir(bones, "Thumb1.L")
    R_hand = mats["Hand.L"]
    origin = deform_checks._mat_apply(R_hand, (0.0, 0.0, 0.0))
    expected = _norm(tuple(
        deform_checks._mat_apply(R_hand, thumb_rest)[i] - origin[i]
        for i in range(3)))
    tdev = _angle_deg(posed_dir("Thumb1.L"), expected)
    check("thumb_rides_the_hand", tdev <= THUMB_DERIVATION_TOL_DEG,
          f"<= {THUMB_DERIVATION_TOL_DEG} deg", round(tdev, 6))

    # palm orientation: rotate the rest back-of-hand normal by the
    # hand's total rotation and compare against +Z
    hand, back = _hand_frame(bones)
    R = mats["Hand.L"]
    origin = deform_checks._mat_apply(R, (0.0, 0.0, 0.0))
    rotated_back = tuple(
        deform_checks._mat_apply(R, back)[i] - origin[i] for i in range(3)
    )
    palm = _angle_deg(rotated_back, BACK_OF_HAND_TARGET)
    check("palm_down.L", palm <= PALM_ALIGN_TOL_DEG,
          f"<= {PALM_ALIGN_TOL_DEG} deg", round(palm, 6))

    # legs untouched: the canonical stance is the calibration
    hips_dir = _bone_dir(bones, "Hips")
    pelvis_thigh = _angle_deg(hips_dir, _bone_dir(bones, "UpperLeg.L"))
    check("pelvis_thigh_within_production_floor",
          pelvis_thigh >= PELVIS_THIGH_MIN_DEG,
          f">= {PELVIS_THIGH_MIN_DEG} deg (VRChat FBT guidance: close to "
          "180; guidance, not a verified hard requirement)",
          round(pelvis_thigh, 3))
    knee = _angle_deg(_bone_dir(bones, "UpperLeg.L"),
                      _bone_dir(bones, "LowerLeg.L"))
    check("knees_straight_canonical_stance", knee <= 8.0,
          "<= 8 deg (canonical A-pose stance)", round(knee, 3))

    # the T-pose-deformed mesh stays inside the FROZEN thresholds and
    # deforms exactly self-mirrored (the calibration is a symmetric pose)
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    deformed = deform_checks.skin_vertices(verts, weights, mats)
    metrics = deform_checks.deformation_metrics(
        verts, deformed, faces, deform_checks.edge_list(faces))
    th = deform_checks.THRESHOLDS
    check("tpose_stretch_within_frozen_threshold",
          metrics["max_edge_stretch"] < th["max_edge_stretch"]["fail"],
          f"< {th['max_edge_stretch']['fail']}", metrics["max_edge_stretch"])
    check("tpose_compression_within_frozen_threshold",
          metrics["min_edge_compression"] > th["min_edge_compression"]["fail"],
          f"> {th['min_edge_compression']['fail']}",
          metrics["min_edge_compression"])
    check("tpose_area_within_frozen_threshold",
          metrics["min_face_area_ratio"] > th["min_face_area_ratio"]["fail"],
          f"> {th['min_face_area_ratio']['fail']}",
          metrics["min_face_area_ratio"])
    mirror = deform_checks.mirror_deviation(deformed, deformed, sym["partner"])
    check("tpose_deforms_self_mirrored",
          mirror["max_mirror_deviation_m"] <= 1e-9, "<= 1e-9 m",
          mirror["max_mirror_deviation_m"])

    # ---- 1.1.0 regression floors (the reopened-gate defects) --------
    # region-local metrics around the LEFT shoulder ball, thenar and
    # hand (the right side is exactly mirrored — proven above)
    edges = deform_checks.edge_list(faces)
    shoulder_c = bones["UpperArm.L"]["head"]
    thenar_c = bones["Thumb1.L"]["head"]

    def region_stretch(pred):
        worst = 0.0
        for a, b in edges:
            if not (pred(verts[a]) or pred(verts[b])):
                continue
            rest_len = math.dist(verts[a], verts[b])
            if rest_len <= 0.0:
                continue
            worst = max(worst, math.dist(deformed[a], deformed[b]) / rest_len)
        return worst

    def region_min_area(pred):
        worst = float("inf")
        for f in faces:
            if not any(pred(verts[i]) for i in f):
                continue
            rest_area = deform_checks._face_area(verts, f)
            if rest_area <= 0.0:
                continue
            worst = min(worst, deform_checks._face_area(deformed, f) / rest_area)
        return worst

    hand_stretch = region_stretch(lambda v: v[0] > 0.36 and v[2] > 0.70)
    check("hand_region_stretch_regression_ceiling",
          hand_stretch <= HAND_MAX_STRETCH, f"<= {HAND_MAX_STRETCH}",
          round(hand_stretch, 4))
    thenar_area = region_min_area(lambda v: math.dist(v, thenar_c) < 0.05)
    check("thenar_area_regression_floor",
          thenar_area >= THENAR_MIN_AREA_RATIO, f">= {THENAR_MIN_AREA_RATIO}",
          round(thenar_area, 4))
    armpit_area = region_min_area(lambda v: math.dist(v, shoulder_c) < 0.09)
    check("armpit_area_regression_floor",
          armpit_area >= ARMPIT_MIN_AREA_RATIO, f">= {ARMPIT_MIN_AREA_RATIO}",
          round(armpit_area, 4))
    return checks


# ---- the canonical document -----------------------------------------

def build_calibration_doc(base: dict, sym: dict, landmarks: dict,
                          weights_doc: dict) -> dict:
    """The exact object serialized to calibration.json (validation must
    pass before it may be written)."""
    layout = skeleton_fit.fit_skeleton(base, landmarks)
    rotations = compute_calibration(layout)
    calibration = {"rotations": rotations}
    checks = validate_calibration(
        base, sym, layout, weights_doc["weights"], calibration)
    failures = [c["name"] for c in checks if not c["ok"]]
    if failures:
        raise ValueError(f"T-pose calibration failed validation: {failures}")
    bones = layout["bones"]
    hips_thigh = _angle_deg(_bone_dir(bones, "Hips"),
                            _bone_dir(bones, "UpperLeg.L"))
    return {
        "asset": "production-base-body T-pose calibration",
        "version": TPOSE_CALIBRATION_VERSION,
        "skeleton": "vrchat-humanoid-v2 (54 bones, frozen contract)",
        "inputs": {
            "geometry_revision": base_data.CANONICAL_REVISION,
            "canonical_mesh_hash": base_data.canonical_mesh_hash(base),
            "symmetry_map_hash": base_data.symmetry_map_hash(sym),
            "landmark_hash": base_data.landmark_hash(landmarks),
            "skeleton_fit_version": layout["version"],
            "skeleton_fit_hash": skeleton_fit.fit_hash(layout),
            "weights_version": weights_doc["version"],
            "weights_hash": base_data.sha256_of_canonical(
                {"weights": weights_doc["weights"]}),
        },
        "convention": {
            "arms": f"clavicle carries {CLAVICLE_LIFT_DEG} deg of the lift "
                    "(arm-lift distribution, matching the approved raise "
                    "poses); UpperArm/LowerArm/Hand aligned to +/-X, elbow "
                    "straight; the pronation twist rides the FOREARM",
            "palms": "down (back of hand +Z) — production standard for "
                     "Unity humanoid calibration / controller wrist alignment",
            "fingers": "natural rest fan riding the hand, capped at "
                       f"{FINGER_NATURAL_CAP_DEG} deg from the arm line "
                       "(never forced parallel); the thumb rides the hand "
                       "to its natural forward-down direction",
            "legs": "identity — canonical A-pose stance (pelvis->thigh "
                    f"{round(hips_thigh, 3)} deg vs production floor "
                    f"{PELVIS_THIGH_MIN_DEG}; VRChat FBT guidance 'close to "
                    "180' is guidance on an out-of-date page, not a verified "
                    "hard requirement)",
            "eye_bones": "untouched (frozen rest-axis contract)",
            "boundary": "S2 produces/validates the calibration only; Unity "
                        "Humanoid import, bone mapping, Enforce-T-Pose and "
                        "bind-pose decisions remain U1 authority",
        },
        "tolerances": {
            "arm_align_deg": ARM_ALIGN_TOL_DEG,
            "elbow_bend_deg": ELBOW_BEND_TOL_DEG,
            "palm_align_deg": PALM_ALIGN_TOL_DEG,
            "clavicle_lift_deg": CLAVICLE_LIFT_DEG,
            "finger_natural_cap_deg": FINGER_NATURAL_CAP_DEG,
            "finger_max_dev_deg": FINGER_MAX_DEV_TOL_DEG,
            "pelvis_thigh_min_deg": PELVIS_THIGH_MIN_DEG,
            "hand_max_stretch": HAND_MAX_STRETCH,
            "thenar_min_area_ratio": THENAR_MIN_AREA_RATIO,
            "armpit_min_area_ratio": ARMPIT_MIN_AREA_RATIO,
        },
        "rotations": rotations,
        "validation": {
            c["name"]: {"ok": c["ok"], "expected": c["expected"],
                        "actual": c["actual"]}
            for c in checks
        },
    }


def load_calibration(base_dir=None) -> dict:
    import json
    directory = base_data.PRODUCTION_BASE_DIR if base_dir is None else base_dir
    return json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
