"""The vrchat-humanoid-v2 skeleton fit from the canonical landmark contract.

Pure math, no bpy. Fits the FROZEN `vrchat-humanoid-v2` skeleton
(bone set, names, hierarchy, eye-axis convention — all unchanged, all
imported from skeleton2) to the canonical production base via the
landmark vertex-index sets: every bone head/tail is a deterministic
function of landmark centroids. Morph the body later -> recompute the
bones from the same landmarks and they follow.

REVISIONS (the GATE-S2 root-cause investigation reopened the S1 fit
freeze with approval — see the R1 plan):

- `skelfit-1.0.0` — the original S1 fit. KEPT REPRODUCIBLE so the
  evidence generated against it (the slice-1/2 weights and the old S2
  deformation packs) stays honestly versioned; it is no longer the
  production fit. Its measured defects: finger PIP/DIP joints came
  from BFS graph-depth landmark bands (phalanx ratios up to 1:0.95:1.19
  vs the anatomical ~1:0.63:0.40 — distal segments longer than
  intermediate ones), Thumb1 began at the thumb MCP (66.7 mm from the
  wrist; the real CMC is ~28-39 mm) leaving the thumb metacarpal rigid
  with the palm, and the knee pivot sat at 53% of knee depth (centered)
  instead of the posterior condylar axis.
- `skelfit-2.0.0` — the production fit. Finger PIP/DIP are re-derived
  ON each finger's measured MCP->tip axis at anatomical cumulative
  fractions (the mesh's own PIP knuckle bulge measures at t≈0.50,
  agreeing with the 0.493 constant); the thumb chain becomes
  CMC -> MCP -> IP -> tip (metacarpal on Thumb1, so opposition and
  thenar cupping are geometrically possible inside the frozen
  vocabulary); the knee pivot moves to a calibrated posterior depth
  fraction. The finger `pip`/`dip` landmark SETS remain frozen S1 data
  (still used by symmetry proofs and QA) but no longer define joint
  centers.

The fraction constants below are OUR production standards calibrated
against this canonical mesh — not official VRChat/Unity requirements.

Pose: the canonical mesh is in its source A-pose and is NEVER re-posed
while unweighted; the fitted bones lie along the measured A-pose limb
axes. (The deterministic weighted T-pose calibration is a later
milestone; the v2 procedural pipeline keeps its own frozen T-pose.)

Symmetry: left-side bones are computed from the (exactly mirrored)
landmark data; right-side bones are the exact x-mirror of the left —
the fitted skeleton is bilaterally exact by construction. Centerline
bones sit at x = 0 exactly.

Eye bones keep the frozen convention: tail straight up (+Z, roll 0),
so Blender computes local Y = up / local Z = forward — the documented
VRChat eye-bone axes.
"""

from __future__ import annotations

import hashlib
import json
import math

from builder.v2.skeleton2 import (
    BONE_NAMES_V2, BONE_PARENTS_V2, DEFAULT_AVATAR,
    DIGITS_BY_AVATAR, FINGERS,
    digits_for as skeleton_digits_for,
)

SKELETON_FIT_VERSION = "skelfit-2.0.0"
SKELETON_FIT_V1_VERSION = "skelfit-1.0.0"
# Frozen record of the superseded S1 fit (regression-pinned by tests;
# the slice-1/2 weights artifacts reference this hash until R2).
SKELETON_FIT_V1_HASH = "88ae5d0710efe559c8c1cad8f24e119ec530bb029fca40e574f5480533ce27dd"

# ---- skelfit-2.0.0 production-standard constants --------------------
# Cumulative positions of the PIP and DIP joints along each finger's
# measured MCP->tip axis. 0.493/0.803 encode the anatomical phalanx
# proportion 1 : 0.63 : 0.40; the canonical mesh's own PIP knuckle
# bulge measures at t ~= 0.50 (radius-profile calibration), agreeing.
FINGER_PIP_FRACTION = 0.493
FINGER_DIP_FRACTION = 0.803
# Thumb1 head (the CMC, start of the thumb metacarpal) sits on the
# wrist->thumb-MCP ray at this fraction. Calibrated so the CMC lands
# 30 mm from the wrist centre — mid-way through the anatomical 25-35%
# of palm length (27.7-38.7 mm on this 110.6 mm palm); verified
# against the thenar mass in the R1 overlay renders.
THUMB_CMC_FRACTION = 0.45
# Thumb IP joint along the thumb MCP->tip chord (proximal:distal
# phalanx ~55:45).
THUMB_IP_FRACTION = 0.55
# Knee pivot depth as a fraction of the knee ring's anteroposterior
# depth, measured from the FRONT (patellar) surface. The real flexion
# axis runs through the femoral condyles at ~60-75% depth; 0.65 puts
# the pivot 74 mm behind the patellar surface and 41 mm inside the
# popliteal side on the canonical knee (117 mm deep).
KNEE_PIVOT_DEPTH_FRACTION = 0.65

_KNOWN_VERSIONS = (SKELETON_FIT_VERSION, SKELETON_FIT_V1_VERSION)

# Eye tail length as a fraction of canonical height (matches the v2
# 0.022*s convention).
EYE_TAIL_FRACTION = 0.022

# Bone prefix -> landmark digit token. The keys are BONE prefixes, so
# this map carries exactly the digits the rig has: the "Ring" row was
# removed with the four-digit contract because a key naming a bone that
# cannot exist is an invitation to recreate it. The map is a LOOKUP
# ONLY -- the fit iterates skeleton2.FINGERS (the contract) and reads
# the landmark token out of here, so a stray extra row could no longer
# mint a bone even if one were added.
#
# Note the deliberate asymmetry: the canonical mesh's landmark contract
# still carries `ring_mcp/pip/dip/tip` sets, because the sculpted base
# body has five sculpted digits. The RIG has four. Ring-finger geometry
# is therefore carried by Hand -- every one of the 276 vertices that a
# five-digit weighting gave to Ring1/2/3 is weighted by Hand in a
# four-digit regeneration, blended with LowerArm and the neighbouring
# proximals -- and never by a Ring bone.
_DIGIT_BY_BONE = {
    "Thumb": "thumb",
    "Index": "index",
    "Middle": "middle",
    "Ring": "ring",
    "Little": "little",
}


def digit_by_bone_for(avatar_id: str = DEFAULT_AVATAR) -> dict:
    """Bone prefix -> landmark token, for ONE avatar's digits.

    The table above is the vocabulary this module KNOWS; an avatar's
    contract chooses which of it applies. A bone with no token here is
    a named refusal rather than a silently missing digit.
    """
    digits = skeleton_digits_for(avatar_id)
    missing = [b for b in digits if b not in _DIGIT_BY_BONE]
    if missing:
        raise KeyError(
            f"skeleton_fit has no landmark token for {missing!r}; add "
            f"it to _DIGIT_BY_BONE")
    return {bone: _DIGIT_BY_BONE[bone] for bone in digits}


# LITERAL AGAINST LITERAL -- no contract is read at import. This one
# mattered most: weights3 imports skeleton_fit, so a contract read here
# took out the whole chain on `import weights3`.
assert set(DIGITS_BY_AVATAR[DEFAULT_AVATAR]) <= set(_DIGIT_BY_BONE), (
    f"skeleton_fit has no landmark token for "
    f"{sorted(set(DIGITS_BY_AVATAR[DEFAULT_AVATAR]) - set(_DIGIT_BY_BONE))!r}")
assert set(DIGITS_BY_AVATAR[DEFAULT_AVATAR]) == set(FINGERS), (
    f"skeleton_fit: DIGITS_BY_AVATAR[{DEFAULT_AVATAR!r}] is "
    f"{sorted(DIGITS_BY_AVATAR[DEFAULT_AVATAR])!r}, FINGERS is "
    f"{sorted(FINGERS)!r}")


def _centroid(verts, indices) -> tuple[float, float, float]:
    """Legacy (skelfit-1.0.0) centroid using builtin sum(). Python 3.12
    changed sum() of floats to Neumaier compensated summation, so this
    accumulation can differ in the last ulp between the pinned
    Blender's Python 3.11 and a newer host interpreter — v1 happened to
    agree everywhere (its recorded hash matches on both), so the legacy
    branch keeps this exact historical arithmetic, byte-frozen."""
    n = len(indices)
    return (
        sum(verts[i][0] for i in indices) / n,
        sum(verts[i][1] for i in indices) / n,
        sum(verts[i][2] for i in indices) / n,
    )


def _centroid_fsum(verts, indices) -> tuple[float, float, float]:
    """skelfit-2.0.0 centroid using math.fsum: the exactly-rounded sum
    is identical on every Python version (and every summation order),
    so the v2 fit hashes the same in the pinned Blender (3.11) and any
    host interpreter — cross-environment determinism by construction,
    not by luck."""
    n = len(indices)
    return (
        math.fsum(verts[i][0] for i in indices) / n,
        math.fsum(verts[i][1] for i in indices) / n,
        math.fsum(verts[i][2] for i in indices) / n,
    )


def _mirror(p) -> tuple[float, float, float]:
    return (-p[0], p[1], p[2])


def _center(p) -> tuple[float, float, float]:
    return (0.0, p[1], p[2])


def _lerp(a, b, t: float) -> tuple[float, float, float]:
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def fit_skeleton(base: dict, landmarks: dict, version: str = SKELETON_FIT_VERSION) -> dict:
    """Fitted layout {'bones': {name: {head, tail, parent}}, 'height': H}
    over exactly the skeleton2 bone set (see BONE_NAMES_V2).

    `version` selects the fit revision (see module docstring): the
    default is the production `skelfit-2.0.0`; `skelfit-1.0.0` stays
    reproducible so pre-R2 evidence remains honestly versioned.
    """
    if version not in _KNOWN_VERSIONS:
        raise ValueError(f"unknown skeleton-fit version {version!r}")
    v2 = version == SKELETON_FIT_VERSION
    verts = [tuple(v) for v in base["verts"]]
    sets = landmarks["sets"]
    height = max(v[2] for v in verts)
    centroid = _centroid_fsum if v2 else _centroid

    def c(name):
        return centroid(verts, sets[name])

    pelvis = _center(c("pelvis"))
    waist = _center(c("waist"))
    chest = _center(c("chest"))
    upperchest = _center(c("upperchest"))
    neck_base = _center(c("neck_base"))
    head_base = _center(c("head_base"))
    head_top = _center(c("head_top"))

    bones: dict[str, dict] = {
        "Hips": {"head": pelvis, "tail": waist},
        "Spine": {"head": waist, "tail": chest},
        "Chest": {"head": chest, "tail": upperchest},
        "UpperChest": {"head": upperchest, "tail": neck_base},
        "Neck": {"head": neck_base, "tail": head_base},
        "Head": {"head": head_base, "tail": head_top},
    }

    # Left side from landmark centroids; right side mirrored exactly.
    left: dict[str, dict] = {}

    eye = c("eye_socket.L")
    left["Eye.L"] = {
        "head": eye,
        "tail": (eye[0], eye[1], eye[2] + EYE_TAIL_FRACTION * height),
    }

    clavicle = c("clavicle.L")
    shoulder = c("shoulder.L")
    elbow = c("elbow.L")
    wrist = c("wrist.L")
    knuckle = c("middle_mcp.L")
    left["Shoulder.L"] = {"head": clavicle, "tail": shoulder}
    left["UpperArm.L"] = {"head": shoulder, "tail": elbow}
    left["LowerArm.L"] = {"head": elbow, "tail": wrist}
    left["Hand.L"] = {"head": wrist, "tail": knuckle}

    # Driven by the contract digit list, never by the lookup table.
    for bone_prefix in FINGERS:
        digit = _DIGIT_BY_BONE[bone_prefix]
        mcp = c(f"{digit}_mcp.L")
        tip = c(f"{digit}_tip.L")
        if not v2:
            # skelfit-1.0.0: joints straight from the BFS-band landmark
            # centroids (measured anatomically wrong — kept only for
            # evidence reproducibility)
            pip = c(f"{digit}_pip.L")
            dip = c(f"{digit}_dip.L")
            left[f"{bone_prefix}1.L"] = {"head": mcp, "tail": pip}
            left[f"{bone_prefix}2.L"] = {"head": pip, "tail": dip}
            left[f"{bone_prefix}3.L"] = {"head": dip, "tail": tip}
        elif bone_prefix == "Thumb":
            # skelfit-2.0.0 thumb: CMC -> MCP -> IP -> tip. Thumb1 is
            # the metacarpal (head at the CMC on the wrist->MCP ray),
            # so opposition sweeps from the base of the palm and the
            # thenar region can articulate.
            cmc = _lerp(wrist, mcp, THUMB_CMC_FRACTION)
            ip = _lerp(mcp, tip, THUMB_IP_FRACTION)
            left["Thumb1.L"] = {"head": cmc, "tail": mcp}
            left["Thumb2.L"] = {"head": mcp, "tail": ip}
            left["Thumb3.L"] = {"head": ip, "tail": tip}
        else:
            # skelfit-2.0.0 fingers: MCP anchored at its (verified
            # centered) landmark-ring centroid; PIP/DIP on the measured
            # MCP->tip axis at the anatomical cumulative fractions
            pip = _lerp(mcp, tip, FINGER_PIP_FRACTION)
            dip = _lerp(mcp, tip, FINGER_DIP_FRACTION)
            left[f"{bone_prefix}1.L"] = {"head": mcp, "tail": pip}
            left[f"{bone_prefix}2.L"] = {"head": pip, "tail": dip}
            left[f"{bone_prefix}3.L"] = {"head": dip, "tail": tip}

    hip = c("hip.L")
    knee = c("knee.L")
    if v2:
        # skelfit-2.0.0 knee: the flexion axis runs through the femoral
        # condyles, POSTERIOR of center — shift the pivot to the
        # calibrated depth fraction of the knee ring (x/z stay at the
        # ring centroid)
        knee_ys = [verts[i][1] for i in sets["knee.L"]]
        y_front, y_back = min(knee_ys), max(knee_ys)
        knee = (
            knee[0],
            y_front + KNEE_PIVOT_DEPTH_FRACTION * (y_back - y_front),
            knee[2],
        )
    ankle = c("ankle.L")
    ball = c("ball.L")
    toe_tip = c("toe_tip.L")
    left["UpperLeg.L"] = {"head": hip, "tail": knee}
    left["LowerLeg.L"] = {"head": knee, "tail": ankle}
    left["Foot.L"] = {"head": ankle, "tail": ball}
    left["Toe.L"] = {"head": ball, "tail": toe_tip}

    for name, info in left.items():
        bones[name] = info
        twin = name[:-2] + ".R"
        bones[twin] = {"head": _mirror(info["head"]), "tail": _mirror(info["tail"])}

    for name, info in bones.items():
        info["parent"] = BONE_PARENTS_V2[name]

    missing = set(BONE_NAMES_V2) - set(bones)
    if missing:  # pragma: no cover - fit bug guard
        raise ValueError(f"skeleton fit missing bones: {sorted(missing)}")
    return {"bones": bones, "height": height, "version": version}


def fit_hash(layout: dict) -> str:
    """SHA-256 over the canonical rounded bone layout."""
    canonical = {
        "version": layout["version"],
        "bones": {
            name: {
                "head": [round(c, 9) for c in info["head"]],
                "tail": [round(c, 9) for c in info["tail"]],
                "parent": info["parent"],
            }
            for name, info in sorted(layout["bones"].items())
        },
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_fit(base: dict, layout: dict) -> list[dict]:
    """Fit-quality battery: contract intact, mirrored, inside bounds,
    along the measured A-pose axes. [{name, ok, expected, actual}]."""
    verts = [tuple(v) for v in base["verts"]]
    bones = layout["bones"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    check(
        "bone_set_is_frozen_contract",
        sorted(bones) == sorted(BONE_NAMES_V2),
        len(BONE_NAMES_V2),
        len(bones),
    )
    parent_bad = [
        n for n in bones if bones[n]["parent"] != BONE_PARENTS_V2.get(n, "<unknown>")
    ]
    check("hierarchy_is_frozen_contract", not parent_bad, [], parent_bad)

    # Exact bilateral mirror.
    mirror_bad = []
    for name, info in bones.items():
        if name.endswith(".L"):
            twin = bones[name[:-2] + ".R"]
            if twin["head"] != _mirror(info["head"]) or twin["tail"] != _mirror(info["tail"]):
                mirror_bad.append(name)
        elif not name.endswith(".R"):
            if info["head"][0] != 0.0 or info["tail"][0] != 0.0:
                mirror_bad.append(name)
    check("bilateral_mirror_exact", not mirror_bad, [], mirror_bad)

    # Eye bones: tail straight up (+Z), roll-0 convention preserved.
    eye_bad = []
    for name in ("Eye.L", "Eye.R"):
        head, tail = bones[name]["head"], bones[name]["tail"]
        if not (tail[0] == head[0] and tail[1] == head[1] and tail[2] > head[2]):
            eye_bad.append(name)
    check("eye_bones_point_straight_up", not eye_bad, [], eye_bad)

    # Every bone endpoint inside the mesh bounding box (small margin).
    margin = 0.001
    lo = [min(v[a] for v in verts) - margin for a in range(3)]
    hi = [max(v[a] for v in verts) + margin for a in range(3)]
    outside = []
    for name, info in bones.items():
        for point in (info["head"], info["tail"]):
            if any(not (lo[a] <= point[a] <= hi[a]) for a in range(3)):
                outside.append(name)
                break
    check("bones_inside_mesh_bounds", not outside, [], outside)

    # No degenerate bones.
    tiny = [
        n
        for n, info in bones.items()
        if sum((info["tail"][a] - info["head"][a]) ** 2 for a in range(3)) < (0.002) ** 2
    ]
    check("no_degenerate_bones", not tiny, [], tiny)

    # Torso chain ascends.
    chain = ["Hips", "Spine", "Chest", "UpperChest", "Neck", "Head"]
    ascending = all(
        bones[b]["tail"][2] > bones[b]["head"][2] for b in chain
    ) and all(
        bones[chain[i + 1]]["head"] == bones[chain[i]]["tail"] for i in range(len(chain) - 1)
    )
    check("torso_chain_connected_ascending", ascending, True, ascending)

    # Arm bones descend outward along the measured A-pose axis: for .L,
    # x increases and z decreases shoulder -> elbow -> wrist; the elbow
    # is nearly straight (small bend angle) in the source pose.
    ua, la = bones["UpperArm.L"], bones["LowerArm.L"]
    arm_ok = (
        ua["tail"][0] > ua["head"][0]
        and ua["tail"][2] < ua["head"][2]
        and la["tail"][0] > la["head"][0]
        and la["tail"][2] < la["head"][2]
    )
    check("arm_bones_along_measured_a_pose_axis", arm_ok, True, arm_ok)

    def _dir(bone):
        d = [bone["tail"][a] - bone["head"][a] for a in range(3)]
        n = sum(c * c for c in d) ** 0.5
        return [c / n for c in d]

    dot = sum(a * b for a, b in zip(_dir(ua), _dir(la)))
    check("elbow_nearly_straight_in_a_pose", dot > 0.9, "> 0.9", round(dot, 4))

    # Legs descend: hip above knee above ankle; feet point forward (-Y).
    leg_ok = (
        bones["UpperLeg.L"]["head"][2] > bones["UpperLeg.L"]["tail"][2]
        and bones["LowerLeg.L"]["head"][2] > bones["LowerLeg.L"]["tail"][2]
    )
    check("leg_bones_descend", leg_ok, True, leg_ok)
    foot_forward = (
        bones["Foot.L"]["tail"][1] < bones["Foot.L"]["head"][1]
        and bones["Toe.L"]["tail"][1] < bones["Toe.L"]["head"][1]
    )
    check("foot_and_toe_point_forward", foot_forward, True, foot_forward)

    # Finger chains connect head-to-tail per digit.
    finger_bad = []
    for finger in FINGERS:
        for i in (1, 2):
            if bones[f"{finger}{i}.L"]["tail"] != bones[f"{finger}{i + 1}.L"]["head"]:
                finger_bad.append(f"{finger}{i}.L")
    check("finger_chains_connected", not finger_bad, [], finger_bad)

    return checks
