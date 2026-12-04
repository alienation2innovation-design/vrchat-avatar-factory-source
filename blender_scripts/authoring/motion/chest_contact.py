"""Can the hand touch the chest? Measured with an ARTICULATED hand.

WHY THIS EXISTS. `arm_sweep.measure_targets` reports the chest target as
missed by 90-115 mm in `tip` mode and reached in `wrist` mode. Its `tip`
mode holds the hand STRAIGHT with the forearm (no wrist flexion, no
deviation, no finger curl, no shoulder-girdle motion), sends the
farthest digit-bone TAIL to a BONE-CENTRE landmark (the Chest bone head,
which lies inside the torso), and never looks at the mesh. That answers
"can a rigid 490 mm stick reach a point inside the ribcage", not "can
this character put a fingertip on his own sternum". Gary's directive:
report that limitation, and test practical contact with an articulated
wrist and fingers before claiming general inability to reach the chest.

WHAT IS MEASURED (all read-only; the candidate is opened, never saved):

  * two targets, never conflated. C = the sweep's bone-centre landmark
    (Chest bone head). S = the SKIN target: the first torso-surface hit
    of a ray fired backwards along the character's forward axis at C's
    height and midline.
  * four articulation classes per side: `straight` (hand aligned with
    the forearm, fingers open), `wrist_flexed`, `fingers_curled`, `both`,
    each searched over shoulder swing/twist, elbow flexion (about the
    contract's declared axis) and forearm pronation. Each with and
    without a clavicle allowance.
  * the objective is the distance from S to the nearest FINGERTIP
    SURFACE vertex (posed mesh, linear-blend skinned in numpy and checked
    against Blender's own evaluated mesh), with body interpenetration
    bounded by `PENETRATION_TOL_MM` measured against the REST torso
    skin. A second objective scores the palm/finger PADS.
  * every result carries its joint utilisation against the stated limit
    and a list of joints within 15% of that limit, so "practical" versus
    "requires an extreme" is a reading of the numbers, not an opinion.

WHAT IS NOT MEASURED, and is labelled that way in the output: Unity
runtime IK, Unity Humanoid muscle clamping, soft-tissue compression,
collision with the other arm or with garments/ornaments, and any
ground truth for human joint range (the repository deliberately has
none: contracts/hand-reference/joint-rom-envelope.json).

Run through the launcher, which takes the Blender writer lease:
    python blender_scripts/authoring/motion/chest_contact.py launch \\
        --out builds/_work/arm-v4-lanes/chest-contact/<run-dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import numpy as np
except ImportError:                               # pragma: no cover
    np = None
try:                                              # pragma: no cover
    import bpy
    from mathutils import Matrix, Quaternion, Vector
    from mathutils.bvhtree import BVHTree
except ImportError:                               # pragma: no cover
    bpy = None

# --------------------------------------------------------------------
# Constants. Every limit names its SOURCE, because the repository holds
# no sourced human range of motion (joint-rom-envelope.json is
# "DELIBERATELY NOT FILLED") and a limit without a source is an
# invention.
# --------------------------------------------------------------------

CANDIDATE_SHA256 = (
    "28fc7569a314e16fefdb48747e3c7fd2647c1349f6edfea3103b2b03685f20c9")
CANDIDATE_REL = ("builds/_work/lord-z-replay-r1/arm-v4-test-20260929/"
                 "prepared/candidate.blend")

#: The sweep's own reporting tolerance (`sweep.TARGET_CONTACT_MM`).
CONTACT_MM = 10.0
#: Body interpenetration allowed beyond the REST baseline, in mm. A
#: stated harness tolerance: about the compression of a fingertip pad;
#: it is not a gate and not a requirement.
PENETRATION_TOL_MM = 2.0
#: A joint within this fraction of its limit is called "at an extreme".
EXTREME_FRACTION = 0.85

#: SOURCE "repo-commanded": `arm_sweep.POSES` drives wrist.flex/extend
#: to -/+60 and wrist.lateral to 25. These are what this repository
#: COMMANDS the wrist to, not measured joint limits.
WRIST_LIMITS_REPO = {"flex": 60.0, "dev": 25.0,
                     "source": "repo-commanded: arm_sweep.POSES wrist.flex"
                               "/extend 60, wrist.lateral 25 (a commanded "
                               "floor, not a measured or sourced joint limit)"}
#: SOURCE "recalled-unverified": Unity's default Humanoid muscle
#: ranges (Hand Down-Up -80..80, Hand In-Out -40..40), recalled from
#: Unity documentation, NOT verified in this repository or this run.
WRIST_LIMITS_UNITY = {"flex": 80.0, "dev": 40.0,
                      "source": "RECALLED Unity Humanoid default muscle "
                                "range (Hand Down-Up +/-80, Hand In-Out "
                                "+/-40); not verified here"}
#: Finger curl is a fraction of hand_sweep.FULL_CURL (60/80/55 deg per
#: joint), the repository's own definition of "closed".
FINGER_MAX_GRADE = 1.0
FINGER_SOURCE = ("repo: hand_sweep.FULL_CURL Proximal 60 / Intermediate "
                 "80 / Distal 55 deg (the repo's 'closed'); grade 1.0 = "
                 "that fist")
ELBOW_MAX = 150.0        # repo: arm_sweep.ELBOW_PROBE_DEGREES top value
PRONATION_MAX = 80.0     # repo: arm_sweep.POSES arm.pronation/supination
SHOULDER_SWING = 110.0   # search bound about each swing axis (harness)
SHOULDER_TWIST = 90.0    # RECALLED Unity Arm Twist In-Out +/-90
CLAVICLE_MAX = 15.0      # RECALLED Unity Shoulder Front-Back +/-15

#: class -> classes whose optimum lies inside it (and so may seed it)
SUBSPACES = {
    "wrist_flexed": ("straight",),
    "fingers_curled": ("straight",),
    "both": ("straight", "wrist_flexed", "fingers_curled"),
    "straight+clav": ("straight",),
    "both+clav": ("both", "straight+clav", "wrist_flexed", "fingers_curled"),
}

ELBOW_CAPS = (100.0, 115.0, 130.0, 140.0)

#: HARNESS THRESHOLD, no source: an upper arm raised past horizontal
#: (angle from hanging above this) is called an extreme, because the
#: shoulder swing bound is a search bound and the optimiser rides it.
SHOULDER_ELEVATION_NATURAL_DEG = 90.0

VARIABLES = ("ux", "uy", "uz", "beta", "rho", "flex", "dev", "cf", "ct",
             "cx", "cz")

#: name -> (wrist articulated, fingers curled)
CLASSES = {
    "straight": (False, False),
    "wrist_flexed": (True, False),
    "fingers_curled": (False, True),
    "both": (True, True),
}


# --------------------------------------------------------------------
# Pure helpers (no Blender): bounds, utilisation, verdicts, the search
# --------------------------------------------------------------------

def class_bounds(name, wrist_limits=None, clavicle=False, elbow_max=None):
    """(lo, hi) per variable for a class; fixed variables are (0, 0)."""
    base = name.split("+")[0]
    if base not in CLASSES:
        raise ValueError(f"unknown class {name!r}")
    wrist, fingers = CLASSES[base]
    wl = wrist_limits or WRIST_LIMITS_REPO
    clav = CLAVICLE_MAX if (clavicle or name.endswith("+clav")) else 0.0
    return {
        "ux": (-SHOULDER_SWING, SHOULDER_SWING),
        "uy": (-SHOULDER_TWIST, SHOULDER_TWIST),
        "uz": (-SHOULDER_SWING, SHOULDER_SWING),
        "beta": (0.0, float(elbow_max) if elbow_max else ELBOW_MAX),
        "rho": (-PRONATION_MAX, PRONATION_MAX),
        "flex": (-wl["flex"], wl["flex"]) if wrist else (0.0, 0.0),
        "dev": (-wl["dev"], wl["dev"]) if wrist else (0.0, 0.0),
        "cf": (0.0, FINGER_MAX_GRADE) if fingers else (0.0, 0.0),
        "ct": (0.0, FINGER_MAX_GRADE) if fingers else (0.0, 0.0),
        "cx": (-clav, clav),
        "cz": (-clav, clav),
    }


#: A vertex counts as INSIDE the torso skin only when the vector from the
#: nearest skin point points strongly against the outward normal. The
#: torso is an OPEN surface (garment flaps, boundary edges): for a point
#: beyond a boundary edge the vector is nearly in-plane, its dot with the
#: normal is ~0 with an arbitrary sign, and a normal-sign test flipped
#: such a point to "79 mm inside" between two skinnings that agree to
#: 0.0003 mm. Ambiguous means outside.
INSIDE_FRACTION = 0.5


def sign_rule(distance, along_normal, fraction=INSIDE_FRACTION):
    """Signed distance from the nearest-point distance and the component
    of (point - nearest point) along the outward normal."""
    if distance <= 0.0:
        return 0.0
    return (-distance if along_normal <= -fraction * distance
            else distance)


def utilisation(x, bounds):
    """Fraction of each variable's limit that `x` uses (0..1+)."""
    out = {}
    for name in VARIABLES:
        lo, hi = bounds[name]
        span = max(abs(lo), abs(hi))
        if span == 0.0:
            out[name] = 0.0
        elif name == "beta":
            out[name] = abs(x[name]) / span
        else:
            out[name] = abs(x[name]) / span
    return out


#: Variables whose use decides "natural versus extreme". The shoulder
#: swing is excluded on purpose: it has no sourced limit here, only a
#: search bound, so a fraction of it would be a made-up number.
JUDGED = ("uy", "beta", "rho", "flex", "dev", "cf", "ct", "cx", "cz")


def extremes(x, bounds, fraction=EXTREME_FRACTION):
    """Judged joints within (1 - fraction... ) of their limit."""
    util = utilisation(x, bounds)
    return sorted(name for name in JUDGED
                  if bounds[name] != (0.0, 0.0) and util[name] >= fraction)


def naturalness_cost(x, bounds):
    """Mean squared utilisation of the judged, articulated joints."""
    active = [n for n in JUDGED if bounds[n] != (0.0, 0.0)]
    if not active:
        return 0.0
    util = utilisation(x, bounds)
    return sum(util[n] ** 2 for n in active) / len(active)


def contact_verdict(tip_gap_mm, penetration_excess_mm, extreme_joints,
                    contact_mm=CONTACT_MM, tol_mm=PENETRATION_TOL_MM):
    """One word for one pose. Never PASS: this is a harness reading."""
    if penetration_excess_mm > tol_mm + 1e-9:
        return "PENETRATES"
    if tip_gap_mm > contact_mm:
        return "NO_CONTACT"
    return ("CONTACT_AT_AN_EXTREME" if extreme_joints
            else "CONTACT_NATURAL_POSE")


def minimise(cost, bounds, rng, n_random=1500, seeds=6, iterations=120,
             starts=()):
    """Random sampling, then a (1+1) evolution strategy per best seed.

    `bounds` is {name: (lo, hi)}; variables with lo == hi stay fixed.
    Returns (x dict, cost, evaluations). Deterministic for a given rng.
    """
    names = [n for n in VARIABLES if n in bounds]
    free = [n for n in names if bounds[n][0] != bounds[n][1]]
    evaluations = 0

    def fixed_point():
        return {n: bounds[n][0] for n in names}

    def score(x):
        nonlocal evaluations
        evaluations += 1
        return cost(x)

    pool = []
    for start in starts:
        x = fixed_point()
        x.update({n: min(max(start.get(n, x[n]), bounds[n][0]),
                         bounds[n][1]) for n in free})
        pool.append((score(x), x))
    for _ in range(n_random):
        x = fixed_point()
        for n in free:
            x[n] = rng.uniform(*bounds[n])
        pool.append((score(x), x))
    pool.sort(key=lambda item: item[0])
    best = pool[0]
    for start_cost, start_x in pool[:seeds]:
        x, fx = dict(start_x), start_cost
        sigma = {n: 0.15 * (bounds[n][1] - bounds[n][0]) for n in free}
        for _ in range(iterations):
            trial = dict(x)
            for n in free:
                trial[n] = min(max(x[n] + rng.gauss(0.0, sigma[n]),
                                   bounds[n][0]), bounds[n][1])
            ft = score(trial)
            if ft < fx:
                x, fx = trial, ft
                for n in free:
                    sigma[n] *= 1.5
            else:
                for n in free:
                    sigma[n] = max(sigma[n] * 0.9,
                                   1e-4 * (bounds[n][1] - bounds[n][0]))
        if fx < best[0]:
            best = (fx, x)
    return best[1], best[0], evaluations


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------
# Blender side
# --------------------------------------------------------------------

def _rad(deg):
    return math.radians(float(deg))


class Ctx:                                        # pragma: no cover
    pass


def _reset(arm):                                  # pragma: no cover
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = Vector((0.0, 0.0, 0.0))
        pb.scale = Vector((1.0, 1.0, 1.0))


def _update():                                    # pragma: no cover
    bpy.context.view_layer.update()


def _np4(matrix):                                 # pragma: no cover
    return np.array([[matrix[r][c] for c in range(4)] for r in range(4)],
                    dtype=float)


def _evaluated(obj):                              # pragma: no cover
    """World-space positions and vertex normals of the evaluated mesh."""
    graph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(graph)
    me = ev.to_mesh()
    n = len(me.vertices)
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    nr = np.empty(n * 3)
    me.vertices.foreach_get("normal", nr)
    me.calc_loop_triangles()
    tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    mw = _np4(ev.matrix_world)
    pos = co.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    nrm = nr.reshape(n, 3) @ mw[:3, :3].T
    ev.to_mesh_clear()
    return pos, nrm, tris.reshape(-1, 3)


def setup(anatomy, arm, body):                    # pragma: no cover
    from blender_scripts.authoring.motion import hand_sweep as H

    ctx = Ctx()
    ctx.anatomy, ctx.arm, ctx.body = anatomy, arm, body
    ctx.AW = _np4(arm.matrix_world)
    ctx.AWi = np.linalg.inv(ctx.AW)
    _reset(arm)
    _update()
    ctx.rest_pos, ctx.rest_nrm, ctx.tris = _evaluated(body)
    n = len(ctx.rest_pos)
    assert n == len(body.data.vertices), "modifier changed the vertex count"

    bone_names = set(arm.data.bones.keys())
    gname = {vg.index: vg.name for vg in body.vertex_groups}
    ctx.vw = []
    for v in body.data.vertices:
        ctx.vw.append([(gname[g.group], g.weight) for g in v.groups
                       if gname.get(g.group) in bone_names
                       and g.weight > 0.0])
    ctx.dominant = [max(w, key=lambda t: t[1])[0] if w else None
                    for w in ctx.vw]

    # torso = everything that is not an arm chain or digit on either side
    arm_bones = set()
    ctx.side = {}
    for side in anatomy.sides:
        chain = anatomy.arm(side)
        digits = {}
        for digit in anatomy.digits_on(side):
            joints = anatomy.joints(digit)
            digits[digit] = [anatomy.bone(side, digit, j) for j in joints]
        hand_bones = {chain["hand"]} | {b for bs in digits.values()
                                        for b in bs}
        distal = {bs[-1] for bs in digits.values() if bs}
        ctx.side[side] = dict(chain=chain, digits=digits,
                              hand_bones=hand_bones, distal=distal)
        arm_bones |= hand_bones | {chain["upper"], chain["lower"]}
    torso_names = {"Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
                   "LeftShoulder", "RightShoulder"}
    ctx.torso_names = torso_names
    is_torso = np.array([d in torso_names for d in ctx.dominant])
    keep = [i for i, t in enumerate(ctx.tris)
            if is_torso[t[0]] and is_torso[t[1]] and is_torso[t[2]]]
    ctx.torso_tris = ctx.tris[keep]
    ctx.torso_bvh = BVHTree.FromPolygons(
        [tuple(p) for p in ctx.rest_pos], [tuple(t) for t in ctx.torso_tris],
        all_triangles=True)
    tv = ctx.rest_pos[np.unique(ctx.torso_tris.reshape(-1))]
    ctx.torso_lo, ctx.torso_hi = tv.min(axis=0) - 0.05, tv.max(axis=0) + 0.05

    # per-side vertex subsets and skinning data
    for side, sd in ctx.side.items():
        chain = sd["chain"]
        groups = {"hand": [], "fore": [], "upper": []}
        for i, d in enumerate(ctx.dominant):
            if d in sd["hand_bones"]:
                groups["hand"].append(i)
            elif d == chain["lower"]:
                groups["fore"].append(i)
            elif d == chain["upper"]:
                groups["upper"].append(i)
        idx = np.array(groups["hand"] + groups["fore"] + groups["upper"],
                       dtype=np.int64)
        sd["n_hand"], sd["n_fore"] = len(groups["hand"]), len(groups["fore"])
        sd["idx"] = idx
        bones = sorted({b for i in idx for b, _ in ctx.vw[i]})
        sd["bones"] = bones
        col = {b: k for k, b in enumerate(bones)}
        W = np.zeros((len(idx), len(bones)))
        for r, i in enumerate(idx):
            total = sum(w for _, w in ctx.vw[i])
            for b, w in ctx.vw[i]:
                W[r, col[b]] = w / total
        sd["W"] = W
        sd["rest_inv"] = [np.linalg.inv(_np4(arm.data.bones[b].matrix_local))
                          for b in bones]
        sd["rest"] = ctx.rest_pos[idx]
        dom = [ctx.dominant[i] for i in idx]
        nh = sd["n_hand"]
        sd["is_distal"] = np.array([d in sd["distal"] for d in dom[:nh]])
        sd["is_digit"] = np.array([d in sd["hand_bones"]
                                   and d != sd["chain"]["hand"]
                                   for d in dom[:nh]])
        sd["digit_of"] = [next((dg for dg, bs in sd["digits"].items()
                                if d in bs), None) for d in dom[:nh]]

    # per-side bends (which way each digit closes, MEASURED on this rig)
    ctx.bends = {}
    for side in anatomy.sides:
        digits = anatomy.digits_on(side)
        opposed = [d for d in digits if H.is_opposable(anatomy, d)]
        thumb = opposed[0] if opposed else None
        fingers = [d for d in digits if d != thumb]
        bends = {}
        for digit in fingers:
            H._clear(arm)
            bends[digit] = H.measure_bend(anatomy, arm, side, digit)
        H._clear(arm)
        if thumb:
            bends[thumb] = H.measure_bend_toward(
                anatomy, arm, side, thumb,
                anatomy.bone(side, fingers[0],
                             anatomy.joints(fingers[0])[-1]))
        H._clear(arm)
        _reset(arm)
        _update()
        ctx.bends[side] = dict(bends=bends, thumb=thumb, fingers=fingers)
    return ctx


def calibrate_wrist(ctx, side):                   # pragma: no cover
    """Palm direction and the wrist flexion/deviation axes, MEASURED.

    Palm direction = the way the middle digit's tip moves when it
    curls. Flexion axis = whichever of local X/Z of the hand bone moves
    the middle tip most along that direction; sign chosen so a positive
    angle flexes toward the palm.
    """
    from blender_scripts.authoring.motion import hand_sweep as H

    arm, anatomy = ctx.arm, ctx.anatomy
    bends = ctx.bends[side]
    digit = "Middle" if "Middle" in bends["fingers"] else bends["fingers"][0]
    tip_name = ctx.side[side]["digits"][digit][-1]
    prox_name = ctx.side[side]["digits"][digit][0]
    hand = arm.pose.bones[ctx.side[side]["chain"]["hand"]]

    def tip_and_base():
        _update()
        return (arm.matrix_world @ arm.pose.bones[tip_name].tail,
                arm.matrix_world @ arm.pose.bones[prox_name].head)

    _reset(arm)
    rest_tip, base = tip_and_base()
    finger = (rest_tip - base).normalized()
    H._pose_digit(anatomy, arm, side, digit, 0.5, bends["bends"][digit])
    curled, _ = tip_and_base()
    move = curled - rest_tip
    palm = (move - finger * move.dot(finger)).normalized()
    _reset(arm)
    scored = []
    for axis in ((1, 0, 0), (0, 0, 1)):
        for sign in (1.0, -1.0):
            _reset(arm)
            hand.rotation_mode = "QUATERNION"
            hand.rotation_quaternion = Quaternion(Vector(axis),
                                                  sign * _rad(15.0))
            tip, _ = tip_and_base()
            scored.append(((tip - rest_tip).dot(palm), axis, sign))
    _reset(arm)
    _update()
    scored.sort(key=lambda s: -abs(s[0]))
    flex_score, flex_axis, flex_sign = scored[0]
    dev_axis = (0, 0, 1) if flex_axis == (1, 0, 0) else (1, 0, 0)
    return {"palm_direction_world": [round(v, 5) for v in palm],
            "flex_axis_local": [flex_axis[0] * flex_sign, 0.0,
                                flex_axis[2] * flex_sign],
            "flex_axis_name": "XZ"[flex_axis[2]],
            "flex_tip_displacement_along_palm_mm_per_15deg": round(
                abs(flex_score) * 1000.0, 3),
            "flex_sign_is_positive": flex_sign > 0,
            "dev_axis_local": list(dev_axis),
            "digit_used": digit,
            "repo_sweep_wrist_flex_axis": "X (arm_sweep.POSES wrist.flex)"}


def apply_pose(ctx, side, x):                     # pragma: no cover
    from blender_scripts.authoring.motion import arm_sweep as A
    from blender_scripts.authoring.motion import hand_sweep as H

    arm, anatomy = ctx.arm, ctx.anatomy
    _reset(arm)
    sd = ctx.side[side]
    chain = sd["chain"]
    pb = arm.pose.bones
    if x.get("cx") or x.get("cz"):
        sh = pb[chain["shoulder"]]
        sh.rotation_mode = "XYZ"
        sh.rotation_euler = (_rad(x.get("cx", 0.0)), 0.0,
                             _rad(x.get("cz", 0.0)))
    up = pb[chain["upper"]]
    up.rotation_mode = "XYZ"
    up.rotation_euler = (_rad(x["ux"]), _rad(x["uy"]), _rad(x["uz"]))
    lo = pb[chain["lower"]]
    lo.rotation_mode = "QUATERNION"
    axis, degrees = A._flexion_move(anatomy, side, x["beta"])
    q_flex = Quaternion(Vector(axis), _rad(degrees))
    q_pron = Quaternion(Vector((0.0, 1.0, 0.0)), _rad(x["rho"]))
    lo.rotation_quaternion = q_flex @ q_pron
    cal = ctx.wrist[side]
    ha = pb[chain["hand"]]
    ha.rotation_mode = "QUATERNION"
    fa = Vector(cal["flex_axis_local"])
    da = Vector(cal["dev_axis_local"])
    ha.rotation_quaternion = (Quaternion(fa, _rad(x["flex"]))
                              @ Quaternion(da, _rad(x["dev"])))
    bends = ctx.bends[side]
    for digit in anatomy.digits_on(side):
        grade = x["ct"] if digit == bends["thumb"] else x["cf"]
        if grade > 0.0 and bends["bends"].get(digit):
            H._pose_digit(anatomy, arm, side, digit, grade,
                          bends["bends"][digit])
    _update()


def lbs(ctx, side):                               # pragma: no cover
    """Posed world positions of this side's arm vertices (numpy LBS)."""
    sd = ctx.side[side]
    posed = np.zeros_like(sd["rest"])
    for k, name in enumerate(sd["bones"]):
        m = _np4(ctx.arm.pose.bones[name].matrix)
        T = ctx.AW @ m @ sd["rest_inv"][k] @ ctx.AWi
        moved = sd["rest"] @ T[:3, :3].T + T[:3, 3]
        posed += sd["W"][:, k:k + 1] * moved
    return posed


def signed_gap(ctx, pts):                         # pragma: no cover
    """Signed distance of points to the REST torso skin: positive is
    outside, negative is inside. inf where far outside the torso box."""
    # outside the torso box: distance to the box (positive, continuous)
    out = np.linalg.norm(
        pts - np.clip(pts, ctx.torso_lo, ctx.torso_hi), axis=1)
    inside = np.all((pts >= ctx.torso_lo) & (pts <= ctx.torso_hi), axis=1)
    for i in np.nonzero(inside)[0]:
        p = Vector(pts[i])
        loc, nrm, _, dist = ctx.torso_bvh.find_nearest(p)
        if loc is None:
            continue
        out[i] = sign_rule(dist, (p - loc).dot(nrm) * ctx.flip)
    return out


def metrics(ctx, side, posed):                    # pragma: no cover
    """Everything one pose is scored on, from posed vertex positions."""
    sd = ctx.side[side]
    nh, nf = sd["n_hand"], sd["n_fore"]
    S, n = ctx.S, ctx.S_normal
    gaps = signed_gap(ctx, posed)
    hand, fore, upper = gaps[:nh], gaps[nh:nh + nf], gaps[nh + nf:]

    def depth(a):
        return float(max(0.0, -np.min(a))) if len(a) else 0.0

    pen = {"hand": depth(hand), "fore": depth(fore), "upper": depth(upper)}
    excess = {k: max(0.0, pen[k] - ctx.base_pen[side][k]) for k in pen}
    hpos = posed[:nh]
    dS = np.linalg.norm(hpos - S, axis=1)
    lateral = np.linalg.norm(
        (hpos - S) - np.outer((hpos - S) @ n, n), axis=1)
    distal = sd["is_distal"]
    tip_i = int(np.argmin(np.where(distal, dS, np.inf)))
    tip_S = float(dS[tip_i])
    near = distal & (lateral <= 0.04)
    tip_skin = float(np.min(np.where(near, hand, np.inf)))
    palmar = ctx.palmar[side]
    fing_pad = palmar & sd["is_digit"]
    palm_pad = palmar & ~sd["is_digit"]

    def pad_gap(mask):
        cost = hand + np.maximum(0.0, lateral - 0.04)
        sel = np.where(mask, cost, np.inf)
        j = int(np.argmin(sel))
        return float(sel[j]), float(hand[j]), float(lateral[j])

    pad_f = pad_gap(fing_pad)
    pad_p = pad_gap(palm_pad)
    thumb = ctx.bends[side]["thumb"]
    if "_nt" not in sd:
        sd["_nt"] = np.array([dg is not None and dg != thumb
                              for dg in sd["digit_of"]])
    nt = sd["_nt"]
    finger_i = int(np.argmin(np.where(distal & nt, dS, np.inf)))
    pad_nt = pad_gap(fing_pad & nt)
    return {
        "finger_tip_to_S_mm": float(dS[finger_i]) * 1000.0,
        "finger_tip_digit": sd["digit_of"][finger_i],
        "pad_nonthumb_cost_mm": pad_nt[0] * 1000.0,
        "pad_nonthumb_gap_mm": pad_nt[1] * 1000.0,
        "pad_nonthumb_lateral_mm": pad_nt[2] * 1000.0,
        "tip_to_S_mm": tip_S * 1000.0,
        "tip_digit": sd["digit_of"][tip_i],
        "tip_skin_gap_mm": tip_skin * 1000.0 if np.isfinite(tip_skin)
        else None,
        "pad_finger_cost_mm": pad_f[0] * 1000.0,
        "pad_finger_gap_mm": pad_f[1] * 1000.0,
        "pad_finger_lateral_mm": pad_f[2] * 1000.0,
        "pad_palm_cost_mm": pad_p[0] * 1000.0,
        "pad_palm_gap_mm": pad_p[1] * 1000.0,
        "pad_palm_lateral_mm": pad_p[2] * 1000.0,
        "penetration_mm": {k: v * 1000.0 for k, v in pen.items()},
        "penetration_excess_mm": {k: v * 1000.0
                                  for k, v in excess.items()},
        "penetration_excess_total_m": sum(excess.values()),
    }


def upper_arm_elevation(ctx, side):               # pragma: no cover
    """Angle of the posed upper arm from hanging straight down."""
    up = ctx.arm.pose.bones[ctx.side[side]["chain"]["upper"]]
    direction = (ctx.arm.matrix_world.to_3x3()
                 @ (up.tail - up.head)).normalized()
    return math.degrees(direction.angle(Vector((0.0, 0.0, -1.0))))


def measure_pose(ctx, side, x):                   # pragma: no cover
    apply_pose(ctx, side, x)
    m = metrics(ctx, side, lbs(ctx, side))
    m["upper_arm_from_hanging_deg"] = upper_arm_elevation(ctx, side)
    return m


def bone_points(ctx, side):                       # pragma: no cover
    """Bone-level reference figures, for comparison with the sweep."""
    sd = ctx.side[side]
    arm = ctx.arm
    world = arm.matrix_world
    tips = {d: world @ arm.pose.bones[bs[-1]].tail
            for d, bs in sd["digits"].items()}
    wrist = world @ arm.pose.bones[sd["chain"]["hand"]].head
    return tips, wrist


def find_targets(ctx):                            # pragma: no cover
    """C (bone-centre) and S (skin), plus what else lies in front."""
    arm = ctx.arm
    chest = arm.matrix_world @ arm.data.bones["Chest"].head_local
    ctx.C = np.array(chest)
    origin = Vector((chest.x, chest.y - 0.8, chest.z))
    hit = ctx.torso_bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)))
    if hit[0] is None:
        raise SystemExit("REFUSED: no torso surface hit in front of the "
                         "Chest bone")
    ctx.S = np.array(hit[0])
    nrm = np.array(hit[1])
    ctx.flip = 1.0
    if nrm[1] > 0.0:                      # forward is -Y; outward -> -Y
        ctx.flip = -1.0
        nrm = -nrm
    ctx.S_normal = nrm
    facts = {
        "C_bone_centre_world": [round(float(v), 6) for v in ctx.C],
        "S_skin_world": [round(float(v), 6) for v in ctx.S],
        "S_outward_normal": [round(float(v), 4) for v in nrm],
        "C_depth_behind_skin_mm": round(
            float(np.linalg.norm(ctx.C - ctx.S)) * 1000.0, 3),
        "normal_orientation_flipped": ctx.flip < 0.0,
        "definition": "C = Chest bone head_local in world space "
                      "(arm_sweep.landmarks 'chest'); S = first hit of a "
                      "ray from (C.x, C.y-0.8, C.z) along +Y (backwards "
                      "of forward -Y) on the TORSO faces of the body mesh",
    }
    # is anything else (garment / ornament objects) in front of S?
    front = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj is ctx.body:
            continue
        pos, _, tris = _evaluated(obj)
        bvh = BVHTree.FromPolygons([tuple(p) for p in pos],
                                   [tuple(t) for t in tris],
                                   all_triangles=True)
        h = bvh.ray_cast(origin, Vector((0.0, 1.0, 0.0)))
        if h[0] is not None:
            front.append({"object": obj.name,
                          "hit_distance_in_front_of_S_mm": round(
                              (ctx.S[1] - h[0][1]) * -1000.0, 2)})
    facts["other_mesh_objects_hit_by_the_same_ray"] = front
    facts["mesh_objects"] = [
        {"name": o.name, "vertices": len(o.data.vertices)}
        for o in bpy.data.objects if o.type == "MESH"]
    return facts


def sweep_reproduction(ctx, eye_height_m):        # pragma: no cover
    """Re-run the sweep lane's own chest target on this scene."""
    from blender_scripts.authoring.motion import arm_sweep as A
    from factory.motion import sweep as sweep_mod

    anatomy, arm = ctx.anatomy, ctx.arm
    props = A.proportions(anatomy, arm, ctx.body)
    crown = props.get("crown_m")
    shoulders = {s: list(arm.matrix_world @ Vector(
        arm.data.bones[anatomy.arm(s)["upper"]].head_local))
        for s in anatomy.sides}
    signs = sweep_mod.side_signs(shoulders, anatomy.side_axis_index())
    rows, _ = A.measure_targets(anatomy, arm, crown, eye_height_m, signs)
    _reset(arm)
    _update()
    out = [r for r in rows if r["target"] == "chest"]
    # the fold arithmetic behind the number
    fold = {}
    for side in anatomy.sides:
        chain = anatomy.arm(side)
        world = arm.matrix_world.to_3x3()
        pbs = arm.pose.bones
        upper = (world @ (pbs[chain["upper"]].tail
                          - pbs[chain["upper"]].head)).length
        lower = (world @ (pbs[chain["lower"]].tail
                          - pbs[chain["lower"]].head)).length
        wrist = arm.matrix_world @ pbs[chain["hand"]].head
        far = max(((arm.matrix_world @ pbs[bs[-1]].tail) - wrist).length
                  for bs in ctx.side[side]["digits"].values())
        sh = arm.matrix_world @ pbs[chain["upper"]].head
        fold[side] = {
            "upper_m": round(upper, 5), "forearm_m": round(lower, 5),
            "wrist_to_farthest_tip_bone_m": round(far, 5),
            "min_fold_m": round(abs(upper - (lower + far)), 5),
            "shoulder_to_C_m": round(float(np.linalg.norm(
                np.array(sh) - ctx.C)), 5),
            "shoulder_to_S_m": round(float(np.linalg.norm(
                np.array(sh) - ctx.S)), 5)}
    return {"rows": out, "fold": fold, "crown_m": crown}


def verify_lbs(ctx, side, x):                     # pragma: no cover
    """Numpy LBS against Blender's own evaluated mesh, same pose."""
    apply_pose(ctx, side, x)
    ours = lbs(ctx, side)
    for obj in bpy.data.objects:
        if obj.type == "MESH":
            obj.hide_set(False)
    _update()
    pos, _, _ = _evaluated(ctx.body)
    theirs = pos[ctx.side[side]["idx"]]
    err = np.linalg.norm(ours - theirs, axis=1)
    moved = np.linalg.norm(theirs - ctx.rest_pos[ctx.side[side]["idx"]],
                           axis=1)
    return (float(err.max()) * 1000.0, float(err.mean()) * 1000.0,
            float(moved.max()) * 1000.0)


def search(ctx, side, cls, objective, limits, tol_mm, seed, effort,
           gap_allow=None, starts=(), elbow_max=None):  # pragma: no cover
    bounds = class_bounds(cls, limits, elbow_max=elbow_max)
    rng = random.Random(seed)
    tol = tol_mm / 1000.0

    def cost(x):
        m = measure_pose(ctx, side, x)
        over = sum(max(0.0, v / 1000.0 - tol)
                   for v in m["penetration_excess_mm"].values())
        gap = (m["tip_to_S_mm"] if objective == "tip"
               else m["finger_tip_to_S_mm"] if objective == "finger"
               else m["pad_nonthumb_cost_mm"] if objective == "padfinger"
               else min(m["pad_finger_cost_mm"], m["pad_palm_cost_mm"]))
        if gap_allow is None:
            reg = 0.0002 * naturalness_cost(x, bounds)
            return gap / 1000.0 + reg + 10.0 * over
        # naturalness pass: least extreme pose whose gap stays allowed
        elev = max(0.0, m["upper_arm_from_hanging_deg"]
                   - SHOULDER_ELEVATION_NATURAL_DEG) / 45.0
        return (naturalness_cost(x, bounds) + elev ** 2
                + 1.0 * max(0.0, gap - gap_allow)
                + 1000.0 * over)

    x, c, evals = minimise(cost, bounds, rng, **effort, starts=starts)
    return x, evals, bounds


def describe(ctx, side, x, bounds, m):            # pragma: no cover
    """A pose as numbers a reader can check."""
    apply_pose(ctx, side, x)
    sd = ctx.side[side]
    chain = sd["chain"]
    arm = ctx.arm
    up = arm.pose.bones[chain["upper"]]
    direction = (arm.matrix_world.to_3x3() @ (up.tail - up.head)).normalized()
    down = Vector((0.0, 0.0, -1.0))
    tips, wrist = bone_points(ctx, side)
    ext = extremes(x, bounds)
    if upper_arm_elevation(ctx, side) > SHOULDER_ELEVATION_NATURAL_DEG:
        ext = sorted(ext + ["upper_arm_above_horizontal"])
    return {
        "params_deg": {k: round(float(v), 3) for k, v in x.items()},
        "utilisation": {k: round(v, 3)
                        for k, v in utilisation(x, bounds).items()},
        "joints_within_15pct_of_limit": ext,
        "upper_arm_direction_world": [round(v, 4) for v in direction],
        "upper_arm_angle_from_hanging_deg": round(math.degrees(
            direction.angle(down)), 2),
        "wrist_world": [round(v, 5) for v in wrist],
        "wrist_to_S_mm": round(float(np.linalg.norm(
            np.array(wrist) - ctx.S)) * 1000.0, 2),
        "wrist_to_C_mm": round(float(np.linalg.norm(
            np.array(wrist) - ctx.C)) * 1000.0, 2),
        "bone_tip_to_C_mm": round(min(float(np.linalg.norm(
            np.array(t) - ctx.C)) for t in tips.values()) * 1000.0, 2),
        "bone_tip_to_S_mm": round(min(float(np.linalg.norm(
            np.array(t) - ctx.S)) for t in tips.values()) * 1000.0, 2),
        "metrics": {k: (round(v, 3) if isinstance(v, float) else v)
                    for k, v in m.items()
                    if k not in ("penetration_mm",
                                 "penetration_excess_mm",
                                 "penetration_excess_total_m")},
        "penetration_mm": {k: round(v, 3)
                           for k, v in m["penetration_mm"].items()},
        "penetration_excess_mm": {
            k: round(v, 3) for k, v in m["penetration_excess_mm"].items()},
        "contact_verdict": contact_verdict(
            m["tip_to_S_mm"],
            max(m["penetration_excess_mm"].values()), ext),
    }


# --------------------------------------------------------------------
# Rendering: matched clay
# --------------------------------------------------------------------

def _views(ctx, side):                            # pragma: no cover
    shoulder = ctx.arm.matrix_world @ Vector(
        ctx.arm.data.bones[ctx.side[side]["chain"]["upper"]].head_local)
    sign = 1.0 if shoulder.x > ctx.S[0] else -1.0
    S = Vector(ctx.S)
    return {
        "front": (Vector((S.x, S.y - 2.0, S.z)), 0.75),
        "side": (Vector((S.x + sign * 2.0, S.y, S.z)), 0.75),
        "oblique": (Vector((S.x + sign * 1.1, S.y - 1.6, S.z + 0.35)), 0.75),
    }


def render_pose(ctx, side, x, tag, out_dir):      # pragma: no cover
    apply_pose(ctx, side, x)
    scene = bpy.context.scene
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name != "chest_contact_marker":
            obj.hide_set(False)
            obj.color = (0.72, 0.72, 0.72, 1.0)
    if not getattr(ctx, "marker", None):
        import bmesh
        me = bpy.data.meshes.new("chest_contact_marker")
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8,
                                  radius=0.005)
        bm.to_mesh(me)
        bm.free()
        ctx.marker = bpy.data.objects.new("chest_contact_marker", me)
        scene.collection.objects.link(ctx.marker)
        ctx.marker.color = (0.9, 0.05, 0.05, 1.0)
        cam = bpy.data.cameras.new("chest_contact_cam")
        cam.type = "ORTHO"
        ctx.cam = bpy.data.objects.new("chest_contact_cam", cam)
        scene.collection.objects.link(ctx.cam)
        scene.camera = ctx.cam
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x = scene.render.resolution_y = 900
        scene.render.image_settings.file_format = "PNG"
        scene.display.shading.light = "STUDIO"
        scene.display.shading.color_type = "OBJECT"
        scene.display.shading.show_cavity = False
        world = scene.world or bpy.data.worlds.new("chest_contact_world")
        scene.world = world
        world.color = (0.93, 0.93, 0.93)
    ctx.marker.location = Vector(ctx.S)
    _update()
    written = []
    target = Vector(ctx.S)
    for view, (location, scale) in _views(ctx, side).items():
        ctx.cam.location = location
        ctx.cam.data.ortho_scale = scale
        ctx.cam.rotation_euler = (target - location).to_track_quat(
            "-Z", "Y").to_euler()
        path = Path(out_dir) / f"{tag}_{view}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        written.append(str(path))
    return written


# --------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------

def run(out_dir, effort_name="full", seed=20260929,
        eye_height_m=1.6127):                     # pragma: no cover
    from blender_scripts.authoring.motion import arm_sweep as A
    from blender_scripts.authoring.motion import common as motion_common

    started = time.time()
    out_dir = Path(out_dir).resolve()
    anatomy = motion_common.Anatomy.load("lord-z", REPO_ROOT)
    arm = A._find_armature(None)
    body = A._body_mesh()
    before = {b.name: b.matrix_basis.copy() for b in arm.pose.bones}
    efforts = {"smoke": dict(n_random=120, seeds=2, iterations=20),
               "full": dict(n_random=2500, seeds=8, iterations=150)}
    effort = efforts[effort_name]
    result = {"schema": "chest-contact/1", "effort": effort_name,
              "effort_params": effort, "seed": seed,
              "penetration_tol_mm": PENETRATION_TOL_MM,
              "contact_mm": CONTACT_MM,
              "limits": {"wrist_repo": WRIST_LIMITS_REPO,
                         "wrist_unity_recalled": WRIST_LIMITS_UNITY,
                         "fingers": FINGER_SOURCE,
                         "elbow_max_deg": ELBOW_MAX,
                         "pronation_max_deg": PRONATION_MAX,
                         "shoulder_swing_search_bound_deg": SHOULDER_SWING,
                         "shoulder_twist_deg": SHOULDER_TWIST,
                         "clavicle_deg": CLAVICLE_MAX,
                         "extreme_fraction": EXTREME_FRACTION},
              "sides": {}}
    try:
        ctx = setup(anatomy, arm, body)
        result["targets"] = find_targets(ctx)
        print("targets", result["targets"], flush=True)
        ctx.wrist = {s: calibrate_wrist(ctx, s) for s in anatomy.sides}
        result["wrist_calibration"] = ctx.wrist
        ctx.base_pen = {}
        ctx.palmar = {}
        for side in anatomy.sides:
            _reset(arm)
            _update()
            rest = lbs(ctx, side)
            m = metrics_base(ctx, side, rest)
            ctx.base_pen[side] = m
            sd = ctx.side[side]
            nh = sd["n_hand"]
            palm = np.array(ctx.wrist[side]["palm_direction_world"])
            ctx.palmar[side] = (ctx.rest_nrm[sd["idx"][:nh]] @ palm) > 0.5
        result["rest_penetration_baseline_mm"] = {
            s: {k: round(v * 1000.0, 3) for k, v in b.items()}
            for s, b in ctx.base_pen.items()}
        result["sweep_reproduction"] = sweep_reproduction(ctx, eye_height_m)
        print("sweep repro", [(r["side"], r["mode"], r.get("tip_gap_m"),
                               r["wrist_gap_m"])
                              for r in result["sweep_reproduction"]["rows"]],
              flush=True)
        # validate the numpy skinning against Blender's evaluated mesh
        probe_x = dict(ux=30.0, uy=20.0, uz=-40.0, beta=100.0, rho=25.0,
                       flex=30.0, dev=10.0, cf=0.6, ct=0.4, cx=0.0, cz=0.0)
        result["lbs_check_mm"] = {}
        for side in anatomy.sides:
            mx, mean, moved = verify_lbs(ctx, side, probe_x)
            result["lbs_check_mm"][side] = {
                "max_error": round(mx, 4), "mean_error": round(mean, 4),
                "max_displacement_from_rest": round(moved, 1)}
        print("lbs check", result["lbs_check_mm"], flush=True)
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                obj.hide_set(True)

        classes = ["straight", "wrist_flexed", "fingers_curled", "both",
                   "straight+clav", "both+clav"]
        for side in anatomy.sides:
            side_out = {}
            for cls in classes:
                limits = WRIST_LIMITS_REPO
                # a class is a SUBSPACE of the ones that free more joints,
                # so its optimum seeds them: the reported minimum can then
                # never get worse as an articulation is added
                seeds_from = [side_out[c]["_x"] for c in SUBSPACES.get(cls, ())
                              if c in side_out]
                x, evals, bounds = search(ctx, side, cls, "tip", limits,
                                          PENETRATION_TOL_MM, seed, effort,
                                          starts=seeds_from)
                m = measure_pose(ctx, side, x)
                entry = describe(ctx, side, x, bounds, m)
                entry["evaluations"] = evals
                entry["_x"] = x
                # the most natural pose that still touches within 10 mm
                allow = max(CONTACT_MM, m["tip_to_S_mm"] + 1.0)
                if m["tip_to_S_mm"] <= CONTACT_MM + 1.0:
                    nx, nevals, _ = search(
                        ctx, side, cls, "tip", limits, PENETRATION_TOL_MM,
                        seed + 1, effort, gap_allow=allow, starts=[x])
                    nm = measure_pose(ctx, side, nx)
                    nat = describe(ctx, side, nx, bounds, nm)
                    nat["evaluations"] = nevals
                    nat["_x"] = nx
                    nat["gap_allowed_mm"] = round(allow, 2)
                    entry["most_natural_within_allowance"] = nat
                side_out[cls] = entry
                print(side, cls, round(m["tip_to_S_mm"], 2), "mm  pen",
                      {k: round(v, 2)
                       for k, v in m["penetration_excess_mm"].items()},
                      "extreme", entry["joints_within_15pct_of_limit"],
                      "t=%.0fs" % (time.time() - started), flush=True)
            # SENSITIVITY TO THE ELBOW CAP: the repo has no sourced elbow
            # limit (150 is the top of its own probe sweep), so show what
            # each cap costs rather than pick one
            for cap in ELBOW_CAPS:
                for cls in ("straight", "both"):
                    x, evals, bounds = search(
                        ctx, side, cls, "tip", WRIST_LIMITS_REPO,
                        PENETRATION_TOL_MM, seed, effort,
                        starts=[side_out[cls]["_x"]], elbow_max=cap)
                    m = measure_pose(ctx, side, x)
                    entry = describe(ctx, side, x, bounds, m)
                    entry["evaluations"] = evals
                    entry["elbow_cap_deg"] = cap
                    entry["_x"] = x
                    side_out[f"{cls}__elbow_cap_{int(cap)}"] = entry
                    print(side, cls, "elbow cap", cap, round(
                        m["tip_to_S_mm"], 2), "mm  pen",
                        {k: round(v, 2) for k, v in
                         m["penetration_excess_mm"].items()}, flush=True)
            # the pad objective and the wider (recalled) wrist range
            for cls, objective, limits, key in (
                    ("both", "pad", WRIST_LIMITS_REPO, "both__pad"),
                    ("both", "tip", WRIST_LIMITS_UNITY,
                     "both__wrist_unity_recalled")):
                x, evals, bounds = search(
                    ctx, side, cls, objective, limits, PENETRATION_TOL_MM,
                    seed, effort,
                    starts=[side_out[cls]["_x"]] if objective == "tip"
                    else [side_out[cls]["_x"]])
                m = measure_pose(ctx, side, x)
                entry = describe(ctx, side, x, bounds, m)
                entry["evaluations"] = evals
                entry["objective"] = objective
                entry["_x"] = x
                side_out[key] = entry
                print(side, key, round(m["tip_to_S_mm"], 2), "tip;",
                      round(m["pad_finger_cost_mm"], 2), "padF",
                      round(m["pad_palm_cost_mm"], 2), "padP", flush=True)
            result["sides"][side] = side_out

        # verify the reported optima with Blender's evaluated mesh and
        # render the matched clay boards
        (out_dir / "renders").mkdir(parents=True, exist_ok=True)
        result["verification"] = {}
        result["renders"] = {}
        for side in anatomy.sides:
            side_out = result["sides"][side]
            best_key = min(
                (k for k in side_out
                 if side_out[k]["penetration_excess_mm"]
                 and max(side_out[k]["penetration_excess_mm"].values())
                 <= PENETRATION_TOL_MM + 1e-9),
                key=lambda k: side_out[k]["metrics"]["tip_to_S_mm"])
            candidates = {"best_overall": best_key, "straight": "straight"}
            nat = side_out[best_key].get("most_natural_within_allowance")
            result["verification"][side] = {}
            for label, key in candidates.items():
                x = side_out[key]["_x"]
                apply_pose(ctx, side, x)
                for obj in bpy.data.objects:
                    if obj.type == "MESH":
                        obj.hide_set(False)
                _update()
                pos, _, _ = _evaluated(body)
                theirs = pos[ctx.side[side]["idx"]]
                em = metrics(ctx, side, theirs)
                result["verification"][side][label] = {
                    "class": key,
                    "numpy_tip_to_S_mm": round(side_out[key]["metrics"][
                        "tip_to_S_mm"], 3),
                    "blender_evaluated_tip_to_S_mm": round(
                        em["tip_to_S_mm"], 3),
                    "blender_evaluated_penetration_excess_mm": {
                        k: round(v, 3)
                        for k, v in em["penetration_excess_mm"].items()},
                    "blender_evaluated_pad_finger_gap_mm": round(
                        em["pad_finger_gap_mm"], 3),
                    "blender_evaluated_pad_palm_gap_mm": round(
                        em["pad_palm_gap_mm"], 3)}
                for obj in bpy.data.objects:
                    if obj.type == "MESH":
                        obj.hide_set(True)
                result["renders"].setdefault(side, {})[label] = render_pose(
                    ctx, side, x, f"{side}_{label}_{key.replace('+','_')}",
                    out_dir / "renders")
            if nat:
                result["renders"][side]["best_natural"] = render_pose(
                    ctx, side, nat["_x"], f"{side}_best_natural",
                    out_dir / "renders")
            rest_x = dict(ux=0.0, uy=0.0, uz=0.0, beta=0.0, rho=0.0,
                          flex=0.0, dev=0.0, cf=0.0, ct=0.0, cx=0.0, cz=0.0)
            result["renders"][side]["rest"] = render_pose(
                ctx, side, rest_x, f"{side}_rest", out_dir / "renders")
    finally:
        for bone in arm.pose.bones:
            bone.matrix_basis = before[bone.name]
        _update()
    result["elapsed_s"] = round(time.time() - started, 1)
    target = out_dir / "chest_contact.json"
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(result, indent=1, sort_keys=True,
                                default=_json_default) + "\n")
    print("WROTE", target, flush=True)
    return result


def _prepare(anatomy, arm, body):                 # pragma: no cover
    ctx = setup(anatomy, arm, body)
    find_targets(ctx)
    ctx.wrist = {s: calibrate_wrist(ctx, s) for s in anatomy.sides}
    ctx.base_pen, ctx.palmar = {}, {}
    for side in anatomy.sides:
        _reset(arm)
        _update()
        ctx.base_pen[side] = metrics_base(ctx, side, lbs(ctx, side))
        sd = ctx.side[side]
        palm = np.array(ctx.wrist[side]["palm_direction_world"])
        ctx.palmar[side] = (ctx.rest_nrm[sd["idx"][:sd["n_hand"]]]
                            @ palm) > 0.5
    return ctx


def reverify(out_dir, source_json):               # pragma: no cover
    """Replay every stored pose and compare numpy skinning with Blender's
    evaluated mesh, vertex by vertex. Writes verify.json."""
    from blender_scripts.authoring.motion import arm_sweep as A
    from blender_scripts.authoring.motion import common as motion_common

    out_dir = Path(out_dir).resolve()
    src = json.load(open(source_json, encoding="utf-8"))
    anatomy = motion_common.Anatomy.load("lord-z", REPO_ROOT)
    arm, body = A._find_armature(None), A._body_mesh()
    before = {b.name: b.matrix_basis.copy() for b in arm.pose.bones}
    report = {"source": str(source_json), "poses": {}}
    try:
        ctx = _prepare(anatomy, arm, body)
        for side, entries in src["sides"].items():
            sd = ctx.side[side]
            for key, entry in entries.items():
                x = entry["_x"]
                apply_pose(ctx, side, x)
                ours = lbs(ctx, side)
                for obj in bpy.data.objects:
                    if obj.type == "MESH":
                        obj.hide_set(False)
                _update()
                pos, _, _ = _evaluated(body)
                theirs = pos[sd["idx"]]
                err = np.linalg.norm(ours - theirs, axis=1)
                worst = int(np.argmax(err))
                vi = int(sd["idx"][worst])
                mo = metrics(ctx, side, ours)
                me = metrics(ctx, side, theirs)
                report["poses"][f"{side}/{key}"] = {
                    "max_err_mm": round(float(err.max()) * 1000, 4),
                    "n_over_1mm": int((err > 0.001).sum()),
                    "worst_vertex": vi,
                    "worst_group": ctx.dominant[vi],
                    "worst_weights": ctx.vw[vi],
                    "numpy_tip_mm": round(mo["tip_to_S_mm"], 3),
                    "evaluated_tip_mm": round(me["tip_to_S_mm"], 3),
                    "numpy_pen_excess_mm": {
                        k: round(v, 3)
                        for k, v in mo["penetration_excess_mm"].items()},
                    "evaluated_pen_excess_mm": {
                        k: round(v, 3)
                        for k, v in me["penetration_excess_mm"].items()}}
                for obj in bpy.data.objects:
                    if obj.type == "MESH":
                        obj.hide_set(True)
                print(side, key, report["poses"][f"{side}/{key}"][
                    "max_err_mm"], flush=True)
    finally:
        for bone in arm.pose.bones:
            bone.matrix_basis = before[bone.name]
        _update()
    with open(out_dir / "verify.json", "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(json.dumps(report, indent=1, sort_keys=True,
                                default=_json_default) + "\n")


def run_finger(out_dir, source_json):             # pragma: no cover
    """The same articulation classes scored on the NON-THUMB fingertips
    (index..little, the digits the sweep's `tip` mode uses), plus the
    non-thumb finger pads, seeded from a finished run's optima."""
    from blender_scripts.authoring.motion import arm_sweep as A
    from blender_scripts.authoring.motion import common as motion_common

    started = time.time()
    out_dir = Path(out_dir).resolve()
    src = json.load(open(source_json, encoding="utf-8"))
    anatomy = motion_common.Anatomy.load("lord-z", REPO_ROOT)
    arm, body = A._find_armature(None), A._body_mesh()
    before = {b.name: b.matrix_basis.copy() for b in arm.pose.bones}
    effort = dict(n_random=2500, seeds=8, iterations=150)
    seed = 20260930
    result = {"schema": "chest-contact-finger/1", "source": str(source_json),
              "objective": "non-thumb fingertip surface to S", "seed": seed,
              "effort_params": effort, "sides": {}, "renders": {}}
    try:
        ctx = _prepare(anatomy, arm, body)
        for obj in bpy.data.objects:
            if obj.type == "MESH":
                obj.hide_set(True)
        classes = ["straight", "wrist_flexed", "fingers_curled", "both",
                   "straight+clav", "both+clav"]
        for side in anatomy.sides:
            prior = [e["_x"] for e in src["sides"][side].values()]
            side_out = {}
            for cls in classes:
                seeds_from = [side_out[c]["_x"] for c in SUBSPACES.get(cls, ())
                              if c in side_out] + prior
                for objective in ("finger", "padfinger"):
                    x, evals, bounds = search(
                        ctx, side, cls, objective, WRIST_LIMITS_REPO,
                        PENETRATION_TOL_MM, seed, effort,
                        starts=seeds_from)
                    m = measure_pose(ctx, side, x)
                    entry = describe(ctx, side, x, bounds, m)
                    entry["_x"] = x
                    entry["evaluations"] = evals
                    entry["objective"] = objective
                    key = cls if objective == "finger" else cls + "__pad"
                    side_out[key] = entry
                    print(side, key, round(m["finger_tip_to_S_mm"], 2),
                          m["finger_tip_digit"], "padNT",
                          round(m["pad_nonthumb_gap_mm"], 2), "lat",
                          round(m["pad_nonthumb_lateral_mm"], 1), "pen",
                          {k: round(v, 2) for k, v in
                           m["penetration_excess_mm"].items()},
                          "t=%.0fs" % (time.time() - started), flush=True)
                    if objective == "finger" and \
                            m["finger_tip_to_S_mm"] <= CONTACT_MM + 1.0:
                        allow = max(CONTACT_MM,
                                    m["finger_tip_to_S_mm"] + 1.0)
                        nx, nev, _ = search(
                            ctx, side, cls, "finger", WRIST_LIMITS_REPO,
                            PENETRATION_TOL_MM, seed + 1, effort,
                            gap_allow=allow, starts=[x])
                        nm = measure_pose(ctx, side, nx)
                        nat = describe(ctx, side, nx, bounds, nm)
                        nat["_x"] = nx
                        nat["evaluations"] = nev
                        entry["most_natural_within_allowance"] = nat
                # the ANY-digit (thumb allowed) natural pass, now with the
                # shoulder-elevation term, seeded from the source run
                src_x = src["sides"][side].get(cls)
                if src_x:
                    m0 = measure_pose(ctx, side, src_x["_x"])
                    allow = max(CONTACT_MM, m0["tip_to_S_mm"] + 1.0)
                    nx, nev, nb = search(
                        ctx, side, cls, "tip", WRIST_LIMITS_REPO,
                        PENETRATION_TOL_MM, seed + 2, effort,
                        gap_allow=allow, starts=[src_x["_x"]])
                    nm = measure_pose(ctx, side, nx)
                    nat = describe(ctx, side, nx, nb, nm)
                    nat["_x"] = nx
                    nat["evaluations"] = nev
                    side_out[cls + "__any_digit_natural"] = nat
                    print(side, cls, "any-digit natural",
                          round(nm["tip_to_S_mm"], 2), nat[
                              "joints_within_15pct_of_limit"], flush=True)
            for cap in ELBOW_CAPS:
                for cls in ("straight", "both"):
                    x, evals, bounds = search(
                        ctx, side, cls, "finger", WRIST_LIMITS_REPO,
                        PENETRATION_TOL_MM, seed, effort,
                        starts=[side_out[cls]["_x"]], elbow_max=cap)
                    m = measure_pose(ctx, side, x)
                    entry = describe(ctx, side, x, bounds, m)
                    entry["_x"] = x
                    entry["elbow_cap_deg"] = cap
                    side_out[f"{cls}__elbow_cap_{int(cap)}"] = entry
                    print(side, cls, "cap", cap,
                          round(m["finger_tip_to_S_mm"], 2),
                          m["finger_tip_digit"], flush=True)
            result["sides"][side] = side_out
        (out_dir / "renders").mkdir(parents=True, exist_ok=True)
        result["verification"] = {}
        for side in anatomy.sides:
            so = result["sides"][side]
            ok = [k for k in so if not k.endswith("__pad")
                  and not k.endswith("__any_digit_natural")
                  and max(so[k]["penetration_excess_mm"].values())
                  <= PENETRATION_TOL_MM + 1e-9]
            best = min(ok, key=lambda k: so[k]["metrics"][
                "finger_tip_to_S_mm"])
            nat = so[best].get("most_natural_within_allowance")
            picks = {"best_finger": (best, so[best]["_x"])}
            if nat:
                picks["best_finger_natural"] = (best, nat["_x"])
            picks["straight_finger"] = ("straight", so["straight"]["_x"])
            result["verification"][side] = {}
            result["renders"][side] = {}
            for label, (key, x) in picks.items():
                apply_pose(ctx, side, x)
                for obj in bpy.data.objects:
                    if obj.type == "MESH":
                        obj.hide_set(False)
                _update()
                pos, _, _ = _evaluated(body)
                em = metrics(ctx, side, pos[ctx.side[side]["idx"]])
                result["verification"][side][label] = {
                    "class": key, "params_deg": {
                        k: round(float(v), 2) for k, v in x.items()},
                    "evaluated_finger_tip_to_S_mm": round(
                        em["finger_tip_to_S_mm"], 3),
                    "evaluated_finger_tip_digit": em["finger_tip_digit"],
                    "evaluated_pad_nonthumb_gap_mm": round(
                        em["pad_nonthumb_gap_mm"], 3),
                    "evaluated_pad_palm_gap_mm": round(
                        em["pad_palm_gap_mm"], 3),
                    "evaluated_penetration_excess_mm": {
                        k: round(v, 3) for k, v in
                        em["penetration_excess_mm"].items()}}
                for obj in bpy.data.objects:
                    if obj.type == "MESH":
                        obj.hide_set(True)
                result["renders"][side][label] = render_pose(
                    ctx, side, x, f"{side}_{label}", out_dir / "renders")
    finally:
        for bone in arm.pose.bones:
            bone.matrix_basis = before[bone.name]
        _update()
    result["elapsed_s"] = round(time.time() - started, 1)
    with open(out_dir / "finger.json", "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(json.dumps(result, indent=1, sort_keys=True,
                                default=_json_default) + "\n")


def metrics_base(ctx, side, posed):               # pragma: no cover
    sd = ctx.side[side]
    nh, nf = sd["n_hand"], sd["n_fore"]
    gaps = signed_gap(ctx, posed)

    def depth(a):
        return float(max(0.0, -np.min(a))) if len(a) else 0.0
    return {"hand": depth(gaps[:nh]), "fore": depth(gaps[nh:nh + nf]),
            "upper": depth(gaps[nh + nf:])}


def _json_default(value):                         # pragma: no cover
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


# --------------------------------------------------------------------
# Launcher (plain Python): the writer lease, then the pinned Blender
# --------------------------------------------------------------------

def _blender_exe():                               # pragma: no cover
    import tomllib
    with open(REPO_ROOT / "config" / "factory.toml", "rb") as handle:
        return tomllib.load(handle)["blender"]["exe"]


def launch(out_dir, effort, wait_s, command="run",
           source=None):                          # pragma: no cover
    import subprocess

    from factory.supervisor.lease import LeaseError, WriterLease

    candidate = REPO_ROOT / CANDIDATE_REL
    digest = sha256_of(candidate)
    if digest != CANDIDATE_SHA256:
        raise SystemExit(f"REFUSED: candidate sha256 {digest} is not "
                         f"{CANDIDATE_SHA256}")
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        raise SystemExit(f"REFUSED: {out_dir} exists; use a fresh run dir")
    out_dir.mkdir(parents=True)
    deadline = time.monotonic() + wait_s
    while True:
        lease = WriterLease(REPO_ROOT, holder="chest-contact", timeout=0.0)
        try:
            lease.acquire()
            break
        except LeaseError:
            if time.monotonic() > deadline:
                raise SystemExit("REFUSED: blender writer lease still "
                                 "held after the wait")
            time.sleep(20)
    try:
        cmd = [_blender_exe(), "--background", "--factory-startup",
               "--python-exit-code", "17", str(candidate),
               "--python", str(Path(__file__).resolve()), "--",
               command, "--out", str(out_dir), "--effort", effort]
        if source:
            cmd += ["--source", str(Path(source).resolve())]
        with open(out_dir / "blender.log", "w", encoding="utf-8",
                  newline="\n") as log:
            code = subprocess.call(cmd, stdout=log,
                                   stderr=subprocess.STDOUT,
                                   cwd=str(REPO_ROOT))
    finally:
        lease.release()
    after = sha256_of(candidate)
    summary = {"blender_exit": code, "candidate_sha256_before": digest,
               "candidate_sha256_after": after,
               "candidate_unchanged": after == digest,
               "script_sha256": sha256_of(Path(__file__))}
    with open(out_dir / "launch.json", "w", encoding="utf-8",
              newline="\n") as handle:
        handle.write(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    return code


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv
        else sys.argv[1:])
    parser = argparse.ArgumentParser(prog="chest_contact")
    parser.add_argument("command", choices=("launch", "run", "reverify", "finger"))
    parser.add_argument("--source")
    parser.add_argument("--out", required=True)
    parser.add_argument("--effort", choices=("smoke", "full"),
                        default="full")
    parser.add_argument("--wait", type=int, default=3600)
    parser.add_argument("--inside", default="run",
                        choices=("run", "reverify", "finger"))
    args = parser.parse_args(argv)
    if args.command == "launch":
        raise SystemExit(launch(args.out, args.effort, args.wait,
                                args.inside, args.source))
    if bpy is None:
        raise SystemExit("REFUSED: `run` must execute inside Blender")
    if args.command == "finger":
        Path(args.out).mkdir(parents=True, exist_ok=True)
        run_finger(args.out, args.source)
        return
    if args.command == "reverify":
        Path(args.out).mkdir(parents=True, exist_ok=True)
        reverify(args.out, args.source)
        return
    run(args.out, args.effort)


if __name__ == "__main__":                        # pragma: no cover
    main()
