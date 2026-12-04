"""The DECLARED, VERSIONED pose matrix and analytic expectations for the arm
twist-helper mechanics oracle (factory/limbs/mechoracle.py), and a synthetic
rig that writes `af-unity-pose-transforms/1` dumps from known rotations.

BOUND BEFORE RUNNING. `SPEC` carries the operating range, the tolerances and
every pose's analytic expectation; `mechoracle.spec_digest(SPEC)` is bound
into the declarations, and the evaluator refuses a spec that changed after
the declarations were written. The tolerances here are the ANALYTIC profile
(dumps quantised to 1e-6 like the probe's): they are numerical, not quality
limits, and they do NOT transfer to a Unity run -- a runtime profile must be
declared from measured noise before that run (`RUNTIME_TOLERANCES` is
deliberately unbound). No area-retention or deg/frame limit is declared:
those are measurements.

THE HELPERS ARE DRIVEN BY THEIR OWN MECHANISM, not by the oracle's math:
the forearm helper by an aim/look-at frame (aim at the Hand, up toward the
up-object carried by the UpperArm, placed by factory.limbs.twist.plan), the
upper-arm helper by the minimal from-to rotation in the Shoulder's space.
The oracle judges them with quaternion swing-twist; agreement is a
cross-check between two constructions, not one construction twice.

Frame: right-handed, +Z up, front -Y, avatar LEFT +X. Every motion is
declared for the LEFT arm about world-bind axes; the Right arm is its mirror
(x -> -x), so the Right's algebraic twists are the Left's negated.
"""
from __future__ import annotations

import copy
import hashlib
import math

import numpy as np

from factory.limbs import mechoracle as O
from factory.limbs import twist as TW

SIDES = ("Left", "Right")
MIRROR = np.diag([-1.0, 1.0, 1.0])

TOLERANCES = {
    "residual_deg": 0.01, "aim_residual_deg": 0.01, "slope": 0.001, "offset_deg": 0.01,
    "max_valid_swing_deg": 170.0, "quaternion_norm": 1e-5, "axis_declaration_deg": 0.5,
    "ratio_defined_min_deg": 1.0, "fit_min_driver_span_deg": 10.0, "influence_zero_mm": 1e-6,
}
#: a Unity run needs its own profile, declared from measured noise BEFORE it:
#: that profile is derived per run by factory.limbs.mechruntime.runtime_profile
#: (bound by spec sha256 into the declarations); nothing static belongs here
RUNTIME_TOLERANCES = None

# ---------------------------------------------------------------- the rig
U_LEN, F_LEN, HAND_LEN = 0.28, 0.25, 0.08
BIND_ELBOW_BEND_DEG = 12.0
RING_RADIUS, RING_N = 0.035, 24
RING_STATIONS = [i / 8.0 for i in range(9)]


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _left_heads():
    U = np.array([0.16, 0.01, 1.45])
    u = _unit([0.72, 0.05, -0.69])
    L = U + U_LEN * u
    front = np.array([0.0, -1.0, 0.0])
    fp = _unit(front - u * float(front @ u))
    c, s = math.cos(math.radians(BIND_ELBOW_BEND_DEG)), math.sin(math.radians(BIND_ELBOW_BEND_DEG))
    f = _unit(c * u + s * fp)
    H = L + F_LEN * f
    return {"Chest": np.array([0.0, 0.0, 1.40]), "LeftShoulder": np.array([0.03, 0.0, 1.45]),
            "LeftUpperArm": U, "LeftLowerArm": L, "LeftHand": H, "_tip": H + HAND_LEN * f}


def _mat_to_q(m):
    m = np.asarray(m, float)
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def _frame(y_dir, ref):
    """A bone frame: local +Y along the bone, +Z toward `ref` (made perpendicular)."""
    y = _unit(y_dir)
    z = _unit(np.asarray(ref, float) - y * float(np.asarray(ref, float) @ y))
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)


def _mirror_q(q):
    """M R M for M = diag(-1, 1, 1)."""
    return np.array([q[0], q[1], -q[2], -q[3]])


PARENTS = {"Chest": None, "Shoulder": "Chest", "UpperArm": "Shoulder", "LowerArm": "UpperArm", "Hand": "LowerArm",
           "ZLowerArmTwist": "LowerArm", "ZLowerArmTwistUp": "UpperArm", "ZUpperArmTwist": "Shoulder"}


def _nm(side, key):
    if key == "Chest":
        return "Chest"
    if key.startswith("Z"):
        return "Z" + side + key[1:]
    return side + key


def arm_axes_left():
    """The Left arm's world-bind anatomical axes: humerus u, forearm f, elbow
    hinge h (+ bends further, the way the bind already bends), wrist
    deviation n = f x h, and the wrist diagonal s = unit(h + n)."""
    hd = _left_heads()
    u = _unit(hd["LeftLowerArm"] - hd["LeftUpperArm"])
    f = _unit(hd["LeftHand"] - hd["LeftLowerArm"])
    h = _unit(np.cross(u, f))
    n = _unit(np.cross(f, h))
    return {"u": u, "f": f, "h": h, "n": n, "s": _unit(h + n)}


def build_rig(chain_k=1):
    """Bind world transforms {name: (pos, quat)} for both sides, the helper
    geometry from factory.limbs.twist.plan, and each bone's parent.
    `chain_k` > 1 adds the plan's forearm twist chain nodes (children of the
    forearm helper, each with its own bind frame); `chain_k` = 1 is the rig
    this fixture always built."""
    hd = _left_heads()
    heads = {"LeftUpperArm": hd["LeftUpperArm"], "RightUpperArm": MIRROR @ hd["LeftUpperArm"],
             "LeftShoulder": hd["LeftShoulder"], "LeftLowerArm": hd["LeftLowerArm"], "LeftHand": hd["LeftHand"]}
    plan = TW.plan(heads, "Left", forearm_segments=chain_k)
    names = TW.helper_names("Left")
    B = plan["bones"]
    ax = arm_axes_left()
    left = {
        "Chest": (hd["Chest"], np.eye(3)),
        "LeftShoulder": (hd["LeftShoulder"], _frame(hd["LeftUpperArm"] - hd["LeftShoulder"], [0.1, -1.0, 0.4])),
        "LeftUpperArm": (hd["LeftUpperArm"], _frame(ax["u"], [0.2, -1.0, 0.1])),
        "LeftLowerArm": (hd["LeftLowerArm"], _frame(ax["f"], [-0.3, -0.2, 1.0])),
        "LeftHand": (hd["LeftHand"], _frame(ax["f"], [0.4, -1.0, 0.3])),
        names["forearm"]: (np.array(B[names["forearm"]]["head"]), _frame(ax["f"], [0.7, 0.3, 1.0])),
        names["forearm_up"]: (np.array(B[names["forearm_up"]]["head"]), _frame(ax["u"], [0.2, -1.0, 0.1])),
        names["upperarm"]: (np.array(B[names["upperarm"]]["head"]), _frame(ax["u"], [-0.5, -1.0, 0.6])),
    }
    nodes = TW.chain_names("Left", chain_k)
    for i, n in enumerate(nodes, start=1):
        # a bind frame of its own, rolled differently per node, so a node that
        # copies its parent's frame is not accidentally right
        left[n] = (np.array(B[n]["head"]), _frame(ax["f"], [0.2 + 0.3 * i, -0.8, 0.5]))
    rig = {}
    for n, (p, m) in left.items():
        rig[n] = (np.asarray(p, float), _mat_to_q(m))
        if n != "Chest":
            rn = n.replace("Left", "Right")
            rig[rn] = (MIRROR @ np.asarray(p, float), _mirror_q(_mat_to_q(m)))
    parents = {}
    for side in SIDES:
        for k, pk in PARENTS.items():
            parents[_nm(side, k)] = _nm(side, pk) if pk else None
        for n in TW.chain_names(side, chain_k):
            parents[n] = TW.helper_names(side)["forearm"]
    return {"bind": rig, "parents": parents, "plan_left": plan, "chain_k": int(chain_k)}


def _order(parents):
    out, seen = [], set()

    def visit(n):
        if n in seen:
            return
        if parents.get(n):
            visit(parents[n])
        seen.add(n)
        out.append(n)
    for n in sorted(parents):
        visit(n)
    return out


def _path(parents, n):
    chain = [n]
    while parents.get(chain[-1]):
        chain.append(parents[chain[-1]])
    return "/".join(["Armature"] + list(reversed(chain)))


# ---------------------------------------------------------------- the spec
def _pose(name, category, motions=None, heading=0.0, forearm=0.0, wrist=0.0, humerus=0.0, in_range=True,
          expect_undefined=()):
    return {"name": name, "category": category, "motions": motions or {}, "heading_deg": heading,
            "analytic_left": {"LowerArm|UpperArm": forearm, "Hand|LowerArm": wrist, "UpperArm|Shoulder": humerus},
            "in_operating_range": in_range, "expect_undefined": list(expect_undefined)}


REACH_TARGETS = {"forward": [0.0, -1.0, 0.0], "overhead": [0.17, -0.05, 0.98], "crossbody": [-0.5, -0.85, 0.0]}


def _poses():
    P = []
    P.append(_pose("rest.play", "zero"))
    for a in (0.5, 4.0, -3.0):
        P.append(_pose("forearm_twist_%+g" % a, "small", {"LowerArm": [["f", a]]}, forearm=a))
    for a in (30, 60, 90, 120, 150, 170, -30, -60, -90):
        P.append(_pose("forearm_twist_%+g" % a, "pronation_supination", {"LowerArm": [["f", a]]}, forearm=a))
    for a in (45, 90, 120):
        P.append(_pose("elbow_bend_%g" % a, "elbow_flexion", {"LowerArm": [["h", a]]}))
    P.append(_pose("wrist_diagonal_60", "pure_diagonal_swing", {"Hand": [["s", 60.0]]}))
    P.append(_pose("wrist_flex_40", "wrist", {"Hand": [["h", 40.0]]}))
    P.append(_pose("wrist_dev_20", "wrist", {"Hand": [["n", 20.0]]}))
    P.append(_pose("combined_bend90_twist60_dev20", "combined",
                   {"LowerArm": [["f", 60.0], ["h", 90.0]], "Hand": [["n", 20.0]]}, forearm=60.0))
    P.append(_pose("combined_bend120_twist-45_diag30", "combined",
                   {"LowerArm": [["f", -45.0], ["h", 120.0]], "Hand": [["s", 30.0]]}, forearm=-45.0))
    for k in REACH_TARGETS:
        P.append(_pose("reach_%s" % k, "reach", {"UpperArm": [["reach", k]]}))
    P.append(_pose("reach_forward_twist60", "reach", {"UpperArm": [["reach", "forward"]], "LowerArm": [["f", 60.0]]},
                   forearm=60.0))
    P.append(_pose("upperarm_roll_30", "humerus", {"UpperArm": [["u", 30.0]]}, humerus=30.0))
    for yaw in (90.0, -135.0):
        P.append(_pose("heading%+g.combined" % yaw, "heading",
                       {"LowerArm": [["f", 60.0], ["h", 90.0]], "Hand": [["n", 20.0]]}, heading=yaw, forearm=60.0))
        P.append(_pose("heading%+g.reach_overhead" % yaw, "heading", {"UpperArm": [["reach", "overhead"]]},
                       heading=yaw))
    # different paths to one final pose
    P.append(_pose("path_A.1_bend90", "path", {"LowerArm": [["h", 90.0]]}))
    P.append(_pose("path_A.final", "path", {"LowerArm": [["f", 60.0], ["h", 90.0]]}, forearm=60.0))
    P.append(_pose("path_B.1_twist60", "path", {"LowerArm": [["f", 60.0]]}, forearm=60.0))
    P.append(_pose("path_B.final", "path", {"LowerArm": [["f", 60.0], ["h", 90.0]]}, forearm=60.0))
    # repeated return to rest
    for i, a in enumerate((90.0, -90.0, 170.0)):
        P.append(_pose("cycle%d.out" % i, "return_to_rest", {"LowerArm": [["f", a]]}, forearm=a))
        P.append(_pose("cycle%d.rest" % i, "return_to_rest"))
    # a path through the +-180 wrap (principal value per pose; unwrapped along the path)
    for a in (150.0, 190.0, 210.0):
        P.append(_pose("wrap_path_%g" % a, "unwrap", {"LowerArm": [["f", a]]}, forearm=O.wrap(a)))
    # singular: outside the operating range, and the oracle must say UNDEFINED
    P.append(_pose("singular.elbow_fold_180", "singular", {"LowerArm": [["h", 180.0]]}, forearm=None,
                   in_range=False, expect_undefined=("LowerArm|UpperArm",)))
    return P


SPEC = {
    "schema": "af-mech-fixture-spec/1",
    "id": "arm-twist-helper-mechanics",
    "version": "0.1.0",
    "frame": "right-handed, +Z up, front -Y, avatar left +X; Right = mirror(Left), algebraic twists negate",
    "conventions": {
        "relative": "D = (P_bind^-1 C_bind)^-1 (P_now^-1 C_now), in C's bind frame",
        "axis": "unit(head(axis_to) - head(axis_from)) at bind, carried into C's bind frame",
        "sign": "hemisphere w >= 0, twist = 2 atan2(v.a, w) in (-180, 180], algebraic",
        "validity": "UNDEFINED when cos(swing/2) < cos(max_valid_swing_deg/2) or the axis has zero length",
        "unwrap": "per pose principal; residual wrapped; paths and the fit unwrapped to the nearest 360k",
        "expected": "expected response = signed_gain * driver twist; the gate is |actual - expected|",
    },
    "operating_range": {"forearm_twist_deg": [-180.0, 180.0], "elbow_bend_total_deg": [0.0, 150.0],
                        "max_valid_swing_deg": TOLERANCES["max_valid_swing_deg"]},
    "tolerances": dict(TOLERANCES),
    "tolerance_profile": "analytic: dumps quantised to 1e-6; numerical, not quality limits",
    "lbs": {"stations": [0.0, 0.25, 0.5, 0.75, 1.0], "band": 0.02, "roll_defined_min_retention": 0.05,
            "weight_sum_tol": 1e-6},
    "helpers": {"forearm": {"signed_gain": -1.0, "constraint_strength": 1.0, "strength_relation": "aim_cancel",
                            "role": "baseline: full-strength cancellation; skin split by twist.split"},
                "upperarm": {"signed_gain": 0.0, "constraint_strength": 1.0, "strength_relation": None,
                             "role": "EXPERIMENT only (swing-only); not a selected solution"}},
    "poses": _poses(),
}
SPEC_SHA256 = O.spec_digest(SPEC)
SUBJECT_SHA256 = hashlib.sha256(("af-mech-fixture-rig/" + SPEC_SHA256).encode()).hexdigest()


def pose(name):
    return next(p for p in SPEC["poses"] if p["name"] == name)


# ---------------------------------------------------------------- kinematics
def _world_motion(side, motions):
    """{joint key: world rotation quaternion} for one side."""
    ax = arm_axes_left()
    out = {}
    for joint, steps in motions.items():
        q = np.array([1.0, 0.0, 0.0, 0.0])
        for axis, val in steps:
            if axis == "reach":
                r = qfrom_to(ax["u"], REACH_TARGETS[val])
            else:
                r = O.qaxis(ax[axis], float(val))
            q = O.qmul(r, q)                      # extrinsic: later steps about the fixed bind axes
        out[joint] = q if side == "Left" else _mirror_q(q)
    return out


def qfrom_to(a, b):
    """Minimal rotation a -> b by Rodrigues (axis a x b, angle acos a.b)."""
    a, b = _unit(a), _unit(b)
    c = float(a @ b)
    ax = np.cross(a, b)
    s = float(np.linalg.norm(ax))
    if s < 1e-12:
        if c > 0:
            return np.array([1.0, 0.0, 0.0, 0.0])
        raise ValueError("antiparallel: the minimal rotation is undefined")
    return O.qaxis(ax / s, math.degrees(math.atan2(s, c)))


def _slerp(q0, q1, w):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9999999:
        q = q0 + w * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - w) * th) * q0 + math.sin(w * th) * q1) / math.sin(th)


MUTATIONS = ("wrong_sign", "doubled", "disconnected", "mirrored_up")
#: how a chain node can be driven wrong: riding its parent (no constraint),
#: carried fully by the LowerArm (global weight 1 -- what the real
#: verify-c493fe6c node did with its fraction on the single source's weight,
#: and what a node on the LowerArm would add), or blended by NLERP instead of
#: slerp
CHAIN_MUTATIONS = ("disconnected", "full", "nlerp")


def _nlerp(q0, q1, w):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if float(q0 @ q1) < 0:
        q1 = -q1
    q = (1 - w) * q0 + w * q1
    return q / np.linalg.norm(q)


def _chain_nodes(rig, W, side, chain_mutation=None):
    """Drive one side's chain nodes by their OWN mechanism -- a rotation
    constraint (one source, LowerArm, at weight 1; GLOBAL weight i/k; world
    space; rest offset baked at bind) blended by slerp -- AFTER the helper
    they hang from has been driven."""
    bind = rig["bind"]
    k = rig.get("chain_k", 1)
    hlp, src = TW.helper_names(side)["forearm"], side + "LowerArm"
    for i, n in enumerate(TW.chain_names(side, k), start=1):
        w = i / k
        hb_p, hb_q = bind[hlp]
        nb_p, nb_q = bind[n]
        hn_p, hn_q = W[hlp]
        pos = hn_p + O.qrot(hn_q, O.qrot(O.qconj(hb_q), nb_p - hb_p))
        ride = O.qmul(hn_q, O.qmul(O.qconj(hb_q), nb_q))
        full = O.qmul(W[src][1], O.qmul(O.qconj(bind[src][1]), nb_q))
        if chain_mutation == "disconnected":
            q = ride
        elif chain_mutation == "full":
            q = full
        elif chain_mutation == "nlerp":
            q = _nlerp(ride, full, w)
        else:
            q = _slerp(ride, full, w)
        W[n] = (pos, q)


def pose_world(rig, p, *, strength=1.0, mutation=None, helpers=("forearm", "upperarm"), chain_mutation=None):
    """World transforms for a declared pose, helpers driven by their own mechanism."""
    bind, parents = rig["bind"], rig["parents"]
    yaw = O.qaxis([0, 0, 1], float(p.get("heading_deg", 0.0)))
    W = {}
    for n in _order(parents):
        pb, qb = bind[n]
        par = parents[n]
        if par is None:
            W[n] = (O.qrot(yaw, pb), O.qmul(yaw, qb))
            continue
        ppb, pqb = bind[par]
        ppn, pqn = W[par]
        Lr = O.qmul(O.qconj(pqb), qb)
        off = O.qrot(O.qconj(pqb), pb - ppb)
        side = "Left" if n.startswith(("Left", "ZLeft")) else "Right"
        key = n[len(side):] if n.startswith(side) else None
        R = _world_motion(side, p.get("motions") or {}).get(key) if key else None
        local = Lr if R is None else O.qmul(Lr, O.qmul(O.qconj(qb), O.qmul(R, qb)))
        W[n] = (ppn + O.qrot(pqn, off), O.qmul(pqn, local))
    for side in SIDES:
        nm = TW.helper_names(side)
        if "forearm" in helpers:
            W[nm["forearm"]] = (W[nm["forearm"]][0], _aim_helper(bind, W, side, nm, strength, mutation))
        if "upperarm" in helpers:
            W[nm["upperarm"]] = (W[nm["upperarm"]][0], _swing_helper(bind, W, side, nm))
        if rig.get("chain_k", 1) > 1:
            _chain_nodes(rig, W, side, chain_mutation)
    return W


def aim_axes_local(bind, side):
    """What HelperConstraints.cs gives the constraint: AimAxis and UpAxis in
    the helper's own bind frame."""
    nm = TW.helper_names(side)
    hp, hq = bind[nm["forearm"]]
    aim = _unit(O.qrot(O.qconj(hq), bind[side + "Hand"][0] - hp))
    up = O.qrot(O.qconj(hq), bind[nm["forearm_up"]][0] - hp)
    return aim, _unit(up - aim * float(up @ aim))


def _aim_helper(bind, W, side, nm, strength, mutation):
    h, par = nm["forearm"], side + "LowerArm"
    aim_l, up_l = aim_axes_local(bind, side)
    hp_n = W[h][0]
    aim_w = _unit(W[side + "Hand"][0] - hp_n)
    upv = W[nm["forearm_up"]][0] - hp_n
    if mutation == "mirrored_up":                 # the up object on the wrong side of the forearm
        upv = O.qrot(O.qaxis(aim_w, 180.0), upv)
    up_w = _unit(upv - aim_w * float(upv @ aim_w))
    Fl = np.stack([aim_l, up_l, np.cross(aim_l, up_l)], axis=1)
    Fw = np.stack([aim_w, up_w, np.cross(aim_w, up_w)], axis=1)
    full = _mat_to_q(Fw @ Fl.T)
    pqn = W[par][1]
    Lr = O.qmul(O.qconj(bind[par][1]), bind[h][1])
    local_full = O.qmul(O.qconj(pqn), full)
    local = _slerp(Lr, local_full, strength)
    D = O.qmul(O.qconj(Lr), local)
    if mutation == "wrong_sign":
        D = O.qconj(D)
    elif mutation == "doubled":
        D = O.qmul(D, D)
    elif mutation == "disconnected":
        D = np.array([1.0, 0.0, 0.0, 0.0])
    return O.qmul(pqn, O.qmul(Lr, D))


def _swing_helper(bind, W, side, nm):
    h, par = nm["upperarm"], side + "Shoulder"
    sq_b, sq_n = bind[par][1], W[par][1]
    a0 = O.qrot(O.qconj(sq_b), bind[side + "LowerArm"][0] - bind[side + "UpperArm"][0])
    a1 = O.qrot(O.qconj(sq_n), W[side + "LowerArm"][0] - W[side + "UpperArm"][0])
    Lr = O.qmul(O.qconj(sq_b), bind[h][1])
    return O.qmul(sq_n, O.qmul(qfrom_to(a0, a1), Lr))


# ---------------------------------------------------------------- dumps
def _row(W, names):
    return [[round(v, 6) for v in O.q_to_row(W[n][0], O.canon(W[n][1]))] for n in names]


def build_dump(poses=None, *, strength=1.0, mutation=None, helpers=("forearm", "upperarm"),
               frames_per_step=3, subject_sha256=SUBJECT_SHA256, chain_k=1, chain_mutation=None,
               chain_parents=None):
    """`chain_k` > 1 adds the forearm twist chain; `chain_mutation` drives it
    wrong (CHAIN_MUTATIONS); `chain_parents` {node: parent} re-parents nodes
    in the recorded hierarchy (a topology negative)."""
    rig = build_rig(chain_k)
    parents = rig["parents"]
    names = _order(parents)
    slots = {n: n for n in names if not n.startswith("Z") and n != "Chest"}
    slots["Chest"] = "Chest"
    rows = [{"source": "rest", "case": "bind.imported", "transforms": _row(rig["bind"], names)}]
    frame = 100
    for p in (SPEC["poses"] if poses is None else poses):
        W = pose_world(rig, p, strength=strength, mutation=mutation, helpers=helpers, chain_mutation=chain_mutation)
        frame += frames_per_step
        rows.append({"source": "sweep", "sweep": p["name"], "case": "fixture", "recorded_frame": frame,
                     "transforms": _row(W, names)})
    if chain_parents:
        parents = dict(parents, **chain_parents)
    return {"schema": O.POSE_TRANSFORMS_SCHEMA, "probe_version": "mechfixture-0.1.0",
            "space": "fixture world metres (right-handed, +Z up); rows px,py,pz,qx,qy,qz,qw quantised to 1e-6",
            "avatar_root": {"name": "MechFixture", "lossy_scale": [1.0, 1.0, 1.0]},
            "humanoid_slots": slots, "subject_sha256": subject_sha256,
            "bones": [{"name": n, "path": _path(parents, n)} for n in names], "poses": rows}


def declarations(helpers=("forearm",), *, subject_sha256=SUBJECT_SHA256, spec_sha256=SPEC_SHA256,
                 with_axes=True, overrides=None):
    rig = build_rig()
    out = []
    for side in SIDES:
        nm = TW.helper_names(side)
        for k in helpers:
            cfg = SPEC["helpers"][k]
            if k == "forearm":
                d = {"bone": nm["forearm"], "side": side, "carrier": side + "UpperArm", "driven": side + "LowerArm",
                     "axis_from": side + "LowerArm", "axis_to": side + "Hand"}
                if with_axes:
                    d["aim_axis_local"] = [float(v) for v in aim_axes_local(rig["bind"], side)[0]]
            else:
                d = {"bone": nm["upperarm"], "side": side, "carrier": side + "Shoulder", "driven": side + "UpperArm",
                     "axis_from": side + "UpperArm", "axis_to": side + "LowerArm"}
            d.update({"signed_gain": cfg["signed_gain"], "constraint_strength": cfg["constraint_strength"],
                      "strength_relation": cfg["strength_relation"]})
            if overrides and (side, k) in overrides:
                d.update(overrides[(side, k)])
            out.append(d)
    return {"subject_sha256": subject_sha256, "spec_sha256": spec_sha256, "helpers": out}


def helper_constraint_rows(*, weight=1.0):
    """The fixture rig's forearm helpers as the Unity bridge reports them
    (assemble-report `helper_constraints`, unity/bridge/HelperConstraints.cs):
    the rows `factory.limbs.mechruntime.declarations_from_constraints` reads.
    Axes come from the bind exactly as the bridge derives them
    (`aim_axes_local`); paths from the fixture hierarchy."""
    rig = build_rig()
    parents = rig["parents"]
    rows = []
    for side in SIDES:
        nm = TW.helper_names(side)
        aim, up = aim_axes_local(rig["bind"], side)
        v = lambda a: {"x": float(a[0]), "y": float(a[1]), "z": float(a[2])}   # noqa: E731
        rows.append({"bone": nm["forearm"], "kind": "aim", "source": side + "Hand", "up_object": nm["forearm_up"],
                     "world_up": "object_up", "ok": True, "weight": weight, "aim_axis_local": v(aim),
                     "up_axis_local": v(up), "solve_in_local_space": False, "is_active": True, "locked": True,
                     "sources": 1, "rotation_at_rest": {"x": 0, "y": 0, "z": 0},
                     "rotation_offset": {"x": 0, "y": 0, "z": 0},
                     "target_path": _path(parents, nm["forearm"]), "source_path": _path(parents, side + "Hand"),
                     "up_object_path": _path(parents, nm["forearm_up"])})
    return {"declared": len(rows), "added": len(rows), "helpers": rows}


def chain_constraint_rows(block, chain_k, *, overrides=None):
    """`block` plus the chain nodes as the bridge's ROTATION path reports
    them (HelperConstraints.cs: bone, kind, source, ok, weight 1 -- a declared
    weight <= 0 is reported as 1 --, global_weight i/k, axes,
    solve_in_local_space, is_active, locked, sources, rotation_at_rest_euler,
    target_path, source_path).
    `overrides` {node: {field: value}} makes the negatives."""
    rig = build_rig(chain_k)
    parents = rig["parents"]
    rows = list(block["helpers"])
    for side in SIDES:
        for i, n in enumerate(TW.chain_names(side, chain_k), start=1):
            r = {"bone": n, "kind": "rotation", "source": side + "LowerArm", "ok": True, "weight": 1.0,
                 "global_weight": i / chain_k, "axes": "xyz", "solve_in_local_space": False, "is_active": True,
                 "locked": True, "sources": 1,
                 "rotation_at_rest_euler": {"x": 0.0, "y": 0.0, "z": 0.0},
                 "target_path": _path(parents, n), "source_path": _path(parents, side + "LowerArm")}
            r.update((overrides or {}).get(n) or {})
            if r.get("_drop"):
                continue
            rows.append(r)
    return {"declared": len(rows), "added": len(rows), "helpers": rows}


def build_mesh(*, zero_influence=False):
    """A forearm tube per side: RING_N vertices at RING_RADIUS around the
    bind forearm axis at each of RING_STATIONS, skin split by the
    production rule (factory.limbs.twist.split): helper 1 - t, LowerArm t."""
    rig = build_rig()
    V, Wt = [], []
    for side in SIDES:
        nm = TW.helper_names(side)
        L, H = rig["bind"][side + "LowerArm"][0], rig["bind"][side + "Hand"][0]
        f = _unit(H - L)
        e1 = _unit(np.cross(f, [0.0, 0.0, 1.0]))
        e2 = np.cross(f, e1)
        for t in RING_STATIONS:
            wh, wl = TW.split(1.0, t)
            if zero_influence:
                wh, wl = 0.0, 1.0
            for k in range(RING_N):
                ph = 2 * math.pi * k / RING_N
                V.append(list(L + t * (H - L) + RING_RADIUS * (math.cos(ph) * e1 + math.sin(ph) * e2)))
                Wt.append({nm["forearm"]: float(wh), side + "LowerArm": float(wl)})
    return {"vertices": V, "weights": Wt}


def mutated(doc, **changes):
    d = copy.deepcopy(doc)
    d.update(changes)
    return d
