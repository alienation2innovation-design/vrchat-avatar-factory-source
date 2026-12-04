"""Runtime twist control for a humanoid arm: WHERE the helpers go, WHAT drives
them, and HOW the skin is split -- derived from the rig, never typed in.

THE MECHANISM (docs/r14/evidence/replay-r1/limbs/02-research-addendum.md,
the Prefabulous twist bone, adopted as the reference): Unity's humanoid rolls
the LowerArm itself when the forearm twists, so the skin at the ELBOW end of
the forearm -- weighted to the LowerArm -- rolls against the upper arm and
wrings (365a8304, arm.supination, calib-v1 sheets). A helper bone at the
elbow, AIMED at the hand and taking its roll from an up-object carried by
the UPPER ARM, swings with the forearm but does not roll with it; the forearm
skin is split linearly between that helper (1.0 at the elbow) and the
LowerArm (1.0 at the wrist), so the roll is spread over the forearm instead
of concentrated at the elbow.

THE UPPER ARM IS A BALL JOINT, and a fixed up direction fails there. The
first construction mirrored the forearm (up-object medial on the Shoulder)
and FLIPPED 175 deg at arm.overhead in Unity Play Mode (verify-7988c601-
...035631Z, ...040024Z): overhead abduction passes through the lateral
direction, anti-parallel to "medial", and every fixed up line is
(anti-)parallel to some common arm direction. The upper-arm helper is
therefore SWING-ONLY: parented to the Shoulder at the joint, aimed at the
elbow, solved in the Shoulder's LOCAL space with NO up object (VRC aim
WorldUp None: the minimal rotation from its rest direction). It follows the
humerus's swing and never its axial roll; its only singularity is the arm
pointing exactly away from its rest direction -- up and into the chest --
which the joint cannot reach; and a local solve is blind to the avatar's yaw.
The two helpers are separate, with separate evidence: forearm support alone
is never credited with the upper arm.

UP-OBJECTS, the one deliberate departure from the reference, and why. The
reference puts the forearm up-object "forward" of the upper arm. At 90 deg of
elbow flexion the forearm points forward too, the up vector becomes parallel
to the aim and the helper's roll is undefined -- it can flip. Here the
forearm up-object lies on the ELBOW HINGE axis (unit(u x f) on the bind),
which is perpendicular to the forearm through the whole flexion range of a
hinge joint; the upper-arm up-object lies MEDIALLY from the shoulder, the
direction a humerus cannot point (into the chest). Both are carried by the
proximal bone, so the helper still "takes its roll from the proximal
segment" exactly as the reference does; the combined bend-and-twist sweep is
what must show the behaviour is equivalent where the reference is defined
and better where it is not.

NAMES keep the humanoid child order (contracts/vrchat/rules-2026-09-03.json
rules[241]/[242]; there is no factory/qa/armchildorder.py): Unity's importer
sorts siblings alphabetically, so a helper named before the chain child
becomes the first child and breaks the mapping. Every helper and up-object
here is `Z<Bone>Twist[Up]`, and every forearm chain node
`Z<Side>LowerArmTwist<i>`, which sorts after any humanoid name (and a chain
node hangs from the helper, never from a humanoid bone).

THE FOREARM TWIST CHAIN (B10 step 2, docs/r14/evidence/replay-r1/limbs/
10-calibration-package-b.md). With the helper cancelling the forearm's twist
at the elbow and the LowerArm carrying all of it at the wrist, a vertex at
mid-forearm is blended 50/50 between two frames tau apart and keeps
cos(tau/2) of its radius -- 0.707 at 90 deg, exactly the measured collapse
(the two-bone LBS limit; no re-weighting of two bones beats it). The
correction is ALLOCATION: k - 1 intermediate nodes carrying i/k of the
twist, the forearm's weight re-split by station across helper, nodes and
LowerArm, so neighbouring frames differ by tau/k and the worst ring keeps
cos(tau/(2k)). k is DERIVED per rig (`forearm_chain_derivation`), never
typed in. The fraction i/k is the node constraint's GLOBAL weight, never its
source weight (`SINGLE_SOURCE_WEIGHT_FINDING`, measured in Unity Play Mode).

Blender-free. Coordinates are one consistent right-handed frame with +Z up
(armature space); which way is LEFT is measured from the rig
(`left_direction`), never assumed (lesson #83).
"""
from __future__ import annotations

import math

import numpy as np


class TwistPlanError(ValueError):
    pass


#: the up-object's offset from its joint, as a fraction of the carrying
#: segment's length -- a lever long enough that the up direction is resolved
#: to well under a degree at single precision, short enough to stay inside
#: the limb's own neighbourhood.
UP_LEVER_FRACTION = 0.2
#: the helper bone's own length, as a fraction of its segment
HELPER_LENGTH_FRACTION = 0.5
#: an elbow bent less than this on the bind has no measurable hinge
MIN_BIND_BEND_DEG = 1.0
#: the girth fraction a forearm ring must keep under the required twist: the
#: EXISTING wrist-seam girth floor (`SEAM_GIRTH_MIN_RATIO`, "the cuff ring is
#: a silhouette; judged tighter"). Its file and line are cited in the recipe
#: (contracts/recipes/arm-mechanics.json runtime_requirements.helpers.chain.
#: floor_source) rather than here, because this core names no product; that
#: script imports bpy, so the value is restated here, and
#: tests/unit/limbs/test_forearm_twist_chain.py reads the cited line back
#: and fails if the two ever differ.
WRIST_SEAM_GIRTH_FLOOR = 0.85
WRIST_SEAM_GIRTH_FLOOR_SOURCE = ("the wrist-seam girth floor SEAM_GIRTH_MIN_RATIO (file:line in recipe arm-mechanics "
                                 "runtime_requirements.helpers.chain.floor_source)")
#: where the motion contract's arm.pronation / arm.supination become a NUMBER
#: (the probe's angle-targeted steps, +-90 deg forearm roll)
REQUIRED_TWIST_SOURCE = "factory/motion/handprobe.py:75 ANGLE_STEPS (forearm_roll_deg)"
#: WHY A CHAIN NODE'S FRACTION IS ITS GLOBAL WEIGHT. Measured in Unity Play
#: Mode (run verify-c493fe6c, its Play-Mode pose-transforms dump; committed
#: excerpt with provenance: tests/fixtures/limbs/c493fe6c): the node
#: Z<Side>LowerArmTwist1, a VRCRotationConstraint with ONE source
#: (<Side>LowerArm) at Weight 0.5 and GlobalWeight 1, followed the LowerArm
#: COMPLETELY -- node-vs-LowerArm 0.00 deg in every pose, node-vs-helper the
#: full LowerArm twist (-90.09 deg at angle.pronate_90). VRC constraints
#: normalise their source weights, so one source at any weight is one source
#: at weight 1. GlobalWeight is what blends between the node's unconstrained
#: rotation (riding its parent) and the fully constrained one.
SINGLE_SOURCE_WEIGHT_FINDING = (
    "a single source's weight cannot fraction a VRC rotation constraint (source weights are normalised): "
    "measured in Unity Play Mode at verify-c493fe6c (excerpt tests/fixtures/limbs/c493fe6c), "
    "Z<Side>LowerArmTwist1 at Weight 0.5 / GlobalWeight 1 followed <Side>LowerArm completely (node-vs-LowerArm "
    "twist 0.00 deg in every pose, node-vs-helper -90.09 deg at angle.pronate_90); the fraction i/k is the "
    "constraint's GLOBAL weight")
#: rig.helper_constraints holds at most 16 rows (schema/avatar-build-manifest-
#: 0.1.0.schema.json maxItems): 2 aim helpers + 2 x (k - 1) nodes <= 16
MAX_FOREARM_SEGMENTS = 8


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise TwistPlanError("a zero-length direction")
    return v / n


def helper_names(side: str) -> dict:
    return {"forearm": "Z%sLowerArmTwist" % side, "forearm_up": "Z%sLowerArmTwistUp" % side,
            "upperarm": "Z%sUpperArmTwist" % side, "upperarm_up": "Z%sUpperArmTwistUp" % side}


def chain_names(side: str, k: int) -> list:
    """The k - 1 intermediate forearm twist nodes, proximal to distal."""
    return ["Z%sLowerArmTwist%d" % (side, i) for i in range(1, int(k))]


# --------------------------------------------------------------------------
# the chain's segment count, derived
# --------------------------------------------------------------------------

def required_forearm_twist_deg(steps=None):
    """(degrees, [step names]) -- the largest |forearm_roll_deg| the probe's
    angle steps demand (factory/motion/handprobe.py ANGLE_STEPS: the motion
    contract's arm.pronation / arm.supination as angle.pronate_90 /
    angle.supinate_90 and the elbow_90 combinations). Refuses when no step
    names a forearm roll."""
    if steps is None:
        from factory.motion import handprobe
        steps = handprobe.ANGLE_STEPS
    vals = [(abs(float(v)), name) for name, targets in steps for (_muscle, key, v) in targets
            if key == "forearm_roll_deg"]
    if not vals:
        raise TwistPlanError("no probe step requires a forearm roll: the required twist cannot be measured")
    top = max(v for v, _ in vals)
    return top, sorted({n for v, n in vals if v == top})


def derive_forearm_segments(required_twist_deg, girth_floor=WRIST_SEAM_GIRTH_FLOOR,
                            max_segments=MAX_FOREARM_SEGMENTS) -> int:
    """The smallest k with cos(required / (2k)) >= floor.

    Two-bone LBS bound: a ring blended between two frames that differ by a
    twist phi about its own axis keeps |(1 - u) + u e^{i phi}| of its radius,
    worst at u = 1/2: cos(phi/2). A k-segment chain puts neighbouring frames
    tau/k apart, so its worst ring keeps cos(tau/(2k)). Refuses a floor
    outside (0, 1), a twist outside [0, 360), or a k past `max_segments`
    (the manifest's helper row limit)."""
    tau = float(required_twist_deg)
    floor = float(girth_floor)
    if not 0.0 < floor < 1.0:
        raise TwistPlanError("girth floor %r is not in (0, 1)" % girth_floor)
    if not 0.0 <= tau < 360.0:
        raise TwistPlanError("required twist %r deg is not in [0, 360)" % required_twist_deg)
    for k in range(1, int(max_segments) + 1):
        if math.cos(math.radians(tau) / (2.0 * k)) >= floor:
            return k
    raise TwistPlanError("a %.1f deg twist at a %.3f floor needs more than %d forearm segments"
                         % (tau, floor, max_segments))


def forearm_chain_derivation(required_twist_deg=None, girth_floor=None, *, segments=None) -> dict:
    """The recorded derivation: inputs with their sources, the rule, k, and
    the bound at k and at k - 1. `segments` overrides k (an explicit
    experiment) and is recorded as such, with the derived value beside it."""
    if required_twist_deg is None:
        req, steps = required_forearm_twist_deg()
        req_src = "%s: %s" % (REQUIRED_TWIST_SOURCE, ", ".join(steps))
    else:
        req, req_src = float(required_twist_deg), "given"
    if girth_floor is None:
        floor, floor_src = WRIST_SEAM_GIRTH_FLOOR, WRIST_SEAM_GIRTH_FLOOR_SOURCE
    else:
        floor, floor_src = float(girth_floor), "given"
    derived = derive_forearm_segments(req, floor)
    k = derived if segments is None else int(segments)
    if not 1 <= k <= MAX_FOREARM_SEGMENTS:
        raise TwistPlanError("forearm segments %r not in [1, %d]" % (segments, MAX_FOREARM_SEGMENTS))
    bound = lambda n: math.cos(math.radians(req) / (2.0 * n))       # noqa: E731
    return {"rule": "smallest k with cos(required_twist / (2k)) >= girth_floor (two-bone LBS bound per segment)",
            "required_twist_deg": req, "required_twist_source": req_src,
            "girth_floor": floor, "girth_floor_source": floor_src,
            "derived_segments": derived, "segments": k,
            "mode": "auto" if segments is None else "explicit",
            "bound_at_segments": bound(k), "bound_at_one_fewer": bound(k - 1) if k > 1 else None,
            "evidence": "docs/r14/evidence/replay-r1/limbs/10-calibration-package-b.md (B10 step 2)"}


def left_direction(heads: dict) -> np.ndarray:
    """Unit vector toward the avatar's LEFT, measured from the two UpperArm
    heads. Refuses when they coincide."""
    try:
        d = np.asarray(heads["LeftUpperArm"], float) - np.asarray(heads["RightUpperArm"], float)
    except KeyError as exc:
        raise TwistPlanError("no head for %s" % exc.args[0]) from exc
    if np.linalg.norm(d) < 1e-6:
        raise TwistPlanError("the two UpperArm heads coincide; which way is left cannot be measured")
    return _unit(d)


def hinge(heads: dict, side: str) -> np.ndarray:
    """The elbow hinge on the bind: unit(u x f). Refuses a straight bind
    elbow (no hinge to measure) rather than inventing one."""
    u = np.asarray(heads[side + "LowerArm"], float) - np.asarray(heads[side + "UpperArm"], float)
    f = np.asarray(heads[side + "Hand"], float) - np.asarray(heads[side + "LowerArm"], float)
    c = np.cross(u, f)
    ang = np.degrees(np.arcsin(min(1.0, np.linalg.norm(c) / (np.linalg.norm(u) * np.linalg.norm(f)))))
    if ang < MIN_BIND_BEND_DEG:
        raise TwistPlanError("%s elbow is straight on the bind (%.2f deg): no hinge to carry" % (side, ang))
    return _unit(c)


def plan(heads: dict, side: str, forearm_segments: int = 1, derivation: dict | None = None) -> dict:
    """The four transforms for one arm: two twist helpers (deforming) and two
    up-objects (non-deforming), each with parent, head and tail, and the aim
    constraint that drives each helper. `heads` maps humanoid bone names to
    armature-space head positions (Shoulder, UpperArm, LowerArm, Hand per
    side are required).

    `forearm_segments` = k > 1 adds the forearm TWIST CHAIN: nodes
    `Z<Side>LowerArmTwist<i>` (i = 1..k-1), each a deforming child of the
    elbow helper `Z<Side>LowerArmTwist`, head at station i/k along
    LowerArm -> Hand (the rig's own joints), declared kind "rotation",
    source `<Side>LowerArm` at source weight 1.0 and GLOBAL weight i/k,
    world space (local false), axes xyz; `derivation`
    (forearm_chain_derivation) is recorded in the plan's `chain`. k = 1
    returns exactly what this function always returned.

    WHY THE FRACTION IS THE GLOBAL WEIGHT, NOT THE SOURCE WEIGHT. The first
    chain declared weight i/k on its single source, and in Unity Play Mode
    the node followed the LowerArm completely (SINGLE_SOURCE_WEIGHT_FINDING:
    verify-c493fe6c, node-vs-LowerArm 0.00 deg, node-vs-helper the full
    twist): VRC constraints normalise source weights, so a lone source at
    0.5 is a lone source at 1. What blends is the constraint's GlobalWeight,
    between the node's UNCONSTRAINED rotation -- riding its parent, the
    elbow helper, which carries the forearm's SWING without its twist (it
    cancels the LowerArm's twist; see the module docstring and
    factory/limbs/mechruntime.py) -- and the FULLY CONSTRAINED rotation, the
    LowerArm's swing + twist with the rest offset baked at activation
    (HelperConstraints.cs: ActivateConstraint, then Locked). The two differ
    by one pure twist tau about the forearm axis, and a SPHERICAL blend of
    two rotations that differ by one rotation about an axis is that rotation
    scaled: swing + g tau at global weight g. So node i carries i/k of the
    twist and neighbouring frames differ by tau/k.

    THE ASSUMPTION THIS STILL MAKES about VRChat rotation constraints: that
    GlobalWeight g blends the unconstrained and constrained rotations by
    SLERP (or anything angle-linear) in world space. A quaternion NLERP
    blend gives the same angle at g = 1/2 (k = 2) but not at other fractions
    (at 90 deg and g = 1/3: 29.28 deg, not 30 -- the fixture's `nlerp` chain
    mutation); a per-Euler-channel blend differs again. It MUST be verified
    in Unity Play Mode by the Lead: factory.limbs.helperevidence measures
    each node against the slerp model at its REPORTED global weight (its
    design error) and the mechanics oracle judges its twist fraction;
    nothing on the host proves it."""
    k = int(forearm_segments)
    if not 1 <= k <= MAX_FOREARM_SEGMENTS:
        raise TwistPlanError("forearm segments %r not in [1, %d]" % (forearm_segments, MAX_FOREARM_SEGMENTS))
    n = helper_names(side)
    for b in ("Shoulder", "UpperArm", "LowerArm", "Hand"):
        if side + b not in heads:
            raise TwistPlanError("no head for %s%s" % (side, b))
    S, U, L, H = (np.asarray(heads[side + b], float) for b in ("Shoulder", "UpperArm", "LowerArm", "Hand"))
    left = left_direction(heads)
    lateral = left if side == "Left" else -left
    medial = -lateral
    upper_len = float(np.linalg.norm(L - U))
    fore_len = float(np.linalg.norm(H - L))
    h = hinge(heads, side)
    # the hinge is a LINE; its sign follows the frame's handedness, so a
    # mirrored facing would put the up-object on the other side of the elbow.
    # A fixed anatomical side picks it: lateral-and-down (an A-posed hinge
    # leans lateral-down, a T-posed one is vertical; both are resolved).
    if float(h @ (lateral - np.array([0.0, 0.0, 1.0]))) < 0.0:
        h = -h
    u_dir = _unit(L - U)
    # the medial up must not be parallel to the upper arm on the bind
    med_perp = medial - u_dir * float(medial @ u_dir)
    if np.linalg.norm(med_perp) < 0.2:
        raise TwistPlanError("%s upper arm points medially on the bind; no up reference" % side)
    bones = {
        n["forearm"]: {"parent": side + "LowerArm", "head": L, "tail": L + (H - L) * HELPER_LENGTH_FRACTION,
                       "deform": True},
        n["forearm_up"]: {"parent": side + "UpperArm", "head": L + h * UP_LEVER_FRACTION * upper_len,
                          "tail": L + h * UP_LEVER_FRACTION * upper_len + u_dir * 0.05 * upper_len,
                          "deform": False},
        n["upperarm"]: {"parent": side + "Shoulder", "head": U, "tail": U + (L - U) * HELPER_LENGTH_FRACTION,
                        "deform": True},
    }
    constraints = [
        {"bone": n["forearm"], "kind": "aim", "source": side + "Hand", "up_object": n["forearm_up"],
         "world_up": "object_up", "weight": 1.0,
         "why": "forearm twist helper at the elbow: swings with the forearm, takes its roll from the upper "
                "arm's elbow hinge (factory/limbs/twist.py)"},
        {"bone": n["upperarm"], "kind": "aim", "source": side + "LowerArm", "world_up": "none",
         "weight": 1.0,
         "why": "upper-arm swing-only helper at the shoulder: follows the humerus's swing by the minimal "
                "rotation from rest in the Shoulder's local space, never its roll (factory/limbs/twist.py)"},
    ]
    nodes = chain_names(side, k)
    for i, node in enumerate(nodes, start=1):
        head = L + (H - L) * (i / k)
        bones[node] = {"parent": n["forearm"], "head": head,
                       "tail": head + (H - L) * (HELPER_LENGTH_FRACTION / k), "deform": True}
        constraints.append(
            {"bone": node, "kind": "rotation", "source": side + "LowerArm", "weight": 1.0, "global_weight": i / k,
             "axes": "xyz", "local": False,
             "why": "forearm twist chain node %d/%d: child of the elbow helper (swing, no twist), rotation "
                    "constraint on the LowerArm (swing + twist), source weight 1, GLOBAL weight %d/%d -> swing + "
                    "%d/%d of the twist IF GlobalWeight blends by slerp; a single source's weight cannot "
                    "fraction it (measured, verify-c493fe6c); verified only in Unity Play Mode "
                    "(factory/limbs/twist.py)" % (i, k, i, k, i, k)})
    out = {"side": side, "bones": {b: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                       for kk, vv in v.items()} for b, v in bones.items()},
           "constraints": constraints,
           "measured": {"upper_len": upper_len, "fore_len": fore_len, "hinge": h.tolist(),
                        "lateral": lateral.tolist()},
           "segments": {n["forearm"]: {"bone": side + "LowerArm", "from": L.tolist(), "to": H.tolist()},
                        n["upperarm"]: {"bone": side + "UpperArm", "from": U.tolist(), "to": L.tolist()}}}
    if k > 1:
        out["chain"] = {"segments": k, "helper": n["forearm"], "bone": side + "LowerArm", "nodes": nodes,
                        "stations": [i / k for i in range(1, k)], "from": L.tolist(), "to": H.tolist(),
                        "derivation": derivation}
    return out


def chain_problems(p: dict) -> list:
    """Everything wrong with one side's planned chain, or []: each node
    present as a deforming bone parented to the elbow helper, head at its
    station on LowerArm -> Hand, declared kind rotation on the LowerArm at
    source weight exactly 1 and GLOBAL weight i/k in (0, 1), world space,
    axes xyz. A fraction carried by the source weight is refused
    (SINGLE_SOURCE_WEIGHT_FINDING). The stage refuses on any."""
    c = p.get("chain")
    if not c:
        return []
    out = []
    k, side = int(c["segments"]), p["side"]
    helper = helper_names(side)["forearm"]
    decl = {x["bone"]: x for x in p.get("constraints") or []}
    L, H = np.asarray(c["from"], float), np.asarray(c["to"], float)
    for i, node in enumerate(chain_names(side, k), start=1):
        b = (p.get("bones") or {}).get(node)
        if b is None:
            out.append("%s: chain node missing from the plan" % node)
            continue
        if b.get("parent") != helper:
            out.append("%s: parented to %r, the chain needs the elbow helper %s" % (node, b.get("parent"), helper))
        if b.get("deform") is not True:
            out.append("%s: not a deforming bone" % node)
        if np.abs(np.asarray(b["head"], float) - (L + (H - L) * (i / k))).max() > 1e-9:
            out.append("%s: head is not at station %d/%d" % (node, i, k))
        d = decl.get(node)
        if d is None:
            out.append("%s: no rotation declaration: a dead bone" % node)
            continue
        w, g = d.get("weight"), d.get("global_weight")
        if d.get("kind") != "rotation" or d.get("source") != side + "LowerArm":
            out.append("%s: declared %r on %r, the chain needs rotation on %sLowerArm"
                       % (node, d.get("kind"), d.get("source"), side))
        if not is_number(w) or float(w) != 1.0:
            out.append("%s: source weight %r, the chain needs exactly 1.0 -- %s"
                       % (node, w, SINGLE_SOURCE_WEIGHT_FINDING))
        if not is_number(g) or not 0.0 < float(g) < 1.0 or abs(float(g) - i / k) > 1e-9:
            out.append("%s: global_weight %r, the chain needs %d/%d in (0, 1) (absent reads as 1: the node "
                       "follows the LowerArm fully)" % (node, g, i, k))
        if d.get("local") is not False or d.get("axes") != "xyz":
            out.append("%s: local=%r axes=%r, the chain needs world space on xyz"
                       % (node, d.get("local"), d.get("axes")))
    return out


def is_number(x) -> bool:
    """A finite int or float that is not a bool."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x))


def station(points, start, end):
    """Fraction along start->end of each point's projection, clipped to [0, 1]."""
    a = np.asarray(start, float)
    d = np.asarray(end, float) - a
    return np.clip((np.asarray(points, float) - a) @ d / float(d @ d), 0.0, 1.0)


def split(w_bone, t):
    """(helper, bone) weights: the bone's own weight per vertex is divided,
    helper = w * (1 - t), bone = w * t -- 1.0 helper at the segment's start,
    1.0 bone at its end, linear between (the reference's split). Every other
    group is untouched and the vertex's total is kept exactly."""
    w = np.asarray(w_bone, float)
    t = np.asarray(t, float)
    return w * (1.0 - t), w * t


def split_chain(w_bone, t, k):
    """[helper, node_1, ..., node_{k-1}, bone] weights: the bone's own weight
    per vertex distributed piecewise-linearly by its station t (clipped to
    [0, 1]) across the chain's k + 1 frames at t = 0, 1/k, ..., 1 -- a vertex
    between frames j and j + 1 gets w (1 - u) on j and w u on j + 1, with
    u = t k - j. Every other group is untouched and the vertex's total is
    kept (the upper share is w minus the lower one). k = 1 IS `split`,
    byte for byte."""
    k = int(k)
    if k < 1:
        raise TwistPlanError("a chain needs at least one segment (k=%r)" % k)
    if k == 1:
        return list(split(w_bone, t))
    w = np.asarray(w_bone, float)
    s = np.clip(np.asarray(t, float), 0.0, 1.0) * k
    j = np.minimum(np.floor(s).astype(int), k - 1)
    lo = w * (1.0 - (s - j))
    hi = w - lo
    return [np.where(j == m, lo, 0.0) + np.where(j + 1 == m, hi, 0.0) for m in range(k + 1)]
