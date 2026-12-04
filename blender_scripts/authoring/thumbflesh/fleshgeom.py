"""The thumb's arithmetic. No `bpy`; every function here is unit tested.

Vector algebra is imported from `hand/handgeom`, not copied, for the
reason `palm/palmgeom` gives: that module is owned by `z11-hand-shell`
and is read-only here, and importing it is how two lanes' numbers are
kept from drifting apart. The taper and the cap come from there too --
this thumb is the same claw the accepted fingers are, sampled the same
way, so a difference between the thumb and a finger is a difference
somebody chose rather than a difference in the code that drew them.

FOUR THINGS THIS MODULE DECIDES, and each carries the measurement that
produced it.

**1. WHERE THE FREE THUMB STARTS.** At `ThumbProximal.tail`, which is
the METACARPAL HEAD. On a Unity/VRChat humanoid `ThumbProximal` is the
metacarpal, not a phalanx; the fingers have no metacarpal bone at all,
so `{Digit}Proximal.head` IS the knuckle. Measured on
`8.2.0-pc-palm-shell/p1-minimum`, projected onto the Hand bone in
armature space:

    LeftThumbProximal.tail   106.7140 mm along Hand   fraction 0.8676
    LeftLittleProximal.head  107.6869 mm along Hand   fraction 0.8755

Those two are the same row to within 0.97 mm. So the thumb's free
length is `112.0 - 57.5999 = 54.4 mm` against Little's 57.2321 mm --
**0.9505**, not the 1.9569 the brief quotes. 1.9569 compares a
three-bone sum that INCLUDES a metacarpal against three-bone sums that
exclude one. Both numbers are arithmetically correct; only one of them
describes the digit a viewer sees.

**2. THE TAPER IS THE FINGERS' OWN.** `handgeom.fit_taper_exponent`
over the adjacent digit's raw vertex scatter, clamped to the accepted
`CLAW_EXPONENT_MIN/MAX`. Not a number this lane invented, and not a
number this lane tuned: it is measured off the digit the thumb sits
next to on the same mesh.

**3. THE PAD HAS TO EXIST, AND BY CONSTRUCTION.** Gary's ruling 5 is
`pinch <= 5 mm` between the thumb's palmar pad and the Index. The pad
is `{side}ThumbDistal` at a weight of at least 0.5, and it has ZERO
vertices on every build in this lineage. `segment_weights` puts a
plateau of weight 1.0 on `ThumbDistal` over the distal part of the
chain, so a schedule that samples that plateau CANNOT produce an empty
pad -- and `pad_ring_count` is the function that says whether it does.

**4. THE MIRROR IS BUILT, NOT COPIED.** This mesh has no bit-exact
mirror pairing in the hand: 0 partners out of 263. So the rings are
generated from each side's OWN bones in a frame whose first axis is a
TRUE vector (the Hand bone direction, which reflects cleanly) and whose
second is `cross(u, e1)` -- a PSEUDO-vector, which does not. Reflecting
X therefore maps left ring `theta` to right ring `-theta`, so the right
side is generated with the azimuth sign flipped. That is not a detail:
it is the same sign error that opened one eyelid while closing the
other, and `mirror_residual_mm` is the check that it did not happen
again.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402

# Re-exported so the thumb provably uses the hand lane's algebra.
sub = hg.sub
add = hg.add
scale = hg.scale
dot = hg.dot
cross = hg.cross
length = hg.length
dist = hg.dist
normalized = hg.normalized
median = hg.median

#: `{side}Thumb...`, in chain order. `Proximal` is the METACARPAL.
THUMB_JOINTS = ("ThumbProximal", "ThumbIntermediate", "ThumbDistal")

#: The pad's weight floor, quoted from ruling 5's instrument
#: (`thumb/thumbpinch.py`) and never redefined here. A vertex is on the
#: pad when its `ThumbDistal` weight is at least this.
PAD_WEIGHT_FLOOR = 0.5

#: Shaft ring pitch. `handgeom.tip_schedule` uses 3.2 mm for the
#: transition band on the accepted fingers; the thumb's shaft is
#: sampled at the same pitch so the two digits carry the same density.
SHAFT_PITCH_MM = 3.2

#: Where the claw dome takes over from the shaft, measured from the
#: tip. The accepted fingers' claw rims sit at 9.88 to 13.20 mm, and
#: `CLAW_ANGLES_DEG` was chosen against that range -- so staying inside
#: it is what makes the +/-3.5 mm tip window hold on the thumb for the
#: same reason it holds on the fingers, rather than by luck.
CLAW_RIM_MM = 12.0

#: The joint handoff width. A weight that switches from one bone to the
#: next at a point is a crease under rotation; a linear ramp over this
#: many millimetres either side of the joint is a knuckle. Half the
#: shortest thumb segment (23.52 mm) would be 11.76; 6 mm is well
#: inside every segment on this rig and leaves a plateau on all three.
JOINT_BLEND_MM = 6.0


def smoothstep01(t: float) -> float:
    """C1 smoothstep, clamped. `blender_scripts/builder/v2` house form."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------
# the chain
# ---------------------------------------------------------------------

def chain_bounds_mm(segment_lengths_mm):
    """Cumulative joint stations along the chain, root first.

    `[57.5999, 30.88, 23.52]` -> `[0.0, 57.5999, 88.4799, 112.0]`.
    """
    out = [0.0]
    for s in segment_lengths_mm:
        out.append(out[-1] + s)
    return out


def free_start_mm(segment_lengths_mm):
    """Where the FREE thumb starts: the metacarpal head.

    This is the whole of §1 in one line, and it is the only place the
    metacarpal/phalanx distinction turns into a number the shell uses.
    """
    return float(segment_lengths_mm[0])


def free_length_mm(segment_lengths_mm):
    return float(sum(segment_lengths_mm[1:]))


def point_on_chain(joints_xyz, s_mm, bounds_mm):
    """The chain point `s_mm` from the root, walking the POLYLINE.

    On this rig the three thumb bones are collinear to 1e-4 mm -- the
    segment sum is 111.9999 and the straight root-to-tip distance is
    111.9999 -- so a straight axis would give the same answer today.
    It is walked as a polyline anyway, because a later lane that bends
    the chain must not silently get a straight thumb.
    """
    if s_mm <= bounds_mm[0]:
        a, b, lo, hi = joints_xyz[0], joints_xyz[1], bounds_mm[0], bounds_mm[1]
    elif s_mm >= bounds_mm[-1]:
        a, b = joints_xyz[-2], joints_xyz[-1]
        lo, hi = bounds_mm[-2], bounds_mm[-1]
    else:
        k = 0
        while k + 2 < len(bounds_mm) and s_mm >= bounds_mm[k + 1]:
            k += 1
        a, b, lo, hi = joints_xyz[k], joints_xyz[k + 1], bounds_mm[k], bounds_mm[k + 1]
    f = (s_mm - lo) / (hi - lo) if hi > lo else 0.0
    return add(a, scale(sub(b, a), f))


# ---------------------------------------------------------------------
# the frame, and the mirror
# ---------------------------------------------------------------------

def ring_frame(axis_u, reference):
    """`(e1, e2)` perpendicular to `axis_u`.

    `e1` is `reference` with the axial part removed. `reference` MUST
    be a true vector -- the Hand bone's own direction is used, and it
    reflects cleanly across X. `e2 = cross(u, e1)` is a PSEUDO-vector
    and does not, which is why `ring_points` takes a sign.
    """
    u = normalized(axis_u)
    r = sub(reference, scale(u, dot(reference, u)))
    if length(r) < 1e-12:
        raise ValueError("the reference vector is parallel to the axis")
    e1 = normalized(r)
    return e1, cross(u, e1)


def ring_points(centre, e1, e2, radius_mm, n, sign=1, phase=0.0):
    """`n` points on the circle, in metres, azimuth sense `sign`.

    `sign` is +1 on the left and -1 on the right. With `e1` a true
    vector and `e2` a pseudo-vector, `reflect_X(p_L(theta))` is
    `p_R(-theta)`, so the right side traverses the other way -- which
    also reverses the winding, which is exactly what a mirrored surface
    needs. Getting this wrong does not look wrong until it deforms.
    """
    r = radius_mm / 1000.0
    out = []
    for i in range(n):
        th = phase + sign * 2.0 * math.pi * i / n
        out.append(add(centre, add(scale(e1, r * math.cos(th)),
                                   scale(e2, r * math.sin(th)))))
    return out


def reflect_x(p):
    return (-p[0], p[1], p[2])


def best_aligned_mirror_mm(left_points, right_points):
    """Mirror residual over the best cyclic alignment of two loops.

    For INHERITED loops. `mirror_residual_mm` compares index for
    index, which is only legitimate on points this lane generated:
    a rim's traversal starts wherever `_boundary_cycle` happened to
    start, so an index-for-index comparison of two rims reports
    tens of millimetres of "asymmetry" that is entirely a labelling
    difference. Reported alongside the offset it chose, so a reader
    can see the alignment was searched rather than assumed.
    """
    if len(left_points) != len(right_points):
        raise ValueError("mirror check needs equal-length loops")
    m = len(left_points)
    ref = [reflect_x(p) for p in left_points]
    best = None
    for direction in (1, -1):
        for off in range(m):
            w = 0.0
            for i in range(m):
                j = (off + direction * i) % m
                w = max(w, dist(ref[i], right_points[j]) * 1000.0)
            if best is None or w < best[0]:
                best = (w, off, direction)
    return {"worst_mm": best[0], "offset": best[1],
            "direction": best[2]}


def mirror_residual_mm(left_points, right_points):
    """Worst `|reflect_X(L_i) - R_i|`, in millimetres.

    Index-for-index, which is legitimate HERE and nowhere else on this
    mesh: these points were GENERATED, in the same order, from bones
    that are themselves mirrored. The existing hand has 0 bit-exact
    mirror partners out of 263, so this check must never be pointed at
    inherited geometry.
    """
    if len(left_points) != len(right_points):
        raise ValueError("mirror check needs equal-length rings")
    worst = 0.0
    for a, b in zip(left_points, right_points):
        worst = max(worst, dist(reflect_x(a), b) * 1000.0)
    return worst


# ---------------------------------------------------------------------
# the profile
# ---------------------------------------------------------------------

def power_radius(x_from_tip_mm, rim_x_mm, rim_r_mm, p):
    """`r = r_rim (x / x_rim)^p`, the fingers' own claw law."""
    if x_from_tip_mm <= 0.0:
        return 0.0
    return rim_r_mm * (x_from_tip_mm / rim_x_mm) ** p


def shaft_schedule(rim_x_mm, rim_r_mm, p, claw_rim_mm=CLAW_RIM_MM,
                   pitch_mm=SHAFT_PITCH_MM):
    """Rings from the cut rim down to where the claw takes over.

    Returns `[(x_from_tip_mm, radius_mm), ...]`, proximal first, NOT
    including the rim itself and NOT including the claw.
    """
    if rim_x_mm <= claw_rim_mm:
        return []
    gap = rim_x_mm - claw_rim_mm
    n = max(1, int(round(gap / pitch_mm)))
    out = []
    for k in range(1, n + 1):
        x = rim_x_mm - gap * k / n
        out.append((x, power_radius(x, rim_x_mm, rim_r_mm, p)))
    return out


def thumb_schedule(rim_x_mm, rim_r_mm, p, claw_rim_mm=CLAW_RIM_MM,
                   pitch_mm=SHAFT_PITCH_MM):
    """The whole digit: shaft at a fixed pitch, then the claw.

    The claw is `handgeom.claw_schedule` at the accepted
    `CLAW_ANGLES_DEG`, handed the radius the shaft law itself reaches
    at `claw_rim_mm` -- so the two halves meet with no step, and the
    tip window is decided by the same construction that decided it on
    the fingers.
    """
    if rim_x_mm <= 0.0:
        raise ValueError("the rim must sit proximal of the tip")
    shaft = shaft_schedule(rim_x_mm, rim_r_mm, p, claw_rim_mm, pitch_mm)
    x_claw = min(claw_rim_mm, rim_x_mm)
    r_claw = power_radius(x_claw, rim_x_mm, rim_r_mm, p)
    claw = hg.claw_schedule(x_claw, r_claw, p)
    #: `claw_schedule` returns proximal-first at 78..18 degrees, and
    #: the shaft is already proximal-first, so the concatenation is
    #: monotone in `x` decreasing. Checked, not assumed:
    out = [row for row in shaft if row[0] > claw[0][0] + 1e-9] + list(claw)
    for a, b in zip(out, out[1:]):
        if b[0] >= a[0]:
            raise ValueError("the schedule is not monotone toward the tip")
    return out


# ---------------------------------------------------------------------
# the weights, and the pad
# ---------------------------------------------------------------------

def segment_weights(s_mm, bounds_mm, names=THUMB_JOINTS,
                    blend_mm=JOINT_BLEND_MM):
    """`{bone: weight}` at `s_mm` along the chain. Sums to 1.

    A plateau on each bone with a linear ramp `blend_mm` either side of
    each joint. Two bones at most are ever non-zero, so the handoff is
    a straight blend and not a three-way average.
    """
    if len(names) + 1 != len(bounds_mm):
        raise ValueError("bounds must have one more entry than names")
    s = min(max(s_mm, bounds_mm[0]), bounds_mm[-1])
    for k in range(len(names)):
        lo, hi = bounds_mm[k], bounds_mm[k + 1]
        if not (lo <= s <= hi):
            continue
        if k + 1 < len(names) and s > hi - blend_mm:
            f = (s - (hi - blend_mm)) / (2.0 * blend_mm)
            f = min(0.5, max(0.0, f))
            return {names[k]: 1.0 - f, names[k + 1]: f}
        if k > 0 and s < lo + blend_mm:
            f = ((lo + blend_mm) - s) / (2.0 * blend_mm)
            f = min(0.5, max(0.0, f))
            return {names[k]: 1.0 - f, names[k - 1]: f}
        return {names[k]: 1.0}
    return {names[-1]: 1.0}


def pad_ring_count(schedule, chain_len_mm, bounds_mm, names=THUMB_JOINTS,
                   blend_mm=JOINT_BLEND_MM, floor=PAD_WEIGHT_FLOOR):
    """How many scheduled rings land on the pad at `floor` or above.

    THIS IS THE LANE'S WHOLE POINT AS A NUMBER. Ruling 5 measures a
    pinch between the thumb's palmar pad and the Index, and on every
    build in this lineage `{side}ThumbDistal` carries ZERO vertices at
    `floor`. A schedule with `pad_ring_count == 0` would author a thumb
    that STILL cannot be measured, which is a different failure from
    authoring one that pinches badly.
    """
    n = 0
    rows = []
    for x, r in schedule:
        s = chain_len_mm - x
        w = segment_weights(s, bounds_mm, names, blend_mm).get(names[-1], 0.0)
        if w >= floor:
            n += 1
            rows.append((round(x, 4), round(r, 4), round(w, 6)))
    return {"rings_on_pad": n, "rows": rows, "floor": floor}


def seam_full_mm(rim_x_mm, chain_len_mm, free_start_mm):
    """Where the web finishes handing over: the METACARPAL HEAD.

    The rim is cut on the palm, PROXIMAL of the metacarpal head --
    measured, 65.71 mm from the tip against the head's 54.40 -- so
    the web spans the last 11.3 mm of metacarpal. Ending the
    handover exactly there is what makes the thenar palm and the
    free thumb thumb. A flat fraction of the rim distance (0.30 was
    tried first) puts the halfway point 9.9 mm out, past the head,
    and `{side}ThumbProximal` then never reaches the 0.5 floor
    anywhere on the authored surface.
    """
    return max(1.0, rim_x_mm - (chain_len_mm - free_start_mm))


def seam_blend(x_from_tip_mm, rim_x_mm, full_mm=None):
    """How much of a ring's weight is the THUMB rather than the rim's.

    1.0 means pure thumb. At the rim itself it is 0.0, so the authored
    surface inherits exactly the weights the palm already had there and
    the seam does not tear; it reaches 1.0 `full_mm` distal of the rim.
    `smoothstep01`, so the derivative is zero at both ends.
    """
    if full_mm is None:
        full_mm = 0.30 * rim_x_mm
    if full_mm <= 0.0:
        return 1.0
    return smoothstep01((rim_x_mm - x_from_tip_mm) / full_mm)
