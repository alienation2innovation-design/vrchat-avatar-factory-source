"""The shape. Pure functions over plain floats — no bpy, no Blender.

WHAT THIS IS. A displacement field over the arm, expressed in the arm's
own frame, that an authoring job adds to the rest mesh. It is the
`axilla_anatomy.py` discipline applied to the whole limb: positions
only, faces / UVs / vertex order untouched, LEFT authored and the right
side the exact mirror OF THE FIELD, ROI-bounded so vertices outside are
byte-identical, smoothstep and sqrt only so two interpreters agree, and
every displacement clamped to the region contract's own allowance.

WHAT THIS IS NOT, AND THE DIFFERENCE MATTERS.

`rescued/s3_armvolume.py:226-227` is committed as a NEGATIVE CONTROL:

    r_new = R_target * min(1.0, r_old / R_ref)

That is uniform radial redistribution. It is forbidden here, and so is
c16's radial correction, for the same reason: it MULTIPLIES the radius,
so two surface features 5 mm apart in radius end up
`5 * R_target / R_ref` mm apart. Every crease, every muscle boundary
and every fold is rescaled by the same factor as the gross girth, and
what comes back is a smooth tube wearing the statistics of an arm.

This field is ADDITIVE:

    r_new = r_old + delta(s, direction)

Two features 5 mm apart in radius stay exactly 5 mm apart at every
amplitude, because the offset at a given station and direction is the
same for both. The gross girth moves; the surface character does not.
That is the whole design, and `tests/unit/motion/test_limb_author.py`
asserts it against the forbidden form directly rather than trusting
this paragraph.

THE PROFILE IS ANISOTROPIC ON PURPOSE. A deltoid cap is a lateral and
superior mass, not a ring. `isotropy` at each knot says how much of the
offset applies all the way round: 1.0 is a girth change, which is what
the upper arm needs, and a low value is a cap, which is what the
shoulder needs — and which is also the only thing that can widen a
shoulder without driving the seam into the chest.
"""

from __future__ import annotations

import math

FIELD_VERSION = "limb-field-1.0.0"

#: Region codes as they are stored in the survey dump. Mirrors
#: `region_contract`'s three names; kept numeric so the dump is an
#: array rather than 28,353 strings.
REGION_IMMUTABLE = 0
REGION_BUFFER = 1
REGION_MUTABLE = 2

#: How much of the contract's allowance a candidate is permitted to
#: spend. Z3 used the same idea for the same reason: a field that
#: lands exactly on the limit is one float32 rounding away from a
#: freeze violation, and the freeze is the thing being proved.
CONTRACT_MARGIN_MM = 0.5

#: Beyond this distance from the arm's own axis a vertex is not arm
#: surface, whatever its weights say. Derived from the subject, not
#: chosen: `region_contract.MUTABLE_GEOMETRY["capture_radius_m"]` is
#: the same 0.20 m bound the classification itself uses, so a vertex
#: the contract would not call limb geometry cannot be displaced by a
#: limb field either.
ROI_RADIUS_M = 0.20

#: The lateral-direction window the anisotropic part of the field
#: opens over. A direction pointing straight at the torso midline gets
#: nothing; one pointing laterally gets all of it. The window is wide
#: and smooth because a narrow one leaves a visible ridge where it
#: closes.
LATERAL_LO = -0.30
LATERAL_HI = 0.55


class LimbFieldError(RuntimeError):
    """The field could not be evaluated as asked."""


# ---------------------------------------------------------------------
# arithmetic. smoothstep and sqrt only, by contract.
# ---------------------------------------------------------------------


def clamp01(t: float) -> float:
    return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)


def smoothstep01(t: float) -> float:
    t = clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, k: float):
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def length(a) -> float:
    return math.sqrt(dot(a, a))


def normalise(a):
    n = length(a)
    if n <= 0.0:
        raise LimbFieldError("cannot normalise a zero vector")
    return (a[0] / n, a[1] / n, a[2] / n)


#: The character's forward. `c11_boards._camera` at yaw 0 sits at -Y
#: and looks toward +Y, which is what makes -Y the front, and
#: `limb_silhouette_probe.arm_frame` uses the same vector for the same
#: reason. Written once here so the field and the instrument cannot
#: disagree about which side of an arm the biceps is on.
FORWARD = (0.0, -1.0, 0.0)


def _perp_unit(vector, axis):
    """`vector` with its component along `axis` removed, normalised."""
    return normalise(sub(vector, scale(axis, dot(vector, axis))))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _superior_lateral(anterior, axis):
    """`cross(anterior, axis)`, resolved to point superior (+Z).

    Mirror-safe: a reflection in x maps +Z to +Z, so both arms get the
    same convention and the field's mirror stays exact.
    """
    lat = normalise(cross(anterior, axis))
    return lat if lat[2] >= 0.0 else scale(lat, -1.0)


# ---------------------------------------------------------------------
# the arm's own frame
# ---------------------------------------------------------------------


class Chain:
    """Shoulder joint -> elbow -> wrist, as a two-segment polyline.

    `s` runs 0 at the glenohumeral joint, 1 at the elbow and 2 at the
    wrist, and is NOT clamped at the shoulder end: the deltoid cap sits
    proximal of the joint and a station parameter that stopped at 0
    could not describe the surface the bideltoid is measured on.
    `region_contract.MUTABLE_GEOMETRY` makes the same allowance for the
    same reason, with `s_lo_m` negative.

    Near the shoulder end the closest point is the joint itself, so the
    field there is spherical about the joint — which is the right shape
    for a cap and is continuous with the cylindrical part below it.
    """

    __slots__ = ("shoulder", "elbow", "wrist", "u1", "u2", "l1", "l2",
                 "lateral", "ant1", "ant2", "lat1", "lat2", "side_axis")

    def __init__(self, shoulder, elbow, wrist, lateral):
        self.shoulder = tuple(float(c) for c in shoulder)
        self.elbow = tuple(float(c) for c in elbow)
        self.wrist = tuple(float(c) for c in wrist)
        self.l1 = length(sub(self.elbow, self.shoulder))
        self.l2 = length(sub(self.wrist, self.elbow))
        if self.l1 <= 0.0 or self.l2 <= 0.0:
            raise LimbFieldError(
                "a limb chain needs a positive humerus and forearm; "
                f"got {self.l1} and {self.l2}")
        self.u1 = normalise(sub(self.elbow, self.shoulder))
        self.u2 = normalise(sub(self.wrist, self.elbow))
        # The character's ANTERIOR, per segment, made perpendicular to
        # that segment's own axis — the same construction
        # `limb_silhouette_probe.arm_frame` uses, so "anterior" means
        # the same thing to the field and to the instrument. Character
        # forward is -Y in this scene.
        self.ant1 = _perp_unit(FORWARD, self.u1)
        self.ant2 = _perp_unit(FORWARD, self.u2)
        # LATERAL IS PERPENDICULAR TO THE ARM, and this is the one
        # place the caller's `lateral` argument must NOT be used
        # directly. It arrives as the world side axis (+X for the left
        # side), and on a T-rest rig the humerus points along +X: the
        # world side axis is therefore nearly PARALLEL to the arm, so
        # every radial direction had a near-zero component on it and
        # the anisotropic cap knots were being modulated by noise.
        # Measured on this subject before it was fixed: 0.978 of the
        # left humerus axis lies along the supplied `lateral`.
        #
        # The lateral direction of an arm is `cross(anterior, axis)`,
        # which on this rig is +Z — the surface that becomes the outer
        # shoulder when the arm comes down. It is resolved to +Z on
        # BOTH sides rather than by `arm_frame`'s `lat[0] * side_sign`
        # rule, because with the arm along x that rule tests a
        # component that is exactly zero and leaves the two sides
        # pointing in opposite directions, which would break the
        # mirror this field is required to hold to machine precision.
        self.side_axis = normalise(lateral)
        self.lat1 = _superior_lateral(self.ant1, self.u1)
        self.lat2 = _superior_lateral(self.ant2, self.u2)
        self.lateral = self.lat1

    def anterior(self, s):
        """The anterior direction at station `s`. Segment-local."""
        return self.ant1 if s <= 1.0 else self.ant2

    def lateral_at(self, s):
        """The lateral direction at station `s`. Segment-local."""
        return self.lat1 if s <= 1.0 else self.lat2

    def project(self, p):
        """`(s, r, direction)` for one point, or `None` when degenerate.

        `direction` is the unit vector from the closest point on the
        chain to `p`. A point ON the axis has no direction and returns
        `None`; displacing it would need a direction invented from
        nothing, and an invented direction is how a field grows a spike.
        """
        d1 = sub(p, self.shoulder)
        t1 = dot(d1, self.u1) / self.l1
        c1 = add(self.shoulder, scale(self.u1, clamp01(t1) * self.l1))
        r1 = length(sub(p, c1))

        d2 = sub(p, self.elbow)
        t2 = dot(d2, self.u2) / self.l2
        c2 = add(self.elbow, scale(self.u2, clamp01(t2) * self.l2))
        r2 = length(sub(p, c2))

        if r1 <= r2:
            s, closest, r = t1, c1, r1
        else:
            s, closest, r = 1.0 + t2, c2, r2
        if r <= 1e-9:
            return None
        return s, r, scale(sub(p, closest), 1.0 / r)


# ---------------------------------------------------------------------
# the profile
# ---------------------------------------------------------------------


#: How sharply an anterior or posterior lobe closes. A direction
#: straight at the front carries the whole anterior offset; one at 55
#: degrees or more off it carries none. Wide enough that the two heads
#: meet without a visible groove, narrow enough that they are two
#: heads.
LOBE_HI = 0.58


def _knot(row):
    """One knot, padded. `(s, offset, isotropy, anterior, posterior)`.

    Three-element knots are accepted and mean "girth only, no lobes",
    which is what the shoulder cap and the wrist want: a lobed wrist
    would be a wrist with a biceps on it.
    """
    if len(row) == 5:
        return tuple(float(c) for c in row)
    s, offset, isotropy = row
    return (float(s), float(offset), float(isotropy), 0.0, 0.0)


def profile(knots, s):
    """The four channels at station `s`, smoothstep between knots.

    Returns `(offset_mm, isotropy, anterior_mm, posterior_mm)`.
    `offset_mm` is the girth change that applies all the way round
    (modulated by `isotropy` toward lateral only); the two lobes are
    ADDED on top of it in their own directions, which is what makes an
    upper arm read as a biceps and a triceps rather than as one ring.

    Outside the knot range every channel is EXACTLY zero rather than
    the nearest knot's value: a profile that extrapolated would keep
    displacing along a bone this lane does not own. The hand begins at
    the wrist and the last knot is where this field stops.
    """
    if not knots:
        return 0.0, 1.0, 0.0, 0.0
    rows = sorted((_knot(k) for k in knots), key=lambda k: k[0])
    if s <= rows[0][0]:
        return 0.0, rows[0][2], 0.0, 0.0
    if s >= rows[-1][0]:
        return 0.0, rows[-1][2], 0.0, 0.0
    for a, b in zip(rows, rows[1:]):
        if a[0] <= s <= b[0]:
            span = b[0] - a[0]
            t = smoothstep01((s - a[0]) / span) if span > 0 else 0.0
            return tuple(a[k] + (b[k] - a[k]) * t for k in (1, 2, 3, 4))
    return 0.0, rows[-1][2], 0.0, 0.0              # pragma: no cover


def lobe_gains(direction, anterior, hi=LOBE_HI):
    """`(anterior_weight, posterior_weight)` for one surface direction.

    Complementary halves of the same smoothstep, so a direction on the
    lateral or medial line gets zero from BOTH and the two heads do not
    add up into a ring at the sides.
    """
    d = dot(direction, anterior)
    return (smoothstep01(d / hi), smoothstep01(-d / hi))


def lateral_weight(direction, lateral,
                   lo=LATERAL_LO, hi=LATERAL_HI):
    """How much of an anisotropic offset a direction receives.

    Straight at the midline: nothing. Straight out laterally: all of
    it. The ramp is a smoothstep so the surface has no ridge where the
    window closes.
    """
    return smoothstep01((dot(direction, lateral) - lo) / (hi - lo))


def angular_gain(direction, lateral, isotropy,
                 lo=LATERAL_LO, hi=LATERAL_HI):
    isotropy = clamp01(isotropy)
    return isotropy + (1.0 - isotropy) * lateral_weight(
        direction, lateral, lo, hi)


def radial_gate(r, roi_radius_m=ROI_RADIUS_M, fade_m=0.03):
    """Zero outside the ROI ball, one inside it, smooth across the rim.

    The fade is on the OUTSIDE of the arm surface, not across it: a
    gate that faded with radius through the surface would move the near
    side of a cross-section further than the far side and shear it.
    """
    if r >= roi_radius_m:
        return 0.0
    if r <= roi_radius_m - fade_m:
        return 1.0
    return smoothstep01((roi_radius_m - r) / fade_m)


#: The limb share at which the field reaches FULL amplitude. Below it
#: the field fades to nothing by the buffer floor.
#:
#: THIS EXISTS BECAUSE THE FIRST CANDIDATE'S FREEZE FAILED ON IT. With
#: only the region gate, a vertex at share 0.981 received the whole
#: offset and its neighbour at 0.018 received exactly zero, so the
#: field had a step across the axilla seam. Nothing MOVED that should
#: not have — immutable displacement was 0.0 mm in every candidate —
#: but a vertex normal is the average of the faces around it, so 69
#: frozen vertices at the armpit turned their shading normals by up to
#: 2.34 degrees and `verify_freeze` failed check 4, correctly.
#:
#: Grading the field by the same quantity the contract grades its
#: ALLOWANCE by removes the step instead of the check. 0.60 is where
#: the ramp reaches full, chosen so that the whole fade sits inside the
#: transition buffer the contract already defines and none of it lands
#: on free arm.
SHARE_FULL = 0.60


def share_gate(limb_share, floor=0.02, full=SHARE_FULL):
    """A smooth fade from nothing at the buffer floor to all of it.

    The region gate says WHETHER a vertex may move; this says how much
    of the field it receives, so the two sides of a seam differ by an
    amount that goes to zero as they approach each other.
    """
    if full <= floor:
        return 1.0 if limb_share >= full else 0.0
    return smoothstep01((limb_share - floor) / (full - floor))


def region_gate(region):
    """IMMUTABLE geometry receives nothing. Not a small number: zero.

    The contract's allowance there is 0.01 mm, which is
    `region_freeze.MOVE_EPS_MM` — the definition of "did not move". A
    field that spent it would be authoring inside the frozen region on
    a technicality.
    """
    return 0.0 if region == REGION_IMMUTABLE else 1.0


def allowance_mm(region, limb_share,
                 mutable_unbounded=None,
                 buffer_max_mm=35.0, buffer_floor=0.02,
                 mutable_min=0.98, immutable_max_mm=0.01):
    """The contract's graded allowance, restated as a pure function.

    Deliberately parameterised rather than importing `region_contract`:
    this module must be importable inside Blender, inside pytest and
    inside the host solver, and the caller passes the contract's own
    constants in so the two can be asserted equal by the test suite
    instead of drifting.
    """
    if region == REGION_MUTABLE:
        return mutable_unbounded
    if region == REGION_BUFFER:
        span = mutable_min - buffer_floor
        frac = ((limb_share - buffer_floor) / span) if span else 0.0
        # ROUNDED TO SIX DECIMALS, because `region_contract.
        # allowed_displacement_mm` rounds and the freeze compares
        # against ITS number. Unrounded, this returned
        # 26.11458333333333 where the contract allows 26.114583, so a
        # field clamped to its own arithmetic could sit 3.3e-7 mm above
        # what the check permits. The margin covers that a thousand
        # times over and it is still the wrong number to hold: the
        # contract's value is the contract.
        return round(buffer_max_mm * clamp01(frac), 6)
    return immutable_max_mm


def displacement_mm(point, chain, knots, region, limb_share,
                    roi_radius_m=ROI_RADIUS_M, fade_m=0.03,
                    margin_mm=CONTRACT_MARGIN_MM,
                    buffer_max_mm=35.0):
    """One vertex's displacement, in mm, already clamped to the contract.

    Returns `(vector_mm, record)`. The record carries the station, the
    raw offset the profile asked for and what the clamp allowed, so a
    candidate that is fighting the contract shows up as a count of
    clamped vertices rather than as a surprise in the freeze.
    """
    gate = region_gate(region)
    if gate == 0.0:
        return (0.0, 0.0, 0.0), {"reason": "IMMUTABLE"}
    projected = chain.project(point)
    if projected is None:
        return (0.0, 0.0, 0.0), {"reason": "ON_AXIS"}
    s, r, direction = projected
    rgate = radial_gate(r, roi_radius_m, fade_m)
    if rgate == 0.0:
        return (0.0, 0.0, 0.0), {"reason": "OUTSIDE_ROI", "s": s, "r": r}
    offset, isotropy, ant_mm, post_mm = profile(knots, s)
    if offset == 0.0 and ant_mm == 0.0 and post_mm == 0.0:
        return (0.0, 0.0, 0.0), {"reason": "OUTSIDE_PROFILE", "s": s}
    sgate = share_gate(limb_share)
    if sgate == 0.0:
        return (0.0, 0.0, 0.0), {"reason": "BELOW_SHARE_GATE", "s": s,
                                 "limb_share": limb_share}
    w_ant, w_post = lobe_gains(direction, chain.anterior(s))
    wanted = rgate * sgate * (
        offset * angular_gain(direction, chain.lateral_at(s), isotropy)
        + ant_mm * w_ant + post_mm * w_post)
    allowed = allowance_mm(region, limb_share, buffer_max_mm=buffer_max_mm)
    clamped = False
    if allowed is not None:
        limit = max(0.0, allowed - margin_mm)
        if abs(wanted) > limit:
            wanted = limit if wanted > 0 else -limit
            clamped = True
    if wanted == 0.0:
        return (0.0, 0.0, 0.0), {"reason": "OUTSIDE_PROFILE", "s": s}
    return scale(direction, wanted), {
        "reason": "APPLIED", "s": s, "r": r, "offset_mm": offset,
        "anterior_mm": ant_mm, "posterior_mm": post_mm,
        "applied_mm": wanted, "clamped": clamped,
        "allowed_mm": allowed}


# ---------------------------------------------------------------------
# linear blend skinning, so a candidate can be posed off-Blender
# ---------------------------------------------------------------------


def skin(rest, weights, group_names, matrices,
         mesh_mw=None, arm_mw=None):
    """Blender's armature deform, replayed with numpy.

    `matrices[bone] = pose_bone.matrix @ bone.matrix_local.inverted()`,
    in ARMATURE space, which is exactly what the armature modifier
    multiplies a rest vertex by. Weights are normalised by the total
    over DEFORMING groups only, which is what Blender does and is why a
    mesh carrying non-bone vertex groups does not shrink toward the
    origin here.

    THIS IS NOT TRUSTED. `limbjob._survey_job` measures the result
    against Blender's own evaluated mesh and records the maximum
    disagreement per pose; every offline number this lane quotes rests
    on that control, and a control that is not reported is not a
    control.
    """
    import numpy as np

    rest = np.asarray(rest, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    n = rest.shape[0]

    if mesh_mw is not None and arm_mw is not None:
        to_arm = np.linalg.inv(np.asarray(arm_mw)) @ np.asarray(mesh_mw)
        from_arm = np.linalg.inv(np.asarray(mesh_mw)) @ np.asarray(arm_mw)
    else:
        to_arm = from_arm = np.eye(4)

    homo = np.concatenate([rest, np.ones((n, 1))], axis=1)
    in_arm = homo @ to_arm.T

    out = np.zeros((n, 4), dtype=np.float64)
    total = np.zeros(n, dtype=np.float64)
    for column, name in enumerate(group_names):
        matrix = matrices.get(name)
        if matrix is None:
            continue
        w = weights[:, column]
        if not w.any():
            continue
        out += (w[:, None] * (in_arm @ np.asarray(matrix,
                                                  dtype=np.float64).T))
        total += w
    undriven = total <= 0.0
    safe = np.where(undriven, 1.0, total)
    out /= safe[:, None]
    out[undriven] = in_arm[undriven]
    return (out @ from_arm.T)[:, :3]


def plan_digest(plan):
    """The plan's own hash, over its canonical JSON.

    Uses the repository's one digest function so a limb plan hashes the
    way every other contract here does.
    """
    from factory.motion.contracts import digest

    return digest({k: v for k, v in plan.items()
                   if k not in ("plan_digest", "subject_sha256")})
