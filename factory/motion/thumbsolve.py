"""The thumb-pinch solver — pure geometry, no Blender.

WHAT THIS OWNS. O5 ``thumb_pinch_gap_mm`` is the one hand fact that is
*posed* rather than *rest*: it is the distance between the thumb tip and
the index tip when both are driven to the ``pinch`` probe's curl table.
It is red on every generation this project has ever built, it walks
worse down the correction chain (32.491 -> 33.610 -> 38.988 -> 49.070 mm
against a 5.0 mm limit), and it moves the interpenetration count by
exactly zero. That zero coupling is why it is a different defect with a
different owner from the cross-digit work.

WHY IT IS PURE. Every previous attempt on this fact needed Blender to
say anything at all, so the loop was minutes long and nobody could ask
"is 5 mm even reachable?" without burning a lease. The forward model
here is a closed-form planar chain that reproduces Blender's own posed
tip to well under a millimetre (see
``tests/fixtures/motion/zyvrax-thumb-pinch-geometry.json`` and
``tests/unit/motion/test_thumbsolve.py``), so the question can be
answered on a host in milliseconds. Nothing in this module imports
``bpy`` and nothing in it may.

WHAT IT DOES NOT DO. It does not move the 5.0 mm limit, it does not
write a rig, and it does not claim a PASS. NO GENERATION OF THIS AVATAR
HAS EVER SCORED ``thumb_opposition`` PASS, the "functional opposable
thumb" claim was pulled from the buyer-facing documents because of it,
and nothing here restores that claim or implies it. What this module
reports is a gap and a RESIDUAL, and when the residual is above 5 mm it
names the constraint that is binding. A solver that reports a success it
did not achieve is worse than one that reports the true residual.

Every regime that would edit a rest pose says UNVERIFIED in its own
output, because nothing here has opened a .blend. "This placement
reaches" and "this rig works" are different sentences and only the
first one is in evidence.

THE POSE MODEL, and why it is exact enough.
``blender_scripts.authoring.motion.hand_sweep._pose_digit_table`` drives
one digit by writing an ABSOLUTE Euler angle on ONE local axis of every
bone in the chain, with the same axis and the same sign at every joint.
Because pose-bone rotations compose down the chain, the effect on a
digit whose rest segments are (near-)colinear is a planar chain with
CUMULATIVE angles: joint *i* turns through the sum of the table's
entries up to and including *i*, about a single fixed axis. That is the
whole model:

    d_i' = R(axis, sum(angles[:i+1])) @ d_i
    P_0  = root;   P_{i+1} = P_i + d_i'

MEASURED FIDELITY, stated as a number rather than as a claim. Against
the Blender probe on the 0.9.0 repaired master the closed form lands the
posed thumb tip 1.379 mm from Blender's and the posed index tip
0.912 mm from Blender's, giving a modelled pinch gap of 31.930 mm
against Blender's measured 32.491 mm — an 0.561 mm disagreement on a
32 mm quantity, against a 5 mm limit. IN the thumb's own curl plane the
agreement is 0.033 mm; the whole 1.379 mm is OUT of it, because the
rig's true bend axis is a local bone axis a degree or so off the palm
normal and this model elects the nearest signed palm axis to it. Every
number this module reports therefore carries roughly +/- 1.5 mm of
model error, which is stated wherever it could matter and is nowhere
near large enough to change a 13.98 mm verdict against a 5 mm limit.
It WOULD matter to a claim of passing, which is one more reason this
module never makes one.

THE FRAME. Everything is in the palm frame (F, S, N) of
``factory.motion.hand.palm_frame``, in MILLIMETRES relative to the
knuckle-row centroid. F is the mean finger direction, S runs across the
knuckle row, N is the palm normal. In that frame the arithmetic below is
readable: F is "toward the fingertips", N is "off the palm".

WHAT THE MODEL IMMEDIATELY SHOWS. On the measured master the thumb's
three rest segments are exactly colinear along +F at a constant
S = -54.024 and a constant N = +23.822 — it is a straight rod parallel
to the fingers, with ``thumb_opposition_deg`` = 0.000107 against a 30°
gate. Its elected curl axis is the palm normal, so every posed thumb tip
it can ever produce lies in the single plane N = 23.822, while the
pinch-posed index tip sits at N = 37.805. The distance from that target
to that plane is 13.983 mm as Blender posed it, 14.026 mm as this model
poses it (the 0.043 mm is the model's own index-tip error), and no curl
table on earth can cross either figure. That is a THEOREM about this
rig, not a search result, and ``curl_plane_residual_mm`` below states it
in one line. It is 2.8x the 5.0 mm limit and 9x the model's own error,
so the conclusion survives the model error comfortably: **retuning the
pinch table cannot pass O5 on this rig, and never could have.** Give the
thumb unbounded joint travel and the best it reaches is still 14.03 mm,
so the verdict does not rest on the flexion envelope either.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Sequence

from factory.limbref.contracts import (Authority, Confidence, Origin,
                                       gate_eligible)

__all__ = [
    "PINCH_GAP_LIMIT_MM",
    "RestChain",
    "JointLimits",
    "PinchProblem",
    "ThumbSolution",
    "REGIMES",
    "DEFAULT_THUMB_LIMITS",
    "DEFAULT_FINGER_LIMITS",
    "PALM_F",
    "PALM_S",
    "PALM_N",
    "chain_from_palm_rows",
    "rodrigues",
    "posed_joints",
    "chain_tip",
    "reoriented",
    "with_lengths",
    "curl_plane_residual_mm",
    "reach_span_mm",
    "limits_authority",
    "opposition_facts",
    "solve_pinch",
    "solve_all_regimes",
    "analytic_floors",
    "curl_table_angles",
    "elect_curl_axis",
    "problem_from_geometry",
    "report_for_fixture",
    "SIGNED_PALM_AXES",
    "GATE_O1_MIN_DEG",
    "GATE_O3_MAX_FRACTION",
    "GATE_O4_MIN_DEG",
    "DEFAULT_ROOT_OFFSET_BOUND_MM",
]

#: The product requirement. NOT tunable from here — see the hand
#: contract's ``thumb_pinch_gap_mm.why``: a headset resolves millimetres.
PINCH_GAP_LIMIT_MM = 5.0

PALM_F = (1.0, 0.0, 0.0)
PALM_S = (0.0, 1.0, 0.0)
PALM_N = (0.0, 0.0, 1.0)

Vec = tuple[float, float, float]


# ---------------------------------------------------------------------
# Small vector algebra. Local on purpose: this module is the thing that
# has to keep working when everything else needs Blender.
# ---------------------------------------------------------------------

def _add(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Sequence[float], k: float) -> Vec:
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a: Sequence[float]) -> Vec:
    n = _norm(a)
    if n <= 1e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def _clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def rodrigues(axis: Sequence[float], degrees: float) -> Callable[[Sequence[float]], Vec]:
    """Return a callable that rotates a vector about `axis` by `degrees`.

    Right-handed: with axis = N and a positive angle, +F turns toward +S.
    That sign convention is the one the Blender probe measured on this
    rig, and the tests pin it.
    """
    k = _unit(axis)
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    one_c = 1.0 - c

    def apply(v: Sequence[float]) -> Vec:
        kv = _cross(k, v)
        kd = _dot(k, v)
        return (v[0] * c + kv[0] * s + k[0] * kd * one_c,
                v[1] * c + kv[1] * s + k[1] * kd * one_c,
                v[2] * c + kv[2] * s + k[2] * kd * one_c)

    return apply


# ---------------------------------------------------------------------
# The rest chain
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class RestChain:
    """One digit at rest, in palm millimetres.

    `root` is the head of the first joint. `segments` are the rest
    head->tail vectors, distal-ward, one per joint.
    """

    digit: str
    root: Vec
    segments: tuple[Vec, ...]
    joints: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.segments) != len(self.joints):
            raise ValueError(
                f"{self.digit}: {len(self.segments)} segments but "
                f"{len(self.joints)} joint names")
        if not self.segments:
            raise ValueError(f"{self.digit}: a chain needs at least one joint")

    @property
    def lengths_mm(self) -> tuple[float, ...]:
        return tuple(_norm(s) for s in self.segments)

    @property
    def total_length_mm(self) -> float:
        return sum(self.lengths_mm)

    @property
    def rest_tip(self) -> Vec:
        p = self.root
        for s in self.segments:
            p = _add(p, s)
        return p

    def straightness_deg(self) -> float:
        """Worst angle between consecutive rest segments.

        Zero means a straight rod. The measured Zyvrax thumb is 0.000°,
        which is *why* it has no rest flexion plane for O4 to read and
        why the pinch has no in-plane hint to start from.
        """
        worst = 0.0
        for a, b in zip(self.segments, self.segments[1:]):
            ca = _clamp(_dot(_unit(a), _unit(b)), -1.0, 1.0)
            worst = max(worst, math.degrees(math.acos(ca)))
        return worst


def chain_from_palm_rows(digit: str, rows: Iterable[dict]) -> RestChain:
    """Build a chain from the probe's ``rest_chain_palm_mm`` rows.

    Each row carries ``head_palm``/``tail_palm`` dicts keyed F/S/N and a
    ``bone`` name. Segments come from head->tail, so a gap between one
    tail and the next head (there is none on this rig) would show up as
    a discontinuity rather than being silently absorbed.
    """
    rows = list(rows)
    if not rows:
        raise ValueError(f"{digit}: no rest rows")

    def pt(d: dict) -> Vec:
        return (float(d["F"]), float(d["S"]), float(d["N"]))

    root = pt(rows[0]["head_palm"])
    segments = tuple(_sub(pt(r["tail_palm"]), pt(r["head_palm"])) for r in rows)
    joints = tuple(
        str(r["bone"]).replace("Left", "").replace("Right", "")
        .replace(digit, "") or f"J{i}"
        for i, r in enumerate(rows))
    return RestChain(digit=digit, root=root, segments=segments, joints=joints)


# ---------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------

def posed_joints(chain: RestChain, axis: Sequence[float],
                 angles_deg: Sequence[float]) -> tuple[Vec, ...]:
    """Every joint position after the cumulative single-axis curl.

    Returns len(segments)+1 points: the root, then each tail.
    """
    if len(angles_deg) != len(chain.segments):
        raise ValueError(
            f"{chain.digit}: {len(angles_deg)} angles for "
            f"{len(chain.segments)} segments")
    points = [chain.root]
    cumulative = 0.0
    p = chain.root
    for seg, ang in zip(chain.segments, angles_deg):
        cumulative += float(ang)
        p = _add(p, rodrigues(axis, cumulative)(seg))
        points.append(p)
    return tuple(points)


def chain_tip(chain: RestChain, axis: Sequence[float],
              angles_deg: Sequence[float]) -> Vec:
    return posed_joints(chain, axis, angles_deg)[-1]


def curl_table_angles(chain: RestChain, table: dict) -> tuple[float, ...]:
    """The per-joint magnitudes a probe table names, in chain order."""
    return tuple(float(table[j]) for j in chain.joints)


def reoriented(chain: RestChain, rot_axis: Sequence[float],
               rot_deg: float,
               root_offset_mm: Sequence[float] = (0.0, 0.0, 0.0)) -> RestChain:
    """Rigidly re-place a digit: rotate about its own root, then move it.

    This is the RIG EDIT a correction stage would have to make. Rotating
    a bone in place does NOT move its head — the hand contract calls
    that out by name as the defect ``thumb_base_proximal`` exists to
    defeat — so the translation is a separate, explicit argument.
    """
    rot = rodrigues(rot_axis, rot_deg)
    return replace(
        chain,
        root=_add(chain.root, tuple(float(x) for x in root_offset_mm)),
        segments=tuple(rot(s) for s in chain.segments),
    )


def with_lengths(chain: RestChain,
                 lengths_mm: Sequence[float]) -> RestChain:
    """Rescale each segment to a named length, keeping every direction.

    The hand contract carries ``anatomy_targets`` bone lengths beside its
    ``base_f_fraction`` placement target, and the two turn out not to be
    independent (see ``test_thumbsolve``): applying one without the other
    is worse than applying neither. This exists so that question can be
    asked without a rig.
    """
    if len(lengths_mm) != len(chain.segments):
        raise ValueError(
            f"{chain.digit}: {len(lengths_mm)} lengths for "
            f"{len(chain.segments)} segments")
    return replace(chain, segments=tuple(
        _scale(_unit(s), float(L))
        for s, L in zip(chain.segments, lengths_mm)))


def _euler_reorient(chain: RestChain, params: Sequence[float],
                    offset: Sequence[float]) -> RestChain:
    """Three successive palm-axis rotations, F then S then N.

    F is the opposition roll (the one the Zyvrax thumb has none of), S
    is the lift off the palm, N is the sweep across it.
    """
    out = chain
    for axis, deg in ((PALM_F, params[0]), (PALM_S, params[1]),
                      (PALM_N, params[2])):
        out = reoriented(out, axis, float(deg))
    return replace(out, root=_add(out.root, tuple(float(x) for x in offset)))


# ---------------------------------------------------------------------
# Joint limits
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class JointLimits:
    """Per-joint flexion band in degrees, in chain order.

    PROVENANCE, stated because it matters: these are NOT measured off
    the Zyvrax rig — the rig carries no rotation limits, so there is
    nothing there to measure. They are the ordinary human ranges for the
    corresponding joints, used as a *conservative* anatomical envelope
    so the solver cannot buy a pinch by folding the thumb through
    itself. Widen them and the reported gap can only improve, so every
    residual this module reports is an UPPER bound on what a real thumb
    could do, never a flattering one.
    """

    bands: tuple[tuple[float, float], ...]
    why: str = "human-typical flexion range; not measured on this rig"

    def clamp(self, angles: Sequence[float]) -> tuple[float, ...]:
        return tuple(_clamp(float(a), lo, hi)
                     for a, (lo, hi) in zip(angles, self.bands))

    def midpoint(self) -> tuple[float, ...]:
        return tuple((lo + hi) * 0.5 for lo, hi in self.bands)

    def violation_deg(self, angles: Sequence[float]) -> float:
        worst = 0.0
        for a, (lo, hi) in zip(angles, self.bands):
            worst = max(worst, lo - a, a - hi, 0.0)
        return worst


#: Thumb CMC/MCP/IP flexion. ThumbProximal is the METACARPAL on this rig
#: (the hand contract says so explicitly), so its band is the CMC's.
DEFAULT_THUMB_LIMITS = JointLimits(bands=((0.0, 60.0), (0.0, 60.0),
                                          (0.0, 80.0)))
DEFAULT_FINGER_LIMITS = JointLimits(bands=((0.0, 90.0), (0.0, 110.0),
                                           (0.0, 90.0)))


# ---------------------------------------------------------------------
# Where the bands come from — said out loud AT THE POINT THEY DECIDE
# ---------------------------------------------------------------------
#
# `JointLimits.why` has always said these are not measured on this rig.
# Saying it in a docstring is not the same as saying it to the reader of
# a verdict, and the verdict turns on them: the `min_fold` floor is a
# pure function of the bands, and at the shipped (60, 60, 80) the length
# verdict on the 112 mm chain flips at an IP band of 77.995591 deg and
# at an MCP band of 58.669350 deg. Two unmeasured numbers, 2.004409 and
# 1.330650 degrees of headroom respectively.
#
# So the bands are labelled with the SAME three axes the rest of this
# repo grades evidence on, and run through the SAME bar, rather than a
# private wording invented here. `gate_eligible` refuses an
# ANATOMY_PRIOR, and that refusal is now carried out to every consumer
# instead of being a fact about a module nobody imports.

#: Not a reference pixel: nobody measured these on Zyvrax.
THUMB_LIMITS_ORIGIN = Origin.ANATOMY_PRIOR
#: Usable beside evidence, never in place of it.
THUMB_LIMITS_AUTHORITY = Authority.SUPPORTING
#: An ordinary human range is an estimate, not a measurement.
THUMB_LIMITS_CONFIDENCE = Confidence.ESTIMATED

THUMB_LIMITS_PROVENANCE = (
    "human-typical CMC/MCP/IP flexion, typed into this module as "
    "DEFAULT_THUMB_LIMITS. NOTHING MEASURED THEM ON THIS RIG -- the "
    "Zyvrax armature carries no rotation limits, so there is nothing "
    "there to measure. They are conservative in the GAP direction "
    "(widening them can only improve a reported gap, so every residual "
    "is an upper bound) and they are NOT conservative in the LENGTH "
    "direction: the min_fold floor moves with them, and narrowing them "
    "makes the thumb read as too long.")


def limits_authority(limits: JointLimits = DEFAULT_THUMB_LIMITS) -> dict:
    """The bands' own evidence grade, and whether it may drive a gate.

    Run through `factory.limbref.contracts.gate_eligible`, the bar this
    repo already uses, rather than a second one written here. It refuses,
    and the refusal travels with any floor that depends on the bands.
    """
    eligible, reasons = gate_eligible(
        origin=THUMB_LIMITS_ORIGIN,
        authority=THUMB_LIMITS_AUTHORITY,
        confidence=THUMB_LIMITS_CONFIDENCE,
        camera_status=None)
    return {
        "bands_deg": [list(b) for b in limits.bands],
        "origin": THUMB_LIMITS_ORIGIN.value,
        "authority": THUMB_LIMITS_AUTHORITY.value,
        "confidence": THUMB_LIMITS_CONFIDENCE.value,
        "may_drive_a_gate": eligible,
        "refusals": reasons,
        "why": limits.why,
        "provenance": THUMB_LIMITS_PROVENANCE,
    }


# ---------------------------------------------------------------------
# Analytic bounds — the parts that do not need a search at all
# ---------------------------------------------------------------------

def _curl_plane_offset_mm(chain: RestChain,
                          axis: Sequence[float]) -> float:
    """How far the reachable plane sits from the root, ALONG the axis.

    A rotation about `axis` preserves each segment's component along
    `axis`, so the posed tip's axis-component is the same for every
    curl table: `c = sum(dot(seg_i, axis))`. The curl therefore cannot
    leave the plane at offset `c` -- and, unless the chain happens to be
    perpendicular to the axis, that is NOT the plane through the root.
    Zero exactly when the chain is perpendicular, which is why 0.9.0
    never showed this and 8.4.0 does.
    """
    k = _unit(axis)
    return sum(_dot(s, k) for s in chain.segments)


def curl_plane_residual_mm(chain: RestChain, axis: Sequence[float],
                           target: Sequence[float]) -> float:
    """Distance from `target` to the plane the curl can never leave.

    A single-axis curl rotates every segment about the same axis, which
    preserves each segment's axis-component, so every posed tip lies in
    ONE plane with that normal. This used to assume the plane passed
    through the root R. It does not: it passes through R + c*axis, where
    `c = sum(dot(seg_i, axis))`. The two coincide only for a chain
    perpendicular to its axis.

    THAT ASSUMPTION WAS WORTH 28.456524 mm. On the 8.4.0 candidate the
    elected axis is 31.999974 deg off perpendicular, c = -59.351000 mm,
    and this function reported 43.903762 mm as a FLOOR on a gap the
    search then achieved at 15.447238 mm -- a floor 28.456524 mm above
    the result it was supposed to bound, in a module whose own docstring
    says "if the solver ever reports a gap below combined_mm the solver
    is wrong". The corrected 15.447238 was measured by lane
    `zhr-adversarial` on 2026-09-04 and written into
    contracts/hand-reference/zyvrax-hinge-measurements.json, which
    records 43.9038 as SUPERSEDED. Only the record was corrected; this
    function was not. It is corrected here, and it now reproduces the
    searched `curl_only` gap EXACTLY, to 1e-9, which is the check that
    says the search was right all along and the arithmetic beside it was
    not.

    On 0.9.0 the elected axis IS perpendicular, c is 0.0 exactly, and
    this is a bit-exact no-op.
    """
    k = _unit(axis)
    c = _curl_plane_offset_mm(chain, k)
    return abs(_dot(_sub(target, chain.root), k) - c)


def _perpendicular_to(v: Sequence[float]) -> Vec:
    """Any unit vector orthogonal to v. Deterministic."""
    u = _unit(v)
    helper = PALM_S if abs(_dot(u, PALM_S)) < 0.9 else PALM_N
    return _unit(_cross(u, helper))


def reach_span_mm(chain: RestChain, limits: JointLimits,
                  axis: Sequence[float],
                  samples: int = 25) -> tuple[float, float]:
    """(min, max) root-to-tip distance over the allowed angles, ABOUT
    THE AXIS THE CHAIN ACTUALLY CURLS AROUND.

    THE AXIS IS REQUIRED, AND IT USED NOT TO BE. This function used to
    invent `_perpendicular_to(chain.segments[0])` and curl about that,
    on the stated ground that "the axis does not matter here". That
    ground holds for a chain PERPENDICULAR to its axis and for no other:
    a perpendicular curl keeps the chain planar, and the root-to-tip
    distance of a planar chain is a function of the cumulative angles
    alone. An OBLIQUE axis sweeps each segment on a cone instead, the
    tip keeps a fixed component `c = sum(dot(seg_i, axis))` along the
    axis, and the reachable set is the plane at offset `c` -- not the
    plane through the root, and not the same span.

    MEASURED, on the two rigs this module is pointed at:

      0.9.0   elected axis  0.0000 deg off perpendicular -- the invented
              axis and the elected axis are the SAME vector, and this
              correction is a bit-exact no-op.
      8.4.0   elected axis 31.999974 deg off perpendicular, which is
              numerically identical to `thumb_opposition_deg`. The rig
              earned its opposition by rotating the thumb out of the
              plane the old code assumed it lay in, so the O1 PASS and
              this instrument's error are the same 32 degrees.

    What that cost: at the shipped IP band of 80 deg the min-fold floor
    about the INVENTED axis is 69.136169 mm and about the ELECTED axis
    83.427471 mm, against a posed Index tip 83.909120 mm from the thumb
    root. The margin on the campaign's central length claim is therefore
    0.481649 mm, not 14.772952 mm, and the old instrument reported the
    target comfortably inside the span at EVERY band from 60 to 110 deg.
    The insensitivity that made the prior look harmless was the defect.

    A required argument rather than an optional one is deliberate: a
    default would silently preserve the old answer for every caller that
    was not updated, and every caller not being updated is exactly how
    this survived.

    Sampled on a regular grid, so it is a conservative INNER estimate of
    the true span: the reported max is <= the true max and the reported
    min is >= the true min. A conservative span can only make this module
    more cautious about claiming reachability.
    """
    n = len(chain.segments)
    axis = _unit(axis)
    grid = []
    for lo, hi in limits.bands:
        if samples <= 1 or hi <= lo:
            grid.append([lo])
        else:
            step = (hi - lo) / (samples - 1)
            grid.append([lo + step * i for i in range(samples)])
    lo_d, hi_d = math.inf, 0.0

    def walk(i: int, angles: list[float]) -> None:
        nonlocal lo_d, hi_d
        if i == n:
            d = _norm(_sub(chain_tip(chain, axis, angles), chain.root))
            lo_d = min(lo_d, d)
            hi_d = max(hi_d, d)
            return
        for a in grid[i]:
            walk(i + 1, angles + [a])

    # A full grid over three joints at 25 samples is 15625 evaluations —
    # fine on a host, and deterministic, which a random search is not.
    walk(0, [])
    return (lo_d, hi_d)


def opposition_facts(thumb: RestChain, thumb_axis: Sequence[float],
                     finger_axis: Sequence[float],
                     palm_length_mm: float) -> dict:
    """O1 / O3 / O4 recomputed from a (possibly re-placed) thumb.

    This mirrors ``factory.motion.hand.measure_opposition`` for the
    three facts a re-placement can change, so the solver can be asked
    for a pinch that does not break the gates it sits beside. It is a
    MODEL of those facts in palm coordinates, not a second implementation
    of the gate: the authority stays ``hand.measure_opposition`` reading
    a real rig.
    """
    d = _unit(thumb.segments[0])
    o1 = math.degrees(math.asin(_clamp(_dot(d, PALM_N), -1.0, 1.0)))
    o3 = thumb.root[0] / palm_length_mm
    o4 = math.degrees(math.acos(_clamp(
        _dot(_unit(thumb_axis), _unit(finger_axis)), -1.0, 1.0)))
    if o4 > 90.0:
        o4 = 180.0 - o4
    return {
        "thumb_opposition_deg": abs(o1),
        "thumb_opposition_signed_deg": o1,
        "thumb_base_proximal_fraction": o3,
        "thumb_flexion_plane_deg": o4,
    }


#: O1 >= 30, O3 <= -0.25, O4 >= 45 — the hand contract's own numbers.
GATE_O1_MIN_DEG = 30.0
GATE_O3_MAX_FRACTION = -0.25
GATE_O4_MIN_DEG = 45.0


def _gate_violation(facts: dict) -> float:
    """Total gate shortfall, in comparable units, 0.0 when all clear."""
    v = 0.0
    v += max(0.0, GATE_O1_MIN_DEG - facts["thumb_opposition_deg"])
    v += max(0.0, facts["thumb_base_proximal_fraction"]
             - GATE_O3_MAX_FRACTION) * 100.0
    v += max(0.0, GATE_O4_MIN_DEG - facts["thumb_flexion_plane_deg"])
    return v


# ---------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class PinchProblem:
    """Everything needed to state and score one pinch."""

    thumb: RestChain
    finger: RestChain
    thumb_axis: Vec
    finger_axis: Vec
    thumb_curl_deg: tuple[float, ...]
    finger_curl_deg: tuple[float, ...]
    palm_length_mm: float
    side: str = "Left"
    limits: JointLimits = DEFAULT_THUMB_LIMITS

    def finger_tip(self) -> Vec:
        """The pinch target. The finger is NOT a free variable: the
        probe drives it to a fixed table and the thumb is what has to
        come and meet it."""
        return chain_tip(self.finger, self.finger_axis, self.finger_curl_deg)

    def thumb_tip(self, angles: Sequence[float] | None = None,
                  thumb: RestChain | None = None,
                  axis: Sequence[float] | None = None) -> Vec:
        return chain_tip(thumb or self.thumb,
                         axis if axis is not None else self.thumb_axis,
                         self.thumb_curl_deg if angles is None else angles)

    def gap_mm(self, angles: Sequence[float] | None = None,
               thumb: RestChain | None = None,
               axis: Sequence[float] | None = None) -> float:
        return _norm(_sub(self.thumb_tip(angles, thumb, axis),
                          self.finger_tip()))

    def current_gap_mm(self) -> float:
        """The gap the shipped curl table produces. This is O5."""
        return self.gap_mm()


# ---------------------------------------------------------------------
# Nelder-Mead. Deterministic, dependency-free, and small.
# ---------------------------------------------------------------------

def _nelder_mead(f: Callable[[Sequence[float]], float], x0: Sequence[float],
                 step: Sequence[float], max_iter: int = 4000,
                 tol: float = 1e-10) -> tuple[tuple[float, ...], float]:
    n = len(x0)
    simplex = [tuple(float(v) for v in x0)]
    for i in range(n):
        p = list(float(v) for v in x0)
        p[i] += step[i]
        simplex.append(tuple(p))
    scores = [f(p) for p in simplex]

    for _ in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: scores[i])
        simplex = [simplex[i] for i in order]
        scores = [scores[i] for i in order]
        if abs(scores[-1] - scores[0]) <= tol:
            break
        centroid = tuple(
            sum(p[d] for p in simplex[:-1]) / n for d in range(n))

        def along(t: float) -> tuple[float, ...]:
            return tuple(centroid[d] + t * (simplex[-1][d] - centroid[d])
                         for d in range(n))

        xr = along(-1.0)
        fr = f(xr)
        if fr < scores[0]:
            xe = along(-2.0)
            fe = f(xe)
            simplex[-1], scores[-1] = ((xe, fe) if fe < fr else (xr, fr))
        elif fr < scores[-2]:
            simplex[-1], scores[-1] = xr, fr
        else:
            xc = along(0.5)
            fc = f(xc)
            if fc < scores[-1]:
                simplex[-1], scores[-1] = xc, fc
            else:
                best = simplex[0]
                simplex = [best] + [
                    tuple(best[d] + 0.5 * (p[d] - best[d]) for d in range(n))
                    for p in simplex[1:]]
                scores = [scores[0]] + [f(p) for p in simplex[1:]]
    best = min(range(n + 1), key=lambda i: scores[i])
    return simplex[best], scores[best]


# ---------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------

#: What is allowed to move, cheapest first. Each regime is a strictly
#: bigger edit to the product than the one before it, so the first one
#: that clears 5 mm is the one to argue for.
REGIMES = (
    "curl_only",            # retune the pinch table. No rig change.
    "elect_axis",           # + re-elect from the SIX axes the driver has.
    "curl_and_axis",        # + a free axis, i.e. re-roll the bones.
    "reorient_root",        # + rotate the thumb's rest frame in place.
    "reorient_and_move",    # + move the thumb root along the palm.
)

_REGIME_WHAT_CHANGES = {
    "curl_only": "the pinch curl table only; the rig is untouched",
    "elect_axis": "the curl table and WHICH OF THE SIX signed axes the "
                  "driver elects; no rig change — this is the most the "
                  "existing elector can do",
    "curl_and_axis": "the curl table and a FREE bend axis, which the "
                     "six-way elector cannot express: reaching it means "
                     "re-rolling the thumb bones (a rig edit)",
    "reorient_root": "the thumb's REST ORIENTATION (a rig edit), plus "
                     "the curl table and axis",
    "reorient_and_move": "the thumb's rest orientation AND the position "
                         "of its root on the palm (a rig edit), plus the "
                         "curl table and axis",
}


@dataclass
class ThumbSolution:
    regime: str
    what_changes: str
    start_gap_mm: float
    solved_gap_mm: float
    residual_mm: float
    meets_limit: bool
    limit_mm: float
    binding_constraint: str
    thumb_angles_deg: tuple[float, ...]
    thumb_axis: Vec
    root_rotation_deg: tuple[float, ...] = (0.0, 0.0, 0.0)
    root_offset_mm: Vec = (0.0, 0.0, 0.0)
    analytic_floor_mm: float = 0.0
    analytic_floors: dict = field(default_factory=dict)
    plane_bound_mm: float = 0.0
    reach_span_mm: tuple[float, float] = (0.0, 0.0)
    target_distance_mm: float = 0.0
    opposition_facts: dict = field(default_factory=dict)
    gate_constrained: bool = False
    #: Total O1/O3/O4 shortfall of THIS solution, 0.0 when all clear.
    gate_violation: float = 0.0
    #: Whether this solution leaves O1/O3/O4 intact.
    gates_respected: bool = True
    #: The verdict a caller should act on. Under `gate_constrained` a
    #: solution that meets 5 mm by breaking an opposition gate is
    #: REFUSED here, which `meets_limit` alone never did.
    accepted: bool = False
    limits_authority: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "regime": self.regime,
            "what_changes": self.what_changes,
            "start_gap_mm": round(self.start_gap_mm, 4),
            "solved_gap_mm": round(self.solved_gap_mm, 4),
            "residual_mm": round(self.residual_mm, 4),
            "limit_mm": self.limit_mm,
            "meets_limit": self.meets_limit,
            "binding_constraint": self.binding_constraint,
            "analytic_floor_mm": round(self.analytic_floor_mm, 4),
            "analytic_floors": self.analytic_floors,
            "thumb_angles_deg": [round(a, 4) for a in self.thumb_angles_deg],
            "thumb_axis": [round(a, 6) for a in self.thumb_axis],
            "root_rotation_deg": [round(a, 4) for a in self.root_rotation_deg],
            "root_offset_mm": [round(a, 4) for a in self.root_offset_mm],
            "plane_bound_mm": round(self.plane_bound_mm, 4),
            "reach_span_mm": [round(a, 4) for a in self.reach_span_mm],
            "target_distance_mm": round(self.target_distance_mm, 4),
            "opposition_facts": {k: round(v, 6) for k, v
                                 in self.opposition_facts.items()},
            "gate_constrained": self.gate_constrained,
            "gate_violation": round(self.gate_violation, 6),
            "gates_respected": self.gates_respected,
            "accepted": self.accepted,
            "limits_authority": self.limits_authority,
            "notes": list(self.notes),
        }


def _axis_from_spherical(theta_deg: float, phi_deg: float) -> Vec:
    t, p = math.radians(theta_deg), math.radians(phi_deg)
    return (math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t))


def _spherical_from_axis(axis: Sequence[float]) -> tuple[float, float]:
    k = _unit(axis)
    return (math.degrees(math.acos(_clamp(k[2], -1.0, 1.0))),
            math.degrees(math.atan2(k[1], k[0])))


def analytic_floors(problem: PinchProblem, regime: str,
                    chain: RestChain, axis: Sequence[float],
                    target: Sequence[float]) -> dict:
    """Every lower bound on the gap that this regime cannot argue with.

    These are DERIVED, not searched. If the solver ever reports a gap
    below ``combined_mm`` the solver is wrong, and
    ``test_thumbsolve.py`` asserts exactly that on the real geometry.

    HOW THEY COMPOSE, which matters and is easy to get wrong. For a
    plane-constrained regime the two floors are ORTHOGONAL — one is the
    distance out of the curl plane, the other is a shortfall measured
    inside it — so they add IN QUADRATURE, not linearly. Reporting
    14.026 + 5.452 = 19.478 mm would be a floor the geometry does not
    actually impose; sqrt(14.026^2 + 5.452^2) = 15.048 mm is the real
    one, and it is exactly what the search finds.

    Reported even when the limit IS met, because "we got under 5 mm" and
    "we got under 5 mm with 3.36 mm of headroom above a hard floor" are
    different engineering statements, and only the second one survives
    somebody retuning the curl table.
    """
    named: dict[str, dict] = {}
    plane_mm = 0.0
    plane_constrained = regime in ("curl_only", "elect_axis")

    if plane_constrained:
        plane_mm = curl_plane_residual_mm(chain, axis, target)
        named["curl_plane"] = {
            "mm": plane_mm,
            "why": (f"the thumb's rest chain is perpendicular to its bend "
                    f"axis, so every posed tip stays in one plane through "
                    f"its root, and the pinch target lies {plane_mm:.3f} mm "
                    f"off that plane. No curl table can cross it."),
        }

    span = reach_span_mm(chain, problem.limits, axis)
    delta = _sub(target, chain.root)
    lo_d, hi_d = span
    if plane_constrained:
        # PART 2. The reachable set is the plane at offset c, so BOTH
        # sides of this comparison have to be reduced to in-plane radii
        # about the root's own projection into that plane. Reducing only
        # the target -- which is what this used to do -- compares an
        # in-plane radius against a THREE-DIMENSIONAL span, and the two
        # are not the same quantity whenever c != 0.
        c = _curl_plane_offset_mm(chain, axis)
        a = _dot(delta, _unit(axis))
        d = math.sqrt(max(0.0, _dot(delta, delta) - a * a))
        lo_d = math.sqrt(max(0.0, lo_d * lo_d - c * c))
        hi_d = math.sqrt(max(0.0, hi_d * hi_d - c * c))
        where = "in the reachable curl plane, "
    else:
        d = _norm(delta)
        where = ""

    fold_mm = 0.0
    if d > hi_d:
        fold_mm = d - hi_d
        named["bone_length"] = {
            "mm": fold_mm,
            "why": (f"{where}the target is {d:.3f} mm from the thumb root "
                    f"and the chain reaches at most {hi_d:.3f} mm "
                    f"(segments sum to {chain.total_length_mm:.3f} mm). The "
                    f"thumb is too SHORT by {fold_mm:.3f} mm."),
        }
    elif d < lo_d:
        fold_mm = lo_d - d
        named["min_fold"] = {
            "mm": fold_mm,
            "why": (f"{where}the target is only {d:.3f} mm from the thumb "
                    f"root and the chain cannot fold tighter than "
                    f"{lo_d:.3f} mm inside its flexion envelope "
                    f"{list(problem.limits.bands)}, measured about the "
                    f"axis the chain actually curls around. The thumb is "
                    f"too LONG for this target by {fold_mm:.3f} mm; the "
                    f"remedy is more distal flexion or a root placed "
                    f"further away, NOT a longer bone."),
            # This floor is a pure function of an UNMEASURED prior, so it
            # never travels without saying so.
            "rests_on": limits_authority(problem.limits),
        }

    return {
        "named": named,
        "combined_mm": math.sqrt(plane_mm * plane_mm + fold_mm * fold_mm),
        "target_distance_mm": _norm(delta),
        "reach_span_mm": span,
        "reach_span_axis": tuple(round(float(a), 9) for a in _unit(axis)),
        "limits_authority": limits_authority(problem.limits),
    }


def _binding_constraint(floors: dict, solved: float,
                        angles: Sequence[float], limits: JointLimits,
                        gate_constrained: bool, facts: dict,
                        offset_at_bound: bool = False) -> str:
    """Name what is setting the floor, whether or not the limit is met.

    Ordered by size: the biggest floor is the one to attack first.
    """
    named = floors["named"]
    ranked = sorted(named.items(), key=lambda kv: -kv[1]["mm"])
    parts = [f"{k}: {v['why']}" for k, v in ranked if v["mm"] > 1e-9]
    if gate_constrained and _gate_violation(facts) > 1e-6:
        parts.append(
            f"opposition gates: REFUSED. This solution violates O1/O3/O4 "
            f"by {_gate_violation(facts):.4f} in combined units, and they "
            f"are gated beside O5 and cannot be traded against it. It is "
            f"reported with accepted=False however small the gap is.")
    if offset_at_bound:
        parts.append(
            "root offset bound: the solved root sits on the allowed "
            "re-placement envelope, so this result depends on that bound "
            "and is not a free-space optimum.")
    if solved > PINCH_GAP_LIMIT_MM:
        explained = floors["combined_mm"]
        if explained < solved - 1e-3:
            parts.append(
                f"UNATTRIBUTED: the search reached {solved:.3f} mm while "
                f"the derived floors only require {explained:.3f} mm. The "
                f"difference is UNRESOLVED search residue, not a verdict "
                f"about the anatomy.")
    if not parts:
        at_limit = [i for i, a in enumerate(angles)
                    if abs(a - limits.bands[i][1]) < 1e-3
                    or abs(a - limits.bands[i][0]) < 1e-3]
        if at_limit and solved > PINCH_GAP_LIMIT_MM:
            return ("joint limits: the solved pose sits on a flexion "
                    "bound, so the residual is bought back only by "
                    "widening the anatomical envelope.")
        return "none - no derived floor binds this solution"
    return " | ".join(parts)


#: How far the thumb ROOT may be re-placed, per palm axis, in mm.
#: F is generous because the hand contract's own ``base_f_fraction``
#: target (-0.336 of a 104.263 mm palm) is 46.8 mm proximal of where
#: this thumb's root actually sits, so any honest search has to be able
#: to get there. S and N are held to 20 mm because sliding the thumb
#: root further than that across or off the palm is relocating the
#: thenar mass, and this module cannot see the mesh it would tear.
DEFAULT_ROOT_OFFSET_BOUND_MM = (60.0, 20.0, 20.0)


def _root_offset_of(regime: str, x: Sequence[float], n_joint: int,
              bound: Sequence[float]) -> tuple[float, float, float]:
    """The root offset a solution vector actually applies, clamped."""
    if regime != "reorient_and_move":
        return (0.0, 0.0, 0.0)
    j = n_joint + 5
    return tuple(_clamp(float(v), -b, b) for v, b in zip(x[j:j + 3], bound))


def solve_pinch(problem: PinchProblem, regime: str = "curl_only",
                gate_constrained: bool = False,
                restarts: int = 4,
                root_offset_bound_mm: Sequence[float] =
                DEFAULT_ROOT_OFFSET_BOUND_MM) -> ThumbSolution:
    """Minimise the pinch gap under one regime, and report the residual.

    `gate_constrained` additionally penalises any thumb re-placement that
    would break O1 / O3 / O4, so a solution cannot buy O5 by destroying
    the three rest facts that sit beside it. That is not a hypothetical
    trade: the unconstrained ``reorient_and_move`` optimum reaches the
    target with about 7 degrees of opposition, which is a thumb that
    touches the index by lying flat across the palm rather than by
    opposing it.
    """
    if regime not in REGIMES:
        raise KeyError(f"unknown regime {regime!r}; known: {list(REGIMES)}")

    if regime == "elect_axis":
        # DISCRETE, because the driver's elector is discrete. Solving a
        # continuum here and calling it "re-election" would report a
        # capability the shipped code does not have.
        best_sol = None
        best_name = None
        for name, axis in SIGNED_PALM_AXES.items():
            sub = replace(problem, thumb_axis=tuple(axis))
            sol = solve_pinch(sub, "curl_only", gate_constrained, restarts,
                              root_offset_bound_mm)
            # Rank gate-respecting solutions first when the caller asked
            # for the gates. Ranking on the gap alone would let the
            # recursion hand back an axis the outer refusal then has to
            # reject, which is the refusal losing to its own search.
            key = ((not sol.gates_respected) if gate_constrained else False,
                   sol.solved_gap_mm)
            best_key = (None if best_sol is None else
                        ((not best_sol.gates_respected)
                         if gate_constrained else False,
                         best_sol.solved_gap_mm))
            if best_sol is None or key < best_key:
                best_sol, best_name = sol, name
        best_sol.regime = "elect_axis"
        best_sol.what_changes = _REGIME_WHAT_CHANGES["elect_axis"]
        best_sol.start_gap_mm = problem.current_gap_mm()
        best_sol.notes = best_sol.notes + (
            f"best of the six signed axes is {best_name}; this is the "
            f"entire capability of the existing bend-axis elector",)
        return best_sol

    target = problem.finger_tip()
    start_gap = problem.current_gap_mm()
    limits = problem.limits
    n_joint = len(problem.thumb.segments)
    theta0, phi0 = _spherical_from_axis(problem.thumb_axis)

    def unpack(x):
        angles = limits.clamp(x[:n_joint])
        i = n_joint
        if regime == "curl_only":
            axis = tuple(_unit(problem.thumb_axis))
        else:
            axis = _axis_from_spherical(x[i], x[i + 1])
            i += 2
        if regime in ("reorient_root", "reorient_and_move"):
            rot = tuple(x[i:i + 3])
            i += 3
        else:
            rot = (0.0, 0.0, 0.0)
        if regime == "reorient_and_move":
            off = tuple(_clamp(float(v), -b, b) for v, b
                        in zip(x[i:i + 3], root_offset_bound_mm))
        else:
            off = (0.0, 0.0, 0.0)
        if rot == (0.0, 0.0, 0.0) and off == (0.0, 0.0, 0.0):
            chain = problem.thumb
        else:
            chain = _euler_reorient(problem.thumb, rot, off)
        return chain, axis, angles

    def objective(x):
        chain, axis, angles = unpack(x)
        gap = _norm(_sub(chain_tip(chain, axis, angles), target))
        # Clamping alone would leave the search a flat plateau outside
        # the band; the penalty gives it a gradient back into the
        # envelope, so a reported angle is always a legal angle.
        pen = limits.violation_deg(x[:n_joint]) * 10.0
        if regime == "reorient_and_move":
            j = n_joint + 5
            for v, b in zip(x[j:j + 3], root_offset_bound_mm):
                pen += max(0.0, abs(float(v)) - b)
        # curl_only is the ONE regime that cannot move any of O1/O3/O4:
        # its chain and its axis are both fixed. Every other regime moves
        # at least O4, so every other regime is penalised. Restricting
        # this to the two reorient regimes -- as it used to be -- left the
        # penalty absent from `curl_and_axis`, the regime the campaign
        # actually prefers, where on/off was measured BIT-IDENTICAL.
        if gate_constrained and regime != "curl_only":
            pen += _gate_violation(
                opposition_facts(chain, axis, problem.finger_axis,
                                 problem.palm_length_mm)) * 5.0
        return gap + pen

    seeds = []
    seed_angle_sets = [list(problem.thumb_curl_deg), list(limits.midpoint()),
                       [b[1] for b in limits.bands],
                       [b[0] for b in limits.bands]]
    for ang in seed_angle_sets[:max(1, restarts)]:
        s = list(ang)
        if regime != "curl_only":
            s += [theta0, phi0]
        if regime in ("reorient_root", "reorient_and_move"):
            s += [0.0, 0.0, 0.0]
        if regime == "reorient_and_move":
            s += [0.0, 0.0, 0.0]
        seeds.append(s)
    if regime in ("reorient_root", "reorient_and_move"):
        # Seeds that start already rolled into opposition, so the search
        # does not have to climb out of the exactly-flat rest pose this
        # rig actually has. A zero gradient is a real trap here.
        for roll in (60.0, -60.0):
            s = list(limits.midpoint()) + [theta0, phi0] + [roll, -30.0, 20.0]
            if regime == "reorient_and_move":
                s += [-45.0, 0.0, 0.0]
            seeds.append(s)

    best_x, best_f = None, math.inf
    for s in seeds:
        x, fx = _nelder_mead(objective, s, [8.0] * len(s))
        if fx < best_f:
            best_x, best_f = x, fx

    chain, axis, angles = unpack(best_x)
    solved = _norm(_sub(chain_tip(chain, axis, angles), target))
    span = reach_span_mm(chain, limits, axis)
    d_target = _norm(_sub(target, chain.root))
    facts = opposition_facts(chain, axis, problem.finger_axis,
                             problem.palm_length_mm)
    floors = analytic_floors(problem, regime, chain, axis, target)
    applied_offset = _root_offset_of(regime, best_x, n_joint,
                                     root_offset_bound_mm)
    offset_at_bound = any(abs(v) >= b - 1e-3 for v, b
                          in zip(applied_offset, root_offset_bound_mm))
    i = n_joint + (0 if regime == "curl_only" else 2)
    if regime in ("reorient_root", "reorient_and_move"):
        rot = tuple(round(float(v), 6) for v in best_x[i:i + 3])
    else:
        rot = (0.0, 0.0, 0.0)
    off = tuple(round(v, 6) for v in applied_offset)

    notes = []
    if regime == "curl_and_axis":
        notes.append(
            "the shipped elector picks from SIX signed local bone axes, "
            "not from a continuum, so this gap is only attainable by "
            "re-rolling the thumb bones - compare 'elect_axis' for what "
            "re-election alone can do")
    if regime in ("reorient_root", "reorient_and_move"):
        notes.append(
            "this regime edits the rest pose, which is a rig change and "
            "is UNVERIFIED here - nothing in this module has opened a "
            ".blend")

    gate_violation = _gate_violation(facts)
    gates_respected = gate_violation <= 1e-6
    meets_limit = solved <= PINCH_GAP_LIMIT_MM
    # THE REFUSAL. `meets_limit` stays a pure statement about the gap --
    # nothing is relaxed and nothing is renamed out from under a reader.
    # `accepted` is the verdict, and under `gate_constrained` it refuses
    # a solution that bought O5 with O1/O3/O4.
    accepted = meets_limit and (gates_respected or not gate_constrained)

    return ThumbSolution(
        regime=regime,
        what_changes=_REGIME_WHAT_CHANGES[regime],
        start_gap_mm=start_gap,
        solved_gap_mm=solved,
        residual_mm=max(0.0, solved - PINCH_GAP_LIMIT_MM),
        meets_limit=meets_limit,
        limit_mm=PINCH_GAP_LIMIT_MM,
        binding_constraint=_binding_constraint(
            floors, solved, angles, limits, gate_constrained, facts,
            offset_at_bound),
        analytic_floor_mm=floors["combined_mm"],
        analytic_floors={k: round(v["mm"], 6)
                         for k, v in floors["named"].items()},
        thumb_angles_deg=tuple(round(float(a), 6) for a in angles),
        thumb_axis=tuple(round(float(a), 9) for a in _unit(axis)),
        root_rotation_deg=rot,
        root_offset_mm=off,
        plane_bound_mm=curl_plane_residual_mm(
            problem.thumb, problem.thumb_axis, target),
        reach_span_mm=span,
        target_distance_mm=d_target,
        opposition_facts=facts,
        gate_constrained=gate_constrained,
        gate_violation=gate_violation,
        gates_respected=gates_respected,
        accepted=accepted,
        limits_authority=limits_authority(limits),
        notes=tuple(notes),
    )


def solve_all_regimes(problem: PinchProblem,
                      gate_constrained: bool = False,
                      root_offset_bound_mm: Sequence[float] =
                      DEFAULT_ROOT_OFFSET_BOUND_MM) -> dict:
    """Every regime, cheapest first, with the current gap for comparison.

    The answer a reader wants is "what is the SMALLEST change that gets
    under 5 mm", so the regimes are reported in escalating order and the
    first `meets_limit` is the recommendation.
    """
    solutions = {r: solve_pinch(problem, r,
                                gate_constrained=gate_constrained,
                                root_offset_bound_mm=root_offset_bound_mm)
                 for r in REGIMES}
    # `accepted`, not `meets_limit`: under `gate_constrained` the
    # smallest regime that gets under 5 mm by breaking an opposition gate
    # is not a recommendation, it is the trade this flag exists to stop.
    first = next((r for r in REGIMES if solutions[r].accepted), None)
    return {
        "limit_mm": PINCH_GAP_LIMIT_MM,
        "current_gap_mm": problem.current_gap_mm(),
        "gate_constrained": gate_constrained,
        "smallest_sufficient_regime": first,
        "regimes": {r: solutions[r].as_dict() for r in REGIMES},
    }


# ---------------------------------------------------------------------
# Building a problem from measured geometry
# ---------------------------------------------------------------------

#: The six signed palm axes. `measure_bend` / `measure_bend_toward` elect
#: the curl axis from the six signed LOCAL bone axes; in palm
#: coordinates the equivalent alphabet is this one, and electing from it
#: keeps the axis a MEASURED property of the rig rather than a constant
#: somebody typed.
SIGNED_PALM_AXES = {
    "+F": PALM_F, "-F": _scale(PALM_F, -1.0),
    "+S": PALM_S, "-S": _scale(PALM_S, -1.0),
    "+N": PALM_N, "-N": _scale(PALM_N, -1.0),
}


def elect_curl_axis(chain: RestChain, curl_deg: Sequence[float],
                    measured_tip: Sequence[float]) -> tuple[str, Vec, float]:
    """Which signed palm axis reproduces the tip Blender actually posed.

    The rig's own elector picks from six signed local bone axes by
    scoring an objective. This picks from the six signed palm axes by
    scoring against the RECORDED OUTCOME, which is strictly stronger:
    it cannot elect an axis that disagrees with the measurement.

    Returns (name, axis, reproduction error in mm).
    """
    best = None
    for name, axis in SIGNED_PALM_AXES.items():
        err = _norm(_sub(chain_tip(chain, axis, curl_deg), measured_tip))
        if best is None or err < best[2]:
            best = (name, axis, err)
    return best


def problem_from_geometry(doc: dict, side: str = "Left",
                          finger: str = "Index",
                          limits: JointLimits = DEFAULT_THUMB_LIMITS
                          ) -> PinchProblem:
    """Build a `PinchProblem` from a frozen probe document.

    `doc` is the shape of
    ``tests/fixtures/motion/zyvrax-thumb-pinch-geometry.json``: measured
    rest chains in palm millimetres, the probe's curl tables, and the
    posed tips Blender produced. The curl axes are ELECTED against those
    posed tips, so a problem built here reproduces the measurement by
    construction or fails loudly.
    """
    s = doc["sides"][side]
    rest = s["rest_chain_palm_mm"]
    thumb = chain_from_palm_rows("Thumb", rest["Thumb"])
    fing = chain_from_palm_rows(finger, rest[finger])
    tables = doc["curl_tables_deg"]
    thumb_curl = curl_table_angles(thumb, tables["thumb"])
    finger_curl = curl_table_angles(fing, tables["finger"])

    posed = s["blender_pinch_tip_palm_mm"]

    def tip_of(name: str) -> Vec:
        d = posed[name]
        return (float(d["F"]), float(d["S"]), float(d["N"]))

    _, thumb_axis, _ = elect_curl_axis(thumb, thumb_curl, tip_of("Thumb"))
    _, finger_axis, _ = elect_curl_axis(fing, finger_curl, tip_of(finger))

    return PinchProblem(
        thumb=thumb, finger=fing,
        thumb_axis=thumb_axis, finger_axis=finger_axis,
        thumb_curl_deg=thumb_curl, finger_curl_deg=finger_curl,
        palm_length_mm=float(s["palm_length_mm"]),
        side=side, limits=limits,
    )


# ---------------------------------------------------------------------
# Reading the answer out loud
# ---------------------------------------------------------------------

def report_for_fixture(path, side: str = "Left",
                       gate_constrained: bool = True) -> dict:
    """The whole finding for one frozen geometry document, as a dict.

    Exposed so the numbers in this module's docstring can be
    REGENERATED rather than trusted, and so a later lane can diff its
    own rig against this one without a Blender lease.
    """
    import json
    from pathlib import Path as _Path
    doc = json.loads(_Path(path).read_text(encoding="utf-8"))
    problem = problem_from_geometry(doc, side)
    out = solve_all_regimes(problem, gate_constrained=gate_constrained)
    out["provenance"] = doc.get("provenance", {})
    out["side"] = side
    out["blender_measured_gap_mm"] = (
        doc["sides"][side].get("blender_thumb_pinch_gap_mm"))
    out["model_vs_blender_mm"] = (
        None if out["blender_measured_gap_mm"] is None
        else round(abs(out["current_gap_mm"]
                       - out["blender_measured_gap_mm"]), 4))
    out["thumb_total_length_mm"] = round(problem.thumb.total_length_mm, 4)
    out["thumb_straightness_deg"] = round(problem.thumb.straightness_deg(), 9)
    return out


if __name__ == "__main__":  # pragma: no cover - a reading aid, not a gate
    import argparse
    import json as _json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fixture",
                    help="a frozen thumb-pinch geometry document")
    ap.add_argument("--side", default="Left")
    ap.add_argument("--no-gates", action="store_true",
                    help="do not require O1/O3/O4 of a re-placement")
    a = ap.parse_args()
    print(_json.dumps(
        report_for_fixture(a.fixture, a.side,
                           gate_constrained=not a.no_gates), indent=1))
