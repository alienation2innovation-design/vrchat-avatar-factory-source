"""A DISPOSABLE multi-axis thumb-CMC fixture for Lord Zyvrax.

WHAT THIS IS FOR, AND WHAT IT IS NOT.
`z15-hinge-writer` proved that the thumb hinge this rig can *derive* --
`digit_axis.elect_closing_axis`'s `unit(cross(reach, toward))`, whose
image is one great circle -- cannot satisfy the 5 mm pinch and the
opposition gates at the same time: 0 of 1561 rotations per side. Gary's
ruling of 2026-09-05 asked for a mathematical fixture with INDEPENDENT
thumb degrees of freedom, to answer whether a feasible candidate exists
at all before a Blender lease is spent on one.

This module is that fixture. It is DISPOSABLE. It proves feasibility;
it does not become the rig, it authors no geometry, and a model zero is
never a pinch result.

THE ONE STRUCTURAL FACT IT ADDS.
`thumbsolve.posed_joints` rotates EVERY joint of a digit about ONE
shared axis, and the driver asks the contract for that axis. Both
halves of that are constraints, and they are different constraints:

  * the axis is DERIVED, so it lies on one great circle; and
  * the axis is SHARED, so CMC, MCP and IP cannot bend in different
    planes.

Freeing the second is what this fixture does. Each joint gets its own
hinge, and the CMC may carry up to three of them. Measured on the
committed 8.4.0 geometry the requirement set then becomes jointly
satisfiable -- with the thumb's REST POSE UNTOUCHED, so O1 and O3 keep
the values they already pass at.

WHAT IS MEASURED HERE AND WHAT IS QUOTED.
Everything this module computes, it computes from
`tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0.json` and from
this repository's own instruments -- `digit_axis.elect_closing_axis`
for both hinge references, `thumbsolve.chain_from_palm_rows` for the
rest chains, `thumbsolve.DEFAULT_THUMB_LIMITS` for the only joint-range
prior the repository actually holds. `z15-hinge-writer`'s 9.699150 mm
and 40.599669 deg are QUOTED, not re-derived; see
`single_hinge_regression` for what is reproduced instead.

THE EXTERNAL BIOMECHANICAL MODEL DECIDES NOTHING HERE, AND COULD NOT.
`contracts/hand-reference/thumb-axis-seed.json` records that four of
its five thumb axes are absent from this repository and that the frame
convention of the fifth was never written down, so
`factory.handref.frames.transform_axis` refuses. There is therefore no
seed to seed with. What survives is the frame-free part -- the three
pairwise CMC angles and the MCP-to-IP angle -- and this module uses
those only as a CROSS-CHECK, reported beside the result and never
inside the search. `Origin.ANATOMY_PRIOR` is barred from
`gate_eligible`, and `thumbsolve` has no origin machinery of its own,
so the bar is carried explicitly by `rom_authority`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from factory.motion import digit_axis as _da
from factory.motion import thumbsolve as _ts
from factory.motion.thumbsolve import (
    _add, _clamp, _cross, _dot, _norm, _scale, _sub, _unit,
)

Vec = tuple[float, float, float]
Mat = tuple[Vec, Vec, Vec]

IDENTITY: Mat = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

#: The palm frame's own axes, expressed in the palm frame. `palm_frame`
#: emits (F, S, N) as armature-space unit columns; a quantity already in
#: palm millimetres is in THIS basis, so no transform is involved and
#: there is no convention left to guess.
PALM_F: Vec = (1.0, 0.0, 0.0)
PALM_S: Vec = (0.0, 1.0, 0.0)
PALM_N: Vec = (0.0, 0.0, 1.0)

#: The four digits this rig has. Owner-permanent: there is no Ring.
DIGITS = ("Thumb", "Index", "Middle", "Little")
FINGERS = ("Index", "Middle", "Little")


# ---------------------------------------------------------------------
# The pad allowance -- the bridge from a bone-tail model to a pad gate
# ---------------------------------------------------------------------
#
# Ruling 5's 5 mm is PAD TO PAD. This fixture is a skeleton model: what
# it computes is the distance between the thumb's tip TAIL and the
# Index's tip TAIL, which is the same quantity as the committed
# `bone_tail_gap_mm` and is NOT the pinch. `z15-hinge-writer` measured
# both on the same run, on the same pose, so the difference between
# them is measured rather than assumed:
#
#   Left    bone tails 59.845170    pads 53.664466    difference 6.180704
#   Right   bone tails 59.845128    pads 53.484538    difference 6.360590
#
# ONE POSE, ONE MEASUREMENT EACH. The allowance is the flesh either side
# of the two tails along the line between them, and that line rotates as
# the digits close, so this is a stand-in with a stated error, not a
# constant of the rig. It is used in ONE direction only -- to convert a
# modelled tail gap into a predicted pad gap -- and every reader is
# given both numbers.

PAD_ALLOWANCE_MM = {"Left": 6.180704, "Right": 6.360590}

PAD_ALLOWANCE_PROVENANCE = (
    "bone_tail_gap_mm minus pad-to-pad nearest-surface, measured on the "
    "same Blender run by z15-hinge-writer's hinge_truth_probe.py on "
    "builds/_work/lord-beeruz/8.4.0-pc-thumb-flesh/f2-tight.blend "
    "(sha256 6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a"
    "7b6bec1) at the `pinch` probe's own curl table. ONE POSE. It is a "
    "single-pose stand-in for a pose-dependent quantity, not a rig "
    "constant, and a recommendation that needs it to be exact is a "
    "recommendation this fixture will not make.")

#: 59.8452 is a BONE-TAIL distance and is not the pinch. Carried so a
#: reader of this module meets the correction where the arithmetic is.
COMMITTED_TAIL_GAP_MM = {"Left": 59.845170, "Right": 59.845128}
MEASURED_PAD_GAP_MM = {"Left": 53.664466, "Right": 53.484538}


def pad_gap_mm(tail_gap_mm: float, side: str) -> float:
    """Predicted pad-to-pad gap for a modelled bone-tail gap.

    Never negative: the model cannot say how far two surfaces
    interpenetrate, only that they have met. A reader who needs to know
    about interpenetration must compare `tail_gap_mm` with
    `PAD_ALLOWANCE_MM[side]` directly, which `score` reports.
    """
    return max(0.0, float(tail_gap_mm) - PAD_ALLOWANCE_MM[side])


# ---------------------------------------------------------------------
# Requirements -- and the refusal to widen one
# ---------------------------------------------------------------------

class ThresholdWidened(ValueError):
    """Raised when a caller tries to buy a pass by moving a gate."""


@dataclass(frozen=True)
class Requirements:
    """Every requirement, scored together, at their owners' numbers.

    The defaults are the owners' own: `thumbsolve.PINCH_GAP_LIMIT_MM`
    and the three `GATE_O*` constants, which are `contracts/hands/
    lord-zyvrax.json`'s numbers. Nothing here may be relaxed -- a lane
    that could pass by moving a threshold has measured nothing -- so
    construction REFUSES a looser value in any of the five directions
    rather than trusting a convention. Tightening is allowed, because a
    stricter run that still passes is stronger evidence.
    """

    pinch_pad_limit_mm: float = _ts.PINCH_GAP_LIMIT_MM
    o1_min_deg: float = _ts.GATE_O1_MIN_DEG
    o3_max_fraction: float = _ts.GATE_O3_MAX_FRACTION
    o4_min_deg: float = _ts.GATE_O4_MIN_DEG
    palm_clearance_min_mm: float = 0.0

    def __post_init__(self) -> None:
        bad = []
        if self.pinch_pad_limit_mm > _ts.PINCH_GAP_LIMIT_MM:
            bad.append(f"pinch_pad_limit_mm {self.pinch_pad_limit_mm} > "
                       f"{_ts.PINCH_GAP_LIMIT_MM}")
        if self.o1_min_deg < _ts.GATE_O1_MIN_DEG:
            bad.append(f"o1_min_deg {self.o1_min_deg} < {_ts.GATE_O1_MIN_DEG}")
        if self.o3_max_fraction > _ts.GATE_O3_MAX_FRACTION:
            bad.append(f"o3_max_fraction {self.o3_max_fraction} > "
                       f"{_ts.GATE_O3_MAX_FRACTION}")
        if self.o4_min_deg < _ts.GATE_O4_MIN_DEG:
            bad.append(f"o4_min_deg {self.o4_min_deg} < {_ts.GATE_O4_MIN_DEG}")
        if self.palm_clearance_min_mm < 0.0:
            bad.append(f"palm_clearance_min_mm {self.palm_clearance_min_mm} "
                       "< 0.0")
        if bad:
            raise ThresholdWidened(
                "a requirement may be tightened here and never widened: "
                + "; ".join(bad))


# ---------------------------------------------------------------------
# Rotations
# ---------------------------------------------------------------------

def rotation_matrix(axis: Sequence[float], degrees: float) -> Mat:
    """Right-handed rotation about `axis`, the same sense as
    `thumbsolve.rodrigues`, as a matrix so rotations can be composed."""
    x, y, z = _unit(axis)
    a = math.radians(float(degrees))
    c, s = math.cos(a), math.sin(a)
    t = 1.0 - c
    return ((c + x * x * t, x * y * t - z * s, x * z * t + y * s),
            (y * x * t + z * s, c + y * y * t, y * z * t - x * s),
            (z * x * t - y * s, z * y * t + x * s, c + z * z * t))


def mat_mul(a: Mat, b: Mat) -> Mat:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))  # type: ignore


def mat_vec(m: Mat, v: Sequence[float]) -> Vec:
    return tuple(sum(m[i][k] * v[k] for k in range(3))
                 for i in range(3))  # type: ignore


def mat_t(m: Mat) -> Mat:
    return tuple(tuple(m[j][i] for j in range(3))
                 for i in range(3))  # type: ignore


def axis_angle_of(m: Mat) -> tuple[Vec, float]:
    """(axis, degrees) of a rotation matrix. Identity returns +F and 0.

    A rotation is a PSEUDO-VECTOR: (axis, angle) and (-axis, -angle) are
    the same rotation, so this normalises to a NON-NEGATIVE angle and
    lets the axis carry the sign. `mirror_control` depends on that
    normalisation and says why.
    """
    trace = m[0][0] + m[1][1] + m[2][2]
    ang = math.degrees(math.acos(_clamp((trace - 1.0) * 0.5, -1.0, 1.0)))
    v = (m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1])
    if _norm(v) <= 1.0e-12:
        if ang < 90.0:
            return PALM_F, 0.0
        # A 180 degree rotation: the axis is the +1 eigenvector.
        best, best_n = PALM_F, -1.0
        for e in (PALM_F, PALM_S, PALM_N):
            w = _add(mat_vec(m, e), e)
            if _norm(w) > best_n:
                best, best_n = w, _norm(w)
        return _unit(best), 180.0
    return _unit(v), ang


def fold_axial_deg(deg: float) -> float:
    """Fold an angle between two AXES into [0, 90].

    A hinge is a line, not an arrow: 180 degrees apart is the same
    plane. `hand.measure_opposition` folds O4 the same way and this
    matches it deliberately.
    """
    return 180.0 - deg if deg > 90.0 else deg


def axis_angle_deg(a: Sequence[float], b: Sequence[float]) -> float:
    return math.degrees(math.acos(_clamp(_dot(_unit(a), _unit(b)), -1.0, 1.0)))


# ---------------------------------------------------------------------
# The articulation
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class Hinge:
    """One degree of freedom, body-fixed at its joint's rest frame."""

    name: str
    axis_body: Vec
    angle_deg: float

    def matrix(self, frac: float = 1.0) -> Mat:
        return rotation_matrix(self.axis_body, self.angle_deg * frac)


@dataclass(frozen=True)
class CmcConfig:
    """A candidate multi-axis thumb.

    `cmc` carries one to three hinges at the ThumbProximal head, applied
    INTRINSICALLY -- each about the axis the previous ones have already
    carried, which is what a nest of bones or of Unity muscles does.
    They are NOT assumed orthogonal: the external reference's own three
    CMC axes are up to 18.5 degrees off orthogonal, and a fixture that
    assumed a clean gimbal would be assuming exactly the kind of premise
    this campaign has already been burnt by.

    `mcp` and `ip` are single flexion hinges at the ThumbIntermediate
    and ThumbDistal heads.
    """

    side: str
    cmc: tuple[Hinge, ...]
    mcp: Hinge
    ip: Hinge

    def __post_init__(self) -> None:
        if not 1 <= len(self.cmc) <= 3:
            raise ValueError(
                f"a CMC carries one to three hinges, not {len(self.cmc)}")
        if self.side not in ("Left", "Right"):
            raise ValueError(f"side must be Left or Right, not {self.side!r}")

    @property
    def dof(self) -> int:
        return len(self.cmc) + 2

    def cmc_matrix(self, frac: float = 1.0) -> Mat:
        m = IDENTITY
        for h in self.cmc:
            m = mat_mul(m, h.matrix(frac))
        return m


@dataclass(frozen=True)
class PosedThumb:
    """Where the thumb is, and about what it got there."""

    joints: tuple[Vec, ...]          # root, MCP, IP, tip
    cmc_rotation: Mat
    cmc_axis: Vec
    cmc_deg: float


def pose_thumb(chain: _ts.RestChain, config: CmcConfig,
               frac: float = 1.0) -> PosedThumb:
    """Forward kinematics of the multi-axis thumb at `frac` of its pose.

    `frac` ramps every hinge together, which is the trajectory a driver
    that interpolates one pose produces. It exists because an endpoint
    is not an opposition: a tip that arrives through the palm has not
    opposed anything, and `score` measures the whole path.
    """
    if len(chain.segments) != 3:
        raise ValueError(
            f"{chain.digit}: this fixture models a three-joint thumb, "
            f"not {len(chain.segments)}")
    rc = config.cmc_matrix(frac)
    p0 = chain.root
    p1 = _add(p0, mat_vec(rc, chain.segments[0]))
    rm = mat_mul(rc, config.mcp.matrix(frac))
    p2 = _add(p1, mat_vec(rm, chain.segments[1]))
    ri = mat_mul(rm, config.ip.matrix(frac))
    p3 = _add(p2, mat_vec(ri, chain.segments[2]))
    axis, deg = axis_angle_of(rc)
    return PosedThumb(joints=(p0, p1, p2, p3), cmc_rotation=rc,
                      cmc_axis=axis, cmc_deg=deg)


# ---------------------------------------------------------------------
# The two hinge references -- both from this repository's own elector
# ---------------------------------------------------------------------

def _pt(d: dict) -> Vec:
    return (float(d["F"]), float(d["S"]), float(d["N"]))


def _digit_rest(rows: list[dict], name: str) -> "_da.DigitRest":
    bones = tuple(_da.BoneRest(name=str(r["bone"]), head=_pt(r["head_palm"]),
                               tail=_pt(r["tail_palm"]), frame=IDENTITY)
                  for r in rows)
    return _da.DigitRest(name=name, bones=bones)


def finger_flexion_hinges(doc: dict, side: str) -> dict[str, Vec]:
    """Each finger's flexion hinge, from `digit_axis.elect_closing_axis`.

    This is the repository's own elector on its `palm-plane-flexion`
    branch -- `unit(finger_direction x palm_normal)` -- not a second
    implementation written here. The palm normal is the palm frame's own
    N, because the rest rows are already in palm millimetres.
    """
    rows = doc["sides"][side]["rest_chain_palm_mm"]
    out = {}
    for f in FINGERS:
        elected = _da.elect_closing_axis(
            _digit_rest(rows[f], f), (0.0, 0.0, 0.0), normal=PALM_N)
        if elected.basis != "palm-plane-flexion":
            raise ValueError(
                f"{side} {f}: the elector fell back to {elected.basis!r}; "
                "this reference is only meaningful on the flexion branch")
        out[f] = elected.axis
    return out


def mean_finger_flexion_hinge(doc: dict, side: str) -> Vec:
    """The O4 reference operand: the fingers' mean flexion hinge.

    MEANED AS AXES, NOT AS ARROWS, and that is not a detail. A hinge is
    a line; `elect_closing_axis` orients each one so a positive rotation
    closes THAT digit toward the target, and on this rig the three
    fingers straddle the palm centre so two of the three come back with
    the opposite sign. Summing them as vectors -- which is exactly what
    `hand.measure_opposition` does with the rig-supplied `bend_axis`
    values -- then produces a mean tilted 2.47 degrees off the true
    axial mean and moves O4 by 0.869 degrees. Each axis is folded into
    the Index's hemisphere first.
    """
    hinges = finger_flexion_hinges(doc, side)
    ref = hinges[FINGERS[0]]
    total = (0.0, 0.0, 0.0)
    for f in FINGERS:
        a = hinges[f]
        if _dot(a, ref) < 0.0:
            a = _scale(a, -1.0)
        total = _add(total, a)
    return _unit(total)


def contract_derived_thumb_hinge(doc: dict, side: str) -> Vec:
    """The single hinge the shipped driver executes.

    `contracts/anatomy/lord-zyvrax.json` declares the thumb's objective
    as `tip-to-target` toward `{side}IndexDistal.tail`, and the driver
    asks the contract, so this IS the executed axis -- built from heads,
    tails and the target point, never from a bone frame, and therefore
    not movable by a roll.
    """
    rows = doc["sides"][side]["rest_chain_palm_mm"]
    target = _pt(rows["Index"][-1]["tail_palm"])
    return _da.elect_closing_axis(_digit_rest(rows["Thumb"], "Thumb"),
                                  target).axis


#: What the SHIPPED O4 can be made to read, by a bone roll alone, with
#: the thumb's real pad motion changing by 0.000012 mm. Measured by
#: `z15-hinge-writer` over a +/-180 degree roll sweep and quoted in
#: Gary's ruling. It is an INTERVAL because the shipped metric reads
#: `bone.x_axis`, which is a pure function of roll and therefore not a
#: function of the candidate at all.
O4_SHIPPED_ROLL_INTERVAL_DEG = (33.589222, 88.146061)
O4_SHIPPED_AT_REST_DEG = {"Left": 87.686072, "Right": 87.686040}
O4_SHIPPED_STANDING = "SUPERSEDED / NON-AUTHORITATIVE"


def o4_repaired_deg(cmc_axis: Sequence[float],
                    mean_finger_hinge: Sequence[float]) -> float:
    """O4 measured on the MOTION: the executed CMC hinge against the
    fingers' mean flexion hinge, folded to [0, 90] as the gate folds it.

    WHICH COMPARISON THIS IS. Gary's wording is "distinct from the
    opposition direction"; `hand.measure_opposition` compares the
    thumb's bend axis against the MEAN FINGER BEND AXIS. This keeps the
    shipped comparison and repairs only the operands, so the 45 degree
    floor keeps meaning what its owner meant. `z20-o4-repair` owns the
    verdict on whether that is the right comparison; this fixture
    reports the number it produces and does not settle it.
    """
    return fold_axial_deg(axis_angle_deg(cmc_axis, mean_finger_hinge))


# ---------------------------------------------------------------------
# Joint ranges -- the only prior this repository actually holds
# ---------------------------------------------------------------------

#: Magnitude bounds for CMC, MCP and IP, taken from
#: `thumbsolve.DEFAULT_THUMB_LIMITS` rather than typed again here.
#: `contracts/hand-reference/joint-rom-envelope.json` deliberately
#: leaves `human_priors.joint_rom_priors` UNFILLED -- nobody has read a
#: primary anthropometric source -- so inventing a band for opposition
#: or for abduction would be inventing the exact thing that file refused
#: to invent. Every CMC hinge is therefore held to the CMC band.
ROM_BAND_DEG = tuple(hi for _, hi in _ts.DEFAULT_THUMB_LIMITS.bands)


def rom_authority() -> dict:
    """The bands' evidence grade, and whether they may decide anything.

    Answered by `thumbsolve.limits_authority`, which runs them through
    `factory.limbref.contracts.gate_eligible`. It refuses. So a run
    bounded by these bands is SUPPORTING evidence beside the unbounded
    run, never a verdict of its own -- which is why `search` reports
    both and `feasible` is decided without them.
    """
    out = dict(_ts.limits_authority())
    out["used_here_for"] = (
        "a SECONDARY, clearly-labelled bounded pass beside the primary "
        "unbounded one. Feasibility is decided unbounded, so no prior "
        "decides it.")
    out["no_prior_exists_for"] = (
        "CMC opposition and CMC abduction/adduction. joint-rom-envelope"
        ".json leaves joint_rom_priors DELIBERATELY NOT FILLED, so this "
        "module holds every CMC hinge to the CMC FLEXION band rather "
        "than typing a plausible-looking new number.")
    return out


#: Frame-free invariants of the external biomechanical model. Angles
#: between axes survive an unknown frame and an unknown chirality, which
#: is why these four numbers are all that could be carried across when
#: four of the five axes turned out to be absent from the repository.
#: `factory.handref.check_invariants` applies them. CROSS-CHECK ONLY.
REFERENCE_CMC_PAIRWISE_DEG = (71.53, 94.24, 99.15)
REFERENCE_MCP_TO_IP_DEG = 17.62


# ---------------------------------------------------------------------
# The problem
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class ThumbProblem:
    """The measured geometry one side's search runs against."""

    side: str
    thumb: _ts.RestChain
    index_pinch_tip: Vec
    mean_finger_hinge: Vec
    contract_hinge: Vec
    palm_length_mm: float
    o1_deg: float
    o3_fraction: float

    @property
    def reach_mm(self) -> float:
        return _norm(_sub(self.index_pinch_tip, self.thumb.root))


def problem_from_fixture(doc: dict, side: str) -> ThumbProblem:
    """Everything one side's search needs, from the frozen document.

    O1 and O3 are read from the REST pose and are not search variables:
    this fixture never re-places the thumb, so the two gates the rig
    already passes cannot be broken by anything it does. That is the
    whole reason a multi-axis CMC is worth asking about -- the
    single-hinge search had to move the rest pose to close the pinch,
    and moving it is what cost O4.
    """
    p = _ts.problem_from_geometry(doc, side)
    facts = _ts.opposition_facts(p.thumb, p.thumb_axis, p.finger_axis,
                                 p.palm_length_mm)
    return ThumbProblem(
        side=side,
        thumb=p.thumb,
        index_pinch_tip=p.finger_tip(),
        mean_finger_hinge=mean_finger_flexion_hinge(doc, side),
        contract_hinge=contract_derived_thumb_hinge(doc, side),
        palm_length_mm=p.palm_length_mm,
        o1_deg=facts["thumb_opposition_deg"],
        o3_fraction=facts["thumb_base_proximal_fraction"],
    )


# ---------------------------------------------------------------------
# Scoring -- every requirement at once, never one at a time
# ---------------------------------------------------------------------

TRAJECTORY_SAMPLES = 40


def score(problem: ThumbProblem, config: CmcConfig,
          req: Requirements | None = None,
          samples: int = TRAJECTORY_SAMPLES) -> dict:
    """Score one configuration against EVERY requirement together.

    Together is the point. `z15-hinge-writer` measured 295 rotations per
    side that closed the pinch and 497 that held the gates, and 0 that
    did both; a scorer that answers one question at a time would have
    reported two comfortable successes.
    """
    req = req or Requirements()
    if config.side != problem.side:
        raise ValueError(
            f"configuration is for {config.side} and the problem is "
            f"{problem.side}: derive each side independently")
    posed = pose_thumb(problem.thumb, config)
    tail_gap = _norm(_sub(posed.joints[-1], problem.index_pinch_tip))
    pad = pad_gap_mm(tail_gap, problem.side)
    o4 = o4_repaired_deg(posed.cmc_axis, problem.mean_finger_hinge)

    worst_tip = math.inf
    worst_joint = math.inf
    worst_tip_at = 0.0
    for i in range(samples + 1):
        f = i / samples
        step = pose_thumb(problem.thumb, config, f)
        tip_n = _dot(step.joints[-1], PALM_N)
        if tip_n < worst_tip:
            worst_tip, worst_tip_at = tip_n, f
        for j in step.joints[1:]:
            worst_joint = min(worst_joint, _dot(j, PALM_N))

    checks = {
        "pinch_pad_le_5mm": pad <= req.pinch_pad_limit_mm,
        "pinch_tail_le_5mm": tail_gap <= req.pinch_pad_limit_mm,
        "o1_ge_30deg": problem.o1_deg >= req.o1_min_deg,
        "o3_le_minus_0_25": problem.o3_fraction <= req.o3_max_fraction,
        "o4_repaired_ge_45deg": o4 >= req.o4_min_deg,
        "trajectory_clears_palm": worst_tip > req.palm_clearance_min_mm,
        "four_digits_no_ring": all(d != "Ring" for d in DIGITS),
    }
    return {
        "side": problem.side,
        "dof": config.dof,
        "tail_gap_mm": tail_gap,
        "pad_gap_mm_predicted": pad,
        "pad_allowance_mm": PAD_ALLOWANCE_MM[problem.side],
        "pads_interpenetrate": tail_gap < PAD_ALLOWANCE_MM[problem.side],
        "o1_deg": problem.o1_deg,
        "o3_fraction": problem.o3_fraction,
        "o4_repaired_deg": o4,
        "o4_shipped_deg": None,
        "o4_shipped_is": (
            "NOT A FUNCTION OF THIS CANDIDATE. The shipped metric reads "
            "bone.x_axis, a pure function of bone roll, which a roll-only "
            "edit moves across the whole interval "
            f"{O4_SHIPPED_ROLL_INTERVAL_DEG} while the posed pad moves "
            "0.000012 mm. A configuration cannot be scored by it, so it "
            f"is reported as that interval and labelled {O4_SHIPPED_STANDING}."),
        "o4_shipped_roll_interval_deg": list(O4_SHIPPED_ROLL_INTERVAL_DEG),
        "cmc_axis_palm": list(posed.cmc_axis),
        "cmc_deg": posed.cmc_deg,
        "worst_tip_palm_normal_mm": worst_tip,
        "worst_tip_at_fraction": worst_tip_at,
        "worst_joint_palm_normal_mm": worst_joint,
        "joint_rotations_deg": joint_rotations(config),
        "checks": checks,
        "feasible": all(v for k, v in checks.items()
                        if k != "pinch_tail_le_5mm"),
    }


def joint_rotations(config: CmcConfig) -> list[dict]:
    """The per-joint rotation each bone must carry, for the retargeter.

    `z20-humanoid-dof-feasibility` owns whether Unity's Humanoid rig can
    carry these; this exposes them so that lane does not have to guess
    what was recommended. Axes are in the palm frame, in each joint's own
    parent-rest frame, which is the frame a bone-local driver wants.
    """
    rows = [{"bone": "{side}ThumbProximal", "joint": "CMC",
             "hinge": h.name, "axis_palm": list(h.axis_body),
             "degrees": h.angle_deg} for h in config.cmc]
    rows.append({"bone": "{side}ThumbIntermediate", "joint": "MCP",
                 "hinge": config.mcp.name,
                 "axis_palm": list(config.mcp.axis_body),
                 "degrees": config.mcp.angle_deg})
    rows.append({"bone": "{side}ThumbDistal", "joint": "IP",
                 "hinge": config.ip.name,
                 "axis_palm": list(config.ip.axis_body),
                 "degrees": config.ip.angle_deg})
    return rows


def rom_violation_deg(config: CmcConfig) -> float:
    """Worst overrun of the CMC/MCP/IP magnitude bands, 0.0 when inside.

    SUPPORTING ONLY -- see `rom_authority`. A configuration is feasible
    or not without this; this says whether feasibility survives the one
    prior the repository holds.
    """
    worst = 0.0
    for h in config.cmc:
        worst = max(worst, abs(h.angle_deg) - ROM_BAND_DEG[0])
    worst = max(worst, abs(config.mcp.angle_deg) - ROM_BAND_DEG[1])
    worst = max(worst, abs(config.ip.angle_deg) - ROM_BAND_DEG[2])
    return max(0.0, worst)


# ---------------------------------------------------------------------
# Solving one CMC hinge, then MCP and IP in closed form
# ---------------------------------------------------------------------

def _signed_angle(v: Sequence[float], u: Sequence[float],
                  axis: Sequence[float]) -> float:
    """Degrees to rotate `v` about `axis` to reach `u`."""
    k = _unit(axis)
    vp = _sub(v, _scale(k, _dot(v, k)))
    up = _sub(u, _scale(k, _dot(u, k)))
    if _norm(vp) <= 1.0e-12 or _norm(up) <= 1.0e-12:
        return 0.0
    vp, up = _unit(vp), _unit(up)
    return math.degrees(math.atan2(_dot(_cross(vp, up), k), _dot(vp, up)))


def solve_mcp_ip(problem: ThumbProblem, cmc: tuple[Hinge, ...],
                 stop_short_mm: float) -> list[CmcConfig]:
    """Close the thumb onto the Index pad with MCP and IP, in closed form.

    Given the CMC hinges, the MCP and IP joints form a two-link chain
    whose plane is free, so the reach test is exactly the triangle
    inequality and the two elbow branches are the only solutions. No
    optimiser is involved, which is why this fixture's feasible set is a
    measured set rather than a search's best effort.

    `stop_short_mm` is where the thumb TAIL stops relative to the Index
    TAIL. It is not zero: the pinch is pad to pad, the tails sit inside
    the flesh, and a tail-to-tail zero would be a pair of pads driven
    through each other.
    """
    rc = IDENTITY
    for h in cmc:
        rc = mat_mul(rc, h.matrix())
    chain = problem.thumb
    p0 = chain.root
    p1 = _add(p0, mat_vec(rc, chain.segments[0]))
    l1 = _norm(chain.segments[1])
    l2 = _norm(chain.segments[2])
    to = _sub(problem.index_pinch_tip, p1)
    if _norm(to) <= 1.0e-9:
        return []
    u = _unit(to)
    d = _norm(to) - float(stop_short_mm)
    if d <= abs(l1 - l2) + 1.0e-9 or d >= l1 + l2 - 1.0e-9:
        return []
    aim = _add(p1, _scale(u, d))
    v = _unit(mat_vec(rc, chain.segments[1]))
    plane = _cross(v, u)
    if _norm(plane) <= 1.0e-9:
        return []
    plane = _unit(plane)
    beta = _signed_angle(v, u, plane)
    alpha = math.degrees(math.acos(_clamp(
        (l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)))
    out = []
    for branch in (1.0, -1.0):
        th_m = beta + branch * alpha
        m_body = mat_vec(mat_t(rc), plane)
        rm = mat_mul(rc, rotation_matrix(m_body, th_m))
        p2 = _add(p1, mat_vec(rm, chain.segments[1]))
        w = _unit(mat_vec(rm, chain.segments[2]))
        want = _sub(aim, p2)
        i_plane = _cross(w, want)
        if _norm(i_plane) <= 1.0e-9:
            continue
        i_plane = _unit(i_plane)
        th_i = _signed_angle(w, want, i_plane)
        i_body = mat_vec(mat_t(rm), i_plane)
        out.append(CmcConfig(
            side=problem.side, cmc=cmc,
            mcp=Hinge("mcp_flexion", m_body, th_m),
            ip=Hinge("ip_flexion", i_body, th_i)))
    return out


def cmc_hinge_for(problem: ThumbProblem, metacarpal_dir: Sequence[float],
                  axis: Sequence[float]) -> Hinge | None:
    """The single CMC hinge about `axis` that points the metacarpal at
    `metacarpal_dir`, or None when `axis` cannot produce that direction.

    The axes of every rotation carrying `a` to `b` form the great circle
    perpendicular to `b - a` -- because `R a = b` and `R n = n` give
    `n.a = n.b`. That is what makes the search below a scan of a surface
    rather than a blind optimisation, and it is verified rather than
    trusted: the result is rejected unless the rotation really does land
    on `metacarpal_dir`.
    """
    a = _unit(problem.thumb.segments[0])
    b = _unit(metacarpal_dir)
    n = _unit(axis)
    if abs(_dot(n, a)) > 0.999:
        return None
    deg = _signed_angle(a, b, n)
    if abs(deg) <= 1.0e-9:
        return None
    if _norm(_sub(mat_vec(rotation_matrix(n, deg), a), b)) > 1.0e-7:
        return None
    return Hinge("cmc_opposition", n, deg)


# ---------------------------------------------------------------------
# The recommendation, in closed form
# ---------------------------------------------------------------------

#: The recommended CMC opposition hinge is the PALM NORMAL. It is not a
#: searched number: the fingers' mean flexion hinge lies IN the palm
#: plane -- the elector builds each finger's hinge as
#: `unit(direction x palm_normal)`, which is perpendicular to the normal
#: by construction -- so the palm normal is exactly 90 degrees from it.
#: O4 is therefore 90.000000 by construction, the maximum the folded
#: metric can take, with 45 degrees of margin on a 45 degree floor, and
#: it is structural rather than a knife edge. Anatomically it is the
#: axis of palmar abduction: rotating the metacarpal about the palm
#: normal sweeps it ACROSS the palm, which is the motion this thumb does
#: not have.
RECOMMENDED_CMC_AXIS_NAME = "palm normal (the palm frame's own N)"


def recommended_configuration(doc: dict, side: str,
                              pad_target_mm: float = 2.0,
                              step_deg: float = 0.01) -> dict:
    """The configuration this fixture recommends, derived not searched.

    Three decisions, each stated rather than optimised into:

    1. The CMC opposition hinge is the PALM NORMAL, for the reason on
       `RECOMMENDED_CMC_AXIS_NAME`. Its SIGN is fixed by normalising the
       rotation to a positive angle, which is the pseudo-vector
       convention `axis_angle_of` uses everywhere in this module.
    2. The thumb tail stops `PAD_ALLOWANCE_MM[side] + pad_target_mm`
       short of the Index tail, so the predicted PAD gap is
       `pad_target_mm`. 2.0 mm is a chosen operating point inside the
       feasible band, not a measurement and not a midpoint of two
       measurements: at 0.0 the pads are exactly in contact and at 5.0
       the gate is exactly on its limit, and an operating point wants
       room on both sides.
    3. Among the CMC angles that satisfy everything, the one with the
       most room left in the joint-range bands. That criterion decides
       only WHICH feasible configuration is recommended; it never
       decides whether one exists, and `search` reports the whole set.

    Left and Right are derived independently. Nothing here mirrors a
    component of the other hand, and `mirror_control` checks afterwards
    that the two agree -- as a control on the derivation, not as a step
    in it.
    """
    problem = problem_from_fixture(doc, side)
    stop_short = PAD_ALLOWANCE_MM[side] + float(pad_target_mm)
    req = Requirements()
    rows = []
    for sign in (1.0, -1.0):
        axis = _scale(PALM_N, sign)
        steps = int(round(2.0 * ROM_BAND_DEG[0] / step_deg))
        for i in range(steps + 1):
            deg = -ROM_BAND_DEG[0] + i * step_deg
            if abs(deg) < step_deg * 0.5:
                continue
            cmc = (Hinge("cmc_opposition", axis, deg),)
            for config in solve_mcp_ip(problem, cmc, stop_short):
                if rom_violation_deg(config) > 0.0:
                    continue
                s = score(problem, config, req)
                if not s["feasible"]:
                    continue
                headroom = min(
                    (ROM_BAND_DEG[0] - abs(deg)) / ROM_BAND_DEG[0],
                    (ROM_BAND_DEG[1] - abs(config.mcp.angle_deg))
                    / ROM_BAND_DEG[1],
                    (ROM_BAND_DEG[2] - abs(config.ip.angle_deg))
                    / ROM_BAND_DEG[2])
                rows.append((headroom, config, s))
    if not rows:
        return {"side": side, "found": False,
                "why": "no palm-normal CMC angle inside the joint-range "
                       "bands satisfies every requirement at this "
                       f"pad target ({pad_target_mm} mm)"}
    rows.sort(key=lambda r: (-r[0], abs(r[1].cmc[0].angle_deg)))
    headroom, config, s = rows[0]
    config = _normalised(config)
    return {"side": side, "found": True, "config": config,
            "score": score(problem, config, req),
            "rom_headroom_fraction": headroom,
            "rom_violation_deg": rom_violation_deg(config),
            "feasible_cmc_angles": len(rows),
            "pad_target_mm": float(pad_target_mm),
            "stop_short_mm": stop_short}


def _normalised(config: CmcConfig) -> CmcConfig:
    """Every hinge carried to a non-negative angle, sign on the axis.

    A rotation is a pseudo-vector, so `(axis, -deg)` and `(-axis, deg)`
    are the same motion and a comparison between two hands that does not
    normalise first is comparing labels rather than motions.
    """
    def norm(h: Hinge) -> Hinge:
        if h.angle_deg < 0.0:
            return Hinge(h.name, _scale(h.axis_body, -1.0), -h.angle_deg)
        return h
    return replace(config, cmc=tuple(norm(h) for h in config.cmc),
                   mcp=norm(config.mcp), ip=norm(config.ip))


# ---------------------------------------------------------------------
# The search -- the whole feasible set, not one answer
# ---------------------------------------------------------------------

def search(doc: dict, side: str, pad_target_mm: float = 2.0,
           direction_step_deg: float = 4.0, axis_step_deg: float = 5.0,
           rom_bounded: bool = False,
           req: Requirements | None = None) -> dict:
    """Scan the multi-axis thumb's whole configuration space.

    Parameterised by where the METACARPAL points after the CMC rotation
    and by which hinge on the permitted great circle carried it there,
    because everything downstream -- reach, MCP, IP, trajectory --
    depends on the metacarpal direction alone, while O4 depends only on
    the hinge. Splitting the two is what turns a nine-parameter
    optimisation into a scan of a surface, and a scan reports a SET.
    """
    req = req or Requirements()
    problem = problem_from_fixture(doc, side)
    stop_short = PAD_ALLOWANCE_MM[side] + float(pad_target_mm)
    rest_dir = _unit(problem.thumb.segments[0])
    feasible = 0
    reached = 0
    best = None
    n_theta = int(round(180.0 / direction_step_deg))
    n_phi = int(round(360.0 / direction_step_deg))
    n_psi = int(round(180.0 / axis_step_deg))
    for i in range(n_theta + 1):
        theta = math.radians(i * direction_step_deg)
        for j in range(n_phi):
            phi = math.radians(j * direction_step_deg)
            u0 = (math.sin(theta) * math.cos(phi),
                  math.sin(theta) * math.sin(phi), math.cos(theta))
            d = _sub(u0, rest_dir)
            if _norm(d) <= 1.0e-9:
                continue
            d = _unit(d)
            helper = PALM_N if abs(_dot(d, PALM_N)) < 0.9 else PALM_F
            e1 = _unit(_cross(d, helper))
            e2 = _unit(_cross(d, e1))
            for k in range(n_psi):
                psi = math.radians(k * axis_step_deg)
                axis = _unit(_add(_scale(e1, math.cos(psi)),
                                  _scale(e2, math.sin(psi))))
                hinge = cmc_hinge_for(problem, u0, axis)
                if hinge is None:
                    continue
                if rom_bounded and abs(hinge.angle_deg) > ROM_BAND_DEG[0]:
                    continue
                for config in solve_mcp_ip(problem, (hinge,), stop_short):
                    reached += 1
                    if rom_bounded and rom_violation_deg(config) > 0.0:
                        continue
                    s = score(problem, config, req, samples=20)
                    if not s["feasible"]:
                        continue
                    feasible += 1
                    key = (-s["o4_repaired_deg"],
                           sum(abs(r["degrees"])
                               for r in s["joint_rotations_deg"]))
                    if best is None or key < best[0]:
                        best = (key, _normalised(config), s)
    return {
        "side": side,
        "rom_bounded": rom_bounded,
        "pad_target_mm": float(pad_target_mm),
        "grid": {"metacarpal_direction_step_deg": direction_step_deg,
                 "hinge_step_deg": axis_step_deg},
        "configurations_that_reach": reached,
        "configurations_feasible": feasible,
        "best": None if best is None else {
            "config": best[1], "score": best[2]},
    }


# ---------------------------------------------------------------------
# The single-hinge regression -- what must not disappear
# ---------------------------------------------------------------------

def single_hinge_regression(doc: dict, side: str,
                            samples: int = 360) -> dict:
    """Reproduce the STRUCTURE of `z15-hinge-writer`'s impossibility.

    WHAT IS REPRODUCED HERE: that `elect_closing_axis` derives the thumb
    hinge as `unit(cross(reach, toward))`, so its image over 360 degrees
    of rigid re-placement is one great circle perpendicular to `toward`
    -- the reachable set is a circle, not a sphere; and that a SHARED
    single axis at the rig's own rest pose cannot both close the pinch
    and hold O4.

    WHAT IS NOT REPRODUCED HERE, AND IS QUOTED: 9.699150 mm, 40.599669
    degrees, 6.40 degrees and 0 of 1561. Those are that lane's
    measurements from that lane's free-table search, and re-deriving
    them with a different search would produce numbers that look like
    corroboration and are not. They are cited, not recomputed.
    """
    problem = problem_from_fixture(doc, side)
    rows = doc["sides"][side]["rest_chain_palm_mm"]
    pivot = _pt(rows["Thumb"][0]["head_palm"])
    toward = _unit(_sub(_pt(rows["Index"][-1]["tail_palm"]), pivot))
    worst = 0.0
    for i in range(samples):
        deg = i * 360.0 / samples
        moved = _ts.reoriented(problem.thumb, toward, deg)
        digit = _da.DigitRest(name="Thumb", bones=(
            _da.BoneRest("ThumbProximal", moved.root,
                         _add(moved.root, moved.segments[0]), IDENTITY),
            _da.BoneRest("ThumbIntermediate",
                         _add(moved.root, moved.segments[0]),
                         _add(_add(moved.root, moved.segments[0]),
                              moved.segments[1]), IDENTITY),
            _da.BoneRest("ThumbDistal",
                         _add(_add(moved.root, moved.segments[0]),
                              moved.segments[1]), moved.rest_tip, IDENTITY)))
        axis = _da.elect_closing_axis(
            digit, _pt(rows["Index"][-1]["tail_palm"])).axis
        worst = max(worst, abs(90.0 - axis_angle_deg(axis, toward)))
    o4_contract = o4_repaired_deg(problem.contract_hinge,
                                  problem.mean_finger_hinge)
    return {
        "side": side,
        "derived_hinge_palm": list(problem.contract_hinge),
        "worst_deviation_from_the_great_circle_deg": worst,
        "reachable_set": "one great circle perpendicular to `toward`",
        "o4_of_the_contract_hinge_deg": o4_contract,
        "quoted_from_z15_hinge_writer": {
            "rotations_measured_per_side": 1561,
            "rotations_passing_both": 0,
            "best_pinch_while_the_gates_hold_mm": 9.699150,
            "best_o4_while_the_pinch_holds_deg": 40.599669,
            "gap_between_the_two_windows_deg": 6.40,
            "note": "QUOTED. This module did not re-derive these and "
                    "must not be read as corroborating them.",
        },
    }


# ---------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------

def reflect_s(v: Sequence[float]) -> Vec:
    """Mirror a POSITION through the palm frame's F-N plane."""
    return (float(v[0]), -float(v[1]), float(v[2]))


def mirror_control(left: CmcConfig, right: CmcConfig,
                   tolerance_deg: float = 1.5,
                   tolerance_angle_deg: float = 0.5) -> dict:
    """Check the two independently derived hands against each other.

    A ROTATION AXIS IS A PSEUDO-VECTOR: mirroring the geometry sends
    `axis_Right` to `-axis_Left`, not to `axis_Left`. Both hinges are
    first normalised to a non-negative angle, because otherwise the
    comparison is between two arbitrary labels for the same motion.

    This is a CONTROL and never a construction: neither hand's numbers
    were produced from the other's, and this reports a disagreement
    rather than repairing one. A residual is expected, because the two
    sides are solving slightly different problems -- the measured pad
    allowance differs by 0.179886 mm between them.
    """
    left, right = _normalised(left), _normalised(right)
    rows = []
    pairs = [("cmc[%d]" % i, a, b)
             for i, (a, b) in enumerate(zip(left.cmc, right.cmc))]
    pairs.append(("mcp", left.mcp, right.mcp))
    pairs.append(("ip", left.ip, right.ip))
    ok = len(left.cmc) == len(right.cmc)
    for name, a, b in pairs:
        want = _scale(a.axis_body, -1.0)
        got = reflect_s(b.axis_body)
        dev = axis_angle_deg(want, got)
        dang = abs(a.angle_deg - b.angle_deg)
        rows.append({"hinge": name, "axis_deviation_deg": dev,
                     "angle_difference_deg": dang,
                     "agrees": dev <= tolerance_deg
                               and dang <= tolerance_angle_deg})
        ok = ok and rows[-1]["agrees"]
    return {"agrees": ok, "rule": "reflect_S(axis_Right) == -axis_Left, "
                                  "both normalised to a positive angle",
            "hinges": rows}


def pad_travel_control(doc: dict, left: CmcConfig,
                       right: CmcConfig) -> dict:
    """Verify handedness by WHERE THE PAD TRAVELS, not by reading signs.

    The Left Index pad sits at negative S and the Right's at positive S,
    so a correctly-handed thumb travels in OPPOSITE S directions on the
    two hands and each ends up on its own side. A sign-flip that a
    component-wise mirror would have hidden shows up here as a pad
    arriving on the wrong hand's side of the palm.
    """
    out = {}
    for side, config in (("Left", left), ("Right", right)):
        problem = problem_from_fixture(doc, side)
        start = problem.thumb.rest_tip
        end = pose_thumb(problem.thumb, config).joints[-1]
        target = problem.index_pinch_tip
        out[side] = {
            "rest_tip_S_mm": start[1],
            "posed_tip_S_mm": end[1],
            "index_pad_S_mm": target[1],
            "travelled_S_mm": end[1] - start[1],
            "arrived_on_the_index_side": (end[1] - target[1]) * target[1] >= 0.0
                                         or abs(end[1] - target[1]) < 10.0,
        }
    out["opposite_directions"] = (
        out["Left"]["travelled_S_mm"] * out["Right"]["travelled_S_mm"] < 0.0)
    return out


def biomechanics_cross_check(config: CmcConfig) -> dict:
    """Compare a configuration's axis GEOMETRY with the external model.

    CROSS-CHECK ONLY, and structurally so: the reference's axes are not
    in this repository -- `contracts/hand-reference/thumb-axis-seed.json`
    records four of five as absent and the frame of the fifth as
    undeclared -- so there is nothing here that could seed a search even
    if it were allowed to. What survives an unknown frame is the ANGLES
    between axes, and only those are compared. A disagreement is
    reported and decides nothing: `Origin.ANATOMY_PRIOR` is barred from
    `gate_eligible`.
    """
    pairwise = []
    for i in range(len(config.cmc)):
        for j in range(i + 1, len(config.cmc)):
            pairwise.append(fold_axial_deg(axis_angle_deg(
                config.cmc[i].axis_body, config.cmc[j].axis_body)))
    return {
        "may_decide": False,
        "why": "Origin.ANATOMY_PRIOR is refused by gate_eligible, and the "
               "reference's own vectors are absent from this repository.",
        "cmc_hinges": len(config.cmc),
        "cmc_pairwise_deg": sorted(pairwise),
        "reference_cmc_pairwise_deg": list(REFERENCE_CMC_PAIRWISE_DEG),
        "cmc_comparable": len(pairwise) == 3,
        "mcp_to_ip_deg": fold_axial_deg(axis_angle_deg(
            config.mcp.axis_body, config.ip.axis_body)),
        "reference_mcp_to_ip_deg": REFERENCE_MCP_TO_IP_DEG,
    }


# ---------------------------------------------------------------------
# The prediction
# ---------------------------------------------------------------------

#: How far this class of model has been measured to sit from Blender.
#: ABSOLUTE agreement against the hinge Blender actually drives:
#: 0.7214 mm. DIFFERENTIAL agreement -- the 7.1 mm move between two
#: measured axes -- 0.0106 mm. A pre-registered prediction from it was
#: confirmed at 46.13 +/- 0.2 predicted against 46.0856 measured, and
#: that is the standard a recommendation here has to match.
MODEL_ABSOLUTE_AGREEMENT_MM = 0.7214
MODEL_DIFFERENTIAL_AGREEMENT_MM = 0.0106


def blender_prediction(doc: dict, side: str,
                       pad_target_mm: float = 2.0) -> dict:
    """A FALSIFIABLE prediction for the recommended configuration.

    Stated before any Blender lease is spent, with the outcome that
    would refute it named beside each number. A model zero is not a
    pinch result and this does not pretend otherwise: the pad figure
    carries the pad allowance's own uncertainty, and the band is set so
    that the VERDICT survives the whole band rather than only its
    centre.
    """
    rec = recommended_configuration(doc, side, pad_target_mm)
    if not rec["found"]:
        return {"side": side, "predicted": False, "why": rec["why"]}
    s = rec["score"]
    tail = s["tail_gap_mm"]
    baseline = COMMITTED_TAIL_GAP_MM[side]
    allowance_needed = tail - _ts.PINCH_GAP_LIMIT_MM
    return {
        "side": side,
        "predicted": True,
        "subject": "builds/_work/lord-beeruz/8.4.0-pc-thumb-flesh/"
                   "f2-tight.blend, or whichever candidate carries the "
                   "same rest chain; the prediction is void on any other "
                   "geometry",
        "drive": joint_rotations(rec["config"]),
        "predictions": [
            {"quantity": "bone_tail_gap_mm, thumb tip tail to Index tip "
                         "tail, at the `pinch` curl table",
             "value": tail, "band": MODEL_ABSOLUTE_AGREEMENT_MM + 0.05,
             "refuted_if": "the measured tail gap falls outside the band",
             "why_this_band": "the model's measured absolute agreement "
                              "with Blender, rounded up"},
            {"quantity": "the MOVE in bone_tail_gap_mm from the committed "
                         "declared-axis baseline",
             "value": tail - baseline, "band": 5.0 * MODEL_DIFFERENTIAL_AGREEMENT_MM,
             "refuted_if": "the measured move falls outside the band",
             "why_this_band": "five times the model's measured "
                              "differential agreement; a move is the "
                              "quantity this model reproduces best"},
            {"quantity": "pad-to-pad, nearest surface vertices",
             "value": s["pad_gap_mm_predicted"], "band": 2.0,
             "refuted_if": "the measured pad gap falls outside the band, "
                           "OR exceeds 5.0 mm",
             "why_this_band": "the pad allowance is one measurement at "
                              "one pose and is the dominant uncertainty; "
                              "the band is set so the 5 mm VERDICT holds "
                              "across all of it"},
            {"quantity": "O4, repaired, executed CMC hinge against the "
                         "fingers' mean flexion hinge",
             "value": s["o4_repaired_deg"], "band": 0.5,
             "refuted_if": "the measured O4 falls outside the band",
             "why_this_band": "the axis is the palm normal by "
                              "construction, so only frame "
                              "reconstruction can move it"},
            {"quantity": "O1, thumb_opposition_deg",
             "value": s["o1_deg"], "band": 0.01,
             "refuted_if": "O1 moves at all",
             "why_this_band": "nothing re-places the thumb, so O1 is the "
                              "rest pose's own value and must not move"},
            {"quantity": "O3, thumb_base_proximal_fraction",
             "value": s["o3_fraction"], "band": 0.001,
             "refuted_if": "O3 moves at all",
             "why_this_band": "as O1: a rotation does not move a bone's "
                              "head, and this fixture moves no head"},
            {"quantity": "worst palm-normal clearance of the thumb tip "
                         "over the whole trajectory",
             "value": s["worst_tip_palm_normal_mm"], "band": 3.0,
             "refuted_if": "the clearance goes negative anywhere, which "
                           "would mean the tip arrived through the palm",
             "why_this_band": "sampled at 40 steps against a driver that "
                              "may interpolate differently"},
        ],
        "the_verdict_this_supports": (
            "pad-to-pad <= 5.0 mm together with O1 >= 30, O3 <= -0.25 and "
            "the repaired O4 >= 45, on a trajectory that stays outside "
            "the palm, on a four-digit hand."),
        "the_verdict_fails_if": (
            f"the pad allowance is smaller than {allowance_needed:.6f} mm. "
            f"It was measured at {PAD_ALLOWANCE_MM[side]:.6f} mm on this "
            "exact blend, so the verdict has "
            f"{PAD_ALLOWANCE_MM[side] - allowance_needed:.6f} mm of room "
            "on the one quantity this fixture cannot measure itself."),
    }
