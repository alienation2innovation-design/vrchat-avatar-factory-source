"""Pre-registration of the O4 trajectory thresholds, from FIXTURES.

WHY THIS IS A SEPARATE LANE. Gary's ruling of 2026-09-05 replaced O4's
axis-angle statistic with a signed, sampled thumb-pad trajectory, and
attached one procedural condition to the replacement:

    "Do not invent thresholds after inspecting the preferred Zyvrax
    candidate."

A threshold fitted to the candidate is a threshold the candidate cannot
fail. So the ORDERING IS THE METHOD, and this module is written in that
order: the metric, then the controls, then the derivation rule, then the
numbers -- and Zyvrax is scored LAST, by
`test_zyvrax_is_scored_last_and_chose_nothing`, against thresholds that
were already fixed.

WHAT IS OWNED HERE. `factory/motion/data/o4_thresholds.json` is this
lane's output and this file is its derivation. The committed file must
reproduce EXACTLY from `derive_thresholds()`; `test_the_committed_file_is
_exactly_what_the_derivation_produces` is what stops the file drifting
into a hand-edited number.

THE SIBLING'S MODULE HAD NOT LANDED. `factory/motion/o4traj.py` belongs
to `z22-o4-trajectory` and did not exist at this lane's base commit
(5c27a86). `docs/r14/O4-TRAJECTORY-INTERFACE.md` fixes the seam for
exactly this case -- "If it has not landed yet, calibrate against THIS
signature and say in the report that you did" -- so the reference metric
below implements that signature and nothing more. When the sibling lands,
`test_the_sibling_metric_agrees_on_every_control` binds the two together;
until then it SKIPS with its reason named, and a skip is not a pass.

THE CONVENTION THIS RESTS ON, AND ITS WITNESS. `+N` is volar. That is
what `hand.palm_frame` declares, but `palm_frame` fixes N's sign by
asking which side the WRIST falls on, which is a proximal/distal test
doing duty for a volar/dorsal one, and nothing `o4.py` computes can
detect it being wrong because `_fold` throws the sign away. So it is
cross-checked here against an independent witness that is not a
convention at all: curling the Index carries its tip from N=+7.022 to
N=+43.904, i.e. flexion travels toward +N. `test_the_volar_convention
_has_an_independent_witness` measures that rather than trusting it.
"""
from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import pytest

from factory.motion import cmcfixture as cf

Vec = tuple[float, float, float]
Mat = tuple[Vec, Vec, Vec]

REPO = Path(__file__).resolve().parents[3]
FIXTURE = (REPO / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")
THRESHOLDS = REPO / "factory" / "motion" / "data" / "o4_thresholds.json"

#: Volar, in the canonical palm frame (F, S, N). Quoted from
#: `hand.palm_frame`, cross-checked by an independent witness -- see the
#: module docstring and `test_the_volar_convention_has_an_independent_witness`.
PALM_N: Vec = (0.0, 0.0, 1.0)

#: Sample count. MEASURED, not chosen: `path_length_mm` at 128 samples is
#: within 0.0012 mm (0.001 %) of its 1280-sample limit on the
#: recommended configuration, while 20 samples is 0.041 mm short. The
#: interface requires this number be stated; the convergence table is
#: carried into the thresholds file's provenance.
SAMPLES = 128

#: The grid the positive pool is enumerated on. PRE-REGISTERED: fixed
#: before any threshold was computed, and deliberately coarser than
#: `cmcfixture.search`'s own 4 deg / 5 deg so the derivation reruns
#: inside a unit test. The full-grid corroboration is recorded in the
#: report; it moves no threshold.
POOL_DIRECTION_STEP_DEG = 12.0
POOL_AXIS_STEP_DEG = 15.0

#: The pad target the pool is solved at, quoted from
#: `cmcfixture.recommended_configuration`'s own default. Not a
#: measurement and not this lane's to move.
POOL_PAD_TARGET_MM = 2.0

#: WHERE A THRESHOLD IS PLACED BETWEEN THE CONTROLS. Pre-registered at
#: 0.25 BEFORE any separation was measured: a quarter of the way from the
#: best negative toward the worst positive. Nearer the negatives on
#: purpose -- a gate should reject every named failure while leaving the
#: positives room, and a threshold sitting at the midpoint of a narrow
#: margin is a knife edge on both sides. It is a RULE, applied
#: identically to every quantity, so that no single number was chosen
#: after seeing what it would admit.
SEPARATION_FRACTION = 0.25

#: A pad. Six vertices on a disc of this radius, rigidly carried by the
#: ThumbDistal segment. A real fingertip pad is a few millimetres across;
#: this is a MODEL and its only load-bearing property is that it is a SET
#: of vertices rather than a point, so that "a roll-only edit moves no
#: pad vertices" is a statement the metric can actually be tested on.
PAD_RADIUS_MM = 6.0
PAD_VERTEX_COUNT = 6


# =====================================================================
# 1 -- vector helpers
# =====================================================================

def _sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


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
    if n <= 1.0e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return _scale(a, 1.0 / n)


def _mat_vec(m: Mat, v: Sequence[float]) -> Vec:
    return tuple(sum(m[i][j] * v[j] for j in range(3))  # type: ignore
                 for i in range(3))


def _rot(axis: Sequence[float], deg: float) -> Mat:
    return cf.rotation_matrix(axis, deg)


# =====================================================================
# 2 -- the pose, the motion and the pad
# =====================================================================

@dataclass(frozen=True)
class Pose:
    """The pose definition the interface requires, start and end."""

    start: str
    end: str

    def as_data(self) -> dict:
        return {"start": self.start, "end": self.end}


@dataclass(frozen=True)
class Motion:
    """The contract-defined neutral -> opposition motion.

    `frame_at(frac)` returns the ThumbDistal bone's ORIGIN and BASIS at a
    fraction of the path. Everything the metric reads, it reads through
    that callable and through `root`, which is the CMC pivot and part of
    the pose definition.

    `roll_deg` IS RECORDED AND NEVER READ. It exists so that the
    roll-only control has something to move: a bone's roll is exactly the
    kind of proxy the ruling bars -- "no bone.x_axis, no roll, no proxy
    that can change without changing pad motion" -- and the way to prove
    a metric does not read it is to change it and require the output to
    be identical, not merely close.
    """

    root: Vec
    frame_at: Callable[[float], tuple[Vec, Mat]]
    pose: Pose
    roll_deg: float = 0.0
    label: str = ""


def pad_offsets(radius_mm: float = PAD_RADIUS_MM,
                count: int = PAD_VERTEX_COUNT) -> tuple[Vec, ...]:
    """A pad as a vertex SET, in the ThumbDistal bone's own frame.

    The disc lies in the bone's local Y-Z plane, i.e. across the bone
    rather than along it, which is where a fingertip pad sits.
    """
    return tuple((0.0,
                  radius_mm * math.cos(2.0 * math.pi * i / count),
                  radius_mm * math.sin(2.0 * math.pi * i / count))
                 for i in range(count))


# =====================================================================
# 3 -- the reference metric, conforming to O4-TRAJECTORY-INTERFACE.md
# =====================================================================
#
# THIS IS A REFERENCE, NOT THE SHIPPING METRIC. `factory/motion/o4traj.py`
# is `z22-o4-trajectory`'s and had not landed at this lane's base. The
# seam document instructs a lane in exactly this position to calibrate
# against the signature, which is what this is.

class TrajectoryStop(Exception):
    """Evidence is missing. Never a zero, and never a FAIL."""


def sample_opposition_trajectory(pads, palm_frame, motion, target,
                                 samples: int = SAMPLES) -> dict:
    """The signed, sampled thumb-pad trajectory. Interface item 5.

    Every returned field is required. A field that cannot be measured is
    `None` and the reason is named in `unmeasured_because`; a caller that
    reads `None` as zero has invented evidence.
    """
    stop: list[str] = []
    if not pads:
        stop.append(
            "the ThumbDistal pad vertex set is empty at the contract "
            "weight floor: STOP, not zero -- an absent pad is unmeasured "
            "and an absence is never a pass")
    if samples < 1:
        stop.append(f"a trajectory needs at least one step, not {samples}")

    facts: dict = {
        "across_palm_progress_mm": None,
        "volar_excursion_mm": None,
        "target_progress_mm": None,
        "path_length_mm": None,
        "samples": None,
        "endpoint_surface_gap_mm": None,
        "coordinate_frame": palm_frame,
        "pose": motion.pose.as_data() if motion is not None else None,
        "candidate": None,
        "producer": PRODUCER,
        "evidence_digest": None,
        "unmeasured_because": stop,
    }
    if stop:
        return facts

    try:
        points = []
        for i in range(samples + 1):
            frac = i / samples
            origin, basis = motion.frame_at(frac)
            points.append(tuple(_add(origin, _mat_vec(basis, o))
                                for o in pads))
    except TrajectoryStop as exc:
        facts["unmeasured_because"] = [str(exc)]
        return facts

    centroids = [_scale([sum(p[k] for p in ring) for k in range(3)],
                        1.0 / len(ring)) for ring in points]

    root = motion.root
    to_target = _sub(target, root)
    in_plane = _sub(to_target, _scale(PALM_N, _dot(to_target, PALM_N)))
    if _norm(in_plane) <= 1.0e-9:
        facts["unmeasured_because"] = [
            "the opposition target lies on the palm normal through the "
            "thumb root, so 'across the palm' names no direction and the "
            "signed progress cannot be given a sense"]
        return facts
    across = _unit(in_plane)

    start, end = centroids[0], centroids[-1]
    facts["across_palm_progress_mm"] = _dot(_sub(end, start), across)
    facts["volar_excursion_mm"] = max(
        _dot(_sub(c, start), PALM_N) for c in centroids)
    facts["target_progress_mm"] = (_norm(_sub(start, target))
                                   - _norm(_sub(end, target)))
    steps = [_norm(_sub(centroids[i + 1], centroids[i]))
             for i in range(len(centroids) - 1)]
    facts["path_length_mm"] = sum(steps)
    facts["samples"] = [list(c) for c in centroids]

    # Continuity, as two facts rather than one: the largest single step,
    # and how far the path strays from the straight line. A teleport has
    # one enormous step; a detour has a modest largest step and a large
    # tortuosity. Reporting only one of them lets the other through.
    facts["max_step_mm"] = max(steps) if steps else 0.0
    # THE QUANTITY THE METRIC ASKS FOR. o4traj's continuity condition
    # reads `step_ratio_max`, a DIMENSIONLESS max-step-over-median-step,
    # while this lane originally calibrated `max_step_mm`, a length.
    # They are different quantities, not one quantity under two names,
    # so condition 4 STOPped on every row. Computed here exactly as
    # o4traj computes it, including its zero-median guard.
    facts["median_step_mm"] = statistics.median(steps) if steps else 0.0
    facts["step_ratio"] = (
        (facts["max_step_mm"] / facts["median_step_mm"])
        if steps and facts["median_step_mm"] > 1.0e-9 else None)
    chord = _norm(_sub(end, start))
    facts["tortuosity"] = (facts["path_length_mm"] / chord
                           if chord > 1.0e-9 else math.inf)

    # Handedness, from THIS side's own root, pad and target. There is no
    # argument here that takes the other hand and no component is
    # mirrored: the question asked is whether the pad sweeps around the
    # root the same way the target lies, which each hand answers for
    # itself and which comes out opposite on the two hands because their
    # geometry is opposite -- not because a sign was flipped.
    a = _sub(start, root)
    b = _sub(end, root)
    swept, toward = _cross(a, b), _cross(a, to_target)
    if _norm(swept) <= 1.0e-9 or _norm(toward) <= 1.0e-9:
        facts["handedness_chirality"] = None
        facts["unmeasured_because"] = facts["unmeasured_because"] + [
            "the pad's start, its end and the thumb root are collinear, "
            "so the sweep has no chirality to compare with the target's"]
    else:
        facts["handedness_chirality"] = _dot(_unit(swept), _unit(toward))

    facts["endpoint_surface_gap_mm"] = min(
        _norm(_sub(p, target)) for p in points[-1])

    # THE ANATOMICAL SCALE. The distance the pad must actually cover:
    # from where it starts, at the neutral pose, to the declared target.
    # NOT thumb-root-to-target, which the ruling names as an example and
    # which MEASURABLY FAILS -- rescaling the thumb about its own root
    # leaves the root and the target both where they were, so that
    # denominator does not move while every gated quantity does. Hand
    # width fails the same test for the same reason. See
    # test_both_denominators_the_ruling_names_as_examples_fail.
    facts["scale_mm"] = _norm(_sub(target, start))
    facts["roll_deg_recorded_never_read"] = motion.roll_deg
    return facts


#: The five conditions, in the interface's order, each naming the fact it
#: reads and the sense of its threshold.
CONDITIONS = (
    ("meaningful_across_palm_progress", "across_palm_progress_mm", "min"),
    ("meaningful_volar_excursion", "volar_excursion_mm", "min"),
    ("approaches_the_declared_target", "target_progress_mm", "min"),
    ("executable_continuous_trajectory", None, None),
    ("correct_bilateral_handedness", "handedness_chirality", "min"),
)

PRODUCER = ("tests/unit/motion/test_o4_calibration.py :: reference "
            "implementation of docs/r14/O4-TRAJECTORY-INTERFACE.md, "
            "written because factory/motion/o4traj.py had not landed at "
            "base 5c27a86")


def evaluate(facts: dict, thresholds: dict) -> dict:
    """Interface item 6: a per-condition verdict, never a bare boolean.

    `STOP` -- not `FAIL` -- whenever the evidence is missing, because a
    gate that reports FAIL for an absent measurement has told the reader
    it measured something.
    """
    scale = facts.get("scale_mm")
    norm = thresholds["normalized"]
    per: dict[str, dict] = {}

    if facts.get("unmeasured_because"):
        return {"verdict": "STOP",
                "why": list(facts["unmeasured_because"]),
                "conditions": {name: {"verdict": "STOP"}
                               for name, _, _ in CONDITIONS}}

    for name, key, sense in CONDITIONS:
        if name == "executable_continuous_trajectory":
            # A NULL LIMIT IS NOT AN ABSENT CHECK THAT PASSES. Where a
            # quantity did not separate its controls it has no threshold,
            # and a condition with no calibrated threshold is
            # UNCALIBRATED -- a STOP-class verdict. `tortuosity_max` is
            # null on this evidence for a reason worth reading: an
            # endpoint-only teleport travels in a PERFECTLY STRAIGHT
            # LINE, so its tortuosity is 1.0 and no upper bound on
            # tortuosity can ever reject it. `max_step` is what rejects a
            # teleport, and carrying both is why that is visible.
            sub, verdicts = {}, []
            for fact_key, limit_key in (("max_step_over_scale",
                                         "max_step_over_scale"),
                                        ("tortuosity", "tortuosity_max")):
                measured = (facts["max_step_mm"] / scale
                            if fact_key == "max_step_over_scale"
                            else facts["tortuosity"])
                limit = norm[limit_key]
                if limit is None:
                    # DIAGNOSTIC. Recorded with its measurement and
                    # excluded from the verdict, because it could not
                    # separate the controls -- see derive_thresholds.
                    sub[fact_key] = {"measured": measured, "limit": None,
                                     "verdict": "DIAGNOSTIC"}
                    continue
                v = "PASS" if measured <= limit else "FAIL"
                sub[fact_key] = {"measured": measured, "limit": limit,
                                 "verdict": v}
                verdicts.append(v)
            per[name] = {
                "verdict": ("STOP" if not verdicts
                            else "FAIL" if "FAIL" in verdicts else "PASS"),
                "parts": sub,
            }
            continue

        value = facts.get(key)
        if value is None:
            per[name] = {"verdict": "STOP", "why": f"{key} is UNMEASURED"}
            continue
        if key == "handedness_chirality":
            measured, limit = value, norm["handedness_chirality_min"]
        else:
            measured, limit = value / scale, norm[_norm_key(key)]
        if limit is None:
            per[name] = {"verdict": "UNCALIBRATED", "measured": measured,
                         "limit": None,
                         "why": f"{key} did not separate its controls, so "
                                "no threshold was pre-registered and this "
                                "condition cannot pass"}
            continue
        per[name] = {"verdict": "PASS" if measured >= limit else "FAIL",
                     "measured": measured, "limit": limit,
                     "raw_mm": value if key != "handedness_chirality"
                     else None}

    verdicts = [c["verdict"] for c in per.values()]
    # FAIL outranks STOP: a candidate that demonstrably fails a
    # calibrated condition has failed, whatever else is uncalibrated.
    # But an absence NEVER becomes a PASS.
    overall = ("FAIL" if "FAIL" in verdicts
               else "PASS" if all(v == "PASS" for v in verdicts)
               else "STOP")
    return {"verdict": overall, "conditions": per,
            "thresholds_version": thresholds["version"],
            "gate_eligible": thresholds["gate_eligible"]}


def _norm_key(key: str) -> str:
    return key.replace("_mm", "_over_scale")


# =====================================================================
# 4 -- the geometry the controls are built on
# =====================================================================

def load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def scaled_fixture(doc: dict, k: float, thumb_k: float = 1.0) -> dict:
    """The same hand at a different size.

    `k` scales everything; `thumb_k` then scales the THUMB alone about
    its own root, which is the case that tells two candidate denominators
    apart -- a uniform rescale cannot, because every length including the
    denominator moves together.
    """
    out = json.loads(json.dumps(doc))
    for side in ("Left", "Right"):
        rows = out["sides"][side]["rest_chain_palm_mm"]
        thumb_root: dict | None = None
        for digit, chain in rows.items():
            root = None
            for bone in chain:
                for endpoint in ("head_palm", "tail_palm"):
                    p = bone[endpoint]
                    q = {ax: p[ax] * k for ax in ("F", "S", "N")}
                    if digit == "Thumb":
                        if root is None:
                            root = dict(q)
                            thumb_root = dict(q)
                        q = {ax: root[ax] + (q[ax] - root[ax]) * thumb_k
                             for ax in ("F", "S", "N")}
                    bone[endpoint] = q
                bone["length_mm"] = _norm(_sub(
                    (bone["tail_palm"]["F"], bone["tail_palm"]["S"],
                     bone["tail_palm"]["N"]),
                    (bone["head_palm"]["F"], bone["head_palm"]["S"],
                     bone["head_palm"]["N"])))

        # THE POSED TIPS MUST BE SCALED TOO, and forgetting them does not
        # look like a bug -- it looks like a scale-invariance failure.
        # `thumbsolve.problem_from_geometry` ELECTS each curl axis against
        # `blender_pinch_tip_palm_mm`, so a rescaled rest chain judged
        # against unscaled posed tips elects a different axis and the
        # "rescaled" hand is a different problem, not the same one
        # larger. Caught by
        # test_the_chosen_scale_survives_a_hand_of_a_different_size,
        # which reported a SIGN FLIP rather than a size error.
        posed = out["sides"][side]["blender_pinch_tip_palm_mm"]
        for digit, p in posed.items():
            q = {ax: p[ax] * k for ax in ("F", "S", "N")}
            if digit == "Thumb" and thumb_root is not None:
                q = {ax: thumb_root[ax] + (q[ax] - thumb_root[ax]) * thumb_k
                     for ax in ("F", "S", "N")}
            posed[digit] = q
        out["sides"][side]["palm_length_mm"] *= k
    return out


def _distal_frame_factory(chain, config):
    """The ThumbDistal origin and basis at a path fraction.

    Rebuilt here rather than taken from `cmcfixture.pose_thumb` because
    the pad needs the distal BASIS and `pose_thumb` returns only joint
    positions. The forward kinematics are the same three lines.
    """
    def frame_at(frac: float) -> tuple[Vec, Mat]:
        rc = config.cmc_matrix(frac)
        p0 = chain.root
        p1 = _add(p0, cf.mat_vec(rc, chain.segments[0]))
        rm = cf.mat_mul(rc, config.mcp.matrix(frac))
        p2 = _add(p1, cf.mat_vec(rm, chain.segments[1]))
        ri = cf.mat_mul(rm, config.ip.matrix(frac))
        return _add(p2, cf.mat_vec(ri, chain.segments[2])), ri
    return frame_at


def motion_from_config(problem, config, label: str) -> Motion:
    return Motion(root=problem.thumb.root,
                  frame_at=_distal_frame_factory(problem.thumb, config),
                  pose=Pose(start="rest (neutral)",
                            end="opposition (pinch pad target)"),
                  label=label)


def rigid_motion(root: Vec, start_origin: Vec, start_basis: Mat,
                 axis: Vec, total_deg: float, label: str,
                 pivot: Vec | None = None) -> Motion:
    """A single rigid rotation of the distal frame about `axis`.

    Every synthetic control is one of these, so that what distinguishes
    them is the AXIS and nothing else -- the pad, the sampling and the
    frame are shared.
    """
    p = root if pivot is None else pivot

    def frame_at(frac: float) -> tuple[Vec, Mat]:
        r = _rot(axis, total_deg * frac)
        return (_add(p, _mat_vec(r, _sub(start_origin, p))),
                cf.mat_mul(r, start_basis))
    return Motion(root=root, frame_at=frame_at,
                  pose=Pose(start="rest (neutral)", end=label), label=label)


# =====================================================================
# 5 -- the controls
# =====================================================================

@dataclass
class Control:
    name: str
    kind: str                     # POSITIVE / NEGATIVE / STOP
    must_fail_condition: str | None
    why: str
    facts: dict = field(default_factory=dict)


def positive_pool(doc: dict, side: str,
                  direction_step_deg: float = POOL_DIRECTION_STEP_DEG,
                  axis_step_deg: float = POOL_AXIS_STEP_DEG) -> list[dict]:
    """The multi-axis fixture's feasible pool, with trajectory facts.

    The pool is enumerated exactly as `cmcfixture.search` enumerates it
    -- by where the metacarpal points and by which hinge on the permitted
    great circle carried it there -- and each feasible member is then
    measured with the trajectory metric. Feasibility is `cmcfixture`'s
    own `score`, at its own thresholds, unmodified.
    """
    problem = cf.problem_from_fixture(doc, side)
    stop_short = cf.PAD_ALLOWANCE_MM[side] + POOL_PAD_TARGET_MM
    req = cf.Requirements()
    rest_dir = _unit(problem.thumb.segments[0])
    pads = pad_offsets()
    frame = doc["sides"][side]["opposition"]["palm_frame"]
    rows = []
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
            helper = PALM_N if abs(_dot(d, PALM_N)) < 0.9 else cf.PALM_F
            e1 = _unit(_cross(d, helper))
            e2 = _unit(_cross(d, e1))
            for k in range(n_psi):
                psi = math.radians(k * axis_step_deg)
                axis = _unit(_add(_scale(e1, math.cos(psi)),
                                  _scale(e2, math.sin(psi))))
                hinge = cf.cmc_hinge_for(problem, u0, axis)
                if hinge is None:
                    continue
                for config in cf.solve_mcp_ip(problem, (hinge,), stop_short):
                    s = cf.score(problem, config, req, samples=20)
                    if not s["feasible"]:
                        continue
                    facts = sample_opposition_trajectory(
                        pads, frame,
                        motion_from_config(problem, config, "pool member"),
                        problem.index_pinch_tip)
                    facts["o4_repaired_deg"] = s["o4_repaired_deg"]
                    rows.append(facts)
    return rows


def constructed_positive(doc: dict, side: str) -> dict:
    """A trajectory that IS an opposition, by construction.

    WHY THIS EXISTS, STATED PLAINLY. The brief names ONE positive: the
    multi-axis pool. Measured, that pool does not serve as a positive
    control for the volar condition -- see
    `test_the_designated_positive_pool_does_not_separate_on_volar`. The
    pool was selected by the SUPERSEDED O4, whose defect is that it
    rewards a planar paw, so the pool contains planar members by
    construction of the thing that chose it. A positive control that
    contains the negative it is supposed to separate from is not a
    positive control.

    This is therefore a SECOND positive, and it is CONSTRUCTED rather
    than selected: the pad is carried from the rest pad to the target
    along a circular arc that bulges volarly, which is what opposition
    is. It decides no threshold on its own -- it exists so the volar
    condition has a control at all, and every threshold derived with it
    is labelled with the fact that it was.
    """
    problem = cf.problem_from_fixture(doc, side)
    root = problem.thumb.root
    target = problem.index_pinch_tip
    start = problem.thumb.rest_tip
    pads = pad_offsets()
    frame = doc["sides"][side]["opposition"]["palm_frame"]

    # A circular arc from the rest pad to the target, in the plane the
    # two points and the root define, bulging toward +N.
    a, b = _sub(start, root), _sub(target, root)
    bulge = 0.35 * _norm(_sub(b, a))

    def frame_at(frac: float) -> tuple[Vec, Mat]:
        base = _add(_scale(a, 1.0 - frac), _scale(b, frac))
        lift = _scale(PALM_N, bulge * math.sin(math.pi * frac))
        return _add(root, _add(base, lift)), cf.IDENTITY

    motion = Motion(root=root, frame_at=frame_at,
                    pose=Pose(start="rest (neutral)",
                              end="opposition (constructed arc)"),
                    label="constructed opposition arc")
    return sample_opposition_trajectory(pads, frame, motion, target)


def mirrored_configuration(doc: dict, side: str):
    """The OTHER hand's solution, component-mirrored onto this one.

    `cmcfixture.reflect_s` mirrors a POSITION through the palm frame's
    F-N plane. Applying it to a rotation AXIS is the error: an axis is a
    pseudo-vector and the mirrored axis is the NEGATION of the reflected
    one. This function deliberately omits that negation, which is what
    makes it the negative control the ruling names.
    """
    other = "Right" if side == "Left" else "Left"
    theirs = cf.recommended_configuration(doc, other)["config"]

    def bad(h):
        return cf.Hinge(h.name, cf.reflect_s(h.axis_body), h.angle_deg)

    return cf.CmcConfig(side=side, cmc=tuple(bad(h) for h in theirs.cmc),
                        mcp=bad(theirs.mcp), ip=bad(theirs.ip))


def negative_controls(doc: dict, side: str) -> list[Control]:
    """The five the ruling names, plus teleport, discontinuity and the
    two STOP cases. Each must fail FOR ITS OWN REASON."""
    problem = cf.problem_from_fixture(doc, side)
    root = problem.thumb.root
    target = problem.index_pinch_tip
    start = problem.thumb.rest_tip
    pads = pad_offsets()
    frame = doc["sides"][side]["opposition"]["palm_frame"]
    to_target = _sub(target, root)
    across = _unit(_sub(to_target, _scale(PALM_N, _dot(to_target, PALM_N))))

    out: list[Control] = []

    # 1. PLANAR PAW -- sideways in the palm plane, and nothing else. The
    #    rotation axis IS the palm normal, so every point keeps its N.
    # `cmcfixture._signed_angle` ALREADY RETURNS DEGREES. Wrapping it in
    # math.degrees() turns -78.004 deg into -4469.303 deg -- twelve full
    # turns -- and the paw then spirals, which inflates path_length,
    # max_step and tortuosity and makes the control fail on continuity
    # instead of on the volar condition it exists to exercise. Caught by
    # test_every_named_negative_fails_for_its_own_reason.
    deg = cf._signed_angle(_sub(start, root), to_target, PALM_N)
    out.append(Control(
        "planar_paw", "NEGATIVE", "meaningful_volar_excursion",
        "rotating about the palm normal preserves every point's N, so the "
        "pad sweeps across the palm and never leaves its plane",
        sample_opposition_trajectory(
            pads, frame,
            rigid_motion(root, start, cf.IDENTITY, PALM_N, deg,
                         "planar paw"), target)))

    # 2. PURE CURL -- flexion in the thumb's own plane. The axis is the
    #    across-palm direction itself, so the motion is confined to the
    #    plane perpendicular to it and makes no across-palm progress
    #    WHICHEVER WAY IT TURNS.
    #
    #    THE SENSE IS DERIVED PER SIDE, NOT WRITTEN DOWN. `across` points
    #    opposite ways in S on the two hands, so a fixed +80 deg curls
    #    one hand toward the palm and the other away from it, and the
    #    control silently stops being a curl on one side. Measured here
    #    instead: both senses are sampled and the one that actually
    #    carries the pad volar is the curl. This is derivation from each
    #    side's own geometry, not a mirror -- no component is negated and
    #    neither hand is computed from the other.
    curl_facts = max(
        (sample_opposition_trajectory(
            pads, frame,
            rigid_motion(root, start, cf.IDENTITY, across, deg_, "pure curl"),
            target) for deg_ in (80.0, -80.0)),
        key=lambda f: f["volar_excursion_mm"])
    out.append(Control(
        "pure_curl", "NEGATIVE", "meaningful_across_palm_progress",
        "the hinge is the across-palm direction, so the pad moves in the "
        "plane perpendicular to it and crosses nothing",
        curl_facts))

    # 3. TARGET-AWAY -- volar excursion present, going the wrong way.
    #    Built as the opposition arc CONTINUED PAST the target rather
    #    than as a rotation away from it, so that it keeps genuine
    #    across-palm progress and genuine volar excursion and fails on
    #    the target condition ALONE. An overshoot is also the honest
    #    shape of this defect: a thumb that sails past the pad has made
    #    every motion opposition asks for and still has not opposed.
    def overshoot(frac: float) -> tuple[Vec, Mat]:
        a_, b_ = _sub(start, root), _sub(target, root)
        base = _add(a_, _scale(_sub(b_, a_), 2.2 * frac))
        lift = _scale(PALM_N, 0.35 * _norm(_sub(b_, a_))
                      * math.sin(math.pi * frac))
        return _add(root, _add(base, lift)), cf.IDENTITY
    out.append(Control(
        "target_away", "NEGATIVE", "approaches_the_declared_target",
        "the pad makes real volar excursion and real across-palm "
        "progress, sails past the declared target and ends further from "
        "it than it began",
        sample_opposition_trajectory(
            pads, frame,
            Motion(root=root, frame_at=overshoot,
                   pose=Pose("rest (neutral)", "target away (overshoot)"),
                   label="target away"), target)))

    # 4. WRONG HANDEDNESS -- the component-wise mirror the ruling bars,
    #    performed for real rather than imitated. The OTHER hand's own
    #    correct solution has each hinge axis reflected through the palm
    #    frame's F-N plane and is then run on THIS hand's chain.
    #
    #    WHY THAT IS WRONG, AND WHY IT LOOKS RIGHT. A ROTATION AXIS IS A
    #    PSEUDO-VECTOR: mirroring the geometry sends axis_Right to
    #    -reflect_S(axis_Left), not to +reflect_S(axis_Left).
    #    `cmcfixture.mirror_control` states that rule and this control is
    #    what happens when somebody applies it without the sign -- a
    #    single dropped negation, which is the most plausible way this
    #    defect actually reaches a rig. The rotation then runs the
    #    opposite way round and the pad leaves on the wrong side.
    out.append(Control(
        "wrong_handedness", "NEGATIVE", "correct_bilateral_handedness",
        "the other hand's solution, component-mirrored WITHOUT the "
        "pseudo-vector negation, sends the pad around the root the "
        "opposite way from the one the target lies on",
        sample_opposition_trajectory(
            pads, frame,
            motion_from_config(problem, mirrored_configuration(doc, side),
                               "wrong handedness"),
            target)))

    # 5. ENDPOINT-ONLY TELEPORT -- start, then end, and nothing between.
    def teleport(frac: float) -> tuple[Vec, Mat]:
        return (start if frac < 1.0 else target), cf.IDENTITY
    out.append(Control(
        "endpoint_teleport", "NEGATIVE", "executable_continuous_trajectory",
        "the pad is at the start for the whole path and at the target on "
        "the last sample: an endpoint, not a trajectory",
        sample_opposition_trajectory(
            pads, frame,
            Motion(root=root, frame_at=teleport,
                   pose=Pose("rest (neutral)", "endpoint teleport"),
                   label="endpoint teleport"), target)))

    # 6. DISCONTINUOUS PATH -- a real arc with a jump cut into it.
    arc = constructed_arc(root, start, target)

    def broken(frac: float) -> tuple[Vec, Mat]:
        origin, basis = arc(frac)
        if frac > 0.5:
            origin = _add(origin, _scale(PALM_N, 40.0))
        return origin, basis
    out.append(Control(
        "discontinuous_path", "NEGATIVE", "executable_continuous_trajectory",
        "an otherwise valid opposition arc with a 40 mm jump at the "
        "half-way sample, which no driver can execute",
        sample_opposition_trajectory(
            pads, frame,
            Motion(root=root, frame_at=broken,
                   pose=Pose("rest (neutral)", "discontinuous"),
                   label="discontinuous"), target)))

    # 7. MISSING PAD -- STOP, not zero.
    out.append(Control(
        "missing_pad", "STOP", None,
        "no ThumbDistal pad vertex clears the contract weight floor",
        sample_opposition_trajectory(
            (), frame,
            rigid_motion(root, start, cf.IDENTITY, PALM_N, deg, "missing pad"),
            target)))

    # 8. MISSING TRAJECTORY -- the motion cannot be sampled at all.
    def absent(frac: float) -> tuple[Vec, Mat]:
        raise TrajectoryStop(
            "the neutral -> opposition motion is not defined for this "
            "candidate, so there is no trajectory to sample")
    out.append(Control(
        "missing_trajectory", "STOP", None,
        "the contract-defined motion is absent",
        sample_opposition_trajectory(
            pads, frame,
            Motion(root=root, frame_at=absent,
                   pose=Pose("rest (neutral)", "absent"), label="absent"),
            target)))
    return out


def constructed_arc(root: Vec, start: Vec, target: Vec):
    a, b = _sub(start, root), _sub(target, root)
    bulge = 0.35 * _norm(_sub(b, a))

    def frame_at(frac: float) -> tuple[Vec, Mat]:
        base = _add(_scale(a, 1.0 - frac), _scale(b, frac))
        lift = _scale(PALM_N, bulge * math.sin(math.pi * frac))
        return _add(root, _add(base, lift)), cf.IDENTITY
    return frame_at


def roll_only_variants(doc: dict, side: str, rolls=(0.0, 37.0, 137.0, -180.0,
                                                    180.0, 359.5)):
    """The same pad motion, recorded under different bone rolls.

    A roll-only edit moves no pad vertices. The campaign measured what
    happens when a metric reads the roll instead: sweeping thumb roll
    over +/-180 deg moved the SHIPPED O4 across 33.589222 -> 88.146061
    deg while the posed pad moved 0.000012 mm. The requirement is that
    every result be UNCHANGED, not merely still-failing, so this returns
    the same trajectory under six rolls and the test compares them for
    exact equality.
    """
    problem = cf.problem_from_fixture(doc, side)
    rec = cf.recommended_configuration(doc, side)
    pads = pad_offsets()
    frame = doc["sides"][side]["opposition"]["palm_frame"]
    out = []
    for roll in rolls:
        motion = motion_from_config(problem, rec["config"], "roll-only")
        motion = Motion(root=motion.root, frame_at=motion.frame_at,
                        pose=motion.pose, roll_deg=roll, label="roll-only")
        out.append(sample_opposition_trajectory(
            pads, frame, motion, problem.index_pinch_tip))
    return out


# =====================================================================
# 6 -- the derivation
# =====================================================================

#: Which control is responsible for which quantity. A negative that fails
#: incidentally has demonstrated nothing, so the derivation only ever
#: compares a quantity against the negatives that quantity OWNS.
OWNED_BY = {
    "across_palm_progress_mm": ("pure_curl",),
    "volar_excursion_mm": ("planar_paw",),
    "target_progress_mm": ("target_away",),
}


#: A SIGNED progress quantity's SIGN is the condition, so zero is a
#: bound the ruling itself supplies and the calibration does not get to
#: choose: a pad moving AWAY from the target has not "approached the
#: declared target" by any margin, and a pad sweeping the opposite way
#: round from the target is not "correctly handed" by any margin. This
#: is NOT a tuned threshold -- it is Gary's wording, and where it binds,
#: the record says so and reports what the separation rule would have
#: given instead.
SEMANTIC_FLOOR = {
    "across_palm_progress_mm": 0.0,
    "volar_excursion_mm": 0.0,
    "target_progress_mm": 0.0,
    "handedness_chirality_min": 0.0,
}


def _threshold(worst_positive: float, best_negative: float,
               floor: float | None = None) -> tuple[float | None, dict]:
    """The pre-registered rule, applied identically to every quantity.

    Returns the threshold and the record of how it was arrived at, so a
    reader can see when the separation rule bound and when the ruling's
    own semantics did.
    """
    if not worst_positive > best_negative:
        return None, {"rule_would_give": None,
                      "binding": "NO SEPARATION",
                      "semantic_floor": floor}
    rule = best_negative + SEPARATION_FRACTION * (worst_positive
                                                  - best_negative)
    if floor is not None and rule < floor:
        return floor, {"rule_would_give": rule, "binding": "semantic floor",
                       "semantic_floor": floor,
                       "why": ("the negative control sits below zero, so a "
                               "quarter of the way toward the positive is "
                               "still below zero and would admit a "
                               "candidate moving the wrong way. The bound "
                               "here is the ruling's wording, not a "
                               "calibrated number.")}
    return rule, {"rule_would_give": rule, "binding": "separation rule",
                  "semantic_floor": floor}


def derive_thresholds(doc: dict) -> dict:
    """Everything the thresholds file carries, derived in one place.

    Both sides are derived INDEPENDENTLY and then required to agree; the
    committed numbers are the stricter of the two, so neither hand is
    calibrated from the other's geometry.
    """
    per_side: dict[str, dict] = {}
    for side in ("Left", "Right"):
        pool = positive_pool(doc, side)
        negatives = {c.name: c for c in negative_controls(doc, side)}
        constructed = constructed_positive(doc, side)
        scale = constructed["scale_mm"]

        quantities: dict[str, dict] = {}
        for key, owners in OWNED_BY.items():
            pool_vals = [f[key] / f["scale_mm"] for f in pool]
            worst_pool = min(pool_vals) if pool_vals else None
            neg_vals = [negatives[o].facts[key] / negatives[o].facts["scale_mm"]
                        for o in owners]
            best_neg = max(neg_vals)
            constructed_val = constructed[key] / scale
            # The positive of record is the DESIGNATED pool. Where the
            # pool cannot separate, the constructed positive is used and
            # the fact that it was is carried in the record.
            if worst_pool is not None and worst_pool > best_neg:
                worst_pos, basis = worst_pool, "designated multi-axis pool"
            else:
                worst_pos, basis = constructed_val, "constructed arc"
            threshold, how = _threshold(worst_pos, best_neg,
                                        SEMANTIC_FLOOR.get(key))
            quantities[key] = {
                "worst_positive_pool_over_scale": worst_pool,
                "worst_positive_used_over_scale": worst_pos,
                "positive_basis": basis,
                "best_negative_over_scale": best_neg,
                "negative_controls": list(owners),
                "margin_over_scale": worst_pos - best_neg,
                "threshold_over_scale": threshold,
                "how_the_threshold_was_placed": how,
                "pool_members_below_the_best_negative": sum(
                    1 for v in pool_vals if v <= best_neg),
                "pool_size": len(pool_vals),
            }

        cont_negs = ("endpoint_teleport", "discontinuous_path")
        pool_step = max(f["max_step_mm"] / f["scale_mm"] for f in pool)
        pool_tort = max(f["tortuosity"] for f in pool)
        neg_step = min(negatives[n].facts["max_step_mm"]
                       / negatives[n].facts["scale_mm"] for n in cont_negs)
        neg_tort = min(negatives[n].facts["tortuosity"] for n in cont_negs)
        quantities["max_step_over_scale"] = {
            "worst_positive_used_over_scale": pool_step,
            "best_negative_over_scale": neg_step,
            "negative_controls": list(cont_negs),
            "positive_basis": "designated multi-axis pool",
            "margin_over_scale": neg_step - pool_step,
            "threshold_over_scale": (
                None if not neg_step > pool_step
                else neg_step - SEPARATION_FRACTION * (neg_step - pool_step)),
            "sense": "upper bound",
            "how_the_threshold_was_placed": {
                "binding": "separation rule",
                "rule_would_give": (
                    None if not neg_step > pool_step
                    else neg_step - SEPARATION_FRACTION * (neg_step
                                                           - pool_step)),
                "semantic_floor": None,
                "why": ("the margin here is WIDE because both continuity "
                        "negatives are extreme -- a teleport jumps the "
                        "whole chord in one sample. The pre-registered "
                        "rule therefore places the bound far above the "
                        "worst positive, and it is reported as loose "
                        "rather than presented as tight: a near-miss "
                        "control, which this evidence does not contain, "
                        "would tighten it."),
            },
        }
        # STEP RATIO -- the quantity o4traj's condition 4 reads. The
        # SAME pre-registered rule, in the same reflected upper-bound
        # form as max_step_over_scale, over the SAME two continuity
        # negatives. Nothing here was chosen after seeing a candidate:
        # the positives are the designated pool and the negatives are
        # the ruling's own.
        #
        # ENDPOINT_TELEPORT CONTRIBUTES NO VALUE, AND THE REASON IS
        # STRUCTURAL rather than a matter of degree. The teleport holds
        # still for 127 of 128 samples, so its MEDIAN step is exactly
        # zero and the ratio is undefined -- not large, undefined. No
        # upper bound on a ratio can reject it. Nothing is lost by that:
        # o4traj rejects a zero-median path with a FAIL of its own,
        # before any threshold is consulted, so the teleport is excluded
        # by the metric rather than by this number. The ratio is
        # therefore derived against the negative that CAN define it, and
        # the omission is recorded rather than hidden.
        ratio_negs = tuple(
            name for name in cont_negs
            if negatives[name].facts.get("step_ratio") is not None)
        pool_ratios = [f["step_ratio"] for f in pool
                       if f.get("step_ratio") is not None]
        pool_ratio = max(pool_ratios) if pool_ratios else None
        neg_ratio = (min(negatives[n].facts["step_ratio"]
                         for n in ratio_negs) if ratio_negs else None)
        ratio_separates = (pool_ratio is not None and neg_ratio is not None
                           and neg_ratio > pool_ratio)
        quantities["step_ratio_max"] = {
            "worst_positive_used_over_scale": pool_ratio,
            "best_negative_over_scale": neg_ratio,
            "negative_controls": list(ratio_negs),
            "negative_controls_without_a_defined_ratio": [
                name for name in cont_negs if name not in ratio_negs],
            "positive_basis": "designated multi-axis pool",
            "pool_members_with_a_defined_ratio": len(pool_ratios),
            "pool_size": len(pool),
            "margin_over_scale": (None if not ratio_separates
                                  else neg_ratio - pool_ratio),
            "threshold_over_scale": (
                None if not ratio_separates
                else neg_ratio - SEPARATION_FRACTION * (neg_ratio
                                                        - pool_ratio)),
            "sense": "upper bound",
            "dimensionless": True,
            "how_the_threshold_was_placed": {
                "binding": "separation rule",
                "rule_would_give": (
                    None if not ratio_separates
                    else neg_ratio - SEPARATION_FRACTION * (neg_ratio
                                                            - pool_ratio)),
                "semantic_floor": None,
                "why": ("the margin is WIDE for the same reason the "
                        "max-step margin is: the one continuity negative "
                        "that defines a ratio carries a 40 mm jump cut "
                        "into an arc whose ordinary step is about 1 mm. "
                        "The pre-registered rule therefore places the "
                        "bound far above the worst positive, and it is "
                        "reported as LOOSE rather than presented as "
                        "tight. A near-miss control, which this evidence "
                        "does not contain, would tighten it."),
            },
        }

        # TORTUOSITY CANNOT SEPARATE THESE CONTROLS, AND THE REASON IS
        # STRUCTURAL RATHER THAN A MATTER OF DEGREE: an endpoint-only
        # teleport travels in a PERFECTLY STRAIGHT LINE, so its
        # tortuosity is 1.0, the smallest value the quantity can take. No
        # upper bound on tortuosity can reject it, while a genuine
        # opposition ARC is curved and scores above 1.0 -- the positives
        # sit on the wrong side of the negative by construction. So
        # tortuosity is recorded as a DIAGNOSTIC and gates nothing;
        # `max_step` is what rejects both continuity negatives, and it
        # separates cleanly. Carrying an uncalibrated quantity inside the
        # conjunction would not "fail closed" -- it would make the gate
        # incapable of passing anything, which is not caution but a gate
        # that measures nothing.
        quantities["tortuosity_max"] = {
            "worst_positive_used_over_scale": pool_tort,
            "best_negative_over_scale": neg_tort,
            "negative_controls": list(cont_negs),
            "positive_basis": "designated multi-axis pool",
            "margin_over_scale": neg_tort - pool_tort,
            "threshold_over_scale": None,
            "sense": "upper bound",
            "disposition": "DIAGNOSTIC -- recorded, gates nothing",
            "how_the_threshold_was_placed": {
                "binding": "NO SEPARATION",
                "why": ("an endpoint-only teleport is a straight line and "
                        "scores the minimum possible tortuosity of 1.0, "
                        "while a real opposition arc is curved and scores "
                        "higher, so the positives lie on the far side of "
                        "the negative and no upper bound can separate "
                        "them. max_step rejects both continuity "
                        "negatives instead."),
            },
        }
        chir_pos = min([f["handedness_chirality"] for f in pool]
                       + [constructed["handedness_chirality"]])
        chir_neg = negatives["wrong_handedness"].facts["handedness_chirality"]
        chir_t, chir_how = _threshold(
            chir_pos, chir_neg, SEMANTIC_FLOOR["handedness_chirality_min"])
        quantities["handedness_chirality_min"] = {
            "worst_positive_used_over_scale": chir_pos,
            "best_negative_over_scale": chir_neg,
            "negative_controls": ["wrong_handedness"],
            "positive_basis": "designated multi-axis pool",
            "sense": "min",
            "margin_over_scale": chir_pos - chir_neg,
            "threshold_over_scale": chir_t,
            "how_the_threshold_was_placed": chir_how,
        }

        # PER-QUANTITY ELIGIBILITY. The document's own `gate_eligible` is
        # false and only the Lead flips it, but "which thresholds are
        # ready and which are not" is a measured fact and belongs beside
        # the numbers. A threshold resting on the constructed arc is NOT
        # ready, because its positive control is one this lane built
        # rather than one the rig produced.
        for key, q in quantities.items():
            ready = (q["threshold_over_scale"] is not None
                     and q.get("positive_basis") != "constructed arc")
            q["would_be_gate_ready"] = ready
            q["not_ready_because"] = (
                None if ready
                else "no separation: worst positive does not exceed best "
                     "negative, so no threshold is pre-registered"
                if q["threshold_over_scale"] is None
                else "the threshold rests on a CONSTRUCTED positive "
                     "control, not on the designated multi-axis pool")

        per_side[side] = {"scale_mm": scale, "pool_size": len(pool),
                          "quantities": quantities}

    # The committed threshold is the STRICTER of the two independently
    # derived sides, per quantity.
    merged: dict[str, float | None] = {}
    for key in per_side["Left"]["quantities"]:
        vals = [per_side[s]["quantities"][key]["threshold_over_scale"]
                for s in ("Left", "Right")]
        if any(v is None for v in vals):
            merged[key] = None
            continue
        sense = per_side["Left"]["quantities"][key].get("sense", "min")
        merged[key] = min(vals) if sense == "upper bound" else max(vals)

    scale_mm = min(per_side[s]["scale_mm"] for s in ("Left", "Right"))
    raw = {k.replace("_over_scale", "_mm"): (None if v is None
                                             else v * scale_mm)
           for k, v in merged.items()
           if k not in ("tortuosity_max", "handedness_chirality_min",
                        "step_ratio_max")}
    return {"per_side": per_side, "normalized": merged, "raw_mm": raw,
            "scale_mm": scale_mm}


def _normalized_block(derived: dict) -> dict:
    n = dict(derived["normalized"])
    return {
        "across_palm_progress_over_scale": n["across_palm_progress_mm"],
        "volar_excursion_over_scale": n["volar_excursion_mm"],
        "target_progress_over_scale": n["target_progress_mm"],
        "max_step_over_scale": n["max_step_over_scale"],
        "tortuosity_max": n["tortuosity_max"],
        "handedness_chirality_min": n["handedness_chirality_min"],
    }


def build_thresholds_document(doc: dict) -> dict:
    derived = derive_thresholds(doc)
    n = _normalized_block(derived)
    scale = derived["scale_mm"]
    return {
        "schema": "af-o4-thresholds/1",
        "version": "0.1.1-prereg",
        "raw_mm": {
            "across_palm_progress_mm": _mul(n["across_palm_progress_over_scale"], scale),
            "volar_excursion_mm": _mul(n["volar_excursion_over_scale"], scale),
            "target_progress_mm": _mul(n["target_progress_over_scale"], scale),
            "max_step_mm": _mul(n["max_step_over_scale"], scale),
            "step_ratio_max": derived["normalized"]["step_ratio_max"],
            "_note": (
                "RAW MILLIMETRES ARE ZYVRAX MILLIMETRES. They are the "
                "normalized thresholds multiplied by this rig's own "
                f"pad-start-to-target scale of {scale:.6f} mm and they "
                "generalize to no other hand. The normalized block is "
                "the one that travels."),
            "_step_ratio_max_note": (
                "step_ratio_max IS DIMENSIONLESS -- max step over median "
                "step -- and is NOT a Zyvrax millimetre. It lives in this "
                "block only because o4traj._threshold resolves raw_mm "
                "first and returns what it finds UNSCALED, which is the "
                "correct handling for a ratio. Placing it in `normalized` "
                "would multiply it by a millimetre scale and be wrong. It "
                "therefore travels to other hands even though the rest of "
                "this block does not."),
        },
        "normalized": n,
        "scale": {
            "basis": "pad_start_to_target_mm",
            "definition": (
                "|declared opposition target - ThumbDistal pad centroid "
                "at the neutral pose|, in the canonical palm frame, per "
                "side"),
            "value_mm": scale,
            "why": (
                "Every quantity the gate reads is a DISTANCE THE PAD "
                "TRAVELS toward the target, so the distance it has to "
                "travel is the denominator that makes them "
                "dimensionless. UNIFORM RESCALE: exact invariance, "
                "verified at half and double scale to 1e-9 relative -- "
                "but every candidate denominator passes that, so it "
                "decides nothing. NON-UNIFORM: rescaling the thumb about "
                "its own root (thumb_k=1.6) moves across_palm_progress "
                "from 52.595698 mm to 40.751009 mm -- 22.5203 % -- while "
                "HAND WIDTH DOES NOT MOVE AT ALL (the knuckle row is "
                "untouched) and THUMB-ROOT-TO-TARGET DOES NOT MOVE "
                "EITHER (the root and the target are both where they "
                "were). Both of the ruling's named examples are blind to "
                "a change that the gated quantities feel, so a threshold "
                "normalized by either reads a change of PROPORTION as a "
                "change in PERFORMANCE. Pad-start-to-target moves, "
                "because moving the pad is what changed. "
                "WHAT IS NOT CLAIMED: no scalar denominator is invariant "
                "under a change of proportion -- only under a similarity "
                "-- and this one is not either. Measured residuals on "
                "across_palm_progress at thumb_k=1.6: hand width "
                "0.158049, thumb-root-to-target 0.139979, "
                "pad-start-to-target 0.236596. "
                "The case for it is that it TRACKS the task, not that it "
                "is invariant. THIS RIG IS THE NON-UNIFORM CASE: a "
                "111.9999 mm thumb on a 120.94 mm palm. See "
                "test_both_denominators_the_ruling_names_as_examples"
                "_fail."),
        },
        "provenance": {
            "lane": "z22-o4-calibration",
            "ruling": "Gary, 2026-09-05, O4 trajectory replacement",
            "interface": "docs/r14/O4-TRAJECTORY-INTERFACE.md",
            "metric": PRODUCER,
            "metric_is_a_reference": (
                "factory/motion/o4traj.py had not landed at base "
                "5c27a86; the seam document directs a lane in this "
                "position to calibrate against the signature, and this "
                "did. The thresholds must be re-verified against the "
                "sibling's metric before they gate anything."),
            "fixture": ("tests/fixtures/motion/"
                        "zyvrax-thumb-pinch-geometry-8.4.0.json"),
            "positive_control": (
                "factory/motion/cmcfixture.py -- the disposable "
                "multi-axis thumb, enumerated on a pre-registered "
                f"{POOL_DIRECTION_STEP_DEG} deg / {POOL_AXIS_STEP_DEG} deg "
                "grid at its own feasibility thresholds, unmodified"),
            "second_positive_and_why": (
                "A CONSTRUCTED opposition arc. The designated pool does "
                "NOT separate from the planar-paw negative on volar "
                "excursion -- its own minimum is 0.0 -- because the pool "
                "was selected by the superseded O4, whose defect is that "
                "it rewards a planar paw. A positive control that "
                "contains the negative cannot calibrate against it."),
            "samples": SAMPLES,
            "samples_why": (
                "path_length_mm at 128 samples is within 0.0012 mm "
                "(0.001 %) of its 1280-sample limit on the recommended "
                "configuration; at 20 samples it is 0.041 mm short. "
                "Measured, not chosen."),
            "step_ratio_max_registration": (
                "REGISTERED AFTER THE CANDIDATE WAS ALREADY MEASURED, and "
                "candidate-blind anyway. o4traj's continuity condition "
                "reads step_ratio_max, a dimensionless max-step-over-"
                "median-step; this lane had registered max_step_mm and "
                "max_step_over_scale, both LENGTHS, so condition 4 "
                "returned STOP on every row it ever scored. The key is "
                "derived here by the SAME pre-registered rule at the same "
                "separation fraction, from the designated multi-axis pool "
                "as positives and the ruling's own continuity negatives. "
                "The z25 candidate's own step_ratio -- 1.117719 Left and "
                "1.117706 Right -- had ALREADY been measured when this was "
                "registered, and is recorded here so the claim is "
                "falsifiable rather than asserted: the derivation reads no "
                "candidate fact, and the bound sits at 28.677913599760643, "
                "above the whole 1,460-member pool rather than near the "
                "candidate. ENDPOINT_TELEPORT DEFINES NO RATIO: it holds "
                "still for 127 of 128 samples, so its median step is "
                "exactly zero and the ratio is undefined rather than "
                "large. Nothing is lost, because o4traj fails a "
                "zero-median path before any threshold is consulted. "
                "Proved by tests/unit/motion/"
                "test_o4_step_ratio_registration.py, in particular "
                "test_the_z25_candidate_was_already_measured_and_still_"
                "chose_nothing and test_the_rule_returns_the_same_number_"
                "with_the_candidate_absent."),
            "separation_rule": (
                "threshold = best_negative + "
                f"{SEPARATION_FRACTION} * (worst_positive - best_negative), "
                "in normalized units, fixed BEFORE any separation was "
                "measured and applied identically to every quantity. "
                "Where worst_positive does not exceed best_negative the "
                "threshold is null and the quantity is reported as "
                "having no separation."),
            "volar_convention": (
                "+N is volar. Quoted from factory/motion/hand.py "
                "palm_frame, which signs N by which side the WRIST falls "
                "on -- a proximal/distal test doing duty for a "
                "volar/dorsal one. Cross-checked against an independent "
                "witness: curling the Index carries its tip from "
                "N=+7.022 to N=+43.904, so flexion travels toward +N. "
                "The two agree."),
            "volar_excursion_reading": (
                "MAX SIGNED DISPLACEMENT FROM THE START along +N, not "
                "the maximum N POSITION. The position reading is "
                "unusable: this rig's thumb pad sits at N=+59.351 at "
                "rest, so a planar paw that never leaves its own plane "
                "scores 59.351 mm under it and passes the very "
                "condition it was built to fail. Measured, not argued -- "
                "see test_the_volar_reading_the_interface_wording_admits"
                "_is_refused_with_a_measurement."),
            "reference_material": {
                "standing": "RESEARCH_REFERENCE / adoption_status RESEARCH",
                "software_licence": (
                    "MIT, VERIFIED_PRIMARY_SOURCE "
                    "(docs/r14/HAND-REFERENCE-LICENCE-EVIDENCE.md). "
                    "Attribution REQUIRED: 'Copyright (c) 2021', "
                    "github.com/nishbo/ms_arm_and_hand."),
                "dataset_licence": "UNKNOWN -- nobody read it",
                "determination": (
                    "LICENSING PERMITS, PROVENANCE DOES NOT. The MIT "
                    "grant covers use; but the values were never "
                    "extracted from a hashed artefact, FOUR OF THE FIVE "
                    "thumb axes were never in this repository at any "
                    "commit so they cannot be cited at all, "
                    "dataset_license UNKNOWN caps the record at RESEARCH "
                    "via techreg.py's "
                    "ANTHROPOMETRIC_DATASET_LICENCE_REQUIRED, and "
                    "Origin.ANATOMY_PRIOR is structurally barred from "
                    "gate_eligible. NO THRESHOLD HERE IS SEEDED BY IT. "
                    "It is used for cross-check only, and the two "
                    "frame-free quantities that survive -- the pairwise "
                    "CMC angles and the MCP-to-IP angle -- are reported "
                    "beside the result and enter no derivation."),
            },
        },
        "separation": {
            side: {
                "scale_mm": derived["per_side"][side]["scale_mm"],
                "pool_size": derived["per_side"][side]["pool_size"],
                "quantities": derived["per_side"][side]["quantities"],
            } for side in ("Left", "Right")
        },
        "gate_eligible": False,
        "gate_eligible_why": (
            "NOT THIS LANE'S TO GRANT, and it would not be granted on "
            "this evidence anyway. Three things must land first. (1) The "
            "thresholds must be re-derived against "
            "factory/motion/o4traj.py, the sibling's real metric, rather "
            "than against this lane's reference implementation of the "
            "seam signature. (2) THE VOLAR CONDITION HAS NO VALID "
            "POSITIVE CONTROL: the designated pool's own minimum volar "
            "excursion is 0.0, so it does not separate from the planar "
            "paw, and the threshold carried here rests on a CONSTRUCTED "
            "arc instead. (3) A rig whose thumb can actually satisfy the "
            "condition -- on the committed 8.4.0 geometry every feasible "
            "configuration ENDS below where it started in N, because the "
            "thumb rest pose already sits volar of the pinch target. "
            "What would justify flipping it: a positive control drawn "
            "from real opposition candidates rather than from a pool "
            "selected by the superseded metric, measured under the "
            "sibling's metric, still separating from all five negatives."),
    }


def _mul(v, k):
    return None if v is None else v * k


def _canonical(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


# =====================================================================
# 7 -- session-scoped fixtures
# =====================================================================

@pytest.fixture(scope="module")
def doc():
    return load_fixture()


@pytest.fixture(scope="module")
def derived(doc):
    return build_thresholds_document(doc)


@pytest.fixture(scope="module")
def negatives(doc):
    return {side: {c.name: c for c in negative_controls(doc, side)}
            for side in ("Left", "Right")}


# =====================================================================
# 8 -- the controls behave, each for its own reason
# =====================================================================

#: Negatives whose failure must be CLEAN -- exactly one condition, the
#: one they exist to exercise. The other two fail on more than one
#: condition for reasons that are intrinsic rather than sloppy, and those
#: reasons are named in `MULTI_CONDITION_NEGATIVES` rather than excused.
CLEAN_NEGATIVES = ("planar_paw", "pure_curl", "target_away",
                   "discontinuous_path")

MULTI_CONDITION_NEGATIVES = {
    "wrong_handedness": (
        "also fails across-palm progress, and intrinsically so: a pad "
        "sent around the root the wrong way has not crossed the palm "
        "either. Separating the two would mean building a wrong-handed "
        "motion that still crosses correctly, which is not a thing a "
        "component-mirrored axis produces."),
    "endpoint_teleport": (
        "also fails volar excursion, because a pad that is at its start "
        "for every sample but the last never rises at all. That is the "
        "teleport, not a second defect."),
}


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_every_named_negative_fails_for_its_own_reason(negatives, derived,
                                                       side):
    """The ruling's requirement, and the one that makes a threshold mean
    something: a negative that fails incidentally has proved nothing.

    So this checks two things, not one. Every negative must FAIL on the
    condition it exists to exercise -- and the four that should do so
    CLEANLY must fail on that condition and no other, because a control
    that trips three conditions at once cannot tell you which threshold
    it was testing.
    """
    for control in negatives[side].values():
        if control.kind != "NEGATIVE":
            continue
        verdict = evaluate(control.facts, derived)
        assert verdict["verdict"] == "FAIL", (
            f"{side}/{control.name} must FAIL: {verdict}")
        owned = verdict["conditions"][control.must_fail_condition]
        assert owned["verdict"] == "FAIL", (
            f"{side}/{control.name} failed, but NOT on the condition it "
            f"exists to exercise ({control.must_fail_condition}). "
            f"{control.why}. Verdict: {verdict['conditions']}")
        failed = {name for name, c in verdict["conditions"].items()
                  if c["verdict"] == "FAIL"}
        if control.name in CLEAN_NEGATIVES:
            assert failed == {control.must_fail_condition}, (
                f"{side}/{control.name} must fail on exactly its own "
                f"condition; it also failed {failed - {control.must_fail_condition}}")
        else:
            assert control.name in MULTI_CONDITION_NEGATIVES, control.name


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_target_away_control_really_does_make_volar_excursion(negatives,
                                                                  derived,
                                                                  side):
    """Otherwise it is not the control the ruling named.

    "A thumb moving volarly but AWAY from the target must FAIL." A
    control that fails the target condition by not moving at all would
    satisfy the letter of that and demonstrate nothing, so the volar
    condition must PASS on this fixture while the target condition
    fails.
    """
    verdict = evaluate(negatives[side]["target_away"].facts, derived)
    assert verdict["conditions"]["meaningful_volar_excursion"]["verdict"] \
        == "PASS", verdict["conditions"]
    assert verdict["conditions"]["approaches_the_declared_target"]["verdict"] \
        == "FAIL", verdict["conditions"]


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_planar_paw_crosses_the_palm_and_still_fails(negatives, derived,
                                                         side):
    """The paw is the ruling's sharpest control, so it must be sharp.

    It moves SIDEWAYS IN THE PALM PLANE -- so it genuinely crosses the
    palm, genuinely approaches the target and follows a perfectly
    executable path. Every condition passes except the one it was built
    to fail. This is what the superseded metric scored 90.000000.
    """
    verdict = evaluate(negatives[side]["planar_paw"].facts, derived)
    for name, condition in verdict["conditions"].items():
        expected = ("FAIL" if name == "meaningful_volar_excursion"
                    else "PASS")
        assert condition["verdict"] == expected, (
            f"{side}/planar_paw/{name}: expected {expected}, got "
            f"{condition['verdict']} -- {condition}")


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_missing_evidence_is_STOP_and_never_a_pass(negatives, derived, side):
    """`pads` empty is STOP, not zero; an absent motion is STOP, not FAIL.

    A gate that reports FAIL for an absent measurement has told its
    reader it measured something.
    """
    for name in ("missing_pad", "missing_trajectory"):
        control = negatives[side][name]
        assert control.facts["unmeasured_because"], name
        verdict = evaluate(control.facts, derived)
        assert verdict["verdict"] == "STOP", (
            f"{side}/{name} must be STOP, got {verdict['verdict']}")
        assert all(c["verdict"] == "STOP"
                   for c in verdict["conditions"].values())


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_a_roll_only_edit_leaves_every_result_UNCHANGED(doc, side):
    """Not "still failing" -- IDENTICAL, to the last bit.

    The shipped O4 read `bone.x_axis`, a pure function of roll, and a
    +/-180 deg roll sweep moved it across 33.589222 -> 88.146061 deg
    while the posed pad moved 0.000012 mm. The replacement must be
    invariant BY CONSTRUCTION, so this compares serialised results for
    exact equality rather than within a tolerance.
    """
    results = roll_only_variants(doc, side)
    first = _canonical({k: v for k, v in results[0].items()
                        if k != "roll_deg_recorded_never_read"})
    for other in results[1:]:
        assert _canonical({k: v for k, v in other.items()
                           if k != "roll_deg_recorded_never_read"}) == first, (
            f"{side}: a roll-only edit moved an O4 trajectory result. The "
            "metric is reading the bone frame, which is the whole defect "
            "being replaced.")
    assert len({r["roll_deg_recorded_never_read"] for r in results}) == 6, (
        "the rolls must actually differ, or this test proves nothing")


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_two_hands_are_derived_independently(doc, side):
    """No component of one hand's answer comes from the other's.

    The chirality fact comes out with OPPOSITE signs on the two hands
    when read in raw palm coordinates -- which is what a correctly
    handed pair does -- and yet each hand passes its own handedness
    condition, because each is compared with its OWN target.
    """
    other = "Right" if side == "Left" else "Left"
    mine = constructed_positive(load_fixture(), side)
    theirs = constructed_positive(load_fixture(), other)
    assert mine["handedness_chirality"] > 0.0
    assert theirs["handedness_chirality"] > 0.0
    # The raw sweep axes point opposite ways; only the comparison with
    # each side's own target makes both come out positive.
    assert mine["samples"][0][1] * theirs["samples"][0][1] < 0.0, (
        "the two hands' pads must start on opposite sides of the palm, "
        "or this fixture is not modelling two hands")


# =====================================================================
# 9 -- what the designated positive control actually is
# =====================================================================

@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_designated_positive_pool_does_not_separate_on_volar(derived,
                                                                 side):
    """THE FINDING THIS LANE EXISTS TO PRODUCE.

    The brief names ONE positive: the multi-axis pool. Measured, that
    pool's minimum volar excursion is 0.0 -- identical to the planar paw
    it is supposed to separate from -- because the pool was selected by
    the SUPERSEDED O4, and the superseded O4's defect is precisely that
    it rewards a planar paw. The positive control contains the negative.

    This is asserted rather than merely reported so that it cannot be
    quietly fixed by moving a threshold later: if somebody makes the pool
    separate, this test fails and they must say what they changed.
    """
    q = derived["separation"][side]["quantities"]["volar_excursion_mm"]
    assert q["worst_positive_pool_over_scale"] == pytest.approx(0.0,
                                                               abs=1e-12), (
        "the designated pool's worst volar excursion is no longer 0.0; "
        "the pool, the grid or the metric has changed and the "
        "no-separation finding must be re-derived")
    assert q["positive_basis"] == "constructed arc", (
        "the volar threshold must be labelled as resting on the "
        "constructed positive, not on the designated pool")
    assert q["pool_members_below_the_best_negative"] > 0


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_recommended_configuration_is_a_planar_paw(doc, side):
    """cmcfixture's OWN recommendation barely leaves the palm plane.

    `RECOMMENDED_CMC_AXIS_NAME` is the palm normal, and a rotation about
    the palm normal preserves every point's N by construction. That is
    why it scores O4_repaired = 90.000000 exactly -- the maximum the
    folded metric can take -- and it is the same 90.000000 the ruling
    identifies as the planar paw's score. The old gate rated this
    configuration perfect. Under the trajectory semantics it makes
    1.2 mm of volar excursion and ends 17.5 mm BELOW where it started.
    """
    problem = cf.problem_from_fixture(doc, side)
    rec = cf.recommended_configuration(doc, side)
    assert rec["found"]
    assert rec["score"]["o4_repaired_deg"] == pytest.approx(90.0, abs=1e-6)
    facts = sample_opposition_trajectory(
        pad_offsets(), doc["sides"][side]["opposition"]["palm_frame"],
        motion_from_config(problem, rec["config"], "recommended"),
        problem.index_pinch_tip)
    assert facts["volar_excursion_mm"] < 2.0, facts["volar_excursion_mm"]
    end_n = facts["samples"][-1][2] - facts["samples"][0][2]
    assert end_n < -15.0, end_n


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_no_feasible_configuration_ends_volar_of_where_it_started(doc, side):
    """A property of the RIG, not of the metric.

    The thumb rest pad sits at N=+59.351 and the pinch target at
    N=+43.904, so the pad must DESCEND to meet the curled index. Every
    member of the feasible pool ends below its start in N. Any volar
    excursion this rig can show is a transient bulge in the middle of
    the path, never a net displacement -- which is why the volar
    threshold below is small, and why it is reported as small.
    """
    pool = positive_pool(doc, side)
    assert pool, "the pool must not be empty"
    ends = [f["samples"][-1][2] - f["samples"][0][2] for f in pool]
    assert max(ends) < 0.0, (
        f"{side}: a configuration now ends volar of its start "
        f"(max {max(ends)}); the rig's thumb rest pose has changed and "
        "the volar finding must be re-derived")


# =====================================================================
# 10 -- separation, as a number, per quantity
# =====================================================================

@pytest.mark.parametrize("side", ["Left", "Right"])
def test_separation_is_reported_as_a_number_for_every_quantity(derived, side):
    """"Both sides behaved" is not separation."""
    quantities = derived["separation"][side]["quantities"]
    for key, q in quantities.items():
        assert q["negative_controls"], key
        assert isinstance(q["margin_over_scale"], float), key
        if q["threshold_over_scale"] is None:
            assert q["margin_over_scale"] <= 0.0, (
                f"{key} has a positive margin but no threshold")


def test_every_threshold_lies_strictly_between_its_controls(derived):
    """The rule, verified rather than trusted."""
    for side in ("Left", "Right"):
        for key, q in derived["separation"][side]["quantities"].items():
            t = q["threshold_over_scale"]
            if t is None:
                continue
            lo = min(q["best_negative_over_scale"],
                     q["worst_positive_used_over_scale"])
            hi = max(q["best_negative_over_scale"],
                     q["worst_positive_used_over_scale"])
            assert lo < t < hi, f"{side}/{key}: {t} not inside ({lo}, {hi})"


def test_the_narrow_margins_are_named_as_narrow(derived):
    """A small margin reported as small, per the brief.

    This asserts the report cannot silently acquire a comfortable margin:
    the volar quantity's margin is the one resting on a constructed
    positive, and it must stay flagged.
    """
    flagged = [(side, key)
               for side in ("Left", "Right")
               for key, q in derived["separation"][side]["quantities"].items()
               if q.get("positive_basis") == "constructed arc"]
    assert ("Left", "volar_excursion_mm") in flagged
    assert ("Right", "volar_excursion_mm") in flagged


# =====================================================================
# 11 -- the scale generalizes, or it does not
# =====================================================================

@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_the_chosen_scale_survives_a_hand_of_a_different_size(doc, factor):
    """Half scale and double scale: every normalized quantity identical.

    The cheapest demonstration the brief asks for. A uniform rescale
    moves every length including the denominator, so this is the case
    both candidate denominators survive -- it is necessary, not
    sufficient, and the non-uniform test below is the one that decides.
    """
    base = constructed_positive(doc, "Left")
    other = constructed_positive(scaled_fixture(doc, factor), "Left")
    for key in ("across_palm_progress_mm", "volar_excursion_mm",
                "target_progress_mm", "path_length_mm"):
        assert (other[key] / other["scale_mm"]
                == pytest.approx(base[key] / base["scale_mm"], rel=1e-9)), key
    assert other["scale_mm"] == pytest.approx(base["scale_mm"] * factor,
                                              rel=1e-9)


def test_both_denominators_the_ruling_names_as_examples_fail(doc):
    """The non-uniform case, and the finding it produced.

    The ruling names hand width and thumb-root-to-target as EXAMPLES of
    an anatomical scale. Measured, BOTH FAIL, and they fail the same way:
    rescale the thumb about its own root and neither denominator moves --
    the knuckle row is untouched, and the root and the target are both
    exactly where they were -- while every gated quantity does move.

    This lane started out committed to thumb-root-to-target and this test
    is what refuted it. The denominator that survives is the distance the
    pad actually has to cover, pad-start-to-target, because moving the pad
    is precisely what changed.
    """
    def hand_width(d, side="Left"):
        rows = d["sides"][side]["rest_chain_palm_mm"]
        index = rows["Index"][0]["head_palm"]
        little = rows["Little"][0]["head_palm"]
        return _norm(_sub((index["F"], index["S"], index["N"]),
                          (little["F"], little["S"], little["N"])))

    def root_to_target(d, side="Left"):
        problem = cf.problem_from_fixture(d, side)
        return _norm(_sub(problem.index_pinch_tip, problem.thumb.root))

    long_thumb = scaled_fixture(doc, 1.0, thumb_k=1.6)
    base = constructed_positive(doc, "Left")
    other = constructed_positive(long_thumb, "Left")
    key = "across_palm_progress_mm"

    # WHAT IS AND IS NOT CLAIMED. Exact invariance is available only
    # under a SIMILARITY -- the uniform half- and double-scale case
    # above, which every candidate denominator survives. A non-uniform
    # rescale changes the hand's SHAPE, so the quantities genuinely
    # differ and NO scalar denominator can hold them fixed. That is
    # geometry, not a defect in the choice, and claiming otherwise would
    # be the kind of over-reach this lane exists to avoid: an earlier
    # draft of this test asserted pad-start-to-target tracked BETTER
    # here, and the measurement refused it -- 0.236596 against hand
    # width's 0.158049 and thumb-root-to-target's 0.139979.
    #
    # What the non-uniform case does decide is weaker and still
    # decisive: a denominator must at least MOVE when the pad's task
    # moves. Both named examples are BLIND to it -- neither changes by
    # one part in 10^9 while the quantity changes by 24 % -- so a
    # threshold normalized by either silently reads a change of
    # proportion as a change in performance.
    assert hand_width(long_thumb) == pytest.approx(hand_width(doc), rel=1e-9)
    assert root_to_target(long_thumb) == pytest.approx(root_to_target(doc),
                                                       rel=1e-9)
    assert other["scale_mm"] != pytest.approx(base["scale_mm"], rel=1e-3)
    assert other[key] != pytest.approx(base[key], rel=1e-3)

    residuals = {
        "hand_width": abs(other[key] / hand_width(long_thumb)
                          - base[key] / hand_width(doc)),
        "thumb_root_to_target": abs(other[key] / root_to_target(long_thumb)
                                    - base[key] / root_to_target(doc)),
        "pad_start_to_target": abs(other[key] / other["scale_mm"]
                                   - base[key] / base["scale_mm"]),
    }
    assert all(r > 1.0e-6 for r in residuals.values()), (
        f"no denominator is invariant under a change of proportion, so a "
        f"zero residual would mean the fixture did not change: {residuals}")


# =====================================================================
# 12 -- the conventions this rests on
# =====================================================================

def test_the_volar_convention_has_an_independent_witness(doc):
    """+N is volar, and not because a docstring says so.

    `hand.palm_frame` signs N by which side the WRIST falls on, which is
    a proximal/distal test standing in for a volar/dorsal one, and
    nothing `o4.py` computes could detect it being wrong because `_fold`
    discards the sign. The independent witness is finger FLEXION: curling
    the Index carries its tip from N=+7.022 to N=+43.904.
    """
    for side in ("Left", "Right"):
        rest_tip = doc["sides"][side]["rest_chain_palm_mm"]["Index"][-1]
        rest_n = rest_tip["tail_palm"]["N"]
        curled_n = cf.problem_from_fixture(doc, side).index_pinch_tip[2]
        assert curled_n > rest_n + 20.0, (
            f"{side}: curling the Index moved its tip from N={rest_n} to "
            f"N={curled_n}; if flexion does not travel toward +N then "
            "+N is not volar and every signed volar number here has the "
            "wrong sense")


def test_the_volar_reading_the_interface_wording_admits_is_refused_with_a_measurement(doc):
    """"max out-of-plane" could mean the max N POSITION. It cannot.

    Under the position reading a planar paw that never leaves its own
    plane scores this rig's rest pad height -- 59.351 mm -- and passes
    the one condition it was built to fail. The displacement reading
    gives it 0.0. This is the measurement that chooses between them, and
    it is a note for the sibling lane: the interface's wording admits
    both, and only one of them gates.
    """
    for side in ("Left", "Right"):
        paw = {c.name: c for c in negative_controls(doc, side)}["planar_paw"]
        centroids = paw.facts["samples"]
        by_position = max(c[2] for c in centroids)
        by_displacement = paw.facts["volar_excursion_mm"]
        assert by_displacement == pytest.approx(0.0, abs=1e-6)
        assert by_position > 55.0, by_position


# =====================================================================
# 13 -- the committed artefact
# =====================================================================

def test_the_committed_file_is_exactly_what_the_derivation_produces(derived):
    """The file is not hand-editable. If it drifts, this fails.

    Pre-registration only means anything if the registered numbers are
    the ones the derivation actually yields.
    """
    assert THRESHOLDS.exists(), f"missing {THRESHOLDS}"
    on_disk = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    assert on_disk == derived, (
        "factory/motion/data/o4_thresholds.json disagrees with "
        "derive_thresholds(). Regenerate it; do not edit it by hand.")


def test_gate_eligible_is_false_and_only_the_Lead_may_flip_it(derived):
    assert derived["gate_eligible"] is False
    assert derived["schema"] == "af-o4-thresholds/1"
    assert "what would justify flipping it" in derived["gate_eligible_why"].lower() \
        or "What would justify flipping it" in derived["gate_eligible_why"]


def test_the_thresholds_file_carries_the_required_MIT_attribution(derived):
    """The licence evidence says attribution is REQUIRED, not optional."""
    ref = derived["provenance"]["reference_material"]
    assert "Copyright (c) 2021" in ref["software_licence"]
    assert "nishbo/ms_arm_and_hand" in ref["software_licence"]
    assert ref["dataset_licence"].startswith("UNKNOWN")


def test_no_threshold_is_seeded_by_the_barred_reference_material(derived):
    """`Origin.ANATOMY_PRIOR` is structurally barred from gate_eligible,
    so a threshold seeded by the external model could never gate. None
    is: the reference's two frame-free quantities appear nowhere in the
    derivation, and this checks that by value."""
    blob = _canonical({k: v for k, v in derived.items()
                       if k != "provenance"})
    for value in cf.REFERENCE_CMC_PAIRWISE_DEG + (cf.REFERENCE_MCP_TO_IP_DEG,):
        assert str(value) not in blob, (
            f"the reference value {value} appears in a derived number")


def test_the_45_degree_lower_bound_appears_nowhere_as_a_threshold(derived):
    """SUPERSEDED_SEMANTICS. Not preserved, and not flipped into an
    upper bound either."""
    for block in ("normalized", "raw_mm"):
        for key, value in derived[block].items():
            if isinstance(value, (int, float)):
                assert value != 45.0, f"{block}/{key} is 45"


# =====================================================================
# 14 -- the seam, and Zyvrax LAST
# =====================================================================

def test_the_sibling_metric_agrees_on_every_control(doc, derived):
    """Binds this lane's reference to `z22-o4-trajectory`'s real metric.

    SKIPS while the sibling has not landed, and a skip is not a pass --
    the thresholds' own provenance records that they were derived
    against the seam signature and must be re-verified against the real
    module before they gate anything.
    """
    pytest.importorskip(
        "factory.motion.o4traj",
        reason="factory/motion/o4traj.py is z22-o4-trajectory's and had "
               "not landed at base 5c27a86; the seam document directs "
               "this lane to calibrate against the signature instead")
    from factory.motion import o4traj

    # AMENDED BY THE LEAD AT INTEGRATION, 2026-09-05.
    #
    # This assertion was written as an equality and it FAILED, for a
    # reason worth more than the equality would have been: the two
    # implementations do not share argument TYPES, so they cannot be
    # called with the same arguments at all. `o4traj` returns None for
    # every fact and names why -- it is not disagreeing about a number,
    # it is refusing to measure.
    #
    # The seam document fixed the field names and the semantics and
    # never fixed the types; that omission is the Lead's and is now
    # recorded in O4-TRAJECTORY-INTERFACE.md under "THE TYPES, which
    # this document forgot". Turning this green with a shim would hide
    # exactly the thing worth knowing, so it is pinned as a witness:
    # the divergence is asserted, and the thresholds are held
    # non-gate-eligible for as long as it stands.
    for side in ("Left", "Right"):
        problem = cf.problem_from_fixture(doc, side)
        rec = cf.recommended_configuration(doc, side)
        theirs = o4traj.sample_opposition_trajectory(
            pad_offsets(), doc["sides"][side]["opposition"]["palm_frame"],
            motion_from_config(problem, rec["config"], "seam check"),
            problem.index_pinch_tip, samples=SAMPLES)
        mine = sample_opposition_trajectory(
            pad_offsets(), doc["sides"][side]["opposition"]["palm_frame"],
            motion_from_config(problem, rec["config"], "seam check"),
            problem.index_pinch_tip, samples=SAMPLES)

        # The reference measures. It is not the shipping metric, but it
        # is not broken either, and the thresholds rest on these.
        for key in ("across_palm_progress_mm", "volar_excursion_mm",
                    "target_progress_mm", "path_length_mm"):
            assert mine[key] is not None, (side, key)

        # The shipping metric REFUSES, and refusing is correct here:
        # a bare pad sequence declares no weight floor, the fixture's
        # frame carries no knuckle_centroid, and nothing named the
        # candidate. Every one of those should stop a measurement.
        for key in ("across_palm_progress_mm", "volar_excursion_mm",
                    "target_progress_mm", "path_length_mm"):
            assert theirs[key] is None, (
                f"{side}/{key}: the shipping metric now MEASURES on the "
                "reference's arguments. The type divergence this witness "
                "pins is gone -- re-derive the thresholds against "
                "o4traj and delete this witness.")

        codes = {s.get("code") for s in (theirs.get("stop_reasons") or [])}
        assert "INCOMPLETE_FRAME" in codes, codes
        assert "MISSING_CANDIDATE" in codes, codes

    # And the consequence, so it cannot be read as a tidy curiosity.
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8"))
    assert thresholds["gate_eligible"] is False
    assert "re-derived against factory/motion/o4traj.py" in         thresholds["gate_eligible_why"]


def test_zyvrax_is_scored_last_and_chose_nothing(doc, derived):
    """THE ORDERING IS THE METHOD.

    Every threshold in `derived` was fixed by the controls above before
    this function ran. Zyvrax's preferred candidate is scored here, at
    the end, and its score is recorded rather than acted on. If it
    passed, nothing here would move; if it failed, nothing here would
    move either. That is what "it chose nothing" means, and this test is
    where the claim is made checkable.
    """
    for side in ("Left", "Right"):
        problem = cf.problem_from_fixture(doc, side)
        rec = cf.recommended_configuration(doc, side)
        facts = sample_opposition_trajectory(
            pad_offsets(), doc["sides"][side]["opposition"]["palm_frame"],
            motion_from_config(problem, rec["config"], "zyvrax preferred"),
            problem.index_pinch_tip)
        verdict = evaluate(facts, derived)
        # RECORDED, NOT REQUIRED. The assertion is about the METHOD --
        # that the thresholds do not depend on this verdict -- not about
        # which way the verdict went.
        assert verdict["verdict"] in ("PASS", "FAIL", "STOP")
        assert verdict["gate_eligible"] is False, (
            "a lane may not grant gate eligibility, and certainly not by "
            "scoring the candidate")
        # And the thresholds are unchanged by having looked.
        assert derived == build_thresholds_document(doc), (
            "scoring the candidate changed the thresholds; the "
            "derivation is reading something it must not")
