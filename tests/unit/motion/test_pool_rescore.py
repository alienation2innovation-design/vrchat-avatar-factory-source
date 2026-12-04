"""The multi-axis pool, rescored under the O4 TRAJECTORY contract.

WHY THE MACHINERY LIVES IN A TEST FILE. `builds/` is gitignored, so a
driver script written there does not survive the commit; `factory/motion/
o4traj.py` and `factory/motion/cmcfixture.py` are BOTH forbidden to this
lane. This file is the lane's only owned executable path, so the
reusable half of the rescore is defined here and the sweep driver
imports it. Nothing here re-implements a gate: every verdict comes from
`o4traj.evaluate`, every configuration comes from `cmcfixture`, and the
fast path below is proved EQUAL to `o4traj.sample_opposition_trajectory`
rather than assumed to be.

THE INPUT THIS LANE WAS TOLD IT HAD, AND DOES NOT.
`docs/r14/z23-pool-rescore.md` says the pad vertex sets are "already in
place" at `docs/r14/evidence/z22-pads/pad-sets.json` and
`builds/_lead/z22-pads/probe.json`. Both files were read. They carry the
pad vertex **INDEX SETS** (`[28866, 28867, ...]`), the per-half counts
and the rest centroid GAP -- and no vertex COORDINATES at all. There is
no `"co"` anywhere in either document. `o4traj._read_pads` needs `co`
per vertex; handed an index it raises. So the literal instruction "use
them" cannot be carried out, and the brief is wrong on that point. This
is reported rather than routed around, and `test_the_pad_sets_carry_no
_coordinates` pins it so it cannot quietly stop being true.

WHAT IS DONE INSTEAD, AND WHY IT IS NOT AN APPROXIMATION OF A PAD BY A
BONE TAIL. Two facts make the missing coordinates recoverable as a
BOUND rather than as a guess:

  1. Every gated trajectory fact except `endpoint_surface_gap_mm` is a
     function of the pad CENTROID alone. `o4traj` defines the trajectory
     point as "the arithmetic mean of the pad vertices"; the pad is
     rigid, so mean(R v + t) = R mean(v) + t EXACTLY. A one-point pad
     placed at the true centroid returns bit-for-bit the same
     `across_palm_progress_mm`, `volar_excursion_mm`,
     `target_progress_mm`, `path_length_mm`, `continuity` and
     `handedness` as all 102 vertices would.
  2. The centroid's POSITION is bounded by geometry that IS committed.
     `z12-thumb-flesh` authored the pad as 10 rings of 10 vertices plus
     2 cap-interior vertices -- 102, which is exactly the ThumbDistal
     count `z22-pads` measured at the 0.5 floor -- spanning 0 to 21.5142
     mm from the tip along the distal bone at radii up to 6.9624 mm.
     The centroid of any subset of those vertices lies inside that tube,
     and the tube lies inside one ball.

So the rescore is reported as a CERTIFIED INTERVAL over that ball. A row
is DECIDED when the sign is the same for every admissible centroid and
UNDECIDED otherwise, and UNDECIDED is reported as such rather than
rounded to a verdict. This is the opposite of the 59.8452 mistake: that
number was a bone-tail distance ASSERTED to be a pad gap; this is a pad
whose position is unknown and whose bound is stated.

`endpoint_surface_gap_mm` is NOT recoverable this way -- it is a
min-over-pairs, not a mean -- so it stays UNMEASURED, every row carries
`provenance_incomplete`, and NO row of the pool can return PASS today.
That is a finding, not a workaround.
"""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from factory.motion import cmcfixture as cf
from factory.motion import digit_axis as da
from factory.motion import o4traj

REPO = pathlib.Path(__file__).resolve().parents[3]
FIXTURE = (REPO / "tests" / "fixtures" / "motion"
           / "zyvrax-thumb-pinch-geometry-8.4.0.json")
PAD_SETS = REPO / "docs" / "r14" / "evidence" / "z22-pads" / "pad-sets.json"
THRESHOLDS = REPO / "factory" / "motion" / "data" / "o4_thresholds.json"

#: The candidate every number in this lane is measured on. FULL sha256,
#: quoted from docs/r14/evidence/z22-pads/pad-sets.json#/subject.
CANDIDATE_SHA256 = (
    "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")
CANDIDATE = "builds/_work/lord-beeruz/8.4.0-pc-thumb-flesh/f2-tight.blend"

#: QUOTED, not re-derived, from
#: `builds/_agents/z12-thumb-flesh/evidence/f2-tight.report.json`
#: #/sides/{side}/pad_ring_plan/rows -- identical on both sides. Each
#: row is (station from the TIP in mm, ring radius in mm, weight).
PAD_RING_ROWS = (
    (21.5142, 6.9624, 0.667149),
    (18.3428, 6.3741, 0.931432),
    (15.1714, 5.7384, 1.0),
    (12.0, 5.0398, 1.0),
    (9.5051, 4.4298, 1.0),
    (7.1192, 3.7748, 1.0),
    (4.9466, 3.0858, 1.0),
    (3.0823, 2.3749, 1.0),
    (1.6077, 1.6565, 1.0),
    (0.5873, 0.9486, 1.0),
)
PAD_RIM_SIZE = 10
PAD_CAP_INTERIOR_VERTICES = 2
#: What `z22-pads` measured on {side}ThumbDistal at the 0.5 floor.
PAD_VERTICES_AT_FLOOR = 102

#: The sample count the contract defaults to. Not re-chosen here.
SAMPLES = o4traj.DEFAULT_SAMPLES

#: The Unity ceilings, QUOTED from
#: docs/r14/evidence/z20-thumb-dof/thumb-dof-census.json
#: #/item_2_ranges_the_fixture_could_not_get. Asymmetric on purpose.
MUSCLE_RANGE_DEG = {
    "Thumb Spread": (-25.0, 25.0),
    "Thumb 1 Stretched": (-20.0, 20.0),
    "Thumb 2 Stretched": (-40.0, 35.0),
    "Thumb 3 Stretched": (-40.0, 35.0),
}


# ---------------------------------------------------------------------
# The pad enclosure
# ---------------------------------------------------------------------

def pad_enclosure(doc: dict, side: str) -> dict:
    """A ball, in palm millimetres, guaranteed to contain the pad centroid.

    The ball is centred on the ThumbDistal bone axis at the midpoint of
    the authored pad's axial span and has the radius that reaches the
    farthest authored pad vertex. Every one of the 102 vertices
    `z22-pads` counted lies inside it, so their mean does too -- a mean
    of points in a ball is in that ball, because a ball is convex.

    `nominal_palm_mm` is where the centroid sits IF the rings are
    regular and the two cap vertices sit at the tip: the count-weighted
    mean station, on the axis. It is reported as an ASSUMPTION and never
    as the measurement. Only the ball is load-bearing.
    """
    rows = doc["sides"][side]["rest_chain_palm_mm"]["Thumb"]
    distal = rows[-1]
    head = (float(distal["head_palm"]["F"]), float(distal["head_palm"]["S"]),
            float(distal["head_palm"]["N"]))
    tip = (float(distal["tail_palm"]["F"]), float(distal["tail_palm"]["S"]),
           float(distal["tail_palm"]["N"]))
    toward_head = da.unit(da.sub(head, tip))

    stations = [row[0] for row in PAD_RING_ROWS]
    radii = [row[1] for row in PAD_RING_ROWS]
    # The cap-interior vertices sit at the tip end, so the span starts
    # at station 0 rather than at the first ring.
    s_lo, s_hi = 0.0, max(stations)
    r_max = max(radii)
    s_mid = 0.5 * (s_lo + s_hi)
    half_span = 0.5 * (s_hi - s_lo)
    # Rounded UP, never down: a radius rounded to the nearest micron can
    # land a micron inside the vertex it is supposed to enclose, and a
    # bound that is not a bound is worse than no bound.
    radius = math.ceil(
        math.sqrt(half_span * half_span + r_max * r_max) * 1e6) / 1e6
    centre = da.add(tip, da.scale(toward_head, s_mid))

    total = PAD_RIM_SIZE * len(PAD_RING_ROWS) + PAD_CAP_INTERIOR_VERTICES
    nominal_station = sum(stations) * PAD_RIM_SIZE / float(total)
    nominal = da.add(tip, da.scale(toward_head, nominal_station))
    return {
        "side": side,
        "bone": f"{side}ThumbDistal",
        "centre_palm_mm": [float(x) for x in centre],
        "radius_mm": radius,
        "nominal_palm_mm": [float(x) for x in nominal],
        "nominal_station_from_tip_mm": round(nominal_station, 6),
        "nominal_is": ("an ASSUMPTION -- regular rings, cap vertices at "
                       "the tip -- carried so a reader can see where in "
                       "the ball the centroid probably is. No verdict "
                       "rests on it."),
        "axial_span_from_tip_mm": [s_lo, s_hi],
        "max_ring_radius_mm": r_max,
        "encloses": (f"all {total} authored ThumbDistal pad vertices, "
                     f"which is the {PAD_VERTICES_AT_FLOOR} z22-pads "
                     "counted at the 0.5 weight floor"),
        "why_a_ball": ("a ball is convex, so it contains the mean of any "
                       "subset of the vertices it contains -- including "
                       "the 51-vertex facing half, so the interval below "
                       "covers that reading of `pads` too"),
        "provenance": ("pad ring plan QUOTED from builds/_agents/"
                       "z12-thumb-flesh/evidence/f2-tight.report.json "
                       "#/sides/{side}/pad_ring_plan; bone from "
                       "tests/fixtures/motion/"
                       "zyvrax-thumb-pinch-geometry-8.4.0.json"),
    }


# ---------------------------------------------------------------------
# One configuration -> the ThumbDistal rigid frames -> an o4traj motion
# ---------------------------------------------------------------------

def distal_transforms(problem, config, samples: int = SAMPLES):
    """[(t, R, translation)] carrying a REST pad point to its posed place.

    The pad rides `{side}ThumbDistal`, whose head is `p2` and whose
    orientation is the CMC * MCP * IP product, so the pad's rigid frame
    at pose fraction f is

        v -> p2(f) + R(f) . (v - p2(0))

    `R` is row-major here, the convention `cmcfixture.mat_vec` uses.
    `frac` ramps every hinge together, which is exactly what
    `cmcfixture.pose_thumb` and `cmcfixture.score` sample, so this is the
    same trajectory the pool was scored on -- read at the pad instead of
    at the tail.
    """
    chain = problem.thumb
    p0 = chain.root
    p2_rest = cf._add(cf._add(p0, chain.segments[0]), chain.segments[1])
    out = []
    for i in range(samples):
        f = 0.0 if samples == 1 else i / float(samples - 1)
        rc = config.cmc_matrix(f)
        rm = cf.mat_mul(rc, config.mcp.matrix(f))
        ri = cf.mat_mul(rm, config.ip.matrix(f))
        p1 = cf._add(p0, cf.mat_vec(rc, chain.segments[0]))
        p2 = cf._add(p1, cf.mat_vec(rm, chain.segments[1]))
        translation = cf._sub(p2, cf.mat_vec(ri, p2_rest))
        out.append((f, ri, translation))
    return out


def path_motion(config, transforms, name: str | None = None) -> dict:
    """An `o4traj` PATH motion whose knots are those rigid frames.

    A `hinge` motion cannot express this: three nested rotations at
    three different pivots are not one rotation about one axis. The
    knots are handed over transposed because `digit_axis.mat_apply`
    stores a matrix as its COLUMNS while `cmcfixture.mat_vec` stores it
    as its ROWS -- `test_the_two_matrix_conventions_are_transposes`
    drives that to failure rather than trusting the reading.
    """
    return {
        "kind": "path",
        "side": config.side,
        "start_pose": "neutral",
        "end_pose": "opposition",
        "name": name or "multi-axis pool configuration",
        "source": ("factory.motion.cmcfixture search grid, ramped by "
                   "pose_thumb(frac) -- the same trajectory "
                   "cmcfixture.score samples"),
        "knots": [{"t": f,
                   "rotation": [list(row) for row in cf.mat_t(r)],
                   "translation": list(t)}
                  for f, r, t in transforms],
    }


def one_point_pads(point, side: str) -> dict:
    """A pad whose single vertex sits at `point`, declared honestly.

    The weight floor is the CONTRACT's, quoted; it is not re-chosen, and
    `o4traj` refuses anything below it.
    """
    return {
        "vertices": [{"co": [float(x) for x in point], "weight": 1.0}],
        "weight_floor": o4traj.CONTRACT_PAD_WEIGHT_FLOOR,
        "bone": f"{side}ThumbDistal",
        "space": "palm_mm",
        "unit": "mm",
    }


def palm_frame_document(doc: dict, side: str) -> dict:
    """The palm frame, expressed IN palm coordinates.

    Quantities here are already in palm millimetres, so the frame's own
    axes are the basis vectors and the origin is the origin. This is
    `cmcfixture`'s stated convention, not a new one.
    """
    return {
        "F": list(cf.PALM_F), "S": list(cf.PALM_S), "N": list(cf.PALM_N),
        "knuckle_centroid": [0.0, 0.0, 0.0],
        "palm_length_mm": float(doc["sides"][side]["palm_length_mm"]),
    }


def index_tip_palm(doc: dict, side: str):
    rows = doc["sides"][side]["rest_chain_palm_mm"]["Index"]
    tail = rows[-1]["tail_palm"]
    return (float(tail["F"]), float(tail["S"]), float(tail["N"]))


# ---------------------------------------------------------------------
# The fast path, and the interval
# ---------------------------------------------------------------------

def _posed(r, t, c):
    return (r[0][0] * c[0] + r[0][1] * c[1] + r[0][2] * c[2] + t[0],
            r[1][0] * c[0] + r[1][1] * c[1] + r[1][2] * c[2] + t[1],
            r[2][0] * c[0] + r[2][1] * c[1] + r[2][2] * c[2] + t[2])


def facts_for_point(transforms, centre, target_point) -> dict:
    """The three signed facts and the path, for a one-point pad at `centre`.

    Reproduces `o4traj.sample_opposition_trajectory` exactly for that
    input, INCLUDING its 6-decimal rounding of each trajectory point
    before the differences are taken -- which is why
    `test_the_fast_path_is_o4traj` can assert equality rather than
    closeness.
    """
    points = []
    for _f, r, t in transforms:
        p = _posed(r, t, centre)
        points.append((round(p[0], 6), round(p[1], 6), round(p[2], 6)))
    start, end = points[0], points[-1]
    across_sign = -1.0 if start[1] > 0.0 else 1.0
    across_hat = (0.0, across_sign, 0.0)
    steps = [da.length(da.sub(points[i + 1], points[i]))
             for i in range(len(points) - 1)]
    path_length = sum(steps)
    return {
        "across_palm_progress_mm": round(
            da.dot(da.sub(end, start), across_hat), 6),
        "volar_excursion_mm": round(
            max(p[2] - start[2] for p in points), 6),
        "target_progress_mm": round(
            da.length(da.sub(target_point, start))
            - da.length(da.sub(target_point, end)), 6),
        "path_length_mm": round(path_length, 6),
        "max_step_mm": round(max(steps), 6) if steps else None,
        "across_sign": across_sign,
        "volar_at_neutral_mm": round(start[2], 6),
        "volar_at_end_mm": round(end[2], 6),
    }


def interval_census(transforms, centre, radius, target_point) -> dict:
    """Certified bounds on the three signed facts over the whole ball.

    Each fact is either linear in the pad centroid or 2-Lipschitz in it,
    so a bound is arithmetic rather than a sample:

      volar_i(c)  = ((R_i - I) c + t_i) . N       -- linear; the extreme
                    over a ball is +/- radius * |(R_i - I)^T N|
      across(c)   = ((R_N - I) c + t_N) . across  -- linear, same form
      target(c)   = |T - c| - |T - R_N c - t_N|   -- moving c by d moves
                    each term by at most |d|, so by at most 2*radius

    `volar_excursion` is a MAX over samples, and sample 0 is the
    identity, so it is never negative: the question the brief asks --
    "does the pool produce a POSITIVE volar excursion at all" -- is
    whether any sample rises above the neutral pad, and the bound below
    answers it for every admissible centroid at once.
    """
    n_hat = (0.0, 0.0, 1.0)
    volar_lo = -math.inf
    volar_hi = -math.inf
    for _f, r, t in transforms:
        v = _posed(r, t, centre)[2] - centre[2]
        g = (r[2][0], r[2][1], r[2][2] - 1.0)
        slack = radius * da.length(g)
        volar_lo = max(volar_lo, v - slack)
        volar_hi = max(volar_hi, v + slack)

    _f, r_end, t_end = transforms[-1]
    across_sign = -1.0 if centre[1] > 0.0 else 1.0
    across_hat = (0.0, across_sign, 0.0)
    end = _posed(r_end, t_end, centre)
    across = da.dot(da.sub(end, centre), across_hat)
    g = (-across_sign * r_end[1][0],
         -across_sign * (r_end[1][1] - 1.0),
         -across_sign * r_end[1][2])
    across_slack = radius * da.length(g)

    target = (da.length(da.sub(target_point, centre))
              - da.length(da.sub(target_point, end)))
    return {
        "volar_excursion_mm": [volar_lo, volar_hi],
        "across_palm_progress_mm": [across - across_slack,
                                    across + across_slack],
        "target_progress_mm": [target - 2.0 * radius, target + 2.0 * radius],
        "across_hat": list(across_hat),
        "n_hat": list(n_hat),
    }


def sign_verdict(interval, zero=o4traj.ZERO_MM) -> str:
    """POSITIVE / NOT_POSITIVE / UNDECIDED for one certified interval."""
    lo, hi = interval
    if lo > zero:
        return "POSITIVE"
    if hi <= zero:
        return "NOT_POSITIVE"
    return "UNDECIDED"


# ---------------------------------------------------------------------
# HumanLimit expansion -- an INTERVAL, because two things are unsettled
# ---------------------------------------------------------------------

def expansion_interval_deg(config) -> dict:
    """How far past Unity's default muscle ranges a configuration reaches.

    TWO THINGS ARE NOT ESTABLISHED and Gary's ruling forbids enshrining
    either as exact:

      * WHICH muscle carries the CMC rotation. `LeftThumbProximal`
        carries TWO driven DOFs -- Thumb Spread (+/-25) and Thumb 1
        Stretched (+/-20) -- so a single CMC magnitude is charged
        against a range that is one of two numbers. Both are reported.
      * THE SIGN. Thumb 2 and Thumb 3 Stretched are asymmetric,
        [-40, +35], so which end applies depends on a sign convention
        this repository has not measured. Both ends are reported.

    So each joint contributes an INTERVAL and the total is the sum of
    the ends. A single "over_by_deg" number would be a claim nobody has
    the evidence to make.
    """
    def band(mag, lo_limit, hi_limit):
        return (max(0.0, mag - max(lo_limit, hi_limit)),
                max(0.0, mag - min(lo_limit, hi_limit)))

    cmc_mag = sum(abs(h.angle_deg) for h in config.cmc)
    cmc = band(cmc_mag, abs(MUSCLE_RANGE_DEG["Thumb Spread"][0]),
               abs(MUSCLE_RANGE_DEG["Thumb 1 Stretched"][0]))
    mcp = band(abs(config.mcp.angle_deg),
               abs(MUSCLE_RANGE_DEG["Thumb 2 Stretched"][0]),
               abs(MUSCLE_RANGE_DEG["Thumb 2 Stretched"][1]))
    ip = band(abs(config.ip.angle_deg),
              abs(MUSCLE_RANGE_DEG["Thumb 3 Stretched"][0]),
              abs(MUSCLE_RANGE_DEG["Thumb 3 Stretched"][1]))
    return {
        "cmc_deg": round(cmc_mag, 6),
        "mcp_deg": round(abs(config.mcp.angle_deg), 6),
        "ip_deg": round(abs(config.ip.angle_deg), 6),
        "cmc_overage_deg": [round(cmc[0], 6), round(cmc[1], 6)],
        "mcp_overage_deg": [round(mcp[0], 6), round(mcp[1], 6)],
        "ip_overage_deg": [round(ip[0], 6), round(ip[1], 6)],
        "total_overage_deg": [round(cmc[0] + mcp[0] + ip[0], 6),
                              round(cmc[1] + mcp[1] + ip[1], 6)],
        "unsettled": [
            "which of Thumb Spread and Thumb 1 Stretched carries the CMC "
            "rotation, and whether a single CMC magnitude may be charged "
            "to ONE muscle at all when the joint carries two",
            "the sign convention that picks an end of the asymmetric "
            "[-40, +35] MCP and IP ranges",
        ],
    }


# =====================================================================
# Tests
# =====================================================================

@pytest.fixture(scope="module")
def doc():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_the_pad_sets_carry_no_coordinates():
    """The brief's central premise, driven to failure.

    `docs/r14/z23-pool-rescore.md` says the pads are in place and are
    the input the rescore was blocked on. They are not: the delivered
    document carries vertex INDICES, and `o4traj` cannot read one.
    """
    pads = json.loads(PAD_SETS.read_text(encoding="utf-8"))
    left = pads["sides"]["Left"]
    assert set(left["thumb_half_counts"]) == {"minus_n", "plus_n"}
    assert left["thumb_half_counts"]["minus_n"] == 51
    assert '"co"' not in PAD_SETS.read_text(encoding="utf-8")
    # REPAIRED AT INTEGRATION. This read a hardcoded absolute path
    # that had lost characters, so it named a file that could not
    # exist and the assertion inside `if probe.exists()` had never
    # once run. A check that cannot fire is not a check.
    probe = REPO / "builds" / "_lead" / "z22-pads" / "probe.json"
    if probe.exists():
        assert '"co"' not in probe.read_text(encoding="utf-8")

    stops = o4traj._Stops()
    with pytest.raises(TypeError):
        o4traj._read_pads({"vertices": [28866, 28867],
                           "weight_floor": 0.5}, stops)


def test_an_absent_threshold_file_is_stop_and_never_a_pass(doc):
    """Step 2 of the brief is BLOCKED, and blocked is not failed.

    `evaluate` is called with no thresholds, which is what makes the
    directional half readable on its own, and it must never return
    PASS on that account.

    AMENDED AT INTEGRATION. This asserted `not THRESHOLDS.exists()`,
    true at this lane's base because `z22-o4-calibration` had not
    landed. It has landed now, and that assertion was scaffolding
    rather than the claim: the claim is the four assertions below,
    and they hold whether the file is present or absent. The STOP
    path is exercised by passing `None` explicitly, which is what
    this test was always really about.
    """
    problem = cf.problem_from_fixture(doc, "Left")
    enclosure = pad_enclosure(doc, "Left")
    config = cf.recommended_configuration(doc, "Left")["config"]
    transforms = distal_transforms(problem, config)
    facts = o4traj.sample_opposition_trajectory(
        one_point_pads(enclosure["centre_palm_mm"], "Left"),
        palm_frame_document(doc, "Left"),
        path_motion(config, transforms),
        {"point": list(index_tip_palm(doc, "Left")),
         "space": "palm_mm", "unit": "mm"},
        samples=SAMPLES,
        provenance={"candidate": CANDIDATE_SHA256})
    verdict = o4traj.evaluate(facts, None)
    assert verdict["verdict"] != o4traj.PASS
    assert verdict["gate_eligible"] is False
    assert verdict["authority"] == "ADVISORY_NOT_GATE_ELIGIBLE"


def test_the_two_matrix_conventions_are_transposes(doc):
    """`cmcfixture` stores rows, `digit_axis` stores columns.

    A silent disagreement here would rotate every pad the wrong way and
    still produce plausible millimetres, so it is measured.
    """
    m = cf.rotation_matrix((0.3, -0.5, 0.81), 37.0)
    v = (11.0, -4.0, 7.5)
    assert cf.mat_vec(m, v) == pytest.approx(
        da.mat_apply(cf.mat_t(m), v), abs=1e-12)


def test_the_pad_enclosure_contains_every_authored_ring_vertex(doc):
    """A ball that missed one vertex would not bound the centroid."""
    for side in ("Left", "Right"):
        enc = pad_enclosure(doc, side)
        rows = doc["sides"][side]["rest_chain_palm_mm"]["Thumb"][-1]
        tip = (rows["tail_palm"]["F"], rows["tail_palm"]["S"],
               rows["tail_palm"]["N"])
        head = (rows["head_palm"]["F"], rows["head_palm"]["S"],
                rows["head_palm"]["N"])
        axis = da.unit(da.sub(head, tip))
        # any perpendicular pair
        helper = (1.0, 0.0, 0.0) if abs(axis[0]) < 0.9 else (0.0, 1.0, 0.0)
        e1 = da.unit(da.cross(axis, helper))
        e2 = da.unit(da.cross(axis, e1))
        centre = enc["centre_palm_mm"]
        worst = 0.0
        for station, radius, _w in PAD_RING_ROWS:
            base = da.add(tip, da.scale(axis, station))
            for k in range(PAD_RIM_SIZE):
                a = 2.0 * math.pi * k / PAD_RIM_SIZE
                v = da.add(base, da.add(da.scale(e1, radius * math.cos(a)),
                                        da.scale(e2, radius * math.sin(a))))
                worst = max(worst, da.length(da.sub(v, centre)))
        # the two cap-interior vertices, at the tip
        worst = max(worst, da.length(da.sub(tip, centre)))
        assert worst <= enc["radius_mm"] + 1e-9, side
        assert (PAD_RIM_SIZE * len(PAD_RING_ROWS) + PAD_CAP_INTERIOR_VERTICES
                == PAD_VERTICES_AT_FLOOR)


def test_the_fast_path_is_o4traj(doc):
    """`facts_for_point` is EQUAL to the module, not merely close.

    Run over a deterministic stride of the real pool so the equality is
    tested on configurations the sweep actually visits, not on one
    convenient pose.
    """
    side = "Left"
    problem = cf.problem_from_fixture(doc, side)
    enc = pad_enclosure(doc, side)
    centre = tuple(enc["centre_palm_mm"])
    target = index_tip_palm(doc, side)
    frame = palm_frame_document(doc, side)
    checked = 0
    for n, config in enumerate(_pool(doc, side, limit=4000)):
        if n % 500:
            continue
        transforms = distal_transforms(problem, config)
        fast = facts_for_point(transforms, centre, target)
        facts = o4traj.sample_opposition_trajectory(
            one_point_pads(centre, side), frame,
            path_motion(config, transforms),
            {"point": list(target), "space": "palm_mm", "unit": "mm"},
            samples=SAMPLES, provenance={"candidate": CANDIDATE_SHA256})
        for key in ("across_palm_progress_mm", "volar_excursion_mm",
                    "target_progress_mm", "path_length_mm"):
            assert fast[key] == facts[key], (key, n)
        assert facts["continuity"]["max_step_mm"] == fast["max_step_mm"]
        assert facts["pad_population"] == 1
        checked += 1
    assert checked >= 8


def test_the_interval_brackets_the_facts_it_bounds(doc):
    """Driven to failure: sample the ball and require containment.

    A bound that is not a bound is worse than no bound, so this walks
    real centroids over the enclosure -- including its surface -- and
    asserts every measured fact lands inside the certified interval.
    """
    side = "Left"
    problem = cf.problem_from_fixture(doc, side)
    enc = pad_enclosure(doc, side)
    centre = tuple(enc["centre_palm_mm"])
    radius = enc["radius_mm"]
    target = index_tip_palm(doc, side)
    probes = [centre]
    for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
        for s in (radius, -radius, 0.5 * radius, -0.5 * radius):
            probes.append(da.add(centre, da.scale(axis, s)))
    probes.append(tuple(enc["nominal_palm_mm"]))
    for n, config in enumerate(_pool(doc, side, limit=1500)):
        if n % 300:
            continue
        transforms = distal_transforms(problem, config)
        iv = interval_census(transforms, centre, radius, target)
        for probe in probes:
            got = facts_for_point(transforms, probe, target)
            for key in ("volar_excursion_mm", "across_palm_progress_mm",
                        "target_progress_mm"):
                lo, hi = iv[key]
                assert lo - 1e-6 <= got[key] <= hi + 1e-6, (key, n, probe)


def test_a_missing_pad_stops_and_a_low_floor_is_refused(doc):
    """The negative controls the contract already owns, still refusing."""
    side = "Left"
    problem = cf.problem_from_fixture(doc, side)
    config = cf.recommended_configuration(doc, side)["config"]
    transforms = distal_transforms(problem, config)
    frame = palm_frame_document(doc, side)
    target = {"point": list(index_tip_palm(doc, side)),
              "space": "palm_mm", "unit": "mm"}
    motion = path_motion(config, transforms)

    empty = o4traj.sample_opposition_trajectory(
        {"vertices": [], "weight_floor": 0.5, "space": "palm_mm",
         "unit": "mm"}, frame, motion, target, samples=SAMPLES,
        provenance={"candidate": CANDIDATE_SHA256})
    assert any(r["code"] == "EMPTY_PAD" for r in empty["stop_reasons"])
    assert o4traj.evaluate(empty, None)["verdict"] == o4traj.STOP

    enc = pad_enclosure(doc, side)
    low = dict(one_point_pads(enc["centre_palm_mm"], side))
    low["weight_floor"] = 0.05
    facts = o4traj.sample_opposition_trajectory(
        low, frame, motion, target, samples=SAMPLES,
        provenance={"candidate": CANDIDATE_SHA256})
    assert any(r["code"] == "WEIGHT_FLOOR_BELOW_CONTRACT"
               for r in facts["stop_reasons"])


def test_no_row_can_pass_while_the_opposing_surface_is_missing(doc):
    """The structural ceiling on this whole lane, stated as a test.

    `endpoint_surface_gap_mm` is a min over PAIRS of vertices, so unlike
    every other fact it is not recoverable from a centroid. Without the
    IndexDistal pad coordinates it is UNMEASURED, and UNMEASURED never
    passes -- so the best any row of the pool can reach today is STOP.
    """
    side = "Left"
    problem = cf.problem_from_fixture(doc, side)
    enc = pad_enclosure(doc, side)
    config = cf.recommended_configuration(doc, side)["config"]
    transforms = distal_transforms(problem, config)
    facts = o4traj.sample_opposition_trajectory(
        one_point_pads(enc["centre_palm_mm"], side),
        palm_frame_document(doc, side),
        path_motion(config, transforms),
        {"point": list(index_tip_palm(doc, side)),
         "space": "palm_mm", "unit": "mm"},
        samples=SAMPLES, provenance={"candidate": CANDIDATE_SHA256})
    assert facts["endpoint_surface_gap_mm"] is None
    verdict = o4traj.evaluate(facts, None)
    assert "endpoint_surface_gap_mm" in verdict["provenance_incomplete"]
    assert verdict["verdict"] in (o4traj.FAIL, o4traj.STOP)


def test_the_thumb_starts_on_the_little_side_and_the_across_axis_agrees(doc):
    """The geometry the brief warned about, measured here.

    The pad centroid sits at POSITIVE S on the Left hand while the Index
    target sits at negative S, so `o4traj`'s across-palm axis -- derived
    from the pad's own coordinate, not from the target -- points toward
    the index. Condition 1 and condition 3 can still disagree; they are
    just not disagreeing about which way is across.
    """
    for side, index_sign in (("Left", -1.0), ("Right", 1.0)):
        enc = pad_enclosure(doc, side)
        centre = enc["centre_palm_mm"]
        target = index_tip_palm(doc, side)
        assert math.copysign(1.0, target[1]) == index_sign
        assert math.copysign(1.0, centre[1]) == -index_sign
        # the whole ball stays on the thumb's own side
        assert abs(centre[1]) > enc["radius_mm"]


def test_the_single_hinge_family_is_1561_and_does_not_transfer():
    """The rerun's grid, and the standing that stops a proof crossing."""
    rotations = o4traj.single_hinge_family_rotations()
    assert len(rotations) == 1561
    assert o4traj.SINGLE_HINGE_RERUN["transfers_to_this_contract"] is False
    historical = o4traj.SINGLE_HINGE_RERUN["historical_result"]
    assert historical["rotations_passing_both"] == 0
    assert historical["contract_version"] == "af-opposition-contract/1"


def test_the_expansion_is_an_interval_and_never_one_number(doc):
    """Gary: do not enshrine the earlier simplified overage table."""
    config = cf.recommended_configuration(doc, "Left")["config"]
    row = expansion_interval_deg(config)
    lo, hi = row["cmc_overage_deg"]
    assert lo < hi, "the CMC carrier is unsettled, so its overage is a band"
    assert row["total_overage_deg"][0] <= row["total_overage_deg"][1]
    assert len(row["unsettled"]) == 2


def test_the_45_is_never_compared_against():
    """Preserved from the contract: 45 is a witness, not a bound."""
    standing = o4traj.CONTRACT_STANDINGS["the_45_degree_lower_bound"]
    assert standing["standing"] == "SUPERSEDED_SEMANTICS"
    assert standing["not_preserved"] is True
    assert standing["not_flipped_into_an_upper_bound"] is True
    assert standing["recorded_value_deg"] == 45.0
    # And the module holds no threshold of its own to compare against:
    # every "is that enough?" is answered from the calibration lane's
    # document, which is why an absent document is STOP and not a pass.
    assert o4traj._threshold(None, "volar_excursion_mm", {})[0] is None
    assert o4traj._threshold({}, "across_palm_progress_mm", {})[0] is None


# ---------------------------------------------------------------------
# The pool, enumerated the way `cmcfixture.search` scans it
# ---------------------------------------------------------------------

def _pool(doc, side, direction_step_deg=4.0, axis_step_deg=5.0,
          pad_target_mm=2.0, limit=None):
    """Yield each configuration `cmcfixture.search` reaches.

    Structurally the same scan -- same grid, same `cmc_hinge_for`, same
    `solve_mcp_ip` -- but yielding instead of counting, because `search`
    keeps only its best row and a rescore needs all of them.
    `test_the_enumeration_reproduces_the_published_pool` measures that
    it reproduces 40,608 and 41,328 exactly.
    """
    problem = cf.problem_from_fixture(doc, side)
    stop_short = cf.PAD_ALLOWANCE_MM[side] + float(pad_target_mm)
    rest_dir = cf._unit(problem.thumb.segments[0])
    n_theta = int(round(180.0 / direction_step_deg))
    n_phi = int(round(360.0 / direction_step_deg))
    n_psi = int(round(180.0 / axis_step_deg))
    n = 0
    for i in range(n_theta + 1):
        theta = math.radians(i * direction_step_deg)
        for j in range(n_phi):
            phi = math.radians(j * direction_step_deg)
            u0 = (math.sin(theta) * math.cos(phi),
                  math.sin(theta) * math.sin(phi), math.cos(theta))
            d = cf._sub(u0, rest_dir)
            if cf._norm(d) <= 1.0e-9:
                continue
            d = cf._unit(d)
            helper = (cf.PALM_N if abs(cf._dot(d, cf.PALM_N)) < 0.9
                      else cf.PALM_F)
            e1 = cf._unit(cf._cross(d, helper))
            e2 = cf._unit(cf._cross(d, e1))
            for k in range(n_psi):
                psi = math.radians(k * axis_step_deg)
                axis = cf._unit(cf._add(cf._scale(e1, math.cos(psi)),
                                        cf._scale(e2, math.sin(psi))))
                hinge = cf.cmc_hinge_for(problem, u0, axis)
                if hinge is None:
                    continue
                for config in cf.solve_mcp_ip(problem, (hinge,), stop_short):
                    n += 1
                    yield config
                    if limit is not None and n >= limit:
                        return


def test_the_enumeration_reproduces_the_published_pool(doc):
    """40,608 Left and 41,328 Right, or the rescore is of another pool.

    Counted here without scoring, which is the cheap half of
    `cmcfixture.search`: the feasible counts 39,634 and 40,307 are
    measured in the sweep driver and recorded in
    docs/r14/ZYVRAX-POOL-RESCORE.md, because scoring the whole grid
    twice inside the unit suite would buy nothing this does not.
    """
    assert sum(1 for _ in _pool(doc, "Left")) == 40608
    assert sum(1 for _ in _pool(doc, "Right")) == 41328


# ---------------------------------------------------------------------
# The seam between the two z22 lanes, measured rather than read
# ---------------------------------------------------------------------

#: The SHAPE of `z22-o4-calibration`'s pre-registered document AT
#: VERSION 0.1.0-prereg, quoted key-for-key from
#: `factory/motion/data/o4_thresholds.json` as it stood on
#: `agents/z22-o4-calibration` at 449341f, sha256
#: ff5889bfb045ba371895b7225d10b6f1467e9149887658a5eb276ebff5206d56.
#: The VALUES are placeholders -- only the names are under test, because
#: the names are what `o4traj._threshold` looks a threshold up by.
#:
#: THIS IS A HISTORICAL RECORD AND IS DELIBERATELY NOT UPDATED. The live
#: document has since moved to 0.1.1-prereg, where `step_ratio_max` IS
#: registered in `raw_mm` by the lane's own unchanged derivation. Keeping
#: the old shape frozen is what lets the test below show BOTH facts: that
#: this shape could never answer condition 4, and that the live one now
#: can. Defects 2 and 3 -- the unreachable `normalized` half and the
#: `scale.basis` mismatch -- are untouched and still true of both.
CALIBRATION_DOCUMENT_SHAPE = {
    "schema": "af-o4-thresholds/1",
    "version": "0.1.0-prereg",
    "gate_eligible": False,
    "raw_mm": {
        "_note": "raw millimetres are Zyvrax millimetres",
        "across_palm_progress_mm": 11.11251425945873,
        "max_step_mm": 30.522520946823516,
        "target_progress_mm": 8.742160328267694,
        "volar_excursion_mm": 7.5878814488816895,
    },
    "normalized": {
        "across_palm_progress_over_scale": 0.1030144413903079,
        "handedness_chirality_min": 0.0,
        "max_step_over_scale": 0.28294770847962425,
        "target_progress_over_scale": 0.08104095452516183,
        "tortuosity_max": None,
        "volar_excursion_over_scale": 0.07034064033952481,
    },
    "scale": {"basis": "pad_start_to_target_mm", "value_mm": 107.87336328267708},
}


def _scales_o4traj_emits(doc, side):
    """Exactly the `anatomical_scales_mm` block a real run carries."""
    problem = cf.problem_from_fixture(doc, side)
    enc = pad_enclosure(doc, side)
    config = cf.recommended_configuration(doc, side)["config"]
    facts = o4traj.sample_opposition_trajectory(
        one_point_pads(enc["centre_palm_mm"], side),
        palm_frame_document(doc, side),
        path_motion(config, distal_transforms(problem, config)),
        {"point": list(index_tip_palm(doc, side)),
         "space": "palm_mm", "unit": "mm"},
        samples=SAMPLES, provenance={"candidate": CANDIDATE_SHA256})
    return facts


def test_the_normalized_half_of_the_thresholds_is_unreachable(doc):
    """The block the calibration lane called "the one that travels".

    `o4traj._threshold` looks a threshold up by the FACT'S OWN NAME, in
    `raw_mm` first and then in `normalized`. The pre-registered document
    names its normalized entries `*_over_scale`, so none of them is
    reachable -- and even under the bare names it would still fail,
    because `scale.basis` is `pad_start_to_target_mm` while the scale
    `o4traj` emits for the same quantity is `pad_to_target_at_neutral_mm`.

    Measured, not read off two documents side by side. With `raw_mm`
    emptied, EVERY key resolves to None: only the Zyvrax millimetres are
    in force, and the generalisable half of the ruling is not.
    """
    facts = _scales_o4traj_emits(doc, "Left")
    scales = sorted(k for k in facts["anatomical_scales_mm"] if k != "why")
    assert "pad_to_target_at_neutral_mm" in scales
    assert CALIBRATION_DOCUMENT_SHAPE["scale"]["basis"] not in scales

    without_raw = dict(CALIBRATION_DOCUMENT_SHAPE, raw_mm={})
    for key in ("across_palm_progress_mm", "volar_excursion_mm",
                "target_progress_mm", "step_ratio_max"):
        value, why = o4traj._threshold(without_raw, key, facts)
        assert value is None, (key, why)

    # And with raw_mm present, three of the four resolve and the fourth
    # does not: the lane calibrated `max_step_mm`, a LENGTH, while the
    # continuity condition asks for `step_ratio_max`, a dimensionless
    # ratio of steps. They are not the same quantity under two names.
    keys = ("across_palm_progress_mm", "volar_excursion_mm",
            "target_progress_mm", "step_ratio_max")
    resolved = {key: o4traj._threshold(CALIBRATION_DOCUMENT_SHAPE, key,
                                       facts)[0]
                for key in keys}
    assert resolved["step_ratio_max"] is None
    assert all(resolved[k] is not None for k in resolved
               if k != "step_ratio_max")

    # THE LIVE DOCUMENT HAS MOVED, AND THIS TEST MUST NOT GO ON
    # DESCRIBING A CLOSED DEFECT AS CURRENT. `step_ratio_max` is now
    # registered in `raw_mm` at 0.1.1-prereg by the lane's own
    # pre-registered rule, so condition 4 has a threshold to read.
    live = json.loads(
        (REPO / "factory" / "motion" / "data"
         / "o4_thresholds.json").read_bytes())
    assert live["version"] == "0.1.1-prereg"
    assert live["gate_eligible"] is False
    live_resolved = {key: o4traj._threshold(live, key, facts)[0]
                     for key in keys}
    assert all(value is not None for value in live_resolved.values())
    # ... while the normalized half is STILL unreachable on the live
    # document too. Registering one key repaired one seam, not three.
    assert live["scale"]["basis"] not in scales
    for key in keys:
        value, _why = o4traj._threshold(dict(live, raw_mm={}), key, facts)
        assert value is None, key


def test_the_published_zyvrax_trajectory_numbers_used_a_bone_tail(doc):
    """Where `volar_excursion_mm = 0.0` on this rig actually came from.

    `docs/r14/ZYVRAX-O4-TRAJECTORY.md` section 3 tables the Zyvrax
    result. Its fixture places the pad AT `LeftThumbDistal.tail` --
    `tests/unit/motion/test_o4_trajectory.py` says so in the comment on
    that line, and its `_cloud` helper is documented as "a symmetric pad
    around the tip, so the centroid IS the tip". So the published
    numbers are measured on a bone tail wearing a pad's name, which is
    the substitution this campaign lost a night to at 59.8452.

    THE PUBLISHED VERDICT IS NOT DISTURBED BY THIS: the rerun below
    reproduces `volar_excursion_mm = 0.0` for the single-hinge family
    from the pad ENCLOSURE as well. What the substitution costs is the
    RIGHT to state the number without a bound, and this lane states one.
    """
    rows = doc["sides"]["Left"]["rest_chain_palm_mm"]["Thumb"]
    tail = rows[-1]["tail_palm"]
    tail_point = (tail["F"], tail["S"], tail["N"])
    assert tail_point == (44.637, 68.113, 59.351)
    enc = pad_enclosure(doc, "Left")
    gap = da.length(da.sub(tail_point, tuple(enc["centre_palm_mm"])))
    # The tail is a real point of the bone, so it is inside the pad's
    # own enclosure -- it is not a wild value. It is simply not the
    # centroid, and the distance between them is the size of the claim
    # that was being made without evidence.
    assert gap <= enc["radius_mm"]
    assert gap > 5.0


# ---------------------------------------------------------------------
# The single-hinge family, and the chirality of its GRID
# ---------------------------------------------------------------------

def single_hinge_row(doc, side, replacement_deg, drive_deg):
    """One row of the 1561 family, measured through `o4traj`.

    THE PAD RIDES THE THUMB. `z15-hinge-writer`'s family rigidly
    re-places the whole digit about its own root, so the pad enclosure
    is re-placed by the same rotation -- which is what
    `thumbsolve.reoriented` does to the segments. A rerun that left the
    pad where it was would be measuring a thumb that had been moved
    against a pad that had not.
    """
    from factory.motion import thumbsolve as ts

    problem = cf.problem_from_fixture(doc, side)
    enc = pad_enclosure(doc, side)
    rows = doc["sides"][side]["rest_chain_palm_mm"]
    pivot = cf._pt(rows["Thumb"][0]["head_palm"])
    toward = cf._unit(cf._sub(cf._pt(rows["Index"][-1]["tail_palm"]), pivot))
    _deg, motion = next(iter(o4traj.single_hinge_family_motions(
        pivot, problem.contract_hinge, drive_deg, side,
        rotations=[replacement_deg], about_palm=toward)))
    placed = cf._add(pivot, ts.rodrigues(toward, replacement_deg)(
        cf._sub(tuple(enc["centre_palm_mm"]), pivot)))
    return o4traj.sample_opposition_trajectory(
        one_point_pads(placed, side), palm_frame_document(doc, side), motion,
        {"point": list(index_tip_palm(doc, side)),
         "space": "palm_mm", "unit": "mm"},
        samples=SAMPLES, provenance={"candidate": CANDIDATE_SHA256})


def test_the_two_hands_are_exact_mirrors_at_mirrored_replacements(doc):
    """The bilateral control, verified by WHERE THE PAD TRAVELS.

    A reflection through the palm's F-N plane is orientation-REVERSING,
    so it carries a rotation about `a` by `t` to a rotation about
    `reflect_S(a)` by `-t`. Both the elected hinge and the re-placement
    axis are read off each side's own bones, and the algebra works out
    to: Right at re-placement `d` is Left at re-placement `360 - d`.

    Measured rather than asserted, and measured on the FACTS -- not on
    the signs of any vector. Nothing here mirrors a component of the
    other hand; the two sides are computed independently and then
    compared.
    """
    for replacement in (0.0, 30.0, 60.0, 90.0, 124.0, 180.0, 236.0, 300.0):
        left = single_hinge_row(doc, "Left", replacement, 85.0)
        right = single_hinge_row(doc, "Right", (360.0 - replacement) % 360.0,
                                 85.0)
        for key in ("volar_excursion_mm", "across_palm_progress_mm",
                    "target_progress_mm", "path_length_mm"):
            assert left[key] == right[key], (key, replacement)
        assert left["evidence_digest"] != right["evidence_digest"]


def test_the_1561_grid_is_not_mirror_symmetric(doc):
    """WHY A PER-SIDE COUNT FROM THIS FAMILY IS NOT COMPARABLE ACROSS HANDS.

    The family is "1 deg over the full circle, then 0.05 deg over
    60-120". Reflection maps a re-placement `d` to `360 - d`, which
    carries the dense 60-120 band onto 240-300 -- where the grid is
    coarse. So only 421 of the 1561 rotations have their own mirror in
    the grid, and the two hands sample DIFFERENT parts of the same
    trajectory family.

    This is a property of `z15-hinge-writer`'s grid, preserved verbatim
    by `single_hinge_family_rotations`, and it is why this lane's rerun
    reports Left and Right counts separately and does not difference
    them. It does not affect the historical 0-of-1561, which was zero on
    both sides.
    """
    rotations = o4traj.single_hinge_family_rotations()
    assert len(rotations) == 1561
    grid = set(round(r, 4) for r in rotations)
    mirrored = sum(1 for r in rotations if round((360.0 - r) % 360.0, 4) in grid)
    assert mirrored == 421
    assert mirrored < len(rotations)
    dense = [r for r in rotations if 60.0 <= r <= 120.0]
    assert len(dense) == 1262
    assert not [r for r in rotations if 240.0 < r < 300.0
                and abs(r - round(r)) > 1e-9]
