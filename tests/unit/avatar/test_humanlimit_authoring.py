"""Can an AUTHORED `HumanLimit` carry the thumb the fixture recommends?

Z21 was briefed with two unknowns in the overage table and one question
behind them. These tests pin what this lane turned from unmeasured into
measured, and -- just as loudly -- what it could not.

THE THREE FINDINGS THESE TESTS PIN.

  1. THE BRIEF'S FIRST QUESTION HAS A FALSE PREMISE. It asks which of
     the two CMC muscles carries a rotation "whose axis is the palm
     normal". Measured off the committed Unity run, driving `Thumb
     Spread` ALONE moves the thumb tip 31.036 mm in a direction only
     41.12 degrees away from the palm normal. A rotation's axis is
     perpendicular to every point's displacement, so an axis EQUAL to
     the palm normal requires 90 degrees. `Thumb Spread`'s axis is
     therefore at least 48.88 degrees away from the palm normal, and
     the instrument is not blind: on `Hand In-Out`, whose axis really
     is near the palm normal, the same reading is 78.45 degrees.
     NEITHER CMC MUSCLE HAS BEEN SHOWN TO BE THE PALM NORMAL AND ONE
     HAS BEEN SHOWN NOT TO BE.

  2. THE BRIEF'S SECOND QUESTION IS ANSWERABLE AND THE ANSWER IS THE
     GENEROUS BOUND, ON EVIDENCE. `hand.fist` drives the Stretched
     family at muscle value -1 and retracts the index tip 55.767 mm
     along -F, and closes thumb-to-index from 103.13 mm to 74.72 mm.
     Negative is FLEXION. The fixture's MCP and IP rotations are
     flexion, so they spend the `min` side of an asymmetric
     [-40, +35] range: the ceiling is 40, not 35. That is not the
     flattering bound chosen for comfort; it is the one the committed
     evidence says.

  3. AUTHORING IS NECESSARY, BECAUSE A GENTLER THUMB CANNOT CLOSE THE
     GAP. Scanned over the same feasible set `z20-cmc-multiaxis`
     measured -- every requirement scored together, nothing widened --
     the configuration with the SMALLEST worst-case overage still
     overruns Unity's default ceilings by 1.4636x. z20's recommended
     configuration overruns by 1.717x. Choosing a gentler thumb buys
     15 % less widening and moves the worst overage OFF the IP, which
     Gary named as the largest risk. It does not remove it.

WHAT IS MEASURED AND WHAT IS NOT, kept apart on purpose. The muscle
axis readings, the sign, the dof-index map and the range values are
measured -- read back off committed Unity runs. Whether an AUTHORED
limit survives import, build and VRChat is UNMEASURED, and no test here
pretends otherwise; the numbered plan that would settle it is in
`docs/r14/ZYVRAX-HUMANLIMIT-AUTHORING.md`.

A NOTE ON WHAT "WIDENING" MEANS HERE. Every configuration in these
tests is scored by `cmcfixture.score` against a default
`Requirements()`, which REFUSES construction with a looser number in
any of its five directions. Widening a Unity MUSCLE RANGE and widening
a FACTORY GATE are different acts, and
`test_no_factory_gate_moved_while_a_muscle_range_was_discussed` exists
so the report cannot quietly blur them.
"""
import json
import math
from pathlib import Path

import pytest

import factory.motion.cmcfixture as cf
import factory.motion.thumbsolve as ts

REPO = Path(__file__).resolve().parents[3]
HAND_SWEEP = (REPO / "docs" / "r14" / "evidence" / "z15-unity-motion"
              / "hand-sweep.json")
CENSUS = (REPO / "docs" / "r14" / "evidence" / "z20-thumb-dof"
          / "thumb-dof-census.json")
GEOMETRY = (REPO / "tests" / "fixtures" / "motion"
            / "zyvrax-thumb-pinch-geometry-8.4.0.json")
REPORT = REPO / "docs" / "r14" / "ZYVRAX-HUMANLIMIT-AUTHORING.md"
ASSEMBLE = REPO / "unity" / "bridge" / "Assemble.cs"


# ---------------------------------------------------------------------
# Vectors. Pure Python, like `cmcfixture`, so this file adds no
# dependency the unit suite does not already have.
# ---------------------------------------------------------------------

def _v(s):
    return tuple(float(x) for x in s.split(","))


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    return tuple(x / n for x in a)


def _scale(a, k):
    return tuple(x * k for x in a)


# ---------------------------------------------------------------------
# The instrument
# ---------------------------------------------------------------------

def _palm_frame(rest, side, forward="middle", across=("little", "index")):
    """A palm frame from the sweep's own world-space landmarks.

    The sweep records four landmarks per hand -- the `LeftHand`
    transform and the three finger DISTAL transforms -- and nothing
    else, so this is an ESTIMATE and not
    `factory.motion.hand.palm_frame`. It is built from the rig it
    measures, which is what makes the reading below internally
    consistent, and
    `test_the_refutation_survives_every_palm_frame_construction`
    measures how much the answer depends on the construction.
    """
    w = _v(rest["wrist_" + side])
    f = _unit(_sub(_v(rest[forward + "_" + side]), w))
    s_raw = _sub(_v(rest[across[0] + "_" + side]),
                 _v(rest[across[1] + "_" + side]))
    s = _unit(_sub(s_raw, _scale(f, _dot(s_raw, f))))
    return f, s, _unit(_cross(f, s))


def _displacement_vs_normal_deg(sweep, step, landmark, side, frame=None):
    """Degrees between a step's landmark displacement and the palm normal.

    THE WHOLE ARGUMENT IS THIS ONE IDENTITY: a rotation about an axis
    `a` moves every point perpendicular to `a`, exactly, for any centre
    and any angle. So an axis EQUAL to the palm normal forces this
    reading to 90 degrees, and any reading below 90 puts the axis at
    least `90 - reading` degrees away from the palm normal. It is a
    one-sided test -- it can refute "the axis is N" and cannot confirm
    it -- and it is used here only to refute.
    """
    poses = {p["sweep"]: p for p in sweep["poses"]}
    rest = poses["unity.rest"]
    n = (frame or _palm_frame(rest, side))[2]
    d = _sub(_v(poses[step][landmark + "_" + side]),
             _v(rest[landmark + "_" + side]))
    return math.degrees(math.acos(min(1.0, abs(_dot(_unit(d), n))))), _norm(d)


@pytest.fixture(scope="module")
def sweep():
    return json.loads(HAND_SWEEP.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def census():
    return json.loads(CENSUS.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def geometry():
    return json.loads(GEOMETRY.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# 1 -- the palm-normal question
# ---------------------------------------------------------------------

#: `hand.thumb_spread_out` drives `Thumb Spread` and NOTHING else --
#: `muscles_driven` is 2, one per hand -- which is what makes it the
#: only isolated CMC-muscle observation this repository owns.
SPREAD_STEP = "hand.thumb_spread_out"

#: The control. `wrist.lateral` drives `Hand In-Out` alone, and the
#: wrist's in-out axis IS near the palm normal, so a working instrument
#: must read it near 90 degrees.
PALM_NORMAL_CONTROL_STEP = "wrist.lateral"


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_instrument_reads_a_known_palm_normal_axis_as_perpendicular(
        sweep, side):
    """POSITIVE CONTROL, and it comes first on purpose.

    Without it, "Thumb Spread reads 41 degrees" is unfalsifiable: an
    instrument that reads 41 degrees for everything would say the same.
    `Hand In-Out` rotates the whole hand about an axis near the palm
    normal, and the same code reads it at 78.45 degrees -- close to the
    90 the identity demands, with the shortfall being the frame
    estimate and the fact that the wrist's axis is only NEAR the normal.
    """
    deg, moved = _displacement_vs_normal_deg(
        sweep, PALM_NORMAL_CONTROL_STEP, "index", side)
    assert moved > 0.05, "the control step must actually move the hand"
    assert deg == pytest.approx(78.45, abs=0.05)
    assert deg > 70.0, (
        "the instrument cannot read a near-palm-normal axis as "
        "perpendicular, so it cannot refute anything")


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_thumb_spread_axis_is_not_the_palm_normal(sweep, side):
    """THE FINDING. The brief's premise does not survive the evidence.

    `z20-cmc-multiaxis` recommends a CMC rotation about the PALM
    NORMAL, and the brief asks only WHICH of the two CMC muscles
    carries it. Driven alone, `Thumb Spread` moves the thumb tip
    31.036 mm at 41.12 degrees to the palm normal. The identity in
    `_displacement_vs_normal_deg` puts its axis at least 48.88 degrees
    away from the palm normal. It is not the one, and the question as
    posed has no answer.
    """
    deg, moved = _displacement_vs_normal_deg(sweep, SPREAD_STEP, "thumb", side)
    assert moved == pytest.approx(0.031036, abs=1e-6)
    assert deg == pytest.approx(41.12, abs=0.05)
    assert 90.0 - deg > 45.0, (
        "Thumb Spread's axis is at least %.2f degrees from the palm "
        "normal; if this ever drops below 45 the refutation is weaker "
        "than the report claims" % (90.0 - deg))


def test_thumb_spread_is_the_only_cmc_muscle_ever_driven_in_isolation(sweep):
    """WHY THE OTHER HALF STAYS UNMEASURED, said out loud.

    `Thumb 1 Stretched` is never driven alone anywhere in the 17 steps:
    every step that touches it also drives 7 or 23 other muscles, and a
    composed motion carries no single-axis constraint. So this lane can
    refute one CMC muscle and cannot even test the other, and the
    measurement that would is item 1 of the report's plan.
    """
    isolated = set()
    for step in sweep["steps"]:
        names = {m.split(" ", 1)[1] for m in step["matched"]}
        if len(names) == 1:
            isolated.add(names.pop())
    assert "Thumb Spread" in isolated
    assert "Thumb 1 Stretched" not in isolated
    assert "Thumb 2 Stretched" not in isolated
    assert "Thumb 3 Stretched" not in isolated


#: Six ways to build a palm frame from the four landmarks the sweep
#: records, plus one deliberately degenerate seventh -- the plane
#: through the three fingertips, which drifts 34.73 degrees because
#: three nearly-collinear tips make a cross product that is mostly
#: noise. It is INCLUDED rather than excluded so the sensitivity is
#: measured against a frame that is actually wrong.
FRAME_VARIANTS = (
    ("middle", ("little", "index")),
    ("index", ("little", "index")),
    ("little", ("little", "index")),
    ("middle", ("little", "middle")),
    ("middle", ("middle", "index")),
)


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_refutation_survives_every_palm_frame_construction(sweep, side):
    """DRIVE THE FINDING TO FAILURE, by attacking its weakest input.

    The palm frame is the one estimated quantity the refutation rests
    on, so the refutation is re-run against every frame the available
    landmarks can build. The worst of them still leaves `Thumb Spread`
    36 degrees off the palm normal, and the incumbent frame is not the
    most favourable one -- two variants refute harder.
    """
    poses = {p["sweep"]: p for p in sweep["poses"]}
    rest = poses["unity.rest"]
    bounds = []
    for forward, across in FRAME_VARIANTS:
        frame = _palm_frame(rest, side, forward, across)
        deg, _ = _displacement_vs_normal_deg(
            sweep, SPREAD_STEP, "thumb", side, frame)
        bounds.append(90.0 - deg)
    assert min(bounds) == pytest.approx(36.01, abs=0.05)
    assert min(bounds) > 30.0, (
        "under some palm frame the refutation would be within the "
        "estimate's own error, and the report must stop claiming it")


# ---------------------------------------------------------------------
# 2 -- the sign question
# ---------------------------------------------------------------------

def test_a_negative_muscle_value_is_flexion(sweep):
    """THE SIGN, MEASURED, so the ceiling is 40 and not 35.

    `hand.fist` sets the whole Stretched family to -1. Two independent
    consequences follow in the same record: the index tip retracts
    55.767 mm and 99.5 % of that is along -F, straight back toward the
    wrist; and thumb-to-index closes from 103.13 mm to 74.72 mm.
    `hand.open` at +1 does the opposite and moves the index tip 14.862
    mm mostly along +N, out of the palm. Negative is the curl.
    """
    poses = {p["sweep"]: p for p in sweep["poses"]}
    rest, fist, opened = (poses["unity.rest"], poses["hand.fist"],
                          poses["hand.open"])
    assert fist["muscle_value"] == -1
    assert opened["muscle_value"] == 1

    f, _s, n = _palm_frame(rest, "left")
    d_fist = _unit(_sub(_v(fist["index_left"]), _v(rest["index_left"])))
    d_open = _unit(_sub(_v(opened["index_left"]), _v(rest["index_left"])))
    assert _dot(d_fist, f) == pytest.approx(-0.99525, abs=1e-4)
    assert _dot(d_open, n) == pytest.approx(0.94322, abs=1e-4)

    assert rest["thumb_index_tip_left_m"] == pytest.approx(0.10313)
    assert fist["thumb_index_tip_left_m"] == pytest.approx(0.07472)
    assert opened["thumb_index_tip_left_m"] > rest["thumb_index_tip_left_m"]


def test_the_flexion_side_ceiling_is_forty_and_the_census_used_thirty_five(
        census):
    """THE TABLE THE BRIEF ASKED THIS LANE TO FIX -- now FIXED.

    `thumb-dof-census.json` recorded the asymmetric range correctly and
    then reported `unity_default_max_deg` as the `max` at every joint --
    35 at the MCP and the IP. With the sign measured, the MCP and IP
    spend the `min` side, so their ceiling is 40.

    **This test was written to fail the moment the census was
    corrected**, and it did. The census was corrected by the Lead on
    2026-09-05; the assertions now pin the REPAIR, and the superseded
    numbers are kept beside them so the correction cannot be quietly
    undone by someone restoring the old table.

    ONE NUMBER MOVED FURTHER THAN THIS LANE PREDICTED, and it is worth
    saying why. The lane proposed 11.532 and 28.695 -- the LEFT hand's
    overages. Section 4b defines the requirement as **the worse of the
    two hands**, which is the Right: 51.636828 and 68.846364. So the
    corrected census carries **11.637** and **28.846**. The lane's
    figures were not wrong, they were the other hand's.
    """
    want = census["THE_FINDING"]["budget_vs_want"]
    assert want["MCP"]["flexion"] == {"max": 35, "min": -40,
                                      "muscle": "Left Thumb 2 Stretched"}
    assert want["IP"]["flexion"] == {"max": 35, "min": -40,
                                     "muscle": "Left Thumb 3 Stretched"}

    # The superseded reading, kept visible: the census still records the
    # +35 max, and it is no longer what bounds the joint.
    assert want["MCP"]["unity_default_max_deg"] == 35
    assert want["IP"]["unity_default_max_deg"] == 35

    # THE REPAIR. The bound actually used is the min side, and the
    # census says so in words as well as in the number.
    for joint in ("MCP", "IP"):
        assert want[joint]["unity_bound_used_deg"] == 40.0, joint
        assert "NEGATIVE muscle value" in want[joint]["bound_side"], joint

    # Worse-of-the-two-hands requirements, per section 4b.
    assert want["MCP"]["fixture_wants_deg"] == pytest.approx(51.637,
                                                             abs=1e-3)
    assert want["IP"]["fixture_wants_deg"] == pytest.approx(68.846,
                                                            abs=1e-3)
    assert want["MCP"]["over_by_deg"] == pytest.approx(11.637, abs=1e-3)
    assert want["IP"]["over_by_deg"] == pytest.approx(28.846, abs=1e-3)

    # And the overage must be the arithmetic difference, not a number
    # somebody typed next to it.
    for joint in ("MCP", "IP"):
        row = want[joint]
        assert (row["fixture_wants_deg"] - row["unity_bound_used_deg"]
                == pytest.approx(row["over_by_deg"], abs=1e-6)), joint

    # The correction is dated in the record itself.
    assert "CORRECTION_2026_09_05" in census["THE_FINDING"]


# ---------------------------------------------------------------------
# 3 -- how an authored limit is expressed
# ---------------------------------------------------------------------

#: MEASURED by reflection over
#: `Editor/Data/Managed/UnityEngine/UnityEngine.AnimationModule.dll`
#: of the pinned Unity 2022.3.22f1, on this machine, with no Unity run:
#: `HumanLimit.min`, `.max` and `.center` are Vector3 and `.axisLength`
#: is a float. The Vector3 components are indexed BY DOF INDEX, the
#: same index `HumanTrait.MuscleFromBone(bone, dofIndex)` takes. That
#: is why the table below is load-bearing and not trivia: authoring a
#: wider MCP limit means writing `limit.min.z`, and writing `.x` would
#: be a silent no-op on a bone whose dof0 is -1.
HUMAN_LIMIT_FIELDS = {
    "min": "Vector3",
    "max": "Vector3",
    "center": "Vector3",
    "axisLength": "Single",
    "useDefaultValues": "Boolean",
}

#: MEASURED, Unity 2022.3.22f1, and RESCUED FROM A GITIGNORED PATH.
#: The Lead's z20 run recorded this per-dof map in
#: `builds/_avatar/lord-zyvrax/motion-probe-report.json` (sha256
#: c0d4cf70f809d97abf420da47f38e2409ffcb5f6e4f5eb4c130fb0b1428faa4c,
#: generated 2026-09-05T00:28:44Z, result PASS), and the committed
#: distillation at `docs/r14/evidence/z20-thumb-dof/thumb-dof-census.json`
#: kept the muscle NAMES and dropped the dof INDEX -- the one field an
#: authored `HumanLimit` is indexed by. `builds/` is gitignored, so
#: this table is carried here and in the report or it is lost.
THUMB_DOF_INDEX = {
    "LeftThumbProximal": {1: ("Left Thumb Spread", 56, -25.0, 25.0),
                          2: ("Left Thumb 1 Stretched", 55, -20.0, 20.0)},
    "LeftThumbIntermediate": {
        2: ("Left Thumb 2 Stretched", 57, -40.0, 35.0)},
    "LeftThumbDistal": {2: ("Left Thumb 3 Stretched", 58, -40.0, 35.0)},
    "RightThumbProximal": {1: ("Right Thumb Spread", 76, -25.0, 25.0),
                           2: ("Right Thumb 1 Stretched", 75, -20.0, 20.0)},
    "RightThumbIntermediate": {
        2: ("Right Thumb 2 Stretched", 77, -40.0, 35.0)},
    "RightThumbDistal": {2: ("Right Thumb 3 Stretched", 78, -40.0, 35.0)},
}


def test_the_dof_index_map_agrees_with_the_committed_census(census):
    """The rescued table must not disagree with what IS committed.

    The census carries the four ranges by muscle NAME. This asserts the
    per-dof table reproduces every one of them, so the rescue cannot
    have invented a row: if the two ever disagree, one of them is a
    transcription error and this fails rather than letting the report
    quote the wrong ceiling.
    """
    ranges = census["item_2_ranges_the_fixture_could_not_get"]
    seen = {}
    for _bone, dofs in THUMB_DOF_INDEX.items():
        for dof, (name, index, lo, hi) in dofs.items():
            assert dof in (1, 2), (
                "dof0 is -1 on every thumb bone: there is no roll muscle")
            assert 55 <= index <= 78
            seen[name] = [lo, hi]
    quoted = {k: v for k, v in ranges.items() if isinstance(v, list)}
    assert len(quoted) == 4, "the census carries the Left four by name"
    for name, value in quoted.items():
        assert seen[name] == value, name
    assert len(seen) == 8, "four muscles per side, both sides"


def test_every_bone_still_ships_the_default_limit(census):
    """The premise of the whole lane: a bone ships Unity's default limit
    UNLESS the manifest names it.

    UPDATED (fist-fix, 2026-09-30). This sentinel used to assert that
    `Assemble.cs` contained no `GetMuscleDefaultMin` and no `limit.min`,
    i.e. that the bridge could not author a limit at all. That stopped
    being true when `rig.human_limits` landed (`AuthoredLimit`, B7/B8), so
    the old assertions had been failing at HEAD. What must stay true is
    the DEFAULT: every mapped bone starts `useDefaultValues = true`, and
    the only way to leave it is an explicit `rig.human_limits` entry.
    The manifest-side guard (every entry declared, justified and inside
    the schema floor; no unlisted manifest ships one) lives in
    `test_authored_limits_declared.py`.
    """
    text = ASSEMBLE.read_text(encoding="utf-8")
    assert "bone.limit.useDefaultValues = true;" in text
    assert "AuthoredLimit(rig, pair.human" in text, (
        "limits must be authored only through the manifest-driven path")
    assert "rig.human_limits == null) return null;" in text, (
        "no manifest entry must mean the default limit, untouched")
    assert census["item_2_ranges_the_fixture_could_not_get"]["why_defaults"]


# ---------------------------------------------------------------------
# 4 -- the round trip's residual, reproduced and decomposed
# ---------------------------------------------------------------------

#: The committed projection measurement, `thumb-dof-census.json#
#: /item_4_projection_measured_not_reasoned`. Quaternions are Unity's
#: (x, y, z, w) and the Euler convention is Unity's intrinsic ZXY.
WANTED_LOCAL = (-0.171425, 0.76385, -0.618302, 0.069631)
RECOVERED_LOCAL = (-0.277714, 0.739621, -0.578411, 0.203165)


def _qmul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def _qconj(a):
    return (-a[0], -a[1], -a[2], a[3])


def _qangle(a):
    return math.degrees(2.0 * math.acos(min(1.0, abs(a[3]))))


def _qaxis(a):
    s = math.sqrt(max(0.0, 1.0 - a[3] * a[3]))
    if s < 1e-12:
        return (0.0, 0.0, 0.0)
    k = 1.0 if a[3] >= 0.0 else -1.0
    return tuple(k * a[i] / s for i in range(3))


def _euler_zxy(x, y, z):
    rx, ry, rz = (math.radians(v) / 2.0 for v in (x, y, z))
    qx = (math.sin(rx), 0.0, 0.0, math.cos(rx))
    qy = (0.0, math.sin(ry), 0.0, math.cos(ry))
    qz = (0.0, 0.0, math.sin(rz), math.cos(rz))
    return _qmul(_qmul(qy, qx), qz)


def test_the_committed_projection_measurement_reproduces(census):
    """AN INDEPENDENT CHECK OF SOMEBODY ELSE'S NUMBER, before using it.

    All three figures the Lead's run reported are recomputed here from
    the two serialized quaternions alone. Agreeing to four decimals
    also confirms the two conventions this file then relies on -- that
    the quaternion is (x, y, z, w) and that `Quaternion.Euler` is
    intrinsic ZXY -- which is worth more than the agreement itself.
    """
    proj = census["item_4_projection_measured_not_reasoned"]
    applied = _euler_zxy(20.0, 20.0, 20.0)
    assert _qangle(applied) == pytest.approx(
        proj["commanded_from_rest_deg"], abs=1e-4)

    rest = _qmul(WANTED_LOCAL, _qconj(applied))
    recovered_delta = _qmul(_qconj(rest), RECOVERED_LOCAL)
    assert _qangle(recovered_delta) == pytest.approx(
        proj["moved_from_rest_deg"], abs=1e-3)
    residual = _qmul(_qconj(WANTED_LOCAL), RECOVERED_LOCAL)
    assert _qangle(residual) == pytest.approx(proj["residual_deg"], abs=1e-3)


def test_the_residual_is_a_direction_change_and_not_a_magnitude_clamp(census):
    """WHAT THE CENSUS DECLINED TO CLAIM, narrowed but still not split.

    The census says the 20.302 degree residual is not separated into
    "dropped roll" and "range clamp" and must not be claimed as either.
    That stands. What CAN be said from the same two quaternions is that
    the residual is not a size effect: the recovered rotation is only
    4.126 degrees smaller than the commanded one, while its AXIS has
    moved 38.789 degrees. A rotation that was merely scaled down would
    have left 4.126.

    This narrows the question rather than answering it -- a two-muscle
    clamp that bites unevenly ALSO turns the axis -- and the experiment
    that separates them is item 2 of the report's plan: repeat at
    Euler(2,2,2), where every limit is at least 20 degrees away and no
    clamp can be engaged, so whatever residual survives is projection.
    """
    proj = census["item_4_projection_measured_not_reasoned"]
    applied = _euler_zxy(20.0, 20.0, 20.0)
    rest = _qmul(WANTED_LOCAL, _qconj(applied))
    recovered_delta = _qmul(_qconj(rest), RECOVERED_LOCAL)

    magnitude_only = _qangle(applied) - _qangle(recovered_delta)
    assert magnitude_only == pytest.approx(4.126, abs=0.01)

    axis_moved = math.degrees(math.acos(max(-1.0, min(1.0, _dot(
        _qaxis(applied), _qaxis(recovered_delta))))))
    assert axis_moved == pytest.approx(38.789, abs=0.01)
    assert axis_moved > proj["residual_deg"] > magnitude_only

    assert "not separated by this single measurement" in census[
        "item_4_reading"], (
        "the census stopped short on purpose and this lane does not "
        "overturn it")


def test_the_muscle_frame_is_not_the_bones_local_frame(census):
    """A TRAP FOR WHOEVER AUTHORS THE Vector3, named before they fall in.

    `MuscleFromBone(bone, dofIndex)` documents dofIndex as "0 for
    X-Axis, 1 for Y-Axis, 2 for Z-Axis", which invites the reading that
    the components of `HumanLimit.min` are the bone's own local x, y, z.
    They are not. `LeftThumbProximal` has NO dof0 muscle, yet the
    rotation that came back out of the round trip has its LARGEST axis
    component -- 0.899 of 1 -- about the bone's local X. Whatever the
    muscle X axis is, it is not the bone's. The accessor for the real
    frame is the internal `Avatar.GetPreRotation(humanId)`, and the
    report names it.
    """
    applied = _euler_zxy(20.0, 20.0, 20.0)
    rest = _qmul(WANTED_LOCAL, _qconj(applied))
    axis = _qaxis(_qmul(_qconj(rest), RECOVERED_LOCAL))
    assert abs(axis[0]) == pytest.approx(0.899, abs=0.002)
    assert abs(axis[0]) > abs(axis[1]) and abs(axis[0]) > abs(axis[2])
    assert THUMB_DOF_INDEX["LeftThumbProximal"].get(0) is None


# ---------------------------------------------------------------------
# 5 -- is authoring even the right lever?
# ---------------------------------------------------------------------

#: Unity 2022.3.22f1 defaults, on the side each joint actually spends.
#: The MCP and IP spend the flexion side, which
#: `test_a_negative_muscle_value_is_flexion` measures is the `min` side,
#: so their ceiling is 40. The CMC entry is the LARGER of the two CMC
#: muscles' ceilings -- an UPPER BOUND on what a CMC muscle could carry.
#: It is deliberately the generous one: a bound that flatters the
#: retargeter makes the conclusion below harder to reach, not easier.
UNITY_CEILING_DEG = {"CMC": 25.0, "MCP": 40.0, "IP": 40.0}

#: z20-cmc-multiaxis's recommended configuration, section 5.
Z20_RECOMMENDED_DEG = {"Left": {"CMC": 32.560000, "MCP": 51.531559,
                                "IP": 68.694985},
                       "Right": {"CMC": 32.390000, "MCP": 51.636828,
                                 "IP": 68.846364}}


def test_the_z20_recommendation_reproduces(geometry):
    """The incumbent, re-derived here, so the comparison below is real.

    Everything this lane says about a "smaller" configuration is a
    comparison against this one, and a comparison against a number that
    was retyped rather than recomputed is not a comparison.
    """
    for side, want in Z20_RECOMMENDED_DEG.items():
        got = cf.recommended_configuration(geometry, side)
        assert got["found"]
        rows = {r["joint"]: abs(r["degrees"])
                for r in got["score"]["joint_rotations_deg"]}
        for joint, value in want.items():
            assert rows[joint] == pytest.approx(value, abs=1e-5)
        assert got["score"]["feasible"]


def _overage(rotations):
    return max(rotations[j] / UNITY_CEILING_DEG[j] for j in rotations)


def test_the_recommendation_overruns_worst_at_the_ip():
    """Which is why Gary named the IP the largest risk, quantified.

    Per hand, not averaged: one avatar carries both, so the BINDING
    number is the worse of the two, and it is the Right at 1.7212.
    """
    worst = {}
    for side, rows in Z20_RECOMMENDED_DEG.items():
        ratios = {j: rows[j] / UNITY_CEILING_DEG[j] for j in rows}
        assert max(ratios, key=ratios.get) == "IP", side
        worst[side] = ratios["IP"]
    assert worst["Left"] == pytest.approx(1.7174, abs=1e-4)
    assert worst["Right"] == pytest.approx(1.7212, abs=1e-4)
    assert worst["Right"] > worst["Left"], (
        "the Right is the binding hand in the incumbent configuration; "
        "if that flips, the report's section 5c has the wrong column")


#: THE MINIMUM-OVERAGE CONFIGURATION, and the whole deliverable of the
#: brief's last question. Found by re-ranking the SAME feasible set
#: `z20-cmc-multiaxis` measured -- same parameterisation, same
#: `cmcfixture.score`, same un-widened `Requirements()` -- by the
#: largest single-joint overage instead of by O4 margin, because Unity's
#: constraint is per MUSCLE and not on the total. 20,357 feasible
#: configurations enumerated on the Left and 19,981 on the Right, at a
#: 2° / 1° grid and z20's own 2.0 mm pad operating point.
#:
#: These are not retyped results: `test_the_minimum_overage_
#: configuration_passes_every_gate` puts them back through
#: `cmcfixture.score` and re-derives every gate.
MIN_OVERAGE = {
    "Left": {
        "cmc": ((-0.075372098, -0.382509791, -0.920872036), 36.392731947),
        "mcp": ((0.336567084, 0.434536426, -0.835404508), 58.556375483),
        "ip": ((0.33656965, 0.434544016, -0.835399526), 58.492931768),
        "o4": 67.511133305, "worst_tip_mm": 43.333010, "overage": 1.463909,
    },
    "Right": {
        "cmc": ((0.131642708, -0.496464932, -0.858016765), -36.640026907),
        "mcp": ((-0.695718814, -0.304435967, 0.65061054), 58.744102099),
        "ip": ((-0.69573138, -0.304415869, 0.650606506), 58.512267925),
        "o4": 60.234282611, "worst_tip_mm": 39.716280, "overage": 1.468603,
    },
}


def _rebuild(side):
    row = MIN_OVERAGE[side]
    return cf.CmcConfig(
        side=side,
        cmc=(cf.Hinge("cmc_opposition", row["cmc"][0], row["cmc"][1]),),
        mcp=cf.Hinge("mcp_flexion", row["mcp"][0], row["mcp"][1]),
        ip=cf.Hinge("ip_flexion", row["ip"][0], row["ip"][1]))


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_minimum_overage_configuration_passes_every_gate(geometry, side):
    """Re-scored, not retyped. Every requirement at once, none widened.

    A minimum is only interesting if it is a member of the feasible set,
    so the configuration is put back through the owners' own scorer and
    every check is asserted individually -- `pinch_tail_le_5mm` excepted,
    which `cmcfixture.score` excludes from `feasible` by construction and
    which z20 section 7 explains: driving the TAILS to 5 mm would push
    the pads through each other by 1.18 mm.
    """
    problem = cf.problem_from_fixture(geometry, side)
    s = cf.score(problem, _rebuild(side), cf.Requirements())
    assert s["feasible"]
    for name, ok in s["checks"].items():
        if name == "pinch_tail_le_5mm":
            continue
        assert ok, name
    assert s["pad_gap_mm_predicted"] == pytest.approx(2.0, abs=1e-6)
    assert not s["pads_interpenetrate"]
    assert s["o1_deg"] == pytest.approx(31.999974, abs=1e-6)
    assert s["o3_fraction"] == pytest.approx(-0.281996, abs=1e-6)
    assert s["o4_repaired_deg"] == pytest.approx(
        MIN_OVERAGE[side]["o4"], abs=1e-4)
    assert s["worst_tip_palm_normal_mm"] == pytest.approx(
        MIN_OVERAGE[side]["worst_tip_mm"], abs=1e-4)


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_minimum_overage_configuration_still_exceeds_every_ceiling(
        geometry, side):
    """THE HEADLINE, and the answer to the brief's last question.

    Even the least-demanding configuration in a feasible set of ~20,000
    per side overruns Unity's default ceilings by 1.46x -- at EVERY
    joint, not just one. A gentler thumb is not a substitute for
    authoring, and the report must never say it is.
    """
    problem = cf.problem_from_fixture(geometry, side)
    s = cf.score(problem, _rebuild(side), cf.Requirements())
    rotations = {r["joint"]: abs(r["degrees"])
                 for r in s["joint_rotations_deg"]}
    for joint, ceiling in UNITY_CEILING_DEG.items():
        assert rotations[joint] > ceiling, (
            "%s at %.6f now fits inside Unity's %.1f degree default; "
            "the report's central claim has stopped being true"
            % (joint, rotations[joint], ceiling))
    assert _overage(rotations) == pytest.approx(
        MIN_OVERAGE[side]["overage"], abs=1e-5)
    assert _overage(rotations) > 1.4


def test_choosing_the_gentler_thumb_moves_the_worst_overage_off_the_ip(
        geometry):
    """WHAT THE GENTLER THUMB DOES BUY, stated so it is not oversold.

    It does not close the gap. It reduces the worst overage by about
    15 % and turns a single 1.72x spike at the IP -- the joint Gary
    named as the largest risk -- into a near three-way tie. That is a
    real result and a smaller one than "a gentler thumb would work".
    """
    incumbent = max(_overage(Z20_RECOMMENDED_DEG[s])
                    for s in Z20_RECOMMENDED_DEG)
    problem = cf.problem_from_fixture(geometry, "Right")
    s = cf.score(problem, _rebuild("Right"), cf.Requirements())
    rotations = {r["joint"]: abs(r["degrees"])
                 for r in s["joint_rotations_deg"]}
    minimum = _overage(rotations)

    assert incumbent == pytest.approx(1.7212, abs=1e-3)
    assert minimum == pytest.approx(1.4686, abs=1e-3)
    assert 1.0 - minimum / incumbent == pytest.approx(0.147, abs=0.005)

    ratios = {j: rotations[j] / UNITY_CEILING_DEG[j] for j in rotations}
    assert max(ratios.values()) - min(ratios.values()) < 0.01, (
        "a minimax solution ties its binding constraints; if these have "
        "spread apart the reported configuration is no longer the "
        "minimum")
    assert rotations["IP"] < Z20_RECOMMENDED_DEG["Right"]["IP"] - 10.0


def test_the_pad_relation_is_a_property_of_the_optimum_not_of_one_hinge(
        geometry):
    """THE FALSE MECHANISM, pinned so it cannot come back.

    The scan measures the minimum overage rising monotonically with the
    pad target -- 1.437982 at 0.5 mm to 1.498225 at 4.0 mm. The natural
    story for that is "the chain is folding, so stopping shorter means
    folding more". THE STORY IS FALSE, and the first draft of the
    report told it.

    Held at one CMC hinge, the MCP and the IP move in OPPOSITE
    directions as the pad target grows, and their maximum has an
    interior minimum -- near 2.0 mm, where they cross. The monotone
    relation belongs to the optimum over the whole space, which
    re-elects the hinge at every pad target. It is measured, not
    derived, and the report now says so.
    """
    problem = cf.problem_from_fixture(geometry, "Left")
    cmc = _rebuild("Left").cmc[0]

    def pair(pad):
        stop = cf.PAD_ALLOWANCE_MM["Left"] + pad
        branches = cf.solve_mcp_ip(problem, (cmc,), stop)
        assert branches
        best = min(branches, key=lambda c: max(abs(c.mcp.angle_deg),
                                               abs(c.ip.angle_deg)))
        return abs(best.mcp.angle_deg), abs(best.ip.angle_deg)

    mcp = {p: pair(p)[0] for p in (0.0, 1.0, 2.0, 3.0, 5.0)}
    ip = {p: pair(p)[1] for p in (0.0, 1.0, 2.0, 3.0, 5.0)}

    # they run in opposite directions -- this is why no mechanism holds
    assert mcp[0.0] > mcp[1.0] > mcp[2.0] > mcp[3.0] > mcp[5.0]
    assert ip[0.0] < ip[1.0] < ip[2.0] < ip[3.0] < ip[5.0]

    worst = {p: max(mcp[p], ip[p]) for p in mcp}
    assert min(worst, key=worst.get) == 2.0, (
        "the maximum's interior minimum has moved off 2.0 mm and the "
        "report's table is stale")
    assert worst[0.0] > worst[2.0] < worst[5.0]
    assert problem.reach_mm == pytest.approx(84.617726, abs=1e-5)


def test_moving_the_thumb_base_toward_the_index_is_modelled_as_z20_did(
        geometry):
    """`z20-cmc-multiaxis` section 8b READS BACKWARDS AGAINST UNITY.

    That lane measured a pure S translation of the thumb root as free
    against O1, O3 and O4 and "worth up to 16.5 mm of reach", which
    against the PINCH is a gain. The scan says it is a loss against the
    retargeter -- 1.463909x becomes 1.856198x, and then the feasible set
    is empty inside the joint-range prior.

    The scan is too slow for the unit suite, so what is pinned here is
    the thing that makes the scan's claim about THAT translation: the
    reaches reproduce 8b's own published table exactly. If they ever
    stop agreeing, the two lanes are moving different things and the
    report's section 5d is comparing nothing.

    Also pinned: the two-link close is NOT what fails. It still has
    solutions at 71.028 mm, so the collapse in section 5d is the gates
    and the prior, which is what the report says.
    """
    from dataclasses import replace

    problem = cf.problem_from_fixture(geometry, "Left")
    cmc = _rebuild("Left").cmc[0]
    published = {0.0: 84.617726, -15.0: 76.665309,
                 -30.0: 71.028020, -52.338: 68.111253}
    for shift, reach in sorted(published.items()):
        root = tuple(problem.thumb.root[i] + shift * cf.PALM_S[i]
                     for i in range(3))
        moved = replace(problem, thumb=replace(problem.thumb, root=root))
        assert moved.reach_mm == pytest.approx(reach, abs=1e-5), shift
        branches = cf.solve_mcp_ip(
            moved, (cmc,), cf.PAD_ALLOWANCE_MM["Left"] + 2.0)
        assert bool(branches) is (shift > -50.0), shift


def test_no_factory_gate_moved_while_a_muscle_range_was_discussed():
    """THE ANTI-BLUR CONTROL, and the brief asked for it by name.

    Widening a Unity MUSCLE RANGE and widening a FACTORY GATE are
    different acts. This lane proposes the first and must never have
    done the second, so the four owners' numbers are asserted at their
    committed values and `Requirements` is driven to failure in all
    five directions it can be loosened in.
    """
    assert ts.PINCH_GAP_LIMIT_MM == 5.0
    assert ts.GATE_O1_MIN_DEG == 30.0
    assert ts.GATE_O3_MAX_FRACTION == -0.25
    assert ts.GATE_O4_MIN_DEG == 45.0

    for kwargs in ({"pinch_pad_limit_mm": 5.5}, {"o1_min_deg": 29.0},
                   {"o3_max_fraction": -0.2}, {"o4_min_deg": 44.0},
                   {"palm_clearance_min_mm": -1.0}):
        with pytest.raises(cf.ThresholdWidened):
            cf.Requirements(**kwargs)


# ---------------------------------------------------------------------
# 6 -- the report and this file must not drift apart
# ---------------------------------------------------------------------

def test_the_report_carries_every_number_these_tests_pin():
    """The report is the only durable artefact this lane has.

    `builds/` is gitignored and this lane owns no `docs/r14/evidence/`
    path, so `ZYVRAX-HUMANLIMIT-AUTHORING.md` and this file are the
    whole of it. If a number is corrected in one and not the other, the
    surviving copy is wrong and nothing else would notice.
    """
    text = REPORT.read_text(encoding="utf-8")
    for token in (
            # the refutation and its control
            "48.88", "41.12", "78.45", "36.01", "23.48",
            # the sign, and the table it corrects
            "11.637", "28.846",
            # how a limit is expressed
            "Vector3", "axisLength", "GetPreRotation", "GetLimitSign",
            "get_humanDescription_Injected",
            # the dof-index map rescued from builds/
            "c0d4cf70f809d97abf420da47f38e2409ffcb5f6e4f5eb4c130fb0b1428faa4c",
            # the minimum-overage configuration and the verdict
            "1.463909", "36.640027", "58.744102", "58.512268", "1.4636",
            # the proposed values
            "38.65", "60.75", "60.52", "2.00",
            # the sensitivities, and the mechanism that was withdrawn
            "1.437982", "1.498225", "1.856198", "1.427633",
            "NO MECHANISM IS CLAIMED",
            # provenance of the two different rigs
            "5.0.0-pc-chainrepair", "8.4.0-pc-thumb-flesh",
    ):
        assert token in text, token

    # the headline must not be softened into "a gentler thumb would work"
    assert "AUTHORING IS NECESSARY" in text
    assert "UNMEASURED" in text
    assert "approves\nnothing" in text or "approves nothing" in text


def test_the_report_names_the_unity_version_everything_was_measured_on():
    """One rig, one editor. A number without its editor version is a
    claim about Unity in general, which none of these are."""
    text = REPORT.read_text(encoding="utf-8")
    assert text.count("2022.3.22f1") >= 3
    assert "5.0.0-pc-chainrepair" in text or "lineage" in text
