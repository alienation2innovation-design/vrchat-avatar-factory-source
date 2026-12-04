"""O4 repaired: the metric measures the MOTION, not the ROLL.

GARY'S RULING OF 2026-09-05, which this file exists to enforce:

    O4 is DEFECTIVE AS IMPLEMENTED, not waived and not weakened. Its
    documented intent is to verify that the actual executed thumb bend
    motion is sufficiently distinct from the opposition direction. The
    current implementation derives the result from `bone.x_axis` / bone
    roll, and the overnight proof shows that roll alone can move O4
    across its threshold while changing real pad motion by only
    approximately 0.000012 mm. That is instrument tuning, not
    opposition.

WHERE THE REPAIR LIVES. `factory/` is not this lane's to write, so the
repair ships as complete proposed replacements: a new pure module
`factory/motion/o4.py` and a patched `factory/motion/hand.py`. THIS FILE
MUST RUN AT EVERY POINT ON THAT ROUTE -- before the Lead applies it,
after, and in a fresh clone where `builds/` (gitignored) does not exist.
So each proposed source is resolved in this order:

    1. the APPLIED file in the repo, once the Lead has applied it;
    2. this lane's `builds/_agents/z20-o4-repair/proposed/` copy;
    3. the payload carried verbatim inside `docs/r14/ZYVRAX-O4-REPAIR.md`,
       which is committed and therefore always present.

`test_every_present_copy_of_a_proposed_file_agrees` asserts every copy
that exists is byte-for-byte identical, so route 3 cannot drift away
from route 1 and quietly certify something that is not what shipped.

THE TRAP THIS FILE IS BUILT AROUND. BOTH operands of O4 were rolls, not
only the thumb's: `c15_hand_opposition._bone_record` fills `bend_axis`
from `bone.x_axis` for EVERY bone. A repair of the thumb side alone
leaves the gate roll-sensitive through the FINGERS, and a
roll-invariance control that sweeps only the thumb would pass and hide
it. `test_rolling_the_FINGERS_alone_defeats_a_thumb_only_repair` is that
control, and it is the reason the corrected metric derives both sides.

NO BLENDER. Every quantity here is a head, a tail or a target point, so
there is nothing in the metric a Blender session could tell us that the
committed fixtures cannot. The two roll-only edits are REAL edits to
REAL recorded rest frames -- `lord-zyvrax-hand-rest.json` carries each
bone's `x_axis` and `z_axis` as the rig recorded them -- not assertions
that an edit would have had no effect.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

from factory.motion import digit_axis as da

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs" / "r14" / "ZYVRAX-O4-REPAIR.md"
NAMESPACE = REPO / "builds" / "_agents" / "z20-o4-repair" / "proposed"
PINCH_FIXTURE = (REPO / "tests" / "fixtures" / "motion"
                 / "zyvrax-thumb-pinch-geometry-8.4.0.json")
REST_FIXTURE = (REPO / "tests" / "fixtures" / "motion"
                / "lord-zyvrax-hand-rest.json")

PROPOSED = ("factory/motion/o4.py", "factory/motion/hand.py")

SIDES = ("Left", "Right")
FINGERS = ("Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: The gate's floor. Gary: "The 45 deg minimum is PRESERVED unless
#: evidence FROM THE CORRECTED METRIC proves the threshold itself is
#: wrong. You may not widen it."
O4_FLOOR_DEG = 45.0

#: The corrected reading on 8.4.0-pc-thumb-flesh/f2-tight, derived in the
#: palm frame from `rest_chain_palm_mm` alone. Independently recorded by
#: lane z15-hinge-writer in docs/r14/ZYVRAX-HINGE-CANDIDATE.md as "the
#: fingers' meaned palm-plane flexion hinge (63.093999 deg at identity)",
#: which is what makes this a reproduction and not a fit.
CORRECTED_O4_DEG = 63.093999

#: Every O4 number this lineage has published from the DEFECTIVE
#: implementation. Requirement 8: labelled SUPERSEDED and kept findable,
#: never deleted -- "a superseded number that vanishes comes back".
SUPERSEDED_O4 = {
    87.686072: "Left, 8.4.0/f2-tight, bend_axis (= bone.x_axis = roll); "
               "tests/fixtures/motion/zyvrax-thumb-pinch-geometry-8.4.0"
               ".json sides.Left.opposition.thumb_flexion_plane_deg",
    87.686040: "Right, same file and same defect, sides.Right",
    82.645679: "c19_thumb_final.json final.Left.facts, 1.2.0-pc-wave2 "
               "lineage, promoted 2026-09-02 and ROLLED BACK the same "
               "day as visibly deformed; quoted in test_o4_hardening.py",
    81.957877: "c19_thumb_final.json baseline_facts, same rolled-back "
               "lineage, measured on c16_silhouette.blend",
    61.927197: "HALF-REPAIRED and therefore also superseded: the thumb "
               "operand is the executed hinge but the finger operand is "
               "still the fingers' local X. docs/r14/"
               "ZYVRAX-HINGE-CANDIDATE.md records it beside 63.093999.",
}


# ---------------------------------------------------------------------
# Resolving the proposal
# ---------------------------------------------------------------------

def _doc_payload(rel: str) -> bytes | None:
    """The copy carried inside the committed report, or None."""
    if not DOC.is_file():
        return None
    text = DOC.read_text(encoding="utf-8")
    pattern = (r"<!-- BEGIN PROPOSED " + re.escape(rel)
               + r" -->\n```python\n(.*?)```\n<!-- END PROPOSED "
               + re.escape(rel) + r" -->")
    match = re.search(pattern, text, re.DOTALL)
    if match is None:
        return None
    return match.group(1).encode("utf-8")


def _copies(rel: str) -> dict:
    """Every copy of a proposed file that exists right now, by route."""
    out = {}
    applied = REPO / rel
    if applied.is_file():
        body = applied.read_bytes()
        # hand.py exists either way; only the PATCHED one is a copy of
        # the proposal. The marker is the import the patch introduces.
        if rel != "factory/motion/hand.py" or b"o4 as o4_mod" in body:
            out["applied"] = body
    staged = NAMESPACE / rel
    if staged.is_file():
        out["namespace"] = staged.read_bytes()
    payload = _doc_payload(rel)
    if payload is not None:
        out["doc"] = payload
    return out


def _source(rel: str) -> bytes:
    copies = _copies(rel)
    assert copies, (
        f"no copy of {rel} is reachable: not applied at {REPO / rel}, "
        f"not in {NAMESPACE}, and no payload in {DOC}. The proposal "
        "cannot be tested, so nothing here may report PASS.")
    for route in ("applied", "namespace", "doc"):
        if route in copies:
            return copies[route]
    raise AssertionError("unreachable")


def _load_o4():
    """Import the proposed `o4` module from whichever copy is reachable."""
    body = _source("factory/motion/o4.py")
    spec = importlib.util.spec_from_loader("z20_proposed_o4", loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(NAMESPACE / "factory/motion/o4.py")
    sys.modules.setdefault("z20_proposed_o4", module)
    exec(compile(body, module.__file__, "exec"), module.__dict__)
    return module


O4 = _load_o4()


@pytest.mark.parametrize("rel", PROPOSED)
def test_every_present_copy_of_a_proposed_file_agrees(rel):
    """Route 3 cannot drift away from route 1.

    Otherwise this file certifies the doc's copy while the Lead applies
    a different one -- which is the false-green shape the campaign keeps
    finding, transplanted into the test that was supposed to catch it.
    """
    copies = _copies(rel)
    assert copies, f"{rel} is not reachable by any route"
    digests = {route: hashlib.sha256(body).hexdigest()
               for route, body in copies.items()}
    assert len(set(digests.values())) == 1, (
        f"copies of {rel} disagree: {digests}")


@pytest.mark.parametrize("rel", PROPOSED)
def test_a_proposed_file_is_valid_python_with_no_crlf(rel):
    """`Path.write_text()` emits CRLF on Windows while .gitattributes
    pins LF, and git's index stat cache reports such a file clean."""
    body = _source(rel)
    assert b"\r\n" not in body, f"{rel} carries CRLF line endings"
    ast.parse(body.decode("utf-8"), filename=rel)


# ---------------------------------------------------------------------
# Fixtures: geometry, positions only
# ---------------------------------------------------------------------

def _pinch_doc():
    return json.loads(PINCH_FIXTURE.read_text(encoding="utf-8"))


def _rest_doc():
    return json.loads(REST_FIXTURE.read_text(encoding="utf-8"))


def _palm_point(d):
    return (float(d["F"]), float(d["S"]), float(d["N"]))


def _palm_chain(doc, side, digit, frame=None):
    """A `DigitRest` in palm millimetres. Heads and tails only."""
    rows = doc["sides"][side]["rest_chain_palm_mm"][digit]
    bones = []
    for row in rows:
        bones.append(da.BoneRest(
            name=row["bone"],
            head=_palm_point(row["head_palm"]),
            tail=_palm_point(row["tail_palm"]),
            frame=frame or O4._INERT_FRAME))
    return da.DigitRest(name=digit, bones=tuple(bones))


def _thumb_hinge(doc, side):
    return O4.thumb_opposition_hinge(
        _palm_chain(doc, side, "Thumb"),
        _palm_chain(doc, side, "Index").tip.tail)


def _mean_finger_hinge(doc, side):
    mean = (0.0, 0.0, 0.0)
    for name in FINGERS:
        mean = da.add(mean, O4.finger_flexion_hinge(
            _palm_chain(doc, side, name)))
    return da.unit(mean)


def _fold(deg):
    return deg if deg <= 90.0 else 180.0 - deg


def _o4(doc, side):
    return _fold(math.degrees(da.angle_between(
        _thumb_hinge(doc, side), _mean_finger_hinge(doc, side))))


# ---------------------------------------------------------------------
# (1) The actual executed bend axis used by the pose/driver
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
def test_1_the_thumb_operand_is_the_hinge_the_driver_actually_executes(side):
    """Requirement 1, and it is checkable against a recorded number.

    Since z15-driver-axis's reconciliation the driver asks the anatomy
    contract for the thumb's hinge instead of brute-probing a local
    cardinal (docs/r14/ZYVRAX-DRIVER-AXIS.md). The contract declares
    `elect_closing_axis(Thumb chain, {side}IndexDistal.tail)`, and the
    8.4.0 fixture records the resulting armature-space vector under
    `bend_axes_declared_axis.Thumb.axis_world`. The hinge this metric
    uses, carried out of the palm frame, must BE that vector.
    """
    doc = _pinch_doc()
    pf = doc["sides"][side]["opposition"]["palm_frame"]
    axis = _thumb_hinge(doc, side)
    armature = da.unit(da.add(da.add(
        da.scale(tuple(pf["F"]), axis[0]),
        da.scale(tuple(pf["S"]), axis[1])),
        da.scale(tuple(pf["N"]), axis[2])))
    declared = tuple(
        doc["sides"][side]["bend_axes_declared_axis"]["Thumb"]["axis_world"])
    err = math.degrees(da.angle_between(armature, declared))
    # The fixture stores six decimals; 1e-3 sits three orders above its
    # rounding floor (measured 1.13e-4 / 1.36e-4) and four below the
    # 34.68 deg defect it must separate from.
    assert err < 1.0e-3, (
        f"{side}: the metric's thumb operand is {err} deg from the hinge "
        "the contract declares and the driver executes")


@pytest.mark.parametrize("side", SIDES)
def test_1b_the_thumb_operand_is_NOT_local_x_NEGATIVE_CONTROL(side):
    """The defect, pinned with its size, on the rig that recorded it.

    A silent revert to `bone.x_axis` and a drift in the rig both fail
    here. Measured on the two rest states the fixture carries: local X
    is 34.15 deg (master) / 11.26 deg (c15_solved) from the derived
    hinge -- never zero, on either hand, in either state.
    """
    rest = _rest_doc()
    for state in ("master", "c15_solved"):
        bones = rest["states"][state]["bones"]
        chain = []
        for joint in JOINTS:
            b = bones[side + "Thumb" + joint]
            x, y, z = (tuple(b["x_axis"]), tuple(b["direction"]),
                       tuple(b["z_axis"]))
            chain.append(da.BoneRest(
                name=side + "Thumb" + joint,
                head=tuple(b["head_local"]), tail=tuple(b["tail_local"]),
                frame=tuple(tuple(v[r] for v in (x, y, z))
                            for r in range(3))))
        thumb = da.DigitRest("Thumb", tuple(chain))
        target = tuple(bones[side + "IndexDistal"]["tail_local"])
        hinge = da.elect_closing_axis(thumb, target, normal=None).axis
        local_x = tuple(chain[0].frame[r][0] for r in range(3))
        err = math.degrees(da.angle_between(hinge, local_x))
        assert err > 5.0, (
            f"{state}/{side}: local X is only {err} deg from the driven "
            "hinge -- if this ever became zero the defect would be "
            "invisible and this control would be worthless")


# ---------------------------------------------------------------------
# (2) The declared / derived opposition axis, and WHICH comparison
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
def test_2_the_literal_reading_of_the_ruling_is_VACUOUS_and_is_recorded(side):
    """Requirement 2, stated rather than silently chosen.

    Gary's wording is "distinct from the OPPOSITION DIRECTION". Read
    literally as the contract's declared `opposition_axis`, the metric
    is identically zero -- that declaration IS the thumb's derived
    hinge, same derivation, same target. A gate that reads 0.000113 deg
    on a good hand and 0.000113 deg on a paw gates on nothing.

    So the comparison implemented is the one the gate's own name, unit
    string and docstring all state: `thumb_flexion_plane`, "degrees
    between bend axes", "bend axes must differ" -- the thumb's closing
    hinge against the fingers' meaned flexion hinge. The rejected
    reading is carried in the report with its measurement.
    """
    doc = _pinch_doc()
    pf = doc["sides"][side]["opposition"]["palm_frame"]
    axis = _thumb_hinge(doc, side)
    armature = da.unit(da.add(da.add(
        da.scale(tuple(pf["F"]), axis[0]),
        da.scale(tuple(pf["S"]), axis[1])),
        da.scale(tuple(pf["N"]), axis[2])))
    declared = tuple(
        doc["sides"][side]["bend_axes_declared_axis"]["Thumb"]["axis_world"])
    assert math.degrees(da.angle_between(armature, declared)) < 1.0e-3

    report = _report(doc, side)
    alt = report["alternative_reading"]
    assert alt["measured_deg"] == 0.0
    assert "identically zero" in alt["why_not_implemented"], (
        "the rejected reading is recorded without saying why it was "
        "rejected, which is how a choice becomes invisible")


def _bones_from_palm(doc, side, bend_axes=None):
    """An ARMATURE-space bone dict shaped for `hand.measure_opposition`.

    Reconstructed from the palm rows, so the only inputs are heads,
    tails and the recorded palm frame. `bend_axes` optionally injects
    the field the SUPERSEDED reading uses, which is how the negative
    controls below feed the old operand without touching the new one.
    """
    s = doc["sides"][side]
    pf = s["opposition"]["palm_frame"]
    F, S, N = tuple(pf["F"]), tuple(pf["S"]), tuple(pf["N"])

    def to_arm(d):
        f, sc, n = d["F"] / 1000.0, d["S"] / 1000.0, d["N"] / 1000.0
        return [F[i] * f + S[i] * sc + N[i] * n for i in range(3)]

    out = {}
    for digit, rows in s["rest_chain_palm_mm"].items():
        for row in rows:
            head, tail = to_arm(row["head_palm"]), to_arm(row["tail_palm"])
            delta = [tail[i] - head[i] for i in range(3)]
            length = math.sqrt(sum(x * x for x in delta))
            name = row["bone"].replace(side, "")
            out[name] = {"head": head, "tail": tail,
                         "direction": [x / length for x in delta],
                         "length_mm": length * 1000.0}
            if bend_axes and name in bend_axes:
                out[name]["bend_axis"] = list(bend_axes[name])
    centroid = [0.0, 0.0, 0.0]
    for f in FINGERS:
        head = out[f + "Proximal"]["head"]
        centroid = [centroid[i] + head[i] / 3.0 for i in range(3)]
    palm = s["palm_length_mm"] / 1000.0
    out["Hand"] = {"head": [centroid[i] + N[i] * palm for i in range(3)],
                   "tail": centroid}
    return out


def _frame_for(doc, side):
    from factory.motion import hand as hand_mod
    return hand_mod.palm_frame(_bones_from_palm(doc, side))


def _report(doc, side, bend_axes=None):
    bones = _bones_from_palm(doc, side, bend_axes)
    from factory.motion import hand as hand_mod
    return O4.flexion_plane(bones, hand_mod.palm_frame(bones))


# ---------------------------------------------------------------------
# (3) Both operands in the same canonical palm frame
# ---------------------------------------------------------------------

@pytest.mark.parametrize("side", SIDES)
def test_3_both_operands_live_in_the_same_palm_frame(side):
    """Requirement 3. Not decoration: the two hinges came from
    different constructions, and an angle between vectors expressed in
    two different frames is a plausible wrong answer."""
    doc = _pinch_doc()
    report = _report(doc, side)
    assert "palm frame (F, S, N)" in report["coordinate_frame"]
    for key in ("thumb_hinge_palm", "mean_finger_hinge_palm"):
        vec = report[key]
        assert len(vec) == 3
        assert abs(math.sqrt(sum(x * x for x in vec)) - 1.0) < 1.0e-9, (
            f"{key} is not a unit vector in the palm frame")


@pytest.mark.parametrize("side", SIDES)
def test_3b_the_angle_is_the_same_in_the_palm_frame_and_in_armature_space(side):
    """A change of orthonormal basis cannot move an angle. If it does,
    the palm frame is not orthonormal and every number is suspect."""
    doc = _pinch_doc()
    pf = doc["sides"][side]["opposition"]["palm_frame"]
    F, S, N = tuple(pf["F"]), tuple(pf["S"]), tuple(pf["N"])
    assert abs(da.dot(F, da.cross(S, N)) - 1.0) < 1.0e-8, (
        "the recorded palm frame is not right-handed orthonormal")

    def out(v):
        return da.unit(da.add(da.add(da.scale(F, v[0]), da.scale(S, v[1])),
                              da.scale(N, v[2])))

    thumb, finger = _thumb_hinge(doc, side), _mean_finger_hinge(doc, side)
    in_palm = math.degrees(da.angle_between(thumb, finger))
    in_arm = math.degrees(da.angle_between(out(thumb), out(finger)))
    assert abs(in_palm - in_arm) < 1.0e-6


# ---------------------------------------------------------------------
# (4) Invariance to an equivalent bone-roll-only edit -- REAL EDITS
# ---------------------------------------------------------------------

def _roll_only(bone, deg):
    """A REAL roll-only edit: spin the rest frame about the bone's own
    direction. `head` and `tail` are carried through untouched, so this
    is precisely the edit that moves `x_axis` and moves no anatomy."""
    rot = da.rotation_about(bone.direction, math.radians(deg))
    frame = tuple(
        tuple(da.mat_apply(rot, tuple(bone.frame[r][c] for r in range(3)))[i]
              for c in range(3))
        for i in range(3))
    return da.BoneRest(bone.name, bone.head, bone.tail, frame)


def _real_thumb(rest, state, side):
    bones = rest["states"][state]["bones"]
    chain = []
    for joint in JOINTS:
        b = bones[side + "Thumb" + joint]
        x, y, z = tuple(b["x_axis"]), tuple(b["direction"]), tuple(b["z_axis"])
        chain.append(da.BoneRest(
            name=side + "Thumb" + joint,
            head=tuple(b["head_local"]), tail=tuple(b["tail_local"]),
            frame=tuple(tuple(v[r] for v in (x, y, z)) for r in range(3))))
    return da.DigitRest("Thumb", tuple(chain))


def _x_axis(bone):
    return tuple(bone.frame[r][0] for r in range(3))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("state", ("master", "c15_solved"))
def test_4a_the_roll_only_edit_is_REAL_it_moves_x_axis_and_no_anatomy(
        state, side):
    """Requirement 4's precondition. "A control that only ASSERTS
    invariance proves nothing" -- so first prove the edit is real."""
    thumb = _real_thumb(_rest_doc(), state, side)
    before = thumb.proximal
    after = _roll_only(before, 30.0)
    moved = math.degrees(da.angle_between(_x_axis(before), _x_axis(after)))
    assert moved > 20.0, (
        f"the roll-only edit moved x_axis by only {moved} deg; it is not "
        "exercising the quantity the defect rides on")
    assert after.head == before.head and after.tail == before.tail, (
        "a roll-only edit that moved a head or a tail is not roll-only")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("state", ("master", "c15_solved"))
def test_4b_that_same_edit_does_not_move_the_posed_pad(state, side):
    """The other half of "real": the edit provably does not move the
    thumb the driver poses. The chain is driven about its own derived
    hinge by the pinch curl table and the tip is compared EXACTLY."""
    rest = _rest_doc()
    bones = rest["states"][state]["bones"]
    target = tuple(bones[side + "IndexDistal"]["tail_local"])
    table = (10.0, 40.0, 35.0)          # the pinch probe's thumb table

    def posed_tip(thumb):
        axis = da.elect_closing_axis(thumb, target, normal=None).axis
        pivot = thumb.proximal.head
        point = pivot
        total = 0.0
        for bone, deg in zip(thumb.bones, table):
            total += deg
            rot = da.rotation_about(axis, math.radians(total))
            seg = da.sub(bone.tail, bone.head)
            point = da.add(point, da.mat_apply(rot, seg))
        return point

    thumb = _real_thumb(rest, state, side)
    rolled = da.DigitRest("Thumb", (_roll_only(thumb.bones[0], 30.0),)
                          + thumb.bones[1:])
    assert posed_tip(thumb) == posed_tip(rolled), (
        "the roll-only edit moved the posed pad, so it is not the "
        "no-op edit requirement 4 is about")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("state", ("master", "c15_solved"))
def test_4c_the_SUPERSEDED_reading_moves_under_that_edit_NEGATIVE_CONTROL(
        state, side):
    """The gate as it shipped, driven to failure by the very edit it
    should have ignored. If this ever stops moving, the defect is gone
    from the rig and the repair's premise must be re-measured."""
    rest = _rest_doc()
    bones = rest["states"][state]["bones"]
    index = bones[side + "IndexProximal"]
    finger_x = tuple(index["x_axis"])
    thumb = _real_thumb(rest, state, side)
    before = _fold(math.degrees(
        da.angle_between(_x_axis(thumb.proximal), finger_x)))
    after = _fold(math.degrees(
        da.angle_between(_x_axis(_roll_only(thumb.proximal, 30.0)), finger_x)))
    assert abs(after - before) > 1.0, (
        f"{state}/{side}: the superseded reading moved only "
        f"{abs(after - before)} deg under a 30 deg roll")


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("state", ("master", "c15_solved"))
def test_4d_the_CORRECTED_thumb_operand_does_not_move_under_that_edit(
        state, side):
    """Requirement 4, thumb side. Exact, not within a tolerance: the
    derivation never reads a frame, so there is nothing to be nearly
    invariant about."""
    rest = _rest_doc()
    bones = rest["states"][state]["bones"]
    target = tuple(bones[side + "IndexDistal"]["tail_local"])
    thumb = _real_thumb(rest, state, side)
    rolled = da.DigitRest("Thumb", tuple(_roll_only(b, 137.0)
                                         for b in thumb.bones))
    a = da.elect_closing_axis(thumb, target, normal=None).axis
    b = da.elect_closing_axis(rolled, target, normal=None).axis
    assert a == b, f"{state}/{side}: the derived hinge moved under a roll"


@pytest.mark.parametrize("side", SIDES)
def test_4e_rolling_the_FINGERS_alone_defeats_a_thumb_only_repair(side):
    """THE TRAP THIS FILE EXISTS TO NAME.

    The thumb is not touched. Only the three fingers are rolled, and
    only the operand a thumb-only repair would have left reading
    `x_axis`. Measured over a +/-180 deg finger roll on this rig the
    half-repaired gate swings across roughly 18.6 -> 90.0 deg and about
    half of all finger rolls clear the 45 deg floor -- so a
    roll-invariance control that swept only the thumb would have passed
    and hidden it.
    """
    doc = _pinch_doc()
    thumb = _thumb_hinge(doc, side)
    readings = []
    for deg in range(-180, 181, 5):
        mean = (0.0, 0.0, 0.0)
        for name in FINGERS:
            chain = _palm_chain(doc, side, name)
            direction = chain.proximal.direction
            frame = da.frame_from_roll(direction, math.radians(deg))
            mean = da.add(mean, frame[0])       # frame[0] IS the x_axis
        readings.append(_fold(math.degrees(
            da.angle_between(thumb, da.unit(mean)))))
    span = max(readings) - min(readings)
    cleared = sum(1 for r in readings if r >= O4_FLOOR_DEG) / len(readings)
    assert span > 60.0, (
        f"{side}: a finger-roll sweep moved the half-repaired gate only "
        f"{span} deg; the trap this test guards is not being exercised")
    assert 0.2 < cleared < 0.9, (
        f"{side}: {cleared:.2%} of finger rolls clear the floor -- the "
        "half repair is gameable in both directions and that is the point")


@pytest.mark.parametrize("side", SIDES)
def test_4f_the_CORRECTED_metric_is_untouched_by_that_same_finger_roll(side):
    """Requirement 4, finger side, and the answer to the trap above."""
    doc = _pinch_doc()
    base = _o4(doc, side)
    for deg in (-180.0, -37.0, 15.0, 90.0, 180.0):
        # The corrected finger operand is built from head and tail, so
        # rolling a frame is not even an input it has. Re-derive under a
        # deliberately different bone frame to show the frame is inert.
        frame = da.frame_from_roll((0.0, 1.0, 0.0), math.radians(deg))
        mean = (0.0, 0.0, 0.0)
        for name in FINGERS:
            mean = da.add(mean, O4.finger_flexion_hinge(
                _palm_chain(doc, side, name, frame=frame)))
        value = _fold(math.degrees(da.angle_between(
            _thumb_hinge(doc, side), da.unit(mean))))
        assert value == base, (
            f"{side}: the corrected reading moved to {value} from {base}")


@pytest.mark.parametrize("side", SIDES)
def test_4g_randomising_every_bend_axis_field_changes_nothing(side):
    """The field the defect rode on, fed garbage through the real
    `hand.measure_opposition` entry point. The corrected value must not
    notice; the superseded one must."""
    doc = _pinch_doc()
    clean = _report(doc, side)["thumb_flexion_plane_deg"]
    garbage = {}
    seed = 1
    for digit in ("Thumb",) + FINGERS:
        for joint in JOINTS:
            seed = (seed * 1103515245 + 12345) % 2147483648
            t = seed / 2147483648.0
            garbage[digit + joint] = da.unit(
                (math.cos(7.0 * t), math.sin(11.0 * t), math.cos(13.0 * t)))
    dirty = _report(doc, side, bend_axes=garbage)["thumb_flexion_plane_deg"]
    assert dirty == clean, (
        f"{side}: injecting random bend_axis values moved the corrected "
        f"reading from {clean} to {dirty}")


def test_4h_the_proposed_module_never_reads_a_roll_bearing_field():
    """Structural, against the real AST rather than a string search.

    A metric that cannot name `bend_axis`, `x_axis`, `roll` or
    `matrix_local` cannot be gamed through one.
    """
    tree = ast.parse(_source("factory/motion/o4.py").decode("utf-8"))
    banned = {"bend_axis", "x_axis", "z_axis", "matrix_local", "roll",
              "align_roll", "roll_of", "frame_from_roll"}
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in banned:
            hits.append(node.attr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            continue                       # prose may DISCUSS the defect
        if isinstance(node, ast.Name) and node.id in banned:
            hits.append(node.id)
    assert hits == [], (
        f"the corrected metric reads roll-bearing fields: {sorted(set(hits))}")


# ---------------------------------------------------------------------
# (5) Left and Right derived independently
# ---------------------------------------------------------------------

def test_5_left_and_right_are_derived_independently():
    """Requirement 5. Both sides come out of their OWN recorded rows;
    neither is produced from the other, and no componentwise mirror is
    applied anywhere -- "a rotation axis is a PSEUDO-VECTOR"."""
    doc = _pinch_doc()
    left, right = _thumb_hinge(doc, "Left"), _thumb_hinge(doc, "Right")
    # Independently derived and NOT componentwise equal...
    assert left != right
    # ...but they are the same anatomy, and the pseudo-vector rule says
    # so: reflect across the palm frame's S axis and negate.
    reflected = (-right[0], right[1], -right[2])
    for i in range(3):
        assert abs(reflected[i] - left[i]) < 1.0e-6, (
            "the two independently derived hinges do not satisfy "
            "reflect_S(axis_Right) == -axis_Left, so one of them is wrong")
    assert _o4(doc, "Left") == pytest.approx(_o4(doc, "Right"), abs=1.0e-6)


@pytest.mark.parametrize("side", SIDES)
def test_5b_handedness_is_settled_by_where_the_pad_travels(side):
    """Never by inspecting signs. A positive rotation about the thumb's
    hinge must carry the thumb tip TOWARD the index pad; a positive
    rotation about a finger's hinge must carry that fingertip VOLAR."""
    doc = _pinch_doc()
    thumb = _palm_chain(doc, side, "Thumb")
    target = _palm_chain(doc, side, "Index").tip.tail
    axis = _thumb_hinge(doc, side)
    pivot = thumb.proximal.head
    reach = da.sub(thumb.tip.tail, pivot)
    step = math.radians(5.0)
    moved = da.add(pivot, da.mat_apply(da.rotation_about(axis, step), reach))
    assert da.length(da.sub(moved, target)) < da.length(
        da.sub(thumb.tip.tail, target)), (
        f"{side}: a positive rotation about the thumb hinge moves the "
        "tip AWAY from the index pad")

    for name in FINGERS:
        chain = _palm_chain(doc, side, name)
        hinge = O4.finger_flexion_hinge(chain)
        pivot = chain.proximal.head
        reach = da.sub(chain.tip.tail, pivot)
        after = da.add(pivot, da.mat_apply(
            da.rotation_about(hinge, step), reach))
        assert after[2] > chain.tip.tail[2], (
            f"{side}/{name}: a positive rotation about the flexion hinge "
            "carries the fingertip AWAY from the palm")


# ---------------------------------------------------------------------
# (6) The 45 degree minimum is preserved
# ---------------------------------------------------------------------

def test_6_the_45_degree_floor_is_unchanged_in_the_proposal():
    """Requirement 6, and the anti-threshold-widening control.

    "You may not widen it." The proposed `hand.py` must still carry
    exactly `"limit": 45.0` for `thumb_flexion_plane`, and the 5 mm
    pinch ceiling must be untouched beside it.
    """
    body = _source("factory/motion/hand.py").decode("utf-8")
    block = re.search(
        r'"thumb_flexion_plane":\s*\{(.*?)\}', body, re.DOTALL)
    assert block, "thumb_flexion_plane is no longer a declared threshold"
    assert '"kind": "ge"' in block.group(1), "O4 is no longer a lower bound"
    assert '"limit": 45.0' in block.group(1), (
        f"the O4 floor was changed: {block.group(1)!r}")
    pinch = re.search(r'"thumb_pinch_gap":\s*\{(.*?)\}', body, re.DOTALL)
    assert pinch and '"limit": 5.0' in pinch.group(1), (
        "the 5 mm pinch ceiling moved; this lane may not touch it")


@pytest.mark.parametrize("side", SIDES)
def test_6b_the_corrected_metric_offers_no_evidence_to_move_the_floor(side):
    """The corrected reading CLEARS 45 comfortably on this rig, so
    nothing measured here argues the threshold itself is wrong. If this
    ever fails, that is Gary's call and not this lane's."""
    value = _o4(_pinch_doc(), side)
    assert value == pytest.approx(CORRECTED_O4_DEG, abs=1.0e-5)
    assert value >= O4_FLOOR_DEG


# ---------------------------------------------------------------------
# (7) Positive, negative and missing-evidence controls
# ---------------------------------------------------------------------

def _synthetic(thumb_out_of_plane_deg, thumb_s_mm=12.0):
    """A four-digit hand in palm millimetres, thumb lifted out of the
    finger plane by a chosen angle. At 0 deg it is a PAW: a fourth
    finger wearing the thumb's name."""
    rows = {}
    for name, s_mm in (("Index", -37.0), ("Middle", 0.0), ("Little", 36.0)):
        head, seg = (0.0, s_mm, 0.0), (22.0, 0.0, 0.0)
        chain = []
        for joint in JOINTS:
            tail = tuple(head[i] + seg[i] for i in range(3))
            chain.append({"bone": name + joint,
                          "head_palm": dict(zip("FSN", head)),
                          "tail_palm": dict(zip("FSN", tail))})
            head = tail
        rows[name] = chain
    theta = math.radians(thumb_out_of_plane_deg)
    head = (-34.0, 15.0, 0.0)
    seg = (30.0 * math.cos(theta), thumb_s_mm,
           30.0 * math.sin(theta))
    chain = []
    for joint in JOINTS:
        tail = tuple(head[i] + seg[i] for i in range(3))
        chain.append({"bone": "Thumb" + joint,
                      "head_palm": dict(zip("FSN", head)),
                      "tail_palm": dict(zip("FSN", tail))})
        head = tail
    rows["Thumb"] = chain
    return {"sides": {"Left": {"rest_chain_palm_mm": rows,
                               "palm_length_mm": 120.0}}}


def test_7a_POSITIVE_the_real_rig_is_measurable_and_clears_the_floor():
    """The only NON-synthetic subject available: 8.4.0-pc-thumb-flesh."""
    for side in SIDES:
        value = _o4(_pinch_doc(), side)
        assert value == pytest.approx(CORRECTED_O4_DEG, abs=1.0e-5)
        assert value >= O4_FLOOR_DEG


def test_7b_NEGATIVE_A_PLANAR_PAW_SCORES_THE_MAXIMUM_THIS_IS_THE_BLOCKER():
    """THE FINDING THIS LANE MUST REPORT LOUDLY, NOT ROUTE AROUND.

    Once BOTH operands are honestly derived, the `>= 45 deg` LOWER bound
    stops refusing the fake it exists to refuse. A perfectly planar paw
    -- a fourth finger wearing the thumb's name -- scores EXACTLY
    90.000000 deg, the maximum the metric can return, and clears the
    floor by the largest possible margin.

    It is structural, not a fixture artefact. If the thumb chain and its
    target are coplanar with the fingers then `cross(reach, toward)` IS
    the palm normal, and every finger flexion hinge `cross(dir, N)` lies
    exactly in the palm plane, so the angle is exactly 90 deg for ANY
    such paw.

    So this lane does NOT re-point the gate onto the corrected metric.
    Gary's brief: "If the corrected metric says 45 is wrong, say so with
    the measurement and stop -- that is Gary's call, not yours."
    """
    value = _o4(_synthetic(0.0), "Left")
    assert value == 90.0, (
        f"a planar paw read {value} deg; the structural argument in this "
        "docstring no longer holds and the finding must be re-derived")
    assert value >= O4_FLOOR_DEG


def test_7b2_the_corrected_reading_FALLS_as_opposition_RISES():
    """The falsification, driven across the whole range rather than at
    one point. On the paw family -- lift the thumb out of the finger
    plane and change nothing else -- the roll-free reading decreases
    monotonically while O1 increases. A LOWER bound on a quantity that
    falls as the hand gets better is pointing the wrong way."""
    for s_mm, crosses in ((0.0, True), (12.0, False)):
        previous = None
        readings = {}
        for oop in (0.0, 5.0, 10.0, 20.0, 30.0, 50.0):
            value = _o4(_synthetic(oop, thumb_s_mm=s_mm), "Left")
            readings[oop] = value
            if previous is not None:
                assert value < previous, (
                    f"S={s_mm}: the reading ROSE from {previous} to {value} "
                    f"at {oop} deg of opposition; the monotonicity this "
                    "finding rests on is gone and must be re-measured")
            previous = value
        assert readings[0.0] == 90.0, (
            f"S={s_mm}: a planar paw read {readings[0.0]}, not 90")
        # The straight-out paw family (S=0) is the one `paw_hand()` uses.
        # It falls THROUGH the floor: 90.000000 -> 15.148483 across
        # 0 -> 50 deg of opposition, crossing 45 at about O1 = 12 deg.
        # The splayed family does not cross, and both fall. Where the
        # crossing lands is geometry-dependent; that it falls at all is
        # what condemns a LOWER bound.
        assert (readings[50.0] < O4_FLOOR_DEG) is crosses, (
            f"S={s_mm}: the 50 deg reading is {readings[50.0]}")
        assert readings[50.0] < readings[0.0] - 40.0, (
            f"S={s_mm}: the fall is only "
            f"{readings[0.0] - readings[50.0]} deg")


def test_7b3_the_roll_free_reading_is_reported_and_NEVER_gated():
    """The refusal to weaken, made structural.

    The corrected value ships under its own key and no threshold reads
    it. Wiring it to `>= 45` would let every paw through O4, and §5 of
    the worker protocol forbids weakening a gate exactly as firmly as it
    forbids tuning one.
    """
    body = _source("factory/motion/hand.py").decode("utf-8")
    assert "thumb_flexion_plane_roll_free_deg" in body
    thresholds = re.search(r"DEFAULT_OPPOSITION_THRESHOLDS = \{(.*?)\n\}",
                           body, re.DOTALL)
    assert thresholds, "the threshold table is gone"
    assert "roll_free" not in thresholds.group(1), (
        "the roll-free reading is wired to a gate; on this evidence that "
        "would pass every planar paw")
    facts = {spec["fact"] for spec in
             re.findall(r'"fact": "(\w+)"', body) and
             [{"fact": f} for f in re.findall(r'"fact": "(\w+)"', body)]}
    assert "thumb_flexion_plane_roll_free_deg" not in facts


def test_7c_MISSING_EVIDENCE_is_unmeasured_and_never_a_fallback():
    """An absence is not a pass, and it is specifically not a quiet
    return to `bend_axis` -- falling back to the defective operand is
    how a repaired gate goes on reporting the defect."""
    from factory.motion import hand as hand_mod
    doc = _pinch_doc()
    bones = _bones_from_palm(doc, "Left")
    frame = hand_mod.palm_frame(bones)
    assert _report(doc, "Left")["thumb_flexion_plane_deg"] is not None

    for dropped in ("ThumbDistal", "MiddleIntermediate", "IndexDistal"):
        crippled = {k: v for k, v in bones.items() if k != dropped}
        report = O4.flexion_plane(crippled, frame)
        assert report["thumb_flexion_plane_deg"] is None, (
            f"dropping {dropped} still produced a number")
        assert report["unmeasured_because"], (
            f"dropping {dropped} produced no reason")

    # And a bend_axis on every bone does NOT rescue it.
    axes = {d + j: (1.0, 0.0, 0.0) for d in ("Thumb",) + FINGERS
            for j in JOINTS}
    bones2 = _bones_from_palm(doc, "Left", bend_axes=axes)
    del bones2["ThumbDistal"]
    assert O4.flexion_plane(bones2, frame)["thumb_flexion_plane_deg"] is None


def test_7d_an_unmeasured_o4_refuses_the_certificate():
    """The gate wiring, not just the number: UNMEASURED must refuse
    exactly as red does."""
    from factory.motion import hand as hand_mod
    facts = {"thumb_opposition_deg": 32.0,
             "thumb_opposition_margin_ratio": 7.0,
             "thumb_base_proximal_fraction": -0.28,
             "thumb_flexion_plane_deg": None,
             "thumb_pinch_gap_mm": 4.0}
    rows = hand_mod.evaluate_opposition(facts)
    assert rows["thumb_flexion_plane"]["status"] == hand_mod.UNMEASURED


# ---------------------------------------------------------------------
# (8) Historical results stay labelled SUPERSEDED / NON-AUTHORITATIVE
# ---------------------------------------------------------------------

def test_8a_the_superseded_reading_is_labelled_where_it_is_still_read():
    """Requirement 8: do not delete, label.

    `thumb_flexion_plane_deg` is still the gated key, so it cannot be
    removed -- but the file must say, in as many words and next to the
    key itself, that the number is the defective roll reading.
    """
    body = _source("factory/motion/hand.py").decode("utf-8")
    assert "SUPERSEDED / NON-AUTHORITATIVE" in body
    assert "2026-09-05" in body, (
        "the ruling that superseded this reading is not cited beside it")
    block = body.split('"thumb_flexion_plane_deg": (')[0][-700:]
    assert "SUPERSEDED" in block, (
        "the gated key is not labelled where a reader will meet it")


def test_8b_every_published_o4_number_is_registered_with_its_producer():
    """"A superseded number that vanishes comes back." Each is kept
    here with the file and lineage that produced it, so a stray 87.6861
    in a future report can be identified rather than re-derived."""
    assert len(SUPERSEDED_O4) == 5
    for value, why in SUPERSEDED_O4.items():
        assert isinstance(value, float) and value > 0.0
        assert len(why) > 40, f"{value} is registered without a producer"
    assert CORRECTED_O4_DEG not in SUPERSEDED_O4


def test_8c_the_corrected_and_the_half_repaired_readings_are_distinct():
    """61.927197 is NOT the repair. Its thumb operand is the executed
    hinge but its finger operand is still the fingers' local X, so it is
    the half repair the trap above shows is still gameable. The two
    differ by 1.17 deg, and ZYVRAX-HINGE-CANDIDATE records both."""
    half = 61.927197
    assert abs(CORRECTED_O4_DEG - half) == pytest.approx(1.166802, abs=1e-6)
    assert half in SUPERSEDED_O4


# ---------------------------------------------------------------------
# The single-hinge impossibility must not silently disappear
# ---------------------------------------------------------------------

def test_the_single_hinge_impossibility_already_used_the_HONEST_instrument():
    """The brief: "Your repair must not silently make that result
    disappear."

    It does not, and the reason is checkable rather than argued. The
    fixture that proves the impossibility --
    `tests/unit/motion/test_hinge_candidate.py` -- already derives BOTH
    operands from positions: `_derived_hinge` is
    `elect_closing_axis`, and `_mean_finger_bend_axis` is
    `unit(cross(proximal_direction, PALM_N))` meaned. So it was already
    measuring what this lane makes the gate measure, and the corrected
    metric leaves its verdict exactly where it was.
    """
    src = (REPO / "tests" / "unit" / "motion"
           / "test_hinge_candidate.py").read_text(encoding="utf-8")
    assert "_mean_finger_bend_axis" in src
    body = src.split("def _mean_finger_bend_axis")[1].split("\ndef ")[0]
    assert "PALM_N" in body and "_cross" in body, (
        "the impossibility fixture's finger operand is no longer the "
        "position-derived flexion hinge; the two results are no longer "
        "comparable and that is a finding, not a pass")
    for banned in ("bend_axis", "x_axis"):
        assert banned not in body, (
            f"the impossibility fixture's finger operand reads {banned}")


@pytest.mark.parametrize("side", SIDES)
def test_the_corrected_metric_reproduces_an_independently_recorded_figure(side):
    """Lane z15-hinge-writer recorded "the fingers' meaned palm-plane
    flexion hinge (63.093999 deg at identity)" in
    docs/r14/ZYVRAX-HINGE-CANDIDATE.md, from its own code on its own
    route. This lane's implementation reproduces it to six decimals on
    both hands. Agreement at 1e-6 is what makes this a reproduction
    rather than a fit."""
    assert _o4(_pinch_doc(), side) == pytest.approx(
        CORRECTED_O4_DEG, abs=1.0e-5)
    doc = (REPO / "docs" / "r14"
           / "ZYVRAX-HINGE-CANDIDATE.md").read_text(encoding="utf-8")
    assert "63.093999" in doc, (
        "the independently recorded figure is gone from the record that "
        "corroborates this lane")
