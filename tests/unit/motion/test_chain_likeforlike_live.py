"""Rebuild both ends of the promoted chain and re-read the verdict.

`test_chain_likeforlike` pins `docs/chain-likeforlike.json` without
needing Blender, which is what makes the numbers assertable on a
checkout that has no `builds/`. This is the run those numbers came
out of: the same five stages, at the same recovered parameters, twice,
through the real pinned Blender 4.5.12.

WHY BOTH LANES AND NOT JUST THE CANDIDATE. The parameterisation moves
the numbers on its own -- `self_intersections` alone goes from 53 on
the promoted build to the 500s at these parameters, because the
current `c15_hand_opposition` applies the thenar/web/palm geometry the
shipped one only DECLARED. A candidate row measured here against a
reference row measured elsewhere would be reading that difference as
if it were the repair. The control is the same chain with one switch
flipped, so the only thing left between the two rows is the switch.

Skips rather than fakes when gitignored `builds/_work` is absent --
same argument as `test_wrist_roll_carry_live` and
`test_mesh_integrity_live`. Blender is capacity 1 on this machine, so
this is marked `blender` and runs at a lane boundary, not in the inner
loop.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from factory.motion.gates import GATE_LIBRARY, FAIL, PASS

REPO_ROOT = Path(__file__).resolve().parents[3]
DRIVER = REPO_ROOT / "tools" / "af" / "chain_likeforlike.py"
EVIDENCE = REPO_ROOT / "docs" / "chain-likeforlike.json"


def _load_driver():
    spec = importlib.util.spec_from_file_location(
        "_chain_likeforlike", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_driver = _load_driver()

_live_only = pytest.mark.skipif(
    not _driver.MASTER.is_file(),
    reason="builds/_work is gitignored and absent from this checkout; the "
           "chain can only be run against the master blend that lives "
           "there, so this is a live integration check")

pytestmark = [pytest.mark.blender, pytest.mark.live_evidence, _live_only]

SWEEP = "hand.opposition"
GESTURES = "hand.gestures"


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory) -> dict:
    """Both lanes, built into a FRESH directory.

    A previous lane lost a run because a later pass overwrote its
    outputs in place. The driver refuses a non-empty output root for
    that reason, and `tmp_path_factory` gives it one that cannot
    collide with a run somebody is still reading.
    """
    out = tmp_path_factory.mktemp("chain") / "run"
    code = _driver.main(["--out", str(out)])
    assert code == 0, f"chain_likeforlike exited {code}"
    result = json.loads(
        (out / "chain_likeforlike.json").read_text(encoding="utf-8"))
    for name, lane in result["lanes"].items():
        assert lane["outcome"] == "OK", (name, lane)
        for stage in lane["stages"]:
            assert stage["exit_code"] == 0, (name, stage["stem"])
            assert stage["blend_sha256"], (name, stage["stem"])
    return result


#: Each lane is recorded TWICE in the evidence: the row as a
#: brute-probed driver measured it, and this block as the same lane
#: measures once the driver uses the axis the contract declares.
REBUILT_KEY = "rebuilt_on_declared_axis_2026_09_04"


@pytest.fixture(scope="module")
def committed() -> dict:
    """The CURRENT expected figures, which are not the historic row.

    `docs/chain-likeforlike.json` records each lane twice on purpose.
    The row itself is what a driver that BRUTE-PROBED a local cardinal
    for the thumb hinge measured; `rebuilt_on_declared_axis_2026_09_04`
    is what the same lane measures once z15-driver-axis makes it use
    the axis the CONTRACT declares, 11.26 deg away.

    The doc says in its own words that the rows were deliberately not
    overwritten -- "that test is red and its redness is the correct
    signal: the evidence predates a driver fix". The signal has been
    read: the driver fix is at HEAD, the live rebuild reproduces the
    rebuilt figures exactly, and continuing to compare against the
    pre-fix row asserts that a superseded driver is current truth.

    So the current expectation is the rebuilt block where one exists,
    and the row where none does. THE HISTORIC ROW IS NOT DELETED -- it
    stays in the document as provenance, and
    `test_the_historic_rows_are_preserved` below asserts it.
    """
    rows = json.loads(EVIDENCE.read_text(encoding="utf-8"))["rows"]
    current = {}
    for name, row in rows.items():
        merged = dict(row)
        merged.update(row.get(REBUILT_KEY) or {})
        current[name] = merged
    return current


def _row(lane: dict) -> dict:
    integrity = lane["measurement"]["integrity"]
    return {"opp": integrity["hands"][SWEEP],
            "ges": integrity["hands"][GESTURES],
            "axes": lane["measurement"]["axes"]}


def test_the_wrist_correction_happens_in_both_lanes(rebuilt):
    """`wrist_carries_roll` selects the representation, never the fix.

    If the control had a smaller rotation than the candidate then the
    comparison below would be measuring two different corrections
    rather than two ways of applying one.
    """
    wrists = {}
    for name, lane in rebuilt["lanes"].items():
        stage = [s for s in lane["stages"]
                 if s["stage"] == "c12_arm_structure"][0]
        wrists[name] = stage["wrist"]
        assert stage["wrist"]["applied"]["wrist"] is True, name
        assert stage["wrist"]["before_deviation_deg"] == 15.462, name
        assert stage["wrist"]["after_deviation_deg"] == 0.0, name
    assert (wrists["control"]["moves"] == wrists["candidate"]["moves"])
    assert wrists["control"]["carries_roll"] is False
    assert wrists["candidate"]["carries_roll"] is True


def test_the_frames_carry_rigidly_only_in_the_candidate(rebuilt):
    """Zero is a rigid carry, and the shipped path was nowhere near it.

    A ratio against the control, not a tolerance somebody chose:
    whatever residual float32 head and tail leave on a short digit
    bone, it must be orders of magnitude below the drift that
    re-elected Little's axis.
    """
    def carry(name):
        stage = [s for s in rebuilt["lanes"][name]["stages"]
                 if s["stage"] == "c12_arm_structure"][0]
        return stage["wrist"]["frame_carry_error_deg"]

    control, candidate = carry("control"), carry("candidate")
    for side in ("Left", "Right"):
        assert control[side]["worst_deg"] > 5.0, (side, control[side])
        assert candidate[side]["worst_deg"] * 100.0 < control[side][
            "worst_deg"], (side, candidate[side], control[side])


def test_the_gate_separates_the_two_lanes(rebuilt):
    """The answer, evaluated through the library rather than by eye.

    Control FAILs at the opposition sweep and the candidate PASSes,
    with everything else in the chain identical. That is the repair
    surviving four downstream stages.
    """
    gate = GATE_LIBRARY["no_digit_interpenetration"]
    rows = {n: _row(l) for n, l in rebuilt["lanes"].items()}

    control = gate.evaluate({"hands": rows["control"]["opp"]})
    assert control["status"] == FAIL, control
    assert control["measured"] == 2, control

    for sweep_key in ("opp", "ges"):
        verdict = gate.evaluate({"hands": rows["candidate"][sweep_key]})
        assert verdict["status"] == PASS, (sweep_key, verdict)
        assert verdict["measured"] == 0, sweep_key
    assert rows["candidate"]["opp"][
        "worst_distal_cross_digit_overlap_mm"] == 0.0


def test_little_elects_z_only_in_the_candidate(rebuilt):
    """The discriminator, read on the FINISHED blend.

    Little+Middle is the tightest pair under either election, so the
    gap cannot discriminate and the axis is what does. This is the
    first time it has been read four stages downstream of c12.
    """
    rows = {n: _row(l) for n, l in rebuilt["lanes"].items()}
    for side in ("Left", "Right"):
        assert rows["candidate"]["axes"][side]["Little"][0] == "Z", side
        assert rows["control"]["axes"][side]["Little"][0] == "X", side
        for digit in ("Index", "Middle", "Thumb"):
            assert (rows["candidate"]["axes"][side][digit][0]
                    == rows["control"]["axes"][side][digit][0]), (side, digit)


def test_the_four_digit_contract_holds_on_both_lanes(rebuilt):
    """Four digits and no Ring, on the blends actually measured."""
    for name, lane in rebuilt["lanes"].items():
        hands = lane["measurement"]["integrity"]["hands"]
        for sweep in (SWEEP, GESTURES):
            assert hands[sweep]["digits_measured"] == [
                "Index", "Little", "Middle", "Thumb"], (name, sweep)
            assert hands[sweep]["undeclared_digits_measured"] == [], (
                name, sweep)
            assert hands[sweep]["declared_digits_not_measured"] == [], (
                name, sweep)


def test_the_rebuild_agrees_with_the_committed_evidence(rebuilt, committed):
    """`docs/chain-likeforlike.json` is this run, not a claim about it.

    Blend BYTES are not reproducible -- a `.blend` write is not
    deterministic on this toolchain and never has been -- so the
    agreement asserted is on the MEASUREMENTS, which is what the
    document says anything about.
    """
    for name in ("control", "candidate"):
        row = _row(rebuilt["lanes"][name])
        want = committed[name]
        assert row["opp"]["distal_cross_digit_self_intersections"] == want[
            "dx"], name
        assert row["opp"]["worst_distal_cross_digit_overlap_mm"] == want[
            "worst_distal_cross_digit_overlap_mm"], name
        assert row["ges"]["distal_cross_digit_self_intersections"] == want[
            "gest"], name
        assert row["opp"]["self_intersections"] == want[
            "self_intersections"], name
        assert row["opp"]["thumb_pinch_gap_mm"] == want[
            "thumb_pinch_gap_mm"], name
        assert row["axes"] == want["axes"], name


def test_the_historic_rows_are_preserved(committed):
    """555 is not deleted. It is history, and history is evidence.

    The pre-fix figures stay in the document beside the current ones.
    Overwriting them would destroy the record of WHAT THE DRIVER FIX
    CHANGED, which is the only reason anyone can tell the two apart.
    """
    rows = json.loads(EVIDENCE.read_text(encoding="utf-8"))["rows"]
    assert rows["control"]["self_intersections"] == 555
    assert rows["candidate"]["self_intersections"] == 512
    for name in ("control", "candidate"):
        assert REBUILT_KEY in rows[name], name


def test_a_stale_measurement_cannot_become_current_truth(committed):
    """THE NEGATIVE CONTROL, and the reason this class exists.

    The failure mode is not "the numbers disagree". It is a SUPERSEDED
    measurement being read as the present one -- the same shape as
    every other `record_not_live` member. If the rebuilt block were
    ever dropped, `committed()` would silently fall back to the pre-fix
    row and this suite would go green while asserting that a driver
    replaced eighteen months ago is current.

    So: the current expectation must actually differ from the historic
    row wherever the driver fix moved a number. If it stops differing,
    the merge has stopped happening.
    """
    rows = json.loads(EVIDENCE.read_text(encoding="utf-8"))["rows"]
    moved = 0
    for name, row in rows.items():
        rebuilt = row.get(REBUILT_KEY) or {}
        for key, value in rebuilt.items():
            if row.get(key) != value:
                assert committed[name][key] == value, (name, key)
                assert committed[name][key] != row[key], (name, key)
                moved += 1
    assert moved >= 4, (
        f"only {moved} figures differ between the historic rows and the "
        f"rebuilt blocks; the driver correction is documented as moving "
        f"self_intersections and cross_digit_self_intersections on both "
        f"lanes, so a smaller number means the merge is not happening")
