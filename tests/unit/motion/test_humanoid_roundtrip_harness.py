"""The synthetic humanoid round-trip harness (package B5).

unity/tests/HumanoidRoundTrip/HumanoidRoundTripTests.cs builds a humanoid at
run time, one variable per case, and records what a GetHumanPose ->
SetHumanPose of the same struct does to the UpperArm roll (README.md next to
it maps each case to H-roll / H-plane / H-ref / H-dist). This wrapper NEVER
launches anything: it reads the latest `python -m tools.af.unity_tests
lord-z-replay-r1` receipt (unity_port_evidence) and FAILS with PENDING when no
run covers the current sources.

What it checks on the emitted JSON is only what the C# asserts (the laws of
the setup) plus completeness: every case the sources declare was emitted and
measured. The twist muscles and rolls are Unity's answer and are RECORDED,
never asserted -- `roundtrip_table()` returns them for the reader.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import unity_port_evidence as E

HARNESS = "humanoid_roundtrip"
SOURCE = E.REPO / "unity" / "tests" / "HumanoidRoundTrip" / "HumanoidRoundTripTests.cs"
README = SOURCE.parent / "README.md"
CASE = re.compile(r'RoundTrip\("([a-z0-9_]+)"\)$')


def case_ids() -> list:
    """Every case the sources declare: the RoundTrip TestCases plus `identity`."""
    ids = [m.group(1) for n in E.expected_for(HARNESS) for m in [CASE.search(n)] if m]
    return ids + ["identity"]


def roundtrip_table(out: Path) -> dict:
    """case id -> {side: (bind Arm Twist, bind Forearm Twist, UpperArm axial deg,
    LowerArm axial deg, Hand total deg)} from one run's output directory."""
    table = {}
    for cid in case_ids():
        doc = json.loads((out / (cid + ".json")).read_text(encoding="utf-8"))
        table[cid] = {side: (s["bind_arm_twist"], s["bind_forearm_twist"],
                             s["roundtrip"]["UpperArm"]["axial_deg"], s["roundtrip"]["LowerArm"]["axial_deg"],
                             s["roundtrip"]["Hand"]["total_deg"])
                      for side, s in doc["sides"].items()}
    return table


def test_every_case_is_documented_in_the_readme():
    """Python-only: nothing is launched and no run is needed."""
    text = README.read_text(encoding="utf-8")
    source = SOURCE.read_text(encoding="utf-8")
    for cid in case_ids():
        assert '"%s"' % cid in source, cid
        # the README names grouped ids as a_roll_0/20/45/90: match the stem
        stem = re.sub(r"_(\d+)(_\d+)?$", "", cid)
        assert cid in text or stem in text, "README.md does not list case %s" % cid


def test_the_round_trip_laws_hold_in_unity_and_every_case_was_measured():
    receipt = E.require_passed(HARNESS)
    out = Path(receipt.get("out_dir") or "") / HARNESS
    if not out.is_dir():
        pytest.fail(E.PENDING + " (the latest run emitted no round-trip output: %s)" % out)
    for cid in case_ids():
        path = out / (cid + ".json")
        assert path.is_file(), "the Unity run did not emit %s" % path
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["case"] == cid and doc["measured"] is True, cid
        assert doc["avatar_valid"] is True and doc["avatar_human"] is True, cid
        # recorded, NOT invariants of Unity's round trip (run 20260929T072108Z): a bend
        # outside the forward plane moves joints 1-3 mm, a re-split roll reads back halved
        for key in ("position_error_mm_max", "muscle_readback_max_abs"):
            assert isinstance(doc[key], (int, float)), (cid, key)
        assert set(doc["sides"]) == {"Left", "Right"}, cid
        for side, s in doc["sides"].items():
            assert s["roundtrip"]["Hand"]["total_deg"] < 0.05, (cid, side)
            for key in ("bind_arm_twist", "bind_forearm_twist", "reference_arm_twist", "reference_forearm_twist"):
                assert isinstance(s[key], (int, float)), (cid, side, key)
    ident = json.loads((out / "identity.json").read_text(encoding="utf-8"))
    for side, s in ident["sides"].items():
        for seg in ("UpperArm", "LowerArm", "Hand"):
            assert s["roundtrip"][seg]["total_deg"] < 0.01, (side, seg)
    assert roundtrip_table(out)  # readable end to end


def _axial(out, cid, seg="UpperArm", side="Left"):
    doc = json.loads((out / (cid + ".json")).read_text(encoding="utf-8"))
    return doc["sides"][side]["roundtrip"][seg]["axial_deg"], doc["sides"][side]


def test_unity_writes_the_upper_arm_roll_as_reference_roll_plus_distributed_bend_plane_twist():
    """The package B law, as UNITY behaved on the synthetic rig (run
    20260929T072108Z): round-trip UpperArm roll = the reference's roll offset +
    upperArmTwist x the bind bend plane's twist; a bend in the forward plane
    reads no twist. A regression: if Unity changes, this says so."""
    receipt = E.require_passed(HARNESS)
    out = Path(receipt.get("out_dir") or "") / HARNESS
    if not out.is_dir():
        pytest.fail(E.PENDING + " (no round-trip output: %s)" % out)
    u0, _ = _axial(out, "d_upper_twist_0")
    u5, s5 = _axial(out, "d_upper_twist_0_5")
    u1, _ = _axial(out, "d_upper_twist_1")
    assert abs(u0) < 0.1 and abs(u1 - 2 * u5) < 0.2                       # linear in upperArmTwist, no floor
    assert abs(u1 - s5["bind_arm_twist"] * 90) < 1.0                       # slope = the bind Arm Twist angle
    r20, _ = _axial(out, "c_ref_tpose_roll_20")
    r45, _ = _axial(out, "c_ref_tpose_roll_45")
    assert abs((r20 - u5) - 20) < 1.0 and abs((r45 - u5) - 45) < 2.0       # the reference roll is the floor
    p0, s0 = _axial(out, "b_bend_20_plane_0")
    assert abs(s0["bind_arm_twist"]) < 0.01 and abs(p0) < 0.1               # forward bend: no twist
