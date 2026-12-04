"""`factory.qa.armunity` -- did Unity import the skeleton it was handed?

Two kinds of test. The synthetic ones prove the comparison itself:
that the axis flip is DETECTED and named, that a displaced bone shows
up as a delta of the right size, and that missing evidence produces
"nothing compared" rather than a zero. The evidence one reads the
committed comparison for the corrected candidate and pins the number
the gate consumed.
"""

import json
import pathlib

import pytest

from factory.qa import armunity as au

EVIDENCE = (pathlib.Path(__file__).resolve().parents[3]
            / "docs" / "r14" / "evidence" / "z28-arm-divergence"
            / "corrected-4976a20e")


def _fbx(bones):
    return {"bones": {name: {"bind": {"transform_link_translation":
                                       [v * 100.0 for v in xyz]}}
                      for name, xyz in bones.items()}}


def _assemble(bones):
    rows = {name: {"x": xyz[0], "y": xyz[1], "z": xyz[2], "path": name}
            for name, xyz in bones.items()}
    rows["frame"] = "test"
    return {"rig_pose": {"bone_positions_m": rows}}


CHAIN = {
    "LeftShoulder": (0.0019, 1.1977, -0.0390),
    "LeftUpperArm": (0.2568, 1.1962, -0.0526),
    "LeftLowerArm": (0.4468, 1.0843, -0.0361),
    "LeftHand": (0.5801, 0.9342, 0.0121),
    "RightShoulder": (-0.0019, 1.1977, -0.0390),
    "RightUpperArm": (-0.2568, 1.1962, -0.0526),
    "RightLowerArm": (-0.4513, 1.0802, -0.0360),
    "RightHand": (-0.5801, 0.9342, 0.0121),
}


def test_the_axis_flip_is_detected_and_named():
    """Unity negates X on import. A comparison that assumed no flip
    would report every arm bone half a metre out; one that assumed
    the flip would be right by luck. This one measures it."""
    unity = {name: (-x, y, z) for name, (x, y, z) in CHAIN.items()}
    out = au.compare(_assemble(unity), _fbx(CHAIN))
    assert out["bones_compared"] == 8
    assert out["axis_signs_detected"] == {"x": -1.0, "y": 1.0, "z": 1.0}
    assert out["worst_bone_position_delta_mm"] == pytest.approx(0.0, abs=1e-9)


def test_a_moved_bone_is_a_delta_of_its_own_size():
    """A Unity import that kept an old elbow 50 mm up the arm must
    read as 50 mm, on that bone, and nowhere else."""
    unity = {name: (-x, y, z) for name, (x, y, z) in CHAIN.items()}
    x, y, z = unity["LeftLowerArm"]
    unity["LeftLowerArm"] = (x + 0.03, y + 0.04, z)          # 50 mm
    out = au.compare(_assemble(unity), _fbx(CHAIN))
    assert out["bones"]["LeftLowerArm"]["position_delta_mm"] == pytest.approx(50.0, abs=1e-6)
    assert out["bones"]["RightLowerArm"]["position_delta_mm"] == pytest.approx(0.0, abs=1e-9)
    assert out["worst_bone_position_delta_mm"] == pytest.approx(50.0, abs=1e-6)


def test_absent_evidence_compares_nothing_rather_than_zero():
    """The shipped assemble report recorded no bone positions. That is
    UNMEASURED at the gate, and this module must not turn it into a
    reassuring 0.0."""
    out = au.compare({"rig_pose": {}}, _fbx(CHAIN))
    assert out["bones_compared"] == 0
    assert "worst_bone_position_delta_mm" not in out
    assert "why" in out


def test_the_committed_corrected_candidate_round_trips_under_a_micron():
    path = EVIDENCE / "arm-unity-bind.json"
    if not path.exists():                                # pragma: no cover
        pytest.skip("committed corrected-candidate evidence is missing")
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["schema"] == au.SCHEMA
    assert doc["bones_compared"] == 8
    assert doc["axis_signs_detected"] == {"x": -1.0, "y": 1.0, "z": 1.0}
    assert doc["worst_bone_position_delta_mm"] < 0.001
    # and it is the CORRECTED elbow that Unity holds, not the worn one:
    # the worn candidate's LeftLowerArm sat at |x| 0.4172 m.
    assert abs(doc["bones"]["LeftLowerArm"]["unity_m"][0]) == pytest.approx(0.446844, abs=1e-5)
    assert abs(doc["bones"]["RightLowerArm"]["unity_m"][0]) == pytest.approx(0.451323, abs=1e-5)
