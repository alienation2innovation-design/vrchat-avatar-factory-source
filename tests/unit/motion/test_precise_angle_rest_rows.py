"""The rest-matrix residual is computed in DOUBLE precision.

UnityEngine.Quaternion.Angle returns 0 below ~0.16 deg; the B9 rest summary
printed a 0.102 deg LowerArm residual as exactly 0 (verify-d5f8fe43-
20260929T103509Z). The rest row must use PreciseAngle.Deg, and the Unity
known-answer test that proves 0.1 deg reads 0.1 must stay in the suite."""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _code(path):
    text = (REPO / path).read_text(encoding="utf-8")
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.S)


def test_the_rest_row_delta_is_double_precision_not_quaternion_angle():
    code = _code("unity/bridge/MotionProbe.cs")
    row = code[code.index("static JsonObj RestCaseRow("):]
    row = row[:row.index("}")]
    assert "PreciseAngle.Deg(bindRot, nowRot)" in row
    assert "Quaternion.Angle" not in row


def test_precise_angle_has_its_unity_known_answer_test():
    assert "public static double Deg(" in _code("unity/bridge/PreciseAngle.cs")
    expected = (REPO / "unity/tests/EXPECTED-TESTS.txt").read_text(encoding="utf-8")
    assert "TPoseReferenceTests.PreciseAngleReadsASmallRotationThatQuaternionAngleCallsZero" in expected
