"""Lesson seq 67 (event e8e63f08-97cc-5266-aee9-a0a7664033ac), negative.

Failure mode: the pinch probe's side tests normalised metre-scale cross
products with Unity's `.normalized`, which returns ZERO at magnitude
<= 1e-5 -- a 2 mm triangle's is ~4e-6 -- so every side read 0: outside
controls passed, inside controls failed, and 0.3 mm penetration read
0.0000.

No C# compiler runs on the host, so these are SOURCE regressions on the
real `unity/bridge/MotionProbe.cs`, each with a mutated copy proving the
scanner catches the failure, plus a numeric model of Unity's documented
semantics showing why the scanner's rule is the right one. They prove the
code SHAPE the fix depends on, not a Unity run: the evidence file records
that no Unity run of the corrected probe has been authorised.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
PROBE_CS = REPO / "unity" / "bridge" / "MotionProbe.cs"

#: Every function on the pinch measurement path (PinchFacts -> ... -> side).
PINCH_PATH = ("PadGap", "NearestOnTris", "Unit", "FaceNormal", "PseudoNormal",
              "FanPool", "ContactControls", "ChainCheck", "ReaderConsistent",
              "SegmentHitsTriangle")
NORMALISERS = re.compile(r"\.normalized\b|\.Normalize\s*\(|Vector3\.Normalize\s*\(")
UNITY_EPSILON = 1e-5       # Vector3.kEpsilon: below it .normalized is zero


def _body(source: str, name: str) -> str:
    m = re.search(r"private\s+static\s+[\w<>\[\],\s]+?\b" + name + r"\s*\(", source)
    if m is None:
        raise AssertionError(f"{name} is not defined in MotionProbe.cs")
    i = source.index("{", m.end())
    depth = 0
    for j in range(i, len(source)):
        depth += {"{": 1, "}": -1}.get(source[j], 0)
        if depth == 0:
            return source[m.start():j + 1]
    raise AssertionError(f"{name} has no closing brace")


def _strip_comments(code: str) -> str:
    return re.sub(r"//[^\n]*", "", code)


def violations(source: str) -> list:
    """Pinch-path functions that call a Unity normaliser, or whose side
    tests bypass the scale-safe Unit / the reader-consistency check."""
    out = []
    for name in PINCH_PATH:
        code = _strip_comments(_body(source, name))
        if NORMALISERS.search(code):
            out.append(f"{name} calls a Unity normaliser")
    unit = _strip_comments(_body(source, "Unit"))
    if not re.search(r"Mathf\.Max\(\s*Mathf\.Abs\(v\.x\)", unit) or "/= m" not in unit:
        out.append("Unit does not divide by the largest component first")
    for name in ("FaceNormal", "ContactControls"):
        if "Unit(" not in _strip_comments(_body(source, name)):
            out.append(f"{name} does not use Unit")
    cc = _strip_comments(_body(source, "ContactControls"))
    # the check may be inline, or hoisted into a local that the SAME guard
    # uses (pinch-controls-3 records it per failed control)
    hoisted = [m.group(1) for m in re.finditer(r"var\s+(\w+)\s*=\s*ReaderConsistent\(", cc)]
    guarded = re.search(r"ReaderConsistent\([^;]*\)\)\s*outOk\+\+", cc) or any(
        re.search(r"&&\s*%s\)\s*outOk\+\+" % re.escape(v), cc) for v in hoisted)
    if not re.search(r"outOk\+\+", cc) or not guarded:
        out.append("ContactControls counts an outside control without "
                   "ReaderConsistent")
    return out


@pytest.fixture(scope="module")
def source():
    return PROBE_CS.read_text(encoding="utf-8")


def test_the_pinch_path_has_no_unity_normaliser_and_uses_unit(source):
    assert violations(source) == []


@pytest.mark.parametrize("mutate", [
    lambda s: s.replace(
        "return Unit(Vector3.Cross(W(tris[k + 1]) - a, W(tris[k + 2]) - a));",
        "return Vector3.Cross(W(tris[k + 1]) - a, W(tris[k + 2]) - a).normalized;"),
    lambda s: s.replace("nrm = Unit(nrm);", "nrm.Normalize();"),
    lambda s: s.replace("v /= m;", ""),
    lambda s: s.replace("&& consistent) outOk++;", ") outOk++;"),
], ids=["FaceNormal-normalized", "ContactControls-Normalize",
        "Unit-no-prescale", "outside-control-without-reader-check"])
def test_each_recorded_regression_is_caught(source, mutate):
    mutated = mutate(source)
    assert mutated != source, "the mutation no longer matches the file"
    assert violations(mutated), "the scanner missed a reintroduced defect"


# --- why the rule: Unity's documented semantics, modelled -------------------

def unity_normalized(v):
    mag = float(np.linalg.norm(v))
    return v / mag if mag > UNITY_EPSILON else np.zeros(3)


def scale_safe_unit(v):
    """MotionProbe.Unit, transliterated: largest component first."""
    m = float(np.max(np.abs(v)))
    if m <= 0.0:
        return np.zeros(3)
    v = v / m
    return v / float(np.linalg.norm(v))


def test_a_two_millimetre_triangle_has_no_unity_normal_but_a_unit_one():
    a, b, c = np.zeros(3), np.array([0.002, 0, 0]), np.array([0, 0.002, 0])
    cross = np.cross(b - a, c - a)                     # 4e-6 in metres
    assert np.linalg.norm(cross) < UNITY_EPSILON
    point_inside = np.array([0.0005, 0.0005, -0.0003])  # 0.3 mm inside
    side_unity = float(np.dot(point_inside - a, unity_normalized(cross)))
    side_unit = float(np.dot(point_inside - a, scale_safe_unit(cross)))
    assert side_unity == 0.0, "the recorded blind reading: side 0, not inside"
    assert side_unit == pytest.approx(-0.0003)


def test_a_reader_that_always_answers_zero_fails_the_inside_controls():
    """The known-answer controls must be decided independently of the
    reader: a zero side passes an 's >= 0' outside test and fails every
    's < 0' inside test, which is exactly 41/77 read as 'measure broken'."""
    zero_reader = lambda p: 0.0                          # noqa: E731
    inside = [-0.0005, -0.002]
    outside = [0.0005, 0.002]
    assert all(zero_reader(p) >= 0.0 for p in outside)   # false pass
    assert not any(zero_reader(p) < 0.0 for p in inside)
