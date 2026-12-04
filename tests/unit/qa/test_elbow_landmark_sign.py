"""Sign regression for the bone-minus-visible elbow distance.

Fixture = the measured arm-v4 Left arm (builds/_work/arm-v4-lanes/elbow-fix/landmark,
run of 28fc7569): bone elbow at station 190.1 mm, anterior crease 217.0 mm
(visible landmark DISTAL of the bone). The label once said the opposite."""
import ast
from pathlib import Path

from factory.qa import elbow_landmarks as E

SCRIPT = Path(__file__).resolve().parents[3] / "blender_scripts/authoring/arm/elbow_landmark_measure.py"


def test_a_visible_landmark_distal_of_the_bone_puts_the_bone_proximal():
    d = E.bone_minus_visible_mm(190.1, 217.0)            # arm-v4 Left crease
    assert round(d, 1) == -26.9 and E.bone_side_of_visible(d) == E.BONE_PROXIMAL


def test_a_visible_landmark_proximal_of_the_bone_puts_the_bone_distal():
    d = E.bone_minus_visible_mm(190.1, 147.0)            # arm-v4 Left end of upper-arm mass
    assert round(d, 1) == 43.1 and E.bone_side_of_visible(d) == E.BONE_DISTAL


def test_coincident_within_tolerance():
    assert E.bone_side_of_visible(0.3) == E.COINCIDENT


def test_the_note_the_script_writes_names_positive_as_distal():
    assert "positive = the bone elbow is DISTAL" in E.SIGN_NOTE
    text = SCRIPT.read_text(encoding="utf-8")
    ast.parse(text)
    assert "positive = bone elbow is PROXIMAL" not in text        # the reversed label is gone
    assert "elbow_landmarks.SIGN_NOTE" in text
