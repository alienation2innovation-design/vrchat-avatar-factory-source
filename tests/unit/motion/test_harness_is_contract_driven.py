"""The harnesses must not know how many fingers a hand has.

`lb_correct/common.py` hard-codes `DIGITS = ("Thumb", "Index",
"Middle", "Little")` with a comment saying no correction adds a fifth.
That comment is right about Lord Zyvrax and useless about the next
avatar, and it is exactly what the anatomy contract replaces.

These tests import the Blender harnesses WITHOUT Blender -- the `bpy`
import is guarded, so the module-level tables and the anatomy
resolution are reachable from the unit suite. Anything that needs a
scene stays in the Blender-marked integration tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import arm_sweep, common, hand_sweep
from factory.motion import sweep as sweep_mod

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "contracts"


@pytest.fixture
def synthetic_root(tmp_path):
    for kind in ("anatomy", "motion"):
        target = tmp_path / "contracts" / kind
        target.mkdir(parents=True)
        for path in (FIXTURES / kind).glob("*.json"):
            (target / path.name).write_text(
                path.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "schema").mkdir()
    for name in ("af-anatomy-contract-1.schema.json",
                 "af-motion-contract-1.schema.json"):
        (tmp_path / "schema" / name).write_text(
            (REPO_ROOT / "schema" / name).read_text(encoding="utf-8"),
            encoding="utf-8")
    manifests = tmp_path / "tests" / "fixtures" / "contracts"
    manifests.mkdir(parents=True)
    for path in FIXTURES.glob("*-manifest.json"):
        (manifests / path.name).write_text(
            path.read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


def test_no_harness_hardcodes_a_digit_list():
    """The scan that would have caught this before it was written.

    Read as a compiler would, not as grep does: a scan for a forbidden
    name that matched the comment explaining why it is forbidden would
    be checking the documentation instead of the code. So the module
    is parsed and only ASSIGNMENTS are looked at.
    """
    import ast

    finger_names = {"Thumb", "Index", "Middle", "Ring", "Little",
                    "Pinky"}
    for module in (arm_sweep, hand_sweep, common):
        tree = ast.parse(
            Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            literals = {
                child.value for child in ast.walk(node)
                if isinstance(child, ast.Constant)
                and isinstance(child.value, str)}
            named = literals & finger_names
            assert not named, (
                f"{module.__name__} assigns finger names {named}; "
                f"anatomy comes from the contract")


def test_the_anatomy_comes_from_the_contract(synthetic_root):
    anatomy = common.Anatomy.load("synthetic-five-finger",
                                  synthetic_root)
    assert anatomy.digits == ["Thumb", "Index", "Middle", "Ring",
                              "Little"]
    assert anatomy.bone("Left", "Ring", "Distal") == "LeftRingDistal"

    three = common.Anatomy.load("synthetic-three-digit", synthetic_root)
    assert three.digits == ["Claw", "Index", "Middle", "Spur"]
    assert three.joints("Claw") == ["Proximal", "Distal"]


def test_the_side_axis_is_read_and_not_assumed(synthetic_root):
    """+X is character left on the Zyvrax rig, MEASURED. Defaulting to
    X without saying so is how a mirror test silently measures the
    wrong plane."""
    anatomy = common.Anatomy.load("lord-zyvrax", REPO_ROOT)
    assert anatomy.side_axis_index() == 0
    declared = anatomy.contract.data["coordinate_system"]["side_sign"]
    assert declared["left_is_positive"] is True
    # The claim carries the measurement that established it, not just
    # an assertion that somebody measured something.
    assert "LeftUpperArm points" in declared["measured_by"]


def test_an_undeclared_flexion_axis_returns_none_rather_than_a_guess(
        synthetic_root):
    """A guessed flexion axis turns `elbow_bend_direction` from a
    measurement into a coin toss, and the gate would then be worse
    than absent.

    SCORED AGAINST A CONTRACT THAT DECLARES NONE, which is what this
    test was always about. It used to read the shipped Lord Zyvrax
    contract, which declared no axis at the time -- so it passed for a
    reason that had nothing to do with the rule, and it started
    failing the moment the axis was measured and declared.
    """
    anatomy = common.Anatomy.load("synthetic-three-digit",
                                  synthetic_root)
    assert anatomy.elbow_flexion("Left") is None
    assert anatomy.elbow_flexion("Right") is None


def test_a_declared_flexion_axis_carries_the_measurement():
    """A declaration is only as good as what established it. Lord
    Zyvrax's axis was swept 30-150 degrees each way about all three
    local axes, and the numbers travel with the claim."""
    anatomy = common.Anatomy.load("lord-zyvrax", REPO_ROOT)
    for side, positive_is_flexion in (("Left", False), ("Right", True)):
        axis = anatomy.elbow_flexion(side)
        assert axis is not None, side
        assert axis["local_axis"] == "Z"
        assert axis["positive_is_flexion"] is positive_is_flexion
        assert "112.396mm" in axis["measured_by"], side


def test_the_two_sides_flexion_signs_are_opposite():
    """A rotation reflects to a rotation about the reflected axis by
    the OPPOSITE angle, so a correctly mirrored rig must declare
    opposite signs. Two sides that agreed here would be the finding."""
    anatomy = common.Anatomy.load("lord-zyvrax", REPO_ROOT)
    left = anatomy.elbow_flexion("Left")
    right = anatomy.elbow_flexion("Right")
    assert left["local_axis"] == right["local_axis"]
    assert left["positive_is_flexion"] is not \
        right["positive_is_flexion"]


def test_the_pose_table_covers_every_arm_and_wrist_sweep():
    """A required sweep with no pose behind it would silently never
    run, and the certificate would report it missing without anyone
    knowing the harness could not have produced it."""
    for name in sweep_mod.ARM_SWEEPS + sweep_mod.WRIST_SWEEPS:
        assert name in arm_sweep.POSES, name


def test_the_shipped_contract_requires_only_sweeps_that_exist():
    from factory.motion import contracts as contracts_mod

    _, motion = contracts_mod.load_pair(REPO_ROOT, "lord-zyvrax")
    known = set(arm_sweep.POSES) | set(sweep_mod.HAND_SWEEPS) \
        | set(sweep_mod.EYE_SWEEPS) | set(sweep_mod.UNITY_SWEEPS)
    unknown = [name for name in motion.required_sweeps
               if name not in known]
    assert unknown == [], unknown


def test_the_curl_grades_agree_with_c4s_full_curl():
    """`c4_hand_pose_probe` already defines what 'closed' means. Two
    probes disagreeing about it would make their numbers
    incomparable."""
    c4 = (REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
          / "c4_hand_pose_probe.py").read_text(encoding="utf-8")
    for joint, degrees in hand_sweep.FULL_CURL.items():
        assert f"\"{joint}\": {degrees}" in c4 \
            or f"'{joint}': {degrees}" in c4, (joint, degrees)


def test_a_full_curl_is_full_and_a_rest_is_rest():
    assert hand_sweep.curl_degrees("Proximal", 1.0) == 60.0
    assert hand_sweep.curl_degrees("Proximal", 0.0) == 0.0
    assert hand_sweep.curl_degrees("Intermediate", 0.5) == 40.0
    # A joint the table does not name still curls, rather than
    # silently staying at rest.
    assert hand_sweep.curl_degrees("Metacarpal", 1.0) == 60.0


def test_the_curl_magnitudes_are_unsigned_and_the_sign_is_measured():
    """Which local axis closes a finger is a property of how the
    armature was built. A hard-coded sign curls half the digits
    backwards on the next avatar, so `c4` measures it and so does
    this."""
    assert all(value > 0 for value in hand_sweep.FULL_CURL.values())
    assert "measure_bend" in dir(hand_sweep)
    source = Path(hand_sweep.__file__).read_text(encoding="utf-8")
    assert 'bend["sign"]' in source


def test_a_sweep_report_carries_the_generation_it_was_measured_on():
    """A certificate for generation N built from sweeps measured on
    N-1 is the failure this whole wave exists to catch."""
    report = common.sweep_report("arm.rest", [{"pose": "arm.rest"}],
                                 generation="gen2")
    assert report["generation"] == "gen2"
    other = common.sweep_report("arm.rest", [{"pose": "arm.rest"}],
                                generation="gen1")
    assert report["report_sha256"] != other["report_sha256"]
