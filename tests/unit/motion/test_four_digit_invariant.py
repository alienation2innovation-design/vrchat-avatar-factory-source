"""The factory's permanent four-digit hand invariant.

PRODUCT DECISION (owner, permanent): every avatar this factory
produces has exactly four digits per hand -- one functional opposable
thumb plus exactly three fingers. There is never a fifth. Ring stays
empty. This is stylistic identity, not a limitation, and it must be
enforced mechanically so a later edit cannot quietly reintroduce a
five-digit hand.

`docs/w2/HAND-SPECIFICATION.md` is the governing digit model:
Thumb / Index / Middle / Little, each with Proximal / Intermediate /
Distal, six Unity Ring slots intentionally unmapped.

The failure mode that matters is DIVERGENCE: the anatomy contract
says four, the Unity manifest maps five, and nobody notices. So these
tests assert the REAL structures against each other, not a single
restated constant.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from factory.motion import contracts

REPO_ROOT = Path(__file__).resolve().parents[3]

#: The digit model HAND-SPECIFICATION.md defines and every production
#: structure must share. Named here once so a typo in the expected
#: tuple is a single edit; the assertions still compare LIVE sources
#: to each other, not only to this.
FACTORY_DIGITS = ("Thumb", "Index", "Middle", "Little")
FACTORY_JOINTS = ("Proximal", "Intermediate", "Distal")
RING_SLOTS = tuple(
    f"{side}Ring{joint}"
    for side in ("Left", "Right")
    for joint in FACTORY_JOINTS
)


def _load_json(rel: str):
    return json.loads(
        (REPO_ROOT / rel).read_text(encoding="utf-8"))


def _assigned_string_tuple(path: Path, name: str) -> tuple:
    """Read `NAME = ("A", "B", ...)` from source via AST.

    Grep would match the comment that forbids the thing; an assignment
    walk matches only what the code actually binds.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == name:
                values = []
                if not isinstance(node.value, (ast.Tuple, ast.List)):
                    raise AssertionError(
                        f"{path}:{node.lineno} {name} is not a "
                        f"tuple/list literal")
                for elt in node.value.elts:
                    assert isinstance(elt, ast.Constant), (
                        f"{path}:{elt.lineno} {name} element is not "
                        f"a constant")
                    values.append(elt.value)
                return tuple(values)
    raise AssertionError(f"{path} has no assignment named {name}")


def _manifest_finger_humans(manifest: dict) -> tuple:
    """Humanoid finger slots the Unity bridge actually maps."""
    joints = set(FACTORY_JOINTS)
    digits = set(FACTORY_DIGITS) | {"Ring"}
    found = []
    for entry in manifest["rig"]["human_bones"]:
        human = entry["human"]
        for side in ("Left", "Right"):
            if not human.startswith(side):
                continue
            rest = human[len(side):]
            for digit in digits:
                if rest.startswith(digit) and rest[len(digit):] in joints:
                    found.append(human)
    return tuple(found)


# --------------------------------------------------------------------
# Governing spec + production structures agree
# --------------------------------------------------------------------

def test_hand_specification_declares_exactly_four_digits():
    """The governing spec is the product decision in prose."""
    text = (REPO_ROOT / "docs" / "w2" / "HAND-SPECIFICATION.md").read_text(
        encoding="utf-8")
    assert "Zyvrax has FOUR digits" in text
    assert "adds none" in text
    assert "6 Ring slots intentionally empty" in text
    # Digit names the authoring plan preserves.
    for digit in FACTORY_DIGITS:
        assert digit in text, digit
    # A fifth must not be introduced as a required bone.
    assert re.search(
        r"six empty Ring slots", text) or "Ring slots" in text


def test_anatomy_contract_declares_the_four_digit_model():
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert anatomy.digits() == FACTORY_DIGITS
    assert "Ring" not in anatomy.digits()
    for digit in FACTORY_DIGITS:
        assert anatomy.joints(digit) == FACTORY_JOINTS, digit
    # One thumb, measured as opposable-or-not; three non-opposable fingers.
    thumb = anatomy.digit_spec("Thumb")
    assert thumb["opposable"] in ("measured", True)
    for finger in ("Index", "Middle", "Little"):
        assert anatomy.digit_spec(finger)["opposable"] is False


def test_manifest_maps_four_digits_and_leaves_ring_unmapped():
    manifest = _load_json("manifests/lord-zyvrax.json")
    mapped = _manifest_finger_humans(manifest)
    assert not any("Ring" in name for name in mapped), mapped
    expected = tuple(
        f"{side}{digit}{joint}"
        for side in ("Left", "Right")
        for digit in FACTORY_DIGITS
        for joint in FACTORY_JOINTS
    )
    assert sorted(mapped) == sorted(expected)
    unmapped = list(manifest["rig"]["unmapped_bones"])
    assert unmapped == list(RING_SLOTS)
    assert len(unmapped) == 6


def test_contract_manifest_and_unity_setup_agree_on_digits():
    """Divergence across these three is the silent-five-finger failure."""
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    manifest = _load_json("manifests/lord-zyvrax.json")
    setup = _load_json("config/lb-unity1-avatar-setup.json")

    contract_digits = anatomy.digits()
    assert contract_digits == FACTORY_DIGITS

    mapped_digits = []
    for human in _manifest_finger_humans(manifest):
        for digit in FACTORY_DIGITS:
            if digit in human and "Ring" not in human:
                # LeftThumbProximal -> Thumb; take the digit token.
                rest = human[len("Left"):] if human.startswith("Left") \
                    else human[len("Right"):]
                if rest.startswith(digit):
                    mapped_digits.append(digit)
                    break
    assert tuple(dict.fromkeys(mapped_digits)) == FACTORY_DIGITS

    for side in ("Left", "Right"):
        slots = tuple(row["slot"] for row in
                      setup["humanoid"]["finger_mapping"][side])
        assert slots == FACTORY_DIGITS, side

    assert list(setup["humanoid"]["empty_slots"]) == list(RING_SLOTS)
    assert list(anatomy.unmapped_slots(REPO_ROOT)) == list(
        manifest["rig"]["unmapped_bones"])
    assert anatomy.data["unmapped_slots"]["expected_count"] == 6
    assert "four digits" in setup["humanoid"]["four_digit_rule"].lower()


def test_zyvrax_authoring_tables_agree_with_the_contract():
    """lb_correct / lb_quest / lb_rig hard-code the same four names.

    Those modules are Zyvrax-specific (see contracts.py header). They
    must stay locked to the anatomy contract; a fifth name appearing in
    any one of them is the invariant breaking.
    """
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    contract_digits = anatomy.digits()
    contract_joints = anatomy.joints("Thumb")

    tables = [
        (REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
         / "common.py", "DIGITS"),
        (REPO_ROOT / "blender_scripts" / "authoring" / "lb_quest"
         / "q10_hand_forensics.py", "DIGITS"),
        (REPO_ROOT / "blender_scripts" / "authoring" / "lb_quest"
         / "common.py", "PROTECT_DIGITS"),
        (REPO_ROOT / "blender_scripts" / "authoring" / "lb_rig"
         / "skeleton.py", "FINGER_SLOTS"),
    ]
    for path, name in tables:
        assert _assigned_string_tuple(path, name) == contract_digits, (
            path.name, name)

    joints_path = (REPO_ROOT / "blender_scripts" / "authoring"
                   / "lb_correct" / "common.py")
    assert _assigned_string_tuple(joints_path, "JOINTS") == contract_joints

    segments_path = (REPO_ROOT / "blender_scripts" / "authoring"
                     / "lb_rig" / "skeleton.py")
    assert _assigned_string_tuple(
        segments_path, "FINGER_SEGMENTS") == contract_joints


def test_motion_archetype_is_the_four_digit_hand():
    """Repointed by Gary's ruling of 2026-09-04.

    FOUR DIGITS IS UNCHANGED and is the point of this module. What
    changed is which four-digit archetype Zyvrax binds: a HAND with one
    functional opposable thumb rather than a paw. hand-4 already
    existed and already is paw-4 with `thumb_opposition` moved from
    waived to required, so no new archetype was minted -- a third name
    would have left the tree saying two things.
    """
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    assert anatomy.motion_archetype == "vrchat-humanoid-hand-4"
    motion = _load_json(
        "contracts/motion/vrchat-humanoid-hand-4.json")
    assert motion["contract_id"] == "vrchat-humanoid-hand-4"
    assert "four-digit" in motion["title"].lower()


def test_exception_record_still_names_the_absent_ring():
    anatomy = contracts.load_anatomy(REPO_ROOT, "lord-zyvrax")
    exceptions = {row["id"]: row for row in anatomy.data["exceptions"]}
    assert "four-digit-paw" in exceptions
    assert "Ring is absent" in exceptions["four-digit-paw"]["what"]


# --------------------------------------------------------------------
# Builder v2 digit lists must match the anatomy contract (no Ring).
# --------------------------------------------------------------------

def test_builder_v2_skeleton_must_not_assume_a_fifth_digit():
    path = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
            / "skeleton2.py")
    fingers = _assigned_string_tuple(path, "FINGERS")
    assert fingers == FACTORY_DIGITS
    assert "Ring" not in fingers


def test_builder_v2_weights_must_not_assume_a_fifth_digit():
    path = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
            / "weights3.py")
    digits = _assigned_string_tuple(path, "_DIGITS")
    canon = {
        "thumb": "Thumb", "index": "Index", "middle": "Middle",
        "ring": "Ring", "little": "Little",
    }
    assert tuple(canon[d] for d in digits) == FACTORY_DIGITS
    assert "ring" not in digits


def test_builder_v2_tpose_must_not_calibrate_a_ring_finger():
    path = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
            / "tpose_calibration.py")
    fingers = _assigned_string_tuple(path, "_FINGERS")
    assert fingers == ("Index", "Middle", "Little")
    assert "Ring" not in fingers
