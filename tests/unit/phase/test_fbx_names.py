"""An exported FBX must name the skeleton, the meshes and the blend shapes of the candidate it was exported from (2026-11-19: the first z4n export held no skeleton)."""
from pathlib import Path

import pytest

from tools.phase import fbx_names as FN

SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")


def test_names_are_found_in_the_bytes_and_absent_ones_are_listed(tmp_path):
    p = tmp_path / "a.fbx"
    p.write_bytes(b"Kaydara FBX Binary  \x00" + b"\x00".join([b"Armature", b"Hips", b"LeftHand", b"Lord_Z_Base_Body", b"Blink"]))
    assert FN.missing_names(p, ["Armature", "Hips", "LeftHand", "Lord_Z_Base_Body", "Blink"]) == []
    assert FN.missing_names(p, ["Hips", "Tail1", "RightHand"]) == ["Tail1", "RightHand"]


def test_the_exporter_shows_hidden_objects_verifies_the_selection_and_checks_the_written_file():
    text = (Path(__file__).resolve().parents[3] / "tools" / "phase" / "s8_export.py").read_text(encoding="utf-8")
    assert "hide_set(False)" in text and "not_selected" in text and "fbx_names.missing_names" in text and ".INCOMPLETE" in text
    assert text.index("fbx_names.missing_names") < text.index('json.dump(rep, open(spec["report"]')            # no report is written for an incomplete file


def test_the_recorded_first_z4n_export_is_recognised_as_lacking_its_skeleton_and_its_parent_export_is_complete():
    z4m, z4n = SHIP / "lord-z-asm-v5i-ship-z4m.fbx", SHIP / "lord-z-asm-v5i-ship-z4n.fbx"
    if not (z4m.is_file() and z4n.is_file()):
        pytest.skip("the ship exports are not on this host")
    bones = ["Armature", "Hips", "LeftHand", "RightHand", "Tail1", "LeftEar1", "UpperChest"]
    assert FN.missing_names(z4m, bones) == []
    assert set(FN.missing_names(z4n, bones)) == set(bones)                                                  # the defective export: two meshes, no skeleton
