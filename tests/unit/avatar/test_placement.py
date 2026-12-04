"""Where the avatar IS, not just what it is called.

Lord Zyvrax shipped to a standalone Quest and rendered below the floor.
He had passed every check the factory owned: 59/59 bone parity, a clean
FBX round trip, Quest `Good`, zero SDK alerts. Every one of those
compared names, counts or budgets. None asked where the avatar was.

The cause was a viewpoint measured in Blender (Z up, -Y forward) and
read as Unity (Y up, +Z forward), declaring an eye 10.6cm BELOW the
avatar root.

The merge was suspected and is innocent: q9 measured hips 1.047007,
head 1.544741 and the lowest foot bone 0.12055 identical to six decimal
places across PC, Medium and Good, with 12/12 essential bones matching
and every armature at the origin with unit scale.
"""
import json
from pathlib import Path

import cshelpers
import pytest

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"
QUEST = REPO / "builds" / "_work" / "lord-beeruz" / "0.6.0-quest"
EVIDENCE = REPO / "builds" / "_avatar" / "lord-zyvrax"


# --- the frame is declared, not assumed ------------------------------

def test_the_manifest_says_which_frame_the_viewpoint_is_in():
    manifest = json.loads(
        (REPO / "manifests" / "lord-zyvrax.json").read_text(
            encoding="utf-8"))
    descriptor = manifest["descriptor"]
    assert descriptor["view_position_space"] == "blender", (
        "the value is the eye bone measured in Blender; saying so is "
        "what makes the conversion correct AND keeps the provenance "
        "honest about where the number came from")


def test_the_bridge_converts_blender_to_unity():
    """unity(x, y, z) = blender(x, z, -y)."""
    code = cshelpers.code_only(BRIDGE / "Descriptor.cs")
    assert "new Vector3(raw.x, raw.z, -raw.y)" in code
    assert '"blender"' in code and '"unity"' in code


def test_an_impossible_eye_height_is_refused():
    """The check that would have stopped this reaching a headset."""
    code = cshelpers.code_only(BRIDGE / "Descriptor.cs")
    assert "REFUSED" in code
    assert "view.y < 0.2f" in code and "view.y > 3.0f" in code


# --- the placement invariant -----------------------------------------

def test_placement_thresholds_are_ratios_not_measurements():
    """A factory that hard-codes 1.9m passes exactly one avatar, and
    the next one it passes is the next one below the floor."""
    code = cshelpers.code_only(BRIDGE / "Placement.cs")
    assert "FootToleranceOfHeight" in code
    assert "MeshToleranceOfHeight" in code
    assert "EyeMinOfHeight" in code and "EyeMaxOfHeight" in code
    # No absolute stature anywhere in the CODE. (The comments cite
    # this avatar's measurements as the evidence for the tolerances,
    # which is why the scan strips them first.)
    assert "1.9" not in code and "1.6137" not in code


def test_placement_asks_the_questions_a_person_would():
    code = cshelpers.code_only(BRIDGE / "Placement.cs")
    # Fragments that exist in ONE literal: these messages are built by
    # concatenation, so a phrase spanning a boundary is not in the file.
    for check in ("BELOW the avatar ", "floats",
                  "hips are not above the feet",
                  "head is not above the hips",
                  "viewpoint sits at"):
        assert check in code, check


def test_the_floor_check_trusts_the_skeleton_not_the_padded_aabb():
    """Measured: this avatar is 1.900311m in Blender and 2.0828m as a
    renderer AABB, 13.7cm of which hangs below the root. That padding
    is a culling volume, not geometry -- judging placement in
    centimetres from it accuses a correct avatar. The foot bone agrees
    with Blender to six decimals, so the feet decide."""
    code = cshelpers.code_only(BRIDGE / "Placement.cs")
    assert "lowest foot bone" in code
    assert "FootToleranceOfHeight" in code
    # The AABB check survives, but only as a gross-error net.
    assert "padding explains" in code


def test_placement_measures_in_world_space():
    """The first version baked the mesh and transformed only the
    bounds CENTRE, leaving the extents in another space -- it reported
    this 1.9m avatar as 7mm tall while its bones were exactly right.
    `Renderer.bounds` is already the world-space AABB."""
    code = cshelpers.code_only(BRIDGE / "Placement.cs")
    assert "renderer.bounds" in code
    assert "BakeMesh" not in code, (
        "a bake whose extents are not transformed measures nothing")


def test_placement_runs_on_every_assemble():
    code = cshelpers.code_only(BRIDGE / "Assemble.cs")
    assert "PlacementFacts(root)" in code


# --- the gate was on ONE path, and the bundle went out on another ----

@pytest.mark.parametrize("source", ["Publish.cs", "Test.cs"])
def test_placement_runs_on_every_path_that_produces_or_sends_a_bundle(
        source):
    """THE HOLE THAT LET A SUNK AVATAR SHIP.

    `assemble` has asked "is this avatar standing" since the viewpoint
    fix, and it was the ONLY verb that asked. `publish` transmitted
    whatever scene was on disk and `test`/`build` produced a bundle
    from it, so a scene assembled BEFORE the gate existed could still
    reach a headset -- which is exactly what the live Windows package
    is. Recording the facts IS the gate: PlacementFacts appends
    "PLACEMENT: ..." to Errors, and both verbs are PASS only when
    Errors is empty.
    """
    code = cshelpers.code_only(BRIDGE / source)
    assert "PlacementFacts(root)" in code, (
        f"{source} can hand a person an avatar without ever asking "
        f"where it is")


def test_build_and_test_stops_rather_than_building_a_sunk_avatar():
    """A refusal that still produces the bundle is not a refusal."""
    code = cshelpers.code_only(BRIDGE / "Test.cs")
    index = code.index("PlacementFacts(root)")
    assert "if (Errors.Count > 0) return false;" in code[index:], (
        "the placement facts are recorded and the build proceeds "
        "anyway")


def test_the_provenance_chain_refuses_a_build_that_is_not_standing():
    """The Python side of the same gate, so a green link 4 cannot sit
    over an avatar under the floor."""
    from factory.avatar import parity

    source = (REPO / "factory" / "avatar" / "parity.py").read_text(
        encoding="utf-8")
    assert 'placement = assemble.get("placement")' in source
    assert "does not stand on the floor" in source
    assert parity.BROKEN in source


# --- the forensics, from the measured artifacts ----------------------

def _q9() -> dict:
    path = QUEST / "q9_transforms.json"
    if not path.is_file():
        pytest.skip("transform forensics have not been run here")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_merge_introduced_no_vertical_offset():
    """THE ACCUSATION, DISPROVEN WITH MATRICES. A merge that moved
    geometry without moving its bindpose would show a constant delta
    here."""
    heights = _q9()["surveys"]
    for tag in ("pc", "medium", "good"):
        assert tag in heights, tag
    pc = heights["pc"]["heights"]
    for tag in ("medium", "good"):
        other = heights[tag]["heights"]
        assert other["hips_world_z"] == pc["hips_world_z"]
        assert other["head_world_z"] == pc["head_world_z"]
        assert other["lowest_foot_bone_z"] == pc["lowest_foot_bone_z"]
        # Mesh deltas are decimation noise, not translation.
        assert abs(other["lowest_mesh_z"]
                   - pc["lowest_mesh_z"]) < 0.002, tag


def test_every_essential_bone_matches_the_pc_rig():
    for tag, diff in _q9()["differences_vs_pc"].items():
        bones = diff["essential_bones"]
        assert len(bones) == 12, (tag, len(bones))
        for name, row in bones.items():
            assert row.get("identical"), (tag, name, row)
            assert row.get("parent_same"), (tag, name, row)


def test_all_three_builds_stand_on_the_ground_in_blender():
    for tag, survey in _q9()["surveys"].items():
        low = survey["heights"]["lowest_mesh_z"]
        assert -0.002 < low < 0.01, (tag, low)
        armature = survey["armature"]
        assert armature["location"] == [0.0, 0.0, 0.0], tag
        assert armature["scale"] == [1.0, 1.0, 1.0], tag


# --- the live evidence -----------------------------------------------

def test_the_assembled_avatar_can_stand():
    path = EVIDENCE / "assemble-android-report.json"
    if not path.is_file():
        pytest.skip("no Android assemble on this machine yet")
    report = json.loads(path.read_text(encoding="utf-8"))
    placement = report.get("placement")
    if not placement or not placement.get("checked"):
        pytest.skip("placement was not evaluated in this report")
    assert placement["standing"], placement.get("problems")
