"""The legs registry: the pose invariant, and the hash that is not pinned."""

from __future__ import annotations

import copy
import json

import pytest

from factory.visualqa import legs as L
from factory.visualqa.contracts import Leg, PoseId, VisualQAError


def test_the_registry_loads_and_carries_three_kinds_of_leg():
    assert [r["id"] for r in L.legs_for(Leg.ORIGINAL)] == ["approved_master"]
    assert [r["id"] for r in L.legs_for(Leg.REJECTED)] == [
        "low_shoulder", "collapsed_hand", "tube_arm"]
    assert [r["id"] for r in L.legs_for(Leg.NEW)] == ["z3_candidates"]


def test_the_original_is_unrigged_and_supplies_exactly_one_pose():
    original = L.by_id("approved_master")
    assert original["rigged"] is False
    assert original["armatures"] == 0
    assert original["may_be_posed"] is False
    assert L.poses_of("approved_master") == (PoseId.AS_AUTHORED,)


def test_the_originals_measured_pose_is_recorded_not_assumed():
    pose = L.by_id("approved_master")["pose_measured"]
    assert pose["abduction_from_vertical_deg"]["L"] == pytest.approx(44.433)
    assert pose["elbow_flexion_between_axis_segments_deg"]["L"] == \
        pytest.approx(15.397)
    assert "limb_silhouette_probe" in pose["measured_by"]


def test_every_rigged_leg_supplies_the_five_ruling_poses_and_not_the_sixth():
    for record in L.document()["legs"]:
        if not record["rigged"]:
            continue
        assert set(record["supplies_poses"]) == {
            "arms_down", "t_pose", "abduction_90", "forward_raise",
            "elbow_90"}
        assert PoseId.AS_AUTHORED.value not in record["supplies_poses"]


def test_an_unrigged_leg_claiming_a_ruling_pose_is_refused(monkeypatch,
                                                           tmp_path):
    """The invariant that is not bookkeeping."""
    doc = copy.deepcopy(L.document())
    for record in doc["legs"]:
        if record["id"] == "approved_master":
            record["supplies_poses"] = ["t_pose"]
    with pytest.raises(VisualQAError, match="unrigged but claims poses"):
        L._validate(doc)


def test_a_rigged_leg_claiming_the_originals_pose_is_refused():
    doc = copy.deepcopy(L.document())
    for record in doc["legs"]:
        if record["id"] == "low_shoulder":
            record["supplies_poses"].append("as_authored")
    with pytest.raises(VisualQAError, match="as_authored"):
        L._validate(doc)


def test_a_registry_without_the_authority_panel_is_refused():
    doc = copy.deepcopy(L.document())
    doc["authority_panel"] = None
    with pytest.raises(VisualQAError, match="authority_panel"):
        L._validate(doc)


def test_the_rejected_leg_is_chosen_by_region():
    """A hand defect beside a shoulder candidate compares nothing."""
    assert L.rejected_for_region("shoulder")["id"] == "low_shoulder"
    assert L.rejected_for_region("deltoid")["id"] == "low_shoulder"
    assert L.rejected_for_region("bicep")["id"] == "tube_arm"
    assert L.rejected_for_region("forearm")["id"] == "tube_arm"
    assert L.rejected_for_region("palm")["id"] == "collapsed_hand"
    assert L.rejected_for_region("little")["id"] == "collapsed_hand"


def test_a_region_with_no_recorded_rejection_is_refused_not_substituted():
    with pytest.raises(VisualQAError, match="no rejected artefact"):
        L.rejected_for_region("wrist")


def test_every_rejected_leg_names_who_rejected_it_and_for_what():
    for record in L.legs_for(Leg.REJECTED):
        assert record["rejected_for"].strip()
        assert record["rejected_by"].strip()
        assert record["shows_regions"]
        assert len(record["sha256"]) == 64


def test_the_rejected_hashes_agree_with_the_promotion_chain():
    """Recomputed from bytes in this lane, and they match the shas
    CURRENT-PC-MASTER.json recorded independently."""
    assert L.by_id("low_shoulder")["sha256"] == \
        "7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4ec9b3d648d9f5c"
    assert L.by_id("collapsed_hand")["sha256"] == \
        "9fae9b36c7b008c80b96897f49ee20dee2313832cd24c6c12f7671484dc2ffce"


def test_the_new_leg_is_deliberately_unpinned():
    """Hashing a file another lane is actively writing pins nothing."""
    new = L.by_id("z3_candidates")
    assert new["sha256"] is None
    assert new["path"] is None
    assert new["resolve_at"] == "RENDER_TIME"
    assert new["namespace_is_forbidden_to_this_lane"] is True
    assert "false pin" in new["resolve_why"]


def test_resolve_new_refuses_a_relative_directory():
    with pytest.raises(VisualQAError, match="ABSOLUTE"):
        L.resolve_new("builds/_work/somewhere")


def test_resolve_new_says_so_when_the_directory_does_not_exist_yet(tmp_path):
    with pytest.raises(VisualQAError, match="expected state"):
        L.resolve_new(tmp_path / "not-yet")


def test_resolve_new_hashes_and_assert_unmoved_catches_a_change(tmp_path):
    (tmp_path / "c1.blend").write_bytes(b"one")
    (tmp_path / "c2.blend").write_bytes(b"two")
    resolved = L.resolve_new(tmp_path)
    assert resolved["resolved_count"] == 2
    assert L.assert_unmoved(resolved)["verdict"] == "UNMOVED"

    (tmp_path / "c2.blend").write_bytes(b"two, edited")
    with pytest.raises(VisualQAError, match="moved under the plan"):
        L.assert_unmoved(resolved)


def test_assert_unmoved_reports_a_new_candidate_without_failing(tmp_path):
    """A candidate appearing is normal while the authoring lane runs; a
    candidate CHANGING under a described plan is not."""
    (tmp_path / "c1.blend").write_bytes(b"one")
    resolved = L.resolve_new(tmp_path)
    (tmp_path / "c2.blend").write_bytes(b"two")
    report = L.assert_unmoved(resolved)
    assert report["appeared_since_plan"] == ["c2"]


def test_a_vanished_candidate_is_refused(tmp_path):
    (tmp_path / "c1.blend").write_bytes(b"one")
    (tmp_path / "c2.blend").write_bytes(b"two")
    resolved = L.resolve_new(tmp_path)
    (tmp_path / "c2.blend").unlink()
    with pytest.raises(VisualQAError, match="vanished"):
        L.assert_unmoved(resolved)


def test_the_authority_panel_governs_muscular_volume_and_has_no_camera():
    sheet = L.authority_panel()
    assert sheet["authority"] == "PRIMARY"
    assert sheet["camera"] is None
    assert "deltoid volume" in sheet["authority_for"]
    assert "CONCEPT SHEET > 3D MASTER" in sheet["authority_ruling"]


def test_the_design_targets_are_not_midpointed():
    targets = L.authority_panel()["design_targets"]
    assert targets["bideltoid_mm_primary_target"] == 534.2
    assert targets["bideltoid_mm_lower_acceptable_boundary"] == 523.5
    assert "do not midpoint" in targets["do_not_midpoint"].lower()
    midpoint = (534.2 + 523.5) / 2
    assert midpoint not in targets.values()


def test_the_stale_numbers_are_recorded_beside_the_measured_ones():
    numbers = L.document()["numbers_no_panel_may_be_authored_against"]
    assert numbers["stale_finger_lengths_mm"]["middle"] == 57.9
    assert numbers["measured_finger_lengths_mm"]["middle"] == 67.1665
    assert numbers["stale_common_scale_factor"] == 1.807
    assert numbers["measured_common_scale_factor"] == 1.558
    assert numbers["thumb_length_mm"] == 111.9999
    assert "4 total digits" in numbers["digit_canon"]


def test_the_original_resolves_through_the_source_lock_not_a_literal():
    record = L.by_id("approved_master")
    assert record["source_lock_id"] == "master_blend_0_1_0"
    assert "path" not in record or record.get("path") is None
    assert L.resolve_path(record).is_absolute()


def test_the_registry_json_is_valid_and_hand_authored():
    doc = json.loads(L.LEGS_PATH.read_text(encoding="utf-8"))
    assert doc["schema"] == "af-visualqa-legs/1"
    assert "HAND-AUTHORED DATA" in doc["authored"]
