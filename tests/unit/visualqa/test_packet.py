"""The packet, and the six things it refuses to let through.

Each refusal is driven to failure with a mangled packet, because a gate
that has never failed has never been tested.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.visualqa import packet as PK
from factory.visualqa.contracts import Comparability, PacketError

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def body():
    return PK.build(compose_boards=False)


def test_the_packet_builds_and_validates_itself(body):
    assert body["validation"]["verdict"] == "PACKET_HONEST"
    assert body["validation"]["problems"] == 0
    assert len(body["validation"]["regions"]) == 13


def test_the_packet_says_what_it_is_not(body):
    assert "not" in body["what_this_is_not"].lower()
    assert "Gary is the visual gate" in body["what_this_is_not"]
    assert "NOT RUN" in body["blender"]


def test_the_packet_carries_the_governing_authority(body):
    assert body["authority"]["for_muscular_arm_volume"] == \
        "CONCEPT SHEET > 3D MASTER"
    assert body["authority"]["authority_panel"]["authority"] == "PRIMARY"
    assert "FEATURE" in body["authority"][
        "feature_specific_not_file_specific"].upper()


def test_the_packet_carries_camera_provenance(body):
    provenance = body["camera_provenance"]
    assert provenance["subject_attachment"]["verdict"] == "SUBJECT_ATTACHED"
    assert len(provenance["plan_digest"]) == 64
    assert provenance["live_manifest_check"]["state"] in (
        "MATCHES", "LIVE_MANIFEST_ABSENT")


def test_the_reading_guide_explains_why_there_is_no_green(body):
    guide = body["how_to_read_a_board"]
    assert guide["panel_order"] == ["ORIGINAL", "REJECTED", "NEW",
                                    "AUTHORITY"]
    assert "would read as approval" in guide["why_no_green"]
    assert "armatures: 0" in guide["the_original_is_always_amber"]


def test_all_four_gaps_reach_the_packet(body):
    ids = {g["id"] for g in body["reference_gaps"]["declared_gaps"]}
    assert ids == {"axilla_shape", "anatomical_wrist_radius",
                   "thumb_trajectory", "individual_finger_geometry"}
    assert body["reference_gaps"]["flagged_regions"] == [
        "axilla", "index", "little", "middle", "thumb", "wrist"]


# ---------------------------------------------------------------------
# the refusals, each driven to failure
# ---------------------------------------------------------------------

def test_a_packet_missing_a_gap_is_refused(body):
    mangled = copy.deepcopy(body)
    mangled["reference_gaps"]["declared_gaps"] = \
        mangled["reference_gaps"]["declared_gaps"][:2]
    with pytest.raises(PacketError, match="thumb_trajectory"):
        PK.validate(mangled)


def test_a_certifiable_pair_across_two_poses_is_refused(body):
    """The single most important refusal in the package. Gary's ruling:
    never certify or reject anatomy from a pose-confounded comparison."""
    mangled = copy.deepcopy(body)
    row = next(r for r in mangled["plan"]["rows"]
               if r["region"] == "shoulder" and r["pose"] == "t_pose")
    pair = next(p for p in row["pairs"]
                if set(p["between"]) == {"approved_master", "low_shoulder"})
    pair["intended_comparability"] = Comparability.MATCHED_COMPARABLE.value
    with pytest.raises(PacketError, match="pose"):
        PK.validate(mangled)


def test_a_certifiable_pair_on_a_diagnostic_only_view_is_refused(body):
    mangled = copy.deepcopy(body)
    row = next(r for r in mangled["plan"]["rows"]
               if r["region"] == "axilla" and r["pose"] == "t_pose")
    row["view"] = "axilla_apose_l"
    row["pairs"].append({
        "between": ["low_shoulder", "z3_candidates"],
        "intended_comparability": Comparability.MATCHED_COMPARABLE.value,
        "certifiable": True})
    with pytest.raises(PacketError, match="DIAGNOSTIC ONLY"):
        PK.validate(mangled)


def test_a_pair_naming_a_panel_that_is_not_in_its_row_is_refused(body):
    mangled = copy.deepcopy(body)
    row = mangled["plan"]["rows"][1]
    row["pairs"].append({
        "between": ["low_shoulder", "some_other_build"],
        "intended_comparability": Comparability.MATCHED_COMPARABLE.value,
        "certifiable": True})
    with pytest.raises(PacketError, match="not a panel of its row"):
        PK.validate(mangled)


def test_a_packet_that_dropped_a_region_is_refused(body):
    mangled = copy.deepcopy(body)
    mangled["plan"]["rows"] = [r for r in mangled["plan"]["rows"]
                               if r["region"] != "little"]
    with pytest.raises(PacketError, match="little"):
        PK.validate(mangled)


@pytest.mark.parametrize("key", ["approved", "visual_approval", "promoted",
                                 "human_test_ready", "headset_test"])
def test_a_key_that_reads_as_a_decision_is_refused(body, key):
    mangled = copy.deepcopy(body)
    mangled["plan"]["rows"][0][key] = True
    with pytest.raises(PacketError, match="read as a decision"):
        PK.validate(mangled)


def test_the_word_verdict_is_deliberately_allowed(body):
    """Mechanical checks legitimately report one; banning the word would
    only rename SUBJECT_ATTACHED, UNMOVED and NO_SILENT_UPGRADE."""
    assert "verdict" not in PK.FORBIDDEN_KEYS
    mangled = copy.deepcopy(body)
    mangled["plan"]["rows"][0]["verdict"] = "SOME_CHECK_PASSED"
    assert PK.validate(mangled)["verdict"] == "PACKET_HONEST"


def test_an_unreviewed_top_level_key_is_refused(body):
    mangled = copy.deepcopy(body)
    mangled["recommendation"] = "ship it"
    with pytest.raises(PacketError, match="unreviewed top-level"):
        PK.validate(mangled)


def test_all_problems_are_reported_at_once_not_the_first(body):
    """House style: all errors at once. A packet with three faults that
    reported one would take three runs to fix."""
    mangled = copy.deepcopy(body)
    mangled["recommendation"] = "ship it"
    mangled["plan"]["rows"] = [r for r in mangled["plan"]["rows"]
                               if r["region"] != "little"]
    mangled["reference_gaps"]["declared_gaps"] = []
    with pytest.raises(PacketError) as caught:
        PK.validate(mangled)
    assert "3 packet problem(s)" in str(caught.value)


# ---------------------------------------------------------------------
# writing
# ---------------------------------------------------------------------

def test_build_refuses_a_relative_out_dir():
    with pytest.raises(PacketError, match="ABSOLUTE"):
        PK.build("builds/_agents/z-visual-qa")


def test_build_refuses_to_compose_boards_with_nowhere_to_put_them():
    with pytest.raises(PacketError, match="output directory"):
        PK.build(None, compose_boards=True)


def test_a_written_packet_round_trips(tmp_path):
    body = PK.build(tmp_path, repo_root=REPO_ROOT, limit=2)
    written = json.loads((tmp_path / "packet.json").read_text("utf-8"))
    assert written["packet_digest"] == body["packet_digest"]
    assert (tmp_path / "render-jobs.json").exists()
    assert body["boards"]["board_count"] == 2
    assert PK.summary(body)["validation"] == "PACKET_HONEST"


def test_the_packet_digest_is_stable_for_a_fixed_clock():
    import datetime as dt
    fixed = dt.datetime(2026, 9, 3, 12, 0, 0, tzinfo=dt.UTC)
    first = PK.build(compose_boards=False, now=fixed)
    second = PK.build(compose_boards=False, now=fixed)
    assert first["packet_digest"] == second["packet_digest"]


def test_the_summary_reports_the_shape_a_reader_needs(body):
    summary = PK.summary(body)
    assert summary["regions"] == 13
    assert summary["poses"] == 6
    assert summary["declared_gaps"] == 4
    assert summary["render_jobs"] == 20
    assert summary["certifiable_pairs"] < summary["pairs"]
    assert summary["pose_confounded_pairs"] > 0
