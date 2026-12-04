"""The refusals, tested as MECHANISM rather than trusted as prose.

Everything this lane promises not to do is only worth the paper it is
written on if a test fails when the promise is broken. These are those
tests.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import silhouette_score as ss
from factory.rc1g.contracts import ViewId

from .conftest import FIXTURE, FIXTURE_AXIS_CONVENTION


# ---------------------------------------------------------------------
# A clipped subject's score is not offered as a whole subject's score
# ---------------------------------------------------------------------


def test_clipped_view_withholds_the_plain_iou_key(fixture_mesh):
    """`record["iou"]` must be UNREACHABLE for a clipped subject.

    Prose saying "beware, this is cropped" is not a refusal. A
    consumer reading `iou` has to get nothing.
    """
    record = ss.score_view(ViewId.SHEET_PROFILE, fixture_mesh)
    assert record["subject_integrity"] == ss.INTEGRITY_CLIPPED
    assert "iou" not in record
    assert record["iou_of_clipped_subject"] > 0.0
    assert "why_no_iou" in record
    assert record["framing"]["scored_band_area_outside_fraction"] > 0.0


def test_whole_view_publishes_iou_and_no_clipped_key(procedural):
    """And the WHOLE branch is real, not theoretical: the procedural
    head is fully inside the profile and three-quarter frames."""
    record = ss.score_view(ViewId.SHEET_PROFILE, procedural)
    assert record["subject_integrity"] == ss.INTEGRITY_WHOLE
    assert record["iou"] > 0.0
    assert "iou_of_clipped_subject" not in record
    assert "why_no_iou" not in record
    assert record["framing"]["scored_band_area_outside_fraction"] == 0.0


def test_integrity_ignores_geometry_below_the_scored_band(procedural):
    """The procedural mesh carries a whole BODY below the head. That
    is excluded by the band, not cut off by the camera, and must not
    be reported as clipping."""
    record = ss.score_view(ViewId.SHEET_PROFILE, procedural)
    framing = record["framing"]
    assert framing["reach_beyond_frame_in_frame_widths"]["bottom"] > 0.0
    assert "bottom" not in framing["band_edges_crossed"]
    assert record["subject_integrity"] == ss.INTEGRITY_WHOLE


# ---------------------------------------------------------------------
# No aggregate without a weighting somebody OWNS
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def four_views(procedural):
    return ss.score_mesh(procedural)["views"]


def test_combine_refuses_an_unnamed_weighting(four_views):
    with pytest.raises(ss.SilhouetteScoreError, match="NAMED"):
        ss.combine(four_views, weighting_name="  ", owner="somebody",
                   weights={v.value: 1.0 for v in ViewId})


def test_combine_refuses_an_unowned_weighting(four_views):
    with pytest.raises(ss.SilhouetteScoreError, match="OWNER"):
        ss.combine(four_views, weighting_name="EQUAL", owner="",
                   weights={v.value: 1.0 for v in ViewId})


def test_combine_refuses_weights_that_do_not_cover_the_views(
        four_views):
    weights = {v.value: 1.0 for v in ViewId}
    weights.pop("sheet_front")
    with pytest.raises(ss.SilhouetteScoreError, match="exactly"):
        ss.combine(four_views, weighting_name="EQUAL", owner="me",
                   weights=weights)


def test_combine_refuses_unknown_views(four_views):
    weights = {v.value: 1.0 for v in ViewId}
    weights["sheet_back"] = 1.0
    with pytest.raises(ss.SilhouetteScoreError, match="exactly"):
        ss.combine(four_views, weighting_name="EQUAL", owner="me",
                   weights=weights)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"),
                                 float("inf")])
def test_combine_refuses_a_non_positive_or_non_finite_weight(
        four_views, bad):
    weights = {v.value: 1.0 for v in ViewId}
    weights["sheet_front"] = bad
    with pytest.raises(ss.SilhouetteScoreError, match="positive"):
        ss.combine(four_views, weighting_name="EQUAL", owner="me",
                   weights=weights)


def test_combined_value_inherits_clipping(fixture_mesh):
    per_view = ss.score_mesh(fixture_mesh)["views"]
    combined = ss.combine(
        per_view, weighting_name="EQUAL_WEIGHT_FOUR_VIEWS",
        owner="the test", weights={v.value: 1.0 for v in ViewId})
    assert combined["subject_integrity"] == ss.INTEGRITY_CLIPPED
    assert "value" not in combined
    assert combined["value_of_clipped_subjects"] > 0.0
    assert combined["clipped_views"] == sorted(v.value for v in ViewId)


def test_combine_honours_the_weights_it_was_given(four_views):
    """A stated weighting has to actually be the weighting used."""
    weights = {"sheet_front": 3.0, "sheet_profile": 1.0,
               "sheet_three_quarter": 1.0, "sheet_closeup": 1.0}
    combined = ss.combine(four_views,
                          weighting_name="FRONT_HEAVY",
                          owner="the test", weights=weights)
    value = combined.get("value",
                         combined.get("value_of_clipped_subjects"))
    expected = sum(
        weights[name] * (record.get(
            "iou", record.get("iou_of_clipped_subject")))
        for name, record in four_views.items()) / sum(weights.values())
    assert value == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------
# The things this lane must never grow
# ---------------------------------------------------------------------


def test_the_module_offers_no_ranking_or_verdict_api():
    """A ranking API is the thing this lane is forbidden to have, so
    its absence is asserted rather than assumed."""
    forbidden = ("rank", "ranking", "best", "champion", "winner",
                 "pick", "promote", "approve", "eligible",
                 "eligibility", "verdict", "gate", "pass_", "sort")
    public = {name for name in dir(ss) if not name.startswith("_")}
    for name in public:
        lowered = name.lower()
        assert not any(lowered == word or lowered.startswith(word + "_")
                       for word in forbidden), name


def test_score_mesh_does_not_aggregate_on_its_own(procedural):
    """The caller owns any combination. `score_mesh` must not sneak
    one in under a default weighting."""
    record = ss.score_mesh(procedural)
    assert "combined" not in record
    assert set(record["views"]) == {v.value for v in ViewId}


def test_every_record_carries_its_blind_spots(procedural):
    record = ss.score_view(ViewId.SHEET_FRONT, procedural)
    assert record["blind_spots"] == list(ss.BLIND_SPOTS)
    assert any("INSIDE THE OUTLINE" in line for line in ss.BLIND_SPOTS)
    assert any("WALL THICKNESS" in line for line in ss.BLIND_SPOTS)
    assert any("PROPORTIONAL" in line for line in ss.BLIND_SPOTS)


def test_every_record_carries_the_camera_status(procedural,
                                                camera_data):
    """Every committed camera is LOW_CONFIDENCE and the score is never
    upgraded above its camera."""
    for view in ViewId:
        record = ss.score_view(view, procedural,
                               camera=ss.pose_camera(view, camera_data))
        assert record["camera"]["status"] == "LOW_CONFIDENCE"


def test_rights_block_stays_false():
    assert ss.RIGHTS["commercial_use_cleared"] is False
    assert ss.RIGHTS["usable_as_training_data"] is False
    assert ss.RIGHTS["exact_reproduction"] is False
    assert ss.RIGHTS["reference_ownership"] == "OWNED_ORIGINAL"
    assert ss.RIGHTS["protected_character_constraint"] == "ACTIVE"


def test_the_excluded_image_is_proved_absent_by_hash():
    proof = ss.image_input_proof()
    assert proof["excluded_image_was_an_input"] is False
    assert proof["secondary_authorisation_spent"] is False
    hashes = {entry["sha256"] for entry in proof["inputs"]}
    assert ss.EXCLUDED_IMAGE_SHA256 not in hashes
    assert len(hashes) == len(proof["inputs"])


def test_excluded_hash_matches_the_tracked_manifest():
    """The hash this module refuses is the hash the asset manifest
    actually classifies EXCLUDED_FROM_DESIGN_TARGET -- a typo here
    would make the proof vacuous."""
    import json
    from pathlib import Path
    root = Path(ss.REPO_ROOT)
    manifest = json.loads(
        (root / "assets/reference/lord-beeruz/MANIFEST.json")
        .read_text(encoding="utf-8"))
    excluded = [entry["sha256"] for entry in manifest["files"].values()
                if entry["classification"] == "EXCLUDED_FROM_DESIGN_"
                "TARGET"]
    assert excluded == [ss.EXCLUDED_IMAGE_SHA256]


def test_no_candidate_path_is_baked_into_the_module():
    """Lane A's candidates do not exist while this lane runs, and the
    Lead re-runs this CLI over them at integration. A hard-wired
    candidate location is the review board's N2 defect repeating."""
    source = (ss.REPO_ROOT / "factory" / "generation"
              / "silhouette_score.py").read_text(encoding="utf-8")
    for smell in ("builds/_agents", "builds\\_agents", "/candidates/",
                  "N2-C", "N1-B", "N2-E", "N1-A", "N3-M0", "N3-S0",
                  "candidate-20260829", "conditioning-sweep",
                  "runtime-hunyuan", "mesher-sweep", "C:/", "C:\\"):
        assert smell not in source, smell


def test_load_mesh_refuses_an_unplaceable_mesh():
    """`normalize` refuses when the stated axes contradict what it
    measures. That refusal must propagate as a refusal, not become a
    confident wrong placement."""
    with pytest.raises(ss.SilhouetteScoreError, match="could not be "
                                                     "placed"):
        ss.load_mesh(FIXTURE, label="WRONG_CONVENTION",
                     axis_convention="BLENDER",
                     stated_front="-Y", stated_up="+Z")


def test_load_mesh_refuses_a_missing_file(tmp_path):
    with pytest.raises(ss.SilhouetteScoreError, match="no candidate"):
        ss.load_mesh(tmp_path / "absent.glb", label="ABSENT")


def test_stated_axes_are_recorded_as_stated_not_measured(fixture_mesh):
    assert fixture_mesh["axes_origin"] == "STATED_BY_OPERATOR"
    assert fixture_mesh["stated_front"] == "-Y"
    assert fixture_mesh["stated_up"] == "+Z"
    assert fixture_mesh["frame_confidence"] == "ESTIMATED"
    assert fixture_mesh["axis_convention"] == FIXTURE_AXIS_CONVENTION
