"""BASE-v1 multi-view generation: bounded, Gary-minted, bound to the approved plates; candidate 2 and the refused methods are recorded."""
import json
from pathlib import Path

from factory.generation import lordz_base_reference as LR

REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "avatar-projects/lord-z/base-v1"


def test_the_campaign_is_one_bounded_task_and_needs_a_gary_typed_token():
    c = json.loads((REPO / "agents/campaigns/lord-z-base-mv-1.json").read_text("utf-8"))
    assert len(c["candidates"]) == 1 and c["limits"]["batch_limit"] == 1 and c["limits"]["credit_ceiling"] == 30 <= 60
    assert c["spend"]["require_confirm_token"] and c["spend"]["durable_authorization"] is False
    assert c["reference"]["ordered_view_ids"] == ["base_front", "base_left", "base_back", "base_right"]
    ap = json.loads((REPO / "assets/reference/lord-z/base-body-blueprint/v1/APPROVAL.json").read_text("utf-8"))
    assert list(c["reference"]["expected_view_digests"].values()) == [ap["views"][k] for k in ("front", "left", "back", "right")]


def test_the_pack_is_the_exact_approved_plates(tmp_path):
    doc = LR.build_pack(tmp_path, repo_root=REPO)
    assert doc["ordered_view_ids"][0] == "base_front" and doc["geometric_multiview_registration"] == "NOT_MEASURED"
    for v in doc["views"]:
        assert (tmp_path / v["path"]).read_bytes() == Path(v["source_path"]).read_bytes()


def test_the_authorization_record_spent_nothing_and_rejections_are_recorded():
    a = json.loads((BASE / "MESHY-MV-1-AUTHORIZATION.json").read_text("utf-8"))
    assert a["spent"] == {"tasks": 0, "credits": 0}
    assert a["bounds"]["tasks_total_max"] == 2 and a["bounds"]["retries_max"] == 1
    assert a["bounds"]["credit_total_ceiling"] == 60 and a["bounds"]["automatic_retry"] is False
    assert a["gary_authorization_context"]["answer_verbatim"] == "yes i approve"
    assert "SPEND_GRANT_NOT_YET_MINTED" in a["status"]
    r = json.loads((BASE / "REJECTIONS.json").read_text("utf-8"))
    assert r["rejected_candidates"][0]["status"] == "REJECTED_SILHOUETTE_ONLY_FLAT_SKIN"
    assert {m["id"] for m in r["refused_methods"]} == {"TEMPLATE_PER_SLICE_PROFILE_SCALING_AS_SHAPING", "DELETE_APPROVED_HEAD_ARM_TEXTURES"}


def test_blueprint_is_visual_direction_not_fake_metric_geometry(tmp_path):
    doc = LR.build_pack(tmp_path, repo_root=REPO)
    assert doc["geometric_multiview_registration"] == "NOT_MEASURED"
    assert doc["plate_annotations_are_not_geometry_authority"] is True
    assert "does not make" in doc["calibrated_cameras"]
    assert not (REPO / "assets/reference/lord-z/base-body-blueprint/v1/landmarks.json").exists()


def test_old_reference_request_draft_cannot_be_mistaken_for_the_live_campaign():
    draft = json.loads((BASE / "MESHY-REFERENCE-REQUEST.DRAFT.json").read_text("utf-8"))
    assert draft["status"] == "SUPERSEDED_BY_LORD_Z_BASE_MV_1__DO_NOT_SUBMIT"
    assert draft["spend_authorized"] is False
    assert draft["superseded_by"]["campaign"] == "agents/campaigns/lord-z-base-mv-1.json"
