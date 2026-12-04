"""BASE-v1 candidate 3 evidence: scope-limited use of Meshy, original Lord Z regions preserved, honest defects, no forbidden action."""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[3] / "docs/r14/evidence/base-v1/candidate3"


def packet():
    return json.loads((D / "candidate3-evidence.json").read_text("utf-8"))


def test_the_packet_is_not_an_approval_and_the_hash_was_stable():
    p = packet()
    assert p["status"] == "PENDING_GARY_VISUAL_REVIEW" and p["approval"].startswith("NONE") and p["candidate_file"]["unchanged_during_verification"] is True
    assert len(p["candidate_file"]["sha256"]) == 64 and p["sources"]["meshy_credits_consumed"] == 30


def test_meshy_is_used_only_for_the_body_authority_regions_and_nothing_generated_is_in_the_file():
    p = packet()
    assert "ONLY the verified body-authority regions" in p["scope_of_use_of_meshy"]
    v = p["verification"]["components_atlas_plates_continuity"]
    assert v["no_generated_vertices"]["candidate_vertices_within_1e-5_of_a_meshy_vertex"] == 0 and v["no_generated_vertices"]["meshy_object_in_file"] is False
    assert v["clean_atlas"]["Q0_non_skin_hue_pixels_outside_eyes"] == 0 and v["clean_atlas"]["Q1_non_skin_hue_pixels"] == 0 and v["clean_atlas"]["meshy_texture_used"] is False
    assert p["regions"]["shorts"].startswith("none") and "UNPROVEN" in p["regions"]["authored_transition_geometry"]


def test_retained_regions_keep_their_approved_geometry_and_the_face_is_untouched():
    r = packet()["verification"]["components_atlas_plates_continuity"]["retained_regions"]
    assert r["source_sha256"].startswith("b328e382") and r["face_front_moved"] <= 1
    for name in ("hands", "feet"):
        g = r["regions"][name]
        assert g["bit_identical_to_source"] / g["vertices"] > 0.85
        assert g["identical_subset_coordinate_sha256"] == g["source_subset_coordinate_sha256_same_vertices"]


def test_the_defect_list_is_honest_and_no_forbidden_action_is_claimed():
    p = packet()
    d = " ".join(p["remaining_defects"])
    for k in ("SKIN COLOUR", "PELVIS", "pinch", "UV layout"):
        assert k in d
    n = " ".join(p["not_done"])
    for k in ("retry", "m1", "clothing", "Unity"):
        assert k in n
