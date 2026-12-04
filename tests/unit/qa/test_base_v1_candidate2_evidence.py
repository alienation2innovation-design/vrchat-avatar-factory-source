"""The BASE-v1 candidate 2 evidence packet: bound to the approved blueprint, honest about scope, and internally consistent (no Blender needed)."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACKET = REPO / "docs/r14/evidence/base-v1/candidate2/candidate2-evidence.json"
BLUEPRINT = REPO / "assets/reference/lord-z/base-body-blueprint/v1"


def packet():
    return json.loads(PACKET.read_text("utf-8"))


def test_the_packet_is_not_an_approval_and_binds_the_exact_candidate():
    p = packet()
    assert p["status"] == "PENDING_GARY_VISUAL_REVIEW" and p["approval"].startswith("NONE")
    sha = p["candidate_file"]["sha256"]
    assert len(sha) == 64 and set(sha) <= set("0123456789abcdef")
    assert p["review_copy"]["sha256"] != sha and p["operation_id"].startswith("base-v1-")
    assert p["preview"]["preview_id"].startswith("pv-")


def test_the_blueprint_is_visual_direction_only_and_its_hashes_match_the_approval_record():
    p = packet()
    ap = json.loads((BLUEPRINT / "APPROVAL.json").read_text("utf-8"))
    assert p["source_hashes"]["blueprint_board_sha256"] == ap["board"]["sha256"]
    assert p["source_hashes"]["blueprint_views"] == ap["views"]
    assert "visual direction only" in p["scope_of_authority"]["blueprint"]
    for k in ("3D geometry", "clothing", "earrings", "face paint", "cuffs", "jewelry", "human testing"):
        assert k in p["scope_of_authority"]["not_approved"]
    assert p["source_hashes"]["lord_z_source_b328e382"].startswith("b328e382")


def test_no_forbidden_action_is_claimed_and_the_defects_are_stated():
    p = packet()
    nd = " ".join(p["not_done"])
    for k in ("Meshy", "Unity", "merge", "headset", "clothing"):
        assert k in nd
    assert len(p["remaining_defects"]) >= 8
    assert any("pinch" in d for d in p["remaining_defects"])                   # the surface is NOT claimed to be a clean 2-manifold
    topo = p["verification_results"]["topology"]
    assert topo["closed_manifold"] is False and topo["closed_edge_manifold_ignoring_pinch_vertices"] is True
    assert topo["boundary_edges"] == 0 and topo["inconsistent_winding_edges"] == 0
    w = p["verification_results"]["weights"]
    assert w["unweighted_vertices"] == 0 and w["max_influences"] <= 4
    assert p["verification_results"]["shape_keys"]["names_equal_to_source"] is True


def test_the_temporary_shorts_are_separate_from_the_body_authority():
    p = packet()
    assert "TEMP_Shorts" in p["what_was_done"]["temp_shorts"] and "not body authority" in p["what_was_done"]["temp_shorts"]
    mats = p["gate_2_clean_base_on_this_file"]["materials"]
    assert "AF_LimbGarment" not in mats and not any(m.startswith("LB_beeruz") for m in mats)
