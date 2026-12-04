"""Must-fail fixtures for the cuff placement, wrap-free object set, placement proof and source preservation (Gary 2026-10-12)."""
import copy
import json
from pathlib import Path

import pytest

from factory.avatar import cuff_hand_clearance as HC
from factory.avatar import cuff_inspection as CI

ROOT = Path(__file__).resolve().parents[3]
EVID = json.loads((ROOT / "docs/r14/evidence/lord-z-sale/cuff-proto-20261012/wrist-interface.json").read_text("utf-8"))
CONTRACT = json.loads((ROOT / "contracts/reference/lord-z-final-target.json").read_text("utf-8"))
HAND = "b328e3823647d664a506a498e42eacf83237ebe5536e0608994bd9a02f170293"
C04_BASE = CONTRACT["exact_reviewed_appearance_candidate"]["base_map_sha256"]
LEGACY_SRC = "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c"      # geometry source: carries the leaf texture


def proof(**over):
    views = [{"id": v, "sha256": "a" * 64, "contains": ["hand", "wrist", "cuff"], "source_sha256": "b" * 64, "candidate_sha256": "c" * 64,
              "kinds": ["textured", "clay", "wireframe"]}
             for v in CI.PLACEMENT_VIEWS]
    p = {"hand_geometry_sha256": HAND, "fixture_kind": "approved_hand_and_wrist", "views": views}
    p.update(over)
    return p


def _pose_rec():
    return {"sampling_mm": 1.0, "bvh_overlap_pairs": 0, "intersecting_cuff_faces_total": 0, "intersecting_cuff_faces": {}, "covered_protected_samples_total": 0,
            "covered_protected_samples": {}, "min_distance_to_protected_mm": 1.2, "sampled_sign_trusted": False}


def clearance_report():
    rest = {**_pose_rec(), "sectors_measured": 72, "gap_min_mm": 1.0, "gap_max_mm": 3.0, "sector_gap_mm": [2.0] * 72}
    cl = {n: {"triangles": 10, "sha256": "a" * 64} for n in HC.PROTECTED_CLASSES}
    return {"binding": {"fixture_kind": "approved_hand_and_wrist", "hand_geometry_sha256": HAND, "protected_classes": cl, "sectors": 72, "wrist_profile_sampling_mm": 1.0, "sectors_interpolated": 0},
            "rest": rest, "poses": {n: _pose_rec() for n in HC.POSES if n != "rest"}}


def good():
    return {"weight_summary": {"hand_bone_max_weight": 0.0, "lowerarm_min_weight": 1.0}, "lineage_sha256": ["f" * 64], "hand_clearance": clearance_report(), "cuff_distal_edge_proximal_of_wrist_plane_mm": 0.5, "exposed_purple_forearm_gap_mm": 0.5,
            "candidate_objects": ["Cuff_Left", "Trim_Cuff_Left_Rings"], "intermediate_objects_between_cuff_and_hand": [],
            "placement_proof": proof(), "fused_hand_or_finger_faces": 0, "features_measured_in": "clay",
            "ring_bands": {"count": 4, "min_modeled_relief_mm": 0.4},
            "appearance": {"appearance_source_sha256": [C04_BASE], "leaf_scan": {"performed": True, "method": "authority_hash_match", "hits": 0}},
            "ornament": {"gold_edge_rims": {"count": 2, "modeled_relief_mm": 0.9, "relief_source": "geometry_clay"}, "layered_rings": {"count": 4, "modeled_relief_mm": 0.8, "relief_source": "geometry_clay"},
                         "diamond": {"count": 3, "modeled_relief_mm": 2.4, "facets": 13, "relief_source": "geometry_clay"}, "bezel": {"count": 3, "modeled_relief_mm": 1.9, "relief_source": "geometry_clay"},
                         "side_gems": {"count": 6, "modeled_relief_mm": 1.8, "relief_source": "geometry_clay"}, "crescents": {"count": 6, "modeled_relief_mm": 1.4, "relief_source": "geometry_clay"}}}


def problems(m):
    return CI.inspection_problems(m, CONTRACT, [HAND])


def test_a_candidate_that_meets_every_rule_passes():
    assert problems(good()) == []


def test_a_cuff_far_up_the_forearm_is_refused():
    m = good()
    m["cuff_distal_edge_proximal_of_wrist_plane_mm"] = 40.0
    assert any("too far up the forearm" in p for p in CI.placement_problems(m))
    m["cuff_distal_edge_proximal_of_wrist_plane_mm"] = CI.CUFF_DISTAL_FROM_WRIST_MAX_MM + 0.1
    assert CI.placement_problems(m)


def test_a_cuff_that_overruns_the_wrist_toward_the_hand_is_refused():
    m = good()
    m["cuff_distal_edge_proximal_of_wrist_plane_mm"] = -9.0
    assert any("overruns the wrist plane" in p for p in CI.placement_problems(m))


def test_a_large_exposed_purple_forearm_gap_is_refused():
    m = good()
    m["exposed_purple_forearm_gap_mm"] = 52.0
    assert any("purple forearm shows" in p for p in CI.placement_problems(m))


def test_an_unmeasured_placement_is_a_failure_not_a_pass():
    assert len(CI.placement_problems({})) == 2


@pytest.mark.parametrize("name", ["Garment_Wrap_Left", "Wrap_Cuff_Left", "Spacer_Left", "Garment_Connector_Left", "pale_wrap"])
def test_any_wrap_or_spacer_object_is_refused(name):
    m = good()
    m["candidate_objects"] = ["Cuff_Left", name]
    assert any("wrap/spacer/connector" in p for p in CI.object_problems(m)), name


def test_an_object_that_is_not_a_source_cuff_object_is_refused_and_an_invented_object_between_cuff_and_hand_too():
    m = good()
    m["candidate_objects"] = ["Cuff_Left", "Ornament_Gems"]
    assert any("not a cuff object" in p for p in CI.object_problems(m))
    m = good()
    m["intermediate_objects_between_cuff_and_hand"] = ["Thing"]
    assert any("sit between the cuff and the hand" in p for p in CI.object_problems(m))
    m = good()
    m.pop("intermediate_objects_between_cuff_and_hand")
    assert any("not measured" in p for p in CI.object_problems(m))
    assert CI.object_problems({})


def test_placement_proof_without_the_actual_approved_hand_is_refused():
    assert CI.proof_problems(None, [HAND])
    assert any("approved hand" in p for p in CI.proof_problems(proof(hand_geometry_sha256="0" * 64), [HAND]))
    assert any("approved hand" in p for p in CI.proof_problems(proof(hand_geometry_sha256=None), [HAND]))


@pytest.mark.parametrize("kind", ["cylinder", "generic_arm", "radial_fixture", "stub", "primitive", None, "approved_arm"])
def test_a_cylinder_or_generic_arm_fixture_is_not_placement_proof(kind):
    assert any("not proof" in p for p in CI.proof_problems(proof(fixture_kind=kind), [HAND])), kind


def test_the_proof_needs_matched_front_back_radial_and_ulnar_views_with_hand_wrist_and_cuff():
    for vid in CI.PLACEMENT_VIEWS:
        p = proof()
        p["views"] = [v for v in p["views"] if v["id"] != vid]
        assert any(f"{vid} view is missing" in x for x in CI.proof_problems(p, [HAND])), vid
    for part in ("hand", "wrist", "cuff"):
        p = proof()
        p["views"][0]["contains"] = [x for x in p["views"][0]["contains"] if x != part]
        assert any(f"does not contain the {part}" in x for x in CI.proof_problems(p, [HAND])), part
    p = proof()
    p["views"][1].pop("source_sha256")
    assert any("matched source/candidate pair" in x for x in CI.proof_problems(p, [HAND]))


def test_fused_hand_or_finger_geometry_is_refused():
    m = good()
    m["fused_hand_or_finger_faces"] = 312
    assert any("fused into the cuff" in p for p in CI.fusion_problems(m))
    m.pop("fused_hand_or_finger_faces")
    assert any("not measured" in p for p in CI.fusion_problems(m))


def test_lost_ring_bands_and_painted_relief_are_refused():
    m = good()
    m["ring_bands"] = {"count": 1, "min_modeled_relief_mm": 0.4}
    assert any("ring_bands: 1 found" in p for p in CI.preservation_problems(m, CONTRACT))
    m = good()
    m["ring_bands"]["min_modeled_relief_mm"] = 0.05
    assert any("painted or absent" in p for p in CI.preservation_problems(m, CONTRACT))
    m = good()
    m["features_measured_in"] = "textured"
    assert any("measured in clay" in p for p in CI.preservation_problems(m, CONTRACT))
    assert len(CI.preservation_problems({}, CONTRACT)) >= 3


def test_legacy_source_geometry_cannot_be_promoted_to_the_candidates_appearance_authority():
    m = good()
    m["appearance"]["appearance_source_sha256"] = [LEGACY_SRC]
    assert any("legacy leaf source" in p and "geometry only" in p for p in problems(m))


def test_a_leaf_bearing_candidate_is_refused_whatever_its_colour_statistics_say():
    m = good()
    m["appearance"]["leaf_scan"] = {"performed": True, "method": "colour_fraction", "hits": 0}      # the green share matches: still refused
    assert any("colour or green-area statistics" in p for p in problems(m))
    m["appearance"]["leaf_scan"] = {"performed": True, "method": "semantic_review", "hits": 1}
    assert any("imagery found" in p for p in problems(m))
    m["appearance"]["leaf_scan"] = {"performed": False}
    assert any("no leaf/cannabis scan" in p for p in problems(m))
    m.pop("appearance")
    assert any("no appearance record" in p for p in problems(m))


def test_a_candidate_that_preserves_the_legacy_green_motif_is_refused():
    m = good()
    m["appearance"]["preserves_legacy_motif"] = True
    assert any("forbidden" in p for p in problems(m))


@pytest.mark.parametrize("kind", CI.PLACEMENT_KINDS)
def test_the_placement_views_need_textured_clay_and_wireframe_captures(kind):
    p = proof()
    p["views"][2]["kinds"] = [k for k in p["views"][2]["kinds"] if k != kind]
    assert any(f"no {kind} capture" in x for x in CI.proof_problems(p, [HAND]))


def test_the_refused_fixture_aeada896_fails_placement_by_its_own_measurements():
    """Real numbers from wrist-interface.json: the prototype sat 58.7 / 63.6 mm proximal of the wrist plane."""
    for side in ("Left", "Right"):
        s = EVID["sides"][side]
        plane = CI.wrist_plane_mm({float(k): v for k, v in s["radius_mm_by_station"].items()})
        assert plane == pytest.approx(s["wrist_plane_mm_from_joint"], abs=0.05)
        cuff_distal = s["fixture_extent_mm_from_joint"][f"Garment_Cuff_{side}"][1]
        m = good()
        m.update(cuff_distal_edge_proximal_of_wrist_plane_mm=plane - cuff_distal, exposed_purple_forearm_gap_mm=plane - cuff_distal)
        assert any("too far up the forearm" in p for p in CI.placement_problems(m)), side
        assert plane - cuff_distal > 50.0


def test_the_wrist_plane_needs_a_profile_that_can_answer():
    assert CI.wrist_plane_mm({}) is None
    assert CI.wrist_plane_mm({-40: 30.0, -30: 30.0, -10: 31.0, 10: 32.0}) is None


def test_the_card_and_the_packet_carry_the_same_numbers_the_gate_enforces():
    card = json.loads((ROOT / "avatar-projects/lord-z/designs/cuff.json").read_text("utf-8"))["placement"]
    pkt = json.loads((ROOT / "avatar-projects/lord-z/generation-packets/cuff-1/PACKET.json").read_text("utf-8"))["placement"]
    for r in (card["rules"], pkt["rules"]):
        assert r["gap_min_mm"] == HC.GAP_MIN_MM and r["gap_max_mm"] == HC.GAP_MAX_MM and r["sectors"] == HC.SECTORS and r["sampling_mm"] == HC.SAMPLING_MM
        assert r["poses"] == list(HC.POSES) and r["intersecting_triangle_pairs"] == 0 and r["protected_samples_covered_by_the_cuff"] == 0
    assert HAND in json.dumps(card) and pkt["proof_required"]["hand_geometry_sha256"] == [HAND]
    assert "surrogate_retired" in pkt


# ---- modeled ornament: flat texture relief can never satisfy it (Codex 2026-10-12) -------------------------------------------------------------
@pytest.mark.parametrize("name", CI.ORNAMENT_MINIMA)
def test_each_missing_modeled_ornament_is_refused(name):
    m = good()
    m["ornament"].pop(name)
    assert any(p.startswith(f"{name}: missing as modeled geometry") for p in CI.ornament_problems(m))


@pytest.mark.parametrize("name", CI.ORNAMENT_MINIMA)
@pytest.mark.parametrize("source", ["texture", "normal_map", "decal", None])
def test_flat_texture_relief_cannot_satisfy_a_modeled_ornament_requirement(name, source):
    m = good()
    m["ornament"][name]["relief_source"] = source
    assert any(p.startswith(f"{name}:") and "only relief measured on the clay geometry counts" in p for p in CI.ornament_problems(m)), (name, source)


def test_an_exact_appearance_hash_and_matching_colour_distribution_do_not_stand_in_for_modeled_geometry():
    """candidate 1: the appearance is the exact candidate04 (hash and colours match) and every ornament is flat material: refused on the ornament alone."""
    m = good()
    for f in m["ornament"].values():
        f.update(relief_source="texture", modeled_relief_mm=0.04)
    m["colour_fraction"] = {"dark": 0.69, "gold": 0.22, "green": 0.06}            # candidate04's own class shares: they prove nothing about geometry
    probs = problems(m)
    assert not any("appearance" in p and "leaf" in p for p in probs)             # the appearance record is fine ...
    assert sum(1 for p in probs if "clay geometry counts" in p) == len(CI.ORNAMENT_MINIMA)   # ... and every ornament is still refused
    assert any("flat or absent, not geometry" in p for p in probs)


def test_an_unmeasured_ornament_inventory_is_a_failure_and_the_diamond_must_be_faceted():
    assert any("no ornament inventory" in p for p in CI.ornament_problems({}))
    m = good()
    m["ornament"]["diamond"]["facets"] = 1
    assert any("facets" in p for p in CI.ornament_problems(m))
    m = good()
    m["ornament"]["side_gems"]["count"] = 1
    assert any("side_gems: 1 found" in p for p in CI.ornament_problems(m))



# ---- placement is judged by the volumetric hand clearance only (Gary 2026-10-12) ------------------------------------------------------------------
def test_inspection_refuses_a_candidate_without_a_hand_clearance_report_even_if_the_old_plane_numbers_are_perfect():
    m = good()
    m.pop("hand_clearance")
    assert CI.placement_problems(m) == []                                             # the retired surrogate is satisfied ...
    assert any("no hand-clearance report" in p for p in problems(m))                  # ... and is no longer the gate


def test_inspection_refuses_a_candidate_whose_clearance_report_has_a_failing_pose_or_an_overrun():
    m = good()
    m["hand_clearance"]["poses"]["wrist_extension_55"]["bvh_overlap_pairs"] = 74
    assert any(p.startswith("wrist_extension_55") and "(BVH)" in p for p in problems(m))
    m = good()
    m["hand_clearance"]["rest"]["gap_min_mm"] = -6.0
    assert any("overrun if negative" in p for p in problems(m))
    m = good()
    m["hand_clearance"]["binding"]["fixture_kind"] = "standalone_proxy"
    assert any("only 'approved_hand_and_wrist'" in p for p in problems(m))


# ---- rejected lineage and the frozen contract ------------------------------------------------------------------------------------------------------
CAND1 = "4953d4a1971ea3fa36263d6bbd2352eec2ffc6c571743fe3af4291e35d57261e"


def test_the_real_rulings_reject_candidate_1_and_every_descendant_is_unschedulable():
    rej = CI.rejected_shas(ROOT)
    assert CAND1 in rej
    m = good()
    m["lineage_sha256"] = ["e" * 64, CAND1]                                           # a new name over candidate 1's bytes
    assert any("descends from rejected 4953d4a1" in p for p in problems(m) if True) or any("descends from rejected" in p for p in CI.inspection_problems(m, CONTRACT, [HAND]))
    assert any("descends from rejected 4953d4a1" in p for p in CI.inspection_problems(m, CONTRACT, [HAND]))
    m = good()
    m.pop("lineage_sha256")
    assert any("lineage" in p and "was not recorded" in p for p in CI.inspection_problems(m, CONTRACT, [HAND]))


def test_the_placement_contract_is_frozen_to_the_limits_the_code_enforces_and_changes_need_a_declared_amendment():
    contract = json.loads((ROOT / "avatar-projects/lord-z/placement-contract.json").read_text("utf-8"))
    assert HC.limits_digest(contract["limits"]) == contract["limits_sha256"], "the ORIGINAL frozen limits keep their digest"
    am = contract["amendments"]
    assert len(am) == 1 and am[0]["limits_before_sha256"] == contract["limits_sha256"] and am[0]["limits_after"] == HC.frozen_limits() and am[0]["limits_after_sha256"] == HC.limits_digest()
    assert am[0]["declared_before_candidate"] is True and am[0]["independent_controls"]["negative"] and am[0]["independent_controls"]["positive"]
    assert HC.contract_problems(contract) == []
    loosened = json.loads(json.dumps(contract))
    loosened["amendments"] = []                                                       # without the declared amendment the enforced limits no longer match the contract
    assert any("no declared amendment" in p for p in HC.contract_problems(loosened))
    loosened["amendments"] = [dict(am[0], independent_controls={}, declared_before_candidate=False)]
    assert any("independent controls" in p for p in HC.contract_problems(loosened))
    other = json.loads(json.dumps(contract))
    other["amendments"][0]["limits_after_sha256"] = "0" * 64                          # an amendment that names other limits does not cover the enforced ones
    assert any("no declared amendment" in p for p in HC.contract_problems(other))
    assert HC.contract_problems(None)
    assert contract["approved_body"]["base_sha256"] == HAND and "RIG-BASED PROXY" in contract["classification"]["status"]
