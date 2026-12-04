"""The cuff packet: split authority (geometry source vs Astral Diamond appearance vs legacy leaf negative control), no wrap, derived generation state."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import cuff_source_census as C
from factory.generation.providers.meshy import cuff_gate as G

ROOT = Path(__file__).resolve().parents[3]
PK = ROOT / "avatar-projects/lord-z/generation-packets/cuff-1"
PACKET = json.loads((PK / "PACKET.json").read_text("utf-8"))
CONTRACT = json.loads((ROOT / C.CONTRACT_REL).read_text("utf-8"))
CENSUS = json.loads((ROOT / PACKET["source_census"]["census_path"]).read_text("utf-8"))
FEATS = json.loads((ROOT / PACKET["source_census"]["source_features_path"]).read_text("utf-8"))
OBS = C.observed_geometry_ids(CENSUS, FEATS)
MAT_IDS = [m["id"] for m in PACKET["feasibility"]["sides"]["Left"]["material_features"]]
SRC_SHA = PACKET["source_census"]["source_blend_sha256"]
BRIEF = "briefs/lord-z-wrist-cuff-reset-2026-09-25.md"
C04_BASE = CONTRACT["exact_reviewed_appearance_candidate"]["base_map_sha256"]
ART = CONTRACT["composite_appearance_authority"]["motif"]["sha256"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pk_problems(p):
    return (C.feature_problems(p, OBS, MAT_IDS) + C.authority_problems(p, CONTRACT, SRC_SHA) + C.reference_problems(p, [r["sha256"] for r in p.get("rejected_references", [])])
            + C.open_questions_problems(p) + C.leaf_problems(p.get("appearance_record"), "packet", CONTRACT) + C.generation_requirement_problems(p))


def test_the_real_packet_is_clean_against_its_census_the_contract_and_the_gate():
    assert pk_problems(PACKET) == []
    assert G.source_refusals(PACKET, ROOT) == []
    assert G.placement_checkpoint_refusals(PACKET), "the placement checkpoint is not accepted: the gate refuses"


def test_the_census_and_feasibility_files_are_the_bytes_the_packet_binds():
    sc = PACKET["source_census"]
    assert sha(ROOT / sc["census_path"]) == sc["census_sha256"] and sha(ROOT / sc["source_features_path"]) == sc["source_features_sha256"]
    assert sha(ROOT / PACKET["feasibility"]["path"]) == PACKET["feasibility"]["sha256"]
    assert SRC_SHA == "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c"
    assert PACKET["feasibility"]["sides"] == json.loads((ROOT / PACKET["feasibility"]["path"]).read_text("utf-8"))["sides"]


def test_authority_is_split_per_the_rank_one_contract():
    roles = {}
    for a in PACKET["authority"]:
        roles.setdefault(a["role"], []).append(a)
    geo, app, neg = roles[C.ROLE_GEOMETRY], roles[C.ROLE_APPEARANCE], roles[C.ROLE_NEGATIVE]
    assert len(geo) == 1 and geo[0]["sha256"] == SRC_SHA and geo[0]["may_not_supply"] == ["appearance"] and "appearance" not in geo[0]["may_supply"]
    assert len(app) == 1 and app[0]["art_sha256"] == ART == "0d7bce3a5c632679e776efb0de4094bca6660dc7ed1782e78333279beca47048"
    c04 = app[0]["candidate04"]
    assert c04["manifest_sha256"] == "a73671fcb614c82e99feaffbfcb694299f52ab79a1de8cbeda75cd0f85719000"
    assert c04["candidate_blend_sha256"] == "0ae0bc360ae321b281044763f26ba1c9a43c152ea6aff2e244586588712e2ffb"
    assert c04["base_map_sha256"] == C04_BASE == "830fd40a8b29c84322369e64ad4910b9d4f21c5974e129fb8f33131e2bc32ac8"
    assert app[0]["contract"]["sha256"] == sha(ROOT / C.CONTRACT_REL)
    assert {n["sha256"] for n in neg} >= {SRC_SHA} and all(n["usage"] == "NEGATIVE_CONTROL_ONLY" for n in neg)


def test_legacy_source_geometry_cannot_be_promoted_to_current_appearance_authority():
    p = copy.deepcopy(PACKET)
    for a in p["authority"]:
        if a["role"] == C.ROLE_GEOMETRY:
            a["role"] = C.ROLE_APPEARANCE                                  # the geometry source re-labelled as appearance authority
    probs = C.authority_problems(p, CONTRACT, SRC_SHA)
    assert any("exactly one CURRENT_APPEARANCE_AUTHORITY" in x or "legacy leaf source" in x for x in probs), probs
    p = copy.deepcopy(PACKET)
    next(a for a in p["authority"] if a["role"] == C.ROLE_APPEARANCE)["sha256"] = SRC_SHA
    assert any("legacy leaf source was named as appearance authority" in x for x in C.authority_problems(p, CONTRACT, SRC_SHA))
    p = copy.deepcopy(PACKET)
    next(a for a in p["authority"] if a["role"] == C.ROLE_APPEARANCE)["candidate04"]["base_map_sha256"] = SRC_SHA
    assert C.authority_problems(p, CONTRACT, SRC_SHA)
    p = copy.deepcopy(PACKET)
    next(a for a in p["authority"] if a["role"] == C.ROLE_GEOMETRY)["may_supply"].append("appearance")
    assert any("may not supply appearance" in x for x in C.authority_problems(p, CONTRACT, SRC_SHA))


def test_a_stale_brief_or_reference_sheet_cannot_be_an_authority_role():
    p = copy.deepcopy(PACKET)
    p["authority"].append({"role": "APPEARANCE_BRIEF", "path": BRIEF})
    assert any("never appearance authority" in x for x in C.authority_problems(p, CONTRACT, SRC_SHA))
    p = copy.deepcopy(PACKET)
    p["authority"] = [a for a in p["authority"] if a["role"] != C.ROLE_APPEARANCE]
    assert any("exactly one CURRENT_APPEARANCE_AUTHORITY" in x for x in C.authority_problems(p, CONTRACT, SRC_SHA))
    p = copy.deepcopy(PACKET)
    next(a for a in p["authority"] if a["role"] == C.ROLE_APPEARANCE)["art_sha256"] = "0" * 64
    assert any("Astral Diamond art" in x for x in C.authority_problems(p, CONTRACT, SRC_SHA))
    assert C.authority_problems({}, CONTRACT, SRC_SHA)
    stale = PACKET["stale_authority"][0]
    assert stale["path"] == BRIEF and stale["status"] == "SUPERSEDED_FOR_APPEARANCE"
    assert "SUPERSEDED FOR APPEARANCE" in (ROOT / BRIEF).read_text("utf-8")


def test_the_legacy_green_motif_is_not_a_required_feature_and_is_nowhere_in_the_design_sections():
    ids = {f["id"] for f in PACKET["source_geometry_features"]} | {f["id"] for f in PACKET["target_appearance_features"]}
    assert "painted_green_medallion_motif" not in ids and "gold_painted_ornament" not in ids
    assert {f["id"] for f in PACKET["source_geometry_features"]} == OBS == {"band_form", "raised_ring_bands"}
    assert all(f["realisation"] == "material" and f["authority_sha256"] == C04_BASE for f in PACKET["target_appearance_features"])
    text = json.dumps({k: PACKET[k] for k in C.GEOMETRY_SECTIONS + C.APPEARANCE_SECTIONS}).lower()
    for w in ("leaf", "cannabis", "marijuana", "medallion"):
        assert w not in text, w
    p = copy.deepcopy(PACKET)
    p["target_appearance_features"].append({"id": "painted_green_medallion_motif", "realisation": "material", "authority_sha256": SRC_SHA})
    probs = C.feature_problems(p, OBS, MAT_IDS)
    assert any("not in the candidate04 inventory" in x for x in probs) and any("names a legacy leaf source" in x for x in probs)
    p = copy.deepcopy(PACKET)
    p["target_appearance_features"][0]["what"] = "preserve the green leaf motif"
    assert any("forbidden everywhere" in x for x in C.feature_problems(p, OBS, MAT_IDS))


def test_a_leaf_bearing_legacy_source_cannot_pass_at_packet_level_by_hash_approval_or_green_percentage():
    for rec in ({"appearance_source_sha256": [SRC_SHA], "leaf_scan": {"performed": True, "method": "authority_hash_match", "hits": 0}},
                {"appearance_source_sha256": [C04_BASE], "leaf_scan": {"performed": True, "method": "colour_fraction", "hits": 0}},
                {"appearance_source_sha256": [C04_BASE], "leaf_scan": {"performed": True, "method": "green_area", "hits": 0}}):
        assert C.leaf_problems(rec, "packet", CONTRACT), rec
    assert C.leaf_problems(None, "packet", CONTRACT) and C.leaf_problems({"leaf_scan": {"performed": True}}, "packet", CONTRACT)


@pytest.mark.parametrize("level", C.LEAF_LEVELS)
def test_the_leaf_refusal_is_fail_closed_at_every_level(level):
    good_rec = {"appearance_source_sha256": [C04_BASE], "leaf_scan": {"performed": True, "method": "semantic_review", "hits": 0}}
    assert C.leaf_problems(good_rec, level, CONTRACT) == []
    for bad in (None, {}, {**good_rec, "appearance_source_sha256": [SRC_SHA]}, {**good_rec, "leaf_scan": {"performed": False}},
                {**good_rec, "leaf_scan": {"performed": True, "method": "colour_fraction", "hits": 0}}, {**good_rec, "preserves_legacy_motif": True}):
        assert C.leaf_problems(bad, level, CONTRACT), (level, bad)
    assert C.leaf_problems(good_rec, "nonsense", CONTRACT)


def test_the_settled_no_leaf_ruling_cannot_be_reopened_as_a_question_for_gary():
    assert PACKET["open_questions_for_gary"] == []
    p = copy.deepcopy(PACKET)
    p["open_questions_for_gary"] = ["The painted green star-like motif may read as a leaf; is it acceptable?"]
    assert any("reopens the settled no-leaf ruling" in x for x in C.open_questions_problems(p))
    p["open_questions_for_gary"] = ["Is the green medallion motif acceptable on the cuff?"]
    assert C.open_questions_problems(p)


def test_generation_state_is_derived_and_the_existing_source_cannot_make_a_complete_cuff():
    state, why = G.feasibility_state(PACKET["feasibility"])
    assert state == G.STATE_NEEDS_NEW == PACKET["generation"]["state"] and state != "EXISTING_SOURCE_USABLE"
    assert PACKET["generation"]["status"] == "UNAUTHORIZED" and PACKET["generation"]["consent"] is None
    needs = {"modeled_gold_edge_rims", "modeled_faceted_diamond_with_raised_bezel", "modeled_side_gems", "modeled_gold_crescent_structure"}
    for side, s in PACKET["feasibility"]["sides"].items():
        missing = {r["id"] for r in s["target_geometry_requirements"] if not r["source_counterpart"]}
        assert missing == needs, side
        assert s["unresolved_visible_form"]
    assert "EXISTING_SOURCE_USABLE_FOR_COMPLETE_CUFF is false" in json.dumps(json.loads((ROOT / PACKET["feasibility"]["path"]).read_text("utf-8")))


def test_generation_cannot_be_declared_unnecessary_without_feasibility_evidence():
    p = copy.deepcopy(PACKET)
    p.pop("feasibility")
    probs = G.generation_refusals(p)
    assert any("without source-to-target feasibility evidence" in x for x in probs) and any("derives 'UNDETERMINED'" in x for x in probs)
    p = copy.deepcopy(PACKET)
    p["feasibility"]["sides"].pop("Right")
    assert G.feasibility_state(p["feasibility"])[0] == G.STATE_UNDETERMINED
    p = copy.deepcopy(PACKET)
    p["feasibility"]["sides"]["Left"]["target_geometry_requirements"] = []
    assert G.feasibility_state(p["feasibility"])[0] == G.STATE_UNDETERMINED
    p = copy.deepcopy(PACKET)
    p["generation"]["state"] = G.STATE_USABLE                                  # asserted, not derived
    assert any("derives 'NEEDS_NEW_MESHY_SOURCE'" in x for x in G.generation_refusals(p))


def test_a_source_that_carries_every_required_form_derives_usable_and_visible_form_it_lacks_derives_needs_new():
    p = copy.deepcopy(PACKET)
    for s in p["feasibility"]["sides"].values():
        for r in s["target_geometry_requirements"]:
            r["source_counterpart"] = r["source_counterpart"] or "band_form"
        s["unresolved_visible_form"] = []
    assert G.feasibility_state(p["feasibility"])[0] == G.STATE_USABLE            # positive control: the derivation is not a constant
    p["feasibility"]["sides"]["Right"]["unresolved_visible_form"] = ["a clasp"]
    assert G.feasibility_state(p["feasibility"])[0] == G.STATE_NEEDS_NEW
    p = copy.deepcopy(PACKET)
    for s in p["feasibility"]["sides"].values():
        for r in s["target_geometry_requirements"]:
            r["source_counterpart"] = r["source_counterpart"] or "band_form"
        s["unresolved_visible_form"] = []
    s = p["feasibility"]["sides"]["Right"]
    s["candidate04_green_gem_zone_mm"] = [s["source_panel_mm_from_rim"][0] + 1.0, 40.0]
    state, why = G.feasibility_state(p["feasibility"])
    assert state == G.STATE_NEEDS_NEW and "raised ring" in why[0]


def test_the_real_packet_cannot_spend_and_generation_is_unauthorized():
    assert PACKET["submittable"] is False and PACKET["status"] == "STOPPED_HAND_OVERLAP_AND_UNPROVEN_PLACEMENT"
    probs = G.generation_refusals(PACKET)
    assert probs and any("not OPEN" in x for x in probs)
    s = PACKET["spend"]
    assert s["authorized"] is False and s["require_confirm_token"] is None and s["grant"] is None and s["credits_spent"] == 0
    assert [x["slot_id"] for x in s["slots"]] == ["cuff-left-a"]
    assert PACKET["placement_checkpoint"]["status"] == "PENDING_REVIEW"


def test_candidate_1_and_the_v6_reference_are_rejected_for_hand_overlap_and_unproven_placement_and_kept():
    by = {r["id"]: r for r in PACKET["rejected_references"]}
    assert by["v6"]["status"] == "REJECTED_HAND_OVERLAP_AND_UNPROVEN_PLACEMENT" and by["v6"]["may_authorize"] == []
    assert PACKET["reference"]["current"] is None
    for v in by["v6"]["views"]:
        assert sha(ROOT / v["path"]) == v["sha256"], "evidence is kept byte for byte"
    cand = json.loads((ROOT / "docs/r14/evidence/lord-z-sale/cuff-candidate-20261012a/CANDIDATE.json").read_text("utf-8"))
    assert cand["status"] == "REJECTED_HAND_OVERLAP_AND_UNPROVEN_PLACEMENT"
    rulings = {e["sha256"]: e for e in json.loads((ROOT / "avatar-projects/lord-z/candidate-rulings.json").read_text("utf-8"))["rulings"]}
    for sh in (cand["candidate"]["sha256"], by["v6"]["sha256"]):
        assert rulings[sh]["ruling"] == "REJECTED" and "HAND_OVERLAP" in rulings[sh]["basis"]
    assert not (PK / "LEFT-REQUEST.json").exists() and (PK / "superseded-v6-generation-prep/LEFT-REQUEST.json").is_file()


def test_a_rejected_reference_cannot_be_made_current_by_an_approval_word():
    v6 = next(r for r in PACKET["rejected_references"] if r["id"] == "v6")
    p = copy.deepcopy(PACKET)
    p["reference_current"] = {"id": "v6", "sha256": v6["sha256"], "status": "APPROVED_BY_GARY"}
    probs = C.reference_problems(p, [r["sha256"] for r in PACKET["rejected_references"]])
    assert any("no reference sheet may be current" in x for x in probs) and any("REJECTED_WRONG_DESIGN" in x for x in probs)


def test_the_reference_requirements_are_hash_bound():
    req = json.dumps({"requirements": PACKET["generation_requirements"], "constraints": PACKET["generation_constraints"]}, sort_keys=True).encode()
    assert PACKET["requirements_sha256"] == hashlib.sha256(req).hexdigest()


# ---- the generation requirements: modeled geometry only, wrap/leaf/extras refused, flat material cannot be required ---------------------------------
def test_the_real_generation_requirements_are_clean_and_complete():
    assert C.generation_requirement_problems(PACKET) == []
    assert all(r["realisation"] == "geometry" for r in PACKET["generation_requirements"])
    assert all(PACKET["generation_constraints"][c] is True for c in C.REQUIRED_CONSTRAINTS)


def test_a_generation_requirement_for_flat_material_a_wrap_a_leaf_or_an_invented_extra_is_refused():
    p = copy.deepcopy(PACKET)
    p["generation_requirements"][3]["realisation"] = "material"
    assert any("flat texture relief cannot satisfy it" in x for x in C.generation_requirement_problems(p))
    p = copy.deepcopy(PACKET)
    p["generation_requirements"].append({"id": "pale_wrap", "realisation": "geometry", "min_modeled_relief_mm": 1.0, "what": "a pale wrap under the cuff"})
    probs = C.generation_requirement_problems(p)
    assert any("not part of the band structure" in x for x in probs) and any("wrap/spacer" in x for x in probs)
    p = copy.deepcopy(PACKET)
    p["generation_requirements"][0]["what"] = "with a leaf motif at the rim"
    assert any("leaf/cannabis" in x for x in C.generation_requirement_problems(p))
    p = copy.deepcopy(PACKET)
    p["generation_requirements"] = [r for r in p["generation_requirements"] if r["id"] != "modeled_side_gems"]
    assert any("'modeled_side_gems' is missing" in x for x in C.generation_requirement_problems(p))
    p = copy.deepcopy(PACKET)
    p["generation_requirements"][3]["min_modeled_relief_mm"] = 0
    assert any("no minimum modeled relief" in x for x in C.generation_requirement_problems(p))


@pytest.mark.parametrize("constraint", C.REQUIRED_CONSTRAINTS)
def test_every_generation_constraint_is_mandatory(constraint):
    p = copy.deepcopy(PACKET)
    p["generation_constraints"][constraint] = False
    assert any(f"constraint {constraint!r} is not asserted" in x for x in C.generation_requirement_problems(p))


def test_an_unobserved_geometry_feature_cannot_enter_the_packet():
    for fid in ("central_faceted_diamond", "bezel", "side_gems", "clasp", "pale_wrap", "wrist_spacer", "leaf_inlay"):
        p = copy.deepcopy(PACKET)
        p["source_geometry_features"].append({"id": fid, "kind": "geometry", "evidence": ["x"]})
        assert any("was not observed" in x for x in C.feature_problems(p, OBS, MAT_IDS)), fid
        p = copy.deepcopy(PACKET)
        p["required_features"] = [fid]
        assert any("neither observed source geometry" in x for x in C.feature_problems(p, OBS, MAT_IDS)), fid


@pytest.mark.parametrize("section,text,needle", [("geometry_requirements", "a pale wrap under the cuff", "wrap"), ("placement", "12 mm of wrap shows", "wrap"),
                                                 ("geometry_requirements", "a thin spacer layer", "spacer"), ("geometry_requirements", "faceted diamond bezel", "source does not contain"),
                                                 ("placement", "a leaf accent at the rim", "leaf")])
def test_any_wrap_spacer_or_leaf_wording_in_a_design_section_is_refused(section, text, needle):
    p = copy.deepcopy(PACKET)
    p[section]["injected"] = text
    assert any(needle in x for x in C.feature_problems(p, OBS, MAT_IDS)), (section, text)


def test_a_feature_of_the_wrong_kind_without_evidence_or_without_inventory_is_refused():
    p = copy.deepcopy(PACKET)
    p["source_geometry_features"][1]["kind"] = "colour"
    assert any("geometry only" in x for x in C.feature_problems(p, OBS, MAT_IDS))
    p = copy.deepcopy(PACKET)
    p["source_geometry_features"][0]["evidence"] = []
    assert any("cites no census evidence" in x for x in C.feature_problems(p, OBS, MAT_IDS))
    assert any("lists no source_geometry_features" in x for x in C.feature_problems({}, OBS, MAT_IDS))
    p = copy.deepcopy(PACKET)
    p["target_appearance_features"][0]["realisation"] = "geometry"
    assert any("carries it as material" in x for x in C.feature_problems(p, OBS, MAT_IDS))


def test_a_census_that_does_not_support_a_geometry_feature_removes_it_from_the_observed_set():
    f = copy.deepcopy(FEATS)
    f["Right"]["rings"] = f["Right"]["rings"][:1]
    assert "raised_ring_bands" not in C.observed_geometry_ids(CENSUS, f)
    assert C.observed_geometry_ids({}, FEATS) == set()


def test_every_wrap_bearing_reference_is_rejected_and_kept_and_authorizes_nothing():
    ids = {r["id"]: r for r in PACKET["rejected_references"]}
    assert set(ids) == {"v1", "v2", "v3", "v4", "v5", "v6"}
    for rid, r in ids.items():
        assert r["status"] == ("REJECTED_HAND_OVERLAP_AND_UNPROVEN_PLACEMENT" if rid == "v6" else "REJECTED_WRONG_DESIGN") and r["may_authorize"] == []
        assert (ROOT / r["path"]).is_file() and sha(ROOT / r["path"]) == r["sha256"], f"{rid} must be kept, byte for byte"
    p = copy.deepcopy(PACKET)
    p["rejected_references"][2]["status"] = "PENDING_GARY_APPROVAL"
    assert any("must be REJECTED_WRONG_DESIGN" in x for x in C.reference_problems(p, []))


def test_the_fixture_is_not_an_authority_and_blender_is_mechanics_only():
    f = PACKET["mechanical_fixture_only"]
    assert f["sha256"].startswith("aeada896") and "no appearance or placement authority" in f["use"]
    nots = PACKET["after_selection"]["blender_does_not"]
    for must in ("redesign", "recreate procedurally", "create a wrap or spacer", "preserve or restore the legacy leaf motif"):
        assert must in nots


def test_the_ragged_source_rims_are_a_defect_for_faithful_cleanup_not_a_target_feature():
    d = PACKET["source_defects"][0]
    assert d["id"] == "ragged_rims" and d["disposition"] == "FAITHFUL_CLEANUP_NOT_A_TARGET_FEATURE"
    assert d["observed_ragged_rim_bands_mm"]["Left"] == FEATS["Left"]["ragged_rim_bands_mm"]


def test_the_design_card_no_longer_requires_a_wrap_gems_or_the_legacy_appearance():
    card = json.loads((ROOT / "avatar-projects/lord-z/designs/cuff.json").read_text("utf-8"))
    assert [layer["id"] for layer in card["layers"]] == ["source_cuff"]
    assert "pale_wrap" in card["absent_from_source"]
    assert "preserved through UV" not in card["layers"][0]["material"]
    assert "Astral Diamond" in card["layers"][0]["material"] and "legacy" in card["layers"][0]["material"].lower()
