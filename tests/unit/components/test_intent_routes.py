"""Milestone 1 (order 2026-10-24 R1-R6): item intent is bound before a surface is touched, and a supported route is
selected or the request is REFUSED.  Positive: the trousers, sash and gold-cuff records reproduce the frozen
rulings and select their routes; legacy plans load unchanged.  Negative: every refusal class, each proved with a
record that WOULD have been accepted by a reader that believed what it saw.

Runs against the real repository contracts (read only).  No Blender, no Unity, no Meshy.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.components import catalog, intent as I
from factory.components.contracts import (
    ComponentContractError,
    load_component_plan,
    load_component_plans,
    load_foundation,
    require_component_plan,
)

REPO = Path(__file__).resolve().parents[3]
INTENT = REPO / "contracts" / "components" / "lord-z" / "intent"


@pytest.fixture(scope="module")
def world():
    f = load_foundation(REPO)
    return {
        "foundation": f,
        "cap": I.load_capabilities(REPO),
        "frozen": I.load_frozen_rulings(REPO),
        "alloc": I.load_allocation(REPO),
        "plans": {"trousers-sash-panels": load_component_plan("trousers-sash-panels", REPO, f),
                  "accessories": load_component_plan("accessories", REPO, f),
                  "torso-back-pelvis": load_component_plan("torso-back-pelvis", REPO, f)},
        "rec": {n: json.loads((INTENT / f"{n}.json").read_text(encoding="utf-8")) for n in ("trousers", "sash", "gold-wrist-cuff")},
    }


def _sel(world, name, rec=None, plan="trousers-sash-panels", others=None, frozen=True):
    rec = rec if rec is not None else copy.deepcopy(world["rec"][name])
    if others is None:
        others = [v for k, v in world["rec"].items() if k != name]
    return I.select_route(world["plans"][plan], rec, capabilities=world["cap"], frozen=world["frozen"] if frozen else None,
                          foundation=world["foundation"], allocation=world["alloc"], other_records=others)


def _codes(res):
    return {res.code, *[c for c, _ in res.also]} if res.refused else set()


# --- positive -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,plan,route", [
    ("trousers", "trousers-sash-panels", "hybrid-fitted-waistband-billow"),
    ("sash", "trousers-sash-panels", "owned-band-constructed-drape"),
    ("gold-wrist-cuff", "accessories", "rigid-fitted-ring-accessory"),
])
def test_the_three_records_load_and_select_their_routes_with_an_explanation(world, name, plan, route):
    res = _sel(world, name, plan=plan)
    assert not res.refused, getattr(res, "reason", None)
    assert res.route_id == route and res.state == "EXPERIMENTAL"
    assert res.cannot_solve and "Cannot solve" in res.explanation and "Suits because" in res.explanation


def test_the_records_validate_against_the_extended_schema_and_reproduce_every_frozen_ruling(world):
    for name, rec in world["rec"].items():
        assert I.record_refusals(rec, world["plans"]["trousers-sash-panels"] if name != "gold-wrist-cuff" else world["plans"]["accessories"],
                                 world["cap"], foundation=world["foundation"], allocation=world["alloc"],
                                 other_records=[v for k, v in world["rec"].items() if k != name]) == [], name
        assert I.frozen_ruling_violations(rec, world["frozen"]) == [], name


def test_unknown_values_are_carried_not_defaulted(world):
    res = _sel(world, "trousers")
    assert len(res.unknown_values) == 3 and all(p.endswith(".limit") for p in res.unknown_values)   # source cap, layer cap, sheet tolerance
    assert world["rec"]["trousers"]["shape_targets"]["depth"]["state"] == "UNKNOWN"
    crotch = next(o for o in world["rec"]["trousers"]["openings_and_connections"] if o["id"] == "crotch")
    assert crotch["depth_authority"].startswith("UNKNOWN")           # the B2 sheet holds no depth; recorded, not invented


def test_trousers_record_matches_the_b2_sheet_contract_and_allocation(world):
    sheet = json.loads((REPO / "contracts/pipeline/b2-sheet-profile.json").read_text(encoding="utf-8"))
    rec = world["rec"]["trousers"]
    assert rec["shape_targets"]["silhouettes"][0]["sha256"] == sheet["image"]["sha256"]
    assert rec["shape_targets"]["silhouettes"][0]["axis_covered"] == ["lateral"]
    lo, hi = sheet["crotch"]["closure_R_range"]
    bridge = next(r for r in rec["regions"] if r["id"] == "crotch-bridge")
    assert bridge["extent"]["to"]["value"] == lo
    assert I.allocation_total(world["alloc"]) == 69490
    assert {w["qualification"]["budget"]["item_tris"]["value"] for w in (world["rec"]["trousers"], world["rec"]["sash"])} == {12300, 8000}


def test_the_sources_are_the_hashed_meshy_models(world):
    gs = json.loads((REPO / "avatar-projects/lord-z/garment-sources.json").read_text(encoding="utf-8"))["garments"]
    assert world["rec"]["trousers"]["authority"]["source"]["sha256"] == gs["trousers"]["mesh_sha256"] == \
        "976064607a3cbf96e04ebd1f638229a13c43f828d378582a9a6fa4d6592d4bfb"
    assert world["rec"]["sash"]["authority"]["source"]["sha256"] == gs["sash"]["mesh_sha256"]
    assert world["rec"]["trousers"]["authority"]["supporting_sheets"][0]["sha256"] == gs["trousers"]["sheet_sha256"]


def test_legacy_plans_load_unchanged_and_carry_no_intent(world):
    plans = load_component_plans(REPO, world["foundation"])
    assert len(plans) == 12
    bound = {k for k, p in plans.items() if "intent_records" in p.document}
    assert bound == {"trousers-sash-panels"}                      # 2026-10-24: the trousers writer binds its intent through its plan (tools/phase/intent_plan.py); every other plan is legacy
    assert list(plans["trousers-sash-panels"].document["intent_records"]) == ["contracts/components/lord-z/intent/trousers.json", "contracts/components/lord-z/intent/sash.json"]


def test_plan_schema_accepts_optional_intent_records_and_rejects_a_stray_path(world):
    doc = json.loads((REPO / "contracts/components/lord-z/plans/trousers-sash-panels.json").read_text(encoding="utf-8"))
    doc["intent_records"] = ["contracts/components/lord-z/intent/trousers.json"]
    require_component_plan(doc, foundation=world["foundation"], repo_root=REPO)
    doc["intent_records"] = ["somewhere/else.json"]
    with pytest.raises(ComponentContractError):
        require_component_plan(doc, foundation=world["foundation"], repo_root=REPO)


# --- negative: route selection -----------------------------------------------------------------------------------------

def test_absent_intent_for_a_garment_refuses_and_does_not_fall_back_to_a_fitter(world):
    res = I.select_route(world["plans"]["trousers-sash-panels"], None, capabilities=world["cap"])
    assert res.refused and res.code == I.INTENT_ABSENT and "generic fitting default" in res.reason
    res = I.select_route(world["plans"]["accessories"], None, capabilities=world["cap"])
    assert res.code == I.INTENT_ABSENT


def test_anatomy_plans_have_no_item_route_and_say_so(world):
    res = I.select_route(world["plans"]["torso-back-pelvis"], None, capabilities=world["cap"])
    assert res.refused and res.code == I.NOT_APPLICABLE


def test_unknown_anchor_landmark_refuses(world):
    rec = copy.deepcopy(world["rec"]["trousers"])
    rec["anchors"][0]["landmark"] = "z_belly_button_guess"
    assert I.UNKNOWN_ANCHOR in _codes(_sel(world, "trousers", rec))


def test_dangling_anchor_reference_refuses(world):
    rec = copy.deepcopy(world["rec"]["trousers"])
    next(r for r in rec["regions"] if r["id"] == "fitted-waistband")["extent"]["to"] = "no-such-anchor"
    assert I.UNKNOWN_ANCHOR in _codes(_sel(world, "trousers", rec))


def test_a_crosscheck_landmark_cannot_be_an_input_without_a_derivation(world):
    rec = copy.deepcopy(world["rec"]["trousers"])
    a = next(a for a in rec["anchors"] if a["id"] == "trousers-rim")
    del a["derived_from"]
    a["landmark"] = "z_navel"                     # the navel is a cross-check only; the rim anchor no longer names it (placement-reconciliation.md), so the case is stated explicitly
    assert I.UNKNOWN_ANCHOR in _codes(_sel(world, "trousers", rec))
    a["landmark"] = "z_cuff"                      # a rim anchor with no derivation at all is refused too (the trousers alone must reach a landmark-derived rim)
    assert I.REQUIRED_FIELD_MISSING in _codes(_sel(world, "trousers", rec))


def test_wrong_product_lineage_component_and_body_refuse(world):
    for path, val, code in (("product", "lord-q", I.WRONG_PRODUCT), ("lineage_id", "other-lineage", I.WRONG_PRODUCT),
                            ("component_id", "accessories", I.WRONG_PRODUCT)):
        rec = copy.deepcopy(world["rec"]["trousers"])
        rec["identity"][path] = val
        assert code in _codes(_sel(world, "trousers", rec)), path
    rec = copy.deepcopy(world["rec"]["trousers"])
    rec["identity"]["body"]["sha256"] = "0" * 64
    assert I.WRONG_BODY in _codes(_sel(world, "trousers", rec))


def test_inconsistent_units_refuse(world):
    rec = copy.deepcopy(world["rec"]["trousers"])
    rec["identity"]["length_unit"] = "mm"                              # the foundation is metres
    assert I.UNIT_INCONSISTENT in _codes(_sel(world, "trousers", rec))
    rec = copy.deepcopy(world["rec"]["trousers"])
    rec["qualification"]["tolerances"][0]["limit"]["value"] = 164      # millimetres written as metres
    assert I.UNIT_INCONSISTENT in _codes(_sel(world, "trousers", rec))
    rec = copy.deepcopy(world["rec"]["trousers"])
    next(x for x in rec["anchors"] if x["id"] == "trousers-rim")["uncertainty"]["uncertainty"] = {"value": 3, "unit": "tris"}   # different dimension
    assert I.UNIT_INCONSISTENT in _codes(_sel(world, "trousers", rec))
    rec = copy.deepcopy(world["rec"]["trousers"])
    rec["qualification"]["budget"]["item_tris"]["value"] = 12300.5
    assert I.UNIT_INCONSISTENT in _codes(_sel(world, "trousers", rec))


def test_rigid_and_draped_on_one_region_refuse_and_never_reach_the_trousers_fitter(world):
    rec = copy.deepcopy(world["rec"]["gold-wrist-cuff"])
    rec["regions"][0]["behavior_classes"] = ["rigid", "loose_drape"]
    res = _sel(world, "gold-wrist-cuff", rec, plan="accessories")
    assert res.refused and I.INCOMPATIBLE_BEHAVIORS in _codes(res)
    rec = copy.deepcopy(world["rec"]["trousers"])                      # a rigid region inside the trousers route
    rec["regions"].append({"id": "buckle", "behavior_classes": ["rigid"], "zone_kind": "rigid", "construction": "RIGID_SOURCE_FAITHFUL"})
    res = _sel(world, "trousers", rec)
    assert I.UNSUPPORTED_REGION_BEHAVIOR in _codes(res)


def test_an_item_kind_without_a_route_refuses(world):
    rec = copy.deepcopy(world["rec"]["gold-wrist-cuff"])
    rec["identity"]["item_kind"] = "articulated_accessory"
    res = _sel(world, "gold-wrist-cuff", rec, plan="accessories")
    assert res.refused and res.code == I.NO_ROUTE_FOR_KIND and "no route yet" in res.reason
    rec = copy.deepcopy(world["rec"]["gold-wrist-cuff"])
    rec["route_request"]["route_id"] = "hybrid-fitted-waistband-billow"   # borrowing the trousers route for a band
    assert I.NO_ROUTE_FOR_KIND in _codes(_sel(world, "gold-wrist-cuff", rec, plan="accessories"))
    rec["route_request"]["route_id"] = "no-such-route"
    assert I.UNKNOWN_ROUTE in _codes(_sel(world, "gold-wrist-cuff", rec, plan="accessories"))


def test_contradictory_layer_relations_refuse(world):
    rec = copy.deepcopy(world["rec"]["trousers"])                      # trousers OVER sash, while the sash record says sash OVER trousers
    rec["layer_relations"]["relations"].append({"upper": "trousers", "lower": "sash", "relation": "OVER"})
    assert I.CONTRADICTORY_LAYERS in _codes(_sel(world, "trousers", rec))
    rec = copy.deepcopy(world["rec"]["sash"])                          # two crossings at one place disagreeing
    rec["layer_relations"]["local_crossings"].append({"id": "knot-2", "at": "sash-knot", "order": ["trousers", "sash-knot"]})
    assert I.CONTRADICTORY_LAYERS in _codes(_sel(world, "sash", rec))
    rec = copy.deepcopy(world["rec"]["sash"])                          # a record that says it is OVER itself
    rec["layer_relations"]["relations"].append({"upper": "sash", "lower": "sash", "relation": "OVER"})
    assert I.CONTRADICTORY_LAYERS in _codes(_sel(world, "sash", rec))


def test_the_sash_needs_a_garment_substrate_overlap_and_a_knot_crossing(world):
    rec = copy.deepcopy(world["rec"]["sash"])
    rec["layer_relations"]["substrate"] = "body"
    assert I.REQUIRED_FIELD_MISSING in _codes(_sel(world, "sash", rec))
    rec = copy.deepcopy(world["rec"]["sash"])
    rec["layer_relations"]["local_crossings"] = []
    assert I.REQUIRED_FIELD_MISSING in _codes(_sel(world, "sash", rec))
    rec = copy.deepcopy(world["rec"]["sash"])
    del rec["layer_relations"]["relations"][0]["overlap_min"]
    assert I.REQUIRED_FIELD_MISSING in _codes(_sel(world, "sash", rec))


def test_a_rigid_band_needs_dimensions_bone_seat_and_clearance(world):
    for mutate in (lambda r: r.pop("rigid_dimensions"), lambda r: r.pop("bone_owner"), lambda r: r.pop("attachment_seat"),
                   lambda r: r.update(constraints=[])):
        rec = copy.deepcopy(world["rec"]["gold-wrist-cuff"])
        mutate(rec["regions"][0])
        assert I.REQUIRED_FIELD_MISSING in _codes(_sel(world, "gold-wrist-cuff", rec, plan="accessories"))


# --- negative: R3 / R4 / R6 ---------------------------------------------------------------------------------------------------

def test_a_gate_basis_citing_an_unrun_prx_track_is_refused(world):
    for track in ("PRX-4", "PRX-6", "PRX-9"):
        rec = copy.deepcopy(world["rec"]["gold-wrist-cuff"])
        rec["regions"][0]["constraints"][0]["basis"] = f"{track} jewelry research says 0.5 mm"
        assert I.UNRUN_TRACK_BASIS in _codes(_sel(world, "gold-wrist-cuff", rec, plan="accessories")), track
    rec = copy.deepcopy(world["rec"]["gold-wrist-cuff"])                # a completed track is context, not refused
    rec["regions"][0]["constraints"][0]["basis"] = "PRX-2 cloth topology conventions"
    assert not _sel(world, "gold-wrist-cuff", rec, plan="accessories").refused


@pytest.mark.record_not_live
def test_a_record_claiming_verified_for_profile_is_refused_because_state_is_the_tables(world):
    for name, plan in (("trousers", "trousers-sash-panels"), ("sash", "trousers-sash-panels"), ("gold-wrist-cuff", "accessories")):
        rec = copy.deepcopy(world["rec"][name])
        rec["route_request"]["claimed_state"] = "VERIFIED_FOR_PROFILE"
        res = _sel(world, name, rec, plan=plan)
        assert res.refused and I.CLAIM_NOT_QUALIFIED in _codes(res), name


@pytest.mark.record_not_live
def test_a_capability_table_marking_a_route_verified_without_a_qualification_record_is_refused(world):
    t = copy.deepcopy(world["cap"])
    t["routes"][0]["state"] = "VERIFIED_FOR_PROFILE"
    assert any("no qualification record" in p for p in I.capability_problems(t, REPO))
    t["routes"][0]["qualification"] = {"profile": "lord-z/PC_GOOD"}
    assert any("lacks synthetic_test" in p for p in I.capability_problems(t, REPO))
    t["routes"][0]["qualification"] = {"profile": "lord-z/PC_GOOD", "synthetic_test": "tests/unit/nowhere.py::t", "chronicle_seq": 1, "learning_loop_entry": "L1"}
    assert any("does not exist" in p for p in I.capability_problems(t, REPO))


def test_the_shipped_table_marks_nothing_verified_and_every_route_requires_intent(world):
    assert all(r["state"] == "EXPERIMENTAL" and r["qualification"] is None and r["requires_intent"] is True for r in world["cap"]["routes"])
    assert I.capability_problems(world["cap"], REPO) == []


def test_the_capability_table_rejects_a_route_that_does_not_require_intent_or_cites_an_unrun_track(world):
    t = copy.deepcopy(world["cap"])
    t["routes"][0]["requires_intent"] = False
    assert any("must require intent" in p for p in I.capability_problems(t, REPO))
    t = copy.deepcopy(world["cap"])
    t["routes"][0]["why_suits"] += " (basis: PRX-5 says so)"
    t["routes"][0]["basis"] = "PRX-5 says so"
    assert any("PRX-5" in p for p in I.capability_problems(t, REPO))


def test_repair_limits_are_two_plus_one_and_never_paid_retry(world):
    for rec in world["rec"].values():
        rl = rec["qualification"]["repair_limits"]
        assert (rl["local_repairs_max"], rl["route_reconsiderations_max"], rl["paid_retry_authority"]) == (2, 1, False)
    bad = copy.deepcopy(world["rec"]["trousers"])
    bad["qualification"]["repair_limits"]["paid_retry_authority"] = True
    assert I.SCHEMA in _codes(_sel(world, "trousers", bad))
    bad = copy.deepcopy(world["rec"]["trousers"])
    bad["qualification"]["repair_limits"]["local_repairs_max"] = 5
    assert I.SCHEMA in _codes(_sel(world, "trousers", bad))


# --- negative: the R2 frozen-input list --------------------------------------------------------------------------------------------

def _violations(world, name, mutate):
    rec = copy.deepcopy(world["rec"][name])
    mutate(rec)
    return {rid for rid, _ in I.frozen_ruling_violations(rec, world["frozen"])}


def test_the_frozen_list_names_every_ruling_with_a_provenance_and_the_order(world):
    ids = {r["id"] for r in world["frozen"]["rulings"]}
    assert {"FR-CROTCH-BRIDGE", "FR-ALLOC-TROUSERS", "FR-ALLOC-SASH", "FR-ALLOC-BANNER", "FR-CAPS-FITTED-ZONE-ONLY", "FR-SW2-FINAL",
            "FR-SASH-OWNED-BAND-CONSTRUCTED-DRAPE", "FR-TROUSERS-RIM-LANDMARK", "FR-NO-UNIVERSAL-CONSTANT"} <= ids
    assert all(r["provenance"] for r in world["frozen"]["rulings"])
    assert world["frozen"]["provenance"]["order"].endswith("order-research-adoption.md R2")


def test_a_record_disallowing_crotch_bridging_is_flagged(world):
    v = _violations(world, "trousers", lambda r: next(o for o in r["openings_and_connections"] if o["id"] == "crotch").update(bridging="FORBIDDEN"))
    assert "FR-CROTCH-BRIDGE" in v


def test_a_sash_allocation_of_9000_is_flagged_by_the_frozen_list_and_the_allocation(world):
    def m(r):
        r["qualification"]["budget"]["item_tris"]["value"] = 9000
    assert "FR-ALLOC-SASH" in _violations(world, "sash", m)
    rec = copy.deepcopy(world["rec"]["sash"])
    m(rec)
    assert {I.FROZEN_RULING, I.BUDGET_MISMATCH} <= _codes(_sel(world, "sash", rec))


def test_source_caps_in_the_billow_zone_are_flagged_and_refused(world):
    def m(r):
        next(x for x in r["regions"] if x["id"] == "billow-legs")["constraints"].append(
            {"kind": "standoff_cap", "limit": {"value": 8, "unit": "mm", "binding": "PRODUCT", "provenance": "test", "calibration_example": "test"}})
    assert "FR-CAPS-FITTED-ZONE-ONLY" in _violations(world, "trousers", m)
    rec = copy.deepcopy(world["rec"]["trousers"])
    m(rec)
    codes = _codes(_sel(world, "trousers", rec))
    assert I.FROZEN_RULING in codes and I.REQUIRED_FIELD_MISSING in codes


def test_a_billow_without_the_sheet_profile_gate_is_flagged(world):
    def m(r):
        next(x for x in r["regions"] if x["id"] == "billow-legs")["constraints"] = []
    assert "FR-BILLOW-SHEET-GATED" in _violations(world, "trousers", m)


def test_a_universal_waist_height_constant_is_flagged_and_refused(world):
    def m(r):
        a = next(x for x in r["anchors"] if x["id"] == "trousers-rim")
        a["designed_offset"] = {"value": 1.065, "unit": "m", "binding": "UNIVERSAL", "provenance": "test", "calibration_example": "any body"}
    assert "FR-NO-UNIVERSAL-CONSTANT" in _violations(world, "trousers", m)
    rec = copy.deepcopy(world["rec"]["trousers"])
    m(rec)
    assert I.UNIVERSAL_CONSTANT in _codes(_sel(world, "trousers", rec))


def test_other_frozen_rulings_are_each_enforced(world):
    assert "FR-SW2-FINAL" in _violations(world, "trousers", lambda r: r["authority"].update(skin={"id": "SW1", "state": "FINAL"}))
    assert "FR-SASH-OWNED-BAND-CONSTRUCTED-DRAPE" in _violations(world, "sash", lambda r: next(x for x in r["regions"] if x["id"] == "sash-drape").update(construction="SOURCE_FAITHFUL"))
    assert "FR-SASH-OVER-TROUSERS" in _violations(world, "sash", lambda r: r["layer_relations"]["relations"][0]["overlap_min"].update(value=5))
    assert "FR-SASH-OVER-TROUSERS" in _violations(world, "sash", lambda r: r["layer_relations"]["relations"][0].update(fitted_over="body"))
    assert "FR-TROUSERS-RIM-LANDMARK" in _violations(world, "trousers", lambda r: next(a for a in r["anchors"] if a["id"] == "trousers-rim")["derived_from"]["factor"].update(value=1.2))
    assert "FR-TROUSERS-RIM-LANDMARK" in _violations(world, "trousers", lambda r: next(a for a in r["anchors"] if a["id"] == "trousers-rim").update(is_anatomical_landmark=True))
    assert "FR-TRIM-FLAT-RELIEF" in _violations(world, "trousers", lambda r: next(x for x in r["regions"] if x["id"] == "silver-trim-flaps").update(hanging_layer=True))
    assert "FR-SOURCE-TROUSERS" in _violations(world, "trousers", lambda r: r["authority"]["source"].update(sha256="1" * 64))
    assert "FR-ALLOC-TROUSERS" in _violations(world, "trousers", lambda r: r["qualification"]["budget"]["item_tris"].update(value=14285))
    assert "FR-PLAN-TOTAL" in _violations(world, "trousers", lambda r: r["qualification"]["budget"]["plan_total_tris"].update(value=70000))


def test_the_frozen_check_does_not_apply_a_ruling_to_another_item(world):
    assert not any(rid.startswith("FR-ALLOC-SASH") for rid, _ in I.frozen_ruling_violations(world["rec"]["trousers"], world["frozen"]))
    assert not any(rid == "FR-SOURCE-SASH" for rid, _ in I.frozen_ruling_violations(world["rec"]["gold-wrist-cuff"], world["frozen"]))


def test_no_second_configuration_tree_appeared():
    """R4: the capability table sits under contracts/recipes/ and the records under the component contracts."""
    assert (REPO / "contracts/recipes/capabilities/garment-capabilities.json").is_file()
    assert not (REPO / "contracts/intent").exists() and not (REPO / "config/intent").exists() and not (REPO / "contracts/capabilities").exists()
    assert catalog.COMPONENT_IDS and len(catalog.COMPONENT_IDS) == 12            # the twelve are unchanged
