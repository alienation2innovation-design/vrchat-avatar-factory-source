"""AC-1: the whole-avatar budget ledger. The plan fits the dated PC-Good limits, the current trial pieces do NOT, and no garment writer runs without an allocation."""
import json
import shutil

import pytest

from tools.phase import budget_ledger as BL


def test_the_allocation_fits_the_dated_pc_good_limits_and_is_candidate_bound():
    r = BL.reconcile()
    assert r["plan_ok"], r["plan_problems"]
    t = r["totals"]
    assert t["allocated_total_tris"] <= r["limits"]["triangles"] == 70000 and t["headroom_tris"] >= 0
    assert len(t["material_slots"]) <= 4 and len(t["skinned_meshes"]) <= r["limits"]["skinned_meshes"]
    assert all(len(v["sha256"]) == 64 for v in r["sources"].values())
    assert t["fixed_tris"] == 35090 and t["reserve_tris"] == 1800 and "face" not in t["material_slots"]       # the ship delivers no face objects (measured); V2 eyes are a reserve, not a delivery
    assert [x for x in r["fixed"] if x["id"] == "face-objects"][0]["delivered"] is False
    assert {x["id"] for x in r["pieces"]} >= {"trousers", "sash", "panel", "collar", "armband", "cuff", "hoop", "forehead", "rear-panel", "side-flap", "vest"}
    assert [x for x in r["reductions"] if x["counted"]] == [x for x in r["reductions"] if x["id"] == "piece-budgets"]   # no unevidenced reduction is subtracted


def test_the_trial_pieces_as_they_stand_exceed_both_the_allocation_and_the_whole_avatar_limit():
    r = BL.reconcile()
    assert not r["ok"] and r["current_state"]["over_limit_by"] > 20000                     # the 70,414 time-bomb, with the r7 jewelry still in the ship blend: 97k
    assert {o[0] for o in r["current_state"]["over_allocation"]} >= {"trousers", "sash", "panel"}


def test_a_writer_without_an_allocation_or_over_it_is_refused():
    with pytest.raises(BL.AllocationRefused):
        BL.require_allocation("collar-of-doom", 100)
    with pytest.raises(BL.AllocationRefused):
        BL.require_allocation("sash", BL.allocation_for("sash")["delivery_tris"] + 1)
    with pytest.raises(BL.AllocationRefused):
        BL.require_allocation("vest", 1)                                                  # parked: zero allocated
    assert BL.require_allocation("sash", 8000)["id"] == "sash"


def test_the_paid_slot_arithmetic_names_every_composition():
    s = BL.slot_reconciliation()
    assert s["spent_credits"] == 90 and s["per_slot"] == 30
    c = s["compositions"]
    assert c["B_original_list_remaining"]["credits"] == 180 and c["D_all_in"]["credits"] == 240
    assert c["C_standing_order_remaining"]["credits"] == 210 and "vest" not in c["C_standing_order_remaining"]["slots"]
    assert s["campaign_total_if"]["C_standing_order_remaining"] == 300 and s["per_run_cap"] == 300 and s["per_call_max"] == 35
    assert s["named_slots"] == ["collar", "armband", "cuff", "hoop", "forehead", "rear-panel", "side-flap"] and s["named_credits"] == 210
    assert "RECONCILED" in s["reconciled"] and "vest" not in s["named_slots"]
