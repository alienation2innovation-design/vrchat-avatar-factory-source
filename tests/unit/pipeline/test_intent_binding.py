"""The approved intent record is the ONE source of the trousers' zones and rim (2026-10-24): record -> ComponentPlan -> WriterPlan -> writer (s6t_make --intent) -> receipt ECHO -> detectors, which re-derive and compare.

Plan and writer-argument tests need no geometry.  Detector tests build SYNTHETIC garments on the real Lord Z body (skipped when the body files are absent) and run the final-bytes gates on them; no writer, no Blender, no saved candidate is touched.
Negative fixtures (a)-(d): a receipt zone the record does not have is refused by the detectors; a record the plan does not bind is refused by the writer plan; a conflicting CLI flag is refused by s6t_make before run_t;
an UNKNOWN anchor is refused.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline import intent_fixtures as XF
from tests.unit.pipeline import trousers_fixtures as X
from tools.phase import intent_plan as IP
from tools.phase import s6t_make as MK
from tools.phase import trousers_instruments as TI
from tools.phase import visual_defects as VD

REPO = Path(__file__).resolve().parents[3]
needs_body = pytest.mark.skipif(not X.real_available(), reason="the Lord Z body files are absent")
LM = {"z_cuff": 0.165, "z_crotch": 0.8318349719047546, "leg": 0.8318349719047546 - 0.165}


@pytest.fixture(scope="module")
def bound():
    return IP.load_bound(REPO)


@pytest.fixture(scope="module")
def plan(bound):
    return IP.derive_plan(bound["intent"], LM, others=bound["others"], intent_sha256=bound["intent_sha256"], plan_binding=bound)


def echo_receipt(plan, bound, **over):
    """What a faithful writer receipt looks like (only the keys the verification reads)."""
    blk = IP.receipt_block(plan, bound)
    r = {"intent": blk, "profile": {"params": dict(plan["profile"])}, "registration": {"hybrid": {**plan["hybrid"]}, "lobes_cut": {"z_band": plan["z_band"]}, "waist_extension": None,
                                         "shape_cfg": {"z_out": list(plan["shape"]["z_out"]), "ease": dict(plan["shape"]["ease"])}}}
    for k, v in over.items():
        r["registration"][k] = v
    return r


# ---------------------------------------------------------------- the derived plan ----------------------------------------------------------------
def test_the_derived_plan_carries_the_lead_determination_with_its_standing(plan):
    assert plan["z_band"] == 1.012 and plan["rim"]["intended"] == 1.012
    assert (plan["rim"]["floor"], plan["rim"]["ceiling"]) == (0.997, 1.035)                            # band hem 0.977 + 20 mm, band top 1.040 - 5 mm
    assert plan["band"]["hem"] == 0.977 and plan["band"]["top"] == 1.04 and "EXPECTATION" in plan["band"]["standing"]
    assert [plan["zones"][k]["z_hi"] for k in "ABC"] == [0.78, 0.95, 1.012] and plan["zones"]["B"]["z_lo"] == 0.78 and plan["zones"]["C"]["z_lo"] == 0.95
    assert plan["hybrid"] == {"off_m": 0.0038, "z_zero": 0.93, "z_full": 0.95, "z_pel_lo": 0.84, "z_leg_hi": 0.78, "leg_fade": [0.70, 0.78], "pel_fade": [0.84, 0.92], "pel_fit_zero": 0.88, "normal_smooth_m": 0.03, "source_fit_law": {"rim_window": 9, "rim_radius_m": 0.05, "clear_cell_m": 0.02, "clear_gain": 3.0, "clear_rounds": 30}, "post_fit_law": {"rim_window": 3, "rim_radius_m": 0.10, "clear_cell_m": 0.03, "clear_gain": 3.0, "clear_rounds": 30, "target_mm": 2.8, "band_mm": [2.0, 3.5], "band_margin_mm": 0.2, "collapse_guard_ratio": 0.25, "lift": "body_normal", "lift_radius_m": 0.012, "rim_hold": "minimal"}, "pre_port_clearance": True, "pre_port_root_margin_m": 0.005, "env_floor": True, "flap_flatten": {"onset_m": 0.003, "cap_m": 0.0048, "z_lo": 0.90, "z_ramp_m": 0.03, "exclude_r_m": 0.14, "smooth_iters": 4}, "crotch_lift": {"margin_above_floor_m": 0.0045, "l_below_m": 0.045, "l_above_m": 0.040, "sigma_y_m": 0.010, "sigma_x_m": 0.020}, "refine_limit_mm": 3.0, "lobe_flatten_field_smooth_m": 0.010, "shard_relax": {"dev_mm": 1.5, "cap_mm": 1.0, "ref_cap_mm": 1.5, "iters": 40}, "rim_smooth": {"iters": 40, "fixed_r_m": 0.14, "cap_mm": 3.0}, "outline_match": {"cap_m": 0.001, "per_round_m": 0.0007, "rounds": 8, "damp": 0.8, "taper_m": 0.02, "margin_below_zone_m": 0.06, "z_lo": 0.72, "z_hi": 0.95}, "env_field_cell_m": 0.02, "guard_scope": "RETAINED_SHELL"}
    assert plan["shape"]["ease"]["depth_blend_m"] == 0.06
    assert plan["shape"]["z_out"] == [1.012, 1.022] and plan["shape"]["ease"]["z0"] == 0.78 and plan["shape"]["ease"]["z1"] == 0.95
    assert plan["waist_ext"] is False and plan["lattice"] is False
    assert "LEAD" in plan["standing"]["rim"] and "LEAD" in plan["standing"]["zones"]
    assert len(plan["plan_sha256"]) == 64 and plan["intent"]["path"] == IP.TROUSERS_INTENT


def test_the_plan_is_a_pure_function_of_the_record_and_the_body(bound, plan):
    again = IP.derive_plan(copy.deepcopy(bound["intent"]), dict(LM), others=bound["others"], intent_sha256=bound["intent_sha256"], plan_binding=bound)
    assert again == plan
    longer = {"z_cuff": 0.185, "z_crotch": 0.185 + 1.12 * LM["leg"], "leg": 1.12 * LM["leg"]}                 # another body: the SAME record moves with its landmarks
    other = IP.derive_plan(bound["intent"], longer, others=(), intent_sha256=bound["intent_sha256"], plan_binding=bound)         # (the band hem + 20 mm = floor coherence is a property of the record's own calibration body, so the hypothetical body skips the sash record)
    assert other["plan_sha256"] != plan["plan_sha256"] and other["rim"]["intended"] == pytest.approx(0.185 + 1.2701793 * longer["leg"], abs=2e-5)


@needs_body
def test_the_landmarks_the_plan_uses_are_the_writers_and_the_constants_are_pinned():
    from tools.phase import s6_garment_derive as S6
    from tools.phase import s6t_landmarks as LMK
    from tools.phase import s6t_run as RUN
    BV, BF, parts, _ = X.load_body()
    w = LMK.body_landmarks(BV, parts, S6.ANCHORS["trousers"]["z_bottom"])
    mine = IP.body_landmarks(IP.load_bound(REPO)["intent"])
    assert mine["z_cuff"] == S6.ANCHORS["trousers"]["z_bottom"] and mine["z_crotch"] == pytest.approx(w["z_crotch"], abs=1e-9)
    assert IP.RIM_BELOW_BAND_TOP_M == TI.RIM_BELOW_BAND_TOP_M and TI.SLOPE_BODY_MARGIN == VD.BODY_SLOPE_MARGIN and TI.SLOPE_LIMIT == VD.SHELF_SLOPE
    assert IP.PARTS_NPZ == RUN.body_parts.__defaults__[0]


@pytest.mark.parametrize("field,value", [
    ("pel_fade_from", 0.76),            # overlaps the leg fade: the two radial maps disagree at the fork (231-241x stretch, FINDINGS 2)
    ("ring_pel_lo", 0.80),              # pelvis evidence below the body crotch 0.8318: there is none
    ("pel_fit_zero", 0.95),             # the hug ramp starts above the standoff law's start
    ("leg_fade_to", 0.82),              # the leg fade reaches past its family interval end
])
def test_ring_family_windows_that_overlap_or_lack_evidence_are_refused(bound, field, value):
    it = copy.deepcopy(bound["intent"])
    ease = next(e for e in it["shape_targets"]["ease"] if e["region"] == "gather-ease")
    ease[field]["value"] = round((value - LM["z_cuff"]) / LM["leg"], 7)
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, dict(LM), others=bound["others"], intent_sha256=bound["intent_sha256"], plan_binding=bound)
    assert e.value.code == IP.INTENT_INCONSISTENT and "disjoint and evidenced" in e.value.reason


def test_files_are_checked_against_the_record(bound):
    it = copy.deepcopy(bound["intent"])
    it["identity"]["body"]["sha256"] = "0" * 64
    with pytest.raises(IP.IntentPlanError) as e:
        IP.verify_files(it, source=False)
    assert e.value.code == IP.INTENT_BODY_MISMATCH
    it = copy.deepcopy(bound["intent"])
    it["authority"]["source"]["sha256"] = "1" * 64
    with pytest.raises(IP.IntentPlanError) as e:
        IP.verify_files(it, source=True)
    assert e.value.code == IP.INTENT_SOURCE_MISMATCH


# ---------------------------------------------------------------- negative fixtures (b) and (d) ----------------------------------------------------------------
def test_b_a_record_the_component_plan_does_not_bind_is_refused():
    with pytest.raises(IP.IntentPlanError) as e:
        IP.load_bound(REPO, intent_rel="contracts/components/lord-z/intent/gold-wrist-cuff.json")
    assert e.value.code == IP.INTENT_NOT_BOUND and "intent_records" in e.value.reason


@pytest.mark.parametrize("path", [
    ("shape_targets", "ease", 1, "limit", "value"),                        # the hug
    ("shape_targets", "ease", 1, "slope_limit", "value"),
    ("shape_targets", "ease", 1, "law_lead_in", "value"),
    ("shape_targets", "ease", 1, "end_blend", "value"),
])
def test_d_an_UNKNOWN_ease_value_is_refused_not_defaulted(bound, path):
    it = copy.deepcopy(bound["intent"])
    node = it
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = "UNKNOWN"
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, LM, others=bound["others"])
    assert e.value.code == IP.INTENT_UNKNOWN_VALUE


@pytest.mark.parametrize("anchor", ["trousers-rim", "rim-floor", "rim-ceiling"])
def test_d_an_UNKNOWN_rim_anchor_is_refused(bound, anchor):
    it = copy.deepcopy(bound["intent"])
    next(a for a in it["anchors"] if a["id"] == anchor)["derived_from"]["factor"]["value"] = "UNKNOWN"
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, LM, others=bound["others"])
    assert e.value.code == IP.INTENT_UNKNOWN_VALUE


def test_d_an_unknown_zone_boundary_and_a_missing_region_are_refused(bound):
    it = copy.deepcopy(bound["intent"])
    next(r for r in it["regions"] if r["id"] == "gather-ease")["extent"]["to"]["value"] = "UNKNOWN"
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, LM, others=bound["others"])
    assert e.value.code == IP.INTENT_UNKNOWN_VALUE
    it = copy.deepcopy(bound["intent"])
    it["regions"] = [r for r in it["regions"] if r["id"] != "gather-ease"]
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, LM, others=bound["others"])
    assert e.value.code == IP.INTENT_UNKNOWN_VALUE


def test_a_record_that_contradicts_itself_is_refused(bound):
    it = copy.deepcopy(bound["intent"])
    next(r for r in it["regions"] if r["id"] == "fitted-waistband")["extent"]["from"]["value"] = 1.2          # a gap between zone B and zone C
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, LM, others=bound["others"])
    assert e.value.code == IP.INTENT_INCONSISTENT
    it = copy.deepcopy(bound["intent"])
    next(a for a in it["anchors"] if a["id"] == "rim-floor")["derived_from"]["factor"]["value"] = 1.25          # floor no longer band hem + 20 mm
    with pytest.raises(IP.IntentPlanError) as e:
        IP.derive_plan(it, LM, others=bound["others"])
    assert e.value.code == IP.INTENT_INCONSISTENT


# ---------------------------------------------------------------- the writer (s6t_make --intent) ----------------------------------------------------------------
F4_FLAGS = ["--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit", "--registration", "landmark-piecewise",
            "--notch-hold", "--midline", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500"]
INTENT = ["--intent", IP.TROUSERS_INTENT]


@pytest.fixture
def no_launch(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("run_t (the registered writer) must not be reached")
    monkeypatch.setattr(MK.T, "run_t", refuse)


@pytest.mark.parametrize("flags", [["--z-band", "1.019"], ["--hybrid-zero", "0.806"], ["--hybrid-full", "0.815"], ["--hybrid-pel-lo", "0.795"], ["--hybrid-leg-hi", "0.83"],
                                   ["--waist-ext"], ["--lattice"], ["--shape-z", "0.36,0.50,0.806,0.815"], ["--hybrid-off", "0.008"]])
def test_c_a_cli_flag_that_redefines_the_zone_or_placement_is_refused_before_the_writer(no_launch, flags):
    with pytest.raises(MK.IntentConflict) as e:
        MK.main(INTENT + F4_FLAGS[:2] + flags)
    assert e.value.conflicts and "contradicts the intent plan" in str(e.value) and e.value.code == 2


def test_c_a_source_other_than_the_records_is_refused(no_launch):
    with pytest.raises(MK.IntentConflict) as e:
        MK.main(INTENT + F4_FLAGS[:2] + ["--glb", "C:/elsewhere/model.glb"])
    assert "Meshy source" in str(e.value)


def test_c_the_old_f4_command_line_is_refused_wholesale(no_launch):
    with pytest.raises(MK.IntentConflict) as e:
        MK.main(INTENT + F4_FLAGS + ["--z-band", "1.019", "--waist-ext", "--lattice", "--hybrid-zero", "0.806", "--hybrid-full", "0.815", "--hybrid-pel-lo", "0.795", "--hybrid-leg-hi", "0.83"])
    assert len(e.value.conflicts) >= 7


def test_c_a_redundant_flag_equal_to_the_plan_is_accepted_and_the_writer_arguments_are_the_plans(monkeypatch, plan):
    seen = {}
    monkeypatch.setattr(MK.T, "run_t", lambda **kw: seen.update(kw) or {"triangles": 1, "elapsed_s": 0.0})
    MK.main(INTENT + F4_FLAGS + ["--z-band", "1.012", "--hybrid-zero", "0.93"])
    assert seen["lobes"]["z_band"] == 1.012 and seen["ext"] is None
    assert {k: (list(seen["hybrid"][k]) if isinstance(seen["hybrid"][k], (list, tuple)) else seen["hybrid"][k]) for k in plan["hybrid"]} == plan["hybrid"]
    assert seen["shape_cfg"]["z_out"] == (1.012, 1.022) and seen["shape_cfg"]["ease"] == plan["shape"]["ease"] and seen["shape_cfg"]["profile"] is True
    blk = seen["intent"]
    assert blk["path"] == IP.TROUSERS_INTENT and blk["plan_sha256"] == plan["plan_sha256"] and blk["zones"] == plan["zones"] and blk["rim_target"] == plan["rim"]
    assert blk["plan_binding"]["intent_records"][0] == IP.TROUSERS_INTENT and len(blk["sha256"]) == 64


def test_without_intent_the_historical_configuration_is_unchanged(monkeypatch):
    seen = {}
    monkeypatch.setattr(MK.T, "run_t", lambda **kw: seen.update(kw) or {"triangles": 1, "elapsed_s": 0.0})
    MK.main(["--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--registration", "landmark-piecewise", "--waist-ext", "--lattice", "--shape-profile",
             "--hybrid-zero", "0.806", "--hybrid-full", "0.815", "--hybrid-pel-lo", "0.795", "--hybrid-leg-hi", "0.83", "--z-band", "1.019"])
    assert seen["intent"] is None and seen["lobes"]["z_band"] == 1.019 and seen["ext"] == {"row_m": 0.008, "lattice": True}
    assert (seen["hybrid"]["z_zero"], seen["hybrid"]["z_full"]) == (0.806, 0.815) and "ease" not in seen["shape_cfg"]
    seen.clear()
    MK.main(["--hybrid-off", "0.0038"])
    assert seen["hybrid"]["z_full"] == 0.78 and seen["hybrid"]["z_zero"] == 0.68 and seen["lobes"] is None


def test_intent_writer_uses_shape_preserving_fit_frame():
    kw = MK.build_run_args(MK.make_parser().parse_args(INTENT))
    assert (kw["profile_over"] or {}).get("axis_policy") == "preserve_garment"


@pytest.mark.parametrize("override", [{"axis_policy": "body"}, {"pelvis": {"axis_policy": "body"}}])
def test_writer_cannot_override_the_shape_preserving_fit_frame(no_launch, override):
    with pytest.raises(MK.IntentConflict, match="axis_policy"):
        MK.build_run_args(MK.make_parser().parse_args(INTENT + ["--profile-over", json.dumps(override)]))


def test_detector_refuses_a_receipt_that_echoes_intent_but_uses_body_axis(plan, bound):
    receipt = echo_receipt(plan, bound)
    receipt["profile"] = {"params": {"axis_policy": "body"}}
    result = IP.verify_receipt_intent(receipt, lm=LM, repo_root=REPO)
    assert result["status"] == IP.MISMATCH
    assert any("axis_policy" in reason for reason in result["reasons"])


# ---------------------------------------------------------------- the receipt echo ----------------------------------------------------------------
def test_a_faithful_receipt_is_BOUND_and_a_receipt_without_the_block_is_UNBOUND(plan, bound):
    r = echo_receipt(plan, bound)
    v = IP.verify_receipt_intent(r, lm=LM)
    assert v["status"] == IP.BOUND and v["reasons"] == [] and v["anchors"]["rim_floor"] == 0.997
    assert IP.receipt_intent_status({"registration": r["registration"]}, lm=LM) == IP.UNBOUND
    assert TI.receipt_intent_status({"registration": {"hybrid": {"z_zero": 0.806, "z_full": 0.815}}}) == "UNBOUND"          # f4's receipt shape: historical


@pytest.mark.parametrize("what,mutate,fragment", [
    ("hybrid.z_zero", lambda r: r["registration"]["hybrid"].update(z_zero=0.806), "writer redefined the zone: receipt hybrid.z_zero"),
    ("hybrid.z_full", lambda r: r["registration"]["hybrid"].update(z_full=0.815), "writer redefined the zone: receipt hybrid.z_full"),
    ("hybrid.z_pel_lo", lambda r: r["registration"]["hybrid"].update(z_pel_lo=0.795), "z_pel_lo"),
    ("hybrid.z_leg_hi", lambda r: r["registration"]["hybrid"].update(z_leg_hi=0.83), "z_leg_hi"),
    ("hybrid.leg_fade", lambda r: r["registration"]["hybrid"].update(leg_fade=[0.70, 0.86]), "leg_fade"),
    ("hybrid.pel_fade", lambda r: r["registration"]["hybrid"].update(pel_fade=[0.80, 0.92]), "pel_fade"),
    ("hybrid.pel_fit_zero", lambda r: r["registration"]["hybrid"].update(pel_fit_zero=0.93), "pel_fit_zero"),
    ("hybrid.normal_smooth_m", lambda r: r["registration"]["hybrid"].update(normal_smooth_m=0.0), "normal field"),
    ("hybrid.source_fit_law", lambda r: r["registration"]["hybrid"].update(source_fit_law={"rim_window": 1}), "source-fit law"),
    ("hybrid.post_fit_law", lambda r: r["registration"]["hybrid"].update(post_fit_law={"rim_window": 1}), "post-fit law"),
    ("hybrid.env_floor", lambda r: r["registration"]["hybrid"].update(env_floor=False), "bounded envelope cap"),
    ("hybrid.guard_scope", lambda r: r["registration"]["hybrid"].update(guard_scope="WHOLE_OPEN_SHELL"), "damage-check scope"),
    ("standoff", lambda r: r["registration"]["hybrid"].update(off_m=0.008), "standoff"),
    ("z_band", lambda r: r["registration"]["lobes_cut"].update(z_band=1.019), "writer redefined the rim"),
    ("waist strip", lambda r: r["registration"].update(waist_extension={"rows": 3}), "waist extension"),
    ("shape fade", lambda r: r["registration"]["shape_cfg"].update(z_out=[0.806, 0.815]), "shape ease"),
    ("echoed zones", lambda r: r["intent"]["zones"]["C"].update(z_lo=0.806), "echoed zones differ"),
    ("echoed rim", lambda r: r["intent"]["rim_target"].update(intended=1.0656), "rim target"),
    ("record bytes", lambda r: r["intent"].update(sha256="0" * 64), "record's bytes"),
    ("plan hash", lambda r: r["intent"].update(plan_sha256="0" * 64), "plan_sha256"),
    ("plan binding", lambda r: r["intent"]["plan_binding"].update(component_plan_sha256="0" * 64), "component-plan binding"),
])
def test_a_receipt_that_disagrees_with_the_record_is_a_MISMATCH(plan, bound, what, mutate, fragment):
    r = copy.deepcopy(echo_receipt(plan, bound))
    mutate(r)
    v = IP.verify_receipt_intent(r, lm=LM)
    assert v["status"] == IP.MISMATCH, what
    assert any(fragment in x for x in v["reasons"]), (what, v["reasons"])


def test_a_receipt_naming_a_record_the_plan_does_not_bind_is_a_MISMATCH(plan, bound):
    r = copy.deepcopy(echo_receipt(plan, bound))
    r["intent"]["path"] = "contracts/components/lord-z/intent/gold-wrist-cuff.json"
    v = IP.verify_receipt_intent(r, lm=LM)
    assert v["status"] == IP.MISMATCH and "INTENT_NOT_BOUND" in v["reasons"][0]
    r["intent"]["path"] = "../../etc/passwd"
    assert IP.verify_receipt_intent(r, lm=LM)["status"] == IP.MISMATCH


# ---------------------------------------------------------------- the detectors consume the SAME record ----------------------------------------------------------------
def test_T6_takes_intended_floor_and_ceiling_from_the_anchors_and_stays_backward_compatible(plan, bound):
    BV, BF, parts, _ = (X.load_body() if X.real_available() else (None,) * 4)
    if BV is None:
        pytest.skip("body absent")
    old = TI.landmarks(BV, parts, 0.165)
    assert old["z_rim_intended"] == pytest.approx(1.0585588, abs=1e-6) and old["z_rim_floor"] == pytest.approx(old["z_rim_intended"] - 0.010) and old["rim_source"].startswith("navel formula")
    v = IP.verify_receipt_intent(echo_receipt(plan, bound), lm=LM)
    new = TI.landmarks(BV, parts, 0.165, anchors=v["anchors"])
    assert (new["z_rim_intended"], new["z_rim_floor"], new["z_rim_ceiling"]) == (1.012, 0.997, 1.035) and new["rim_source"].startswith("intent record")
    assert new["z_sash_hem_expected"] == 0.977 and new["z_sash_top"] == 1.04 and new["z_crotch"] == old["z_crotch"]


def test_the_intent_zones_split_the_height_range_as_the_record_says(plan, bound):
    z = TI.intent_zones(plan)
    assert z["source"] == "intent" and z["fitted_waistband"]["z_lo"] == 0.95 and z["billow"]["z_hi"] == 0.78 and z["billow"]["z_lo"] == 0.24569
    assert (z["ease"]["z_lo"], z["ease"]["z_hi"], z["ease"]["hug_mm"], z["ease"]["lower_slack_mm"], z["ease"]["slope_limit"]) == (0.78, 0.95, 3.8, 1.0, 0.62)


def test_T15_ledge_range_comes_from_the_declared_corridor_without_loosening_a_constant(monkeypatch, plan):
    seen = {}
    monkeypatch.setattr(VD, "transition_defects", lambda V, F, rim_z_min, **kw: seen.update(kw) or {"pass": True, "status": "PASS"})
    if not X.real_available():
        pytest.skip("body absent")
    BV, BF, parts, _ = X.load_body()
    lm = TI.landmarks(BV, parts, 0.165)
    V, F = X.offset_shell(BV, BF, parts, 0.0038, z1=1.012)
    TI.transition_defects_gate(V, F, BV, BF, parts, lm, None, TI.intent_zones(plan))
    assert seen["ledge_z_lo"] == 0.78 and VD.LEDGE_Z_LO == 0.80 and VD.SHELF_SLOPE == 0.62 and VD.PINCH_MM == 10.0 and VD.LEDGE_MM == 12.0
    seen.clear()
    TI.transition_defects_gate(V, F, BV, BF, parts, lm, None, None)
    assert "ledge_z_lo" not in seen                                                         # historical receipts: exactly the old call


# ---------------------------------------------------------------- final-bytes gates on synthetic garments ----------------------------------------------------------------
@pytest.fixture(scope="module")
def body():
    if not X.real_available():
        pytest.skip("body absent")
    return X.load_body()


@pytest.fixture(scope="module")
def intent_zones_(plan):
    return TI.intent_zones(plan)


def _ease(g):
    return g["T14_billow_sheet_profile"].get("ease") or {}


def _gates(body, V, F, zones, **kw):
    BV, BF, parts, txy = body
    return TI.gate_set(V, F, BV, BF, parts, 0.165, exclude_xy=txy, zones=zones, with_samples=False, **kw)


@pytest.fixture(scope="module")
def faithful(body):
    """The known-good garment of the record (tests/unit/pipeline/intent_fixtures.good_shell), in the body's own frame."""
    BV, BF, parts, _ = body
    from tools.phase import intent_checks as IC
    lm = IC.body_landmarks(BV, BF, parts)
    return XF.good_shell(BV, BF, parts, lm)


@needs_body
def test_T14_zone_B_a_faithful_garment_passes_corridor_and_slope(body, faithful, intent_zones_):
    g = _gates(body, *faithful, intent_zones_)
    t14 = g["T14_billow_sheet_profile"]
    assert t14["pass"] and t14["ease"]["pass"] and t14["ease"]["steps_over_slope_limit"] == 0 and t14["ease"]["z_range"] == [0.78, 0.95]


@needs_body
def test_T14_zone_B_the_smooth_sheet_following_control_passes(body, intent_zones_):
    BV, BF, parts, _ = body
    lm = TI.landmarks(BV, parts, 0.165)
    V, F = X.smooth_sheet_following_shell(BV, BF, parts, lm, 0.70, 0.95, z1=1.012)
    e = _ease(_gates(body, V, F, intent_zones_))
    assert e["pass"] and e["steps_over_slope_limit"] == 0, e


@needs_body
def test_T14_zone_B_a_stepped_garment_fails_on_the_slope(body, intent_zones_):
    BV, BF, parts, _ = body
    lm = TI.landmarks(BV, parts, 0.165)
    V, F = X.sheet_following_shell(BV, BF, parts, lm, 0.78, 1.012, off_m=0.0030)                  # follows the sheet to 0.78 then steps to the hugging fit (the f4 shape)
    t14 = _gates(body, V, F, intent_zones_)["T14_billow_sheet_profile"]
    assert not t14["pass"] and t14["ease"]["steps_over_slope_limit"] >= 1                         # for the right reason: a step in the corridor, not width


@needs_body
def test_T14_a_skinny_body_hugging_shell_fails_zone_A_not_the_corridor(body, intent_zones_):
    BV, BF, parts, _ = body
    V, F = X.offset_shell(BV, BF, parts, 0.0038, z1=1.012)
    t14 = _gates(body, V, F, intent_zones_)["T14_billow_sheet_profile"]
    assert not t14["pass"] and t14["heights_under_lower"] > 0 and t14["ease"]["pass"]                # over-slimmed below 0.78; hugging inside the corridor is on its lower edge, which is allowed


@needs_body
def test_T14_a_barrel_in_the_corridor_fails_the_upper_bound(body, intent_zones_):
    BV, BF, parts, _ = body
    V, F = X.offset_shell(BV, BF, parts, 0.0038, bump=lambda P: 0.075 * np.exp(-((P[:, 2] - 0.87) / 0.04) ** 2), z1=1.012)
    e = _ease(_gates(body, V, F, intent_zones_))
    assert not e["pass"] and e["heights_over_upper"] > 0, e


@needs_body
def test_a_bound_receipt_drives_zones_rim_and_T14_from_the_record(body, faithful, plan, bound):
    BV, BF, parts, txy = body
    g = TI.gate_set(*faithful, BV, BF, parts, 0.165, receipt=echo_receipt(plan, bound), exclude_xy=txy, with_samples=False)
    assert g["intent_binding"]["status"] == "BOUND" and g["declared_zones"]["source"] == "intent" and g["declared_zones"]["fitted_waistband"]["z_lo"] == 0.95
    t6 = g["T6_waistband_placement"]
    assert (t6["intended_m"], t6["floor_m"], t6["ceiling_m"]) == (1.012, 0.997, 1.035) and t6["pass"] is True, t6
    assert g["T14_billow_sheet_profile"]["ease"]["z_range"] == [0.78, 0.95] and g["landmarks"]["rim_source"].startswith("intent record")
    low = X.clip_z(*faithful, z1=0.95)                                                                  # a rim 6 cm low: below the record's floor
    gl = TI.gate_set(*low, BV, BF, parts, 0.165, receipt=echo_receipt(plan, bound), exclude_xy=txy, with_samples=False)
    assert gl["T6_waistband_placement"]["pass"] is False and gl["T6_waistband_placement"]["floor_m"] == 0.997


@needs_body
def test_a_the_detectors_refuse_a_receipt_whose_zone_differs_from_the_record(body, faithful, plan, bound):
    BV, BF, parts, txy = body
    r = echo_receipt(plan, bound, hybrid={**plan["hybrid"], "z_zero": 0.806, "z_full": 0.815})            # the f4 values: the writer redefined its own acceptance zone
    g = TI.gate_set(*faithful, BV, BF, parts, 0.165, receipt=r, exclude_xy=txy, with_samples=False)
    assert g["intent_binding"]["status"] == "MISMATCH" and TI.receipt_intent_status(r, TI.landmarks(BV, parts, 0.165)) == "MISMATCH"
    assert g["declared_zones"] is None
    for k in TI.INTENT_BOUND_GATES:
        assert g[k]["pass"] is False and g[k]["status"] == "FAIL" and "writer redefined the zone" in g[k]["problem"], k


@needs_body
def test_a_receipt_without_the_block_still_gets_the_historical_zone_but_is_UNBOUND(body, faithful):
    BV, BF, parts, txy = body
    r = {"registration": {"hybrid": {"z_zero": 0.806, "z_full": 0.815, "z_pel_lo": 0.795, "z_leg_hi": 0.83, "off_m": 0.0038}}}
    g = TI.gate_set(*faithful, BV, BF, parts, 0.165, receipt=r, exclude_xy=txy, with_samples=False)
    assert g["intent_binding"]["status"] == "UNBOUND" and g["declared_zones"]["source"] == "receipt" and g["declared_zones"]["fitted_waistband"]["z_lo"] == pytest.approx(0.815)      # f4's own reading: z_full 0.815 lies under the crotch landmark, so the writer's z_full IS the zone start (unchanged historical rule)
    assert g["landmarks"]["rim_source"].startswith("navel formula") and g["landmarks"]["z_rim_intended"] == pytest.approx(1.0585588, abs=1e-6)


@needs_body
def test_the_plans_shape_ease_turns_a_balloon_with_the_laws_ramp_into_a_faithful_garment_on_the_real_body(body, plan, intent_zones_):
    """The same call the writer makes (s6t_shape.build_targets / shape_to_profile with the PLAN's ease and z_out, `passes` times) on a SYNTHETIC balloon around the real body: a shell 15 % wider than the sheet that the hybrid law narrows to the
    body offset over 0.93..0.95 (a ramp of up to 4 mm/mm).  One pass leaves 2-3 mm of the ramp standing; the plan's passes remove it, so T14 (zone A and the corridor) passes.  Lateral only: the fixture's back carries the tail root."""
    from tools.phase import b2_sheet_profile as SHEET
    from tools.phase import s6_garment_derive as S6
    from tools.phase import s6t_shape as SHP
    from tools.phase import silhouette as SIL
    BV, BF, parts, txy = body
    lm = TI.landmarks(BV, parts, 0.165)
    V0, F0 = X.subdivide(*X.offset_shell(BV, BF, parts, 0.0038, z1=1.012), levels=2)
    c = SHEET.load_contract()
    zs = np.round(np.arange(0.25, 1.0, 0.002), 3)
    ext = SIL.slice_extents(V0, F0, zs)
    hwb = 0.5 * (ext["xmax"] - ext["xmin"])
    hw, _u = SHEET.sheet_at(c, (zs - lm["z_cuff"]) / lm["leg"])
    s_sheet = np.where(np.isfinite(hwb) & (hwb > 0), 1.15 * hw * lm["leg"] / hwb, 1.0)
    q = np.clip((zs - 0.93) / 0.02, 0, 1)
    sc = s_sheet * (1 - q * q * (3 - 2 * q)) + q * q * (3 - 2 * q)
    V = V0.copy()
    V[:, 0] = V[:, 0] * np.interp(np.clip(V[:, 2], zs[0], zs[-1]), zs, sc)
    ease, z_out = plan["shape"]["ease"], tuple(plan["shape"]["z_out"])
    y0 = S6.body_leg_centre_y(BV)
    zg = np.round(np.arange(0.24, z_out[1] + 0.0101, ease["grid_step_m"]), 4)
    Vn = V
    for _ in range(ease["passes"]):
        T = SHP.build_targets(zg, Vn, BV, parts, V0, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=BF, shell_F=F0)
        Vn, _info = SHP.shape_to_profile(Vn, T, y0, z_out=z_out, ease=ease)
    t14 = TI.billow_sheet_profile(Vn, F0, BV, BF, parts, lm, intent_zones_)
    assert t14["pass"], {k: v for k, v in t14.items() if k not in ("_table_mm",)}
    assert t14["ease"]["steps_over_slope_limit"] == 0 and t14["heights_under_lower"] == 0
    before = TI.billow_sheet_profile(V, F0, BV, BF, parts, lm, intent_zones_)
    assert not before["pass"]                                                                    # the balloon itself is wider than the corridor allows: the shaping is what changed the verdict
