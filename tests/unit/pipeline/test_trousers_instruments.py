"""Lord Z trousers correction (2026-10-24): the instruments that see what Gary sees.

Candidate D passed 9 of 10 gates while Gary saw "big bulges out the sides" and "so far down the waist".  Every test here is a NEGATIVE fixture (a defect that the OLD gates passed and the NEW gates must fail) plus the positive
control (an ideal body-offset shell with its rim at the intended landmark passes).  Fixtures that need the real Lord Z body or the saved candidate D skip when the file is absent; they never pass without it.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline import trousers_fixtures as X
from tests.unit.pipeline.test_s6_hybrid import tube
from tools.phase import b2_sheet_profile as SHEET
from tools.phase import batch_gate as BG
from tools.phase import s6_detectors as DT
from tools.phase import s6_hybrid as HY
from tools.phase import silhouette as SIL
from tools.phase import trousers_instruments as TI

needs_body = pytest.mark.skipif(not X.real_available(), reason="the Lord Z body (C:/s/z1/lod-z2.npz, C:/s/y1/lod-r4.npz) is absent")
needs_d = pytest.mark.skipif(not X.d_available(), reason="saved candidate D (sha256 6737d916...) or its receipt is absent")
needs_f3 = pytest.mark.skipif(not X.f3_available(), reason="saved candidate f3 (sha256 ef043554...) or its receipt is absent")
ZONES = TI.explicit_zones(0.78, "fixture: the hybrid law's z_full of candidate D")          # an explicit split for synthetic shells (batch_gate refuses a record whose split is not receipt-derived)

# ---------------------------------------------------------------- synthetic: landmarks, rim, overlap, T3 ----------------------------------------------------------------


def _fake_body(z_crotch=0.832, tail_lower=True):
    BV = np.array([[0.0, 0.0, z_crotch], [0.1, 0.0, 0.9], [0.0, 0.0, 1.0], [0.0, 0.2, 1.1], [0.0, 0.1, z_crotch - 0.1 if tail_lower else 2.0], [0.005, -0.05, z_crotch + 0.02], [0.2, 0.0, 0.3]])
    parts = {"thighs": np.array([1, 0, 0, 0, 0, 0, 0], bool), "torso": np.array([0, 1, 1, 0, 0, 1, 0], bool), "tail": np.array([0, 0, 0, 1, 1, 0, 0], bool), "lower-legs": np.array([0, 0, 0, 0, 0, 0, 1], bool)}
    return BV, parts


def _lm(z_cuff=0.165, z_crotch=0.832):
    BV, parts = _fake_body(z_crotch)
    return TI.landmarks(BV, parts, z_cuff)


def _garment(rim_z, z0=0.165, r=0.154, bump=None):
    V, F = tube(r, z0, rim_z, nz=30, nth=48)
    V = V.copy()
    if bump:
        V[bump[0], 2] = bump[1]
    return V, F


def test_landmarks_are_derived_from_the_body_in_leg_units_and_the_tail_is_never_the_crotch():
    lm = _lm()
    assert lm["z_crotch"] == pytest.approx(0.832)                       # a lower TAIL vertex on the midline (z 0.732) is not the crotch
    assert lm["z_rim_intended"] == pytest.approx(0.165 + 1.34 * 0.667)
    assert lm["z_rim_floor"] == pytest.approx(lm["z_rim_intended"] - 0.010)
    assert lm["z_rim_ceiling"] == pytest.approx(0.165 + 1.50 * 0.667 - 0.040)
    assert lm["z_sash_hem_expected"] == pytest.approx(0.165 + 1.31 * 0.667)
    assert TI.landmarks(*_fake_body(0.1), 0.165) is None                  # a crotch below the cuff is not a body


def test_the_rim_gate_measures_the_final_meshs_rim_loop_all_round():
    lm = _lm()
    ok = TI.waistband_placement(*_garment(lm["z_rim_intended"]), lm)
    assert ok["pass"] and ok["status"] == "PASS" and ok["empty_sectors"] == 0 and ok["sectors_below_floor"] == 0
    assert TI.waistband_placement(*_garment(lm["z_rim_floor"] + 0.001), lm)["pass"]                # within the 10 mm tolerance
    low = TI.waistband_placement(*_garment(0.897), lm)                                              # D's rim
    assert not low["pass"] and low["status"] == "FAIL" and low["shortfall_m"] > 0.15 and low["sectors_below_floor"] == 36
    assert not TI.waistband_placement(*_garment(lm["z_rim_floor"] - 0.005), lm)["pass"]            # 5 mm under the tolerance
    assert not TI.waistband_placement(*_garment(lm["z_rim_ceiling"] + 0.01), lm)["pass"]           # poking out of the sash top


def test_one_low_sector_fails_the_rim_even_when_the_rest_of_the_rim_is_right():
    lm = _lm()
    V, F = _garment(lm["z_rim_intended"])
    top = np.where(np.isclose(V[:, 2], lm["z_rim_intended"]))[0]
    ang = np.degrees(np.arctan2(V[top, 1], V[top, 0])) % 360
    V = V.copy()
    V[top[(ang > 85) & (ang < 100)], 2] -= 0.05                       # a 15 degree dip (a notch) in one sector
    r = TI.waistband_placement(V, F, lm)
    assert not r["pass"] and 1 <= r["sectors_below_floor"] <= 3


def test_a_rim_that_does_not_ring_the_body_is_not_a_rim():
    lm = _lm()
    V, F = _garment(lm["z_rim_intended"])
    th = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 360
    keep = ~((th > 40) & (th < 120))[F].any(1)                          # remove a 80 degree wedge of faces
    r = TI.waistband_placement(V, F[keep], lm)
    assert not r["pass"]
    assert TI.waistband_placement(V[:3], np.array([[0, 1, 2]]), lm)["status"] == "UNMEASURED"       # no rim loop above the knee: unmeasured, never a pass


def test_the_trousers_alone_must_reach_the_landmark_the_sash_does_not_count():
    lm = _lm()
    trousers = _garment(0.897)                                          # rim far too low
    sash = tube(0.156, lm["z_sash_hem_expected"], 1.16, nz=10, nth=48)   # the sash band covers 1.04-1.16 and would hide it from a render
    g = TI.waistband_placement(*trousers, lm)
    assert not g["pass"]                                                 # T6 takes no sash input: the trousers' own rim is the evidence
    assert TI.sash_overlap(*trousers, lm, *sash)["pass"] is False        # and a rim at 0.897 is not under a band whose hem is at 1.04


def test_sash_overlap_is_unmeasured_without_a_sash_and_measures_the_hem_when_there_is_one():
    lm = _lm()
    t = _garment(lm["z_rim_intended"])
    none = TI.sash_overlap(*t, lm)
    assert none["pass"] is False and none["status"] == "UNMEASURED"       # never a pass by absence
    ok = TI.sash_overlap(*t, lm, *tube(0.156, lm["z_rim_intended"] - 0.03, 1.16, nz=10, nth=48))
    assert ok["pass"] and ok["overlap_min_m"] == pytest.approx(0.03, abs=1e-3) and ok["hem_source"] == "sash boundary loop"
    short = TI.sash_overlap(*t, lm, *tube(0.156, lm["z_rim_intended"] - 0.012, 1.16, nz=10, nth=48))
    assert not short["pass"] and short["status"] == "FAIL"
    assert TI.sash_overlap(*t, lm, sash_hem_z=np.full(36, lm["z_rim_intended"] - 0.03))["pass"]
    assert TI.sash_overlap(*t, lm, sash_hem_z=np.full(35, 1.0))["status"] == "UNMEASURED"


def test_slice_extents_are_exact_section_extremes():
    V, F = tube(0.15, 0.0, 1.0, nz=11, nth=64)
    e = SIL.slice_extents(V, F, np.array([0.25, 0.5, 2.0]))
    assert e["xmax"][0] == pytest.approx(0.15, abs=1e-9) and e["xmin"][1] == pytest.approx(-0.15, abs=1e-9) and e["ymax"][0] == pytest.approx(0.15, abs=1e-9)
    assert np.isnan(e["xmax"][2])                                         # no section above the mesh


def _tail_rig(flare_mm=0.0):
    BV, BF = tube(0.15, 0.6, 1.1, nz=24, nth=48)
    tail = np.zeros(len(BV), bool)
    tail[len(BV) - 48] = True                                            # one top-row vertex at (0.15, 0, 1.1) is the tail root
    parts = {"tail": tail}
    GV, GF = tube(0.1528, 0.6, 1.1, nz=24, nth=48)                       # 2.8 mm off the body
    GV = GV.copy()
    if flare_mm:
        top = np.where(np.isclose(GV[:, 2], 1.1))[0]
        GV[top, 0] *= (0.1528 + flare_mm / 1000.0) / 0.1528
        GV[top, 1] *= (0.1528 + flare_mm / 1000.0) / 0.1528
    return GV, GF, BV, BF, parts


@pytest.mark.record_not_live
def test_T3_reads_the_final_bytes_not_the_stage_value_a_passing_receipt_cannot_save_a_failing_rim():
    GV, GF, BV, BF, parts = _tail_rig()
    stage = {"clearance_after_mm": [2.8, 2.8, 2.8], "within_m": None, "notch_vertices": 48, "notch_index_vertices": [0, 1, 2, 3], "clearance_final_bytes_mm": [2.8, 2.8, 2.8]}
    assert TI.tail_rim_final_bytes(GV, GF, BV, BF, parts, stage)["pass"]                      # the rim really is 2.8 mm off the body
    GV2, GF2, *_ = _tail_rig(flare_mm=6.5)                                                    # the floors that follow the hold lifted the rim to 6.5 mm
    r = TI.tail_rim_final_bytes(GV2, GF2, BV, BF, parts, stage)                                # the SAME receipt, still claiming 2.8 mm
    assert not r["pass"] and r["status"] == "FAIL" and r["clearance_final_bytes_mm"][2] > 6.0
    assert r["receipt_disagrees_with_final_bytes"] is True                                    # the record is not the live state; the live number gates
    assert r["stage_clearance_after_mm"] == [2.8, 2.8, 2.8]                                   # carried, never gating


@pytest.mark.record_not_live
def test_T3_does_not_trust_receipt_vertex_indices_they_index_the_mesh_before_the_uv_split():
    GV, GF, BV, BF, parts = _tail_rig()
    bogus = {"clearance_after_mm": [2.8, 2.8, 2.8], "within_m": None, "notch_index_vertices": [5, 9, 11, 13]}      # a stale index list: unrelated vertices
    assert TI.tail_rim_final_bytes(GV, GF, BV, BF, parts, bogus)["pass"]                      # the rim is located geometrically, so the stale list changes nothing
    assert TI.tail_rim_final_bytes(GV, GF, BV, BF, {}, bogus)["status"] == "UNMEASURED"       # no tail part: the root is unknown, not a pass


def test_s6t_checks_gates_the_final_bytes_and_the_old_stage_read_is_gone():
    src = (Path(__file__).resolve().parents[3] / "tools/phase/s6t_checks.py").read_text(encoding="utf-8")
    assert 'rec["T3_tail_rim"]["pass"] = bool(t3 and 2.0 <= t3["clearance_after_mm"][0]' not in src
    assert "TI.gate_set(" in src and "FITTED_Z = TI.FITTED_BAND" in src and TI.FITTED_BAND[0] <= 0.60 and TI.FITTED_BAND[1] >= 1.06


def test_batch_gate_requires_every_new_trousers_gate_and_stays_held():
    for g in ("T6_waistband_placement", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile", "T15_transition_defects", "T16_tail_opening", "T17_trim_coverage", "visual_review"):
        assert g in BG.REQUIRED_GATES["trousers"]
    assert "T12_width_ratio" not in BG.REQUIRED_GATES["trousers"]        # re-aimed at the sheet's crotch (Sculpt Master ruling 2)
    for g in ("T1_rim_census", "T2_cuff_rings", "T3_tail_rim", "T3_exposure", "clearance_map", "T4_push_cap", "T5_fidelity", "T7_fitted_standoff", "T8_outer_envelope", "T9_cumulative_displacement"):
        assert g in BG.REQUIRED_GATES["trousers"]                          # the existing names are preserved
    assert any("required gates missing" in p and "T6_waistband_placement" in p for p in BG.green_problems())     # the committed (old) detector record cannot open the batch
    assert BG.main() == 1                                                  # HELD


def _zone(source="intent", z_lo=0.78):
    return {"source": source, "fitted_waistband": {"z_lo": z_lo, "z_hi": 1.1, "derivation": "hybrid.z_full"}, "billow": {"z_lo": 0.25, "z_hi": z_lo}}


def _rec(tmp_path, drop, zones="default", gate_zone=True):
    sha = "a" * 64
    (tmp_path / "avatar-projects/lord-z").mkdir(parents=True)
    (tmp_path / "avatar-projects/lord-z/garment-sources.json").write_text(json.dumps({"garments": {p: {"fitted": {"npz_sha256": sha}} for p in BG.REQUIRED_GATES}}))
    for piece, req in BG.REQUIRED_GATES.items():
        d = tmp_path / "docs/r14/evidence/s6" / piece
        d.mkdir(parents=True)
        gates = {g: True for g in req if not (piece == "trousers" and g == drop)}
        rec = {"gates": gates, "green": True, "candidate": {"piece": piece, "npz_sha256": sha}}
        if piece == "trousers":
            z = _zone() if zones == "default" else zones
            if z is not None:
                rec["declared_zones"] = z
                rec["intent_binding"] = {"status": "BOUND" if z.get("source") in ("intent", "receipt") else "UNBOUND", "reasons": []}
            for k in BG.ZONE_LIMITED:
                rec[k] = {"declared_zone": z["fitted_waistband"] if (gate_zone and z) else None}
        (d / "detectors.json").write_text(json.dumps(rec))
    return tmp_path


@pytest.mark.parametrize("gate", ["T6_waistband_placement", "T10_silhouette_excess", "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile", "T13_sash_overlap", "T14_billow_sheet_profile"])
def test_a_detector_record_lacking_any_new_gate_is_refused(tmp_path, gate):
    probs = BG.green_problems(_rec(tmp_path, gate))
    assert any("required gates missing" in p and gate in p for p in probs)
    assert BG.green_problems(_rec(tmp_path / "ok", None)) == []


# ---------------------------------------------------------------- real body: the control table (repaired T8) ----------------------------------------------------------------


def _t8(V, F, BV, BF, txy, band, **kw):
    lim = HY.ENVELOPE_LIMITS["trousers"]
    return HY.outer_envelope(V, F, BV, BF, band[0], band[1], lim["outer_max_mm"], lim["thickness_max_mm"], exclude_xy=txy, top_margin_m=0.015, **kw)


@pytest.fixture(scope="module")
def body():
    return X.load_body()


@pytest.fixture(scope="module")
def shell(body):
    BV, BF, parts, txy = body
    return lambda off=0.0038, **kw: X.offset_shell(BV, BF, parts, off, z1=kw.pop("z1", 1.0), **kw)


@needs_body
@pytest.mark.parametrize("off_mm", [3.8, 4.5, 5.5, 6.5])
def test_T8_control_an_ideal_body_offset_passes_and_reads_its_own_offset_the_old_measure_could_not(body, shell, off_mm):
    BV, BF, parts, txy = body
    V, F = shell(off_mm / 1000.0)
    new = _t8(V, F, BV, BF, txy, TI.OLD_FITTED_BAND)
    assert new["pass"] and new["outer_max_mm"] == pytest.approx(off_mm, abs=0.3) and new["uncovered"] == 0
    assert _t8(V, F, BV, BF, txy, TI.OLD_FITTED_BAND, value="ray_length", grazing_cos=0.0)["outer_max_mm"] > 80      # the artefact the repair removes (ray crossing the thigh gap / grazing the crotch sheet)
    assert _t8(V, F, BV, BF, txy, TI.FITTED_BAND)["pass"]                                                          # and over the whole garment band as well


@needs_body
@pytest.mark.parametrize("amp_mm", [15, 20, 40])
def test_T8_control_a_side_shelf_of_15mm_or_more_still_fails(body, shell, amp_mm):
    BV, BF, parts, txy = body
    c = X.side_centre(BV, 0.84, 1.0)
    V, F = shell(bump=X.plateau(c, 0.04, amp_mm / 1000.0))
    r = _t8(V, F, BV, BF, txy, TI.OLD_FITTED_BAND)
    assert not r["pass"] and r["outer_max_mm"] > 3.8 + amp_mm - 1.0


@needs_body
def test_T8_control_hip_ring_second_shell_curtains_and_web_still_fail(body, shell):
    BV, BF, parts, txy = body
    ring = _t8(*shell(bump=X.ringb(0.84, 0.01, 0.020)), BV, BF, txy, TI.OLD_FITTED_BAND)
    assert not ring["pass"] and ring["samples_over_outer_limit"] > 500
    P, f = shell()
    P2, f2 = shell(0.040)
    assert not _t8(*X.merge((P, f), (P2, f2)), BV, BF, txy, TI.OLD_FITTED_BAND)["pass"]
    cur = [X.sheet(np.array([-.045, -.095, .84]), np.array([.045, -.095, .84]), np.array([.045, -.095, .72]), np.array([-.045, -.095, .72])),
           X.sheet(np.array([-.045, .06, .84]), np.array([.045, .06, .84]), np.array([.045, .06, .72]), np.array([-.045, .06, .72]))]
    assert not _t8(*X.merge((P, f), *cur), BV, BF, txy, TI.OLD_FITTED_BAND)["pass"]
    web = X.sheet(np.array([-.05, -.09, .80]), np.array([.05, -.09, .80]), np.array([.05, .08, .80]), np.array([-.05, .08, .80]), 16)
    assert not _t8(*X.merge((P, f), web), BV, BF, txy, TI.OLD_FITTED_BAND)["pass"]


@needs_body
def test_T8_control_a_40mm_shelf_below_the_declared_zone_is_the_sheet_profiles_business_not_T8s(body, shell):
    BV, BF, parts, txy = body
    c = X.side_centre(BV, 0.70, 1.0)
    V, F = shell(bump=X.plateau(c, 0.04, 0.040))
    assert _t8(V, F, BV, BF, txy, TI.OLD_FITTED_BAND)["pass"]                      # the old band cannot see it
    zone = ZONES["fitted_waistband"]
    z = TI.fitted_zone_gates(V, F, BV, BF, exclude_xy=txy, band=(zone["z_lo"], zone["z_hi"]), zone=zone)
    assert z["T8_outer_envelope"]["pass"] and z["T7_fitted_standoff"]["pass"]       # ruling 3: the caps apply only from z_lo (0.78) up, so a billow-zone shelf is not their business ...
    assert z["T8_outer_envelope"]["declared_zone"]["z_lo"] == 0.78                  # ... and the record says which zone it was measured over




# ---------------------------------------------------------------- the B2 sheet contract (Sculpt Master ruling 3) ----------------------------------------------------------------


def test_sheet_contract_is_bound_to_the_image_and_is_a_deterministic_measurement():
    c = SHEET.load_contract()
    assert c is not None and c["schema"] == "b2-sheet-profile/1"
    img = SHEET.REPO / c["image"]["path"]
    assert hashlib.sha256(img.read_bytes()).hexdigest() == c["image"]["sha256"] and SHEET.verify_image(c)
    assert SHEET.measure()["profile"] == c["profile"]                                          # re-measuring the pixels gives the committed numbers
    R = np.array([r["R"] for r in c["profile"]])
    assert R.min() <= 0.13 and R.max() >= 1.29                                                  # z 0.25 (R 0.127) up to the rim (R 1.34 less the sash occlusion)
    hw, u = SHEET.sheet_at(c, [(0.72 - 0.165) / 0.6668])                                       # round-1 reading: 232 mm at z 0.72 (scaled to the landmarks)
    assert abs(hw[0] * 0.6668 * 1000 - 232) < 8 and SHEET.tolerance_leg(c, hw, u)[0] * 0.6668 * 1000 < 20
    assert c["crotch"]["closure_R_range"][0] > 1.0 and "depth" in c["crotch"]["what_the_sheet_does_not_give"]   # the sheet closes ABOVE the body crotch and has no depth
    assert c["fiducials"]["sash_top_R"] == 1.5 and 600 < c["fiducials"]["px_per_leg_unit"] < 640


def test_a_missing_landmark_or_zone_makes_the_billow_gate_unmeasured_never_a_pass():
    lm = _lm()
    BV, parts = _fake_body()
    BF = np.zeros((0, 3), np.int64)
    assert TI.billow_sheet_profile(*_garment(0.9), BV, BF, parts, None, ZONES)["status"] == "UNMEASURED"
    assert TI.billow_sheet_profile(*_garment(0.9), BV, BF, parts, lm, None)["status"] == "UNMEASURED"       # no declared zone: nothing bounds the billow zone
    assert TI.billow_sheet_profile(*_garment(0.9), BV, BF, parts, lm, ZONES, contract={"schema": "x", "profile": []}) is not None


# ---------------------------------------------------------------- the declared zone split --------------------------------------------------------------------------------------


@needs_d
@needs_f3
def test_the_zone_split_is_derived_from_each_receipts_hybrid_law_and_recorded_with_its_derivation(body):
    BV, BF, parts, txy = body
    lm = TI.landmarks(BV, parts, X.Z_CUFF)
    d = TI.declared_zones(X.load_d()[2], lm)
    f = TI.declared_zones(X.load_f3()[2], lm)
    assert d["source"] == f["source"] == "receipt"
    assert d["fitted_waistband"]["z_lo"] == pytest.approx(0.78) and "z_full" in d["fitted_waistband"]["derivation"]                  # D: the law reaches full fit at 0.78, below the 0.832 crotch
    assert f["fitted_waistband"]["z_lo"] == pytest.approx(0.80) and "z_zero" in f["fitted_waistband"]["derivation"]                  # f3: z_full 0.98 is above the crotch; the ramp starts at z_zero 0.80
    assert f["fitted_waistband"]["inputs"]["hybrid"]["z_full"] == 0.98 and f["billow"]["z_hi"] == f["fitted_waistband"]["z_lo"] and f["billow"]["z_lo"] == 0.25
    assert TI.declared_zones({}, lm) is None and TI.declared_zones(X.load_d()[2], None) is None            # no hybrid law, no landmarks: no zone, never a guess
    assert TI.explicit_zones(0.78, "x")["source"] == "explicit"


@needs_body
def test_without_a_declared_zone_every_zone_limited_gate_is_unmeasured_never_a_pass(body, shell):
    BV, BF, parts, txy = body
    V, F = shell(0.003, z1=TI.landmarks(BV, parts, X.Z_CUFF)["z_rim_intended"])
    g = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, exclude_xy=txy)                                  # no receipt, no zones
    for k in TI.ZONE_LIMITED_GATES + ("T14_billow_sheet_profile",):
        assert g[k]["status"] == "UNMEASURED" and g[k]["pass"] is False, k
    assert g["declared_zones"] is None


# ---------------------------------------------------------------- T12 (the sheet's crotch) and T14 (billow zones against the sheet profile) -------------------------------------------


def _legs(z_b, cx=0.10, r=0.06, top=0.95):
    legs = [tube(r, 0.165, top, nz=30, nth=48, cx=cx), tube(r, 0.165, top, nz=30, nth=48, cx=-cx)]
    if z_b is not None:                                                     # a sleeve across both legs whose lower rim is at z_b (T12 now reads contour connectivity: a coplanar floating sheet has no section)
        th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        zs = np.linspace(z_b, z_b + 0.02, 6)
        V = np.array([[(cx + r + 0.02) * np.cos(t), 0.09 * np.sin(t), z] for z in zs for t in th])
        Fs = [[i * 48 + j, i * 48 + (j + 1) % 48, (i + 1) * 48 + (j + 1) % 48] for i in range(5) for j in range(48)] + [[i * 48 + j, (i + 1) * 48 + (j + 1) % 48, (i + 1) * 48 + j] for i in range(5) for j in range(48)]
        legs.append((V, np.array(Fs)))
    return X.merge(*legs)


def test_midline_floor_is_the_exact_lowest_cloth_across_the_gap():
    V, F = _legs(0.84)
    assert SIL.midline_floor(V, F, 0.010) == pytest.approx(0.84)
    z, at = SIL.midline_floor(V, F, 0.010, with_point=True)
    assert abs(at[0]) <= 0.010 + 1e-9 and at[2] == pytest.approx(0.84)
    assert SIL.midline_floor(*_legs(None), 0.010) is None                                  # two separate legs: nothing in the slab
    assert SIL.midline_floor(V, F, 0.010, z_min=0.9) is None                               # the bridge is below 0.9 and the tubes never reach the midline
    assert SIL.midline_floor(*_legs(None, cx=0.05), 0.010) == pytest.approx(0.165, abs=0.01)   # legs that touch at the midline put cloth there from the cuff up


def test_T12_a_crotch_bridged_where_the_sheet_closes_passes_a_web_below_it_fails():
    lm = _lm()
    for z_b in (0.832, 0.84, 0.88, 0.91):                                                 # at the body crotch, above it, and up to the sheet's slit closure (z 0.88-0.91)
        r = TI.crotch_profile(*_legs(z_b), lm)
        assert r["pass"] and r["status"] == "PASS" and r["apex_ok"], (z_b, r)
    for z_b in (0.80, 0.74, 0.50):                                                        # a web across the thigh gap, 3 / 9 / 33 cm under the crotch
        r = TI.crotch_profile(*_legs(z_b), lm)
        assert not r["pass"] and r["status"] == "FAIL" and r["below_floor_m"] > 0.02
    assert TI.crotch_profile(*_legs(0.84, cx=0.05), lm)["pass"] is False                   # two legs touching at the midline are a web too
    r = TI.crotch_profile(*_legs(0.84), lm)
    assert r["depth"]["status"] == "UNMEASURED" and r["sheet_slit_closure_R_range"][0] > 1.0           # depth is never claimed
    assert r["sheet_sha256"] == SHEET.load_contract()["image"]["sha256"]
    assert TI.crotch_profile(*_legs(0.84), None)["status"] == "UNMEASURED"


@pytest.fixture(scope="module")
def f3_raw():
    if not X.f3_available():
        pytest.skip("candidate f3's receipt carries the landmark-registered raw source")
    r = TI.aligned_raw_source(X.load_f3()[2])
    if r is None:
        pytest.skip("the raw Meshy generation is absent")
    return r


@pytest.fixture(scope="module")
def control(body):
    BV, BF, parts, txy = body
    lm = TI.landmarks(BV, parts, X.Z_CUFF)
    return X.sheet_following_shell(BV, BF, parts, lm, 0.78, lm["z_rim_intended"], off_m=0.0030), lm


@needs_body
def test_positive_control_a_shell_following_the_sheet_in_the_billow_zone_and_the_body_offset_in_the_waistband_zone_passes(body, control, f3_raw):
    """The control is the REFERENCE-CONSISTENT shape: the billow follows the sheet and eases into the waist over z 0.70-0.95 (X.smooth_sheet_following_shell), the fitted waistband zone starts where the ease ends.
    The earlier control stepped 1.7 mm/mm at z 0.775 and passed every gate because no gate looked at the outline; it now fails T15 (see test_visual_defects)."""
    BV, BF, parts, txy = body
    lm = TI.landmarks(BV, parts, X.Z_CUFF)
    V, F = X.smooth_sheet_following_shell(BV, BF, parts, lm, 0.68, 0.86, z1=lm["z_rim_intended"])
    zones = TI.explicit_zones(0.86, "fixture: the gather ends where the ease into the waist ends (the tail-port zone above 0.86 stays the body offset)")
    zones["billow"]["z_hi"] = 0.68                                                                      # zone A: sheet +- tolerance up to the start of the ease
    zones["ease"] = {"z_lo": 0.68, "z_hi": 0.86, "hug_mm": 3.8, "lower_slack_mm": 3.0, "slope_limit": 0.62, "gates": ["T14_billow_sheet_profile", "T15_transition_defects"], "corridor": "fixture"}
    g = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, raw=f3_raw, exclude_xy=txy, zones=zones)
    for k in TI.GATE_KEYS:
        if k != "T13_sash_overlap":
            assert g[k]["pass"], (k, g[k])
    assert g["T13_sash_overlap"]["status"] == "UNMEASURED" and g["T13_sash_overlap"]["pass"] is False          # no sash: never a pass by absence
    t14 = g["T14_billow_sheet_profile"]
    assert t14["heights_over_upper"] == 0 and t14["heights_under_lower"] == 0 and t14["scope"].startswith("lateral")
    assert g["T14b_billow_depth"]["status"] == "UNMEASURED" and g["T14b_billow_depth"]["pass"] is False
    for k in ("T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess"):
        assert g[k]["declared_zone"]["z_lo"] == 0.86 and g[k]["declared_zone"]["derivation"]            # the split is recorded in every zone-limited gate's output
    stepped = TI.gate_set(*control[0], BV, BF, parts, X.Z_CUFF, raw=f3_raw, exclude_xy=txy, zones=ZONES)
    assert stepped["T15_transition_defects"]["pass"] is False                                           # the old stepped control is refused by the new gate


def _lateral_shelf(V, z, amp_m, rad=0.05):
    """+x/-x plateau of `amp_m` on both sides at height z (a billow shelf), by outward x displacement."""
    V = V.copy()
    for sgn in (1.0, -1.0):
        m = (np.abs(V[:, 2] - z) < 0.01) & (V[:, 0] * sgn > 0)
        c = V[m][np.argmax(np.abs(V[m, 0]))]
        d = np.linalg.norm(V - c, axis=1)
        q = np.clip((d - rad) / 0.03, 0, 1)
        V[:, 0] += sgn * (V[:, 0] * sgn > 0.05) * amp_m * (1 - q * q * (3 - 2 * q))
    return V


@needs_body
@pytest.mark.record_not_live
def test_regression_a_billow_shelf_inside_the_old_12mm_source_cap_but_over_the_sheet_profile_fails(body, control):
    BV, BF, parts, txy = body
    (V0, F), lm = control
    V = _lateral_shelf(V0, 0.55, 0.026)
    wide_raw = (V0 * np.array([1.12, 1.0, 1.0]), F)                                       # a generation 12 % wider than the sheet (D's raw source disagreed with the sheet by tens of mm)
    old = TI.silhouette_gates(V, F, BV, BF, parts, wide_raw, lm, TI.explicit_zones(0.25, "the retired whole-garment cap"))
    assert old["T10_silhouette_excess"]["pass"] and old["T10_silhouette_excess"]["max_excess_mm"] <= 12.0       # the old source-distance cap is happy
    new_t10 = TI.silhouette_gates(V, F, BV, BF, parts, wide_raw, lm, ZONES)["T10_silhouette_excess"]
    assert new_t10["pass"]                                                                # and the zone-limited T10 does not look at a billow shelf at all (ruling 3)
    t14 = TI.billow_sheet_profile(V, F, BV, BF, parts, lm, ZONES)
    assert not t14["pass"] and t14["status"] == "FAIL" and t14["heights_over_upper"] >= 1 and 0.50 <= t14["worst_over_mm"][2] <= 0.60 and t14["worst_over_mm"][0] > 3.0
    assert TI.billow_sheet_profile(V0, F, BV, BF, parts, lm, ZONES)["pass"]               # the same shell without the shelf passes


@needs_body
@pytest.mark.record_not_live
def test_regression_a_garment_narrower_than_the_sheet_by_more_than_the_tolerance_fails_over_slimming_is_wrong_too(body, control, shell):
    BV, BF, parts, txy = body
    (V0, F), lm = control
    slim = V0 * np.array([0.90, 1.0, 1.0])                                                # 10 % narrower laterally (about 25 mm a side)
    r = TI.billow_sheet_profile(slim, F, BV, BF, parts, lm, ZONES)
    assert not r["pass"] and r["heights_under_lower"] >= 10 and r["heights_over_upper"] == 0 and r["worst_under_mm"][0] > 5.0
    assert TI.billow_sheet_profile(V0 * np.array([1.02, 1.0, 1.0]), F, BV, BF, parts, lm, ZONES)["pass"]       # 2 % wider is inside the measurement uncertainty
    ideal_hug, fh = shell(0.0038, z1=1.0)                                                 # the plain body-offset shell: right for the waistband zone, far too slim for the sheet's billow
    r2 = TI.billow_sheet_profile(ideal_hug, fh, BV, BF, parts, lm, ZONES)
    assert not r2["pass"] and r2["heights_under_lower"] >= 20 and r2["worst_under_mm"][0] > 40.0
    assert r2["body_floor_binds_at"] == []                                                # the body is narrower than the sheet everywhere: the hug floor never excuses it


@needs_body
@pytest.mark.record_not_live
def test_regression_a_crotch_web_still_fails_and_is_never_exempted_from_T8(body, control):
    BV, BF, parts, txy = body
    (V0, F0), lm = control
    ok = TI.crotch_profile(V0, F0, lm)
    assert ok["pass"] and ok["apex_ok"] and ok["bridge_z_m"] >= ok["bridge_floor_m"]                      # a body-following bridge sits at the crotch apex: the sheet's closed crotch
    web = X.sheet(np.array([-.05, -.09, .80]), np.array([.05, -.09, .80]), np.array([.05, .08, .80]), np.array([-.05, .08, .80]), 16)
    V, F = X.merge((V0, F0), web)
    bad = TI.crotch_profile(V, F, lm)
    assert not bad["pass"] and not bad["apex_ok"] and bad["bridge_z_m"] == pytest.approx(0.80, abs=1e-3)
    g = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, exclude_xy=txy, zones=ZONES, with_samples=False)
    assert "exclude_box" not in g["T8_outer_envelope"]                                    # a web gets no exemption
    assert not g["T12_crotch_profile"]["pass"] and not g["T8_outer_envelope"]["pass"]


@needs_body
@needs_d
def test_T8_the_genuine_crotch_apex_samples_are_exempt_only_when_the_apex_is_clear_and_the_exemption_is_counted(body):
    BV, BF, parts, txy = body
    V, F, receipt = X.load_d()
    lm = TI.landmarks(BV, parts, X.Z_CUFF)
    plain = TI.fitted_zone_gates(V, F, BV, BF, exclude_xy=txy, band=(0.78, 1.10))["T8_outer_envelope"]
    assert not plain["pass"] and 1 <= plain["samples_over_outer_limit"] <= 4 and plain["outer_max_mm"] > 25.0                 # the genuine apex samples (bridging), as t8-investigation.md found
    ex = TI.fitted_zone_gates(V, F, BV, BF, exclude_xy=txy, band=(0.78, 1.10), crotch_box=TI.crotch_box(lm))["T8_outer_envelope"]
    assert ex["pass"] and ex["samples_over_outer_limit"] == 0 and ex["exclude_box"]["samples_exempted"] > 0 and ex["exclude_box"]["normal_z_max"] == -0.5
    assert not TI.crotch_profile(V, F, lm)["apex_ok"]                                     # but D's crotch hangs far below the body's (a web): gate_set would not grant the exemption


@needs_body
def test_waistband_zone_hoop_still_fails_the_zone_limited_gates(body, control, f3_raw):
    BV, BF, parts, txy = body
    (V0, F), lm = control
    V = V0 + HY.vertex_normals(V0, F) * X.ringb(0.86, 0.015, 0.040)(V0)[:, None]             # a 40 mm hoop inside the fitted-waistband zone
    g = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, raw=f3_raw, exclude_xy=txy, zones=ZONES)
    for k in ("T7_fitted_standoff", "T8_outer_envelope", "T10_silhouette_excess", "T10b_sample_excess"):
        assert not g[k]["pass"], (k, g[k])


@needs_body
@pytest.mark.record_not_live
def test_regression_a_passing_intermediate_followed_by_a_failing_final_mesh_is_judged_on_the_final(body, control, f3_raw):
    BV, BF, parts, txy = body
    (V0, F0), lm = control
    inter = TI.gate_set(V0, F0, BV, BF, parts, X.Z_CUFF, raw=f3_raw, exclude_xy=txy, zones=ZONES, with_samples=False)
    assert inter["T6_waistband_placement"]["pass"] and inter["T14_billow_sheet_profile"]["pass"]
    V = V0 + HY.vertex_normals(V0, F0) * X.ringb(0.60, 0.015, 0.040)(V0)[:, None]                   # post-fit stages lift the hips 40 mm in the billow zone and a later cut lowers the rim
    V, F = X.clip_z(V, F0, None, 0.90)
    receipt = {"correspondence": {"pass": True, "p95_mm": 0.3}, "fit": {"tail_rim": {"clearance_after_mm": [2.8, 2.8, 2.8], "clearance_final_bytes_mm": [2.8, 2.8, 2.8], "within_m": None}}}
    g = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, receipt=receipt, raw=f3_raw, exclude_xy=txy, zones=ZONES, with_samples=False)
    assert not g["T6_waistband_placement"]["pass"] and not g["T14_billow_sheet_profile"]["pass"]
    assert g["T3_tail_rim"]["stage_clearance_after_mm"] == [2.8, 2.8, 2.8] and g["T3_tail_rim"]["status"] in ("PASS", "FAIL")      # the receipt's claims are carried, never read as the measurement


# ---------------------------------------------------------------- the saved candidates, bound to their bytes -----------------------------------------------------------------------


def _verdicts(g):
    return {k: g[k]["status"] if g[k].get("status") == "UNMEASURED" else ("PASS" if g[k]["pass"] else "FAIL") for k in TI.GATE_KEYS}


@pytest.fixture(scope="module")
def d_gates(body):
    if not X.d_available():
        pytest.skip("saved candidate D absent")
    BV, BF, parts, txy = body
    V, F, receipt = X.load_d()
    assert hashlib.sha256((X.D_DIR / "trousers.npz").read_bytes()).hexdigest() == X.D_SHA and receipt["npz_sha256"] == X.D_SHA and receipt["source_sha256"] == X.RAW_SHA
    raw = TI.aligned_raw_source(receipt)
    if raw is None:
        pytest.skip("the raw Meshy generation is absent")
    return TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, receipt=receipt, raw=raw, exclude_xy=txy)


@pytest.fixture(scope="module")
def f3_gates(body):
    if not X.f3_available():
        pytest.skip("saved candidate f3 absent")
    BV, BF, parts, txy = body
    V, F, receipt = X.load_f3()
    assert hashlib.sha256((X.F3_DIR / "trousers.npz").read_bytes()).hexdigest() == X.F3_SHA and receipt["npz_sha256"] == X.F3_SHA and receipt["source_sha256"] == X.RAW_SHA
    raw = TI.aligned_raw_source(receipt)
    if raw is None:
        pytest.skip("the raw Meshy generation is absent")
    return TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, receipt=receipt, raw=raw, exclude_xy=txy)


@needs_body
@needs_d
@pytest.mark.record_not_live
def test_saved_candidate_D_verdicts_under_the_round_2_gates(d_gates):
    g = d_gates
    assert _verdicts(g) == {"T3_tail_rim": "FAIL", "T6_waistband_placement": "FAIL", "T7_fitted_standoff": "PASS", "T8_outer_envelope": "FAIL", "T10_silhouette_excess": "PASS", "T10b_sample_excess": "FAIL",
                            "T11_profile_slope": "FAIL", "T12_crotch_profile": "FAIL", "T13_sash_overlap": "UNMEASURED", "T14_billow_sheet_profile": "FAIL", "T15_transition_defects": "FAIL"}
    assert g["declared_zones"]["fitted_waistband"]["z_lo"] == pytest.approx(0.78) and g["T10_silhouette_excess"]["max_excess_mm"] < 12.0       # D's hoop is BELOW the zone: T10 no longer sees it, T14 and T11 do
    assert g["T10_silhouette_excess"]["below_zone_info_max_excess_mm"] > 40.0
    assert g["T14_billow_sheet_profile"]["heights_over_upper"] >= 10 and g["T14_billow_sheet_profile"]["heights_under_lower"] >= 10        # D is too wide in places and too slim in others
    assert not g["T12_crotch_profile"]["apex_ok"] and "exclude_box" not in g["T8_outer_envelope"]          # D's crotch is a web 9 cm under the body's: no exemption
    assert g["T11_profile_slope"]["max_slope"] > 1.2 and g["T3_tail_rim"]["clearance_final_bytes_mm"][2] == pytest.approx(6.57, abs=0.05)


@needs_body
@needs_f3
@pytest.mark.record_not_live
def test_saved_candidate_f3_verdicts_under_the_round_2_gates(f3_gates):
    g = f3_gates
    assert _verdicts(g) == {"T3_tail_rim": "FAIL", "T6_waistband_placement": "PASS", "T7_fitted_standoff": "FAIL", "T8_outer_envelope": "FAIL", "T10_silhouette_excess": "FAIL", "T10b_sample_excess": "FAIL",
                            "T11_profile_slope": "PASS", "T12_crotch_profile": "FAIL", "T13_sash_overlap": "UNMEASURED", "T14_billow_sheet_profile": "FAIL", "T15_transition_defects": "FAIL"}
    assert g["declared_zones"]["fitted_waistband"]["z_lo"] == pytest.approx(0.80) and g["T14_billow_sheet_profile"]["heights_under_lower"] >= 20      # f3 is slimmer than the sheet (the round-1 -17 mm at z 0.72)
    assert g["T12_crotch_profile"]["bridge_z_m"] < 0.5                                     # f3's legs touch/merge at the midline well below the crotch


# ---------------------------------------------------------------- T13 on the OWNED band (placement-reconciliation.md, 2026-10-24) ----------------------------------------------------------------
# The hem the earlier T13 and the hem report measured was the lower edge of B2's green swag (a catenary, lowest at the front centre); the sash component owns the level black BAND.  These fixtures fail the object error.
BAND_HEM, BAND_TOP, RIM = 0.977, 1.040, 1.012       # the placement-reconciliation recommendation, in the body landmark frame


def _sash_with(band, extras=()):
    """A sash mesh and its per-face class array: the band annulus plus other classes (tails, drape, flaps)."""
    parts = [band] + [m for _, m in extras]
    classes = ["band"] * len(band[1])
    for name, m in extras:
        classes += [name] * len(m[1])
    V, F = X.merge(*parts)
    return V, F, np.array(classes, dtype=object)


def _tail_panel(z_top=1.03, z_bottom=0.60, y=-0.15):
    """A long hanging panel at the front (a tail / banner): it reaches far below the band's hem."""
    return X.sheet(np.array([-0.04, y, z_bottom]), np.array([0.04, y, z_bottom]), np.array([0.04, y, z_top]), np.array([-0.04, y, z_top]))


def test_t13_on_the_band_passes_a_rim_hidden_under_a_level_band_and_ignores_tails():
    lm = _lm()
    t = _garment(RIM)
    band = tube(0.156, BAND_HEM, BAND_TOP, nz=10, nth=48)
    plain = TI.sash_band_overlap(*t, lm, *_sash_with(band))
    assert plain["pass"] and plain["status"] == "PASS" and plain["overlap_min_m"] == pytest.approx(RIM - BAND_HEM, abs=1e-3) and plain["sectors_rim_above_band_top"] == 0
    with_tail = TI.sash_band_overlap(*t, lm, *_sash_with(band, [("tail", _tail_panel())]))
    assert with_tail["pass"] and with_tail["overlap_min_m"] == pytest.approx(plain["overlap_min_m"], abs=1e-9)     # a 0.43 m tail does not move the hem
    assert with_tail["faces_by_other_class"] == {"tail": len(_tail_panel()[1])}


def test_t13_a_rim_standing_above_the_band_top_fails_where_the_one_sided_gate_passed():
    lm = _lm()
    f4_like = _garment(1.0656)                           # f4's rim: 25 mm above the band top 1.040
    band = tube(0.156, BAND_HEM, BAND_TOP, nz=10, nth=48)
    V, F, cls = _sash_with(band)
    assert TI.sash_overlap(*f4_like, lm, V, F)["pass"]                                    # the old T13 saw only the hem and was satisfied
    r = TI.sash_band_overlap(*f4_like, lm, V, F, cls)
    assert not r["pass"] and r["status"] == "FAIL" and r["sectors_rim_above_band_top"] == 36 and r["rim_above_band_top_max_m"] == pytest.approx(1.0656 - BAND_TOP + RIM_BELOW_BAND_TOP, abs=2e-3)


RIM_BELOW_BAND_TOP = TI.RIM_BELOW_BAND_TOP_M


def test_t13_the_owner_class_decides_the_hem_a_swag_is_not_the_band_unless_labelled_so():
    lm = _lm()
    t = _garment(RIM)
    band = tube(0.156, BAND_HEM, BAND_TOP, nz=10, nth=48)
    # B2's swag: a catenary lower edge, lowest (1.040) at the front centre, rising to 1.087 at the back (the traced range, z 1.040-1.093)
    V, F = tube(0.158, 1.0, 1.12, nz=12, nth=48)
    V = V.copy()
    th = np.arctan2(V[:, 1], V[:, 0])
    low = np.isclose(V[:, 2], 1.0)
    V[low, 2] = 1.040 + 0.047 * (1 - np.cos(th[low] + np.pi / 2)) / 2          # front (-y, th = -pi/2) is the minimum
    swag = (V, F)
    as_drape = _sash_with(band, [("drape", swag)])
    assert TI.sash_band_overlap(*t, lm, *as_drape)["pass"]                       # the band is level: the swag never enters the hem
    wrong = _sash_with(swag)                                                     # the swag labelled as the band: the swag's hem governs and the rim is no longer hidden
    r = TI.sash_band_overlap(*t, lm, *wrong)
    assert not r["pass"] and r["sectors_under_overlap"] >= 10


def test_t13_without_a_trustworthy_band_is_unmeasured_never_a_pass():
    lm = _lm()
    t = _garment(RIM)
    band = tube(0.156, BAND_HEM, BAND_TOP, nz=10, nth=48)
    V, F, cls = _sash_with(band, [("tail", _tail_panel())])
    assert TI.sash_band_overlap(*t, lm)["status"] == "UNMEASURED"                                         # no sash at all
    assert TI.sash_band_overlap(*t, lm, V, F, None)["status"] == "UNMEASURED"                             # no classes
    assert TI.sash_band_overlap(*t, lm, V, F, cls[:-3])["status"] == "UNMEASURED"                         # classes of the wrong length
    unnamed = cls.copy()
    unnamed[0] = None
    assert TI.sash_band_overlap(*t, lm, V, F, unnamed)["status"] == "UNMEASURED"                          # one face with no owner
    assert TI.sash_band_overlap(*t, lm, V, F, np.array(["tail"] * len(F), dtype=object))["status"] == "UNMEASURED"       # no band faces
    only_tail_as_band = np.array(["band" if c == "tail" else "tail" for c in cls], dtype=object)
    assert TI.sash_band_overlap(*t, lm, V, F, only_tail_as_band)["status"] == "UNMEASURED"                # a panel labelled band is not an annulus
    th = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 360
    notch = ~((th > 40) & (th < 120))[F].any(1)
    keep = notch | (cls == "tail")
    assert TI.sash_band_overlap(*t, lm, V, F[keep], cls[keep])["status"] == "UNMEASURED"                  # the band does not ring all 36 sectors


@needs_body
def test_gate_set_refuses_a_sash_without_face_classes_and_uses_the_band_when_given_them(body, control, f3_raw):
    BV, BF, parts, txy = body
    (V, F), lm = control
    rim = TI.rim_profile(V, F, min_z=lm["z_cuff"] + 0.5 * lm["leg"])
    c = np.array(rim["plan_centre"] + [0.0])
    zr = lm["z_rim_intended"]
    band = tube(0.2, zr - 0.035, zr + 0.03, nz=10, nth=48)
    band = (band[0] + c, band[1])
    tail = _tail_panel()
    sv, sf, cls = _sash_with(band, [("tail", (tail[0] + c, tail[1]))])
    no_classes = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, raw=f3_raw, exclude_xy=txy, zones=ZONES, sash=(sv, sf))
    assert no_classes["T13_sash_overlap"]["status"] == "UNMEASURED" and "face classes" in no_classes["T13_sash_overlap"]["problem"]
    with_classes = TI.gate_set(V, F, BV, BF, parts, X.Z_CUFF, raw=f3_raw, exclude_xy=txy, zones=ZONES, sash=(sv, sf), sash_face_class=cls)
    t13 = with_classes["T13_sash_overlap"]
    assert t13["hem_source"] == "band-class faces" and t13["pass"] and t13["overlap_min_m"] == pytest.approx(0.035, abs=2e-3)
