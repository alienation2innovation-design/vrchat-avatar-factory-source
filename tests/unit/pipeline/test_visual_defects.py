"""The defects Gary SEES, as failing fixtures (2026-10-24).  f4 (e373b63d) passed T11 because its range stopped at z 0.80 and it measured excess over a reference; these measure the garment's own outline over the whole transition
to the rim, in both slope signs.  Every test is a negative fixture except the controls that prove an intended harem balloon is NOT a defect (the fix is never 'make it skinny').  Real-candidate tests skip when the saved bytes are
absent or their sha256 differs; they never pass without them."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline import trousers_fixtures as X
from tools.phase import trousers_instruments as TI
from tools.phase import visual_defects as VD
from tests.unit.pipeline.test_s6_hybrid import tube

SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
F4 = ("pieces-f4", "e373b63d411e9969a2d7bf867e6b5f28a8766351c9bb6144e40781be598ce8b0")
F3 = ("pieces-f3", "ef043554be6fdd5c3edfa9536ed4d5557c3cd0621251c4a4b62e91ffe1c3577d")
D = ("pieces-f2", "6737d9169bb638c3644d3b59c23232e37bc58c2f1827b8c17789558d374e19ce")
RIM = 1.0656


def _revolve(radius_of_z, z0=0.55, z1=RIM, nz=120, nth=48, tail=0.0):
    """A closed-outline garment of revolution with the half-extent radius_of_z(z) (m)."""
    V, F = tube(1.0, z0, z1, nz=nz, nth=nth)
    V = V.copy()
    V[:, 0] *= np.array([radius_of_z(z) for z in V[:, 2]])
    V[:, 1] *= np.array([radius_of_z(z) for z in V[:, 2]])
    return V, F


def _balloon(z):
    """An intended harem silhouette: widest at the hip (0.25 m at z 0.62), easing to 0.14 at the rim by a smooth cosine, max slope about 0.4."""
    t = np.clip((z - 0.62) / (RIM - 0.62), 0.0, 1.0)
    return 0.14 + 0.11 * (0.5 * (1 + np.cos(np.pi * t))) if z >= 0.62 else 0.25 - 0.20 * (0.62 - z) ** 2


def _cinch(z):
    """The f4 defect: the same balloon with an abrupt 24 mm narrowing between z 0.80 and 0.815."""
    return _balloon(z) - (0.024 * np.clip((z - 0.80) / 0.015, 0.0, 1.0) if z < 0.85 else 0.024)


def _check(fn, **kw):
    V, F = _revolve(fn, **kw)
    return VD.transition_defects(V, F, RIM)


def test_an_intended_balloon_is_not_a_defect_and_is_not_skinny():
    r = _check(_balloon)
    assert r["pass"] and r["status"] == "PASS" and r["max_abs_slope"] < 0.6 and r["shelf_heights"] == 0 and r["pinches"] == 0 and r["ledges"] == 0
    assert max(_balloon(z) for z in np.arange(0.55, RIM, 0.01)) > 0.24                # the control really is voluminous


def test_an_abrupt_cinch_fails_in_the_correct_direction_and_height():
    r = _check(_cinch)
    assert not r["pass"] and r["status"] == "FAIL" and r["shelf_heights"] >= 2
    assert r["worst_signed_slope"] < -1.0 and 0.79 <= r["worst_z"] <= 0.82                 # narrowing, at the f4 shelf height
    assert r["per_direction"]["L"]["heights_over_limit"] >= 1 and r["per_direction"]["F"]["heights_over_limit"] >= 1


def test_an_abrupt_ledge_out_fails_the_same_gate_in_the_opposite_sign():
    ledge = lambda z: _balloon(z) + (0.03 * np.clip((z - 0.80) / 0.012, 0.0, 1.0) if z < 0.9 else 0.03)
    r = _check(ledge)
    assert not r["pass"] and r["worst_signed_slope"] > 1.0


def test_an_hourglass_pinch_and_a_hoop_ledge_are_reported_as_a_pinch_and_a_ledge():
    pinch = lambda z: _balloon(z) - 0.050 * np.exp(-((z - 0.90) / 0.04) ** 2)
    r = _check(pinch)
    assert r["pinches"] >= 1 and not r["pass"]
    hoop = lambda z: _balloon(z) + 0.030 * np.exp(-((z - 0.90) / 0.04) ** 2)
    r2 = _check(hoop)
    assert r2["ledges"] >= 1 and not r2["pass"]


def test_a_uniformly_skinny_garment_passes_the_shelf_gate_so_volume_needs_its_own_gate():
    skinny = lambda z: 0.135
    r = _check(skinny)
    assert r["pass"]            # no shelf, no pinch: the shelf family does not reward or punish volume; T14 (the sheet profile) fails a garment under the sheet's lower bound


def test_an_unsectioned_height_inside_the_range_is_unmeasured_not_a_pass():
    V, F = _revolve(_balloon)
    keep = ~((V[F][:, :, 2] > 0.80) & (V[F][:, :, 2] < 0.86)).any(1)                       # remove a band of faces: the outline has a hole in its height range
    r = VD.transition_defects(V, F[keep], RIM)
    assert r["status"] == "UNMEASURED" and r["pass"] is False and r["unsectioned_heights"]


def _load(which):
    d, sha = which
    p = SHIP / d / "trousers.npz"
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        pytest.skip("saved candidate %s absent or its bytes differ from %s" % (d, sha[:8]))
    z = np.load(p)
    return z["V"], z["F"]


needs_body = pytest.mark.skipif(not X.real_available(), reason="the Lord Z body (C:/s/z1/lod-z2.npz, C:/s/y1/lod-r4.npz) is absent")


@pytest.fixture(scope="module")
def real_body():
    BV, BF, parts, txy = X.load_body()
    keep = np.zeros(len(BV), bool)
    for n in TI.KEEP_PARTS:
        keep |= parts[n]
    return BV, BF, parts, txy, keep


def _gate(real_body, V, F):
    BV, BF, parts, txy, keep = real_body
    return VD.transition_defects(V, F, TI.rim_profile(V, F, min_z=0.5)["z_min"], exclude_xy=txy, body=(BV, BF, keep))


@needs_body
def test_the_reference_consistent_intended_shape_passes_and_the_old_stepped_control_does_not(real_body):
    BV, BF, parts, txy, keep = real_body
    lm = TI.landmarks(BV, parts, X.Z_CUFF)
    smooth = _gate(real_body, *X.smooth_sheet_following_shell(BV, BF, parts, lm, 0.70, 0.95))
    assert smooth["pass"] and smooth["max_abs_slope"] < 0.9 and smooth["per_direction"]["L"]["max_abs_slope"] < 0.5          # the billow narrows into the waist over 0.25 m: intended volume, not a defect
    stepped = _gate(real_body, *X.sheet_following_shell(BV, BF, parts, lm, 0.78, lm["z_rim_intended"], off_m=0.0030))
    assert not stepped["pass"] and stepped["per_direction"]["L"]["worst_signed_slope"] < -1.5                                 # the earlier positive control stepped 1.7 mm/mm at z 0.775 and no gate looked


@needs_body
def test_a_hugging_body_offset_shell_passes_the_shelf_gate_and_is_refused_by_the_sheet_profile_for_missing_volume(real_body):
    BV, BF, parts, txy, keep = real_body
    lm = TI.landmarks(BV, parts, X.Z_CUFF)
    V, F = X.offset_shell(BV, BF, parts, 0.0038, z1=1.0656)
    assert _gate(real_body, V, F)["pass"]                                    # 'fix the bulge by making it skinny' does not trip the shelf family ...
    t14 = TI.billow_sheet_profile(V, F, BV, BF, parts, lm, TI.explicit_zones(0.78, "fixture"))
    assert not t14["pass"] and t14["heights_under_lower"] > 0                # ... the sheet profile refuses it: the intended harem volume is missing


@needs_body
def test_f4_is_refused_for_the_visible_hip_shelf_on_both_flanks_at_its_real_height(real_body):
    V, F = _load(F4)
    r = _gate(real_body, V, F)
    assert not r["pass"] and r["status"] == "FAIL"
    for side in ("L", "R"):
        d = r["per_direction"][side]
        assert d["worst_signed_slope"] < -1.5 and 0.795 <= d["worst_z"] <= 0.82, (side, d)             # the documented 218.6 -> 194.5 mm cinch at z 0.795-0.815
        assert d["ledges"] and 0.795 <= d["ledges"][0][0] <= 0.81 and d["ledges"][0][1] >= 12.0         # and the ledge it leaves above the hip: an outward bulge past the anatomy
    assert r["max_abs_slope"] > 1.8                                                                      # the T11 reading was -1.87; the whole-transition gate sees it too


@needs_body
def test_f3_and_the_rejected_d_are_refused_for_their_own_defects(real_body):
    for which in (F3, D):
        V, F = _load(which)
        assert not _gate(real_body, V, F)["pass"], which


def test_the_shelf_gate_range_comes_from_the_garments_rim_not_from_a_writer_parameter():
    V, F = _revolve(_cinch, z0=0.30)                                                                     # a real garment's lower loops (cuffs) sit below the waist rim
    low = VD.transition_defects(V, F, 0.80)                                                              # a rim claimed at 0.80 would hide the shelf: the caller must pass the rim it MEASURED
    real = VD.transition_defects(V, F, TI.rim_profile(V, F, min_z=0.5)["z_min"])
    assert low["pass"] and not real["pass"]
    assert real["z_range"][1] == pytest.approx(RIM - 0.005 - 0.0, abs=0.006)


@needs_body
@pytest.mark.parametrize("sz,sxy,step_is_defect", [(0.92, 1.0, False), (1.08, 1.0, True), (1.0, 0.90, True), (1.0, 1.10, False), (0.95, 1.08, True)])
def test_synthetic_body_variants_of_lord_z_the_intended_shape_passes_and_the_stepped_one_fails(real_body, sz, sxy, step_is_defect):
    """R5: proportion cases are synthetic variants of Lord Z's own body (scaled height / girth), zero credits.  The shelf family is frame-relative, so the verdict must not depend on the body's size."""
    BV, BF, parts, txy, keep = real_body
    BV2 = BV.copy()
    BV2[:, 2] *= sz
    BV2[:, :2] *= sxy
    txy2 = txy * sxy
    lm = TI.landmarks(BV2, parts, X.Z_CUFF * sz)
    z0, z1 = 0.70 * sz, 0.95 * sz
    V, F = X.smooth_sheet_following_shell(BV2, BF, parts, lm, z0, z1, z1=lm["z_rim_intended"])
    ok = VD.transition_defects(V, F, TI.rim_profile(V, F, min_z=0.5 * sz)["z_min"], exclude_xy=txy2, body=(BV2, BF, keep), z_lo=0.55 * sz, ledge_z_lo=0.80 * sz)
    assert ok["pass"], (sz, sxy, ok["max_abs_slope"], ok["worst_direction"], ok["worst_z"])
    V2, F2 = X.sheet_following_shell(BV2, BF, parts, lm, 0.78 * sz, lm["z_rim_intended"], off_m=0.0030)
    bad = VD.transition_defects(V2, F2, TI.rim_profile(V2, F2, min_z=0.5 * sz)["z_min"], exclude_xy=txy2, body=(BV2, BF, keep), z_lo=0.55 * sz, ledge_z_lo=0.80 * sz)
    # the intended shape passes on every body; the stepped control is a visible shelf only where the sheet-to-body gap is large enough to make one (a narrower sheet on a shorter leg, or a fuller body, closes the gap
    # to a few mm and the 'step' is then within the slope bound: the gate says so honestly instead of failing a harmless shape)
    assert (not bad["pass"]) == step_is_defect, (sz, sxy, bad["max_abs_slope"])
