"""Detrended local residual (local dent) and flipped-normal measurements: synthetic captures only.  No real carrier is measured here."""
from __future__ import annotations

import numpy as np
import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_local_residual as R

H = W = 512
ORTHO = 0.2                                     # metres across the image height -> 0.390625 mm / pixel
PX_WORLD = ORTHO / H
PX_MM = PX_WORLD * 1000.0
YY, XX = np.mgrid[0:H, 0:W].astype(np.float64)
CX = CY = H / 2
RAD_MM = np.hypot(XX - CX, YY - CY) * PX_MM     # distance from the image centre in mm


def base(sag_mm=0.0, margin_mm=80.0):
    """Source depth: a gentle dome inside a disc of radius margin_mm; candidate = source + a smooth low-frequency sag (a production-density carrier's approximation error)."""
    inside = RAD_MM < margin_mm
    z = np.where(inside, 0.6 - 0.00001 * RAD_MM ** 2 / 1.0, np.nan)
    n = np.zeros((H, W, 3))
    n[..., 2] = 1.0
    src = {"depth": z.copy(), "normal": n.copy(), "material": np.where(inside, 0, -1)}
    sag = sag_mm * 1e-3 * np.cos(np.pi * RAD_MM / (2 * 80.0)) ** 2           # 0.5 mm bowl across 80 mm
    cand = {"depth": z + sag, "normal": n.copy(), "material": src["material"].copy()}
    return src, cand


def dent(cand, cx_mm, cy_mm, radius_mm, depth_mm):
    r = np.hypot((XX - CX) * PX_MM - cx_mm, (YY - CY) * PX_MM - cy_mm)
    w = np.where(r < radius_mm, np.cos(np.pi * r / (2 * radius_mm)) ** 2, 0.0)
    cand["depth"] = cand["depth"] + w * depth_mm * 1e-3                      # larger depth = farther from the camera = inward
    return cand


def strip(cand, y0_mm, width_mm, x0_mm, x1_mm, depth_mm, ramp_mm=2.0):
    """A thin smooth-edged deviation (the carrier missing a hair lock): flat top width_mm wide, a ramp_mm ramp on each side (slope depth/ramp, far below a layer edge), depth_mm deep, from x0 to x1."""
    yy, xx = (YY - CY) * PX_MM, (XX - CX) * PX_MM
    prof = np.clip((width_mm / 2 + ramp_mm - np.abs(yy - y0_mm)) / ramp_mm, 0.0, 1.0)
    cand["depth"] = cand["depth"] + np.where((xx >= x0_mm) & (xx <= x1_mm), prof, 0.0) * depth_mm * 1e-3
    return cand


def flip(cand, cx_mm, cy_mm, radius_mm, angle_deg=180.0):
    r = np.hypot((XX - CX) * PX_MM - cx_mm, (YY - CY) * PX_MM - cy_mm)
    m = r < radius_mm
    a = np.radians(angle_deg)
    n = cand["normal"].copy()
    n[m] = (np.sin(a), 0.0, np.cos(a))
    cand["normal"] = n
    return cand


def run(src, cand, mask=None):
    return R.measure(src, cand, PX_WORLD, 0.228896, mask)


def test_slow_sag_alone_is_removed_by_the_detrending_while_the_unmasked_statistic_sees_it():
    src, cand = base(sag_mm=0.6)
    m = run(src, cand)
    assert m["resid_inward_max_mm"] == 0.0 and m["resid_inward_component_mm2"] == 0.0
    assert FF.unmasked_deviation(src, cand, 0.228896)["unmasked_depth_dev_max_norm"] > 0.0020        # 0.6 mm / 229 mm: the whole-silhouette statistic does see the sag, i.e. it cannot isolate a dent


@pytest.mark.parametrize("radius,depth", [(6.0, 1.0), (8.0, 2.0), (6.0, 2.0)])
def test_the_declared_dent_negatives_are_visible_on_top_of_the_sag(radius, depth):
    src, cand = base(sag_mm=0.6)
    m = run(src, dent(cand, 20.0, 15.0, radius, depth))
    assert 0.6 * depth < m["resid_inward_max_mm"] <= depth + 0.05
    assert m["resid_inward_component_mm2"] > 4 * R.MIN_COMPONENT_MM2
    assert m["resid_local_mean_6mm_max_mm"] > 0.25 * depth


def test_shallower_positive_dents_stay_below_the_pixel_threshold_and_form_no_support():
    for radius, depth in ((6.0, 0.25), (8.0, 0.25), (12.0, 0.2)):
        src, cand = base(sag_mm=0.3)
        m = run(src, dent(cand, -20.0, 10.0, radius, depth))
        assert m["resid_inward_max_mm"] == 0.0 and m["resid_inward_component_mm2"] == 0.0 and m["resid_local_mean_6mm_max_mm"] == 0.0, (radius, depth, m)     # depth under the 0.343 mm pixel threshold


def test_a_dent_deeper_than_the_threshold_is_far_from_the_shallow_positive_value():
    src, a = base(sag_mm=0.6)
    _, b = base(sag_mm=0.6)
    shallow = run(src, dent(a, 0.0, 0.0, 6.0, 0.25))["resid_inward_max_mm"]
    deep = run(src, dent(b, 0.0, 0.0, 6.0, 1.0))["resid_inward_max_mm"]
    assert shallow == 0.0 and deep > 0.8


def test_a_thin_structure_error_is_not_a_dent_but_a_dent_wide_enough_is():
    src, cand = base(sag_mm=0.2)
    m = run(src, strip(cand, 25.0, 1.0, -30.0, 30.0, 1.5))              # about 4.5 mm wide above the threshold, 1.5 mm deep, 60 mm long: the carrier missing a hair lock
    assert m["resid_inward_max_mm"] == 0.0 and m["resid_inward_component_mm2"] == 0.0
    src, cand = base(sag_mm=0.2)
    m = run(src, strip(cand, 25.0, 6.0, -30.0, 30.0, 1.5))              # about 9 mm wide above the threshold: a disc of 3 mm radius fits
    assert m["resid_inward_max_mm"] > 1.0 and m["resid_inward_component_mm2"] > 200.0


def test_a_cliff_edged_deviation_is_a_structure_error_not_a_dent():
    src, cand = base(sag_mm=0.2)
    m = run(src, strip(cand, 25.0, 12.0, -30.0, 30.0, 3.0, ramp_mm=0.4))     # 12 mm wide but vertical walls (slope 7.5 mm per mm): a missing / spurious structure
    assert m["resid_inward_max_mm"] == 0.0 and m["resid_inward_component_mm2"] == 0.0
    src, cand = base(sag_mm=0.2)
    m = run(src, strip(cand, 25.0, 12.0, -30.0, 30.0, 3.0, ramp_mm=4.0))     # the same deviation with 0.75 mm per mm flanks is a dent
    assert m["resid_inward_max_mm"] > 2.0


def test_isolated_raster_noise_and_specks_below_the_minimum_area_do_not_count():
    src, cand = base(sag_mm=0.2)
    rng = np.random.default_rng(3)
    ys, xs = rng.integers(150, 360, 60), rng.integers(150, 360, 60)
    cand["depth"][ys, xs] += 1.5e-3                                    # 60 isolated pixels, 1.5 mm deep
    cand["depth"][300, 150:230] += 1.5e-3                              # a one-pixel chain
    m = run(src, cand)
    assert m["resid_inward_max_mm"] == 0.0 and m["resid_inward_component_mm2"] == 0.0


def test_a_layer_edge_displaced_by_a_pixel_or_two_is_not_a_dent():
    src, cand = base()
    layer = XX > CX + 30.0 / PX_MM                                     # a second layer 60 mm behind, to the right
    src["depth"] = np.where(layer, src["depth"] + 0.06, src["depth"])
    cand["depth"] = np.where(XX > CX + 30.0 / PX_MM - 2, cand["depth"] + 0.06, cand["depth"])    # the carrier's layer edge is two pixels off
    m = run(src, cand)
    assert m["resid_inward_max_mm"] == 0.0 and m["resid_inward_component_mm2"] == 0.0


def test_a_dent_inside_the_transition_mask_is_not_measured_and_one_outside_it_is():
    src, cand = base()
    dent(cand, 0.0, 0.0, 6.0, 2.0)
    mask = np.zeros((H, W), bool)
    mask[H // 2 - 40:H // 2 + 40, W // 2 - 40:W // 2 + 40] = True
    assert run(src, cand, mask)["resid_inward_max_mm"] == 0.0           # the guard against an oversized mask is the frozen maximum mask area, not this module
    assert run(src, cand)["resid_inward_max_mm"] > 1.5


def test_the_silhouette_edge_band_is_not_a_surface_measurement():
    src, cand = base()
    cand["depth"][RAD_MM > 80.0 - 0.8] += 3e-3                         # 0.8 mm ring at the very edge of the visible region
    assert run(src, cand)["resid_inward_max_mm"] == 0.0


def test_physical_scales_are_independent_of_the_resolution():
    out = {}
    for n in (256, 512):
        yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
        px = ORTHO / n
        r = np.hypot((xx - n / 2) * px * 1000, (yy - n / 2) * px * 1000)
        z = np.where(r < 80, 0.6, np.nan)
        nrm = np.zeros((n, n, 3))
        nrm[..., 2] = 1
        d = np.hypot((xx - n / 2) * px * 1000 - 10, (yy - n / 2) * px * 1000)
        cz = z + np.where(d < 8, np.cos(np.pi * d / 16) ** 2, 0.0) * 1.5e-3
        out[n] = R.measure({"depth": z, "normal": nrm.copy()}, {"depth": cz, "normal": nrm.copy()}, px, 0.228896)
    for k in ("resid_inward_max_mm", "resid_local_mean_8mm_max_mm", "resid_local_mean_12mm_max_mm"):
        assert out[256][k] == pytest.approx(out[512][k], rel=0.08, abs=0.03), (k, out[256][k], out[512][k])
    assert out[256]["resid_inward_component_mm2"] == pytest.approx(out[512]["resid_inward_component_mm2"], rel=0.15)


def test_a_10mm_flipped_patch_is_a_large_component_and_small_thin_or_oblique_ones_are_not():
    src, cand = base()
    m = run(src, flip(cand, 25.0, -20.0, 10.0))
    assert m["resid_flip_normal_component_mm2"] > 0.7 * np.pi * 10.0 ** 2
    src, cand = base()
    assert run(src, flip(cand, 25.0, -20.0, 1.2))["resid_flip_normal_component_mm2"] == 0.0              # 4.5 mm2 < 6 mm2 minimum
    src, cand = base()
    assert run(src, flip(cand, 25.0, -20.0, 10.0, angle_deg=60.0))["resid_flip_normal_component_mm2"] == 0.0    # 60 degrees is carrier-level disagreement, not a flip
    src, cand = base()
    assert run(src, flip(cand, 25.0, -20.0, 10.0, angle_deg=100.0))["resid_flip_normal_component_mm2"] > 0.7 * np.pi * 10.0 ** 2
    src, cand = base()
    ys, xs = np.random.default_rng(5).integers(150, 360, 80), np.random.default_rng(6).integers(150, 360, 80)
    cand["normal"][ys, xs] = (0.0, 0.0, -1.0)
    cand["normal"][320, 140:240] = (0.0, 0.0, -1.0)
    assert run(src, cand)["resid_flip_normal_component_mm2"] == 0.0                                      # isolated pixels / a one-pixel chain
    src, cand = base()
    yy, xx = (YY - CY) * PX_MM, (XX - CX) * PX_MM
    m4 = (np.abs(yy - 30.0) <= 2.0) & (np.abs(xx) <= 40.0)                                               # a 4 mm wide, 80 mm long flipped strip: an edge, not a patch
    cand["normal"][m4] = (0.0, 0.0, -1.0)
    assert run(src, cand)["resid_flip_normal_component_mm2"] == 0.0


def test_no_valid_pixel_is_the_worst_value_and_a_bad_pixel_size_is_refused():
    src, cand = base()
    cand["depth"][:] = np.nan
    assert set(run(src, cand).values()) == {R.UNMATCHED}
    with pytest.raises(ValueError):
        R.measure(src, cand, 0.0, 0.228896)


def test_disc_opening_equals_the_brute_force_definition():
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[:80, :90]
    m = ((yy - 30) ** 2 + (xx - 30) ** 2 <= 100) | ((yy - 60) ** 2 + (xx - 65) ** 2 <= 30)
    m[5, 5] = True
    m[50, 5:40] = True
    m[:, 70:73] = True
    m |= rng.random((80, 90)) > 0.97

    def brute(a, r):
        h, w = a.shape
        offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if dy * dy + dx * dx <= r * r]
        p = np.pad(a, r)
        e = np.ones_like(a)
        for dy, dx in offs:
            e &= p[r + dy:r + dy + h, r + dx:r + dx + w]
        pe = np.pad(e, r)
        o = np.zeros_like(a)
        for dy, dx in offs:
            o |= pe[r + dy:r + dy + h, r + dx:r + dx + w]
        return o & a
    for r in (1, 2, 3, 5, 8):
        assert (brute(m, r) == R.disc_open(m, r)).all(), r
    assert not R.disc_open(m, 4)[5, 5] and not R.disc_open(m, 4)[50, 10] and R.disc_open(m, 4)[30, 30]


def test_the_declaration_names_exactly_the_reported_metrics():
    d = R.declaration()
    src, cand = base()
    assert tuple(d["metrics"]) == R.METRICS and set(run(src, cand)) == set(R.METRICS)
    assert d["scales_mm"] == [6.0, 8.0, 12.0] and d["min_component_mm2"] == 4.0 and d["flip_angle_deg"] == 75.0 and d["open_radius_mm"] == 3.0 and d["step_band_mm"] == 3.0 and d["resid_slope"] == 1.5


def test_the_committed_phase4_declaration_matches_the_code():
    import json
    from pathlib import Path

    from tools import relay_fidelity_carrier_control as K
    from tools import relay_fidelity_phase4 as P4
    root = Path(__file__).resolve().parents[3]
    d = json.loads((root / "docs/afgen/relay-false-green/phase4/PHASE4-DECLARATION.json").read_text("utf-8"))
    code = P4.declaration()
    assert d["local_residual"] == code["local_residual"] and d["local_residual_sha256"] == code["local_residual_sha256"]
    assert d["dent_negatives_residual_keys"] == code["dent_negatives_residual_keys"] and d["diagnostic_replacements"] == code["diagnostic_replacements"]
    assert d["control_set_sha256"] == K.control_set_sha256()
    for cid in ("N22_dent_small_outside_mask", "N27_dent_forehead_8mm_2mm", "N29_dent_mouth_corner_6mm_2mm"):
        assert "resid_inward_max_mm" in d["dent_negatives_residual_keys"][cid]
    assert d["n31_flip_keys"] == ["resid_flip_normal_component_mm2"]
    assert all(v == [] for v in d["shallow_positive_residual_keys_if_they_were_negatives"].values())      # a shallow positive would violate nothing


def test_view_metrics_wiring_requires_the_pixel_size_and_reports_all_six_keys():
    src, cand = base(sag_mm=0.3)
    dent(cand, 0.0, 0.0, 6.0, 1.0)
    src["material"] = np.where(np.isnan(src["depth"]), -1, 0).astype(np.int32)
    cand["material"] = src["material"].copy()
    without = FF.view_metrics(src, cand, 0.228896)
    assert not set(R.METRICS) & set(without)                            # an older caller gets no residual keys (the reader fails closed on a contract that names them)
    withpx = FF.view_metrics(src, cand, 0.228896, px_world=PX_WORLD)
    assert set(R.METRICS) <= set(withpx) and withpx["resid_inward_max_mm"] > 0.8
    assert set(R.METRICS) <= set(FF.VIEW_METRICS)
