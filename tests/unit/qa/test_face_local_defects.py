"""Local-defect gate (factory/qa/face_local_defects.py).  Synthetic cheek-patch world (local_defect_fixtures) rendered by the REAL face_fidelity rasteriser, plus one real-source test
(calibration controls N11 / N12 on the approved Meshy GLB) that SKIPS cleanly when the main-checkout source is absent.  Nothing here is Relay evidence: limits are calibrated from the
DECLARED controls below and never from the thing they judge."""
from __future__ import annotations

import copy
import json
import math
import types
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_appearance as APP
from factory.qa import face_fidelity as FF
from factory.qa import face_local_defects as LD
from tests.unit.qa import local_defect_fixtures as W

SPEC = LD.DEFAULT_SPEC
CHEEK = (0.03, -0.03)
MASK_C = (-0.04, 0.04)
MASK = W.disk(*W.px_of(*MASK_C), 40)
BASE_TILE = LD.tile_px(SPEC, W.RES, W.RES)
PX2 = W.PX_MM ** 2                                                  # mm^2 per pixel


def _px(area_mm2):
    return area_mm2 / PX2


# ------------------------------------------------------------------ shared world
@pytest.fixture(scope="module")
def world():
    P0 = W.base_positions()
    src = W.render(P0)
    return types.SimpleNamespace(P0=P0, src=src, albedo=W.skin(src["uv"], src["cov"]))


def measure(world, cand=None, *, mask=MASK, albedo_c=None, spec=SPEC, mutate=None):
    cand = world.src if cand is None else cand
    L = W.layers(world.src, cand, mask, albedo_s=world.albedo, albedo_c=albedo_c)
    if mutate:
        mutate(L)
    return LD.measure_camera(L, spec, W.LENGTH_SCALE)


def hot_candidate(world, hot):
    """A candidate render with huge errors at the boolean image `hot` on every layer (depth, normal, albedo)."""
    c = copy.deepcopy(world.src)
    c["depth"][hot] += 0.5
    c["normal"][hot] = -c["normal"][hot]
    a = world.albedo.copy()
    a[hot, :3] = 1.0
    return c, a


# ------------------------------------------------------------------ the declared controls (all of them built BEFORE any measurement; `violates` comes from footprints)
def _controls(world):
    P0, src = world.P0, world.src
    reg30 = W.disk(*W.px_of(*CHEEK), 30)
    mask_reg = W.disk(*W.px_of(*MASK_C), 30)
    out = []

    def add(pol, cid, numbers, violates=None):
        d = {"id": cid, "origin": "declared_control", "measurements": LD.worst_over_cameras({"cameras": {"cheek": numbers}}, SPEC)}
        if violates is not None:
            d["violates"] = violates
        out.append((pol, d))

    def dv(layers, fp, detail=None, components=True):
        return LD.declare_violates(layers, fp, BASE_TILE, SPEC, detail=detail, components=components)

    add("positive", "P01_identity", measure(world))
    add("positive", "P02_one_ulp_vertices", measure(world, W.render(W.one_ulp(P0))))
    add("positive", "P03_camera_jitter_0p1px", measure(world, W.render(P0, W.jitter_camera(W.CAMERA, 0.1))))
    add("positive", "P04_camera_jitter_0p25px", measure(world, W.render(P0, W.jitter_camera(W.CAMERA, 0.25))))
    hot = W.hot_pixels(src["cov"].shape, 40, cluster2=8)
    hc, ha = hot_candidate(world, hot & ~MASK)
    add("positive", "P05_scattered_hot_pixels_and_2x2", measure(world, hc, albedo_c=ha))
    add("positive", "P06_permitted_dent_in_mask", measure(world, W.render(W.dent(P0, MASK_C, 8.0, 1.5))))
    add("positive", "P07_permitted_blur_in_mask", measure(world, albedo_c=W.blur_patch(world.albedo, mask_reg, 4)))
    add("negative", "N11_dent_6mm_1mm", measure(world, W.render(W.dent(P0, CHEEK, 6.0, 1.0))), dv(("depth", "normal"), _px(math.pi * 36)))
    add("negative", "N12_dent_18mm_2mm", measure(world, W.render(W.dent(P0, CHEEK, 18.0, 2.0))), dv(("depth", "normal"), _px(math.pi * 324)))
    add("negative", "N21_seam_ridge_3x50mm", measure(world, W.render(W.band_step(P0, -0.05, 1.5, 1.0, (0.0, 0.05)))), dv(("depth", "normal"), _px(3.0 * 50.0)))
    add("negative", "N22_blur_patch", measure(world, albedo_c=W.blur_patch(world.albedo, reg30, 4)), dv(("albedo",), math.pi * 900, "loss", components=False))
    add("negative", "N23_uv_shift_patch", measure(world, albedo_c=W.uv_shift_patch(src, reg30, 3.0)), dv(("albedo",), math.pi * 900))
    noisy = world.albedo.copy()
    rng = np.random.default_rng(11)
    noisy[reg30, :3] = np.clip(noisy[reg30, :3] + rng.normal(0, 0.06, (int(reg30.sum()), 3)), 0, 1)
    add("negative", "N24_texture_noise_patch", measure(world, albedo_c=noisy), dv(("albedo",), math.pi * 900, "gain"))
    add("negative", "N25_bake_miss_3pct_black", measure(world, albedo_c=W.black_blocks(world.albedo, 0.03)), dv(("albedo",), 64))
    bump = W.base_positions()
    sel = (bump[:, 0] > 0.098) & (np.abs(bump[:, 1]) < 0.04)
    bump[sel, 0] += 0.008
    add("negative", "N26_silhouette_bump", measure(world, W.render(bump)), dv(("coverage",), _px(8.0 * 80.0)))
    return out


@pytest.fixture(scope="module")
def controls(world):
    return _controls(world)


@pytest.fixture(scope="module")
def calibrated(controls):
    cal = LD.calibrate({"positive": [c for p, c in controls if p == "positive"], "negative": [c for p, c in controls if p == "negative"]})
    return cal


@pytest.fixture(scope="module")
def thr(calibrated):
    return calibrated["proposed"]


def fails(world, thr, cand=None, **kw):
    return LD.threshold_failures({"cameras": {"cheek": measure(world, cand, **kw)}}, thr)


# ================================================================== calibration
def test_calibration_has_no_inseparable_key_and_judges_every_control(controls, calibrated):
    assert calibrated["inseparable"] == {}, calibrated["inseparable"]
    assert LD.threshold_problems(calibrated["proposed"]) == []
    for pol, c in controls:
        nums = {"cameras": {"cheek": {**c["measurements"]}}}
        f = LD.threshold_failures(nums, calibrated["proposed"])
        assert (not f) if pol == "positive" else f, (c["id"], f[:3])


def test_calibration_refuses_a_non_declared_origin(controls):
    pos = [copy.deepcopy(c) for p, c in controls if p == "positive"]
    neg = [copy.deepcopy(c) for p, c in controls if p == "negative"]
    neg[0]["origin"] = "measured_candidate"
    with pytest.raises(FF.FidelityRefused, match="declared control"):
        LD.calibrate({"positive": pos, "negative": neg})


def test_calibration_midpoint_rule_and_inseparable(controls):
    pos = [{"id": "p", "origin": "declared_control", "measurements": {"depth_tile_mean_x1": 0.002}}]
    neg = [{"id": "n", "origin": "declared_control", "measurements": {"depth_tile_mean_x1": 0.006}, "violates": ["depth_tile_mean_x1"]}]
    cal = LD.calibrate({"positive": pos, "negative": neg})
    assert cal["proposed"]["max"]["depth_tile_mean_x1"] == pytest.approx(0.004)
    assert "depth_tile_mean_x2" in cal["inseparable"] and cal["proposed"]["max"]["depth_tile_mean_x2"] is None
    neg[0]["measurements"]["depth_tile_mean_x1"] = 0.001                          # negative below the positive: inseparable, never loosened
    cal = LD.calibrate({"positive": pos, "negative": neg})
    assert cal["proposed"]["max"]["depth_tile_mean_x1"] is None and "inseparable" in cal["inseparable"]["depth_tile_mean_x1"]
    assert LD.threshold_problems(cal["proposed"])                                  # a null limit is UNMEASURED, never a pass
    neg[0]["violates"] = []
    assert "no negative control declares it violated" in LD.calibrate({"positive": pos, "negative": neg})["inseparable"]["depth_tile_mean_x1"]


def test_declared_violations_come_from_the_footprint_not_a_measurement():
    small = LD.declare_violates(("depth",), 100, 12, SPEC)
    big = LD.declare_violates(("depth",), 5000, 12, SPEC)
    assert "depth_tile_mean_x1" in small and "depth_tile_mean_x2" not in small and "depth_tile_mean_x4" not in small
    assert {"depth_tile_mean_x1", "depth_tile_mean_x2", "depth_tile_mean_x4"} <= set(big)
    assert LD.declare_violates(("depth",), 10, 12, SPEC) == ["depth_tile_mean_x1"][:0]      # below the minimum component and half a tile: declares nothing
    assert any(k.startswith("albedo_detail_ratio_tile_min") for k in LD.declare_violates(("albedo",), 5000, 12, SPEC, detail="loss"))
    assert not any("component" in k for k in LD.declare_violates(("albedo",), 5000, 12, SPEC, detail="loss", components=False))


def test_calibrate_report(controls, calibrated):
    """Prints the numbers each control measured (worst camera) and the proposed limits: this is the evidence quoted in LOCAL-DEFECT-GATE.md."""
    keys = ["depth_tile_mean_x1", "depth_largest_component_fraction", "normal_tile_mean_x1", "normal_defect_area_fraction", "albedo_tile_mean_x1", "albedo_defect_area_fraction",
            "albedo_detail_ratio_tile_min_x1", "albedo_detail_ratio_tile_max_x1", "coverage_largest_component_fraction"]
    print("\nPROPOSED (synthetic world, 512 px, base tile 12):", {k: calibrated["proposed"]["max"].get(k, calibrated["proposed"]["min"].get(k)) for k in keys})
    for pol, c in controls:
        print(f"  {pol[:3]} {c['id']:36s}", {k: round(c["measurements"][k], 5) for k in keys})
    assert all(c["measurements"] for _, c in controls)


# ================================================================== the intended failures
def test_n11_class_dent_fails_on_depth_and_normal_tiles_and_components(world, thr):
    cand = W.render(W.dent(world.P0, (0.05, 0.02), 6.0, 1.0))                     # an N11-class dent at another cheek position, NOT the calibration control
    m = measure(world, cand)
    f = LD.threshold_failures({"cameras": {"cheek": m}}, thr)
    failing = sorted({p.split(" local defect ")[1].split(" ")[0] for p in f})
    assert any(k.startswith("depth_") for k in failing) and any(k.startswith("normal_") for k in failing), failing
    assert not any(k.startswith(("albedo_", "coverage_")) for k in failing), failing           # fails for the intended reason: geometry layers only
    print("N11-class dent fails on", failing, {k: m[k] for k in ("depth_tile_mean_x1", "depth_largest_component_fraction", "normal_tile_mean_x1", "normal_largest_component_fraction")})


def test_n11_class_dent_is_invisible_to_the_global_percentiles(world):
    """The reason the local gate exists: the dent's footprint is far below 1 % of the joint pixels, so p95 depth and p99 normal do not move."""
    cand = W.render(W.dent(world.P0, CHEEK, 6.0, 1.0))
    joint = world.src["cov"] & cand["cov"]
    dd = np.abs(cand["depth"][joint].astype(float) - world.src["depth"][joint]) / W.LENGTH_SCALE
    an = FF._angle_deg(cand["normal"][joint].astype(float), world.src["normal"][joint].astype(float))
    changed = float(((dd > 1e-4) | (an > 0.1)).mean())
    assert changed < 0.02 and np.percentile(dd, 95) == 0.0 and np.percentile(an, 99) < 0.1


def test_n12_larger_dent_fails(world, thr):
    f = fails(world, thr, W.render(W.dent(world.P0, CHEEK, 18.0, 2.0)))
    assert any("depth_largest_component_fraction" in p for p in f) and any("normal_tile_mean_x4" in p for p in f)


def test_held_out_dent_between_n11_and_n12_fails(world, thr):
    assert fails(world, thr, W.render(W.dent(world.P0, (-0.06, -0.06), 9.0, 1.3)))


def test_single_hot_pixel_passes_even_when_enormous(world, thr):
    hot = np.zeros(world.src["cov"].shape, bool)
    hot[300, 200] = True
    c, a = hot_candidate(world, hot)
    c["depth"][hot] += 1.0e6
    assert fails(world, thr, c, albedo_c=a) == []


def test_scattered_harmless_noise_cluster_passes(world, thr):
    hot = W.hot_pixels(world.src["cov"].shape, 40, seed=21, cluster2=8)       # the declared noise density of control P05, other positions
    c, a = hot_candidate(world, hot & ~MASK)
    assert fails(world, thr, c, albedo_c=a) == []
    for cam in (W.jitter_camera(W.CAMERA, 0.15, (-1.0, 0.7)), W.jitter_camera(W.CAMERA, 0.2, (0.3, 1.0))):
        assert fails(world, thr, W.render(world.P0, cam)) == []
    assert fails(world, thr, W.render(W.one_ulp(W.one_ulp(world.P0)))) == []


def test_permitted_change_fully_inside_the_mask_passes(world, thr):
    assert fails(world, thr, W.render(W.dent(world.P0, MASK_C, 9.0, 2.0))) == []
    assert fails(world, thr, albedo_c=W.blur_patch(world.albedo, W.disk(*W.px_of(*MASK_C), 33), 4)) == []


def test_in_mask_change_plus_a_dent_outside_it_fails(world, thr):
    P = W.dent(W.dent(world.P0, MASK_C, 9.0, 2.0), (0.05, 0.02), 6.0, 1.0)
    f = fails(world, thr, W.render(P))
    assert f and not any("albedo_" in p for p in f)


def test_blurred_patch_fails_on_the_albedo_and_detail_layer(world, thr):
    m = measure(world, albedo_c=W.blur_patch(world.albedo, W.disk(*W.px_of(-0.03, -0.06), 26), 4))        # a different spot than the calibration control, smaller
    f = LD.threshold_failures({"cameras": {"cheek": m}}, thr)
    failing = {p.split(" local defect ")[1].split(" ")[0] for p in f}
    assert "albedo_detail_ratio_tile_min_x1" in failing and "albedo_tile_mean_x1" in failing, failing
    assert not any(k.startswith(("depth_", "normal_")) for k in failing)
    print("blurred patch:", {k: m[k] for k in ("albedo_tile_mean_x1", "albedo_detail_ratio_tile_min_x1")})


def test_small_uv_shift_confined_to_a_patch_fails(world, thr):
    m = measure(world, albedo_c=W.uv_shift_patch(world.src, W.disk(*W.px_of(-0.05, -0.02), 24), 2.0))
    f = LD.threshold_failures({"cameras": {"cheek": m}}, thr)
    assert any("albedo_tile_mean_x1" in p or "albedo_defect_area_fraction" in p for p in f), f
    print("uv shift patch:", {k: m[k] for k in ("albedo_tile_mean_x1", "albedo_defect_area_fraction")})


def test_seam_discontinuity_outside_the_mask_fails_and_inside_passes(world, thr):
    outside = W.render(W.band_step(world.P0, -0.07, 1.2, 1.0, (-0.02, 0.05)))
    assert any(p for p in fails(world, thr, outside) if "depth_" in p or "normal_" in p)
    inside = W.render(W.band_step(world.P0, MASK_C[1], 1.0, 1.0, (MASK_C[0] - 0.008, MASK_C[0] + 0.008)))
    assert fails(world, thr, inside) == []


def test_bake_miss_concealed_by_a_global_average_fails(world, thr):
    """Roughly 2 % of the covered pixels are black.  The global mean error and the global p95 both stay under limits of the size the appearance gate uses; the local gate fails."""
    al = W.black_blocks(world.albedo, 0.022, block=8, seed=5)
    cand = world.src
    valid = world.src["cov"] & ~MASK
    d = APP._err(world.albedo[valid], al[valid])
    glob = {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "bad": float((d > APP.BAD_ERR).mean())}
    assert glob["mean"] < 0.02 and glob["p95"] < 0.06, glob                         # the appearance_fixtures-style global limits both pass
    f = fails(world, thr, cand, albedo_c=al)
    assert any("albedo_defect_area_fraction" in p or "albedo_tile_mean_x1" in p for p in f), f
    print("bake miss:", glob, "local:", {k: measure(world, cand, albedo_c=al)[k] for k in ("albedo_tile_mean_x1", "albedo_defect_area_fraction")})


def test_silhouette_difference_is_a_coverage_defect(world, thr):
    P = W.base_positions()
    sel = (P[:, 0] > 0.098) & (np.abs(P[:, 1]) < 0.04)
    P[sel, 0] += 0.008
    m = measure(world, W.render(P))
    assert m["coverage_largest_component_fraction"] > 0
    assert any("coverage_" in p for p in LD.threshold_failures({"cameras": {"cheek": m}}, thr))


# ================================================================== masks, visibility, determinism, boundaries
def test_pixels_inside_the_mask_never_contribute(world):
    base = measure(world)

    def wreck(L):
        L["depth_c"] = L["depth_c"].copy()
        L["depth_c"][MASK] += 3.0
        L["normal_c"] = L["normal_c"].copy()
        L["normal_c"][MASK] = -L["normal_c"][MASK]
        L["albedo_c"] = L["albedo_c"].copy()
        L["albedo_c"][MASK, :3] = 0.0
    assert measure(world, mutate=wreck) == base


def test_dent_straddling_the_mask_edge_counts_only_its_outside_part(world):
    edge = (MASK_C[0] + 0.0215, MASK_C[1])                                          # a dent centred ON the mask boundary
    m = measure(world, W.render(W.dent(world.P0, edge, 7.0, 1.5)))
    assert m["normal_largest_component_fraction"] > 0 and m["depth_tile_mean_x1"] > 0
    full = measure(world, W.render(W.dent(world.P0, edge, 7.0, 1.5)), mask=np.zeros_like(MASK))
    assert full["normal_defect_area_fraction"] > m["normal_defect_area_fraction"]


def test_same_visible_mask_candidate_only_pixels_do_not_enter_geometry_layers(world):
    cand = copy.deepcopy(world.src)
    hole = W.disk(300, 300, 20)
    cand["cov"] = cand["cov"] & ~hole
    cand["depth"] = np.where(cand["cov"], cand["depth"], np.nan)
    m = measure(world, cand)
    assert m["coverage_largest_component_fraction"] > 0 and m["depth_defect_area_fraction"] == 0


def test_measurement_is_deterministic_and_independent_of_memory_layout(world):
    a = measure(world, W.render(W.dent(world.P0, CHEEK, 6.0, 1.0)))
    b = measure(world, W.render(W.dent(world.P0, CHEEK, 6.0, 1.0)))
    assert a == b

    def fortran(L):
        for k in ("depth_c", "normal_c", "albedo_c"):
            L[k] = np.asfortranarray(L[k])
    assert measure(world, W.render(W.dent(world.P0, CHEEK, 6.0, 1.0)), mutate=fortran) == a


def _square(L, y, x, h, w, delta):
    L["depth_c"] = L["depth_c"].copy()
    L["depth_c"][y:y + h, x:x + w] += delta * W.LENGTH_SCALE


def test_tile_alignment_is_anchored_and_the_offset_grid_catches_straddlers(world):
    e = 0.003
    only_a = dict(copy.deepcopy(SPEC), tile_grid_offsets=[0.0])
    both = copy.deepcopy(SPEC)
    t = BASE_TILE
    # candidate region well away from the mask / patch boundary; a t x t block aligned to the origin grid vs shifted by t/2 in both axes
    aligned = measure(world, mutate=lambda L: _square(L, 24 * t // 12 * 12 + 120, 120, t, t, e), spec=only_a)
    shifted = measure(world, mutate=lambda L: _square(L, 120 + t // 2, 120 + t // 2, t, t, e), spec=only_a)
    shifted_both = measure(world, mutate=lambda L: _square(L, 120 + t // 2, 120 + t // 2, t, t, e), spec=both)
    assert 120 % t == 0
    assert aligned["depth_tile_mean_x1"] == pytest.approx(e * (t * t - 4) / (t * t), rel=1e-4)     # median3 removes the four corner pixels
    assert shifted["depth_tile_mean_x1"] < 0.6 * aligned["depth_tile_mean_x1"]                       # straddles four tiles of the origin grid
    assert shifted_both["depth_tile_mean_x1"] == pytest.approx(aligned["depth_tile_mean_x1"], rel=1e-4)


def test_tile_size_is_declared_per_camera_resolution():
    assert [LD.tile_px(SPEC, n, n) for n in (128, 256, 511, 512, 1024, 2048, 4096)] == [4, 8, 8, 12, 16, 32, 32]
    assert LD.tile_px(SPEC, 2048, 300) == 8
    assert LD.min_component_px(SPEC, 1024, 1024) == 32 and LD.min_component_px(SPEC, 512, 512) == 18


@pytest.mark.parametrize("h,w,counted", [(3, 6, True), (6, 3, True), (1, 18, True), (1, 17, False), (4, 4, False), (4, 5, True)])
def test_minimum_component_area_boundary(world, h, w, counted):
    """min_component_px at 512 px is 18.  Boundary tested without the median (despeckle none) so the area is exact; 4-connected rectangles of 16, 17, 18, 20 pixels."""
    spec = dict(copy.deepcopy(SPEC), despeckle="none")
    m = measure(world, mutate=lambda L: _square(L, 200, 200, h, w, 0.004), spec=spec)
    assert m["min_component_px"] == 18.0
    assert (m["depth_largest_component_px"] == h * w) if counted else (m["depth_largest_component_px"] == 0.0)
    assert (m["depth_largest_component_fraction"] > 0) == counted


def test_components_are_four_connected():
    B = np.zeros((6, 6), bool)
    B[1, 1] = B[2, 2] = True                                                       # diagonal neighbours are separate components
    areas, _ = LD.components(B)
    assert sorted(areas.tolist()) == [1, 1]
    B[1, 2] = True
    assert LD.components(B)[0].tolist() == [3]
    U = np.zeros((7, 9), bool)
    U[1:6, 1] = U[1:6, 5] = U[5, 1:6] = True                                        # a U shape: one component however the runs are ordered
    assert LD.components(U)[0].tolist() == [5 + 5 + 3]


def test_pixel_cap_bounds_one_enormous_pixel_when_the_median_is_off(world):
    spec = dict(copy.deepcopy(SPEC), despeckle="none")
    hot = np.zeros(world.src["cov"].shape, bool)
    hot[250, 250] = True

    def big(L):
        L["depth_c"] = L["depth_c"].copy()
        L["depth_c"][hot] += 1.0e6
    m = measure(world, mutate=big, spec=spec)
    cap = SPEC["pixel_cap_factor"] * SPEC["pixel_thresholds"]["depth_norm"]
    assert m["depth_tile_mean_x1"] <= cap / (BASE_TILE * BASE_TILE) + 1e-9 and m["depth_largest_component_px"] == 0.0


def test_measurement_refuses_when_nothing_is_comparable(world):
    with pytest.raises(FF.FidelityRefused, match="outside the transition mask"):
        measure(world, mask=np.ones(MASK.shape, bool))
    with pytest.raises(FF.FidelityRefused, match="shape"):
        LD.measure_camera({**W.layers(world.src, world.src), "mask": np.zeros((4, 4), bool)}, SPEC, 1.0)
    with pytest.raises(FF.FidelityRefused, match="tile_scales"):
        LD.measure_camera(W.layers(world.src, world.src), dict(copy.deepcopy(SPEC), tile_scales=[]), 1.0)


# ================================================================== threshold block, fail closed
def test_threshold_failures_fail_closed(world, thr):
    m = measure(world)
    assert LD.threshold_failures({"cameras": {"cheek": m}}, thr) == []
    assert LD.threshold_failures({"cameras": {}}, thr)
    broken = {**m}
    broken.pop("depth_tile_mean_x2")
    assert any("unmeasured" in p for p in LD.threshold_failures({"cameras": {"cheek": broken}}, thr))
    nul = copy.deepcopy(thr)
    nul["max"]["normal_tile_mean_x1"] = None
    assert LD.threshold_problems(nul) and LD.threshold_failures({"cameras": {"cheek": m}}, nul)
    unk = copy.deepcopy(thr)
    unk["max"]["bogus_metric"] = 1.0
    assert any("unknown metric" in p for p in LD.threshold_problems(unk))
    assert LD.threshold_problems({}) and LD.threshold_problems(None)
    bad_spec = copy.deepcopy(thr)
    bad_spec["spec"]["despeckle"] = "gaussian"
    assert LD.threshold_problems(bad_spec)


def test_evidence_is_numbers_only(world, thr):
    ev = LD.build_evidence(thr, [W.CAMERA], {"cameras": {"cheek": measure(world)}, "bindings": {"cheek": {k: "a" * 64 for k in (
        "source_geometry_sha256", "candidate_geometry_sha256", "source_layers_sha256", "candidate_layers_sha256", "mask_sha256")}}})
    assert LD.evidence_shape_problems(ev) == []
    assert not any(isinstance(v, bool) for c in ev["cameras"] for v in c["measurements"].values())
    ev["cameras"][0]["measurements"]["depth_tile_mean_x1"] = float("nan")
    assert LD.evidence_shape_problems(ev)


# ================================================================== the reader recomputes from the bound files
def _write_files(root, world, cand, albedo_c):
    """Source and candidate geometry / appearance captures in the exact container + meta that face_fidelity / face_appearance bind, plus the doc / manifest / contract the reader reads."""
    cam = W.CAMERA
    src_dir, cand_dir = root / "src", root / "cand"

    def geo(path, r, role):
        arrs = {"depth": r["depth"], "normal": r["normal"], "material": np.where(r["cov"], 0, -1).astype(np.int32)}
        return FF.write_fcap(path, arrs, {"role": role, "camera": cam["name"], "camera_sha256": FF._canon_sha(cam), "tool_version": FF.TOOL_VERSION, "tool": FF.TOOL_NAME})

    def app(path, r, alb, role):
        H, Wd = r["cov"].shape
        layers = {"albedo": alb, "emissive": np.zeros((H, Wd, 3), np.float32), "uv": r["uv"], "texflag": np.ones((H, Wd), np.uint8), "coverage": r["cov"].astype(np.uint8),
                  "mask": MASK.astype(np.uint8)}
        return FF.write_fcap(path, layers, {"role": role, "camera": cam["name"], "camera_sha256": APP._canon(cam), "tool_version": APP.TOOL_VERSION, "tool": APP.TOOL_NAME})
    sg, cg = geo(src_dir / "cheek.src.fcap", world.src, "source"), geo(cand_dir / "cheek.cand.fcap", cand, "candidate")
    sa, ca = app(src_dir / "cheek.app.source.fcap", world.src, world.albedo, "source"), app(cand_dir / "cheek.app.candidate.fcap", cand, albedo_c, "candidate")
    msha = APP._mask_sha(MASK)
    mdoc = {"cameras": [cam], "images": [{"file": "cheek.src.fcap", "camera": "cheek", "mode": FF.CAPTURE_MODE, "sha256": sg}],
            "appearance": {"captures": [{"camera": "cheek", "file": "cheek.app.source.fcap", "sha256": sa, "layers": list(APP.REQUIRED_LAYERS), "mask_sha256": msha}]}, "frozen": {}}
    doc = {"evidence": {"cameras": [{"name": "cheek", "candidate_capture": {"path": "cand/cheek.cand.fcap", "sha256": cg}}],
                        "appearance": {"cameras": [{"name": "cheek", "layers": list(APP.REQUIRED_LAYERS), "mask_sha256": msha,
                                                    "candidate_layers": {"path": "cand/cheek.app.candidate.fcap", "sha256": ca}}]}}}
    return doc, mdoc


def _receipt(tmp_path, world, thr, cand, albedo_c):
    doc, mdoc = _write_files(tmp_path, world, cand, albedo_c)
    cams = [W.CAMERA]
    src_geo = {"cheek": {"path": tmp_path / "src" / "cheek.src.fcap", "sha256": mdoc["images"][0]["sha256"]}}
    cand_geo = {"cheek": {"path": tmp_path / "cand" / "cheek.cand.fcap", "sha256": doc["evidence"]["cameras"][0]["candidate_capture"]["sha256"]}}
    src_app = APP.entries_from_manifest({"schema": APP.CAPTURE_SCHEMA, "captures": mdoc["appearance"]["captures"]}, tmp_path / "src")
    cand_app = {"cheek": {"path": tmp_path / "cand" / "cheek.app.candidate.fcap", "sha256": doc["evidence"]["appearance"]["cameras"][0]["candidate_layers"]["sha256"],
                          "layers": list(APP.REQUIRED_LAYERS), "mask_sha256": APP._mask_sha(MASK)}}
    measured = LD.measure_entries(cams, src_geo, cand_geo, src_app, cand_app, thr["spec"])
    doc["evidence"]["local_defects"] = LD.build_evidence(thr, cams, measured)
    mdoc["frozen"]["local_defect_thresholds_sha256"] = doc["evidence"]["local_defects"]["thresholds_sha256"]
    return doc, mdoc, {"local_defect_thresholds": thr}


def test_reader_recomputes_from_files_clean_candidate_holds(tmp_path, world, thr):
    doc, mdoc, contract = _receipt(tmp_path, world, thr, world.src, world.albedo)
    assert LD.reader_problems(tmp_path, doc, contract, mdoc, tmp_path / "src", "x") == []


def test_reader_fails_a_dented_candidate_by_recomputation(tmp_path, world, thr):
    cand = W.render(W.dent(world.P0, CHEEK, 6.0, 1.0))
    doc, mdoc, contract = _receipt(tmp_path, world, thr, cand, W.skin(cand["uv"], cand["cov"]))
    problems = LD.reader_problems(tmp_path, doc, contract, mdoc, tmp_path / "src", "x")
    assert problems and all("exceeds the frozen limit" in p for p in problems) and any("depth_" in p for p in problems)


def test_reader_catches_edited_numbers_edited_files_and_edited_thresholds(tmp_path, world, thr):
    cand = W.render(W.dent(world.P0, CHEEK, 6.0, 1.0))
    doc, mdoc, contract = _receipt(tmp_path, world, thr, cand, W.skin(cand["uv"], cand["cov"]))
    lie = copy.deepcopy(doc)
    for k in lie["evidence"]["local_defects"]["cameras"][0]["measurements"]:
        if k.endswith(("_fraction", "_mean_x1", "_mean_x2", "_mean_x4")):
            lie["evidence"]["local_defects"]["cameras"][0]["measurements"][k] = 0.0
    p = LD.reader_problems(tmp_path, lie, contract, mdoc, tmp_path / "src", "x")
    assert any("not what the bound layers measure" in x for x in p)
    loose = copy.deepcopy(contract)
    loose["local_defect_thresholds"]["max"]["depth_tile_mean_x1"] = 1.0
    assert any("changed since the measurement" in x for x in LD.reader_problems(tmp_path, doc, loose, mdoc, tmp_path / "src", "x"))
    other = copy.deepcopy(mdoc)
    other["frozen"]["local_defect_thresholds_sha256"] = "0" * 64
    assert any("frozen with the source captures" in x for x in LD.reader_problems(tmp_path, doc, contract, other, tmp_path / "src", "x"))
    (tmp_path / "cand" / "cheek.cand.fcap").write_bytes((tmp_path / "cand" / "cheek.cand.fcap").read_bytes() + b"x")
    assert any("UNMEASURED" in x or "changed" in x for x in LD.reader_problems(tmp_path, doc, contract, mdoc, tmp_path / "src", "x"))
    assert LD.reader_problems(tmp_path, {"evidence": {}}, contract, mdoc, tmp_path / "src", "x")
    assert LD.reader_problems(tmp_path, doc, {}, mdoc, tmp_path / "src", "x")


def test_reader_refuses_a_candidate_mask_that_is_not_the_source_mask(tmp_path, world, thr):
    doc, mdoc, contract = _receipt(tmp_path, world, thr, world.src, world.albedo)
    arrs, meta = FF.read_fcap(tmp_path / "cand" / "cheek.app.candidate.fcap")
    arrs["mask"] = np.zeros_like(arrs["mask"])
    sha = FF.write_fcap(tmp_path / "cand" / "cheek.app.candidate.fcap", arrs, meta)
    doc["evidence"]["appearance"]["cameras"][0]["candidate_layers"]["sha256"] = sha
    doc["evidence"]["local_defects"]["cameras"][0]["bindings"]["candidate_layers_sha256"] = sha
    p = LD.reader_problems(tmp_path, doc, contract, mdoc, tmp_path / "src", "x")
    assert p and any("mask" in x for x in p)


# ================================================================== real source: calibration controls N11 / N12 on the approved Meshy GLB (skips when absent)
REAL = Path(r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb")
REPO = Path(__file__).resolve().parents[3]


@pytest.mark.skipif(not REAL.is_file(), reason="the approved Meshy GLB (main checkout, read-only) is absent")
def test_real_source_n11_and_n12_fail_the_local_gate_for_the_intended_reason(tmp_path):
    from tools import relay_fidelity_calibrate as C
    proposal = json.loads((REPO / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
    head = json.loads((REPO / "docs/afgen/relay-baseline/derived-cameras-proposal.json").read_text("utf-8"))
    want = {"face_front", "face_three_quarter_left"}
    cams = [c for c in proposal["cameras"]["definitions"] if c["name"] in want]
    assert {c["name"] for c in cams} == want
    norm = {c["name"]: FF.normalize_camera(c) for c in cams}
    model = C.Model.load(REAL)
    inv, G = C.position_groups(model.P)
    le = head["eyes"]["left"]["centre_source_m"]
    ns = types.SimpleNamespace(model=model, mm=0.001, inv=inv, G=G, masks={}, cheek_xy=[le[0] + 0.004, le[1] - 0.034], tri_buffers=lambda: {})
    ns.surface_point = types.MethodType(C.Ctx.surface_point, ns)
    paths = {}
    for tag, (r_mm, d_mm) in {"N11": (6.0, 1.0), "N12": (18.0, 2.0)}.items():
        m, _, info = C.build_dent(ns, r_mm, d_mm)
        paths[tag] = tmp_path / f"{tag}.glb"
        m.emit(paths[tag])
    src_mesh = FF.load_glb_mesh(REAL)
    app_mesh = APP.load_appearance_mesh(REAL)

    def mask_for(cam):
        sx, sy, _ = FF._project(cam, np.asarray([le], float))
        return W.disk(float(sx[0]), float(sy[0]), 90, (cam["H"], cam["W"]))

    masks = {n: mask_for(c) for n, c in norm.items()}

    def layers_of(mesh_geo, cam, with_albedo):
        r = FF.rasterize(mesh_geo, cam)
        out = {"depth": r["depth"], "normal": r["normal"], "cov": ~np.isnan(r["depth"])}
        if with_albedo:
            am = dict(app_mesh, positions=mesh_geo["positions"])
            out["albedo"] = APP.shade(am, r)["albedo"]
        else:
            out["albedo"] = np.zeros(out["cov"].shape + (4,), np.float32)
            out["albedo"][..., 3] = out["cov"]
        return out

    def measure_cand(mesh_geo, src_layers):
        res = {}
        for n, cam in norm.items():
            cl = layers_of(mesh_geo, cam, n == "face_front")
            L = {"cov_s": src_layers[n]["cov"], "cov_c": cl["cov"], "mask": masks[n], "depth_s": src_layers[n]["depth"], "depth_c": cl["depth"], "normal_s": src_layers[n]["normal"],
                 "normal_c": cl["normal"], "albedo_s": src_layers[n]["albedo"], "albedo_c": cl["albedo"]}
            res[n] = LD.measure_camera(L, SPEC, cam["length_scale"])
            res[n]["_changed_px"] = float(((np.nan_to_num(cl["depth"]) != np.nan_to_num(src_layers[n]["depth"])) & ~masks[n]).sum())
        return res
    src_layers = {n: layers_of(src_mesh, cam, n == "face_front") for n, cam in norm.items()}
    ulp = dict(src_mesh, positions=np.nextafter(src_mesh["positions"].astype(np.float32), np.float32(np.inf)).astype(np.float64))
    results = {"P01_identity": measure_cand(src_mesh, src_layers), "P02_one_ulp": measure_cand(ulp, src_layers)}
    for tag in ("N11", "N12"):
        results[tag] = measure_cand(FF.load_glb_mesh(paths[tag]), src_layers)
        assert all(results[tag][n]["_changed_px"] > 0 for n in norm), "the dent must be visible outside the mask in every measured camera"
    for r in results.values():
        for m in r.values():
            m.pop("_changed_px")
    base_tile = {n: LD.tile_px(SPEC, c["W"], c["H"]) for n, c in norm.items()}
    px_mm = norm["face_front"]["ortho_scale"] / norm["face_front"]["H"] * 1000
    controls = {"positive": [], "negative": []}
    for tag in ("P01_identity", "P02_one_ulp"):
        controls["positive"].append({"id": tag, "origin": "declared_control", "measurements": LD.worst_over_cameras({"cameras": results[tag]}, SPEC)})
    for tag, r_mm in (("N11", 6.0), ("N12", 18.0)):
        v = LD.declare_violates(("depth", "normal"), math.pi * (r_mm / px_mm) ** 2, base_tile["face_front"], SPEC)
        controls["negative"].append({"id": tag, "origin": "declared_control", "measurements": LD.worst_over_cameras({"cameras": results[tag]}, SPEC), "violates": v})
    cal = LD.calibrate(controls)
    lim = cal["proposed"]["max"]
    got = {tag: LD.worst_over_cameras({"cameras": results[tag]}, SPEC) for tag in results}
    fail11 = sorted(k for k, v in lim.items() if v is not None and got["N11"][k] > v)
    fail12 = sorted(k for k, v in lim.items() if v is not None and got["N12"][k] > v)
    assert any(k.startswith("depth_") for k in fail11) and any(k.startswith("normal_") for k in fail11), (fail11, lim)
    assert not any(k.startswith(("albedo_", "coverage_")) for k in fail11 + fail12)
    assert all(got[t][k] <= lim[k] for t in ("P01_identity", "P02_one_ulp") for k in lim if lim[k] is not None)
    # the global percentiles the existing gate uses do not see N11 (limits from the proposal)
    glob = {}
    for n, cam in norm.items():
        cs = FF.rasterize(src_mesh, cam)
        cc = FF.rasterize(FF.load_glb_mesh(paths["N11"]), cam)
        glob[n] = FF.view_metrics({k: cs[k] for k in ("depth", "normal", "material")}, {k: cc[k] for k in ("depth", "normal", "material")}, cam["length_scale"])
    th = proposal.get("thresholds") or {}
    depth_lim = (th.get("matched_view_max") or {}).get("depth_p95_norm")
    norm_lim = th.get("normal_p99_deg_max")
    print("REAL N11 failing local keys:", fail11)
    print("REAL N11 numbers:", {k: got["N11"][k] for k in ("depth_tile_mean_x1", "depth_largest_component_fraction", "normal_tile_mean_x1", "normal_largest_component_fraction")})
    print("REAL N12 numbers:", {k: got["N12"][k] for k in ("depth_tile_mean_x1", "depth_largest_component_fraction", "normal_tile_mean_x1", "normal_largest_component_fraction")})
    print("REAL N11 global:", {n: (g["depth_p95_norm"], g["normal_p99_deg"]) for n, g in glob.items()}, "global limits:", depth_lim, norm_lim)
    print("REAL limits (proposed):", {k: lim[k] for k in ("depth_tile_mean_x1", "depth_largest_component_fraction", "normal_tile_mean_x1", "normal_largest_component_fraction")})
    if depth_lim is not None:
        assert max(g["depth_p95_norm"] for g in glob.values()) <= depth_lim
    if norm_lim is not None:
        assert max(g["normal_p99_deg"] for g in glob.values()) <= norm_lim
