"""The SOURCE-MATCHED Relay right-eye target (contracts/eye/relay-eye-source-target-v1.json) and the v12 checks built on it.

Codex rejected cceb8b65 although every numeric gate was green: the aperture was 15 % flatter than the Meshy source, the thick angled upper black band was gone, a filled wedge sat at the
inner canthus, the outer canthus was squared, the iris was not occluded by the band and Blink 100 was a blunt stripe.  The target is MEASURED ON THE ORIGINAL MESHY EYE (never on a
candidate); the checks compare a candidate with it under source-derived tolerances (aspect 5 %).

The must-pass is a SYNTHETIC eye drawn from the contract alone (no build output needed); the must-fail fixtures are the rejected glbs under builds/_dev (skipped when absent).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from factory.dcc import relay_eye_params as PRM
from factory.qa import eye_glb as GLB
from factory.qa import eye_local_checks as LC
from factory.qa.eye_measure import largest_component

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "contracts/eye/relay-eye-source-target-v1.json"
V12 = ROOT / "contracts/eye/relay-eye-author-frozen-v12.json"
CCEB = ROOT / "builds/_dev/relay/eye-author/20261008T043102Z"
E243 = ROOT / "builds/_dev/relay/eye-author/20261008T023320Z"
R610 = ROOT / "builds/_dev/relay/eye-author/20261008T004948Z"
SCALE = 0.9519234164712698
PX = 1e-4 / SCALE * 1e3
N = 800


@pytest.fixture(scope="module")
def target():
    return json.loads(CONTRACT.read_text("utf-8"))


# ---------------------------------------------------------------- the contract itself
def test_contract_is_measured_on_the_original_meshy_with_the_preview_camera(target):
    pv = target["provenance"]
    assert pv["source"]["sha256"] == "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140" == pv["source"]["actual_sha256"]
    assert pv["camera"]["scale"] == pytest.approx(SCALE) and pv["camera"]["pixel_mm_budget"] == pytest.approx(PX)
    assert pv["registration"]["sha256"] and pv["params"]["sha256"] and pv["interface_glb_sha256"]
    assert len(pv["camera"]["source_to_budget_matrix"]) == 4
    assert "candidate" not in json.dumps(pv).lower().replace("measures candidates", "")          # provenance names no candidate
    assert target["side"] == "right" and len(target["aperture_polygon_mm"]) > 40
    assert target["inner_canthus"] in ("left", "right") and target["outer_canthus"] != target["inner_canthus"]


def test_tolerances_are_source_derived_and_the_aspect_is_no_looser_than_five_percent(target):
    tol = target["tolerances"]
    assert tol["aspect_rel"] <= 0.05
    m = target["metrics"]
    assert m["aperture"]["aspect_bbox"] == pytest.approx(2.617, abs=0.01)             # w / h of the painted opening, horn included
    assert m["band"]["max_mm"] > 8.0 and m["band"]["lower_edge_angle_deg"] == pytest.approx(5.2, abs=0.5)      # the thick angled band
    assert m["iris"]["occlusion_by_band"] > 0.4                                          # the band occludes the top of the iris
    assert m["canthus"]["left"]["wedge_area_mm2"] == 0.0 and m["canthus"]["right"]["wedge_area_mm2"] == 0.0


@pytest.mark.skipif(not (ROOT / "builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb").exists(), reason="original Meshy model not present")
def test_the_contract_re_derives_byte_for_byte_from_the_original(tmp_path):
    from tools import relay_eye_source_target as ST
    assert ST.main(["--check"]) == 0


def test_the_frozen_v12_binds_the_target_by_hash_and_a_changed_target_is_refused(tmp_path):
    from factory.dcc import relay_eye_author as A
    from tools import relay_eye_author as RA
    v12 = json.loads(V12.read_text("utf-8"))
    rules = PRM.Tracked("author_rules", v12["author_rules"])
    assert rules["source_target_sha256"] == hashlib.sha256(CONTRACT.read_bytes()).hexdigest()
    assert RA.load_source_target(rules)["schema"] == "af-relay-eye-source-target/1"
    edited = tmp_path / "t.json"
    d = json.loads(CONTRACT.read_text("utf-8"))
    d["tolerances"]["aspect_rel"] = 0.25                                                  # loosened to fit a candidate
    edited.write_text(json.dumps(d), "utf-8")
    with pytest.raises(A.AuthorRefused, match="source_target_sha256"):
        RA.load_source_target(rules, edited)


def test_v12_covers_its_registry_and_the_unfrozen_regression_still_fails():
    v12 = json.loads(V12.read_text("utf-8"))
    from factory.qa import eye_author as Q
    rules = PRM.Tracked("author_rules", {k: (tuple(v) if isinstance(v, list) else v) for k, v in v12["author_rules"].items()})
    thr = PRM.Tracked("thresholds", dict(v12["thresholds"]))
    assert PRM.coverage_problems(v12, rules, thr) == []
    for n in ("lid_method", "source_target_sha256", "band_keep_mm", "band_midline_fade_mm", "iris_vertical_gradient", "aperture_round_fraction", "skin_sample_from_mm"):
        assert n in v12["author_rules"], n
    # the e243db57 situation: v10 does not carry the output-affecting parameters -> FAIL (unchanged by v12)
    v10 = json.loads((ROOT / "contracts/eye/relay-eye-author-frozen-v10.json").read_text("utf-8"))
    r10 = PRM.Tracked("author_rules", v10["author_rules"])
    t10 = PRM.Tracked("thresholds", v10["thresholds"])
    probs = PRM.coverage_problems(v10, r10, t10)
    assert any("aperture_round_fraction" in p for p in probs) and Q.derive_eye_status("right", ["right"], [], [], {}, probs) == "FAIL"
    # a v12 run that read a value from code fails closed
    rules.get("a_code_default_constant", 1.0)
    assert any("a_code_default_constant" in p for p in PRM.coverage_problems(v12, rules, thr))


# ---------------------------------------------------------------- a synthetic eye drawn from the contract alone
def _px(target, x, y):
    return x / PX + N / 2.0 - 0.5, N / 2.0 - y / PX - 0.5


def synth(target, y_scale=1.0, band_scale=1.0, wedge=False, closed="tapered", iris_dark=True):
    """(neutral rgb, aperture mask, Blink 100 rgb, circle_px, pupil_ratio): the painted opening of the contract, its band thickness profile, its iris, grey-white sclera, skin."""
    poly = np.array(target["aperture_polygon_mm"], float)
    poly = poly * np.array([1.0, y_scale])
    pts = np.array([_px(target, x, y) for x, y in poly])
    ap_u8 = np.zeros((N, N), np.uint8)
    cv2.fillPoly(ap_u8, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    ap = ap_u8.astype(bool)
    skin = np.array([192.0, 136.0, 107.0])
    rgb = np.tile(skin, (N, N, 1))
    rgb[ap] = (232.0, 228.0, 220.0)
    cx, cy, r = target["iris_design"]["circle_px"]
    yy, xx = np.mgrid[0:N, 0:N]
    d = np.hypot(xx - cx, yy - cy)
    rgb[(d <= r) & ap] = (60.0, 120.0, 170.0)
    rgb[(d <= target["iris_design"]["pupil_ratio"] * r) & ap] = (8.0, 10.0, 16.0)
    tb = target["metrics"]["band"]
    ts, prof = np.array(tb["t"]), np.array(tb["thickness_median3_mm"])
    prof = prof.copy()
    prof[ts < 0.1] = prof[ts >= 0.1][0]
    prof[ts > 0.9] = prof[ts <= 0.9][-1]
    cols = np.flatnonzero(ap.any(0))
    c0, c1 = cols.min(), cols.max()
    top = {c: np.flatnonzero(ap[:, c])[0] for c in cols}
    cs = np.array(sorted(top))
    slope = np.gradient(np.array([top[c] for c in cs], float), cs * 1.0)
    for c, sl in zip(cs, slope):
        t = (c - c0) / max(c1 - c0, 1)
        k = int(round(np.interp(t, ts, prof) * band_scale * np.sqrt(1 + sl ** 2) / PX))
        rgb[max(top[c] - k, 0):top[c], c] = (18.0, 24.0, 34.0)
    # the source darkens the top of the iris as well (the band overhangs it; painted shards inside the opening): darken the iris top-down until the occlusion of the contract is reached
    want = target["metrics"]["iris"]["occlusion_by_band"]
    disc = (d <= r) & (d > 1.15 * target["iris_design"]["pupil_ratio"] * r)
    for row in (range(int(cy - r), int(cy + r)) if iris_dark else ()):
        occ = float(((rgb.max(-1) < target["method"]["dark_max"]) & disc).sum() / disc.sum())
        if occ >= want:
            break
        sel = disc[row] & ap[row]
        rgb[row, sel] = (18.0, 24.0, 34.0)
    if wedge:
        for c in list(range(c0, c0 + 60)) + list(range(c1 - 60, c1 + 1)):
            rows = np.flatnonzero(ap[:, c])
            if len(rows):
                rgb[rows, c] = (150.0, 100.0, 90.0)
    closed_rgb = np.tile(skin, (N, N, 1))
    mid = int(np.flatnonzero(ap[:, (c0 + c1) // 2]).mean())
    for c in cols:
        t = (c - c0) / max(c1 - c0, 1)
        shape = 1.0 if closed == "blunt" else (0.3 + 0.7 * min(1.0, t / 0.2, (1 - t) / 0.2))
        k = int(round(8.0 * shape / PX))
        closed_rgb[mid - k:mid, c] = (18.0, 24.0, 34.0)
    return rgb, ap, closed_rgb, (cx, cy, r), target["iris_design"]["pupil_ratio"]


def _judge(target, scene):
    rgb, ap, closed, circ, pr = scene
    meas = LC.target_measure(rgb, ap, closed, circ, pr, PX, target["method"])
    return LC.judge_target(meas, target)


def _failed(rows):
    return {(r["check"], r["metric"]) for r in rows if not r["ok"]}


def test_the_synthetic_must_pass_passes_every_source_matched_check(target):
    probs, rows = _judge(target, synth(target))
    assert probs == [], probs
    assert len(rows) >= 40 and all(r["ok"] for r in rows)


def test_a_flatter_aperture_fails_the_aspect_check(target):
    _, rows = _judge(target, synth(target, y_scale=0.85))                          # the 15 % of cceb8b65
    assert ("aperture", "aspect_bbox_width_over_height") in _failed(rows) and ("aperture", "aspect_vertical_opening") in _failed(rows)
    _, rows = _judge(target, synth(target, y_scale=0.97))                          # 3 % is inside the 5 % tolerance
    assert ("aperture", "aspect_bbox_width_over_height") not in _failed(rows)


def test_a_thin_liner_instead_of_the_thick_band_fails_the_band_profile_and_the_iris_occlusion(target):
    _, rows = _judge(target, synth(target, band_scale=0.15, iris_dark=False))
    f = _failed(rows)
    assert sum(1 for c, m in f if c == "band" and m.startswith("thickness")) >= 8 and ("iris", "occlusion_by_band") in f


def test_a_filled_wedge_at_a_canthus_fails_the_wedge_check(target):
    _, rows = _judge(target, synth(target, wedge=True))
    f = _failed(rows)
    assert ("canthus", "left_wedge_area_mm2") in f and ("canthus", "right_wedge_area_mm2") in f


def test_a_blunt_closed_stripe_fails_the_end_taper_check(target):
    _, rows = _judge(target, synth(target, closed="blunt"))
    assert ("closed_seam", "left_end_ratio") in _failed(rows) and ("closed_seam", "right_end_ratio") in _failed(rows)


def test_a_squared_canthus_fails_the_angle_and_continuity_checks(target):
    scene = list(synth(target))
    rgb, ap = scene[0].copy(), scene[1].copy()
    cols = np.flatnonzero(ap.any(0))
    c1 = cols.max()
    ys = np.flatnonzero(ap[:, c1])
    ap[ys.min() - 30:ys.max() + 30, c1 - 25:c1 + 1] = True                       # a squared outer end: a 25-pixel (2.6 mm) block
    scene[0], scene[1] = rgb, ap
    _, rows = _judge(target, scene)
    f = _failed(rows)
    assert any(c == "canthus" and m.startswith("right_interior_angle") for c, m in f), f


def test_skin_discoloration_around_the_band_fails_the_halo_check(target):
    rgb, ap, closed, circ, pr = synth(target)
    from scipy import ndimage as ndi
    d = ndi.distance_transform_edt(~(ap | (rgb.max(-1) < 110))) * PX
    rgb = rgb.copy()
    rgb[(d > 4.0) & (d < 5.0)] = (225.0, 200.0, 190.0)
    _, rows = _judge(target, (rgb, ap, closed, circ, pr))
    assert ("halo", "neutral_p99_de") in _failed(rows)


# ---------------------------------------------------------------- the rejected candidates MUST FAIL (read-only fixtures under builds/_dev)
def _fixture_rows(directory, target):
    gl = GLB.load(directory / "relay-eye-author.glb")
    v = json.loads((directory / "eye-author-views.json").read_text("utf-8"))["eyes"]["right"]
    names = [g["name"] for g in gl["face"]["groups"]]
    sock = [names.index(n) for n in ("collar", "shell") if n in names]
    kw = (np.array(v["forward"]), np.array(v["up"]), np.array(v["opening_centre"]), 0.04 / SCALE, 1e-4 / SCALE)
    rn = GLB.render(gl, [0, 0, 0, 0], *kw)
    rc = GLB.render(gl, [0, 0, 0, 1], *kw)
    vis = largest_component(np.isin(rn["label"], sock) | (rn["label"] >= 100))
    ir = target["iris_design"]
    meas = LC.target_measure(rn["rgb"], vis, rc["rgb"], ir["circle_px"], ir["pupil_ratio"], PX, target["method"])
    return LC.judge_target(meas, target)[1], meas


@pytest.mark.skipif(not (CCEB / "relay-eye-author.glb").exists(), reason="rejected cceb8b65 glb not present (builds/ is not committed)")
def test_cceb8b65_fails_the_source_matched_checks(target):
    assert hashlib.sha256((CCEB / "relay-eye-author.glb").read_bytes()).hexdigest().startswith("cceb8b65")
    rows, meas = _fixture_rows(CCEB, target)
    f = _failed(rows)
    by = {(r["check"], r["metric"]): r for r in rows}
    assert ("aperture", "aspect_bbox_width_over_height") in f                        # 3.02 against 2.62 (+15 %)
    assert by[("aperture", "aspect_bbox_width_over_height")]["value"] / by[("aperture", "aspect_bbox_width_over_height")]["target"] > 1.10
    assert ("canthus", "left_wedge_area_mm2") in f and ("canthus", "right_wedge_area_mm2") in f      # filled wedges
    assert any(c == "canthus" and "interior_angle" in m for c, m in f)                # squared / blunt canthi
    assert sum(1 for c, m in f if c == "band") >= 12                                  # the thick angled band is gone
    assert ("iris", "occlusion_by_band") in f
    assert ("closed_seam", "right_end_ratio") in f                                    # blunt Blink 100 stripe


@pytest.mark.skipif(not (E243 / "relay-eye-author.glb").exists(), reason="rejected e243db57 glb not present")
def test_e243db57_fails_the_band_and_iris_checks(target):
    rows, _ = _fixture_rows(E243, target)
    f = _failed(rows)
    assert ("iris", "occlusion_by_band") in f and sum(1 for c, m in f if c == "band") >= 10


@pytest.mark.skipif(not (R610 / "relay-eye-author.glb").exists(), reason="rejected 610ff75a glb not present")
def test_610ff75a_fails_the_wedge_or_taper_checks(target):
    rows, _ = _fixture_rows(R610, target)
    f = _failed(rows)
    assert f, "610ff75a must fail at least one source-matched check"
