"""Regression tests for the source-matched, REPORT-ONLY eye measurements and the per-eye status derivation (Codex rejection of right-eye candidate 610ff75a).

Known-answer controls use synthetic images; the negative fixtures use the rejected glbs where present locally (builds/ is not committed, so they skip otherwise) and the
committed 610ff75a report in docs/afgen/relay-eye-reject-610ff75a/.  The source aspect below was measured on the original Meshy right eye with the same camera
(eye-author.json source_matched_measurements, 2026-10-07).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from factory.dcc import relay_eye_procedural as PR
from factory.qa import eye_author as Q
from factory.qa import eye_glb as G
from factory.qa import eye_measure as M
from factory.qa import eye_routing as ROUTE

ROOT = Path(__file__).resolve().parents[3]
REJ610 = ROOT / "builds/_dev/relay/eye-author/20261008T004948Z"
REJ9B97 = ROOT / "builds/_dev/relay/eye-author/20261007T221434Z"
REPORT610 = ROOT / "docs/afgen/relay-eye-reject-610ff75a/eye-author.json"
SRC_ASPECT = 2.519
PX = 0.1


def _ellipse(n=400, a=170, b=68, cx=200, cy=200):
    m = np.zeros((n, n), np.uint8)
    cv2.ellipse(m, (cx, cy), (a, b), 0, 0, 360, 1, -1)
    return m.astype(bool)


# ---------------------------------------------------------------- known-answer controls
def test_aperture_ellipse_known_answer():
    ap = M.aperture(_ellipse(), PX)
    assert ap["width_mm"] == pytest.approx(34.0, abs=0.3)
    assert ap["height_mm"] == pytest.approx(13.6, abs=0.3)
    assert ap["aspect"] == pytest.approx(2.5, abs=0.06)
    assert ap["area_mm2"] == pytest.approx(np.pi * 17.0 * 6.8, rel=0.02)
    assert M.iou(_ellipse(), _ellipse()) == 1.0
    assert M.iou(_ellipse(), _ellipse(cx=260)) < 0.7


def test_canthus_radius_of_a_circle_and_of_a_sharp_wedge():
    c = np.zeros((400, 400), np.uint8)
    cv2.circle(c, (200, 200), 100, 1, -1)
    r = M.canthus_curvature(c, PX, window_mm=3.0)
    assert r["left_radius_mm"] == pytest.approx(10.0, rel=0.2)
    wedge = np.zeros((400, 400), np.uint8)
    cv2.fillPoly(wedge, [np.array([[40, 200], [360, 160], [360, 240]])], 1)
    assert M.canthus_curvature(wedge, PX)["left_radius_mm"] < 0.5


def test_roughness_smooth_vs_sawtooth():
    smooth = M.boundary_roughness(_ellipse(), PX)
    m = _ellipse().copy()
    for x in range(60, 340, 8):
        m[:, x:x + 4] &= ~(np.arange(400)[:, None] < 138)
    saw = M.boundary_roughness(m, PX)
    assert smooth["upper_rms_mm"] < 0.15
    assert saw["upper_rms_mm"] > 3 * max(smooth["upper_rms_mm"], 0.03)


def test_eyeliner_thickness_known_answer():
    ap = _ellipse()
    rgb = np.full((400, 400, 3), 200.0)
    for c in range(400):
        if ap[:, c].any():
            top = np.flatnonzero(ap[:, c])[0]
            rgb[max(top - 30, 0):top, c] = 20.0                                # 3.0 mm of black above the aperture
    assert M.eyeliner_thickness(rgb, ap, PX)["median_mm"] == pytest.approx(3.0, abs=0.3)
    assert M.eyeliner_thickness(np.full((400, 400, 3), 200.0), ap, PX)["median_mm"] == 0.0


def test_lower_rim_discontinuity_ring_vs_seamless():
    ap = _ellipse()
    rgb = np.full((400, 400, 3), (200.0, 150.0, 130.0))
    assert M.lower_rim_discontinuity(rgb, ap, PX)["mean_de"] < 1.0
    rgb[ap] = (240.0, 240.0, 240.0)
    assert M.lower_rim_discontinuity(rgb, ap, PX)["mean_de"] > 20.0


def test_iris_and_pupil_known_answer():
    ap = _ellipse()
    rgb = np.full((400, 400, 3), 230.0)
    yy, xx = np.mgrid[0:400, 0:400]
    d = np.hypot(xx - 200, yy - 200)
    rgb[(d <= 60) & ap] = (60.0, 110.0, 190.0)
    rgb[(d <= 25) & ap] = (10.0, 10.0, 15.0)
    ip = M.iris_pupil(rgb, ap, (200, 200, 60), PX)
    assert ip["iris_height_mm"] == pytest.approx(12.0, abs=0.4)
    assert ip["pupil_equivalent_diameter_mm"] == pytest.approx(5.0, abs=0.4)
    assert ip["iris_fraction_of_aperture_width"] == pytest.approx(12.0 / 34.0, abs=0.03)


def test_pupil_edge_width_is_larger_for_a_soft_edge():
    ap = _ellipse()
    yy, xx = np.mgrid[0:400, 0:400]
    d = np.hypot(xx - 200, yy - 200)

    def img(w):
        t = np.clip((d - (25 - w / 2)) / w, 0, 1)
        out = np.full((400, 400, 3), 60.0)
        out[..., 2] = 190.0
        return out * t[..., None] + np.array([10.0, 10.0, 15.0]) * (1 - t[..., None])

    sharp = M.iris_pupil(img(2), ap, (200, 200, 60), PX)["pupil_edge_width_mm"]
    soft = M.iris_pupil(img(12), ap, (200, 200, 60), PX)["pupil_edge_width_mm"]
    assert soft > 2 * sharp


# ---------------------------------------------------------------- the authored texture and UV
def test_authored_iris_has_no_uniform_spokes():
    fz = json.loads((ROOT / "contracts/eye/relay-eye-author-frozen-v11.json").read_text("utf-8"))
    from factory.dcc.relay_eye_params import Tracked
    rules = Tracked("author_rules", fz["author_rules"])
    pal = dict(iris_outer=(34, 92, 150), iris_inner=(96, 176, 218), sclera=(243, 241, 238), sclera_shade=(222, 214, 212))
    tex = PR.make_texture(512, 0.012, 0.0055, 0.40, 0.0006, 0.0003, pal, rules)
    r_mid = (0.0055 / 0.012) / (2 * np.pi) * 0.75                             # UV radius at 75 % of the iris radius
    assert M.angular_uniformity(tex, r_mid * 0.9, r_mid * 1.1) < 0.03
    n = 512
    yy, xx = np.mgrid[0:n, 0:n]
    ang = np.arctan2(yy - n / 2, xx - n / 2)
    streak = tex.astype(float) * (1 + 0.3 * np.sign(np.sin(ang * 60)))[..., None]   # 60 uniform spokes: the rejected look
    assert M.angular_uniformity(streak, r_mid * 0.9, r_mid * 1.1) > 0.1


def test_azimuthal_uv_is_nearly_isotropic_on_the_visible_hemisphere():
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(4000, 3))
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    tris = ConvexHull(pts).simplices
    fw = np.array([0.0, 0.0, 1.0])
    uv = PR.eyeball_uv(pts, PR.iris_frame(fw, [0, 1, 0], fw))
    a = M.uv_anisotropy(pts, tris, uv, fw, cos_min=0.0)
    assert a["triangles"] > 500
    assert a["p95"] <= 1.6


# ---------------------------------------------------------------- routing
def test_patch_projection_is_refused_for_every_classification():
    for cls in (ROUTE.PAINTED, ROUTE.REAL):
        with pytest.raises(ROUTE.RoutingRefused):
            ROUTE.require_clean_texture_method(cls, "project_painted_patch")
    assert ROUTE.require_clean_texture_method(ROUTE.PAINTED, PR.TEXTURE_METHOD) == PR.TEXTURE_METHOD


# ---------------------------------------------------------------- per-eye status (610ff75a: 2 inverted triangles beside a PASS right eye)
def test_global_triangle_problem_makes_the_evaluated_side_fail_even_when_unattributed():
    prob = "triangles: 2 invert (oriented normal dot < 0.00; min -0.530)"
    assert Q.derive_eye_status("right", ["right"], [], [prob], {}) == "FAIL"
    assert Q.derive_eye_status("right", ["right"], [], [prob], {"right": [prob]}) == "FAIL"
    assert Q.derive_eye_status("right", ["right"], [], [], {}) == "PASS"
    assert Q.derive_eye_status("left", ["right"], [], [prob], {}) == "NOT_EVALUATED"


def test_a_triangle_problem_owned_by_the_other_side_does_not_fail_this_side():
    prob = "triangles: 2 invert (left)"
    assert Q.derive_eye_status("right", ["left", "right"], [], [prob], {"left": [prob]}) == "PASS"
    assert Q.derive_eye_status("left", ["left", "right"], [], [prob], {"left": [prob]}) == "FAIL"


@pytest.mark.skipif(not REPORT610.exists(), reason="rejected 610ff75a report not present")
def test_610ff75a_report_is_reproduced_as_fail():
    d = json.loads(REPORT610.read_text())
    assert d["eyes"]["right"]["status"] == "PASS" and d["global_problems"]          # the contradiction that was shipped
    assert Q.derive_eye_status("right", ["right"], d["eyes"]["right"]["problems"], d["global_problems"], {}) == "FAIL"


# ---------------------------------------------------------------- negative fixtures on the rejected glbs
@pytest.mark.skipif(not (REJ610 / "relay-eye-author.glb").exists(), reason="rejected glb not present (builds/ is not committed)")
def test_610ff75a_aperture_aspect_is_outside_the_source_tolerance():
    g = G.load(str(REJ610 / "relay-eye-author.glb"))
    v = json.loads((REJ610 / "eye-author-views.json").read_text())["eyes"]["right"]
    R = G.render(g, [0] * len(g["face"]["deltas"]), np.array(v["forward"]), np.array(v["up"]), np.array(v["opening_centre"]), 0.04, 1e-4)
    vis = np.isin(R["label"], [3, 4]) | (R["label"] >= 100)
    assert abs(M.aperture(vis, PX)["aspect"] / SRC_ASPECT - 1.0) > 0.02             # 2.612 vs 2.519 (3.7 % off); the new eye is 0.5 % off


@pytest.mark.skipif(not (REJ9B97 / "relay-eye-author.glb").exists(), reason="rejected glb not present (builds/ is not committed)")
def test_9b97fde0_eyeball_uv_stretching_fails_the_isotropy_limit():
    g = G.load(str(REJ9B97 / "relay-eye-author.glb"))
    v = json.loads((REJ9B97 / "eye-author-views.json").read_text())["eyes"]["right"]
    e = [x for x in g["eyes"] if "Right" in x["name"]][0]
    a = M.uv_anisotropy(e["vertices"], e["tris"], e["uv"], np.array(v["forward"]))
    assert a["max"] > 1.6 and a["p95"] > 3.0


@pytest.mark.skipif(not (REJ610 / "relay-eye-author.glb").exists(), reason="rejected glb not present (builds/ is not committed)")
def test_610ff75a_eyeball_uv_is_isotropic_so_the_uv_was_not_what_failed():
    g = G.load(str(REJ610 / "relay-eye-author.glb"))
    v = json.loads((REJ610 / "eye-author-views.json").read_text())["eyes"]["right"]
    e = g["eyes"][0]
    assert M.uv_anisotropy(e["vertices"], e["tris"], e["uv"], np.array(v["forward"]))["max"] <= 1.6
