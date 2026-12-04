"""Relay eye semantics: synthetic eye with eyebrow, eyeliner wings and a fused pupil (must pass) + the real data."""
import cv2
import numpy as np
import pytest

from factory.dcc import relay_eye_boundary as E
from factory.dcc import relay_eye_semantics as S
from factory.qa import eye_semantics as Q

N, HALF, RES = 720, 0.036, 1e-4
SKIN, SCLERA, IRIS, BLACK = (190, 140, 110), (245, 245, 245), (50, 130, 180), (10, 10, 15)


def _upper(x):
    return 5.0 * (1 - (x / 14.0) ** 2) - 1.0 * np.exp(-(x / 3.5) ** 2)


def _lower(x):
    return -4.0 * (1 - (x / 14.0) ** 2)


def synthetic_chart(fused=False, seed=5):
    g = (np.arange(N) + 0.5) * RES * 1000 - HALF * 1000
    X, Y = np.meshgrid(g, g)
    paint = (np.abs(X) <= 14) & (Y <= _upper(X)) & (Y >= _lower(X))
    lid = (np.abs(X) <= 17.5) & (Y > _upper(X) - (np.abs(X) > 14) * 1.5) & (Y <= _upper(X) + 3.5) & ~paint
    brow = (np.abs(X) <= 12) & (Y >= _upper(X) + 8.5) & (Y <= _upper(X) + 10.5)
    img = np.empty((N, N, 3), np.float32)
    img[:] = SKIN
    img[lid | brow] = BLACK
    img[paint] = SCLERA
    c = (1.0, 0.0)
    iris = paint & (np.hypot(X - c[0], Y - c[1]) < 4.4)
    img[iris] = IRIS
    if fused:      # the black pupil reaches up into the lid band: the lid edge is invisible there
        img[(np.hypot(X - 1, Y - 1.6) < 3.4) & (Y <= _upper(X) + 0.6) & (Y >= _lower(X))] = BLACK
    else:
        img[paint & (np.hypot(X - c[0], Y - c[1] + 0.5) < 1.5)] = BLACK
    img = cv2.GaussianBlur(img, (0, 0), 3.0)
    img += np.random.default_rng(seed).normal(0, 1.5, img.shape).astype(np.float32)
    return dict(rgb=img, valid=np.ones((N, N), bool), half=HALF, res=RES, n=N)


def run_synth(fused):
    chart = synthetic_chart(fused)
    gen = E.extract_generator(chart, None)
    ver = E.verifier_segment(chart)
    vb = E.verifier_boundaries(ver, chart)
    cur = S.aperture_curves(gen, chart)
    sg = S.semantic_generator(chart, gen, cur)
    sv = S.semantic_verifier(chart, ver, vb)
    return chart, gen, ver, vb, cur, sg, sv


@pytest.fixture(scope="module")
def synth():
    return run_synth(False)


@pytest.fixture(scope="module")
def synth_fused():
    return run_synth(True)


def _vq(sv):
    m = sv["masks"]
    return dict(lid=m["upper_lid"], sclera=m["sclera"], iris=m["iris"], pupil=m["pupil"])


def test_synthetic_eyebrow_is_its_own_stationary_component(synth):
    chart, _, _, _, _, sg, sv = synth
    g = sg["masks"]
    assert g["eyebrow"].sum() * 0.01 > 20 and (g["eyebrow"] & g["upper_lid"]).sum() == 0
    probs, m = Q.check_semantic_separation(g, sv["masks"], RES)
    assert probs == [] and m["eyebrow_to_lid_gap_mm"] > 3


def test_synthetic_lid_is_the_full_filled_band_with_wings(synth):
    chart, gen, _, _, _, sg, sv = synth
    lid = sg["masks"]["upper_lid"]
    g = (np.arange(N) + 0.5) * RES * 1000 - HALF * 1000
    X, Y = np.meshgrid(g, g)
    assert (lid & (X > 14.8) & (X < 16.8)).sum() > 100 and (lid & (X < -14.8) & (X > -16.8)).sum() > 100     # canthus wings kept
    probs, m = Q.check_lid_completeness(lid, sv["masks"]["upper_lid"], (gen["apex_low"][0], gen["apex_high"][0]), RES, HALF)
    assert probs == [], m
    # thickness: the lid is about 3.5 mm thick over the middle of the eye
    col = lid[:, np.argmin(abs(g - 6.0))]
    assert 3.0 < col.sum() * 0.1 < 4.2


def test_synthetic_pupil_is_enclosed_dark_not_lid(synth):
    chart, _, _, _, _, sg, sv = synth
    g = sg["masks"]
    assert 4.5 < g["pupil"].sum() * 0.01 < 10 and (g["pupil"] & g["upper_lid"]).sum() == 0
    assert (g["pupil"] & sv["masks"]["pupil"]).sum() > 0.6 * sv["masks"]["pupil"].sum()


def test_synthetic_all_semantic_gates_pass(synth):
    chart, gen, _, _, cur, sg, sv = synth
    ctl = S.control_points(gen)
    r = Q.eye_semantics_problems(sg["masks"], sv["masks"], RES, HALF, (gen["apex_low"][0], gen["apex_high"][0]), controls=ctl,
                                 curves=dict(upper=cur["upper"], lower=cur["lower"], apex_low_y=gen["apex_low"][1], apex_high_y=gen["apex_high"][1]),
                                 spans_x=cur["bridged_spans_x"], arch_info=cur["arch"]["info"])
    assert r["problems"] == []
    assert len(ctl["upper"]) > 10 and len(ctl["lower"]) > 10


def test_fused_pupil_arch_and_dotted_points_bug(synth_fused):
    chart, gen, ver, vb, cur, sg, sv = synth_fused
    assert cur["bridged_idx"].any() and all(i["mode"] in ("C2-quintic", "measured-edge") for i in cur["arch"]["info"])
    ctl = S.control_points(gen)
    vq = _vq(sv)
    apexes = [gen["apex_low"], gen["apex_high"]]
    probs, m = Q.check_control_points(ctl["upper"], cur["upper"], vq, "upper", HALF, RES, apexes)
    assert probs == [], probs
    # what v2 exported: every used OR bridged column's RAW crossing.  Over a fused pupil that is iris | pupil.
    f = gen["upper"]
    pick = np.arange(0, len(f["x"]), 10)
    keep = (f["used"] | f["bridged"])[pick]
    v2_pts = np.stack([f["x"][pick], f["y"][pick]], 1)[keep]
    probs, m = Q.check_control_points(v2_pts, cur["upper"], vq, "upper", HALF, RES, apexes)
    assert len(m["failing"]) >= 3 and any("inside the eyeball" in p for p in probs)
    # the new control points never include a bridged column
    assert not any(((np.abs(ctl["upper"][:, 0:1] - f["x"][f["bridged"]][None, :]) < 1e-9).any(1)))


def test_arch_is_c2_quintic_with_matching_tangent():
    xa, xb = 0.0, 0.01
    x = np.linspace(xa, xb, 11)
    y = S.quintic_hermite(xa, xb, 0.002, -0.1, 30.0, 0.0015, 0.2, -10.0, x)
    assert y[0] == pytest.approx(0.002) and y[-1] == pytest.approx(0.0015)
    h = 1e-6
    d = (S.quintic_hermite(xa, xb, 0.002, -0.1, 30.0, 0.0015, 0.2, -10.0, np.array([xa + h, xa + 2 * h])) - 0.002) / h
    assert d[0] == pytest.approx(-0.1, abs=1e-3)


# ----------------------------------------------------------- real Relay data

@pytest.fixture(scope="module")
def real():
    from tools import relay_eye_boundary as T
    if not all(p.exists() for p in (T.SOURCE, T.TARGET, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)):
        pytest.skip("Relay source/budget models or eye parameters are not present")
    world = E.load_world(T.SOURCE, T.SOURCE_SHA, T.TARGET, T.TARGET_SHA, T.PARAMS, T.REGISTRATION, T.OLD_OVERLAY)
    out = {}
    for side in ("left", "right"):
        r = S.analyze_semantics(world, side)
        out[side] = (r, S.blink_analysis(r, world))
    return world, out


def _gates(r, b, plan="planned"):
    a = r["a"]
    ch, cur, g = a["chart"], r["curves"], a["gen"]
    assign, split = (b["plan_assign"], b["plan_split"]) if plan == "planned" else (b["naive_assign"], [])
    return Q.eye_semantics_problems(
        r["sem_gen"]["masks"], r["sem_ver"]["masks"], ch["res"], ch["half"], (g["apex_low"][0], g["apex_high"][0]), controls=r["controls"],
        curves=dict(upper=cur["upper"], lower=cur["lower"], apex_low_y=g["apex_low"][1], apex_high_y=g["apex_high"][1]),
        spans_x=cur["bridged_spans_x"], arch_info=cur["arch"]["info"], class_px=b["class_px"], tri_px=b["tri_px"],
        assignment=assign, split_plan=split, cut_path=b["cut_path"])


def test_real_semantic_gates_and_planned_blink_pass_for_both_eyes(real):
    _, an = real
    for side, (r, b) in an.items():
        res = _gates(r, b)
        assert res["problems"] == [], (side, res["problems"])
        m = res["metrics"]
        assert m["separation"]["eyebrow_in_lid_px"] == 0 and m["blink"]["eyebrow_in_moving_set"] == 0
        assert m["blink"]["lid_transfer_coverage"] > 0.999
        assert m["control_upper"]["failing"] == [] and m["control_lower"]["failing"] == []


def test_real_naive_blink_plan_fails_and_partial_triangles_are_reported(real):
    _, an = real
    for side, (r, b) in an.items():
        res = _gates(r, b, plan="naive")
        assert any("partially covered" in p for p in res["problems"]) and any("stationary face" in p for p in res["problems"]), side
        m = res["metrics"]["blink"]
        assert m["partial_count"] > 10 and m["unplanned_partial_count"] == m["partial_count"]
        assert len(b["cut_path"]) > 50                                                  # the cut path on the budget surface
        assert all(0 < p["coverage"] < 1 or p["texels"] > 0 for p in m["partial_triangles"])


def test_real_v2_dotted_points_fail_the_two_sided_test(real):
    _, an = real
    for side, (r, b) in an.items():
        a = r["a"]
        diag = S.v2_landmark_diagnosis(a)
        assert diag["inside_interior_bridged"] >= 5 and diag["inside_interior"] == diag["inside_interior_bridged"], (side, diag)


def test_real_eyebrow_never_in_lid_and_bridged_spans_are_arches(real):
    _, an = real
    for side, (r, b) in an.items():
        g, v = r["sem_gen"]["masks"], r["sem_ver"]["masks"]
        assert (g["eyebrow"] & g["upper_lid"]).sum() == 0 and (v["eyebrow"] & g["upper_lid"]).sum() == 0
        modes = [i["mode"] for i in r["curves"]["arch"]["info"]]
        assert "C2-quintic" in modes and "linear-fallback" not in modes


def test_real_sides_independent(real):
    _, an = real
    L, R = an["left"][0]["curves"]["upper"], an["right"][0]["curves"]["upper"]
    assert np.abs(L - R * np.array([-1, 1])).max() > 1e-4 and np.abs(L - R).max() > 1e-4
