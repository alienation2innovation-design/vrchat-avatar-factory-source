"""Feature-weighted control builder: density map, determinism, budget, the declared floor and its refusals, declaration hashes (synthetic head; no capture, no bake)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tools import relay_fidelity_carrier_control as K
from tools import relay_fidelity_featureweighted as FW

ROOT = Path(__file__).resolve().parents[3]


class FakeSource:
    """A dense UV sphere standing in for the approved source head (P, N, F_oriented, median_edge are all the builder needs)."""

    def __init__(self, n_lat=220, n_lon=440, radius=0.1, centre=(0.0, 0.78, 0.0)):
        lat = np.linspace(0.02, np.pi - 0.02, n_lat)
        lon = np.linspace(-np.pi, np.pi, n_lon, endpoint=False)
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        d = np.stack([np.sin(la) * np.sin(lo), np.cos(la), np.sin(la) * np.cos(lo)], -1).reshape(-1, 3)      # +z is the front
        self.P = np.asarray(centre) + radius * d
        self.N = d.copy()
        idx = np.arange(n_lat * n_lon).reshape(n_lat, n_lon)
        a, b = idx[:-1, :], idx[1:, :]
        a2, b2 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
        self.F_oriented = np.concatenate([np.stack([a, b, a2], -1).reshape(-1, 3), np.stack([a2, b, b2], -1).reshape(-1, 3)])
        e = np.linalg.norm(self.P[self.F_oriented[:, 1]] - self.P[self.F_oriented[:, 0]], axis=1)
        self.median_edge = float(np.median(e[e > 0]))


@pytest.fixture(scope="module")
def src():
    return FakeSource()


@pytest.fixture(scope="module")
def geom():
    d = 0.07
    ey = 0.80
    ez = float(np.sqrt(0.1 ** 2 - (d / 2) ** 2 - (ey - 0.78) ** 2))
    return {"eyes": {"left": np.array([d / 2, ey, ez]), "right": np.array([-d / 2, ey, ez])}, "d_io": d, "eye_y": ey, "eye_mid_x": 0.0, "centre_z": 0.0,
            "box_lo": np.array([-0.12, 0.66, -0.12]), "box_hi": np.array([0.12, 0.9, 0.12]), "opening_height_mm": {"left": 13.0, "right": 12.6}, "narrowest_opening_mm": 12.6,
            "cameras_file_sha256": "0" * 64, "cameras_file": FW.CAMERAS_FILE, "face_front_floor_y": 0.66}


def test_density_map_regions(geom):
    d = geom["d_io"]
    pts = np.array([geom["eyes"]["left"],                                                # eye
                    [0.0, geom["eye_y"] - 0.8 * d, 0.09],                                 # mouth
                    [0.6 * d, geom["eye_y"] - 0.4 * d, 0.07],                              # cheek
                    [0.0, geom["eye_y"] + 0.6 * d, 0.07],                                  # forehead
                    [0.0, geom["eye_y"] - 1.9 * d, 0.07],                                  # jaw (below the mouth block, inside the box)
                    [0.0, 0.8, -0.05],                                                     # back of the head: inside the box, behind centre_z
                    [0.0, 0.3, 0.0]])                                                      # body: outside the box
    names = [FW.REGION_NAMES[i] for i in FW.region_ids(pts, geom)]
    assert names == ["eye", "mouth", "cheeks", "forehead", "jaw", "head_other", "body"]


def test_priority_eye_wins_over_cheeks(geom):
    p = np.array([geom["eyes"]["left"] + np.array([0.0, -0.01, 0.0])])
    assert FW.REGION_NAMES[FW.region_ids(p, geom)[0]] == "eye"


def test_feature_weighting_reallocates_triangles(src, geom):
    uniform = {n: 1.0 for n in FW.REGION_NAMES}
    fw = {**uniform, "eye": 0.5, "mouth": 0.6, "body": 3.0}
    mu = FW.decimate_feature_weighted(src, target_vertices=6000, profile=uniform, seed=3, geom=geom)
    mf = FW.decimate_feature_weighted(src, target_vertices=6000, profile=fw, seed=3, geom=geom)
    cu, cf = FW.region_triangle_counts(mu, geom), FW.region_triangle_counts(mf, geom)
    assert cf["eye"] > 1.6 * cu["eye"] and cf["mouth"] > 1.4 * cu["mouth"]
    assert cf["head_other"] < cu["head_other"]                      # a fixed budget: the fine regions take triangles from the rest
    assert abs(len(mf.P) - 6000) / 6000 < 0.03 and abs(len(mu.P) - 6000) / 6000 < 0.03     # the declared budget is honoured


def test_builder_is_deterministic_and_seed_dependent(src, geom):
    a = FW.decimate_feature_weighted(src, target_vertices=4000, profile="fw-a", seed=5, geom=geom)
    b = FW.decimate_feature_weighted(src, target_vertices=4000, profile="fw-a", seed=5, geom=geom)
    c = FW.decimate_feature_weighted(src, target_vertices=4000, profile="fw-a", seed=6, geom=geom)
    assert np.array_equal(a.P, b.P) and np.array_equal(a.F, b.F) and np.array_equal(a.N, b.N)
    assert not (a.P.shape == c.P.shape and np.array_equal(a.P, c.P))


def test_cells_are_declared_per_region(src, geom):
    m = FW.decimate_feature_weighted(src, target_vertices=4000, profile="fw-b", seed=2, geom=geom)
    assert m.info["region_cell_m"]["eye"] < m.info["region_cell_m"]["body"] and m.info["method"] == "feature_weighted_vertex_clustering"
    assert len(m.F) > 0 and m.F.max() < len(m.P)


def test_bad_profile_refused(src, geom):
    with pytest.raises(FW.FeatureWeightedRefused):
        FW.decimate_feature_weighted(src, target_vertices=1000, profile={"eye": 1.0}, seed=1, geom=geom)
    with pytest.raises(FW.FeatureWeightedRefused):
        FW.decimate_feature_weighted(src, target_vertices=1000, profile={**{n: 1.0 for n in FW.REGION_NAMES}, "eye": 0.0}, seed=1, geom=geom)


def test_floor_constants_are_the_ruling():
    assert FW.FLOOR_HEAD_BOX_TRIANGLES == 35_000 and FW.FLOOR_EYE_CELLS == 3.0
    f = FW.floor_declaration()
    assert f["head_box_triangles_min"] == 35_000 and f["eye_cells_min"] == 3.0 and "BELOW" in f["interface_consequence"]
    assert f["schema"].endswith("/2") and "supersedes" in f


def test_floor_refuses_too_few_head_box_triangles(src, geom):
    m = FW.decimate_feature_weighted(src, target_vertices=6000, profile="fw-a", seed=1, geom=geom)       # a small budget: far below 35,000 head-box triangles
    rep = FW.floor_report(m, geom)
    assert rep["head_box_triangles"] < 35_000 and rep["meets_head_box_floor"] is False and rep["meets_floor"] is False
    with pytest.raises(FW.FeatureWeightedRefused, match="head box"):
        FW.enforce_floor(rep, "T")


def test_floor_refuses_too_few_eye_cells(src, geom, monkeypatch):
    monkeypatch.setattr(FW, "FLOOR_HEAD_BOX_TRIANGLES", 100)                                              # isolate the eye term
    coarse_eye = {**{n: 1.0 for n in FW.REGION_NAMES}, "eye": 2.0}
    m = FW.decimate_feature_weighted(src, target_vertices=8000, profile=coarse_eye, seed=1, geom=geom)
    rep = FW.floor_report(m, geom)
    assert rep["meets_head_box_floor"] is True and rep["eye_cells"] < 3.0 and rep["meets_eye_floor"] is False
    with pytest.raises(FW.FeatureWeightedRefused, match="eye opening"):
        FW.enforce_floor(rep, "T")


def test_floor_passes_when_both_terms_hold(src, geom, monkeypatch):
    monkeypatch.setattr(FW, "FLOOR_HEAD_BOX_TRIANGLES", 100)
    fine = {**{n: 1.0 for n in FW.REGION_NAMES}, "eye": 0.3}
    m = FW.decimate_feature_weighted(src, target_vertices=8000, profile=fine, seed=1, geom=geom)
    rep = FW.floor_report(m, geom)
    assert rep["meets_floor"] is True and rep["eye_cells"] >= 3.0
    FW.enforce_floor(rep, "T")                                   # no raise


def test_floor_takes_the_smaller_of_declared_and_measured_eye_cells(src, geom):
    m = FW.decimate_feature_weighted(src, target_vertices=8000, profile="fw-a", seed=1, geom=geom)
    rep = FW.floor_report(m, geom)
    assert rep["eye_cells"] == min(rep["eye_cells_declared"], rep["eye_cells_measured"])


# ---------------------------------------------------------------- the declaration and its hashes (real camera file)
def test_head_box_is_derived_from_the_frozen_cameras_and_hashed():
    g = FW.load_geometry(ROOT)
    raw = (ROOT / FW.CAMERAS_FILE).read_bytes()
    assert g["cameras_file_sha256"] == hashlib.sha256(raw).hexdigest()
    d = json.loads(raw)
    assert g["narrowest_opening_mm"] == min(d["eyes"]["left"]["opening_height_mm"], d["eyes"]["right"]["opening_height_mm"]) == 12.6275
    assert abs(g["box_hi"][1] - d["head"]["top_y"]) < 1e-9 and abs(g["box_lo"][1] - 0.6694122955) < 1e-6          # the face_front lower edge
    assert g["box_lo"][1] < 0.69 < 0.7335                                                                            # the chin and nose tip are inside; the legacy cube (y >= 0.737) excludes them
    dec = FW.head_box_declaration(g)
    assert dec["legacy_cube"]["half_m"] == 0.1 and FW.canon(dec) == FW.canon(FW.head_box_declaration(FW.load_geometry(ROOT)))


def test_declaration_hash_is_stable_and_sensitive(monkeypatch):
    h = FW.declaration(ROOT)["declaration_sha256"]
    assert FW.declaration(ROOT)["declaration_sha256"] == h
    monkeypatch.setattr(FW, "FLOOR_HEAD_BOX_TRIANGLES", 34_999)
    assert FW.declaration(ROOT)["declaration_sha256"] != h
    monkeypatch.undo()
    monkeypatch.setitem(FW.PROFILES["fw-a"], "eye", 0.56)
    assert FW.declaration(ROOT)["declaration_sha256"] != h


def test_declared_carriers_roles():
    cs = {c["id"]: c for c in FW.control_specs()}
    assert [c["polarity"] for c in cs.values()] == ["positive", "positive", "retired_heldout", "retired_heldout", "heldout"]
    assert len({(c["profile"], c["seed"], c["target"]) for c in cs.values()}) == 5
    assert [c["profile"] for c in cs.values() if c["polarity"] == "heldout"] == ["fw-e"]
    assert [c["profile"] for c in cs.values() if c["polarity"] == "positive"] == ["fw-a", "fw-b"]          # the held-out weighting is in neither derivation positive
    assert len({c["seed"] for c in cs.values()}) == 5 and len({c["profile"] for c in cs.values()}) == 5


# ---------------------------------------------------------------- the hooks in the carrier-control tool
def test_control_table_roles():
    t = {c["id"]: c for c in K.control_table(None, None)}
    assert [i for i, c in t.items() if c["polarity"] == "positive"] == [FW.FW_BASE_ID, "FW2_fw_b_37k_seed22", "S1_dent_cheek_6mm_0p25mm", "S2_dent_forehead_8mm_0p25mm", "S3_dent_mouth_corner_6mm_0p2mm",
                                                                         "S4_dent_jaw_12mm_0p2mm"]       # the two feature-weighted derivation carriers and the Phase 4 shallow-dent positives built from the first
    assert [i for i, c in t.items() if c["polarity"] == "heldout"] == ["FW5_fw_e_46k_seed45_heldout"]
    assert {i for i, c in t.items() if c["polarity"] == "legacy"} == {"G01_good_50k_seed1", "G02_good_65k_seed2", "P1_good_90k_seed1", "P4_good_58k_seed4"}
    assert t["X01_probe_40k_seed3_out_of_range"]["polarity"] == "probe"
    assert t["N01_coarser_fw_13k"]["profile"] == "fw-a" and t["N02_coarser_fw_6500"]["profile"] == "fw-a"
    assert K.GOOD_BASE_ID == FW.FW_BASE_ID and K.QUALITY_FLOOR == FW.floor_declaration()


def test_control_set_hash_covers_floor_head_box_and_profiles(monkeypatch):
    h = K.control_set_sha256()
    monkeypatch.setitem(FW.PROFILES["fw-c"], "mouth", 0.56)
    assert K.control_set_sha256() != h
    monkeypatch.undo()
    monkeypatch.setattr(FW, "FLOOR_EYE_CELLS", 2.9)
    assert K.control_set_sha256() != h


def test_derivation_refuses_a_positive_that_fails_the_floor():
    good = {"id": "FWx", "polarity": "positive", "kind": "good", "construction": {"floor": {"meets_floor": True, "meets_head_box_floor": True, "meets_eye_floor": True}}}
    bad = {"id": "FWy", "polarity": "heldout", "kind": "good", "construction": {"floor": {"head_box_triangles": 34_000, "meets_floor": False, "meets_head_box_floor": False, "meets_eye_floor": True}}}
    legacy = {"id": "G01", "polarity": "legacy", "kind": "good", "construction": {}}
    K.enforce_floor([good, legacy])
    with pytest.raises(K.FF.FidelityRefused, match="35000"):
        K.enforce_floor([good, bad])
    with pytest.raises(K.FF.FidelityRefused):
        K.enforce_floor([{"id": "nofloor", "polarity": "positive", "kind": "good", "construction": {}}])


def test_build_good_refuses_a_positive_before_the_expensive_bake(src, geom, monkeypatch):
    monkeypatch.setattr(FW, "load_geometry", lambda root: geom)
    spec = {"id": "FWz", "polarity": "positive", "kind": "good", "profile": "fw-a", "target": 3000, "seed": 1}
    with pytest.raises(FW.FeatureWeightedRefused, match="refused as a positive"):
        K.build_good(src, spec, None, log=lambda *a: None)             # st=None: the reconstruction must never be reached


def test_degraded_carriers_are_keyed_by_their_base_and_reuse_requires_the_same_base():
    class Ctx:
        cams = {"c": 1}
    spec = {"id": "N03", "kind": "positions", "polarity": "negative", "mm": 0.5}
    k1, k2 = K.built_key("N03", spec, "a" * 64, Ctx), K.built_key("N03", spec, "b" * 64, Ctx)
    assert k1 != k2                                                     # a carrier degraded from an earlier base never satisfies a later one
    good = {"id": "G", "kind": "good", "polarity": "positive", "target": 1, "seed": 1, "profile": "fw-a"}
    assert K.built_key("G", good, None, Ctx) == K.built_key("G", good, "x", Ctx)          # a good carrier does not depend on any base
    pr = {"construction": {"spec": K.spec_params(spec), "base_sha": "a" * 64}}
    assert K.reuse_ok(pr, spec, "a" * 64) and not K.reuse_ok(pr, spec, "b" * 64) and not K.reuse_ok(pr, spec, None)
    assert not K.reuse_ok({"construction": {"spec": {"target": 12000, "seed": 1}}}, {**good}, None)     # an old row with different parameters is not reused


# ---------------------------------------------------------------- the held-out guard
def _rows():
    return [{"id": "FW1", "polarity": "positive", "kind": "good", "agg": {}, "construction": {"floor": {"meets_floor": True}}},
            {"id": "N01", "polarity": "negative", "kind": "coarser", "agg": {}}]


class _A:
    alpha = 0.5
    source = "x.glb"

    def __init__(self, exp):
        self.expect_limits_sha256 = exp


class _Ctx:
    eye_views = []


def test_heldout_is_never_measured_without_the_frozen_hash():
    with pytest.raises(K.FF.FidelityRefused, match="expect-limits-sha256"):
        K.heldout_guard(_rows(), _A(None), _Ctx, {}, log=lambda *a: None)


def test_heldout_needs_the_measured_derivation_first():
    with pytest.raises(K.FF.FidelityRefused, match="measured"):
        K.heldout_guard(_rows()[:1], _A("a" * 64), _Ctx, {}, log=lambda *a: None)


def test_heldout_refused_when_the_rederived_limits_differ_and_accepted_when_identical(monkeypatch):
    derived = {"blocks": {"x": 1}, "channel_limits": {"y": 2}}
    monkeypatch.setattr(K, "derive_class", lambda *a, **k: derived)
    frozen = K.C.canon([derived["blocks"], derived["channel_limits"]])
    with pytest.raises(K.FF.FidelityRefused, match="not the frozen limits"):
        K.heldout_guard(_rows(), _A("b" * 64), _Ctx, {}, log=lambda *a: None)
    assert K.heldout_guard(_rows(), _A(frozen), _Ctx, {}, log=lambda *a: None) == frozen


def test_heldout_guard_refuses_a_positive_that_fails_the_floor(monkeypatch):
    monkeypatch.setattr(K, "derive_class", lambda *a, **k: {"blocks": {}, "channel_limits": {}})
    rows = _rows()
    rows[0]["construction"] = {"floor": {"meets_floor": False, "head_box_triangles": 1}}
    with pytest.raises(K.FF.FidelityRefused, match="quality floor"):
        K.heldout_guard(rows, _A("c" * 64), _Ctx, {}, log=lambda *a: None)


def test_no_hardcoded_legacy_base_in_the_run_machinery():
    """A merge once left `startswith("G01")` in the bounded-unit runner, so the negatives would have been rebuilt from the OLD base: the base is GOOD_BASE_ID everywhere."""
    src = (ROOT / "tools" / "relay_fidelity_carrier_control.py").read_text("utf-8")
    assert 'startswith("G01")' not in src
    assert src.count("GOOD_BASE_ID") >= 6


def test_unit_runner_keys_the_good_pack_by_the_declared_base():
    class A:
        isolate_units = True
        unit_cleanup_s = None
    r1, r2 = K.UnitRunner(A, "x", None, print), K.UnitRunner(A, "x", None, print)
    base = next(s for s in K.control_table(None, None) if s["id"] == K.GOOD_BASE_ID)
    r1.set_good(base, "s" * 64)
    r2.set_good({**base, "profile": "fw-b"}, "s" * 64)
    assert r1.good_pack_path != r2.good_pack_path and r1.g01["id"] == K.GOOD_BASE_ID


def test_locate_good_glb_accepts_only_the_cached_bytes(tmp_path):
    d = tmp_path / "calibration" / "synthetic-control" / "B"
    d.mkdir(parents=True)
    (d / "carrier.glb").write_bytes(b"glb-bytes")
    sha = K.C.sha_file(d / "carrier.glb")
    row = {"glb": "calibration/synthetic-control/B/carrier.glb"}
    assert K.locate_good_glb(row, tmp_path, sha) == d / "carrier.glb"
    assert K.locate_good_glb(row, tmp_path, "0" * 64) is None                    # a changed file is never the base
    assert K.locate_good_glb({"glb": "nope.glb"}, tmp_path, sha) is None and K.locate_good_glb({}, tmp_path, sha) is None


def test_coarser_negatives_declare_a_longer_build_unit():
    assert K.build_hard_max({"kind": "coarser"}) == 2400.0 and K.build_est_floor({"kind": "coarser"}) == 900.0
    assert K.build_hard_max({"kind": "good"}) == K.UNIT_DEFAULTS["build_carrier"][1] and K.build_est_floor({"kind": "good"}) == 0.0
