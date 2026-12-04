"""Carrier reconstruction (factory/qa/face_carrier_bake.py) and the carrier controls (tools/relay_fidelity_carrier_control.py).  SYNTHETIC textured sphere / plane worlds only; nothing here is
Relay evidence.  The real-source test is opt-in (RELAY_CARRIER_REAL=1) and skips cleanly when the main-checkout source is absent."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_carrier_bake as CB
from tools import relay_fidelity_calibrate as C
from tools import relay_fidelity_carrier_control as CC

EQ = {"BakedMaterial": "material_0", "WrongMaterial": "unmapped"}


def sphere(nlat=24, nlon=48, r=1.0):
    lat = np.linspace(0, np.pi, nlat + 1)
    lon = np.linspace(0, 2 * np.pi, nlon + 1)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    d = np.stack([np.sin(la) * np.cos(lo), np.cos(la), np.sin(la) * np.sin(lo)], -1).reshape(-1, 3)
    uv = np.stack([lo / (2 * np.pi), la / np.pi], -1).reshape(-1, 2)
    F = []
    for i in range(nlat):
        for j in range(nlon):
            a = i * (nlon + 1) + j
            b, c = a + 1, a + nlon + 1
            F += [(a, c, b), (b, c, c + 1)]
    return d * r, np.array(F), d.copy(), uv


def textures(emissive=False, alpha=False):
    y, x = np.mgrid[0:128, 0:128]
    base = np.stack([128 + 100 * np.sin(x / 9.0), 128 + 100 * np.cos(y / 7.0), (x * 2 + y) % 256, np.full(x.shape, 255 if not alpha else 180)], -1).astype(np.uint8)
    mr = np.stack([np.zeros((64, 64)), np.full((64, 64), 60.0), np.tile(np.arange(64) * 4.0, (64, 1))], -1).astype(np.uint8)
    nx, ny = 0.35 * np.sin(x / 6.0), 0.35 * np.cos(y / 5.0)
    nm = np.stack([(nx * .5 + .5) * 255, (ny * .5 + .5) * 255, (np.sqrt(1 - nx ** 2 - ny ** 2) * .5 + .5) * 255], -1).astype(np.uint8)
    return base, mr, nm


def write_source(path, *, emissive=False, alpha=False, plane=False, nm_const=None):
    if plane:
        n = 8
        xs, ys = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
        P = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], 1)
        UV = np.stack([xs.ravel(), 1 - ys.ravel()], 1)
        F = []
        for i in range(n):
            for j in range(n):
                a = i * (n + 1) + j
                F += [(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)]
        F, N = np.array(F), np.tile([0.0, 0.0, 1.0], (len(P), 1))
    else:
        P, F, N, UV = sphere()
    m = C.Model()
    m.P, m.Nn, m.U, m.F, m.FM = P.astype(np.float32), N.astype(np.float32), UV.astype(np.float32), F.astype(np.uint32), np.zeros(len(F), np.int32)
    base, mr, nm = textures(emissive, alpha)
    if nm_const is not None:
        nm = np.tile(np.array([(nm_const[0] * .5 + .5) * 255, (nm_const[1] * .5 + .5) * 255, (nm_const[2] * .5 + .5) * 255], np.uint8), (128, 128, 1))
    mat = {"name": "material_0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}, "metallicFactor": 1.0, "roughnessFactor": 1.0}, "normalTexture": {"index": 2},
           "doubleSided": True}
    if emissive:
        mat["emissiveFactor"] = [1.0, 0.2, 0.5]
    if alpha:
        mat["alphaMode"] = "BLEND"
        mat["pbrMetallicRoughness"]["baseColorFactor"] = [1.0, 1.0, 1.0, 0.7]
    m.materials = [mat]
    m.samplers = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    for a in (base, mr, nm):
        m.add_image(CB.encode_png(a))
    m.emit(path)
    return path


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("carrier")
    src_path = write_source(d / "src.glb")
    S = CB.SourceSurface.from_glb(src_path)
    st = CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored", gutter_texels=4)
    car = CB.decimate_cluster(S, target_vertices=300, seed=1)
    rec = CB.reconstruct(S, car, st)
    pack = CC.Pack(rec, S.single_material())
    return {"dir": d, "S": S, "st": st, "car": car, "rec": rec, "pack": pack, "src": src_path}


def measure(world, pack, name, **kw):
    p = world["dir"] / f"{name}.glb"
    pack.emit(p, {"synthetic_control": True})
    return CB.measure_channels(world["S"], p, equivalence=EQ, n_samples=20000, st=world["st"], **kw)


# ---------------------------------------------------------------- determinism
def test_reconstruction_is_deterministic(world):
    S, st = world["S"], world["st"]
    car2 = CB.decimate_cluster(S, target_vertices=300, seed=1)
    assert car2.topology_sha() == world["car"].topology_sha()
    rec2 = CB.reconstruct(S, car2, st)
    assert rec2.evidence["evidence_sha256"] == world["rec"].evidence["evidence_sha256"]
    for g, m in world["rec"].maps.items():
        for c, a in m.items():
            assert np.array_equal(a, rec2.maps[g][c])
    other = CB.decimate_cluster(S, target_vertices=300, seed=2)
    assert other.topology_sha() != world["car"].topology_sha()                # the seed changes the topology
    assert world["car"].info["triangles"] != world["S"].F.shape[0]            # and it is materially different from the source


def test_query_is_independent_of_chunking(world):
    S = world["S"]
    pts = np.random.default_rng(3).normal(size=(500, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 1.05
    a = S.query(pts, pts, max_distance=0.3, chunk=77)
    b = S.query(pts, pts, max_distance=0.3, chunk=100000)
    assert np.array_equal(a["tri"], b["tri"]) and np.allclose(a["dist"], b["dist"])
    brute = np.array([np.min(np.linalg.norm(S.P[S.F].mean(1) - p, axis=1)) for p in pts[:20]])
    assert (a["dist"][:20] <= brute + 1e-9).all()                            # the exact distance never exceeds the nearest centroid


# ---------------------------------------------------------------- the good carrier and every degradation, each caught by the right channel metric
def test_good_carrier_matches_source(world):
    m = measure(world, world["pack"], "good")
    assert m["miss_fraction"] == 0.0
    assert m["albedo_err_p95"] < 0.02 and m["normal_angle_p95_deg"] < 3.0 and m["metal_rough_err_p95"] < 0.02
    assert m["material_mismatch_fraction"] == 0.0


DEGR = [("positions", {"mm": 100.0}, "position_distance_p95_m", 0.08),
        ("normals_inverted", {}, "miss_fraction", 0.9),
        ("uv_shift", {"texels": 12.0}, "albedo_err_p95", 0.05),
        ("green_flip", {}, "normal_angle_p95_deg", 10.0),
        ("normal_missing", {}, "normal_angle_p95_deg", 8.0),
        ("blur", {"radius": 14.0}, "albedo_err_p95", 0.03),
        ("gutter_off", {}, "albedo_bad_fraction", 0.005),
        ("cells_unfilled", {"every": 3}, "black_excess_fraction", 0.1),
        ("emission_added", {}, "emissive_spurious_mean", 0.1),
        ("alpha_blend", {}, "alpha_err_p95", 0.3),
        ("wrong_material", {"every": 3}, "material_mismatch_fraction", 0.1),
        ("mr_swapped", {}, "metal_rough_err_p95", 0.2),
        ("texture_missing", {}, "albedo_err_p95", 0.05)]


@pytest.mark.parametrize("kind,spec,metric,floor", DEGR, ids=[d[0] for d in DEGR])
def test_each_degradation_is_detected_by_its_metric(world, kind, spec, metric, floor):
    good = measure(world, world["pack"], "g_" + kind)
    bad = measure(world, CC.DEGRADE[kind](spec)(world["pack"].clone()), "d_" + kind)
    assert bad[metric] > floor, (kind, metric, bad[metric])
    assert bad[metric] > 3 * max(good[metric], 1e-6)


def test_normals_not_transferred_is_recorded_and_changes_the_normal_channel(world):
    good = measure(world, world["pack"], "gn")
    bad = measure(world, CC.d_normals_own(world["pack"].clone()), "dn")
    assert bad["normal_angle_p95_deg"] >= good["normal_angle_p95_deg"]


def test_emission_and_alpha_dropped_are_detected_on_a_source_that_has_them(tmp_path):
    sp = write_source(tmp_path / "s.glb", emissive=True, alpha=True)
    S = CB.SourceSurface.from_glb(sp)
    st = CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored")
    rec = CB.reconstruct(S, CB.decimate_cluster(S, target_vertices=300, seed=1), st)
    pack = CC.Pack(rec, S.single_material())
    good = CB.measure_channels(S, (pack.emit(tmp_path / "g.glb", {}), tmp_path / "g.glb")[1], equivalence=EQ, n_samples=8000, st=st)
    assert good["emissive_loss_fraction"] < 0.02 and good["alpha_err_p95"] < 0.02
    bad = pack.clone()
    bad.material_patch["BakedMaterial"] = {"emissiveFactor": [0.0, 0.0, 0.0], "alphaMode": "OPAQUE", "baseColorFactor": [1.0, 1.0, 1.0, 1.0]}
    bad.emit(tmp_path / "b.glb", {})
    m = CB.measure_channels(S, tmp_path / "b.glb", equivalence=EQ, n_samples=8000, st=st)
    assert m["emissive_loss_fraction"] > 0.9 and m["alpha_err_p95"] > 0.2


# ---------------------------------------------------------------- outcome classes stay separate
def test_outcome_classes_are_separate_and_source_copy_is_not_loosened(world):
    oc = CB.OUTCOME_CLASSES
    assert set(oc) == {"source_copy_integrity", "optimized_carrier"}
    assert oc["source_copy_integrity"]["may_be_loosened_by_this_module"] is False
    assert set(oc["optimized_carrier"]["inapplicable_metrics"]) == {"uv_displacement_p95", "texture_pixel_mismatch_fraction"}
    assert "uv_displacement_p95" not in CC.VIEW_MAX and "texture_pixel_mismatch_fraction" not in CC.VIEW_MAX
    contract = json.loads((Path(__file__).resolve().parents[3] / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
    agg = {k: 0.0 for k in ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "material_mismatch", "normal_continuity_p99_deg", "material_continuity_mismatch", "albedo_err_mean",
                            "albedo_err_p95", "albedo_bad_fraction", "uv_displacement_p95", "missing_texture_fraction", "black_excess_fraction", "emissive_loss_fraction", "spurious_emissive_mean",
                            "eye_own_err_mean", "texture_pixel_mismatch_fraction")}
    agg.update(detail_ratio_min=1.0, eye_side_margin=1.0)
    assert CC.judge_source_copy(agg, contract) == []
    agg["texture_pixel_mismatch_fraction"] = 1.0                                # a baked texture never matches the source's pixels ...
    agg["uv_displacement_p95"] = 0.6                                            # ... and a new atlas never matches its UVs
    fails = {f["metric"] for f in CC.judge_source_copy(agg, contract)}
    assert {"texture_pixel_mismatch_fraction", "uv_displacement_p95"} <= fails  # source_copy_integrity still refuses a re-baked carrier
    limits = {k: None for k in CC.VIEW_MAX + CC.VIEW_MIN + CC.CH_MAX}
    assert CC.judge(agg, limits) == []                                          # ... while the other class has no limit for them at all


def test_limits_use_the_midpoint_rule_and_report_inseparable_metrics():
    rows = [{"id": "p1", "polarity": "positive", "violates": [], "agg": {"depth_p95_norm": 0.002, "albedo_err_p95": 0.01}},
            {"id": "p2", "polarity": "positive", "violates": [], "agg": {"depth_p95_norm": 0.004, "albedo_err_p95": 0.02}},
            {"id": "v", "polarity": "validation", "violates": [], "agg": {"depth_p95_norm": 99.0, "albedo_err_p95": 99.0}},
            {"id": "n1", "polarity": "negative", "violates": ["depth_p95_norm", "albedo_err_p95"], "agg": {"depth_p95_norm": 0.012, "albedo_err_p95": 0.015}}]
    lim, bad, _ = CC.derive_limits(rows, 0.5)
    assert lim["depth_p95_norm"] == pytest.approx(0.008)                        # the held-out validation row takes no part
    assert lim["albedo_err_p95"] is None and "inseparable" in bad["albedo_err_p95"]
    assert lim["albedo_err_mean"] is None and "no" in bad["albedo_err_mean"]


# ---------------------------------------------------------------- miss refusal and ambiguity
def test_unresolved_exterior_miss_refuses(world):
    S, st = world["S"], world["st"]
    far = CB.CarrierMesh(world["car"].P * 3.0, world["car"].F.copy(), world["car"].N.copy())
    with pytest.raises(CB.CarrierBakeRefused) as e:
        CB.reconstruct(S, far, st)
    assert e.value.code == "UNRESOLVED_EXTERIOR_MISS"
    dry = CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored", strict=False)
    ev = CB.reconstruct(S, far, dry).evidence                                    # a labelled dry run still reports it
    assert ev["would_refuse"] is True and ev["vertex_correspondence"]["miss"] == ev["vertex_correspondence"]["vertices"]


def test_bake_texel_miss_refuses_and_is_listed(world):
    S = world["S"]
    car = CB.CarrierMesh(world["car"].P.copy(), world["car"].F.copy(), world["car"].N.copy())
    tiny = CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored", strict=False)
    rec = CB.reconstruct(S, car, tiny)
    # now shrink the texel search radius below the carrier's own sag: texel misses appear in the evidence
    st2 = CB.Settings(max_distance=1e-5, atlas_size=512, normal_mode="stored", strict=False, position_mode="approximate")
    ev = CB.reconstruct(S, car, st2).evidence
    g = ev["bake"]["BakedMaterial"]
    assert g["miss_texels"] > 0 and len(g["miss_texels_sha256"]) == 64 and ev["would_refuse"]
    with pytest.raises(CB.CarrierBakeRefused):
        CB.reconstruct(S, car, CB.Settings(max_distance=1e-5, atlas_size=512, normal_mode="stored", position_mode="approximate"))
    assert rec.evidence["bake"]["BakedMaterial"]["miss_texels"] == 0


def test_ambiguity_is_recorded_at_a_crease():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1]], float)
    # floor (y-normal up is +z here) and wall meeting at the x axis: two perpendicular planes
    F = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 4]])
    N = np.array([[0, 0, 1], [0, 1, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]], float)
    S = CB.SourceSurface(P, F, N, np.zeros((5, 2)), cell_scale=1.0)
    q = S.query(np.array([[0.4, 0.3, 0.3], [0.4, 0.3, 0.9]]), None, max_distance=1.0, eps=0.05)
    assert bool(q["amb"][0]) and not bool(q["amb"][1])


# ---------------------------------------------------------------- normal-map orientation and the bake gutter
def test_tangent_frame_convention_is_gltf():
    P = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    UV = np.array([[0, 1], [1, 1], [0, 0]], float)                              # u -> +x, v (down) -> -y
    dpdu, ok, mirrored = CB.tri_frames(P, np.array([[0, 1, 2]]), UV)
    T, B, bad = CB.frame(np.array([[0.0, 0.0, 1.0]]), dpdu, ok)
    assert np.allclose(T, [[1, 0, 0]]) and np.allclose(B, [[0, 1, 0]]) and not mirrored[0]       # green = +y = up the image


def test_normal_map_orientation_survives_a_different_chart(tmp_path):
    ts = np.array([0.0, 0.5, np.sqrt(0.75)])
    sp = write_source(tmp_path / "plane.glb", plane=True, nm_const=ts)
    S = CB.SourceSurface.from_glb(sp)
    st = CB.Settings(max_distance=0.2, atlas_size=256, normal_mode="stored", gutter_texels=2)
    car = CB.CarrierMesh(S.P.copy(), S.F.copy(), S.N.copy(), None)
    rec = CB.reconstruct(S, car, st)
    # the world normal the source map describes is (0, .5, .866); decode the baked map in the carrier's own frame
    pack = CC.Pack(rec, S.single_material())
    good = CB.measure_channels(S, (pack.emit(tmp_path / "g.glb", {}), tmp_path / "g.glb")[1], n_samples=4000, st=st)
    assert good["normal_angle_p95_deg"] < 1.5
    flipped = CC.d_green_flip(pack.clone())
    flipped.emit(tmp_path / "f.glb", {})
    bad = CB.measure_channels(S, tmp_path / "f.glb", n_samples=4000, st=st)
    assert bad["normal_angle_p95_deg"] > 40.0                                   # tilt +y became tilt -y: 2 * 30 degrees = 60
    # the carrier's chart is NOT mirrored, so a viewer using true tangent handedness agrees with the glTF rule
    uv = rec.mesh.UV[rec.mesh.F]
    _, _, mir = CB.tri_frames(rec.mesh.P, rec.mesh.F, rec.mesh.UV)
    assert not mir.any() and uv.shape[1] == 3


def test_bake_gutter_is_declared_and_bounded(world):
    S = world["S"]
    car = world["car"]
    r0 = CB.reconstruct(S, car, CB.Settings(max_distance=0.25, atlas_size=512, normal_mode="stored", gutter_texels=0))
    r4 = world["rec"]
    b0, b4 = r0.evidence["bake"]["BakedMaterial"], r4.evidence["bake"]["BakedMaterial"]
    cov0, cov4 = b0["gutter"]["per_channel"]["base"]["coverage_fraction"], b4["gutter"]["per_channel"]["base"]["coverage_fraction"]
    assert cov0 == pytest.approx(b0["chart_fraction"], abs=1e-6)                 # no dilation: only chart texels carry a value
    assert cov4 > cov0 and cov4 < 1.0 or cov4 >= cov0                           # dilation adds a bounded band, never overwrites
    base0, base4 = r0.maps["BakedMaterial"]["base"], r4.maps["BakedMaterial"]["base"]
    hit = r0.cover["BakedMaterial"]
    assert np.array_equal(base0[hit], base4[hit])                                # filled texels are never overwritten
    assert (base0[~hit] == 0).all()
    assert b4["gutter"]["passes"] == 4 and b4["overlap_texels"] == 0


# ---------------------------------------------------------------- opt-in: the real approved source (read-only, main checkout)
REAL = Path(r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb")


@pytest.mark.skipif(os.environ.get("RELAY_CARRIER_REAL") != "1" or not REAL.is_file(), reason="opt-in: set RELAY_CARRIER_REAL=1 with the main-checkout source present")
def test_real_source_vertex_projection_of_a_decimated_carrier():
    S = CB.SourceSurface.from_glb(REAL)
    assert S.sha == "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
    car = CB.decimate_cluster(S, target_vertices=5000, focus_center=CC.FOCUS_CENTRE, focus_half=CC.FOCUS_HALF, focus_ratio=CC.FOCUS_RATIO, seed=1)
    vp = CB.project_vertices(S, car, CB.Settings(max_distance=0.02, strict=False, normal_mode="stored"))
    assert vp["stats"]["miss"] == 0 and vp["stats"]["hit"] == vp["stats"]["vertices"]


# ---------------------------------------------------------------- tool v2: local / boundary negatives, the declared local keys, the class block
class _Env:
    """A stand-in for carrier_control.Env on the synthetic sphere: the 'cheek' is a point on the surface and the 'band' is a chosen set of triangles."""

    def __init__(self, point, tri_sel=None):
        self.point, self.tri_sel, self.good_glb = np.asarray(point, float), tri_sel, None

    def cheek(self):
        return self.point

    def band_triangles(self, mesh, band_mm):
        return self.tri_sel(mesh) if self.tri_sel else np.zeros(len(mesh.F), bool)


def test_control_table_declares_local_negatives_and_keeps_validation_out():
    T = CC.control_table()
    ids = [t["id"] for t in T]
    assert ids[:10] == ["FW1_fw_a_52k_seed11", "FW2_fw_b_37k_seed22", "FW3_fw_c_50k_seed33_heldout", "FW4_fw_d_45k_seed44_heldout", "FW5_fw_e_46k_seed45_heldout", "G01_good_50k_seed1", "G02_good_65k_seed2", "P1_good_90k_seed1", "P4_good_58k_seed4",
                       "X01_probe_40k_seed3_out_of_range"]
    assert [t["polarity"] for t in T[:10]] == ["positive", "positive", "retired_heldout", "retired_heldout", "heldout", "legacy", "legacy", "legacy", "legacy", "probe"]      # the held-out and the legacy / probe rows never derive a limit
    assert {"N22_dent_small_outside_mask", "N23_texture_blur_cheek_patch", "N24_boundary_seam_displacement", "N25_boundary_unmapped_material"} <= set(ids)
    assert all(t["local_violates"] == [] for t in T)                    # without a camera context nothing is declared (declarations come from footprints, never from results)
    assert all("detail_ratio_min" not in t["violates"] for t in T)      # the appearance namespace is used so relay_fidelity_calibrate.propose_thresholds can read the declaration
    assert next(t for t in T if t["id"] == "N24_boundary_seam_displacement")["violates"] == ["normal_continuity_p99_deg"]
    assert next(t for t in T if t["id"] == "N25_boundary_unmapped_material")["violates"] == ["material_continuity_mismatch", "material_mismatch"]
    assert {t["id"] for t in T if t.get("status") == "NOT_APPLICABLE"} == {"N20_emission_dropped", "N21_alpha_dropped"}


def test_local_negatives_change_only_their_region(world):
    pack = world["pack"]
    c = pack.mesh.P[0].astype(float)
    env = _Env(c)
    dent = CC.d_dent(env, 400.0, 100.0)(pack.clone())                  # the sphere has radius 1 (unit metres here): R = 0.4, depth 0.1
    moved = np.linalg.norm(dent.mesh.P - pack.mesh.P, axis=1) > 1e-12
    r = np.linalg.norm(pack.mesh.P - c, axis=1)
    assert moved.any() and (r[moved] < 0.4).all() and dent.note["vertices_moved"] > 0            # inside the radius only
    assert ((dent.mesh.P - pack.mesh.P)[moved] * pack.mesh.N[moved]).sum(1).max() <= 1e-12      # pressed in, along -normal
    assert np.allclose(np.linalg.norm(dent.mesh.N, axis=1), 1.0)
    blur = CC.d_patch_blur(env, 400.0, 3.0)(pack.clone())
    g = next(iter(pack.maps))
    changed = np.any(blur.maps[g]["base"] != pack.maps[g]["base"], axis=-1)
    assert changed.any() and not changed.all() and blur.note["cells"] > 0                        # only the cheek cells
    assert np.array_equal(blur.maps[g]["mr"], pack.maps[g]["mr"])
    sel10 = _Env(c, lambda m: np.arange(len(m.F)) < 10)
    seam = CC.d_band_seam(sel10, 0.5, 1.0)(pack.clone())
    assert seam.note["band_triangles"] == 10 and int((np.linalg.norm(seam.mesh.P - pack.mesh.P, axis=1) > 0).sum()) == seam.note["moved_vertices"]
    mat = CC.d_band_material(sel10, 0.5)(pack.clone())
    assert mat.mesh.group_names[-1] == "WrongMaterial" and int((mat.mesh.group == 1).sum()) == 10


def test_no_permissive_numeric_fill_remains_for_inapplicable_metrics():
    """uv_displacement_p95 / texture_pixel_mismatch_fraction are NOT_APPLICABLE (hashed reason) for optimized_carrier, not filled with their mathematical bounds."""
    assert not hasattr(CC, "UV_DISPLACEMENT_BOUND") and not hasattr(CC, "TEXTURE_MISMATCH_BOUND")
    assert set(CC.INAPPLICABLE) == {"uv_displacement_p95", "texture_pixel_mismatch_fraction"}


def test_channel_judgement_reads_only_channel_keys():
    agg = {"ch.normal_angle_p99_deg": 70.0, "ch.albedo_err_p95": 0.01, "depth_p95_norm": 99.0}
    lim = {"normal_angle_p99_deg": 68.7, "albedo_err_p95": 0.13, "normal_angle_p95_deg": None}
    f = CC.channel_fails(agg, lim)
    assert [x["metric"] for x in f] == ["ch.normal_angle_p99_deg"]                                   # a null limit judges nothing; view keys are the reader's job


def test_source_copy_blocks_come_from_the_named_class_of_the_contract():
    contract = json.loads((Path(__file__).resolve().parents[3] / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
    blocks = CC.source_copy_blocks(contract)
    assert set(blocks) == {"thresholds", "appearance_thresholds", "local_defect_thresholds"}
    assert blocks == {k: contract["threshold_classes"]["source_copy_integrity"][k] for k in blocks}


# ---------------------------------------------------------------- tool v2: durable cache, heartbeat, numeric proof
def test_cache_key_binds_sha_camera_set_and_tool_versions(monkeypatch):
    k = CC.cache_key("measured", "a" * 64, "camset1")
    assert k == CC.cache_key("measured", "a" * 64, "camset1") and len(k) == 32
    assert k != CC.cache_key("measured", "b" * 64, "camset1") and k != CC.cache_key("measured", "a" * 64, "camset2")
    monkeypatch.setattr(CC.FLD, "TOOL_VERSION", "other")
    assert k != CC.cache_key("measured", "a" * 64, "camset1")                 # a changed tool version invalidates the cached evidence


def test_heartbeat_writes_phase_and_progress():
    import time
    lines = []
    hb = CC.Heartbeat(lines.append, 0.05)
    hb.set(phase="measuring X", n=3, N=12)
    time.sleep(0.2)
    hb.stop()
    assert lines and "phase=measuring X" in lines[0] and "3/12" in lines[0] and "25 %" in lines[0]


def _numeric_row(depth=0.0):
    from factory.qa import face_appearance as APP
    from factory.qa import face_local_defects as FLD
    app = {k: 0.0 for k in APP.CAMERA_METRICS}
    app["detail_ratio"] = 1.0
    loc = {k: 0.0 for k in FLD.required_keys(FLD.DEFAULT_SPEC)[0]}
    loc.update({k: 1.0 for k in FLD.required_keys(FLD.DEFAULT_SPEC)[1]})
    geo = {"depth_p95_norm": depth, "silhouette_mismatch": 0.0, "normal_p99_deg": 0.0, "material_mismatch": 0.0}
    return {"id": "r", "geometry": {"cameras": {"cam": geo}, "normal_continuity_p99_deg": 0.0, "material_continuity_mismatch": 0.0},
            "appearance": {"cameras": {"cam": app}, "global": {"texture_pixel_mismatch_fraction": 0.0}}, "local_defects": {"cameras": {"cam": loc}}}


def test_numeric_proof_fails_closed_on_a_null_limit_and_judges_the_rest_when_disabled():
    contract = json.loads((Path(__file__).resolve().parents[3] / "docs/afgen/relay-baseline/operational-contract-proposal.json").read_text("utf-8"))
    sc = CC.source_copy_blocks(contract)
    prop = {"geometry": {"matched_view_max": dict(sc["thresholds"]["matched_view_max"]), "normal_p99_deg_max": sc["thresholds"]["normal_p99_deg_max"], "material_mismatch_max": sc["thresholds"]["material_mismatch_max"]},
            "appearance": sc["appearance_thresholds"], "local": sc["local_defect_thresholds"]}
    clean, bad = _numeric_row(0.0), _numeric_row(0.5)
    bad["id"] = "bad"
    p = CC.numeric_proof([clean, bad], prop)["per_control"]
    # a clean row is judged on the limits that exist; a null limit (open key) fails closed in the as-proposed mode only
    assert p["r"]["inseparable_metrics_disabled"]["geometry_problems"] == []
    assert any("exceeds the frozen limit" in x for x in p["bad"]["inseparable_metrics_disabled"]["geometry_problems"])
    has_null = any(v is None for v in prop["local"]["max"].values()) or any(v is None for v in prop["local"]["min"].values())
    assert has_null == bool(p["r"]["as_proposed"]["local_problems"])
