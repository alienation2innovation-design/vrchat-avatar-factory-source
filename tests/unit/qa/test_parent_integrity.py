"""Must-fail and must-pass tests for the Phase 5 paired parent-integrity gate (factory.qa.face_parent_integrity), on a tiny welded grid carrier with planar UVs and a 128 px texture."""
import numpy as np
import pytest

from factory.qa import face_parent_integrity as PI

N = 17                    # grid vertices per side; 16 x 16 quads, 512 triangles
TEX = 128


def make():
    xs = np.linspace(0.0, 0.08, N)
    X, Y = np.meshgrid(xs, xs)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(N * N)], 1).astype(np.float32)
    Nn = np.tile(np.array([0, 0, 1.0], np.float32), (N * N, 1))
    UV = ((P[:, :2] / 0.08) * 0.9 + 0.05).astype(np.float32)
    F = []
    for j in range(N - 1):
        for i in range(N - 1):
            a, b, c, d = j * N + i, j * N + i + 1, (j + 1) * N + i, (j + 1) * N + i + 1
            F += [(a, b, d), (a, d, c)]
    FM = np.zeros(len(F), np.int32)
    rng = np.random.default_rng(3)
    tex = {(0, "baseColorTexture"): rng.integers(0, 255, (TEX, TEX, 4), dtype=np.uint8)}
    mats = [{"name": "m0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}}, {"name": "m1"}]
    return PI.Carrier(P, Nn, UV, np.array(F, np.uint32), FM, mats, tex)


def centre_vertices(c, r_mm):
    ctr = np.array([0.04, 0.04, 0.0])
    return np.linalg.norm(c.P.astype(np.float64) - ctr, axis=1) * 1e3 < r_mm


def none_mask(c):
    return np.zeros(len(c.P), bool)


def test_identical_parent_passes_with_every_key_zero():
    p = make()
    r = PI.compare(p, p.clone(), none_mask(p))
    assert PI.verdict(r)["verdict"] == "PASS" and all(v == 0 for v in r["keys"].values()), r["keys"]


def test_a_dent_outside_the_mask_fails_on_position_and_nothing_in_texture_or_uv():
    p = make()
    c = p.clone()
    m = centre_vertices(p, 6.0)
    c.P[m, 2] -= 1.0e-3
    v = PI.verdict(PI.compare(p, c, none_mask(p)))
    assert v["verdict"] == "FAIL" and "pos_disp_max_mm" in v["violated"] and "pos_disp_component_area_mm2" in v["violated"]
    assert not any(k in v["violated"] for k in PI.FAMILIES["texture"] + PI.FAMILIES["uv_material"] + PI.FAMILIES["topology"])


def test_the_same_dent_inside_the_writable_mask_passes():
    p = make()
    c = p.clone()
    m = centre_vertices(p, 6.0)
    c.P[m, 2] -= 1.0e-3
    c.N[m] = np.array([0, 0.3, 0.95], np.float32) / np.linalg.norm([0, 0.3, 0.95])
    assert PI.verdict(PI.compare(p, c, m))["verdict"] == "PASS"


def test_a_change_one_vertex_outside_the_mask_still_fails():
    p = make()
    m = centre_vertices(p, 6.0)
    outside = np.nonzero(~m)[0]
    ctr = np.array([0.04, 0.04, 0.0])
    nearest = outside[np.argmin(np.linalg.norm(p.P[outside].astype(np.float64) - ctr, axis=1))]
    c = p.clone()
    c.P[nearest, 2] += 1.0e-3
    assert PI.verdict(PI.compare(p, c, m))["verdict"] == "FAIL"


def test_a_sub_tolerance_float_noise_does_not_fail():
    p = make()
    c = p.clone()
    c.P[:, 2] += np.float32(2e-8)
    assert PI.verdict(PI.compare(p, c, none_mask(p)))["verdict"] == "PASS"


def test_flipped_normals_fail_on_normals_with_clean_geometry():
    p = make()
    c = p.clone()
    c.N[centre_vertices(p, 6.0)] *= -1
    v = PI.verdict(PI.compare(p, c, none_mask(p)))
    assert v["verdict"] == "FAIL" and "normal_flip_component_mm2" in v["violated"] and "normal_angle_max_deg" in v["violated"]
    assert not any(k in v["violated"] for k in PI.FAMILIES["geometry"] + PI.FAMILIES["texture"] + PI.FAMILIES["uv_material"])


def test_a_reversed_face_is_a_fold_over():
    p = make()
    c = p.clone()
    f = c.F.copy()
    f[100] = f[100][[0, 2, 1]]
    c.F = f
    r = PI.compare(p, c, none_mask(p))
    assert PI.verdict(r)["verdict"] == "FAIL" and r["keys"]["topology_mismatch"] == 1


def test_uv_shift_material_swap_and_definition_change_each_fail_their_own_key():
    p = make()
    c = p.clone()
    c.UV[10] += np.float32(1e-3)
    assert "uv_disp_max" in PI.verdict(PI.compare(p, c, none_mask(p)))["violated"]
    c = p.clone()
    c.FM[5] = 1
    r = PI.compare(p, c, none_mask(p))
    assert r["keys"]["material_face_mismatch_faces"] == 1 or "topology_mismatch" in PI.verdict(r)["violated"]
    c = p.clone()
    c.materials[0]["pbrMetallicRoughness"]["metallicFactor"] = 1.0
    assert "material_def_mismatch" in PI.verdict(PI.compare(p, c, none_mask(p)))["violated"]


def test_texture_damage_outside_fails_all_scales_and_inside_the_mask_passes():
    p = make()
    c = p.clone()
    t = c.tex[(0, "baseColorTexture")]
    t[60:68, 60:68, :3] = np.clip(t[60:68, 60:68, :3].astype(int) + 8, 0, 255).astype(np.uint8)
    v = PI.verdict(PI.compare(p, c, none_mask(p)))
    assert v["verdict"] == "FAIL" and "tex_absdiff_max_levels" in v["violated"] and "tex_changed_area_mm2" in v["violated"]
    assert not any(k in v["violated"] for k in PI.FAMILIES["geometry"] + PI.FAMILIES["normals"])
    mask = centre_vertices(p, 30.0)                        # the region covers the chart area of the patch plus the gutter
    assert PI.verdict(PI.compare(p, c, mask))["verdict"] == "PASS"


def test_a_texture_change_far_from_the_mask_fails_even_when_a_mask_exists():
    p = make()
    c = p.clone()
    c.tex[(0, "baseColorTexture")][110:118, 110:118, 0] ^= 1
    assert PI.verdict(PI.compare(p, c, centre_vertices(p, 6.0)))["verdict"] == "FAIL"


def test_a_missing_slot_and_a_resized_texture_fail():
    p = make()
    c = p.clone()
    del c.tex[(0, "baseColorTexture")]
    assert PI.compare(p, c, none_mask(p))["keys"]["tex_slot_mismatch"] == 1
    c = p.clone()
    c.tex[(0, "baseColorTexture")] = c.tex[(0, "baseColorTexture")][:64, :64]
    assert PI.compare(p, c, none_mask(p))["keys"]["tex_slot_mismatch"] == 1


def test_a_topology_change_has_no_correspondence_and_nothing_passes():
    p = make()
    c = p.clone()
    c.F = c.F[:-2]
    c.FM = c.FM[:-2]
    r = PI.compare(p, c, none_mask(p))
    v = PI.verdict(r)
    assert v["verdict"] == "FAIL" and r["keys"]["topology_mismatch"] == 1 and r["unmeasured"]
    assert all(r["keys"][k] == float("inf") for k in ("pos_disp_max_mm", "tex_absdiff_max_levels"))


def test_binding_refuses_a_wrong_parent_source_mask_or_content():
    p = make()
    m = centre_vertices(p, 6.0)
    b = PI.bind(p, parent_path="p.glb", parent_file_sha256="a" * 64, source_sha256="b" * 64, writable=m)
    assert PI.binding_problems(b, p, parent_file_sha256="a" * 64, source_sha256="b" * 64, writable=m) == []
    assert any("PARENT_MISMATCH" in x for x in PI.binding_problems(b, p, parent_file_sha256="c" * 64, source_sha256="b" * 64, writable=m))
    assert any("SOURCE_MISMATCH" in x for x in PI.binding_problems(b, p, parent_file_sha256="a" * 64, source_sha256="d" * 64, writable=m))
    assert any("MASK_MISMATCH" in x for x in PI.binding_problems(b, p, parent_file_sha256="a" * 64, source_sha256="b" * 64, writable=none_mask(p)))
    other = p.clone()
    other.tex[(0, "baseColorTexture")][0, 0, 0] ^= 1
    assert any("bake_sha256" in x for x in PI.binding_problems(b, other, parent_file_sha256="a" * 64, source_sha256="b" * 64, writable=m))


def test_declared_limits_are_exactly_the_declared_set():
    assert set(PI.LIMITS) == {k for ks in PI.FAMILIES.values() for k in ks}
    with pytest.raises(StopIteration):
        PI.family_of("not_a_key")


def test_identical_float32_unit_normals_read_exactly_zero_degrees():
    """Phase 5 run 1 defect: arccos(dot) of identical float32 unit vectors read up to 0.026 degrees and failed every positive."""
    p = make()
    rng = np.random.default_rng(1)
    v = rng.normal(size=(len(p.P), 3))
    p.N = (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)
    r = PI.compare(p, p.clone(), none_mask(p))
    assert r["keys"]["normal_angle_max_deg"] == 0.0 and PI.verdict(r)["verdict"] == "PASS"


# ---------------------------------------------------------------- corrected normal-angle instrument (Phase 5 amendment 1, metric parent-integrity-metrics/2)
def _rot(v, axis, deg):
    """Rodrigues rotation of rows v about the (unit) rows axis by deg."""
    t = np.radians(deg)
    return v * np.cos(t) + np.cross(axis, v) * np.sin(t) + axis * (axis * v).sum(1, keepdims=True) * (1 - np.cos(t))


def _unit_rows(n, seed):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _perp(v):
    a = np.cross(v, np.array([0.3, 0.5, 0.8]))
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def test_angle_identical_normals_are_exactly_zero():
    v = _unit_rows(5000, 1)
    assert PI.angle_deg(v, v).max() == 0.0
    assert PI.angle_deg(v.astype(np.float32), v.astype(np.float32)).max() == 0.0


def test_angle_near_identical_float32_normals_stay_far_below_the_declared_limit():
    v = _unit_rows(20000, 2).astype(np.float32)
    w = np.nextafter(v, np.float32(2.0))                                  # one ulp of float32 rounding on every component
    w = (w / np.linalg.norm(w.astype(np.float64), axis=1, keepdims=True)).astype(np.float32)
    assert PI.angle_deg(v, w).max() < 1e-4 < PI.LIMITS["normal_angle_max_deg"]


@pytest.mark.parametrize("deg", [0.001, 0.01, 0.1, 1.0, 10.0, 45.0, 89.0, 135.0, 179.0])
def test_angle_known_rotations_are_recovered(deg):
    v = _unit_rows(2000, 3)
    got = PI.angle_deg(v, _rot(v, _perp(v), deg))
    assert np.abs(got - deg).max() < 1e-7 * max(deg, 1.0) + 1e-9


def test_angle_90_and_180_degrees_exactly():
    v = _unit_rows(1000, 4)
    assert np.abs(PI.angle_deg(v, _perp(v)) - 90.0).max() < 1e-9
    assert np.abs(PI.angle_deg(v, -v) - 180.0).max() < 1e-9


def test_angle_is_scale_invariant_for_non_unit_inputs():
    v, w = _unit_rows(1000, 5), _unit_rows(1000, 6)
    base = PI.angle_deg(v, w)
    assert np.abs(PI.angle_deg(v * 7.3, w * 1e-3) - base).max() < 1e-9
    assert np.abs(PI.angle_deg(v * 1e6, w * 1e-6) - base).max() < 1e-9


@pytest.mark.parametrize("bad", [np.zeros(3), np.array([np.nan, 0, 1.0]), np.array([np.inf, 0, 0.0]), np.array([1e-15, 0, 0.0])])
def test_angle_refuses_zero_length_and_non_finite_inputs(bad):
    v = _unit_rows(4, 7)
    for a, b in ((np.vstack([v, bad]), np.vstack([v, v[0]])), (np.vstack([v, v[0]]), np.vstack([v, bad]))):
        with pytest.raises(PI.NormalRefused):
            PI.angle_deg(a, b)


def test_compare_refuses_a_bad_exterior_normal_but_allows_one_inside_the_writable_region():
    p = make()
    c = p.clone()
    c.N[10] = np.array([np.nan, 0, 1], np.float32)
    r = PI.compare(p, c, none_mask(p))
    assert PI.verdict(r)["verdict"] == "FAIL" and r["unmeasured"].startswith("NORMAL_REFUSED") and all(v == float("inf") for k, v in r["keys"].items() if k != "topology_mismatch")
    inside = none_mask(p)
    inside[10] = True
    c2 = p.clone()
    c2.N[10] = np.zeros(3, np.float32)
    assert PI.verdict(PI.compare(p, c2, inside))["verdict"] == "PASS"


def test_unchanged_geometry_with_random_float32_normals_produces_no_false_failure():
    p = make()
    p.N = _unit_rows(len(p.P), 8).astype(np.float32)
    for c in (p.clone(), PI.Carrier(p.P.copy(), p.N.copy(), p.UV.copy(), p.F.copy(), p.FM.copy(), p.materials, {k: v.copy() for k, v in p.tex.items()})):
        r = PI.compare(p, c, none_mask(p))
        assert PI.verdict(r)["verdict"] == "PASS" and r["keys"]["normal_angle_max_deg"] == 0.0


def test_the_metric_version_and_schema_are_part_of_the_declaration_and_old_results_cannot_be_joined():
    from tools import relay_fidelity_parent_integrity as T
    d = T.declaration()
    assert d["schema"] == "relay-phase5-declaration/2" and d["metric_version"] == PI.METRIC_VERSION and "atan2" in PI.METRIC_VERSION
    assert set(d["code_sha256"]) == set(T.CODE_FILES) and d["supersedes"]["declaration_sha256"]
    old = {"schema": "relay-phase5-parent-integrity-ledger/1", "declaration_sha256": d["supersedes"]["declaration_sha256"]}
    new = {"schema": "relay-phase5-parent-integrity-ledger/2", "metric_version": PI.METRIC_VERSION, "declaration_sha256": d["declaration_sha256"]}
    assert len(T.compat_problems(old, new)) == 3 and T.compat_problems(new, dict(new)) == []
