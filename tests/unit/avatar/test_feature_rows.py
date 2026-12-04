"""Part C step 3: groove_deviation and surface_roughness - each has a negative control that must fail and a positive control that must pass."""
import numpy as np

from factory.avatar import feature_rows as FR
from factory.avatar import neck_build as NB


def _grid(nx, ny, size, z_fn):
    xs, ys = np.linspace(-size, size, nx), np.linspace(-size, size, ny)
    V = np.array([[x, y, z_fn(x, y)] for y in ys for x in xs])
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def _groove(x, y):
    return -0.002 * np.exp(-(x / 0.0012) ** 2)                      # a 2 mm deep, 2 mm wide groove along y


def test_a_candidate_that_skips_the_groove_goes_red_and_one_that_keeps_it_passes():
    src_v, src_f = _grid(161, 161, 0.04, _groove)                 # 0.5 mm source mesh
    feats = FR.detect_features(src_v, src_f, margin_m=0.0)
    assert feats["count"] > 50                                     # the detector finds the groove
    flat_v, flat_f = _grid(9, 9, 0.04, lambda x, y: 0.0)           # 10 mm mesh: the decimator's flattening
    bad = FR.groove_deviation_row(flat_v, flat_f, feats)
    assert bad["max_mm"] > 1.5 and FR.problems(bad, {"p95_ratio": 0.5})
    kept_v, kept_f = _grid(161, 161, 0.04, _groove)               # the groove kept
    good = FR.groove_deviation_row(kept_v, kept_f, feats)
    assert good["max_mm"] < 0.05 and FR.problems(good, {"p95_ratio": 0.5}) == []


def _sphere(n_u=60, n_v=30, r=0.05):
    th, ph = np.linspace(0, 2 * np.pi, n_u, endpoint=False), np.linspace(0.15, np.pi - 0.15, n_v)
    V = np.array([[r * np.sin(p) * np.cos(t), r * np.sin(p) * np.sin(t), r * np.cos(p)] for p in ph for t in th])
    F = []
    for j in range(n_v - 1):
        for i in range(n_u):
            a, b, c, d = j * n_u + i, j * n_u + (i + 1) % n_u, (j + 1) * n_u + (i + 1) % n_u, (j + 1) * n_u + i
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def test_added_vertex_noise_goes_red_and_the_clean_decimation_does_not():
    src_v, src_f = _sphere(180, 90)                                # dense, calm source
    cand_v, cand_f = _sphere(60, 30)                               # coarser, equally calm candidate
    calm = FR.roughness_row(cand_v, cand_f, src_v, src_f, margin_m=0.0)
    assert calm["p95_ratio"] < 1.0 and FR.problems({"max_mm": 0.0, "over_limit": 0, "features": 1}, calm) == []
    rng = np.random.default_rng(3)
    noisy = cand_v + rng.normal(0.0, 0.0006, cand_v.shape) * (cand_v / np.linalg.norm(cand_v, axis=1)[:, None])     # 0.6 mm radial noise on a 3.5 mm mesh: crumpling
    bad = FR.roughness_row(noisy, cand_f, src_v, src_f, margin_m=0.0)
    assert bad["p95_ratio"] > FR.ROUGHNESS_P95_LIMIT and any("surface_roughness" in x for x in FR.problems({"max_mm": 0.0, "over_limit": 0, "features": 1}, bad))


def test_missing_measurements_fail_closed():
    assert any("groove_deviation: not measured" in x for x in FR.problems(None, {"p95_ratio": 0.1}))
    assert any("surface_roughness: not measured" in x for x in FR.problems({"max_mm": 0.0, "over_limit": 0, "features": 1}, None))


def test_feature_protected_decimation_keeps_the_groove_and_the_plain_one_flattens_it():
    from factory.avatar import region_derive as R
    src_v, src_f = _grid(121, 121, 0.03, _groove)
    lock, _ = R.rim_lock(src_v, src_f, tol=0.0004)
    target = len(src_f) // 12
    feats = FR.detect_features(src_v, src_f, margin_m=0.0)
    pv, pf, _dec, rep = NB.decimate_feature_protected(src_v, src_f, lock, target)
    plain_v, plain_f, _l, _d = R.collapse_decimate(src_v, src_f, lock, target)
    kept = FR.groove_deviation_row(pv, pf, feats)["max_mm"]
    flat = FR.groove_deviation_row(plain_v, plain_f, feats)["max_mm"]
    assert rep["features"] > 0 and rep["protected_vertices"] > 0
    assert kept < flat and kept < 0.5, (kept, flat)


def _patch_with_a_sliver(n=12):
    xs = np.linspace(0, 0.05, n)
    V = np.array([[x, y, 0.0] for y in xs for x in xs])
    V[5 * n + 5] = V[5 * n + 6] + np.array([0.00005, 0.0, 0.0])                    # one vertex 0.05 mm from its neighbour: slivers around it
    F = []
    for j in range(n - 1):
        for i in range(n - 1):
            a, b, c, d = j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i
            F += [[a, b, c], [a, c, d]]
    return V, np.array(F)


def _tiny(v, f, thr=1.2e-7):
    t = v[f]
    return int((0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) < thr).sum())


def test_the_sliver_collapse_removes_tiny_faces_keeps_the_boundary_and_a_clean_mesh_is_untouched():
    from factory.avatar import c5_derive as D
    v, f = _patch_with_a_sliver()
    assert _tiny(v, f) > 0                                                           # the negative control: the detector sees them (ns5 had 26)
    out = NB.collapse_tiny_faces(v, f, lambda q: q)
    assert out["remaining_tiny"] == 0 and out["collapsed"] >= 1
    assert len(D.boundary_loops_tri(out["faces"])) == 1
    b0 = {tuple(np.round(v[i], 9)) for i in D.boundary_loops_tri(f)[0]}
    b1 = {tuple(np.round(out["vertices"][i], 9)) for i in D.boundary_loops_tri(out["faces"])[0]}
    assert b0 == b1                                                                  # no boundary vertex moved
    clean_v, clean_f = _grid(10, 10, 0.03, lambda x, y: 0.0)
    same = NB.collapse_tiny_faces(clean_v, clean_f, lambda q: q)
    assert same["collapsed"] == 0 and len(same["faces"]) == len(clean_f)


def test_join_offset_ratio_row_fails_the_v1_torso_thighs_join_and_passes_matched_offsets():
    from factory.avatar import neck_region as N
    # asm-v1-diag's torso/thighs join: the torso's first row sat 7.17 mm from the shared ring, the thighs' 2.64 mm (the step in the weld)
    assert N.join_offset_ratio(0.00717, 0.00264) > N.JOIN_OFFSET_RATIO_LIMIT
    assert N.join_offset_ratio(0.00717, 0.00717 * 1.05) <= N.JOIN_OFFSET_RATIO_LIMIT          # +-10 %: inside
    assert N.join_offset_ratio(None, 0.002) is None                                            # unmeasured stays unmeasured
    base = {"declared_rings": ["hip"], "join_offset": {"hip": {"region_m": 0.00264, "neighbour_m": 0.00717, "ratio": N.join_offset_ratio(0.00264, 0.00717)}}}
    probs = [x for x in N.join_offset_problems(base, ["hip"]) if "join_offset_ratio" in x]
    assert probs and "2.72" in probs[0]
    ok = {"declared_rings": ["hip"], "join_offset": {"hip": {"region_m": 0.0072, "neighbour_m": 0.00717, "ratio": N.join_offset_ratio(0.0072, 0.00717)}}}
    assert not [x for x in N.join_offset_problems(ok, ["hip"]) if "join_offset_ratio" in x]
    missing = {"declared_rings": ["hip"], "join_offset": {}}
    assert [x for x in N.join_offset_problems(missing, ["hip"]) if "not measured" in x]


def test_first_row_offset_measures_the_distance_to_the_first_row_of_one_side():
    from factory.avatar import neck_region as N
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    V = np.array([[0.05 * np.cos(t), 0.05 * np.sin(t), z] for z in (0.0, 0.004, 0.012) for t in th])
    F = []
    for r in range(2):
        for k in range(40):
            a, b, c, d = r * 40 + k, r * 40 + (k + 1) % 40, (r + 1) * 40 + (k + 1) % 40, (r + 1) * 40 + k
            F += [[a, b, c], [a, c, d]]
    fr = N.first_row_offset(V, np.array(F), list(range(40)))
    assert abs(fr["offset_m"] - 0.004) < 1e-9 and fr["count"] == 40


def test_join_offset_ratio_is_informational_not_gated():
    # Part E E0: the Part D proof showed matching first-row offsets moved no dihedral; the ratio is reported in the join row and never gates it
    from factory.avatar import assembly_join as AJ
    row = {"joins": {"a|b": {"dihedral_p95_deg": 5.0, "dihedral_max_deg": 9.0, "join_offset_ratio": 4.09, "first_row_offset_mm": [5.35, 1.3], "ring_face_ratio_max": 1.5}},
           "open_rings": [], "manifold_edges_over_2": 0}
    assert AJ.join_problems(row, expected_joins=["a|b"], expected_open=0) == []
    row["joins"]["a|b"]["join_offset_ratio"] = None
    assert AJ.join_problems(row, expected_joins=["a|b"], expected_open=0) == []


def _plate(n, z_of):
    xs = np.linspace(0, 0.1, n)
    v = np.array([[x, y, z_of(x)] for y in xs for x in xs])
    f = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            f += [[a, a + 1, a + n], [a + 1, a + n + 1, a + n]]
    return v, np.asarray(f, np.int64)


def test_strip_source_deviation_fails_a_straight_loft_and_passes_after_projection():
    from factory.avatar import c5_derive as D
    from factory.avatar import feature_rows as FR
    n = 21
    src_v, src_f = _plate(n, lambda x: 0.0)
    ss = D.SourceSurface(src_v, src_f)
    cand_v, cand_f = _plate(n, lambda x: 0.0)
    ring = [j * n for j in range(n)]                                  # the x = 0 edge is the open ring
    # a strip that rises 2 mm above the source along its first rows (a straight loft off a crease)
    lifted = cand_v.copy()
    for k in range(len(lifted)):
        i = k % n
        if 1 <= i <= 3:
            lifted[k, 2] = 0.002
    bad = FR.strip_source_deviation_row(lifted, cand_f, {"r": ring}, ss)
    assert bad["p95_mm"] > FR.STRIP_DEVIATION_P95_LIMIT_MM and not bad["pass"]
    assert FR.problems(None, None, bad)[-1].startswith("strip_source_deviation: p95")
    pr = FR.project_strip_rows(lifted, cand_f, {"r": ring}, ss)
    assert pr["report"]["projected"] > 0 and pr["report"]["left_in_place"] == 0
    assert np.array_equal(pr["vertices"][ring], lifted[ring])         # rings never move
    good = FR.strip_source_deviation_row(pr["vertices"], cand_f, {"r": ring}, ss)
    assert good["p95_mm"] <= FR.STRIP_DEVIATION_P95_LIMIT_MM and good["pass"]
    far = lifted.copy()
    far[[k for k in range(len(far)) if 1 <= k % n <= 3], 2] = 0.010   # 10 mm off: beyond the 3 mm window, left in place and counted
    pr2 = FR.project_strip_rows(far, cand_f, {"r": ring}, ss)
    assert pr2["report"]["left_in_place"] > 0
    assert FR.strip_source_deviation_row(pr2["vertices"], cand_f, {"r": ring}, ss)["pass"] is False
    assert "not measured" in FR.problems(None, None, None)[-1]
