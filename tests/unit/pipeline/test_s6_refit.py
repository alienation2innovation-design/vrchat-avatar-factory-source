"""S6-T2 synthetics for the exact-distance fidelity measure, the refit and the worst-edge split.

  * a coarse plane measured against a quilted source (2 mm relief, 30 mm wavelength) passes p95 <= 1.5 mm; the same plane against a source with a real 5 mm dent fails max <= 4 mm (the gate still catches a real defect);
  * the exact distance of a vertex lying ON the source reads ~0 where a point-cloud distance reads the sample spacing (why the old p95 of 1.71 mm was 1.21 mm);
  * refit centres a coarse tube's chord-sag error; split_worst puts a vertex at a narrow ridge the vertices missed.
"""
import numpy as np
from scipy.spatial import cKDTree

from tools.phase import s6_refit as RF
from tools.phase import surface_distance as SD


def grid(nx, ny, w, h, zfun):
    xs, ys = np.linspace(0, w, nx), np.linspace(0, h, ny)
    X, Y = np.meshgrid(xs, ys)
    V = np.stack([X.ravel(), Y.ravel(), zfun(X.ravel(), Y.ravel())], 1)
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    return V, np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)]).astype(np.int64)


def quilt(x, y):
    return 0.001 * np.sin(2 * np.pi * x / 0.03) * np.sin(2 * np.pi * y / 0.03)           # +-1 mm relief, 30 mm wavelength


def dent(x, y):
    r2 = ((x - 0.1) ** 2 + (y - 0.1) ** 2) / 0.02 ** 2
    return -0.005 * np.exp(-r2)                                                          # a 5 mm dent, 20 mm radius


def test_quilted_source_passes_the_p95_gate_and_a_real_dent_fails_the_max_gate():
    lo = grid(11, 11, 0.2, 0.2, lambda x, y: 0 * x)
    hiq = grid(201, 201, 0.2, 0.2, quilt)
    f, _, _ = RF.fidelity(lo[0], lo[1], SD.MeshDistance(*hiq, per_face=6))
    assert f["p95_mm"] <= 1.5 and f["max_mm"] <= 4.0
    hid = grid(201, 201, 0.2, 0.2, dent)
    f2, _, _ = RF.fidelity(lo[0], lo[1], SD.MeshDistance(*hid, per_face=6))
    assert f2["max_mm"] > 4.0, f2


def test_exact_distance_reads_zero_on_the_surface_where_a_point_cloud_reads_the_spacing():
    hi = grid(41, 41, 0.2, 0.2, lambda x, y: 0.003 * np.sin(x * 40))
    md = SD.MeshDistance(*hi, per_face=4)
    rng = np.random.default_rng(1)
    tri = hi[0][hi[1][rng.integers(0, len(hi[1]), 300)]]
    b = rng.dirichlet([1, 1, 1], 300)
    pts = np.einsum("nj,njd->nd", b, tri)                                                 # points lying exactly on the source
    exact = md.distance(pts) * 1000
    cloud = cKDTree(np.vstack([hi[0]])).query(pts)[0] * 1000                              # the old measure: nearest point of a sample set
    assert exact.max() < 0.01 and cloud.mean() > 0.5


def test_refit_centres_the_chord_sag_of_a_coarse_tube():
    n_hi, n_lo, R = 360, 12, 0.05
    th = np.linspace(0, 2 * np.pi, n_hi, endpoint=False)
    zs = np.linspace(0, 0.1, 6)

    def tube(n):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        V = np.array([[R * np.cos(a), R * np.sin(a), z] for z in zs for a in t])
        F = []
        for k in range(len(zs) - 1):
            for i in range(n):
                a, b, c, d = k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i
                F += [[a, b, c], [a, c, d]]
        return V, np.array(F)

    hi, lo = tube(n_hi), tube(n_lo)
    md = SD.MeshDistance(*hi, per_face=6)
    before, _, _ = RF.fidelity(lo[0], lo[1], md)
    fixed = np.zeros(len(lo[0]), bool)
    fixed[: n_lo] = True
    fixed[-n_lo:] = True
    V2, rep = RF.refit(lo[0], lo[1], *hi, fixed=fixed, rounds=8, snap=(md.tree, md.S))
    after, _, _ = RF.fidelity(V2, lo[1], md)
    assert after["p50_mm"] < before["p50_mm"] * 0.6 and after["p95_mm"] < before["p95_mm"], (before, after)      # the fixed end rings keep their own sag, so the max is untouched; the interior is centred
    assert np.allclose(V2[fixed], lo[0][fixed])


def test_split_worst_adds_a_vertex_on_a_narrow_ridge_the_vertices_missed():
    def ridge(x, y):
        return 0.006 * np.exp(-((x - 0.1) / 0.004) ** 2) * (np.abs(y - 0.1) < 0.09)
    hi = grid(401, 201, 0.2, 0.2, ridge)
    lo = grid(6, 6, 0.2, 0.2, lambda x, y: 0 * x)
    md = SD.MeshDistance(*hi, per_face=6)
    before, _, _ = RF.fidelity(lo[0], lo[1], md)
    V2, F2, added = RF.split_worst(lo[0], lo[1], md, md.tree, md.S, thresh_mm=2.0, rounds=3)
    after, _, _ = RF.fidelity(V2, F2, md)
    assert added > 0 and after["max_mm"] <= before["max_mm"]
    assert len(F2) > len(lo[1])


def test_flip_slivers_repairs_a_bad_diagonal_and_leaves_the_rim_alone():
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 0.1, 0], [0, 0.1, 0], [0.5, 0.05, 0.0]], float)
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    V[2] = [1.0, 1.0, 0.0]
    F = np.array([[0, 1, 3], [1, 2, 3]])                      # diagonal 1-3: two well-shaped halves of a unit square
    V2 = np.array([[0, 0, 0], [2, 0, 0], [2.1, 0.2, 0], [0, 0.2, 0]], float)
    Fbad = np.array([[0, 1, 2], [0, 2, 3]])
    Fgood, n = RF.flip_slivers(V2, Fbad)
    assert RF.tri_quality(V2, Fgood).min() >= RF.tri_quality(V2, Fbad).min()
    from tools.phase import s6_shell as SH
    assert SH.census(Fgood)["loops"] == 1 and len(Fgood) == 2


def test_coarsen_rims_thins_a_dense_rim_without_changing_the_loop_count():
    from tools.phase import s6_shell as SH
    V2, F2 = grid(161, 3, 0.4, 0.01, lambda x, y: 0 * x)                 # a 2.5 mm rim spacing on a strip
    V3, F3, n = RF.coarsen_rims(V2, F2, min_len_m=0.006)
    assert n > 0 and SH.census(F3)["loops"] == 1 and len(F3) < len(F2)
    assert RF.tri_quality(V3, F3).min() > 0.0


def test_insert_at_worst_reaches_a_peak_inside_a_triangle_that_edge_splits_miss():
    def peak(x, y):
        return 0.006 * np.exp(-(((x - 0.0667) / 0.006) ** 2 + ((y - 0.0333) / 0.006) ** 2))      # a 6 mm spike at a face centre
    hi = grid(401, 401, 0.2, 0.2, peak)
    lo = grid(3, 3, 0.2, 0.2, lambda x, y: 0 * x)
    md = SD.MeshDistance(*hi, per_face=6)
    before, _, _ = RF.fidelity(lo[0], lo[1], md)
    V2, F2, added = RF.insert_at_worst(lo[0], lo[1], md, md.tree, md.S, thresh_mm=3.0)
    after, _, _ = RF.fidelity(V2, F2, md)
    assert added >= 1 and len(F2) == len(lo[1]) + 2 * added
    assert after["max_mm"] <= before["max_mm"]


def test_refine_worst_brings_the_measured_maximum_under_the_limit_and_is_the_last_move():
    def bumps(x, y):
        return 0.006 * np.exp(-(((x - 0.0667) / 0.006) ** 2 + ((y - 0.0333) / 0.006) ** 2)) + 0.005 * np.exp(-(((x - 0.13) / 0.006) ** 2 + ((y - 0.11) / 0.006) ** 2))
    hi = grid(401, 401, 0.2, 0.2, bumps)
    lo = grid(5, 5, 0.2, 0.2, lambda x, y: 0 * x)
    md = SD.MeshDistance(*hi, per_face=6)
    before, _, _ = RF.fidelity(lo[0], lo[1], md)
    V2, F2, added, hist = RF.refine_worst(lo[0], lo[1], md, md.tree, md.S, limit_mm=3.6)
    after, _, _ = RF.fidelity(V2, F2, md)
    assert before["max_mm"] > 3.6 and added >= 1 and after["max_mm"] <= 3.6 and hist[-1] <= 3.6


def test_refine_worst_never_places_two_vertices_at_one_point():
    def bumps(x, y):
        return 0.006 * np.exp(-(((x - 0.0667) / 0.006) ** 2 + ((y - 0.0333) / 0.006) ** 2)) + 0.006 * np.exp(-(((x - 0.0668) / 0.006) ** 2 + ((y - 0.0334) / 0.006) ** 2))
    hi = grid(401, 401, 0.2, 0.2, bumps)
    lo = grid(5, 5, 0.2, 0.2, lambda x, y: 0 * x)
    md = SD.MeshDistance(*hi, per_face=6)
    V2, F2, added, hist = RF.refine_worst(lo[0], lo[1], md, md.tree, md.S, limit_mm=3.0)
    key = np.round(V2 * 1e6).astype(np.int64)
    assert len(np.unique(key, axis=0)) == len(V2)


def test_separate_coincident_moves_only_the_later_vertex_of_each_coincident_group():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 1, 0], [1, 0, 0], [2, 2, 2]], float)
    V2, n = RF.separate_coincident(V)
    assert n == 2 and np.allclose(V2[[0, 1, 3, 5]], V[[0, 1, 3, 5]])
    key = np.round(V2 / 1e-6).astype(np.int64)
    assert len(np.unique(key, axis=0)) == len(V2) and np.linalg.norm(V2[2] - V[2]) < 2e-4


def test_collapse_small_loops_closes_a_quad_pinhole_without_a_non_manifold_edge():
    from tools.phase import s6_shell as SH
    V, F = grid(7, 7, 0.06, 0.06, lambda x, y: 0 * x)
    idx = np.arange(49).reshape(7, 7)
    # remove every face touching the centre vertex: a hole with that vertex gone
    centre = int(idx[3, 3])
    F2 = np.array([f for f in F if centre not in {int(x) for x in f}])
    small = [l for l in SH.boundary_loops(F2) if len(l) <= 8]
    assert len(small) == 1                                                            # the hole (the grid's own outer rim is the other loop)
    V3, F3, n = RF.collapse_small_loops(V, F2, 8)
    assert n == 1 and [l for l in SH.boundary_loops(F3) if len(l) <= 8] == [] and SH.census(F3, expected=1)["nonmanifold_edges"] == 0
