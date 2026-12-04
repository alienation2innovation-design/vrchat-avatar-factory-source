"""Part C step 1: ring_clean.resample_ring evens an uneven interface ring, keeps its plane and outline, moves nothing outside the band and keeps the strip under the ratio limit."""
import numpy as np

from factory.avatar import neck_region as N
from factory.avatar import ring_clean as RC


def _tube(uneven=True, n=60, rows=20, radius=0.05, height=0.1):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.linspace(0.0, height, rows + 1)
    V = np.array([[radius * np.cos(t), radius * np.sin(t), z] for z in zs for t in th])
    if uneven:                                              # bottom ring: slide every third vertex toward its neighbour (edges 1:5)
        for k in range(0, n, 3):
            a = th[k] + 0.7 * (th[1] - th[0])
            V[k] = [radius * np.cos(a), radius * np.sin(a), 0.0]
    F = []
    for r in range(rows):
        for k in range(n):
            a, b, c, d = r * n + k, r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def test_an_uneven_ring_becomes_even_and_stays_on_its_plane_and_outline():
    V, F = _tube()
    ring = [l for l in N.boundary_loops(F) if abs(V[l][:, 2].mean()) < 1e-9][0]
    before = RC.edge_stats_mm(V[ring])
    assert before["max_over_min"] > 2.5                                           # the control is uneven, so the row can fail
    out = RC.resample_ring(V, F, ring, spacing_m=0.005, rows=2)
    after = RC.edge_stats_mm(out["vertices"][out["ring"]])
    assert after["max_over_min"] < 1.05
    assert np.abs(out["vertices"][out["ring"]][:, 2]).max() < 1e-9                # still on the z = 0 plane
    r = np.linalg.norm(out["vertices"][out["ring"]][:, :2], axis=1)
    assert r.max() < 0.0501 and r.min() > 0.0495 * 0.99                           # inside the original polygon's outline, within a chord's sagitta
    assert out["report"]["ratio_max"] < 4.0 and out["report"]["dihedral_max"] < 30.0
    assert len(N.boundary_loops(out["faces"])) == 2


def test_nothing_outside_the_band_moves():
    V, F = _tube()
    ring = [l for l in N.boundary_loops(F) if abs(V[l][:, 2].mean()) < 1e-9][0]
    out = RC.resample_ring(V, F, ring, spacing_m=0.005, rows=2)
    far_old = np.flatnonzero(V[:, 2] > 0.02)
    new = {tuple(np.round(p, 12)) for p in out["vertices"]}
    assert all(tuple(np.round(V[i], 12)) in new for i in far_old)                  # every vertex more than the band away is exactly where it was


def test_the_garment_mask_moves_candidate_only_area_out_of_the_silhouette_red_and_reports_it_in_mm2():
    from factory.avatar import torso_board as TB
    src = np.zeros((TB.RES[1], TB.RES[0], 4), np.uint8)
    cand = src.copy()
    src[100:300, 300:600, 3] = 255
    cand[100:600, 300:600, 3] = 255                                                  # the candidate carries a pelvis the source (exposed skin only) does not
    _img, plain = TB.heat_map(src, cand, 1.0)
    _img, masked = TB.heat_map(src, cand, 1.0, garment_mask_mm=5.0)
    assert plain["candidate_only_p95_mm"] > 100 and masked["candidate_only_p95_mm"] <= 5.0 and masked["covered_by_garment_mm2"] > 0
    cand2 = src.copy()
    cand2[100:300, 300:700, 3] = 255                                                 # a real bulge beside skin (within 5 mm of the source) still reads as a deviation
    _i, near = TB.heat_map(src, cand2, 1.0, garment_mask_mm=5.0)
    assert near["covered_by_garment_mm2"] > 0 and near["candidate_only_p95_mm"] <= 5.0 + 1e-6
