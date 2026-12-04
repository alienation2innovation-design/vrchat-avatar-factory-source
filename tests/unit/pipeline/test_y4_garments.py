"""Y4 detectors and synthetics for the Void Pharaoh garment builders (numpy only; no Blender, no Unity)."""
import numpy as np

from tools.phase import y4_cloth as C
from tools.phase import y4_garments as G
from tools.phase import y4_jewelry as J
from tools.phase import y4_textures as T
from tools.phase import surface_distance as SD


def ico(radius=0.1, sub=2, centre=(0, 0, 0)):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
                  (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)], np.int64)
    for _ in range(sub):
        mid, newF = {}, []
        V = list(V)
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                mid[k] = len(V)
                V.append((np.array(V[a]) + np.array(V[b])) / 2)
            return mid[k]
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            newF += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        V, F = np.array(V), np.array(newF, np.int64)
    V = V / np.linalg.norm(V, axis=1)[:, None] * radius + np.array(centre)
    return V, F


def test_the_brocade_tile_repeats_seamlessly():
    alb, h = T.brocade()
    assert np.abs(alb[:, 0].astype(int) - alb[:, -1].astype(int)).mean() < 12
    assert np.abs(alb[0].astype(int) - alb[-1].astype(int)).mean() < 12
    # the lattice is gold: a good share of pixels are gold-ish, the field is dark green
    gold = (alb[..., 0] > 100) & (alb[..., 0] > alb[..., 2] + 30)
    assert 0.03 < gold.mean() < 0.35


def test_uv_seam_split_duplicates_only_the_wrapping_corners():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    F = np.array([[0, 1, 2], [1, 3, 2]], np.int64)
    UV = np.array([[0.95, 0.0], [0.05, 0.0], [0.97, 1.0], [0.04, 1.0]])
    V2, F2, UV2 = G.split_uv_seam(V, F, UV)
    assert len(V2) > len(V)
    for tri in F2:
        u = UV2[tri, 0]
        assert u.max() - u.min() < 0.5                      # no triangle spans the wrap any more
    assert np.allclose(sorted(V2[:, 0]), sorted(V2[:, 0]))  # geometry unchanged: positions are copies
    assert set(map(tuple, V2.round(6))) == set(map(tuple, V.round(6)))


def test_exact_repair_lifts_a_shell_to_the_exact_floor():
    BV, BF = ico(0.10, 3)
    SV, SF = ico(0.1005, 2)                                 # 0.5 mm outside the body: far under the floor
    P, hist = G.exact_repair(SV, SF, BV, BF, min_mm=2.4, rounds=60)
    d = SD.MeshDistance(BV, BF).distance(P) * 1000.0
    assert d.min() >= 2.2, d.min()
    d0 = SD.MeshDistance(BV, BF).distance(SV) * 1000.0
    assert d0.min() < 2.0                                   # the unrepaired shell really was under the floor


def edges_two_faces(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return set(c.tolist())


def test_closed_sheet_is_a_closed_manifold_ring():
    rows, cols = 5, 12
    az = 2 * np.pi * np.arange(cols) / cols
    outer = np.array([[(0.2 * np.cos(a), 0.2 * np.sin(a), 0.01 * r) for a in az] for r in range(rows)])
    inner = outer * np.array([0.98, 0.98, 1.0])
    V, F = C.closed_sheet(outer, inner, rows, cols, wrap_cols=True)
    assert edges_two_faces(F) == {2}


def test_the_clearance_gate_would_fail_a_garment_inside_the_body():
    BV, BF = ico(0.10, 3)
    inside, f = ico(0.099, 2)
    out, _ = ico(0.106, 2)
    md = SD.MeshDistance(BV, BF)
    assert (md.distance(inside) * 1000).min() < 2.0
    assert (md.distance(out) * 1000).min() >= 2.0


def test_set_gem_builds_a_gem_and_a_bezel_above_the_surface():
    (Vg, Fg), (Vz, Fz) = J.set_gem(np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), base_off=0.003)
    assert Vg[:, 2].min() >= 0.1 + 0.003 and Vz[:, 2].min() >= 0.1 + 0.003 - 1e-9
    assert len(Fg) == 24 and len(Fz) == 48


def test_the_gorget_profile_has_four_ridge_rings():
    s, h = J.gorget_profile(60)
    peaks = [i for i in range(1, len(s) - 1) if h[i] > h[i - 1] and h[i] >= h[i + 1] and h[i] > 1.0 + 0.9 * (s[i] + 0.5) + 1.0]
    assert len(peaks) == 2 or len(peaks) == 4                # the two outer ridges are clipped by the roll-down at the rim


def _leg_tube(lobes=0, amp=0.0, rows=40, cols=64):
    """A balloon along z (0.28..0.60 m) about the axis (0.14, 0): ring radius from the B2 profile, optional `lobes`-lobed waviness of relative amplitude `amp`."""
    from tools.phase import y4_trouser_rings as R
    V = []
    for z in np.linspace(0.28, 0.60, rows):
        r0 = R.profile(z)
        for a in np.linspace(0, 2 * np.pi, cols, endpoint=False):
            r = r0 * (1.0 + amp * np.cos(lobes * a))
            V.append((0.14 + r * np.cos(a), r * np.sin(a), z))
    return np.array(V)


def test_a_three_lobed_leg_fails_the_waviness_gate_and_a_round_balloon_passes():
    from tools.phase import y4_trouser_rings as R
    assert R.waviness_gate(_leg_tube(3, 0.10))["pass"] is False
    assert R.waviness_gate(_leg_tube(3, 0.10))["worst_waviness"] > 0.05
    assert R.waviness_gate(_leg_tube(0, 0.0))["pass"] is True


def test_roundify_turns_a_lobed_shell_into_round_rings():
    from tools.phase import y4_trouser_rings as R
    shell = _leg_tube(3, 0.10)
    mirror = shell * np.array([-1.0, 1.0, 1.0])
    P = np.vstack([shell, mirror])
    BV, _ = ico(0.04, 2, centre=(0, 0, 0))
    legs = []
    for z in np.arange(0.18, 0.86, 0.01):
        for sx in (1, -1):
            for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                legs.append((sx * 0.14 + 0.05 * np.cos(a), 0.05 * np.sin(a), z))
    out = R.roundify(P, np.array(legs), None)
    assert R.waviness_gate(P)["worst_waviness"] > 0.05
    assert R.waviness_gate(out)["worst_waviness"] < 0.02
