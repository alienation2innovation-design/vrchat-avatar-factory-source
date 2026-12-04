"""The trouser outer-line measure (tools/phase/trouser_taper.py): a known profile gives the known taper and station, a straight leg gives none, and a leg that cannot be measured refuses instead of
answering.  Pure numpy; no application."""
import numpy as np
import pytest

from tools.phase import trouser_taper as TT


def _leg(sign, outer_at):
    """A ring of cloth vertices every 5 mm of height whose outer |x| follows `outer_at(z)` (metres)."""
    rows = []
    for z in np.arange(0.2, 0.8, 0.005):
        r = outer_at(z)
        for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            rows.append((sign * (0.12 + (r - 0.12) * abs(np.cos(a))), 0.05 * np.sin(a), z))
    return np.array(rows)


def _bulge(z):                                                    # 200 mm at the hip, 290 mm at z 0.58, 228 mm at the hem band
    return float(np.interp(z, [0.19, 0.58, 0.79], [0.228, 0.290, 0.200]))


def test_a_known_bulge_reads_its_taper_and_where_it_sits():
    V = np.vstack([_leg(1.0, _bulge), _leg(-1.0, lambda z: 0.25)])
    got = TT.measure(V, range(len(V)), outer_percentile=100)
    left, right = got["legs"]["left"], got["legs"]["right"]
    assert abs(left["taper_max_to_hem_mm"] - 62.0) < 3.0 and abs(left["max_station_z_m"] - 0.58) < 0.011 and 0.55 < left["max_station_fraction"] < 0.75      # the bulge is in the upper part, not the lower third
    assert right["taper_max_to_hem_mm"] == 0.0 and got["worst_taper_mm"] == left["taper_max_to_hem_mm"]                                                      # a straight leg has no taper
    assert "prediction" in got["reading"]


def test_only_the_named_cloth_and_the_named_side_are_measured():
    cloth, other = _leg(1.0, lambda z: 0.25), _leg(1.0, _bulge)                  # another garment on the same leg bulges; the trouser cloth is straight
    V = np.vstack([cloth, other, _leg(-1.0, lambda z: 0.25)])
    idx = list(range(len(cloth))) + list(range(len(cloth) + len(other), len(V)))
    assert TT.measure(V, idx, outer_percentile=100)["worst_taper_mm"] == 0.0


def test_a_leg_that_cannot_be_measured_refuses():
    V = _leg(1.0, _bulge)
    with pytest.raises(TT.TaperRefused, match="right leg selects only 0"):
        TT.measure(V, range(len(V)))
    with pytest.raises(TT.TaperRefused, match="bands hold cloth"):
        TT.taper(V[:30], hip_z_m=0.79, hem_z_m=0.19, z_bottom_m=0.2, z_top_m=0.8)


def test_material_vertices_selects_by_slot():
    obj = {"verts": np.zeros((6, 3)), "loop_vert": np.array([0, 1, 2, 3, 4, 5]), "poly_start": np.array([0, 3]), "poly_total": np.array([3, 3]), "poly_mat": np.array([0, 1])}
    assert TT.material_vertices(obj, 1).tolist() == [3, 4, 5] and TT.material_vertices(obj, 0).tolist() == [0, 1, 2]


def _tube(sign, outer_at):
    """A leg tube: at every 5 mm of height a ring whose x runs from 0.01 (inner) to outer_at(z) and whose depth is 0.15 either way."""
    rows = []
    for z in np.arange(0.2, 0.8, 0.005):
        r = outer_at(z)
        for a in np.linspace(0, 2 * np.pi, 32, endpoint=False):
            rows.append((sign * (0.01 + (r - 0.01) * (0.5 + 0.5 * np.cos(a))), 0.15 * np.sin(a), z))
    return np.array(rows)


def _thigh_bulge(z):                                              # hip 196 -> 286 at z 0.58 -> plateau 272 -> hem 228: the measured z4c line
    return float(np.interp(z, [0.19, 0.22, 0.28, 0.43, 0.55, 0.58, 0.67, 0.79, 0.82], [0.228, 0.229, 0.248, 0.272, 0.276, 0.286, 0.243, 0.196, 0.188]))


def test_straightening_moves_only_the_outer_side_laterally_and_meets_the_line():
    V = np.vstack([_tube(1.0, _thigh_bulge), _tube(-1.0, _thigh_bulge)])
    idx = range(len(V))
    before = TT.measure(V, idx, outer_percentile=100)
    D, tables, moved = TT.straighten(V, idx, outer_percentile=100)
    after = TT.measure(V + D, idx, outer_percentile=100)
    assert before["worst_taper_mm"] > 50 and after["worst_taper_mm"] <= 20.0                                                        # the recorded criterion: widest band at most 20 mm outside the hem
    assert all(v["max_station_fraction"] <= 0.34 for v in after["legs"].values())                                                    # and it sits in the lower third
    assert not D[:, 1].any() and not D[:, 2].any()                                                                                   # depth and height never move
    inner = np.abs(V[:, 0]) <= TT.STRAIGHTEN_DEFAULTS["pivot_x_m"]
    assert not D[inner].any()                                                                                                        # the inner leg and the crotch are untouched
    pinned = (V[:, 2] < TT.STRAIGHTEN_DEFAULTS["pin_below_z_m"] - 0.01) | (V[:, 2] > 0.79)
    assert np.abs(D[pinned]).max() < 1e-9                                                                                            # the ankle gather and the sash seam are untouched
    assert (np.sign(V[:, 0]) * D[:, 0]).max() <= 1e-12                                                                               # nothing is ever pushed outward
    assert len(moved) and min(t["scale_min"] for t in tables.values()) >= TT.STRAIGHTEN_DEFAULTS["scale_floor"]
    order_before = np.argsort(np.abs(V[moved, 0]), kind="stable")                                                                    # a monotone compression: no vertex overtakes another at the same height
    ring = (np.abs(V[:, 2] - 0.58) < 1e-9) & (V[:, 0] > 0)
    a, b = np.abs(V[ring, 0]), np.abs((V + D)[ring, 0])
    assert (np.argsort(a, kind="stable") == np.argsort(b, kind="stable")).all() and order_before is not None


def test_a_leg_already_inside_the_line_is_left_alone_and_a_crushing_scale_refuses():
    straight = np.vstack([_tube(1.0, lambda z: 0.2), _tube(-1.0, lambda z: 0.2)])
    D, _t, moved = TT.straighten(straight, range(len(straight)), outer_percentile=100)
    assert not D.any() and len(moved) == 0
    V = np.vstack([_tube(1.0, _thigh_bulge), _tube(-1.0, _thigh_bulge)])
    with pytest.raises(TT.TaperRefused, match="lateral scale"):
        TT.straighten(V, range(len(V)), outer_percentile=100, pivot_x_m=0.16)


def test_smoothness_reads_a_flat_sheet_as_flat_and_a_crumpled_one_as_sharper():
    n = 12
    V = np.array([(i * 0.01, j * 0.01, 0.0) for i in range(n) for j in range(n)], float)
    tris = np.array([t for i in range(n - 1) for j in range(n - 1) for t in ((i * n + j, (i + 1) * n + j, i * n + j + 1), ((i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1))])
    flat = TT.smoothness(V, tris)
    assert flat["p95_deg"] == 0.0 and flat["over_60"] == 0 and flat["edges"] > 200
    bumpy = V.copy()
    bumpy[:, 2] = 0.008 * ((np.arange(len(V)) * 7919) % 5 - 2)                                                                       # a deterministic crumple
    rough = TT.smoothness(bumpy, tris)
    assert rough["p95_deg"] > 60 and rough["over_60"] > flat["over_60"]


def test_triangles_fan_a_snapshot_object_by_slot():
    obj = {"loop_vert": np.array([0, 1, 2, 3, 4, 5, 6]), "poly_start": np.array([0, 4]), "poly_total": np.array([4, 3]), "poly_mat": np.array([0, 1])}
    assert TT.triangles(obj, 0).tolist() == [[0, 1, 2], [0, 2, 3]] and TT.triangles(obj).shape == (3, 3)


def test_the_line_never_goes_under_the_bodys_own_outline_plus_clearance():
    """The hip's widest point can stand outside a straight hip-to-low line (the first real dispatch refused itself 1.2 mm off the hip): the LINE yields per band; no vertex is clamped."""
    V = np.vstack([_tube(1.0, _thigh_bulge), _tube(-1.0, _thigh_bulge)])
    hip = lambda z: float(np.interp(z, [0.2, 0.62, 0.70, 0.78, 0.8], [0.15, 0.18, 0.215, 0.19, 0.185]))          # a body whose hip reaches 215 mm at z 0.70
    body = np.vstack([_tube(1.0, hip), _tube(-1.0, hip)])
    free, _t, _m = TT.straighten(V, range(len(V)), outer_percentile=100)
    D, tables, _m = TT.straighten(V, range(len(V)), outer_percentile=100, body=body)
    ring = np.abs(V[:, 2] - 0.70) < 1e-9
    assert np.abs((V + free)[ring, 0]).max() < 0.215                                                               # without the body the line cuts through the hip
    got = np.abs((V + D)[ring, 0]).max()
    assert got >= 0.215 + 0.003 and got > np.abs((V + free)[ring, 0]).max() + 0.01                                 # with it the cloth stays outside the hip: the smoothing may use part of the 8 mm margin, never the body (the writer's hard floor is 3 mm on the triangles)
    assert TT.measure(V + D, range(len(V)), outer_percentile=100)["worst_taper_mm"] <= 20.0                        # and the recorded criterion still holds
    arm = body.copy(); arm[:, 0] = np.sign(arm[:, 0]) * 0.45                                                       # a hanging hand far outside the leg is not the leg's outline
    D2, _t2, _m2 = TT.straighten(V, range(len(V)), outer_percentile=100, body=np.vstack([body, arm]))
    assert np.allclose(D, D2)


def test_a_piece_lying_on_the_leg_follows_the_cloth_and_is_not_torn():
    V = np.vstack([_tube(1.0, _thigh_bulge), _tube(-1.0, _thigh_bulge)])
    n = len(V)
    flap = np.array([(-(_thigh_bulge(z) + 0.004), 0.0, z) for z in np.arange(0.30, 0.86, 0.01)] + [(-0.05, 0.0, 0.5)])        # a strip 4 mm outside the right leg's cloth, running up past the hip band, plus one vertex inside the pivot line
    W = np.vstack([V, flap])
    D, tables, _m = TT.straighten(W, range(n), outer_percentile=100)
    C = TT.carry(W, range(n, len(W)), tables)
    assert not C[:n].any() and not C[:, 1].any() and not C[:, 2].any()                                                         # only the named vertices move, and only in x
    assert not C[-1].any()                                                                                                    # inside the pivot line: untouched
    top = W[n:-1, 2] > 0.79
    assert np.abs(C[n:-1][top]).max() < 1e-9                                                                                   # above the hip band the strip is pinned like the cloth: it is not torn off its seam
    after = W + D + C
    for row in range(n, len(W) - 1):                                                                                          # at every height the strip is still outside the cloth it lies on, and close to it
        z = W[row, 2]
        ring = (np.abs(after[:n, 2] - z) < 0.0026) & (after[:n, 0] < 0)
        if ring.any():
            gap = abs(after[row, 0]) - np.abs(after[:n][ring, 0]).max()
            assert -1e-9 <= gap <= 0.0045
    step = np.abs(np.diff(C[n:-1, 0]))
    assert step.max() < 0.012                                                                                                 # continuous along the strip: neighbouring vertices 10 mm apart never part by more than the cloth itself bends


def test_a_hip_corrective_keeps_its_absolute_rows_on_its_own_side_only():
    V = np.array([(0.2, 0, 0.5), (0.25, 0, 0.6), (-0.2, 0, 0.5), (-0.25, 0, 0.6)])
    D = np.array([(-0.03, 0, 0), (-0.05, 0, 0), (0.03, 0, 0), (0.05, 0, 0)])
    restore = {"left": ["Corr_Hip90_L", "Corr_Hip110_L"], "right": ["Corr_Hip90_R"]}
    assert np.array_equal(TT.key_displacement(V, D, "Corr_Knee90_L", restore), D)                                             # any other key keeps its delta everywhere
    got = TT.key_displacement(V, D, "Corr_Hip110_L", restore)
    assert not got[:2].any() and np.array_equal(got[2:], D[2:])                                                                # the left hip key: absolute on the left leg, delta kept on the right
    got = TT.key_displacement(V, D, "Corr_Hip90_R", restore)
    assert not got[2:].any() and np.array_equal(got[:2], D[:2])
    basis_new, key_old = V + D, V + np.array([(0.01, 0.02, 0)] * 4)                                                            # with the key fully on, the left leg is exactly where the key had it before
    key_new = key_old + TT.key_displacement(V, D, "Corr_Hip110_L", restore)
    assert np.allclose((basis_new + (key_new - basis_new))[:2], key_old[:2]) and np.allclose((key_new - basis_new)[2:], (key_old - V)[2:])
    assert np.array_equal(TT.key_displacement(V, D, "Corr_Hip110_L", None), D)


# =========================================================================== forward depth (the bump attempt-11, which moved only x, never touched; Gary rejected it 2026-11-07, dr-0482)
def _depth_leg(sign=1.0, bump=0.06):
    """A leg as rings: forward is -y.  The front rises over z 0.45-0.75, the back is plain."""
    rows = []
    for z in np.arange(0.20, 0.86, 0.01):
        for a in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            front = 0.09 + 0.05 * (z - 0.40) + bump * np.exp(-((z - 0.60) / 0.07) ** 2)
            f = np.cos(a) * (front if np.cos(a) > 0 else 0.15)
            rows.append((sign * (0.14 + 0.08 * np.sin(a)), -f, z))
    return np.array(rows, float)


def test_the_depth_line_moves_only_forward_cloth_only_backward_and_only_in_depth():
    P = _depth_leg()
    D, t = TT.straighten_depth_leg(P, z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.0)
    assert np.all(D[:, 0] == 0) and np.all(D[:, 2] == 0)                                  # nothing but depth
    assert np.all(D[:, 1] >= 0)                                                           # forward is -y: a move toward the body is +y, never further forward
    assert np.all(D[-P[:, 1] <= 0.03, 1] == 0)                                            # behind the pivot nothing moves
    assert np.all(D[(P[:, 2] < 0.40) | (P[:, 2] > 0.82), 1] == 0)                         # outside the band the rows are pinned
    assert TT.depth_prominence(P + D, z_low_m=0.44, z_high_m=0.78) < 0.25 * TT.depth_prominence(P, z_low_m=0.44, z_high_m=0.78)
    assert t["max_move_mm"] > 40 and len(t["band_z_m"]) == len(t["scale_per_band"])


def test_fullness_is_a_declared_parameter_and_keeps_that_much_cloth():
    P = _depth_leg()
    D0, t0 = TT.straighten_depth_leg(P, z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.0)
    D2, t2 = TT.straighten_depth_leg(P, z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.025)
    assert t2["max_move_mm"] < t0["max_move_mm"]
    assert t2["fullness_mm"] == 25.0 and t0["fullness_mm"] == 0.0


def test_a_front_already_inside_the_line_is_left_alone_and_a_crushing_scale_refuses():
    flat = _depth_leg(bump=0.0)
    D, _ = TT.straighten_depth_leg(flat, z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.01)
    assert np.abs(D).max() < 0.002
    with pytest.raises(TT.TaperRefused):
        TT.straighten_depth_leg(_depth_leg(bump=0.5), z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.0, scale_floor=0.6)


def test_both_legs_get_their_own_line_and_the_selection_is_the_named_cloth():
    L, R = _depth_leg(1.0), _depth_leg(-1.0, bump=0.04)
    V = np.vstack([L, R, [[0.0, -0.5, 0.6]]])
    cloth = list(range(len(L) + len(R)))
    D, tables, moved = TT.straighten_depth(V, cloth, z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.0)
    assert set(tables) == {"left", "right"} and tables["left"]["max_move_mm"] > tables["right"]["max_move_mm"]
    assert np.all(D[-1] == 0) and len(moved) > 0                                          # a vertex that is not cloth does not move


def test_a_piece_lying_on_the_front_follows_the_cloth_by_height_and_side():
    P = _depth_leg()
    D, tables, _ = TT.straighten_depth(P, list(range(len(P))), z_low_m=0.44, z_high_m=0.78, pivot_forward_m=0.03, fullness_m=0.0, legs=(("left", 1.0),))
    flap = np.array([[0.20, -0.20, 0.60], [0.20, -0.20, 0.30], [0.20, 0.10, 0.60]])
    V = np.vstack([P, flap]); ids = [len(P), len(P) + 1, len(P) + 2]
    Dc = TT.carry_depth(V, ids, tables, pivot_forward_m=0.03, legs=(("left", 1.0),))
    assert Dc[len(P), 1] > 0.02 and Dc[len(P), 0] == 0 and Dc[len(P), 2] == 0             # at the bump: carried back with the cloth
    assert Dc[len(P) + 1, 1] == 0 and Dc[len(P) + 2, 1] == 0                              # below the band, or behind the pivot: stays
