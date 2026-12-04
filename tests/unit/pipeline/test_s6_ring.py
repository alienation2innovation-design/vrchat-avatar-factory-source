"""S6 ring pieces: the shell-aware clearance fit lays a piece over an open shell and never tears it."""
import numpy as np

from tools.phase import s6_ring as RG


def plane(n, size, z, flip=False):
    xs = np.linspace(-size, size, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], 1)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return V, (F[:, ::-1] if flip else F)


def test_signed_distance_is_positive_on_the_normal_side_and_negative_behind():
    TV, TF = plane(21, 0.1, 0.0)                       # counter-clockwise from +z: normals point up
    sh = RG.ShellSigned(TV, TF, per_face=8)
    sd, n = sh.query(np.array([[0.01, 0.01, 0.005], [0.02, -0.01, -0.004]]))
    assert sd[0] > 0.0049 and sd[1] < -0.0039 and np.allclose(n[0], [0, 0, 1], atol=1e-6)


def test_shell_clearance_fit_lifts_a_piece_that_lies_in_the_shell_to_the_floor_and_leaves_clear_vertices():
    TV, TF = plane(21, 0.1, 0.0)
    V, F = plane(11, 0.05, -0.003)                     # 3 mm BEHIND the shell
    V[:, 0] += 0.0
    V2, need, hist = RG.shell_clearance_fit(V, F, TV, TF, 4.0)
    sd, _ = RG.ShellSigned(TV, TF, per_face=8).query(V2)
    assert (sd * 1000 >= 3.9).all() and need.max() > 6.9
    Vfar = V.copy()
    Vfar[:, 2] = 0.02                                  # already 20 mm clear: untouched
    V3, need3, _ = RG.shell_clearance_fit(Vfar, F, TV, TF, 4.0)
    assert need3.max() == 0 and np.allclose(V3, Vfar)


def test_lay_over_shell_moves_every_layer_by_the_offset_the_innermost_needs():
    TV, TF = plane(31, 0.15, 0.0)
    sh = RG.ShellSigned(TV, TF, per_face=8)
    xs = np.linspace(-0.05, 0.05, 11)
    X, Y = np.meshgrid(xs, xs)
    inner = np.stack([X.ravel(), Y.ravel(), np.full(X.size, -0.006)], 1)       # the back layer: 6 mm BEHIND the wall
    outer = inner.copy()
    outer[:, 2] = 0.010                                                          # the front layer: 10 mm clear, 16 mm from the back layer
    P = np.vstack([inner, outer])
    P2, info = RG.lay_over_shell(P, sh, 0.012)
    sd, _ = sh.query(P2)
    assert sd[:len(inner)].min() * 1000 >= 11.9                                  # the back layer clears by the floor
    assert abs((P2[len(inner):, 2] - P2[:len(inner), 2]).mean() - 0.016) < 1e-6  # the layers keep their spacing


def test_lay_over_shell_z_slides_each_height_rigidly_and_clears_a_leaning_wall():
    # a wall that leans toward the sheet as it goes up (normal tilts), a sheet that stands vertically behind it
    xs = np.linspace(-0.1, 0.1, 21)
    zs = np.linspace(0.0, 0.3, 31)
    X, Z = np.meshgrid(xs, zs)
    wall = np.stack([X.ravel(), 0.1 * Z.ravel() + 0.0 * X.ravel(), Z.ravel()], 1)           # y = 0.1 z
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    sh = RG.ShellSigned(wall, F[:, ::-1], per_face=6)                                         # outward = -y side
    sheet = np.stack([X.ravel() * 0.5, np.full(X.size, 0.005), Z.ravel()], 1)                 # behind / inside the wall at the top
    P2, info = RG.lay_over_shell_z(sheet, sh, 0.010)
    assert info["min_clearance_mm_after"] >= 9.0
    # rigid per height: points at one height share one displacement
    top = np.isclose(sheet[:, 2], 0.3)
    dsp = P2[top] - sheet[top]
    assert np.allclose(dsp, dsp[0], atol=1e-9)


def test_thin_stack_brings_stacked_layers_toward_the_innermost_and_keeps_it_in_place():
    xs = np.linspace(-0.1, 0.1, 21)
    zs = np.linspace(0.0, 0.3, 31)
    X, Z = np.meshgrid(xs, zs)
    wall = np.stack([X.ravel(), np.zeros(X.size), Z.ravel()], 1)                          # a vertical wall at y = 0, outward = -y
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    sh = RG.ShellSigned(wall, F, per_face=6)
    px, pz = np.meshgrid(np.linspace(-0.05, 0.05, 11), np.linspace(0.05, 0.25, 21))
    layers = [np.stack([px.ravel(), np.full(px.size, -h), pz.ravel()], 1) for h in (0.010, 0.020, 0.040)]       # three stacked pleats: 10, 20 and 40 mm off the wall
    P = np.vstack(layers)
    P2, info = RG.thin_stack(P, sh, 0.5, bin_m=0.05, inner_pct=5.0)
    n = len(layers[0])
    assert info["thinned"] and np.allclose(P2[:n, 1], -0.010, atol=1e-9)                   # the innermost layer stays
    assert np.allclose(P2[n:2 * n, 1], -0.015, atol=1e-9) and np.allclose(P2[2 * n:, 1], -0.025, atol=1e-9)    # the others are halved above it
    assert np.allclose(P2[:, [0, 2]], P[:, [0, 2]])                                         # plan shape untouched


def test_lay_over_shell_xz_bends_a_panel_over_a_groove_and_stays_flush_where_the_wall_is_flat():
    # a wall (outward = -y) with a bump on one half: a stiff panel standing just behind it must clear the bump and stay close where the wall is flat
    xs = np.linspace(-0.1, 0.1, 41)
    zs = np.linspace(0.0, 0.2, 21)
    X, Z = np.meshgrid(xs, zs)
    Yw = np.where(X > 0, -0.02 * np.exp(-((X - 0.05) / 0.03) ** 2), 0.0)               # a 20 mm bump toward the viewer on the right half
    wall = np.stack([X.ravel(), Yw.ravel(), Z.ravel()], 1)
    idx = np.arange(X.size).reshape(X.shape)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
    F = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    sh = RG.ShellSigned(wall, F, per_face=6)
    px, pz = np.meshgrid(np.linspace(-0.08, 0.08, 17), np.linspace(0.02, 0.18, 17))
    sheet = np.stack([px.ravel(), np.full(px.size, 0.002), pz.ravel()], 1)
    P2, info = RG.lay_over_shell_xz(sheet, sh, 0.004, cell_m=0.02, reach_m=0.08, step_m=0.002, sample=10000)
    assert info["min_clearance_mm_after"] >= 3.5 and info["share_still_under_clear"] < 0.01
    left = P2[:, 0] < -0.04
    right = P2[:, 0] > 0.04
    assert (sheet[left, 1] - P2[left, 1]).max() * 1000 < 12.0                               # the flat half stays within a cell's smoothing of the 6 mm it needs
    assert (sheet[right, 1] - P2[right, 1]).max() > (sheet[left, 1] - P2[left, 1]).max()     # the bumped half is pushed further out
