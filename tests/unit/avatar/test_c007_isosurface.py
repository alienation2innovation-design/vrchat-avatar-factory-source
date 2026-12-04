"""c007 rev 9 I6: signed distance grid, surface nets and the Gaussian low-pass (synthetic sheets)."""
from __future__ import annotations

import numpy as np

from factory.avatar import c007_seamless as C

VOXEL = 0.003


def grid_sheet(height, *, n=61, half=0.09, ridge=None):
    """Open sheet z = height(x, y) over a square, normals UP (outward = +z)."""
    xs = np.linspace(-half, half, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Z = height(X, Y)
    v = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    f = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            f.append([a, b, c]); f.append([a, c, d])
    return v, np.asarray(f, np.int64)


def iso(v, f, t):
    g = C.sheet_signed_distance_grid(v, f, spacing_m=VOXEL, band_m=t + 3 * VOXEL)
    sv, sf = C.surface_nets(g["values"] + t, g["origin"], g["spacing"])
    return sv, sf


def central(sv, half=0.05):
    return sv[(np.abs(sv[:, 0]) < half) & (np.abs(sv[:, 1]) < half)]


def test_a_flat_sheet_gives_a_plane_at_t_within_the_voxel_error():
    v, f = grid_sheet(lambda x, y: 0.0 * x)
    sv, sf = iso(v, f, 0.005)
    c = central(sv)
    assert len(c) > 500
    assert np.abs(c[:, 2] - (-0.005)).max() < 0.25 * VOXEL
    assert C.fold_back_edge_count(sv, sf[(np.abs(sv[sf][:, :, 0]) < 0.05).all(axis=(1,)) & (np.abs(sv[sf][:, :, 1]) < 0.05).all(axis=1)]) == 0


def test_a_sharp_ridge_does_not_fold_the_isosurface_and_stays_at_t_from_the_sheet():
    """A convex ridge (roof, crest radius ~0): a normal offset inward by 5 mm crosses itself under the crest; the true offset does not."""
    v, f = grid_sheet(lambda x, y: -0.4 * np.abs(x))
    t = 0.005
    sv, sf = iso(v, f, t)
    c = central(sv, 0.04)
    from factory.avatar import c5_derive as D
    surf = D.SourceSurface(v, f)
    q, d, fi = surf.closest(c, k=48)
    sign = np.sign(((c - q) * surf.N[fi]).sum(axis=1))
    assert np.abs(sign * d + t).max() < 0.6 * VOXEL
    keep = (np.abs(sv[sf][:, :, 0]) < 0.04).all(axis=1) & (np.abs(sv[sf][:, :, 1]) < 0.04).all(axis=1)
    assert C.winding_disagreeing_faces(sf[keep]).sum() == 0


def test_the_lowpass_removes_a_ripple_it_is_meant_to_remove_and_keeps_the_mean_plane():
    amp = 0.001
    wavelength = 0.012
    v, f = grid_sheet(lambda x, y: amp * np.sin(2 * np.pi * x / wavelength) * np.sqrt(2.0) / 1.0, n=91)
    t = 0.005
    sv, sf = iso(v, f, t)
    c = central(sv, 0.04)
    lp = C.gaussian_lowpass_vertices(sv, sigma_m=0.1874 * 2.5 * 0.0063)
    cl = lp[(np.abs(lp[:, 0]) < 0.04) & (np.abs(lp[:, 1]) < 0.04)]
    assert cl[:, 2].std() < 0.5 * c[:, 2].std()
    assert abs(cl[:, 2].mean() - c[:, 2].mean()) < 0.1 * VOXEL


def test_an_open_sheet_leaves_spurious_membranes_the_caller_must_drop():
    """Rev 9 I1 finding: with no caps the sign flips across the open outline, and the zero set gains surface that is NOT a t-offset
    of the sheet (10 percent of the real sheet's isosurface vertices).  The zone must be filtered to vertices at depth t."""
    from factory.avatar import c5_derive as D
    v, f = grid_sheet(lambda x, y: 0.0 * x)
    sv, sf = iso(v, f, 0.005)
    q, d, fi = D.SourceSurface(v, f).closest(sv, k=48)
    depth = np.sign(((sv - q) * D.SourceSurface(v, f).N[fi]).sum(axis=1)) * d
    off = np.abs(depth + 0.005) > 0.0015
    assert off.any(), "uncapped: the membrane exists"
    assert (~off).sum() > 500, "and the true offset is still there to keep"
