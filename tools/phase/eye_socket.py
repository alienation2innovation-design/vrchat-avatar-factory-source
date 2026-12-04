"""v5j K3: the eye SOCKET as its own object (sculpt-mastery C3.2; refutations RH-3/4/7/8/9 stand).

Cut the design aperture out of the head (the body keeps an OPEN rim loop on purpose), then build a separate closed part: a thin-walled cup whose rim vertices coincide with the body's rim loop, whose wall runs back
into the head along each rim vertex's own meridian toward the eye axis and closes at an apex, carrying a rolled eyelid ring on the rim; the lens eyeball (a = half the aperture width, b = half its height, c fixed from the
available depth, never fitted) seats inside the cup.  Body-surface self-intersection is structurally impossible because the body is only ever cut, never reshaped: the body's hard checks are evaluated WITHOUT the socket
part; the socket part carries its own 0-crossing checks against the body and against the eyeball.

Gates (hard): socket part closed (0 boundary edges) and 0 self-crossings; socket-vs-body 0 crossings; socket-vs-eyeball 0 crossings; rim deviation to the plate-calibrated aperture outline <= 1 mm (calibration only, J0).

    construct(V, F, polygon_xz, eye_centre, ...) -> dict
"""
from __future__ import annotations

import numpy as np

REPO_SENTINEL = None


def _closed_cup(rim, axis, depth, thick, lid_mm=0.9, rows=10, s_end=0.8):
    """Rim loop (N,3) -> closed cup.  Outer wall: rows shrink each rim vertex toward the apex point (a smoothstep to `s_end` of the way, plus a forward bulge so the bowl is rounded), closed by a fan to the apex.  Inner wall:
    the outer offset by `thick` against its own surface normals (toward the cavity), closed by its own fan.  Rim: a rolled lid `lid_mm` in front of the body's rim loop joins outer row 0 to inner row 0."""
    from tools.phase import clearance as CL
    n = len(rim)
    c = rim.mean(axis=0)
    ax = axis / np.linalg.norm(axis)
    apex_o = c + ax * depth
    outer = []
    for k in range(rows):
        t = k / (rows - 1)
        s = s_end * t * t * (3 - 2 * t)
        ring = rim * (1 - s) + apex_o * s
        ring = ring + ax * depth * (np.sin(np.pi * t * 0.5) ** 1.5) * (1 - s_end * 0.5)
        outer.append(ring)
    outer = np.array(outer)
    grid = np.vstack([outer.reshape(-1, 3), apex_o[None, :]])
    apex_i = len(grid) - 1
    Fg = []
    for k in range(rows - 1):
        for i in range(n):
            j = (i + 1) % n
            Fg += [[k * n + i, k * n + j, (k + 1) * n + j], [k * n + i, (k + 1) * n + j, (k + 1) * n + i]]
    for i in range(n):
        Fg += [[(rows - 1) * n + i, (rows - 1) * n + (i + 1) % n, apex_i]]
    Fg = np.array(Fg, np.int64)
    Nn = CL.vertex_normals(grid, Fg, smooth=4)
    centre_pt = c + ax * depth * 0.5
    Nn = np.where((np.einsum("ij,ij->i", Nn, grid - centre_pt) < 0)[:, None], -Nn, Nn)       # outward = away from the cavity
    inner = grid - Nn * thick
    lid_out = rim - ax * lid_mm / 1000.0
    ng = len(grid)
    V = np.concatenate([grid, inner, lid_out])
    off_l = 2 * ng
    F = [Fg, Fg[:, ::-1] + ng]
    rim_f = []
    for i in range(n):
        j = (i + 1) % n
        rim_f += [[j, i, off_l + i], [j, off_l + i, off_l + j]]                              # outer row 0 -> lid
        rim_f += [[off_l + j, off_l + i, ng + i], [off_l + j, ng + i, ng + j]]               # lid -> inner row 0
    F.append(np.array(rim_f, np.int64))
    return V, np.vstack(F)


def _closed_cup_nested(rim, axis, depth, thick, lid_mm=0.9, rows=10):
    """v2: NESTED SIMILAR CURVES.  Every row is the rim loop projected on the plane perpendicular to the axis, scaled about the loop centre by sqrt(1 - s^2) and pushed back by depth*s (a quarter ellipsoid whose
    cross-section at the rim IS the aperture outline); the inner wall is the same surface scaled by k = 1 - thick/r_min and set back by `thick`, so the walls are separated by at least `thick` everywhere and cannot fold at
    the aperture corners.  Closed by a flat polar fan at the last row.  The rim loop must be star-shaped about its centre."""
    n = len(rim)
    c = rim.mean(axis=0)
    ax = axis / np.linalg.norm(axis)
    rel = rim - c
    inplane = rel - np.outer(rel @ ax, ax)
    depth_rim = rel @ ax                                         # the rim's own offset along the axis (the lid is not planar)
    r_min = np.linalg.norm(inplane, axis=1).min()
    k = max(0.2, 1.0 - thick / max(r_min, 1e-6))
    def surf(scale, shift):
        out = []
        for j in range(rows):
            s = j / (rows - 1) * 0.92
            ring = c + inplane * (scale * np.sqrt(1 - s * s)) + np.outer(depth_rim * (1 - s) + depth * s + shift, ax)
            out.append(ring)
        return np.array(out)
    outer = surf(1.0, 0.0)
    inner = surf(k, -thick)
    apex_o = c + ax * (depth * 0.92 + 0.0)
    apex_i = c + ax * (depth * 0.92 - thick)
    V = np.concatenate([outer.reshape(-1, 3), apex_o[None], inner.reshape(-1, 3), apex_i[None], rim - ax * lid_mm / 1000.0])
    off_o, ap_o = 0, rows * n
    off_i, ap_i = rows * n + 1, rows * n + 1 + rows * n
    off_l = ap_i + 1
    F = []
    for j in range(rows - 1):
        for i in range(n):
            a = (i + 1) % n
            F += [[off_o + j * n + i, off_o + j * n + a, off_o + (j + 1) * n + a], [off_o + j * n + i, off_o + (j + 1) * n + a, off_o + (j + 1) * n + i]]
            F += [[off_i + j * n + a, off_i + j * n + i, off_i + (j + 1) * n + i], [off_i + j * n + a, off_i + (j + 1) * n + i, off_i + (j + 1) * n + a]]
    for i in range(n):
        a = (i + 1) % n
        F += [[off_o + (rows - 1) * n + i, off_o + (rows - 1) * n + a, ap_o]]
        F += [[off_i + (rows - 1) * n + a, off_i + (rows - 1) * n + i, ap_i]]
        F += [[off_o + a, off_o + i, off_l + i], [off_o + a, off_l + i, off_l + a]]
        F += [[off_l + a, off_l + i, off_i + i], [off_l + a, off_i + i, off_i + a]]
    return V, np.array(F, np.int64)


def apex_collapse(V, F):
    """Weld coincident vertices (the collapsed apex rows) and drop zero-area faces."""
    key = np.round(V * 1e7).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V2 = V[first]
    F2 = inv.ravel()[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    return V2, F2[ok]


def boundary_edge_count(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())


def socket_part(rim, axis, depth_m, thick_m=0.0012, lid_mm=0.9, rows=10):
    V, F = _closed_cup_nested(np.asarray(rim, float), np.asarray(axis, float), depth_m, thick_m, lid_mm, rows)
    return V, F


def orient_outward(V, F):
    """Flip faces so the signed volume is positive (outward normals)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    return F if vol >= 0 else F[:, ::-1].copy()


def lens_ellipsoid(centre, axes_m, axis, n_u=40, n_v=24):
    """Ellipsoid lens, semi-axes (a, b, c) with c along `axis`."""
    ax = axis / np.linalg.norm(axis)
    up = np.array([0, 0, 1.0])
    e1 = np.cross(up, ax)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(ax, e1)
    a, b, c = axes_m
    V, F = [], []
    for j in range(n_v + 1):
        ph = np.pi * j / n_v
        for i in range(n_u):
            th = 2 * np.pi * i / n_u
            V.append(centre + e1 * a * np.sin(ph) * np.cos(th) + e2 * b * np.sin(ph) * np.sin(th) + ax * c * np.cos(ph))
    for j in range(n_v):
        for i in range(n_u):
            k = (i + 1) % n_u
            p, q = j * n_u + i, j * n_u + k
            r, s = (j + 1) * n_u + i, (j + 1) * n_u + k
            F += [[p, q, s], [p, s, r]]
    V = np.array(V)
    F = np.array(F, np.int64)
    return apex_collapse(V, F)
