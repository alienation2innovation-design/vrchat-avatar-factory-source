"""Y4 cloth from the approved pack (refined/B3_sash, C_sash_fitted, A_front, D_sigil_closeup): the hip-knotted black sash that REPLACES the old plain belt, its hanging tails, the gold rope, and the front panel
with its raised gold frame.  Host side (numpy); pieces are {"V","F"[, "UV"], "material"}.

    sash(body, shell)        band + knot lump (closed thin cloth ring)  -> "sash"
    tails(body, shell, ..)   two hanging cloth strips from the knot     -> "sash_tails"
    rope(...)                three gold strands hanging beside the tails -> "sash_rope"
    panel(body, shell)       pennant panel (closed plate, UV for the sigil texture) + "panel_rim" gold frame strips
Every piece is placed from a polar field of (body U trouser shell): nothing is placed by eye, nothing is pushed through the cloth underneath.  Gates (clearance to the body >= 2.0 mm exact; >= 3 mm from the
trouser shell for cloth lying on it; 0 self crossings; 0 crossings with body / trousers) are run by tools/phase/y4_build.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL  # noqa: E402
from tools.phase.y4_garments import exact_repair  # noqa: E402

KNOT_AZ = np.deg2rad(-150.0)       # the avatar's right hip, front (x < 0, y < 0): the viewer's left in the pack's front view
SASH_Z = 1.06
SASH_H = 0.09
PANEL_Z_TOP = 1.004
PANEL_Z_TIP = 0.46
PANEL_W = 0.22                     # Z2b: B3's pennant is 385 x 975 px (0.395): 0.22 wide x 0.55 long


def dense(V, F, per_face=10, seed=11):
    """Dense surface sampling (vertices + random barycentric points): sparse mesh vertices under-read a surface between them."""
    rng = np.random.default_rng(seed)
    b = rng.dirichlet([1, 1, 1], size=(len(F), per_face))
    return np.vstack([V, np.einsum("nkj,njd->nkd", b, V[F]).reshape(-1, 3)])


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def gauss(d, s):
    return np.exp(-(d / s) ** 2)


def wrap(a):
    return np.angle(np.exp(1j * a))


def _smooth(R, iters=4):
    """Box-smooth the filled field (periodic in azimuth): the cell maxima are noisy at the 2.5 deg x 1 cm scale and a hanging strip would copy that noise into its edges."""
    for _ in range(iters):
        R = (np.roll(R, 1, axis=0) + 2 * R + np.roll(R, -1, axis=0)) / 4.0
        Rp = np.pad(R, ((0, 0), (1, 1)), mode="edge")
        R = (Rp[:, :-2] + 2 * R + Rp[:, 2:]) / 4.0
    return R


def _dilate(R, daz=1, dz=1):
    """Max over a (2*daz+1) x (2*dz+1) neighbourhood of the filled cells (cells with no sample stay empty): a thin cell must not read lower than its neighbour on a rounded surface."""
    out = R.copy()
    for da in range(-daz, daz + 1):
        for dj in range(-dz, dz + 1):
            sh = np.roll(np.roll(R, da, axis=0), dj, axis=1)
            out = np.maximum(out, sh)
    return out


class Polar:
    """Radius of a point set around a vertical axis: R(az, z) = the largest radius in the (az wedge, z slab) cell, gaps filled by the nearest good cell."""

    def __init__(self, P, centre, az_bins=144, dz=0.01, z0=0.5, z1=1.4):
        rel = P[:, :2] - centre
        r = np.linalg.norm(rel, axis=1)
        a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * np.pi)
        self.nz = int((z1 - z0) / dz)
        self.z0, self.dz, self.az_bins, self.c = z0, dz, az_bins, centre
        ai = (a / (2 * np.pi) * az_bins).astype(int) % az_bins
        zi = ((P[:, 2] - z0) / dz).astype(int)
        ok = (zi >= 0) & (zi < self.nz)
        R = np.full((az_bins, self.nz), -1.0)
        np.maximum.at(R, (ai[ok], zi[ok]), r[ok])
        self.R = R
        R = _dilate(R)
        for j in range(self.nz):
            col = R[:, j]
            g = col > 0
            if g.any() and (~g).any():
                R[~g, j] = np.interp(np.flatnonzero(~g), np.flatnonzero(g), col[g], period=az_bins)
        for i in range(az_bins):
            row = R[i]
            g = row > 0
            if g.any() and (~g).any():
                R[i, ~g] = np.interp(np.flatnonzero(~g), np.flatnonzero(g), row[g])
        self.Rs = R

    def at(self, az, z):
        fa = (np.asarray(az) % (2 * np.pi)) / (2 * np.pi) * self.az_bins
        fz = (np.asarray(z) - self.z0) / self.dz
        i0 = np.floor(fa).astype(int) % self.az_bins
        i1 = (i0 + 1) % self.az_bins
        j0 = np.clip(np.floor(fz).astype(int), 0, self.nz - 1)
        j1 = np.clip(j0 + 1, 0, self.nz - 1)
        ta, tz = fa - np.floor(fa), np.clip(fz - np.floor(fz), 0, 1)
        return ((1 - ta) * (1 - tz) * self.Rs[i0, j0] + ta * (1 - tz) * self.Rs[i1, j0] + (1 - ta) * tz * self.Rs[i0, j1] + ta * tz * self.Rs[i1, j1])


class PolarZ:
    """Like Polar but around a slanted axis: the centre is a function of z (here: the right leg's axis below the crotch, blending into the waist axis above it), so a thigh is near-circular about it."""

    def __init__(self, P, centre_of, az_bins=144, dz=0.01, z0=0.4, z1=1.2, rmax=0.33):
        self.centre_of = centre_of
        c = np.array([centre_of(z) for z in P[:, 2]])
        rel = P[:, :2] - c
        r = np.linalg.norm(rel, axis=1)
        keep = r < rmax                                              # the A-posed hand is at hip height, 0.4 m out: not part of the hip
        P, rel, r = P[keep], rel[keep], r[keep]
        a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * np.pi)
        self.nz = int((z1 - z0) / dz)
        self.z0, self.dz, self.az_bins = z0, dz, az_bins
        ai = (a / (2 * np.pi) * az_bins).astype(int) % az_bins
        zi = ((P[:, 2] - z0) / dz).astype(int)
        ok = (zi >= 0) & (zi < self.nz)
        R = np.full((az_bins, self.nz), -1.0)
        np.maximum.at(R, (ai[ok], zi[ok]), r[ok])
        R = _dilate(R)
        for j in range(self.nz):
            col = R[:, j]
            g = col > 0
            if g.any() and (~g).any():
                R[~g, j] = np.interp(np.flatnonzero(~g), np.flatnonzero(g), col[g], period=az_bins)
        for i in range(az_bins):
            row = R[i]
            g = row > 0
            if g.any() and (~g).any():
                R[i, ~g] = np.interp(np.flatnonzero(~g), np.flatnonzero(g), row[g])
        self.Rs = _smooth(R)

    at = Polar.at

    def point(self, a, z, extra=0.0):
        R = float(self.at(np.array([a]), np.array([z]))[0]) + extra
        c = self.centre_of(z)
        return np.array([c[0] + R * np.cos(a), c[1] + R * np.sin(a), z])


def right_leg_axis(shell):
    """centre_of(z): the right leg's axis (x < 0) for z below the crotch, the waist axis above, smoothly blended."""
    from tools.phase.y4_garments import leg_centres, CROTCH_Z
    zs, cl, cr, cw = leg_centres(shell)

    def centre_of(z):
        s = sm((z - CROTCH_Z) / 0.2)
        return np.array([(1 - s) * np.interp(z, zs, cr[:, 0]) + s * np.interp(z, zs, cw[:, 0]), (1 - s) * np.interp(z, zs, cr[:, 1]) + s * np.interp(z, zs, cw[:, 1])])
    return centre_of


def waist_centre(shell):
    m = np.abs(shell[:, 2] - 1.03) < 0.02
    return shell[m, :2].mean(axis=0)


def closed_sheet(outer, inner, rows, cols, wrap_cols=True):
    """Closed thin shell from two (rows, cols, 3) surfaces: outer, inner (reversed winding) and the edge strips at the first and last row (and across the seam if not wrapped)."""
    Vs = np.concatenate([outer.reshape(-1, 3), inner.reshape(-1, 3)])
    n = rows * cols
    F = []

    def quad(a, b, c, d, flip=False):
        F.extend([(a, c, b), (a, d, c)] if flip else [(a, b, c), (a, c, d)])
    ncol = cols if wrap_cols else cols - 1
    for r in range(rows - 1):
        for c in range(ncol):
            c2 = (c + 1) % cols
            a, b, cc, d = r * cols + c, r * cols + c2, (r + 1) * cols + c2, (r + 1) * cols + c
            quad(a, b, cc, d)
            quad(n + a, n + b, n + cc, n + d, flip=True)
    for r in (0, rows - 1):
        for c in range(ncol):
            c2 = (c + 1) % cols
            a, b = r * cols + c, r * cols + c2
            if r == 0:
                quad(a, b, n + b, n + a, flip=True)
            else:
                quad(a, b, n + b, n + a)
    if not wrap_cols:
        for c in (0, cols - 1):
            for r in range(rows - 1):
                a, d = r * cols + c, (r + 1) * cols + c
                if c == 0:
                    quad(a, d, n + d, n + a)
                else:
                    quad(a, d, n + d, n + a, flip=True)
    return Vs, np.asarray(F, np.int64)


def grid_faces(rows, cols, wrap_cols):
    F = []
    ncol = cols if wrap_cols else cols - 1
    for r in range(rows - 1):
        for c in range(ncol):
            c2 = (c + 1) % cols
            a, b, cc, d = r * cols + c, r * cols + c2, (r + 1) * cols + c2, (r + 1) * cols + c
            F += [(a, b, cc), (a, cc, d)]
    return np.asarray(F, np.int64)


def _repair_pair(outer, inner, BV, BF, SV, SF, min_mm, wrap_cols):
    """Push the INNER surface clear of body U trousers (exact distance >= min_mm) and carry the outer surface by the same displacement, so the cloth keeps its thickness."""
    rows, cols = inner.shape[:2]
    RV = np.vstack([BV, SV])
    RF = np.vstack([BF, SF + len(BV)])
    flat = inner.reshape(-1, 3)
    rep, hist = exact_repair(flat, grid_faces(rows, cols, wrap_cols), RV, RF, min_mm=min_mm, rounds=80)
    d = (rep - flat).reshape(inner.shape)
    print("repair pair:", hist[-1], "rounds", len(hist), "max move mm %.1f" % (np.linalg.norm(d, axis=-1).max() * 1000))
    return outer + d, inner + d


def sash(body, shell, az_bins=72, rows=8, thick=0.003, gap=0.0028):
    """The waist sash: a closed cloth ring around the waist, dipping towards the knot, with gather waves and the knot lump built into the band (one surface, so it cannot cross itself)."""
    BV, BF = body
    SV, SF = shell
    pts = np.vstack([dense(BV, BF)[dense(BV, BF)[:, 2] > 0.9], dense(SV, SF)[dense(SV, SF)[:, 2] > 0.9]])
    pts = pts[np.abs(pts[:, 0]) < 0.22]                                 # the torso and hips only: the A-posed arms and hands are at |x| > 0.3
    c = waist_centre(SV)
    pol = Polar(pts, c, az_bins=144, z0=0.9, z1=1.25)
    az = 2 * np.pi * np.arange(az_bins) / az_bins
    t = np.linspace(0.0, 1.0, rows)
    zc = SASH_Z - 0.022 * gauss(wrap(az - KNOT_AZ), 0.9)                 # the sash dips on the knot side
    outer = np.zeros((rows, az_bins, 3))
    inner = np.zeros((rows, az_bins, 3))
    for j, tv in enumerate(t):
        z = zc + (tv - 0.5) * SASH_H
        R = pol.at(az, z)
        R = np.maximum(R, np.roll(R, 1) * 0.0)
        # radial support = max of the field over a few cm of z and az (the band must clear the body AND the trousers' top edge under it)
        Rz = np.max([pol.at(az, z + dz) for dz in (-0.012, 0.0, 0.012)], axis=0)
        Rz = np.maximum(Rz, np.roll(Rz, 1))
        Rz = np.maximum(Rz, np.roll(Rz, -1))
        edge = 1.0 - sm(np.abs(tv - 0.5) / 0.5) * 0.0
        waves = (0.0035 * np.sin(11 * az + 7 * tv) + 0.0025 * np.sin(17 * az - 5 * tv + 1.0)) * (0.5 + 0.5 * np.sin(np.pi * tv))
        dk = wrap(az - KNOT_AZ)
        knot = 0.066 * gauss(dk, 0.40) * gauss(tv - 0.45, 0.50)                # Z2b: a fuller knot (pack B3 / C_sash_fitted: a thick gathered lump, not a swelling)
        knot += 0.012 * gauss(dk, 0.40) * np.sin(9 * (tv - 0.5) * np.pi + 3 * dk) * gauss(tv - 0.5, 0.5)
        r_in = Rz + gap
        r_out = r_in + thick + np.maximum(waves, -0.0015) + np.maximum(knot, 0.0)
        for arr, rr in ((outer, r_out), (inner, r_in)):
            arr[j, :, 0] = c[0] + rr * np.cos(az)
            arr[j, :, 1] = c[1] + rr * np.sin(az)
            arr[j, :, 2] = z
    outer, inner = _repair_pair(outer, inner, BV, BF, SV, SF, min_mm=3.2, wrap_cols=True)
    V, F = closed_sheet(outer, inner, rows, az_bins, wrap_cols=True)
    return {"V": V, "F": F, "material": "cloth_black", "_centre": c, "_polar": pol}


def tails(body, shell, centre, n=2, length=(0.38, 0.30), width=(0.085, 0.06), thick=0.003, rows=24, cols=7):
    """Hanging tails: from the knot down the outer right hip/thigh, each a closed thin strip lying outside the trouser shell with a slow sway.  Placed in polar coordinates about the right leg's own axis
    (a thigh is near-circular about it), so the support radius is read, not guessed; each strip is then pushed clear (exact) and carried as a closed pair."""
    BV, BF = body
    SV, SF = shell
    dB, dS = dense(BV, BF), dense(SV, SF)
    ptsT = np.vstack([dB[(dB[:, 2] > 0.4) & (dB[:, 2] < 1.15)], dS[(dS[:, 2] > 0.4) & (dS[:, 2] < 1.15)]])
    ptsT = ptsT[ptsT[:, 0] < 0.04]                                    # the right half only: the left leg must not feed this field
    cof = right_leg_axis(SV)
    pol = PolarZ(ptsT, cof, az_bins=144, z0=0.4, z1=1.15)
    pieces, paths = [], []
    for k in range(n):
        L, W = length[k], width[k]
        ztop = 0.984 - 0.012 * k                                          # under the sash band's lower edge (0.993 at the knot dip)
        zs = ztop - L * np.linspace(0, 1, rows)
        sway = (0.07 if k == 0 else 0.05) * np.sin(zs * 9 + 1.7 * k)
        a0 = np.deg2rad(185.0 + 40.0 * k)                              # about the local axis: 180 is straight out sideways, 270 is the front
        outer = np.zeros((rows, cols, 3))
        inner = np.zeros((rows, cols, 3))
        for i, z in enumerate(zs):
            a_c = a0 + sway[i]
            R0 = float(pol.at(np.array([a_c]), np.array([z]))[0])
            for j in range(cols):
                sacross = (j / (cols - 1) - 0.5) * W
                a = a_c - sacross / max(R0, 0.05)
                fold = 0.0015 * np.sin(2 * np.pi * (j / (cols - 1)) * 1.5 + z * 14 + k)
                for arr, extra in ((inner, 0.0075 + 0.004 * k), (outer, 0.0075 + 0.004 * k + thick + max(fold, -0.002))):
                    arr[i, j] = pol.point(a, z, extra)
        outer, inner = _repair_pair(outer, inner, BV, BF, SV, SF, min_mm=4.0, wrap_cols=False)
        V, F = closed_sheet(outer, inner, rows, cols, wrap_cols=False)
        pieces.append((V, F))
        paths.append((a0 + sway, zs, W))
    Vs, Fs, base = [], [], 0
    for v, f in pieces:
        Vs.append(v)
        Fs.append(f + base)
        base += len(v)
    return {"V": np.vstack(Vs), "F": np.vstack(Fs), "material": "cloth_black", "_polar": pol, "_paths": paths}


def tube(path, radius, sides=8):
    """Closed tube along a polyline (parallel-transport frame), end caps as fans."""
    path = np.asarray(path, float)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    ref = np.array([0.0, 0.0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    N0 = np.cross(T[0], ref)
    N0 /= np.linalg.norm(N0)
    V = []
    N = N0
    for i, p in enumerate(path):
        if i:
            B = np.cross(T[i - 1], T[i])
            if np.linalg.norm(B) > 1e-9:
                B /= np.linalg.norm(B)
                ang = np.arccos(np.clip(T[i - 1] @ T[i], -1, 1))
                N = N * np.cos(ang) + np.cross(B, N) * np.sin(ang) + B * (B @ N) * (1 - np.cos(ang))
        Bn = np.cross(T[i], N)
        for a in 2 * np.pi * np.arange(sides) / sides:
            V.append(p + radius * (np.cos(a) * N + np.sin(a) * Bn))
    V = np.array(V)
    F = []
    m = len(path)
    for i in range(m - 1):
        for k in range(sides):
            k2 = (k + 1) % sides
            a, b, c, d = i * sides + k, i * sides + k2, (i + 1) * sides + k2, (i + 1) * sides + k
            F += [(a, b, c), (a, c, d)]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, path[0], path[-1]])
    for k in range(sides):
        k2 = (k + 1) % sides
        F += [(c0, k2, k), (c1, (m - 1) * sides + k, (m - 1) * sides + k2)]
    return V, np.asarray(F, np.int64)


def rope(body, shell, centre, pol, paths, radius=0.0027):
    """Three gold strands hanging beside the first tail (on its front side), in the tail's own (azimuth, z) parametrisation about the same leg axis so they cannot cross it."""
    az_c, zs, W = paths[0]
    strands = []
    for k, L in enumerate((0.42, 0.39, 0.35)):
        s_off = W / 2 + 0.013 + 0.0095 * k
        n = int(len(zs) * L / 0.40)
        pts = []
        for i in range(min(n, len(zs))):
            z = zs[i]
            R0 = float(pol.at(np.array([az_c[i]]), np.array([z]))[0])
            a = az_c[i] - s_off / max(R0, 0.05)
            pts.append(pol.point(a, z, 0.0075 + 0.0035))
        strands.append(tube(pts, radius))
    Vs, Fs, base = [], [], 0
    for v, f in strands:
        Vs.append(v)
        Fs.append(f + base)
        base += len(v)
    return {"V": np.vstack(Vs), "F": np.vstack(Fs), "material": "gold"}


def panel(body, shell, rows=40, cols=13, thick=0.003):
    """Pennant front panel: a closed plate lying on a smoothed front height field of (body U shell), with UV for refined/B3's pennant texture and a gold frame of raised strips along its outline."""
    BV, BF = body
    SV, SF = shell
    P = np.vstack([BV[(BV[:, 2] > 0.4) & (BV[:, 2] < 1.15)], SV[(SV[:, 2] > 0.4) & (SV[:, 2] < 1.15)]])
    front = P[P[:, 1] < 0.05]
    tree = cKDTree(front[:, [0, 2]])
    zs = np.linspace(PANEL_Z_TOP, PANEL_Z_TIP, rows)
    tip_start = PANEL_Z_TIP + 0.075
    us = np.linspace(-0.5, 0.5, cols)
    X = np.zeros((rows, cols))
    Z = np.zeros((rows, cols))
    Y = np.zeros((rows, cols))
    for i, z in enumerate(zs):
        w = PANEL_W if z >= tip_start else max(PANEL_W * (z - PANEL_Z_TIP) / (tip_start - PANEL_Z_TIP), 0.006)
        for j, u in enumerate(us):
            x = u * w
            X[i, j], Z[i, j] = x, z
            idx = tree.query_ball_point([x, z], r=0.045)
            Y[i, j] = front[idx, 1].min() if idx else np.nan
    # fill gaps (between the thighs below the crotch the nearest thigh fronts bridge the panel) and smooth: the cloth spans, it does not follow each muscle
    for i in range(rows):
        row = Y[i]
        g = np.isfinite(row)
        if g.any():
            Y[i] = np.interp(np.arange(cols), np.flatnonzero(g), row[g])
    okrow = np.isfinite(Y).all(axis=1)
    if (~okrow).any():
        for j in range(cols):
            Y[:, j] = np.interp(np.arange(rows), np.flatnonzero(okrow), Y[okrow, j])
    Y_raw = Y.copy()
    Yd = Y.copy()                                                    # dilate: the front-most point of the 5 x 5 neighbourhood, so smoothing cannot cut behind a bulge
    for di in range(-2, 3):
        for dj in range(-2, 3):
            Yd = np.minimum(Yd, np.roll(np.roll(Y_raw, di, axis=0), dj, axis=1))
    Y = Yd
    for _ in range(4):
        Y = (np.roll(Y, 1, axis=0) + 2 * Y + np.roll(Y, -1, axis=0)) / 4.0
        Y = (np.pad(Y, ((0, 0), (1, 1)), mode="edge")[:, :-2] + 2 * Y + np.pad(Y, ((0, 0), (1, 1)), mode="edge")[:, 2:]) / 4.0
    Y = np.minimum(Y, Y_raw) - 0.009 - 0.002 * np.sin(Z * 38) * (Z > 0.62)
    outer = np.stack([X, Y, Z], axis=-1)
    inner = np.stack([X, Y + thick, Z], axis=-1)
    outer, inner = _repair_pair(outer, inner, BV, BF, SV, SF, min_mm=3.0, wrap_cols=False)
    Y = outer[..., 1]
    V, F = closed_sheet(outer, inner, rows, cols, wrap_cols=False)
    W = PANEL_W
    UV_o = np.stack([X / W + 0.5, (Z - PANEL_Z_TIP) / (PANEL_Z_TOP - PANEL_Z_TIP)], axis=-1).reshape(-1, 2)
    UV = np.concatenate([UV_o, UV_o])
    # frame strips: left/right edges and the two tip edges, 4 mm wide, 1.6 mm proud of the cloth, inset 5 mm
    def strip(P0, P1, n=24):
        d = (P1 - P0) / np.linalg.norm(P1 - P0)
        P0, P1 = P0 + d * 0.0045, P1 - d * 0.0045                    # leave a gap at each joint so the strips (and their round ends) never overlap
        t = np.linspace(0, 1, n)[:, None]
        pts = P0[None] * (1 - t) + P1[None] * t
        return pts
    paths = []
    def surf(x, z):
        """Bilinear lookup of the panel's front surface at (x, z)."""
        fi = float(np.clip((PANEL_Z_TOP - z) / (PANEL_Z_TOP - PANEL_Z_TIP) * (rows - 1), 0, rows - 1))
        w = PANEL_W if z >= tip_start else max(PANEL_W * (z - PANEL_Z_TIP) / (tip_start - PANEL_Z_TIP), 0.006)
        fj = float(np.clip((x / w + 0.5) * (cols - 1), 0, cols - 1))
        i0, j0 = int(np.floor(fi)), int(np.floor(fj))
        i1, j1 = min(i0 + 1, rows - 1), min(j0 + 1, cols - 1)
        ti, tj = fi - i0, fj - j0
        y = (1 - ti) * ((1 - tj) * Y[i0, j0] + tj * Y[i0, j1]) + ti * ((1 - tj) * Y[i1, j0] + tj * Y[i1, j1])
        return np.array([x, y - 0.0036, z])
    inset = 0.007
    xl, xr = -PANEL_W / 2 + inset, PANEL_W / 2 - inset
    for (xa, za, xb, zb) in ((xl, PANEL_Z_TOP - 0.01, xl, tip_start), (xr, PANEL_Z_TOP - 0.01, xr, tip_start), (xl, tip_start, 0.0, PANEL_Z_TIP + 0.016), (xr, tip_start, 0.0, PANEL_Z_TIP + 0.016)):
        pts = strip(np.array([xa, 0, za]), np.array([xb, 0, zb]))
        paths.append(np.array([surf(p[0], p[2]) for p in pts]))
    rim_V, rim_F, base = [], [], 0
    for pth in paths:
        v, f = tube(pth, 0.0016, sides=6)
        rim_V.append(v)
        rim_F.append(f + base)
        base += len(v)
    return ({"V": V, "F": F, "UV": UV, "material": "cloth_panel"}, {"V": np.vstack(rim_V), "F": np.vstack(rim_F), "material": "gold"})
