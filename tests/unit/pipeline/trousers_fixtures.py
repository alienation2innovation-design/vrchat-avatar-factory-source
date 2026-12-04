"""Fixtures for the trousers instrument regressions: a body-offset shell on the real Lord Z body (the ideal garment of the control table), plane clipping, and the saved candidate D.  Everything that needs a file outside
the repository is located here and reported as absent (the tests skip; they never pass without the file)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from tools.phase import s6_hybrid as HY

BODY = Path("C:/s/z1/lod-z2.npz")
PARTS = Path("C:/s/y1/lod-r4.npz")
D_DIR = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f2")
D_SHA = "6737d9169bb638c3644d3b59c23232e37bc58c2f1827b8c17789558d374e19ce"
RAW_SHA = "976064607a3cbf96e04ebd1f638229a13c43f828d378582a9a6fa4d6592d4bfb"
Z_CUFF = 0.165


def real_available():
    return BODY.is_file() and PARTS.is_file()


def d_available():
    p = D_DIR / "trousers.npz"
    return real_available() and p.is_file() and (D_DIR / "trousers.derivation.json").is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == D_SHA


def load_body():
    b = np.load(BODY)
    a = np.load(PARTS, allow_pickle=True)
    names = [str(x) for x in a["parts"]]
    parts = {n: a["part_mask"][:, i].astype(bool) for i, n in enumerate(names)}
    BV, BF = b["V"].astype(float), b["F"]
    tail = BV[parts["tail"]]
    txy = tail[tail[:, 2] > tail[:, 2].max() - 0.03].mean(0)[:2]
    return BV, BF, parts, txy


def clip_z(V, F, z0=None, z1=None):
    """Clip a triangle mesh to z0 <= z <= z1 with exact plane cuts (a cut vertex is computed from the lower-indexed end of its edge, so both neighbours get identical coordinates).  Unreferenced vertices are dropped."""
    verts = [np.asarray(v, float) for v in V]
    cache = {}

    def cut(i, j, z):
        a, b = (i, j) if i < j else (j, i)
        k = (a, b, round(z, 9))
        if k not in cache:
            pa, pb = verts[a], verts[b]
            s = (z - pa[2]) / (pb[2] - pa[2])
            verts.append(pa + s * (pb - pa))
            cache[k] = len(verts) - 1
        return cache[k]

    def clip_poly(poly, z, keep_above):
        out = []
        for n in range(len(poly)):
            i, j = poly[n], poly[(n + 1) % len(poly)]
            ina = (verts[i][2] >= z) if keep_above else (verts[i][2] <= z)
            inb = (verts[j][2] >= z) if keep_above else (verts[j][2] <= z)
            if ina:
                out.append(i)
            if ina != inb:
                out.append(cut(i, j, z))
        return out

    faces = []
    for f in np.asarray(F):
        poly = [int(x) for x in f]
        if z0 is not None:
            poly = clip_poly(poly, z0, True)
        if z1 is not None and len(poly) >= 3:
            poly = clip_poly(poly, z1, False)
        for n in range(1, len(poly) - 1):
            faces.append([poly[0], poly[n], poly[n + 1]])
    faces = np.array(faces, np.int64)
    used, inv = np.unique(faces.reshape(-1), return_inverse=True)
    return np.array(verts)[used], inv.reshape(-1, 3)


def offset_shell(BV, BF, parts, off_m, bump=None, z0=Z_CUFF, z1=1.06):
    """The ideal garment of the control table: the body (thighs, lower legs, torso; tail faces dropped) offset along its smooth vertex normals by `off_m` (+ an optional bump(V) -> metres), clipped to [z0, z1]."""
    vn = HY.vertex_normals(BV, BF)
    P = BV + vn * off_m
    if bump is not None:
        P = P + vn * bump(BV)[:, None]
    keep = parts["thighs"] | parts["lower-legs"] | parts["torso"]
    ok = keep & ~parts["tail"] & (BV[:, 2] >= z0 - 0.03) & (BV[:, 2] <= z1 + 0.03)
    f = BF[ok[BF].all(1)]
    return clip_z(P, f, z0, z1)


def ringb(zc, hh, A):
    def f(V):
        s = np.clip((np.abs(V[:, 2] - zc) - hh) / 0.01, 0, 1)
        return A * (1 - s * s * (3 - 2 * s))
    return f


def plateau(centre, rad, A, fall=0.02):
    c = np.asarray(centre)

    def f(V):
        d = np.linalg.norm(V - c, axis=1)
        s = np.clip((d - rad) / fall, 0, 1)
        return A * (1 - s * s * (3 - 2 * s))
    return f


def side_centre(BV, z, sgn=1.0):
    m = (np.abs(BV[:, 2] - z) < 0.01) & (np.sign(BV[:, 0]) == sgn) & (np.abs(BV[:, 1]) < 0.05) & (np.abs(BV[:, 0]) < 0.25)
    return BV[m][np.argmax(np.abs(BV[m, 0]))]


def sheet(p0, p1, p2, p3, n=12):
    u = np.linspace(0, 1, n)
    V = np.array([(1 - a) * ((1 - b) * p0 + b * p1) + a * ((1 - b) * p3 + b * p2) for a in u for b in u])
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            k = i * n + j
            F += [[k, k + 1, k + n], [k + 1, k + n + 1, k + n]]
    return V, np.array(F)


def merge(*meshes):
    V, F, off = [], [], 0
    for v, f in meshes:
        V.append(np.asarray(v, float))
        F.append(np.asarray(f) + off)
        off += len(v)
    return np.vstack(V), np.vstack(F)


def load_d():
    z = np.load(D_DIR / "trousers.npz")
    return z["V"].astype(float), z["F"], json.loads((D_DIR / "trousers.derivation.json").read_text(encoding="utf-8"))


F3_DIR = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f3")
F3_SHA = "ef043554be6fdd5c3edfa9536ed4d5557c3cd0621251c4a4b62e91ffe1c3577d"


def f3_available():
    p = F3_DIR / "trousers.npz"
    return real_available() and p.is_file() and (F3_DIR / "trousers.derivation.json").is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == F3_SHA


def load_f3():
    z = np.load(F3_DIR / "trousers.npz")
    return z["V"].astype(float), z["F"], json.loads((F3_DIR / "trousers.derivation.json").read_text(encoding="utf-8"))


def subdivide(V, F, levels=1):
    """Midpoint subdivision (1 triangle -> 4, shared edge midpoints): positions stay on the original faces; used to give a synthetic shell the fine rows a vertex-wise reshaping needs."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    for _ in range(levels):
        mid, rows = {}, [v for v in V]
        def m(a, b):
            k = (a, b) if a < b else (b, a)
            if k not in mid:
                rows.append(0.5 * (V[a] + V[b]))
                mid[k] = len(rows) - 1
            return mid[k]
        nf = []
        for a, b, c in F:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        V, F = np.array(rows), np.array(nf, np.int64)
    return V, F


def sheet_following_shell(BV, BF, parts, lm, z_lo, z1, off_m=0.0038, taper=0.08, taper_frac=0.95, step_below=0.006):
    """The positive control of the billow gate: the body-offset shell (hugging, the waistband-zone fit) whose lateral extent is scaled to the B2 sheet profile at every height below `z_lo` (the billow zone).  Over the last
    `taper` metres below z_lo the extent eases (smoothstep) from the sheet down to `taper_frac` of the way to the sheet's lower tolerance edge, so the step to the hugging waistband zone is as small as the sheet allows.
    Front/back extent is untouched (the sheet has none).  A synthetic shell, not a garment: the legs move apart with the scale."""
    from tools.phase import b2_sheet_profile as SHEET
    from tools.phase import silhouette as SIL
    V, F = subdivide(*offset_shell(BV, BF, parts, off_m, z1=z1), levels=2)
    c = SHEET.load_contract()
    zs = np.round(np.arange(0.25, z_lo + 0.05, 0.002), 3)
    ext = SIL.slice_extents(V, F, zs)
    hwb = 0.5 * (ext["xmax"] - ext["xmin"])
    hw, u = SHEET.sheet_at(c, (zs - lm["z_cuff"]) / lm["leg"])
    tol = SHEET.tolerance_leg(c, hw, u)
    q = np.clip((zs - (z_lo - taper)) / taper, 0.0, 1.0)
    w = q * q * (3 - 2 * q)
    target = (hw - taper_frac * tol * w) * lm["leg"]
    s0 = target / hwb
    zq = np.clip(V[:, 2], zs[0], zs[-1])
    sv = np.interp(zq, zs, s0)
    sv = np.where(V[:, 2] < z_lo - step_below, sv, 1.0)                  # per vertex: the final step to the hugging fit happens `step_below` under z_lo, inside the billow zone's last centimetre
    V = V.copy()
    V[:, 0] = V[:, 0] * sv
    return V, F


def smooth_sheet_following_shell(BV, BF, parts, lm, z0=0.70, z1_blend=0.95, z1=1.0656, off_m=0.0030, sheet_frac=1.0):
    """A REFERENCE-CONSISTENT intended shape (2026-10-24): the body-offset shell whose lateral extent follows the B2 sheet profile (nominal, scaled by `sheet_frac`) up to z0 and then eases to the hugging waist by a
    smoothstep over [z0, z1_blend]: the billow narrows into the waistband over 0.25 m (slope about 0.3-0.4 mm/mm) instead of stepping.  The ease is per VERTEX height, so nothing steps.  Front/back extent is untouched.
    Synthetic: it is the positive control of the shelf/pinch family, not a garment."""
    from tools.phase import b2_sheet_profile as SHEET
    from tools.phase import silhouette as SIL
    V, F = subdivide(*offset_shell(BV, BF, parts, off_m, z1=z1), levels=2)
    c = SHEET.load_contract()
    zs = np.round(np.arange(0.25, z1_blend + 0.05, 0.002), 3)
    ext = SIL.slice_extents(V, F, zs)
    hwb = 0.5 * (ext["xmax"] - ext["xmin"])
    hw, _u = SHEET.sheet_at(c, (zs - lm["z_cuff"]) / lm["leg"])
    s_sheet = np.where(np.isfinite(hwb) & (hwb > 0), sheet_frac * hw * lm["leg"] / hwb, 1.0)
    q = np.clip((zs - z0) / (z1_blend - z0), 0.0, 1.0)
    w = q * q * (3 - 2 * q)
    s = s_sheet * (1 - w) + 1.0 * w
    V = V.copy()
    V[:, 0] = V[:, 0] * np.interp(np.clip(V[:, 2], zs[0], zs[-1]), zs, s)
    return V, F
