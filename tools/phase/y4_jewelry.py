"""Y4 jewelry from the approved pack (refined/B1_collar, B4_bands, B5_jewelry, D_collar_closeup, D_ankle_closeup): wide flat cuffs with two thin ridges and a bezel-set emerald-cut gem, the three-tier gorget with
ridge rings and diamond emeralds, and the forehead bezel.  Host side (numpy), pieces as {"V","F"} per piece; the driver gates every piece (exact clearance to the body >= 2.0 mm, 0 crossings).

    bands(body, anchors)        armbands, wrist cuffs, anklets (+ bezel + gem pieces)
    gorget(body, anchors)       the three-tier collar lying on the neck/shoulder surface (+ bezels + gems)
    forehead(anchors)           bezel + rhombus emerald at the forehead anchor
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL  # noqa: E402
from tools.phase import surface_distance as SD  # noqa: E402

ANCHORS = REPO / "docs" / "r14" / "evidence" / "base-v1" / "candidate5" / "v5i" / "garments" / "anchors-v2.json"

# name -> (height mm, thickness mm, gap mm): wide flat cuffs, as the pack's B4 sheet (band height about 0.55 of its diameter)
BAND_SPEC = {"armband_left": (42, 3.0, 3.6), "armband_right": (42, 3.0, 3.6), "wrist_left": (36, 2.8, 3.4), "wrist_right": (36, 2.8, 3.4),
             "ankle_left": (26, 2.4, 3.2), "ankle_right": (26, 2.4, 3.2)}
# across-band profile: (z fraction, radial offset factor of `thick`): rim ridge at each edge and a thin raised line inset from it, flat field between (pack B4)
PROFILE = [(-0.5, 0.0), (-0.5, 1.0), (-0.48, 1.35), (-0.455, 0.5), (-0.42, 1.1), (-0.39, 0.5), (-0.25, 0.5), (0.25, 0.5),
           (0.39, 0.5), (0.42, 1.1), (0.455, 0.5), (0.48, 1.35), (0.5, 1.0), (0.5, 0.0)]


def limb_section(V, F, c, ax, e1, e2, h, segs):
    fnear = np.flatnonzero(np.linalg.norm(V[F].mean(axis=1) - c, axis=1) < 0.14)
    bary = np.random.default_rng(3).dirichlet([1, 1, 1], size=(len(fnear), 8))
    dense = np.einsum("nkj,njd->nkd", bary, V[F[fnear]]).reshape(-1, 3)
    rel = dense - c
    slab = np.abs(rel @ ax) < (h / 2000.0 + 0.008)
    pts = rel[slab]
    pa = np.arctan2(pts @ e2, pts @ e1)
    pr = np.linalg.norm(pts - np.outer(pts @ ax, ax), axis=1)
    sec = np.zeros(segs)
    for i in range(segs):
        d = np.abs(np.angle(np.exp(1j * (pa - 2 * np.pi * i / segs))))
        sel = d < np.pi / segs * 1.5
        sec[i] = pr[sel].max() if sel.any() else np.nan
    sec = np.where(np.isnan(sec), np.nanmean(sec), sec)
    return np.convolve(np.r_[sec[-3:], sec, sec[:3]], np.ones(5) / 5, mode="same")[3:-3]


def ring_band(sec, c, ax, e1, e2, height, thick, gap, segs, prof=PROFILE):
    V, F = [], []
    for zf, rf in prof:
        for i in range(segs):
            a = 2 * np.pi * i / segs
            V.append(c + ax * zf * height + (e1 * np.cos(a) + e2 * np.sin(a)) * (sec[i] + gap + rf * thick))
    n = len(prof)
    for k in range(n - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a, b, c2, d = k * segs + i, k * segs + j, (k + 1) * segs + j, (k + 1) * segs + i
            F += [(a, b, c2), (a, c2, d)]
    return np.asarray(V, float), np.asarray(F, np.int64)


def octagon(w, h, cut):
    """Emerald-cut outline (a rectangle with cut corners), counter-clockwise in (x, y)."""
    a, b = w / 2, h / 2
    return np.array([(-a + cut, -b), (a - cut, -b), (a, -b + cut), (a, b - cut), (a - cut, b), (-a + cut, b), (-a, b - cut), (-a, -b + cut)])


def set_gem(center, n, t, w=0.014, h=0.020, base_off=0.0007, gem_h=0.0016, bezel_h=0.0022, rim=0.0016):
    """Bezel-set emerald-cut gem at `center` on a surface with normal n (unit) and a tangent t (the gem's long axis).  Returns (gem V,F), (bezel V,F)."""
    n = n / np.linalg.norm(n)
    t = t - n * (t @ n)
    t /= np.linalg.norm(t)
    b = np.cross(n, t)

    def pt(xy, z):
        return center + t * xy[1] + b * xy[0] + n * z

    inner = octagon(w, h, 0.0035)
    table = octagon(w * 0.62, h * 0.62, 0.0022)
    outer = octagon(w + 2 * rim, h + 2 * rim, 0.0035 + 0.7 * rim)
    # gem: girdle ring at base_off+0.3mm, table ring on top; table face fan
    gz0, gz1 = base_off + 0.0003, base_off + gem_h
    Vg = [pt(p, gz0) for p in inner] + [pt(p, gz1) for p in table] + [pt((0, 0), gz1 + 0.0002)]
    Fg = []
    for k in range(8):
        j = (k + 1) % 8
        Fg += [(k, j, 8 + j), (k, 8 + j, 8 + k), (8 + k, 8 + j, 16)]
    # bezel: outer wall base->top, flat rim top (outer->inner), inner wall down to the gem girdle
    Vb = [pt(p, base_off) for p in outer] + [pt(p, base_off + bezel_h) for p in outer] + [pt(p, base_off + bezel_h) for p in inner] + [pt(p, gz0) for p in inner]
    Fb = []
    for k in range(8):
        j = (k + 1) % 8
        Fb += [(k, j, 8 + j), (k, 8 + j, 8 + k)]                      # outer wall
        Fb += [(8 + k, 8 + j, 16 + j), (8 + k, 16 + j, 16 + k)]       # flat rim
        Fb += [(16 + k, 16 + j, 24 + j), (16 + k, 24 + j, 24 + k)]    # inner wall
    return (np.array(Vg), np.array(Fg, np.int64)), (np.array(Vb), np.array(Fb, np.int64))


def bands(body, anchors=ANCHORS, segs=44):
    BV, BF = body
    A = {a["name"]: a for a in json.loads(Path(anchors).read_text("utf-8"))["anchors"]}
    pieces = {}
    for name, (h, t, g) in BAND_SPEC.items():
        a = A[name]
        c = np.array(a["origin_m"])
        if name.startswith("ankle"):
            c = np.array([c[0], c[1], 0.135])
        ax = np.array(a["normal"])
        e1 = np.array(a["tangent"])
        e1 = e1 - ax * (e1 @ ax)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        sec = limb_section(BV, BF, c, ax, e1, e2, h, segs)
        Vb, Fb = ring_band(sec, c, ax, e1, e2, h / 1000.0, t / 1000.0, g / 1000.0, segs)
        pieces[name] = {"V": Vb, "F": Fb, "material": "gold"}
        # gem on the outward (lateral, slightly front) side, long axis along the limb axis
        side = 1.0 if name.endswith("left") else -1.0
        want = np.array([side * 0.8, -0.6, 0.0]) if not name.startswith("ankle") else np.array([side * 0.5, -0.85, 0.0])
        az = np.array([np.arctan2(e2 @ want, e1 @ want)])[0]
        i = int(round((az % (2 * np.pi)) / (2 * np.pi) * segs)) % segs
        a_i = 2 * np.pi * i / segs
        radial = e1 * np.cos(a_i) + e2 * np.sin(a_i)
        pos = c + radial * (sec[i] + g / 1000.0 + 0.5 * t / 1000.0)
        gw, gh = (0.011, 0.016) if name.startswith("ankle") else (0.014, 0.022)
        (Vg, Fg), (Vz, Fz) = set_gem(pos, radial, ax, w=gw, h=gh, base_off=0.0030)
        pieces[name + "_gem"] = {"V": Vg, "F": Fg, "material": "gem"}
        pieces[name + "_bezel"] = {"V": Vz, "F": Fz, "material": "gold"}
    return pieces


# ---------------------------------------------------------------------------------------------- gorget
GORGET_ROWS = 22                                                    # across the collar, 4 ridge rings and three tiers
GORGET_SEGS = 72


def gorget_profile(rows=GORGET_ROWS):
    """(s across in [-0.5, 0.5], radial height factor): three tiers separated by raised ridge rings, flaring slightly outward (pack B1)."""
    s = np.linspace(-0.5, 0.5, rows)
    ridges = (-0.5, -0.167, 0.167, 0.5)
    h = 1.0 + 0.9 * (s + 0.5)                                       # the tiers flare up towards the shoulder
    for r in ridges:
        h = h + 3.4 * np.exp(-((s - r) / 0.026) ** 2)            # Z2b: raised ridge rings read at inspection resolution (B1: rolled rims)
    h = np.where(np.abs(s) > 0.497, 0.0, h)                         # the outer edges roll down to the surface
    return s, h


def height_field(BV, BF, c, az_bins=144, r_bins=70, r0=0.03, dr=0.004, zmax=1.445):
    """Polar height field of the body around the neck axis: H[az, r] = the highest body surface point (below the jaw, z < zmax) in the polar cell.  NaN where the body has no surface there."""
    rng = np.random.default_rng(5)
    bary = rng.dirichlet([1, 1, 1], size=(len(BF), 4))
    P = np.vstack([BV, np.einsum("nkj,njd->nkd", bary, BV[BF]).reshape(-1, 3)])
    P = P[(P[:, 2] < zmax) & (P[:, 2] > 1.2)]
    rel = P[:, :2] - c[:2]
    r = np.linalg.norm(rel, axis=1)
    a = np.arctan2(rel[:, 1], rel[:, 0]) % (2 * np.pi)
    ai = (a / (2 * np.pi) * az_bins).astype(int) % az_bins
    ri = ((r - r0) / dr).astype(int)
    ok = (ri >= 0) & (ri < r_bins)
    H = np.full((az_bins, r_bins), -9.0)
    np.maximum.at(H, (ai[ok], ri[ok]), P[ok, 2])
    H = np.where(H < 1.0, np.nan, H)
    return H


def gorget(body, anchors=ANCHORS, thick=0.0016, gap=0.0055, az_bins=80, rows=GORGET_ROWS):
    """The three-tier collar as a polar height-field sheet: inner rim at the neck column, outer rim over the shoulders.  Heights follow the body's dilated, smoothed height field (so the sheet bridges the
    concave throat-chest corner instead of collapsing into it), then the exact-clearance floor pushes it clear.  No nearest-surface projection: rows cannot overlap."""
    BV, BF = body
    A = {a["name"]: a for a in json.loads(Path(anchors).read_text("utf-8"))["anchors"]}["neck"]
    c = np.array(A["origin_m"])
    H = height_field(BV, BF, c, az_bins=az_bins)
    nr = H.shape[1]
    rs = 0.03 + 0.004 * (np.arange(nr) + 0.5)
    # fill gaps along r
    for i in range(az_bins):
        ok = np.isfinite(H[i])
        if ok.sum() >= 2:
            H[i] = np.interp(np.arange(nr), np.flatnonzero(ok), H[i, ok])
    bad = np.flatnonzero(~np.isfinite(H).all(axis=1))
    for i in bad:                                                    # an azimuth with (almost) no surface: take the nearest good neighbour
        for d in range(1, az_bins):
            j = (i + d) % az_bins
            if j not in bad:
                H[i] = H[j]
                break
    # neck radius per azimuth: the largest radius with surface at the neck-base height (z in [1.43, 1.47])
    z_in = 1.438
    r_in = np.zeros(az_bins)
    for i in range(az_bins):
        rr = np.flatnonzero(H[i] >= z_in)
        r_in[i] = rs[rr.max()] if len(rr) else 0.07
    r_in = np.convolve(np.r_[r_in[-6:], r_in, r_in[:6]], np.ones(7) / 7, mode="same")[6:-6] + 0.002
    az = 2 * np.pi * np.arange(az_bins) / az_bins
    front = np.exp(-((np.angle(np.exp(1j * (az + np.pi / 2)))) / 0.9) ** 2)          # azimuth -pi/2 is the front (-y)
    width = 0.098 - 0.006 * front                                                      # the pack's collar is narrower at the chest than over the shoulders
    # dilate (max over +-12 mm in r) then smooth in r and az: bridges concave corners
    Hd = H.copy()
    k = 5                                                            # Z2b: a stiffer plate (wider dilation, smoother), not a drape
    for i in range(az_bins):
        for j in range(nr):
            Hd[i, j] = H[i, max(0, j - k):j + k + 1].max()
    Hs = Hd.copy()
    for _ in range(14):                                              # a rigid collar plate, not a drape: smooth over azimuth and radius
        Hs = (np.roll(Hs, 1, axis=0) + 2 * Hs + np.roll(Hs, -1, axis=0)) / 4.0
    for _ in range(3):
        Hs = np.stack([np.convolve(np.r_[Hs[i, :2][::-1], Hs[i], Hs[i, -2:][::-1]], np.ones(5) / 5, mode="valid") for i in range(len(Hs))])
    s, hfac = gorget_profile(rows)
    V = np.zeros((len(s), az_bins, 3))
    for i in range(az_bins):
        for k2, sv in enumerate(s):
            r = r_in[i] + (sv + 0.5) * width[i]
            jf = (r - 0.03) / 0.004 - 0.5
            h = np.interp(jf, np.arange(nr), Hs[i])
            V[k2, i] = (c[0] + r * np.cos(az[i]), c[1] + r * np.sin(az[i]), h + gap + hfac[k2] * thick)
    # smooth across the rows lightly so ridge rows follow the same drape
    V = V.reshape(-1, 3)
    F = []
    n = len(s)
    segs = az_bins
    for kk in range(n - 1):
        for i in range(segs):
            j = (i + 1) % segs
            a_, b_, c2, d = kk * segs + i, kk * segs + j, (kk + 1) * segs + j, (kk + 1) * segs + i
            F += [(a_, b_, c2), (a_, c2, d)]
    F = np.asarray(F, np.int64)
    from tools.phase.y4_garments import exact_repair
    V, hist = exact_repair(V, F, BV, BF, min_mm=2.5, rounds=80)
    Nn = CL.vertex_normals(V, F, smooth=1)
    pieces = {"gorget": {"V": V, "F": F, "material": "gold", "_repair": hist}}
    def at(row_s, azv):
        r = int(np.argmin(np.abs(s - row_s)))
        i = int(round((azv % (2 * np.pi)) / (2 * np.pi) * segs)) % segs
        p = V[r * segs + i]
        nrm = Nn[r * segs + i]
        nrm = nrm if nrm[2] >= 0 else -nrm                          # the sheet's outward side faces up/out
        r2, r1 = V[min(r + 1, n - 1) * segs + i], V[max(r - 1, 0) * segs + i]
        return p, nrm, (r2 - r1)
    gems, bez = [], []
    placements = [(0.0, -np.pi / 2, 0.0165, 0.0165)]
    for ang in np.arange(0.33, 1.4, 0.33):                          # Z2b: diamonds all round the front and shoulders, even pitch (B1/C_collar_fitted), not a cluster at the throat
        for sgn in (1, -1):
            placements.append((0.0, -np.pi / 2 + sgn * ang, 0.0165, 0.0165))
    for row_s, azv, gw, gh in placements:
        p, nrm, tt = at(row_s, azv)
        tt_u = tt / np.linalg.norm(tt)
        bb = np.cross(nrm / np.linalg.norm(nrm), tt_u)
        td = (tt_u + bb) / np.sqrt(2.0)                              # diamonds (B1): the square gem turned 45 degrees about the plate normal
        (Vg, Fg), (Vz, Fz) = set_gem(p, nrm, td, w=gw, h=gh, base_off=0.0068, gem_h=0.0018, bezel_h=0.0024, rim=0.0014)
        gems.append((Vg, Fg))
        bez.append((Vz, Fz))

    def merge(parts):
        Vs, Fs, base = [], [], 0
        for v, f in parts:
            Vs.append(v)
            Fs.append(f + base)
            base += len(v)
        return np.vstack(Vs), np.vstack(Fs)
    gv, gf = merge(gems)
    bv, bf = merge(bez)
    pieces["gorget_gems"] = {"V": gv, "F": gf, "material": "gem"}
    pieces["gorget_bezels"] = {"V": bv, "F": bf, "material": "gold"}
    return pieces


def forehead(anchors=ANCHORS):
    A = {a["name"]: a for a in json.loads(Path(anchors).read_text("utf-8"))["anchors"]}["forehead_jewel"]
    c = np.array(A["origin_m"])
    n = np.array(A["normal"])
    t = np.array(A["tangent"])
    # rhombus emerald in a gold bezel frame (pack A_front / B5): long axis up the forehead
    n = n / np.linalg.norm(n)
    t = t - n * (t @ n)
    t /= np.linalg.norm(t)
    b = np.cross(n, t)
    w, h = 0.016, 0.026

    def pt(x, y, z):
        return c + b * x + t * y + n * z

    ring = [(0, h / 2), (w / 2, 0), (0, -h / 2), (-w / 2, 0)]
    gem_v = [pt(x, y, 0.0053) for x, y in ring] + [pt(0, 0, 0.0034)]
    gem_f = [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4), (0, 3, 2), (0, 2, 1)]
    outer = [(0, h / 2 + 0.003), (w / 2 + 0.0026, 0), (0, -h / 2 - 0.003), (-w / 2 - 0.0026, 0)]
    bz_v = [pt(x, y, 0.0048) for x, y in outer] + [pt(x, y, 0.0072) for x, y in outer] + [pt(x * 1.0, y * 1.0, 0.0072) for x, y in ring] + [pt(x, y, 0.0053) for x, y in ring]
    bz_f = []
    for k in range(4):
        j = (k + 1) % 4
        bz_f += [(k, j, 4 + j), (k, 4 + j, 4 + k), (4 + k, 4 + j, 8 + j), (4 + k, 8 + j, 8 + k), (8 + k, 8 + j, 12 + j), (8 + k, 12 + j, 12 + k)]
    return {"forehead_gem": {"V": np.array(gem_v), "F": np.array(gem_f, np.int64), "material": "gem"},
            "forehead_bezel": {"V": np.array(bz_v), "F": np.array(bz_f, np.int64), "material": "gold"}}
