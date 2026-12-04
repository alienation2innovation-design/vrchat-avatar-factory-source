"""supersedes: nothing (the hybrid fit law of garment-production 2.2.0; the profile fit in s6_profile.py stays the DRAPED-zone path).

HYBRID FIT LAW (Sculpt Master ruling on Gary, 2026-10-22: "pants are completely bulging out everywhere. isnt hugging around his waist correctly very big and bulky compared to what i want").

A garment has two kinds of zone, and the sheet says which is which:
  FITTED   the waist and hips, any zone the sheet shows hugging.  BODY-DERIVED: the surface is an offset of the body (`off_m`, 3-6 mm), as a body region is.  Gate: the fitted-zone STANDOFF (the distance from the body
           to the garment's nearest layer) is <= 8 mm at every body sample of the zone (hard), alongside the minimum clearance.
  DRAPED   the billow of the thighs and calves, the knot, the tails.  They keep the generation's shape (the profile fit).
The two are joined by a smoothstep weight over height, so the surface goes from the offset to the sheet's own billow without a seam.

  fit_zone(P, BV, BF, off_m, z_full, z_zero)  positions blended toward the body offset (a pure function of position: UV-seam duplicates move identically)
  fitted_standoff(GV, GF, BV, BF, z_lo, z_hi)  the standoff gate (max / p95 / worst height), exact point-to-triangle distance from the body samples to the garment
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from tools.phase import surface_distance as SD

STANDOFF_MAX_MM = 8.0
STANDOFF_MIN_MM = 2.0


def vertex_normals(V, F):
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n = np.zeros_like(V)
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


class BodyOffset:
    """Nearest point of the body and its smooth outward normal, from a dense barycentric sampling (the body's own vertex normals interpolated)."""

    def __init__(self, BV, BF, per_face=8, seed=3, smooth_m=0.0):
        BV = np.asarray(BV, float)
        rng = np.random.default_rng(seed)
        b = rng.dirichlet([1, 1, 1], size=(len(BF), per_face))
        self.S = np.einsum("nkj,njd->nkd", b, BV[BF]).reshape(-1, 3)
        vn = vertex_normals(BV, BF)
        N = np.einsum("nkj,njd->nkd", b, vn[BF]).reshape(-1, 3)
        self.N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        self.tree = cKDTree(self.S)
        if smooth_m > 0:                        # the low-poly body is creased between its faces: nearest-sample normals beside a crease disagree by 20-40 degrees over 8-15 mm and a push along them stretches the cloth there
            nb = self.tree.query_ball_point(self.S, smooth_m)        # (cycle-3 preflight).  The POSITIONS stay the body's; only the direction field is averaged over `smooth_m`.
            Ns = np.array([self.N[i].mean(0) for i in nb])
            self.N = Ns / np.maximum(np.linalg.norm(Ns, axis=1, keepdims=True), 1e-12)

    def target(self, P, off_m):
        _, i = self.tree.query(P)
        return self.S[i] + self.N[i] * off_m

    def standoff(self, P):
        """Signed distance of each point from the nearest body sample along its smooth normal (positive = outside the body)."""
        P = np.asarray(P, float)
        _, i = self.tree.query(P)
        return ((P - self.S[i]) * self.N[i]).sum(1)

    def normal(self, P):
        """The smooth outward body normal at the sample nearest to each point."""
        _, i = self.tree.query(np.asarray(P, float))
        return self.N[i]


def height_weight(z, z_full, z_zero):
    """1 at and above z_full (fitted), 0 at and below z_zero (draped), smoothstep between."""
    s = np.clip((np.asarray(z) - z_zero) / max(z_full - z_zero, 1e-9), 0.0, 1.0)
    return s * s * (3 - 2 * s)


def fit_zone(P, BV, BF, off_m, z_full, z_zero, z_cap=None, bo=None):
    """Blend P toward the body offset by the height weight.  Vertices above `z_cap` (the garment's own top edge) are left alone."""
    bo = bo or BodyOffset(BV, BF)
    P = np.asarray(P, float)
    w = height_weight(P[:, 2], z_full, z_zero)
    if z_cap is not None:
        w = np.where(P[:, 2] > z_cap, 0.0, w)
    T = bo.target(P, off_m)
    return P + w[:, None] * (T - P), {"off_mm": off_m * 1000.0, "z_full": z_full, "z_zero": z_zero, "moved_mm_max": float((np.linalg.norm(T - P, axis=1) * w).max() * 1000.0), "vertices_weighted": int((w > 0.5).sum())}


def enforce_standoff(P, BV, BF, off_m, z_full, z_zero, passes=3, bo=None, snap=None, skip_xy=None, skip_r=0.0, eps=0.0):
    """A safeguard after the radial fit: any vertex of the fitted zone whose signed standoff from the body (nearest body point, its smooth normal) is below `off_m` is moved out along that normal to `off_m`.  The radial ring
    model misses where the body is not star-shaped about the waist axis (the groin, the hip furrow); those vertices are pushed out here, locally, instead of by a 40 mm repair after retopology.  A pure function of position."""
    bo = bo or BodyOffset(BV, BF)
    P = np.asarray(P, float).copy()
    w = height_weight(P[:, 2], z_full, z_zero)
    if skip_xy is not None:                                       # the tail notch has its own rim rule (2-3.5 mm): leave the disc round the root alone
        w = np.where(np.linalg.norm(P[:, :2] - np.asarray(skip_xy)[None, :], axis=1) < skip_r, 0.0, w)
    moved = 0
    for _ in range(passes):
        _, i = bo.tree.query(P)
        sd = ((P - bo.S[i]) * bo.N[i]).sum(1)
        need = np.maximum(0.0, off_m - sd) * w
        P += need[:, None] * bo.N[i]
        moved = int((need > 1e-6).sum())
    info = {"enforced_vertices_last_pass": moved}
    if snap:
        # the cell-wise radial fit leaves the wall up to 12 mm proud where the body is not round about the axis: a vertex within snap[0] of the body is brought to the offset, one beyond snap[1] (a flap, a tail) keeps its full
        # standoff, in between blended (monotone, so layers keep their order)
        s0, s1 = snap
        _, i = bo.tree.query(P)
        sd = ((P - bo.S[i]) * bo.N[i]).sum(1)
        q = np.clip((sd - s0) / max(s1 - s0, 1e-9), 0.0, 1.0)
        q = q * q * (3 - 2 * q)
        sd2 = off_m + np.maximum(sd - off_m, 0.0) * (eps + (1.0 - eps) * q)       # compress (slope eps), never collapse: two layers must not land on one surface
        step = np.where(sd > off_m, (sd2 - sd) * w, 0.0)
        P += step[:, None] * bo.N[i]
        info["snapped_vertices"] = int((np.abs(step) > 1e-4).sum())
        info["snap_mm"] = [s0 * 1000, s1 * 1000]
        info["eps"] = eps
    return P, info


def collapse_lining(P, F, BV, BF, off_m, z_full, z_zero, reach_m=0.06, bo=None, cos_lo=0.25, cos_hi=0.65, skip_xy=None, skip_r=0.0):
    """A wrapped cloth that was generated as a closed solid has a LINING: the faces whose normal looks at the body.  It is never seen, but it is what stands between the body and the garment, and the generation leaves it
    10-15 mm proud in the folds.  Bring every vertex whose own normal points toward the body (weight by how squarely it does) to `off_m` from the body along the body's normal; the outer wall, the knot and the tails are not
    moved.  A pure function of the vertex and its faces (the caller passes the welded mesh).  Returns (P', info)."""
    bo = bo or BodyOffset(BV, BF)
    P = np.asarray(P, float)
    vn = vertex_normals(P, np.asarray(F))
    _, i = bo.tree.query(P)
    N = bo.N[i]
    sd = ((P - bo.S[i]) * N).sum(1)
    cos = (vn * N).sum(1)
    wl = np.clip((-cos - cos_lo) / (cos_hi - cos_lo), 0.0, 1.0)
    w = wl * height_weight(P[:, 2], z_full, z_zero) * (np.abs(sd) < reach_m)
    if skip_xy is not None:                                                  # the tail port keeps its own rim rule: a lining moved there leaves teeth along the notch
        w = np.where(np.linalg.norm(P[:, :2] - np.asarray(skip_xy)[None, :], axis=1) < skip_r, 0.0, w)
    off = off_m(P[:, 2]) if callable(off_m) else off_m                      # a callable lets the lining stand over a layer beneath it (the trousers' rim) instead of through it
    X = P + (w * (off - sd))[:, None] * N
    return X, {"lining_vertices": int((w > 0.5).sum()), "moved_mm_p95": float(np.percentile(np.abs(w * (off - sd))[w > 0], 95) * 1000.0) if (w > 0).any() else 0.0}


def outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006, centre=(0.0, 0.0), min_top_r=0.06):
    """Mask of the samples on the OUTER surface: within `depth_m` of the largest radius in their (height bin, sector) about the vertical axis.  Internal sheets and cavity walls lie behind it and are not a garment's business."""
    dx, dy = S[:, 0] - centre[0], S[:, 1] - centre[1]
    r = np.hypot(dx, dy)
    sec = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    zi = np.floor((S[:, 2] - S[:, 2].min()) / bin_m).astype(int)
    cell = zi * nsec + sec
    top = np.full(cell.max() + 1, -np.inf)
    np.maximum.at(top, cell, r)
    return (r >= top[cell] - depth_m) & (top[cell] >= min_top_r)                 # a cell whose farthest sample is near the axis holds only internal sheets (the angular gap round a tail root)


def in_sector(xy, sector_deg):
    """Boolean mask of points whose angle about the origin lies in the world-frame sector (lo, hi) degrees (lo may be below -180: the sector may straddle the seam)."""
    th = np.degrees(np.arctan2(np.asarray(xy)[:, 1], np.asarray(xy)[:, 0])) % 360.0
    lo, hi = sector_deg[0] % 360.0, sector_deg[1] % 360.0
    return (th >= lo) & (th <= hi) if lo <= hi else (th >= lo) | (th <= hi)


def fitted_standoff(GV, GF, BV, BF, z_lo, z_hi, exclude_xy=None, exclude_r=0.12, per_face=10, seed=11, max_mm=STANDOFF_MAX_MM, x_max=0.25, top_margin_m=None, exclude_sector_deg=None):
    """The standoff gate.  Body samples with z in [z_lo, z_hi] (leaving out a disc of radius `exclude_r` about `exclude_xy`, the tail root a garment does not cover) are measured to the garment's nearest surface, exactly.
    pass = every sample is within `max_mm` (hard).  A balloon-waisted shell stands 30-60 mm off and fails; a hugging one passes."""
    rng = np.random.default_rng(seed)
    b = rng.dirichlet([1, 1, 1], size=(len(BF), per_face))
    S = np.einsum("nkj,njd->nkd", b, np.asarray(BV, float)[BF]).reshape(-1, 3)
    m = (S[:, 2] >= z_lo) & (S[:, 2] <= z_hi) & (np.abs(S[:, 0]) < x_max)                 # the torso and pelvis only (the arms hang clear of the garment)
    S = S[m]
    S = S[outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006)]                               # the body mesh carries internal sheets (a sagittal wall in the pelvis, the tail root): the standoff is the OUTER surface's (decided BEFORE the tail disc is left out)
    if exclude_xy is not None:
        S = S[np.linalg.norm(S[:, :2] - np.asarray(exclude_xy)[None, :], axis=1) >= exclude_r]
    if exclude_sector_deg is not None:                            # the semantic owner of a sector (the draped knot, tails and hanging cloth) is judged by its own gates, not as fitted support
        S = S[~in_sector(S[:, :2], exclude_sector_deg)]
    if top_margin_m is not None:                                  # an edge is not a standoff: leave out the band within `top_margin_m` of the garment's own upper edge, which varies round the body
        gv = np.asarray(GV)[np.unique(np.asarray(GF).reshape(-1))]
        gv = gv[(gv[:, 2] > z_lo) & (np.hypot(gv[:, 0], gv[:, 1]) < 0.25)]
        nsec = 36
        sec_g = ((np.arctan2(gv[:, 1], gv[:, 0]) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
        top = np.full(nsec, np.inf)
        for k in range(nsec):
            m_ = sec_g == k
            if m_.any():
                top[k] = np.percentile(gv[m_, 2], 99.0)
        sec_s = ((np.arctan2(S[:, 1], S[:, 0]) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
        S = S[S[:, 2] <= top[sec_s] - top_margin_m]
    d = SD.MeshDistance(GV, GF).distance(S) * 1000.0
    worst = int(np.argmax(d)) if len(d) else 0
    rec = {"samples": int(len(S)), "z_range": [float(z_lo), float(z_hi)], "max_mm": float(d.max()) if len(d) else None, "p95_mm": float(np.percentile(d, 95)) if len(d) else None, "median_mm": float(np.median(d)) if len(d) else None,
           "worst_at": [float(x) for x in S[worst]] if len(d) else None, "limit_mm": float(max_mm), "pass": bool(len(d) > 0 and d.max() <= max_mm)}
    return rec


ENVELOPE_LIMITS = {"trousers": {"outer_max_mm": 14.0, "thickness_max_mm": 8.0}, "sash": {"outer_max_mm": 26.0, "thickness_max_mm": 18.0}}      # engineering limits of the fitted zones (AC-2.4); the sash band is a wrap, so it may stand thicker


def face_normals(V, F):
    """Unit face normals (a degenerate face gets a zero vector)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def surface_cloud(GV, GF, rng, spacing_m=0.002, cap_total=3_000_000):
    """~`spacing_m` area-weighted points on the mesh and the face each came from (a coarse triangle must not look like a hole)."""
    tri = GV[GF]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    cnt = np.clip(np.ceil(area / (spacing_m ** 2)).astype(int), 1, 400)
    cnt = np.minimum(cnt, max(1, int(cap_total // max(len(GF), 1))))
    fi = np.repeat(np.arange(len(GF)), cnt)
    b = rng.dirichlet([1, 1, 1], size=len(fi))
    return np.einsum("nj,njd->nd", b, tri[fi]), fi


def ray_hits(S, N, G, fi, FN, reach_m=0.09, tube_m=0.004, grazing_cos=0.5):
    """For each sample p with outward normal n, the indices (into the cloud G) of the surface points inside a thin tube along the normal.  grazing_cos > 0 drops the points whose face is nearly parallel to the ray
    (|face_normal . n| < grazing_cos): a steep sheet cutting the tube obliquely is one layer, not a stack, and the ray length along it is not a standoff."""
    from scipy.spatial import cKDTree
    tree = cKDTree(G)
    hits = []
    for p, n in zip(S, N):
        idx = tree.query_ball_point(p + n * (reach_m / 2), reach_m / 2 + tube_m)
        if not idx:
            hits.append(np.zeros(0, np.int64))
            continue
        idx = np.asarray(idx)
        q = G[idx] - p
        t = q @ n
        perp = np.linalg.norm(q - t[:, None] * n[None, :], axis=1)
        ok = (perp <= tube_m) & (t >= -0.002) & (t <= reach_m)
        if grazing_cos > 0:
            ok &= np.abs(FN[fi[idx]] @ n) >= grazing_cos
        hits.append(idx[ok])
    return hits


def hit_extrema(hits, values):
    """(outer, inner) per sample: max / min of values[hit]; NaN where the sample has no hit."""
    outer = np.full(len(hits), np.nan)
    inner = np.full(len(hits), np.nan)
    for i, h in enumerate(hits):
        if len(h):
            outer[i], inner[i] = values[h].max(), values[h].min()
    return outer, inner


def hit_values(hits, G, S, N, BV, BF, value="body_distance"):
    """Per-sample (outer, inner) in mm.  value="body_distance": each hit valued by ITS OWN exact distance to the body.  value="ray_length": the earlier measure, the length along the sample's normal."""
    if value == "ray_length":
        outer = np.full(len(hits), np.nan)
        inner = np.full(len(hits), np.nan)
        for i, h in enumerate(hits):
            if len(h):
                t = (G[h] - S[i]) @ N[i] * 1000.0
                outer[i], inner[i] = t.max(), t.min()
        return outer, inner
    from tools.phase import surface_distance as SD2
    values = np.full(len(G), np.nan)
    used = np.unique(np.concatenate(hits)) if any(len(h) for h in hits) else np.zeros(0, np.int64)
    if len(used):
        values[used] = SD2.MeshDistance(BV, BF).distance(G[used]) * 1000.0
    return hit_extrema(hits, values)


def outer_envelope(GV, GF, BV, BF, z_lo, z_hi, outer_max_mm, thickness_max_mm, exclude_xy=None, exclude_r=0.12, top_margin_m=None, x_max=0.25, max_samples=3000, reach_m=0.09, tube_m=0.004, seed=17, per_face=8, exclude_faces=None, exclude_sector_deg=None,
                   grazing_cos=0.5, value="body_distance", exclude_box=None):
    """AC-2.4 (Astra P2): the OUTER envelope of a fitted zone.  `fitted_standoff` measures the garment's NEAREST layer, so a close lining behind a shell 40 mm out passes it.  Here, along the body's outward normal at each
    sample of the zone, every garment surface point inside a thin tube is collected: the standoff of the OUTERMOST one is the visible bulk, and outermost - innermost is the stack thickness.  Both are limited.  A sample with no
    garment on its normal is reported as uncovered (the zone must be covered).  `exclude_faces` (a boolean mask over GF) removes the faces a SEMANTIC owner has declared draped detail (the knot, rope, tails, hanging drape):
    exceptions are by ownership, never by a convenient height.  Without an ownership map every garment surface on the normal counts.

    MEASUREMENT (repaired 2026-10-24, docs/r14/evidence/f2/t8-investigation.md): value="body_distance" (default) values each hit by ITS OWN exact distance to the body, not by the ray length, and drops hits at grazing
    incidence (|face_normal . n| < grazing_cos = 0.5).  On a hugging or offset surface the two agree (an ideal 3.8 mm offset reads 3.8 mm); where the ray crosses the thigh gap and meets cloth hugging the OTHER thigh, that
    cloth's own 3-5 mm is read instead of the 60-90 mm ray length, and a steep crotch sheet is no longer 'a stack'.  No sample, position or region is excluded and no radius is tuned.  value="ray_length", grazing_cos=0
    reproduces the earlier measurement (kept for the control table, not for gating)."""
    GV, GF = np.asarray(GV, float), np.asarray(GF, np.int64)
    if exclude_faces is not None:
        GF = GF[~np.asarray(exclude_faces, bool)]
    bo = BodyOffset(BV, BF, per_face=10, seed=seed)
    m = (bo.S[:, 2] >= z_lo) & (bo.S[:, 2] <= z_hi) & (np.abs(bo.S[:, 0]) < x_max)
    S, N = bo.S[m], bo.N[m]
    keep = outer_surface(S, nsec=72, bin_m=0.01, depth_m=0.006)
    S, N = S[keep], N[keep]
    if exclude_xy is not None:
        k2 = np.linalg.norm(S[:, :2] - np.asarray(exclude_xy)[None, :], axis=1) >= exclude_r
        S, N = S[k2], N[k2]
    if exclude_sector_deg is not None:
        k4 = ~in_sector(S[:, :2], exclude_sector_deg)
        S, N = S[k4], N[k4]
    boxed = 0
    if exclude_box is not None:                                   # (x_abs, z_lo, z_hi, nz_max): body samples on the DOWNWARD-facing underside of the crotch cusp (normal z <= nz_max) inside the box: the crotch-bridge samples of a garment that bridges the crotch BY DESIGN (the caller has verified the bridge against the sheet); counted and reported
        kb = ~((np.abs(S[:, 0]) <= exclude_box[0]) & (S[:, 2] >= exclude_box[1]) & (S[:, 2] <= exclude_box[2]) & (N[:, 2] <= exclude_box[3]))
        boxed = int((~kb).sum())
        S, N = S[kb], N[kb]
    if top_margin_m is not None:
        gv = GV[np.unique(GF.reshape(-1))]
        gv = gv[(gv[:, 2] > z_lo) & (np.hypot(gv[:, 0], gv[:, 1]) < 0.25)]
        nsec = 36
        sec_g = ((np.arctan2(gv[:, 1], gv[:, 0]) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
        top = np.full(nsec, np.inf)
        for k in range(nsec):
            mm = sec_g == k
            if mm.any():
                top[k] = np.percentile(gv[mm, 2], 99.0)
        sec_s = ((np.arctan2(S[:, 1], S[:, 0]) + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
        k3 = S[:, 2] <= top[sec_s] - top_margin_m
        S, N = S[k3], N[k3]
    rng = np.random.default_rng(seed)
    if len(S) > max_samples:
        pick = rng.choice(len(S), max_samples, replace=False)
        S, N = S[pick], N[pick]
    G, fi = surface_cloud(GV, GF, rng)
    hits = ray_hits(S, N, G, fi, face_normals(GV, GF), reach_m=reach_m, tube_m=tube_m, grazing_cos=grazing_cos)
    outer, inner = hit_values(hits, G, S, N, BV, BF, value)
    cov = np.isfinite(outer)
    thick = outer - inner
    rec = {"samples": int(len(S)), "uncovered": int((~cov).sum()), "z_range": [float(z_lo), float(z_hi)], "limits": {"outer_max_mm": outer_max_mm, "thickness_max_mm": thickness_max_mm}, "measure": {"value": value, "grazing_cos": grazing_cos}}
    if exclude_box is not None:
        rec["exclude_box"] = {"x_abs_m": exclude_box[0], "z_range_m": [exclude_box[1], exclude_box[2]], "normal_z_max": exclude_box[3], "samples_exempted": boxed, "why": "crotch-bridge samples of a garment whose bridge the sheet crotch gate accepted"}
    if cov.any():
        rec.update({"outer_max_mm": float(np.nanmax(outer)), "outer_p95_mm": float(np.nanpercentile(outer, 95)), "outer_median_mm": float(np.nanmedian(outer)), "thickness_max_mm": float(np.nanmax(thick)), "thickness_p95_mm": float(np.nanpercentile(thick, 95)),
                    "samples_over_outer_limit": int((outer[cov] > outer_max_mm).sum()), "samples_over_thickness_limit": int((thick[cov] > thickness_max_mm).sum())})
        rec["pass"] = bool(rec["outer_max_mm"] <= outer_max_mm and rec["thickness_max_mm"] <= thickness_max_mm and rec["uncovered"] <= 0.02 * len(S))
    else:
        rec["pass"] = False
    return rec
