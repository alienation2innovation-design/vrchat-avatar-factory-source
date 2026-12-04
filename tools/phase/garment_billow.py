"""v5j K1: harem trousers as CLOTH, not painted legs.

The v5i shell was a lightly smoothed body proxy offset along its normals, so the billow followed quads and calves and the final target's wide billow, gathered cuff, front panel and layered waistband were absent.
Here the cross-section of the shell comes from a BILLOW PROFILE authored from the final-target silhouette (per height z: the garment's outer half-width, measured in the image through a two-landmark calibration:
waist z=1.045 -> image row 470, ankle-cuff z=0.19 -> row 830, ~421 px/m, centre column 445; RP-5 style, calibration only), the proxy is low-passed hard so the muscle forms do not survive, and the shell is blended
to the body only at the waistband and the cuff.  The front panel and the layered waistband are SEPARATE modeled pieces (thin closed plates over the shell); the muscle-crease displacement is replaced by vertical gather
folds radiating from waistband and cuff.  Clearance >= 2 mm stays hard everywhere.

    python -m tools.phase.garment_billow <geom_dir> <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import clearance as CL, garment_shell as GS, garment_independence as GI  # noqa: E402

WAIST_Z, CUFF_Z = 1.045, 0.19
IMG_ROW_WAIST, IMG_ROW_CUFF, IMG_CENTRE_COL = 470, 830, 445.0
PX_PER_M = (IMG_ROW_CUFF - IMG_ROW_WAIST) / (WAIST_Z - CUFF_Z)
TARGET_IMAGE = REPO / "assets/reference/lord-beeruz/lord-z-final-target-2026-09-24.png"
HIP_Z = 0.80          # above this the target's width is the hip drape / belt (the layered waistband), not the trouser billow
CROTCH_Z = 0.72


def target_halfwidth_profile(image_path=TARGET_IMAGE, rows=range(470, 832, 6)):
    """Garment outer half-width (m) per world z, measured from the image: a pixel is garment when green, dark or gold; columns 280-620 only (the arms and hands are outside)."""
    from PIL import Image
    im = np.asarray(Image.open(image_path).convert("RGB")).astype(int)
    r, g, b = im[..., 0], im[..., 1], im[..., 2]
    gar = ((g > r + 8) & (g > b + 8)) | ((r + g + b) < 250) | ((r > 180) & (g > 150) & (b < 120))
    zs, hw = [], []
    for y in rows:
        xs = np.flatnonzero(gar[y, 280:620]) + 280
        if len(xs):
            zs.append(WAIST_Z - (y - IMG_ROW_WAIST) / PX_PER_M)
            hw.append(0.5 * (xs.max() - xs.min()) / PX_PER_M)
    zs, hw = np.array(zs)[::-1], np.array(hw)[::-1]
    k = np.ones(5) / 5
    return zs, np.convolve(np.pad(hw, 2, mode="edge"), k, mode="valid")


def body_halfwidth(Vb, z, band=0.01):
    m = np.abs(Vb[:, 2] - z) < band
    return float(np.abs(Vb[m, 0]).max()) if m.any() else float("nan")


def billow_offsets(Vb, z_prof, hw_prof, zq):
    """Outward radial puff (m) at heights zq: target half-width minus the body's, zero at the waistband and the cuff (blend to the body), full below the hip drape."""
    hw_t = np.interp(zq, z_prof, hw_prof)
    hw_b = np.array([body_halfwidth(Vb, z) for z in zq])
    hw_b = np.where(np.isfinite(hw_b), hw_b, np.nanmean(hw_b))
    excess = np.clip(hw_t - hw_b, 0.0, None)
    w_top = np.clip((HIP_Z - zq) / 0.18, 0, 1)                      # waistband fitted, billow grows over 18 cm below the hip line
    w_cuff = np.clip((zq - CUFF_Z) / 0.09, 0, 1)                    # gathered into the cuff over the last 9 cm
    return excess * w_top * w_cuff


def _axis_centres(P, side, zstep):
    cen = np.zeros((len(P), 2))
    zb = np.round(P[:, 2] / zstep) * zstep
    for s in (-1, 0, 1):
        for zv in np.unique(zb[side == s]):
            q = (side == s) & (zb == zv)
            cen[q] = P[q, :2].mean(axis=0)
    return cen


def gather_folds(P, side, z, amp_m=0.004, n_folds=13):
    """Vertical gather folds: sinusoid in the angle about each leg's axis, strongest near the cuff and the waistband, fading through the mid billow."""
    cen = _axis_centres(P, side, 0.02)
    th = np.arctan2(P[:, 1] - cen[:, 1], P[:, 0] - cen[:, 0])
    near_cuff = np.exp(-((z - CUFF_Z - 0.04) / 0.10) ** 2)
    near_waist = np.exp(-((z - (WAIST_Z - 0.06)) / 0.09) ** 2)
    env = np.clip(0.25 + 0.75 * np.maximum(near_cuff, near_waist), 0, 1)
    return amp_m * env * np.sin(n_folds * th)


def plate_from_patch(S, F, face_mask, out_mm, in_mm):
    """A thin closed plate over a shell patch.  The patch is low-passed first (Taubin, boundary held) so the plate rides the cloth's mean surface, not its gather folds; the plate's back sits `in_mm` and its top `out_mm`
    off that mean surface along its own smoothed normals, stitched along the boundary.  `in_mm` must exceed the fold amplitude so the plate never meets the cloth."""
    Pv, Fp, used = GS.submesh(S, F, face_mask)
    bm = GS.boundary_mask(Fp, len(Pv))
    Pm = GS.taubin(Pv, Fp, 60, hold=None)
    nv = CL.vertex_normals(Pm, Fp, smooth=6)
    top = Pm + nv * out_mm / 1000.0
    bot = Pm + nv * in_mm / 1000.0
    k = len(Pv)
    allE = np.vstack([Fp[:, [0, 1]], Fp[:, [1, 2]], Fp[:, [2, 0]]])
    srt = np.sort(allE, axis=1)
    u, inv, c = np.unique(srt, axis=0, return_inverse=True, return_counts=True)
    bnd = allE[c[inv.ravel()] == 1]
    side = []
    for a, b in bnd:
        side.append([a, b, b + k])
        side.append([a, b + k, a + k])
    F_all = np.vstack([Fp, Fp[:, ::-1] + k, np.array(side, np.int64).reshape(-1, 3)])
    return np.vstack([top, bot]), F_all


def harmonic_outline(S, side, zstep=0.012, harmonics=3, z_smooth=3):
    """Replace each ring's outline (radius vs angle about the leg's own axis) with its low-order Fourier fit: cloth cross-sections are rounded ovals, the muscle lobes (higher harmonics) do not survive.  The mean radius
    is smoothed along z so the billow is one continuous swell.  Returns the new vertex positions (xy moved, z kept)."""
    cen = _axis_centres(S, side, zstep)
    rad = S[:, :2] - cen
    r = np.linalg.norm(rad, axis=1)
    th = np.arctan2(rad[:, 1], rad[:, 0])
    zb = np.round(S[:, 2] / zstep).astype(int)
    rf = r.copy()
    a0 = {}
    for sd in (-1, 0, 1):
        for zv in np.unique(zb[side == sd]):
            q = (side == sd) & (zb == zv)
            if q.sum() < 2 * harmonics + 2:
                continue
            cols = [np.ones(q.sum())] + [f(k * th[q]) for k in range(1, harmonics + 1) for f in (np.cos, np.sin)]
            M = np.stack(cols, 1)
            c, *_ = np.linalg.lstsq(M, r[q], rcond=None)
            rf[q] = M @ c
            a0[(sd, zv)] = c[0]
    for sd in (-1, 0, 1):                                            # z-smooth the mean radius
        ks = sorted(k for k in a0 if k[0] == sd)
        if len(ks) > 2 * z_smooth:
            vals = np.array([a0[k] for k in ks])
            sm = np.convolve(np.pad(vals, z_smooth, mode="edge"), np.ones(2 * z_smooth + 1) / (2 * z_smooth + 1), mode="valid")
            for k, v0, v1 in zip(ks, vals, sm):
                q = (side == sd) & (zb == k[1])
                rf[q] += v1 - v0
    u = rad / np.maximum(r, 1e-9)[:, None]
    out = S.copy()
    out[:, :2] = cen + u * rf[:, None]
    return out


def clearance_floor(S, Fd, V, F, min_mm=2.4, rounds=60):
    """Last-resort floor: a vertex still below `min_mm` after the relaxation repair is moved straight away from its nearest body sample by the deficit (with its neighbours following by half) until none is left."""
    from scipy.spatial import cKDTree
    S = S.copy()
    tri = V[F]
    bary = np.random.default_rng(1).dirichlet([1, 1, 1], size=(len(F), 3))
    smp = np.vstack([V, np.einsum("nkj,njd->nkd", bary, tri).reshape(-1, 3)])
    tree = cKDTree(smp)
    a = GS.adjacency(S, Fd)
    deg = np.asarray(a.sum(axis=1)).ravel()
    for _ in range(rounds):
        c = CL.signed_clearance(S, V, F) * 1000.0
        low = np.flatnonzero(c < min_mm - 0.3)
        if not len(low):
            break
        away = CL.vertex_normals(S, Fd, smooth=3)[low]               # the shell's own outward normal (the nearest-body direction can lie along the surface at a hugging cuff)
        step = np.zeros_like(S)
        step[low] = away * ((min_mm + 0.3 - c[low]) / 1000.0)[:, None]
        S = S + step + 0.5 * ((a @ step) / np.maximum(deg, 1)[:, None])
    return S


def apply_cuff(S, Fd, V, F):
    """The elasticated ankle cuff (v5i J4 recipe): a 7 mm roll over the last 28 mm with a 1.2 mm groove where it joins the gathered leg, faired hem."""
    n = CL.vertex_normals(S, Fd, smooth=2)
    h = np.clip((S[:, 2] - CUFF_Z) / 0.028, 0, 1)
    roll = 0.007 * np.sin(np.pi * h) * (h < 1.0) * (S[:, 2] < 0.45)
    groove = np.clip(1 - ((S[:, 2] - (CUFF_Z + 0.0325)) / 0.0015) ** 2, 0, 1) * 0.0012 * (S[:, 2] < 0.45)
    P = S + (roll - groove)[:, None] * n
    bm = GS.boundary_mask(Fd, len(P))
    P = GS.fair_boundary(P, Fd, bm, 30)
    P[bm & (P[:, 2] < CUFF_Z + 0.015), 2] = CUFF_Z
    return P


def apron_panel(S, top_z=0.99, bot_z=0.44, half_top=0.098, half_tip=0.016, standoff_mm=12.0, thick_mm=4.0, nx=21, nz=61):
    """The front panel is an APRON hanging in front of both legs (the design's tapered, V-tipped panel), not a patch of either leg.  A heightfield over (x, z): y = the shell's front envelope (minimum y of shell vertices
    within 15 mm in x and 12 mm in z, then smoothed) minus a standoff, so it can never meet the cloth; thickness `thick_mm`; closed.  Front is -y."""
    from scipy.spatial import cKDTree
    zs = np.linspace(top_z, bot_z, nz)
    tree = cKDTree(S[:, [0, 2]])
    ys = np.zeros((nz, nx))
    xs = np.zeros((nz, nx))
    for i, zv in enumerate(zs):
        t = (zv - bot_z) / (top_z - bot_z)
        hw = half_tip + (half_top - half_tip) * t
        xs[i] = np.linspace(-hw, hw, nx)
        for j in range(nx):
            ids = tree.query_ball_point([xs[i, j], zv], r=0.02)
            ys[i, j] = S[ids, 1].min() if ids else (ys[i - 1, j] if i else 0.0)
    k = np.ones(5) / 5
    for _ in range(3):
        ys = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode="edge"), k, mode="valid"), 0, ys)
        ys = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 2, mode="edge"), k, mode="valid"), 1, ys)
    ys = ys - standoff_mm / 1000.0                                  # smoothing only moves the envelope inward of its minima by a few mm; the standoff is larger
    front = np.stack([xs, ys - thick_mm / 1000.0, np.repeat(zs[:, None], nx, 1)], -1).reshape(-1, 3)
    back = np.stack([xs, ys, np.repeat(zs[:, None], nx, 1)], -1).reshape(-1, 3)
    n = nz * nx
    idx = np.arange(n).reshape(nz, nx)
    quads = [(idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]) for i in range(nz - 1) for j in range(nx - 1)]
    Fq = []
    for a, b, c, d in quads:
        Fq += [[a, b, c], [a, c, d]]
    Fq = np.array(Fq, np.int64)
    F_all = [Fq, Fq[:, ::-1] + n]
    edge = [(idx[0, j], idx[0, j + 1]) for j in range(nx - 1)] + [(idx[i, nx - 1], idx[i + 1, nx - 1]) for i in range(nz - 1)] +            [(idx[nz - 1, j + 1], idx[nz - 1, j]) for j in range(nx - 1)] + [(idx[i + 1, 0], idx[i, 0]) for i in range(nz - 1)]
    for a, b in edge:
        F_all += [np.array([[a, b, b + n], [a, b + n, a + n]])]
    return np.vstack([front, back]), np.vstack(F_all).astype(np.int64)


def build(geom, out, tris=14500, panel_grid=(21, 61)):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(Path(geom) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    names = list(z["part_names"])
    fp = z["face_part"]
    cz = V[F][:, :, 2].mean(axis=1)
    sel = np.isin(fp, [names.index(n) for n in ("torso", "thighs", "lower-legs")]) & (cz > CUFF_Z) & (cz < WAIST_Z)
    A, Bp = np.array([-0.0016, 0.181, 0.863]), np.array([-0.0010, 0.216, 0.801])
    ax = (Bp - A) / np.linalg.norm(Bp - A)
    cen = V[F].mean(axis=1)
    t = np.clip((cen - A) @ ax, -0.2, 0.6)
    sel &= ~((np.linalg.norm(cen - (A + t[:, None] * ax), axis=1) < 0.05) & (cen[:, 1] > 0.1))
    P, Fs, _ = GS.submesh(V, F, sel)
    Pd, Fd = GS.decimate(P, Fs, tris)
    bm = GS.boundary_mask(Fd, len(Pd))
    plane = bm & ((Pd[:, 2] > WAIST_Z - 0.006) | (Pd[:, 2] < CUFF_Z + 0.006))
    Pd[bm & (Pd[:, 2] > WAIST_Z - 0.006), 2] = WAIST_Z
    Pd[bm & (Pd[:, 2] < CUFF_Z + 0.006), 2] = CUFF_Z
    Ps = GS.taubin(Pd, Fd, 600, hold=plane)                         # hard low-pass: quads, calves and creases do not survive
    Ps = GS.fair_boundary(Ps, Fd, bm, 40)                           # the cut rims (waist, cuff) are smooth loops, not decimation zigzag
    Ps[bm & (Ps[:, 2] > WAIST_Z - 0.02), 2] = WAIST_Z
    Ps[bm & (Ps[:, 2] < CUFF_Z + 0.02), 2] = CUFF_Z
    side = np.where(Ps[:, 2] < CROTCH_Z, np.sign(Ps[:, 0]), 0).astype(int)
    zp, hw = target_halfwidth_profile()
    zg = np.linspace(CUFF_Z, WAIST_Z, 120)
    d = np.interp(Ps[:, 2], zg, billow_offsets(V, zp, hw, zg))
    cen_xy = _axis_centres(Ps, side, 0.01)                          # radial puff about each leg's own axis: a cloth tube, not a normal offset of the muscle surface
    rad = Ps[:, :2] - cen_xy
    u = rad / np.maximum(np.linalg.norm(rad, axis=1), 1e-9)[:, None]
    S = Ps.copy()
    inner_guard = np.clip(1.0 - 1.6 * np.clip(-np.sign(Ps[:, 0]) * u[:, 0], 0, 1), 0.10, 1.0)   # the two legs' inner faces do not fold into each other
    S[:, :2] += u * (d * np.where(Ps[:, 2] < 0.98, inner_guard, 1.0))[:, None]
    free_ring = ~plane
    w_leg = np.clip((CROTCH_Z - 0.02 - S[:, 2]) / 0.06, 0, 1)        # rings are only round tubes below the crotch; above it (pelvis + tail-root notch) the low-passed proxy stands
    H = harmonic_outline(S, side)
    S = np.where(free_ring[:, None], S + w_leg[:, None] * (H - S), S)
    n = CL.vertex_normals(S, Fd, smooth=4)
    S = S + n * gather_folds(S, side, S[:, 2])[:, None]
    from factory.avatar.eye_aperture import resolve_crossings
    S, rem, rounds = resolve_crossings(S, Fd, plane.copy(), rounds=150)
    S, hist = GS.repair(S, Fd, V, F, min_clearance_mm=2.4, rounds=30)
    S = apply_cuff(S, Fd, V, F)
    S, hist2 = GS.repair(S, Fd, V, F, min_clearance_mm=2.4, rounds=20)
    hist += hist2
    S = clearance_floor(S, Fd, V, F)
    rep = GS.verify(S, Fd, V, F)
    free = (S[:, 2] > 0.30) & (S[:, 2] < 0.95)
    ind, nused = GI.garment_independence(S, Fd, V, F, free)
    rep.update({"triangles": int(len(Fd)), "garment_independence": ind, "garment_independence_n": nused, "garment_independence_max": GI.INDEPENDENCE_MAX,
                "billow_max_mm": float(d.max() * 1000), "profile": {"z_m": zp.tolist(), "target_halfwidth_m": hw.tolist(), "px_per_m": PX_PER_M},
                "relax_remaining_crossings": int(rem), "repair_rounds": hist, "status": "K1 harem shell / PENDING_GARY_DESIGN_APPROVAL"})
    cenF = S[Fd].mean(axis=1)                                       # separate pieces: front panel (front = -y) and the layered waistband
    pan_top, pan_bot = 0.99, 0.44
    taper = np.clip((cenF[:, 2] - pan_bot) / (pan_top - pan_bot), 0, 1)
    half_w = 0.016 + 0.082 * taper                                  # V-tipped panel narrowing to a point at the bottom
    panel_mask = (cenF[:, 1] < 0) & (np.abs(cenF[:, 0]) < half_w) & (cenF[:, 2] > pan_bot) & (cenF[:, 2] < pan_top)
    band1 = cenF[:, 2] > WAIST_Z - 0.050
    band2 = (cenF[:, 2] > WAIST_Z - 0.085) & (cenF[:, 2] <= WAIST_Z - 0.052)
    np.savez(out / "harem-k1.npz", V=S, F=Fd)
    pv, pf = apron_panel(S, nx=panel_grid[0], nz=panel_grid[1])
    np.savez(out / "harem-k1-front_panel.npz", V=pv, F=pf)
    r = GS.verify(pv, pf, V, F)
    rep["front_panel"] = {"triangles": int(len(pf)), "boundary_edges": int(GS.boundary_mask(pf, len(pv)).sum()), "clearance_min_mm": r["clearance_min_mm"], "shell_self_crossings": r["shell_self_crossings"], "shell_vs_body_crossings": r["shell_vs_body_crossings"]}
    for name, mk, o, i in (("waistband", band1, 10.0, 5.5), ("waist_sash", band2, 8.0, 5.0)):
        if mk.sum() > 10:
            pv, pf = plate_from_patch(S, Fd, mk, o, i)
            np.savez(out / f"harem-k1-{name}.npz", V=pv, F=pf)
            r = GS.verify(pv, pf, V, F)
            rep[name] = {"triangles": int(len(pf)), "boundary_edges": int(GS.boundary_mask(pf, len(pv)).sum()), "clearance_min_mm": r["clearance_min_mm"], "shell_self_crossings": r["shell_self_crossings"]}
    (out / "harem-k1.json").write_text(json.dumps(rep, indent=1), "utf-8")
    print(json.dumps({k: rep[k] for k in rep if k not in ("profile", "repair_rounds")}, indent=1)[:1800])
    return rep


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 14500, (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (21, 61))
