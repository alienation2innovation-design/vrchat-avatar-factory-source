"""Feature loss on the baked appearance: gold trim and lattice coverage per height band, final bytes vs the shaped source (order 2026-10-24).

The ratio compares AREA-WEIGHTED gold coverage per 50 mm band of the candidate (its own albedo and UV) with the same measure on the source shell it was derived from (its source albedo and UV), both in the registered frame.
Gold = warm, red-over-green texels (r > 1.05 g, g > 1.25 b, r > 90): a colour class, not a segmentation, so the gate is deliberately coarse: a band that keeps less than MIN_RATIO of the source's gold, or shows more than
MAX_RATIO of it, has lost or smeared a feature.  It reports TEXTURE-cause evidence: it never replaces looking at the render, and a pass here does not make a visual pass (tools/phase/visual_review.py).
UNMEASURED (never a pass) when a texture or the UV is absent or a band has too little area."""
from __future__ import annotations

import numpy as np

BAND_M = 0.05
MIN_RATIO = 0.55
MAX_RATIO = 1.8
MIN_AREA_M2 = 2e-3
MIN_SOURCE_FRACTION = 0.03        # bands with less gold than this in the source carry no trim to lose
Z_LO, Z_HI = 0.25, 1.0


def gold_mask(rgb):
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    return (r > g * 1.05) & (g > b * 1.25) & (r > 90)


def band_fractions(V, F, UV, rgb, z_lo=Z_LO, z_hi=Z_HI, band=BAND_M):
    """(band_lo array, gold area fraction per band, total area per band)."""
    V, F, UV = np.asarray(V, float), np.asarray(F, np.int64), np.asarray(UV, float)
    H, W = rgb.shape[:2]
    tri = V[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    uvc = UV[F].mean(1)
    px = np.clip((uvc[:, 0] * W).astype(int), 0, W - 1)
    py = np.clip(((1 - uvc[:, 1]) * H).astype(int), 0, H - 1)
    gold = gold_mask(rgb[py, px])
    zc = tri[:, :, 2].mean(1)
    los = np.round(np.arange(z_lo, z_hi - 1e-9, band), 4)
    frac, tot = [], []
    for lo in los:
        m = (zc >= lo) & (zc < lo + band)
        a = float(area[m].sum())
        tot.append(a)
        frac.append(float(area[m & gold].sum() / a) if a > 0 else float("nan"))
    return los, np.array(frac), np.array(tot)


def trim_coverage(V, F, UV, albedo_rgb, src_V, src_F, src_UV, src_albedo_rgb, z_hi=Z_HI, min_ratio=MIN_RATIO, max_ratio=MAX_RATIO):
    if albedo_rgb is None or src_albedo_rgb is None or UV is None or src_UV is None:
        return {"pass": False, "status": "UNMEASURED", "problem": "a texture or its UV is absent"}
    los, a, at = band_fractions(V, F, UV, albedo_rgb, z_hi=z_hi)
    _, b, bt = band_fractions(src_V, src_F, src_UV, src_albedo_rgb, z_hi=z_hi)
    use = np.isfinite(a) & np.isfinite(b) & (at >= MIN_AREA_M2) & (bt >= MIN_AREA_M2) & (b >= MIN_SOURCE_FRACTION)
    if not use.any():
        return {"pass": False, "status": "UNMEASURED", "problem": "no band carries enough gold in the source to compare"}
    ratio = a[use] / b[use]
    bad = [(float(lo), float(r)) for lo, r in zip(los[use], ratio) if r < min_ratio or r > max_ratio]
    ok = not bad
    return {"pass": ok, "status": "PASS" if ok else "FAIL", "bands_compared": int(use.sum()), "min_ratio": float(ratio.min()), "max_ratio": float(ratio.max()), "limits": [min_ratio, max_ratio],
            "bad_bands": bad, "evidence_cause": "TEXTURE", "measure": "area-weighted gold coverage per 50 mm band, candidate albedo vs the source shell's albedo"}
