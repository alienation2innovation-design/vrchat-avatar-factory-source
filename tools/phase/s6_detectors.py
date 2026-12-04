"""S6-T hard detectors for a fitted garment on the ship body.

  cuff_ring(...)        T2: the cuff rings the ankle FULLY: around the whole ring, in every height band, the garment's nearest surface is 2-6 mm from the body (any sector farther than 6 mm, or with no garment at
                        all, is a gap; any sector nearer than 2 mm is a contact); returns the worst sector.
  rim_clearance(...)    T3: a rim loop's clearance to the body (and to the tail part) around the loop.
  exposure(...)         T3/T1: from an ID render (garment / body / tail as flat colours) the number of BODY pixels that show through the garment silhouette (holes filled) outside the tail-rim zone: must be 0.
  clearance_map(...)    min clearance over vertices, edge midpoints and face samples: >= 2 mm, none inside the body.

Synthetic tests: tests/unit/pipeline/test_s6_detectors.py (a cuff with one sector missing fails; a silhouette with one pinhole fails; a complete one passes).
"""
from __future__ import annotations

import numpy as np

NSEC = 36


def cuff_ring(GV, BV, bodyV_mask_fn, axis_fn, z_bands, min_mm=2.0, max_mm=6.0):
    """GV: garment vertices of ONE cuff; BV: body vertices of that leg; axis_fn(z) -> (x, y) body axis; z_bands: list of (lo, hi).  Per band and sector: the garment vertex nearest to the body wall."""
    from scipy.spatial import cKDTree
    tree = cKDTree(BV)
    rows = []
    worst_gap, worst_contact = 0.0, np.inf
    empty = 0
    for lo, hi in z_bands:
        m = (GV[:, 2] >= lo) & (GV[:, 2] < hi)
        G = GV[m]
        z = 0.5 * (lo + hi)
        ax = axis_fn(z)
        sec = ((np.arctan2(G[:, 1] - ax[1], G[:, 0] - ax[0]) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
        d = tree.query(G)[0] * 1000.0
        for s in range(NSEC):
            ds = d[sec == s]
            if len(ds) == 0:
                empty += 1
                continue
            worst_gap = max(worst_gap, float(ds.min()))
            worst_contact = min(worst_contact, float(ds.min()))
        rows.append({"z": z, "empty_sectors": int(sum(1 for s in range(NSEC) if not (sec == s).any()))})
    ok = bool(empty == 0 and worst_gap <= max_mm and worst_contact >= min_mm)
    return {"worst_sector_gap_mm": float(worst_gap), "tightest_sector_mm": float(worst_contact), "empty_sectors": int(empty), "min_mm": min_mm, "max_mm": max_mm, "bands": rows, "pass": ok}


def rim_clearance(loop_pts, body_V, body_F, *, lo_mm=2.0, hi_mm=3.5):
    from tools.phase import surface_distance as SD
    d = SD.MeshDistance(body_V, body_F).distance(loop_pts) * 1000.0
    return {"min_mm": float(d.min()), "max_mm": float(d.max()), "mean_mm": float(d.mean()), "within_band_share": float(((d >= lo_mm) & (d <= hi_mm)).mean()), "band_mm": [lo_mm, hi_mm]}


EXPOSURE_VIEWS = ("front", "back", "left", "right", "threeq_b", "threeq_f")
MIN_GARMENT_PX = 3000                                              # at 2000x2000: a view of the garment must show at least this much of it (a blank or wrong-camera image shows none)
MIN_BODY_PX = 3000
TAIL_ZONE_MAX_SHARE = 0.35                                         # of the dilated tail band, at most this share may show skin inside the garment silhouette


def exposure(img_rgb, garment=(0, 255, 0), body=(255, 0, 0), tail=(0, 0, 255), tail_zone_px=25, erode_px=2, min_garment_px=MIN_GARMENT_PX, min_body_px=MIN_BODY_PX, tail_zone_max_share=TAIL_ZONE_MAX_SHARE):
    """img_rgb: uint8 HxWx3 flat-colour ID render.  Returns the body pixels visible inside the garment's hole-filled silhouette, split into the tail-rim zone and the rest.

    AC-2.3 (Astra P4): a blank or wrong-camera image is NOT a pass: the view must be NONBLANK (garment and body pixel minimums), and the tail-rim zone, which the old detector simply excluded, has its own check:
    where the tail is visible, at most `tail_zone_max_share` of the dilated tail band may show skin inside the garment silhouette."""
    from scipy import ndimage as ndi
    a = img_rgb.astype(int)

    def mask(c):
        return (np.abs(a - np.array(c)).sum(axis=2) < 60)
    G, B, T = mask(garment), mask(body), mask(tail)
    filled = ndi.binary_fill_holes(G)
    inner = ndi.binary_erosion(filled, iterations=erode_px)
    show = B & inner
    zone = ndi.binary_dilation(T, iterations=tail_zone_px) & ~T
    outside = show & ~zone
    in_zone = show & zone
    valid = bool(G.sum() >= min_garment_px and (B.sum() + T.sum()) >= min_body_px)
    tail_visible = bool(T.sum() > 0)
    zone_share = float(in_zone.sum() / max(int(zone.sum()), 1)) if tail_visible else 0.0
    tail_ok = bool(not tail_visible or zone_share <= tail_zone_max_share)
    return {"body_pixels_through_garment": int(show.sum()), "outside_tail_rim_zone": int(outside.sum()), "inside_tail_rim_zone": int(in_zone.sum()), "garment_pixels": int(G.sum()), "body_pixels": int(B.sum()),
            "tail_pixels": int(T.sum()), "tail_visible": tail_visible, "tail_zone_px": int(zone.sum()), "tail_zone_skin_share": zone_share, "valid": valid,
            "min_garment_px": int(min_garment_px), "min_body_px": int(min_body_px), "tail_zone_pass": tail_ok, "pass": bool(valid and outside.sum() == 0 and tail_ok)}


def exposure_set(images, identity, piece_sha256, body_sha256, expected=EXPOSURE_VIEWS, **kw):
    """All six views, each nonblank, each bound to the candidate that was rendered.  `images` maps view -> (uint8 RGB array, sha256 of the image file); `identity` is the render's identity record
    (piece/body sha256 and per-view image sha256, written by tools/phase/s6t_expo.py).  A missing view, a missing or mismatched identity, or any failing view fails the set."""
    problems, per = [], {}
    if not identity:
        problems.append("no render identity record: the images are not bound to a candidate")
    else:
        if identity.get("piece_npz_sha256") != piece_sha256:
            problems.append("render identity names a different piece (piece_npz_sha256 does not match the file being judged)")
        if identity.get("body_npz_sha256") != body_sha256:
            problems.append("render identity names a different body")
    for v in expected:
        if v not in images:
            problems.append("view %r is missing (all %d views are required)" % (v, len(expected)))
            continue
        arr, sha = images[v]
        if identity and (identity.get("views") or {}).get(v, {}).get("sha256") != sha:
            problems.append("view %r: image sha256 is not the one the render identity recorded" % v)
        per[v] = exposure(arr, **kw)
        if not per[v]["pass"]:
            problems.append("view %r: %s" % (v, "BLANK or too little body/garment in frame" if not per[v]["valid"] else "body shows through the garment" if per[v]["outside_tail_rim_zone"] else "skin around the tail opening"))
    return {"views": per, "problems": problems, "pass": bool(not problems and len(per) == len(expected))}


def clearance_map(V, F, BV, BF, per_face=8, seed=99):
    from tools.phase import s2_garment_derive as D
    from tools.phase import surface_distance as SD
    rng = np.random.default_rng(seed)
    bary = rng.dirichlet([1.5, 1.5, 1.5], size=(len(F), per_face))
    pts = np.vstack([V, np.einsum("fkj,fjd->fkd", bary, V[F]).reshape(-1, 3)])
    d = SD.MeshDistance(BV, BF).distance(pts) * 1000.0
    ins = D.ColumnInside(BV, BF).inside(pts)
    return {"samples": int(len(pts)), "min_clearance_mm": float(d.min()), "p1_clearance_mm": float(np.percentile(d, 1)), "samples_inside_body": int(ins.sum()), "samples_under_2mm": int((d < 2.0).sum()),
            "pass": bool(ins.sum() == 0 and (d < 2.0).sum() == 0)}
