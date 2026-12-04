# factory/preserve/buffers.py
"""Geometry-buffer comparison and renderer-noise calibration (spec 7.2, 7.4).

The buffers themselves come from ONE Blender stage
(`blender_scripts/authoring/preserve_buffers_stage.py`) or, in the host
suite, from `factory.rc1.silhouette`'s rasteriser. This module never
renders: it compares arrays that already exist, per camera and per
sub-region, and it calibrates the renderer's own noise from repeated
identical renders so a threshold can never sit below what the renderer
cannot reproduce.

Buffer naming. A buffer dict is keyed `<kind>_<camera>` (a comparison
input) or `<kind>_<camera>_<repeat>` (a repeat set); `<kind>` is one of
`depth` (H,W float, NaN background, metres along the view axis),
`normal` (H,W,3 unit vectors), `mask` (H,W bool; derived from the depth
buffer's finite pixels when absent), `id` (H,W int, owner domain index,
-1 background) and `face` (H,W int, candidate face index, -1
background; the per-pixel correspondence buffer).
"""
from __future__ import annotations

import numpy as np

from factory.rc1 import silhouette as S

MIN_REPEATS = 5
NOISE_KEYS = ("depth", "normal_deg", "iou")


def _cameras(bufs: dict) -> list[str]:
    return sorted({k.split("_", 1)[1] for k in bufs if k.startswith("depth_")})


def _mask(bufs: dict, cam: str, depth: np.ndarray) -> np.ndarray:
    m = bufs.get(f"mask_{cam}")
    return np.asarray(m, dtype=bool) if m is not None else np.isfinite(depth)


def _normal_degrees(na: np.ndarray, nb: np.ndarray) -> np.ndarray:
    dots = np.clip(np.einsum("...i,...i->...", np.asarray(na, float), np.asarray(nb, float)), -1.0, 1.0)
    return np.degrees(np.arccos(dots))


def render_noise(repeats: list[dict]) -> dict:
    """Per buffer type, the MAX per-pixel difference across `repeats`
    identical renders (spec 7.4). Fewer than MIN_REPEATS repeats is a
    ValueError: a noise figure from three renders is a guess."""
    if len(repeats) < MIN_REPEATS:
        raise ValueError(f"render noise needs at least {MIN_REPEATS} repeats, got {len(repeats)}")
    out = {"depth": 0.0, "normal_deg": 0.0, "iou": 0.0, "repeats": len(repeats)}
    keys = [k for k in repeats[0] if k.startswith("depth_")]
    for k in keys:
        stack = np.stack([np.nan_to_num(np.asarray(r[k], dtype=np.float64), nan=0.0) for r in repeats])
        out["depth"] = max(out["depth"], float(np.abs(stack - stack[0]).max()))
        masks = np.stack([np.isfinite(np.asarray(r[k], dtype=np.float64)) for r in repeats])
        out["iou"] = max(out["iou"], float(1.0 - min(S.iou(masks[0], m) for m in masks[1:])))
    for k in [k for k in repeats[0] if k.startswith("normal_")]:
        stack = np.stack([np.asarray(r[k], dtype=np.float64) for r in repeats])
        finite = np.all(np.isfinite(stack), axis=(0, -1))
        if finite.any():
            deg = _normal_degrees(stack[:, finite], np.broadcast_to(stack[0][finite], stack[:, finite].shape))
            out["normal_deg"] = max(out["normal_deg"], float(deg.max()))
    return out


def _owner_boundary_p95_px(ida: np.ndarray, idb: np.ndarray) -> float:
    """95th percentile of the symmetric boundary distance between the two
    renders' owner masks, per domain, WORST domain kept; a domain present in
    one render and absent in the other is inf."""
    worst = 0.0
    domains = np.union1d(np.unique(ida[ida >= 0]), np.unique(idb[idb >= 0]))
    for d in domains:
        ma_d, mb_d = ida == d, idb == d
        if ma_d.any() and mb_d.any():
            worst = max(worst, float(np.percentile(S.symmetric_boundary_distances(ma_d, mb_d), 95)))
        elif ma_d.any() != mb_d.any():
            worst = float("inf")
    return worst


def _region_rows(da, db, both, deg, face_a, regions_a) -> dict:
    """Per sub-region rows through the correspondence buffer: every pixel
    whose candidate face maps to region k is scored under k. Pixels whose
    face maps to no region (-1) are pooled under "unassigned"."""
    face_a = np.asarray(face_a)
    regions_a = np.asarray(regions_a, dtype=np.int64)
    idx = np.where((face_a >= 0) & both, face_a, -1)
    region_px = np.full(idx.shape, -1, dtype=np.int64)
    valid = idx >= 0
    region_px[valid] = regions_a[idx[valid]]
    out = {}
    for k in np.unique(region_px[both]):
        sel = both & (region_px == k)
        diff = np.abs(np.nan_to_num(da) - np.nan_to_num(db))[sel]
        row = {"pixels": int(sel.sum()), "depth_max_m": float(diff.max()) if diff.size else 0.0,
               "depth_p95_m": float(np.percentile(diff, 95)) if diff.size else 0.0}
        if deg is not None:
            d = deg[sel]
            row["normal_p95_deg"] = float(np.percentile(d, 95)) if d.size else 0.0
        out[str(int(k)) if k >= 0 else "unassigned"] = row
    return out


def compare(a: dict, b: dict, *, noise: dict, regions_a: np.ndarray | None = None) -> dict:
    """Per camera: depth disagreement, normal angle p95, silhouette IoU,
    coverage differences and owner-boundary displacement. With `regions_a`
    (candidate face index -> sub-region index, from
    `subregions.region_of_candidate_faces`) and a `face_<cam>` buffer in
    `a`, the row also carries `per_region`. `noise` is accepted for the
    record (it is what `within_noise` judges against) and never alters a
    measured number."""
    out = {}
    for cam in _cameras(a):
        if f"depth_{cam}" not in b:
            raise ValueError(f"camera {cam!r} is in the first buffer set only")
        da = np.asarray(a[f"depth_{cam}"], dtype=np.float64)
        db = np.asarray(b[f"depth_{cam}"], dtype=np.float64)
        if da.shape != db.shape:
            raise ValueError(f"camera {cam!r}: depth shapes differ {da.shape} vs {db.shape}")
        ma, mb = _mask(a, cam, da), _mask(b, cam, db)
        both = ma & mb
        diff = np.abs(np.nan_to_num(da) - np.nan_to_num(db))[both] if both.any() else np.zeros(1)
        row = {"depth_max_m": float(diff.max()), "depth_p95_m": float(np.percentile(diff, 95)),
               "iou": float(S.iou(ma, mb)), "coverage_a_only_px": int((ma & ~mb).sum()),
               "coverage_b_only_px": int((mb & ~ma).sum()), "compared_px": int(both.sum())}
        deg = None
        if f"normal_{cam}" in a and f"normal_{cam}" in b:
            deg = _normal_degrees(a[f"normal_{cam}"], b[f"normal_{cam}"])
            d = deg[both]
            row["normal_p95_deg"] = float(np.percentile(d, 95)) if d.size else 0.0
        if f"id_{cam}" in a and f"id_{cam}" in b:
            row["owner_boundary_p95_px"] = _owner_boundary_p95_px(
                np.asarray(a[f"id_{cam}"]), np.asarray(b[f"id_{cam}"]))
        if regions_a is not None and f"face_{cam}" in a:
            row["per_region"] = _region_rows(da, db, both, deg, a[f"face_{cam}"], regions_a)
        out[cam] = row
    return out


def within_noise(comparison: dict, noise: dict, factor: float = 1.0) -> bool:
    """True when every camera's disagreement is inside `factor` times the
    calibrated renderer noise -- the identity test: the same geometry
    rendered twice must pass, and anything that fails it is a real change."""
    for key in NOISE_KEYS:
        if key not in noise:
            raise ValueError(f"render noise lacks {key!r}")
    for cam, row in comparison.items():
        if row["depth_max_m"] > factor * noise["depth"] + 1e-12:
            return False
        if (1.0 - row["iou"]) > factor * noise["iou"] + 1e-12:
            return False
        if "normal_p95_deg" in row and row["normal_p95_deg"] > factor * noise["normal_deg"] + 1e-9:
            return False
        if row.get("owner_boundary_p95_px", 0.0) > factor * noise.get("owner_boundary_px", 0.0) + 1e-9:
            return False
    return True
