"""CARRIER_SOURCE_FIDELITY acceptance checks for the Phase 5 successor carrier (host only: numpy + scipy; no Blender, no rendering).

They exist because Phase 4's numbers never saw what Codex saw in the matched views (captures 001, 002, 050, 051, 054, 055, 064, 065 of preview pv-ca2d1de1acd1): geometry shards outside both outer canthi,
cheek and ear fragments, a broken neck / collar boundary (a gap or spike) and corrupted shoulder / jacket texture patches.  The depth-capture residual excluded layer edges and residual cliffs, which
is exactly where a spike lives; these checks look at the SURFACE in 3D with no exclusion.

All limits are declared as constants BEFORE any carrier is measured with them (see PHASE5-AMENDMENT-2).  A numeric pass can never clear a visible shard, gap, spike or corrupted texture: the matched-view
inspection is a separate, human obligation.

  S1  surface deviation   every face of the carrier in SCOPE is sampled (centroid + 3 edge midpoints); the distance of each sample to the nearest point of the approved source surface.  A face that
                          bridges a gap or stands off the surface is off the source by millimetres even when all its vertices lie on it.
  S2  sliver / spike      faces whose shape quality q = 4 sqrt(3) A / (a^2 + b^2 + c^2) is below SLIVER_Q AND that stand off the source surface by more than SLIVER_DEV_MM; plus the change in the number
                          of welded components against the source (a disconnected shard).
  S3  neck / collar       in boxes around the collar boundary of both sides: boundary edges (a gap), non-manifold edges and fold-back edges (adjacent faces turned more than FOLD_DEG against each other,
                          a spike) of the carrier in excess of the source's own count in the same box, plus the S1 deviation inside the box.
  S4  bake corruption     area-weighted surface samples of the carrier in SCOPE compare the carrier's baked base colour with the source colour at the matched source point; samples worse than
                          face_appearance.BAD_ERR are binned into BIN_MM cells; a connected patch of bad cells of at least PATCH_MM2 is corruption."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TOOL_NAME = "face_carrier_defects"
TOOL_VERSION = "1"

SCOPE_LO = np.array([-0.20, 0.50, -0.15])        # glTF metres: head, neck and the top of the shoulders / jacket (the frozen face cameras and their margins)
SCOPE_HI = np.array([0.20, 1.00, 0.15])
COLLAR_CENTRES = ((0.061, 0.660, -0.025), (-0.061, 0.660, -0.025))     # the measured 1.24 mm region (right side) and its mirror, glTF metres
COLLAR_HALF_M = 0.035
DEV_TAU_MM = 1.0                                 # S1: no face of the carrier may stand off the source surface by more than this
SLIVER_Q = 0.05                                  # S2
SLIVER_DEV_MM = 0.5
FOLD_DEG = 150.0                                 # S3
BIN_MM = 2.0                                     # S4
BIN_BAD_FRACTION = 0.5
BIN_MIN_SAMPLES = 3
PATCH_MM2 = 25.0
WELD_TOL_M = 2e-6

LIMITS = {                                        # a value above its limit is a violation
    "deviation_max_mm": DEV_TAU_MM,
    "faces_over_tau": 0,
    "sliver_off_surface_faces": 0,
    "components_added": 0,
    "neck_new_boundary_edges": 0,
    "neck_new_nonmanifold_edges": 0,
    "neck_new_fold_edges": 0,
    "neck_deviation_max_mm": DEV_TAU_MM,
    "bake_bad_patches": 0,
}


def declaration() -> dict:
    return {"tool": f"{TOOL_NAME}/{TOOL_VERSION}", "scope_lo": SCOPE_LO.tolist(), "scope_hi": SCOPE_HI.tolist(), "collar_centres": [list(c) for c in COLLAR_CENTRES], "collar_half_m": COLLAR_HALF_M,
            "dev_tau_mm": DEV_TAU_MM, "sliver_q": SLIVER_Q, "sliver_dev_mm": SLIVER_DEV_MM, "fold_deg": FOLD_DEG, "bin_mm": BIN_MM, "bin_bad_fraction": BIN_BAD_FRACTION,
            "bin_min_samples": BIN_MIN_SAMPLES, "patch_mm2": PATCH_MM2, "weld_tol_m": WELD_TOL_M, "limits": dict(LIMITS)}


# ---------------------------------------------------------------- mesh helpers
def weld(P, F, tol=WELD_TOL_M):
    key = np.round(np.asarray(P, np.float64) / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    return inv, F if F is None else inv[np.asarray(F)]


def shape_quality(P, F):
    a, b, c = (np.asarray(P, np.float64)[F[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    l2 = ((b - a) ** 2).sum(1) + ((c - b) ** 2).sum(1) + ((a - c) ** 2).sum(1)
    return 4.0 * math.sqrt(3.0) * area / np.maximum(l2, 1e-30)


def components(P, F) -> int:
    inv, Fw = weld(P, F)
    n = int(inv.max()) + 1
    r = np.concatenate([Fw[:, 0], Fw[:, 1], Fw[:, 2]])
    c = np.concatenate([Fw[:, 1], Fw[:, 2], Fw[:, 0]])
    k, _ = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)), directed=False)
    return int(k)


def in_box(X, lo, hi):
    return ((X >= lo) & (X <= hi)).all(axis=1)


def face_samples(P, F):
    """Centroid and the three edge midpoints of every face: (n_faces * 4, 3) and the owning face index."""
    P = np.asarray(P, np.float64)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    pts = np.concatenate([(a + b + c) / 3.0, (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0])
    return pts, np.tile(np.arange(len(F)), 4)


def surface_deviation_mm(surface, P, F, face_ids, *, max_distance=0.05, chunk=120_000) -> np.ndarray:
    """Per listed face, the largest distance (mm) of its samples to the nearest source surface point.  A sample with no source surface within max_distance reads max_distance."""
    pts, owner = face_samples(P, F[face_ids])
    d = surface.query(pts, None, max_distance=max_distance, facing_min=-2.0, chunk=chunk)["dist"]
    d = np.where(np.isfinite(d), d, max_distance)
    out = np.zeros(len(face_ids))
    np.maximum.at(out, owner, d)
    return out * 1e3


def edge_table(P, F):
    """Welded undirected edges with their incident faces: (edge keys sorted (m,2), count per edge, first face, second face (-1 if none), midpoints)."""
    inv, Fw = weld(P, F)
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    owner = np.tile(np.arange(len(F)), 3)
    e = np.sort(e, axis=1)
    keep = e[:, 0] != e[:, 1]
    e, owner = e[keep], owner[keep]
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, owner = e[order], owner[order]
    new = np.concatenate([[True], (e[1:] != e[:-1]).any(axis=1)])
    gid = np.cumsum(new) - 1
    cnt = np.bincount(gid)
    first = np.full(gid.max() + 1, -1)
    second = np.full(gid.max() + 1, -1)
    idx = np.arange(len(e))
    start = idx[new]
    first[:] = owner[start]
    has2 = cnt >= 2
    second[has2] = owner[start[has2] + 1]
    Pw = np.zeros((int(inv.max()) + 1, 3))
    Pw[inv] = np.asarray(P, np.float64)
    mid = 0.5 * (Pw[e[start, 0]] + Pw[e[start, 1]])
    return e[start], cnt, first, second, mid


def face_normals(P, F):
    P = np.asarray(P, np.float64)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


def collar_edge_counts(P, F, centres=COLLAR_CENTRES, half=COLLAR_HALF_M) -> dict:
    """Boundary / non-manifold / fold-back edge counts of a mesh whose edge MIDPOINT lies in any collar box (computed on the whole welded mesh, so the box border creates no artificial boundary)."""
    _, cnt, first, second, mid = edge_table(P, F)
    box = np.zeros(len(cnt), bool)
    for c in centres:
        box |= in_box(mid, np.asarray(c) - half, np.asarray(c) + half)
    fn = face_normals(P, F)
    two = (cnt == 2) & box
    dot = np.clip((fn[first[two]] * fn[second[two]]).sum(1), -1.0, 1.0)
    return {"boundary_edges": int(((cnt == 1) & box).sum()), "nonmanifold_edges": int(((cnt > 2) & box).sum()), "fold_edges": int((np.degrees(np.arccos(dot)) > FOLD_DEG).sum()), "edges_in_box": int(box.sum())}


# ---------------------------------------------------------------- the checks
def geometry_report(surface, P, F, source_P, source_F) -> dict:
    """S1 + S2 + S3 for one carrier (arrays) against the source (arrays); `surface` is the source's face_carrier_bake.SourceSurface."""
    P, F = np.asarray(P, np.float64), np.asarray(F, np.int64)
    scope_faces = np.nonzero(in_box(P, SCOPE_LO, SCOPE_HI)[F].all(axis=1))[0]
    dev = surface_deviation_mm(surface, P, F, scope_faces)
    q = shape_quality(P, F[scope_faces])
    off = dev > DEV_TAU_MM
    sliver = (q < SLIVER_Q) & (dev > SLIVER_DEV_MM)
    cc, sc = components(P, F), components(source_P, source_F)
    ce, se = collar_edge_counts(P, F), collar_edge_counts(source_P, source_F)
    collar_faces = np.zeros(len(F), bool)
    cen = P[F].mean(axis=1)
    for c in COLLAR_CENTRES:
        collar_faces |= in_box(cen, np.asarray(c) - COLLAR_HALF_M, np.asarray(c) + COLLAR_HALF_M)
    dev_full = np.zeros(len(F))
    dev_full[scope_faces] = dev
    keys = {"deviation_max_mm": float(dev.max()) if len(dev) else 0.0, "faces_over_tau": int(off.sum()), "sliver_off_surface_faces": int(sliver.sum()), "components_added": max(0, cc - sc),
            "neck_new_boundary_edges": max(0, ce["boundary_edges"] - se["boundary_edges"]), "neck_new_nonmanifold_edges": max(0, ce["nonmanifold_edges"] - se["nonmanifold_edges"]),
            "neck_new_fold_edges": max(0, ce["fold_edges"] - se["fold_edges"]), "neck_deviation_max_mm": float(dev_full[collar_faces].max()) if collar_faces.any() else 0.0}
    where = {"faces_over_tau": cen[scope_faces[off]].tolist(), "sliver_off_surface_faces": cen[scope_faces[sliver]].tolist()}
    return {"keys": keys, "counts": {"scope_faces": int(len(scope_faces)), "components": {"carrier": cc, "source": sc}, "collar_edges": {"carrier": ce, "source": se},
                                      "slivers_q_lt_0p05_in_scope": int((q < SLIVER_Q).sum())}, "where": where}


def bake_patches(per_sample_positions, bad) -> dict:
    """S4 core: bin the samples into BIN_MM cells, keep cells whose bad fraction reaches BIN_BAD_FRACTION (with enough samples), label 26-connected groups and report those of at least PATCH_MM2."""
    pos = np.asarray(per_sample_positions, np.float64)
    bad = np.asarray(bad, bool)
    if not len(pos):
        return {"bake_bad_patches": 0, "patches": []}
    cell = BIN_MM * 1e-3
    ijk = np.floor((pos - pos.min(axis=0)) / cell).astype(np.int64)
    shape = tuple(int(v) + 3 for v in ijk.max(axis=0))
    flat = np.ravel_multi_index((ijk[:, 0] + 1, ijk[:, 1] + 1, ijk[:, 2] + 1), shape)
    n = np.bincount(flat, minlength=int(np.prod(shape))).reshape(shape)
    nb = np.bincount(flat, weights=bad.astype(float), minlength=int(np.prod(shape))).reshape(shape)
    hot = (n >= BIN_MIN_SAMPLES) & (nb >= BIN_BAD_FRACTION * np.maximum(n, 1))
    lab, k = ndimage.label(hot, structure=np.ones((3, 3, 3), bool))
    patches = []
    for i in range(1, k + 1):
        cells = np.argwhere(lab == i)
        area = len(cells) * BIN_MM ** 2
        if area >= PATCH_MM2:
            centre = pos.min(axis=0) + (cells.mean(axis=0) - 1 + 0.5) * cell
            patches.append({"area_mm2": float(area), "centre": [round(float(v), 4) for v in centre]})
    return {"bake_bad_patches": len(patches), "patches": patches}


def violated(keys: dict) -> list:
    return sorted(k for k, lim in LIMITS.items() if k in keys and not (keys[k] <= lim))
