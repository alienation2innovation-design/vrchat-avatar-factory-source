"""Phase 4 atlas-cell degraders for the optimized_carrier control set (N33 eye-side swap, N34 texture-noise cheek patch).

Both take the source-frame `Env` of tools.relay_fidelity_carrier_control and return `f(p: Pack) -> Pack` exactly like `d_patch_blur`: they edit ONLY the baked base-colour atlas of an
already-built carrier pack (the triangle-pair atlas of factory.qa.face_carrier_bake: triangle t lives in cell t // 2, a k x k texel block at ((cell // cols) * k, (cell % cols) * k)).  Geometry, normals,
UVs, faces, every non-base map and every pixel outside the selected cells stay byte-identical.  They are reached through the lazy hooks DEGRADE_ENV["eye_swap"] / ["patch_noise"].
"""
from __future__ import annotations

import numpy as np

from factory.qa import face_fidelity as FF
from tools import relay_fidelity_featureweighted as FWB

NOISE_SEED = 20261010                      # N34: fixed seed of the Gaussian texture noise (numpy default_rng); the same pack always receives the same noise
MATCH_BLOCK = 256                          # rows per block of the brute-force nearest-mirror search (bounded memory; deterministic)


def _atlas(p):
    a = p.evidence["atlas"]
    return int(a["cell_texels"]), int(a["cols"])


def _block(cell, k, cols):
    y, x = (int(cell) // cols) * k, (int(cell) % cols) * k
    return np.s_[y:y + k, x:x + k]


def d_patch_noise(env, radius_mm, sigma):
    def f(p):
        """LOCAL texture negative (N34): zero-mean Gaussian noise of per-channel standard deviation `sigma` (a fraction of full scale) added to the baked base colour only in the atlas cells of the
        carrier triangles whose three vertices lie within radius_mm of the cheek point; colour channels only (alpha untouched), clipped to the valid range, seeded with NOISE_SEED.  Raises the local
        detail: the direction no blur can produce."""
        c, R = env.cheek(), radius_mm * 1e-3
        inside = (np.linalg.norm(p.mesh.P.astype(np.float64) - c, axis=1) <= R)[p.mesh.F].all(axis=1)
        if not inside.any():
            raise FF.FidelityRefused("no carrier triangle lies within the noise patch radius")
        k, cols = _atlas(p)
        cells = np.unique(np.nonzero(inside)[0] // 2)
        rng = np.random.default_rng(NOISE_SEED)
        for g in sorted(p.maps):                                            # fixed order: the noise drawn for each group does not depend on dict order
            m = p.maps[g]
            if "base" not in m:
                continue
            src = m["base"]
            if src.dtype != np.uint8:
                raise FF.FidelityRefused(f"the baked base colour of {g!r} is {src.dtype}, not uint8: noise scale undefined")
            nch = 3 if (src.ndim == 3 and src.shape[2] >= 3) else (1 if src.ndim == 2 else src.shape[2])
            a = src.copy()
            noise = rng.normal(0.0, sigma * 255.0, size=(len(cells), k, k, nch))
            for i, cell in enumerate(cells):
                blk = _block(cell, k, cols)
                if src.ndim == 2:
                    a[blk] = np.clip(np.rint(src[blk].astype(np.float64) + noise[i, ..., 0]), 0, 255).astype(np.uint8)
                else:
                    a[blk + (slice(0, nch),)] = np.clip(np.rint(src[blk + (slice(0, nch),)].astype(np.float64) + noise[i]), 0, 255).astype(np.uint8)
            m["base"] = a
        p.note = {"radius_mm": radius_mm, "sigma": sigma, "sigma_8bit": round(float(sigma * 255.0), 6), "seed": NOISE_SEED, "triangles": int(inside.sum()), "cells": int(len(cells))}
        return p
    return f


def _cell_centroids(P, F, cells):
    """Centroid of each cell = mean of the centroids of ALL triangles in the cell (2c and 2c+1 when it exists)."""
    tc = P[F].mean(axis=1)
    out = np.zeros((len(cells), 3))
    for i, c in enumerate(cells):
        t = [2 * int(c)] + ([2 * int(c) + 1] if 2 * int(c) + 1 < len(F) else [])
        out[i] = tc[t].mean(axis=0)
    return out


def _nearest(q, ref):
    """Index into ref of the nearest point for each row of q; ties go to the lowest index (ref is ordered by ascending cell index)."""
    out = np.empty(len(q), np.int64)
    for s in range(0, len(q), MATCH_BLOCK):
        d = ((q[s:s + MATCH_BLOCK, None, :] - ref[None, :, :]) ** 2).sum(axis=2)
        out[s:s + MATCH_BLOCK] = np.argmin(d, axis=1)                    # argmin returns the FIRST minimum: deterministic tie-break by cell index
    return out


def d_eye_swap(env, geom=None):
    def f(p):
        """LOCAL texture negative (N33): every LEFT eye-ring atlas cell receives the baked base colour of the nearest RIGHT eye-ring cell and vice versa.

        Eye ring: triangles whose three vertices lie within FWB.EYE_RING_RADIUS_MM of an eye centre (FWB.load_geometry); a cell belongs to a side when one of its triangles does (a cell claimed by
        both sides goes to the eye nearer its centroid).  Correspondence: the cell centroid is mirrored through the eye-midpoint plane x -> 2 * eye_mid_x - x and matched to the NEAREST cell centroid
        of the other ring (ties to the lowest cell index).  Carrier triangles are not mirror-symmetric, so this map is in general NOT a bijection (several cells may copy one source cell, some cells
        are copied by none) and the swap is an involution only where the correspondence is mutual; `correspondence_mutual_fraction` records how much of it is.  Both directions read the ORIGINAL
        atlas: a true exchange, not a cascade.  The copied texel block keeps its cell-local layout, so it is WRONG-SIDE CONTENT, not a geometric re-projection of the other eye.  Geometry, UVs,
        other cells and every non-base map are untouched; every group with a "base" map is edited."""
        G = geom if geom is not None else FWB.load_geometry(FWB.repo_root_of(__file__))
        P, F = p.mesh.P.astype(np.float64), np.asarray(p.mesh.F)
        R = FWB.EYE_RING_RADIUS_MM / 1000.0
        cl, cr = np.asarray(G["eyes"]["left"], np.float64), np.asarray(G["eyes"]["right"], np.float64)
        tri_l = (np.linalg.norm(P - cl, axis=1) <= R)[F].all(axis=1)
        tri_r = (np.linalg.norm(P - cr, axis=1) <= R)[F].all(axis=1)
        cand = np.unique(np.nonzero(tri_l | tri_r)[0] // 2)
        if len(cand) == 0:
            raise FF.FidelityRefused("no carrier triangle lies in either eye ring: eye-side swap not constructible")
        cen = _cell_centroids(P, F, cand)
        has_l = np.isin(cand, np.nonzero(tri_l)[0] // 2)
        has_r = np.isin(cand, np.nonzero(tri_r)[0] // 2)
        nearer_l = np.linalg.norm(cen - cl, axis=1) <= np.linalg.norm(cen - cr, axis=1)
        is_l = has_l & (~has_r | nearer_l)
        is_r = has_r & ~is_l
        cells_l, cells_r, cen_l, cen_r = cand[is_l], cand[is_r], cen[is_l], cen[is_r]
        if len(cells_l) == 0 or len(cells_r) == 0:
            raise FF.FidelityRefused(f"an eye ring has no atlas cells (left {len(cells_l)}, right {len(cells_r)}): eye-side swap not constructible")
        mx = float(G["eye_mid_x"])
        mir = lambda c: np.column_stack([2.0 * mx - c[:, 0], c[:, 1], c[:, 2]])
        l2r = _nearest(mir(cen_l), cen_r)                                    # left cell i takes right cell cells_r[l2r[i]]
        r2l = _nearest(mir(cen_r), cen_l)
        mutual = int((r2l[l2r] == np.arange(len(cells_l))).sum() + (l2r[r2l] == np.arange(len(cells_r))).sum())
        k, cols = _atlas(p)
        for g, m in p.maps.items():
            if "base" not in m:
                continue
            src = m["base"]
            a = src.copy()
            for i, cell in enumerate(cells_l):
                a[_block(cell, k, cols)] = src[_block(cells_r[l2r[i]], k, cols)]
            for j, cell in enumerate(cells_r):
                a[_block(cell, k, cols)] = src[_block(cells_l[r2l[j]], k, cols)]
            m["base"] = a
        p.note = {"eye_ring_radius_mm": FWB.EYE_RING_RADIUS_MM, "eye_mid_x_m": round(mx, 6), "left_triangles": int(tri_l.sum()), "right_triangles": int(tri_r.sum()),
                  "left_cells": int(len(cells_l)), "right_cells": int(len(cells_r)), "cells_exchanged": int(len(cells_l) + len(cells_r)),
                  "distinct_right_sources": int(len(np.unique(l2r))), "distinct_left_sources": int(len(np.unique(r2l))),
                  "correspondence_mutual_fraction": round(mutual / float(len(cells_l) + len(cells_r)), 6), "content": "wrong-side cell content (cell-local layout kept), not a re-projection"}
        return p
    return f
