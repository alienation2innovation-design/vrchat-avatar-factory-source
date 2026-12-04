"""S7 gates on a decimated body vs the full-resolution candidate (it is the 'source' for the C7 gates now): watertight + manifold, chamfer p90/p95/max both ways, silhouette p95 over three axes, UV validity.
    python -m tools.phase.s7_measure <full.npz> <lod.npz> <out.json>"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from tools.phase.surface_distance import MeshDistance


def edges_report(F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())


def dense(V, F, rng, k=3):
    b = rng.dirichlet([1, 1, 1], size=(len(F), k))
    return np.einsum("nkj,njd->nkd", b, V[F]).reshape(-1, 3)


def silhouette_p95(Vh, Fh, Vl, Fl, axis, rng, res=0.001):
    """Symmetric boundary distance (p95, mm) between the two silhouettes along `axis`, rasterised at 1 mm: every triangle is filled (barycentric grid), then holes are filled."""
    from scipy import ndimage
    ax = [a for a in range(3) if a != axis]
    lo = np.array([Vh[:, ax[0]].min(), Vh[:, ax[1]].min()]) - 0.01
    shape = (int(np.ceil((np.ptp(Vh[:, ax[0]]) + 0.02) / res)) + 2, int(np.ceil((np.ptp(Vh[:, ax[1]]) + 0.02) / res)) + 2)

    def mask(V, F):
        m = np.zeros(shape, bool)
        P2 = (V[:, ax] - lo) / res
        for chunk in np.array_split(np.arange(len(F)), max(1, len(F) // 20000)):
            A, B, C = P2[F[chunk, 0]], P2[F[chunk, 1]], P2[F[chunk, 2]]
            n = int(np.ceil(np.max(np.linalg.norm(B - A, axis=1) + np.linalg.norm(C - A, axis=1)))) + 2
            n = min(n, 60)
            for u in np.linspace(0, 1, n):
                for v in np.linspace(0, 1 - u, max(2, int(n * (1 - u)) + 1)):
                    Q = A + (B - A) * u + (C - A) * v
                    ix = np.clip(Q.astype(int), 0, np.array(shape) - 1)
                    m[ix[:, 0], ix[:, 1]] = True
        return ndimage.binary_fill_holes(ndimage.binary_closing(m, iterations=1))
    a, b = mask(Vh, Fh), mask(Vl, Fl)
    ea, eb = a & ~ndimage.binary_erosion(a), b & ~ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~ea) * res
    db = ndimage.distance_transform_edt(~eb) * res
    d = np.concatenate([db[ea], da[eb]])
    return float(np.percentile(d, 95) * 1000)


def uv_identity(z, l):
    """Every LOD corner (source vertex, uv) must be a corner of the full-resolution mesh: a decimator that confused seam duplicates smears the texture."""
    F, FUV = z["F"], z["FUV"]
    have = set(zip(F.reshape(-1).tolist(), map(tuple, np.round(FUV.reshape(-1, 2), 6).tolist())))
    sv = l["source_vertex"][l["F"]].reshape(-1)
    luv = np.round(l["FUV"].reshape(-1, 2), 6)
    bad = sum(1 for v, uv in zip(sv.tolist(), map(tuple, luv.tolist())) if (v, uv) not in have)
    return int(bad)


def uv_island_mixing(l, factor=4.0):
    """Faces whose UV edge length per metre of 3D edge is > `factor` x the median: a face that spans two UV islands (decimator confused seam duplicates) has a huge UV edge for a short 3D edge."""
    V, F, FUV = l["V"].astype(float), l["F"], l["FUV"]
    e3 = np.maximum(np.linalg.norm(V[F][:, [0, 1, 2]] - V[F][:, [1, 2, 0]], axis=2), 1e-9)
    eu = np.linalg.norm(FUV[:, [0, 1, 2]] - FUV[:, [1, 2, 0]], axis=2)
    ratio = (eu / e3).max(axis=1)
    return int((ratio > factor * np.median(ratio)).sum())


def main(full, lod, out):
    z, l = np.load(full), np.load(lod)
    Vh, Fh, Vl, Fl = z["V"].astype(float), z["F"], l["V"].astype(float), l["F"]
    rng = np.random.default_rng(0)
    Dh, Dl = dense(Vh, Fh, rng, 2), dense(Vl, Fl, rng, 4)
    d1 = MeshDistance(Vh, Fh, per_face=3).distance(Dl)          # low-res samples to the full-resolution SURFACE (exact point-triangle distance)
    d2 = MeshDistance(Vl, Fl, per_face=12).distance(Dh)         # full-resolution samples to the low-res SURFACE
    ob, nm = edges_report(Fl)
    uv = l["FUV"].reshape(-1, 2)
    r = {"triangles_full": int(len(Fh)), "triangles_lod": int(len(Fl)), "open_edges": ob, "non_manifold_edges": nm, "uv_in_unit_square": bool(((uv >= 0) & (uv <= 1)).all()), "uv_corners_not_in_source": uv_identity(z, l), "uv_island_mixing_faces": uv_island_mixing(l),
         "chamfer_low_to_high_mm": {"p90": round(float(np.percentile(d1, 90) * 1000), 3), "p95": round(float(np.percentile(d1, 95) * 1000), 3), "max": round(float(d1.max() * 1000), 3)},
         "chamfer_high_to_low_mm": {"p90": round(float(np.percentile(d2, 90) * 1000), 3), "p95": round(float(np.percentile(d2, 95) * 1000), 3), "max": round(float(d2.max() * 1000), 3)},
         "silhouette_p95_mm": {a: round(silhouette_p95(Vh, Fh, Vl, Fl, i, rng), 3) for i, a in enumerate(("x", "y", "z"))},
         "frozen_gate_limits": {"chamfer_p90_mm": 0.55, "silhouette_p95_mm": 2.0, "open": 0, "non_manifold": 0}}
    r["pass"] = bool(ob == 0 and nm == 0 and r["uv_corners_not_in_source"] == 0 and r["uv_island_mixing_faces"] == 0 and r["chamfer_low_to_high_mm"]["p90"] <= 0.55 and r["chamfer_high_to_low_mm"]["p90"] <= 0.55 and max(r["silhouette_p95_mm"].values()) <= 2.0)
    json.dump(r, open(out, "w"), indent=1)
    print(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    main(*sys.argv[1:4])
