"""Resolution-independent surface roughness (shared, garment-agnostic): area-weighted surface samples inside a spherical region (one per mm^2) and, for each sample, the distance to the best-fit plane of the samples within `rho` of it.  A fold of
2-10 mm reads as a deviation of that size at rho 10 mm, vertex-to-vertex crumpling as one at rho 3 mm; a smooth billow reads as its small sag.  Inputs are plain (V, F) arrays in any pose; the region (centre, radius) is the caller's."""
import numpy as np
from scipy.spatial import cKDTree

RHO = 0.010


def samples(V, F, centre, radius, density_per_m2=1.0e6, rng=None):
    rng = rng or np.random.default_rng(3)
    tri = V[F]
    c = tri.mean(1)
    near = np.flatnonzero(np.linalg.norm(c - np.asarray(centre), axis=1) < radius + 0.02)
    if not len(near):
        return np.zeros((0, 3))
    t = tri[near]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    n = np.maximum(1, rng.poisson(area * density_per_m2))
    idx = np.repeat(np.arange(len(near)), n)
    b = rng.dirichlet([1, 1, 1], size=len(idx))
    P = np.einsum("nj,njd->nd", b, t[idx])
    return P[np.linalg.norm(P - np.asarray(centre), axis=1) < radius]


def deviation_mm(P, k=80, rho=None):
    RHO_ = RHO if rho is None else rho
    if len(P) < 50:
        return np.zeros(0)
    tree = cKDTree(P)
    d, nb = tree.query(P, k=min(k, len(P)))
    nbp = P[nb]
    mu = nbp.mean(1, keepdims=True)
    q = nbp - mu
    # plane through the neighbours inside RHO only (mask the rest)
    w = (d <= RHO_).astype(float)[..., None]
    mu = (nbp * w).sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1)
    q = (nbp - mu) * w
    cov = np.einsum("nki,nkj->nij", q, q)
    ev, evec = np.linalg.eigh(cov)
    nrm = evec[:, :, 0]
    return np.abs(((P - mu[:, 0]) * nrm).sum(1)) * 1000.0


def stat(P):
    d = deviation_mm(P)
    if not len(d):
        return None
    f = deviation_mm(P, k=40, rho=0.003)
    return {"samples": int(len(d)), "p50": round(float(np.percentile(d, 50)), 3), "p95": round(float(np.percentile(d, 95)), 3), "p99": round(float(np.percentile(d, 99)), 3), "rms": round(float(np.sqrt((d ** 2).mean())), 3),
            "fine3mm_p95": round(float(np.percentile(f, 95)), 3), "fine3mm_rms": round(float(np.sqrt((f ** 2).mean())), 3)}
