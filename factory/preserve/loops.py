# factory/preserve/loops.py
"""Constrained-loop geometry: arc length, boundary rings, monotone matching."""
from __future__ import annotations

import numpy as np

from factory.preserve import mesh


def polyline_lengths(P) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def arclength_samples(P, n: int, closed: bool) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    if closed:
        P = np.vstack([P, P[:1]])
    L = polyline_lengths(P)
    targets = np.linspace(0.0, L[-1], n, endpoint=not closed)
    out = np.empty((n, 3))
    for k, t in enumerate(targets):
        i = int(np.clip(np.searchsorted(L, t, side="right") - 1, 0, len(P) - 2))
        seg = L[i + 1] - L[i]
        a = 0.0 if seg == 0 else (t - L[i]) / seg
        out[k] = P[i] * (1 - a) + P[i + 1] * a
    return out


def boundary_ring(F) -> list[np.ndarray]:
    edges = mesh.boundary_edges(F)
    if not len(edges):
        return []
    adj: dict[int, list[int]] = {}
    for u, v in edges.tolist():
        adj.setdefault(u, []).append(v); adj.setdefault(v, []).append(u)
    remaining = {tuple(sorted(e)) for e in edges.tolist()}
    rings = []
    while remaining:
        start = min(min(e) for e in remaining)
        chain, cur = [start], start
        while True:
            nxt = next((n for n in adj[cur] if tuple(sorted((cur, n))) in remaining), None)
            if nxt is None:
                break
            remaining.discard(tuple(sorted((cur, nxt))))
            if nxt == start:
                break
            chain.append(nxt); cur = nxt
        rings.append(np.array(chain, dtype=np.int64))
    return rings


def loop_params(ring_pts, loop_pts, closed: bool) -> np.ndarray:
    """Raw arc-length parameter of each ring point: where its closest point
    on the loop polyline lies. Not monotone; `match_ring_to_loop` is."""
    P = np.asarray(loop_pts, dtype=np.float64)
    if closed:
        P = np.vstack([P, P[:1]])
    L = polyline_lengths(P)
    R = np.asarray(ring_pts, dtype=np.float64)
    params = np.empty(len(R))
    for k, r in enumerate(R):
        best, bt = np.inf, 0.0
        for i in range(len(P) - 1):
            a, b = P[i], P[i + 1]
            ab = b - a
            t = 0.0 if ab @ ab == 0 else float(np.clip((r - a) @ ab / (ab @ ab), 0, 1))
            d = float(np.linalg.norm(a + t * ab - r))
            if d < best:
                best, bt = d, L[i] + t * (L[i + 1] - L[i])
        params[k] = bt
    return params


def match_ring_to_loop(ring_pts, loop_pts, closed: bool) -> np.ndarray:
    """Monotone arc-length parameters of ring points along the loop polyline."""
    params = loop_params(ring_pts, loop_pts, closed)
    mono = params.copy()
    for k in range(1, len(mono)):
        if mono[k] <= mono[k - 1]:
            mono[k] = mono[k - 1] + 1e-9
    return mono


def resample_count(loop_length_m: float, edge_m: float) -> int:
    return max(2, int(round(float(loop_length_m) / float(edge_m))))
