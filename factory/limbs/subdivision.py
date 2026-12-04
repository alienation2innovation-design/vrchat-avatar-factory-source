"""What a subdivision must transfer, and how the transfer is proved.

A one-cut edge subdivision adds a vertex on every cut edge (and, for a
quad with all four edges cut, one at its centre). Every per-vertex
attribute of a new vertex -- its coordinates, each shape key's offset
from the Basis, its deform weights -- and every per-corner attribute of a
new face -- its UVs -- is DEFINED here as the mean of the parents'
values, so the host's own interpolation can be checked against a stated
rule instead of trusted. Nothing here reads a mesh; the driver hands in
arrays and parent lists and records what comes back.

  * `parent_mean`           -- the expected value rows of new vertices
                               from their parents' rows (index-aligned
                               with the original count).
  * `max_abs_error`         -- the proof figure: the largest deviation of
                               what the host produced from the rule.
  * `normalised_weight_mean`-- the weight table of a new vertex: mean of
                               its parents' tables, then normalised to
                               sum 1 (an empty union stays empty).
  * `point_in_polygon`      -- even-odd test with an edge tolerance, for
                               the UV transfer proof: each new face's UV
                               centroid must lie inside its parent face's
                               UV polygon.
  * `centroid_inside_parent`-- that proof for one child polygon.
"""
from __future__ import annotations

import numpy as np


class SubdivisionError(ValueError):
    """The transfer cannot be stated for these inputs; nothing is guessed."""


def parent_mean(values, parents) -> np.ndarray:
    """Row i of the result is the mean of `values[p]` over `parents[i]`.

    `values` is (n, k) over the ORIGINAL vertices; `parents` a sequence
    of index tuples, one per new vertex, every index < n. An empty
    parent tuple is refused: a vertex with no parents has no rule.
    """
    V = np.asarray(values, dtype=np.float64)
    if V.ndim == 1:
        V = V[:, None]
    n = len(V)
    out = np.empty((len(parents), V.shape[1]), dtype=np.float64)
    for i, ps in enumerate(parents):
        idx = np.asarray(tuple(ps), dtype=np.int64)
        if idx.size == 0:
            raise SubdivisionError(f"new vertex {i} has no parents")
        if (idx < 0).any() or (idx >= n).any():
            raise SubdivisionError(f"new vertex {i} names a parent outside 0..{n - 1}: {ps}")
        out[i] = V[idx].mean(axis=0)
    return out


def max_abs_error(actual, expected) -> float:
    A = np.asarray(actual, dtype=np.float64)
    E = np.asarray(expected, dtype=np.float64)
    if A.shape != E.shape:
        raise SubdivisionError(f"actual {A.shape} and expected {E.shape} differ in shape")
    if A.size == 0:
        return 0.0
    return float(np.abs(A - E).max())


def normalised_weight_mean(parent_weights) -> dict:
    """Mean of the parents' `{group: weight}` tables, normalised to sum 1.

    A group absent from a parent counts as 0 there. The mean of
    normalised tables is already normalised; the normalisation matters
    only when a parent's table did not sum to 1, and the caller records
    that case. All-zero (or empty) tables give an empty table.
    """
    tables = [dict(t) for t in parent_weights]
    if not tables:
        raise SubdivisionError("no parent weight tables")
    groups = sorted({g for t in tables for g in t})
    acc = {g: sum(float(t.get(g, 0.0)) for t in tables) / len(tables) for g in groups}
    acc = {g: w for g, w in acc.items() if w > 0.0}
    total = sum(acc.values())
    if total <= 0.0:
        return {}
    return {g: w / total for g, w in acc.items()}


def polygon_centroid(polygon) -> np.ndarray:
    P = np.asarray(polygon, dtype=np.float64)
    if P.ndim != 2 or len(P) < 3:
        raise SubdivisionError("a polygon needs at least three corners")
    return P.mean(axis=0)


def point_in_polygon(point, polygon, tol: float = 0.0) -> bool:
    """Even-odd test in 2-D; a point within `tol` of an edge counts as
    inside, so a centroid that lies ON a parent edge (a degenerate but
    legitimate child) is not reported as outside."""
    p = np.asarray(point, dtype=np.float64)
    P = np.asarray(polygon, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 2 or len(P) < 3:
        raise SubdivisionError("polygon must be (m >= 3, 2)")
    n = len(P)
    inside = False
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        # distance to the segment
        ab = b - a
        L2 = float(ab @ ab)
        t = 0.0 if L2 == 0.0 else float(np.clip(((p - a) @ ab) / L2, 0.0, 1.0))
        if np.linalg.norm(p - (a + t * ab)) <= tol:
            return True
        if (a[1] > p[1]) != (b[1] > p[1]):
            x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if p[0] < x:
                inside = not inside
    return inside


def centroid_inside_parent(child_polygon, parent_polygon, tol: float = 0.0) -> bool:
    return point_in_polygon(polygon_centroid(child_polygon), parent_polygon, tol)
