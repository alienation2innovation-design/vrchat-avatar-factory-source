"""Seam twins of one garment piece: two vertices that are ONE point of the cloth at rest (same place, same skin weights), split so each side can carry its own
texture coordinate (avatar-agnostic; numpy only, importable from Blender's Python).

Found on Lord Z's trousers, 2026-11-26 (z4z, and unchanged since z4m): 75 inseam twins.
  * each twin got its OWN fitted corrective delta, so in a knee or hip bend the two copies of one point parted by up to 16 mm: the seam opened;
  * the copy made for the far side of the texture wrap was placed one tile from its twin where the wrap is six tiles wide, so the 152 triangles beside the seam
    drew the whole texture squeezed into a strip (a band of nested gold lines along the inner leg, seen whenever a leg is raised).

    twins(basis, W, mask)                      pairs (a, b) of the piece that coincide at rest and carry the same weights; groups of three or more are not pairs
    close_keys(pairs, keys)                    every key: both twins take the MEAN of their two deltas (no side is preferred); returns new deltas and what moved
    unwrap(pairs, loop_vert, loop_uv, polys)   per twin vertex, the whole-tile shift that puts its corner next to the other corners of the faces it is in

A whole-tile shift does not change which texel a repeating texture shows at that corner; it changes only the interpolation across the face.  Nothing here moves a
vertex at rest, changes a weight, or touches a face that holds no twin."""
from __future__ import annotations

import numpy as np


def twins(basis, W, mask, tol=1e-6, wtol=1e-4):
    """[(a, b)] with a < b, and the groups that were NOT taken: {"larger_groups": n, "different_weights": n}."""
    basis = np.asarray(basis, float)
    W = np.asarray(W, float)
    idx = np.flatnonzero(np.asarray(mask, bool))
    cells = {}
    for i in idx:
        cells.setdefault(tuple(np.round(basis[i] / tol).astype(np.int64)), []).append(int(i))
    pairs, skipped = [], {"larger_groups": 0, "different_weights": 0}
    for g in cells.values():
        if len(g) < 2:
            continue
        if len(g) > 2:
            skipped["larger_groups"] += 1
            continue
        a, b = sorted(g)
        if np.abs(W[a] - W[b]).max() > wtol:
            skipped["different_weights"] += 1                       # two layers that happen to touch are not one point of the cloth
            continue
        pairs.append((a, b))
    return sorted(pairs), skipped


def close_keys(pairs, keys, tol=1e-7):
    """keys: {name: (N, 3) DELTAS from the basis}.  Returns ({name: new deltas} for the keys that changed only, {name: {"pairs": n, "max_gap_mm": before}})."""
    if not pairs:
        return {}, {}
    A = np.array([p[0] for p in pairs])
    B = np.array([p[1] for p in pairs])
    out, rep = {}, {}
    for name, D in keys.items():
        D = np.asarray(D, float)
        gap = np.linalg.norm(D[A] - D[B], axis=1)
        m = gap > tol
        if not m.any():
            continue
        X = D.copy()
        mean = 0.5 * (D[A[m]] + D[B[m]])
        X[A[m]] = mean
        X[B[m]] = mean
        out[name] = X
        rep[name] = {"pairs": int(m.sum()), "max_gap_mm": round(float(gap.max()) * 1000.0, 3)}
    return out, rep


def unwrap(pairs, loop_vert, loop_uv, polys, jump=2.0):
    """loop_vert (L,) vertex of each face corner; loop_uv (L, 2); polys [(start, count)].  A face is WRAPPED on an axis when its corners span more than `jump`
    tiles there.  In a wrapped face that holds twin corners and other corners, each twin corner wants the whole-tile shift that brings it nearest the mean of the
    other corners.  One shift per twin vertex and axis (the most wanted); returns (new loop_uv, report).  Wrapped faces that hold no twin are counted and left."""
    loop_vert = np.asarray(loop_vert, np.int64)
    uv = np.asarray(loop_uv, float).copy()
    tw = set(int(v) for p in pairs for v in p)
    want = {}                                                           # (vertex, axis) -> {shift: votes}
    wrapped = no_twin = 0
    faces = []
    for s, c in polys:
        L = np.arange(s, s + c)
        is_tw = np.array([int(loop_vert[l]) in tw for l in L])
        for ax in (0, 1):
            x = uv[L, ax]
            if x.max() - x.min() <= jump:
                continue
            wrapped += 1
            if not is_tw.any() or is_tw.all():
                no_twin += 1
                continue
            ref = x[~is_tw].mean()
            for l in L[is_tw]:
                k = int(round(ref - uv[l, ax]))
                if k:
                    d = want.setdefault((int(loop_vert[l]), ax), {})
                    d[k] = d.get(k, 0) + 1
            faces.append((s, c, ax))
    # ONE shift per axis for the whole seam: the wrap is a property of the unwrap, not of a face.  Faces vote; near a crotch or a dart the local mean can be a tile
    # off (seen: one vertex of 75 voted 4 where the wrap is 5), and a vertex shifted differently from its neighbours stretches the faces between them instead.
    votes = {}
    for (v_, ax), d in want.items():
        for k, n_ in d.items():
            votes.setdefault(ax, {})
            votes[ax][k] = votes[ax].get(k, 0) + n_
    seam = {ax: max(d.items(), key=lambda kv: (kv[1], -abs(kv[0])))[0] for ax, d in votes.items()}
    shift = {key: seam[key[1]] for key in want}
    split = sum(1 for (v_, ax), d in want.items() if set(d) != {seam[ax]})
    moved = 0
    for l, v in enumerate(loop_vert):
        for ax in (0, 1):
            k = shift.get((int(v), ax))
            if k:
                uv[l, ax] += k
                moved += 1
    still = 0
    for s, c in polys:
        x = uv[s:s + c]
        if ((x.max(0) - x.min(0)) > jump).any():
            still += 1
    return uv, {"wrapped_faces": wrapped, "wrapped_faces_without_a_twin_left_alone": no_twin, "twin_vertices_shifted": len({k[0] for k in shift}), "corners_shifted": moved,
                "shift_per_axis": {("u", "v")[ax]: int(k) for ax, k in sorted(seam.items())}, "votes": {("u", "v")[ax]: {str(k): n_ for k, n_ in sorted(d.items())} for ax, d in sorted(votes.items())},
                "vertices_outvoted": split, "faces_still_wrapped": still}
