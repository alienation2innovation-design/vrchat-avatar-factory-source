"""Piece-level helpers for a merged garment mesh (avatar-agnostic; numpy only, importable from Blender's Python).

    orientation_scores(V, F)               area fraction of a piece's faces that point away from the piece's own area-weighted centroid (1 = outward, 0 = inside-out, about 0.5 = ambiguous: flat panels, thin slabs)
    pieces_to_flip(scores, below, forced)  the conservative rule: only pieces whose score is below `below` (default 0.25), plus any forced by name; ambiguous pieces are never flipped automatically
    piece_ranges(counts)                   [(start, end)] vertex ranges from the per-piece vertex counts in merge order
    collapse_targets(V, ranges)            the shape-key positions that collapse each range to its own centroid (zero-area faces: one weight hides the piece with no extra mesh or draw call)
    piece_mask(basis, key_co, tol)         the vertices a piece's own Toggle key moves: piece ownership read from the mesh, never from vertex numbers
    ride_host(basis, piece, host, W, D)    skin weights and corrective displacement for a piece that rides a host piece's surface (see garment_attach.py)
    joint_collapse(V, W, mask, heads)      hide targets that move each masked vertex to the head of its dominant bone: it then moves WITH that bone and stays inside the body
    unintended_moves(before, after, mask)  the largest change of any vertex OUTSIDE the piece, per shape key (0 = nothing else moved)

The product's own inputs are the piece list, the merge order and the toggle -> pieces mapping (contracts/components/<product>/ship-toggles.json); nothing here names an avatar."""
from __future__ import annotations

import numpy as np


def orientation_scores(V, F):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    tri = V[F]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(n, axis=1) / 2.0
    ctr = tri.mean(1)
    tot = max(float(area.sum()), 1e-12)
    cen = (ctr * area[:, None]).sum(0) / tot
    out = ((n * (ctr - cen)).sum(1) > 0)
    return float(area[out].sum() / tot)


def pieces_to_flip(scores, below=0.25, forced=()):
    return sorted({n for n, s in scores.items() if s < below} | set(forced))


def piece_ranges(counts):
    out, a = [], 0
    for c in counts:
        out.append((a, a + int(c)))
        a += int(c)
    return out


def collapse_targets(V, ranges):
    """Rest positions with every listed (start, end) range collapsed onto that range's own centroid."""
    X = np.asarray(V, float).copy()
    for a, b in ranges:
        if b > a:
            X[a:b] = X[a:b].mean(axis=0)
    return X


def piece_mask(basis, key_co, tol=1e-7):
    return np.linalg.norm(np.asarray(key_co, float) - np.asarray(basis, float), axis=1) > tol


def ride_host(basis, piece, host, host_weights, host_disp, k=12, soft=0.004, max_influences=4):
    """A piece that rides a host: for each piece vertex the k nearest host vertices at rest, inverse-square weighted with a soft floor.

    basis (N,3); piece / host boolean masks (N,); host_weights (N,G) skin weights; host_disp {key: (N,3)} each corrective's displacement.
    Returns (idx, wt, W_piece, {key: (P,3)}) with idx the host vertices used, W_piece the blended weights kept to `max_influences` and renormalised, and the displacement each key gives the piece."""
    basis = np.asarray(basis, float)
    P, H = np.flatnonzero(piece), np.flatnonzero(host)
    if len(P) == 0 or len(H) < k:
        raise ValueError("piece or host is too small")
    if (np.asarray(piece) & np.asarray(host)).any():
        raise ValueError("the piece and the host share vertices")
    idx = np.zeros((len(P), k), np.int64)
    wt = np.zeros((len(P), k), np.float64)
    for a in range(0, len(P), 256):
        d = np.linalg.norm(basis[P[a:a + 256], None, :] - basis[None, H, :], axis=2)
        j = np.argpartition(d, k - 1, axis=1)[:, :k]
        idx[a:a + 256] = H[j]
        wt[a:a + 256] = 1.0 / (np.take_along_axis(d, j, axis=1) + soft) ** 2
    wt /= wt.sum(1, keepdims=True)
    W = (np.asarray(host_weights, float)[idx] * wt[..., None]).sum(1)
    for r in range(W.shape[0]):
        m = np.zeros(W.shape[1], bool); m[np.argsort(-W[r])[:max_influences]] = True
        W[r, ~m] = 0.0
        W[r] /= W[r].sum()
    disp = {name: (np.asarray(d, float)[idx] * wt[..., None]).sum(1) for name, d in host_disp.items()}
    return idx, wt, W, disp


def unintended_moves(before, after, mask):
    """{key: largest |after - before| over the vertices outside `mask`}"""
    other = ~np.asarray(mask, bool)
    return {n: float(np.abs(np.asarray(after[n], float)[other] - np.asarray(before[n], float)[other]).max()) for n in before}


def joint_collapse(V, W, mask, heads):
    """Rest positions with every masked vertex moved to the head (joint) of its dominant-weight bone.

    A hidden piece collapsed to ONE point (collapse_targets) spreads apart as soon as its vertices, skinned to different bones, move differently, and the spread cloth reappears.  A vertex sitting at the joint of
    the bone that carries it does not move when that bone turns, and a joint lies inside the body, so the hidden piece stays hidden in every pose.  heads: (B, 3), the rest position of each bone's head."""
    V = np.asarray(V, float).copy()
    W = np.asarray(W, float)
    idx = np.flatnonzero(np.asarray(mask, bool))
    V[idx] = np.asarray(heads, float)[np.argmax(W[idx], axis=1)]
    return V
