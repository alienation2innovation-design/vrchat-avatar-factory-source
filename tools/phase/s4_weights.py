"""supersedes: blender_scripts/authoring/lb_rig/g2_weights.py -- kept ONLY as the overnight fallback/comparison (inverse-distance); the G2 path is the isolated ARMATURE_AUTO baseline + region gate + authored override in s4_rig.py

S4: skin weights, computed (Blender's bone-heat solver fails on this body: "failed to find solution for one or more bones", 0 of 67,019 vertices weighted, run 2026-10-20).

Deterministic and replayable: every vertex may only be influenced by the bones its PART may use (a forearm vertex is never driven by a thigh bone), the influence of each allowed bone falls off with the vertex's distance to
the bone SEGMENT (inverse distance, power `p`), the candidates are cut to the 4 strongest, and the field is smoothed along the mesh adjacency inside each part so a joint blends over a band instead of a step.

    allowed_bones(part)                 -> tuple of bone names
    compute(V, F, part_of_vertex, bones) -> (idx[N,4], w[N,4])   bone indices into `bones` and normalised weights
"""
from __future__ import annotations

import numpy as np

SIDES = ("Left", "Right")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")


def _arm(side):
    return [f"{side}Shoulder", f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand"]


def _fingers(side):
    return [f"{side}{f}{s}" for f in FINGERS for s in ("Proximal", "Intermediate", "Distal")]


def allowed_bones(part):
    out = []
    for side in SIDES:
        if part == "upper-arms":
            out += [f"{side}Shoulder", f"{side}UpperArm", f"{side}LowerArm"]
        elif part == "forearms":
            out += [f"{side}UpperArm", f"{side}LowerArm", f"{side}Hand"]
        elif part == f"hand-{side.lower()}":
            out += [f"{side}LowerArm", f"{side}Hand"] + _fingers(side)
        elif part == "thighs":
            out += [f"{side}UpperLeg", f"{side}LowerLeg"]
        elif part == "lower-legs":
            out += [f"{side}UpperLeg", f"{side}LowerLeg", f"{side}Foot", f"{side}Toes"]
        elif part == "neck-shoulders":
            out += [f"{side}Shoulder", f"{side}UpperArm"]
        elif part == "head":
            out += [f"{side}Ear1", f"{side}Ear2"]
        elif part == "torso":
            out += [f"{side}UpperLeg", f"{side}Shoulder"]
    if part == "torso":
        out += ["Hips", "Spine", "Chest", "UpperChest", "Tail1"]
    elif part == "neck-shoulders":
        out += ["UpperChest", "Neck", "Head"]
    elif part == "head":
        out += ["Neck", "Head"]
    elif part == "thighs":
        out += ["Hips"]
    elif part == "tail":
        out += ["Hips"] + [f"Tail{i}" for i in range(1, 8)]
    return tuple(out)


def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-12), 0.0, 1.0)
    return np.linalg.norm(P - (a + t[:, None] * ab), axis=1)


def compute(V, F, part_of_vertex, bones, power=3.0, smooth_iters=25, eps=0.004, top=4):
    """bones: {name: (head, tail)}; part_of_vertex: list of sets of part names per vertex."""
    names = list(bones)
    col = {n: i for i, n in enumerate(names)}
    N = len(V)
    D = np.full((N, len(names)), np.inf)
    allowed = np.zeros((N, len(names)), bool)
    cache = {}
    for i in range(N):
        key = frozenset(part_of_vertex[i])
        if key not in cache:
            cache[key] = [col[b] for p in key for b in allowed_bones(p) if b in col]
        for c in cache[key]:
            allowed[i, c] = True
    for n in names:
        a, b = np.asarray(bones[n][0], float), np.asarray(bones[n][1], float)
        c = col[n]
        m = allowed[:, c]
        D[m, c] = seg_dist(V[m], a, b)
    W = np.where(allowed, 1.0 / (eps + D) ** power, 0.0)
    W[~np.isfinite(W)] = 0.0
    s = W.sum(axis=1, keepdims=True)
    unw = (s[:, 0] <= 0)
    if unw.any():                                                   # no allowed bone (a part with an unexpected label): the nearest bone of the whole rig
        for i in np.flatnonzero(unw):
            d = np.array([seg_dist(V[i:i + 1], np.asarray(bones[n][0]), np.asarray(bones[n][1]))[0] for n in names])
            W[i, np.argmin(d)] = 1.0
        s = W.sum(axis=1, keepdims=True)
    W /= s
    # smooth along the mesh, only between vertices that share a part (a part seam is a weight seam by design: the bones differ across it)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    same = np.array([bool(part_of_vertex[a] & part_of_vertex[b]) for a, b in e])
    e = e[same]
    e = np.vstack([e, e[:, ::-1]])                                  # both directions (numpy only: Blender's bundled Python has no scipy)
    deg = np.bincount(e[:, 0], minlength=N).astype(float)
    for _ in range(smooth_iters):
        acc = np.zeros_like(W)
        np.add.at(acc, e[:, 0], W[e[:, 1]])
        nz = deg > 0
        W[nz] = 0.5 * W[nz] + 0.5 * acc[nz] / deg[nz][:, None]
    idx = np.argsort(-W, axis=1)[:, :top]
    w = np.take_along_axis(W, idx, axis=1)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    return idx, w, names
