"""Acceptance checks for the Phase 5 SUCC2 layer-aware source patch-graft (host only: numpy + scipy; no rendering, no Blender).  Declared BEFORE SUCC2 is built (PHASE5-AMENDMENT-4).

SUCC1 failed because vertex clustering, even refined, cannot represent the thin layered collar / jacket / zipper sheets: it merges the two faces of a sheet into one cluster, leaving open and non-manifold edges and
spikes.  SUCC2 therefore replaces SUCC1 inside declared FOOTPRINTS by EXACT SOURCE TRIANGLES (every source vertex of a replaced cluster its own cluster) and keeps every other SUCC1 face untouched.  These
checks decide whether that worked; they never replace the matched-view inspection.

  G1  retained identity        every SUCC1 face NOT incident to a replaced cluster must exist unchanged in SUCC2 (positions, UV, normals, material, texture bytes): the successful face region is frozen.
  G2  footprint containment    replaced SUCC1 faces are exactly the faces incident to the declared replaced clusters: no replaced geometry outside the declared footprints (plus the declared defect closure).
  G3  seam / region edges      boundary and non-manifold edges (and fold-backs) of SUCC2 whose midpoint lies in a footprint padded by SHELL_M, in EXCESS of the source's own count there (the source is watertight
                               in the footprints, so 0 is expected); legitimate source boundary loops are counted and reported explicitly.
  G4  cross-layer weld         a retained cluster on the seam whose source members form more than one connected piece in the source mesh merges separate sheets: refused.
  G5  repaired-region fidelity faces of SUCC2 in the footprints: exact source copies (reported as a fraction) and every face within DEV_MM of the approved source surface.
  G6  preserved evidence       exact source faces keep the source UV, normals and material assignment unchanged.
  G7  bake corruption          a footprint sample whose carrier colour appears nowhere in the source within NB_MM of its matched point (colour error against EVERY neighbourhood source colour above BAD_ERR);
                               a face is corrupt when any of its samples is.  It replaces the 25 mm2 patch rule, which missed millimetre-scale shards.  BAD_ERR is the existing face_appearance bound, not a new number.
  G8  off-surface slivers      zero faces with shape quality below SLIVER_Q standing off the source by more than SLIVER_DEV_MM in SCOPE (S2 of face_carrier_defects, unchanged)."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from factory.qa import face_carrier_defects as D

TOOL_NAME = "face_graft_checks"
TOOL_VERSION = "1"

# repair footprints (glTF metres): the neck skin interface + collar garment, the two shoulder garments, the zipper-adjacent chest.  The chin, mouth and face front lie at z above 0.046 for y above 0.68.
FOOTPRINT_BOXES = {
    "neck_collar": ([-0.095, 0.595, -0.125], [0.095, 0.720, 0.046]),
    "shoulder_left": ([0.040, 0.500, -0.170], [0.220, 0.700, 0.170]),
    "shoulder_right": ([-0.220, 0.500, -0.170], [-0.040, 0.700, 0.170]),
    "zipper": ([-0.040, 0.500, -0.170], [0.040, 0.660, 0.170]),
}
SHELL_M = 0.011                         # about two FW1 base cells (5.33 mm): the seam shell around the footprints; also the defect-closure distance
BODY_CELL_M = 3.0 * 0.005327539030888297            # the body-region clustering cell (profile fw-a body ratio 3.0 x the FW1 base cell)
REACH_M = SHELL_M + 2.0 * (3 ** 0.5) * BODY_CELL_M  # mechanism: a replaced cluster may intrude one cluster diagonal past its box, the defect closure adds the shell plus another diagonal  (~0.067 m)
FACE_FREEZE_Y = 0.74                    # faces with centroid at or above this height (eyes, brows, forehead, cheeks, ears, temples) are the frozen successful facial region
NB_MM = 1.5                             # G7 neighbourhood radius
DEV_MM = 1.0                            # G5
GRAFT_LIMITS = {
    "retained_identity_fraction_min": 1.0,
    "replaced_faces_outside_declared": 0,
    "modified_faces_in_face_freeze_zone": 0,
    "region_boundary_edges_excess": 0,
    "region_nonmanifold_edges_excess": 0,
    "region_fold_edges_excess": 0,
    "cross_layer_seam_welds": 0,
    "repaired_deviation_max_mm": DEV_MM,
    "preserved_evidence_mismatches": 0,
    "unresolved_corner_faces": 0,
    "bake_corrupt_faces_in_footprints": 0,
    "sliver_off_surface_faces": 0,
}


def declaration() -> dict:
    return {"tool": f"{TOOL_NAME}/{TOOL_VERSION}", "footprint_boxes": {k: [list(v[0]), list(v[1])] for k, v in FOOTPRINT_BOXES.items()}, "shell_m": SHELL_M, "nb_mm": NB_MM, "dev_mm": DEV_MM,
            "limits": dict(GRAFT_LIMITS), "reach_m": REACH_M, "face_freeze_y": FACE_FREEZE_Y, "body_cell_m": BODY_CELL_M, "scope_lo": D.SCOPE_LO.tolist(), "scope_hi": D.SCOPE_HI.tolist(), "sliver_q": D.SLIVER_Q, "sliver_dev_mm": D.SLIVER_DEV_MM, "fold_deg": D.FOLD_DEG}


def in_footprints(X, pad=0.0, boxes=None) -> np.ndarray:
    X = np.asarray(X, float)
    m = np.zeros(len(X), bool)
    for lo, hi in (boxes or FOOTPRINT_BOXES).values():
        m |= D.in_box(X, np.asarray(lo) - pad, np.asarray(hi) + pad)
    return m


def region_edge_defects(P, F, pad=SHELL_M, boxes=None) -> dict:
    """Boundary / non-manifold / fold-back edge counts of a whole welded mesh restricted to edges whose midpoint lies in the padded footprints (whole-mesh topology: no artificial boundary at the box)."""
    _, cnt, first, second, mid = D.edge_table(P, F)
    box = in_footprints(mid, pad, boxes)
    fn = D.face_normals(P, F)
    two = (cnt == 2) & box
    dot = np.clip((fn[first[two]] * fn[second[two]]).sum(1), -1.0, 1.0)
    return {"boundary_edges": int(((cnt == 1) & box).sum()), "nonmanifold_edges": int(((cnt > 2) & box).sum()), "fold_edges": int((np.degrees(np.arccos(dot)) > D.FOLD_DEG).sum()), "edges_in_region": int(box.sum())}


def weld_ids(P, tol=D.WELD_TOL_M) -> np.ndarray:
    """Per vertex: the id of its position-welded group.  The source repeats vertices at UV seams and hard edges (same position, no connecting edge); connectivity MUST be read on these ids, or every seam looks like a gap
    between two separate sheets (the first SUCC2 plan counted 179 'cross-layer' seam clusters, most of them UV-seam duplicates)."""
    key = np.round(np.asarray(P, np.float64) / tol).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.reshape(-1)


def _piece_labels(source_F, inv, weld) -> np.ndarray:
    F = np.asarray(source_F, np.int64)
    inv = np.asarray(inv, np.int64)
    w = np.arange(len(inv)) if weld is None else np.asarray(weld, np.int64)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = e[inv[e[:, 0]] == inv[e[:, 1]]]
    n = int(w.max()) + 1
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (w[e[:, 0]], w[e[:, 1]])), shape=(n, n)), directed=False)
    return lab[w]


def cluster_component_counts(source_F, inv, ids, weld=None) -> dict:
    """For each cluster id: the number of connected pieces its source vertices form over source edges INSIDE the cluster.  More than one means the cluster welds separate sheets."""
    lab = _piece_labels(source_F, inv, weld)
    out = {}
    wanted = set(int(i) for i in ids)
    sel = np.nonzero(np.isin(inv, list(wanted)))[0]
    for v in sel:
        out.setdefault(int(inv[v]), set()).add(int(lab[v]))
    return {c: len(s) for c, s in out.items()}


def cluster_piece_ranks(source_F, inv, ids, weld=None) -> np.ndarray:
    """Per source vertex: for vertices of the listed clusters, the rank (0, 1, ...) of the connected piece (over position-welded source edges inside the cluster) it belongs to; 0 for every other vertex."""
    inv = np.asarray(inv, np.int64)
    lab = _piece_labels(source_F, inv, weld)
    rank = np.zeros(len(inv), np.int64)
    for c in set(int(i) for i in ids):
        members = np.nonzero(inv == c)[0]
        order = {int(l): r for r, l in enumerate(sorted(set(int(x) for x in lab[members])))}
        rank[members] = [order[int(lab[v])] for v in members]
    return rank


def dist_to_boxes(X, boxes=None) -> np.ndarray:
    """Distance of each point to the nearest footprint box (0 inside)."""
    X = np.asarray(X, float)
    best = np.full(len(X), np.inf)
    for lo, hi in (boxes or FOOTPRINT_BOXES).values():
        d = np.maximum(np.maximum(np.asarray(lo) - X, X - np.asarray(hi)), 0.0)
        best = np.minimum(best, np.linalg.norm(d, axis=1))
    return best


def corrupt_samples(err_primary, err_neighbours, bad_err) -> np.ndarray:
    """G7: per sample, True when the carrier colour is worse than bad_err against the matched source colour AND against every source colour in the NB_MM neighbourhood.  err_neighbours: (n, k) errors against
    the k neighbourhood source colours (an unresolved neighbour must be passed as +inf, never dropped)."""
    p = np.asarray(err_primary, float)
    if len(p) == 0:
        return np.zeros(0, bool)
    nb = np.asarray(err_neighbours, float).reshape(len(p), -1)
    best = np.minimum(p, nb.min(axis=1)) if nb.shape[1] else p
    return best > bad_err


def faces_with_any(flag, samples_per_face) -> np.ndarray:
    return np.asarray(flag, bool).reshape(-1, int(samples_per_face)).any(axis=1)


def face_key_set(P, F, UV=None, N=None, FM=None) -> set:
    """Exact (float32) identity of faces: the corner tuples sorted, with UV / normal / material when given."""
    P = np.asarray(P, np.float32)
    UV = None if UV is None else np.asarray(UV, np.float32)             # cast once: a per-corner cast of a float64 array made this quadratic
    N = None if N is None else np.asarray(N, np.float32)
    keys = set()
    for t in range(len(F)):
        corners = []
        for k in range(3):
            v = int(F[t][k])
            row = tuple(P[v].tolist())
            if UV is not None:
                row += tuple(UV[v].tolist())
            if N is not None:
                row += tuple(N[v].tolist())
            corners.append(row)
        keys.add((tuple(sorted(corners)), int(FM[t]) if FM is not None else 0))
    return keys


def retained_identity(parent_keys: set, child_keys: set) -> dict:
    found = sum(1 for k in parent_keys if k in child_keys)
    return {"parent_faces": len(parent_keys), "identical": int(found), "fraction": (found / len(parent_keys)) if parent_keys else 1.0}


def violated(keys: dict) -> list:
    out = []
    for k, lim in GRAFT_LIMITS.items():
        if k not in keys:
            continue
        v = keys[k]
        if k.endswith("_min"):
            if not (v >= lim):
                out.append(k)
        elif not (v <= lim):
            out.append(k)
    return sorted(out)
