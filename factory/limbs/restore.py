"""Rest-form restoration towards an approved source: the pure-numpy half.

A construction stage (attach, retopology, transfer) can lose a few per
cent of a region's thickness and its fine relief without moving anything
out of place. Restoring that loss means moving each vertex of the region
ALONG ITS OWN NORMAL until it meets the approved source surface, and
moving nothing else. This module holds every decision of that operation
that does not need Blender, so the region rule, the margin fade, the cap
derivation, the move application and the freeze proof can each be shown
on an analytic mesh before a candidate is touched.

WHAT IS DECIDED HERE, in the order the driver
(`blender_scripts/authoring/limb/rest_form_restore.py`) uses it:

  * `similarity_from_registration`  -- the affine map a registration JSON
        records (`linear` 3x3 + `offset`): source units -> candidate
        metres, and its inverse. Nothing is fitted here; a registration is
        an INPUT, measured elsewhere and bound by sha256.
  * `core_mask`                     -- the region core: vertices whose
        dominant deform group is the region's bone AND whose station along
        the segment frame lies in [lo, hi]. Digit-dominated vertices are
        out because dominance picks one group; vertices proximal of the
        frame origin are out because the wrist crease is a boundary.
  * `hop_counts` / `margin_weights` -- the margin: vertices within
        `margin_rings` edge-hops OUTSIDE the core, each weighted by a
        smoothstep of its hop count, so a full move inside fades to zero
        with continuous slope. Everything past the margin has weight 0
        and is FROZEN.
  * `derive_cap`                    -- the cap on any move: twice the p95
        of |signed hit| over the core, DERIVED from the measured gap; or a
        caller-supplied cap, recorded as supplied. Never typed here.
  * `plan_moves`                    -- weight x signed hit along the
        normal, with the two refusals the design names: any move over the
        cap, or too many core vertices with no source within reach.
  * `frozen_rows_changed`           -- the freeze proof: protected rows
        bit-identical (an exact comparison, no tolerance) and, when
        topology changed, set membership of protected coordinates.

NO ACCEPTANCE THRESHOLD LIVES HERE. The one ratio (`MAX_MISSING_FRACTION`)
is the design's own refusal figure for "the source is not where the region
is"; the cap multiplier (`CAP_OVER_P95`) is the design's own definition of
the loss scale. Both are recorded in every report so a reader can see what
the numbers were, not infer them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

#: cap = CAP_OVER_P95 x p95(|signed hit|) over the core (design R2: "cap =
#: 2x the p95 gap, derived, not typed").
CAP_OVER_P95 = 2.0
#: Refuse when more than this fraction of the core has no source hit within
#: MISSING_REACH_OVER_CAP x cap (design R2).
MAX_MISSING_FRACTION = 0.05
MISSING_REACH_OVER_CAP = 3.0

CORE = "core"
MARGIN = "margin"
FROZEN = "frozen"


class RestoreError(ValueError):
    """The inputs cannot yield a restoration; nothing is guessed in their place."""


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Similarity:
    """`p_candidate = linear @ p_source + offset` (source units -> candidate
    metres), as `af-hand-source-registration/1` records it. `reflected` is
    read off the determinant, not off the file, so the two can disagree
    visibly."""
    linear: np.ndarray
    offset: np.ndarray

    @property
    def scale(self) -> float:
        return float(abs(np.linalg.det(self.linear)) ** (1.0 / 3.0))

    @property
    def reflected(self) -> bool:
        return bool(np.linalg.det(self.linear) < 0.0)

    def to_candidate(self, points) -> np.ndarray:
        P = np.asarray(points, dtype=np.float64)
        return P @ self.linear.T + self.offset

    def to_source(self, points) -> np.ndarray:
        P = np.asarray(points, dtype=np.float64)
        return (P - self.offset) @ np.linalg.inv(self.linear).T

    def to_json(self) -> dict:
        return {"linear": self.linear.tolist(), "offset": self.offset.tolist(),
                "scale_source_units_to_m": self.scale, "reflected": self.reflected,
                "direction": "p_candidate_m = linear @ p_source + offset"}


def similarity_from_registration(doc: dict) -> Similarity:
    """Read the map out of a registration document; refuse a malformed one."""
    try:
        L = np.asarray(doc["linear"], dtype=np.float64)
        t = np.asarray(doc["offset"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as e:
        raise RestoreError(f"registration lacks a usable linear/offset: {e}")
    if L.shape != (3, 3) or t.shape != (3,):
        raise RestoreError(f"registration linear is {L.shape}, offset {t.shape}; "
                           "expected (3, 3) and (3,)")
    if not (np.isfinite(L).all() and np.isfinite(t).all()):
        raise RestoreError("registration carries NaN or inf")
    if abs(float(np.linalg.det(L))) < 1e-18:
        raise RestoreError("registration linear is singular; it maps nothing back")
    sim = Similarity(L, t)
    recorded = doc.get("scale_source_units_to_m")
    if recorded is not None and not np.isclose(float(recorded), sim.scale,
                                               rtol=1e-6, atol=0.0):
        raise RestoreError(
            f"registration records scale {float(recorded):.9g} but its linear "
            f"part has scale {sim.scale:.9g}; the file disagrees with itself")
    return sim


# --------------------------------------------------------------------------
# region
# --------------------------------------------------------------------------

def core_mask(dominant_is_region: np.ndarray, station: np.ndarray,
              lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Core = dominated by the region's bone AND station in [lo, hi].

    `dominant_is_region[i]` is True where vertex i's heaviest deform group
    is the region's bone; `station[i]` is its fraction along the segment
    frame (`SegmentFrame.station_fraction`). Vertices the digits dominate
    fail the first test; vertices proximal of the frame origin (the wrist
    crease, for a palm) fail the second.
    """
    d = np.asarray(dominant_is_region, dtype=bool)
    s = np.asarray(station, dtype=np.float64)
    if d.shape != s.shape:
        raise RestoreError(f"dominance {d.shape} and station {s.shape} differ")
    return d & (s >= float(lo)) & (s <= float(hi))


def edge_adjacency(n_vertices: int, edges) -> list[list[int]]:
    E = np.asarray(edges, dtype=np.int64)
    if E.ndim != 2 or E.shape[1] != 2:
        raise RestoreError("edges must be (m, 2)")
    adj: list[list[int]] = [[] for _ in range(int(n_vertices))]
    for a, b in E:
        adj[int(a)].append(int(b))
        adj[int(b)].append(int(a))
    return adj


def edges_from_faces(faces) -> np.ndarray:
    """Unique undirected edges of a triangle (or polygon row) list."""
    F = np.asarray(faces, dtype=np.int64)
    pairs = []
    k = F.shape[1]
    for i in range(k):
        a, b = F[:, i], F[:, (i + 1) % k]
        pairs.append(np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1))
    return np.unique(np.vstack(pairs), axis=0)


def hop_counts(core: np.ndarray, edges, max_hops: int) -> np.ndarray:
    """Edge-hop distance from the core, capped: 0 on the core, 1..max_hops
    in the margin, -1 beyond it (frozen). Breadth-first over the edge
    graph, so a hop is a mesh edge and nothing geometric."""
    core = np.asarray(core, dtype=bool)
    n = len(core)
    hops = np.full(n, -1, dtype=np.int64)
    if max_hops < 0:
        raise RestoreError("margin_rings must be >= 0")
    adj = edge_adjacency(n, edges)
    q = deque(int(i) for i in np.flatnonzero(core))
    hops[core] = 0
    while q:
        v = q.popleft()
        h = int(hops[v])
        if h >= max_hops:
            continue
        for w in adj[v]:
            if hops[w] < 0:
                hops[w] = h + 1
                q.append(w)
    return hops


def smoothstep(t) -> np.ndarray:
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def margin_weights(hops: np.ndarray, margin_rings: int) -> np.ndarray:
    """1.0 on the core, 1 - smoothstep(hop / (margin_rings + 1)) in the
    margin, 0.0 beyond. With two rings the margin carries 0.741 then
    0.259: continuous with the core at one end and with the frozen
    surface at the other."""
    hops = np.asarray(hops, dtype=np.int64)
    w = np.zeros(len(hops), dtype=np.float64)
    w[hops == 0] = 1.0
    m = hops > 0
    w[m] = 1.0 - smoothstep(hops[m] / float(margin_rings + 1))
    return w


def classify(hops: np.ndarray) -> np.ndarray:
    """CORE / MARGIN / FROZEN per vertex, from hop counts."""
    hops = np.asarray(hops, dtype=np.int64)
    out = np.full(len(hops), FROZEN, dtype=object)
    out[hops == 0] = CORE
    out[hops > 0] = MARGIN
    return out


# --------------------------------------------------------------------------
# normals
# --------------------------------------------------------------------------

def vertex_normals(vertices, faces) -> np.ndarray:
    """Area-weighted vertex normals of a triangle list, unit where defined.

    Computed here rather than read off the host so the same normals feed
    the ray cast and the tests. A vertex with no incident triangle (or
    cancelling ones) keeps a zero normal; the caller sees a zero move
    there and its hit is None.
    """
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if F.ndim != 2 or F.shape[1] != 3:
        raise RestoreError("faces must be (m, 3) triangles")
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    ln = np.linalg.norm(N, axis=1)
    ok = ln > 1e-18
    N[ok] /= ln[ok][:, None]
    return N


# --------------------------------------------------------------------------
# cap and moves
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Cap:
    value: float
    derivation: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"value": self.value, **self.derivation}


def derive_cap(signed_hits: np.ndarray, core: np.ndarray,
               supplied: float | None = None) -> Cap:
    """The cap on any move.

    `signed_hits[i]` is the signed distance along vertex i's normal to
    the source (NaN where no hit). Derived: CAP_OVER_P95 x p95(|hit|) over
    the CORE's hits. Supplied: taken as given and RECORDED as supplied,
    beside the derived figure it replaces, so a typed cap never passes as
    a measured one. Refuses when the core has no hit at all: a cap
    derived from nothing is a number, not a measurement.
    """
    h = np.asarray(signed_hits, dtype=np.float64)
    core = np.asarray(core, dtype=bool)
    hits = h[core & np.isfinite(h)]
    if len(hits) == 0:
        raise RestoreError("no core vertex met the source; no cap can be derived")
    p95 = float(np.percentile(np.abs(hits), 95))
    p50 = float(np.percentile(np.abs(hits), 50))
    derived = CAP_OVER_P95 * p95
    base = {"core_hits": int(len(hits)), "abs_hit_p50": p50, "abs_hit_p95": p95,
            "abs_hit_max": float(np.abs(hits).max()), "cap_over_p95": CAP_OVER_P95,
            "derived": derived}
    if supplied is None:
        if derived <= 0.0:
            raise RestoreError("the derived cap is zero: the core already lies on "
                               "the source, or every hit is at distance 0")
        return Cap(derived, {"source": "derived", **base})
    s = float(supplied)
    if not np.isfinite(s) or s <= 0.0:
        raise RestoreError(f"a supplied cap must be finite and positive, got {s}")
    return Cap(s, {"source": "supplied", "supplied": s, **base})


@dataclass(frozen=True)
class MovePlan:
    moved: np.ndarray            # (n, 3) positions after the move
    displacement: np.ndarray     # (n,) signed move along the normal (0 where none)
    missing_core: np.ndarray     # bool (n,): core vertex with no hit within reach
    refusals: tuple[str, ...]
    stats: dict

    def to_json(self) -> dict:
        return {"refusals": list(self.refusals), **self.stats}


def plan_moves(points, normals, signed_hits, weights, core, cap: Cap,
               reach_over_cap: float = MISSING_REACH_OVER_CAP,
               max_missing_fraction: float = MAX_MISSING_FRACTION) -> MovePlan:
    """Apply weight x signed hit along each normal; judge the two refusals.

    A vertex with no finite hit does not move. A CORE vertex with no hit
    within `reach_over_cap x cap` counts as MISSING; more than
    `max_missing_fraction` of the core missing is a refusal ("the source
    is not where the region is"). Any weighted move with |move| > cap is
    a refusal ("a move over the cap"): the design's cap is the loss scale
    the region may be restored by, never a clamp -- nothing is clamped.
    """
    P = np.asarray(points, dtype=np.float64)
    N = np.asarray(normals, dtype=np.float64)
    h = np.asarray(signed_hits, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    core = np.asarray(core, dtype=bool)
    n = len(P)
    for name, a in (("normals", N), ("hits", h), ("weights", w), ("core", core)):
        if len(a) != n:
            raise RestoreError(f"{name} has {len(a)} rows, points {n}")
    finite = np.isfinite(h)
    d = np.where(finite, w * np.where(finite, h, 0.0), 0.0)
    moved = P + N * d[:, None]
    reach = reach_over_cap * cap.value
    missing = core & (~finite | (np.abs(np.where(finite, h, np.inf)) > reach))
    n_core = int(core.sum())
    frac = float(missing.sum()) / n_core if n_core else 1.0
    refusals = []
    if n_core == 0:
        refusals.append("the region core is empty")
    if frac > max_missing_fraction:
        refusals.append("%d of %d core vertices (%.1f%%) have no source hit within "
                        "%.3g x cap = %.6g; the limit is %.1f%%"
                        % (int(missing.sum()), n_core, 100.0 * frac, reach_over_cap,
                           reach, 100.0 * max_missing_fraction))
    over = np.abs(d) > cap.value
    if over.any():
        refusals.append("%d vertices would move more than the cap %.6g (max %.6g)"
                        % (int(over.sum()), cap.value, float(np.abs(d).max())))
    mv = np.abs(d[d != 0.0])
    stats = {
        "vertices_moved": int((d != 0.0).sum()),
        "core_vertices": n_core, "core_missing": int(missing.sum()),
        "core_missing_fraction": frac, "missing_reach": reach,
        "move_abs": ({"p50": float(np.percentile(mv, 50)),
                      "p95": float(np.percentile(mv, 95)),
                      "max": float(mv.max())} if len(mv) else None),
        "move_signed": ({"outward_count": int((d > 0.0).sum()),
                         "inward_count": int((d < 0.0).sum()),
                         "mean": float(d[d != 0.0].mean())} if len(mv) else None),
        "moves_over_cap": int(over.sum()),
    }
    return MovePlan(moved, d, missing, tuple(refusals), stats)


# --------------------------------------------------------------------------
# freeze proof
# --------------------------------------------------------------------------

def frozen_rows_changed(before, after, protected) -> int:
    """How many protected rows are not bit-identical after the move.

    Index-aligned and EXACT: `before` and `after` are the same vertices in
    the same order (no topology change). Any tolerance would forgive a
    small move, and a small move on a frozen vertex is the defect.
    """
    B = np.asarray(before, dtype=np.float64)
    A = np.asarray(after, dtype=np.float64)
    m = np.asarray(protected, dtype=bool)
    if B.shape != A.shape:
        raise RestoreError(f"before {B.shape} and after {A.shape} differ; use "
                           "changed_vertex_count for a topology change")
    return int(np.any(B[m] != A[m], axis=1).sum())


def changed_vertex_count(base_pts, protected_mask, final_pts) -> int:
    """How many protected base vertices no longer exist at EXACTLY their
    base position anywhere in the final mesh. Index-free, so it survives
    a subdivision that renumbers vertices. Copied from the hand
    integration stage's proof so the generic stage does not import a
    product module for it."""
    base = np.ascontiguousarray(np.asarray(base_pts, dtype=np.float64)
                                [np.asarray(protected_mask, dtype=bool)])
    final = np.ascontiguousarray(np.asarray(final_pts, dtype=np.float64))
    if not len(base):
        return 0
    view = np.dtype((np.void, base.dtype.itemsize * 3))
    have = set(final.view(view).ravel().tolist())
    return int(sum(1 for row in base.view(view).ravel().tolist() if row not in have))


def face_centroid_offsets(faces, before, after, moved_vertices) -> list:
    """Per face touching a moved vertex: how far its centroid moved, in
    the coordinate unit given. A texel baked at the old centroid now sits
    this far from where it was sampled; that is the UV back-projection
    offset a coordinate-only move implies, and the caller judges it with
    the hands' bound limit (`hand_attach.backprojection_verdict`)."""
    F = np.asarray(faces, dtype=np.int64)
    B = np.asarray(before, dtype=np.float64)
    A = np.asarray(after, dtype=np.float64)
    mv = np.asarray(moved_vertices, dtype=bool)
    touched = mv[F].any(axis=1)
    if not touched.any():
        return []
    cb = B[F[touched]].mean(axis=1)
    ca = A[F[touched]].mean(axis=1)
    return [float(x) for x in np.linalg.norm(ca - cb, axis=1)]


# --------------------------------------------------------------------------
# displacement low-pass: restore THICKNESS, never fold the mesh into detail
# --------------------------------------------------------------------------

def smooth_hits(signed_hits: np.ndarray, edges, active: np.ndarray,
                iterations: int) -> np.ndarray:
    """Laplacian-average the signed hit field over the ACTIVE vertices.

    WHY. The first restoration run projected each palm vertex along its own
    normal onto a source that carries creases and a thenar fold. Where the
    source folds, neighbouring hits jump, and a coarse mesh moved by those
    hits FOLDS: the Left palm went from 0 to 51 self-crossing face pairs
    (2026-09-27, d549d7ff). Thickness lost in construction is a LOW-frequency
    quantity; detail is not restorable by projection at this density. So the
    hit field is averaged with each vertex's active neighbours `iterations`
    times before it is applied. NaN hits (no source found) are left out of
    every average and stay NaN. Zero iterations returns the input.
    """
    h = np.asarray(signed_hits, dtype=np.float64).copy()
    active = np.asarray(active, dtype=bool)
    edges = np.asarray(edges, dtype=np.int64)
    if iterations <= 0:
        return h
    both = active[edges[:, 0]] & active[edges[:, 1]]
    e = edges[both]
    for _ in range(int(iterations)):
        finite = np.isfinite(h)
        acc = np.zeros(len(h), dtype=np.float64)
        cnt = np.zeros(len(h), dtype=np.float64)
        for a, b in ((e[:, 0], e[:, 1]), (e[:, 1], e[:, 0])):
            ok = finite[b]
            np.add.at(acc, a[ok], h[b[ok]])
            np.add.at(cnt, a[ok], 1.0)
        # include the vertex itself so the average never leaves the field's range
        has = finite & active & (cnt > 0)
        h_new = h.copy()
        h_new[has] = (acc[has] + h[has]) / (cnt[has] + 1.0)
        h = h_new
    return h
