# blender_scripts/authoring/preserve/project_after.py
"""THE coordinate writer of the source-preserving pipeline (spec 3.7).

numpy only; host-importable. No other module in `blender_scripts/authoring/
preserve/` or `factory/preserve/` assigns a candidate coordinate: the
census (factory/preserve/census.py) scans for bpy-shaped writes, the
snapshots recorded here are re-verified by `evaluate_local_fidelity`, and
a direct numpy mutation elsewhere shows up as a snapshot mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from factory.fidelity import sealed
from factory.preserve import mesh, snapshot
from factory.preserve.correspondence import History
from factory.preserve.domainindex import DomainIndex
from factory.preserve.refusals import refuse
from factory.preserve import loops as _loops
from factory.preserve.partition import BoundaryLoop

RELAX_MAX_FACTOR = 0.5
RELAX_MAX_ITERATIONS = 2


@dataclass(frozen=True)
class InterfacePair:
    """Two coincident boundary rings, one per owner domain, at the same
    arc-length samples of a constrained source loop. Never a shared index."""
    loop_id: str
    domain_a: int
    domain_b: int
    ring_a: np.ndarray
    ring_b: np.ndarray
    samples: np.ndarray
    digest: str


@dataclass
class ProjectedState:
    V: np.ndarray
    F: np.ndarray
    owner_face: np.ndarray
    origin_face: np.ndarray
    domain: np.ndarray
    history: History
    log: list = field(default_factory=list)
    protected: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    next_op: int = 0
    pairs: list = field(default_factory=list)          # InterfacePair records (Task 15)
    pinned: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # loop vertices no op may move
    loop_of: np.ndarray | None = None      # per vertex: index of the constrained loop it is stitched on, -1 none, -2 outer cut


#: a remeshed boundary vertex farther than this many sample edges from every
#: loop of its domain is not on any interface (MEASURED, B0 2026-09-12: at a
#: 4 mm edge QuadriFlow's ring sits up to 6 mm off a source loop that is a
#: sawtooth at texture scale; one edge was too tight)
MAX_RING_OFF_EDGES = 2.0


def assign_boundary_loops(state: ProjectedState, loop_points: list, loop_domains: list, cut_points, *,
                          max_off_m: float) -> ProjectedState:
    """Give every boundary vertex of the state the constrained loop it lies
    on: the NEAREST of the loops touching its domain, or the outer cut (-2)
    when that is nearer, or -1 when nothing is within `max_off_m`. Written
    once, before any stitch; compaction and fills carry it."""
    loop_of = np.full(len(state.V), -1, dtype=np.int64)
    rings = _loops.boundary_ring(state.F)
    if not rings:
        state.loop_of = loop_of
        return state
    bverts = np.unique(np.concatenate(rings))
    best = np.full(len(bverts), np.inf)
    second = np.full(len(bverts), np.inf); second_label = np.full(len(bverts), -1, dtype=np.int64)
    P = state.V[bverts]

    def nearest(points):
        out = np.full(len(P), np.inf)
        pts = np.asarray(points, dtype=np.float64)
        for a in range(0, len(P), 512):
            chunk = P[a:a + 512]
            d2 = ((chunk[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2)
            out[a:a + 512] = np.sqrt(d2.min(axis=1))
        return out
    def offer(d, label):
        take = d < best
        demote = take & (best < np.inf)
        second[demote] = best[demote]; second_label[demote] = loop_of[bverts[demote]]
        best[take] = d[take]; loop_of[bverts[take]] = label
        runner = ~take & (d < second)
        second[runner] = d[runner]; second_label[runner] = label
    if cut_points is not None and len(cut_points):
        offer(nearest(cut_points), -2)
    for k, (pts, doms) in enumerate(zip(loop_points, loop_domains)):
        d = nearest(pts)
        d[~np.isin(state.domain[bverts], list(doms))] = np.inf
        d[d > max_off_m] = np.inf
        offer(d, k)
    pos = {int(v): i for i, v in enumerate(bverts.tolist())}
    # contiguity repair: along a ring, a run of at most two vertices labelled
    # differently from BOTH its neighbours' common loop, while within
    # max_off_m of that loop, takes that loop (MEASURED, B0 2026-09-12: where
    # a gold band thins to a few mm the two loops beside it are nearly
    # equidistant and a single ring vertex flips to the far loop)
    dist_to = {}
    for cand in rings:
        lab = loop_of[cand]
        if len(cand) < 4 or (lab == lab[0]).all():
            continue
        runs, start = [], 0
        for i in range(1, len(cand) + 1):
            if i == len(cand) or lab[i] != lab[start]:
                runs.append((start, i)); start = i
        if len(runs) < 3:
            continue
        for r, (a, b) in enumerate(runs):
            if b - a > 2:
                continue
            prev_lab = lab[runs[r - 1][0]]; next_lab = lab[runs[(r + 1) % len(runs)][0]]
            if prev_lab != next_lab or prev_lab < 0 or prev_lab == lab[a]:
                continue
            k = int(prev_lab)
            if k not in dist_to:
                dist_to[k] = np.asarray(loop_points[k], dtype=np.float64)
            pts = dist_to[k]
            if all(np.linalg.norm(pts - state.V[v], axis=1).min() <= max_off_m for v in cand[a:b]):
                loop_of[cand[a:b]] = k
    # one ring touches one loop over ONE range of arc length: two runs of a
    # ring on the same loop whose arc ranges overlap are not two contacts but
    # a stray (a thin band where the far loop is nearly as near; a fragment
    # at the crop cut where an open loop's two ends meet). The shorter run
    # takes its second-nearest loop or cut, or none.
    for k in range(len(loop_points)):
        pts = np.asarray(loop_points[k], dtype=np.float64)
        runs_by_domain: dict[int, list] = {}
        for cand in rings:
            sel = loop_of[cand] == k
            if not sel.any():
                continue
            if sel.all():
                chunks = [cand]
            else:
                chunks = []
                for st_ in np.flatnonzero(sel & ~np.roll(sel, 1)).tolist():
                    i, run = st_, []
                    while sel[i]:
                        run.append(cand[i]); i = (i + 1) % len(cand)
                    chunks.append(np.asarray(run))
            for run in chunks:
                raw = _loops.loop_params(state.V[run], pts, False)
                runs_by_domain.setdefault(int(state.domain[run[0]]), []).append((run, float(raw.min()), float(raw.max())))
        for dom_runs in runs_by_domain.values():
            if len(dom_runs) < 2:
                continue
            dom_runs.sort(key=lambda t: -len(t[0]))
            kept: list = []
            for run, lo, hi in dom_runs:
                if any(lo <= h2 and hi >= l2 for _, l2, h2 in kept):
                    for v in run.tolist():
                        i = pos[int(v)]
                        loop_of[v] = int(second_label[i]) if second[i] <= max_off_m or second_label[i] == -2 else -1
                else:
                    kept.append((run, lo, hi))
    state.loop_of = loop_of
    return state


def operation_zero(Vq, Fq, patch_faces, domain: int, index: DomainIndex, *, name: str
                   ) -> ProjectedState:
    Vq = np.asarray(Vq, dtype=np.float64).copy(); Fq = np.asarray(Fq, dtype=np.int64)
    patch_faces = np.asarray(patch_faces, dtype=np.int64)
    before = snapshot.protected_snapshot(Vq, np.arange(len(Vq)))
    dist, face, bary, closest = index.closest_in_domain(Vq, domain, candidate_faces=patch_faces)
    history = History()
    verts = np.arange(len(Vq), dtype=np.int64)
    history.append(0, verts, face, bary, np.full(len(Vq), int(domain)), dist,
                   np.zeros(len(Vq)))
    state = ProjectedState(V=closest, F=Fq, owner_face=np.full(len(Fq), int(domain), np.int64),
                           origin_face=face.astype(np.int64),
                           domain=np.full(len(Vq), int(domain), np.int64), history=history)
    state.log.append({"op": 0, "name": name, "snapshot_before": before,
                      "snapshot_after": snapshot.protected_snapshot(state.V, verts),
                      "max_after_m": 0.0, "clipped": 0, "vertices": int(len(Vq))})
    state.next_op = 1
    return state


def merge_states(states: list[ProjectedState]) -> ProjectedState:
    offset = 0
    V, F, owner_face, origin, domain, protected, log, pinned, pairs = [], [], [], [], [], [], [], [], []
    history = History()
    next_op = 0
    for s in states:
        V.append(s.V); F.append(s.F + offset); owner_face.append(s.owner_face)
        origin.append(s.origin_face); domain.append(s.domain)
        protected.append(s.protected + offset); pinned.append(s.pinned + offset)
        pairs.extend(InterfacePair(p.loop_id, p.domain_a, p.domain_b, p.ring_a + offset, p.ring_b + offset,
                                   p.samples, p.digest) for p in s.pairs)
        rows = s.history.rows(); rows["vertex"] += offset
        for op in np.unique(rows["op"]):
            r = rows[rows["op"] == op]
            history.append(int(op), r["vertex"], r["face"],
                           np.stack([r["u"], r["v"], r["w"]], axis=1), r["domain"],
                           r["before_m"], r["after_m"])
        log.extend(s.log); next_op = max(next_op, s.next_op)
        offset += len(s.V)
    merged = ProjectedState(np.vstack(V), np.vstack(F), np.concatenate(owner_face),
                            np.concatenate(origin), np.concatenate(domain), history, log,
                            np.concatenate(protected), next_op, pairs, np.concatenate(pinned))
    if all(s.loop_of is not None for s in states):
        merged.loop_of = np.concatenate([s.loop_of for s in states])
    return merged


def relax_op(F, *, factor: float, iterations: int, max_step_m: float, pinned, only=None) -> Callable:
    """`pinned` vertices never move; `only` (when given) is the set of vertices
    allowed to move — every other vertex is restored to its start position, so
    one domain's relaxation cannot touch another domain's vertices."""
    F = np.asarray(F, dtype=np.int64)
    pinned = np.asarray(pinned, dtype=np.int64)
    only = None if only is None else np.asarray(only, dtype=np.int64)
    n = int(F.max()) + 1 if len(F) else 0
    nbr: list[set] = [set() for _ in range(n)]
    for a, b, c in F.tolist():
        nbr[a].update((b, c)); nbr[b].update((a, c)); nbr[c].update((a, b))

    def op(V: np.ndarray) -> np.ndarray:
        clipped = 0
        start = V.copy()
        for _ in range(iterations):
            fn = mesh.face_normals(V, F)
            vn = np.zeros_like(V)
            np.add.at(vn, F[:, 0], fn); np.add.at(vn, F[:, 1], fn); np.add.at(vn, F[:, 2], fn)
            vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]
            target = np.array([V[list(nb)].mean(axis=0) if nb else V[i]
                               for i, nb in enumerate(nbr)])
            delta = (target - V) * factor
            delta -= np.einsum("ij,ij->i", delta, vn)[:, None] * vn      # tangential only
            V = V + delta
        total = V - start
        length = np.linalg.norm(total, axis=1)
        over = length > max_step_m
        clipped = int(over.sum())
        total[over] *= (max_step_m / length[over])[:, None]
        V = start + total
        if only is not None:
            frozen = np.setdiff1d(np.arange(len(V)), only)
            V[frozen] = start[frozen]
        if pinned.size:
            V[pinned] = start[pinned]
        op.clipped = clipped
        return V

    op.factor = factor; op.iterations = iterations; op.clipped = 0
    return op


def project_after(state: ProjectedState, name: str, op: Callable, index: DomainIndex, *,
                  radius_m: float, min_normal_dot: float, ambiguity_margin_m: float,
                  tolerance_m: float) -> ProjectedState:
    factor = getattr(op, "factor", None); iterations = getattr(op, "iterations", None)
    if factor is not None and (factor > RELAX_MAX_FACTOR or iterations > RELAX_MAX_ITERATIONS):
        refuse("RELAXATION_BOUND_EXCEEDED",
               f"relax {factor} x {iterations} exceeds the declared bound "
               f"{RELAX_MAX_FACTOR} x {RELAX_MAX_ITERATIONS}", factor=factor,
               iterations=iterations)
    all_idx = np.arange(len(state.V))
    before_snap = snapshot.protected_snapshot(state.V, all_idx)
    V0 = state.V.copy()
    V1 = op(state.V.copy())
    if V1.shape != V0.shape:
        refuse("PROTECTED_VERTEX_MOVED", f"op {name!r} changed the vertex count",
               before=int(len(V0)), after=int(len(V1)))
    moved = np.flatnonzero(np.any(V1 != V0, axis=1))
    if state.pinned.size:
        moved_pins = state.pinned[np.any(V1[state.pinned] != V0[state.pinned], axis=1)]
        if moved_pins.size:
            refuse("INTERFACE_LOOP_MOVED", f"op {name!r} moved {moved_pins.size} interface-loop vertex(es); "
                   f"a paired loop belongs to both owners and neither may move it",
                   vertices=moved_pins.tolist()[:200], op=state.next_op)
    if state.protected.size:
        mm = snapshot.max_displacement_mm(V0, V1, state.protected)
        if mm > snapshot.IMMUTABLE_MAX_DISPLACEMENT_MM:
            refuse("PROTECTED_VERTEX_MOVED", f"op {name!r} moved a protected vertex {mm:.4f} mm",
                   max_mm=mm, vertices=state.protected[np.any(V1[state.protected] != V0[state.protected], axis=1)].tolist())
    op_id = state.next_op
    Vn = V1.copy()
    if moved.size:
        ambiguous = []
        faces = np.empty(len(moved), dtype=np.int64); barys = np.zeros((len(moved), 3))
        after = np.zeros(len(moved)); before = np.linalg.norm(V1[moved] - V0[moved], axis=1)
        for k, vtx in enumerate(moved.tolist()):
            dom = int(state.domain[vtx])
            patch = mesh.geodesic_faces(index.indptr, index.indices, index.centroids,
                                        int(state.origin_face[vtx]), radius_m)
            patch = patch[index.owner[patch] == dom]
            if patch.size == 0:
                ambiguous.append(vtx); continue
            d, f, b, c = index.closest_in_domain(V1[vtx:vtx + 1], dom, candidate_faces=patch)
            ok = index.admissible(f, np.array([state.origin_face[vtx]]),
                                  radius_m=radius_m, min_normal_dot=min_normal_dot)
            other = index.nearest_other_domain(V1[vtx:vtx + 1], dom)[0]
            if not ok[0] or (other + ambiguity_margin_m < d[0]):
                ambiguous.append(vtx); continue
            faces[k] = f[0]; barys[k] = b[0]; Vn[vtx] = c[0]
            after[k] = float(np.linalg.norm(Vn[vtx] - c[0]))
        if ambiguous:
            refuse("PROJECTION_DOMAIN_AMBIGUOUS",
                   f"op {name!r}: {len(ambiguous)} vertex(es) have no admissible hit "
                   f"in their own domain", vertices=ambiguous[:200], op=op_id)
        state.history.append(op_id, moved, faces, barys, state.domain[moved], before, after)
        state.origin_face[moved] = faces
        if after.max() > tolerance_m:
            refuse("REPROJECTION_INCOMPLETE", f"op {name!r} left a vertex {after.max():.3e} m "
                   f"off the source", tolerance_m=tolerance_m)
    state.V = Vn
    state.log.append({"op": op_id, "name": name, "snapshot_before": before_snap,
                      "snapshot_after": snapshot.protected_snapshot(state.V, all_idx),
                      "max_after_m": float(0.0), "clipped": int(getattr(op, "clipped", 0)),
                      "vertices": int(moved.size)})
    state.next_op = op_id + 1
    return state


# InterfacePair, the `pairs`/`pinned` fields of ProjectedState, `relax_op(only=)`
# and the INTERFACE_LOOP_MOVED check in project_after are defined in Task 14.


def _collapse_within_ring(state: ProjectedState, ring: np.ndarray, slot: np.ndarray, extra: dict | None = None,
                          *, loop_id: str = "", dom: int = -1):
    """Vertices of ONE ring that map to the same sample collapse onto the first
    vertex of that slot (an index merge inside one domain). Returns the
    surviving ring vertex per slot, in slot order; faces are re-indexed and
    degenerate faces dropped; history rows of removed vertices are dropped."""
    keeper: dict[int, int] = {}
    remap = np.arange(len(state.V), dtype=np.int64)
    for vtx, s in zip(ring.tolist(), slot.tolist()):
        if s in keeper:
            # Vertices of one sample that share no boundary edge are two RUNS
            # meeting at one sample: two remeshed components on one loop, or
            # one ring pinched where the domain's two loops touch. Merging them
            # restores the source's own contact there, inside one domain. (A
            # ring that leaves the loop and RETURNS -- a notch -- was refused
            # by _ring_on_loop before this point.)
            remap[vtx] = keeper[s]
        else:
            keeper[s] = vtx
    F2 = remap[state.F]
    keep_faces = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    used = np.unique(F2[keep_faces])
    # a sample whose vertices all belonged to a component smaller than the
    # sample (its every face collapsed) keeps NO vertex: the sample is filled
    # from the neighbouring run's boundary edge, on the exact source loop,
    # and the collapse is recorded on the state log (never silent)
    collapsed = [s for s, k in keeper.items() if k not in set(used.tolist())]
    for s_ in collapsed:
        del keeper[s_]
    if collapsed:
        state.log.append({"op": "collapse", "collapsed_samples": [int(x) for x in collapsed],
                          "why": "every face of the vertices mapped to these samples degenerated: a component "
                                 "smaller than one sample edge; the sample is filled from the ring's boundary edge"})
    compact = -np.ones(len(state.V), dtype=np.int64); compact[used] = np.arange(len(used))
    state.F = compact[F2[keep_faces]]; state.owner_face = state.owner_face[keep_faces]
    state.V = state.V[used]; state.origin_face = state.origin_face[used]; state.domain = state.domain[used]
    if state.loop_of is not None:
        state.loop_of = state.loop_of[used]
    state.protected = compact[state.protected][compact[state.protected] >= 0]
    state.pinned = compact[state.pinned][compact[state.pinned] >= 0]
    rows = state.history.rows(); rows = rows[compact[rows["vertex"]] >= 0]; rows["vertex"] = compact[rows["vertex"]]
    state.history = History(rows)
    for k, p in enumerate(state.pairs):
        state.pairs[k] = InterfacePair(p.loop_id, p.domain_a, p.domain_b, compact[p.ring_a], compact[p.ring_b], p.samples, p.digest)
    for k, arr in (extra or {}).items():        # index arrays the caller holds outside the state
        extra[k] = compact[arr]
        assert (extra[k] >= 0).all()
    kept = np.array([compact[keeper[s]] for s in sorted(keeper)], dtype=np.int64)
    # a ring that the merge closed into interior edges is no ring: a remeshed
    # hole smaller than the sample spacing (B0 run 9, strand cloth|skin|13).
    # It is refused with its loop and domain so the ladder refines the region
    # -- never a closed seam counted as paired
    if kept.size:
        boundary_after = _boundary_edge_faces(state.F)
        has_boundary = np.array([any(k == u for (u, _v) in boundary_after) for k in kept.tolist()]) if boundary_after else np.zeros(len(kept), bool)
        if not has_boundary.all():
            refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                   f"loop {loop_id}: merging the domain {dom} ring's vertices onto the samples closed its boundary "
                   f"into interior edges ({int((~has_boundary).sum())} of {len(kept)} sample vertices have no boundary edge): "
                   f"a remeshed hole smaller than the sample spacing; refine this region",
                   loop_id=loop_id, domain=int(dom), vertices=kept[~has_boundary].tolist())
    return kept, np.array(sorted(keeper), dtype=np.int64)


def _monotone(params: np.ndarray) -> np.ndarray:
    """Isotonic (pool-adjacent-violators) non-decreasing fit of raw loop
    parameters along a ring's boundary order."""
    y = np.asarray(params, dtype=np.float64)
    blocks = [[float(v), 1] for v in y]
    out: list = []
    for b in blocks:
        out.append(b)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, w2 = out.pop(); v1, w1 = out.pop()
            out.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2])
    fit = np.concatenate([np.full(w, v) for v, w in out])
    for k in range(1, len(fit)):                     # strictly increasing for stable slots
        if fit[k] <= fit[k - 1]:
            fit[k] = fit[k - 1] + 1e-9
    return fit


def _ring_on_loop(state: ProjectedState, dom: int, loop_pts: np.ndarray, closed: bool, edge_m: float,
                  loop_index: int = -1):
    """The domain's boundary vertices within one edge of the loop, in
    boundary-chain order and oriented along the loop. A ring that touches the
    loop in one cyclic run yields that run (rotated so it does not straddle
    the ring's start); runs from several rings (a fan-split bow-tie, several
    components on one loop) are concatenated in loop order."""
    runs = []
    for cand in _loops.boundary_ring(state.F):
        sel = (state.domain[cand] == dom) & ~np.isin(cand, state.pinned)
        if state.loop_of is not None and loop_index >= 0:
            sel &= state.loop_of[cand] == loop_index          # assigned once, nearest loop of the domain
        elif sel.any():
            d = np.full(len(cand), np.inf)
            d[sel] = [np.linalg.norm(loop_pts - p, axis=1).min() for p in state.V[cand[sel]]]
            sel &= d <= MAX_RING_OFF_EDGES * edge_m
        if not sel.any():
            continue
        if sel.all():
            runs.append(cand)
            continue
        starts = np.flatnonzero(sel & ~np.roll(sel, 1))
        for st in starts.tolist():
            k, run = st, []
            while sel[k]:
                run.append(cand[k]); k = (k + 1) % len(cand)
            runs.append(np.asarray(run, dtype=np.int64))
            # the ring leaves this loop here: a NOTCH (it returns to this loop
            # having touched no other loop and not the outer cut) is a hole
            # at the interface and is refused; a departure to another loop or
            # to the cut is the ring's legitimate path
            gap = []
            while not sel[k]:
                gap.append(cand[k]); k = (k + 1) % len(cand)
            if gap and len(starts) > 1 and (state.loop_of is None or (state.loop_of[np.asarray(gap)] == -1).all()):
                refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                       f"domain {dom} ring is not contiguous along this loop: {len(gap)} boundary vertex(es) leave "
                       f"the loop and return (a notch of up to "
                       f"{max(np.linalg.norm(loop_pts - state.V[g], axis=1).min() for g in gap):.4f} m)",
                       domain=int(dom), vertices=[int(g) for g in gap[:50]])
    if not runs:
        return None
    L = float(_loops.polyline_lengths(np.vstack([loop_pts, loop_pts[:1]]) if closed else loop_pts)[-1])
    ordered = []
    for run in runs:
        raw = _loops.loop_params(state.V[run], loop_pts, closed)
        if len(run) > 1:
            step = np.diff(raw)
            # unwrap across the loop's origin (a closed loop; or an open loop
            # whose two ends meet at the crop cut, which a whole ring crosses)
            step = np.where(step < -0.5 * L, step + L, np.where(step > 0.5 * L, step - L, step))
            if np.sign(step).sum() < 0 or (np.sign(step).sum() == 0 and step.sum() < 0):
                run = run[::-1]; raw = raw[::-1]         # runs against the loop: reverse
        if len(run) > 2:
            # rotate so the run starts just after the loop's own wrap (the one
            # backward jump of more than half the loop); it then climbs 0 -> L
            jumps = np.diff(raw)
            if jumps.size and jumps.min() < -0.5 * L:
                k = int(np.argmin(jumps)) + 1
                run = np.roll(run, -k); raw = np.roll(raw, -k)
        ordered.append((float(np.median(raw)), run, float(raw.min()), float(raw.max())))
    # one domain touches one loop over ONE arc-length range per run: a run
    # whose range overlaps a longer run's is a stray (a sliver component
    # beside the main ring) and is not stitched here; it stays a boundary
    # of its own and is reported by the notch/junction checks if it matters
    ordered.sort(key=lambda t: -len(t[1]))
    kept = []
    for med, run, lo, hi in ordered:
        if any(lo <= h2 and hi >= l2 for _, _, l2, h2 in kept):
            continue
        kept.append((med, run, lo, hi))
    kept.sort(key=lambda t: t[0])
    ring = np.concatenate([r for _, r, _, _ in kept])
    return ring if ring.size >= 1 else None


def _boundary_edge_faces(F: np.ndarray) -> dict[tuple[int, int], int]:
    """{(u, v): face} for every boundary edge, keyed in BOTH directions."""
    table = mesh._edge_table(F)
    out: dict[tuple[int, int], int] = {}
    for (u, v), faces in table.items():
        if len(faces) == 1:
            out[(u, v)] = faces[0]; out[(v, u)] = faces[0]
    return out


def _fill_ring_slots(state: ProjectedState, ring: np.ndarray, slots: np.ndarray, *, n: int, samples: np.ndarray,
                     closed: bool, dom: int, index: DomainIndex, op_id: int, loop_id: str,
                     loop_index: int = -1) -> np.ndarray:
    """Every empty sample gets a NEW vertex at the exact sample point, made by
    splitting one of the ring's own boundary edges (the triangle on that edge
    becomes two). MEASURED (B0, 2026-09-12): QuadriFlow's boundary spacing is
    1.2-1.4x the nominal edge, so a remeshed ring carries fewer vertices than
    the loop's samples. The split is inside ONE domain; the new vertex is on
    the loop, which is on the domain's own patch boundary, so its
    correspondence is exact.

    The ring may be several RUNS: consecutive ring vertices joined by a
    boundary edge are one run; a break between runs is a JUNCTION -- two
    remeshed components of the domain meeting on one source loop (a fan-split
    bow-tie, a fragment beside a band) or an open loop's end at the outer cut.
    Empty samples inside a run split the edge between its vertices; empty
    samples at a junction are split off the two run ends' outward boundary
    edges, half each way, so every sample has exactly one vertex."""
    ring = [int(v) for v in ring]; slots = [int(s) for s in slots]
    V_new, origin_new, dom_new = [], [], []
    hist_v, hist_f, hist_b = [], [], []
    F = state.F.tolist(); owner_face = state.owner_face.tolist()
    nV = len(state.V)
    edge_faces = _boundary_edge_faces(state.F)
    by_slot: dict[int, int] = dict(zip(slots, ring))

    def split(u: int, v: int, s: int) -> int:
        """Split boundary edge (u, v) at samples[s]; returns the new vertex."""
        nonlocal nV
        f = edge_faces.pop((u, v)); edge_faces.pop((v, u), None)
        a, b, c = F[f]
        if u not in (a, b, c) or v not in (a, b, c):
            raise AssertionError(f"boundary edge map is stale: edge ({u}, {v}) -> face {f} = {F[f]}")
        x = nV; nV += 1
        V_new.append(samples[s]); dom_new.append(dom)
        dist, face, bary, _ = index.closest_in_domain(samples[s:s + 1], dom)
        origin_new.append(int(face[0])); hist_v.append(x); hist_f.append(int(face[0])); hist_b.append(bary[0])
        # the face on (u, v): replace v by x in it, and add (x, v, w) with the same winding
        w = ({a, b, c} - {u, v}).pop()
        tri = [a, b, c]
        tri[tri.index(v)] = x
        F[f] = tri
        i_u, i_x = tri.index(u), tri.index(x)
        F.append([x, v, w] if (i_x - i_u) % 3 == 1 else [v, x, w]); owner_face.append(owner_face[f])
        edge_faces[(u, x)] = f; edge_faces[(x, u)] = f
        edge_faces[(x, v)] = len(F) - 1; edge_faces[(v, x)] = len(F) - 1
        if (v, w) in edge_faces:                     # the face's third edge moved with v
            edge_faces[(v, w)] = len(F) - 1; edge_faces[(w, v)] = len(F) - 1
        by_slot[s] = x
        return x

    def outward(u: int, inward: int, s: int) -> int:
        """The boundary neighbour of `u` that is not `inward`; a one-vertex run
        has no inward side, so the neighbour nearer the sample to fill is
        taken."""
        others = sorted({w for (a, w) in edge_faces if a == u and w != inward})
        if len(others) > 1:
            others.sort(key=lambda w: float(np.linalg.norm(_vpos(w) - samples[s])))
            others = others[:1]
        if len(others) != 1:
            refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                   f"loop {loop_id}: domain {dom} ring vertex {u} has {len(others)} outward boundary edges at a run end",
                   loop_id=loop_id, domain=int(dom), vertices=[int(u)])
        return others[0]

    def _vpos(v: int) -> np.ndarray:
        return state.V[v] if v < len(state.V) else V_new[v - len(state.V)]

    def fill_forward(u: int, inward: int, missing: list[int]) -> None:
        for s in missing:
            v = outward(u, inward, s)
            inward, u = u, split(u, v, s)

    def fill_backward(v: int, inward: int, missing: list[int]) -> None:
        for s in missing:                          # missing is ordered towards v: fill from v outwards
            u = outward(v, inward, s)
            x = split(u, v, s)
            inward, v = v, x

    # runs: consecutive ring vertices joined by one boundary edge
    runs: list[list[int]] = [[0]]
    for i in range(1, len(ring)):
        if (ring[i - 1], ring[i]) in edge_faces:
            runs[-1].append(i)
        else:
            runs.append([i])
    if len(ring) < 1:
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", f"loop {loop_id}: domain {dom} has no boundary vertex left on the loop",
               loop_id=loop_id, domain=int(dom), samples=int(n))
    # inside every run
    for run in runs:
        for i, j in zip(run, run[1:]):
            u, v = ring[i], ring[j]
            for s in range(slots[i] + 1, slots[j]):
                u = split(u, v, s)
    # junctions between consecutive runs and, for a closed loop, across the
    # wrap (where the last and first vertices may share a boundary edge: then
    # the wrap is filled like the inside of a run)
    junctions = list(zip(runs, runs[1:]))
    if closed:
        junctions.append((runs[-1], runs[0]))
    for A, B in junctions:
        ia, ib = A[-1], B[0]
        pa, pb = slots[ia], slots[ib]
        if closed and pb <= pa:
            pb += n
        missing = [s % n for s in range(pa + 1, pb)]
        if not missing:
            continue
        if (ring[ia], ring[ib]) in edge_faces:
            u = ring[ia]
            for s in missing:
                u = split(u, ring[ib], s)
            continue
        k = len(missing) // 2
        fill_forward(ring[ia], ring[A[-2]] if len(A) > 1 else -1, missing[:k])
        fill_backward(ring[ib], ring[B[1]] if len(B) > 1 else -1, list(reversed(missing[k:])))
    if not closed:
        first, last = runs[0], runs[-1]
        before = list(range(slots[first[0]] - 1, -1, -1))
        after = list(range(slots[last[-1]] + 1, n))
        if before:
            fill_backward(ring[first[0]], ring[first[1]] if len(first) > 1 else -1, before)
        if after:
            fill_forward(ring[last[-1]], ring[last[-2]] if len(last) > 1 else -1, after)
    if not V_new:
        return np.array([by_slot[s] for s in range(n)], dtype=np.int64)
    return _commit(state, V_new, F, owner_face, origin_new, dom_new, hist_v, hist_f, hist_b, op_id, dom, loop_index, by_slot, n)


def _commit(state, V_new, F, owner_face, origin_new, dom_new, hist_v, hist_f, hist_b, op_id, dom, loop_index, by_slot, n):
    state.V = np.vstack([state.V, np.asarray(V_new)])
    state.F = np.asarray(F, dtype=np.int64); state.owner_face = np.asarray(owner_face, dtype=np.int64)
    state.origin_face = np.concatenate([state.origin_face, np.asarray(origin_new, dtype=np.int64)])
    state.domain = np.concatenate([state.domain, np.asarray(dom_new, dtype=np.int64)])
    if state.loop_of is not None:
        state.loop_of = np.concatenate([state.loop_of, np.full(len(V_new), int(loop_index), dtype=np.int64)])
    state.history.append(op_id, np.asarray(hist_v, dtype=np.int64), np.asarray(hist_f, dtype=np.int64),
                         np.asarray(hist_b), np.full(len(hist_v), int(dom)), np.zeros(len(hist_v)), np.zeros(len(hist_v)))
    missing = [s for s in range(n) if s not in by_slot]
    if missing:
        raise AssertionError(f"samples {missing[:8]} were left without a vertex")
    return np.array([by_slot[s] for s in range(n)], dtype=np.int64)


def pair_loops(state: ProjectedState, loop: BoundaryLoop, source_V, *, n: int, name: str,
               index: DomainIndex, radius_m: float, min_normal_dot: float,
               ambiguity_margin_m: float, tolerance_m: float, loop_index: int = -1) -> ProjectedState:
    source_V = np.asarray(source_V, dtype=np.float64)
    loop_pts = source_V[loop.vertices]
    samples = _loops.arclength_samples(loop_pts, n, loop.closed)
    total = float(_loops.polyline_lengths(np.vstack([loop_pts, loop_pts[:1]]) if loop.closed else loop_pts)[-1])
    edge_m = total / max(1, n - 1)
    op_id = state.next_op
    all_idx = np.arange(len(state.V))
    before_snap = snapshot.protected_snapshot(state.V, all_idx)
    rings_out = {}
    for dom in (loop.domain_a, loop.domain_b):
        # the domain's boundary vertices that LIE ON this loop: every not-yet-
        # pinned boundary vertex of the domain within ONE sample edge of the
        # loop (MEASURED, B0 2026-09-12: a remeshed ring sits up to an edge off
        # its source loop; half an edge left rings with gaps), in the order
        # they run ALONG THE DOMAIN'S BOUNDARY -- never sorted by their
        # closest point on the loop, which jumps about on a source loop that
        # is a sawtooth at texture scale -- with monotone arc-length
        # parameters fitted along that order
        ring = _ring_on_loop(state, dom, loop_pts, loop.closed, edge_m, loop_index)
        if ring is None:
            refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", f"loop {loop.loop_id}: no boundary ring of domain {dom} lies on it",
                   loop_id=loop.loop_id, domain=int(dom))
        params = _monotone(_loops.loop_params(state.V[ring], loop_pts, loop.closed))
        slot = np.clip(np.round(params / max(total, 1e-12) * (n if loop.closed else n - 1)).astype(int), 0, n - 1)
        moved = ring.copy()
        V = state.V
        for vtx, s in zip(ring.tolist(), slot.tolist()):
            V[vtx] = samples[s]
        faces = np.empty(len(moved), dtype=np.int64); barys = np.zeros((len(moved), 3))
        for k, vtx in enumerate(moved.tolist()):
            dist, f, b, c = index.closest_in_domain(V[vtx:vtx + 1], dom)
            if dist[0] > max(tolerance_m, edge_m * 0.5):
                refuse("PROJECTION_DOMAIN_AMBIGUOUS", f"loop {loop.loop_id}: sample point is {dist[0]:.4e} m from domain {dom}",
                       vertices=[vtx], op=op_id)
            faces[k] = f[0]; barys[k] = b[0]
        state.history.append(op_id, moved, faces, barys, state.domain[moved],
                             np.linalg.norm(V[moved] - state.V[moved], axis=1), np.zeros(len(moved)))
        state.origin_face[moved] = faces
        kept, kept_slots = _collapse_within_ring(state, ring, slot, rings_out, loop_id=loop.loop_id, dom=int(dom))
        rings_out[dom] = _fill_ring_slots(state, kept, kept_slots, n=n, samples=samples, closed=loop.closed,
                                          dom=dom, index=index, op_id=op_id, loop_id=loop.loop_id,
                                          loop_index=loop_index)
        if len(rings_out[dom]) != n:
            refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS",
                   f"loop {loop.loop_id}: domain {dom} ring has {len(rings_out[dom])} of {n} samples "
                   f"(remesh too coarse along the loop)", loop_id=loop.loop_id, domain=int(dom), samples=int(n))
    ring_a, ring_b = rings_out[loop.domain_a], rings_out[loop.domain_b]
    pair = InterfacePair(loop.loop_id, loop.domain_a, loop.domain_b, ring_a, ring_b, samples,
                         sealed.digest_of({"loop_id": loop.loop_id, "samples": samples.tolist(), "n": int(n)}))
    state.pairs.append(pair)
    state.pinned = np.union1d(state.pinned, np.concatenate([ring_a, ring_b]))
    state.log.append({"op": op_id, "name": name, "snapshot_before": before_snap,
                      "snapshot_after": snapshot.protected_snapshot(state.V, np.arange(len(state.V))),
                      "max_after_m": 0.0, "clipped": 0, "vertices": int(len(ring_a) + len(ring_b)),
                      "loop_id": loop.loop_id, "pair_digest": pair.digest, "samples": int(n)})
    state.next_op = op_id + 1
    return state
