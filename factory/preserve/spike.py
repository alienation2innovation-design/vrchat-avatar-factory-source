# factory/preserve/spike.py
"""Delivery B0: prove domain isolation on real crops, or stop the plan.
Writes NO production candidate. The raw report stays under builds/; the
attestation is the committed evidence every consumer selects by digest."""
from __future__ import annotations

import hashlib
import subprocess
import json
from pathlib import Path
from typing import Callable

import numpy as np

from factory.fidelity import sealed
from factory.fidelity.identity import sha256_file
from factory.preserve import distance, domainindex, formats, loops, mesh, partition
from factory.preserve.refusals import Refused, refuse
from blender_scripts.authoring.preserve import project_after as PA
from blender_scripts.authoring.preserve import remesh as RM

CROPS = ("chest_beside_vest", "strand_beside_skin", "fold_beside_thigh", "front_back_near")
ATTESTATION_SCHEMA = "af-preserve-b0-attestation/1"
ATTESTED_CODE_FILES = ("factory/preserve/spike.py", "factory/preserve/partition.py", "factory/preserve/distance.py",
                       "factory/preserve/domainindex.py", "factory/preserve/loops.py", "factory/preserve/mesh.py",
                       "factory/preserve/items.py", "factory/preserve/density.py",
                       "blender_scripts/authoring/preserve/project_after.py",
                       "blender_scripts/authoring/preserve/remesh.py",
                       "blender_scripts/authoring/preserve_remesh_stage.py")


def straddling_faces(state: PA.ProjectedState) -> int:
    return int(sum(1 for face, owner in zip(state.F.tolist(), state.owner_face.tolist())
                   if any(state.domain[v] != owner for v in face)))


def _crop(arrays, crop_faces):
    F = arrays["F"][crop_faces]
    used = np.unique(F)
    remap = -np.ones(len(arrays["V"]), dtype=np.int64); remap[used] = np.arange(len(used))
    return arrays["V"][used], remap[F], arrays["face_class"][crop_faces]


def carrier_components(V, F, part) -> list:
    """The hash-bound sub-regions of the spike (Amendment 5): every connected
    component of every carrier, with its area and its INSCRIBED WIDTH on the
    exact source (twice the greatest geodesic distance of a face from the
    component's rim, plus one face step), the feature the initial density
    request of 3.3 is derived from."""
    import heapq
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    owner = np.asarray(part.owner_domain)
    indptr, indices = mesh.face_adjacency(F)
    cen = mesh.face_centroids(V, F); areas = mesh.face_areas(V, F)
    step = float(np.median(np.linalg.norm(cen[indices] - np.repeat(cen, np.diff(indptr), axis=0), axis=1))) if len(indices) else 0.0
    seen = np.zeros(len(F), dtype=bool)
    out = []
    counters: dict[int, int] = {}
    for start in range(len(F)):
        if seen[start] or owner[start] < 0:
            continue
        d = int(owner[start])
        stack, members = [start], []
        seen[start] = True
        while stack:
            x = stack.pop(); members.append(x)
            for j in indices[indptr[x]:indptr[x + 1]].tolist():
                if not seen[j] and owner[j] == d:
                    seen[j] = True; stack.append(j)
        members = np.array(sorted(members), dtype=np.int64)
        inside = np.zeros(len(F), dtype=bool); inside[members] = True
        rim = [f for f in members.tolist()
               if (indptr[f + 1] - indptr[f]) < 3 or (~inside[indices[indptr[f]:indptr[f + 1]]]).any()]
        dist = np.full(len(F), np.inf)
        heap = [(0.0, f) for f in rim]
        for f in rim:
            dist[f] = 0.0
        heapq.heapify(heap)
        while heap:
            d0, x = heapq.heappop(heap)
            if d0 > dist[x]:
                continue
            for j in indices[indptr[x]:indptr[x + 1]].tolist():
                if inside[j]:
                    nd = d0 + float(np.linalg.norm(cen[j] - cen[x]))
                    if nd < dist[j]:
                        dist[j] = nd; heapq.heappush(heap, (nd, j))
        depth = dist[members]
        width = 2.0 * float(depth[np.isfinite(depth)].max() if np.isfinite(depth).any() else 0.0) + step
        k = counters.get(d, 0); counters[d] = k + 1
        out.append({"region_id": f"{part.domain_names[d]}:{k}", "domain": d, "component": k,
                    "faces": members, "area_m2": float(areas[members].sum()), "width_m": float(width),
                    "sha256": hashlib.sha256(members.tobytes()).hexdigest()})
    out.sort(key=lambda c: (c["domain"], c["component"]))
    return out


def initial_edges(components: list, *, edge_m: float, feature_width_ratio: float) -> dict:
    """Spec 3.3 density requests for the spike: the starting edge, or the
    component's measured width over the declared ratio where that is finer."""
    return {c["region_id"]: float(min(edge_m, c["width_m"] / float(feature_width_ratio))) for c in components}


def _prepare(name: str, probe_arrays: dict, probe_meta: dict, crop_faces, rules: dict) -> dict:
    V, F, face_class = _crop(probe_arrays, np.asarray(crop_faces, dtype=np.int64))
    part = partition.partition_domains(probe_meta["source_sha256"], V, F, face_class, rules)
    index = domainindex.DomainIndex(V, F, part)
    cut_edges = mesh.boundary_edges(F)
    cut_points = V[np.unique(cut_edges)] if len(cut_edges) else None
    components = carrier_components(V, F, part)
    comp_of_face = np.full(len(F), -1, dtype=np.int64)
    for k, c in enumerate(components):
        comp_of_face[c["faces"]] = k
    # the two components every loop lies between (the faces on each side of its edges)
    loop_components = []
    for loop in part.loops:
        touching = np.flatnonzero(np.isin(F, loop.vertices).sum(axis=1) >= 2)
        side = {}
        for f in touching.tolist():
            if comp_of_face[f] >= 0:
                side.setdefault(int(part.owner_domain[f]), set()).add(int(comp_of_face[f]))
        loop_components.append(sorted({k for ks in side.values() for k in ks}))
    return {"name": name, "V": V, "F": F, "part": part, "index": index, "cut_points": cut_points,
            "components": components, "comp_of_face": comp_of_face, "loop_components": loop_components}


def _patches(ctx: dict, edges: dict) -> tuple[dict, list]:
    """One remesh patch per carrier component (fan-split to manifold; a
    topological split that moves no coordinate) at that component's edge."""
    V, F = ctx["V"], ctx["F"]
    patch_arrays, patches = {}, []
    for k, c in enumerate(ctx["components"]):
        faces = c["faces"]
        used = np.unique(F[faces])
        remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
        Vp, Fp, _ = mesh.split_nonmanifold(V[used], remap[F[faces]])
        patch_arrays[f"V_{k}"] = Vp; patch_arrays[f"F_{k}"] = Fp
        edge = float(edges[c["region_id"]])
        target = RM.target_faces(c["area_m2"], edge)
        patches.append({"name": c["region_id"], "domain": int(c["domain"]), "faces_in_source": faces,
                        "region_id": c["region_id"], "faces_sha256": c["sha256"], "edge_m": edge,
                        "target_faces": target, "decimate_tris": int(max(1000, 4 * target))})
    return patch_arrays, patches


def _remesh_changed(ctx: dict, patches: list, patch_arrays: dict, edges: dict, remesh: Callable, cache: dict,
                    tag: str, timeout_s: float | None = None) -> tuple[dict, dict]:
    """Remesh only the components whose edge is not what the cache holds;
    return the assembled `out` (every patch) and the remesh meta per patch."""
    todo = [k for k, p in enumerate(patches) if cache.get(p["region_id"], {}).get("edge_m") != p["edge_m"]]
    if todo:
        sub_arrays = {}
        for j, k in enumerate(todo):
            sub_arrays[f"V_{j}"] = patch_arrays[f"V_{k}"]; sub_arrays[f"F_{j}"] = patch_arrays[f"F_{k}"]
        sub_meta = {"patches": [{kk: v for kk, v in patches[k].items() if kk != "faces_in_source"} for k in todo],
                    "tag": tag}
        if timeout_s is not None:
            sub_meta["timeout_s"] = float(timeout_s)
        try:
            out, rmeta = remesh(sub_arrays, sub_meta)
        except Refused:
            raise
        except Exception as exc:                      # a remesher that timed out, crashed or refused its job
            refuse("QUALITY_MASTER_DENSITY_UNRESOLVED",
                   f"the remesher failed at {tag} for {len(todo)} patch(es): {type(exc).__name__}: {str(exc)[:300]}",
                   limit="remesh", tag=tag, patches=[patches[k]["region_id"] for k in todo])
        results = rmeta.get("results", [])
        for j, k in enumerate(todo):
            cache[patches[k]["region_id"]] = {
                "edge_m": patches[k]["edge_m"], "Q_V": np.asarray(out[f"Q_V_{j}"]), "Q_F": np.asarray(out[f"Q_F_{j}"]),
                "Q_QUADS": np.asarray(out.get(f"Q_QUADS_{j}", np.zeros((0, 4), np.int64))),
                "meta": results[j] if j < len(results) else {}, "artifact_digest": rmeta.get("digest"), "tag": tag}
    assembled, metas = {}, {}
    for k, p in enumerate(patches):
        c = cache[p["region_id"]]
        assembled[f"Q_V_{k}"] = c["Q_V"]; assembled[f"Q_F_{k}"] = c["Q_F"]; assembled[f"Q_QUADS_{k}"] = c["Q_QUADS"]
        metas[p["region_id"]] = {"edge_m": c["edge_m"], "artifact_digest": c["artifact_digest"], "tag": c["tag"],
                                 "quads": int(len(c["Q_QUADS"])), "faces": int(len(c["Q_F"])),
                                 "output_density_faces_per_m2": float(len(c["Q_F"]) / max(ctx["components"][k]["area_m2"], 1e-12)),
                                 "remesh": c["meta"]}
    return assembled, metas


def _evaluate(ctx: dict, out: dict, patches: list, edges: dict, *, radius_m: float, min_normal_dot: float,
              ambiguity_margin_m: float, tolerance_m: float) -> dict:
    """Steps 3-6 of 3.4 plus the Amendment 4 item checks on one remesh; every
    failure is attributed to the carrier components (sub-regions) it lies in."""
    name, V, F, part, index = ctx["name"], ctx["V"], ctx["F"], ctx["part"], ctx["index"]
    cut_points, comp_of_face = ctx["cut_points"], ctx["comp_of_face"]
    edge_min = float(min(edges.values())) if edges else 0.0
    failing: set[str] = set()
    region_of = {k: p["region_id"] for k, p in enumerate(patches)}
    # spec 3.11 / 3.4 item 6: a remeshed vertex whose RAW position (before
    # operation zero) is closer to another domain's faces than to its own
    # patch by more than the margin is AMBIGUOUS; it is refused, never
    # assigned. The nearest face in every other domain is evidence only.
    # A BOUNDARY vertex of the patch within MAX_RING_OFF_EDGES sample edges of
    # one of the patch's own loops is not judged here: the stitch (pair_loops)
    # places it ON the loop, a source polyline both domains share, or refuses it.
    ambiguous, ambiguous_evidence, deferred = 0, [], 0
    for k, p in enumerate(patches):
        Vq = np.asarray(out[f"Q_V_{k}"], dtype=np.float64)
        Fq = np.asarray(out[f"Q_F_{k}"], dtype=np.int64)
        edge = float(p["edge_m"])
        own = index.closest_in_domain(Vq, int(p["domain"]), candidate_faces=p["faces_in_source"])[0]
        # another domain matters only when it is nearer than own + margin: the
        # search is bounded there (inf = nothing competes)
        other = index.nearest_other_domain(Vq, int(p["domain"]), max_m=own + ambiguity_margin_m)
        on_ring = np.zeros(len(Vq), dtype=bool)
        for ring in loops.boundary_ring(Fq):
            on_ring[ring] = True
        near_loop = np.zeros(len(Vq), dtype=bool)
        ring_idx = np.flatnonzero(on_ring)
        for loop in part.loops:
            if int(p["domain"]) not in (loop.domain_a, loop.domain_b) or not ring_idx.size:
                continue
            lp = V[loop.vertices]
            d = np.array([np.linalg.norm(lp - q, axis=1).min() for q in Vq[ring_idx]])
            near_loop[ring_idx[d <= PA.MAX_RING_OFF_EDGES * edge]] = True
        deferred += int(near_loop.sum())
        amb = np.flatnonzero((other + ambiguity_margin_m < own) & ~near_loop)
        if amb.size:
            ambiguous += int(amb.size); failing.add(region_of[k])
            ambiguous_evidence.append({"patch": p["name"], "vertices": int(amb.size),
                                       "max_own_m": float(own[amb].max()), "min_other_m": float(other[amb].min()),
                                       "edge_m": edge,
                                       "sample": amb[:20].tolist()})
    states = [PA.operation_zero(out[f"Q_V_{k}"], out[f"Q_F_{k}"], p["faces_in_source"], p["domain"], index,
                                name=f"{name}:{p['name']}") for k, p in enumerate(patches)]
    owners_match = True
    for k, (st, p) in enumerate(zip(states, patches)):
        if not ((st.domain == p["domain"]).all() and np.isin(st.origin_face, p["faces_in_source"]).all()):
            owners_match = False; failing.add(region_of[k])
    merged = PA.merge_states(states)
    interior = np.ones(len(merged.V), dtype=bool)
    for ring in loops.boundary_ring(merged.F):
        interior[ring] = False
    other_all = np.concatenate([index.nearest_other_domain(st.V, int(p["domain"]), max_m=ambiguity_margin_m)
                                for st, p in zip(states, patches)])
    closer = int(((other_all < ambiguity_margin_m) & interior).sum())      # evidence only (spec 3.11)
    # every boundary vertex is given its loop ONCE: the nearest loop of its
    # domain, or the crop's outer cut (never stitched) when that is nearer
    merged = PA.assign_boundary_loops(merged, [V[l.vertices] for l in part.loops],
                                      [(l.domain_a, l.domain_b) for l in part.loops], cut_points,
                                      max_off_m=PA.MAX_RING_OFF_EDGES * edge_min)
    pairs, refused, evidence = [], 0, []
    for li, loop in enumerate(part.loops):
        comps = ctx["loop_components"][li]
        loop_edge = min([edges[ctx["components"][k]["region_id"]] for k in comps] or [edge_min])
        n = loops.resample_count(float(loops.polyline_lengths(V[loop.vertices])[-1]), loop_edge)
        try:
            merged = PA.pair_loops(merged, loop, V, n=n, name=f"pair:{loop.loop_id}", index=index,
                                   radius_m=radius_m, min_normal_dot=min_normal_dot,
                                   ambiguity_margin_m=ambiguity_margin_m, tolerance_m=tolerance_m,
                                   loop_index=li)
            pair = merged.pairs[-1]
            ok = bool(np.allclose(merged.V[pair.ring_a], merged.V[pair.ring_b])) and len(pair.ring_a) == n == len(pair.ring_b)
            pairs.append({"loop_id": pair.loop_id, "n": int(n), "coincident": ok,
                          "ring_a": int(len(pair.ring_a)), "ring_b": int(len(pair.ring_b))})
            if not ok:
                failing.update(ctx["components"][k]["region_id"] for k in comps)
        except Refused as exc:
            refused += 1
            evidence.append({"loop": loop.loop_id, "code": exc.code, "why": exc.why, "evidence": dict(exc.evidence)})
            failing.update(ctx["components"][k]["region_id"] for k in comps)
    straddle = straddling_faces(merged)
    if straddle:
        bad = [f for f, (face, ownr) in enumerate(zip(merged.F.tolist(), merged.owner_face.tolist()))
               if (merged.domain[face] != ownr).any()]
        for f in bad[:2000]:
            for v in merged.F[f]:
                failing.add(ctx["components"][int(comp_of_face[merged.origin_face[v]])]["region_id"])
    # Amendment 4: every semantic class rides inside its carrier; a fused
    # item must keep its class and source-face provenance, stay visibly
    # present (every source item face on the candidate surface within the
    # projection tolerance), and register with its source class away from
    # class boundaries (a band of MAX_RING_OFF_EDGES sample edges)
    from factory.preserve import items as _items
    sem_v = _items.candidate_semantic(merged, part)
    semantic_counts = {nm: int((sem_v == si).sum()) for si, nm in enumerate(part.semantic_names)}
    item_reports, item_why = {}, []
    carriers = len(part.domain_names)
    # the band per SOURCE FACE: two edges of the component that remeshed it
    face_edge = np.full(len(F), edge_min)
    for c in ctx["components"]:
        face_edge[c["faces"]] = float(edges[c["region_id"]])
    band = PA.MAX_RING_OFF_EDGES * face_edge
    for si in range(carriers, len(part.semantic_names)):
        item_name = part.semantic_names[si]
        if not (part.semantic_class == si).any():
            continue
        cov = _items.item_coverage(V, F, part, merged, item_name, cut_points=cut_points, cut_band_m=band)
        try:
            cov["provenance_intact"] = bool(_items.provenance_intact(merged, part))
        except Refused as exc:
            cov["provenance_intact"] = False; cov["provenance_refusal"] = {"code": exc.code, "why": exc.why}
        item_reports[item_name] = cov
        src = np.flatnonzero(part.semantic_class == si)
        if cov["candidate_faces"] == 0 or cov["max_m"] is None:
            item_why.append(f"fused item {item_name!r}: {cov['source_faces']} source faces, no candidate face carries it")
            failing.update(ctx["components"][k]["region_id"] for k in np.unique(comp_of_face[src]) if k >= 0)
        elif (cov.get("max_m_away_from_cut") if cov.get("max_m_away_from_cut") is not None else cov["max_m"]) > max(tolerance_m, ambiguity_margin_m):
            item_why.append(f"fused item {item_name!r}: a source face away from the crop cut is "
                            f"{cov.get('max_m_away_from_cut', cov['max_m']):.4e} m off the candidate (bare patch)")
            # the components of the uncovered item faces
            cen = mesh.face_centroids(V, F)[src]
            dist_index = distance.TriangleIndex(np.asarray(merged.V, dtype=np.float64), np.asarray(merged.F, dtype=np.int64))
            dd = dist_index.closest(cen)[0]
            far = src[dd > max(tolerance_m, ambiguity_margin_m)]
            failing.update(ctx["components"][k]["region_id"] for k in np.unique(comp_of_face[far]) if k >= 0)
        if not cov["provenance_intact"]:
            item_why.append(f"fused item {item_name!r}: provenance lost")
            failing.update(ctx["components"][k]["region_id"] for k in np.unique(comp_of_face[src]) if k >= 0)
    registration = _items.semantic_registration(V, F, part, merged, band_m=band)
    for class_name, rep in registration.items():
        if rep.get("faces") and rep["agreement"] < 1.0:
            item_why.append(f"semantic registration of {class_name!r} is {rep['agreement']:.4f} over {rep['faces']} interior source faces")
            bad = np.asarray(rep.get("disagreeing_source_faces", []), dtype=np.int64)
            failing.update(ctx["components"][k]["region_id"] for k in np.unique(comp_of_face[bad]) if k >= 0)
    why = []
    if not owners_match:
        why.append("a vertex's owner is not the patch it was remeshed in")
    if straddle:
        why.append(f"{straddle} face(s) straddle two domains")
    if ambiguous:
        why.append(f"{ambiguous} remeshed vertex(es) were ambiguous (closer to another domain than to their own "
                   f"patch by more than {ambiguity_margin_m} m) and were refused, not assigned")
    if len(pairs) != len(part.loops) or not all(p["coincident"] for p in pairs):
        why.append(f"{len(part.loops) - len(pairs)} loop(s) could not be paired or rings are not coincident")
    why.extend(item_why)
    return {"crop": name, "vertices": int(len(merged.V)), "faces": int(len(merged.F)),
            "edge_m_by_subregion": dict(edges), "semantic_counts": semantic_counts,
            "items": item_reports, "registration": registration,
            "unowned_source_faces": int((part.owner_domain < 0).sum()),      # unresolved: refused downstream (2.2), not remeshed here
            "collapsed_samples": sum(len(e.get("collapsed_samples", [])) for e in merged.log if isinstance(e, dict)),
            "owners_match_patch": bool(owners_match), "straddling_faces": int(straddle),
            "closer_to_other_domain": closer, "ambiguous_vertices": ambiguous,
            "boundary_deferred_to_stitch": int(deferred),
            "ambiguous_vertex_evidence": ambiguous_evidence, "pairs": pairs, "ambiguous_refused": refused,
            "ambiguity_evidence": evidence, "loops": [l.loop_id for l in part.loops],
            "failing_regions": sorted(failing),
            "pass": not why, "why": "; ".join(why) or "domain isolation held"}


def run_crop(name: str, probe_arrays: dict, probe_meta: dict, crop_faces, rules: dict, *,
             remesh: Callable, edge_m: float, radius_m: float, min_normal_dot: float,
             ambiguity_margin_m: float, tolerance_m: float) -> dict:
    """One remesh of every carrier component at ONE edge (the unit tests'
    path and the building block of the ladder)."""
    ctx = _prepare(name, probe_arrays, probe_meta, crop_faces, rules)
    edges = {c["region_id"]: float(edge_m) for c in ctx["components"]}
    patch_arrays, patches = _patches(ctx, edges)
    out, _ = _remesh_changed(ctx, patches, patch_arrays, edges, remesh, {}, "uniform")
    return _evaluate(ctx, out, patches, edges, radius_m=radius_m, min_normal_dot=min_normal_dot,
                     ambiguity_margin_m=ambiguity_margin_m, tolerance_m=tolerance_m)


#: the spike's invariants as ladder rows: exact, so their repeatability is 0
B0_ROWS = ("owners_match", "straddling_faces", "ambiguous_vertices", "loops_unpaired", "items_ok", "registration_ok")


def run_crop_adaptive(name: str, probe_arrays: dict, probe_meta: dict, crop_faces, rules: dict, *,
                      remesh: Callable, edge_m: float, radius_m: float, min_normal_dot: float,
                      ambiguity_margin_m: float, tolerance_m: float, ladder: dict) -> dict:
    """Amendment 5: the spike under the production density mechanism. The
    carrier components are the sub-regions; each starts at the 3.3 request
    `min(edge_m, width / feature_width_ratio)`; the 6.6 ladder refines only
    failing components by `refine_factor`, records every level (requested
    edge, output density, artifact digest, measurements, failure reasons),
    selects the lowest level whose invariants hold and confirms it with the
    next level; the declared limits end it with STOP."""
    from factory.preserve import density as _density
    ctx = _prepare(name, probe_arrays, probe_meta, crop_faces, rules)
    comps = ctx["components"]
    start = initial_edges(comps, edge_m=edge_m, feature_width_ratio=float(ladder["feature_width_ratio"]))
    cache: dict = {}
    level_records: list = []
    results_by_level: dict = {}
    import time as _time
    started = _time.time()

    class _Regions:
        regions = tuple(type("R", (), {"region_id": c["region_id"]})() for c in comps)

    def produce(edge_by_region):
        lvl = len(level_records)
        t_patch = _time.time()
        patch_arrays, patches = _patches(ctx, edge_by_region)
        remaining = max(60.0, float(ladder["wall_clock_s"]) - (_time.time() - started))
        t_remesh = _time.time()
        out, metas = _remesh_changed(ctx, patches, patch_arrays, edge_by_region, remesh, cache, f"level{lvl}",
                                     timeout_s=remaining)
        t_eval = _time.time()
        result = _evaluate(ctx, out, patches, edge_by_region, radius_m=radius_m, min_normal_dot=min_normal_dot,
                           ambiguity_margin_m=ambiguity_margin_m, tolerance_m=tolerance_m)
        record = {"level": lvl, "requested_edge_m": dict(edge_by_region),
                  "seconds": {"patches": round(t_remesh - t_patch, 1), "remesh": round(t_eval - t_remesh, 1),
                              "evaluate": round(_time.time() - t_eval, 1)},
                  "output_density": {r: m["output_density_faces_per_m2"] for r, m in metas.items()},
                  "artifact_digest": {r: m["artifact_digest"] for r, m in metas.items()},
                  "remesh": {r: {k: v for k, v in m.items() if k != "remesh"} for r, m in metas.items()},
                  "measurements": {"ambiguous_vertices": result["ambiguous_vertices"],
                                   "straddling_faces": result["straddling_faces"],
                                   "loops_paired": len(result["pairs"]), "loops": len(result["loops"]),
                                   "items": {k: {x: v.get(x) for x in ("candidate_faces", "p95_m", "max_m",
                                                                        "p95_m_away_from_cut", "max_m_away_from_cut",
                                                                        "provenance_intact")}
                                             for k, v in result["items"].items()},
                                   "registration": {k: v.get("agreement") for k, v in result["registration"].items()}},
                  "failure_reasons": result["why"] if not result["pass"] else "", "failing_regions": result["failing_regions"]}
        level_records.append(record)
        results_by_level[lvl] = result
        return result, {"faces": result["faces"], "record": record}

    def evaluate(result, extras):
        rows = []
        vals = {"owners_match": 0.0 if result["owners_match_patch"] else 1.0,
                "straddling_faces": float(result["straddling_faces"]),
                "ambiguous_vertices": float(result["ambiguous_vertices"]),
                "loops_unpaired": float(len(result["loops"]) - sum(1 for p in result["pairs"] if p["coincident"])),
                "items_ok": 0.0 if not any(w.startswith("fused item") for w in result["why"].split("; ")) else 1.0,
                "registration_ok": 0.0 if "registration" not in result["why"] else 1.0}
        for c in comps:
            for key, v in vals.items():
                rows.append({"measure": "b0", "key": key, "region_id": c["region_id"], "value": v})
        failing = list(result["failing_regions"]) if not result["pass"] else []
        if not result["pass"] and not failing:
            failing = [c["region_id"] for c in comps]        # a crop-wide failure names every region
        return rows, failing

    repeatability = {"b0": {c["region_id"]: {k: 0.0 for k in B0_ROWS} for c in comps}}
    limits = _density.ResourceLimits(int(ladder["max_levels"]), int(ladder["max_candidate_faces"]),
                                     float(ladder["wall_clock_s"]))
    doc = {"crop": name, "components": [{k: (v if k != "faces" else int(len(v))) for k, v in c.items()}
                                          for c in comps],
           "initial_edge_m": start, "ladder_params": dict(ladder), "buffers": "not part of B0 (spec 7 is Delivery E)"}
    try:
        # the ladder wants ONE initial edge; the per-component requests are
        # installed by seeding its edge map through the first produce call
        selection = _density.select_quality_density(
            source_sha256=probe_meta["source_sha256"], subregions=_Regions(), initial_edge_m=start,
            refine_factor=float(ladder["refine_factor"]), produce=produce, evaluate=evaluate,
            buffers_ok=lambda surface, extras: True, repeatability=repeatability, limits=limits)
    except Refused as exc:
        # every level that completed is evidence, whether the ladder stopped
        # at a declared limit or the remesher failed inside a level
        lvls = [{"level": rec["level"], "edge_m_by_subregion": rec["requested_edge_m"],
                 "faces": results_by_level[rec["level"]]["faces"], "failing_regions": rec["failing_regions"],
                 "record": rec} for rec in level_records]
        doc.update({"ladder": {"levels": lvls, "selected_level": None, "converged": False,
                               "refusal": {"code": exc.code, "why": exc.why, "limit": exc.evidence.get("limit"),
                                           "evidence": {k: v for k, v in exc.evidence.items() if k != "levels"}}},
                    "result": results_by_level.get(len(level_records) - 1),
                    "pass": False, "why": f"the ladder did not converge: {exc.why}"})
        return doc
    from dataclasses import asdict as _asdict
    chosen = results_by_level[selection.selected_level]
    doc.update({"ladder": {"levels": [dict(_asdict(lv), record=level_records[lv.level]) for lv in selection.levels],
                           "selected_level": int(selection.selected_level), "converged": bool(selection.converged),
                           "selection_digest": selection.digest},
                "result": chosen, "pass": bool(chosen["pass"]) and bool(selection.converged),
                "why": chosen["why"] if chosen["pass"] else chosen["why"]})
    return doc


def verdict(results: list) -> str:
    return "PASS" if results and all(r["pass"] for r in results) else "STOP"


def write_report(path: Path, results: list, *, probe_digest: str, rules_sha256: str, crops_sha256: str) -> str:
    doc = sealed.seal({"schema": "af-preserve-spike-report/1", "crops": results, "verdict": verdict(results),
                       "probe_digest": probe_digest, "rules_sha256": rules_sha256, "crops_sha256": crops_sha256,
                       "writes_production_candidate": False})
    Path(path).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return doc["digest"]


class RepoGit:
    """The three git facts the attestation binds, from the real repository."""

    def __init__(self, repo_root: Path):
        self.repo_root = Path(repo_root)

    def _run(self, *args) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(self.repo_root), capture_output=True)

    def head(self) -> str:
        return self._run("rev-parse", "HEAD").stdout.decode().strip()

    def blob(self, commit: str, rel: str):
        done = self._run("show", f"{commit}:{rel}")
        return done.stdout if done.returncode == 0 else None

    def is_ancestor(self, commit: str, head: str) -> bool:
        return self._run("merge-base", "--is-ancestor", commit, head).returncode == 0


def pinned_blender_identity(repo_root: Path) -> dict:
    """The Blender the pin names, as it is NOW: exe path, exe sha256, version and build hash."""
    import tomllib
    exe = tomllib.loads((Path(repo_root) / "config" / "factory.toml").read_text("utf-8"))["blender"]["exe"]
    done = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=120)
    version = build_hash = None
    for line in done.stdout.splitlines():
        if line.startswith("Blender "):
            version = line.split()[1]
        if line.strip().lower().startswith("build hash:"):
            build_hash = line.split(":", 1)[1].strip()
    if not version or not build_hash:
        refuse("B0_EVIDENCE_INVALID", f"{exe} --version reported no version/build hash")
    return {"exe": exe, "exe_sha256": sha256_file(Path(exe)), "version": version, "build_hash": build_hash}


def _check_code_at_commit(doc_or_files: dict, git_commit: str, repo_root: Path, git, *, where: str) -> None:
    for rel, want in doc_or_files.items():
        blob = git.blob(git_commit, rel)
        if blob is None or hashlib.sha256(blob).hexdigest() != want:
            refuse("B0_EVIDENCE_INVALID", f"{rel} at commit {git_commit[:12]} is not the attested code ({where})", file=rel)
        p = Path(repo_root) / rel
        if not p.is_file() or sha256_file(p) != want:
            refuse("B0_EVIDENCE_INVALID", f"{rel} in the working tree differs from the code the spike attested; re-run B0",
                   file=rel)


def write_attestation(*, out_path: Path, report_path: Path, report_digest: str, probe_package: Path,
                      crops_path: Path, rules_path: Path, repo_root: Path, blender: dict, git_commit: str,
                      git=None) -> dict:
    repo_root = Path(repo_root)
    git = git or RepoGit(repo_root)
    if git_commit != git.head():
        refuse("B0_EVIDENCE_INVALID", f"the attestation must be written from HEAD; {git_commit[:12]} is not HEAD "
               f"{git.head()[:12]} — commit the B0 implementation first, then run B0")
    files = {rel: sha256_file(repo_root / rel) for rel in ATTESTED_CODE_FILES}
    _check_code_at_commit(files, git_commit, repo_root, git, where="the working tree is not the committed code")
    for key in ("exe", "exe_sha256", "version", "build_hash"):
        if not blender.get(key):
            refuse("B0_EVIDENCE_INVALID", f"the Blender identity lacks {key}")
    report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    if sealed.verify_digest(report) != report_digest or report.get("verdict") != "PASS":
        refuse("B0_EVIDENCE_INVALID", f"the raw report is not a sealed PASS report (verdict {report.get('verdict')!r})")
    crops = json.loads(Path(crops_path).read_text(encoding="utf-8"))
    _, probe_meta = formats.read_package(Path(probe_package))
    if crops.get("probe_digest") != probe_meta["digest"] or report.get("probe_digest") != probe_meta["digest"]:
        refuse("B0_EVIDENCE_INVALID", "crops, report and probe package do not name the same probe digest")
    per_crop = {}
    for r in report["crops"]:
        res = r.get("result") or r                      # an adaptive crop nests the selected level's result
        row = {k: res[k] for k in ("pass", "vertices", "faces", "straddling_faces",
                                   "closer_to_other_domain", "ambiguous_vertices", "pairs", "why")}
        row["pass"] = bool(r["pass"])
        if "ladder" in r:
            row["ladder"] = {"selected_level": r["ladder"].get("selected_level"), "levels": len(r["ladder"]["levels"]),
                             "converged": r["ladder"].get("converged"),
                             "edge_m_by_subregion": res.get("edge_m_by_subregion")}
        per_crop[r["crop"]] = row
    if set(per_crop) != set(CROPS):
        refuse("B0_EVIDENCE_INVALID", f"report covers {sorted(per_crop)}, not {list(CROPS)}")
    doc = {"schema": ATTESTATION_SCHEMA,
           "raw_report": {"path": Path(report_path).resolve().relative_to(repo_root.resolve()).as_posix(),
                          "sha256": sha256_file(report_path), "digest": report_digest},
           "probe_package": {"path": Path(probe_package).resolve().relative_to(repo_root.resolve()).as_posix(),
                             "digest": probe_meta["digest"],
                             "npz_sha256": sha256_file(Path(probe_package).with_suffix(".npz")),
                             "sidecar_sha256": sha256_file(Path(probe_package).with_suffix(".json"))},
           "crops": {name: crops["crops"][name]["sha256"] for name in CROPS},
           "crops_file_sha256": sha256_file(crops_path), "ownership_rules_sha256": sha256_file(rules_path),
           "code": {"git_commit": git_commit, "files": files},
           "blender": dict(blender), "per_crop": per_crop, "verdict": report["verdict"]}
    sealed.seal(doc)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return doc


def load_attestation(path: Path, repo_root: Path, *, expected_digest: str | None = None, git=None,
                     blender: dict | None = None) -> dict:
    path = Path(path); repo_root = Path(repo_root)
    git = git or RepoGit(repo_root)
    if not path.is_file():
        refuse("B0_EVIDENCE_INVALID", f"no B0 attestation at {path}; Delivery B0 has not produced committed evidence")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != ATTESTATION_SCHEMA:
        refuse("B0_EVIDENCE_INVALID", f"{path} is not a B0 attestation")
    try:
        digest = sealed.verify_digest(doc)
    except Exception as exc:
        refuse("B0_EVIDENCE_INVALID", f"attestation seal broken: {exc}")
    if expected_digest is not None and digest != expected_digest:
        refuse("B0_EVIDENCE_INVALID", "the attestation is not the one this consumer was configured with",
               expected=expected_digest, actual=digest)
    if doc.get("verdict") != "PASS":
        refuse("B0_EVIDENCE_INVALID", f"B0 verdict is {doc.get('verdict')!r}")
    commit = doc["code"]["git_commit"]
    _check_code_at_commit(doc["code"]["files"], commit, repo_root, git, where="the attested commit does not carry it")
    if not git.is_ancestor(commit, git.head()):
        refuse("B0_EVIDENCE_INVALID", f"attested commit {commit[:12]} is not an ancestor of HEAD {git.head()[:12]}; "
               f"this branch does not contain the code B0 ran", commit=commit)
    now = blender if blender is not None else pinned_blender_identity(repo_root)
    for key in ("exe_sha256", "version", "build_hash"):
        if now.get(key) != doc["blender"].get(key):
            refuse("B0_EVIDENCE_INVALID", f"the pinned Blender changed ({key}: attested {doc['blender'].get(key)!r}, "
                   f"now {now.get(key)!r}); re-run B0", key=key)
    for key, rel in (("crops_file_sha256", "contracts/preserve/lord-z/spike-crops.json"),
                     ("ownership_rules_sha256", "contracts/preserve/lord-z/ownership-rules.json")):
        p = repo_root / rel
        if not p.is_file() or sha256_file(p) != doc[key]:
            refuse("B0_EVIDENCE_INVALID", f"{rel} differs from the attested file", file=rel)
    rp = repo_root / doc["raw_report"]["path"]
    if rp.is_file() and sha256_file(rp) != doc["raw_report"]["sha256"]:
        refuse("B0_EVIDENCE_INVALID", "the raw report on this machine does not match the attestation")
    pp = repo_root / doc["probe_package"]["path"]
    if pp.with_suffix(".npz").is_file() and sha256_file(pp.with_suffix(".npz")) != doc["probe_package"]["npz_sha256"]:
        refuse("B0_EVIDENCE_INVALID", "the probe package on this machine does not match the attestation")
    return doc
