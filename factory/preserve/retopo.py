# factory/preserve/retopo.py
"""Host driver for projected retopology (spec 3.4-3.7, API 9)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from factory.fidelity import sealed
from factory.preserve import domainindex, formats, items, loops, mesh, partition as P, snapshot, spike
from factory.preserve.exterior import ExteriorClassification
from factory.preserve.refusals import refuse
from factory.preserve.source import FrozenSource
from blender_scripts.authoring.preserve import project_after as PA
from blender_scripts.authoring.preserve import remesh as RM


@dataclass(frozen=True, slots=True)
class DensityRequests:
    edge_m_by_domain: dict
    edge_m_by_subregion: dict
    digest: str

    @classmethod
    def uniform(cls, edge_m: float, domains) -> "DensityRequests":
        by = {i: float(edge_m) for i in range(len(domains))}
        return cls(by, {}, sealed.digest_of({"by_domain": {str(k): v for k, v in by.items()},
                                             "by_subregion": {}}))


@dataclass(frozen=True, slots=True)
class RelaxBound:
    factor: float
    iterations: int
    max_step_fraction: float


@dataclass(frozen=True, slots=True)
class ProjectionDomain:
    radius_m: float
    min_normal_dot: float
    ambiguity_margin_m: float
    tolerance_m: float


@dataclass(frozen=True, slots=True)
class ProjectedCandidate:
    source_sha256: str
    exterior_digest: str
    partition_digest: str
    package_path: str
    package_digest: str
    history_digest: str
    log: tuple
    vertices: int
    faces: int
    straddling_faces: int
    digest: str


def retopologise_projected(frozen: FrozenSource, exterior: ExteriorClassification,
                           partition: P.DomainPartition, density: DensityRequests, symmetry,
                           domain: ProjectionDomain, relax_bound: RelaxBound, *,
                           probe_arrays: dict, probe_meta: dict, remesh: Callable,
                           assemble: Callable, out_dir: Path) -> ProjectedCandidate:
    if symmetry is not None:
        refuse("SYMMETRY_NOT_AUTHORISED", "no symmetry authorisation exists in this "
               "pipeline version; pass None", symmetry=repr(symmetry))
    if exterior.partition_digest != partition.digest or exterior.source_sha256 != frozen.sha256:
        refuse("SURFACE_CLASS_UNRESOLVED", "exterior, partition and source disagree")
    V, F = probe_arrays["V"], probe_arrays["F"]
    index = domainindex.DomainIndex(V, F, partition)
    areas = mesh.face_areas(V, F)
    patch_arrays, patches = {}, []
    for d, dname in enumerate(partition.domain_names):
        faces = P.faces_of(partition, d)
        if faces.size == 0:
            continue
        used = np.unique(F[faces])
        remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
        k = len(patches)
        # a patch that touches itself at a vertex is fan-split before the
        # remesher sees it (a topological split that moves no coordinate)
        Vp, Fp, _ = mesh.split_nonmanifold(V[used], remap[F[faces]])
        patch_arrays[f"V_{k}"] = Vp; patch_arrays[f"F_{k}"] = Fp
        edge = float(density.edge_m_by_domain[d])
        target = RM.target_faces(float(areas[faces].sum()), edge)
        patches.append({"name": dname, "domain": d, "faces_in_source": faces, "edge_m": edge,
                        "target_faces": target, "decimate_tris": int(max(1000, 4 * target))})
    out, _ = remesh(patch_arrays, {"patches": [{k: v for k, v in p.items()
                                                if k != "faces_in_source"} for p in patches],
                                   "source_sha256": frozen.sha256})
    states = [PA.operation_zero(out[f"Q_V_{k}"], out[f"Q_F_{k}"], p["faces_in_source"],
                                p["domain"], index, name=f"op0:{p['name']}")
              for k, p in enumerate(patches)]
    state = PA.merge_states(states)
    # every boundary vertex is given its loop ONCE (the nearest loop of its
    # carrier within MAX_RING_OFF_EDGES sample edges, or the outer cut)
    edge_min = min(density.edge_m_by_domain.values())
    cut_edges = mesh.boundary_edges(F)
    state = PA.assign_boundary_loops(state, [V[l.vertices] for l in partition.loops],
                                     [(l.domain_a, l.domain_b) for l in partition.loops],
                                     V[np.unique(cut_edges)] if len(cut_edges) else None,
                                     max_off_m=PA.MAX_RING_OFF_EDGES * edge_min)
    for li, loop in enumerate(partition.loops):
        edge = min(density.edge_m_by_domain[loop.domain_a], density.edge_m_by_domain[loop.domain_b])
        n = loops.resample_count(float(loops.polyline_lengths(V[loop.vertices])[-1]), edge)
        state = PA.pair_loops(state, loop, V, n=n, name=f"pair:{loop.loop_id}", index=index,
                              radius_m=domain.radius_m, min_normal_dot=domain.min_normal_dot,
                              ambiguity_margin_m=domain.ambiguity_margin_m,
                              tolerance_m=domain.tolerance_m, loop_index=li)
    pinned = np.union1d(state.pinned, state.protected)
    op = PA.relax_op(state.F, factor=relax_bound.factor, iterations=relax_bound.iterations,
                     max_step_m=relax_bound.max_step_fraction * edge_min, pinned=pinned)
    state = PA.project_after(state, f"relax:{relax_bound.factor}x{relax_bound.iterations}", op,
                             index, radius_m=domain.radius_m, min_normal_dot=domain.min_normal_dot,
                             ambiguity_margin_m=domain.ambiguity_margin_m,
                             tolerance_m=domain.tolerance_m)
    straddle = spike.straddling_faces(state)
    if straddle:
        refuse("OWNERSHIP_BOUNDARY_AMBIGUOUS", f"{straddle} candidate face(s) straddle domains",
               faces=straddle)
    all_idx = np.arange(len(state.V))
    if snapshot.protected_snapshot(state.V, all_idx) != state.log[-1]["snapshot_after"]:
        refuse("SNAPSHOT_MISMATCH", "the candidate's coordinates are not what the last "
               "operation logged")
    # Amendment 4: semantic classes ride inside their carriers; a fused item
    # keeps its class and provenance, stays present, and registers
    semantic = items.candidate_semantic(state, partition)
    item_reports = {}
    for si in range(len(partition.domain_names), len(partition.semantic_names)):
        name = partition.semantic_names[si]
        if not (partition.semantic_class == si).any():
            continue
        items.require_item_retained(partition, state.F, semantic, name, replacement=None)
        cov = items.item_coverage(V, F, partition, state, name)
        cov["provenance_intact"] = bool(items.provenance_intact(state, partition))
        if cov["max_m"] is None or cov["max_m"] > max(domain.tolerance_m, domain.ambiguity_margin_m):
            refuse("ITEM_REMOVED_WITHOUT_REPLACEMENT",
                   f"a source face of fused item {name!r} is off the candidate (bare patch)", coverage=cov)
        item_reports[name] = cov
    registration = items.semantic_registration(V, F, partition, state, band_m=PA.MAX_RING_OFF_EDGES * edge_min)
    out_dir = Path(out_dir)
    pkg = out_dir / "candidate"
    digest = formats.write_package(pkg, {
        "V": state.V, "F": state.F, "owner_face": state.owner_face,
        "origin_face": state.origin_face, "domain": state.domain, "semantic": semantic,
        "history": state.history.rows(), "protected": state.protected, "pinned": state.pinned,
        "pair_ring_a": np.concatenate([p.ring_a for p in state.pairs]) if state.pairs else np.zeros(0, np.int64),
        "pair_ring_b": np.concatenate([p.ring_b for p in state.pairs]) if state.pairs else np.zeros(0, np.int64)},
        {"kind": "preserve-candidate", "source_sha256": frozen.sha256,
         "exterior_digest": exterior.digest, "partition_digest": partition.digest,
         "density_digest": density.digest, "log": state.log,
         "history_digest": state.history.digest(), "symmetry": None,
         "pairs": [{"loop_id": p.loop_id, "n": int(len(p.ring_a)), "digest": p.digest} for p in state.pairs],
         "semantic_names": list(partition.semantic_names), "items": item_reports, "registration": registration,
         "relax_bound": asdict(relax_bound), "projection_domain": asdict(domain)})
    result = assemble(pkg, out_dir / "candidate.blend")
    if not result or not result.get("ok"):
        refuse("SNAPSHOT_MISMATCH", "the assemble stage did not report ok", result=result)
    cand_digest = sealed.digest_of({"schema": "af-preserve-projected-candidate/1",
                                    "package_digest": digest, "source_sha256": frozen.sha256})
    return ProjectedCandidate(frozen.sha256, exterior.digest, partition.digest, pkg.as_posix(),
                              digest, state.history.digest(), tuple(state.log),
                              int(len(state.V)), int(len(state.F)), 0, cand_digest)
