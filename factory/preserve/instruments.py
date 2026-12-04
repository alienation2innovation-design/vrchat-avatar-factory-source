# factory/preserve/instruments.py
"""Local fidelity measures (spec 6.3). Pure numpy; every result carries its scope."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from factory.preserve import mesh
from factory.preserve.distance import TriangleIndex
from factory.preserve.subregions import SubRegion
from factory.preserve.controls import area_weighted_points  # one sampler for controls and measures


@dataclass(frozen=True, slots=True)
class Surface:
    V: np.ndarray
    F: np.ndarray
    origin_face: np.ndarray | None


@dataclass(frozen=True, slots=True)
class MeasureContext:
    samples: int
    seed: int
    feature: dict
    cameras: tuple


@dataclass(frozen=True, slots=True)
class MeasureResult:
    measure: str
    region_id: str
    values: dict
    scope: dict
    applicable: bool = True


MEASURES: dict[str, Callable] = {}


def _register(name: str):
    def deco(fn):
        MEASURES[name] = fn
        return fn
    return deco


def _candidate_faces_in(candidate: Surface, region: SubRegion, margin: bool) -> np.ndarray:
    if candidate.origin_face is None:
        return np.arange(len(candidate.F))
    inside = np.isin(candidate.origin_face, region.faces)
    if not margin:
        return np.flatnonzero(inside)
    verts = np.unique(candidate.F[inside])
    touching = np.isin(candidate.F, verts).any(axis=1)
    return np.flatnonzero(inside | touching)


def _stats_mm(d: np.ndarray, prefix: str) -> dict:
    d = d * 1000.0
    return {f"{prefix}_median_mm": float(np.median(d)), f"{prefix}_p95_mm": float(np.percentile(d, 95)),
            f"{prefix}_p99_mm": float(np.percentile(d, 99)), f"{prefix}_max_mm": float(d.max()),
            f"{prefix}_over_2mm_pct": float((d > 2.0).mean() * 100.0)}


def _sub(surface: Surface, faces: np.ndarray):
    used = np.unique(surface.F[faces])
    remap = -np.ones(len(surface.V), dtype=np.int64); remap[used] = np.arange(len(used))
    return surface.V[used], remap[surface.F[faces]]


@_register("distance")
def measure_distance(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    cand_faces = _candidate_faces_in(candidate, region, margin=True)
    cand_core = _candidate_faces_in(candidate, region, margin=False)
    if cand_core.size == 0:
        return MeasureResult("distance", region.region_id, {}, {"why": "no candidate face maps into this region"}, False)
    Vs, Fs = _sub(source, region.faces)
    Vc, Fc = _sub(candidate, cand_faces)
    Vcc, Fcc = _sub(candidate, cand_core)
    src_pts, _ = area_weighted_points(Vs, Fs, ctx.samples, ctx.seed)
    cand_pts, _ = area_weighted_points(Vcc, Fcc, ctx.samples, ctx.seed + 1)
    s2c = TriangleIndex(Vc, Fc).closest(src_pts)[0]
    c2s = TriangleIndex(Vs, Fs).closest(cand_pts)[0]
    values = {**_stats_mm(s2c, "src_to_cand"), **_stats_mm(c2s, "cand_to_src"),
              "samples_each_way": int(ctx.samples)}
    scope = {"covers": ["area-weighted surface samples both directions"],
             "excludes": ["vertices as samples", "any face outside the region and its one-ring margin"],
             "region_faces": int(region.faces.size), "candidate_faces": int(cand_core.size)}
    return MeasureResult("distance", region.region_id, values, scope)


@_register("normals")
def measure_normals(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    cand_core = _candidate_faces_in(candidate, region, margin=False)
    if cand_core.size == 0:
        return MeasureResult("normals", region.region_id, {}, {"why": "no candidate face in region"}, False)
    Vs, Fs = _sub(source, region.faces)
    ns = mesh.face_normals(Vs, Fs)
    nc = mesh.face_normals(candidate.V, candidate.F)[cand_core]
    centres = mesh.face_centroids(candidate.V, candidate.F)[cand_core]
    _, face, _, _ = TriangleIndex(Vs, Fs).closest(centres)
    # atan2(|a x b|, a . b) rather than arccos(a . b): arccos is ill-conditioned
    # at 1, where one ulp of a unit vector's self-dot already reads as ~1e-6 deg
    paired = ns[face]
    deg = np.degrees(np.arctan2(np.linalg.norm(np.cross(nc, paired), axis=1),
                                np.einsum("ij,ij->i", nc, paired)))
    values = {"median_deg": float(np.median(deg)), "p95_deg": float(np.percentile(deg, 95)),
              "max_deg": float(deg.max()), "faces": int(cand_core.size)}
    return MeasureResult("normals", region.region_id, values,
                         {"covers": ["candidate face normal vs source normal at the nearest source point"],
                          "excludes": ["vertex normals", "shading normals"]})


def _umbrella_energy(V: np.ndarray, F: np.ndarray) -> float:
    nbr = [set() for _ in range(len(V))]
    for a, b, c in F.tolist():
        nbr[a].update((b, c)); nbr[b].update((a, c)); nbr[c].update((a, b))
    lap = np.array([V[list(nb)].mean(axis=0) - V[i] if nb else np.zeros(3) for i, nb in enumerate(nbr)])
    areas = mesh.face_areas(V, F)
    va = np.zeros(len(V)); np.add.at(va, F.ravel(), np.repeat(areas / 3.0, 3))
    interior = np.array([len(nb) >= 5 for nb in nbr])
    total_area = float(va[interior].sum()) or 1.0
    return float((np.einsum("ij,ij->i", lap, lap)[interior] * va[interior]).sum() / total_area)


@_register("curvature")
def measure_curvature(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    cand_core = _candidate_faces_in(candidate, region, margin=False)
    if cand_core.size == 0:
        return MeasureResult("curvature", region.region_id, {}, {"why": "no candidate face in region"}, False)
    Vs, Fs = _sub(source, region.faces)
    Vc, Fc = _sub(candidate, cand_core)
    es, ec = _umbrella_energy(Vs, Fs), _umbrella_energy(Vc, Fc)
    ratio = ec / es if es > 0 else (1.0 if ec == 0 else np.inf)
    return MeasureResult("curvature", region.region_id,
                         {"source_energy": es, "candidate_energy": ec, "survival_ratio": float(ratio)},
                         {"covers": ["umbrella-Laplacian energy per unit area, interior vertices"],
                          "excludes": ["boundary vertices", "absolute curvature values (ratio only)"]})


# --- measures 4, 6-10 -------------------------------------------------------

from factory.connector.mesh import Mesh as _ConnMesh  # noqa: E402
from factory.preserve import snapshot as _snapshot  # noqa: E402


def _dihedral_deg(V, F):
    """{(lo,hi): angle_deg} for every interior edge."""
    n = mesh.face_normals(V, F)
    table: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            table.setdefault((min(u, v), max(u, v)), []).append(fi)
    out = {}
    for e, faces in table.items():
        if len(faces) == 2:
            d = float(np.clip(np.dot(n[faces[0]], n[faces[1]]), -1, 1))
            out[e] = float(np.degrees(np.arccos(d)))
    return out


@_register("ridges")
def measure_ridges(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    edges = np.asarray(ctx.feature.get("ridge_edges", np.zeros((0, 2), np.int64)), dtype=np.int64)
    tol = float(ctx.feature.get("feature_tolerance_m", 0.0))
    region_verts = set(np.unique(source.F[region.faces]).tolist())
    edges = np.array([e for e in edges.tolist() if e[0] in region_verts and e[1] in region_verts], dtype=np.int64).reshape(-1, 2)
    if edges.size == 0:
        return MeasureResult("ridges", region.region_id, {}, {"why": "no ridge edge in region"}, False)
    # the reference crease is the DECLARED angle of the feature map; only when
    # none is declared does the source's own dihedral at that edge stand in
    # (a declared ridge edge may straddle a step whose crease is at its ends)
    declared = ctx.feature.get("ridge_dihedral_deg")
    src_dihedral = {} if declared is not None else _dihedral_deg(source.V, source.F)
    cand_faces = _candidate_faces_in(candidate, region, margin=True)
    Vc, Fc = _sub(candidate, cand_faces)
    cand_dihedral = _dihedral_deg(Vc, Fc)
    cand_mid = np.array([(Vc[a] + Vc[b]) / 2 for (a, b) in cand_dihedral]) if cand_dihedral else np.zeros((0, 3))
    cand_ang = np.array(list(cand_dihedral.values())) if cand_dihedral else np.zeros(0)
    survived = 0
    for a, b in edges.tolist():
        need = 0.5 * (float(declared) if declared is not None
                      else src_dihedral.get((min(a, b), max(a, b)), 0.0))
        mid = (source.V[a] + source.V[b]) / 2
        if cand_mid.size:
            near = np.linalg.norm(cand_mid - mid, axis=1) <= tol
            if near.any() and (cand_ang[near] >= need).any():
                survived += 1
    return MeasureResult("ridges", region.region_id,
                         {"ridge_edges": int(len(edges)), "survived": survived,
                          "survival_fraction": survived / len(edges)},
                         {"covers": ["declared source ridge edges inside the region"],
                          "excludes": ["ridges the source feature map did not declare"],
                          "tolerance_m": tol,
                          "reference": "declared ridge_dihedral_deg" if declared is not None
                          else "source dihedral at each ridge edge"})


@_register("landmarks")
def measure_landmarks(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    lms = ctx.feature.get("landmarks") or {}
    if not lms:
        return MeasureResult("landmarks", region.region_id, {}, {"why": "no landmarks declared"}, False)
    Vs, Fs = _sub(source, region.faces)
    src_index = TriangleIndex(source.V, source.F)
    names = [n for n, p in lms.items()
             if np.isin(src_index.closest(np.asarray(p)[None])[1][0], region.faces)]
    if not names:
        return MeasureResult("landmarks", region.region_id, {}, {"why": "no landmark in region"}, False)
    cand_faces = _candidate_faces_in(candidate, region, margin=True)
    Vc, Fc = _sub(candidate, cand_faces)
    idx = TriangleIndex(Vc, Fc)
    values = {}
    for n in names:
        d = idx.closest(np.asarray(lms[n], dtype=np.float64)[None])[0][0]
        values[n] = float(d * 1000.0)
    values["max_mm"] = max(values.values())
    return MeasureResult("landmarks", region.region_id, values,
                         {"covers": names, "excludes": ["landmarks outside the region"]})


def _point_segments_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from one point to each segment a[i]-b[i]."""
    ab = b - a
    denom = np.einsum("ij,ij->i", ab, ab)
    t = np.einsum("ij,ij->i", p[None, :] - a, ab) / np.where(denom > 0, denom, 1.0)
    t = np.clip(np.where(denom > 0, t, 0.0), 0.0, 1.0)
    return np.linalg.norm(p[None, :] - (a + t[:, None] * ab), axis=1)


@_register("boundary")
def measure_boundary(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    chain = np.asarray(ctx.feature.get("class_boundary", np.zeros(0, np.int64)), dtype=np.int64)
    owner_c = ctx.feature.get("candidate_owner_face")
    owner_s = ctx.feature.get("source_owner")
    if owner_c is None or owner_s is None:
        return MeasureResult("boundary", region.region_id, {}, {"why": "no ownership arrays"}, False)
    owner_c = np.asarray(owner_c); owner_s = np.asarray(owner_s)
    cand_faces = _candidate_faces_in(candidate, region, margin=True)
    owner_edges = mesh.domain_edges(candidate.F[cand_faces], owner_c[cand_faces])
    seg_a = candidate.V[owner_edges[:, 0]]; seg_b = candidate.V[owner_edges[:, 1]]
    region_verts = set(np.unique(source.F[region.faces]).tolist())
    chain_in = np.array([v for v in chain.tolist() if v in region_verts], dtype=np.int64)
    if chain_in.size and len(owner_edges):
        # distance to the owner edge SEGMENT, so a chain vertex that IS an
        # endpoint of a candidate owner edge measures 0 (a midpoint never can)
        max_mm = float(max(_point_segments_distance(source.V[v], seg_a, seg_b).min()
                           for v in chain_in) * 1000.0)
    elif chain_in.size:
        max_mm = float("inf")
    else:
        max_mm = 0.0
    straddle = 0
    if candidate.origin_face is not None:
        for fi in cand_faces.tolist():
            # a face straddles if the source owners of its vertices' origin faces disagree with its owner
            if owner_s[candidate.origin_face[fi]] != owner_c[fi]:
                straddle += 1
    return MeasureResult("boundary", region.region_id,
                         {"max_mm": max_mm, "straddling_faces": int(straddle),
                          "boundary_vertices_in_region": int(chain_in.size)},
                         {"covers": ["declared class boundary chain vs candidate owner edges"],
                          "excludes": ["boundaries the source did not declare"]})


@_register("hits")
def measure_hits(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    mask = ctx.feature.get("hit_mask"); tex_region = ctx.feature.get("texel_region")
    if mask is None or tex_region is None:
        return MeasureResult("hits", region.region_id, {}, {"why": "no bake has run"}, False)
    mask = np.asarray(mask, dtype=bool); tex_region = np.asarray(tex_region)
    sel = tex_region == ctx.feature.get("region_index", -1)
    if not sel.any():
        return MeasureResult("hits", region.region_id, {}, {"why": "no texel maps to region"}, False)
    return MeasureResult("hits", region.region_id, {"hit_fraction": float(mask[sel].mean()), "texels": int(sel.sum())},
                         {"covers": ["texels whose face maps into the region"], "excludes": ["filled texels"]})


@_register("ownership")
def measure_ownership(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    cand_faces = _candidate_faces_in(candidate, region, margin=False)
    if cand_faces.size == 0:
        return MeasureResult("ownership", region.region_id, {}, {"why": "no candidate face in region"}, False)
    Vc, Fc = _sub(candidate, cand_faces)
    m = _ConnMesh([tuple(p) for p in Vc.tolist()], [tuple(f) for f in Fc.tolist()]).measure()
    per_face_max = 1          # one owner per face by construction of owner_face; straddling is measure 7
    return MeasureResult("ownership", region.region_id,
                         {"shells": int(m["shells"]), "boundary_edges": int(m["boundary_edges"]),
                          "non_manifold_edges": int(m["true_non_manifold_edges"]),
                          "owners_per_face_max": per_face_max},
                         {"covers": ["candidate faces in region as one mesh"],
                          "excludes": ["faces outside the region"]})


@_register("protected")
def measure_protected(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    before = ctx.feature.get("protected_before"); idx = ctx.feature.get("protected_indices")
    if before is None or idx is None or np.asarray(idx).size == 0:
        return MeasureResult("protected", region.region_id, {}, {"why": "no protected set"}, False)
    mm = _snapshot.max_displacement_mm(before, candidate.V, np.asarray(idx, dtype=np.int64))
    return MeasureResult("protected", region.region_id, {"max_mm": float(mm), "vertices": int(np.asarray(idx).size)},
                         {"covers": ["index-correspondent protected vertices"], "excludes": ["everything else"]})


# --- measure 5 ----------------------------------------------------------------

from factory.rc1 import silhouette as _sil  # noqa: E402


@_register("silhouette")
def measure_silhouette(source: Surface, candidate: Surface, region: SubRegion, ctx: MeasureContext) -> MeasureResult:
    if not ctx.cameras:
        return MeasureResult("silhouette", region.region_id, {}, {"why": "no cameras declared"}, False)
    cand_faces = _candidate_faces_in(candidate, region, margin=False)
    if cand_faces.size == 0:
        return MeasureResult("silhouette", region.region_id, {}, {"why": "no candidate face in region"}, False)
    Vs, Fs = _sub(source, region.faces)
    Vc, Fc = _sub(candidate, cand_faces)
    values = {}
    for cam in ctx.cameras:
        ps = _sil.project_orthographic(Vs, cam.right, cam.up)
        pc = _sil.project_orthographic(Vc, cam.right, cam.up)
        ms, frame = _sil.rasterise(ps, Fs, cam.size_px)
        mc, _ = _sil.rasterise(pc, Fc, cam.size_px, bounds=_sil.frame_bounds(frame))
        both = ms | mc
        values[cam.name] = {
            "iou": float(_sil.iou(ms, mc)),
            "source_only_pct": float((ms & ~mc).sum() / max(1, ms.sum()) * 100.0),
            "candidate_only_pct": float((mc & ~ms).sum() / max(1, ms.sum()) * 100.0),
            "boundary_p95_px": float(np.percentile(_sil.symmetric_boundary_distances(ms, mc), 95))
            if both.any() else 0.0}
    values["min_iou"] = min(v["iou"] for k, v in values.items() if isinstance(v, dict))
    return MeasureResult("silhouette", region.region_id, values,
                         {"covers": [c.name for c in ctx.cameras],
                          "excludes": ["interior features (a silhouette never sees them)"]})
