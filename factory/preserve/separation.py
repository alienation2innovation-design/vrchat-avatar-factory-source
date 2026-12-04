# factory/preserve/separation.py
"""separate_garments: a relabelling of the FROZEN exterior (spec 4.1-4.2, 4.4).

Separation changes no exterior vertex, owner, UV, material, normal or
tangent; its render comparison stays within no-op noise. Ownership is a
property of FACES; a boundary vertex is ONE source vertex shared by faces of
two domains and is reported as a ring so the per-part split gives EACH part
its own copy (Plan 1's paired interface loops). A separation whose `after`
arrays move, drop or re-index anything is SEPARATION_MOVED_THE_EXTERIOR.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from factory.fidelity import sealed
from factory.preserve import buffers, mesh, snapshot
from factory.preserve.partition import DomainPartition
from factory.preserve.refusals import refuse


@dataclass(frozen=True, slots=True)
class Separation:
    exterior_digest: str
    parts: dict
    owner_domain: np.ndarray
    boundary_rings: dict
    exterior_check: dict
    render_check: dict | None
    digest: str


def separate_garments(frozen_exterior_V, frozen_exterior_F, owner_face, exterior, partition: DomainPartition,
                      ownership_rules_sha256: str, *, after_V, after_F, after_owner_face, after_uv=None,
                      before_uv=None, after_materials=None, before_materials=None, render_before=None,
                      render_after=None, render_noise=None) -> Separation:
    V0 = np.asarray(frozen_exterior_V, dtype=np.float64)
    F0 = np.asarray(frozen_exterior_F, dtype=np.int64)
    V1 = np.asarray(after_V, dtype=np.float64)
    F1 = np.asarray(after_F, dtype=np.int64)
    owner0 = np.asarray(owner_face, dtype=np.int64)
    owner1 = np.asarray(after_owner_face, dtype=np.int64)
    if owner0.shape != (len(F0),):
        refuse("SOURCE_SEPARATION_UNRESOLVED", f"owner_face has {owner0.shape} entries for {len(F0)} faces",
               rule="one owner per face")
    unresolved = np.flatnonzero(owner0 < 0)
    if unresolved.size:
        refuse("SOURCE_SEPARATION_UNRESOLVED", f"{unresolved.size} exterior face(s) have no owner",
               faces=unresolved.tolist()[:200], rule="owner_domain >= 0")
    if V1.shape != V0.shape or F1.shape != F0.shape or owner1.shape != owner0.shape:
        refuse("SEPARATION_MOVED_THE_EXTERIOR", "vertex, face or owner count changed",
               before=[int(len(V0)), int(len(F0))], after=[int(len(V1)), int(len(F1))])
    mm = snapshot.max_displacement_mm(V0, V1, np.arange(len(V0)))
    if mm > snapshot.IMMUTABLE_MAX_DISPLACEMENT_MM:
        refuse("SEPARATION_MOVED_THE_EXTERIOR", f"an exterior vertex moved {mm:.4f} mm", max_mm=mm)
    if not np.array_equal(F0, F1):
        refuse("SEPARATION_MOVED_THE_EXTERIOR", "face indices changed")
    if not np.array_equal(owner0, owner1):
        refuse("SEPARATION_MOVED_THE_EXTERIOR", "face ownership changed",
               faces=np.flatnonzero(owner0 != owner1).tolist()[:200])
    if (before_uv is None) != (after_uv is None) or (before_uv is not None and not np.array_equal(before_uv, after_uv)):
        refuse("SEPARATION_MOVED_THE_EXTERIOR", "UV coordinates changed")
    if (before_materials is None) != (after_materials is None) or             (before_materials is not None and list(before_materials) != list(after_materials)):
        refuse("SEPARATION_MOVED_THE_EXTERIOR", "material assignment changed")
    n0, n1 = mesh.face_normals(V0, F0), mesh.face_normals(V1, F1)
    # atan2(|n0 x n1|, n0 . n1): exactly 0 for identical normals, where
    # arccos(dot) would report ~3e-8 rad of rounding against a 1e-9 bound
    ang = float(np.arctan2(np.linalg.norm(np.cross(n0, n1), axis=1),
                           np.einsum("ij,ij->i", n0, n1)).max()) if len(F0) else 0.0
    t0 = V0[F0[:, 1]] - V0[F0[:, 0]]
    t1 = V1[F1[:, 1]] - V1[F1[:, 0]]
    tang = float(np.abs(t0 - t1).max()) if len(F0) else 0.0
    if ang > 1e-9 or tang > 1e-9:
        refuse("SEPARATION_MOVED_THE_EXTERIOR", f"normals or tangents changed (max {ang:.3e} rad, {tang:.3e} m)")
    parts = {name: np.flatnonzero(owner0 == d) for d, name in enumerate(partition.domain_names)}
    for d, name in enumerate(partition.domain_names):
        if partition.domain_kinds[d] == "garment" and parts[name].size and not any(
                d in (l.domain_a, l.domain_b) and "body" in (partition.domain_kinds[l.domain_a], partition.domain_kinds[l.domain_b])
                for l in partition.loops):
            refuse("SOURCE_SEPARATION_UNRESOLVED", f"garment {name!r} has no boundary loop against a body domain",
                   faces=parts[name].tolist()[:200], rule="garment must meet a body domain along a loop")
    # boundary rings: the exterior vertices incident to faces of two domains.
    # Ownership is per FACE; a shared vertex belongs to the source, and each
    # part receives its own copy when the objects are split (Plan 1 pairs).
    boundary_rings = {}
    vert_domains = [set() for _ in range(len(V0))]
    for fi, f in enumerate(F0.tolist()):
        for vi in f:
            vert_domains[vi].add(int(owner0[fi]))
    names = partition.domain_names
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ring = np.array([vi for vi, ds in enumerate(vert_domains) if a in ds and b in ds], dtype=np.int64)
            if ring.size:
                boundary_rings[f"{names[a]}|{names[b]}"] = ring
    render_check = None
    if render_before is not None or render_after is not None:
        if render_before is None or render_after is None or render_noise is None:
            refuse("SEPARATION_RENDER_DIFFERS", "both renders and the render noise are needed")
        cmp = buffers.compare(render_before, render_after, noise=render_noise)
        if not buffers.within_noise(cmp, render_noise):
            refuse("SEPARATION_RENDER_DIFFERS", "the separated exterior renders differently than the frozen one",
                   comparison=cmp)
        render_check = {"within_noise": True, "comparison": cmp}
    exterior_check = {"max_displacement_mm": float(mm), "faces_equal": True, "owners_equal": True,
                      "normals_max_rad": float(ang), "tangents_max_m": float(tang),
                      "uv_checked": before_uv is not None, "materials_checked": before_materials is not None}
    digest = sealed.digest_of({"schema": "af-preserve-separation/1", "exterior_digest": exterior.digest,
                               "rules_sha256": ownership_rules_sha256,
                               "parts": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                                         for k, v in parts.items()},
                               "boundary_rings": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
                                                  for k, v in boundary_rings.items()},
                               "exterior_check": exterior_check, "render_checked": render_check is not None})
    return Separation(exterior.digest, parts, owner0, boundary_rings, exterior_check, render_check, digest)
