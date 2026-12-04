# blender_scripts/authoring/preserve/remesh.py
"""QuadriFlow over ONE patch, symmetry off, boundary preserved.

Everything here happens on a THROWAWAY copy of the patch (spec 3.4 item 2):
the copy is cleaned, optionally decimated, remeshed, and its result is
projected onto the exact source faces by operation zero. remesh.py is on
the vertex-writer census allowlist for exactly these writes to the copy.
"""
from __future__ import annotations

import time

import numpy as np

#: MEASURED (B0, 2026-09-12): QuadriFlow cancels on a manifold, consistently
#: wound patch that carries sub-0.1 mm sliver edges (two faces in a 5,845-face
#: cloth component); dissolving degenerates below this distance on the
#: throwaway remesh input lets it run.
DEGENERATE_DIST_M = 1e-4


def target_faces(area_m2: float, edge_m: float) -> int:
    return max(1, int(round(float(area_m2) / (float(edge_m) ** 2))))


def _clean_copy(obj, dist: float) -> dict:
    """Dissolve degenerate edges below `dist`, then fan-split every vertex
    that is left non-manifold (a bow-tie of the patch's own faces): a vertex
    whose faces do not form one fan through manifold edges is separated per
    fan with `bmesh.utils.vert_separate`. Coordinates are unchanged except by
    the dissolve itself, which merges sub-`dist` edges."""
    import bmesh
    from bmesh.utils import vert_separate
    bm = bmesh.new(); bm.from_mesh(obj.data)
    before_f, before_v = len(bm.faces), len(bm.verts)
    bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=bm.edges[:])
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table()
    split = 0
    for v in [v for v in bm.verts if not v.is_manifold]:
        # fans of faces at v connected through manifold edges (2 faces)
        faces = list(v.link_faces)
        parent = {f.index: f.index for f in faces}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for e in v.link_edges:
            lf = [f for f in e.link_faces if f.index in parent]
            if len(e.link_faces) == 2 and len(lf) == 2:
                parent[find(lf[0].index)] = find(lf[1].index)
        fans: dict[int, list] = {}
        for f in faces:
            fans.setdefault(find(f.index), []).append(f)
        if len(fans) <= 1:
            continue
        for k, members in enumerate(sorted(fans.values(), key=lambda fs: min(f.index for f in fs))):
            if k == 0:
                continue
            edges = {e for f in members for e in f.edges if v in e.verts}
            vert_separate(v, list(edges))
            split += 1
    bm.to_mesh(obj.data); bm.free(); obj.data.update()
    return {"dist_m": dist, "faces_removed": before_f - len(obj.data.polygons),
            "vertices_removed": before_v - len(obj.data.vertices), "vertices_fan_split": split}


def _manifold_report(obj) -> dict:
    """What QuadriFlow is being asked to remesh: non-manifold edges/verts,
    boundary edges, degenerate faces."""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(obj.data)
    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary)
    boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
    non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)
    degenerate = sum(1 for f in bm.faces if f.calc_area() <= 1e-14)
    bm.free()
    return {"non_manifold_edges": non_manifold_edges, "boundary_edges": boundary_edges,
            "non_manifold_verts": non_manifold_verts, "degenerate_faces": degenerate}


def _select(obj) -> None:
    import bpy
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def _components(F: np.ndarray) -> list[np.ndarray]:
    """Connected components of a triangle set as face-index arrays."""
    from factory.preserve import mesh as _mesh
    indptr, indices = _mesh.face_adjacency(F)
    seen = np.zeros(len(F), dtype=bool)
    out = []
    for s in range(len(F)):
        if seen[s]:
            continue
        stack, members = [s], []
        seen[s] = True
        while stack:
            x = stack.pop(); members.append(x)
            for j in indices[indptr[x]:indptr[x + 1]].tolist():
                if not seen[j]:
                    seen[j] = True; stack.append(j)
        out.append(np.asarray(members, dtype=np.int64))
    return out


def _quadriflow(obj, target: int):
    """Run QuadriFlow on one object; return (Vq, Fq_tris, quads, report)."""
    import bpy
    _select(obj)
    started = time.time()
    ret = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=int(target),
                                           use_mesh_symmetry=False, use_preserve_sharp=False,
                                           use_preserve_boundary=True, seed=0)
    seconds = time.time() - started
    mesh = obj.data
    Vq = np.empty(len(mesh.vertices) * 3); mesh.vertices.foreach_get("co", Vq)
    Vq = Vq.reshape(-1, 3)
    quads = np.array([list(p.vertices) for p in mesh.polygons if len(p.vertices) == 4],
                     dtype=np.int64).reshape(-1, 4)
    others = [list(p.vertices) for p in mesh.polygons if len(p.vertices) != 4]
    tris = [[q[0], q[1], q[2]] for q in quads] + [[q[0], q[2], q[3]] for q in quads]
    for poly in others:
        for k in range(1, len(poly) - 1):
            tris.append([poly[0], poly[k], poly[k + 1]])
    Fq = np.array(tris, dtype=np.int64).reshape(-1, 3)
    report = {"faces": len(mesh.polygons), "quads": int(len(quads)), "non_quads": len(others),
              "seconds": round(seconds, 2), "operator": sorted(str(x) for x in ret)}
    return Vq, Fq, quads, report


def unusable_output(Vq, quads, operator) -> str | None:
    """Why a QuadriFlow result cannot be delivered, or None. MEASURED (B0 at
    4 mm, 2026-09-12): the operator returned FINISHED for a 126-triangle
    component and wrote NaN for 89 of its 91 vertices."""
    if "FINISHED" not in list(operator):
        return f"operator did not finish: {list(operator)}"
    if quads is None or len(quads) == 0:
        return "no quads produced"
    bad = int((~np.isfinite(np.asarray(Vq, dtype=np.float64))).sum())
    if bad:
        return f"{bad} non-finite vertex coordinate(s)"
    return None


def remesh_patch(V, F, *, target_faces: int, decimate_tris: int):
    """Remesh one patch COMPONENT BY COMPONENT (a patch is a union of connected
    components; QuadriFlow's failure on any one component empties the whole
    run, so each is remeshed alone and a failing one is named). A component
    too small to carry four quads at the target density is PRESERVED as its
    source triangles (it is exact source surface; nothing is invented)."""
    import bpy
    from factory.preserve import mesh as _mesh
    from blender_scripts.authoring.preserve import bpyio
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    total_area = float(_mesh.face_areas(V, F).sum())
    comps = _components(F)
    out_V, out_F, out_Q, per = [], [], [], []
    offset = 0
    input_tris = 0
    started_all = time.time()
    for k, faces in enumerate(comps):
        used = np.unique(F[faces])
        remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
        Vc, Fc = V[used], remap[F[faces]]
        area = float(_mesh.face_areas(Vc, Fc).sum())
        target = max(1, int(round(target_faces * area / max(total_area, 1e-18))))
        if target < 4 or len(Fc) < 8:
            out_V.append(Vc); out_F.append(Fc + offset); offset += len(Vc)
            per.append({"component": k, "input_tris": int(len(Fc)), "target": target, "preserved": True})
            input_tris += len(Fc)
            continue
        obj = bpyio.object_from_arrays(f"preserve_remesh_input_{k}", Vc, Fc)
        _select(obj)
        cleaned = _clean_copy(obj, DEGENERATE_DIST_M)
        current = len(obj.data.polygons)
        input_tris += current
        clean_mesh = obj.data.copy()
        decimated, decimate_rejected = False, None
        budget = max(1, int(round(decimate_tris * area / max(total_area, 1e-18))))
        if budget < current:
            mod = obj.modifiers.new("decimate", "DECIMATE")
            mod.decimate_type = "COLLAPSE"
            mod.ratio = budget / current
            bpy.ops.object.modifier_apply(modifier=mod.name)
            after = _manifold_report(obj)
            if after["non_manifold_edges"] or after["non_manifold_verts"]:
                # MEASURED (B0, 2026-09-12): collapse decimation to a few percent
                # breaks manifoldness and QuadriFlow refuses; the decimated copy
                # is discarded and the cleaned full-resolution component is used.
                decimate_rejected = after
                old = obj.data; obj.data = clean_mesh; bpy.data.meshes.remove(old); clean_mesh = None
            else:
                decimated = True
        if clean_mesh is not None:
            bpy.data.meshes.remove(clean_mesh)
        manifold = _manifold_report(obj)
        try:
            Vq, Fq, quads, rep = _quadriflow(obj, target)
            error = None
        except RuntimeError as exc:                      # "QuadriFlow: Remeshing failed"
            Vq, Fq, quads, rep, error = None, None, None, {"faces": 0, "quads": 0, "operator": ["ERROR"]}, str(exc)
        bpy.data.objects.remove(obj, do_unlink=True)
        rep.update({"component": k, "input_tris": int(current), "target": target, "decimated": decimated,
                    "decimate_rejected": decimate_rejected, "cleaned": cleaned, "input_manifold": manifold,
                    "area_m2": area})
        reason = error if error is not None else unusable_output(Vq, quads, rep["operator"])
        if reason is not None:
            # QuadriFlow could not remesh this component: it is PRESERVED as its
            # exact source triangles (never a pass-through of a half-remeshed
            # copy, never invented); the report names it and the reason
            rep.update({"preserved": True, "quadriflow_error": reason})
            out_V.append(Vc); out_F.append(Fc + offset); offset += len(Vc)
            per.append(rep)
            continue
        out_V.append(Vq); out_F.append(Fq + offset); out_Q.append(quads + offset); offset += len(Vq)
        per.append(rep)
    Vq = np.vstack(out_V); Fq = np.vstack(out_F)
    quads = np.vstack(out_Q) if out_Q else np.zeros((0, 4), dtype=np.int64)
    report = {"faces": int(len(Fq)), "quads": int(len(quads)), "components": len(comps),
              "preserved_components": sum(1 for r in per if r.get("preserved")),
              "seconds": round(time.time() - started_all, 2), "input_tris": int(input_tris),
              "decimate_tris": int(decimate_tris), "per_component": per}
    return Vq, Fq, quads, report
