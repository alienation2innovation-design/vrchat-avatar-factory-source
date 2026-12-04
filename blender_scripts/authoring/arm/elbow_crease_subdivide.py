"""Subdivide the LARGE faces at the elbow crease once -- the smallest
construction change the flex failures point at. The rest surface does not move.

Replay R1 (2026-09-27). After the elbow weights were smoothed (a5), every face
that still NEWLY flips at flex 90/120 sits within 25 mm of the corrected joint
and is large -- 60 to 250 mm2 on attempt 11 (91fc7ee2) -- because the joint
correction put the elbow into sparser rings (~20 mm against ~12 mm on Sept 8;
diagnosis-16e0b1eb defect 3). A weight cannot bend the middle of a 15 mm
triangle; an extra vertex can.

Scope, per side: body-material faces whose centroid lies within `--band-mm` of
the LowerArm head along the shoulder->wrist chord and within `--radius-mm` of
that chord, with area above `--area-min-mm2`. Their edges are split once at the
midpoint (`bmesh.ops.subdivide_edges`, cuts=1, grid fill), and every face that
gained a vertex on its boundary is triangulated. UVs, deform weights and shape
keys are interpolated by bmesh.

REFUSES unless: every ORIGINAL vertex keeps its coordinates and its weights
exactly; every new vertex lies on the original surface (the midpoint of an
original edge, so on it to float precision); the texture-layout area of the
touched region is unchanged; the mesh gains no boundary or non-manifold edge.

    blender -b --python blender_scripts/authoring/arm/elbow_crease_subdivide.py -- \
        --subject <rigged.blend> --out <dir> [--band-mm 30 --radius-mm 80 --area-min-mm2 40]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-elbow-crease-subdivide/1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def main() -> int:
    import bmesh
    import bpy
    a = _args()
    subject, out = Path(a["subject"]).resolve(), Path(a["out"]).resolve()
    band = float(a.get("band_mm", 30.0)) / 1000.0
    radius = float(a.get("radius_mm", 80.0)) / 1000.0
    area_min = float(a.get("area_min_mm2", 40.0)) / 1e6
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    if not np.allclose(np.array(obj.matrix_world), np.eye(4), atol=1e-6):
        raise SystemExit("the body is not at the identity transform; this stage works in mesh space")
    me = obj.data
    R = np.array(rig.matrix_world)
    head = {b.name: R[:3, :3] @ np.array(b.head_local) + R[:3, 3] for b in rig.data.bones}
    body_slot = next(i for i, m in enumerate(me.materials) if m and m.name.startswith("LB_Beeruz_Body"))
    n_old = len(me.vertices)
    co_old = np.empty(n_old * 3)
    me.vertices.foreach_get("co", co_old)
    co_old = co_old.reshape(-1, 3)
    w_old = [sorted((g.group, round(g.weight, 7)) for g in v.groups) for v in me.vertices]
    # the ORIGINAL surface, captured before any edit, for the on-surface proof
    from mathutils.bvhtree import BVHTree
    me.calc_loop_triangles()
    old_tree = BVHTree.FromPolygons([tuple(p) for p in co_old],
                                    [tuple(t.vertices) for t in me.loop_triangles])
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "parameters": {"band_mm": band * 1000, "radius_mm": radius * 1000, "area_min_mm2": area_min * 1e6},
              "sides": {}, "refusals": []}

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    uv = bm.loops.layers.uv.active

    def topo():
        return {"boundary": sum(1 for e in bm.edges if len(e.link_faces) == 1),
                "non_manifold": sum(1 for e in bm.edges if len(e.link_faces) > 2)}

    t0 = topo()
    chosen = set()
    for side in ("Left", "Right"):
        ua, la, h = head[side + "UpperArm"], head[side + "LowerArm"], head[side + "Hand"]
        ax = (h - ua) / np.linalg.norm(h - ua)
        mine = []
        for f in bm.faces:
            if f.material_index != body_slot or f.calc_area() < area_min:
                continue
            c = np.array(f.calc_center_median()) - la
            st = float(c @ ax)
            if abs(st) <= band and float(np.linalg.norm(c - st * ax)) <= radius:
                mine.append(f.index)
        chosen |= set(mine)
        report["sides"][side] = {"faces_subdivided": len(mine)}
    if not chosen:
        report["refusals"].append("no face in scope")
    faces = [bm.faces[i] for i in sorted(chosen)]

    def uv_area(fs):
        tot = 0.0
        for f in fs:
            p = [l[uv].uv for l in f.loops]
            for k in range(1, len(p) - 1):
                tot += 0.5 * abs((p[k].x - p[0].x) * (p[k + 1].y - p[0].y) - (p[k + 1].x - p[0].x) * (p[k].y - p[0].y))
        return tot

    # the region whose texture area must not change: the chosen faces and every
    # face that shares an edge with them (those gain a vertex and get re-cut)
    region = {f for f in faces} | {g for f in faces for e in f.edges for g in e.link_faces}
    area_before = uv_area(region)
    edges = list({e for f in faces for e in f.edges})
    bmesh.ops.subdivide_edges(bm, edges=edges, cuts=1, use_grid_fill=True)
    new_faces = [f for f in bm.faces if len(f.verts) > 3]
    bmesh.ops.triangulate(bm, faces=new_faces)
    bm.faces.ensure_lookup_table()
    bm.verts.ensure_lookup_table()
    bm.verts.index_update()
    # the touched region after: faces using any new vertex, plus faces that only
    # use old vertices of the region
    touched = {f for v in bm.verts if v.index >= n_old for f in v.link_faces}
    old_region_ids = {tuple(sorted(v.index for v in f.verts)) for f in region if f.is_valid}
    touched |= {f for f in bm.faces if tuple(sorted(v.index for v in f.verts)) in old_region_ids}
    area_after = uv_area(touched)
    t1 = topo()
    report["topology"] = {"before": t0, "after": t1}
    report["new_vertices"] = sum(1 for v in bm.verts if v.index >= n_old)
    report["uv_area_touched"] = {"before": round(area_before, 10), "after": round(area_after, 10)}
    if t1 != t0:
        report["refusals"].append("topology changed: %s -> %s" % (t0, t1))
    if abs(area_after - area_before) > 1e-6 * max(area_before, 1e-12) + 1e-12:
        report["refusals"].append("the touched region's texture area changed")
    bm.to_mesh(me)
    bm.free()
    me.update()

    co_new = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co_new)
    co_new = co_new.reshape(-1, 3)
    report["original_vertices_unchanged"] = bool(np.array_equal(co_new[:n_old], co_old))
    report["original_weights_unchanged"] = all(
        sorted((g.group, round(g.weight, 7)) for g in me.vertices[i].groups) == w_old[i] for i in range(n_old))
    # every new vertex is an edge midpoint of the ORIGINAL surface: it must lie
    # on an original triangle (checked by nearest distance to the old mesh)
    worst = 0.0
    for i in range(n_old, len(co_new)):
        loc, _n, _i, d = old_tree.find_nearest(tuple(co_new[i]))
        worst = max(worst, float(d))
    report["new_vertex_off_surface_mm"] = round(worst * 1000, 6)
    if not report["original_vertices_unchanged"]:
        report["refusals"].append("an original vertex moved")
    if not report["original_weights_unchanged"]:
        report["refusals"].append("an original vertex's weights changed")
    if worst > 1e-6:
        report["refusals"].append("a new vertex is %.4f mm off the original surface" % (worst * 1000))
    if me.shape_keys:
        basis = np.empty(len(me.vertices) * 3)
        me.shape_keys.key_blocks[0].data.foreach_get("co", basis)
        report["basis_matches_coordinates_mm"] = round(float(np.abs(basis.reshape(-1, 3) - co_new).max()) * 1000, 6)
        if report["basis_matches_coordinates_mm"] > 1e-3:
            report["refusals"].append("the Basis shape key does not match the coordinates")
    report["triangles_after"] = sum(len(p.vertices) - 2 for p in me.polygons)
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="arm elbow_crease_subdivide", extra={"report": str(out / "elbow_crease_subdivide.json")}))
    (out / "elbow_crease_subdivide.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("sides", "new_vertices", "topology", "uv_area_touched",
                                             "original_vertices_unchanged", "original_weights_unchanged",
                                             "new_vertex_off_surface_mm", "refusals")}))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
