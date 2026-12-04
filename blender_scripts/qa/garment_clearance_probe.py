"""CLEARANCE OF THE ARM GARMENTS THROUGH THE ARM'S POSES: clipping and separation, per pose, per garment.

    blender --background --python blender_scripts/qa/garment_clearance_probe.py -- \\
        --blend <rigged.blend> --out <report.json> \\
        [--poses neutral,flex90,flex120,hand_roll_in,hand_roll_out] [--sides Left,Right]
        [--objects Beeruz_ArmCuff_Left,...] [--separation-mm 6]

For each pose (the deformation board's own pose table and derived axes,
so the frames match the board's) and each garment: the posed body and
garment are evaluated through the armature (the corrective keys are
driven the way the board drives them), and three things are measured
against the ARM faces of the body (arm-chain mass >= 0.5, hands
included):

  * CLIPPING: body vertices that lie OUTSIDE a cloth face (rings 2+ of
    the garment, i.e. not the apron skirt) within 4 mm of it -- the skin
    poking through the cloth -- count, worst depth;
  * CROSSINGS: garment faces overlapping body arm faces (BVH overlap),
    count;
  * SEPARATION: the garment's apron FOOT (its boundary rows) standing
    more than --separation-mm off the nearest skin -- a lifted hem,
    daylight under the cuff -- count and worst.

Nothing is saved; the pose is cleared. It approves nothing.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_deformation_board as board  # noqa: E402


def _rings(mesh, depth=3):
    edge_count = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            edge_count[e] = edge_count.get(e, 0) + 1
    boundary = {v for e, c in edge_count.items() if c == 1 for v in e}
    adjacency = {}
    for e in mesh.edges:
        a, b = int(e.vertices[0]), int(e.vertices[1])
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    ring = {v: 0 for v in boundary}
    frontier = list(boundary)
    for k in range(1, depth + 1):
        nxt = []
        for i in frontier:
            for j in adjacency.get(i, ()):
                if j not in ring:
                    ring[j] = k
                    nxt.append(j)
        frontier = nxt
    return ring


def main():
    a = board._args()
    blend = Path(a["blend"]).resolve()
    out = Path(a["out"]).resolve()
    poses = [p for p in str(a.get("poses") or "neutral,flex90,flex120,hand_roll_in,hand_roll_out").split(",") if p]
    sides = [s for s in str(a.get("sides") or "Left,Right").split(",") if s]
    separation_mm = float(a.get("separation-mm") or 6.0)
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    arm, meshes = board._find_rig()
    body = max(meshes, key=lambda o: len(o.data.vertices))
    garments = [o for o in meshes if o.name.startswith("Beeruz_Arm")]
    wanted = [n for n in str(a.get("objects") or "").split(",") if n]
    if wanted:
        garments = [o for o in garments if o.name in wanted]
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    groups = {g.index: g.name for g in body.vertex_groups}
    report = {"schema": "af-garment-clearance/1", "blend": str(blend), "sha256": board.sha256_of(blend) if hasattr(board, "sha256_of") else None,
              "poses": {}, "separation_mm": separation_mm}
    rings = {o.name: _rings(o.data) for o in garments}
    arm_mass = {}
    for side in sides:
        ids = {i for i, nm in groups.items() if nm.startswith(side) and any(k in nm for k in ("Arm", "Hand", "Shoulder", "Elbow"))}
        arm_mass[side] = np.array([sum(g.weight for g in v.groups if g.group in ids) for v in body.data.vertices])

    def evaluated(o, dg):
        e = o.evaluated_get(dg)
        m = e.to_mesh()
        pts = np.array([o.matrix_world @ v.co for v in m.vertices])
        polys = [tuple(p.vertices) for p in m.polygons]
        e.to_mesh_clear()
        return pts, polys

    for pose_name in poses:
        entry = {}
        for side in sides:
            names = board._bone_names(arm, side)
            axes = board._derive_axes(arm, side, names)
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
            for role, axis_role, mag in board.POSES[pose_name]:
                b = names[role]
                r = arm.data.bones[b].matrix_local.to_3x3()
                local = r.inverted() @ Vector(axes["%s_axis" % axis_role])
                arm.pose.bones[b].rotation_quaternion = Quaternion(local.normalized(), math.radians(float(mag)))
            bpy.context.view_layer.update()
            dg = bpy.context.evaluated_depsgraph_get()
            bpts, bpolys = evaluated(body, dg)
            mass = arm_mass[side]
            arm_faces = [pg for pg in bpolys if mass[list(pg)].mean() >= 0.5]
            arm_verts = np.where(mass >= 0.5)[0]
            skin = BVHTree.FromPolygons([tuple(p) for p in bpts], arm_faces, all_triangles=False)
            for o in garments:
                if not o.name.endswith(side):
                    continue
                gpts, gpolys = evaluated(o, dg)
                ring = rings[o.name]
                cloth = [pg for pg in gpolys if min(ring.get(v, 9) for v in pg) >= 2]
                cloth_bvh = BVHTree.FromPolygons([tuple(p) for p in gpts], cloth, all_triangles=False)
                full_bvh = BVHTree.FromPolygons([tuple(p) for p in gpts], gpolys, all_triangles=False)
                # clipping: arm vertices outside a cloth face within 4 mm
                pokes, worst = 0, 0.0
                lo = gpts.min(axis=0) - 0.01
                hi = gpts.max(axis=0) + 0.01
                for vi in arm_verts:
                    p = bpts[vi]
                    if np.any(p < lo) or np.any(p > hi):
                        continue
                    loc, nrm, _i, _d = cloth_bvh.find_nearest(Vector(p), 0.004)
                    if loc is None:
                        continue
                    d = float((Vector(p) - loc).dot(nrm)) * scale_mm
                    if d > 0.05:
                        pokes += 1
                        worst = max(worst, d)
                # crossings: garment faces overlapping arm faces
                pairs = full_bvh.overlap(skin)
                crossings = len({p[0] for p in pairs})
                # separation: the apron foot off the skin
                foot = [v for v, r in ring.items() if r == 0]
                lifts = []
                for v in foot:
                    loc, nrm, _i, _d = skin.find_nearest(Vector(gpts[v]))
                    if loc is not None:
                        lifts.append(float((Vector(gpts[v]) - loc).dot(nrm)) * scale_mm)
                lifts = np.array(lifts) if lifts else np.zeros(1)
                entry[o.name] = {"clipping_vertices": pokes, "clipping_worst_mm": round(worst, 3),
                                 "crossing_faces": crossings,
                                 "foot_lift_mm": {"p50": round(float(np.median(lifts)), 3), "max": round(float(lifts.max()), 3)},
                                 "foot_separated": int((lifts > separation_mm).sum()), "foot_vertices": len(foot)}
        report["poses"][pose_name] = entry
        for pb in arm.pose.bones:
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
        bpy.context.view_layer.update()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for pose_name, entry in report["poses"].items():
        for name, row in entry.items():
            print("%-14s %-22s clip %3d (%.2f mm)  crossings %3d  foot lift p50 %.2f max %.2f  separated %d/%d"
                  % (pose_name, name, row["clipping_vertices"], row["clipping_worst_mm"], row["crossing_faces"],
                     row["foot_lift_mm"]["p50"], row["foot_lift_mm"]["max"], row["foot_separated"], row["foot_vertices"]))
    print("<<<GARMENT_CLEARANCE_OK>>>")


if __name__ == "__main__":
    main()
