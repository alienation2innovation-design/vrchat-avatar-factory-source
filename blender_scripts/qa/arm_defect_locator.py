"""WHERE the arm's hard defects are, one line per defect, with the weights.

The deformation board counts folds, tears and crossings per pose and
side and keeps five example locations. A correction needs every one of
them, with the arc position along the arm, the bones that govern the
vertices involved, and which named zone they fall in -- because "133
crossings" is a verdict and "68 of them are the wrist rows where the
twist ramp reaches 1.0 and meets the hand collar" is a correction.

    blender --background --python blender_scripts/qa/arm_defect_locator.py -- \\
        --blend <rigged.blend> --out <json> [--poses flex120,hand_roll_in] [--sides Left,Right]

READ-ONLY: opens the subject, poses it in memory, measures, saves
nothing. Poses, axes and the hard-count definitions are the board's own
(imported), so a defect located here is the defect the gate counted.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arm_deformation_board as board  # noqa: E402


def main():
    a = board._args()
    blend = Path(a["blend"]).resolve()
    out = Path(a["out"]).resolve()
    sides = [s for s in str(a.get("sides") or "Left,Right").split(",") if s]
    poses = [p for p in str(a.get("poses") or "flex90,flex120,hand_roll_in,hand_roll_out").split(",") if p]
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    mm = board._scale_to_mm()
    arm, meshes = board._find_rig()
    body = max(meshes, key=lambda o: len(o.data.vertices))
    names = {s: board._bone_names(arm, s) for s in sides}
    axes = {s: board._derive_axes(arm, s, names[s]) for s in sides}
    groups = {g.index: g.name for g in body.vertex_groups}

    def clear_pose():
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    def rotate(bone_name, axis_armature, degrees):
        if abs(float(degrees)) < 1e-12:
            return
        rest = arm.data.bones[bone_name].matrix_local.to_3x3()
        local = rest.inverted() @ Vector(axis_armature)
        pb = arm.pose.bones[bone_name]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local.normalized(), math.radians(float(degrees)))

    def apply(pose_name, side):
        clear_pose()
        for role, axis_role, magnitude in board.POSES[pose_name]:
            degrees = axes[side]["to_horizontal_deg"] if magnitude == "to_horizontal" else float(magnitude)
            rotate(names[side][role], axes[side]["%s_axis" % axis_role], degrees)
        bpy.context.view_layer.update()

    def evaluated_points():
        dg = bpy.context.evaluated_depsgraph_get()
        ev = body.evaluated_get(dg)
        mesh = ev.to_mesh()
        pts = [body.matrix_world @ v.co.copy() for v in mesh.vertices]
        ev.to_mesh_clear()
        return pts

    def segment_vertices(side):
        want = {names[side]["upper"]: "upper", names[side]["lower"]: "lower"}
        for suffix, seg in board.HELPER_SEGMENTS.items():
            want["%s%s" % (side, suffix)] = seg
        members = set()
        for v in body.data.vertices:
            mass = {"upper": 0.0, "lower": 0.0}
            for g in v.groups:
                name = groups.get(g.group)
                if name in want:
                    mass[want[name]] += g.weight
            if max(mass.values()) >= board.DOMINANCE:
                members.add(v.index)
        return members

    def weights_of(vi):
        return {groups[g.group]: round(g.weight, 3) for g in body.data.vertices[vi].groups if g.weight > 0.01}

    edges = [(e.vertices[0], e.vertices[1]) for e in body.data.edges]
    clear_pose()
    rest = evaluated_points()
    rest_len = [(rest[i] - rest[j]).length for i, j in edges]

    report = {"schema": "af-arm-defect-locator/1", "subject": str(blend), "units": "mm", "poses": {}}
    for side in sides:
        members = segment_vertices(side)
        faces = [p for p in body.data.polygons if all(i in members for i in p.vertices)]
        # arc frame: along the upper->hand chord, from the UpperArm head
        upper_head = arm.matrix_world @ arm.data.bones[names[side]["upper"]].head_local
        lower_head = arm.matrix_world @ arm.data.bones[names[side]["lower"]].head_local
        hand_head = arm.matrix_world @ arm.data.bones[names[side]["hand"]].head_local

        def station(p):
            # signed distance along the upper-arm axis to the elbow, then along the forearm
            u = (lower_head - upper_head)
            f = (hand_head - lower_head)
            t = (p - upper_head).dot(u.normalized())
            if t <= u.length:
                return t * mm
            return (u.length + (p - lower_head).dot(f.normalized())) * mm

        # EDGE adjacency, exactly as the board counts it
        edge_faces = {}
        for k, p in enumerate(faces):
            for e in p.edge_keys:
                edge_faces.setdefault(e, []).append(k)
        adj = {}
        for lst in edge_faces.values():
            for x in lst:
                for y in lst:
                    if x != y:
                        adj.setdefault(x, []).append(y)
        arm_edges = [(idx, rest_len[idx]) for idx, (i, j) in enumerate(edges) if i in members and j in members]

        for pose_name in poses:
            apply(pose_name, side)
            pts = evaluated_points()
            normals = []
            for p in faces:
                vs = [pts[i] for i in p.vertices]
                n = (vs[1] - vs[0]).cross(vs[2] - vs[0])
                normals.append(n.normalized() if n.length > 1e-12 else Vector((0, 0, 0)))
            folds = []
            for k, n in enumerate(normals):
                nb = adj.get(k, ())
                if not nb:
                    continue
                mean = Vector((0, 0, 0))
                for j in nb:
                    mean += normals[j]
                if mean.length > 1e-9 and n.dot(mean) < 0:
                    c = sum((pts[i] for i in faces[k].vertices), Vector()) / len(faces[k].vertices)
                    folds.append({"face": faces[k].index, "at_mm": [round(v * mm, 1) for v in c],
                                  "station_mm": round(station(c), 1),
                                  "weights": [weights_of(i) for i in faces[k].vertices]})
            tears = []
            for idx, base in arm_edges:
                i, j = edges[idx]
                r = (pts[i] - pts[j]).length / base
                if r > board.TEAR_RATIO:
                    c = (pts[i] + pts[j]) / 2
                    tears.append({"edge": idx, "ratio": round(r, 3), "at_mm": [round(v * mm, 1) for v in c],
                                  "station_mm": round(station(c), 1), "weights": [weights_of(i), weights_of(j)]})
            # the most stretched and most collapsed vertices (mean edge ratio), as the board colours them
            ratio_sum, ratio_n = {}, {}
            for idx, base in arm_edges:
                i, j = edges[idx]
                r = (pts[i] - pts[j]).length / base
                for v_ in (i, j):
                    ratio_sum[v_] = ratio_sum.get(v_, 0.0) + r
                    ratio_n[v_] = ratio_n.get(v_, 0) + 1
            ratios = {v_: ratio_sum[v_] / ratio_n[v_] for v_ in ratio_sum}
            ranked = sorted(ratios, key=ratios.get)
            def vrow(v_):
                return {"vertex": v_, "ratio": round(ratios[v_], 3), "at_mm": [round(c * mm, 1) for c in pts[v_]],
                        "rest_mm": [round(c * mm, 1) for c in rest[v_]], "station_mm": round(station(rest[v_]), 1),
                        "weights": weights_of(v_)}
            stretched = [vrow(v_) for v_ in ranked[-12:][::-1]]
            collapsed = [vrow(v_) for v_ in ranked[:12]]
            polys = [tuple(p.vertices) for p in faces]
            tree = BVHTree.FromPolygons([tuple(q) for q in pts], polys, all_triangles=False)
            seen, crossings = set(), []
            for x, y in tree.overlap(tree):
                if x == y or (y, x) in seen:
                    continue
                seen.add((x, y))
                if set(polys[x]) & set(polys[y]):
                    continue
                c = sum((pts[i] for i in polys[x]), Vector()) / len(polys[x])
                crossings.append({"faces": [faces[x].index, faces[y].index], "at_mm": [round(v * mm, 1) for v in c],
                                  "station_mm": round(station(c), 1),
                                  "weights": [weights_of(i) for i in polys[x]]})
            # rest counts for the same side, for the "over rest" reading
            def zone(st):
                elbow = (lower_head - upper_head).length * mm
                wrist = elbow + (hand_head - lower_head).length * mm
                if st < elbow - 60:
                    return "upper_arm"
                if st < elbow + 60:
                    return "elbow"
                if st < wrist - 40:
                    return "forearm"
                return "wrist"
            summary = {
                "folds": len(folds), "tears": len(tears), "crossings": len(crossings),
                "folds_by_zone": dict(Counter(zone(f["station_mm"]) for f in folds)),
                "tears_by_zone": dict(Counter(zone(t["station_mm"]) for t in tears)),
                "crossings_by_zone": dict(Counter(zone(c["station_mm"]) for c in crossings)),
                "elbow_station_mm": round((lower_head - upper_head).length * mm, 1),
                "wrist_station_mm": round(((lower_head - upper_head).length + (hand_head - lower_head).length) * mm, 1),
            }
            report["poses"].setdefault(pose_name, {})[side] = {
                "summary": summary, "folds": folds[:60], "tears": tears[:60], "crossings": crossings[:200],
                "most_stretched": stretched, "most_collapsed": collapsed}
            print(pose_name, side, json.dumps(summary))
    clear_pose()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
