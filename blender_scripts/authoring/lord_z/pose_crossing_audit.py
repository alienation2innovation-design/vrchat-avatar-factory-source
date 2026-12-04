# -*- coding: utf-8 -*-
"""POSE CROSSING AUDIT -- read-only (Gary 2026-09-22, RIG_VISUAL_REFUSED_V1 item 5:
"Localize and visibly review any garment/body crossings elsewhere; do not accept
hundreds as an aggregate statistic").

For every library body pose the bound candidate is evaluated, every genuine
crossing (a non-adjacent face pair whose triangles intersect) that is NOT
present at rest is located by its rest centroid, and the crossings are
CLUSTERED by proximity (CLUSTER_M). Each cluster is reported with its size,
rest centroid, bounding box, the bones that own its vertices, and a matched
V2 close-up rendered at the pose, aimed at the cluster. Writes boards and a
receipt; writes no .blend. Approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-pose-crossing-audit/1"
INSTRUMENT = "pose_crossing_audit"
INSTRUMENT_VERSION = "2"   # 2: per-cluster material pairs
ARMATURE_NAME = "Beeruz_Armature"
CLUSTER_M = 0.035
MAX_CLUSTER_BOARDS = 4
#: close-up distance: 0.35 m framed bare skin patches without context (run 102445Z)
CLOSEUP_DISTANCE_M = 0.65
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}
BODY_POSES = ("elbow_bend", "wrist_bend", "hip_flex", "knee_bend", "neck_turn", "tail_sway", "shoulder_raise", "tpose")


def _coords(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); return co.reshape(-1, 3)


def _apply_pose(rig, name):
    import bpy
    from blender_scripts.authoring.lb_rig import rigboards
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"; b.rotation_euler = (0.0, 0.0, 0.0); b.location = (0.0, 0.0, 0.0); b.scale = (1.0, 1.0, 1.0)
    rotations = dict(dict(rigboards.POSES)[name])
    for bone_name, axis, degrees in rigboards.CHAIN_POSES.get(name, []):
        rotations[bone_name] = (axis, degrees)
    for bone_name, (axis, degrees) in rotations.items():
        b = rig.pose.bones.get(bone_name)
        if b is None:
            continue
        e = list(b.rotation_euler); e[AXIS_INDEX[axis]] = math.radians(degrees); b.rotation_euler = e
    bpy.context.view_layer.update()
    return rotations


def _evaluated(obj):
    import bpy
    dg = bpy.context.evaluated_depsgraph_get(); ev = obj.evaluated_get(dg); me = ev.to_mesh()
    co = _coords(me); m = np.array(ev.matrix_world); pts = co @ m[:3, :3].T + m[:3, 3]
    me.calc_loop_triangles(); tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    mats = np.array([t.material_index for t in me.loop_triangles], dtype=np.int64)
    ev.to_mesh_clear()
    _evaluated.last_material_index = mats
    return pts, tris


def _crossings(pts, tris):
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons([tuple(p) for p in pts], [list(map(int, t)) for t in tris], all_triangles=True)
    out = set()
    for a, b in tree.overlap(tree):
        if a < b and not (set(tris[a]) & set(tris[b])):
            out.add((int(a), int(b)))
    return out


def _cluster(points, radius):
    """Greedy single-linkage clustering by radius; returns a label per point."""
    n = len(points); labels = -np.ones(n, dtype=int); k = 0
    for i in range(n):
        if labels[i] >= 0:
            continue
        stack = [i]; labels[i] = k
        while stack:
            j = stack.pop()
            near = np.nonzero((labels < 0) & (np.linalg.norm(points - points[j], axis=1) <= radius))[0]
            for q in near:
                labels[q] = k; stack.append(int(q))
        k += 1
    return labels, k


def run_audit(job: dict) -> dict:
    import bpy
    from mathutils import Vector
    from factory.qa import writerprovenance

    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"; boards_dir.mkdir(parents=True, exist_ok=True)
    timeline = []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})
    subject = Path(job["subject"]["path"]); subject_sha, _ = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named bound candidate")
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    rig = bpy.data.objects[ARMATURE_NAME]; cand = bpy.data.objects["af_candidate"]
    group_names = [b.name for b in rig.data.bones]
    # dominant bone per vertex, for naming a cluster's region
    me = cand.data; dom = {}
    gi = {g.index: g.name for g in cand.vertex_groups}
    for v in me.vertices:
        if v.groups:
            g = max(v.groups, key=lambda x: x.weight); dom[v.index] = gi.get(g.group)
    _apply_pose(rig, "rest")
    rest_pts, tris = _evaluated(cand)
    tri_mat = _evaluated.last_material_index
    slot_names = [(s_.material.name if s_.material else "?") for s_ in cand.material_slots]
    rest_cross = _crossings(rest_pts, tris)
    mark("rest crossings %d" % len(rest_cross))
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    results, boards = {}, {}
    for pname in BODY_POSES:
        applied = _apply_pose(rig, pname)
        pts, _ = _evaluated(cand)
        cr = _crossings(pts, tris); new = cr - rest_cross
        if not new:
            results[pname] = {"applied": {k: list(v) for k, v in applied.items()}, "new_crossings": 0, "clusters": []}
            mark("%s: 0 new" % pname); continue
        pairs = list(new)
        cent = np.array([(rest_pts[tris[a]].mean(axis=0) + rest_pts[tris[b]].mean(axis=0)) / 2 for a, b in pairs])
        labels, k = _cluster(cent, CLUSTER_M)
        clusters = []
        for c in range(k):
            idx = np.nonzero(labels == c)[0]
            verts = set(int(x) for i in idx for x in np.concatenate([tris[pairs[i][0]], tris[pairs[i][1]]]))
            bones = {}
            for v in verts:
                bones[dom.get(v, "?")] = bones.get(dom.get(v, "?"), 0) + 1
            clusters.append({"pairs": int(len(idx)), "rest_centroid_mm": (cent[idx].mean(axis=0) * 1000).round(1).tolist(),
                             "rest_bbox_mm": [(cent[idx].min(axis=0) * 1000).round(1).tolist(), (cent[idx].max(axis=0) * 1000).round(1).tolist()],
                             "vertices": len(verts), "dominant_bones": dict(sorted(bones.items(), key=lambda kv: -kv[1])[:4])})
            # WHICH SURFACES cross: a count over (material, material) pairs,
            # so a fold inside one surface and one surface passing into
            # another are told apart
            mp = {}
            for i in idx:
                a_, b_ = pairs[i]
                na, nb = sorted((slot_names[tri_mat[a_]] if tri_mat[a_] < len(slot_names) else "?",
                                 slot_names[tri_mat[b_]] if tri_mat[b_] < len(slot_names) else "?"))
                mp[na + " x " + nb] = mp.get(na + " x " + nb, 0) + 1
            clusters[-1]["material_pairs"] = dict(sorted(mp.items(), key=lambda kv: -kv[1]))
        clusters.sort(key=lambda c: -c["pairs"])
        # close-up boards at the pose, aimed at the biggest clusters (posed centroid)
        for ci, cl in enumerate(clusters[:MAX_CLUSTER_BOARDS]):
            aim_rest = np.array(cl["rest_centroid_mm"]) / 1000.0
            # posed location of the cluster: the posed centroid of its faces
            posed = np.array([(pts[tris[a]].mean(axis=0) + pts[tris[b]].mean(axis=0)) / 2 for a, b in pairs])
            mask = np.linalg.norm(cent - aim_rest, axis=1) <= CLUSTER_M * 2
            aim = posed[mask].mean(axis=0) if mask.any() else aim_rest
            for view, direction in (("front", (0.0, -1.0, 0.15)), ("side", (1.0 if aim[0] >= 0 else -1.0, -0.3, 0.1))):
                eye = np.array(direction) / np.linalg.norm(direction)
                spec = {"position_m": (aim + eye * CLOSEUP_DISTANCE_M).tolist(), "look_at_m": aim.tolist(), "focal_mm": 85.0}
                cam = render_common.place_camera("af-pca-%s-%d-%s" % (pname, ci, view), spec)
                bpy.context.view_layer.update()
                image = boards_dir / f"crossings-{pname}-cluster{ci}-{view}.png"
                boards[f"{pname}|{ci}|{view}"] = {"path": str(image), "cluster": cl, "block": render_common.render_to(image, cam, treatment="textured", allow_list=[cand.name], subject="candidate", tile="whole-character", subject_of={cand.name: "candidate"})}
            cl["boards"] = [str(boards_dir / f"crossings-{pname}-cluster{ci}-{v}.png") for v in ("front", "side")]
        results[pname] = {"applied": {k: list(v) for k, v in applied.items()}, "new_crossings": len(new), "clusters": clusters, "cluster_count": k}
        mark("%s: %d new in %d clusters" % (pname, len(new), k))
    _apply_pose(rig, "rest")
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "pose-crossing-audit", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(), "read_only": True,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "subject": {"blend": str(subject), "sha256": subject_sha}, "cluster_radius_m": CLUSTER_M, "rest_crossings": len(rest_cross),
        "poses": results, "boards": {k: v["path"] for k, v in boards.items()}, "lighting": render_common.lighting_block(bpy.context.scene),
        "timeline": timeline, "verdict": "AUDITED", "problems": [], "output": {"candidate_written": False, "read_only": True},
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
