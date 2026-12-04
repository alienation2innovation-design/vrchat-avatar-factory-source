"""Is a limb part JOINED to anything it should not be? READ ONLY.

Gary (2026-09-27) flagged an apparent finger-to-body connection in a
diagnostic side view of e98e90a6. A picture cannot tell three things
apart, and this probe measures each one separately on the EXACT candidate:

  JOINED GEOMETRY   -- shared edges/vertices between the part's faces and
                       any other face. Every seam loop is listed with where
                       it is and what is on the other side; the only seam a
                       hand may have is its wrist ring.
  SURFACE INTERSECTION -- face pairs of the part and the rest that cross
                       (BVH overlap, no shared vertex), with the other
                       face's dominant bone and material slot, so garment
                       and skin are told apart.
  CAMERA OVERLAP    -- along the given view direction, how far the part is
                       from the surface behind/in front of it (mm), and
                       what fraction of it is occluded. Overlap in a render
                       with a positive gap here is a camera effect, not a
                       contact.

RENDERS, from the SAME orthographic camera as the diagnostic (target,
direction, span are passed in): the scene as the diagnostic showed it; the
part ISOLATED; everything-but-the-part ISOLATED; and a WIREFRAME close-up
centred on the closest approach. Isolation and wireframe are done on
throwaway copies; the candidate is opened, read and closed unchanged.

    blender -b --factory-startup --python blender_scripts/qa/limb_attachment_probe.py -- \\
        --blend <candidate.blend> --mesh <object> --armature <object> \\
        --side Left --part hand --out <dir> \\
        [--direction x,y,z] [--span 0.34] [--res 900] [--pose-transforms <dump> --pose <label>]

The PART is named by bone-name rule, not by avatar: `hand` = the side's
Hand bone plus every bone under it (digits); `forearm` = LowerArm; the
part's vertices are those whose DOMINANT weight is in that set. Nothing
here is a threshold or a verdict; it reports what the mesh contains.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

MM = 1000.0


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    for k in ("blend", "out", "side"):
        if k not in a:
            raise SystemExit("--%s is required" % k)
    return a


def _part_bones(arm, side, part):
    bones = arm.data.bones
    if part == "hand":
        root = bones.get(side + "Hand")
        if root is None:
            raise SystemExit("no bone %sHand" % side)
        out = {root.name}
        stack = list(root.children)
        while stack:
            b = stack.pop()
            out.add(b.name)
            stack.extend(b.children)
        return out
    if part == "forearm":
        return {side + "LowerArm"}
    raise SystemExit("unknown --part %r" % part)


def _loops(edges):
    """Group seam edges into connected loops; edges are (a, b) vertex pairs."""
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    seen, loops = set(), []
    for start in adj:
        if start in seen:
            continue
        comp, stack = set(), [start]
        while stack:
            v = stack.pop()
            if v in comp:
                continue
            comp.add(v)
            stack.extend(adj[v] - comp)
        seen |= comp
        loops.append(sorted(comp))
    return loops


def main() -> int:
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    a = _args()
    blend, out = Path(a["blend"]).resolve(), Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    side, part = a["side"], a.get("part", "hand")
    res = int(a.get("res", 900))
    direction = np.array([float(x) for x in (a.get("direction") or "1,0,0").split(",")])
    direction /= np.linalg.norm(direction)
    span = float(a.get("span", 0.34))

    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")] if a.get("mesh") else next(
        o for o in bpy.data.objects if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers))
    arm = bpy.data.objects[a["armature"]] if a.get("armature") else next(o for o in bpy.data.objects if o.type == "ARMATURE")

    # optional: pose the rig the way Unity did (unity_pose_replay's mapping)
    posed = None
    if a.get("pose_transforms") and a.get("pose"):
        from blender_scripts.qa import unity_pose_replay as UPR
        posed = {"transforms": {"path": a["pose_transforms"], "sha256": _sha(a["pose_transforms"])},
                 "pose": a["pose"], "note": "posed through unity_pose_replay's fitted mapping; see that module"}
        # keep it simple and explicit: this probe measures the EVALUATED mesh
        # whatever the pose; posing is the replay module's job, invoked here
        doc = json.loads(Path(a["pose_transforms"]).read_text(encoding="utf-8"))
        names = [b["name"] for b in doc["bones"]]
        rows = {(p.get("sweep") or p.get("source")): np.asarray(p["transforms"], float) for p in doc["poses"]
                if p.get("source") != "pinch.refined_start"}
        A = np.array(arm.matrix_world)
        present = [i for i, n in enumerate(names) if n in arm.data.bones]
        b_rest = np.array([(A @ np.append(np.array(arm.data.bones[names[i]].head_local), 1.0))[:3] for i in present])
        P, s, t, resid = UPR.fit_mapping(rows["rest"][present, :3], b_rest)
        posed["mapping_residual_mm"] = float(resid.max())
        rest_rot = {names[i]: UPR.quat_to_mat(rows["rest"][i, 3:]) for i in present}
        b_rest_rot = {names[i]: (A[:3, :3] @ np.array(arm.data.bones[names[i]].matrix_local)[:3, :3]) for i in present}
        from mathutils import Matrix
        Ainv = np.linalg.inv(A)
        order = []

        def visit(b):
            order.append(b.name)
            for c in b.children:
                visit(c)
        for b in arm.data.bones:
            if b.parent is None:
                visit(b)
        idx = {n: i for i, n in enumerate(names)}
        R = rows[a["pose"]]
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        bpy.context.view_layer.update()
        for name in order:
            i = idx.get(name)
            if i is None:
                continue
            D = P @ (UPR.quat_to_mat(R[i, 3:]) @ rest_rot[name].T) @ P.T
            Rw = D @ b_rest_rot[name]
            Rw = Rw / np.linalg.norm(Rw, axis=0)
            head = s * (P @ R[i, :3]) + t
            Wm = np.eye(4)
            Wm[:3, :3] = Rw
            Wm[:3, 3] = head
            arm.pose.bones[name].matrix = Matrix((Ainv @ Wm).tolist())
            bpy.context.view_layer.update()

    # ---- the evaluated mesh, world space ------------------------------------
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    Mw = np.array(body.matrix_world)
    V = np.array([tuple(v.co) for v in me.vertices]) @ Mw[:3, :3].T + Mw[:3, 3]
    polys = [tuple(p.vertices) for p in me.polygons]
    mat_index = [p.material_index for p in me.polygons]
    ev.to_mesh_clear()
    mat_names = [m.name if m else None for m in body.data.materials]

    # dominant bone per vertex, from the ORIGINAL mesh's groups (same indices)
    gname = {g.index: g.name for g in body.vertex_groups}
    dom = []
    for v in body.data.vertices:
        g = max(v.groups, key=lambda x: x.weight) if v.groups else None
        dom.append(gname[g.group] if g is not None else "")
    part_bones = _part_bones(arm, side, part)
    in_part = np.array([d in part_bones for d in dom])
    part_faces = [k for k, p in enumerate(polys) if all(in_part[i] for i in p)]
    other_faces = [k for k, p in enumerate(polys) if not all(in_part[i] for i in p)]
    part_face_set = set(part_faces)

    Am = np.array(arm.matrix_world)
    hand_head = Am[:3, :3] @ np.array(arm.pose.bones[side + "Hand"].head) + Am[:3, 3]
    la_head = Am[:3, :3] @ np.array(arm.pose.bones[side + "LowerArm"].head) + Am[:3, 3]
    fore_axis = (hand_head - la_head) / np.linalg.norm(hand_head - la_head)

    report = {"schema": "af-limb-attachment-probe/1", "read_only": True,
              "candidate": {"path": blend.as_posix(), "sha256": _sha(blend)},
              "mesh": body.name, "armature": arm.name, "side": side, "part": part,
              "part_bones": sorted(part_bones), "part_vertices": int(in_part.sum()),
              "part_faces": len(part_faces), "posed": posed, "units": "mm"}

    # ---- JOINED GEOMETRY: seam edges between part faces and other faces ------
    edge_faces = {}
    for k, p in enumerate(polys):
        n = len(p)
        for j in range(n):
            e = tuple(sorted((p[j], p[(j + 1) % n])))
            edge_faces.setdefault(e, []).append(k)
    seam_edges = [e for e, fs in edge_faces.items()
                  if any(f in part_face_set for f in fs) and any(f not in part_face_set for f in fs)]
    loops = _loops(seam_edges)
    seam_report = []
    for lp in loops:
        pts = V[lp]
        c = pts.mean(0)
        along = float(np.dot(c - la_head, fore_axis)) / np.linalg.norm(hand_head - la_head)
        other = {}
        for e in seam_edges:
            if e[0] in lp:
                for f in edge_faces[e]:
                    if f not in part_face_set:
                        for vi in polys[f]:
                            if not in_part[vi]:
                                other[dom[vi]] = other.get(dom[vi], 0) + 1
        seam_report.append({"vertices": len(lp), "centroid_mm": [round(x * MM, 1) for x in c],
                            "distance_from_hand_head_mm": round(float(np.linalg.norm(c - hand_head)) * MM, 1),
                            "fraction_along_forearm_LowerArm0_Hand1": round(along, 3),
                            "other_side_dominant_bones": dict(sorted(other.items(), key=lambda x: -x[1])[:5]),
                            "extent_mm": [round(float(x) * MM, 1) for x in (pts.max(0) - pts.min(0))]})
    report["joined_geometry"] = {
        "seam_edges": len(seam_edges), "seam_loops": len(loops), "loops": seam_report,
        "reading": ("ONE seam loop at the wrist (other side LowerArm) means the part is joined "
                    "nowhere else; any further loop is a geometric bridge and is listed above")}

    # ---- SURFACE INTERSECTION: part faces vs other faces, no shared vertex ----
    tree_part = BVHTree.FromPolygons([tuple(v) for v in V], [polys[k] for k in part_faces], all_triangles=False)
    tree_other = BVHTree.FromPolygons([tuple(v) for v in V], [polys[k] for k in other_faces], all_triangles=False)
    pairs = tree_part.overlap(tree_other)
    hits = []
    by_bone, by_mat = {}, {}
    for i, j in pairs:
        fa, fb = polys[part_faces[i]], polys[other_faces[j]]
        if set(fa) & set(fb):
            continue
        c = V[list(fb)].mean(0)
        ob = max((dom[v] for v in fb), key=lambda n: sum(1 for v in fb if dom[v] == n))
        mn = mat_names[mat_index[other_faces[j]]] if mat_index[other_faces[j]] < len(mat_names) else None
        by_bone[ob] = by_bone.get(ob, 0) + 1
        by_mat[str(mn)] = by_mat.get(str(mn), 0) + 1
        if len(hits) < 40:
            hits.append({"other_face": other_faces[j], "other_dominant_bone": ob, "other_material": mn,
                         "at_mm": [round(x * MM, 1) for x in c],
                         "distance_from_hand_head_mm": round(float(np.linalg.norm(c - hand_head)) * MM, 1)})
    report["surface_intersection"] = {"crossing_pairs_no_shared_vertex": len(by_bone) and sum(by_bone.values()),
                                      "by_other_dominant_bone": by_bone, "by_other_material": by_mat,
                                      "examples": hits}

    # ---- CAMERA OVERLAP along the view direction ------------------------------
    part_verts = np.where(in_part)[0]
    dv = Vector(direction.tolist())
    gaps_behind, gaps_front, occluded = [], [], 0
    near = None
    for vi in part_verts:
        o = Vector(V[vi].tolist())
        # towards the camera (camera sits at target + direction*5): -direction is "into the scene"
        hit_to_cam = tree_other.ray_cast(o + dv * 0.0005, dv, 5.0)
        if hit_to_cam[0] is not None:
            occluded += 1
            gaps_front.append(hit_to_cam[3])
        hit_away = tree_other.ray_cast(o - dv * 0.0005, -dv, 5.0)
        if hit_away[0] is not None:
            gaps_behind.append(hit_away[3])
            if near is None or hit_away[3] < near[0]:
                near = (hit_away[3], V[vi].copy(), np.array(hit_away[0]))
    report["camera_overlap"] = {
        "view_direction_scene_to_camera": [round(float(x), 4) for x in direction],
        "part_vertices_occluded_by_other_surface": occluded,
        "fraction_occluded": round(occluded / max(1, len(part_verts)), 4),
        "min_gap_behind_part_along_view_mm": round(float(min(gaps_behind)) * MM, 2) if gaps_behind else None,
        "min_gap_in_front_of_part_along_view_mm": round(float(min(gaps_front)) * MM, 2) if gaps_front else None,
        "closest_approach_mm": ({"part_vertex": [round(x * MM, 1) for x in near[1]],
                                 "other_surface": [round(float(x) * MM, 1) for x in near[2]]} if near else None),
        "reading": ("a positive gap with zero seam loops away from the wrist and zero crossing pairs is "
                    "CAMERA OVERLAP: the render superimposes surfaces that do not touch")}

    # ---- renders from the diagnostic's camera ----------------------------------
    scene = bpy.context.scene
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.film_transparent = False
    cam_data = bpy.data.cameras.new("af_probe_cam")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("af_probe_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (0.72, 0.72, 0.72)
    scene.view_settings.exposure = 0.0

    def shoot(name, target, span_):
        tv = Vector(target.tolist())
        cam.location = tv + dv * 5.0
        cam.rotation_euler = (tv - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam_data.ortho_scale = span_
        p = out / (name + ".png")
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        return {"file": p.name, "sha256": _sha(p)}

    others = [o for o in bpy.data.objects if o.type == "MESH" and o is not body]
    renders = {"scene_as_diagnostic": shoot("%s_%s_scene" % (side, part), hand_head, span)}

    def throwaway(keep_part: bool, wire: bool):
        cp = body.copy()
        cp.data = body.data.copy()
        cp.hide_render = False          # the body is hidden while its copies render
        scene.collection.objects.link(cp)
        for m in list(cp.modifiers):
            if m.type != "ARMATURE":
                cp.modifiers.remove(m)
        bm = bmesh.new()
        bm.from_mesh(cp.data)
        bm.faces.ensure_lookup_table()
        kill = [bm.faces[k] for k in (other_faces if keep_part else part_faces)]
        bmesh.ops.delete(bm, geom=kill, context="FACES")
        bm.to_mesh(cp.data)
        bm.free()
        if wire:
            w = cp.modifiers.new("af_wire", "WIREFRAME")
            w.thickness = 0.0006
            w.use_replace = False
        return cp

    body.hide_render = True
    for o in others:
        o.hide_render = True
    cp = throwaway(True, False)
    renders["part_isolated"] = shoot("%s_%s_part_only" % (side, part), hand_head, span)
    bpy.data.objects.remove(cp, do_unlink=True)
    cp = throwaway(False, False)
    for o in others:
        o.hide_render = False
    renders["everything_but_part"] = shoot("%s_%s_others_only" % (side, part), hand_head, span)
    bpy.data.objects.remove(cp, do_unlink=True)
    for o in others:
        o.hide_render = True
    body.hide_render = False
    wire_target = near[1] if near else hand_head
    w = body.modifiers.new("af_wire", "WIREFRAME")
    w.thickness = 0.0006
    w.use_replace = False
    renders["wireframe_closeup_at_closest_approach"] = shoot("%s_%s_wire_closeup" % (side, part), wire_target, 0.12)
    body.modifiers.remove(w)
    report["renders"] = renders
    report["camera"] = {"target_mm": [round(x * MM, 1) for x in hand_head], "direction": renders and
                        [round(float(x), 4) for x in direction], "ortho_span_m": span}

    (out / "attachment-probe.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"seam_loops": len(loops), "loops_away_from_wrist":
                      [l for l in seam_report if l["fraction_along_forearm_LowerArm0_Hand1"] < 0.7 or l["fraction_along_forearm_LowerArm0_Hand1"] > 1.3],
                      "crossing_pairs": report["surface_intersection"]["crossing_pairs_no_shared_vertex"],
                      "by_bone": by_bone, "camera_overlap": report["camera_overlap"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
