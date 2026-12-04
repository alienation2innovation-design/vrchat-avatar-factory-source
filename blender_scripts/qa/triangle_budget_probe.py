"""WHERE THE 70,000 TRIANGLES ARE, and which of them nobody can ever see.

Gary's decision of 2026-09-14: rebuild both arms from the Meshy master
within the 70,000-triangle PC ceiling, taking triangles back in this
order and no other --

    1. permanently hidden body faces beneath clothing;
    2. duplicate or overlapping concealed surfaces;
    3. garment interiors that never become visible;
    4. low-information flat clothing panels that can keep their detail
       in textures and normals;

-- never by decimating the visible tail, legs, face, hands, clothing
silhouette or ornaments, and reporting the measured before/after budget
by region with every reclaimed triangle accounted for.

This probe is the "measured before". It opens the candidate READ-ONLY
and writes one census:

  * TRIANGLES BY REGION. Every face of the body mesh is assigned to a
    region by the dominant bone family of its vertices (head, neck,
    torso, shoulder L/R, arm L/R, hand L/R, leg L/R, tail) and to a
    colour class by sampling the base-colour texture at its UV centroid
    (`lb_retopo.common.classify_colours`, the classifier calibrated on
    this character's own palette). Other meshes (eyes, teeth, tongue)
    are counted whole.
  * CONCEALMENT. A face is CONCEALED IN A POSE when no ray leaving its
    centroid on the outward side of its normal, over a hemisphere of
    `--rays` directions, escapes the body without hitting the mesh
    again. It is PERMANENTLY concealed only when that holds at rest AND
    in every pose of the deformation board that moves the arms
    (`horizontal`, `flex90`, `horizontal_flex90` on both sides), so
    skin under the vest that appears when an arm lifts is not counted.
    Backfaces of closed garments (a face whose outward hemisphere is
    entirely inside another shell) fall out of the same test.
  * DUPLICATES. A face whose centroid lies within `--dup-mm` of another
    face with an anti-parallel or parallel normal and no shared vertex.
  * FLAT PANELS. Cloth-class faces whose every edge dihedral is under
    `--flat-deg`, grouped by connectivity, counted as the surplus a
    planar-collapse decimation would return at the declared error.

It reclaims nothing. It writes `budget-before.json` with the counts and
the face-index lists per class, so the reclaim stage can act on exactly
the faces this probe named and a reader can check that it did.

SCHEMA /2 (2026-09-15), after the first census was found to have hit
the faces it left and the reclaim it licensed punched 99 pinholes:

  * every mesh of the rig is a SUBJECT and every mesh is an OCCLUDER --
    the eyeballs' back halves inside the skull, the tooth strips and
    the tongue are probed against the body and each other, and the
    body's faces are probed against the garments' and the eyes';
  * `--rays` defaults to 128; a face escapes on the first ray that
    leaves the scene, so visible faces cost a few casts and concealed
    ones cost the full budget;
  * concealed faces are grouped into CONNECTED PATCHES and the census
    reports the patch sizes; the reclaim stage removes patches of at
    least `--min-patch` faces and never an isolated face, because 99
    isolated faces are 99 holes in a closed surface for 193 triangles;
  * `--near-escape` (default 2) additionally reports faces that escape
    on at most that many of the rays in every pose -- seen only through
    slivers -- as a separate diagnostic count, never as reclaimable.

    blender --background --python blender_scripts/qa/triangle_budget_probe.py -- \\
        --blend <rigged.blend> --out <budget-before.json> [--rays 128] [--near-escape 2]
        [--dup-mm 1.5] [--flat-deg 3.0] [--poses horizontal,flex90,horizontal_flex90]
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))
import arm_deformation_board as board                    # noqa: E402
from blender_scripts.authoring.lb_retopo.common import (  # noqa: E402
    MAT_CLASSES, classify_colours)

SCHEMA = "af-triangle-budget/2"
PC_BUDGET = 70000
DEFAULT_RAYS = 128
DEFAULT_NEAR_ESCAPE = 2
DEFAULT_DUP_MM = 1.5
DEFAULT_FLAT_DEG = 3.0
DEFAULT_POSES = ("horizontal", "flex90", "horizontal_flex90")
NEWLINE = chr(10)

#: bone name -> region family. Digit bones fall under their hand by prefix.
FAMILY = {"Hips": "torso", "Spine": "torso", "Chest": "torso", "UpperChest": "torso",
          "Neck": "neck", "Head": "head", "Jaw": "head", "LeftEye": "head", "RightEye": "head"}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            out[key] = True
        elif key is not None:
            out[key] = token
            key = None
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def family_of(bone):
    if bone in FAMILY:
        return FAMILY[bone]
    for side in ("Left", "Right"):
        if bone.startswith(side):
            rest = bone[len(side):]
            if rest in ("Shoulder",):
                return "shoulder_%s" % side.lower()
            if rest in ("UpperArm", "LowerArm", "ElbowSupport", "LowerArmTwist", "LowerArmTwistHalf"):
                return "arm_%s" % side.lower()
            if rest.startswith("Hand") or any(rest.startswith(d) for d in
                                              ("Thumb", "Index", "Middle", "Ring", "Little")):
                return "hand_%s" % side.lower()
            if rest in ("UpperLeg", "LowerLeg", "Foot", "Toes"):
                return "leg_%s" % side.lower()
    if bone.startswith("Tail"):
        return "tail"
    return "other"


def hemisphere_directions(n, seed=7):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    return v


def basecolor_image(body):
    for slot in body.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None and \
                    "basecolor" in node.image.name.lower():
                return node.image, slot.material.name
    return None, None


def face_colour_classes(body):
    """Colour class per face from the base colour at the UV centroid."""
    mesh = body.data
    image, mat_name = basecolor_image(body)
    if image is None or not mesh.uv_layers.active:
        return np.full(len(mesh.polygons), -1, dtype=np.int32), None
    w, h = image.size
    px = np.array(image.pixels[:], dtype=np.float32).reshape(h, w, 4)
    uv = mesh.uv_layers.active.data
    rgb = np.zeros((len(mesh.polygons), 3), dtype=np.float64)
    for poly in mesh.polygons:
        u = v = 0.0
        for li in poly.loop_indices:
            u += uv[li].uv.x
            v += uv[li].uv.y
        u = (u / len(poly.loop_indices)) % 1.0
        v = (v / len(poly.loop_indices)) % 1.0
        x = min(w - 1, int(u * w))
        y = min(h - 1, int(v * h))
        rgb[poly.index] = px[y, x, :3]
    classes, _sat, _val = classify_colours(rgb)
    return classes, mat_name


def escape_counts(subject_mesh, subject_points, normals, occluder_tree, dirs, offset, stop_at):
    """Per face: how many of `dirs` (on the outward side of the face's
    normal) leave the scene without hitting any occluder. Counting stops
    at `stop_at` escapes -- a face that has escaped that often is visible
    and the rest of the rays are not spent on it.

    The face's own normal is used (a decimated quad is not planar, and a
    three-vertex cross product disagreed with it by up to 150 degrees on
    this body -- measured); the origin sits `offset` off the centroid;
    and a ray that lands within a millimetre of leaving is stepped past
    rather than counted as a hit, because a non-planar quad's centroid
    is up to 0.3 mm inside its own surface. Hits on the face's own index
    cannot be told apart in a scene tree, which is what the offset and
    the step are for.
    """
    pts = np.asarray(subject_points)
    counts = np.zeros(len(subject_mesh.polygons), dtype=np.int32)
    tested = np.zeros(len(subject_mesh.polygons), dtype=np.int32)
    for poly in subject_mesh.polygons:
        idx = list(poly.vertices)
        centre = pts[idx].mean(axis=0)
        n = normals[poly.index]
        if np.linalg.norm(n) < 1e-9:
            counts[poly.index] = stop_at
            continue
        origin0 = centre + n * offset
        escaped = 0
        used = 0
        for d in dirs:
            if float(np.dot(d, n)) <= 0.05:
                continue
            used += 1
            origin = Vector(origin0)
            hit_something = False
            for _ in range(3):
                hit = occluder_tree.ray_cast(origin, Vector(d))
                if hit[0] is None:
                    break
                if hit[3] < 0.001:
                    origin = hit[0] + Vector(d) * 0.0005
                    continue
                hit_something = True
                break
            if not hit_something:
                escaped += 1
                if escaped >= stop_at:
                    break
        counts[poly.index] = escaped
        tested[poly.index] = used
    return counts, tested


def face_patches(mesh, mask):
    """Connected components (over shared edges) of the faces in `mask`."""
    edge_faces = {}
    for p in mesh.polygons:
        if not mask[p.index]:
            continue
        for e in p.edge_keys:
            edge_faces.setdefault(e, []).append(p.index)
    adjacency = {}
    for lst in edge_faces.values():
        for a in lst:
            for b in lst:
                if a != b:
                    adjacency.setdefault(a, set()).add(b)
    seen, patches = set(), []
    for start in np.flatnonzero(mask):
        start = int(start)
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            f = stack.pop()
            comp.append(f)
            for g in adjacency.get(f, ()):
                if g not in seen:
                    seen.add(g)
                    stack.append(g)
        patches.append(sorted(comp))
    patches.sort(key=len, reverse=True)
    return patches


def main():
    args = _args()
    for k in ("blend", "out"):
        if not args.get(k):
            raise SystemExit("REFUSED: --%s is required" % k)
    blend = Path(args["blend"]).resolve()
    rays = int(args.get("rays") or DEFAULT_RAYS)
    near_escape = int(args.get("near-escape") or DEFAULT_NEAR_ESCAPE)
    dup_mm = float(args.get("dup-mm") or DEFAULT_DUP_MM)
    flat_deg = float(args.get("flat-deg") or DEFAULT_FLAT_DEG)
    poses = [p for p in str(args.get("poses") or ",".join(DEFAULT_POSES)).split(",") if p]
    digest = _sha256(blend)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    scale_mm = board._scale_to_mm()
    arm, meshes = board._find_rig()
    body = max(meshes, key=lambda o: len(o.data.vertices))
    mesh = body.data
    # THE BODY IS QUADS (the export triangulates): every count below is in
    # TRIANGLES, one polygon contributing len(vertices) - 2, so the totals
    # are the ones Unity and the SDK's performance rank actually see.
    tri_of = np.array([max(1, len(p.vertices) - 2) for p in mesh.polygons], dtype=np.int64)

    # ---- regions by dominant bone family --------------------------------
    gname = {g.index: g.name for g in body.vertex_groups}
    vfam = []
    for v in mesh.vertices:
        mass = {}
        for g in v.groups:
            fam = family_of(gname[g.group])
            mass[fam] = mass.get(fam, 0.0) + g.weight
        vfam.append(max(mass, key=mass.get) if mass else "unweighted")
    face_region = []
    for poly in mesh.polygons:
        fams = [vfam[i] for i in poly.vertices]
        face_region.append(max(set(fams), key=fams.count))
    face_region = np.array(face_region)

    # ---- colour classes ----------------------------------------------------
    classes, mat_name = face_colour_classes(body)
    class_name = {cid: name for cid, name in MAT_CLASSES.items()}

    # ---- concealment at rest and in the arm poses ----------------------------
    dirs = hemisphere_directions(rays)
    offset = 2.0 / scale_mm                      # two millimetres off the surface
    tris = [tuple(p.vertices) for p in mesh.polygons]
    n_tris = int(tri_of.sum())
    subjects = list(meshes)                      # every mesh is probed, every mesh occludes

    def evaluated(obj):
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        m = ev.to_mesh()
        pts = [tuple(obj.matrix_world @ v.co) for v in m.vertices]
        rot = obj.matrix_world.to_3x3()
        nrm = np.array([tuple(rot @ p.normal) for p in m.polygons])
        ev.to_mesh_clear()
        return pts, nrm

    def scene_tree():
        all_pts, all_tris, per = [], [], {}
        for obj in subjects:
            pts, nrm = evaluated(obj)
            base = len(all_pts)
            all_pts.extend(pts)
            all_tris.extend(tuple(base + i for i in p.vertices) for p in obj.data.polygons)
            per[obj.name] = (pts, nrm)
        tree = BVHTree.FromPolygons([tuple(p) for p in all_pts], all_tris, all_triangles=False)
        return tree, per

    def clear_pose():
        for pb in arm.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

    def rotate(bone_name, axis_armature, degrees):
        rest = arm.data.bones[bone_name].matrix_local.to_3x3()
        local = rest.inverted() @ Vector(axis_armature)
        pb = arm.pose.bones[bone_name]
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(
            local.normalized(), math.radians(float(degrees)))

    names, axes = {}, {}
    for side in ("Left", "Right"):
        names[side] = board._bone_names(arm, side)
        axes[side] = board._derive_axes(arm, side, names[side])

    stop_at = near_escape + 1
    min_escapes = {}                              # mesh name -> per-face MAXIMUM escapes over poses (0 = never escapes)
    concealment = {}
    # THE MOUTH AND THE EYES ARE POSED TOO. The first census could not open
    # the jaw, so the whole oral cavity and the eye sockets read as
    # "hidden skin"; a face is hidden only if it stays hidden with every
    # viseme-class key at full value and the eyes turned to their limits.
    shape_poses = [k for k in str(args.get("shape-poses") or
                                  "JawOpen,vrc.v_aa,vrc.v_oh,vrc.v_ih,Blink,EyeWideLeft,EyeWideRight").split(",")
                   if k and mesh.shape_keys and k in mesh.shape_keys.key_blocks]
    eye_deg = float(args.get("eye-deg") or 25.0)
    eye_bones = [b.name for b in arm.data.bones if b.name in ("LeftEye", "RightEye")]
    pose_list = ["rest"] + list(poses) + ["key:" + k for k in shape_poses] +         (["eyes:%s" % d for d in ("up", "down", "in", "out")] if eye_bones else [])
    rest_pts = None
    for pose_name in pose_list:
        clear_pose()
        if mesh.shape_keys:
            for kb in mesh.shape_keys.key_blocks:
                kb.value = 0.0
        if pose_name.startswith("key:"):
            mesh.shape_keys.key_blocks[pose_name[4:]].value = 1.0
        elif pose_name.startswith("eyes:"):
            which = pose_name[5:]
            for bname in eye_bones:
                pb = arm.pose.bones[bname]
                rest = arm.data.bones[bname].matrix_local.to_3x3()
                sign = 1.0 if (bname.startswith("Left")) == (which == "out") else -1.0
                axis_world = Vector((1.0, 0.0, 0.0)) if which in ("up", "down") else Vector((0.0, 0.0, 1.0))
                deg = eye_deg * (1.0 if which == "up" else -1.0) if which in ("up", "down") else eye_deg * sign
                local = rest.inverted() @ axis_world
                pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(local.normalized(), math.radians(deg))
        elif pose_name != "rest":
            for side in ("Left", "Right"):
                for role, axis_role, magnitude in board.POSES[pose_name]:
                    degrees = (axes[side]["to_horizontal_deg"] if magnitude == "to_horizontal"
                               else float(magnitude))
                    rotate(names[side][role], axes[side]["%s_axis" % axis_role], degrees)
        bpy.context.view_layer.update()
        tree, per = scene_tree()
        concealment[pose_name] = {}
        for obj in subjects:
            pts, nrm = per[obj.name]
            counts, _tested = escape_counts(obj.data, pts, nrm, tree, dirs, offset, stop_at)
            if obj.name in min_escapes:
                min_escapes[obj.name] = np.maximum(min_escapes[obj.name], counts)   # max over poses: hidden only if hidden in EVERY pose
            else:
                min_escapes[obj.name] = counts
            t = np.array([max(1, len(p.vertices) - 2) for p in obj.data.polygons])
            concealment[pose_name][obj.name] = int(t[counts == 0].sum())
        if pose_name == "rest":
            rest_pts = np.array(per[body.name][0])
    clear_pose()
    if mesh.shape_keys:
        for kb in mesh.shape_keys.key_blocks:
            kb.value = 0.0
    concealed_all = min_escapes[body.name] == 0
    near_all = (min_escapes[body.name] > 0) & (min_escapes[body.name] <= near_escape)
    other_concealed = {}
    for obj in subjects:
        if obj is body:
            continue
        mask = min_escapes[obj.name] == 0
        t = np.array([max(1, len(p.vertices) - 2) for p in obj.data.polygons])
        patches = face_patches(obj.data, mask)
        other_concealed[obj.name] = {"triangles": int(t[mask].sum()), "faces": int(mask.sum()),
                                     "polygons": len(obj.data.polygons),
                                     "patch_sizes": [len(pch) for pch in patches[:10]],
                                     "face_indices": np.flatnonzero(mask).tolist()}

    # ---- duplicates: coincident faces with (anti)parallel normals -------------
    centres = np.array([rest_pts[list(p.vertices)].mean(axis=0) for p in mesh.polygons])
    normals = np.array([tuple(p.normal) for p in mesh.polygons])
    tree = BVHTree.FromPolygons([tuple(p) for p in rest_pts], tris, all_triangles=False)
    duplicate = np.zeros(len(mesh.polygons), dtype=bool)
    vsets = [set(p.vertices) for p in mesh.polygons]
    for i, p in enumerate(mesh.polygons):
        n = normals[i]
        for sign in (1.0, -1.0):
            origin = Vector(centres[i] + sign * n * (0.05 / scale_mm))
            hit = tree.find_nearest(origin, dup_mm / scale_mm)
            if hit[0] is None or hit[2] is None or hit[2] == i:
                continue
            j = hit[2]
            if vsets[j] & vsets[i]:
                continue
            if abs(float(np.dot(n, normals[j]))) > 0.9:
                duplicate[i] = True
                break

    # ---- flat cloth panels ----------------------------------------------------
    edge_faces = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            edge_faces.setdefault(e, []).append(p.index)
    flat = np.zeros(len(mesh.polygons), dtype=bool)
    cos_flat = math.cos(math.radians(flat_deg))
    cloth = np.isin(classes, [cid for cid, nm in class_name.items()
                              if nm in ("cloth_green", "cloth_dark", "gold")])
    for p in mesh.polygons:
        if not cloth[p.index]:
            continue
        ok = True
        for e in p.edge_keys:
            for j in edge_faces[e]:
                if j != p.index and float(np.dot(normals[p.index], normals[j])) < cos_flat:
                    ok = False
                    break
            if not ok:
                break
        flat[p.index] = ok

    skin_id = [cid for cid, nm in class_name.items() if nm == "skin"]
    skin = np.isin(classes, skin_id)
    hidden_skin = concealed_all & skin
    hidden_garment = concealed_all & ~skin & ~duplicate
    dup_concealed = duplicate & concealed_all
    flat_visible = flat & ~concealed_all

    def by_region(mask):
        out = {}
        for r in np.unique(face_region[mask]):
            out[str(r)] = int(tri_of[mask & (face_region == r)].sum())
        return out

    def tri_count(mask):
        return int(tri_of[mask].sum())

    total_body = n_tris
    others = {o.name: int(sum(max(1, len(p.vertices) - 2) for p in o.data.polygons))
              for o in meshes if o is not body}
    patches_skin = face_patches(mesh, hidden_skin)
    patches_garment = face_patches(mesh, hidden_garment)
    patches_dup = face_patches(mesh, dup_concealed)
    report = {
        "schema": SCHEMA,
        "producer": "blender_scripts/qa/triangle_budget_probe.py",
        "subject": {"path": str(blend), "sha256": digest, "body": body.name},
        "settings": {"rays": rays, "near_escape": near_escape, "dup_mm": dup_mm,
                     "flat_deg": flat_deg, "poses": poses, "shape_poses": shape_poses,
                     "eye_deg": eye_deg, "surface_offset_mm": 2.0,
                     "basecolor_material": mat_name,
                     "occluders": [o.name for o in subjects]},
        "pc_triangle_budget": PC_BUDGET,
        "totals": {"body_triangles": total_body, "other_meshes": others,
                   "all_triangles": total_body + sum(others.values()),
                   "headroom": PC_BUDGET - total_body - sum(others.values())},
        "polygons": {"body": len(mesh.polygons), "quads": int((tri_of == 2).sum()),
                     "triangles": int((tri_of == 1).sum()),
                     "ngons": int((tri_of > 2).sum())},
        "by_region": {str(r): tri_count(face_region == r) for r in np.unique(face_region)},
        "by_colour_class": {class_name.get(int(c), str(c)): tri_count(classes == c)
                            for c in np.unique(classes)},
        "concealed_per_pose": concealment,
        "reclaimable": {
            "1_hidden_skin_under_clothing": {"triangles": tri_count(hidden_skin),
                                             "by_region": by_region(hidden_skin),
                                             "patch_sizes": [len(pch) for pch in patches_skin[:20]],
                                             "patches": len(patches_skin)},
            "2_duplicate_overlapping_concealed": {"triangles": tri_count(dup_concealed),
                                                  "by_region": by_region(dup_concealed),
                                                  "patch_sizes": [len(pch) for pch in patches_dup[:20]],
                                                  "patches": len(patches_dup)},
            "2b_other_meshes_concealed": {name: {k: v for k, v in rec.items() if k != "face_indices"}
                                          for name, rec in other_concealed.items()},
            "3_garment_interiors_never_visible": {"triangles": tri_count(hidden_garment),
                                                  "by_region": by_region(hidden_garment),
                                                  "patch_sizes": [len(pch) for pch in patches_garment[:20]],
                                                  "patches": len(patches_garment)},
            "near_concealed_diagnostic": {"triangles": tri_count(near_all),
                                          "note": "escapes on at most %d of %d rays in every pose; seen "
                                                  "only through slivers; NOT reclaimable" % (near_escape, rays)},
            "4_flat_cloth_panels_visible": {"triangles": tri_count(flat_visible),
                                            "by_region": by_region(flat_visible),
                                            "note": "a count of flat cloth faces, not a "
                                                    "reclaim figure; a planar collapse "
                                                    "returns a fraction of them and is "
                                                    "measured by the reclaim stage"},
        },
        "face_region": face_region.tolist(),
        "face_indices": {
            "hidden_skin": np.flatnonzero(hidden_skin).tolist(),
            "duplicate_concealed": np.flatnonzero(dup_concealed).tolist(),
            "garment_interior": np.flatnonzero(hidden_garment).tolist(),
            "flat_cloth_visible": np.flatnonzero(flat_visible).tolist(),
        },
        "patches": {"hidden_skin": patches_skin, "duplicate_concealed": patches_dup,
                    "garment_interior": patches_garment},
        "other_meshes_concealed_face_indices": {name: rec["face_indices"]
                                                for name, rec in other_concealed.items()},
        "min_escapes_body": min_escapes[body.name].tolist(),
        "approves": "NOTHING. It counts; the reclaim stage acts on these indices "
                    "and proves the visible set unchanged.",
    }
    out = Path(args["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + NEWLINE,
                   encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("totals", "by_region", "by_colour_class",
                                             "concealed_per_pose")}, indent=1, sort_keys=True))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "by_region"}
                      for k, v in report["reclaimable"].items()}, indent=1, sort_keys=True))
    print("WROTE", out)


if __name__ == "__main__":
    main()
