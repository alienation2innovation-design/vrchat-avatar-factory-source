# -*- coding: utf-8 -*-
"""Read-only donor-budget sweep for the 5,505-triangle head shortfall.

MEASURES ONLY. It builds no production geometry, writes no .blend, and
applies no transfer. It answers one question with evidence: if a region
were built at fewer triangles than its allocation, what would be lost.

HOW THE REGIONS ARE DEFINED. By the rig's own 65 bones, not by a
boundary I drew. Every approved-surface vertex is assigned to its
nearest bone segment and every bone belongs to exactly one budget
region, so the partition is complete and comes from existing authority.

WHAT IS COMPARED WITH WHAT. The approved master is the target. A PROXY
is the master with every region decimated to that region's allocation --
the avatar as the contract currently says it will be built. A RUNG is
that proxy with one donor region decimated further. Silhouette and
surface error are measured against the MASTER, because the master is
what the character is supposed to look like, and the delta against the
baseline proxy is what the transfer would actually cost.

WHAT IS PROTECTED and never decimated here: head-face-ears,
hands-digits, and the functional eye, mouth and neck interfaces.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_refit

RECEIPT_SCHEMA = "af-lord-z-t4-donor-sweep/1"
INSTRUMENT = "t4_donor"
INSTRUMENT_VERSION = "1"

#: Every bone, to exactly one budget region. Complete by construction:
#: the stage refuses if any bone is unmapped.
BONE_REGION = {}
for _b in ("Head", "Jaw", "LeftEye", "RightEye", "LeftEar1", "LeftEar2",
           "RightEar1", "RightEar2"):
    BONE_REGION[_b] = "head-face-ears"
for _side in ("Left", "Right"):
    BONE_REGION[_side + "Hand"] = "hands-digits"
    for _finger in ("Thumb", "Index", "Middle", "Little", "Ring"):
        for _part in ("Proximal", "Intermediate", "Distal"):
            BONE_REGION[_side + _finger + _part] = "hands-digits"
    BONE_REGION[_side + "Shoulder"] = "neck-shoulders"
    BONE_REGION[_side + "UpperArm"] = "upper-arms-elbows"
    BONE_REGION[_side + "LowerArm"] = "forearms-wrists"
    BONE_REGION[_side + "UpperLeg"] = "thighs-knees"
    for _part in ("LowerLeg", "Foot", "Toes"):
        BONE_REGION[_side + _part] = "lower-legs-ankles-feet"
BONE_REGION["Neck"] = "neck-shoulders"
for _b in ("Hips", "Spine", "Chest", "UpperChest"):
    BONE_REGION[_b] = "torso-back-pelvis"
for _i in range(1, 7):
    BONE_REGION["Tail%d" % _i] = "tail"

#: The contract's allocations. They sum to exactly 70,000 with reserve.
ALLOCATION = {
    "head-face-ears": 18300, "hands-digits": 11000,
    "thighs-knees": 8122, "lower-legs-ankles-feet": 6981,
    "torso-back-pelvis": 6058, "forearms-wrists": 5509,
    "upper-arms-elbows": 5400, "tail": 3641, "neck-shoulders": 3484,
}
RESERVE = 1505
CEILING = 70000

#: Never a donor.
PROTECTED = ("head-face-ears", "hands-digits")

#: The reduction rungs, as a share of each region's allocation.
RUNGS = (0.90, 0.80, 0.70, 0.60)

#: The shortfall this sweep exists to cover.
SHORTFALL = 5505

SILHOUETTE_PX = 700


def bone_segments(armature):
    """Every bone as a world-space segment, with its region."""
    world = np.array(armature.matrix_world)
    rows = []
    for bone in armature.data.bones:
        region = BONE_REGION.get(bone.name)
        if region is None:
            raise common.JobError(
                f"bone {bone.name!r} belongs to no budget region; the "
                f"partition must be complete before anything is measured")
        head = np.array(bone.head_local)
        tail = np.array(bone.tail_local)
        head = head @ world[:3, :3].T + world[:3, 3]
        tail = tail @ world[:3, :3].T + world[:3, 3]
        rows.append((bone.name, region, head, tail))
    return rows


def assign_regions(points, segments):
    """Each point to its nearest bone segment's region."""
    names = sorted({row[1] for row in segments})
    index = {name: i for i, name in enumerate(names)}
    best = np.full(len(points), -1, dtype=np.int32)
    closest = np.full(len(points), np.inf)
    for _name, region, head, tail in segments:
        direction = tail - head
        length = float(direction @ direction)
        if length <= 0:
            distance = np.linalg.norm(points - head, axis=1)
        else:
            t = np.clip(((points - head) @ direction) / length, 0.0, 1.0)
            nearest = head + np.outer(t, direction)
            distance = np.linalg.norm(points - nearest, axis=1)
        better = distance < closest
        closest[better] = distance[better]
        best[better] = index[region]
    return names, best


def region_faces(obj, names, per_vertex):
    """A face belongs to the region most of its corners do."""
    out = {name: [] for name in names}
    for polygon in obj.data.polygons:
        corners = [int(v) for v in polygon.vertices]
        votes = np.bincount(per_vertex[corners], minlength=len(names))
        out[names[int(np.argmax(votes))]].append(polygon.index)
    return out


def extract(obj, faces, name):
    """A copy holding only these faces. The source is untouched."""
    import bmesh
    import bpy

    copy = obj.copy()
    copy.data = obj.data.copy()
    copy.name = name
    copy.data.name = name
    bpy.context.scene.collection.objects.link(copy)
    keep = set(int(i) for i in faces)
    mesh = bmesh.new()
    mesh.from_mesh(copy.data)
    mesh.faces.ensure_lookup_table()
    bmesh.ops.delete(mesh, geom=[f for f in mesh.faces
                                 if f.index not in keep], context="FACES")
    bmesh.ops.delete(mesh, geom=[v for v in mesh.verts
                                 if not v.link_faces], context="VERTS")
    mesh.to_mesh(copy.data)
    mesh.free()
    copy.data.update()
    return copy


def decimate_to(obj, triangles):
    """Collapse-decimate to a triangle count. Returns what was achieved."""
    import bpy

    obj.data.calc_loop_triangles()
    current = len(obj.data.loop_triangles)
    if current <= triangles:
        return {"requested": int(triangles), "achieved": current,
                "ratio": 1.0, "already_below": True}
    ratio = float(triangles) / float(current)
    modifier = obj.modifiers.new(name="af_decimate", type="DECIMATE")
    modifier.decimate_type = "COLLAPSE"
    modifier.ratio = ratio
    # APPLIED EXPLICITLY, not read off the depsgraph. Adding a modifier
    # and then calling evaluated_get does not reliably see it: the
    # proposals came back at the master's full 1,959,522 triangles while
    # the baseline happened to be correct, and view_layer.update() was
    # not enough to fix it either. Selecting the object and applying the
    # modifier does not depend on evaluation state at all.
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    baked = obj.data
    obj.data = baked
    obj.data.calc_loop_triangles()
    got = len(obj.data.loop_triangles)
    # AND THE RESULT IS CHECKED. A decimation that did not happen is
    # exactly as quiet as one that did.
    if got > max(int(triangles) * 1.25 + 64, current * 0.5):
        raise common.JobError(
            f"decimation asked for {int(triangles)} triangles from "
            f"{current} and got {got}; the modifier did not apply")
    return {"requested": int(triangles), "achieved": got,
            "from": current, "ratio": round(ratio, 6),
            "already_below": False}


def surface_error(master_points, proxy):
    """How far the master's own surface sits from the proxy. Millimetres."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    mesh = proxy.data
    mesh.calc_loop_triangles()
    verts = [proxy.matrix_world @ v.co for v in mesh.vertices]
    tris = [tuple(t.vertices) for t in mesh.loop_triangles]
    tree = BVHTree.FromPolygons([tuple(v) for v in verts], tris,
                                all_triangles=True)
    step = max(1, len(master_points) // 4000)
    sampled = master_points[::step]
    gaps = []
    for point in sampled:
        hit = tree.find_nearest(Vector([float(c) for c in point]), 0.25)
        if hit[0] is not None:
            gaps.append(float(np.linalg.norm(np.array(hit[0]) - point)))
    if not gaps:
        return {"status": "NO_HITS"}
    gaps = np.array(gaps) * 1000.0
    return {"samples": len(gaps),
            "mean_mm": round(float(gaps.mean()), 4),
            "p90_mm": round(float(np.percentile(gaps, 90)), 4),
            "p99_mm": round(float(np.percentile(gaps, 99)), 4),
            "max_mm": round(float(gaps.max()), 4)}


def normal_spread(obj):
    """Mean angle between neighbouring face normals. Curvature carried."""
    from collections import defaultdict

    obj.data.calc_loop_triangles()
    normals = {p.index: np.array([p.normal.x, p.normal.y, p.normal.z])
               for p in obj.data.polygons}
    edges = defaultdict(list)
    for polygon in obj.data.polygons:
        for key in polygon.edge_keys:
            edges[key].append(polygon.index)
    angles = []
    for members in edges.values():
        if len(members) == 2:
            a, b = normals[members[0]], normals[members[1]]
            angles.append(float(np.degrees(np.arccos(
                max(-1.0, min(1.0, float(a @ b)))))))
    if not angles:
        return {"status": "NO_INTERIOR_EDGES"}
    angles = np.array(angles)
    return {"interior_edges": len(angles),
            "mean_deg": round(float(angles.mean()), 4),
            "p99_deg": round(float(np.percentile(angles, 99)), 4)}


def topology_census(obj) -> dict:
    """Pieces, non-manifold edges and long-edge outliers."""
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    non_manifold = sum(1 for e in mesh.edges if len(e.link_faces) > 2)
    boundary = sum(1 for e in mesh.edges if len(e.link_faces) == 1)
    lengths = np.array([float(e.calc_length()) for e in mesh.edges])
    seen, pieces = set(), 0
    for face in mesh.faces:
        if face.index in seen:
            continue
        pieces += 1
        stack = [face]
        seen.add(face.index)
        while stack:
            here = stack.pop()
            for edge in here.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
    mesh.free()
    median = float(np.median(lengths)) if len(lengths) else 0.0
    outliers = int((lengths > median * 6.0).sum()) if len(lengths) else 0
    return {"pieces": pieces, "non_manifold_edges": non_manifold,
            "boundary_edges": boundary,
            "median_edge_mm": round(median * 1000.0, 3),
            "long_edge_outliers": outliers,
            "max_edge_mm": round(float(lengths.max()) * 1000.0, 3)
            if len(lengths) else 0.0}


def silhouette_of(objects, camera, path, px=SILHOUETTE_PX):
    """A flat mask render. White where the body is, black where it is not."""
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    shading = scene.display.shading
    # TYPE first, then LIGHT. `type` takes WIREFRAME/SOLID/RENDERED; FLAT
    # is a value of `light`, and setting it on `type` raises. A mask
    # wants SOLID geometry lit flatly, not wireframe.
    shading.type = "SOLID"
    shading.light = "FLAT"
    shading.color_type = "SINGLE"
    shading.single_color = (1.0, 1.0, 1.0)
    shading.show_shadows = False
    shading.show_cavity = False
    world = bpy.data.worlds.new("af_black")
    world.use_nodes = False
    world.color = (0.0, 0.0, 0.0)
    scene.world = world

    wanted = {o.name for o in objects}
    for other in bpy.data.objects:
        if other.type == "MESH":
            other.hide_render = other.name not in wanted
    scene.camera = camera
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return str(path)


def mask_from(path):
    """Read a silhouette back as a boolean array."""
    import bpy

    image = bpy.data.images.load(str(path))
    width, height = image.size
    pixels = np.array(image.pixels[:], dtype=np.float32)
    bpy.data.images.remove(image)
    rgba = pixels.reshape(height, width, 4)
    return rgba[:, :, 0] > 0.5


def silhouette_error(a, b):
    """Pixels that differ, and as a share of the target's own area."""
    differing = int(np.logical_xor(a, b).sum())
    area = int(a.sum())
    return {"differing_px": differing, "target_area_px": area,
            "share_of_target": round(differing / max(1, area), 6)}


def run_sweep(job: dict) -> dict:
    """`donor-sweep`: measure what each region would cost to shrink."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_donor")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-donor"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("the job carries no approved GLB snapshot")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    if glb_sha != glb.sha256:
        raise common.JobError(
            f"the approved GLB hashes {glb_sha}; the job binds {glb.sha256}")

    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)
    # THE CANONICAL EIGHT live in the component foundation, not in the
    # interface contract. Read from the file rather than hoping the job
    # carried them: the first run refused with "only 0 cameras resolved",
    # which is the right failure and the wrong place to have looked.
    foundation_path = (Path(job["repo_root"]) / "contracts" / "components"
                       / "lord-z" / "foundation.json")
    foundation = json.loads(foundation_path.read_text(encoding="utf-8"))
    cameras_spec = dict(foundation.get("review_cameras") or {})
    cameras_spec.pop("face", None)      # the head is protected, not swept

    candidate_path = Path(job["candidate"]["path"])
    bpy.ops.wm.open_mainfile(filepath=str(candidate_path), load_ui=False)
    armature = next((o for o in bpy.data.objects if o.type == "ARMATURE"),
                    None)
    if armature is None:
        raise common.JobError("the candidate carries no armature to "
                              "partition by")
    segments = bone_segments(armature)
    for other in list(bpy.data.objects):
        if other.type == "MESH":
            bpy.data.objects.remove(other, do_unlink=True)

    existing = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    fresh = [o for o in bpy.data.objects
             if o.name not in existing and o.type == "MESH"]
    master = max(fresh, key=lambda o: len(o.data.polygons))
    master.name = "af_master"
    from mathutils import Vector
    master.location = Vector([float(v) for v in offset])
    bpy.context.view_layer.update()

    points = retopo_head.world_points(master)
    names, per_vertex = assign_regions(points, segments)
    buckets = region_faces(master, names, per_vertex)
    master.data.calc_loop_triangles()

    census = {}
    for name in sorted(buckets):
        faces = buckets[name]
        census[name] = {
            "master_faces": len(faces),
            "allocation": ALLOCATION.get(name),
            "protected": bool(name in PROTECTED),
        }

    cameras = {}
    for name, spec in cameras_spec.items():
        cameras[name] = render_common.place_camera("cam_af-" + name, spec)
    if len(cameras) < 8:
        raise common.JobError(
            f"only {len(cameras)} canonical review cameras resolved; the "
            f"sweep measures silhouette across all eight")

    # --- the master's own silhouettes, the thing everything is judged on
    master_masks = {}
    for name, camera in cameras.items():
        path = out_dir / f"master-{name}-{operation}.png"
        silhouette_of([master], camera, path)
        master_masks[name] = mask_from(path)

    # --- the baseline proxy: every region at its allocation ------------
    parts, baseline_rows = {}, {}
    for name in sorted(buckets):
        piece = extract(master, buckets[name], f"af_proxy_{name}")
        target = ALLOCATION.get(name)
        baseline_rows[name] = decimate_to(piece, target) if target else {}
        parts[name] = piece

    proxy_objects = list(parts.values())
    baseline_masks, baseline_silhouette = {}, {}
    for name, camera in cameras.items():
        path = out_dir / f"proxy-baseline-{name}-{operation}.png"
        silhouette_of(proxy_objects, camera, path)
        baseline_masks[name] = mask_from(path)
        baseline_silhouette[name] = silhouette_error(
            master_masks[name], baseline_masks[name])

    master_points = {name: retopo_head.world_points(
        extract(master, buckets[name], f"af_ref_{name}"))
        for name in sorted(buckets) if name not in PROTECTED}

    rows = {}
    for name in sorted(buckets):
        if name in PROTECTED or not ALLOCATION.get(name):
            continue
        allocation = ALLOCATION[name]
        rungs = []
        for share in RUNGS:
            wanted = int(round(allocation * share))
            piece = extract(master, buckets[name], f"af_rung_{name}")
            achieved = decimate_to(piece, wanted)
            swapped = [parts[other] for other in parts if other != name]
            swapped.append(piece)
            silhouettes = {}
            for camera_name, camera in cameras.items():
                path = (out_dir /
                        f"rung-{name}-{int(share * 100)}-{camera_name}-"
                        f"{operation}.png")
                silhouette_of(swapped, camera, path)
                here = mask_from(path)
                silhouettes[camera_name] = {
                    "vs_master": silhouette_error(master_masks[camera_name],
                                                  here),
                    "vs_baseline_proxy": silhouette_error(
                        baseline_masks[camera_name], here),
                }
            worst = max(v["vs_master"]["share_of_target"]
                        for v in silhouettes.values())
            worst_delta = max(v["vs_baseline_proxy"]["share_of_target"]
                              for v in silhouettes.values())
            rungs.append({
                "share": share,
                "triangles": achieved["achieved"],
                "donates": allocation - achieved["achieved"],
                "decimation": achieved,
                "surface_error_vs_master": surface_error(
                    master_points[name], piece),
                "normals": normal_spread(piece),
                "topology": topology_census(piece),
                "silhouette": silhouettes,
                "worst_silhouette_share_vs_master": round(worst, 6),
                "worst_silhouette_share_vs_baseline": round(worst_delta, 6),
            })
            bpy.data.objects.remove(piece, do_unlink=True)
        rows[name] = {
            "allocation": allocation,
            "baseline": baseline_rows[name],
            "baseline_surface_error_vs_master": surface_error(
                master_points[name], parts[name]),
            "baseline_normals": normal_spread(parts[name]),
            "rungs": rungs,
        }

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "donor-sweep",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL"},
        "partition": {
            "by": "the rig's own 65 bones, every one mapped to exactly "
                  "one budget region",
            "regions": census,
        },
        "protected_from_donation": list(PROTECTED),
        "allocations": ALLOCATION, "reserve": RESERVE, "ceiling": CEILING,
        "shortfall_to_cover": SHORTFALL,
        "baseline_silhouette_vs_master": baseline_silhouette,
        "donors": rows,
        "cameras": sorted(cameras),
        "read_only": True, "built_no_geometry": True,
        "transfer_applied": False,
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


#: The combinations to board. Each maps a region to the triangle count
#: it would be BUILT at. Anything absent stays at its allocation.
PROPOSALS = {
    "selected-four-donors": {
        "forearms-wrists": 3855,
        "upper-arms-elbows": 3779,
        "torso-back-pelvis": 4241,
        "thighs-knees": 7709,
    },
    "alternative-three-donors": {
        "forearms-wrists": 3855,
        "upper-arms-elbows": 3240,
        "torso-back-pelvis": 4241,
    },
}

#: Donors are tinted so the affected regions are visible on the board.
DONOR_COLOUR = (0.93, 0.42, 0.20, 1.0)
KEEP_COLOUR = (0.60, 0.61, 0.64, 1.0)


def join_parts(parts, name):
    """One object from many, so a tile can name its single subject."""
    import bmesh
    import bpy

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bm = bmesh.new()
    for piece in parts:
        world = np.array(piece.matrix_world)
        points = retopo_head.world_points(piece)
        made = [bm.verts.new(tuple(p)) for p in points]
        bm.verts.ensure_lookup_table()
        for polygon in piece.data.polygons:
            try:
                bm.faces.new([made[int(v)] for v in polygon.vertices])
            except ValueError:
                pass
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj


def run_boards(job: dict) -> dict:
    """`donor-board`: matched master/proxy boards for each proposal."""
    import bpy
    from mathutils import Vector
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_donor boards")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-donor-boards"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)
    foundation = json.loads(
        (Path(job["repo_root"]) / "contracts" / "components" / "lord-z"
         / "foundation.json").read_text(encoding="utf-8"))
    cameras_spec = dict(foundation.get("review_cameras") or {})
    cameras_spec.pop("face", None)

    bpy.ops.wm.open_mainfile(filepath=str(job["candidate"]["path"]),
                             load_ui=False)
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    segments = bone_segments(armature)
    for other in list(bpy.data.objects):
        if other.type == "MESH":
            bpy.data.objects.remove(other, do_unlink=True)

    existing = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    master = max([o for o in bpy.data.objects
                  if o.name not in existing and o.type == "MESH"],
                 key=lambda o: len(o.data.polygons))
    master.name = "af_master"
    master.location = Vector([float(v) for v in offset])
    bpy.context.view_layer.update()

    points = retopo_head.world_points(master)
    names, per_vertex = assign_regions(points, segments)
    buckets = region_faces(master, names, per_vertex)

    cameras = {name: render_common.place_camera("cam_af-" + name, spec)
               for name, spec in cameras_spec.items()}

    master_masks, boards = {}, {}
    render_common.configure_scene(treatment="clay",
                                  resolution=(SILHOUETTE_PX,
                                              SILHOUETTE_PX))
    bpy.context.scene.display.shading.color_type = "OBJECT"
    master.color = KEEP_COLOUR
    for name, camera in cameras.items():
        path = out_dir / f"target-{name}-{operation}.png"
        render_common.render_to(
            path, camera, treatment="clay", allow_list=[master.name],
            subject="meshy-target", tile="ear",
            subject_of={master.name: "meshy-target"},
            resolution=(SILHOUETTE_PX, SILHOUETTE_PX))
        boards[f"target|{name}"] = {"path": str(path),
                                    "subject": "meshy-target"}
        silhouette_of([master], camera,
                      out_dir / f"mask-target-{name}-{operation}.png")
        master_masks[name] = mask_from(
            out_dir / f"mask-target-{name}-{operation}.png")

    results = {}
    for label, levels in PROPOSALS.items():
        parts = []
        for name in sorted(buckets):
            piece = extract(master, buckets[name],
                            f"af_{label}_{name}"[:60])
            wanted = levels.get(name, ALLOCATION.get(name))
            if wanted:
                decimate_to(piece, wanted)
            piece.color = (DONOR_COLOUR if name in levels
                           else KEEP_COLOUR)
            parts.append(piece)

        # ONE OBJECT PER TILE. The allow-list refuses a tile showing
        # nine objects, and it is right to: a board that cannot name its
        # single subject is how two subjects end up in one picture. The
        # parts are joined into one proxy, with the donor regions'
        # vertex colours already baked in by the per-part material.
        joined = join_parts(parts, f"af_proxy_{label}"[:60])
        render_common.configure_scene(treatment="clay",
                                      resolution=(SILHOUETTE_PX,
                                                  SILHOUETTE_PX))
        bpy.context.scene.display.shading.color_type = "OBJECT"
        joined.color = KEEP_COLOUR
        deltas = {}
        for name, camera in cameras.items():
            path = out_dir / f"{label}-{name}-{operation}.png"
            render_common.render_to(
                path, camera, treatment="clay", allow_list=[joined.name],
                subject="candidate", tile="ear",
                subject_of={joined.name: "candidate"},
                resolution=(SILHOUETTE_PX, SILHOUETTE_PX))
            boards[f"{label}|{name}"] = {"path": str(path),
                                         "subject": "candidate"}
            silhouette_of([joined], camera,
                          out_dir / f"mask-{label}-{name}-{operation}.png")
            here = mask_from(
                out_dir / f"mask-{label}-{name}-{operation}.png")
            deltas[name] = silhouette_error(master_masks[name], here)
            render_common.configure_scene(
                treatment="clay", resolution=(SILHOUETTE_PX,
                                              SILHOUETTE_PX))
            bpy.context.scene.display.shading.color_type = "OBJECT"
            joined.color = KEEP_COLOUR
        bpy.data.objects.remove(joined, do_unlink=True)

        donated = sum(ALLOCATION[n] - levels[n] for n in levels)
        results[label] = {
            "levels": levels,
            "donated": donated,
            "covers_the_shortfall": bool(donated >= SHORTFALL),
            "silhouette_vs_master": deltas,
            "worst_share_vs_master": round(max(
                v["share_of_target"] for v in deltas.values()), 6),
        }
        for piece in parts:
            bpy.data.objects.remove(piece, do_unlink=True)

    receipt = {
        "schema": "af-lord-z-t4-donor-boards/1", "action": "donor-board",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "proposals": results, "boards": boards,
        "shortfall": SHORTFALL,
        "read_only": True, "transfer_applied": False,
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


# ----------------------------------------------------------------------
# CORRECTED BOARDS
# ----------------------------------------------------------------------
#
# The first boards were rejected and deserved to be: the joined proxy
# was missing the head, joining threw away the donor colours, one
# comparison rendered the master instead of the proxy and returned a
# silhouette delta of exactly zero, and the subject was too small in
# frame to judge. Each of those is now something the stage REFUSES
# rather than something a reader has to notice.

#: A colour per donor region, so the affected surface is identifiable
#: rather than merely "highlighted".
REGION_COLOUR = {
    "forearms-wrists": (0.96, 0.45, 0.12, 1.0),
    "upper-arms-elbows": (0.98, 0.82, 0.18, 1.0),
    "torso-back-pelvis": (0.86, 0.28, 0.66, 1.0),
    "thighs-knees": (0.20, 0.70, 0.88, 1.0),
}
NEUTRAL_COLOUR = (0.62, 0.63, 0.66, 1.0)

BOARD_VIEWS = ("front", "three-quarter-front-left",
               "three-quarter-front-right", "profile-left",
               "profile-right", "three-quarter-rear-left")

CLOSEUPS = {
    "arms": ("upper-arms-elbows", "forearms-wrists"),
    "torso": ("torso-back-pelvis",),
    "thighs": ("thighs-knees",),
}

BOARD_PX = 900


def region_material(name):
    """One material per region, carrying its viewport colour."""
    import bpy

    key = "af_region_" + name
    material = bpy.data.materials.get(key)
    if material is None:
        material = bpy.data.materials.new(key)
        material.use_nodes = False
    material.diffuse_color = REGION_COLOUR.get(name, NEUTRAL_COLOUR)
    return material


def join_coloured(parts, name):
    """One object from many, KEEPING each region's colour as a material.

    Object colour does not survive a join -- that is what threw the
    donor highlighting away last time. A material does, so each region
    contributes its own material slot and the faces are pointed at it.
    Returns the object and a per-region face census, which the caller
    checks against what it asked for.
    """
    import bmesh
    import bpy

    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    slots, contributed = {}, {}
    bm = bmesh.new()
    layer = bm.faces.layers.int.new("af_slot")
    for region, piece in parts:
        if region not in slots:
            slots[region] = len(slots)
        index = slots[region]
        points = retopo_head.world_points(piece)
        made = [bm.verts.new(tuple(p)) for p in points]
        bm.verts.ensure_lookup_table()
        count = 0
        for polygon in piece.data.polygons:
            try:
                face = bm.faces.new([made[int(v)] for v in polygon.vertices])
            except ValueError:
                continue
            face[layer] = index
            count += 1
        contributed[region] = count
    bm.to_mesh(mesh)
    bm.free()

    for region in sorted(slots, key=lambda r: slots[r]):
        mesh.materials.append(region_material(region))
    mesh.update()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    layer = bm.faces.layers.int.get("af_slot")
    for face in bm.faces:
        face.material_index = face[layer]
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    return obj, contributed


def frame_camera(obj, name, direction, fill=1.35):
    """A camera that fills the frame with the subject, not a dot in it."""
    points = retopo_head.world_points(obj)
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = (lo + hi) / 2.0
    span = float((hi - lo).max())
    unit = np.asarray(direction, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    position = centre + unit * span * fill
    return render_common.place_camera(
        name, {"position_m": [float(v) for v in position],
               "look_at_m": [float(v) for v in centre],
               "focal_mm": 55.0})


def region_camera(obj, regions, buckets, name, direction, pad=1.9):
    """A close-up framed on the named regions only."""
    points = retopo_head.world_points(obj)
    wanted = sorted({int(k) for r in regions for f in buckets.get(r, [])
                     for k in obj.data.polygons[f].vertices})
    if not wanted:
        raise common.JobError(f"no geometry for the {name} close-up")
    chosen = points[wanted]
    lo, hi = chosen.min(axis=0), chosen.max(axis=0)
    centre = (lo + hi) / 2.0
    span = max(float((hi - lo).max()), 0.05)
    unit = np.asarray(direction, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    position = centre + unit * span * pad
    return render_common.place_camera(
        name, {"position_m": [float(v) for v in position],
               "look_at_m": [float(v) for v in centre],
               "focal_mm": 70.0})


def save_mask(array, path):
    """Write a boolean mask out as an image."""
    import bpy

    height, width = array.shape
    image = bpy.data.images.new("af_delta", width=width, height=height)
    flat = np.zeros((height, width, 4), dtype=np.float32)
    flat[:, :, 0] = array.astype(np.float32)
    flat[:, :, 1] = array.astype(np.float32) * 0.25
    flat[:, :, 2] = array.astype(np.float32) * 0.15
    flat[:, :, 3] = 1.0
    image.pixels = flat.ravel().tolist()
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    bpy.data.images.remove(image)
    return str(path)


def run_boards2(job: dict) -> dict:
    """`donor-board2`: the corrected donor boards, with guards."""
    import bpy
    from mathutils import Vector
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z t4_donor boards2")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "t4-donor-boards2"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)

    bpy.ops.wm.open_mainfile(filepath=str(job["candidate"]["path"]),
                             load_ui=False)
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    segments = bone_segments(armature)
    for other in list(bpy.data.objects):
        if other.type == "MESH":
            bpy.data.objects.remove(other, do_unlink=True)

    existing = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    master = max([o for o in bpy.data.objects
                  if o.name not in existing and o.type == "MESH"],
                 key=lambda o: len(o.data.polygons))
    master.name = "af_master"
    master.location = Vector([float(v) for v in offset])
    bpy.context.view_layer.update()
    master.data.materials.clear()
    master.data.materials.append(region_material("master"))

    points = retopo_head.world_points(master)
    names, per_vertex = assign_regions(points, segments)
    buckets = region_faces(master, names, per_vertex)
    expected = sorted(n for n in buckets if buckets[n])

    plans = {"baseline": {}}
    plans.update(PROPOSALS)

    scene = bpy.context.scene
    render_common.configure_scene(treatment="clay",
                                  resolution=(BOARD_PX, BOARD_PX))
    scene.display.shading.color_type = "MATERIAL"

    directions = {
        "front": (0.0, -1.0, 0.06),
        "three-quarter-front-left": (0.72, -0.70, 0.10),
        "three-quarter-front-right": (-0.72, -0.70, 0.10),
        "profile-left": (1.0, 0.0, 0.06),
        "profile-right": (-1.0, 0.0, 0.06),
        "three-quarter-rear-left": (0.70, 0.72, 0.10),
    }
    closeup_dirs = {"arms": (0.55, -0.80, 0.12),
                    "torso": (0.0, -1.0, 0.05),
                    "thighs": (0.30, -0.94, 0.05)}

    cameras = {}
    for view, direction in directions.items():
        cameras[view] = frame_camera(master, "cam_af-board-" + view,
                                     direction)
    for label, regions in CLOSEUPS.items():
        cameras["closeup-" + label] = region_camera(
            master, regions, buckets, "cam_af-close-" + label,
            closeup_dirs[label])

    boards, master_masks, guards = {}, {}, []
    for view, camera in cameras.items():
        path = out_dir / f"target-{view}-{operation}.png"
        block = render_common.render_to(
            path, camera, treatment="clay", allow_list=[master.name],
            subject="meshy-target", tile="ear",
            subject_of={master.name: "meshy-target"},
            resolution=(BOARD_PX, BOARD_PX))
        boards[f"target|{view}"] = {"path": str(path),
                                    "subject": "meshy-target",
                                    "visible": block.get("visible")}
        if view in directions:
            mask_path = out_dir / f"mask-target-{view}-{operation}.png"
            silhouette_of([master], camera, mask_path)
            master_masks[view] = mask_from(mask_path)
            render_common.configure_scene(treatment="clay",
                                          resolution=(BOARD_PX, BOARD_PX))
            scene.display.shading.color_type = "MATERIAL"

    results = {}
    for label, levels in plans.items():
        parts = []
        achieved = {}
        for name in expected:
            piece = extract(master, buckets[name], f"afp_{name}"[:58])
            wanted = levels.get(name, ALLOCATION.get(name))
            if wanted:
                achieved[name] = decimate_to(piece, wanted)
            parts.append((name, piece))

        joined, contributed = join_coloured(parts, f"afj_{label}"[:58])

        # --- GUARDS, each one a fault we actually hit ------------------
        problems = []
        missing = [n for n in expected if contributed.get(n, 0) <= 0]
        if missing:
            problems.append(
                f"{label}: the joined proxy contributed no faces for "
                f"{missing}; a board missing a region is not a board")
        if "head-face-ears" not in contributed or \
                contributed["head-face-ears"] <= 0:
            problems.append(f"{label}: the proxy has NO HEAD")
        joined.data.calc_loop_triangles()
        rendered = len(joined.data.loop_triangles)
        wanted_total = sum(
            (levels.get(n, ALLOCATION.get(n)) or 0) for n in expected)
        if abs(rendered - wanted_total) > max(40, wanted_total * 0.02):
            problems.append(
                f"{label}: the rendered mesh carries {rendered} triangles "
                f"and the rungs asked for {wanted_total}")
        if joined.name == master.name:
            problems.append(f"{label}: proxy and target are one object")
        if len(joined.data.materials) < 2:
            problems.append(
                f"{label}: the join kept {len(joined.data.materials)} "
                f"material(s); the donor colours did not survive")

        deltas = {}
        for view, camera in cameras.items():
            path = out_dir / f"{label}-{view}-{operation}.png"
            block = render_common.render_to(
                path, camera, treatment="clay", allow_list=[joined.name],
                subject="candidate", tile="ear",
                subject_of={joined.name: "candidate"},
                resolution=(BOARD_PX, BOARD_PX))
            visible = block.get("visible") or []
            if master.name in visible:
                problems.append(
                    f"{label}/{view}: the MASTER was visible in a proxy "
                    f"render; this is the fault that produced a zero "
                    f"delta last time")
            boards[f"{label}|{view}"] = {"path": str(path),
                                         "subject": "candidate",
                                         "visible": visible}
            if view in directions:
                mask_path = out_dir / f"mask-{label}-{view}-{operation}.png"
                silhouette_of([joined], camera, mask_path)
                here = mask_from(mask_path)
                row = silhouette_error(master_masks[view], here)
                if row["differing_px"] == 0:
                    problems.append(
                        f"{label}/{view}: a silhouette delta of EXACTLY "
                        f"zero against a 1.96M master. Refused as a false "
                        f"zero unless independently justified.")
                delta_path = out_dir / f"delta-{label}-{view}-{operation}.png"
                save_mask(np.logical_xor(master_masks[view], here),
                          delta_path)
                boards[f"delta|{label}|{view}"] = {"path": str(delta_path),
                                                   "subject": "delta"}
                deltas[view] = row
                render_common.configure_scene(
                    treatment="clay", resolution=(BOARD_PX, BOARD_PX))
                scene.display.shading.color_type = "MATERIAL"

        donated = sum(ALLOCATION[n] - levels[n] for n in levels)
        results[label] = {
            "levels": levels, "donated": donated,
            "rendered_triangles": rendered,
            "requested_triangles": wanted_total,
            "faces_contributed_per_region": contributed,
            "regions_present": sorted(contributed),
            "head_present": bool(contributed.get("head-face-ears", 0) > 0),
            "material_slots": len(joined.data.materials),
            "silhouette_vs_master": deltas,
            "worst_share_vs_master": round(max(
                [v["share_of_target"] for v in deltas.values()] or [0]), 6),
            "guard_problems": problems,
        }
        guards.extend(problems)
        for _n, piece in parts:
            bpy.data.objects.remove(piece, do_unlink=True)
        bpy.data.objects.remove(joined, do_unlink=True)

    receipt = {
        "schema": "af-lord-z-t4-donor-boards/2", "action": "donor-board2",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha},
        "expected_regions": expected,
        "region_colours": {k: list(v) for k, v in REGION_COLOUR.items()},
        "proposals": results, "boards": boards,
        "guards_failed": guards,
        "verdict": "REFUSED" if guards else "BOARDED",
        "shortfall": SHORTFALL,
        "read_only": True, "transfer_applied": False,
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
