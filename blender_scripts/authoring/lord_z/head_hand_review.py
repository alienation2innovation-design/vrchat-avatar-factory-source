"""Isolate the candidate's head and hands, align them, and measure.

TASK 9 was reported wrong and this replaces it. 69,686 is the WHOLE
candidate, not the head's contribution, so the budget question was never
answered. Here the head region is isolated by the same geometric rule
the master was measured with, counted, aligned to the approved GLB, and
compared surface to surface -- overall and per sub-region.

WHAT "INTACT" MEANS, and what it does not. The master's eyelids are
sculpted SHUT. The candidate's are CUT OPEN with separate eyeballs
behind them. That difference is intentional functional construction and
must not be scored as fidelity loss: an aperture is a feature, and the
test is whether the surrounding identity -- skull, muzzle, ear silhouette
-- survived the cutting. So deviation is reported per sub-region, and the
functional features are reported as a separate inventory rather than
folded into a single number.

ALIGNMENT. The two frames never shared an origin: the master is
origin-centred and the candidate is floor-at-zero, a 0.9502 m offset.
Alignment is by bounding box -- translate centroid to centroid, scale by
the height ratio -- and the transform is RECORDED, because an unrecorded
alignment turns a framing difference into a shape claim.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import master_regions
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-head-hand-review/1"
INSTRUMENT = "head_hand_review"
INSTRUMENT_VERSION = "1"

#: Sub-regions of the head, as fractions of the head's own frame. Coarse
#: on purpose: they exist to localise a deviation, not to define anatomy.
SUBREGIONS = ("skull", "face", "muzzle", "ear-left", "ear-right")

#: A boundary edge in a closed body mesh is a CUT -- an aperture. The
#: master has none in the head; the candidate should have several.
APERTURE_MIN_EDGES = 8


def _mesh_world(obj, *, basis=True):
    mesh = obj.data
    count = len(mesh.vertices)
    raw = np.empty(count * 3, dtype=np.float64)
    keys = mesh.shape_keys
    if basis and keys and keys.key_blocks:
        keys.key_blocks[0].data.foreach_get("co", raw)
    else:
        mesh.vertices.foreach_get("co", raw)
    world = np.array(obj.matrix_world)
    return raw.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def _bounds(points):
    return points.min(axis=0), points.max(axis=0)


def alignment(candidate_points, target_points) -> dict:
    """Bounding-box alignment, recorded rather than assumed."""
    clo, chi = _bounds(candidate_points)
    tlo, thi = _bounds(target_points)
    cheight = float(chi[2] - clo[2]) or 1.0
    theight = float(thi[2] - tlo[2]) or 1.0
    scale = theight / cheight
    ccentre = (clo + chi) / 2.0
    tcentre = (tlo + thi) / 2.0
    return {
        "method": "bounding box: scale by height ratio, then centre to centre",
        "scale": round(scale, 9),
        "candidate_centre_m": [round(float(v), 6) for v in ccentre],
        "target_centre_m": [round(float(v), 6) for v in tcentre],
        "candidate_height_m": round(cheight, 6),
        "target_height_m": round(theight, 6),
        "why_recorded": ("an unrecorded alignment turns a framing "
                         "difference into a shape claim"),
    }


def apply_alignment(points, align, target_centre):
    centre = np.array(align["candidate_centre_m"], dtype=np.float64)
    return (points - centre) * align["scale"] + np.array(target_centre,
                                                         dtype=np.float64)


def head_subregion(point, frame) -> str:
    """Coarse sub-region within the head, in the head's own frame."""
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    lateral = abs(x - frame["centre_x"])
    t = (z - frame["neck_z"]) / (frame["head_span"] or 1.0)
    if lateral > frame["ear_lateral"] and t > 0.35:
        return "ear-left" if x > frame["centre_x"] else "ear-right"
    forward = y - frame["centre_y"]
    if forward < -frame["muzzle_depth"] and 0.15 < t < 0.65:
        return "muzzle"
    if forward < 0.0 and t <= 0.75:
        return "face"
    return "skull"


def head_frame_of(points, centre_x, centre_y) -> dict:
    lo, hi = _bounds(points)
    span = float(hi[2] - lo[2]) or 1.0
    return {
        "centre_x": float(centre_x), "centre_y": float(centre_y),
        "neck_z": float(lo[2]), "crown_z": float(hi[2]),
        "head_span": span,
        "ear_lateral": float(hi[0] - lo[0]) * 0.26,
        "muzzle_depth": float(hi[1] - lo[1]) * 0.22,
    }


def deviation(candidate_points, target_bvh) -> dict:
    """Nearest-surface distance, in millimetres."""
    from mathutils import Vector

    out = []
    for p in candidate_points:
        hit = target_bvh.find_nearest(Vector([float(v) for v in p]), 1.0)
        if hit[0] is None:
            continue
        out.append(float(np.linalg.norm(np.array(hit[0]) - p)) * 1000.0)
    if not out:
        return {"status": "UNMEASURED", "why": "no nearest point within 1 m"}
    arr = np.asarray(out)
    return {
        "status": "MEASURED", "samples": int(arr.shape[0]),
        "mean_mm": round(float(arr.mean()), 4),
        "p50_mm": round(float(np.percentile(arr, 50)), 4),
        "p90_mm": round(float(np.percentile(arr, 90)), 4),
        "p99_mm": round(float(np.percentile(arr, 99)), 4),
        "max_mm": round(float(arr.max()), 4),
    }


def _bvh(points, polygons):
    from mathutils.bvhtree import BVHTree
    tris = []
    for poly in polygons:
        vs = list(poly)
        for k in range(1, len(vs) - 1):
            tris.append((vs[0], vs[k], vs[k + 1]))
    return BVHTree.FromPolygons([tuple(p) for p in points], tris,
                                all_triangles=True)


def functional_inventory(obj, head_mask) -> dict:
    """Apertures, sockets, oral cavity and lip separation, as geometry.

    An APERTURE shows up as a boundary edge in an otherwise closed body
    mesh. The master's head has none; a candidate with cut eyes and a cut
    mouth has several loops.
    """
    mesh = obj.data
    head_verts = set(np.nonzero(head_mask)[0].tolist())
    boundary = 0
    loops = []
    seen = set()
    edge_faces = {}
    for poly in mesh.polygons:
        for key in poly.edge_keys:
            edge_faces[key] = edge_faces.get(key, 0) + 1
    open_edges = [k for k, n in edge_faces.items() if n < 2
                  and k[0] in head_verts and k[1] in head_verts]
    boundary = len(open_edges)
    adjacency = {}
    for a, b in open_edges:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    for start in adjacency:
        if start in seen:
            continue
        stack, size = [start], 0
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            size += 1
            stack.extend(adjacency.get(v, []))
        if size > 2:
            loops.append(size)
    return {
        "head_boundary_edges": boundary,
        "head_boundary_loops": sorted(loops, reverse=True),
        "apertures_present": boundary >= APERTURE_MIN_EDGES,
        "rule": ("a boundary edge inside an otherwise closed body mesh is "
                 "a CUT; the master's head has none"),
    }


# --- close-up boards -------------------------------------------------

#: Head views Gary named. Each is (id, direction unit, up-ish), placed
#: on the HEAD's own centre so the two subjects frame identically once
#: the alignment is applied.
HEAD_VIEWS = (
    ("face-front", (0.0, -1.0, 0.0)),
    ("face-three-quarter", (0.70, -0.71, 0.0)),
    ("profile-left", (1.0, 0.0, 0.0)),
    ("profile-right", (-1.0, 0.0, 0.0)),
)
EAR_VIEWS = (("ear-left", (0.80, -0.30, 0.52)),
             ("ear-right", (-0.80, -0.30, 0.52)))

#: Hand views Gary named.
HAND_VIEWS = (("back", (0.0, 1.0, 0.0)),
              ("palm", (0.0, -1.0, 0.0)),
              ("side", (1.0, 0.0, 0.0)),
              ("spread", (0.35, -0.75, 0.56)))

TREATMENTS = ("clay", "textured", "wireframe")


def _place(name, centre, direction, distance, focal):
    import bpy
    from mathutils import Vector

    data = bpy.data.cameras.new(f"cam_{name}")
    data.lens = float(focal)
    camera = bpy.data.objects.new(f"cam_{name}", data)
    bpy.context.scene.collection.objects.link(camera)
    d = Vector([float(v) for v in direction]).normalized()
    target = Vector([float(v) for v in centre])
    camera.location = target + d * float(distance)
    camera.rotation_euler = (target - camera.location).normalized(
        ).to_track_quat("-Z", "Z").to_euler()
    camera["af_target"] = [float(v) for v in target]
    return camera


def render_closeups(out_dir, subject, centre, views, *, distance, focal,
                    treatments=TREATMENTS, allow_list=None,
                    subject_name="candidate", tile="head",
                    subject_of=None) -> dict:
    """One subject, every named view, every treatment.

    THE ALLOW-LIST IS THE POINT. This function un-hid every mesh in the
    file and then framed a camera near a centre, which put the opposite
    arm and most of a torso into a hand tile on a board Gary was shown.
    It now renders exactly the objects the caller declares.
    """
    rows = {}
    for treatment in treatments:
        render_common.configure_scene(treatment=treatment)
        wire = (render_common.wireframe_modifier()
                if treatment == "wireframe" else [])
        for name, direction in views:
            camera = _place(f"{subject}-{name}-{treatment}", centre,
                            direction, distance, focal)
            path = Path(out_dir) / f"{subject}-{name}-{treatment}.png"
            block = render_common.render_to(
                path, camera, treatment=treatment, allow_list=allow_list,
                subject=subject_name, tile=tile, subject_of=subject_of)
            rows[f"{name}|{treatment}"] = {"path": str(path),
                                           "camera": block}
        render_common.drop_modifiers(wire)
    return rows


def run(job: dict) -> dict:
    """The registered `review-head-and-hands` action. Read-only."""
    import bpy

    owner = common.transaction_owner("lord_z head_hand_review")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    if glb is None:
        raise common.JobError("job lacks an approved_glb snapshot")
    candidate = Path(job["candidate"]["path"])
    sha, size = common.sha256_file(candidate)
    if sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {sha}; the job binds "
            f"{job['candidate']['sha256']}")
    started = time.time()

    # --- the approved GLB first, as the target -----------------------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    target_obj = max(meshes, key=lambda o: len(o.data.polygons))
    target_all = _mesh_world(target_obj, basis=False)
    tframe = master_regions._frame(job["foundation"])
    tmask = np.array([master_regions.region_of(p, tframe) == "head-face-ears"
                      for p in target_all])
    target_head = target_all[tmask]
    tpolys = [tuple(p.vertices) for p in target_obj.data.polygons]
    target_bvh = _bvh(target_all, tpolys)
    target_head_tris = sum(
        max(len(p.vertices) - 2, 1) for p in target_obj.data.polygons
        if tmask[list(p.vertices)].all())

    out_dir = Path(job["staging"]) / "closeups"
    boards = {"approved_glb": {}, "candidate": {}}
    if job.get("render_closeups"):
        thead = target_all[tmask]
        tcentre_head = (thead.min(axis=0) + thead.max(axis=0)) / 2.0
        tspan = float((thead.max(axis=0) - thead.min(axis=0)).max())
        t_allow, t_of = render_common.scene_subject("meshy-target")
        boards["approved_glb"].update(render_closeups(
            out_dir, "approved-glb-head", tcentre_head,
            HEAD_VIEWS + EAR_VIEWS, distance=tspan * 2.2, focal=70,
            allow_list=t_allow, subject_name="meshy-target", tile="head",
            subject_of=t_of))
        # the target's hands, by the same region rule
        thmask = np.array([master_regions.region_of(p, tframe)
                           == "hands-digits" for p in target_all])
        for side, sel in (("left", thmask & (target_all[:, 0] > 0)),
                          ("right", thmask & (target_all[:, 0] < 0))):
            pts = target_all[sel]
            if pts.shape[0] < 50:
                continue
            c = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
            span = float((pts.max(axis=0) - pts.min(axis=0)).max())
            boards["approved_glb"].update({
                f"{side}-{k}": v for k, v in render_closeups(
                    out_dir, f"approved-glb-hand-{side}", c, HAND_VIEWS,
                    distance=span * 2.4, focal=70).items()})

    # --- then the candidate ------------------------------------------
    bpy.ops.wm.open_mainfile(filepath=str(candidate), load_ui=False)
    cmeshes = [o for o in bpy.data.objects if o.type == "MESH"]
    body = max(cmeshes, key=lambda o: len(o.data.polygons))
    cand_all = np.vstack([_mesh_world(o) for o in cmeshes])
    align = alignment(cand_all, target_all)
    tcentre = align["target_centre_m"]

    body_points = _mesh_world(body)
    cframe = master_regions._frame({
        "skeleton_roots": {"floor_z_m": float(cand_all[:, 2].min()),
                           "head_top_z_m": float(cand_all[:, 2].max())},
        "landmarks": job["foundation"].get("landmarks", {})})
    cmask = np.array([master_regions.region_of(p, cframe) == "head-face-ears"
                      for p in body_points])

    head_tris = 0
    for poly in body.data.polygons:
        if cmask[list(poly.vertices)].all():
            head_tris += max(len(poly.vertices) - 2, 1)
    # the separate functional objects belong to the head too
    functional_tris = {}
    for obj in cmeshes:
        if obj is body:
            continue
        obj.data.calc_loop_triangles()
        functional_tris[obj.name] = len(obj.data.loop_triangles)

    aligned_head = apply_alignment(body_points[cmask], align, tcentre)
    overall = deviation(aligned_head, target_bvh)

    hframe = head_frame_of(aligned_head,
                           float(np.median(aligned_head[:, 0])),
                           float(np.median(aligned_head[:, 1])))
    per_region = {}
    labels = np.array([head_subregion(p, hframe) for p in aligned_head])
    for name in SUBREGIONS:
        sel = aligned_head[labels == name]
        per_region[name] = (deviation(sel, target_bvh) if sel.shape[0]
                            else {"status": "UNMEASURED",
                                  "why": "no vertices in this sub-region"})
        per_region[name]["vertices"] = int(sel.shape[0])

    if job.get("render_closeups"):
        c_allow, c_of = render_common.scene_subject("candidate")
        chead = body_points[cmask]
        c_centre = (chead.min(axis=0) + chead.max(axis=0)) / 2.0
        c_span = float((chead.max(axis=0) - chead.min(axis=0)).max())
        boards["candidate"].update(render_closeups(
            out_dir, "candidate-head", c_centre, HEAD_VIEWS + EAR_VIEWS,
            distance=c_span * 2.2, focal=70, allow_list=c_allow,
            subject_name="candidate", tile="head", subject_of=c_of))
        hmask = np.array([master_regions.region_of(p, cframe)
                          == "hands-digits" for p in body_points])
        for side, sel in (("left", hmask & (body_points[:, 0] > 0)),
                          ("right", hmask & (body_points[:, 0] < 0))):
            pts = body_points[sel]
            if pts.shape[0] < 50:
                continue
            c = (pts.min(axis=0) + pts.max(axis=0)) / 2.0
            span = float((pts.max(axis=0) - pts.min(axis=0)).max())
            boards["candidate"].update({
                f"{side}-{k}": v for k, v in render_closeups(
                    out_dir, f"candidate-hand-{side}", c, HAND_VIEWS,
                    distance=span * 2.4, focal=70).items()})

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
        "action": job["action"], "component": job["component"],
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "approved_visual_authority": {"path": str(glb.path),
                                      "sha256": glb.sha256},
        "candidate": {"path": str(candidate), "sha256": sha, "bytes": size},
        "alignment": align,
        "head": {
            "candidate_head_triangles_body_mesh": int(head_tris),
            "candidate_functional_object_triangles": functional_tris,
            "candidate_head_total": int(head_tris
                                        + sum(functional_tris.values())),
            "target_head_triangles": int(target_head_tris),
            "candidate_whole_character_triangles": 69686,
            "deviation_overall": overall,
            "deviation_by_subregion": per_region,
            "functional": functional_inventory(body, cmask),
            "what_is_intentional": (
                "the master's eyelids are sculpted SHUT and the candidate's "
                "are CUT OPEN with separate eyeballs. That is intentional "
                "functional construction, not fidelity loss. The test is "
                "whether the surrounding identity survived the cutting, "
                "which is why deviation is reported per sub-region."),
        },
        "closeup_boards": boards,
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False, "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
