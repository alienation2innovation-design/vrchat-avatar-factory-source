# -*- coding: utf-8 -*-
"""FAST_FULL_CHARACTER_PREVIEW: the whole Lord Z, at once, under budget.

Gary's ruling, 2026-09-19: the serial T4 -> T5 -> T6 chain is
superseded. No visible region may block construction of the rest of the
character, and no ear-specific detector, loft, threshold study or custom
gate belongs anywhere near this path. The unfinished ear work is
preserved as evidence and is NOT approved.

WHAT THIS IS. One complete assembled candidate at or below 70,000
triangles, reduced from the APPROVED MESHY MASTER -- the appearance
authority, sha256 54cde75e28d6, gate GATE-LB-VR1-VISUAL -- with density
weighted toward the features that carry the character's identity and
reclaimed from broad low-curvature surfaces.

HOW THE WEIGHTING WORKS, and what each half is for:

  * QUADRIC ERROR does the local work for free. Collapse decimation
    already spends its budget where the surface bends, which is what
    garment borders, silhouette folds and jewellery are. Nothing here
    re-implements that.

  * A REGION WEIGHT does what quadric error cannot: it stops the face,
    ears and hands being reduced to the same density as a flat back.
    The regions come from the working avatar's own skeleton -- the
    rig/interface authority -- so this path never invents an anatomy
    boundary of its own.

The existing accepted assets are untouched and remain the rollback
source. This writes no .blend and mutates no source.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-fast-preview/1"
INSTRUMENT = "fast_preview"
INSTRUMENT_VERSION = "1"

#: The ceiling, from the assembly contract. Not a target to hit exactly:
#: a preview that lands under it is fine, one that lands over it is not.
CEILING = 70000
PREVIEW_TRIANGLES = 68000

#: How much density each region keeps, relative to the plainest surface.
#: These are IDENTITY weights, not a budget: the face and hands carry
#: what a person recognises, a back does not. They are deliberately
#: coarse -- this is a preview, and the ranked defect list comes after
#: Gary has seen it, not before.
#: A weight of 1.0 LOCKS a region: the first attempt with the head and
#: hands at 1.0 converged to 289,694 triangles after six passes, which
#: is exactly the head-and-hands vertex count -- they could not be
#: collapsed at all while everything else was ground away. These
#: protect proportionally instead, and the loop scales them down if it
#: stalls.
REGION_WEIGHT = {
    "head-face-ears": 0.55,
    "hands-digits": 0.55,
    "neck-shoulders": 0.22,
    "forearms-wrists": 0.22,
    "upper-arms-elbows": 0.15,
    "tail": 0.15,
    "lower-legs-ankles-feet": 0.10,
    "thighs-knees": 0.06,
    "torso-back-pelvis": 0.06,
}

#: FEATURE PROTECTION, not region protection. The collar, the chains
#: and the medallion sit inside `torso-back-pelvis`, which carries a
#: region weight of 0.06, so the highest-relief items on the character
#: were among the least protected and collapse tore them into stretched,
#: intersecting shards. Every feature class named in the ruling --
#: collar and necklace, medallion and its rim, belt buckle, garment
#: border strips, wrist and upper-arm cuff borders, boot cuff rings,
#: and the creases around the eyes, muzzle, nose and brow -- is HIGH
#: LOCAL CURVATURE, and broad cloth and body surface is not. One
#: measure covers all of them and is reused across the whole avatar,
#: rather than seven bespoke detectors.
#: ATTEMPT 2. Protecting the high-curvature BORDERS kept the outer
#: silhouette of each item and let its interior collapse: the medallion
#: face, the collar plaques, the chain bodies and the wrist-cuff panel
#: still tore, folded and intersected, and 104 self-intersections were
#: added. A feature is a whole surface, so the protection is propagated
#: across the panel each border encloses.
#:
#: HOW A PANEL IS TOLD FROM A FIELD, without naming any item: drop the
#: protected borders out of the surface and look at what is left. A
#: medallion face, a collar plaque, a cuff panel and a trim strip each
#: fall out as a SMALL island ringed by protection. The chest, the
#: back, the trousers and the limbs are one enormous connected field.
#: Size is the whole test.
PANEL_MAX_VERTICES = 12000
PANEL_FLOOR = 0.62
BORDER_LEVEL = 0.45

CURVATURE_PERCENTILE = 92.0
CURVATURE_PROTECT = 0.92
CURVATURE_FLOOR = 0.04

#: What the reduction must not have produced. Checked after it runs,
#: because a reduction that tore the jewellery is exactly as quiet as
#: one that did not.
NEEDLE_MIN_ANGLE_DEG = 4.0
NEEDLE_SHARE_LIMIT = 0.02
SHARD_MIN_FACES = 12

#: Cameras the first board must carry, from the ruling.
VIEWS = (
    ("front", (0.0, -1.0, 0.0)),
    ("back", (0.0, 1.0, 0.0)),
    ("profile-left", (1.0, 0.0, 0.0)),
    ("profile-right", (-1.0, 0.0, 0.0)),
    ("three-quarter-front-left", (0.71, -0.71, 0.0)),
    ("three-quarter-front-right", (-0.71, -0.71, 0.0)),
    ("three-quarter-back-left", (0.71, 0.71, 0.0)),
    ("three-quarter-back-right", (-0.71, 0.71, 0.0)),
)

#: The close-ups aim at the BONES that name them, not at a fraction of
#: a bounding box: framing the face at 0.93 of height pointed the
#: camera at the top of the skull, because the box's ceiling is the ear
#: tips rather than the crown. Each entry is the bones to centre on,
#: how wide to frame relative to their span, and the direction to look
#: from.
#: PAIRED BONES ARE NEVER AVERAGED. Aiming at the midpoint of the two
#: hands pointed the camera at the belt, and the two ears would have
#: given the middle of the skull. Each side gets its own close-up.
CLOSE_UPS = (
    ("face", ("Head", "Jaw"), 2.6, (0.0, -1.0, 0.12)),
    ("hand-left", ("LeftHand", "LeftMiddleProximal",
                   "LeftMiddleDistal", "LeftThumbDistal"), 2.6,
     (0.35, -0.92, 0.15)),
    ("hand-right", ("RightHand", "RightMiddleProximal",
                    "RightMiddleDistal", "RightThumbDistal"), 2.6,
     (-0.35, -0.92, 0.15)),
    ("ear-left", ("LeftEar1", "LeftEar2"), 3.0, (0.62, -0.75, 0.22)),
    ("ear-right", ("RightEar1", "RightEar2"), 3.0, (-0.62, -0.75, 0.22)),
    ("jewellery", ("UpperChest", "Chest"), 3.4, (0.0, -1.0, 0.10)),
    ("garment", ("Hips", "Spine"), 3.4, (0.0, -1.0, 0.05)),
    ("cuff-wrist", ("LeftLowerArm",), 2.2, (0.30, -0.94, 0.15)),
    ("cuff-upper-arm", ("LeftUpperArm",), 2.4, (0.45, -0.88, 0.15)),
    ("boot-rings", ("LeftFoot", "LeftToes"), 3.2, (0.30, -0.94, 0.25)),
)


def import_master(path):
    """The approved master, welded, as one mesh. Read-only source."""
    import bmesh
    import bpy

    existing = {o.name for o in bpy.data.objects}
    bpy.ops.import_scene.gltf(filepath=str(path))
    fresh = [o for o in bpy.data.objects
             if o.name not in existing and o.type == "MESH"]
    if not fresh:
        raise common.JobError(f"no mesh imported from {path}")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in fresh:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = fresh[0]
    if len(fresh) > 1:
        bpy.ops.object.join()
    master = bpy.context.view_layer.objects.active
    master.name = "af_master"
    bpy.context.view_layer.update()

    # WELDED. The GLB is UV-split into 383 export components, and an
    # unwelded surface is not one surface: decimation across a split
    # seam tears it.
    mesh = bmesh.new()
    mesh.from_mesh(master.data)
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=1e-6)
    mesh.to_mesh(master.data)
    mesh.free()
    master.data.update()
    master.data.calc_loop_triangles()
    return master, len(master.data.loop_triangles)


def candidate_armature(path):
    """The working avatar's skeleton -- the rig/interface authority."""
    import bpy

    existing = {o.name for o in bpy.data.objects}
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = list(src.objects)
    for obj in dst.objects:
        if obj is not None and obj.name not in existing:
            bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not rigs:
        raise common.JobError(f"no armature in {path}")
    return max(rigs, key=lambda a: len(a.data.bones))


def feature_weights(master, segments, offset):
    """One weight per master vertex, from the working avatar's regions.

    The segments arrive in the CANDIDATE's frame; the master is
    origin-centred and the candidate stands on the floor, about 0.95 m
    apart. Getting that sign backwards would put every bone a metre
    from the surface and quietly assign the whole body to one region,
    so the assignment is checked against the master's own bounds.
    """
    points = retopo_head.world_points(master)
    # SUBTRACTED, not added: `approved_head` takes a candidate-frame
    # point into the master's frame by subtracting this offset, and the
    # two frames are about 0.95 m apart -- half this character's height.
    # Adding it put the skeleton entirely clear of the master and the
    # overlap guard refused at -0.009 of the master's extent.
    moved = [(name, region, head - offset, tail - offset)
             for name, region, head, tail in segments]

    low = np.min([np.minimum(h, t) for _n, _r, h, t in moved], axis=0)
    high = np.max([np.maximum(h, t) for _n, _r, h, t in moved], axis=0)
    mlow, mhigh = points.min(axis=0), points.max(axis=0)
    overlap = np.minimum(high, mhigh) - np.maximum(low, mlow)
    span = mhigh - mlow
    share = float(np.min(overlap / np.maximum(span, 1e-9)))
    if share < 0.25:
        raise common.JobError(
            f"the skeleton and the master barely overlap after the "
            f"offset (worst axis {share:.3f} of the master's extent); "
            f"the frames do not agree and every region would be wrong")

    names, region_of = t4_donor.assign_regions(points, moved)
    weights = np.full(len(points), 0.06, dtype=np.float64)
    counted = {}
    for i, name in enumerate(names):
        hit = region_of == i
        counted[name] = int(hit.sum())
        weights[hit] = REGION_WEIGHT.get(name, 0.3)
    return weights, counted, round(share, 3)


def curvature_weights(obj):
    """Per-vertex local curvature on the intact source. Vectorised.

    For each vertex: how far the sharpest face meeting there turns away
    from the average of the faces around it. Flat cloth reads ~0; a
    chain link, a medallion rim, a border strip edge, a cuff ring and
    an eye crease all read high.
    """
    mesh = obj.data
    faces = len(mesh.polygons)
    loops = len(mesh.loops)
    vertices = len(mesh.vertices)

    normals = np.empty(faces * 3, dtype=np.float64)
    mesh.polygons.foreach_get("normal", normals)
    normals = normals.reshape(faces, 3)
    corners = np.empty(faces, dtype=np.int32)
    mesh.polygons.foreach_get("loop_total", corners)
    owner = np.repeat(np.arange(faces, dtype=np.int64), corners)
    at = np.empty(loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", at)
    at = at.astype(np.int64)

    total = np.zeros((vertices, 3), dtype=np.float64)
    np.add.at(total, at, normals[owner])
    length = np.linalg.norm(total, axis=1)
    average = total / np.maximum(length, 1e-12)[:, None]

    agreement = np.full(vertices, 1.0, dtype=np.float64)
    np.minimum.at(agreement, at,
                  np.einsum("ij,ij->i", normals[owner], average[at]))
    return 1.0 - np.clip(agreement, -1.0, 1.0)


def enclosed_panels(obj, protected):
    """Islands of unprotected surface ringed by protected border.

    Returns the vertex mask of every island small enough to be a
    feature's interior, plus what was found, so the split between
    "panel" and "broad field" can be read rather than believed.
    """
    mesh = obj.data
    count = len(mesh.vertices)
    pairs = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    pairs = pairs.reshape(-1, 2)

    free = ~protected
    keep = free[pairs[:, 0]] & free[pairs[:, 1]]
    pairs = pairs[keep]

    parent = np.arange(count, dtype=np.int64)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = root(int(a)), root(int(b))
        if ra != rb:
            parent[rb] = ra

    label = np.array([root(i) if free[i] else -1 for i in range(count)],
                     dtype=np.int64)
    sizes = np.bincount(label[label >= 0].astype(np.int64),
                        minlength=count)
    panel = free & (label >= 0) & (sizes[np.maximum(label, 0)]
                                   <= PANEL_MAX_VERTICES)
    islands = sorted(int(v) for v in sizes[sizes > 0])
    return panel, {
        "islands_of_unprotected_surface": len(islands),
        "largest_islands": islands[-5:][::-1],
        "islands_small_enough_to_be_a_panel": int(
            sum(1 for v in islands if v <= PANEL_MAX_VERTICES)),
        "panel_vertices_protected": int(panel.sum()),
        "broad_field_vertices_left_free": int(free.sum() - panel.sum()),
        "panel_limit_vertices": PANEL_MAX_VERTICES,
    }


def paint_group(obj, weights, name="af_feature"):
    """The weights, as a vertex group the Decimate modifier can read."""
    group = obj.vertex_groups.new(name=name)
    for index, weight in enumerate(weights):
        group.add([index], float(weight), "REPLACE")
    return group


def decimate_weighted(obj, triangles, weights, group_name, attempts=8):
    """Collapse to a triangle count, keeping the weighted regions dense.

    ITERATED, because one ratio does not land. The group modulates the
    collapse locally, so a protected head and hands make the result
    overshoot the global target -- asking for 68,000 in one pass
    returned 289,700. Each pass asks for the budget as a share of what
    is actually there now, and the loop stops when it is under.
    """
    import bpy

    obj.data.calc_loop_triangles()
    before = len(obj.data.loop_triangles)
    if before <= triangles:
        return {"before": before, "after": before, "passes": 0,
                "already_below": True}

    history = []
    for _ in range(int(attempts)):
        obj.data.calc_loop_triangles()
        current = len(obj.data.loop_triangles)
        if current <= triangles:
            break
        modifier = obj.modifiers.new(name="af_decimate", type="DECIMATE")
        modifier.decimate_type = "COLLAPSE"
        modifier.ratio = float(triangles) / float(current)
        modifier.vertex_group = group_name
        modifier.use_collapse_triangulate = True
        # INVERTED, because the group TARGETS collapse rather than
        # protecting from it: a higher weight means MORE decimation
        # there. Left uninverted, the first run spent 29.3% of the
        # budget on thighs and gave the head 822 triangles and the
        # hands 482 -- the exact opposite of the intent, and silent.
        # The density read back per region is what caught it.
        modifier.invert_vertex_group = True
        if hasattr(modifier, "vertex_group_factor"):
            modifier.vertex_group_factor = 1.0

        # APPLIED EXPLICITLY. Adding a modifier and reading the
        # depsgraph does not reliably see it -- proposals once came
        # back at the master's full 1,959,522 triangles -- and
        # view_layer.update() is not enough either.
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        obj.data.calc_loop_triangles()
        got = len(obj.data.loop_triangles)
        history.append({"from": current, "to": got})
        # A PASS THAT BARELY MOVES MEANS THE PROTECTION IS TOO STRONG.
        # Rather than hand-tune the weights, ease them and try again --
        # the budget is the requirement, the weights are the preference.
        if got > current * 0.97:
            weights = np.asarray(weights) * 0.55
            group = obj.vertex_groups.get(group_name)
            for index, weight in enumerate(weights):
                group.add([index], float(weight), "REPLACE")
            history[-1]["eased_weights_to"] = round(
                float(np.max(weights)), 4)

    obj.data.calc_loop_triangles()
    after = len(obj.data.loop_triangles)
    if after > CEILING:
        raise common.JobError(
            f"the reduction asked for {triangles} and achieved {after} "
            f"after {len(history)} passes, which is over the {CEILING} "
            f"ceiling")
    return {"before": before, "after": after, "passes": len(history),
            "each_pass": history, "already_below": False}


def self_intersections(obj) -> int:
    """Overlapping face pairs. Used on the SOURCE too, as a control."""
    import bpy
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    return len(tree.overlap(tree))


def reduction_checks(obj) -> dict:
    """What the reduction must not have produced. Measured, not assumed.

    The previous candidate tore the collar and medallion into stretched,
    intersecting shards and reported nothing at all, because nothing
    looked.
    """
    import bmesh
    from mathutils.bvhtree import BVHTree

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.faces.ensure_lookup_table()
    mesh.verts.ensure_lookup_table()

    # needles: a triangle with a very small smallest angle
    needles = 0
    counted = 0
    for face in mesh.faces:
        points = [v.co for v in face.verts]
        if len(points) < 3:
            continue
        counted += 1
        smallest = 180.0
        for i in range(len(points)):
            a = points[(i - 1) % len(points)] - points[i]
            b = points[(i + 1) % len(points)] - points[i]
            if a.length <= 1e-12 or b.length <= 1e-12:
                smallest = 0.0
                break
            smallest = min(smallest, np.degrees(a.angle(b)))
        if smallest < NEEDLE_MIN_ANGLE_DEG:
            needles += 1

    boundary = sum(1 for e in mesh.edges if len(e.link_faces) == 1)
    nonmanifold = sum(1 for e in mesh.edges if len(e.link_faces) > 2)

    # shards: connected components of faces
    seen, parts = set(), []
    for face in mesh.faces:
        if face.index in seen:
            continue
        stack, group = [face], []
        while stack:
            here = stack.pop()
            if here.index in seen:
                continue
            seen.add(here.index)
            group.append(here.index)
            for edge in here.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        stack.append(other)
        parts.append(len(group))
    parts.sort(reverse=True)
    biggest = parts[:8]
    mesh.free()

    overlaps = self_intersections(obj)

    rows = {
        "needle_triangles": {
            "what": "stretched or needle triangles",
            "count": needles, "of": counted,
            "share": round(needles / float(max(counted, 1)), 5),
            "limit_share": NEEDLE_SHARE_LIMIT,
            "refused": (needles / float(max(counted, 1)))
                       > NEEDLE_SHARE_LIMIT},
        "self_intersections": {
            "what": "self-intersections",
            "overlapping_face_pairs": overlaps,
            "refused": None},
        "disconnected_shards": {
            "what": "disconnected shards",
            "components": len(parts),
            "largest": parts[0] if parts else 0,
            "largest_eight": biggest,
            "smaller_than_%d_faces" % SHARD_MIN_FACES:
                sum(1 for p in parts if p < SHARD_MIN_FACES),
            "refused": sum(1 for p in parts if p < SHARD_MIN_FACES) > 0},
        "open_borders": {
            "what": "open garment borders",
            "boundary_edges": boundary,
            "refused": boundary > 0},
        "non_manifold": {
            "what": "non-manifold edges",
            "edges": nonmanifold, "refused": nonmanifold > 0},
    }
    return rows


def density_by_region(obj, segments, offset):
    """Triangles per region AFTER reduction. The control measurement.

    A weighted decimation that did not weight anything is exactly as
    quiet as one that did, so the achieved density is read back rather
    than assumed from the modifier's settings.
    """
    points = retopo_head.world_points(obj)
    moved = [(name, region, head - offset, tail - offset)
             for name, region, head, tail in segments]
    names, region_of = t4_donor.assign_regions(points, moved)
    obj.data.calc_loop_triangles()
    counts = {name: 0 for name in names}
    for tri in obj.data.loop_triangles:
        votes = [int(region_of[v]) for v in tri.vertices]
        counts[names[max(set(votes), key=votes.count)]] += 1
    return counts


def frame_cameras(obj, segments, offset):
    """Whole-body views from the subject's bounds, close-ups from bones."""
    points = retopo_head.world_points(obj)
    low, high = points.min(axis=0), points.max(axis=0)
    centre = (low + high) / 2.0
    height = float(high[2] - low[2])
    cameras = {}
    for name, direction in VIEWS:
        eye = np.array(direction, dtype=np.float64)
        eye = eye / float(np.linalg.norm(eye))
        cameras[name] = render_common.place_camera(
            f"af-fp-{name}",
            {"position_m": (centre + eye * height * 1.35).tolist(),
             "look_at_m": centre.tolist(), "focal_mm": 50.0})

    for name, _bones, _reach, _direction in CLOSE_UPS:
        cameras[name] = render_common.place_camera(
            f"af-fp-{name}", close_up_spec(name, segments, offset))
    return cameras


def close_up_spec(name, segments, offset) -> dict:
    """The camera SPEC (numbers, no bpy) for one CLOSE_UPS entry.

    `segments` are rig bones in the RIG frame; `offset` is the contract's
    `candidate_to_master_offset_m`, subtracted so the aim lands in the
    master frame the subject sits in. Nothing but bone POSITIONS moves.
    A spec is plain numbers so the same view can be re-placed in another
    scene and the two camera blocks compared.
    """
    entry = next((row for row in CLOSE_UPS if row[0] == name), None)
    if entry is None:
        raise common.JobError(
            f"{name!r} is not a close-up; the close-ups are "
            f"{[row[0] for row in CLOSE_UPS]}")
    _name, bones, reach, direction = entry
    offset = np.asarray(offset, dtype=np.float64)
    placed = {bname: (h - offset, t - offset)
              for bname, _region, h, t in segments}
    wanted = [placed[b] for b in bones if b in placed]
    if not wanted:
        raise common.JobError(
            f"the {name} close-up needs bones {bones}, and the "
            f"skeleton has none of them")
    ends = np.array([p for pair in wanted for p in pair])
    aim = ends.mean(axis=0)
    span = max(float(np.linalg.norm(ends.max(axis=0)
                                    - ends.min(axis=0))), 0.03)
    eye = np.array(direction, dtype=np.float64)
    eye = eye / float(np.linalg.norm(eye))
    return {"position_m": (aim + eye * span * reach).tolist(),
            "look_at_m": aim.tolist(), "focal_mm": 85.0,
            "bones": list(bones), "reach": float(reach)}


def run_preview(job: dict) -> dict:
    """`fast-preview`: the whole character, reduced, rendered, shown."""
    import bpy
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z fast_preview")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "fast-preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)

    target, master_triangles = import_master(glb.path)
    rig = candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)

    # the candidate is a REDUCED COPY of the approved master; the master
    # itself stays in the scene untouched as the render target
    candidate = target.copy()
    candidate.data = target.data.copy()
    candidate.name = "af_candidate"
    bpy.context.scene.collection.objects.link(candidate)
    bpy.context.view_layer.update()

    regional, counted, overlap = feature_weights(candidate, segments,
                                                 offset)
    curvature = curvature_weights(candidate)
    scale = float(np.percentile(curvature, CURVATURE_PERCENTILE))
    sharp = np.clip(curvature / max(scale, 1e-9), 0.0, 1.0)
    border = sharp >= BORDER_LEVEL
    panel, islands = enclosed_panels(candidate, border)
    weights = np.maximum(regional,
                         np.maximum(sharp * CURVATURE_PROTECT,
                                    CURVATURE_FLOOR))
    # the border keeps its full protection; the panel it encloses gets
    # a mid floor, so the interior cannot collapse into folds while its
    # outline survives
    weights = np.maximum(weights, np.where(panel, PANEL_FLOOR, 0.0))
    protection = {
        "curvature_percentile": CURVATURE_PERCENTILE,
        "curvature_at_that_percentile": round(scale, 6),
        "vertices_at_full_protection": int((sharp >= 0.99).sum()),
        "vertices_above_half_protection": int((sharp >= 0.5).sum()),
        "source_vertices": int(len(curvature)),
        "borders_at_or_above_%.2f" % BORDER_LEVEL: int(border.sum()),
        "enclosed_panels": islands,
        "panel_floor": PANEL_FLOOR,
        "what_this_protects": (
            "every feature class in the ruling at once -- collar and "
            "necklace, medallion and its rim, belt buckle, garment "
            "border strips, wrist and upper-arm cuff borders, boot cuff "
            "rings, and the creases around the eyes, muzzle, nose and "
            "brow. They are all high local curvature; broad cloth and "
            "body surface is not."),
    }
    group = paint_group(candidate, weights)
    reduction = decimate_weighted(candidate, PREVIEW_TRIANGLES,
                                  weights, group.name)
    density = density_by_region(candidate, segments, offset)
    checks = reduction_checks(candidate)
    # THE CONTROL. The master is a generated mesh with layered garment
    # surfaces, so it has self-intersections of its own. Refusing the
    # reduction for having any at all would be measuring the source,
    # not the reduction -- what matters is whether the reduction ADDED
    # them.
    source_overlaps = self_intersections(target)
    row = checks["self_intersections"]
    row["in_the_intact_master"] = source_overlaps
    row["added_by_the_reduction"] = row["overlapping_face_pairs"] -         source_overlaps
    row["refused"] = row["overlapping_face_pairs"] > max(
        source_overlaps, 0)
    problems_found = [r["what"] for r in checks.values()
                      if r.get("refused")]

    # RECIPE-EXACT MATERIALIZATION (Gary 2026-09-20): when the job asks
    # for it, the reduced candidate is saved IMMEDIATELY after the one
    # collapse pass and its checks, before any render touches the scene.
    # The recipe above is unchanged; this only keeps the bytes the
    # original fast-preview discarded. The saved file is a NEW
    # reconstruction identity, never claimed byte-identical to the
    # unsaved original.
    materialized = None
    if job.get("save_blend"):
        from blender_scripts.authoring import stage_report
        blend = Path(job["staging"]) / "candidate.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
        report_path = stage_report.write_stage_report(
            blend, "lord_z fast_preview materialization",
            extra={"operation_id": operation, "reconstruction_of": job.get("reconstruction_of")})
        blend_sha, blend_bytes = common.sha256_file(blend)
        materialized = {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes,
                        "stage_report": str(report_path), "candidate_object": candidate.name,
                        "reconstruction_of": job.get("reconstruction_of"),
                        "identity": "NEW reconstruction; the original operation saved no bytes"}

    for obj in (target, candidate):
        obj.hide_render = False
    cameras = frame_cameras(candidate, segments, offset)

    boards, problems, lighting = {}, [], None
    for treatment in ("clay", "textured", "wireframe"):
        render_common.configure_scene(
            treatment="clay" if treatment != "textured" else "textured",
            resolution=render_common.BOARD_RESOLUTION)
        if treatment == "textured":
            lighting = render_common.lighting_block(bpy.context.scene)
        added = (render_common.wireframe_modifier()
                 if treatment == "wireframe" else [])
        for name in cameras:
            for subject, obj, tag in (("candidate", candidate, "candidate"),
                                      ("meshy-target", target, "target")):
                image = (out_dir /
                         f"{tag}-{name}-{treatment}-{operation}.png")
                if image.exists():
                    raise common.JobError(f"{image} already exists")
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject,
                    "treatment": treatment,
                    "block": render_common.render_to(
                        image, cameras[name],
                        treatment="clay" if treatment != "textured"
                        else "textured",
                        allow_list=[obj.name], subject=subject,
                        tile="whole-character",
                        subject_of={obj.name: subject})}
        for obj, mod in added:
            obj.modifiers.remove(mod)

    if reduction["after"] > CEILING:
        problems.append(f"{reduction['after']} triangles is over "
                        f"{CEILING}")
    problems.extend(problems_found)

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "fast-preview",
        "stage": "FAST_FULL_CHARACTER_PREVIEW -- first complete candidate",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL",
                                 "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]),
                          "sha256": job["candidate"]["sha256"],
                          "armature": rig.name,
                          "bones": len(rig.data.bones)},
        "method": ("collapse decimation with a region weight from the "
                   "working avatar's own skeleton. Quadric error keeps "
                   "the bends -- garment borders, silhouette folds, "
                   "jewellery -- and the region weight stops the face, "
                   "ears and hands being reduced like a flat back."),
        "reduction": reduction,
        "triangles": reduction["after"], "ceiling": CEILING,
        "region_weights": REGION_WEIGHT,
        "feature_protection": protection,
        "post_reduction_checks": checks,
        "one_reduction_transaction": (
            "the candidate is a single copy of the intact master, "
            "reduced once. Nothing is appended to a previous candidate "
            "and no protected source piece is stacked on top of it."),
        "master_vertices_per_region": counted,
        "achieved_triangles_per_region": density,
        "frame_overlap_share": overlap,
        "boards": boards,
        "textured_review_setup": lighting,
        "whole_character": True,
        "ear_work": ("PRESERVED AS UNFINISHED EVIDENCE. Not approved, "
                     "not deleted, and not on this path."),
        "problems": problems,
        "verdict": "REFUSED" if problems else "PREVIEW_BUILT",
        "approves": ("NOTHING. Gary judges appearance; this is the "
                     "first complete board, not a pass."),
        "seconds": round(time.time() - started, 3),
        "materialized_candidate": materialized,
        "wrote_blend": materialized is not None, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
