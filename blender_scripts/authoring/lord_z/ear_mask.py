"""The ear-ornament removal mask: a REGION-SPECIFIC OVERRIDE, authored.

THE REPOSITORY'S PERMANENT PRINCIPLE, applied. A generic baseline is
allowed; when it fails region quality, author a region-specific override
and retain the lesson. Three generic locators failed on this ear --
detached shards, fused self-intersecting frill, sliver aspect ratio --
each returning about zero while the clay showed flat angular slabs. The
lesson is retained in `scaffold_audit.ornament_faces`, which now says
UNMEASURED instead of certifying a removal it never saw. This module is
the override.

WHAT THIS IS NOT. It is not a fourth threshold. The decision is a MANUAL
TOPOLOGY DECISION: the ear's faces are grouped into connected planar
patches purely so they can be SEEN and named, the patches that are the
broken ornament are chosen by looking at a render, and the resulting
POLYGON INDICES are frozen into a file. Nothing here classifies by
colour, by material, or by a number that would generalise to another
avatar, because one avatar does not need a universal classifier.

LEFT AND RIGHT ARE AUTHORED INDEPENDENTLY. The two ears are not a mirror
pair and the selection is never mirrored -- the defect this lineage is
recovering from is a fabricated Left thumb mirrored onto the Right.

TWO MODES:

  EXPLORE -- group, colour, render, and report every patch, so a human
  can see which ones are the slabs. Writes no mask.

  FREEZE -- take the chosen patch ids, resolve them to polygon indices,
  and write `ear-ornament-removal-v1.json` bound to the candidate's
  bytes, the mesh data, the indices AND the coordinates, so the mask
  refuses the moment any of them drifts.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import scaffold_audit
from factory.qa import overlayproof

RECEIPT_SCHEMA = "af-lord-z-ear-mask/1"
MASK_SCHEMA = "af-ear-ornament-removal/1"
INSTRUMENT = "ear_mask"
INSTRUMENT_VERSION = "1"

PURPOSE = "REMOVE_REJECTED_EAR_ORNAMENT_SURFACE"

#: A patch boundary. Faces meeting at a sharper angle than this belong to
#: different patches. This is a SEEING aid -- it decides what gets its
#: own colour in the exploration render, never what gets deleted.
PATCH_BREAK_DEGREES = 28.0

#: Patches smaller than this are still listed; they are simply not given
#: their own colour, because forty colours is not a picture anyone reads.
PATCH_COLOUR_LIMIT = 16

#: Where to look for an ear at all. Deliberately generous: this bounds
#: the exploration, and the decision inside it is made by eye.
EAR_LATERAL_FRACTION = 0.22
EAR_MIN_Z_FRACTION = 0.38

#: Regions the mask may never touch. Checked by NAME against the frozen
#: protected sets, not by a distance.
PROTECTED = ("skull", "brow", "cheeks", "muzzle", "eye-left", "eye-right",
             "mouth", "neck", "inner-ear")

PALETTE = [
    (0.95, 0.26, 0.21, 1.0), (0.26, 0.62, 0.95, 1.0),
    (0.40, 0.88, 0.45, 1.0), (0.98, 0.78, 0.22, 1.0),
    (0.72, 0.40, 0.92, 1.0), (0.24, 0.90, 0.84, 1.0),
    (0.96, 0.53, 0.20, 1.0), (0.58, 0.60, 0.96, 1.0),
    (0.90, 0.40, 0.66, 1.0), (0.50, 0.80, 0.25, 1.0),
    (0.30, 0.45, 0.85, 1.0), (0.85, 0.85, 0.35, 1.0),
    (0.45, 0.30, 0.70, 1.0), (0.20, 0.70, 0.55, 1.0),
    (0.80, 0.30, 0.30, 1.0), (0.35, 0.75, 0.90, 1.0),
]
GREY = (0.62, 0.62, 0.66, 1.0)
RED = (0.96, 0.13, 0.11, 1.0)

#: PINCH RELIEF. Gary: "the mask may include attachment faces needed to
#: create a clean rebuild boundary." The first frozen mask left the rim
#: meeting itself at exactly two vertices, one per ear base, measured at
#: [-0.10689, 0.015174, 1.665515] and [0.092429, 0.027518, 1.659318]. The
#: faces around a NAMED pinch coordinate join the mask so the boundary
#: opens into a simple loop. Named coordinates, not a growth rule: a mask
#: that grows itself is a mask nobody authored.
PINCH_SNAP_M = 1e-4

#: A RED PIXEL IS THE EVIDENCE, NOT A FILENAME. The first overlays were
#: saved by a `remove` run that re-entered the freeze branch with ZERO
#: chosen patches: it painted an empty selection, wrote plain grey images
#: over `ear-left-selected.png` and `ear-right-selected.png`, and those
#: are the files that went into evidence while I asserted the red had
#: been seen. The red I had seen was real and came from the freeze run;
#: the committed artefacts were not those files.
#:
#: So the overlay is rendered UNLIT -- Workbench FLAT lighting with
#: MATERIAL colour, where no light, no shadow and no studio setting can
#: darken a colour -- and then the saved PNG is READ BACK and its red
#: region MEASURED. A control render of the mask faces ALONE, from the
#: same camera, gives the coverage that region has to match.
#: EVERY MEASUREMENT RULE LIVES IN `factory/qa/overlayproof.py`. The unit
#: suite exercises that module directly, so the rule a test proves is the
#: rule this stage runs -- not a second copy that drifts. Red dominance,
#: the coverage tolerance, the visible-share floor, the mode -> branch
#: mapping, the overwrite refusal and the render-role settings are all
#: there, each one written because it failed here first.
RED_DOMINANCE = overlayproof.RED_DOMINANCE
COVERAGE_TOLERANCE = overlayproof.COVERAGE_TOLERANCE

#: THE FIRST CONTROL HAD NO OCCLUDER. It rendered the mask faces alone
#: against empty space, counted 1175 red pixels, and compared that to 128
#: in the overlay -- where the healthy ear blade stands in front of most
#: of the mask. The control was measuring a different thing, so the
#: refusal it produced was about the control.
#:
#: The control now keeps the WHOLE head, painted the background colour so
#: it occludes without colouring. Red then means exactly "a masked face
#: the camera can actually see", in both images.
BACKGROUND = overlayproof.settings_for("control")["base_colour"]

#: AND ONE CAMERA CANNOT SEE THIS MASK. It wraps the rim of a thin blade,
#: so roughly half of it faces away from any single view. Each ear gets
#: an OUTER and an INNER camera and the evidence is the pair; the share
#: of the mask visible across both is measured and reported rather than
#: assumed.
MIN_UNION_VISIBLE_SHARE = overlayproof.MIN_UNION_VISIBLE_SHARE


# --- seeing: connected planar patches -----------------------------------

def ear_region(mesh, bounds, side) -> list:
    """Face indices plausibly belonging to one ear. Generous on purpose."""
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    span = np.maximum(hi - lo, 1e-9)
    out = []
    for face in mesh.faces:
        centre = face.calc_center_median()
        t = (np.array([centre.x, centre.y, centre.z]) - lo) / span
        lateral = float(t[0]) - 0.5
        if float(t[2]) < EAR_MIN_Z_FRACTION:
            continue
        if side == "left" and lateral > EAR_LATERAL_FRACTION:
            out.append(face.index)
        elif side == "right" and lateral < -EAR_LATERAL_FRACTION:
            out.append(face.index)
    return out


def patches(mesh, indices) -> list:
    """Connected face groups, broken at sharp angles. A SEEING aid."""
    limit = math.cos(math.radians(PATCH_BREAK_DEGREES))
    pool, seen, out = set(indices), set(), []
    for start in sorted(pool):
        if start in seen:
            continue
        stack, group = [start], []
        while stack:
            index = stack.pop()
            if index in seen:
                continue
            seen.add(index)
            group.append(index)
            face = mesh.faces[index]
            for edge in face.edges:
                for other in edge.link_faces:
                    if other.index in seen or other.index not in pool:
                        continue
                    if face.normal.dot(other.normal) >= limit:
                        stack.append(other.index)
        points = np.array([[v.co.x, v.co.y, v.co.z]
                           for i in group for v in mesh.faces[i].verts])
        normals = np.array([[mesh.faces[i].normal.x, mesh.faces[i].normal.y,
                             mesh.faces[i].normal.z] for i in group])
        area = float(sum(mesh.faces[i].calc_area() for i in group))
        out.append({
            "faces": len(group),
            "face_indices": sorted(group),
            "area_mm2": round(area * 1e6, 4),
            "centroid_m": [round(float(v), 6) for v in points.mean(axis=0)],
            "extent_m": [round(float(v), 6)
                         for v in (points.max(axis=0) - points.min(axis=0))],
            "mean_normal": [round(float(v), 6)
                            for v in normals.mean(axis=0)],
            "normal_spread": round(float(np.linalg.norm(
                normals - normals.mean(axis=0), axis=1).mean()), 6),
            "quads": sum(1 for i in group
                         if len(mesh.faces[i].verts) == 4),
        })
    out.sort(key=lambda row: -row["faces"])
    for rank, row in enumerate(out):
        row["patch"] = rank
    return out


# --- colouring and rendering --------------------------------------------

def _material(name, colour):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = False
    mat.diffuse_color = colour
    return mat


def flat_scene(resolution=render_common.BOARD_RESOLUTION):
    """Unlit, flat material colour, dark background. Nothing dims red."""
    import bpy

    scene = render_common.configure_scene(treatment="clay",
                                          resolution=resolution)
    shading = scene.display.shading
    shading.type = "SOLID"
    shading.light = "FLAT"
    shading.color_type = "MATERIAL"
    shading.show_shadows = False
    shading.show_cavity = False
    scene.world.color = (0.05, 0.05, 0.06)
    return scene


def red_pixels(path) -> dict:
    """Read the saved PNG back and MEASURE its red region."""
    import bpy

    image = bpy.data.images.load(str(path))
    try:
        width, height = image.size
        buffer = np.array(image.pixels[:], dtype=np.float32)
        return overlayproof.red_report(buffer, width=width, height=height,
                                       path=path)
    finally:
        bpy.data.images.remove(image)


def paint(obj, groups, colours, *, base=GREY):
    """One material slot per group. The render is read by eye."""
    obj.data.materials.clear()
    obj.data.materials.append(_material("af_base", base))
    slot_of = {}
    for index, (name, faces) in enumerate(groups):
        obj.data.materials.append(
            _material(f"af_{name}", colours[index % len(colours)]))
        for face in faces:
            slot_of[face] = index + 1
    slots = [slot_of.get(p.index, 0) for p in obj.data.polygons]
    obj.data.polygons.foreach_set("material_index", slots)
    obj.data.update()


def ear_camera(obj, side, *, distance_scale=0.9, facing="outer"):
    """A named authoring camera, recorded so the choice is replayable."""
    from mathutils import Vector

    points = retopo_head.world_points(obj)
    lo, hi = points.min(axis=0), points.max(axis=0)
    centre = (lo + hi) / 2.0
    aim = np.array([
        (hi[0] if side == "left" else lo[0]) * 0.72 + centre[0] * 0.28,
        centre[1],
        lo[2] + (hi[2] - lo[2]) * 0.78])
    span = float((hi - lo).max())
    lateral = 0.80 if side == "left" else -0.80
    if facing == "inner":
        view = np.array([lateral * 0.45, 0.78, 0.30])
    else:
        view = np.array([lateral, -0.50, 0.32])
    view = view / np.linalg.norm(view)
    position = aim + view * span * distance_scale
    return render_common.place_camera(
        f"af-ear-{side}-{facing}",
        {"position_m": [float(v) for v in position],
         "look_at_m": [float(v) for v in aim], "focal_mm": 70.0})


def render_ear(out_dir, obj, side, name, *, material_colours=False,
               wireframe=False):
    import bpy

    scene = render_common.configure_scene(treatment="clay")
    if material_colours:
        scene.display.shading.color_type = "MATERIAL"
    wire = render_common.wireframe_modifier(0.0006) if wireframe else []
    camera = ear_camera(obj, side)
    path = Path(out_dir) / f"ear-{side}-{name}.png"
    block = render_common.render_to(
        path, camera, treatment="clay", allow_list=[obj.name],
        subject="candidate", tile="ear", subject_of={obj.name: "candidate"})
    render_common.drop_modifiers(wire)
    return {"path": str(path), "camera": block}


# --- freezing the authored decision -------------------------------------

def coordinate_digest(mesh_data, indices) -> str:
    """The digest that makes the mask refuse a moved vertex."""
    rows = []
    for index in sorted(indices):
        poly = mesh_data.polygons[index]
        for vertex in poly.vertices:
            co = mesh_data.vertices[vertex].co
            rows.append((round(co.x, 9), round(co.y, 9), round(co.z, 9)))
    return common.hashlib.sha256(
        json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def mesh_digest(mesh_data) -> str:
    raw = np.empty(len(mesh_data.vertices) * 3, dtype=np.float64)
    mesh_data.vertices.foreach_get("co", raw)
    counts = np.array([len(p.vertices) for p in mesh_data.polygons],
                      dtype=np.int64)
    loops = np.array([v for p in mesh_data.polygons for v in p.vertices],
                     dtype=np.int64)
    digest = common.hashlib.sha256()
    for block in (np.round(raw, 9), counts, loops):
        digest.update(np.ascontiguousarray(block).tobytes())
    return digest.hexdigest()


def boundary_of(mesh, indices) -> list:
    """The ordered rebuild boundary each removal would leave behind."""
    import bmesh

    keep = set(indices)
    edges = []
    for index in keep:
        for edge in mesh.faces[index].edges:
            neighbours = {f.index for f in edge.link_faces}
            if neighbours - keep:
                edges.append(edge)
    adjacency = {}
    for edge in edges:
        a, b = edge.verts
        adjacency.setdefault(a.index, []).append(b.index)
        adjacency.setdefault(b.index, []).append(a.index)
    coords = {v.index: (round(v.co.x, 9), round(v.co.y, 9), round(v.co.z, 9))
              for v in mesh.verts}
    seen, loops = set(), []
    for start in sorted(adjacency):
        if start in seen:
            continue
        order, cursor, prev = [start], start, None
        seen.add(start)
        while True:
            nxt = next((n for n in adjacency.get(cursor, ())
                        if n != prev and n not in seen), None)
            if nxt is None:
                break
            seen.add(nxt)
            order.append(nxt)
            prev, cursor = cursor, nxt
        if len(order) < 3:
            continue
        points = [coords[i] for i in order]
        closed = start in adjacency.get(order[-1], ())
        loops.append({
            "vertices": len(order), "closed": bool(closed),
            "ordered_points_m": points,
            "digest": common.hashlib.sha256(
                json.dumps(points, separators=(",", ":")).encode(
                    "utf-8")).hexdigest(),
        })
    loops.sort(key=lambda row: -row["vertices"])
    return loops


def components_of(mesh, indices) -> int:
    keep, seen, count = set(indices), set(), 0
    for start in sorted(keep):
        if start in seen:
            continue
        count += 1
        stack = [start]
        while stack:
            index = stack.pop()
            if index in seen:
                continue
            seen.add(index)
            for edge in mesh.faces[index].edges:
                for other in edge.link_faces:
                    if other.index in keep and other.index not in seen:
                        stack.append(other.index)
    return count


# --- applying the frozen mask -------------------------------------------

def load_mask(repo_root):
    """The frozen mask, or a refusal. Never regenerated on the fly."""
    path = (Path(repo_root) / "contracts" / "components" / "lord-z"
            / "ear-ornament-removal-v1.json")
    if not path.is_file():
        raise common.JobError(
            f"no frozen ear mask at {path}; a removal is not re-decided at "
            f"removal time")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != MASK_SCHEMA:
        raise common.JobError(f"{path} is not an {MASK_SCHEMA}")
    return doc, path


def mask_refusals(mask, head, candidate_sha) -> list:
    """Every way the mask no longer describes this mesh.

    Bytes, topology, indices AND coordinates. A mask that still resolves
    to valid indices on a mesh whose vertices moved is a mask pointing at
    different geometry with the same numbers.
    """
    problems = []
    if mask["candidate"]["sha256"] != candidate_sha:
        problems.append(
            f"the mask was authored against candidate "
            f"{mask['candidate']['sha256'][:12]} and this is "
            f"{candidate_sha[:12]}")
    live = mesh_digest(head.data)
    if mask["mesh_digest"] != live:
        problems.append(
            f"the mesh digest is {live[:12]} and the mask was frozen "
            f"against {mask['mesh_digest'][:12]}; the topology or the "
            f"coordinates drifted")
    total = len(head.data.polygons)
    for side, row in sorted(mask["sides"].items()):
        out_of_range = [i for i in row["polygon_indices"] if i >= total]
        if out_of_range:
            problems.append(
                f"{side}: {len(out_of_range)} polygon indices are past the "
                f"end of a {total}-polygon mesh")
            continue
        digest = coordinate_digest(head.data, row["polygon_indices"])
        if digest != row["coordinate_digest"]:
            problems.append(
                f"{side}: the selected polygons now hash {digest[:12]} and "
                f"the mask froze {row['coordinate_digest'][:12]}; the "
                f"indices still resolve but they point at different "
                f"geometry")
    return problems


def apply_mask(head, mask) -> dict:
    """Delete the masked polygons on a DISPOSABLE copy, and prove it.

    Records every coordinate before and after, so "zero unselected
    vertices moved" is a measurement rather than an intention.
    """
    import bmesh
    import bpy

    selected = sorted({i for row in mask["sides"].values()
                       for i in row["polygon_indices"]})
    before_polys = len(head.data.polygons)
    before_verts = len(head.data.vertices)
    raw = np.empty(before_verts * 3, dtype=np.float64)
    head.data.vertices.foreach_get("co", raw)
    before_co = np.round(raw.reshape(-1, 3), 9)

    # The vertices NOT touched by any selected polygon: these must not
    # move by so much as a float.
    touched = {v for i in selected for v in head.data.polygons[i].vertices}
    untouched = sorted(set(range(before_verts)) - touched)
    untouched_before = before_co[untouched] if untouched else before_co[:0]
    # BY COORDINATE, NOT BY VERTEX INDEX. Deleting faces removes the
    # vertices they orphaned, and Blender RENUMBERS what is left, so an
    # index-keyed identity makes every surviving face look lost. The
    # first version of this check reported "8310 unselected faces were
    # deleted" beside "144 selected, 144 deleted" in the same receipt.
    chosen = set(selected)

    def face_key(poly, coords):
        return tuple(sorted(tuple(coords[v]) for v in poly.vertices))

    before_lookup = {tuple(p): p for p in before_co.tolist()}
    unselected_faces = {
        face_key(p, before_co.tolist()): p.index
        for p in head.data.polygons if p.index not in chosen}

    mesh = bmesh.new()
    mesh.from_mesh(head.data)
    mesh.faces.ensure_lookup_table()
    doomed = [mesh.faces[i] for i in selected]
    bmesh.ops.delete(mesh, geom=doomed, context="FACES")
    mesh.to_mesh(head.data)
    mesh.free()
    head.data.update()

    after_verts = len(head.data.vertices)
    raw = np.empty(after_verts * 3, dtype=np.float64)
    head.data.vertices.foreach_get("co", raw)
    after_co = np.round(raw.reshape(-1, 3), 9)

    # Deleting faces removes now-loose vertices, so identity is checked
    # by COORDINATE SET rather than by index.
    before_set = {tuple(p) for p in untouched_before.tolist()}
    after_set = {tuple(p) for p in after_co.tolist()}
    moved = sorted(before_set - after_set)

    survivors = {face_key(p, after_co.tolist())
                 for p in head.data.polygons}
    lost = [key for key in unselected_faces if key not in survivors]

    audit = scaffold_audit._bm(head)
    components = scaffold_audit.components(audit)
    loops = scaffold_audit.boundary_loops(audit)
    # WHY a loop is open matters. A vertex carrying three or more
    # boundary edges is a PINCH -- the boundary meets itself there and no
    # walker can order it, so "open" is the symptom and the junction is
    # the defect. A vertex carrying one is a genuine loose end.
    degree = {}
    for edge in audit.edges:
        if len(edge.link_faces) < 2:
            for vert in edge.verts:
                degree[vert.index] = degree.get(vert.index, 0) + 1
    junctions = sorted(i for i, n in degree.items() if n > 2)
    loose = sorted(i for i, n in degree.items() if n < 2)
    coords = {v.index: (round(v.co.x, 6), round(v.co.y, 6), round(v.co.z, 6))
              for v in audit.verts}
    boundary_shape = {
        "boundary_vertices": len(degree),
        "junction_vertices": len(junctions),
        "loose_end_vertices": len(loose),
        "junction_points_m": [list(coords[i]) for i in junctions[:12]],
        "loose_end_points_m": [list(coords[i]) for i in loose[:12]],
        "why": ("a boundary vertex with three or more boundary edges is a "
                "pinch where the rim meets itself; it is the defect, and "
                "an unorderable loop is only its symptom"),
    }
    audit.free()
    return {
        "selected_polygons": len(selected),
        "polygons_before": before_polys,
        "polygons_after": len(head.data.polygons),
        "polygons_deleted": before_polys - len(head.data.polygons),
        "vertices_before": before_verts,
        "vertices_after": after_verts,
        "unselected_vertices_checked": len(untouched),
        "unselected_vertices_moved": len(moved),
        "moved_sample": [list(p) for p in moved[:8]],
        "unselected_faces_checked": len(unselected_faces),
        "unselected_faces_lost": len(lost),
        "components_after": len(components),
        "component_faces": [c["faces"] for c in components[:10]],
        "boundary_loops_after": [
            {k: v for k, v in row.items() if k != "vertex_indices"}
            for row in loops[:12]],
        "boundary_loop_count": len(loops),
        "boundary_shape": boundary_shape,
    }


def removal_refusals(result, mask) -> list:
    """Gary's removal gate, every clause measured."""
    problems = []
    if result["selected_polygons"] <= 0:
        problems.append("the mask selected zero faces")
    if result["polygons_deleted"] != result["selected_polygons"]:
        problems.append(
            f"{result['polygons_deleted']} polygons went and "
            f"{result['selected_polygons']} were selected")
    if result["unselected_vertices_moved"]:
        problems.append(
            f"{result['unselected_vertices_moved']} unselected vertex "
            f"coordinates moved; a removal moves nothing")
    if result["unselected_faces_lost"]:
        problems.append(
            f"{result['unselected_faces_lost']} unselected faces were "
            f"deleted")
    for row in result["boundary_loops_after"]:
        if not row["closed"]:
            problems.append(
                f"a {row['vertices']}-vertex boundary loop is open; the "
                f"rebuild boundary must be ordered and closed")
    tiny = [n for n in result["component_faces"][1:] if n < 4]
    if tiny:
        problems.append(
            f"the removal left {len(tiny)} unexplained loose components of "
            f"{tiny} faces")
    return problems


# --- the verified selection overlay -------------------------------------

def render_overlays(out_dir, head, mask, *, operation_id="unset") -> dict:
    """Red-on-grey overlays, then READ BACK and measured against control.

    Two renders per ear from the SAME camera: the overlay, with the
    masked faces flat red and everything else flat grey; and a control
    with ONLY the masked faces present, flat red on the same dark
    background. The control's red pixel count is what the overlay's red
    region has to match, which is what turns "the file is called
    selected" into "this many pixels of this colour are in this file".
    """
    import bmesh
    import bpy

    out = {"boards": {}, "sides": {}, "refusals": []}
    for side in ("left", "right"):
        indices = mask["sides"][side]["polygon_indices"]
        views, union_visible, unoccluded_total = {}, 0, 0

        for facing in ("outer", "inner"):
            camera_name = f"af-ear-{side}-{facing}"

            # THE OVERLAY: masked faces red, the rest grey.
            paint(head, [("mask", indices)], [RED])
            flat_scene()
            camera = ear_camera(head, side, facing=facing)
            path = overlayproof.refuse_if_exists(
                Path(out_dir) / overlayproof.evidence_name(
                    "ear", side=side, facing=facing, role="overlay",
                    operation_id=operation_id))
            block = render_common.render_to(
                path, camera, treatment="clay", allow_list=[head.name],
                subject="candidate", tile="ear",
                subject_of={head.name: "candidate"})
            measured = red_pixels(path)

            # THE CONTROL: the same head, same camera, masked faces red
            # and EVERYTHING ELSE painted the background colour. It still
            # occludes; it simply stops colouring. Red then means "a
            # masked face this camera can actually see" in both images.
            paint(head, [("mask", indices)], [RED], base=BACKGROUND)
            control_path = overlayproof.refuse_if_exists(
                Path(out_dir) / overlayproof.evidence_name(
                    "ear", side=side, facing=facing, role="control",
                    operation_id=operation_id))
            render_common.render_to(
                control_path, camera, treatment="clay",
                allow_list=[head.name], subject="candidate", tile="ear",
                subject_of={head.name: "candidate"})
            control = red_pixels(control_path)

            # And the unoccluded projection, for the OCCLUSION figure.
            control_obj = head.copy()
            control_obj.data = head.data.copy()
            control_obj.name = f"af_mask_only_{side}_{facing}"
            control_obj.data.name = control_obj.name
            bpy.context.scene.collection.objects.link(control_obj)
            mesh = bmesh.new()
            mesh.from_mesh(control_obj.data)
            mesh.faces.ensure_lookup_table()
            keep = set(indices)
            bmesh.ops.delete(
                mesh, geom=[f for f in mesh.faces if f.index not in keep],
                context="FACES")
            mesh.to_mesh(control_obj.data)
            mesh.free()
            control_obj.data.update()
            paint(control_obj,
                  [("mask", [p.index for p in control_obj.data.polygons])],
                  [RED], base=RED)
            head.hide_render = True
            alone_path = overlayproof.refuse_if_exists(
                Path(out_dir) / overlayproof.evidence_name(
                    "ear", side=side, facing=facing, role="alone",
                    operation_id=operation_id))
            render_common.render_to(
                alone_path, camera, treatment="clay",
                allow_list=[control_obj.name], subject="candidate",
                tile="ear", subject_of={control_obj.name: "candidate"})
            alone = red_pixels(alone_path)
            head.hide_render = False
            bpy.data.objects.remove(control_obj, do_unlink=True)
            head.data.materials.clear()

            expected, got = control["red_pixels"], measured["red_pixels"]
            drift = (abs(got - expected) / expected) if expected else 1.0
            union_visible += got
            unoccluded_total += alone["red_pixels"]
            views[facing] = {
                "camera": camera_name,
                "overlay_red_pixels": got,
                "control_red_pixels": expected,
                "unoccluded_red_pixels": alone["red_pixels"],
                "occluded_share": round(
                    1.0 - (expected / alone["red_pixels"]), 6)
                if alone["red_pixels"] else None,
                "coverage_drift": round(float(drift), 6),
                "matches": bool(expected > 0
                                and drift <= COVERAGE_TOLERANCE),
            }
            out["boards"][f"{side}|{facing}|overlay"] = {
                "path": str(path), "camera": block}
            out["boards"][f"{side}|{facing}|control"] = {
                "path": str(control_path)}
            out["boards"][f"{side}|{facing}|alone"] = {"path": str(alone_path)}

            out["refusals"].extend(overlayproof.coverage_refusals(
                side, facing, measured, control))

        share = (union_visible / unoccluded_total) if unoccluded_total else 0.0
        out["sides"][side] = {
            "polygon_count": len(indices),
            "views": views,
            "union_visible_red_pixels": union_visible,
            "unoccluded_red_pixels": unoccluded_total,
            "union_visible_share": round(float(share), 6),
            "minimum": MIN_UNION_VISIBLE_SHARE,
            "why": ("the mask wraps the rim of a thin blade, so no single "
                    "camera sees it all; the evidence is the pair"),
        }
        out["refusals"].extend(overlayproof.union_refusals(
            side, union_visible, unoccluded_total))
    out["verdict"] = ("REFUSED" if out["refusals"]
                      else "OVERLAY_SHOWS_THE_FROZEN_MASK")
    return out


# --- the stage -----------------------------------------------------------

def _open_scaffold_head(job):
    """The disposable head, cut from a COPY at the contracted seam."""
    import bmesh
    import bpy
    from mathutils import Vector

    contract = retopo_head.load_contract(job["repo_root"])
    reconciled = contract["interfaces"]["neck"][
        "reconciled_into_candidate_frame"]
    point = np.array(reconciled["centroid_m"], dtype=np.float64)
    normal = np.array(reconciled["normal"], dtype=np.float64)

    candidate_path = Path(job["candidate"]["path"])
    cand_sha, cand_bytes = common.sha256_file(candidate_path)
    if cand_sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {cand_sha}; the job binds "
            f"{job['candidate']['sha256']}")

    bpy.ops.wm.open_mainfile(filepath=str(candidate_path), load_ui=False)
    body = next((o for o in bpy.data.objects
                 if o.type == "MESH"
                 and o.name not in scaffold_audit.PRESERVED_OBJECTS), None)
    if body is None:
        raise common.JobError("the candidate has no body mesh")

    head = body.copy()
    head.data = body.data.copy()
    head.name = "af_ear_head"
    head.data.name = "af_ear_head"
    bpy.context.scene.collection.objects.link(head)
    mesh = bmesh.new()
    mesh.from_mesh(head.data)
    bmesh.ops.bisect_plane(
        mesh, geom=list(mesh.verts) + list(mesh.edges) + list(mesh.faces),
        plane_co=Vector([float(v) for v in point]),
        plane_no=Vector([float(v) for v in normal]),
        clear_inner=True, clear_outer=False)
    mesh.to_mesh(head.data)
    mesh.free()
    head.data.update()
    body.hide_render = True
    body.hide_viewport = True
    return head, contract, {"path": str(candidate_path), "sha256": cand_sha,
                            "bytes": cand_bytes}


def run(job: dict) -> dict:
    """`author-ear-mask`. EXPLORE reports; FREEZE writes the mask."""
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z ear_mask")
    mode = str(job.get("mode") or "explore")
    started = time.time()
    out_dir = Path(job["staging"]) / "ear-mask"

    head, _contract, candidate = _open_scaffold_head(job)
    mesh = scaffold_audit._bm(head)
    points = np.array([[v.co.x, v.co.y, v.co.z] for v in mesh.verts])
    bounds = (points.min(axis=0).tolist(), points.max(axis=0).tolist())

    found, boards = {}, {}
    for side in ("left", "right"):
        region = ear_region(mesh, bounds, side)
        found[side] = {"region_faces": len(region),
                       "patches": patches(mesh, region)}

    branch = overlayproof.branch_for(mode)
    if branch == "frozen-mask":
        # NEVER the freeze branch. A `remove` run re-entered it with zero
        # chosen patches, painted an empty selection, and wrote plain
        # grey over the real overlays -- which then went into evidence
        # under the name `selected`. The mapping is a value in
        # `overlayproof.branch_for` so a test can assert it.
        mask = None
    elif branch == "explore":
        for side in ("left", "right"):
            rows = found[side]["patches"][:PATCH_COLOUR_LIMIT]
            paint(head, [(f"p{r['patch']}", r["face_indices"])
                         for r in rows], PALETTE)
            boards[f"{side}|patches"] = render_ear(
                out_dir, head, side, "patches", material_colours=True)
            head.data.materials.clear()
            boards[f"{side}|clay"] = render_ear(out_dir, head, side, "clay")
            boards[f"{side}|wire"] = render_ear(out_dir, head, side, "wire",
                                                wireframe=True)
        mask = None
    else:
        chosen = job.get("chosen_patches") or {}
        mask = {
            "schema": MASK_SCHEMA, "purpose": PURPOSE,
            "avatar_id": job["avatar_id"], "lineage_id": job["lineage_id"],
            "operation_id": job.get("operation_id"),
            "candidate": candidate,
            "object": "the candidate body mesh, cut at the contracted "
                      "neck seam",
            "mesh_digest": mesh_digest(head.data),
            "authority": {
                "appearance": "the approved GLB visual target",
                "gate": "GATE-LB-VR1-VISUAL",
                "note": ("the mask decides what is REMOVED; the GLB "
                         "decides what replaces it")},
            "authored_independently_per_side": True,
            "never_mirrored": ("the two ears are not a mirror pair, and a "
                               "mirrored selection is the defect this "
                               "lineage is recovering from"),
            "sides": {}, "approves": "NOTHING."}
        total = []
        for side in ("left", "right"):
            ids = set(int(i) for i in (chosen.get(side) or []))
            rows = [r for r in found[side]["patches"] if r["patch"] in ids]
            indices = set(i for r in rows for i in r["face_indices"])
            relief = []
            for point in (job.get("pinch_relief") or {}).get(side, []):
                target = np.array(point, dtype=np.float64)
                for vert in mesh.verts:
                    here = np.array([vert.co.x, vert.co.y, vert.co.z])
                    if float(np.linalg.norm(here - target)) > PINCH_SNAP_M:
                        continue
                    for face in vert.link_faces:
                        if face.index not in indices:
                            indices.add(face.index)
                            relief.append(face.index)
            indices = sorted(indices)
            total.extend(indices)
            mask["sides"][side] = {
                "chosen_patches": sorted(ids),
                "polygon_indices": indices,
                "polygon_count": len(indices),
                "coordinate_digest": coordinate_digest(head.data, indices),
                "area_mm2": round(sum(r["area_mm2"] for r in rows), 4),
                "connected_components": components_of(mesh, indices),
                "boundary_loops": boundary_of(mesh, indices),
                "pinch_relief_points_m": (job.get("pinch_relief")
                                          or {}).get(side, []),
                "pinch_relief_faces": sorted(relief),
                "authoring_camera": f"af-ear-{side}",
                "selection_evidence": (
                    "connected planar patches rendered in distinct colours "
                    "from the named authoring camera, chosen by eye from "
                    "that render; the patch ids and the polygon indices "
                    "they resolve to are both recorded here"),
            }
            paint(head, [("selected", indices)], [RED])
            boards[f"{side}|selected"] = render_ear(
                out_dir, head, side, "selected", material_colours=True)
            boards[f"{side}|selected-wire"] = render_ear(
                out_dir, head, side, "selected-wire",
                material_colours=True, wireframe=True)
            head.data.materials.clear()
        mask["total_polygons"] = len(total)

    overlay = None
    if mode == "overlay":
        frozen, mask_path = load_mask(job["repo_root"])
        drift = mask_refusals(frozen, head, candidate["sha256"])
        if drift:
            raise common.JobError(
                f"the frozen ear mask does not describe this mesh: {drift}")
        overlay = render_overlays(out_dir, head, frozen,
                                  operation_id=str(job.get("operation_id")))
        overlay["mask_path"] = str(mask_path)
        boards.update(overlay.pop("boards"))

    removal = None
    if mode == "remove":
        frozen, mask_path = load_mask(job["repo_root"])
        drift = mask_refusals(frozen, head, candidate["sha256"])
        if drift:
            raise common.JobError(
                f"the frozen ear mask does not describe this mesh: {drift}")
        removal = apply_mask(head, frozen)
        removal["mask_path"] = str(mask_path)
        removal["refusals"] = removal_refusals(removal, frozen)
        removal["verdict"] = ("REFUSED" if removal["refusals"]
                              else "REMOVAL_IS_CLEAN")
        for side in ("left", "right"):
            boards[f"{side}|after"] = render_ear(
                out_dir, head, side, "after-removal")
            boards[f"{side}|after-wire"] = render_ear(
                out_dir, head, side, "after-removal-wire", wireframe=True)

    mesh.free()
    receipt = {
        "schema": RECEIPT_SCHEMA, "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"], "action": job["action"],
        "component": job["component"], "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"), "mode": mode,
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "derived_topology_from": candidate,
        "bounds_min_m": [round(float(v), 6) for v in bounds[0]],
        "bounds_max_m": [round(float(v), 6) for v in bounds[1]],
        "ears": {side: {"region_faces": found[side]["region_faces"],
                        "patch_count": len(found[side]["patches"]),
                        "patches": [{k: v for k, v in r.items()
                                     if k != "face_indices"}
                                    for r in found[side]["patches"][:24]]}
                 for side in ("left", "right")},
        "mask": mask,
        "overlay": overlay,
        "removal": removal,
        "boards": boards,
        "authored_geometry": False, "wrote_blend": False,
        "seconds": round(time.time() - started, 3),
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
