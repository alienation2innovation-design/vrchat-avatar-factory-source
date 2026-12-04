"""Inspect the generated hand master BEFORE any retopology.

READ-ONLY on the vault. This opens the GLB, measures it, and renders
matched clay and textured views. It writes no .blend and mutates no
candidate, so it is not a blend writer and files no stage report.

WHAT IT MUST ANSWER, because Gary asked for each by name: all five
digits, the thumb web, palm thickness, the wrist, and any spikes or
fused surfaces.

DIGITS ARE COUNTED BY CROSS SECTION, never by blob. `lb_retopo.anatomy.
cross_section_contours` exists because vertex-blob counting reported
ONE digit on a dense master and EIGHT on a sparse retopology of the
same hand -- both wrong, in opposite directions, from the same code. A
plane cutting the surface has no such freedom.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy                                                # noqa: E402
import numpy as np                                        # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "blender_scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "blender_scripts"))

from authoring.lb_retopo.anatomy import (                 # noqa: E402
    cross_section_component_sizes,
    cross_section_contours,
)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_glb(path: Path):
    bpy.ops.import_scene.gltf(filepath=str(path))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("the GLB carried no mesh")
    return meshes


def _geometry(objects):
    """World-space points and triangles for every mesh, concatenated."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    points, triangles, offset = [], [], 0
    for obj in objects:
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        mesh.calc_loop_triangles()
        matrix = obj.matrix_world
        local = np.empty((len(mesh.vertices), 3), dtype=np.float64)
        mesh.vertices.foreach_get("co", local.ravel())
        ones = np.ones((local.shape[0], 1))
        world = np.hstack([local, ones]) @ np.array(matrix).T
        points.append(world[:, :3])
        tris = np.empty((len(mesh.loop_triangles), 3), dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tris.ravel())
        triangles.append(tris + offset)
        offset += local.shape[0]
        evaluated.to_mesh_clear()
    return np.vstack(points), np.vstack(triangles)


def weld(objects, epsilon):
    """Merge vertices split by the EXPORTER, before measuring anything.

    THE FIRST READING OF THIS MESH WAS THE FILE FORMAT, NOT THE MODEL.
    It reported 216 shells and 59,488 open boundary edges on a hand that
    renders with no visible holes, and a connectivity sweep on it found
    22 to 181 separate lobes where a hand has five digits.

    glTF has no shared-vertex-with-different-attributes: a vertex on a
    UV seam, a hard normal crease or a material border must be
    DUPLICATED, once per attribute combination. So every UV island in
    the export arrives as its own topological shell with its own
    boundary loop, and the numbers above are a count of UV islands.

    Welding by position restores the surface the vendor actually made.
    `epsilon` is derived from the mesh's own extent rather than being a
    constant, because these coordinates are in whatever unit the
    generator chose.

    This MUTATES the imported scene, which is why the probe re-imports
    between measurement passes: the welded mesh answers topology
    questions and the raw one is what the renders and the digit sweep
    saw, and mixing them silently would be worse than either.
    """
    import bmesh
    merged = 0
    for obj in objects:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        before = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=epsilon)
        merged += before - len(bm.verts)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()
    return merged


def _topology(objects):
    """Edges CLASSIFIED BY FACE MULTIPLICITY. A spike's usual company.

    `non_manifold_edges` USED TO BE `not e.is_manifold`, AND THAT IS
    WRONG. bmesh reports an edge as non-manifold when it has anything
    other than exactly two faces -- which includes an ordinary BOUNDARY
    edge with one. So an open surface counted every boundary twice,
    once correctly and once as a non-manifold defect, and the two
    numbers came out identical: 59,722 and 59,722 on hand4-a, against
    the vault's own edge-multiplicity histogram saying 59,722 boundary
    and ZERO non-manifold.

    A boundary edge and an edge shared by three faces are different
    facts. One is an open rim, which a UV-seamed glTF export has by the
    tens of thousands and a weld closes; the other is a surface that
    branches, which no weld fixes and which really is a defect. They
    are counted separately now, by `len(e.link_faces)`, and nothing
    infers one from the other.
    """
    import bmesh
    totals = {"non_manifold_edges": 0, "boundary_edges": 0,
              "wire_edges": 0, "loose_verts": 0, "shells": 0,
              "edge_multiplicity": {}}
    for obj in objects:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        for edge in bm.edges:
            faces = len(edge.link_faces)
            key = str(faces)
            totals["edge_multiplicity"][key] = (
                totals["edge_multiplicity"].get(key, 0) + 1)
            if faces == 0:
                totals["wire_edges"] += 1
            elif faces == 1:
                totals["boundary_edges"] += 1
            elif faces >= 3:
                totals["non_manifold_edges"] += 1
        totals["loose_verts"] += sum(1 for v in bm.verts if not v.link_edges)
        seen, shells = set(), 0
        for vert in bm.verts:
            if vert.index in seen:
                continue
            shells += 1
            stack = [vert]
            seen.add(vert.index)
            while stack:
                current = stack.pop()
                for edge in current.link_edges:
                    other = edge.other_vert(current)
                    if other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
        totals["shells"] += shells
        bm.free()
    return totals


def _digit_sweep(points, triangles, axis, lo, hi, steps, scale=0.0):
    """Contours per plane along `axis`, from `lo` to `hi`.

    `scale` is a length from the mesh itself (its long-axis extent);
    contour counts are reported at fractions of it so no absolute
    threshold has to be invented.
    """
    normal = np.zeros(3)
    normal[axis] = 1.0
    rows = []
    for i in range(steps):
        t = lo + (hi - lo) * (i + 0.5) / steps
        origin = np.zeros(3)
        origin[axis] = t
        loops, segments = cross_section_contours(
            points, triangles, origin, normal)
        row = {"at": round(float(t), 6), "contours": int(loops),
               "segments": int(segments)}
        # THE RAW COUNT IS NOT A DIGIT COUNT on a surface this noisy.
        # Every wrinkle and every one of the 216 loose shells the plane
        # happens to clip is its own closed loop. So each contour's SIZE
        # is carried alongside, and the cut is reported at several
        # fractions of the mesh's own scale rather than at a constant.
        sizes = cross_section_component_sizes(
            points, triangles, origin, normal)
        row["diagonals"] = [round(r["diagonal"], 6) for r in sizes[:12]]
        if scale:
            row["over"] = {
                f"{f:.2f}": sum(1 for r in sizes if r["diagonal"] > scale * f)
                for f in (0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20)}
        rows.append(row)
    return rows


def _digit_lobes(points, triangles, centre, radii):
    """Count digits as MESH-CONNECTED lobes beyond a radius.

    The plane sweep cannot answer this on this mesh and it is worth
    being exact about why, because "the instrument returned no five" is
    not the same fact as "there are not five digits":

    * this hand is SPLAYED. The thumb and the fifth digit leave the
      palm sideways and end level with the knuckles, while three
      fingers run on. No plane perpendicular to the long axis crosses
      all five, so the highest count a perpendicular sweep can honestly
      reach here is the number of digits that happen to be parallel.
    * the surface carries 216 disconnected shells and shredded
      fingertips, and the plane clips those too. Every clipping is a
      closed loop to a union-find over cut edges.

    Connectivity along the SURFACE has neither problem, and it is not
    the discredited blob count either. That method failed because it
    joined points by SPATIAL proximity on a grid: a 4 mm cell bridged
    the 2-3 mm air gap between two fingers and reported one digit, and
    a coarser mesh broke a single finger into eight. Walking the mesh's
    own edges cannot bridge an air gap -- there is no edge across it --
    and cannot split a finger that is one surface.

    So: take everything further than `r` from the palm centre, walk the
    edges among those vertices only, and count the components. A digit
    is a lobe that reaches past `r`; the count as a function of `r` is
    reported whole, because the honest answer is a curve and not a
    number.
    """
    import collections

    adjacency = collections.defaultdict(set)
    for tri in triangles:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        adjacency[a].update((b, c))
        adjacency[b].update((a, c))
        adjacency[c].update((a, b))

    distance = np.linalg.norm(points - np.asarray(centre), axis=1)
    rows = []
    for r in radii:
        keep = distance > r
        members = set(np.nonzero(keep)[0].tolist())
        seen, lobes = set(), []
        for start in members:
            if start in seen:
                continue
            stack, group = [start], []
            seen.add(start)
            while stack:
                current = stack.pop()
                group.append(current)
                for other in adjacency.get(current, ()):
                    if other in members and other not in seen:
                        seen.add(other)
                        stack.append(other)
            lobes.append(group)
        lobes.sort(key=len, reverse=True)
        # A lobe of four vertices is a shard, not a finger. Report the
        # sizes rather than filtering to a number, and let the reader
        # see where the shards stop and the digits start.
        # WHICH lobe, not just how many. The wrist stump is a lobe too
        # -- it leaves the palm centre in the opposite direction from
        # the fingers -- and a bare count that includes it silently
        # reports six digits on a five-digit hand, or five on a four.
        detail = []
        for group in lobes[:12]:
            xyz = points[group]
            tip = group[int(np.argmax(distance[group]))]
            detail.append({
                "size": len(group),
                "reach": round(float(distance[group].max()), 6),
                "centroid": [round(float(v), 5) for v in xyz.mean(axis=0)],
                "tip": [round(float(v), 5) for v in points[tip]],
            })
        rows.append({
            "radius": round(float(r), 6),
            "lobes": len(lobes),
            "sizes": [len(g) for g in lobes[:12]],
            "detail": detail,
            "lobes_over_200": sum(1 for g in lobes if len(g) > 200),
            "lobes_over_1000": sum(1 for g in lobes if len(g) > 1000),
        })
    return rows


def _look_at(camera, target, distance, azimuth_deg, elevation_deg):
    """Point the camera at `target`, using Blender's own tracking.

    The first version rolled its own euler from atan2 and produced
    twelve BLANK renders -- files that existed, at the right size, with
    nothing in them. `to_track_quat` is the supported way and it is not
    worth being clever here.
    """
    from mathutils import Vector                       # noqa: PLC0415

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    camera.location = Vector((
        float(target[0] + distance * math.cos(el) * math.sin(az)),
        float(target[1] - distance * math.cos(el) * math.cos(az)),
        float(target[2] + distance * math.sin(el)),
    ))
    direction = Vector((float(target[0]), float(target[1]),
                        float(target[2]))) - camera.location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _aim_lights(target, distance, azimuth_deg, elevation_deg):
    """Key over the camera's shoulder, fill from the other side.

    Offsets are in the CAMERA's frame, so every view is lit the same way
    relative to what it shows -- which is what makes clay and textured a
    comparison rather than two pictures.
    """
    from mathutils import Vector                       # noqa: PLC0415

    for light_name, d_az, d_el in (("probe_key", -35.0, 30.0),
                                   ("probe_fill", 110.0, -10.0)):
        light = bpy.data.objects.get(light_name)
        if light is None:
            continue
        az = math.radians(azimuth_deg + d_az)
        el = math.radians(elevation_deg + d_el)
        location = Vector((
            float(target[0] + distance * math.cos(el) * math.sin(az)),
            float(target[1] - distance * math.cos(el) * math.cos(az)),
            float(target[2] + distance * math.sin(el)),
        ))
        light.location = location
        direction = Vector((float(target[0]), float(target[1]),
                            float(target[2]))) - location
        light.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


VIEWS = {
    "back":          (0.0, 0.0),
    "palm":          (180.0, 0.0),
    "thumb_side":    (90.0, 0.0),
    "little_side":   (270.0, 0.0),
    "three_quarter": (35.0, 25.0),
    "wrist_up":      (0.0, 70.0),
}


def _setup_render(objects, points, out_dir, size, clay):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"

    if "probe_cam" not in bpy.data.objects:
        cam_data = bpy.data.cameras.new("probe_cam")
        cam = bpy.data.objects.new("probe_cam", cam_data)
        scene.collection.objects.link(cam)
    cam = bpy.data.objects["probe_cam"]
    scene.camera = cam

    # THE LIGHT MUST FOLLOW THE CAMERA. A sun fixed in world space lit
    # the `back` view and left `palm`, `little_side` and `wrist_up` as
    # flat black silhouettes -- three of six boards carrying no surface
    # information at all, while `subject_coverage` said 0.20 for each of
    # them, because an opaque silhouette covers exactly as many pixels
    # as a lit render of the same shape. Coverage proves the camera
    # frames the mesh. It says nothing about whether the mesh is VISIBLE.
    for light_name, energy in (("probe_key", 3.5), ("probe_fill", 1.2)):
        if light_name not in bpy.data.objects:
            light_data = bpy.data.lights.new(light_name, type="SUN")
            light_data.energy = energy
            scene.collection.objects.link(
                bpy.data.objects.new(light_name, light_data))
    # And a little ambient, so a surface facing away from both suns is
    # dark rather than absent.
    world = bpy.data.worlds.new("probe_world")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.05, 0.05, 0.06, 1.0)
        bg.inputs["Strength"].default_value = 1.0
    scene.world = world

    if clay:
        mat = bpy.data.materials.new("probe_clay")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (0.62, 0.60, 0.58, 1)
            bsdf.inputs["Roughness"].default_value = 0.72
            if "Metallic" in bsdf.inputs:
                bsdf.inputs["Metallic"].default_value = 0.0
        for obj in objects:
            obj.data.materials.clear()
            obj.data.materials.append(mat)

    centre = (points.min(axis=0) + points.max(axis=0)) / 2.0
    radius = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0))) / 2
    return cam, centre, radius * 2.6


def main() -> int:
    args = _args()
    glb = Path(args["glb"])
    out_dir = Path(args["out"]).resolve()
    size = int(args.get("size", 900))
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {"schema": "af-hand-master-probe/1", "glb": str(glb)}

    _reset()
    objects = _import_glb(glb)
    points, triangles = _geometry(objects)
    report["mesh"] = {
        "objects": len(objects),
        "vertices": int(points.shape[0]),
        "triangles": int(triangles.shape[0]),
    }
    lo, hi = points.min(axis=0), points.max(axis=0)
    extent = hi - lo
    report["bounds"] = {
        "min": [round(float(v), 6) for v in lo],
        "max": [round(float(v), 6) for v in hi],
        "extent": [round(float(v), 6) for v in extent],
    }
    report["topology_as_exported"] = _topology(objects)

    # AND AGAIN, WELDED. Everything structural is read off this one.
    epsilon = float(np.max(hi - lo)) * 1e-5
    merged = weld(objects, epsilon)
    wpoints, wtriangles = _geometry(objects)
    report["weld"] = {
        "epsilon": round(epsilon, 9),
        "vertices_merged": int(merged),
        "vertices_after": int(wpoints.shape[0]),
        "why": ("glTF cannot share a vertex between two UV islands, so "
                "the export duplicates it. Unwelded, this file reads as "
                "216 shells with 59,488 open boundary edges -- a count "
                "of UV islands, not of holes."),
    }
    report["topology"] = _topology(objects)

    # The longest axis runs wrist -> fingertip on a hand like this.
    long_axis = int(np.argmax(extent))
    thin_axis = int(np.argmin(extent))
    report["axes"] = {"long": long_axis, "thin": thin_axis}

    # DIGITS: sweep the distal half, where fingers are separate.
    report["digit_sweep"] = _digit_sweep(
        wpoints, wtriangles, long_axis,
        float(lo[long_axis] + extent[long_axis] * 0.50),
        float(lo[long_axis] + extent[long_axis] * 0.95), 24,
        scale=float(extent[long_axis]))
    counts = [r["contours"] for r in report["digit_sweep"]]
    over = {}
    for row in report["digit_sweep"]:
        for frac, n in (row.get("over") or {}).items():
            over.setdefault(frac, []).append(n)
    report["digit_summary"] = {
        "significant": {
            frac: {"planes_with_five": sum(1 for n in ns if n == 5),
                   "planes_with_four": sum(1 for n in ns if n == 4),
                   "counts": ns}
            for frac, ns in sorted(over.items())},
        "significant_why": (
            "`over` counts contours whose bounding diagonal exceeds that "
            "fraction of the mesh's long-axis extent. The raw count "
            "below includes every wrinkle and loose shell the plane "
            "clips, which is why it is 7-71 and never 5."),
        "max_contours": max(counts) if counts else 0,
        "planes_with_five": sum(1 for c in counts if c == 5),
        "planes_with_four": sum(1 for c in counts if c == 4),
        "distribution": {str(c): counts.count(c) for c in sorted(set(counts))},
        "why": ("contours, not vertex blobs. Five separate digits show as "
                "five closed loops on a plane that crosses all of them."),
    }

    # DIGIT LOBES: the sweep the splay defeats, done by connectivity.
    palm_centre = lo + extent * 0.5
    palm_centre[long_axis] = lo[long_axis] + extent[long_axis] * 0.35
    reach = float(np.linalg.norm(points - palm_centre, axis=1).max())
    report["digit_lobes"] = {
        "centre": [round(float(v), 6) for v in palm_centre],
        "max_reach": round(reach, 6),
        "on": "the WELDED surface. On the raw export it counted UV islands.",
        "sweep": _digit_lobes(
            wpoints, wtriangles, palm_centre,
            # Down to 0.16 because the radius at which a digit FIRST
            # separates from the palm mass is the depth of its web, and
            # the two splayed digits separate below anything a sweep
            # starting at the knuckles can see.
            [reach * f for f in (0.16, 0.18, 0.20, 0.22, 0.24, 0.26,
                                 0.28, 0.30, 0.32, 0.34, 0.36, 0.38,
                                 0.40, 0.42, 0.44, 0.46, 0.48, 0.50,
                                 0.52, 0.54, 0.56, 0.58, 0.60, 0.65,
                                 0.70)]),
        "why": ("mesh-edge connectivity beyond a radius, NOT spatial "
                "blob counting. An air gap carries no edge, so two "
                "fingers cannot merge; one surface carries edges "
                "throughout, so one finger cannot split."),
    }

    # PALM THICKNESS: the thin axis across the proximal half.
    mid = lo[long_axis] + extent[long_axis] * 0.30
    band = np.abs(points[:, long_axis] - mid) < extent[long_axis] * 0.06
    if band.any():
        slab = points[band]
        report["palm"] = {
            "at_long_axis": round(float(mid), 6),
            "thickness": round(float(slab[:, thin_axis].max()
                                     - slab[:, thin_axis].min()), 6),
            "width": round(float(
                slab[:, 3 - long_axis - thin_axis].max()
                - slab[:, 3 - long_axis - thin_axis].min()), 6),
            "samples": int(band.sum()),
        }

    # WRIST: the proximal end.
    wrist_at = lo[long_axis] + extent[long_axis] * 0.04
    wband = np.abs(points[:, long_axis] - wrist_at) < extent[long_axis] * 0.03
    if wband.any():
        slab = points[wband]
        report["wrist"] = {
            "at_long_axis": round(float(wrist_at), 6),
            "extent": [round(float(slab[:, a].max() - slab[:, a].min()), 6)
                       for a in range(3)],
            "samples": int(wband.sum()),
            "contours": _digit_sweep(points, triangles, long_axis,
                                     float(wrist_at), float(wrist_at), 1),
        }

    # RENDERS: clay and textured, SAME cameras, same framing.
    #
    # RE-IMPORT FIRST. The weld above merged vertices that glTF had
    # split at UV seams, which is exactly what makes it measurable and
    # exactly what destroys the UVs -- one vertex cannot carry two
    # texture coordinates. Rendering the welded mesh would have shown
    # Gary a smeared texture and called it the vendor's output.
    _reset()
    objects = _import_glb(glb)
    points, triangles = _geometry(objects)

    boards = {}
    for clay in (False, True):
        if clay:
            _reset()
            objects = _import_glb(glb)
            points, triangles = _geometry(objects)
        cam, centre, distance = _setup_render(
            objects, points, out_dir, size, clay)
        kind = "clay" if clay else "textured"
        for name, (az, el) in VIEWS.items():
            _look_at(cam, centre, distance, az, el)
            _aim_lights(centre, distance, az, el)
            path = (out_dir / f"{kind}_{name}.png").resolve()
            # ABSOLUTE. Blender resolves a relative render path against
            # its own notion of the blend file, not the shell's cwd, and
            # a background session started with --factory-startup has no
            # blend -- so a relative path renders and lands nowhere.
            bpy.context.scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            # AND CHECK. The first version recorded the filename and
            # moved on; twelve renders ran to 64 samples each and wrote
            # NOTHING, and the report said boards were produced. A
            # render that cannot be found did not happen.
            if not path.is_file():
                raise SystemExit(
                    f"render produced no file at {path}. Blender reported "
                    f"no error, so this is checked rather than trusted.")
            # AND IT MUST CONTAIN SOMETHING. Existence is not content:
            # the first working version wrote twelve files at the right
            # size that were entirely empty, because the camera was
            # pointed at nothing. A blank board passes every check that
            # only counts files.
            image = bpy.data.images.load(str(path))
            try:
                pixels = np.array(image.pixels[:], dtype=np.float32)
                alpha = pixels[3::4]
                opaque = alpha > 0.01
                covered = float(opaque.mean())
                rgb = pixels.reshape(-1, 4)[:, :3]
                lit = rgb[opaque].mean(axis=1) if opaque.any() else np.zeros(1)
                subject_mean = float(lit.mean())
                subject_range = float(lit.max() - lit.min())
            finally:
                bpy.data.images.remove(image)
            if covered < 0.005:
                raise SystemExit(
                    f"{path.name} is blank: {covered:.5f} of it is opaque. "
                    f"The camera is not framing the mesh.")
            # A SILHOUETTE IS NOT AN INSPECTION. Three of the first six
            # boards were solid black at full coverage, and every check
            # that counted pixels passed them. Surface detail needs
            # TONAL RANGE across the subject, so that is what is asked.
            if subject_range < 0.10:
                raise SystemExit(
                    f"{path.name} is a silhouette: the subject spans only "
                    f"{subject_range:.4f} of tone (mean {subject_mean:.4f}). "
                    f"It is framed and it is unlit, which shows nothing.")
            boards.setdefault(kind, {})[name] = {
                "file": path.name, "subject_coverage": round(covered, 5),
                "subject_mean": round(subject_mean, 5),
                "subject_tonal_range": round(subject_range, 5)}
    report["boards"] = boards
    report["render"] = {
        "matched": "clay and textured use the SAME camera positions, the "
                   "same framing and the same light. A pair that does not "
                   "is two pictures, not a comparison.",
        "views": {k: {"azimuth": v[0], "elevation": v[1]}
                  for k, v in VIEWS.items()},
    }

    (out_dir / "probe.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in
                      ("mesh", "bounds", "topology_as_exported", "weld",
                       "topology", "digit_summary", "digit_lobes")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
