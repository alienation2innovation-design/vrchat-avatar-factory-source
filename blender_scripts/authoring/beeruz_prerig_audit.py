"""LB-VR1 — the approved Meshy master, inspected before anything touches it.

Gary approved a candidate at the visual gate. This module is the FIRST
step of VRChat production prep and it is deliberately the most boring
one: import the raw vaulted GLB into the pinned Blender, measure
everything, render it from every angle, and change NOTHING.

WHAT THIS MODULE MAY NOT DO
---------------------------
No retopology, no remesh, no decimation, no proportion change, no face
or ear or clothing edit, no texture repaint, no procedural carrier, no
rig. The raw vaulted GLB is the immutable visual authority and is opened
read-only; every write goes to a working namespace that is a COPY.

The one exception is stated rather than hidden: Blender's own glTF
importer applies its axis conversion on the way in (glTF is Y-up, +Z
forward; Blender is Z-up, -Y forward). That is a coordinate convention,
not a model edit, and the report says which frame every number is in.
Nothing else is normalised: transforms are NOT applied, the origin is
NOT moved, and doubles are NOT welded -- they are COUNTED, which is a
different act.

WHY COUNTING AND FIXING ARE DIFFERENT
-------------------------------------
Wave after wave in this project has established that a measurement
taken after a repair measures the repair. So `bmesh.ops.find_doubles`
runs on a throwaway copy and reports its targetmap; normals are recalculated
on a throwaway copy and the DIFFERENCE is reported. The scene that gets
saved has had none of it done to it.

THE NUMBER THAT WILL DOMINATE THE REPORT
----------------------------------------
The vault's own reader already found 383 connected components and 77,212
boundary edges in this mesh. Neither is a defect on its own -- a figure
with separate clothing, jewellery and hair SHOULD be many shells, and an
open hem SHOULD have a boundary. What matters for rigging is WHICH
shells they are and where the boundaries fall, so this module reports
the component size distribution and locates the large ones anatomically
rather than printing one alarming total.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

AUDIT_VERSION = "lb-vr1-prerig-audit-0.1.0"

#: Renders the pre-rig contact sheet carries.
SHOTS = (
    ("front", (0.0, -1.0, 0.0), "textured"),
    ("back", (0.0, 1.0, 0.0), "textured"),
    ("left", (-1.0, 0.0, 0.0), "textured"),
    ("right", (1.0, 0.0, 0.0), "textured"),
    ("three_quarter", (-0.7071, -0.7071, 0.0), "textured"),
)

#: Close-ups, as (name, height fraction from the FEET, span, x offset).
#:
#: MEASURED from this model's own slab profile, not guessed from generic
#: humanoid proportions -- the first pass guessed, and produced a "face"
#: shot of the ear tips and a "hands" shot of the robe. The profile
#: reads the anatomy directly: the silhouette pinches to 0.209 m at
#: frac 0.812 (the neck), the head and ears occupy everything above it,
#: and the width peaks at the full 1.383 m arm span at frac 0.438-0.479,
#: which is where the hands are.
#:
#: The hands need an X OFFSET as well. They sit at x = +/-0.65 m, so a
#: close-up centred on the body's midline frames the robe between them,
#: which is exactly what the first pass did.
CLOSEUPS = (
    ("face", 0.895, 0.22, 0.0),
    ("hand_left", 0.455, 0.24, -0.60),
    ("feet", 0.035, 0.26, 0.0),
)

#: Wireframes. `wire_face` is the one that actually informs rigging: a
#: full-body wireframe of a 1.96M-triangle mesh is a solid block of ink
#: at any sane resolution, and says nothing about whether an eyelid or a
#: knuckle can deform.
WIRE_SHOTS = (
    ("wire_front", (0.0, -1.0, 0.0), None, None, 0.0),
    ("wire_back", (0.0, 1.0, 0.0), None, None, 0.0),
    ("wire_face", (0.0, -1.0, 0.0), 0.895, 0.22, 0.0),
    ("wire_hand", (0.0, -1.0, 0.0), 0.455, 0.24, -0.60),
)

RENDER_PX = 1000


# =====================================================================
# Outside Blender: the driver
# =====================================================================


def blender_exe(root: Path | None = None) -> str:
    import tomllib
    root = REPO_ROOT if root is None else Path(root)
    config = tomllib.loads(
        (root / "config" / "factory.toml").read_text(encoding="utf-8"))
    return config["blender"]["exe"]


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_working_copy(vault_dir: Path, work_dir: Path) -> dict:
    """A byte-identical COPY. The vault is never opened for writing.

    Every copied file is re-hashed at its destination and compared with
    the vault's own checksum manifest, so "byte-identical" is a measured
    claim rather than a property of ``shutil.copy2``.
    """
    vault_dir, work_dir = Path(vault_dir), Path(work_dir)
    source_dir = work_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(
        (vault_dir / "checksums.json").read_text(encoding="utf-8"))
    listed = manifest.get("files", {})

    copied, mismatched = [], []
    for relative in sorted(listed):
        src = vault_dir / relative
        if not src.is_file():
            continue
        dst = source_dir / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        got = sha256_file(dst)
        want = listed[relative].get("sha256")
        (copied if got == want else mismatched).append(
            {"path": relative, "sha256": got, "expected": want,
             "bytes": dst.stat().st_size})
    return {
        "what": "a working COPY of the approved vault; the vault itself "
                "is opened read-only and never written",
        "vault_dir": vault_dir.as_posix(),
        "work_source_dir": source_dir.as_posix(),
        "copied": copied,
        "mismatched": mismatched,
        "byte_identical": not mismatched and bool(copied),
    }


def run(vault_dir: Path | str, work_dir: Path | str, *,
        root: Path | None = None, timeout: int = 3600) -> dict:
    """Copy, then drive the pinned Blender over the copy."""
    root = REPO_ROOT if root is None else Path(root)
    vault_dir, work_dir = Path(vault_dir), Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    copy_report = make_working_copy(vault_dir, work_dir)
    if not copy_report["byte_identical"]:
        raise RuntimeError(
            f"the working copy is not byte-identical to the vault: "
            f"{copy_report['mismatched']}")

    job = {
        "audit_version": AUDIT_VERSION,
        "glb": (work_dir / "source" / "model.glb").as_posix(),
        "vault_glb": (vault_dir / "model.glb").as_posix(),
        "work_dir": work_dir.as_posix(),
        "render_px": RENDER_PX,
    }
    job_path = work_dir / "audit_job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

    started = time.time()
    proc = subprocess.run(
        [blender_exe(root), "--background", "--factory-startup",
         "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--",
         "--in-blender", "--job", str(job_path)],
        capture_output=True, text=True, timeout=timeout)
    out_path = work_dir / "raw_model_audit.json"
    if proc.returncode or not out_path.is_file():
        raise RuntimeError(
            f"the pre-rig audit failed (rc={proc.returncode}).\n"
            f"stdout tail:\n{proc.stdout[-2500:]}\n"
            f"stderr tail:\n{proc.stderr[-2500:]}")
    report = json.loads(out_path.read_text(encoding="utf-8"))
    report["copy"] = copy_report
    report["wall_seconds"] = round(time.time() - started, 1)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    return report


# =====================================================================
# Inside Blender
# =====================================================================


def _import(glb_path: str) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)


def _object_rows() -> list:
    import bpy

    rows = []
    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        row = {
            "name": obj.name,
            "type": obj.type,
            "parent": obj.parent.name if obj.parent else None,
            "location": [round(v, 6) for v in obj.location],
            "rotation_euler_deg": [round(math.degrees(v), 4)
                                   for v in obj.rotation_euler],
            "scale": [round(v, 6) for v in obj.scale],
            "dimensions": [round(v, 6) for v in obj.dimensions],
            "transform_is_identity": (
                all(abs(v) < 1e-6 for v in obj.location)
                and all(abs(v) < 1e-6 for v in obj.rotation_euler)
                and all(abs(v - 1.0) < 1e-6 for v in obj.scale)),
        }
        if obj.type == "MESH":
            mesh = obj.data
            row.update({
                "vertices": len(mesh.vertices),
                "edges": len(mesh.edges),
                "polygons": len(mesh.polygons),
                "triangles": sum(max(0, len(p.vertices) - 2)
                                 for p in mesh.polygons),
                "uv_layers": [uv.name for uv in mesh.uv_layers],
                "color_attributes": [c.name for c in mesh.color_attributes],
                "materials": [m.name if m else None
                              for m in mesh.materials],
                "shape_keys": ([k.name for k in mesh.shape_keys.key_blocks]
                               if mesh.shape_keys else []),
                "vertex_groups": [g.name for g in obj.vertex_groups],
                "modifiers": [(m.name, m.type) for m in obj.modifiers],
            })
        if obj.type == "ARMATURE":
            row["bones"] = [b.name for b in obj.data.bones]
        rows.append(row)
    return rows


def _mesh_diagnostics(obj, *, heavy: bool = True) -> dict:
    """Counts. Every expensive check runs on a THROWAWAY copy."""
    import bmesh

    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    loose_verts = sum(1 for v in bm.verts if not v.link_edges)
    loose_edges = sum(1 for e in bm.edges if not e.link_faces)
    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
    boundary_edges = sum(1 for e in bm.edges if e.is_boundary)
    non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)
    wire_edges = sum(1 for e in bm.edges if e.is_wire)

    areas = [f.calc_area() for f in bm.faces]
    degenerate = sum(1 for a in areas if a < 1e-12)
    tiny = sum(1 for a in areas if a < 1e-9)
    ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
    quads = sum(1 for f in bm.faces if len(f.verts) == 4)
    tris = sum(1 for f in bm.faces if len(f.verts) == 3)

    result = {
        "loose_vertices": loose_verts,
        "loose_edges": loose_edges,
        "wire_edges": wire_edges,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "non_manifold_vertices": non_manifold_verts,
        "degenerate_faces": degenerate,
        "near_degenerate_faces": tiny,
        "tris": tris, "quads": quads, "ngons": ngons,
        "total_area_m2": round(sum(areas), 6),
    }

    if heavy:
        # DOUBLES: counted on a copy, never welded here.
        started = time.time()
        probe = bm.copy()
        found = bmesh.ops.find_doubles(probe, verts=probe.verts[:],
                                       dist=1e-5)
        result["duplicate_vertices_within_1e-5m"] = len(found["targetmap"])
        probe.free()
        result["doubles_seconds"] = round(time.time() - started, 1)

        # NORMALS: recalculate on a copy and report the DIFFERENCE.
        started = time.time()
        probe = bm.copy()
        probe.faces.ensure_lookup_table()
        before = [tuple(round(c, 5) for c in f.normal) for f in probe.faces]
        bmesh.ops.recalc_face_normals(probe, faces=probe.faces[:])
        probe.faces.ensure_lookup_table()
        after = [tuple(round(c, 5) for c in f.normal) for f in probe.faces]
        flipped = sum(1 for a, b in zip(before, after) if a != b)
        result["faces_a_recalc_would_flip"] = flipped
        result["normals_consistent"] = flipped == 0
        probe.free()
        result["normals_seconds"] = round(time.time() - started, 1)

        # COMPONENTS: walk the shells and size them.
        started = time.time()
        seen = set()
        sizes = []
        for vert in bm.verts:
            if vert.index in seen:
                continue
            stack, size = [vert], 0
            seen.add(vert.index)
            while stack:
                current = stack.pop()
                size += 1
                for edge in current.link_edges:
                    other = edge.other_vert(current)
                    if other is not None and other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
            sizes.append(size)
        sizes.sort(reverse=True)
        result["component_count"] = len(sizes)
        result["component_sizes_top20"] = sizes[:20]
        result["components_over_1000_verts"] = sum(1 for s in sizes
                                                   if s > 1000)
        result["components_under_100_verts"] = sum(1 for s in sizes
                                                   if s < 100)
        result["vertices_in_largest_component"] = sizes[0] if sizes else 0
        result["components_seconds"] = round(time.time() - started, 1)

    bm.free()
    return result


def _world_bounds(objects) -> dict:
    from mathutils import Vector

    lo = Vector((float("inf"),) * 3)
    hi = Vector((float("-inf"),) * 3)
    for obj in objects:
        if obj.type != "MESH":
            continue
        for corner in obj.bound_box:
            world = obj.matrix_world @ Vector(corner)
            for axis in range(3):
                lo[axis] = min(lo[axis], world[axis])
                hi[axis] = max(hi[axis], world[axis])
    return {
        "min": [round(v, 6) for v in lo],
        "max": [round(v, 6) for v in hi],
        "size": [round(hi[a] - lo[a], 6) for a in range(3)],
        "height_z_m": round(hi[2] - lo[2], 6),
        "width_x_m": round(hi[0] - lo[0], 6),
        "depth_y_m": round(hi[1] - lo[1], 6),
        "centre_xy": [round((lo[0] + hi[0]) / 2.0, 6),
                      round((lo[1] + hi[1]) / 2.0, 6)],
        "lowest_z_m": round(lo[2], 6),
        "frame": "BLENDER world space, Z up, -Y forward, metres",
    }


def _symmetry(obj, bounds: dict, samples: int = 40000) -> dict:
    """Is the figure left/right symmetric about x=0?

    Measured by mirroring a sample of vertices and asking a KD-tree for
    the nearest real vertex. This is a POSE and BUILD question -- a
    generated mesh is never bit-symmetric, so the useful output is the
    distribution, not a boolean.
    """
    import mathutils

    mesh = obj.data
    count = len(mesh.vertices)
    if not count:
        return {"measured": False, "why": "no vertices"}

    step = max(1, count // samples)
    tree = mathutils.kdtree.KDTree(count)
    for index, vert in enumerate(mesh.vertices):
        tree.insert(obj.matrix_world @ vert.co, index)
    tree.balance()

    deltas = []
    for index in range(0, count, step):
        world = obj.matrix_world @ mesh.vertices[index].co
        mirrored = mathutils.Vector((-world.x, world.y, world.z))
        _, _, distance = tree.find(mirrored)
        deltas.append(distance)
    deltas.sort()
    take = lambda q: round(deltas[min(len(deltas) - 1,          # noqa: E731
                                      int(q * len(deltas)))], 6)
    return {
        "measured": True,
        "sampled_vertices": len(deltas),
        "mirror_plane": "x = 0",
        "median_m": take(0.5),
        "p90_m": take(0.9),
        "p99_m": take(0.99),
        "max_m": round(deltas[-1], 6),
        "note": "distance from each mirrored sample to the nearest real "
                "vertex. A generated mesh is never bit-symmetric; large "
                "p99 with a small median means a few asymmetric features "
                "(a draped robe, a tail) rather than a skewed pose.",
    }


def _slab_profile(obj, bounds: dict, slabs: int = 24) -> list:
    """Width and vertex mass per horizontal slab, feet to head.

    A cheap silhouette read that answers questions a single bbox cannot:
    where the arms are, whether the legs separate, and whether the hem
    of a robe flares.
    """
    from mathutils import Vector

    lo_z, hi_z = bounds["min"][2], bounds["max"][2]
    height = max(1e-9, hi_z - lo_z)
    rows = [{"z0": lo_z + height * i / slabs,
             "z1": lo_z + height * (i + 1) / slabs,
             "count": 0, "xmin": float("inf"), "xmax": float("-inf")}
            for i in range(slabs)]
    matrix = obj.matrix_world
    for vert in obj.data.vertices:
        world = matrix @ vert.co
        index = min(slabs - 1, int((world.z - lo_z) / height * slabs))
        row = rows[index]
        row["count"] += 1
        row["xmin"] = min(row["xmin"], world.x)
        row["xmax"] = max(row["xmax"], world.x)
    out = []
    for index, row in enumerate(rows):
        width = (row["xmax"] - row["xmin"]) if row["count"] else 0.0
        out.append({
            "slab": index,
            "z_from_feet_frac": round((index + 0.5) / slabs, 3),
            "z0_m": round(row["z0"], 4), "z1_m": round(row["z1"], 4),
            "vertices": row["count"],
            "width_x_m": round(width, 4),
        })
    return out


# ---------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------


def _setup_world():
    import bpy

    world = bpy.data.worlds.new("audit_world")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = \
        (0.05, 0.05, 0.06, 1.0)
    world.node_tree.nodes["Background"].inputs[1].default_value = 1.0


def _add_lights(bounds: dict):
    import bpy
    from mathutils import Vector

    centre = Vector(((bounds["min"][0] + bounds["max"][0]) / 2,
                     (bounds["min"][1] + bounds["max"][1]) / 2,
                     (bounds["min"][2] + bounds["max"][2]) / 2))
    height = max(1e-6, bounds["height_z_m"])
    rig = [("key", (-1.2, -1.6, 1.1), 900.0),
           ("fill", (1.6, -1.1, 0.2), 350.0),
           ("rim", (0.3, 1.7, 1.3), 600.0)]
    for name, offset, power in rig:
        data = bpy.data.lights.new(f"audit_{name}", type="AREA")
        data.energy = power * height * height
        data.size = height * 0.9
        obj = bpy.data.objects.new(f"audit_{name}", data)
        obj.location = centre + Vector(offset) * height
        direction = centre - obj.location
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(obj)


def _camera_for(bounds: dict, direction, *, focus_z=None, span=None,
                offset_x=0.0):
    """The ortho camera for one shot. Returns (matrix, extent, centre)."""
    from mathutils import Vector

    centre = Vector(((bounds["min"][0] + bounds["max"][0]) / 2,
                     (bounds["min"][1] + bounds["max"][1]) / 2,
                     (bounds["min"][2] + bounds["max"][2]) / 2))
    height = max(1e-6, bounds["height_z_m"])
    if focus_z is not None:
        centre.z = bounds["min"][2] + height * focus_z
    centre.x += offset_x
    extent = span * height if span else height * 1.08
    return centre, extent, height


def _render(out_path: Path, bounds: dict, direction, *, mode: str,
            px: int, focus_z=None, span=None, offset_x=0.0,
            wire_object=None):
    import bpy
    from mathutils import Vector

    scene = bpy.context.scene
    centre, extent, height = _camera_for(bounds, direction, focus_z=focus_z,
                                         span=span, offset_x=offset_x)

    camera_data = bpy.data.cameras.new("audit_cam")
    camera_data.type = "ORTHO"
    # ortho_scale sizes the LARGER pixel dimension -- a fact this project
    # has already paid to learn once.
    camera_data.ortho_scale = extent
    camera = bpy.data.objects.new("audit_cam", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    offset = Vector(direction).normalized() * (height * 4.0)
    camera.location = centre + offset
    camera.rotation_euler = (centre - camera.location).to_track_quat(
        "-Z", "Y").to_euler()

    scene.render.resolution_x = px
    scene.render.resolution_y = px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = str(Path(out_path).resolve())

    if mode == "wireframe":
        # matrix_world is derived lazily: without this the raster reads
        # the camera's IDENTITY matrix and silently draws a top-down
        # view. It looked like a projection bug and was a staleness bug.
        bpy.context.view_layer.update()
        # Blender headless cannot draw one; see _wireframe_raster.
        stats = _wireframe_raster(Path(out_path), wire_object,
                                  camera.matrix_world, extent, px)
        bpy.data.objects.remove(camera, do_unlink=True)
        return stats

    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 32
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(camera, do_unlink=True)
    return {"written": True}


def _wireframe_raster(out_path: Path, obj, cam_matrix, extent: float,
                      px: int) -> dict:
    """Draw the mesh's REAL edges, because Blender headless cannot.

    MEASURED, not assumed. All three of Blender's wireframe routes are
    unavailable in `--background`:

      Workbench `shading.type='WIREFRAME'` .. 0 lit pixels, every
                                              wireframe_color_type, with
                                              and without x-ray
      `bpy.ops.render.opengl` ............... RuntimeError, no OpenGL
                                              context in background mode
      Freestyle ............................. 0 lit pixels, and 4.2 s for
                                              960 triangles -- about two
                                              hours for this mesh

    So the edges are projected through the SAME orthographic camera the
    shaded panels use and rasterised here. This is not a substitute for
    a wireframe; it is the wireframe, drawn by a different pen.

    Edges are sampled at a fixed number of points rather than by a
    per-edge Bresenham walk: on a mesh this dense the average edge is
    one or two pixels long, so the sampling is exact in practice, and it
    keeps the whole thing vectorised.
    """
    import numpy as np

    mesh = obj.data
    count = len(mesh.vertices)
    if not count:
        return {"written": False, "why": "no vertices"}

    coords = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", coords)
    coords = coords.reshape(count, 3)

    model = np.array(obj.matrix_world, dtype=np.float64)
    world = coords @ model[:3, :3].T + model[:3, 3]

    view = np.array(cam_matrix.inverted(), dtype=np.float64)
    camera = world @ view[:3, :3].T + view[:3, 3]

    half = extent / 2.0
    sx = (camera[:, 0] / half * 0.5 + 0.5) * px
    sy = (1.0 - (camera[:, 1] / half * 0.5 + 0.5)) * px

    edge_count = len(mesh.edges)
    pairs = np.empty(edge_count * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    pairs = pairs.reshape(edge_count, 2)

    canvas = np.zeros((px, px), dtype=np.uint16)
    steps = 6
    t = np.linspace(0.0, 1.0, steps, dtype=np.float64)
    drawn = 0
    for start in range(0, edge_count, 250_000):
        block = pairs[start:start + 250_000]
        x0, y0 = sx[block[:, 0]], sy[block[:, 0]]
        x1, y1 = sx[block[:, 1]], sy[block[:, 1]]
        xs = (x0[:, None] + t[None, :] * (x1 - x0)[:, None]).ravel()
        ys = (y0[:, None] + t[None, :] * (y1 - y0)[:, None]).ravel()
        xi = np.rint(xs).astype(np.int64)
        yi = np.rint(ys).astype(np.int64)
        keep = (xi >= 0) & (xi < px) & (yi >= 0) & (yi < px)
        xi, yi = xi[keep], yi[keep]
        np.add.at(canvas, (yi, xi), 1)
        drawn += int(keep.sum())

    # Density -> ink. A dense mesh saturates instantly, so the mapping is
    # deliberately compressive: what matters is WHERE there is geometry
    # and where the loops run, not how many edges stacked in one pixel.
    ink = np.zeros((px, px), dtype=np.uint8)
    hit = canvas > 0
    ink[hit] = np.clip(70 + 40 * np.log1p(canvas[hit]), 0, 255).astype(
        np.uint8)
    image = np.dstack([ink, ink, np.clip(ink.astype(np.int16) + 12, 0,
                                         255).astype(np.uint8)])
    image[~hit] = (10, 10, 12)

    sys.path.insert(0, str(REPO_ROOT))
    from factory.rc1 import pngio
    pngio.write_png(out_path, image)
    return {"written": True, "edges": edge_count, "samples_plotted": drawn,
            "coverage_fraction": round(float(hit.mean()), 5)}


def _contact_sheet(panels: list, out_path: Path, header: list) -> dict:
    """Compose the shots into one sheet, with the numbers on it."""
    import numpy as np

    sys.path.insert(0, str(REPO_ROOT))
    from factory.rc1 import pngio

    tiles = [(name, pngio.read_png(path)) for name, path in panels
             if Path(path).is_file()]
    if not tiles:
        return {"written": False, "why": "no panels rendered"}

    cols = 5
    rows = (len(tiles) + cols - 1) // cols
    th, tw = tiles[0][1].shape[0], tiles[0][1].shape[1]
    label_h = 26
    head_h = 20 * (len(header) + 1)
    sheet = np.zeros((head_h + rows * (th + label_h), cols * tw, 3),
                     dtype=np.uint8)
    sheet[:] = 16

    for index, (name, image) in enumerate(tiles):
        r, c = divmod(index, cols)
        top = head_h + r * (th + label_h) + label_h
        left = c * tw
        rgb = image[:, :, :3] if image.ndim == 3 and image.shape[2] >= 3 \
            else np.dstack([image] * 3)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        sheet[top:top + th, left:left + tw] = rgb

    sys.path.insert(0, str(REPO_ROOT / "blender_scripts" / "authoring"))
    import afgen_candidate_render as AR          # the frozen glyph set

    for index, line in enumerate(header):
        AR._draw_text(sheet, 8, 6 + index * 20, line, (210, 210, 215))
    for index, (name, _) in enumerate(tiles):
        r, c = divmod(index, cols)
        AR._draw_text(sheet, c * tw + 8,
                      head_h + r * (th + label_h) + 6,
                      name, (255, 210, 90))

    pngio.write_png(out_path, sheet)
    return {"written": True, "path": Path(out_path).as_posix(),
            "panels": [n for n, _ in tiles],
            "sha256": sha256_file(Path(out_path))}


# ---------------------------------------------------------------------
# The in-Blender entry point
# ---------------------------------------------------------------------


def _in_blender(job_path: Path) -> None:
    import bpy

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    work_dir = Path(job["work_dir"])
    renders = work_dir / "renders"
    renders.mkdir(parents=True, exist_ok=True)

    started = time.time()
    _import(job["glb"])
    import_seconds = round(time.time() - started, 1)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]

    images = []
    for image in bpy.data.images:
        if image.name == "Render Result":
            continue
        images.append({
            "name": image.name,
            "size": list(image.size),
            "channels": image.channels,
            "colorspace": image.colorspace_settings.name,
            "source": image.source,
            "packed": bool(image.packed_file),
        })

    materials = []
    for material in bpy.data.materials:
        entry = {"name": material.name, "use_nodes": material.use_nodes,
                 "blend_method": getattr(material, "blend_method", None),
                 "image_nodes": []}
        if material.use_nodes:
            for node in material.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image:
                    entry["image_nodes"].append(
                        {"image": node.image.name,
                         "size": list(node.image.size)})
        materials.append(entry)

    bounds = _world_bounds(meshes)
    objects = _object_rows()

    diagnostics = {}
    for obj in meshes:
        diagnostics[obj.name] = _mesh_diagnostics(obj)

    biggest = max(meshes, key=lambda o: len(o.data.vertices)) if meshes \
        else None
    symmetry = _symmetry(biggest, bounds) if biggest else {"measured": False}
    profile = _slab_profile(biggest, bounds) if biggest else []

    # --- renders ---------------------------------------------------
    _setup_world()
    _add_lights(bounds)
    panels = []
    wire_stats = {}
    for name, direction, mode in SHOTS:
        path = renders / f"{name}.png"
        _render(path, bounds, direction, mode=mode, px=job["render_px"])
        panels.append((name, path))
    for name, focus, span, offset in CLOSEUPS:
        path = renders / f"{name}.png"
        _render(path, bounds, (0.0, -1.0, 0.0), mode="textured",
                px=job["render_px"], focus_z=focus, span=span,
                offset_x=offset)
        panels.append((name, path))
    for name, direction, focus, span, offset in WIRE_SHOTS:
        path = renders / f"{name}.png"
        wire_stats[name] = _render(
            path, bounds, direction, mode="wireframe", px=job["render_px"],
            focus_z=focus, span=span, offset_x=offset, wire_object=biggest)
        panels.append((name, path))

    total_tris = sum(r.get("triangles", 0) for r in objects
                     if r["type"] == "MESH")
    total_verts = sum(r.get("vertices", 0) for r in objects
                      if r["type"] == "MESH")

    header = [
        f"LB-VR1 PRE-RIG AUDIT - {AUDIT_VERSION}",
        f"MESHY TASK 01a051c4  VISUAL_PASS BY GARY  30 CREDITS",
        f"{len(meshes)} MESH OBJECT(S)  {total_verts:,} VERTS  "
        f"{total_tris:,} TRIS  {len(materials)} MATERIAL(S)",
        f"HEIGHT {bounds['height_z_m']:.4f} M   ARMATURE "
        f"{'YES' if armatures else 'NO'}   NOTHING WAS MODIFIED",
        "RAW MESHY MASTER. NO RETOPO, NO REMESH, NO DECIMATION, "
        "NO RIG. GARY IS THE VISUAL GATE.",
    ]
    sheet = _contact_sheet(panels, work_dir / "prerig_contact_sheet.png",
                           header)

    blend_path = work_dir / "lord-beeruz-0.1.0-meshy-master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path.resolve()),
                                compress=False)

    report = {
        "audit_version": AUDIT_VERSION,
        "what": "the approved raw Meshy master, measured and rendered. "
                "NOTHING was modified.",
        "blender_version": bpy.app.version_string,
        "import_seconds": import_seconds,
        "source_glb": job["glb"],
        "vault_glb": job["vault_glb"],
        "blend_file": blend_path.as_posix(),
        "counts": {
            "objects": len(bpy.data.objects),
            "mesh_objects": len(meshes),
            "armatures": len(armatures),
            "materials": len(materials),
            "images": len(images),
            "vertices": total_verts,
            "triangles": total_tris,
        },
        "objects": objects,
        "materials": materials,
        "images": images,
        "bounds": bounds,
        "diagnostics": diagnostics,
        "symmetry": symmetry,
        "slab_profile": profile,
        "renders": [{"name": n, "path": Path(p).as_posix()}
                    for n, p in panels],
        "wireframe": {
            "why_rasterised_here": (
                "Blender headless cannot draw a wireframe. MEASURED: "
                "Workbench WIREFRAME shading renders 0 lit pixels for "
                "every wireframe_color_type with and without x-ray; "
                "bpy.ops.render.opengl raises 'no opengl context' in "
                "background mode; Freestyle renders 0 lit pixels and "
                "took 4.2 s for 960 triangles, which extrapolates to "
                "about two hours for this mesh. The real edges are "
                "projected through the same ortho camera and rasterised "
                "in numpy instead."),
            "stats": wire_stats,
        },
        "contact_sheet": sheet,
        "approves": "NOTHING. A measured mesh is not an approved rig.",
    }
    (work_dir / "raw_model_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    # Blender swallows everything before "--"; a plain python run has no
    # separator and its own arguments start at index 1.
    if argv is None:
        argv = (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv
                else sys.argv[1:])
    parser = argparse.ArgumentParser(prog="beeruz_prerig_audit")
    parser.add_argument("--in-blender", action="store_true")
    parser.add_argument("--job")
    parser.add_argument("--vault")
    parser.add_argument("--work")
    args = parser.parse_args(argv)

    if args.in_blender:
        _in_blender(Path(args.job))
        return 0
    report = run(args.vault, args.work)
    print(json.dumps({"blend": report["blend_file"],
                      "sheet": report["contact_sheet"].get("path"),
                      "counts": report["counts"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
