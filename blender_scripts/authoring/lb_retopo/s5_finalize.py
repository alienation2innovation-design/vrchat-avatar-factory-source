"""S5 -- production transforms, cleanup, and the delivered .blend.

Four jobs, in an order that matters:

  1. drop the master. It has been in the file since the bake because the
     bake needed it in the same scene; it is 1.96 M triangles of
     somebody else's asset and it does not ship.
  2. clean up: n-gons triangulated (quads kept as quads), coincident
     vertices welded, normals recalculated outward, and creases marked
     SHARP by angle so the lip line and the eye-socket rim survive
     smooth shading instead of smearing into spikes.
  3. normalise. Feet to Z = 0, the figure centred over the origin in X
     and over the FEET in Y -- not over the bounding box, which on this
     character is dragged 15 mm backwards by a metre of tail.
  4. apply transforms, except the eyeballs': their origins are left AT
     the centres of rotation, which is exactly where a rigger wants an
     eye bone.

Height is not touched. The approved figure is 1.9019 m and there is no
measured reason to change it.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_retopo import common  # noqa: E402

DELIVERABLE = "lord-beeruz-0.2.0-pc-retopo.blend"
SHARP_ANGLE_DEG = 45.0


def cleanup(obj, sharp_angle_deg=SHARP_ANGLE_DEG):
    bm = bmesh.new()
    bm.from_mesh(obj.data)

    before = {
        "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
        "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
        "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
    }
    doubles = len(bmesh.ops.find_doubles(bm, verts=bm.verts[:],
                                         dist=1e-5)["targetmap"])
    if doubles:
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)

    ngons = [f for f in bm.faces if len(f.verts) > 4]
    if ngons:
        bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY",
                              ngon_method="BEAUTY")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])

    threshold = np.radians(sharp_angle_deg)
    sharp = 0
    for edge in bm.edges:
        edge.smooth = True
        if len(edge.link_faces) == 2:
            angle = edge.calc_face_angle(0.0)
            if angle > threshold:
                edge.smooth = False
                sharp += 1
    for face in bm.faces:
        face.smooth = True

    after = {
        "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
        "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
        "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
    }
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return {"before": before, "after": after, "welded": doubles,
            "sharp_edges": sharp, "sharp_angle_deg": sharp_angle_deg}


def ankle_axis_xy(obj, names=("foot_left", "foot_right"), top_fraction=0.25):
    """The XY the figure actually stands on: the ankle line.

    The centroid of the whole foot region is dragged forward by the
    toes -- about 40 mm on this character -- so an origin taken from it
    puts the avatar's root in front of its own ankles. The top quarter
    of the foot region is the ankle, and that is where a standing figure
    balances.
    """
    region = common.get_int_attribute(obj, "lb_region")
    if region is None:
        return None, {}
    points = common.verts_array(obj)
    ids = [common.REGION_ID[n] for n in names]
    sel = np.isin(region, ids)
    if not sel.any():
        return None, {}
    feet = points[sel]
    lo, hi = float(feet[:, 2].min()), float(feet[:, 2].max())
    cut = hi - (hi - lo) * top_fraction
    ankle = feet[feet[:, 2] >= cut]
    if len(ankle) < 8:
        ankle = feet
    return ankle[:, :2].mean(axis=0), {
        "foot_vertices": int(sel.sum()),
        "ankle_vertices": int(len(ankle)),
        "foot_centroid_xy": [round(float(v), 6)
                             for v in feet[:, :2].mean(axis=0)],
        "ankle_centroid_xy": [round(float(v), 6)
                              for v in ankle[:, :2].mean(axis=0)],
        "toe_pull_mm": round(float(np.linalg.norm(
            feet[:, :2].mean(axis=0) - ankle[:, :2].mean(axis=0))) * 1000, 3),
    }


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    common.open_stage(out_dir / "stages" / "r4_textured.blend")
    report = {"stage": "s5_finalize"}

    dropped = []
    for name in (common.SOURCE_OBJECT, common.PROXY_OBJECT):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)
            dropped.append(name)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    report["dropped_objects"] = dropped

    order = [common.SHELL_OBJECT, common.EYE_L_OBJECT, common.EYE_R_OBJECT,
             common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT,
             common.TONGUE_OBJECT]
    objects = [bpy.data.objects[n] for n in order if n in bpy.data.objects]
    shell = bpy.data.objects[common.SHELL_OBJECT]

    report["cleanup"] = {obj.name: cleanup(obj) for obj in objects}

    # --- normalisation --------------------------------------------------
    before_bounds = common.world_bounds(objects)
    feet, feet_detail = ankle_axis_xy(shell)
    if feet is None:
        feet = np.array(before_bounds["centre_xy"])
    offset = Vector((float(feet[0]), float(feet[1]),
                     float(before_bounds["min"][2])))
    for obj in objects:
        obj.location = obj.location - offset

    bpy.context.view_layer.update()
    for obj in objects:
        common.activate(obj)
        keep_location = obj.name in (common.EYE_L_OBJECT,
                                     common.EYE_R_OBJECT)
        bpy.ops.object.transform_apply(location=not keep_location,
                                       rotation=True, scale=True)

    bpy.context.view_layer.update()
    after_bounds = common.world_bounds(objects)
    report["normalisation"] = {
        "offset_applied_m": [round(float(v), 6) for v in offset],
        "origin_rule": "X and Y from the ANKLE line of the two foot "
                       "regions, Z from the lowest point. Not the "
                       "bounding-box centre, which a metre of tail drags "
                       "backwards, and not the whole-foot centroid, "
                       "which the toes drag forwards.",
        "feet": feet_detail,
        "bounds_before": before_bounds,
        "bounds_after": after_bounds,
        "feet_at_z0": abs(after_bounds["min"][2]) < 1e-6,
        "height_unchanged_mm": round(
            abs(after_bounds["height_z_m"]
                - before_bounds["height_z_m"]) * 1000, 6),
        "eye_origins_kept": [common.EYE_L_OBJECT, common.EYE_R_OBJECT],
        "eye_origins": {
            name: [round(float(v), 6)
                   for v in bpy.data.objects[name].location]
            for name in (common.EYE_L_OBJECT, common.EYE_R_OBJECT)
            if name in bpy.data.objects},
    }

    report["objects"] = {}
    for obj in objects:
        report["objects"][obj.name] = {
            "triangles": common.triangle_count(obj),
            "vertices": len(obj.data.vertices),
            "faces": len(obj.data.polygons),
            "materials": [m.name for m in obj.data.materials if m],
            "uv_layers": [uv.name for uv in obj.data.uv_layers],
            "location": [round(float(v), 6) for v in obj.location],
            "rotation_deg": [round(float(np.degrees(v)), 6)
                             for v in obj.rotation_euler],
            "scale": [round(float(v), 6) for v in obj.scale],
        }
    report["totals"] = {
        "objects": len(objects),
        "triangles": sum(r["triangles"] for r in report["objects"].values()),
        "vertices": sum(r["vertices"] for r in report["objects"].values()),
        "materials": sorted({m for r in report["objects"].values()
                             for m in r["materials"]}),
    }

    blend = out_dir / DELIVERABLE
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "s5_finalize.json", report)
    common.announce({"stage": "s5_finalize", "ok": True,
                     "blend": blend.as_posix(),
                     "triangles": report["totals"]["triangles"],
                     "feet_at_z0": report["normalisation"]["feet_at_z0"]})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
