"""S10 -- the three questions standing between LB-PC1 and its freeze.

STRUCTURE. What the delivered file actually contains: object names, the
mesh datablock behind each one, materials, and any place where a name
says one thing and the data says another.

THE EYE ARTEFACT. The eyeball's outer band shows bake artefacts in a
55 mm-wide close-up. The honest severity measure is not an opinion about
a render: it is what fraction of the eyeball a viewer can actually SEE
-- the cap inside the aperture rim -- whose texels came from the
hole-fill rather than from a real bake hit. The polar UV map makes that
cheap to ask, because distance from the island centre IS the polar angle
from the eye's forward axis.

LEAF READABILITY. Whether the cannabis leaves read as well on the
retopology as on the master is a resolution question, so it is measured
as one: matched crops through the same camera, mean gradient magnitude
inside the subject, and the difference from the master. A retopology
that is BLURRIER has lost readability; one that is sharper has gained
aliasing, which is a different fault and needs saying differently.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import boards, common  # noqa: E402

#: (name, direction, focus fraction, span, x offset) -- leaf-dense crops.
LEAF_VIEWS = (
    ("leaf_front_thigh", (0.0, -1.0, 0.0), 0.34, 0.20, 0.0),
    ("leaf_tabard", (0.0, -1.0, 0.0), 0.46, 0.16, 0.0),
    ("leaf_vest", (-0.4, -0.92, 0.0), 0.66, 0.16, 0.0),
)

EYE_VIEWS = (
    ("eyeball_only_left", (0.0, -1.0, 0.0), 0.8485, 0.052, 0.0555),
    ("eyeball_only_right", (0.0, -1.0, 0.0), 0.8485, 0.052, -0.0568),
)


def structure(objects):
    rows = []
    for obj in objects:
        mesh = obj.data
        rows.append({
            "object": obj.name,
            "mesh_datablock": mesh.name,
            "name_matches_datablock": obj.name == mesh.name,
            "type": obj.type,
            "parent": obj.parent.name if obj.parent else None,
            "users_of_mesh": mesh.users,
            "materials": [m.name if m else None for m in mesh.materials],
            "uv_layers": [uv.name for uv in mesh.uv_layers],
            "attributes": sorted(a.name for a in mesh.attributes),
            "vertices": len(mesh.vertices),
            "triangles": common.triangle_count(obj),
            "modifiers": [(m.name, m.type) for m in obj.modifiers],
            "shape_keys": ([k.name for k in mesh.shape_keys.key_blocks]
                           if mesh.shape_keys else []),
            "vertex_groups": [g.name for g in obj.vertex_groups],
            "custom_properties": {k: obj[k] for k in obj.keys()
                                  if not k.startswith("_")},
        })
    return rows


def load_mask(path):
    image = bpy.data.images.load(str(Path(path).resolve()),
                                 check_existing=False)
    width, height = image.size
    buf = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(buf)
    array = buf.reshape(height, width, image.channels)[:, :, 0] > 0.5
    bpy.data.images.remove(image)
    return array


def eye_cap_coverage(obj, box, mask, rim_polar_deg, front_share=0.85):
    """How much of the VISIBLE eyeball was actually baked.

    The polar map puts distance-from-island-centre in one-to-one
    correspondence with polar angle from the forward axis, so the cap
    inside the aperture rim is just a disc in UV and no geometry work is
    needed to isolate it.
    """
    mesh = obj.data
    layer = mesh.uv_layers.active
    n_loops = len(mesh.loops)
    uv = np.empty(n_loops * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(n_loops, 2)

    u0, v0, u1, v1 = box
    cu, cv = (u0 + u1) / 2.0, (v0 + v1) / 2.0
    hu, hv = (u1 - u0) / 2.0, (v1 - v0) / 2.0

    height, width = mask.shape
    rim_radius = front_share * (rim_polar_deg / 90.0)

    cap_total = cap_hit = 0
    whole_total = whole_hit = 0
    for poly in mesh.polygons:
        loops = range(poly.loop_start, poly.loop_start + poly.loop_total)
        centre = uv[list(loops)].mean(axis=0)
        radius = float(np.hypot((centre[0] - cu) / hu, (centre[1] - cv) / hv))
        px = int(np.clip(centre[0] * width, 0, width - 1))
        py = int(np.clip(centre[1] * height, 0, height - 1))
        hit = bool(mask[py, px])
        whole_total += 1
        whole_hit += hit
        if radius <= rim_radius:
            cap_total += 1
            cap_hit += hit
    return {
        "rim_polar_deg": rim_polar_deg,
        "cap_uv_radius": round(rim_radius, 4),
        "visible_cap_faces": cap_total,
        "visible_cap_baked": cap_hit,
        "visible_cap_filled_pct": round(
            (cap_total - cap_hit) / max(cap_total, 1) * 100, 3),
        "whole_sphere_faces": whole_total,
        "whole_sphere_filled_pct": round(
            (whole_total - whole_hit) / max(whole_total, 1) * 100, 3),
    }


def gradient_energy(rgb, alpha=None):
    """Mean absolute gradient inside the subject -- a sharpness read."""
    grey = rgb[:, :, :3].mean(axis=2)
    dy = np.abs(np.diff(grey, axis=0))[:, :-1]
    dx = np.abs(np.diff(grey, axis=1))[:-1, :]
    magnitude = dx + dy
    if alpha is not None:
        keep = alpha[:-1, :-1] > 0.5
        if keep.sum() < 16:
            return None, 0
        return float(magnitude[keep].mean()), int(keep.sum())
    return float(magnitude.mean()), magnitude.size


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()
    review = out_dir / "review"
    px = int(job.get("px", 1400))

    s2 = json.loads((out_dir / "s2_face.json").read_text(encoding="utf-8"))
    s4 = json.loads((out_dir / "s4_uvbake.json").read_text(encoding="utf-8"))
    report = {"stage": "s10_review"}

    # ---------------------------------------------------------------
    # 1. structure of the delivered file
    # ---------------------------------------------------------------
    common.open_stage(out_dir / "lord-beeruz-0.2.0-pc-retopo.blend")
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    meshes.sort(key=lambda o: o.name)
    report["structure"] = {
        "objects_in_file": sorted(o.name for o in bpy.data.objects),
        "non_mesh_objects": sorted(o.name for o in bpy.data.objects
                                   if o.type != "MESH"),
        "armatures": sorted(a.name for a in bpy.data.armatures),
        "mesh_datablocks": sorted(m.name for m in bpy.data.meshes),
        "materials": sorted(m.name for m in bpy.data.materials),
        "images": sorted(i.name for i in bpy.data.images if i.name != "Render Result"),
        "rows": structure(meshes),
    }
    mismatched = [r["object"] for r in report["structure"]["rows"]
                  if not r["name_matches_datablock"]]
    report["structure"]["object_names_not_matching_mesh_datablock"] = mismatched

    # ---------------------------------------------------------------
    # 2. the eye artefact, measured
    # ---------------------------------------------------------------
    from blender_scripts.authoring.lb_retopo.s4_uvbake import EYE_BOXES
    mask_path = s4["hit_masks"]["images"]["4096"]
    mask = load_mask(mask_path)
    eyes = {}
    for name, side in ((common.EYE_L_OBJECT, "left"),
                       (common.EYE_R_OBJECT, "right")):
        obj = bpy.data.objects[name]
        rim = float(s2[f"eye_{side}"]["rim_polar_angle_deg"])
        eyes[name] = eye_cap_coverage(obj, EYE_BOXES[name], mask, rim)
    report["eye_bake_coverage"] = {
        "hit_mask": mask_path,
        "what": "share of eyeball faces whose texels the bake never "
                "reached, so their colour comes from the hole-fill "
                "growing in from baked neighbours",
        "eyes": eyes,
    }

    # ---------------------------------------------------------------
    # 3. renders: master, delivered, and the packed variant
    # ---------------------------------------------------------------
    names = [common.SHELL_OBJECT, common.EYE_L_OBJECT, common.EYE_R_OBJECT,
             common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT,
             common.TONGUE_OBJECT]
    offset = [float(v) for v in str(job["offset"]).split(",")]
    variant_blend = out_dir / "stages" / str(job.get(
        "variant_blend", "r4_textured_prev.blend"))

    master = common.open_master()
    bounds = common.world_bounds([master])
    common.setup_world()
    common.add_lights(bounds)

    delivered = boards.append_objects(
        out_dir / "lord-beeruz-0.2.0-pc-retopo.blend", names)
    boards.unnormalise(delivered, offset)
    packed = boards.append_objects(variant_blend, names) \
        if variant_blend.is_file() else []
    bpy.context.view_layer.update()
    for obj in delivered + packed:
        if obj.type == "MESH":
            for poly in obj.data.polygons:
                poly.use_smooth = True

    groups = {"master": [master], "retopo_delivered": delivered}
    if packed:
        groups["retopo_previous_uv"] = packed

    sharpness = {}
    panels = {}
    for view, direction, focus, span, offset_x in LEAF_VIEWS + EYE_VIEWS:
        cam, _ = common.make_camera(bounds, direction, focus_z=focus,
                                    span=span, offset_x=offset_x,
                                    name=f"cam_{view}")
        images = {}
        for label, group in groups.items():
            for other, members in groups.items():
                boards.set_visible(members, other == label)
                if other == "master":
                    master.hide_render = other != label
            path = common.render_to(review / f"{view}__{label}.png", cam,
                                    px=px, transparent=True, exposure=-1.0)
            images[label] = boards.load_png(path)
            panels.setdefault(view, {})[label] = path
        row = {}
        for label, image in images.items():
            energy, pixels = gradient_energy(image, image[:, :, 3])
            row[label] = {"mean_gradient": round(energy, 6) if energy else None,
                          "subject_pixels": pixels}
        base = row.get("master", {}).get("mean_gradient")
        for label, entry in row.items():
            if base and entry["mean_gradient"]:
                entry["ratio_to_master"] = round(
                    entry["mean_gradient"] / base, 4)
        sharpness[view] = row
        bpy.data.objects.remove(cam, do_unlink=True)
        master.hide_render = False
    report["sharpness"] = {
        "what": "mean absolute image gradient inside the subject's alpha, "
                "through one camera and one exposure. Ratio < 1 means the "
                "retopology is softer than the master; > 1 means it is "
                "carrying more high-frequency contrast, which is "
                "aliasing rather than detail.",
        "views": sharpness,
    }

    # side-by-side panels
    sheets = {}
    for view, files in panels.items():
        tiles = [boards.load_png(files[k])[:, :, :3]
                 for k in ("master", "retopo_delivered", "retopo_previous_uv")
                 if k in files]
        sheet = boards.grid(tiles, columns=len(tiles))
        sheets[view] = boards.save_png(review / f"compare_{view}.png", sheet)
    report["panels"] = panels
    report["comparison_sheets"] = sheets
    report["legend"] = ("left = APPROVED MESHY MASTER, middle = PC RETOPO "
                        "as delivered, right = PC RETOPO with the packed "
                        "UV variant")

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "s10_review.json", report)
    common.announce({"stage": "s10_review", "ok": True,
                     "name_mismatches": mismatched,
                     "eye_cap_filled_pct": {
                         k: v["visible_cap_filled_pct"]
                         for k, v in eyes.items()},
                     "sheets": sheets})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
