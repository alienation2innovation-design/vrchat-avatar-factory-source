"""Q6 -- can Lord Zyvrax reach Quest `Good` without losing his face?

Good, from the SDK's own stat levels, wants all three at once:

    polyCount        <= 10,000     (we ship 14,550)
    skinnedMeshCount <= 1          (we ship 2)
    materialCount    <= 1          (we ship 2)

The two merges are mechanical. The triangles are not: with the eyes,
teeth and tongue protected at 1,800, a 10,000 budget leaves the body
~8,200 -- another 36% off the already-reduced 12,750, and 14% of the
original 56,714.

So this stage BUILDS the candidate and measures it. It does not decide
whether to ship it. That is what the parity board is for, and if the
face does not survive, `medium` remains the answer and the board is the
evidence for saying so.

THE ATLAS. Merging to one material means the mouth's two flat colours
must live in the body atlas. Rather than guess at free space, the UV
coverage of the body is rasterised and genuinely unused pixels are
found; the mouth is remapped onto those. If there is no room, the
stage says so instead of overwriting something visible.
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
from mathutils.bvhtree import BVHTree  # noqa: E402
from mathutils.geometry import barycentric_transform  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402
from blender_scripts.authoring.lb_quest.q1_reduce import (  # noqa: E402
    _decimate_to,
    _rebuild_keys,
    _snapshot,
)

GOOD_OBJECT = "Zyvrax_Avatar"
GOOD_MATERIAL = "LB_Zyvrax_Quest_Good"

#: The Good atlas is its OWN file. The Medium build shares
#: `lb_zyvrax_base_color_quest.png`, and that artifact is live on
#: VRChat -- patching it in place would change what is already shipped.
GOOD_ATLAS = "lb_zyvrax_base_color_good.png"

#: Where in the body atlas the mouth colours may be written. Searched
#: for, never assumed.
PATCH = 8


def _uv_coverage(objects, size: int):
    """Which atlas pixels the body actually uses.

    Conservative: a pixel is marked used if any UV triangle's bounding
    box touches it. Overestimating what is used is safe -- it only
    makes the search for free space stricter.
    """
    used = bytearray(size * size)
    for obj in objects:
        mesh = obj.data
        uv = mesh.uv_layers.active
        if uv is None:
            continue
        mesh.calc_loop_triangles()
        for tri in mesh.loop_triangles:
            us, vs = [], []
            for loop in tri.loops:
                coord = uv.data[loop].uv
                us.append(coord[0])
                vs.append(coord[1])
            x0 = max(0, min(size - 1, int(min(us) * size) - 1))
            x1 = max(0, min(size - 1, int(max(us) * size) + 1))
            y0 = max(0, min(size - 1, int(min(vs) * size) - 1))
            y1 = max(0, min(size - 1, int(max(vs) * size) + 1))
            for y in range(y0, y1 + 1):
                row = y * size
                for x in range(x0, x1 + 1):
                    used[row + x] = 1
    return used


def _find_free_block(used, size: int, taken) -> tuple | None:
    """A PATCH-sized square of atlas nobody is sampling."""
    step = PATCH
    for y in range(0, size - step, step):
        for x in range(0, size - step, step):
            if (x, y) in taken:
                continue
            clear = True
            for yy in range(y, y + step):
                row = yy * size
                for xx in range(x, x + step):
                    if used[row + xx]:
                        clear = False
                        break
                if not clear:
                    break
            if clear:
                return (x, y)
    return None


def _paint(image, size: int, block, colour) -> None:
    pixels = list(image.pixels)
    x0, y0 = block
    for yy in range(y0, y0 + PATCH):
        for xx in range(x0, x0 + PATCH):
            i = (yy * size + xx) * 4
            pixels[i] = colour[0]
            pixels[i + 1] = colour[1]
            pixels[i + 2] = colour[2]
            pixels[i + 3] = 1.0
    image.pixels = pixels


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    source = Path(job.get("source_blend", out_dir / "q3_textures.blend"))
    if not source.is_file():
        raise SystemExit(f"q3 output missing: {source}")
    common.guard_output(out_dir / "q6_good.blend")

    tier = common.budget("good")
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    body = bpy.data.objects[common.BODY_OBJECT]
    mouth = bpy.data.objects[common.MOUTH_OBJECT]

    # --- the triangle budget, with the mouth counted in -------------
    mouth_triangles = common.triangle_count(mouth)
    allowance = int(tier["triangles"] * common.TRIANGLE_SAFETY)
    body_target = allowance - mouth_triangles
    before = common.triangle_count(body)

    report = {
        "stage": "q6_good",
        "target_tier": "good",
        "target_budget": tier,
        "triangle_allowance": allowance,
        "mouth_triangles": mouth_triangles,
        "body_before": before,
        "body_target": body_target,
    }

    # The eyes are already inside the body mesh from q2, so the whole
    # reduction lands on one object.
    #
    # WHICH IS THE DEFECT. Everything `q1_reduce` deliberately kept --
    # the eyeballs it would not touch because "reducing them buys
    # almost nothing and costs the features a face is read by", and
    # the digits it now protects -- lost another 35% here, at the Good
    # tier only, because this pass ran with no protection at all. The
    # eyeballs are the reason Gary's eyes read as faceted on Quest and
    # not on PC. The same group is rebuilt and applied here.
    protect_bones = common.protect_bone_names()
    report["protect_region_before"] = {
        "all": common.measure_region(body, protect_bones),
        "digits": common.measure_region(
            body, common.digit_bone_names()),
        "eyes": common.measure_region(body, common.eye_bone_names()),
    }
    snap = _snapshot(body)
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    body.shape_key_clear()
    crotch = common.crotch_vertices(body)
    report["crotch_vertices"] = len(crotch)
    report["protect_group"] = common.build_protect_group(
        body, protect_bones, extra_indices=crotch)
    report["decimation"] = _decimate_to(
        body, body_target, protect_group=common.PROTECT_GROUP)
    common.strip_protect_group(body)
    report["shape_keys"] = _rebuild_keys(body, snap)
    report["protect_region_after"] = {
        "all": common.measure_region(body, protect_bones),
        "digits": common.measure_region(
            body, common.digit_bone_names()),
        "eyes": common.measure_region(body, common.eye_bone_names()),
    }
    report["body_after"] = common.triangle_count(body)

    # --- one material, if the atlas has room ------------------------
    body_material = body.data.materials[0]
    image = None
    for node in body_material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None \
                and "base_color" in node.image.name.lower():
            image = node.image
    if image is None:
        raise SystemExit("the body material has no base colour image")

    size = image.size[0]
    used = _uv_coverage([body], size)
    free = sum(1 for v in used if not v)
    report["atlas"] = {"size": size,
                       "free_pixels": free,
                       "free_fraction": round(free / (size * size), 4)}

    mouth_material = mouth.data.materials[0]
    colours = {}
    for node in mouth_material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            mouth_image = node.image
            w = mouth_image.size[0]
            px = list(mouth_image.pixels)

            def sample(fx, fy):
                x = int(fx * w)
                y = int(fy * w)
                i = (y * w + x) * 4
                return px[i], px[i + 1], px[i + 2]

            colours["teeth"] = sample(0.25, 0.5)
            colours["tongue"] = sample(0.75, 0.5)

    if not colours:
        raise SystemExit("the mouth material has no atlas to sample")

    taken = set()
    blocks = {}
    for name, colour in colours.items():
        block = _find_free_block(used, size, taken)
        if block is None:
            raise SystemExit(
                "no unused atlas region for the mouth colours; "
                "merging to one material would overwrite visible "
                "texture")
        taken.add(block)
        blocks[name] = block
        _paint(image, size, block, colour)

    report["atlas"]["mouth_blocks"] = {
        k: {"x": v[0], "y": v[1], "size": PATCH}
        for k, v in blocks.items()}

    # WRITTEN TO DISK, as its own file. `image.pixels` only changes the
    # datablock; the FBX exporter copies the FILE, so a patch that
    # never reached disk is a patch the deliverable does not have.
    atlas_path = common.guard_output(out_dir / GOOD_ATLAS)
    patched = image.copy()
    patched.name = "quest_good_base_color"
    patched.pixels = list(image.pixels)
    patched.filepath_raw = str(atlas_path)
    patched.file_format = "PNG"
    patched.save()
    for node in body_material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image == image:
            node.image = patched
    report["atlas"]["written"] = str(atlas_path)
    report["atlas"]["bytes"] = atlas_path.stat().st_size
    report["atlas"]["separate_from_medium"] = True

    # Remap the mouth's UVs onto its new home before joining.
    mesh = mouth.data
    uv = mesh.uv_layers.active
    tongue_index = None
    for i, slot in enumerate(mouth.material_slots):
        if slot.material == mouth_material:
            tongue_index = i
    centre = {k: ((v[0] + PATCH / 2) / size, (v[1] + PATCH / 2) / size)
              for k, v in blocks.items()}
    # q2 put teeth on the left half and tongue on the right; the same
    # split decides which colour each polygon now points at.
    for polygon in mesh.polygons:
        first = uv.data[polygon.loop_indices[0]].uv[0]
        where = centre["tongue"] if first > 0.5 else centre["teeth"]
        for loop_index in polygon.loop_indices:
            uv.data[loop_index].uv = where

    # --- one mesh ----------------------------------------------------
    keys_before = {
        "body": len(body.data.shape_keys.key_blocks)
        if body.data.shape_keys else 0,
        "mouth": len(mouth.data.shape_keys.key_blocks)
        if mouth.data.shape_keys else 0,
    }
    bpy.ops.object.select_all(action="DESELECT")
    mouth.select_set(True)
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    body.name = GOOD_OBJECT
    body.data.name = GOOD_OBJECT
    body.data.materials.clear()
    body_material.name = GOOD_MATERIAL
    body.data.materials.append(body_material)

    keys = body.data.shape_keys
    names = [b.name for b in keys.key_blocks] if keys else []
    visemes = [n for n in names if n.startswith("vrc.v_")]

    renderers = [o for o in bpy.data.objects if o.type == "MESH"]
    measured = {
        "triangles": sum(common.triangle_count(o) for o in renderers),
        "materials": sum(len(o.material_slots) for o in renderers),
        "skinned_meshes": len(renderers),
        "meshes": len(renderers),
        "bones": len(bpy.data.objects[common.ARMATURE].data.bones),
    }
    report["keys_before"] = keys_before
    report["shape_key_count"] = len(names)
    report["visemes"] = len(visemes)
    report["measured"] = measured
    report["verdict"] = common.rate(measured, "good")

    if len(visemes) != 15:
        raise SystemExit(
            f"the merge lost visemes: {len(visemes)} of 15 remain")

    blend_out = common.guard_output(out_dir / "q6_good.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out),
                                compress=False)
    report["blend"] = str(blend_out)
    # THE LINEAGE HAS TO BE WALKABLE. Every other Quest stage records
    # the blend it read; this one did not, so the walk from the
    # Android FBX back to its PC master stopped here and the
    # derivative could not be bound to a generation at all.
    report["source_blend"] = str(source)
    report["wall_seconds"] = round(time.time() - started, 3)
    common.write_json(out_dir / "q6_good.json", report)
    common.announce({"stage": "q6_good", "ok": True,
                     "protect_region_before":
                         report["protect_region_before"],
                     "protect_region_after":
                         report["protect_region_after"],
                     "triangles": measured["triangles"],
                     "materials": measured["materials"],
                     "skinned_meshes": measured["skinned_meshes"],
                     "shape_keys": len(names),
                     "visemes": len(visemes),
                     "within_good": report["verdict"]["within_budget"]})


if __name__ == "__main__":
    main()
