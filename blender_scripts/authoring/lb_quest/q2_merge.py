"""Q2 -- six renderers and three materials become two and two.

Quest `medium` allows two skinned meshes and two material SLOTS. The PC
build spends six of each: one renderer per object, one slot per
renderer. The grouping is chosen by what the rig already implies rather
than by what merges most:

    Zyvrax_Body    body + both eyes     -- the eyes already use the
                                          body material and are already
                                          in the body atlas, so folding
                                          them in costs nothing
    Zyvrax_Mouth   teeth + tongue       -- two flat-coloured materials
                                          with no textures at all

THE MOUTH ATLAS IS GENERATED, NOT BAKED. Measured in q0: the teeth and
tongue materials carry no image whatsoever, only a base colour. Baking
two flat colours through a render pipeline would be an expensive way to
produce two rectangles, so the stage writes those two colours into a
small image directly and moves each group's UVs onto its own half. The
result is exact rather than approximate, and it is reproducible.

Shape keys are counted before and after every join. Blender's join
merges keys by name, but a silent loss here would cost the visemes, so
it is asserted rather than assumed.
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

import bpy  # noqa: E402

from blender_scripts.authoring.lb_quest import common  # noqa: E402

#: Two solid halves. Small because it holds two colours; a power of two
#: because Quest texture compression wants one.
ATLAS_SIZE = 64
MOUTH_ATLAS = "lb_zyvrax_mouth_quest.png"

BODY_MATERIAL = "LB_Zyvrax_Body_Quest"
MOUTH_MATERIAL = "LB_Zyvrax_Mouth_Quest"


def _keys_of(obj) -> set:
    if obj.data.shape_keys is None:
        return set()
    return {b.name for b in obj.data.shape_keys.key_blocks}


def _join(active, others, new_name: str) -> dict:
    """Join `others` into `active`, and prove nothing was lost."""
    wanted = set(_keys_of(active))
    for obj in others:
        wanted |= _keys_of(obj)
    triangles = common.triangle_count(active) + sum(
        common.triangle_count(o) for o in others)
    groups = set(g.name for g in active.vertex_groups)
    for obj in others:
        groups |= {g.name for g in obj.vertex_groups}

    bpy.ops.object.select_all(action="DESELECT")
    for obj in [active] + list(others):
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active
    bpy.ops.object.join()

    active.name = new_name
    active.data.name = new_name

    got_keys = _keys_of(active)
    missing = sorted(wanted - got_keys)
    if missing:
        raise SystemExit(
            f"joining into {new_name} lost shape keys: {missing}")
    got_groups = {g.name for g in active.vertex_groups}
    lost_groups = sorted(groups - got_groups)
    if lost_groups:
        raise SystemExit(
            f"joining into {new_name} lost vertex groups: "
            f"{lost_groups}")

    return {"object": new_name,
            "expected_triangles": triangles,
            "triangles": common.triangle_count(active),
            "shape_keys": len(got_keys),
            "vertex_groups": len(got_groups)}


def _flat_colour(material):
    """The base colour of a material that has no image."""
    if material.use_nodes and material.node_tree is not None:
        for node in material.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                slot = node.inputs.get("Base Color")
                if slot is not None and not slot.is_linked:
                    return tuple(slot.default_value)
    return tuple(material.diffuse_color)


def _write_atlas(colours, path: Path) -> dict:
    """Two solid halves, left and right, as a real image file."""
    image = bpy.data.images.new(MOUTH_ATLAS, width=ATLAS_SIZE,
                                height=ATLAS_SIZE, alpha=False)
    pixels = [0.0] * (ATLAS_SIZE * ATLAS_SIZE * 4)
    half = ATLAS_SIZE // 2
    for y in range(ATLAS_SIZE):
        for x in range(ATLAS_SIZE):
            colour = colours[0] if x < half else colours[1]
            i = (y * ATLAS_SIZE + x) * 4
            pixels[i] = colour[0]
            pixels[i + 1] = colour[1]
            pixels[i + 2] = colour[2]
            pixels[i + 3] = 1.0
    image.pixels = pixels
    image.filepath_raw = str(path)
    image.file_format = "PNG"
    image.save()
    return {"path": str(path), "size": [ATLAS_SIZE, ATLAS_SIZE],
            "left_rgb": [round(c, 6) for c in colours[0][:3]],
            "right_rgb": [round(c, 6) for c in colours[1][:3]]}


def _mobile_material(name: str, image) -> "bpy.types.Material":
    """A plain image-textured material.

    The Blender material only has to carry the texture ASSIGNMENT into
    the FBX; Unity assigns the actual VRChat mobile shader, because a
    Blender node graph is not a Unity shader and pretending otherwise
    is how a mobile port ends up with a broken material.
    """
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    tree = material.node_tree
    bsdf = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    tree.links.new(node.outputs["Color"], bsdf.inputs["Base Color"])
    return material


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    source = Path(job.get("source_blend", out_dir / "q1_reduce.blend"))
    if not source.is_file():
        raise SystemExit(f"q1 output missing: {source}")
    common.guard_output(out_dir / "q2_merge.blend")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    body = bpy.data.objects[common.SHELL]
    eyes = [bpy.data.objects[common.EYE_L],
            bpy.data.objects[common.EYE_R]]
    teeth_up = bpy.data.objects[common.TEETH_UP]
    teeth_lo = bpy.data.objects[common.TEETH_LO]
    tongue = bpy.data.objects[common.TONGUE]

    teeth_material = teeth_up.material_slots[0].material
    tongue_material = tongue.material_slots[0].material
    colours = (_flat_colour(teeth_material),
               _flat_colour(tongue_material))

    # --- the mouth ---------------------------------------------------
    # Joined onto the tongue because it carries the most shape keys;
    # the join is verified either way, this only keeps it simple.
    mouth = _join(tongue, [teeth_up, teeth_lo], common.MOUTH_OBJECT)

    atlas_path = common.guard_output(out_dir / MOUTH_ATLAS)
    atlas = _write_atlas(colours, atlas_path)
    image = bpy.data.images.get(MOUTH_ATLAS)

    mouth_obj = bpy.data.objects[common.MOUTH_OBJECT]
    # Which half each polygon belongs to is decided by the material it
    # still carries, before the slots collapse to one.
    tongue_index = None
    for i, slot in enumerate(mouth_obj.material_slots):
        if slot.material == tongue_material:
            tongue_index = i
    if tongue_index is None:
        raise SystemExit("the tongue material vanished during the join")

    mesh = mouth_obj.data
    uv = mesh.uv_layers.active
    if uv is None:
        raise SystemExit("the merged mouth has no UV layer")
    left, right = 0.25, 0.75
    moved = {"teeth": 0, "tongue": 0}
    for polygon in mesh.polygons:
        target = right if polygon.material_index == tongue_index \
            else left
        moved["tongue" if polygon.material_index == tongue_index
              else "teeth"] += 1
        for loop_index in polygon.loop_indices:
            uv.data[loop_index].uv = (target, 0.5)

    mouth_obj.data.materials.clear()
    mouth_obj.data.materials.append(
        _mobile_material(MOUTH_MATERIAL, image))

    # --- the body ----------------------------------------------------
    body_group = _join(body, eyes, common.BODY_OBJECT)
    body_obj = bpy.data.objects[common.BODY_OBJECT]
    existing = body_obj.data.materials[0]
    existing.name = BODY_MATERIAL
    while len(body_obj.data.materials) > 1:
        body_obj.data.materials.pop()

    blend_out = common.guard_output(out_dir / "q2_merge.blend")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out),
                                compress=False)

    renderers = [o for o in bpy.data.objects if o.type == "MESH"]
    slots = sum(len(o.material_slots) for o in renderers)
    triangles = sum(common.triangle_count(o) for o in renderers)

    payload = {
        "stage": "q2_merge",
        "source_blend": str(source),
        "body": body_group,
        "mouth": mouth,
        "mouth_atlas": atlas,
        "mouth_polygons_remapped": moved,
        "materials": {"body": BODY_MATERIAL, "mouth": MOUTH_MATERIAL},
        "totals": {
            "renderers": len(renderers),
            "material_slots": slots,
            "triangles": triangles,
        },
        "objects": sorted(o.name for o in renderers),
        "blend": str(blend_out),
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q2_merge.json", payload)
    common.announce({"stage": "q2_merge", "ok": True,
                     "renderers": len(renderers),
                     "material_slots": slots,
                     "triangles": triangles,
                     "body_shape_keys": body_group["shape_keys"],
                     "mouth_shape_keys": mouth["shape_keys"]})


if __name__ == "__main__":
    main()
