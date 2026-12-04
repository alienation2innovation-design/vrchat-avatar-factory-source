"""bpy assembly of the v2 avatar: armature + welded body mesh.

Thin deterministic shell: all geometry/weights come precomputed from
the pure-math modules; this file only instantiates Blender datablocks.
Materials reuse the frozen v1 builder.materials module (the spec
material format is unchanged in 0.2.0).
"""

from __future__ import annotations

try:
    import bpy
except ModuleNotFoundError:   # host-side: keep the PURE helpers usable
    bpy = None                # (the v2 package is unit-tested off-Blender)

from builder import BuilderError
from builder.v2.skeleton2 import BONE_NAMES_V2

ARMATURE_NAME = "Armature"
BODY_NAME = "Geo_Body"
PART_ORDER = ("head", "torso", "arms", "legs", "hands", "feet")


def build_armature_v2(layout: dict) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(ARMATURE_NAME)
    arm_obj = bpy.data.objects.new(ARMATURE_NAME, arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones: dict[str, bpy.types.EditBone] = {}
    for name in BONE_NAMES_V2:  # parents come before children in this order
        info = layout["bones"][name]
        bone = arm_data.edit_bones.new(name)
        bone.head = info["head"]
        bone.tail = info["tail"]
        if info["parent"] is not None:
            bone.parent = edit_bones[info["parent"]]
        edit_bones[name] = bone
    bpy.ops.object.mode_set(mode="OBJECT")

    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    return arm_obj


def build_body_object(
    spec: dict,
    body_data: dict,
    armature_obj: bpy.types.Object,
    materials_by_name: dict,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(BODY_NAME)
    mesh.from_pydata(body_data["verts"], [], body_data["faces"])
    mesh.update()

    # Material slots: unique part materials in fixed PART_ORDER.
    slot_index: dict[str, int] = {}
    for part in PART_ORDER:
        material_name = spec["parts"][part]
        if material_name not in slot_index:
            slot_index[material_name] = len(mesh.materials)
            mesh.materials.append(materials_by_name[material_name])
    for poly, part in zip(mesh.polygons, body_data["face_parts"]):
        poly.material_index = slot_index[spec["parts"][part]]
        poly.use_smooth = True

    obj = bpy.data.objects.new(BODY_NAME, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = armature_obj
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature_obj

    bone_set = set(BONE_NAMES_V2)
    groups: dict[str, bpy.types.VertexGroup] = {}
    used_bones = sorted({bone for weights in body_data["weights"] for bone in weights})
    for bone in BONE_NAMES_V2:  # deterministic creation order
        if bone in used_bones:
            groups[bone] = obj.vertex_groups.new(name=bone)
    for vert_index, weights in enumerate(body_data["weights"]):
        for bone, weight in sorted(weights.items()):
            if bone not in bone_set:
                raise BuilderError(f"weight references unknown bone '{bone}'")
            groups[bone].add([vert_index], weight, "REPLACE")
    return obj


# ---------------------------------------------------------------------------
# K-ASSEMBLE (AF-R6) — instantiating a WELDED head+body avatar
# ---------------------------------------------------------------------------
#
# `build_body_object` above instantiates the GENERIC humanoid: the
# body mesh carries a `face_parts` array, one part name per polygon,
# and the six `spec["parts"]` entries become material slots.
#
# A welded avatar from `beeruz_assembly.build_beeruz_avatar()` is a
# different shape and cannot go through that function:
#
#   * it has no `face_parts` — the human head component was DELETED
#     and a head module's mesh welded onto the open ring, so parts are
#     described per VERTEX (`regions`) and not per polygon;
#   * `regions` names head anatomy (`cranium`, `crown_growth`,
#     `oral_cavity`, `ear_outer`, ...) plus a single `body` bucket. It
#     carries NO limb decomposition, so torso/arms/legs/hands/feet
#     cannot be recovered from it;
#   * its skin weights live under `weights`, already trimmed to four
#     influences and normalised by the assembly.
#
# That missing limb decomposition is why `welded_material_name()`
# REFUSES a spec whose six parts do not all name one material, rather
# than guessing. A blockout names one material for all six, so the
# blockout builds; a spec that painted arms differently would get a
# refusal instead of arms silently rendered as torso.

WELDED_NAME = "Geo_Avatar"

#: In a welded avatar every vertex the head module contributed carries
#: its own anatomical region name, and every vertex kept from the body
#: carries exactly this one.
BODY_REGION = "body"


def welded_material_name(spec: dict) -> str:
    """The single material a welded avatar can honestly be built with.

    Pure: no bpy, so this is unit-testable host-side.

    REFUSES rather than guesses. The welded mesh has no per-polygon
    part array, so if the six parts do not agree on one material there
    is no sound way to assign slots and the build must stop."""
    parts = spec["parts"]
    names = sorted({parts[part] for part in PART_ORDER})
    if len(names) != 1:
        raise BuilderError(
            "a welded head+body avatar carries per-vertex regions and "
            "no per-polygon part array, so it can only be built when "
            f"all of {list(PART_ORDER)} name ONE material; this spec "
            f"names {names}. Split the mesh by region and extend this "
            "function before painting parts separately."
        )
    return names[0]


def welded_head_vertex_count(regions) -> int:
    """How many vertices the head module contributed. Pure — the
    number a report cites to prove a head actually arrived."""
    return sum(1 for region in regions if region != BODY_REGION)


def build_welded_avatar_object(
    spec: dict,
    avatar: dict,
    armature_obj,
    materials_by_name: dict,
):
    """Instantiate a welded head+body avatar as Blender datablocks.

    `avatar` is exactly what `beeruz_assembly.build_beeruz_avatar()`
    returns, for ANY head module — `feline_head`, `feline_head2` or
    `kairo_head`. Nothing here is head-specific: the head was already
    chosen, built and welded on the pure-math side, and this function
    only creates the datablocks, the single material slot and the
    vertex groups.

    NOT EXECUTED BY THIS LANE. K-ASSEMBLE holds no Blender lease, so
    this shell is written and reviewed but has never run inside
    Blender; the pure helpers it calls are the only part under test.
    See docs/r6/KAIRO-ASSEMBLY.md.
    """
    if bpy is None:                      # pragma: no cover - host-side
        raise BuilderError(
            "build_welded_avatar_object needs Blender; only the pure "
            "helpers in this module are importable host-side")
    if "weights" not in avatar:
        raise BuilderError(
            "welded avatar has no skin weights — it was built with "
            "with_weights=False, which is a measurement build and "
            "must never reach a package")

    material_name = welded_material_name(spec)

    mesh = bpy.data.meshes.new(WELDED_NAME)
    mesh.from_pydata(avatar["verts"], [], avatar["faces"])
    mesh.update()
    mesh.materials.append(materials_by_name[material_name])
    for poly in mesh.polygons:
        poly.material_index = 0
        poly.use_smooth = True

    obj = bpy.data.objects.new(WELDED_NAME, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = armature_obj
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature_obj

    bone_set = set(BONE_NAMES_V2)
    weights = avatar["weights"]
    if len(weights) != len(avatar["verts"]):
        raise BuilderError(
            f"{len(weights)} weight entries for "
            f"{len(avatar['verts'])} vertices")
    used = {bone for entry in weights for bone in entry}
    unknown = sorted(used - bone_set)
    if unknown:
        raise BuilderError(
            f"weights reference unknown bone(s) {unknown}; the frozen "
            f"core is {len(BONE_NAMES_V2)} bones")

    groups = {}
    for bone in BONE_NAMES_V2:           # deterministic creation order
        if bone in used:
            groups[bone] = obj.vertex_groups.new(name=bone)
    for vert_index, entry in enumerate(weights):
        for bone, weight in sorted(entry.items()):
            groups[bone].add([vert_index], weight, "REPLACE")
    return obj
