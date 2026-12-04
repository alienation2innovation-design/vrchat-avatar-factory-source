"""Parametric primitive body meshes, one per bone segment.

M0 weighting is rigid-per-segment: every vertex of a segment mesh is
100% weighted to its bone. Meshes are built directly in world
coordinates with identity object transforms, so "transforms applied"
holds by construction.
"""

from __future__ import annotations

import bpy

from builder import geometry
from builder.skeleton import BONE_NAMES, PART_BONES

BODY_PREFIX = "Geo_"


def make_mesh_object(
    name: str,
    verts,
    faces,
    armature_obj: bpy.types.Object,
    bone_name: str,
    material: bpy.types.Material,
) -> bpy.types.Object:
    """Create a rigidly-weighted mesh object parented to the armature."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = armature_obj
    modifier = obj.modifiers.new("Armature", "ARMATURE")
    modifier.object = armature_obj
    group = obj.vertex_groups.new(name=bone_name)
    group.add(list(range(len(verts))), 1.0, "REPLACE")
    mesh.materials.append(material)
    return obj


def build_body(spec: dict, layout: dict, armature_obj, materials_by_name: dict) -> list:
    bone_material: dict[str, str] = {}
    for part, bones in PART_BONES.items():
        for bone in bones:
            bone_material[bone] = spec["parts"][part]

    objects = []
    for bone_name in BONE_NAMES:
        info = layout["bones"][bone_name]
        half_w, half_d = layout["half_extents"][bone_name]
        verts, faces = geometry.box(info["head"], info["tail"], half_w, half_d)
        obj = make_mesh_object(
            BODY_PREFIX + bone_name,
            verts,
            faces,
            armature_obj,
            bone_name,
            materials_by_name[bone_material[bone_name]],
        )
        objects.append(obj)
    return objects
