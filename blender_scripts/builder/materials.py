"""Principled BSDF materials from the spec palette.

Optional emission fields absent from the spec are built as the
documented deterministic defaults ([0,0,0] / 0.0) — this is the one
place those defaults are applied, and it mirrors the schema's
documented contract, not a guess.
"""

from __future__ import annotations

import bpy

from builder import BuilderError

EMISSION_COLOR_DEFAULT = (0.0, 0.0, 0.0)
EMISSION_STRENGTH_DEFAULT = 0.0


def build_materials(spec: dict) -> dict[str, bpy.types.Material]:
    materials: dict[str, bpy.types.Material] = {}
    for entry in spec["materials"]:
        name = entry["name"]
        material = bpy.data.materials.new(name)
        if material.name != name:
            raise BuilderError(f"material name collision creating '{name}' (got '{material.name}')")
        material.use_nodes = True
        bsdf = material.node_tree.nodes.get("Principled BSDF")
        if bsdf is None:
            raise BuilderError(f"no Principled BSDF node on new material '{name}'")
        bsdf.inputs["Base Color"].default_value = tuple(entry["base_color"])
        bsdf.inputs["Metallic"].default_value = entry["metallic"]
        bsdf.inputs["Roughness"].default_value = entry["roughness"]
        emission = entry.get("emission_color", EMISSION_COLOR_DEFAULT)
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = entry.get(
            "emission_strength", EMISSION_STRENGTH_DEFAULT
        )
        # Viewport color mirrors base color; purely cosmetic, deterministic.
        material.diffuse_color = tuple(entry["base_color"])
        materials[name] = material
    return materials
