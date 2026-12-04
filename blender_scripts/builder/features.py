"""Procedural M0 features: cat_ears | elf_ears | horns | tail | antenna.

One module-level builder per type in a dispatch table — the pattern all
future procedural content follows. Unknown types are a hard error here
even though the validator already rejects them (defense in depth; the
deterministic layer never skips what it does not understand).
"""

from __future__ import annotations

from builder import BuilderError, geometry
from builder.body import make_mesh_object

FEATURE_PREFIX = "Feature"


def _cat_ears(layout, scale):
    s, z_top = layout["s"], layout["z"]["top"]
    hw = layout["head_half_width"]
    pieces = []
    for side in (1.0, -1.0):
        x = side * hw * 0.5
        base = (x, 0.0, z_top)
        tip = (x, 0.0, z_top + s * 0.07 * scale)
        pieces.append(geometry.box(base, tip, s * 0.025 * scale, s * 0.012 * scale))
    return geometry.merge(pieces), "Head"


def _elf_ears(layout, scale):
    s = layout["s"]
    hw = layout["head_half_width"]
    z_mid = (layout["z"]["head"] + layout["z"]["top"]) / 2.0
    pieces = []
    for side in (1.0, -1.0):
        base = (side * hw, 0.0, z_mid)
        tip = (side * (hw + s * 0.08 * scale), 0.0, z_mid + s * 0.03 * scale)
        pieces.append(geometry.box(base, tip, s * 0.012 * scale, s * 0.02 * scale))
    return geometry.merge(pieces), "Head"


def _horns(layout, scale):
    s, z_top = layout["s"], layout["z"]["top"]
    hw = layout["head_half_width"]
    pieces = []
    for side in (1.0, -1.0):
        base = (side * hw * 0.4, 0.0, z_top)
        length = s * 0.09 * scale
        tip = (base[0] + side * 0.6 * length, 0.0, z_top + 0.8 * length)
        pieces.append(geometry.box(base, tip, s * 0.018 * scale, s * 0.018 * scale))
    return geometry.merge(pieces), "Head"


def _tail(layout, scale):
    s = layout["s"]
    z_hip = layout["z"]["hip"]
    base = (0.0, layout["hips_half_depth"], z_hip)
    length = s * 0.35 * scale
    tip = (0.0, base[1] + 0.8 * length, z_hip - 0.6 * length)
    return geometry.merge([geometry.box(base, tip, s * 0.03 * scale, s * 0.03 * scale)]), "Hips"


def _antenna(layout, scale):
    s, z_top = layout["s"], layout["z"]["top"]
    stem_top = (0.0, 0.0, z_top + s * 0.12 * scale)
    stem = geometry.box((0.0, 0.0, z_top), stem_top, s * 0.008 * scale, s * 0.008 * scale)
    tip_half = s * 0.018 * scale
    tip = geometry.box(
        (stem_top[0], stem_top[1], stem_top[2]),
        (stem_top[0], stem_top[1], stem_top[2] + 2.0 * tip_half),
        tip_half,
        tip_half,
    )
    return geometry.merge([stem, tip]), "Head"


FEATURE_BUILDERS = {
    "cat_ears": _cat_ears,
    "elf_ears": _elf_ears,
    "horns": _horns,
    "tail": _tail,
    "antenna": _antenna,
}


def feature_object_name(index: int, feature_type: str) -> str:
    return f"{FEATURE_PREFIX}{index:02d}_{feature_type}"


def build_features(spec: dict, layout: dict, armature_obj, materials_by_name: dict) -> list:
    objects = []
    for index, feature in enumerate(spec["features"]):
        feature_type = feature["type"]
        builder = FEATURE_BUILDERS.get(feature_type)
        if builder is None:
            raise BuilderError(f"unknown feature type '{feature_type}'; refusing to guess")
        (verts, faces), anchor_bone = builder(layout, feature["params"]["scale"])
        obj = make_mesh_object(
            feature_object_name(index, feature_type),
            verts,
            faces,
            armature_obj,
            anchor_bone,
            materials_by_name[feature["material"]],
        )
        objects.append(obj)
    return objects
