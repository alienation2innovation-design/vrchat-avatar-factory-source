"""Q0 -- measure the PC source before touching it.

Every later stage decides something based on what is here: how far the
triangles must come down, which materials carry textures, which meshes
carry shape keys that must survive a merge. Measuring first means those
decisions are made against the artefact rather than against a memory of
it.

Writes nothing but its own report.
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


def _image_facts(image) -> dict:
    return {
        "name": image.name,
        "filepath": bpy.path.abspath(image.filepath) or None,
        "size": list(image.size),
        "channels": image.channels,
        "is_float": image.is_float,
    }


def _material_facts(material) -> dict:
    """What a material is made of, in the terms the mobile port needs.

    The only questions that matter downstream: does it have textures,
    and if not, what flat colour is it? A material with no image is a
    material that can become a few pixels in a shared atlas.
    """
    facts = {"name": material.name,
             "use_nodes": material.use_nodes,
             "images": [], "base_color": None}
    if not material.use_nodes or material.node_tree is None:
        facts["base_color"] = list(material.diffuse_color)
        return facts

    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            facts["images"].append(_image_facts(node.image))
        if node.type == "BSDF_PRINCIPLED":
            slot = node.inputs.get("Base Color")
            if slot is not None and not slot.is_linked:
                facts["base_color"] = list(slot.default_value)
    return facts


def _mesh_facts(obj) -> dict:
    mesh = obj.data
    keys = []
    if mesh.shape_keys is not None:
        keys = [k.name for k in mesh.shape_keys.key_blocks]
    return {
        "object": obj.name,
        "triangles": common.triangle_count(obj),
        "vertices": len(mesh.vertices),
        "material_slots": [s.material.name if s.material else None
                           for s in obj.material_slots],
        "shape_keys": keys,
        "shape_key_count": len(keys),
        "uv_layers": [uv.name for uv in mesh.uv_layers],
        "vertex_groups": len(obj.vertex_groups),
    }


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "q0_probe.json")

    objects = common.open_face()

    meshes = [_mesh_facts(objects[name]) for name in common.MESH_ORDER]

    seen = {}
    for name in common.MESH_ORDER:
        for slot in objects[name].material_slots:
            if slot.material is None:
                continue
            if slot.material.name not in seen:
                seen[slot.material.name] = _material_facts(slot.material)

    armature = bpy.data.objects[common.ARMATURE]
    bones = [b.name for b in armature.data.bones]

    total_triangles = sum(m["triangles"] for m in meshes)
    total_slots = sum(len(m["material_slots"]) for m in meshes)

    # How the merge will group them, and what each group implies.
    groups = {
        common.BODY_OBJECT: {
            "sources": list(common.BODY_GROUP),
            "triangles": sum(m["triangles"] for m in meshes
                             if m["object"] in common.BODY_GROUP),
            "materials": sorted({
                s for m in meshes if m["object"] in common.BODY_GROUP
                for s in m["material_slots"] if s}),
            "shape_keys": sorted({
                k for m in meshes if m["object"] in common.BODY_GROUP
                for k in m["shape_keys"]}),
        },
        common.MOUTH_OBJECT: {
            "sources": list(common.MOUTH_GROUP),
            "triangles": sum(m["triangles"] for m in meshes
                             if m["object"] in common.MOUTH_GROUP),
            "materials": sorted({
                s for m in meshes if m["object"] in common.MOUTH_GROUP
                for s in m["material_slots"] if s}),
            "shape_keys": sorted({
                k for m in meshes if m["object"] in common.MOUTH_GROUP
                for k in m["shape_keys"]}),
        },
    }

    tier = common.budget()
    measured = {
        "triangles": total_triangles,
        "materials": total_slots,
        "skinned_meshes": len(meshes),
        "meshes": len(meshes),
        "bones": len(bones),
    }

    payload = {
        "stage": "q0_probe",
        "source_blend": str(common.FACE_BLEND),
        "source_sha256": common.sha256_file(common.FACE_BLEND),
        "meshes": meshes,
        "materials": seen,
        "unique_material_count": len(seen),
        "bone_count": len(bones),
        "totals": measured,
        "merge_plan": groups,
        "target_tier": common.TARGET_TIER,
        "target_budget": tier,
        "verdict_as_is": common.rate(measured),
        "reduction_required": {
            "triangles_over": total_triangles - tier["triangles"],
            "triangle_keep_fraction": round(
                tier["triangles"] * common.TRIANGLE_SAFETY
                / total_triangles, 6),
            "material_slots_over": total_slots - tier["materials"],
            "meshes_over": len(meshes) - tier["meshes"],
        },
        "wall_seconds": round(time.time() - started, 3),
    }

    common.write_json(out_dir / "q0_probe.json", payload)
    common.announce({"stage": "q0_probe", "ok": True,
                     "triangles": total_triangles,
                     "material_slots": total_slots,
                     "meshes": len(meshes),
                     "bones": len(bones)})


if __name__ == "__main__":
    main()
