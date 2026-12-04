"""Q4 -- the Quest FBX, and proof of what survived the trip.

The export settings are IMPORTED from the PC exporter rather than
retyped. Three of them are load-bearing for a VRChat humanoid --
`add_leaf_bones=False` above all, which LB-UNITY1 measured the hard way
when the alternative silently dropped thirteen bones including every
finger `Distal` -- and a second copy of that knowledge is a second copy
that can drift out of agreement with the first.

As in LB-UNITY1, the file is imported back into an empty scene and
measured, so every claim in the report is read off the artefact Unity
will actually read.

The armature is compared bone-for-bone against the PC export, because
cross-platform VRChat content must share a rig, and "we did not touch
it" is a belief until something checks.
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
from blender_scripts.authoring.lb_unity.u0_export import (  # noqa: E402
    EXPORT_SETTINGS,
)

DELIVERABLE = "lord-zyvrax-0.6.0-quest.fbx"

#: The PC export's own report, used as the armature reference.
PC_REPORT = (common.WORK / "0.5.0-unity-export" / "u0_export.json")


def _survey(objects, rig) -> dict:
    meshes = {}
    for obj in objects:
        keys = obj.data.shape_keys
        meshes[obj.name] = {
            "vertices": len(obj.data.vertices),
            "triangles": common.triangle_count(obj),
            "materials": [m.name for m in obj.data.materials if m],
            "material_slots": len(obj.material_slots),
            "uv_layers": [uv.name for uv in obj.data.uv_layers],
            "vertex_groups": len(obj.vertex_groups),
            "shape_keys": [b.name for b in keys.key_blocks[1:]]
            if keys else [],
        }
    return {
        "meshes": meshes,
        "armature": rig.name,
        "bones": [b.name for b in rig.data.bones],
        "bone_count": len(rig.data.bones),
        "triangles": sum(m["triangles"] for m in meshes.values()),
        "material_slots": sum(m["material_slots"]
                              for m in meshes.values()),
        "mesh_count": len(meshes),
    }


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    source = Path(job.get("source_blend", out_dir / "q3_textures.blend"))
    if not source.is_file():
        raise SystemExit(f"q3 output missing: {source}")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)

    rig = bpy.data.objects[common.ARMATURE]
    meshes = [bpy.data.objects[common.BODY_OBJECT],
              bpy.data.objects[common.MOUTH_OBJECT]]
    before = _survey(meshes, rig)

    target = common.guard_output(out_dir / DELIVERABLE)
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in meshes + [rig]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = rig

    supported = set(
        bpy.ops.export_scene.fbx.get_rna_type().properties.keys())
    unknown = sorted(set(EXPORT_SETTINGS) - supported)
    if unknown:
        raise SystemExit(
            f"this Blender does not accept these FBX export settings, "
            f"so they would have silently fallen back to defaults: "
            f"{unknown}")
    bpy.ops.export_scene.fbx(filepath=str(target), **EXPORT_SETTINGS)
    if not target.is_file():
        raise SystemExit(f"the exporter wrote nothing to {target}")

    # --- the round trip ---------------------------------------------
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(target))
    imported_meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    imported_rigs = [o for o in bpy.data.objects
                     if o.type == "ARMATURE"]
    if len(imported_rigs) != 1:
        raise SystemExit(
            f"expected one armature in the FBX, found "
            f"{len(imported_rigs)}")
    after = _survey(imported_meshes, imported_rigs[0])

    differences = []
    if before["triangles"] != after["triangles"]:
        differences.append(
            f"triangles {before['triangles']} -> {after['triangles']}")
    if before["mesh_count"] != after["mesh_count"]:
        differences.append(
            f"meshes {before['mesh_count']} -> {after['mesh_count']}")
    if before["bone_count"] != after["bone_count"]:
        differences.append(
            f"bones {before['bone_count']} -> {after['bone_count']}")
    for name, facts in before["meshes"].items():
        got = after["meshes"].get(name)
        if got is None:
            differences.append(f"mesh {name} did not survive the FBX")
            continue
        if sorted(facts["shape_keys"]) != sorted(got["shape_keys"]):
            lost = sorted(set(facts["shape_keys"])
                          - set(got["shape_keys"]))
            differences.append(
                f"{name} lost shape keys: {lost}" if lost
                else f"{name} shape keys differ")

    # --- the armature must match the PC build -----------------------
    armature_check = {"compared_against": str(PC_REPORT)}
    if PC_REPORT.is_file():
        import json
        pc = json.loads(PC_REPORT.read_text(encoding="utf-8"))
        pc_bones = pc["round_trip"]["bones"]
        armature_check.update({
            "pc_bone_count": len(pc_bones),
            "quest_bone_count": after["bone_count"],
            "identical": pc_bones == after["bones"],
            "only_in_pc": sorted(set(pc_bones) - set(after["bones"])),
            "only_in_quest": sorted(set(after["bones"]) - set(pc_bones)),
        })
        if not armature_check["identical"]:
            differences.append(
                "the Quest armature does not match the PC armature, so "
                "the two builds are not cross-platform compatible")
    else:
        armature_check["note"] = "the PC export report is absent"

    tier = common.budget()
    measured = {
        "triangles": after["triangles"],
        "materials": after["material_slots"],
        "skinned_meshes": after["mesh_count"],
        "meshes": after["mesh_count"],
        "bones": after["bone_count"],
    }
    verdict = common.rate(measured)

    payload = {
        "stage": "q4_export",
        "deliverable": str(target),
        "bytes": target.stat().st_size,
        "sha256": common.sha256_file(target),
        "settings": {k: (sorted(v) if isinstance(v, set) else v)
                     for k, v in EXPORT_SETTINGS.items()},
        "before_export": before,
        "after_round_trip": after,
        "round_trip_clean": not differences,
        "round_trip_differences": differences,
        "armature_cross_platform": armature_check,
        "target_tier": common.TARGET_TIER,
        "target_budget": tier,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q4_export.json", payload)

    ok = not differences and verdict["within_budget"]
    common.announce({
        "stage": "q4_export", "ok": ok,
        "fbx": str(target), "bytes": payload["bytes"],
        "triangles": after["triangles"],
        "material_slots": after["material_slots"],
        "meshes": after["mesh_count"],
        "bones": after["bone_count"],
        "armature_matches_pc": armature_check.get("identical"),
        "round_trip_clean": not differences,
        "within_budget": verdict["within_budget"]})
    if not ok:
        raise SystemExit(
            "the Quest export did not satisfy its own checks: "
            + "; ".join(differences or ["outside the tier budget"]))


if __name__ == "__main__":
    main()
