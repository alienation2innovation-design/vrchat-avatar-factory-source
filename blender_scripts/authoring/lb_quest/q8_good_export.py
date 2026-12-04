"""Q8 -- the Good deliverable, round-tripped like every other export.

Same settings as the PC and Medium exports, imported from the PC
exporter rather than retyped: `add_leaf_bones=False` above all, which
LB-UNITY1 measured the hard way when the alternative silently dropped
thirteen bones including every finger `Distal`.

The armature is compared against the PC export bone-for-bone. A Quest
build that does not share the PC rig is not a platform of the same
avatar, however good its triangle count looks.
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

from blender_scripts.authoring.lb_quest import common  # noqa: E402
from blender_scripts.authoring.lb_quest.q4_export import (  # noqa: E402
    PC_REPORT,
    _survey,
)
from blender_scripts.authoring.lb_quest.q6_good import (  # noqa: E402
    GOOD_OBJECT,
)
from blender_scripts.authoring.lb_unity.u0_export import (  # noqa: E402
    EXPORT_SETTINGS,
)

DELIVERABLE = "lord-zyvrax-0.7.0-quest-good.fbx"


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    source = Path(job.get("source_blend", out_dir / "q6_good.blend"))
    if not source.is_file():
        raise SystemExit(f"q6 output missing: {source}")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    rig = bpy.data.objects[common.ARMATURE]
    meshes = [bpy.data.objects[GOOD_OBJECT]]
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
    imported = [o for o in bpy.data.objects if o.type == "MESH"]
    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(rigs) != 1:
        raise SystemExit(f"expected one armature, found {len(rigs)}")
    after = _survey(imported, rigs[0])

    differences = []
    for key in ("triangles", "mesh_count", "bone_count",
                "material_slots"):
        if before[key] != after[key]:
            differences.append(
                f"{key} {before[key]} -> {after[key]}")
    for name, facts in before["meshes"].items():
        got = after["meshes"].get(name)
        if got is None:
            differences.append(f"mesh {name} did not survive the FBX")
            continue
        lost = sorted(set(facts["shape_keys"])
                      - set(got["shape_keys"]))
        if lost:
            differences.append(f"{name} lost shape keys: {lost}")

    visemes = sorted(
        k for m in after["meshes"].values()
        for k in m["shape_keys"] if k.startswith("vrc.v_"))
    if len(visemes) != 15:
        differences.append(
            f"only {len(visemes)} of 15 visemes survived")

    armature = {"compared_against": str(PC_REPORT)}
    if PC_REPORT.is_file():
        pc = json.loads(PC_REPORT.read_text(encoding="utf-8"))
        pc_bones = pc["round_trip"]["bones"]
        armature.update({
            "pc_bone_count": len(pc_bones),
            "quest_bone_count": after["bone_count"],
            "identical": pc_bones == after["bones"],
            "only_in_pc": sorted(set(pc_bones) - set(after["bones"])),
            "only_in_quest": sorted(set(after["bones"]) - set(pc_bones)),
        })
        if not armature["identical"]:
            differences.append(
                "the Good armature does not match the PC armature, so "
                "the two builds are not cross-platform compatible")

    tier = common.budget("good")
    measured = {
        "triangles": after["triangles"],
        "materials": after["material_slots"],
        "skinned_meshes": after["mesh_count"],
        "meshes": after["mesh_count"],
        "bones": after["bone_count"],
    }
    verdict = common.rate(measured, "good")

    # WHERE THIS FBX CAME FROM, walked from the stage records rather
    # than passed in. Without it `certify-release` reports the Android
    # FBX as UNPROVEN -- the digest of the bytes says WHAT they are
    # and nothing about WHICH master they were reduced from, and a
    # derivative that cannot name its master cannot be at the intended
    # generation. The PC export has recorded this since it was
    # written; parity means the Quest export records it too.
    lineage = common.derive_master(out_dir, "q8_good_export")

    payload = {
        "stage": "q8_good_export",
        "deliverable": str(target),
        "bytes": target.stat().st_size,
        "sha256": common.sha256_file(target),
        "source_blend": lineage.get("source_blend"),
        "source_sha256": lineage.get("source_sha256"),
        "lineage": lineage,
        "immediate_source": str(source),
        "before_export": before,
        "after_round_trip": after,
        "visemes": visemes,
        "round_trip_clean": not differences,
        "round_trip_differences": differences,
        "armature_cross_platform": armature,
        "target_tier": "good",
        "target_budget": tier,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "q8_good_export.json", payload)

    ok = not differences and verdict["within_budget"]
    common.announce({"stage": "q8_good_export", "ok": ok,
                     "fbx": str(target), "bytes": payload["bytes"],
                     "triangles": after["triangles"],
                     "material_slots": after["material_slots"],
                     "meshes": after["mesh_count"],
                     "bones": after["bone_count"],
                     "visemes": len(visemes),
                     "armature_matches_pc": armature.get("identical"),
                     "round_trip_clean": not differences,
                     "within_good": verdict["within_budget"]})
    if not ok:
        raise SystemExit("; ".join(differences
                                   or ["outside the good budget"]))


if __name__ == "__main__":
    main()
