"""The bound Meshy SOURCES carried into the body's frame, as two scenes the
board can shoot with a candidate's cameras. Read-only on every input; writes
two .blend files that are review scenes, never candidates.

  * body scene: the cached Meshy body master (object Mesh_0) translated by the
    retopo's own recorded s5 grounding offset (body = master - offset);
  * hand scene: the approved Meshy hand GLB, one copy per side, each carried
    by that side's measured source -> body map (hand_source_registration
    `linear` / `offset`, applied to the GLB's world coordinates exactly as the
    registration measured them).

    blender -b --factory-startup --python blender_scripts/qa/source_frame_scenes.py -- \
        --master <master.blend> --master-object Mesh_0 --offset dx,dy,dz \
        --hand <model.glb> --reg-left <registration.json> --reg-right <registration.json> --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"schema": "af-source-frame-scenes/1", "inputs": {}, "scenes": {}}

    # --- body -------------------------------------------------------------------
    master = Path(a["master"]).resolve()
    offset = np.array([float(x) for x in a["offset"].split(",")])
    bpy.ops.wm.open_mainfile(filepath=str(master), load_ui=False)
    for o in list(bpy.data.objects):
        if o.name != a.get("master_object", "Mesh_0"):
            bpy.data.objects.remove(o, do_unlink=True)
    ob = bpy.data.objects[a.get("master_object", "Mesh_0")]
    ob.location = tuple(np.array(ob.location) - offset)
    body_path = out / "meshy-body-in-body-frame.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(body_path), copy=True)
    report["inputs"]["master"] = {"path": master.as_posix(), "sha256": _sha(master),
                                  "offset_subtracted_m": offset.tolist()}
    report["scenes"]["body"] = {"path": body_path.as_posix(), "sha256": _sha(body_path)}
    from blender_scripts.authoring import stage_report
    report["scenes"]["body"]["stage_report"] = str(stage_report.write_stage_report(
        body_path, stage="qa source_frame_scenes body (review scene, never a candidate)",
        extra={"report": str(out / "source-frame-scenes.json")}))

    # --- hand -------------------------------------------------------------------
    hand = Path(a["hand"]).resolve()
    bpy.ops.wm.read_homefile(use_empty=True)
    for side in ("Left", "Right"):
        reg_path = Path(a["reg_" + side.lower()]).resolve()
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        L, t = np.array(reg["linear"]), np.array(reg["offset"])
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(hand))
        for o in set(bpy.data.objects) - before:
            if o.type != "MESH":
                continue
            o.data = o.data.copy()
            o.data.transform(o.matrix_world)
            o.matrix_world.identity()
            co = np.empty(len(o.data.vertices) * 3)
            o.data.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3) @ L.T + t
            o.data.vertices.foreach_set("co", co.ravel())
            if np.linalg.det(L) < 0:
                o.data.flip_normals()
            o.data.update()
            o.name = "MeshyHand_" + side
        for o in set(bpy.data.objects) - before:
            if o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        report["inputs"]["registration_" + side] = {"path": reg_path.as_posix(), "sha256": _sha(reg_path),
                                                    "reflected": bool(np.linalg.det(L) < 0)}
    hand_path = out / "meshy-hand-in-body-frame.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(hand_path), copy=True)
    report["inputs"]["hand"] = {"path": hand.as_posix(), "sha256": _sha(hand)}
    report["scenes"]["hand"] = {"path": hand_path.as_posix(), "sha256": _sha(hand_path)}
    report["scenes"]["hand"]["stage_report"] = str(stage_report.write_stage_report(
        hand_path, stage="qa source_frame_scenes hand (review scene, never a candidate)",
        extra={"report": str(out / "source-frame-scenes.json")}))
    report["not"] = "review scenes of the sources, never candidates"
    (out / "source-frame-scenes.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print("<<<SOURCE_SCENES_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
