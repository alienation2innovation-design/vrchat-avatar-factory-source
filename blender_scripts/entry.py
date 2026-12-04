"""In-Blender build entry point.

Invoked by the host orchestrator as:
  blender --background --factory-startup --python entry.py -- \
      --spec <build_dir>/spec.json --out <build_dir> [--inject-fault <stage>]

Runs the deterministic build stages, saves avatar.blend, inspects the
scene, and writes report.json only when every check passes. Any
failure writes error.json (stage, type, message, traceback, injected)
and exits non-zero — a failed build can never look like a pass.

--inject-fault is the AT-7b test hook: the orchestrator forwards it
only when the FACTORY_INJECT_FAULT env var is set; it raises a
deliberate, explicitly-labeled InjectedFault at the named stage.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import bpy  # noqa: E402

import inspect_scene  # noqa: E402
from builder import BuilderError, InjectedFault  # noqa: E402
from builder import armature, body, features, materials, skeleton  # noqa: E402

SPEC_VERSION = "0.1.0"  # the frozen M0 pipeline version
SPEC_VERSION_V2 = "0.2.0"
STAGES = ("load", "clean", "materials", "armature", "body", "features", "finalize", "inspect")
STAGES_V2 = (
    "load",
    "clean",
    "materials",
    "armature",
    "body",
    "pose_check",
    "preview",
    "finalize",
    "inspect",
)
ALL_STAGES = tuple(dict.fromkeys(STAGES + STAGES_V2))


def clean_scene() -> None:
    """Remove every datablock the factory-startup scene ships with."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        for block in list(collection):
            collection.remove(block)


def write_error(out_dir: Path, stage: str, exc: BaseException) -> None:
    payload = {
        "stage": stage,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
        "injected": isinstance(exc, InjectedFault),
    }
    (out_dir / "error.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(prog="entry")
    parser.add_argument("--spec", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--inject-fault", default=None, choices=ALL_STAGES)
    args = parser.parse_args(argv)
    out_dir = Path(args.out)

    stage = "load"

    def enter(name: str) -> None:
        nonlocal stage
        stage = name
        if args.inject_fault == name:
            raise InjectedFault(f"injected fault at stage '{name}' (FACTORY_INJECT_FAULT test hook)")

    try:
        enter("load")
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        version = spec.get("spec_version")
        if version == SPEC_VERSION:
            build_v1(spec, out_dir, enter)
        elif version == SPEC_VERSION_V2:
            build_v2(spec, out_dir, enter)
        else:
            raise BuilderError(
                f"entry.py builds spec_version {SPEC_VERSION} or {SPEC_VERSION_V2}, "
                f"got {version!r}; run the host-side validator — the builder never repairs input"
            )
    except BaseException as exc:  # noqa: BLE001 — every failure must land in error.json
        write_error(out_dir, stage, exc)
        return 1
    return 0


def build_v1(spec: dict, out_dir: Path, enter) -> None:
    """The frozen M0 pipeline — byte-for-byte the M0 stage sequence."""
    enter("clean")
    clean_scene()

    enter("materials")
    materials_by_name = materials.build_materials(spec)

    enter("armature")
    layout = skeleton.compute_layout(spec["body"])
    armature_obj = armature.build_armature(layout)

    enter("body")
    body.build_body(spec, layout, armature_obj, materials_by_name)

    enter("features")
    features.build_features(spec, layout, armature_obj, materials_by_name)

    enter("finalize")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "avatar.blend"))

    enter("inspect")
    report = inspect_scene.inspect_current_scene(spec)
    if report["status"] != "pass":
        failed = [c for c in report["checks"] if not c["ok"]]
        raise BuilderError(f"scene inspection failed {len(failed)} check(s): {json.dumps(failed)}")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def build_v2(spec: dict, out_dir: Path, enter) -> None:
    """The v0.2.x pipeline: welded smooth body on the 54-bone skeleton."""
    from builder.v2 import assemble, body_mesh, inspect2, pose_check, preview
    from builder.v2 import skeleton2

    enter("clean")
    clean_scene()

    enter("materials")
    materials_by_name = materials.build_materials(spec)

    enter("armature")
    layout = skeleton2.compute_layout_v2(spec["body"])
    armature_obj = assemble.build_armature_v2(layout)

    enter("body")
    body_data = body_mesh.build_body_mesh(spec["body"])
    body_obj = assemble.build_body_object(spec, body_data, armature_obj, materials_by_name)

    enter("pose_check")
    pose_metrics = pose_check.run_pose_checks(armature_obj, body_obj)
    if pose_metrics["status"] != "pass":
        raise BuilderError(
            f"pose/deformation checks failed: {json.dumps(pose_metrics['poses'])}"
        )

    enter("preview")
    preview_files = preview.render_previews(
        str(out_dir), spec["body"]["height_m"], armature_obj
    )
    for name in preview_files:
        rendered = out_dir / name
        if not rendered.is_file() or rendered.stat().st_size == 0:
            raise BuilderError(f"preview render missing or empty: {name}")

    enter("finalize")
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "avatar.blend"))

    enter("inspect")
    report = inspect2.inspect_scene_v2(
        spec, extras={"pose_checks": pose_metrics, "preview_files": preview_files}
    )
    if report["status"] != "pass":
        failed = [c for c in report["checks"] if not c["ok"]]
        raise BuilderError(f"scene inspection failed {len(failed)} check(s): {json.dumps(failed)}")
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
