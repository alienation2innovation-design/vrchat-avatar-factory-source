"""Surface integrity for ONE blend, without running the whole sweep.

WHY THIS IS SEPARATE FROM `run_sweeps`. `run_sweeps` measures a
promoted master into an evidence directory bound to a generation, and
it is right that it refuses to be pointed at an arbitrary file. But
the question "does THIS blend fold through itself" is asked of files
that are not masters -- a candidate, a rejected build, the artefact
somebody is about to promote -- and it is asked while the answer still
matters.

So this drives only the two sweeps that pose the hand,
`hand.opposition` and `hand.gestures`, measures the mesh at every
pose, and prints the facts. It writes nothing into the evidence tree
and it never saves the scene.

WHAT IT IS FOR, concretely. A generation was promoted and rolled back
62 minutes later as visibly deformed, with twenty-seven renders of the
defect already on disk beside a certificate that said every gate
passed. This is the command that would have read them.

    blender --background --factory-startup --python \\
        blender_scripts/authoring/motion/integrity_probe.py -- \\
        --blend <path> --avatar lord-zyvrax --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT, for the reason `run_sweeps` gives:
# Blender puts the SCRIPT's directory on `sys.path`, not the
# repository's, so the package is not importable until this happens.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep  # noqa: E402

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

MARKER = "<<<INTEGRITY>>>"
END = "<<<END>>>"


def _armature(name=None):
    if name:
        found = bpy.data.objects.get(name)
        if found is None:
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found
    armatures = [obj for obj in bpy.data.objects
                 if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(
            f"REFUSED: {len(armatures)} armatures in this scene; name "
            f"the one to probe with --armature")
    return armatures[0]


#: The facts a caller of this probe is asking about. Everything else
#: `HandSkin.measure` produces is already carried by the sweeps.
REPORTED = (
    "self_intersections",
    "cross_digit_self_intersections",
    "distal_cross_digit_self_intersections",
    "worst_self_intersection_overlap_mm",
    "worst_distal_cross_digit_overlap_mm",
    "self_intersecting_faces",
    "self_intersection_broad_phase",
    "worst_crease_growth_deg",
    "creased_edges",
    "worst_face_area_ratio",
    "collapsed_faces",
    "spike_mm",
    "worst_edge_stretch",
)


def run(blend: Path, avatar_id: str, out_dir: Path,
        armature_name=None, repo_root=None) -> dict:
    repo_root = Path(repo_root or REPO_ROOT)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    anatomy = motion_common.Anatomy.load(avatar_id, repo_root)
    armature = _armature(armature_name)
    mesh = deform_mod.body_mesh()
    if mesh is None:
        raise SystemExit("REFUSED: no mesh in this blend to measure")
    skin = deform_mod.HandSkin(anatomy, armature, mesh)

    def measure_probe(_side, _probe, _closed):
        return skin.measure()

    def measure_gesture(_side, gesture, _closed):
        return skin.measure(at_rest=(gesture in ("neutral", "open")),
                            is_fist=(gesture == "fist"))

    opposition = hand_sweep.run_opposition(
        avatar_id, out_dir, generation="integrity-probe",
        armature_name=armature.name, repo_root=repo_root,
        measure=measure_probe)
    gestures = hand_sweep.run_gestures(
        avatar_id, out_dir, generation="integrity-probe",
        armature_name=armature.name, repo_root=repo_root,
        measure=measure_gesture)

    def rows(report, pose_key):
        return [{**{"side": row.get("side"),
                    "pose": row.get(pose_key)},
                 **{key: row[key] for key in REPORTED if key in row}}
                for row in report["samples"]]

    result = {
        "probe": "integrity_probe",
        "blend": Path(blend).as_posix(),
        "avatar_id": avatar_id,
        "armature": armature.name,
        "mesh": mesh.name,
        "region_faces": len(skin.region_faces),
        "region_triangles": len(skin.region_triangles),
        "hands": {
            "hand.opposition": opposition["facts"]["hands"],
            "hand.gestures": gestures["facts"]["hands"],
        },
        "samples": {
            "hand.opposition": rows(opposition["report"], "probe"),
            "hand.gestures": rows(gestures["report"], "gesture"),
        },
    }
    (out_dir / "integrity_probe.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return result


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="integrity_probe")
    parser.add_argument("--blend", required=True)
    parser.add_argument("--avatar", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--armature")
    args = parser.parse_args(argv)
    result = run(Path(args.blend), args.avatar, Path(args.out),
                 args.armature)
    print(MARKER + json.dumps(result, indent=2, sort_keys=True) + END)


if __name__ == "__main__":                        # pragma: no cover
    main()
