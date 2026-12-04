"""WHICH TWO DIGITS are inside each other, not just how many pairs.

`integrity_probe` answers "does this blend fold through itself" with
counts, because a count is what the gate reads. Bisecting a defect
needs the other half of the answer: a build that makes two crossings
between Little and Middle and a build that makes two between Thumb and
Index have the same number and different causes, and only one of them
is a thumb problem.

So this drives the same sweep, over the same posed triangles, through
the same `topology.analyse_self_intersections` at the same
`above_fraction` -- and keeps the `self_intersection_examples` that
`HandSkin.integrity_facts` deliberately pops, grouped by the digit
pair each crossing lies between.

IT DECIDES NOTHING AND TUNES NOTHING. There is no gate here and no
threshold; `keep` is raised so the examples are complete rather than
sampled, and that is the only parameter that differs from the gated
path. It never saves the scene.

    blender --background --factory-startup --python \
        blender_scripts/authoring/motion/integrity_pairs.py -- \
        --blend <path> --avatar lord-zyvrax --out <dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT, for the reason `integrity_probe`
# gives: Blender puts the SCRIPT's directory on `sys.path`, not the
# repository's.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep  # noqa: E402
from factory.motion import topology  # noqa: E402

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

MARKER = "<<<PAIRS>>>"
END = "<<<END>>>"

#: Every candidate pair, not a sample. The gated path keeps
#: `topology.KEEP_PAIRS` because a certificate does not need the list;
#: a bisection does.
KEEP_ALL = 1_000_000


class NamingSkin(deform_mod.HandSkin):
    """`HandSkin` with the examples kept and grouped by digit pair."""

    def integrity_facts(self, points) -> dict:
        pairs = self._bvh_pairs(points)
        facts = topology.analyse_self_intersections(
            self.region_faces, points, self.region_owner,
            candidate_pairs=pairs,
            vertex_fraction=self.region_fraction,
            keep=KEEP_ALL)
        grouped: dict = {}
        for row in facts["self_intersection_examples"]:
            if not row["above_the_crotch"]:
                continue
            key = " + ".join(row["between"])
            entry = grouped.setdefault(key, {"crossings": 0,
                                             "worst_overlap_mm": 0.0})
            entry["crossings"] += 1
            entry["worst_overlap_mm"] = max(entry["worst_overlap_mm"],
                                            row["overlap_mm"])
        return {
            "distal_cross_digit_self_intersections":
                facts["distal_cross_digit_self_intersections"],
            "worst_distal_cross_digit_overlap_mm":
                facts["worst_distal_cross_digit_overlap_mm"],
            "cross_digit_self_intersections":
                facts["cross_digit_self_intersections"],
            "self_intersections": facts["self_intersections"],
            "distal_pairs_by_digit": grouped,
        }


def _armature(name=None):
    if name:
        found = bpy.data.objects.get(name)
        if found is None:
            raise SystemExit(f"REFUSED: no armature named {name!r}")
        return found
    armatures = [obj for obj in bpy.data.objects if obj.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(
            f"REFUSED: {len(armatures)} armatures in this scene; name "
            f"the one to probe with --armature")
    return armatures[0]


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
    skin = NamingSkin(anatomy, armature, mesh)

    sweeps = {
        "hand.opposition": (hand_sweep.run_opposition, "probe"),
        "hand.gestures": (hand_sweep.run_gestures, "gesture"),
        # the graded curl too: on Lord Z's five-digit hand the distal
        # crossings the gate counts happen there (Index, 6-7 pairs,
        # 1.9 mm) and nowhere the two sweeps above would name them
        "hand.curl_graded": (hand_sweep.run, "grade"),
    }
    result = {"probe": "integrity_pairs",
              "blend": Path(blend).as_posix(),
              "avatar_id": avatar_id,
              "armature": armature.name,
              "mesh": mesh.name,
              "sweeps": {}}
    for name, (runner, pose_key) in sweeps.items():
        report = runner(avatar_id, out_dir, generation="integrity-pairs",
                        armature_name=armature.name, repo_root=repo_root,
                        measure=lambda *_args: skin.measure())
        result["sweeps"][name] = [
            {"side": row.get("side"),
             "pose": row.get(pose_key),
             "digit": row.get("digit"), "leg": row.get("leg"),
             "distal_cross_digit_self_intersections":
                 row["distal_cross_digit_self_intersections"],
             "worst_distal_cross_digit_overlap_mm":
                 row["worst_distal_cross_digit_overlap_mm"],
             "distal_pairs_by_digit": row.get("distal_pairs_by_digit", {})}
            for row in report["report"]["samples"]]
    (out_dir / "integrity_pairs.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return result


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    parser = argparse.ArgumentParser(prog="integrity_pairs")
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
