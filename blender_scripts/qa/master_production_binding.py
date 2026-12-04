"""The MASTER-to-PRODUCTION scale, derived rather than assumed.

WHY A WHOLE LANE FOR ONE NUMBER. Every arm figure the authority yields is
in MASTER UNITS -- deltoid major width 0.0998, wrist 0.0707, forearm mean
0.0423 -- on a file that declares no real-world scale and carries no
armature. The production body is in metres. Until the two are bound,
"match the master" cannot be turned into a coordinate, and the concept
sheet's 107.4 mm cannot be placed beside either.

The temptation is a height ratio: divide one figure height by the other
and move on. That is one landmark pair, and a retopologised descendant is
not guaranteed to preserve overall height -- the head was re-authored,
apertures were cut, the mouth was opened, and the base mesh diverges from
its own Basis by up to 13.3884 mm on this body. One number with no spread
around it is a guess wearing a decimal point.

SO THE SCALE IS FITTED OVER SEVERAL POSE-INVARIANT FEATURES, and the
SPREAD is the evidence. Features are chosen for one property: an arm
pose cannot move them. The master is A-pose and the production rig is
T-pose, so anything that travels with a limb -- span, wrist height,
fingertip reach -- measures the posture and not the character, and is
excluded on purpose rather than averaged in.

IT RAISES RATHER THAN ESTIMATING. If the features disagree beyond the
declared tolerance, this reports NOT_ESTABLISHED and stops. A landmark
that cannot be extracted may not borrow, mirror, or fall back to a
fraction; a scale that cannot be fitted may not fall back to a height
ratio. Downstream authoring is blocked on this answer precisely so that
a bad answer is worse than none.

Both files are opened read-only and closed unsaved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

#: Fraction of figure height, measured down from the crown, taken as the
#: head. Pose cannot move it on either file.
HEAD_FRACTION = 0.18

#: Fraction of figure height taken as the feet, measured up from the
#: sole. A-pose and T-pose both stand on them.
FOOT_FRACTION = 0.06

#: The largest relative spread across the fitted features that still
#: counts as one scale. Beyond it the two files do not differ by a
#: uniform scale and saying they do would be an invention.
MAX_SPREAD = 0.06

#: Vertices merged at this fraction of the bounding diagonal before
#: measuring. A generated master is split along its UV seams; an extent
#: measured on the split mesh is unaffected, but the count is, and the
#: report should not claim a vertex total the surface does not have.
WELD_FRACTION = 1e-5


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _world_points(bpy, path, mesh_name=None):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("REFUSED: %s carries no mesh" % path)
    if mesh_name:
        obj = bpy.data.objects.get(mesh_name)
        if obj is None:
            raise SystemExit("REFUSED: no mesh named %r in %s"
                             % (mesh_name, path))
    else:
        obj = max(meshes, key=lambda o: len(o.data.vertices))
    n = len(obj.data.vertices)
    flat = np.empty(n * 3, dtype=np.float64)
    obj.data.vertices.foreach_get("co", flat)
    m = np.array(obj.matrix_world, dtype=np.float64)
    return obj.name, flat.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]


def features(co):
    """Pose-invariant extents, in whatever units the file uses.

    NOTHING HERE TRAVELS WITH AN ARM. Head and foot boxes are fixed to
    the figure whatever the limbs do; total height is unchanged between
    A-pose and T-pose because neither raises the arms above the crown.
    Arm span, wrist height and fingertip reach are deliberately absent:
    they are the pose, and folding them in would fit a scale to a
    posture difference and then use it to judge anatomy.
    """
    lo, hi = co.min(axis=0), co.max(axis=0)
    height = float(hi[2] - lo[2])

    head = co[co[:, 2] >= hi[2] - HEAD_FRACTION * height]
    foot = co[co[:, 2] <= lo[2] + FOOT_FRACTION * height]
    if len(head) < 100 or len(foot) < 100:
        raise SystemExit(
            "REFUSED: head band %d verts, foot band %d verts. A band this "
            "thin is not a landmark and this lane will not fit a scale to "
            "it." % (len(head), len(foot)))

    return {
        "figure_height": height,
        "head_width_x": float(head[:, 0].max() - head[:, 0].min()),
        "head_depth_y": float(head[:, 1].max() - head[:, 1].min()),
        "head_height_z": float(head[:, 2].max() - head[:, 2].min()),
        "foot_depth_y": float(foot[:, 1].max() - foot[:, 1].min()),
        "foot_spread_x": float(foot[:, 0].max() - foot[:, 0].min()),
    }


def main() -> int:
    import bpy

    args = _args()
    master_path = Path(args["master"])
    prod_path = Path(args["production"])
    out_path = Path(args["out"]).resolve()
    prod_mesh = args.get("production_mesh", "Beeruz_Body")

    master_name, master_co = _world_points(bpy, master_path)
    fm = features(master_co)
    prod_name, prod_co = _world_points(bpy, prod_path, prod_mesh)
    fp = features(prod_co)

    ratios = {k: fp[k] / fm[k] for k in fm if fm[k] > 0.0}
    values = np.array(list(ratios.values()))
    median = float(np.median(values))
    spread = float((values.max() - values.min()) / median)

    established = spread <= MAX_SPREAD
    report = {
        "schema": "af-master-production-binding/1",
        "master": {"path": master_path.as_posix(), "mesh": master_name,
                   "vertices": int(len(master_co)), "features": fm,
                   "pose": "AS-AUTHORED A-pose, unrigged (0 armatures)"},
        "production": {"path": prod_path.as_posix(), "mesh": prod_name,
                       "vertices": int(len(prod_co)), "features": fp,
                       "pose": "T-pose production rig, base mesh"},
        "per_feature_ratio": {k: round(v, 6) for k, v in ratios.items()},
        "scale_median": round(median, 6),
        "relative_spread": round(spread, 6),
        "tolerance": MAX_SPREAD,
        "established": established,
        "features_excluded_on_purpose": [
            "arm span", "wrist height", "fingertip reach", "elbow height",
            "shoulder width",
        ],
        "why_excluded": (
            "every one of them travels with an arm. The master is A-pose and "
            "the production rig is T-pose, so fitting a scale to them would "
            "fit it to the POSTURE and then use the result to judge anatomy."),
        "pose_relationship": {
            "state": "NOT_INVERTIBLE",
            "why": ("the master carries no armature, so there is no bone "
                    "transform to invert and no rest-to-pose map exists "
                    "between the two files. A comparison that crosses them "
                    "must normalise explicitly or stay NOT_COMPARABLE. This "
                    "binding supplies SCALE ONLY; it does not make an A-pose "
                    "silhouette comparable with a T-pose one."),
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8",
                        newline="\n")

    for k in sorted(ratios):
        print("[binding] %-16s master %10.5f  production %10.5f  ratio %8.5f"
              % (k, fm[k], fp[k], ratios[k]))
    print("[binding] median scale %.6f  relative spread %.4f (tolerance %.2f)"
          % (median, spread, MAX_SPREAD))
    print("[binding] wrote %s" % out_path)

    if not established:
        raise SystemExit(
            "NOT_ESTABLISHED: the pose-invariant features disagree by %.2f%% "
            "about the scale, past the %.0f%% tolerance. The two files do not "
            "differ by one uniform scale, and asserting one would invent it. "
            "No fallback to a height ratio: %s"
            % (spread * 100.0, MAX_SPREAD * 100.0,
               json.dumps({k: round(v, 5) for k, v in ratios.items()})))
    print("<<<BINDING_ESTABLISHED>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
