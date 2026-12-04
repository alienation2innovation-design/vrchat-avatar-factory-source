"""Blender-side elbow deformation comparison about the AUTHORED hinge (not the rest-triangle normal). READ ONLY.

    blender -b --factory-startup --python hinge_deform_metrics.py -- --blend X --hinge hinge_chain.json --out metrics.json

The elbow_common machinery derives its flexion axis from cross(upper, lower); this stage replaces that axis with the authored
hinge (signed so a positive rotation closes the elbow) so base, OPT-1 and OPT-2 are compared under the SAME definition of the
bend. Numpy linear-blend skinning validated by elbow_common against the evaluated mesh; ROI = 140 mm around the elbow bone.
This measures crossings/folds/area ratios only. It is NOT the motion certificate and NOT a visual verdict.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
hinge = json.loads(Path(A["hinge"]).read_text())
import elbow_common as C
from blender_scripts.qa import arm_deformation_board as B

_orig = B._derive_axes


def _patched(arm, side, names):
    ax = _orig(arm, side, names) if False else None
    bones = arm.data.bones
    upper, lower = bones[names["upper"]], bones[names["lower"]]
    Ai3 = np.linalg.inv(np.array(arm.matrix_world)[:3, :3])
    h = Vector((Ai3 @ np.array(hinge["sides"][side]["hinge_world"])).tolist()).normalized()
    wrist = lower.tail_local
    probe = (Matrix.Rotation(math.radians(10.0), 4, h) @ (wrist - lower.head_local)) + lower.head_local
    if (probe - upper.head_local).length > (wrist - upper.head_local).length:
        h = -h
    return {"flex_axis": tuple(h), "authored_hinge": True}


B._derive_axes = _patched
blend = Path(A["blend"]).resolve()
rig = C.Rig(blend)
C.rig = rig
C.ROI.clear()
C.build_roi()
res = {}
for side in ("Left", "Right"):
    vs = C.ROI[side]["vset"]
    for deg in (30, 60, 90, 120):
        mats = rig.pose_authored(side, deg)
        P = rig.rest.copy()
        P[vs] = rig.skin(rig.W0, mats, vs)
        res["flex%d|%s" % (deg, side)] = C.metrics(side, P, rig.rest)
    rig.clear_pose()
    res["neutral_crossings|%s" % side] = len(C.ROI[side]["neutral_pairs"])
# where is the wrist after an authored flexion, relative to the plane containing the neutral chain? (Blender-side path)
paths = {}
for side in ("Left", "Right"):
    S = rig.sides[side]
    pts = {}
    for deg in (0, 30, 60, 90, 120):
        rig.clear_pose() if deg == 0 else rig.pose_authored(side, deg)
        w = (rig.Aw @ np.append(np.array(rig.arm.pose.bones[S["names"]["hand"]].head), 1.0))[:3]
        pts[deg] = w
    h_w = np.array(hinge["sides"][side]["hinge_world"])
    e = S["el"]
    paths[side] = {str(d): round(float((p - e) @ h_w * 1000), 4) for d, p in pts.items()}
    rig.clear_pose()
res["wrist_offset_along_authored_hinge_mm_by_authored_flexion"] = paths
Path(A["out"]).write_text(json.dumps({"blend": str(blend), "metrics": res}, indent=1), encoding="utf-8")
print("<<<METRICS_OK>>>")
for k, v in res.items():
    print(k, json.dumps(v)[:400])
