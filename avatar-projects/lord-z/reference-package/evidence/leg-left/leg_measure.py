"""READ-ONLY: both legs of one saved avatar file, each side from its own surface and joints (nothing mirrored, nothing saved).

    blender -b --factory-startup <file.blend> --python leg_measure.py -- --out <new.json> [--body Lord_Z_Base_Body] [--armature Armature]

Per side, in armature rest coordinates (X to the avatar's left, -Y forward, Z up):
  joints            hip, knee, ankle, toe joint heads; thigh and shin joint lengths; the knee joint's offset from the hip-ankle JOINT line (forward, outward)
  surface sections  horizontal sections of the skin that follows this leg (leg weight > 0.5, this side), every 20 mm: front, back, inner, outer, centre, depth, width
  surface landmarks the skin section at the knee joint's height, the lowest full section above the foot, the deepest calf section between them, the top thigh
                    section used (20 mm below the hip joint's height)
  stance            how far the ankle-level surface centre lies behind the thigh-top surface centre; the knee-level surface centre's offset from the line between
                    them (forward, outward); the lowest point of the foot
The file's sha256 is recorded; the output is refused if it exists.
"""
import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
arg = lambda k, d=None: argv[argv.index(k) + 1] if k in argv else d
out = Path(arg("--out"))
assert not out.exists(), "refusing to replace %s" % out
body = bpy.data.objects[arg("--body", "Lord_Z_Base_Body")]
arm = bpy.data.objects[arg("--armature", "Armature")]
src = Path(bpy.data.filepath)
me = body.data
n = len(me.vertices)
co = np.empty(n * 3)
(me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", co)
V = co.reshape(-1, 3)
to_arm = np.array(arm.matrix_world.inverted() @ body.matrix_world)
V = V @ to_arm[:3, :3].T + to_arm[:3, 3]
names = {g.index: g.name for g in body.vertex_groups}
W = {}
for v in me.vertices:
    for e in v.groups:
        W.setdefault(names[e.group], np.zeros(n))[v.index] = e.weight
B = arm.data.bones
res = {"schema": "af-leg-measure/1", "file": str(src), "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "body": body.name, "armature": arm.name, "vertices": n,
       "axes": "armature rest coordinates: X to the avatar's left, -Y forward, Z up; metres unless a name says mm", "sides": {}}
for S, sg in (("Left", 1.0), ("Right", -1.0)):
    hip, knee, ank, toe = (np.array(B[S + k].head_local) for k in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
    legw = sum(W.get(S + k, np.zeros(n)) for k in ("UpperLeg", "LowerLeg", "Foot", "Toes"))
    sel = (legw > 0.5) & (V[:, 0] * sg > 0.0)
    ax = ank - hip
    off = knee - (hip + ax * ((knee - hip) @ ax / (ax @ ax)))
    rows = []
    for z in np.arange(round(float(hip[2]) - 0.02, 3), float(ank[2]) + 0.019, -0.02):
        P = V[sel & (np.abs(V[:, 2] - z) < 0.01)]
        if len(P) < 12:
            continue
        f, b = float(P[:, 1].min()), float(P[:, 1].max())
        xi, xo = float((P[:, 0] * sg).min()), float((P[:, 0] * sg).max())
        rows.append({"z": round(float(z), 4), "n": int(len(P)), "front_y": round(f, 5), "back_y": round(b, 5), "inner_x_abs": round(xi, 5), "outer_x_abs": round(xo, 5),
                     "centre": [round(sg * (xi + xo) / 2, 5), round((f + b) / 2, 5), round(float(z), 4)], "depth_mm": round((b - f) * 1000, 2), "width_mm": round((xo - xi) * 1000, 2)})
    near = lambda z: min(rows, key=lambda r: abs(r["z"] - z))
    knee_sec = near(float(knee[2]))                                   # the skin section at the knee JOINT's height (what the surface does there; not a claim about the kneecap)
    ankle_sec = min(rows, key=lambda r: r["z"])                        # the lowest full section above the foot
    calf_sec = max([r for r in rows if ankle_sec["z"] < r["z"] < knee_sec["z"]], key=lambda r: r["depth_mm"])
    top_sec = rows[0]
    c_top, c_knee, c_ank = (np.array(r["centre"]) for r in (top_sec, knee_sec, ankle_sec))
    line = c_ank - c_top
    koff = c_knee - (c_top + line * ((c_knee - c_top) @ line / (line @ line)))
    foot = V[(legw > 0.5) & (V[:, 0] * sg > 0.0) & (V[:, 2] < ank[2])]
    res["sides"][S] = {
        "joints": {"hip": hip.round(6).tolist(), "knee": knee.round(6).tolist(), "ankle": ank.round(6).tolist(), "toes": toe.round(6).tolist(),
                   "thigh_joint_length_mm": round(float(np.linalg.norm(knee - hip)) * 1000, 3), "shin_joint_length_mm": round(float(np.linalg.norm(ank - knee)) * 1000, 3),
                   "knee_joint_forward_of_hip_ankle_joint_line_mm": round(float(-off[1]) * 1000, 3), "knee_joint_outward_of_hip_ankle_joint_line_mm": round(float(off[0] * sg) * 1000, 3),
                   "ankle_joint_behind_hip_joint_mm": round(float(ank[1] - hip[1]) * 1000, 3), "ankle_joint_outward_of_hip_joint_mm": round(float((ank[0] - hip[0]) * sg) * 1000, 3)},
        "surface_sections": rows,
        "surface_landmarks": {"thigh_top_section": top_sec, "section_at_knee_joint_height": knee_sec, "calf_deepest_section": calf_sec, "lowest_section_above_the_foot": ankle_sec},
        "stance": {"ankle_surface_centre_behind_thigh_top_surface_centre_mm": round(float(c_ank[1] - c_top[1]) * 1000, 2),
                   "knee_surface_centre_forward_of_the_surface_line_mm": round(float(-koff[1]) * 1000, 2), "knee_surface_centre_outward_of_the_surface_line_mm": round(float(koff[0] * sg) * 1000, 2),
                   "thigh_top_to_ankle_surface_centre_mm": round(float(np.linalg.norm(line)) * 1000, 2),
                   "foot_lowest_point_z": round(float(foot[:, 2].min()), 5) if len(foot) else None, "foot_front_most_y": round(float(foot[:, 1].min()), 5) if len(foot) else None,
                   "foot_back_most_y": round(float(foot[:, 1].max()), 5) if len(foot) else None},
        "leg_weighted_vertices_used": int(sel.sum())}
out.write_text(json.dumps(res, indent=1), encoding="utf-8")
print("written", out)
