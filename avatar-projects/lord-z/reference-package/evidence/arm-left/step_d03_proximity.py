"""PROXIMITY SIGNAL for the cross-body corrective (read-only, the pose the candidate is in NOW).  Models the runtime activation that is planned: a proximity contact
RECEIVER fixed to the chest (a sphere at the front of the chest muscle on each side) and a contact SENDER fixed to the upper arm (a sphere on the arm shaft).  Reports,
per side, the distance between the two centres and the proximity value a receiver of radius R would report for a sender of radius r: 1 - (distance - r) / R, clamped
to 0..1.  Positions are fixed in their bones (UpperChest, UpperArm), so they move exactly as two components parented to those bones would.
ARGS: out=<json, new>  label=<name>  [along_mm=155 sender position along the upper arm]  [r_mm=66]  [R_mm=150]"""
import numpy as np
from mathutils import Vector
OUT = D / "candidate"; dst = OUT / str(ARGS["out"]); assert not dst.exists()
arm = bpy.data.objects["ARM_A_Armature"]
along, r, R = float(ARGS.get("along_mm", 155.0)) / 1000, float(ARGS.get("r_mm", 66.0)) / 1000, float(ARGS.get("R_mm", 150.0)) / 1000
rep = {"schema": "lead-arm-candidate-proximity/1", "label": str(ARGS.get("label", "")), "pose": str(STATE.get("pose_label", "")), "sender": {"bone": "<Side>UpperArm", "along_shaft_mm": along * 1000, "radius_mm": r * 1000},
       "receiver": {"bone": "UpperChest", "rest_position_m": "(+-0.070, -0.105, 1.290)", "radius_mm": R * 1000}, "sides": {}}
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    ub, cb = arm.pose.bones[side + "UpperArm"], arm.pose.bones["UpperChest"]
    rb, rc = arm.data.bones[side + "UpperArm"], arm.data.bones["UpperChest"]
    s_rest = Vector(rb.head_local) + (Vector(rb.tail_local) - Vector(rb.head_local)).normalized() * along
    c_rest = Vector((sg * 0.070, -0.105, 1.290))
    s_pose = ub.matrix @ rb.matrix_local.inverted() @ s_rest
    c_pose = cb.matrix @ rc.matrix_local.inverted() @ c_rest
    d = (s_pose - c_pose).length
    rep["sides"][side] = {"centre_distance_mm": round(d * 1000, 1), "proximity_0_to_1": round(float(np.clip(1 - (d - r) / R, 0, 1)), 3)}
dst.write_text(json.dumps(rep, indent=1))
