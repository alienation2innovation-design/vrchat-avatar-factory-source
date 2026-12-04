"""POSE the unchanged original and the separate candidate IDENTICALLY (the same anatomical rotation, each about its own joints), both sides at once.  Only pose-bone
rotations of the two armatures are set; rest data, meshes and weights are not touched, and pose=neutral clears everything again.
Axes come from each side's own surface (upper-arm and forearm shaft directions of the design file), so both rigs are asked for the same movement:
  raise_side=<deg>   upper arm lifted sideways        raise_front=<deg>  upper arm lifted forward        elbow=<deg>   flexion about the axis the two shafts define
  twist=<deg>        forearm twist, half on the lower arm and half at the wrist (as the humanoid distributes it)   wrist=<deg>   + flexion, - extension
  fist=<0..1>        every finger joint curled toward the palm        cross=<deg>   upper arm swung toward the midline about the vertical (after a raise)
ARGS: any of the above, design=<npz>"""
import numpy as np
from mathutils import Quaternion, Vector, Matrix
Z = np.load(D.parent / "diagnosis" / str(ARGS.get("design", "design_a3_full.npz")), allow_pickle=True)
UP, FWD = np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
unit = lambda v: v / np.linalg.norm(v)
g = lambda k: float(ARGS.get(k, 0.0))
arms = [o for o in (bpy.data.objects.get("Armature"), bpy.data.objects.get("ARM_A_Armature")) if o]
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
for arm in arms:
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
    for side in ("Left", "Right"):
        if str(ARGS.get("only", "")) and str(ARGS.get("only")).lower() != side.lower():
            continue                                                     # one arm at a time (a cross-body reach of both arms at once only measures the arms hitting each other)
        ud, fd = Z["%s_ud" % side], Z["%s_fd" % side]
        bone = arm.data.bones
        hb = lambda n: np.array(bone[side + n].head_local)
        wide = hb("IndexProximal") - hb("LittleProximal"); wide = unit(wide - fd * (wide @ fd))
        palm_n = unit(np.cross(wide, fd)) * (1.0 if side == "Left" else -1.0)       # sign checked below against the thumb: flexion must carry the fingers toward the palm side

        def local(name, axis_world, deg):
            R = np.array(bone[side + name].matrix_local)[:3, :3]
            return Quaternion(Vector((R.T @ unit(axis_world)).tolist()), np.radians(deg))

        q_up = Quaternion((1, 0, 0, 0))
        if g("raise_side"):
            q_up = local("UpperArm", np.cross(ud, UP), g("raise_side")) @ q_up
        if g("raise_front"):
            q_up = local("UpperArm", np.cross(ud, FWD), g("raise_front")) @ q_up
        if g("cross"):                                                   # toward the body's midline, about the vertical, after the raise
            q_up = local("UpperArm", UP * (-1.0 if side == "Left" else 1.0), g("cross")) @ q_up
        if g("raise_side") > 60 and str(ARGS.get("clavicle", "1")) not in ("0", "0.0"):
            # above about 60 degrees a real shoulder girdle lifts too: a third of the remainder goes to the collar bone (the same rule for both rigs)
            cl = (g("raise_side") - 60.0) / 3.0
            cdir = unit(np.array(bone[side + "Shoulder"].tail_local) - np.array(bone[side + "Shoulder"].head_local))
            arm.pose.bones[side + "Shoulder"].rotation_quaternion = local("Shoulder", np.cross(cdir, UP), cl)
            q_up = local("UpperArm", np.cross(ud, UP), g("raise_side") - cl)
            if g("raise_front"):
                q_up = local("UpperArm", np.cross(ud, FWD), g("raise_front")) @ q_up
        if g("cross") and g("protract"):
            # a real reach across the chest brings the shoulder girdle forward with it: `protract` degrees of the cross are taken by the collar bone (about the vertical),
            # the upper arm takes the rest; the same rule for both rigs
            arm.pose.bones[side + "Shoulder"].rotation_quaternion = local("Shoulder", UP * (-1.0 if side == "Left" else 1.0), g("protract"))
            q_up = Quaternion((1, 0, 0, 0))
            if g("raise_front"):
                q_up = local("UpperArm", np.cross(ud, FWD), g("raise_front")) @ q_up
            q_up = local("UpperArm", UP * (-1.0 if side == "Left" else 1.0), g("cross") - g("protract")) @ q_up
        arm.pose.bones[side + "UpperArm"].rotation_quaternion = q_up
        hinge = unit(np.cross(ud, fd))
        # p02 (2026-11-18): p01 turned BOTH forearms in the same rotational sense about their own (mirrored) shafts and bent both wrists about their own (mirrored)
        # knuckle lines, so the two sides did OPPOSITE movements: measured on v013 and on the original alike (hand_orientation_v013.jsonl), twist=+60 pronated the
        # left forearm and supinated the right, wrist=+30 flexed the right wrist and extended the left.  Here + twist is PRONATION on both sides and + wrist is FLEXION
        # (fingers toward the palm) on both sides.  NOT YET RUN: to be confirmed with h02_hand_orientation.py before any capture relies on it.
        tw = g("twist") * (1.0 if side == "Left" else -1.0); wr = g("wrist") * (-1.0 if side == "Left" else 1.0)
        arm.pose.bones[side + "LowerArm"].rotation_quaternion = local("LowerArm", fd, tw / 2.0) @ local("LowerArm", hinge, g("elbow"))
        arm.pose.bones[side + "Hand"].rotation_quaternion = local("Hand", fd, tw / 2.0) @ local("Hand", wide, wr)
        if g("fist"):
            for f in FINGERS:
                for seg in ("Proximal", "Intermediate", "Distal"):
                    n = side + f + seg
                    b = bone[n]
                    d = unit(np.array(b.tail_local) - np.array(b.head_local))
                    ax = unit(np.cross(d, palm_n)) if f != "Thumb" else unit(np.cross(d, unit(np.cross(palm_n, wide))))
                    arm.pose.bones[n].rotation_quaternion = local(f + seg, ax, -75.0 * g("fist") * (0.6 if f == "Thumb" else 1.0))
# CHEST HELPER (hypothesis H1): when a figure has <Side>ChestHelper bones, each is turned about the VERTICAL by `helper` times the swing of its upper arm about the
# vertical (the twist part of the arm's posed direction change about the up axis: the cross-body component; a pure raise has none).  This is what one runtime rotation
# constraint limited to that axis is meant to do; here it is computed, so it is a SIMULATION of that rule, not proof the runtime does it.
HK = float(ARGS.get("helper", 1.0))
for arm in arms:
    for side in ("Left", "Right"):
        hb_ = arm.pose.bones.get(side + "ChestHelper")
        if hb_ is None:
            continue
        hb_.rotation_mode = "QUATERNION"; hb_.rotation_quaternion = (1, 0, 0, 0)
        if str(ARGS.get("only", "")) and str(ARGS.get("only")).lower() != side.lower():
            continue
        bpy.context.view_layer.update()
        ub = arm.pose.bones[side + "UpperArm"]
        rest_dir = np.array(arm.data.bones[side + "UpperArm"].y_axis); posed_dir = np.array((ub.matrix.to_3x3() @ Vector((0, 1, 0))))
        a0 = np.arctan2(rest_dir[1], rest_dir[0]); a1 = np.arctan2(posed_dir[1], posed_dir[0])        # heading of the arm about the vertical, rest and posed
        yaw = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        horiz = float(np.hypot(posed_dir[0], posed_dir[1]))                                              # near the vertical the heading is undefined: fade the rule out
        yaw *= float(np.clip((horiz - 0.15) / 0.35, 0.0, 1.0))
        Rb = np.array(arm.data.bones[side + "ChestHelper"].matrix_local)[:3, :3]
        hb_.rotation_quaternion = Quaternion(Vector((Rb.T @ UP).tolist()), HK * yaw)
        STATE.setdefault("helper_yaw_deg", {})[arm.name + ":" + side] = round(float(np.degrees(HK * yaw)), 2)
# CROSS-BODY CORRECTIVE SHAPES: shape keys `ARM_A_CrossBody_<Side>` on the candidate body.  Their value is `corrective` (0..1) when given; otherwise it is computed
# from a PROXIMITY signal that models the planned runtime activation: a contact receiver fixed to the chest (sphere, radius R, at the front of the chest muscle) and a
# contact sender fixed to the upper arm (sphere, radius r, `along` the shaft): proximity = 1 - (distance - r) / R, clamped; value = (proximity - p0) / (p1 - p0),
# clamped (a linear remap an animator can do).  This is a SIMULATION of that activation computed from the pose; it is not proof the runtime does it.
PROX = {"along_mm": 155.0, "r_mm": 66.0, "R_mm": 150.0, "receiver_rest_m": (0.070, -0.105, 1.290), "p0": float(ARGS.get("p0", 0.50)), "p1": float(ARGS.get("p1", 0.72))}
STATE["corrective_value"] = {}; STATE["proximity"] = {}
bo_ = bpy.data.objects.get("ARM_A_Body"); ao_ = bpy.data.objects.get("ARM_A_Armature")
if bo_ is not None and ao_ is not None and bo_.data.shape_keys:
    bpy.context.view_layer.update()
    for side, sg_ in (("Left", 1.0), ("Right", -1.0)):
        kb_ = bo_.data.shape_keys.key_blocks.get("ARM_A_CrossBody_" + side)
        rb_, rc_ = ao_.data.bones[side + "UpperArm"], ao_.data.bones["UpperChest"]
        s_rest = Vector(rb_.head_local) + (Vector(rb_.tail_local) - Vector(rb_.head_local)).normalized() * (PROX["along_mm"] / 1000)
        c_rest = Vector((sg_ * PROX["receiver_rest_m"][0], PROX["receiver_rest_m"][1], PROX["receiver_rest_m"][2]))
        dist_ = ((ao_.pose.bones[side + "UpperArm"].matrix @ rb_.matrix_local.inverted() @ s_rest) - (ao_.pose.bones["UpperChest"].matrix @ rc_.matrix_local.inverted() @ c_rest)).length
        prox = float(np.clip(1 - (dist_ - PROX["r_mm"] / 1000) / (PROX["R_mm"] / 1000), 0, 1))
        STATE["proximity"][side] = round(prox, 3)
        if kb_ is None:
            continue
        val = float(ARGS["corrective"]) if "corrective" in ARGS else float(np.clip((prox - PROX["p0"]) / (PROX["p1"] - PROX["p0"]), 0, 1))
        kb_.value = val
        STATE["corrective_value"][side] = round(val, 3)
        # SECOND STAGE `ARM_A_CrossBodyDeep_<Side>`: the same proximity signal, a later range (q0..q1): it adds give only at the far end of the reach.
        kd_ = bo_.data.shape_keys.key_blocks.get("ARM_A_CrossBodyDeep_" + side)
        if kd_ is not None:
            auto_ = float(np.clip((prox - float(ARGS.get("q0", 0.86))) / (float(ARGS.get("q1", 1.0)) - float(ARGS.get("q0", 0.86))), 0, 1))
            dv_ = float(ARGS["deep"]) if "deep" in ARGS else (0.0 if ("corrective" in ARGS and float(ARGS["corrective"]) == 0.0) else auto_)
            kd_.value = dv_
            STATE.setdefault("corrective_deep_value", {})[side] = round(dv_, 3)
bpy.context.view_layer.update()
STATE["pose_label"] = ", ".join("%s %g" % (k, g(k)) for k in ("raise_side", "raise_front", "cross", "protract", "elbow", "twist", "wrist", "fist") if g(k)) or "neutral"
if any(STATE["corrective_value"].values()):
    STATE["pose_label"] += " | corrective shape " + ", ".join("%s %.2f" % kv for kv in STATE["corrective_value"].items() if kv[1])
if str(ARGS.get("only", "")):
    STATE["pose_label"] += " (%s arm only)" % str(ARGS.get("only"))
if str(ARGS.get("clavicle", "1")) in ("0", "0.0") and g("raise_side") > 60:
    STATE["pose_label"] += ", no collar-bone share"
