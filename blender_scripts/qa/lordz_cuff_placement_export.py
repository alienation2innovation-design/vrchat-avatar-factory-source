"""READ-ONLY: classify the protected hand of the exact approved body and export cuff-versus-hand geometry for rest and every pose.

    blender -b <blend with Beeruz_Body, Beeruz_Armature and the cuff object> --python lordz_cuff_placement_export.py -- <spec.json>

spec: {"cuff_object": "Garment_Cuff_Left", "side": "Left", "npz": <out.npz>, "classification": <out.json>, "poses": [names of cuff_hand_clearance.POSES],
       "axis_projection": {"path": <candidate04 projection.json>, "entry": 0|1}}

What it does (nothing is saved back to the blend):
  1. FRAME.  The rig's elbow->wrist bone line is not this arm's geometric axis (it runs along one edge of the wrist), so the wrist is measured about the forearm's own centre
     line as recorded by the approved appearance authoring (candidate04 projection.json `cuffs[entry]`), through the foot of the wrist joint.
  2. PROTECTED BOUNDARY, per 5-degree sector, at 1 mm stations: where the skin first stands 1.2 x its own wrist radius off the wrist centre going distally (the rig's hand
     weight blends over 60 mm and is useless as a visual boundary; poses are measured separately).
  3. CLASSIFY the body triangles: distal of that boundary (or weighted >= 0.5 to the hand and digits) is PROTECTED, labelled wrist_crease (within 2 mm of the boundary) /
     fingers / thumb_root / palm_heel / dorsal_hand (palm side by the rig's own palm normal).  Per-class triangle counts and hashes bind the classification.
  4. For rest and each pose the armature is posed, the depsgraph evaluated and the body (region subset) and cuff written in millimetres; the exact BVH triangle overlap of the cuff
     against the protected triangles is counted here.
Writes <npz> (arrays) and <classification> (binding record).
"""
import hashlib
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
SIDE = SPEC["side"]
CLASSES = ("palm_heel", "dorsal_hand", "thumb_root", "fingers", "wrist_crease")
SECTORS = 72
WEIGHT_THRESHOLD = 0.25
arm = bpy.data.objects["Beeruz_Armature"]
body = bpy.data.objects["Beeruz_Body"]
cuff = bpy.data.objects[SPEC["cuff_object"]]
X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")


def reset_pose():
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()


def apply_pose(items):
    for bone, axis, deg in items:
        pb = arm.pose.bones[bone]
        head = arm.matrix_world @ Vector(pb.head)
        if isinstance(axis, str):
            a = (arm.matrix_world.to_3x3() @ (Vector(pb.tail) - Vector(pb.head))).normalized()
            if axis == "palm":
                fl = a.cross(Z).normalized()
                axis_v = a.cross(fl).normalized()
            else:
                axis_v = a if axis == "axis" else a.cross(Z).normalized()
        else:
            axis_v = axis
        R_ = Matrix.Rotation(math.radians(deg), 4, axis_v)
        T_ = Matrix.Translation(head)
        pb.matrix = arm.matrix_world.inverted() @ (T_ @ R_ @ T_.inverted()) @ arm.matrix_world @ pb.matrix
        bpy.context.view_layer.update()


def pose_items(name):
    """The pose definitions of lordz_garment_poses.py (same axes and signs) for the measured side, plus radial/ulnar deviation."""
    s = 1.0 if SIDE == "Left" else -1.0
    low, hand = f"{SIDE}LowerArm", f"{SIDE}Hand"
    if name == "rest":
        return []
    if name.startswith("wrist_flexion_"):
        return [(hand, "flex", float(name.split("_")[-1]))]
    if name.startswith("wrist_extension_"):
        return [(hand, "flex", -float(name.split("_")[-1]))]
    if name == "forearm_twist_50":
        return [(low, "axis", 50.0)]
    if name in ("wrist_deviation_radial_20", "wrist_deviation_ulnar_20"):
        return [(hand, "palm", 20.0 * DEV_SIGN * (1.0 if "radial" in name else -1.0))]
    if name == "fist":
        return [(f"{SIDE}{dg}{link}", "flex", ang) for dg in DIGITS for link, ang in
                (("Proximal", 80.0 if dg != "Thumb" else 30.0), ("Intermediate", 95.0 if dg != "Thumb" else 40.0), ("Distal", 70.0 if dg != "Thumb" else 35.0))]
    if name == "finger_spread":
        return [(f"{SIDE}{dg}Proximal", "palm", ang * s) for dg, ang in (("Index", -12.0), ("Middle", -4.0), ("Ring", 4.0), ("Little", 12.0))]
    raise SystemExit(f"unknown pose {name}")


def bone_head(name):
    return arm.matrix_world @ arm.data.bones[name].head_local


def bone_tail(name):
    return arm.matrix_world @ arm.data.bones[name].tail_local


def group_weight(names_):
    out = np.zeros(len(body.data.vertices))
    ids = [g.index for g in body.vertex_groups if g.name in names_]
    for v in body.data.vertices:
        out[v.index] = sum(g.weight for g in v.groups if g.group in ids)
    return out


# ---- rest geometry --------------------------------------------------------------------------------------------------------------------------------
reset_pose()
dg = bpy.context.evaluated_depsgraph_get()
ev = body.evaluated_get(dg)
me = ev.to_mesh()
V = np.array([tuple(body.matrix_world @ v.co) for v in me.vertices]) * 1000.0
VN = np.array([tuple(body.matrix_world.to_3x3() @ v.normal) for v in me.vertices])
me.calc_loop_triangles()
T = np.array([t.vertices[:] for t in me.loop_triangles])
TP = np.array([t.polygon_index for t in me.loop_triangles])
ev.to_mesh_clear()

# ---- 1. the frame ---------------------------------------------------------------------------------------------------------------------------------
Jb = np.array(tuple(bone_head(f"{SIDE}Hand"))) * 1000.0
ub = np.array(tuple((bone_head(f"{SIDE}Hand") - bone_head(f"{SIDE}LowerArm")).normalized()))
if SPEC.get("axis_projection"):
    cf = json.load(open(SPEC["axis_projection"]["path"]))["cuffs"][SPEC["axis_projection"]["entry"]]
    um = np.array(cf["axis"], float)
    um /= np.linalg.norm(um)
    if um @ ub < 0:
        um = -um
    p0 = np.array(cf["origin"], float) * 1000.0
    Jm = p0 + um * ((Jb - p0) @ um)
    frame_source = "candidate04 projection.json cuffs[%d] centre line through the foot of the wrist joint" % SPEC["axis_projection"]["entry"]
else:
    um, Jm, frame_source = ub, Jb, "rig elbow->wrist bone line (not the geometric axis; use axis_projection)"
axis_vs_bone_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(um @ ub)))))
hm = np.cross(um, [0.0, 1.0, 0.0])
hm /= np.linalg.norm(hm)
km = np.cross(um, hm)

names = [g.name for g in body.vertex_groups]
hand_names = {n for n in names if n.startswith(SIDE) and ("Hand" in n or any(d in n for d in DIGITS))}
digit_names = {n for n in names if n.startswith(SIDE) and any(d in n for d in DIGITS if d != "Thumb")}
thumb_names = {n for n in names if n.startswith(SIDE) and "Thumb" in n}
w_hand, w_dig, w_thumb = group_weight(hand_names), group_weight(digit_names), group_weight(thumb_names)
arm_names = {n for n in names if n.startswith(SIDE) and not any(b in n for b in ("UpperArm", "Shoulder", "Leg", "Foot", "Toe", "Breast", "Clav"))}
w_arm = group_weight(arm_names)

# ---- 2. the protected boundary per sector at 1 mm ----------------------------------------------------------------------------------------------
# The skin passes from the forearm to the hand gradually in the rig, and the Hand bone's own weight (digits excluded) rises smoothly from 0.2 at -20 mm to 0.6 at 0 mm.  The hand
# begins, per 5-degree sector, where that weight first reaches 0.25 going distally (median over +-6 mm stations and +-3 sectors, sampled every 1 mm): about -14 mm from the joint,
# the same place the skin visibly flares.  Thumb-root skin is weighted to the thumb bones, not to the Hand bone, and is protected separately in step 3 whatever the boundary says.
w_hand_only = group_weight({f"{SIDE}Hand"})
Vq = V - Jm
vst = Vq @ um
vrad = np.linalg.norm(Vq - np.outer(vst, um), axis=1)
vth = np.arctan2(Vq @ km, Vq @ hm)
vsec = (((vth + math.pi) / (2 * math.pi) * SECTORS).astype(int)) % SECTORS
ST = np.arange(-60.0, 41.0, 1.0)
usable = (w_arm >= 0.5) & (vrad < 100.0)
boundary = np.full(SECTORS, np.nan)
for j in range(SECTORS):
    wedge = usable & (np.minimum((vsec - j) % SECTORS, (j - vsec) % SECTORS) <= 3)
    med = np.full(len(ST), np.nan)
    for i, st_ in enumerate(ST):
        m = wedge & (np.abs(vst - st_) <= 6.0)
        if m.sum() >= 2:
            med[i] = np.median(w_hand_only[m])
    for i in range(1, len(ST)):
        if np.isfinite(med[i]) and np.isfinite(med[i - 1]) and med[i - 1] < WEIGHT_THRESHOLD <= med[i]:
            boundary[j] = ST[i - 1] + (WEIGHT_THRESHOLD - med[i - 1]) / (med[i] - med[i - 1]) * (ST[i] - ST[i - 1])
            break
n_missing = int((~np.isfinite(boundary)).sum())
ok_idx = np.where(np.isfinite(boundary))[0]
if len(ok_idx) >= 8:
    boundary = np.interp(np.arange(SECTORS), ok_idx, boundary[ok_idx], period=SECTORS)
cs = np.array([np.nanmedian([boundary[(j + d) % SECTORS] for d in (-2, -1, 0, 1, 2)]) for j in range(SECTORS)])
lat = np.zeros(2)


# ---- 3. classify the protected triangles ---------------------------------------------------------------------------------------------------------
def palm_normal_left():
    hd = (bone_tail("LeftHand") - bone_head("LeftHand")).normalized()
    ih, lh = bone_head("LeftIndexProximal"), bone_head("LeftLittleProximal")
    n = hd.cross(lh - ih).normalized()
    ip = (bone_tail("LeftIndexProximal") - bone_head("LeftIndexProximal")).normalized()
    curl = bone_tail("LeftIndexDistal") - ih
    curl -= ip * curl.dot(ip)
    if curl.dot(n) > 0:
        n = -n
    return n


nl = palm_normal_left()
n_palm = nl if SIDE == "Left" else Vector((-nl.x, nl.y, nl.z)).normalized()
npm = np.array(tuple(n_palm))
hd_v = (bone_tail(f"{SIDE}Hand") - bone_head(f"{SIDE}Hand")).normalized()
thumb_dir = bone_head(f"{SIDE}ThumbProximal") - bone_head(f"{SIDE}Hand")
thumb_dir -= hd_v * thumb_dir.dot(hd_v)
a_pal = hd_v.cross(hd_v.cross(Z).normalized()).normalized()
DEV_SIGN = 1.0 if (a_pal.cross(hd_v)).dot(thumb_dir) > 0 else -1.0
pc = V[T].mean(1)
q = pc - Jm
st_c = q @ um
rad_c = np.linalg.norm(q - np.outer(st_c, um), axis=1)
th_c = np.arctan2(q @ km, q @ hm)
sec = (((th_c + math.pi) / (2 * math.pi) * SECTORS).astype(int)) % SECTORS
near = np.linalg.norm(pc - Jm, axis=1) < 260.0
tri_min_st = np.minimum.reduce([(V[T[:, i]] - Jm) @ um for i in range(3)])
crease_c = cs[sec]
tw_hand, tw_dig, tw_thumb = w_hand[T].mean(1), w_dig[T].mean(1), w_thumb[T].mean(1)
protected = near & (((tri_min_st >= crease_c) & (rad_c < 110.0)) | (tw_hand >= 0.5) | ((tw_thumb >= 0.3) & (rad_c < 110.0) & (st_c > -25.0)))
nrm = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
cls = np.zeros(len(T), int)
for i in np.where(protected)[0]:
    if tw_dig[i] >= 0.5:
        n_ = "fingers"
    elif tw_thumb[i] >= 0.3 and st_c[i] > -25.0:
        n_ = "thumb_root"
    elif tri_min_st[i] < crease_c[i] + 2.0 and tw_hand[i] < 0.5:
        n_ = "wrist_crease"
    elif float(nrm[i] @ npm) > 0:
        n_ = "palm_heel"
    else:
        n_ = "dorsal_hand"
    cls[i] = CLASSES.index(n_) + 1
region = near
vsel = np.unique(T[region])
remap = -np.ones(len(V), int)
remap[vsel] = np.arange(len(vsel))
Tr = remap[T[region]]
clsr = cls[region]

# ---- 4. rest and poses ----------------------------------------------------------------------------------------------------------------------------
arrays = {"tri": Tr.astype(np.int32), "tri_class": clsr.astype(np.int8), "axis": um, "origin": Jm, "rest_body_V": V[vsel].astype(np.float32), "boundary_mm": cs}
overlap = {}
for name in SPEC["poses"]:
    reset_pose()
    apply_pose(pose_items(name))
    dg = bpy.context.evaluated_depsgraph_get()
    eb = body.evaluated_get(dg)
    mb = eb.to_mesh()
    Vb = np.array([tuple(body.matrix_world @ v.co) for v in mb.vertices]) * 1000.0
    eb.to_mesh_clear()
    ec = cuff.evaluated_get(dg)
    mc = ec.to_mesh()
    mc.calc_loop_triangles()
    Vc = np.array([tuple(cuff.matrix_world @ v.co) for v in mc.vertices]) * 1000.0
    Fc = np.array([t.vertices[:] for t in mc.loop_triangles])
    ec.to_mesh_clear()
    Vp = Vb[vsel]
    ptris = Tr[clsr > 0]
    bh = BVHTree.FromPolygons([Vector(p / 1000.0) for p in Vp], [tuple(t) for t in ptris])
    bc = BVHTree.FromPolygons([Vector(p / 1000.0) for p in Vc], [tuple(t) for t in Fc])
    pairs = bc.overlap(bh)
    overlap[name] = {"pairs": len(pairs), "cuff_faces": len({a for a, b in pairs})}
    arrays[f"pairs__{name}"] = np.array(pairs, dtype=np.int32).reshape(-1, 2)
    arrays[f"V__{name}"] = Vp.astype(np.float32)
    arrays[f"cuffV__{name}"] = Vc.astype(np.float32)
    arrays[f"cuffF__{name}"] = Fc.astype(np.int32)
reset_pose()
np.savez_compressed(SPEC["npz"], **arrays)
poly_idx = {n: sorted(set(int(p) for p in TP[region][clsr == i + 1])) for i, n in enumerate(CLASSES)}
rec = {
    "schema": "af-cuff-placement-export/2", "side": SIDE, "cuff_object": SPEC["cuff_object"],
    "binding": {"fixture_kind": "approved_hand_and_wrist", "sectors": SECTORS, "wrist_profile_sampling_mm": 1.0,
                "body_rest_vertices_sha256": hashlib.sha256(np.ascontiguousarray(np.round(V, 3)).tobytes()).hexdigest(),
                "protected_classes": {n: {"triangles": int((clsr == i + 1).sum()), "polygons": len(poly_idx[n]), "sha256": hashlib.sha256(json.dumps(poly_idx[n]).encode()).hexdigest()}
                                      for i, n in enumerate(CLASSES)}},
    "frame": {"source": frame_source, "origin_mm": [float(x) for x in Jm], "axis": [float(x) for x in um], "h": [float(x) for x in hm], "k": [float(x) for x in km],
              "axis_vs_rig_bone_deg": round(axis_vs_bone_deg, 2)},
    "palm_normal": [float(x) for x in npm], "deviation_sign_radial": DEV_SIGN,
    "wrist_profile": {"method": "Hand-bone skin weight (digits excluded), median over +-6 mm stations and +-3 sectors, first crossing of %.2f going distally; thumb-root skin protected by thumb weight" % WEIGHT_THRESHOLD, "wrist_centre_lateral_correction_mm": [0.0, 0.0],
                      "stations_mm": [float(ST[0]), float(ST[-1]), 1.0], "protected_boundary_mm_from_joint_by_sector": [None if not np.isfinite(x) else round(float(x), 3) for x in cs],
                      "boundary_mean_mm": round(float(np.nanmean(cs)), 3), "boundary_min_mm": round(float(np.nanmin(cs)), 3), "boundary_max_mm": round(float(np.nanmax(cs)), 3),
                      "sectors_interpolated": n_missing, "axis_vs_rig_bone_deg": round(axis_vs_bone_deg, 2)},
    "bvh_overlap": overlap,
}
json.dump(rec, open(SPEC["classification"], "w"), indent=1)
print("EXPORT_DONE", {n: int((clsr == i + 1).sum()) for i, n in enumerate(CLASSES)}, "boundary min/mean/max", rec["wrist_profile"]["boundary_min_mm"], rec["wrist_profile"]["boundary_mean_mm"],
      rec["wrist_profile"]["boundary_max_mm"], "interpolated", n_missing)
