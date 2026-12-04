"""SINGLE BLENDER WRITER: the DIAGNOSTIC_FEASIBILITY cuff scene (not a candidate, not approval, nothing retopologised or textured for production).

    blender -b <fixture base .blend> --python lordz_cuff_feasibility_scene.py -- <spec.json>

On a NEW file written from the approved hands/wrists base (the immutable fixture is untouched):
  * the rejected wrap/gem prototype objects are removed;
  * Cuff_Meshy_Fit_<Side>: the Meshy cuff GEOMETRY, copied rigidly (rotation about the axis + translation, no deformation, no scaling)
    onto the forearm so its distal rim sits at the measured wrist plane; legacy material DISABLED (neutral clay); rigid <Side>LowerArm weights;
  * NEGCTRL_LegacyLeaf_MeshyCuff_<Side>: the same Meshy cuff with its LEGACY LEAF texture, off to the side, labelled NEGATIVE CONTROL;
  * TARGET_AstralDiamond_cand04_Cuff_<Side>: the exact reviewed candidate04 cuff region with its own base map, off to the side, labelled TARGET.
Writes <out> and <out>.fit-report.json and <out>.owned.json.
"""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = SPEC["out"]
CANDIDATE_MODE = bool(SPEC.get("candidate_mode"))        # the file this runs on IS a candidate: no prototype removal and no rigid fit, only the labelled bench is added
body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]
report = {"sides": {}}
owned = {"objects": []}


def log(*a):
    print("[cuff-feas]", *a, flush=True)


# ---- 0. remove the rejected wrap/gem prototype ---------------------------------------------------------------------------
removed = []
for o in ([] if CANDIDATE_MODE else list(bpy.data.objects)):
    if o.name.startswith(("Garment_Cuff_", "Trim_Cuff_", "Ornament_Cuff_", "Garment_Wrap_")):
        removed.append(o.name)
        bpy.data.objects.remove(o, do_unlink=True)
report["removed_rejected_prototype_objects"] = removed


def mat_clay():
    m = bpy.data.materials.get("diag_clay") or bpy.data.materials.new("diag_clay")
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.62, 0.62, 0.66, 1)
    bsdf.inputs["Roughness"].default_value = 0.8
    m.diffuse_color = (0.62, 0.62, 0.66, 1)
    return m


def mat_image(name, image):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = image
    nt.links.new(tn.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    nt.nodes.active = tn
    return m


def text_label(name, text, loc, size=0.035, color=(1, 0.2, 0.2, 1)):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = text
    cu.size = size
    cu.align_x = "CENTER"
    ob = bpy.data.objects.new(name, cu)
    ob.location = Vector(loc)
    ob.rotation_euler = (math.radians(90), 0, 0)               # stands upright, readable from the front (-Y)
    m = bpy.data.materials.new(name + "_m")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = color
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = color
    m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.0
    cu.materials.append(m)
    bpy.context.scene.collection.objects.link(ob)
    owned["objects"].append({"object": name, "kind": "label"})
    return ob


def mesh_from(name, V, F, uv=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in V], [], F)
    me.update()
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        for p in me.polygons:
            for li in p.loop_indices:
                layer.data[li].uv = uv[li]
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


# ---- 1. read the Meshy cuff geometry and the legacy master texture (read-only appends) -------------------------------------
with bpy.data.libraries.load(SPEC["arm_source"], link=False) as (a, b):
    b.objects = [n for n in a.objects if n in ("MeshyCuff_Left", "MeshyCuff_Right", "MeshyArm_Left", "MeshyArm_Right")]
arm_src = {o.name.split("_")[1]: o for o in b.objects if o is not None and o.name.startswith("MeshyArm_")}
src = {o.name.split("_")[1]: o for o in b.objects if o is not None and o.name.startswith("MeshyCuff_")}
with bpy.data.libraries.load(SPEC["master"], link=False) as (a, b):
    b.images = [n for n in a.images if n == "Image_0"]
legacy_img = b.images[0]
# per-loop UVs of each Meshy cuff (they index the master's legacy texture)
src_geo = {}
for side, o in src.items():
    me = o.data
    V = np.array([tuple(o.matrix_world @ v.co) for v in me.vertices])
    F = [tuple(p.vertices) for p in me.polygons]
    uvl = me.uv_layers.active.data
    UV = [tuple(uvl[li].uv) for p in me.polygons for li in p.loop_indices]
    src_geo[side] = (V, F, UV)

# ---- 2. candidate04 cuff region (exact reviewed blend, read-only) ------------------------------------------------------------
import os
proj = json.load(open(SPEC["cand04_projection"]))
cand_geo = {}
with bpy.data.libraries.load(SPEC["cand04_blend"], link=False) as (a, b):
    b.objects = [n for n in a.objects if n == "Beeruz_Body"]
c04_body = [o for o in b.objects if o is not None][0]
c04_img = bpy.data.images.load(SPEC["cand04_base"])
c04_img.name = "cand04_diamond_base"
mw = c04_body.matrix_world
for side, entry in (("Left", 0), ("Right", 1)):
    cf = proj["cuffs"][entry]
    ax = np.array(cf["axis"])
    ax /= np.linalg.norm(ax)
    org = np.array(cf["origin"])
    me = c04_body.data
    keep = []
    for p in me.polygons:
        c = np.array(tuple(mw @ p.center)) - org
        t = float(c @ ax)
        if abs(t) <= 0.050 and np.linalg.norm(c - t * ax) < 0.085:
            keep.append(p.index)
    vmap, V, F, UV = {}, [], [], []
    uvl = me.uv_layers.active.data
    for pi in keep:
        p = me.polygons[pi]
        idx = []
        for vi in p.vertices:
            if vi not in vmap:
                vmap[vi] = len(V)
                V.append(tuple(mw @ me.vertices[vi].co))
            idx.append(vmap[vi])
        F.append(tuple(idx))
        UV += [tuple(uvl[li].uv) for li in p.loop_indices]
    cand_geo[side] = (np.array(V), F, UV, org, ax)

# ---- 3. fit each Meshy cuff rigidly onto the approved forearm/wrist ------------------------------------------------------
bw = arm.matrix_world
skin = np.array([tuple(body.matrix_world @ v.co) for v in body.data.vertices])


def bone_head(name):
    return np.array(tuple(bw @ arm.data.bones[name].head_local))


def rot_between(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def basis(u):
    h = np.cross(u, [0, 1, 0])
    h /= np.linalg.norm(h)
    return h, np.cross(u, h)


def section_axes(P, c, u):
    h, k = basis(u)
    q = np.stack([(P - c) @ h, (P - c) @ k], 1)
    w, vec = np.linalg.eigh(np.cov(q.T))
    major = vec[:, -1][0] * h + vec[:, -1][1] * k
    return major / np.linalg.norm(major), w


fit_objs = {}
for side in (() if CANDIDATE_MODE else ("Left", "Right")):
    J, E = bone_head(f"{side}Hand"), bone_head(f"{side}LowerArm")
    u = (J - E) / np.linalg.norm(J - E)                          # toward the hand
    plane_mm = SPEC["wrist_plane_mm"][side]
    RIM_PROXIMAL_MM = 1.0                                         # distal rim just proximal of the plane (the rule allows -2..+2)
    s_rim = plane_mm - RIM_PROXIMAL_MM
    P_rim = J + u * (s_rim / 1000.0)
    # forearm section centre 20 mm proximal of the rim (the narrow wrist), robust to the hand flare
    st = (skin - J) @ u * 1000.0
    rad = np.linalg.norm((skin - J) - np.outer((skin - J) @ u, u), axis=1)
    sel = (np.abs(st - (s_rim - 20)) < 4) & (rad < 0.08)
    h, k = basis(u)
    q = np.stack([(skin[sel] - J) @ h, (skin[sel] - J) @ k], 1)
    lo, hi = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)
    cen = J + h * (0.5 * (lo[0] + hi[0])) + k * (0.5 * (lo[1] + hi[1])) + u * ((s_rim - 20) / 1000.0)
    skin_major, _ = section_axes(skin[sel], cen, u)
    V, F, UV = src_geo[side]
    c0 = V.mean(0)
    w_, vec_ = np.linalg.eigh(np.cov((V - c0).T))
    a_p = vec_[:, -1]
    if a_p @ [0, 0, 1] > 0:
        a_p = -a_p                                                 # PCA direction toward the hand (first guess only)
    # the cuff's TRUE centre line: centroids of 5 mm slabs (the oval, flared sleeve is not symmetric about its PCA axis), least-squares line
    tp = (V - c0) @ a_p
    cents, tcs = [], []
    for t0 in np.arange(tp.min() + 0.012, tp.max() - 0.012, 0.005):          # the first and last 12 mm are the ragged rims
        m_ = (tp >= t0) & (tp < t0 + 0.005)
        if m_.sum() > 30:
            cents.append(V[m_].mean(0))
            tcs.append(t0 + 0.0025)
    cents = np.array(cents)
    cm = cents.mean(0)
    a_s = np.linalg.svd(cents - cm)[2][0]
    if a_s @ a_p < 0:
        a_s = -a_s
    t_s = (V - cm) @ a_s
    c_rim = cm + a_s * float(np.percentile(t_s, 99.5))                       # centre-line point at the mean distal rim (tips excluded)
    mid = V[np.abs(t_s - np.median(t_s)) < 0.004]
    src_major, _ = section_axes(mid, cm + a_s * float(np.median(t_s)), a_s)
    R1 = rot_between(a_s, u)
    src_major2 = R1 @ src_major
    # roll about u so the cuff's major section axis lines up with the wrist's (the smaller of the two equivalent rolls)
    ang = math.atan2(float(np.cross(src_major2, skin_major) @ u), float(src_major2 @ skin_major))
    if ang > math.pi / 2:
        ang -= math.pi
    elif ang < -math.pi / 2:
        ang += math.pi
    Ru = np.array(Matrix.Rotation(ang, 3, Vector(u)))
    R = Ru @ R1
    # the rim centre lies on the forearm axis at the plane; shift laterally by the measured wrist-section offset
    lat = (cen - J) - u * float((cen - J) @ u)
    Vn = (V - c_rim) @ R.T + P_rim + lat
    ao = arm_src[side]
    AV = np.array([tuple(ao.matrix_world @ v.co) for v in ao.data.vertices])
    AVn = (AV - c_rim) @ R.T + P_rim + lat
    armref = mesh_from(f"ARMREF_MeshyArm_Fit_{side}", AVn, [tuple(p_.vertices) for p_ in ao.data.polygons])
    armref.hide_viewport = True
    armref.hide_render = True
    owned["objects"].append({"object": armref.name, "kind": "hidden_standoff_reference"})
    ob = mesh_from(f"Cuff_Meshy_Fit_{side}", Vn, F)
    ob.data.materials.append(mat_clay())
    for p in ob.data.polygons:
        p.use_smooth = True
    vg = ob.vertex_groups.new(name=f"{side}LowerArm")
    vg.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
    md = ob.modifiers.new("Armature", "ARMATURE")
    md.object = arm
    ob["af_frame_origin"] = [float(x) for x in P_rim]
    ob["af_frame_axis_distal"] = [float(x) for x in u]
    ob["af_role"] = "DIAGNOSTIC_FEASIBILITY fit of the Meshy cuff geometry; legacy material disabled"
    fit_objs[side] = ob
    owned["objects"].append({"object": ob.name, "kind": "fitted_source_geometry"})
    # measurements of this rigid placement
    tn = (Vn - J) @ u * 1000.0
    rn = np.linalg.norm((Vn - J) - np.outer((Vn - J) @ u, u) - lat, axis=1) * 1000
    stations = []
    for s0 in range(int(s_rim) - 80, int(s_rim) + 1, 10):
        cs = (np.abs(tn - (s0 + 5)) < 5)
        ss = (st >= s0) & (st < s0 + 10) & (rad < 0.08)
        if cs.sum() > 20 and ss.sum() > 20:
            stations.append({"s_mm": [s0, s0 + 10], "cuff_outer_radius_mm_p95": round(float(np.percentile(rn[cs], 95)), 1),
                             "skin_radius_mm_p95": round(float(np.percentile(rad[ss] * 1000, 95)), 1)})
    report["sides"][side] = {
        "wrist_joint_world": [round(float(x), 5) for x in J], "forearm_axis_toward_hand": [round(float(x), 5) for x in u],
        "wrist_plane_mm_from_joint": plane_mm, "distal_rim_mm_from_joint": round(float(tn.max()), 2),
        "distal_rim_proximal_of_wrist_plane_mm": round(plane_mm - float(tn.max()), 2),
        "distal_rim_MEAN_proximal_of_wrist_plane_mm": round(plane_mm - float(np.percentile(tn, 99.5)), 2),
        "rim_note": "the first figure is the ragged saw-tooth TIPS (a source defect), the second the mean rim; the rule allows -2..+2 mm",
        "exposed_purple_forearm_gap_mm": round(max(0.0, plane_mm - float(tn.max())), 2),
        "rotation_deg_aligning_source_axis_to_forearm": round(math.degrees(math.acos(max(-1, min(1, float(a_s @ u))))), 2),
        "roll_about_axis_deg": round(math.degrees(ang), 2),
        "cuff_length_mm": round(float(tn.max() - tn.min()), 1),
        "proximal_end_mm_from_joint": round(float(tn.min()), 1),
        "lateral_offset_of_wrist_section_from_bone_axis_mm": round(float(np.linalg.norm(lat)) * 1000, 2),
        "frame": {"distal_rim_centre": [float(x) for x in (P_rim + lat)], "axis_toward_hand": [float(x) for x in u]},
        "rigid_motion": {"R": R.tolist(), "c_rim_source": [float(x) for x in c_rim], "P_rim_plus_lat": [float(x) for x in (P_rim + lat)]},
        "scaling": "none (rigid)", "deformation": "none", "radial_stations": stations,
        "legacy_texture_on_fitted_object": False}
    log(side, "rim", report["sides"][side]["distal_rim_proximal_of_wrist_plane_mm"], "mm proximal of plane; length", report["sides"][side]["cuff_length_mm"])

if CANDIDATE_MODE:
    g = bpy.data.objects["Garment_Cuff_Left"]
    side = "Left"
    J, E = bone_head(f"{side}Hand"), bone_head(f"{side}LowerArm")
    u = (J - E) / np.linalg.norm(J - E)
    GV = np.array([tuple(g.matrix_world @ v.co) for v in g.data.vertices])
    tn = (GV - J) @ u * 1000.0
    plane_mm = SPEC["wrist_plane_mm"][side]
    owned["objects"].append({"object": g.name, "kind": "candidate_cuff"})
    report["sides"][side] = {"wrist_plane_mm_from_joint": plane_mm, "distal_rim_mm_from_joint": round(float(tn.max()), 2),
                             "distal_rim_proximal_of_wrist_plane_mm": round(plane_mm - float(tn.max()), 2),
                             "distal_rim_MEAN_proximal_of_wrist_plane_mm": round(plane_mm - float(np.percentile(tn, 99.5)), 2),
                             "exposed_purple_forearm_gap_mm": round(max(0.0, plane_mm - float(tn.max())), 2),
                             "cuff_length_mm": round(float(tn.max() - tn.min()), 1), "faces": len(g.data.polygons),
                             "note": "measured on the candidate's own vertices against the wrist plane of the approved hand (10 mm-resolution plane; re-measure at 1 mm before approval)"}

# ---- 4. negative control and target on the bench beside each arm -----------------------------------------------------------
BENCH = {"Left": (1.0, 1.4), "Right": (-1.0, -1.4)}
for side in (("Left",) if CANDIDATE_MODE else ("Left", "Right")):
    sgn = 1.0 if side == "Left" else -1.0
    x_neg, x_tgt = BENCH[side]
    V, F, UV = src_geo[side]
    ctr = V.mean(0)
    ob = mesh_from(f"NEGCTRL_LegacyLeaf_MeshyCuff_{side}", V - ctr + np.array([x_neg, -0.02, 1.0]), F, UV)
    ob.data.materials.append(mat_image("legacy_leaf_texture_NEGATIVE_CONTROL", legacy_img))
    owned["objects"].append({"object": ob.name, "kind": "negative_control", "legacy_leaf_texture": True})
    text_label(f"LABEL_NEGCTRL_{side}", f"NEGATIVE CONTROL - legacy leaf - {side}", (x_neg, -0.02, 1.13), 0.016, (1.0, 0.15, 0.15, 1))
    V2, F2, UV2, org, ax = cand_geo[side]
    ob2 = mesh_from(f"TARGET_AstralDiamond_cand04_Cuff_{side}", V2 - org + np.array([x_tgt, -0.02, 1.0]), F2, UV2)
    ob2.data.materials.append(mat_image("cand04_diamond_base_TARGET", c04_img))
    owned["objects"].append({"object": ob2.name, "kind": "target_reference"})
    text_label(f"LABEL_TARGET_{side}", f"TARGET - Astral Diamond candidate04 - {side}", (x_tgt, -0.02, 1.13), 0.016, (0.2, 1.0, 0.4, 1))
    text_label(f"LABEL_FIT_{side}", (f"CANDIDATE (not approved) - Meshy geometry retopologised, exact candidate04 appearance - {side}" if CANDIDATE_MODE else f"FEASIBILITY FIT - Meshy geometry, legacy material disabled - {side}"), (sgn * 0.5, -0.12, 0.88), 0.02, (1.0, 0.85, 0.2, 1))

bpy.ops.wm.save_as_mainfile(filepath=OUT)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_cuff_feasibility_scene')
json.dump(report, open(OUT + ".fit-report.json", "w"), indent=1)
json.dump(owned, open(OUT + ".owned.json", "w"), indent=1)
print("SCENE_DONE")
