"""TECHNICAL CUFF CHECK in the pose both figures are in NOW (read-only).  For each figure and side: the wrist cuff's pieces (garment vertices rigid on the lower arm
that sit over the wrist), and the skin under them.  Reported in the cuff's own frame (the posed forearm axis): the ring's inner radius and the skin's radius per
direction (36 sectors), the gap between them (minimum, median, maximum), every sector where skin reaches or passes the cuff's inner face (poke-through), the cuff's
position along the forearm (rim nearest the hand to the wrist joint), its length, and whether the ring is still rigid (its vertices' mutual distances against rest).
ARGS: label=<name>  version=<saved version shown>  out=<json under candidate/, new>"""
import hashlib
import numpy as np
OUT = D / "candidate"
dst = OUT / str(ARGS["out"]); assert not dst.exists()
version = str(ARGS["version"])
man = json.loads((OUT / "deps" / version / "MANIFEST.json").read_text())
dg = bpy.context.evaluated_depsgraph_get()
rep = {"schema": "lead-arm-candidate-cuff-check/1", "label": str(ARGS.get("label", "")), "pose": str(STATE.get("pose_label", "neutral")),
       "candidate_binding": {"version": version, "candidate_sha256": man["candidate_sha256"], "dependency_digest": man["dependency_digest"]}, "figures": {}}


def posed(ob):
    e = ob.evaluated_get(dg); me = e.to_mesh()
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co); e.to_mesh_clear()
    return co.reshape(-1, 3).astype(float)


def rest(ob):
    me = ob.data; b = np.empty(len(me.vertices) * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", b); return b.reshape(-1, 3).astype(float)


def wcol(ob, name):
    g = ob.vertex_groups.get(name); w = np.zeros(len(ob.data.vertices))
    if g:
        for v in ob.data.vertices:
            for ge in v.groups:
                if ge.group == g.index:
                    w[v.index] = ge.weight
    return w


for fig, an, bn, gn in (("original", "Armature", "Lord_Z_Base_Body", "Lord_Z_Garments"), ("candidate", "ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments")):
    arm, body, gar = bpy.data.objects[an], bpy.data.objects[bn], bpy.data.objects[gn]
    gr, gp, br, bp = rest(gar), posed(gar), rest(body), posed(body)
    f = {}
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        Je, Jw = np.array(arm.data.bones[side + "LowerArm"].head_local), np.array(arm.data.bones[side + "Hand"].head_local)
        L = float(np.linalg.norm(Jw - Je)); a0 = (Jw - Je) / L
        s_r = (gr - Je) @ a0; rad_r = np.linalg.norm((gr - Je) - np.outer(s_r, a0), axis=1)
        wl, wh = wcol(gar, side + "LowerArm"), wcol(gar, side + "Hand")
        cuff = (sg * gr[:, 0] > 0.2) & (s_r > L - 0.09) & (s_r < L + 0.06) & (rad_r < 0.09) & ((wl + wh) > 0.5)
        if cuff.sum() < 20:
            f[side] = {"cuff_vertices": int(cuff.sum())}; continue
        pe, pw = np.array(arm.pose.bones[side + "LowerArm"].head), np.array(arm.pose.bones[side + "Hand"].head)
        ap = (pw - pe) / np.linalg.norm(pw - pe)
        # the cuff's own axis and centre in the pose: its vertices' centroid and the posed forearm axis (a rigid cuff rides the forearm)
        cp = gp[cuff]; s_c = (cp - pe) @ ap; cen = cp.mean(0); cen_ax = cen - ap * ((cen - pe) @ ap - s_c.mean())
        ref = np.cross(ap, [0.0, 0.0, 1.0]); ref /= np.linalg.norm(ref); ref2 = np.cross(ap, ref)
        q = cp - cen; qr = q - np.outer(q @ ap, ap); th = np.arctan2(qr @ ref2, qr @ ref); rc = np.linalg.norm(qr, axis=1)
        NB = 36; cb = ((th + np.pi) / (2 * np.pi) * NB).astype(int) % NB
        inner = np.full(NB, np.inf); np.minimum.at(inner, cb, rc)
        s_b = (bp - pe) @ ap
        qb = bp - cen; qbr = qb - np.outer(qb @ ap, ap); rb_ = np.linalg.norm(qbr, axis=1)
        under = (s_b > s_c.min() + 0.002) & (s_b < s_c.max() - 0.002) & (rb_ < 0.09) & (np.linalg.norm(bp - cen, axis=1) < 0.12)
        bb = ((np.arctan2(qbr[under] @ ref2, qbr[under] @ ref) + np.pi) / (2 * np.pi) * NB).astype(int) % NB
        skin = np.zeros(NB); np.maximum.at(skin, bb, rb_[under])
        ok = np.isfinite(inner) & (skin > 0)
        gap = (inner - skin)[ok] * 1000
        d_rest = np.linalg.norm(gr[cuff] - gr[cuff].mean(0), axis=1); d_pose = np.linalg.norm(cp - cen, axis=1)
        f[side] = {"cuff_vertices": int(cuff.sum()), "skin_vertices_under_it": int(under.sum()),
                   "ring_inner_radius_mm (min, mean, max over directions)": [round(float(x) * 1000, 1) for x in (inner[ok].min(), inner[ok].mean(), inner[ok].max())],
                   "skin_radius_under_it_mm (min, mean, max)": [round(float(x) * 1000, 1) for x in (skin[ok].min(), skin[ok].mean(), skin[ok].max())],
                   "gap_mm (min, median, max; negative = skin passes the cuff's inner face)": [round(float(x), 1) for x in (gap.min(), np.median(gap), gap.max())],
                   "sectors_with_skin_through_the_cuff (of %d)" % int(ok.sum()): int((gap < 0).sum()), "sectors_with_gap_over_8mm": int((gap > 8).sum()),
                   "cuff_length_along_the_arm_mm": round(float(s_c.max() - s_c.min()) * 1000, 1),
                   "hand_side_rim_to_the_wrist_joint_mm (positive = short of the joint)": round(float(np.linalg.norm(pw - pe) - s_c.max()) * 1000, 1),
                   "cuff_centre_from_the_elbow_as_fraction_of_forearm": round(float(s_c.mean() / np.linalg.norm(pw - pe)), 3),
                   "rigid (largest change of any vertex's distance from the cuff centre, mm)": round(float(np.abs(d_pose - d_rest).max()) * 1000, 3)}
    rep["figures"][fig] = f
dst.write_text(json.dumps(rep, indent=1))
