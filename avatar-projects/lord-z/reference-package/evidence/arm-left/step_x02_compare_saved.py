"""COMPARE TWO SAVED VERSIONS FROM THEIR FILES (read-only): the body objects of both files are read from disk and removed again.  Compared as ARRAYS, not counts:
rest positions and the full skin-weight matrix per vertex; where they differ (per side: distance from the newer file's shoulder joint, position along the arm); the
whole hand region in hand-local coordinates and its weights; garments; arm bones.  ARGS: a=<older stem>  b=<newer stem>  design=<npz of the newer>  out=<json, new>"""
import hashlib
import numpy as np
OUT = D / "candidate"
dst = OUT / str(ARGS["out"])
assert not dst.exists()
Z = np.load(D.parent / "diagnosis" / str(ARGS["design"]), allow_pickle=True)
names = [str(n) for n in Z["bone_names"]]; bi = {n: i for i, n in enumerate(names)}
NAMES = ("ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments")
live = {n: bpy.data.objects.get(n) for n in NAMES}


def read(stem):
    p = OUT / (stem + "_NOT_APPLIED.blend")
    with bpy.data.libraries.load(str(p), link=False) as (s_, d_):
        d_.objects = list(NAMES)
    o = dict(zip(NAMES, d_.objects)); res = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    for key in NAMES[1:]:
        me = o[key].data; b = np.empty(len(me.vertices) * 3, np.float32)
        (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", b)
        W = np.zeros((len(me.vertices), len(names)), np.float32); vg = {g.index: g.name for g in o[key].vertex_groups}
        for v in me.vertices:
            for ge in v.groups:
                if vg.get(ge.group) in bi:
                    W[v.index, bi[vg[ge.group]]] = ge.weight
        res[key] = (b.reshape(-1, 3).astype(float), W)
    res["bones"] = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in o["ARM_A_Armature"].data.bones}
    for ob in o.values():
        d_ = ob.data
        bpy.data.objects.remove(ob, do_unlink=True)
        if d_.users == 0:
            (bpy.data.armatures if isinstance(d_, bpy.types.Armature) else bpy.data.meshes).remove(d_)
    return res


A, B = read(str(ARGS["a"])), read(str(ARGS["b"]))
assert all(bpy.data.objects.get(n) is live[n] for n in NAMES), "the session's own objects must be untouched"
rep = {"schema": "lead-arm-candidate-saved-compare/1", "older": {"file": str(ARGS["a"]), "sha256": A["sha256"]}, "newer": {"file": str(ARGS["b"]), "sha256": B["sha256"]}, "body": {}, "garments": {}}
ca, Wa = A["ARM_A_Body"]; cb, Wb = B["ARM_A_Body"]
rep["body"]["vertices"] = [len(ca), len(cb)]
if len(ca) == len(cb):
    mv = np.linalg.norm(cb - ca, axis=1); dW = np.abs(Wb - Wa).sum(1)
    DIG = ("Thumb", "Index", "Middle", "Ring", "Little")
    rep["body"].update({"vertices_moved": int((mv > 1e-7).sum()), "max_move_mm": round(float(mv.max()) * 1000, 3), "vertices_reweighted": int((dW > 1e-5).sum()), "max_weight_change_L1": round(float(dW.max()), 4), "sides": {}})
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        Js, Je, Jw = (B["bones"][side + k][0] for k in ("UpperArm", "LowerArm", "Hand"))
        ud = (Je - Js) / np.linalg.norm(Je - Js); fd = Z["%s_zone_fd" % side]; centre = Z["%s_zone_centre" % side]; s_end = float(Z["%s_zone_s_end" % side])
        on = sg * cb[:, 0] > 0
        d_s = np.linalg.norm(cb - Js, axis=1); t_s = (cb - Js) @ ud
        sv = (cb - centre) @ fd; rad = np.linalg.norm((cb - centre) - np.outer(sv, fd), axis=1)
        chain = sum(Wb[:, bi[n]] for n in names if n.startswith(side) and any(k in n for k in ("UpperArm", "LowerArm", "Hand") + DIG))
        hand = on & (sv > s_end) & (rad < 0.2) & (chain > 0.5)

        def frame(bones):
            o_ = bones[side + "MiddleProximal"][0]; x_ = bones[side + "IndexProximal"][0] - bones[side + "LittleProximal"][0]; x_ = x_ / np.linalg.norm(x_)
            y_ = bones[side + "MiddleProximal"][1] - o_; y_ = y_ - x_ * (y_ @ x_); y_ = y_ / np.linalg.norm(y_)
            return o_, np.stack([x_, y_, np.cross(x_, y_)])
        oa, Ra = frame(A["bones"]); ob_, Rb = frame(B["bones"])
        la, lb = (ca[hand] - oa) @ Ra.T, (cb[hand] - ob_) @ Rb.T
        rw, mvd = on & (dW > 1e-5), on & (mv > 1e-7)
        rep["body"]["sides"][side] = {
            "reweighted": {"vertices": int(rw.sum()), "farthest_from_the_shoulder_joint_mm": round(float(d_s[rw].max()) * 1000, 1) if rw.any() else 0.0, "farthest_down_the_arm_from_the_joint_mm": round(float(t_s[rw].max()) * 1000, 1) if rw.any() else 0.0,
                           "beyond_the_elbow": int((rw & (sv > 0.0) & (rad < 0.15)).sum())},
            "moved": {"vertices": int(mvd.sum()), "s_range_mm_from_elbow_centre": [round(float(sv[mvd].min()) * 1000, 1), round(float(sv[mvd].max()) * 1000, 1)] if mvd.any() else None, "max_mm": round(float(mv[mvd].max()) * 1000, 3) if mvd.any() else 0.0},
            "hand_region": {"vertices": int(hand.sum()), "max_change_in_hand_local_coordinates_mm": round(float(np.linalg.norm(lb - la, axis=1).max()) * 1000, 6), "max_weight_change_L1": round(float(dW[hand].max()), 6),
                            "weight_matrix_identical": bool(np.array_equal(Wa[hand], Wb[hand]))}}
    scope = np.zeros(len(cb), bool)
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        Js = B["bones"][side + "UpperArm"][0]; Jo = A["bones"][side + "UpperArm"][0]
        chain = sum(Wb[:, bi[n]] + Wa[:, bi[n]] for n in names if n.startswith(side) and any(k in n for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")))
        scope |= (sg * cb[:, 0] > 0) & ((chain > 0) | (np.linalg.norm(cb - Js, axis=1) < 0.235) | (np.linalg.norm(cb - Jo, axis=1) < 0.235))
    out = ~scope
    rep["body"]["outside_the_arm_and_shoulder_scope"] = {"vertices": int(out.sum()), "max_move_mm": round(float(mv[out].max()) * 1000, 6), "max_weight_change_L1": round(float(dW[out].max()), 6), "weight_matrix_identical": bool(np.array_equal(Wa[out], Wb[out])),
                                                         "scope": "skin carried by an arm chain in either file, plus skin within 235 mm of either file's shoulder joint on that side"}
ga, Ga = A["ARM_A_Garments"]; gb, Gb = B["ARM_A_Garments"]
gm = np.linalg.norm(gb - ga, axis=1)
rep["garments"] = {"vertices": [len(ga), len(gb)], "vertices_moved": int((gm > 1e-7).sum()), "max_move_mm": round(float(gm.max()) * 1000, 3), "vertices_reweighted": int((np.abs(Gb - Ga).sum(1) > 1e-5).sum()), "weight_matrix_identical": bool(np.array_equal(Ga, Gb))}
rep["bones_moved"] = {n: round(float(np.linalg.norm(B["bones"][n][0] - A["bones"][n][0])) * 1000, 3) for n in B["bones"] if np.linalg.norm(B["bones"][n][0] - A["bones"][n][0]) > 1e-7 or np.linalg.norm(B["bones"][n][1] - A["bones"][n][1]) > 1e-7}
dst.write_text(json.dumps(rep, indent=1))
