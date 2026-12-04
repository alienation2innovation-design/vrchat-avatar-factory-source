"""FOREARM TARGET R5 (separate diagnostic objects; NOTHING is applied to the avatar; the opened copy is never saved).

"Current z4m": an arm-only display crop of z4m at its Basis positions.  "Proposed target R5 - NOT APPLIED": a second, separate arm-only mesh with the SAME vertices and faces whose
forearm vertices between 0.10 and 0.80 of the span are moved to the positions written by r5_build.py (own-surface correction; no reference surface, no subdivision).
The avatar object, its mesh, rig, weights, shape keys, UVs, materials and images are only READ.
ARGS: npz=target_r5_FINAL_g.npz"""
import bmesh, hashlib
import numpy as np
NS = globals()
OUT = D / "FOREARM_TARGET_R5"
npz_name = str(ARGS.get("npz", "target_r5_FINAL_g.npz"))
Z = np.load(OUT / npz_name)
BZ, AZ = bpy.data.objects["Lord_Z_Base_Body"], bpy.data.objects["Armature"]
me0 = BZ.data; n0 = len(me0.vertices)
B0 = np.empty(n0 * 3, np.float32); me0.shape_keys.key_blocks[0].data.foreach_get("co", B0); B0 = B0.reshape(-1, 3).astype(float)
basis_sha = hashlib.sha256(np.ascontiguousarray(B0.astype(np.float32)).tobytes()).hexdigest()
bone = AZ.data.bones
S_, E_, W_ = (np.array(bone["Left" + nme].head_local) for nme in ("UpperArm", "LowerArm", "Hand"))
a = (W_ - E_); L = float(np.linalg.norm(a)); a /= L
u = (E_ - S_) / np.linalg.norm(E_ - S_)
zi = Z["z4m_index"].astype(int)
assert np.abs(Z["old"] - B0[zi]).max() < 2e-6, "the offline positions were not computed from the Basis of this mesh"
keep = np.where(((B0 - S_) @ u > 0.35 * np.linalg.norm(E_ - S_)) & (B0[:, 0] > S_[0] - 0.02) & (np.linalg.norm((B0 - S_) - np.outer((B0 - S_) @ u, u), axis=1) < 0.20) | (((B0 - E_) @ a > -0.02) & (B0[:, 0] > E_[0] - 0.05) & (np.linalg.norm(B0 - W_, axis=1) < 0.30)))[0]
keepset = set(int(i) for i in keep)


def crop(name):
    old = bpy.data.objects.get(name)
    if old:
        bpy.data.objects.remove(old, do_unlink=True)
    m = me0.copy(); m.name = name + "_mesh"
    ob = bpy.data.objects.new(name, m); bpy.context.scene.collection.objects.link(ob)
    if m.shape_keys:
        ob.shape_key_clear()
    m.vertices.foreach_set("co", B0.astype(np.float32).ravel()); m.update()
    bm = bmesh.new(); bm.from_mesh(m); lay = bm.verts.layers.int.new("z4m_index")
    for v in bm.verts:
        v[lay] = v.index
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keepset], context="VERTS")
    bm.to_mesh(m); bm.free(); m.update()
    idx = np.array([d.value for d in m.attributes["z4m_index"].data], int)
    return ob, idx


cur, idx_c = crop("CURRENT_z4m_ARM_R5_DISPLAY_CROP")
tgt, idx_t = crop("PROPOSED_FOREARM_TARGET_R5_NOT_APPLIED")
assert (idx_c == idx_t).all()
X0 = B0[idx_t]
delta = np.zeros((n0, 3)); delta[zi] = Z["new"] - Z["old"]
movers = zi[np.linalg.norm(Z["new"] - Z["old"], axis=1) > 1e-9]
assert set(int(i) for i in movers) <= keepset, "a moved vertex is outside the display crop"
Xn = X0 + delta[idx_t]
tgt.data.vertices.foreach_set("co", Xn.astype(np.float32).ravel()); tgt.data.update()
for ob_ in (cur, tgt):
    for p_ in ob_.data.polygons:
        p_.use_smooth = True
back = np.empty(len(idx_t) * 3, np.float32); tgt.data.vertices.foreach_get("co", back); back = back.reshape(-1, 3).astype(float)
curb = np.empty(len(idx_c) * 3, np.float32); cur.data.vertices.foreach_get("co", curb); curb = curb.reshape(-1, 3).astype(float)
X032 = X0.astype(np.float32).astype(float)
moved = np.linalg.norm(back - X032, axis=1)
s = (X0 - E_) @ a / L
r = np.linalg.norm((X0 - E_) - np.outer((X0 - E_) @ a, a), axis=1)
hand_names = [b.name for b in bone if b.name.startswith("Left") and any(k in b.name for k in ("Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
vg = {g_.index: g_.name for g_ in BZ.vertex_groups}
hand_w = np.zeros(n0)
for v in me0.vertices:
    hand_w[v.index] = sum(ge.weight for ge in v.groups if vg.get(ge.group) in hand_names)
hand = hand_w[idx_t] > 0.5
rep = {"schema": "lead-forearm-target-r5/1", "candidate_sha256": "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8", "positions": npz_name,
       "positions_sha256": hashlib.sha256((OUT / npz_name).read_bytes()).hexdigest(),
       "left_forearm": {"shoulder_joint_m": S_.round(4).tolist(), "elbow_joint_m": E_.round(4).tolist(), "wrist_joint_m": W_.round(4).tolist(), "elbow_to_wrist_mm": round(L * 1000, 2)},
       "frozen": {"elbow_side": "every vertex at or above 0.10 of the span, the elbow, the whole upper arm", "wrist_and_hand": "every vertex at or beyond 0.80 of the span (lower forearm, wrist ring, hand base, hand, fingers)"},
       "crop": {"vertices_of_z4m_in_crop": int(len(idx_t)), "of_z4m": int(n0), "target_vertices": int(len(tgt.data.vertices)), "current_faces": len(cur.data.polygons), "target_faces": len(tgt.data.polygons), "subdivided": False},
       "current_crop_equals_z4m_basis_max_mm": round(float(np.abs(curb - X032).max() * 1000), 6),
       "moved": {"vertices_moved": int((moved > 1e-7).sum()), "max_mm": round(float(moved.max() * 1000), 2), "median_mm_of_moved": round(float(np.median(moved[moved > 1e-7]) * 1000), 2),
                 "max_move_at_or_above_0.10_mm": round(float(moved[s <= 0.10].max() * 1000), 6), "max_move_at_or_beyond_0.80_mm": round(float(moved[s >= 0.80].max() * 1000), 6),
                 "max_move_of_hand_weighted_vertices_mm": round(float(moved[hand].max() * 1000), 6), "hand_weighted_vertices_in_crop": int(hand.sum()),
                 "max_move_away_from_the_forearm_axis_mm": round(float(moved[r >= 0.36 * L].max() * 1000), 6)},
       "material": {"current": [m.name for m in cur.data.materials], "target": [m.name for m in tgt.data.materials], "note": "both display objects use the material datablocks of z4m unchanged; no image, node or UV is edited"},
       "avatar_object_read_only": {"name": BZ.name, "basis_sha256": basis_sha, "vertices": n0, "armature": AZ.name, "bones": len(bone)}}
(OUT / ("target_r5_built_%s.json" % npz_name.replace(".npz", ""))).write_text(json.dumps(rep, indent=1))
NS.update(K_CUR=cur, K_TGT=tgt, K_GEO={"E": E_, "W": W_, "a": a, "L": L, "S": S_}, K_SRC="built in this session (not yet read back from a saved file)")
NS.pop("K_TGT_BUILT", None); NS.pop("K_CUR_BUILT", None)
