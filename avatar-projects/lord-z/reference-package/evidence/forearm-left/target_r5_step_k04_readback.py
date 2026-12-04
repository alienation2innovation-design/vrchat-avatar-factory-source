"""Read the two objects BACK from the saved file (appended as separate datablocks; the saved file is only read) and compare them with the parent: the views and captures that
follow show THESE read-back objects, so they are captures of the saved target, not of an intermediate.  ARGS: name=<saved file name> npz=<offline positions>"""
import hashlib
import numpy as np
NS = globals()
OUT = D / "FOREARM_TARGET_R5"
p = OUT / str(ARGS.get("name", "forearm_target_r5_DIAGNOSTIC_NOT_APPLIED.blend"))
file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
want = ["PROPOSED_FOREARM_TARGET_R5_NOT_APPLIED", "CURRENT_z4m_ARM_R5_DISPLAY_CROP"]
if "K_TGT_BUILT" not in NS:
    NS["K_TGT_BUILT"], NS["K_CUR_BUILT"] = NS["K_TGT"], NS["K_CUR"]
ins = NS["K_TGT_BUILT"]
for old in [o for o in bpy.data.objects if o.name.startswith("READBACK_")]:
    bpy.data.objects.remove(old, do_unlink=True)
with bpy.data.libraries.load(str(p), link=False) as (src, dst):
    names = list(src.objects)
    assert sorted(names) == sorted(want), "the saved file does not hold exactly the two display objects: %s" % names
    dst.objects = list(want)
rb = dict(zip(want, dst.objects))
for nme, ob in rb.items():
    ob.name = "READBACK_" + nme
    bpy.context.scene.collection.objects.link(ob)
BZ, AZ = bpy.data.objects["Lord_Z_Base_Body"], bpy.data.objects["Armature"]
me0 = BZ.data; n0 = len(me0.vertices)
B0 = np.empty(n0 * 3, np.float32); me0.shape_keys.key_blocks[0].data.foreach_get("co", B0); B0 = B0.reshape(-1, 3)


def co(ob):
    b = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get("co", b); return b.reshape(-1, 3)


idx = lambda ob: np.array([d.value for d in ob.data.attributes["z4m_index"].data], int)
T, C_ = rb[want[0]], rb[want[1]]
Tc, Cc, it, ic = co(T), co(C_), idx(T), idx(C_)
bone = AZ.data.bones
S_, E_, W_ = (np.array(bone["Left" + nme].head_local) for nme in ("UpperArm", "LowerArm", "Hand"))
a = (W_ - E_); L = float(np.linalg.norm(a)); a /= L
X0 = B0[it].astype(float)
moved = np.linalg.norm(Tc.astype(float) - X0, axis=1)
s = (X0 - E_) @ a / L
hand_names = [b.name for b in bone if b.name.startswith("Left") and any(k in b.name for k in ("Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
vg = {g_.index: g_.name for g_ in BZ.vertex_groups}
hand_w = np.zeros(n0)
for v in me0.vertices:
    hand_w[v.index] = sum(ge.weight for ge in v.groups if vg.get(ge.group) in hand_names)
hand = hand_w[it] > 0.5
same_as_session = bool(len(ins.data.vertices) == len(Tc) and np.array_equal(co(ins), Tc))
Z = np.load(OUT / str(ARGS.get("npz", "target_r5_FINAL_g.npz")))
exp = B0.astype(float).copy(); exp[Z["z4m_index"].astype(int)] += (Z["new"] - Z["old"])
rep = {"schema": "lead-forearm-target-r5-readback/1", "file": p.name, "sha256": file_sha, "objects_in_file": names,
       "target": {"vertices": int(len(Tc)), "faces": len(T.data.polygons), "coordinates_sha256_float32": hashlib.sha256(np.ascontiguousarray(Tc).tobytes()).hexdigest(),
                  "equals_the_object_built_in_this_session_exactly": same_as_session,
                  "max_difference_from_the_offline_positions_mm": round(float(np.abs(Tc.astype(float) - exp[it]).max() * 1000), 6),
                  "vertices_moved_against_parent": int((moved > 1e-7).sum()), "max_move_mm": round(float(moved.max() * 1000), 3),
                  "max_move_at_or_above_0.10_of_span_mm": round(float(moved[s <= 0.10].max() * 1000), 6), "max_move_at_or_beyond_0.80_of_span_mm": round(float(moved[s >= 0.80].max() * 1000), 6),
                  "max_move_of_hand_weighted_vertices_mm": round(float(moved[hand].max() * 1000), 6), "hand_weighted_vertices": int(hand.sum()),
                  "uv_layers": [l.name for l in T.data.uv_layers], "materials": [m.name if m else None for m in T.data.materials], "shape_keys": bool(T.data.shape_keys), "vertex_groups": len(T.vertex_groups)},
       "current": {"vertices": int(len(Cc)), "faces": len(C_.data.polygons), "max_difference_from_parent_basis_mm": round(float(np.abs(Cc.astype(float) - B0[ic].astype(float)).max() * 1000), 6)},
       "same_topology": bool(len(Tc) == len(Cc) and len(T.data.polygons) == len(C_.data.polygons) and np.array_equal(it, ic)),
       "parent": {"object": BZ.name, "basis_sha256": hashlib.sha256(np.ascontiguousarray(B0).tobytes()).hexdigest(), "vertices": n0,
                  "joints_m": {"LeftUpperArm": S_.round(6).tolist(), "LeftLowerArm": E_.round(6).tolist(), "LeftHand": W_.round(6).tolist()}, "elbow_to_wrist_mm": round(L * 1000, 3), "bones": len(bone)},
       "note": "joints, weights, shape keys and images belong to the parent and were only read; the display objects carry no armature"}
(OUT / ("readback_%s.json" % p.stem)).write_text(json.dumps(rep, indent=1))
NS.update(K_CUR=C_, K_TGT=T, K_SRC="READ BACK from %s  sha256 %s" % (p.name, file_sha[:16]))
