"""DOES THE IN-SESSION CANDIDATE EQUAL A SAVED VERSION IN EVERYTHING THAT DECIDES HOW IT MOVES?  (read-only: the saved file is read from DISK and removed again)
m03's Boolean hashes the body's REST coordinates only; a re-weighted trial has the same rest coordinates and passes it.  This step compares, session against file:
  correspondence   vertex counts, polygon vertex indices (topology hash) and rest coordinates PER INDEX, body and garments (so a weight row is compared with the same vertex)
  weights          the full skin-weight matrix, joined by vertex-group NAME (never by group index), body and garments; a group on one side only is a problem
  shape_keys       names in order, relative key, vertex group, slider range, and every key's coordinates
  bones            every bone by name: rest head, tail, rest matrix (roll / pose axes), parent, connect, inherit flags
  pose_settings    every pose bone's rotation mode and constraints
  modifiers        each mesh's modifier stack (type, armature object, vertex-group / envelope use, preserve-volume), parenting, the mesh object's own transform and
                   parent inverse (NOT the world matrix: the viewer places the candidate beside the original through the armature object)
  drivers          count of drivers on the objects, meshes and shape keys
NOT compared (transient, set by every pose step): pose transforms and shape-key VALUES.
Verdict EQUAL only with no problem in any category.  Problems are listed per category so a control can require a specific one.
ARGS: version=<saved version, e.g. v013>  out=<json under candidate/, new>  [tol_mm=0.0005 coordinate tolerance]  [tol_w=1e-6 weight tolerance]
      [reference=<npz under candidate/, new>: also write the SAVED file's arrays for the measuring step's quick check]"""
import hashlib
import numpy as np
OUT = D / "candidate"
version = str(ARGS["version"])
dst = OUT / str(ARGS["out"]); assert not dst.exists(), dst
TOL = float(ARGS.get("tol_mm", 0.0005)) / 1000.0; TOLW = float(ARGS.get("tol_w", 1e-6))
NAMES = ["ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
hb = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
blend = OUT / ("lord-z-arm-a-%s_NOT_APPLIED.blend" % version)
strays = [o for o in bpy.data.objects if o.users == 0]
n_strays = len(strays)
for o in strays:
    bpy.data.objects.remove(o)
live = {n: bpy.data.objects[n] for n in NAMES}


def state(o):
    arm = o["ARM_A_Armature"]; r = {"bones": {}, "pose": {}, "meshes": {}}
    for b in arm.data.bones:
        r["bones"][b.name] = {"head": np.array(b.head_local, float), "tail": np.array(b.tail_local, float), "matrix": np.array(b.matrix_local, float),
                              "flags": [b.parent.name if b.parent else None, bool(b.use_connect), bool(b.use_inherit_rotation), str(b.inherit_scale), bool(b.use_deform)]}
    for pb in arm.pose.bones:
        r["pose"][pb.name] = [pb.rotation_mode, [[c.type, bool(c.mute), round(float(c.influence), 6)] for c in pb.constraints]]
    drivers = 0
    for key in NAMES[1:]:
        ob = o[key]; me = ob.data; nv = len(me.vertices)
        groups = [g.name for g in ob.vertex_groups]
        W = np.zeros((nv, len(groups)), np.float32)
        for v in me.vertices:
            for ge in v.groups:
                W[v.index, ge.group] = ge.weight
        pv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", pv)
        pl = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", pl)
        keys = []
        if me.shape_keys:
            for kb in me.shape_keys.key_blocks:
                c = np.empty(nv * 3, np.float32); kb.data.foreach_get("co", c)
                keys.append((kb.name, [kb.relative_key.name, kb.vertex_group, round(kb.slider_min, 6), round(kb.slider_max, 6), bool(kb.mute)], c.reshape(-1, 3)))
            if me.shape_keys.animation_data:
                drivers += len(me.shape_keys.animation_data.drivers)
        else:
            c = np.empty(nv * 3, np.float32); me.vertices.foreach_get("co", c); keys.append(("(mesh coordinates, no shape keys)", [], c.reshape(-1, 3)))
        mods = []
        for m in ob.modifiers:
            e = [m.name, m.type, bool(m.show_viewport)]
            if m.type == "ARMATURE":
                e += [m.object.name.split(".")[0] if m.object else None, bool(m.use_vertex_groups), bool(m.use_bone_envelopes), bool(m.use_deform_preserve_volume), m.vertex_group, bool(m.invert_vertex_group)]
            mods.append(e)
        for d_ in (ob, me):
            if d_.animation_data:
                drivers += len(d_.animation_data.drivers)
        r["meshes"][key] = {"groups": groups, "W": W, "topology": hb(pv) + hb(pl), "keys": keys, "modifiers": mods,
                            "parent": [ob.parent.name.split(".")[0] if ob.parent else None, ob.parent_type, ob.parent_bone, [round(x, 7) for row in ob.matrix_basis for x in row], [round(x, 7) for row in ob.matrix_parent_inverse for x in row]]}
    if arm.animation_data:
        drivers += len(arm.animation_data.drivers)
    r["drivers"] = drivers
    return r


before_img = set(bpy.data.images.keys()); before_mat = set(bpy.data.materials.keys())
loaded = {}
try:
    with bpy.data.libraries.load(str(blend), link=False) as (s_, d_):
        d_.objects = list(NAMES)
    loaded = dict(zip(NAMES, d_.objects))
    assert all(bpy.data.objects.get(n) is live[n] for n in NAMES), "the session's own objects must be untouched"
    F = state(loaded)
finally:
    for ob in loaded.values():
        if ob is None:
            continue
        dat = ob.data; bpy.data.objects.remove(ob)
        if dat.users == 0:
            (bpy.data.armatures if isinstance(dat, bpy.types.Armature) else bpy.data.meshes).remove(dat)
    for m in [m for m in bpy.data.materials if m.name not in before_mat]:
        if m.users == 0:
            bpy.data.materials.remove(m)
    for im in [i for i in bpy.data.images if i.name not in before_img]:
        if im.users == 0:
            bpy.data.images.remove(im)
S = state(live)

P = {k: [] for k in ("correspondence", "weights", "shape_keys", "bones", "pose_settings", "modifiers", "drivers")}
rep = {"schema": "lead-arm-candidate-motion-state-compare/1", "version": version, "saved_file": {"path": str(blend), "sha256": sha(blend)},
       "compared": "in-session ARM_A objects against the saved file read from disk; weights joined by vertex-group NAME; vertices matched by index after per-index rest-coordinate and topology equality",
       "not_compared": "pose transforms and shape-key values (transient; set by every pose step)", "tolerances": {"coordinates_mm": TOL * 1000, "weights": TOLW},
       "objects_without_users_removed_first": n_strays, "meshes": {}}
for key in NAMES[1:]:
    a, b = F["meshes"][key], S["meshes"][key]; m = {"vertices": [len(a["W"]), len(b["W"])]}
    if len(a["W"]) != len(b["W"]) or a["topology"] != b["topology"]:
        P["correspondence"].append("%s: vertex count or polygon vertex indices differ" % key); rep["meshes"][key] = m; continue
    m["topology_identical"] = True
    ka, kb_ = a["keys"], b["keys"]
    rest = float(np.abs(ka[0][2].astype(float) - kb_[0][2].astype(float)).max())
    m["rest_coordinates_max_difference_mm"] = round(rest * 1000, 6); m["rest_coordinates_bitwise_identical"] = bool(hb(ka[0][2]) == hb(kb_[0][2]))
    if rest > TOL:
        P["correspondence"].append("%s: rest coordinates differ per index by up to %.4f mm" % (key, rest * 1000))
    ga, gb = set(a["groups"]), set(b["groups"])
    if ga != gb:
        P["weights"].append("%s: vertex groups only in the file %s, only in the session %s" % (key, sorted(ga - gb)[:8], sorted(gb - ga)[:8]))
    common = sorted(ga & gb); ia = [a["groups"].index(n) for n in common]; ib = [b["groups"].index(n) for n in common]
    dW = np.abs(a["W"][:, ia].astype(float) - b["W"][:, ib].astype(float))
    rows = dW.sum(1) > TOLW; per = dW.max(0)
    m["weights"] = {"groups_compared_by_name": len(common), "group_index_order_identical": a["groups"] == b["groups"], "vertices_with_different_weights": int(rows.sum()),
                    "max_weight_difference": round(float(dW.max()), 7), "bitwise_identical": bool(a["groups"] == b["groups"] and hb(a["W"]) == hb(b["W"])),
                    "groups_that_differ": {common[i]: round(float(per[i]), 6) for i in np.argsort(-per)[:12] if per[i] > TOLW}}
    if rows.any():
        P["weights"].append("%s: %d vertices carry different weights (max difference %.5f; groups %s)" % (key, int(rows.sum()), float(dW.max()), list(m["weights"]["groups_that_differ"])[:6]))
    na, nb = [k[0] for k in ka], [k[0] for k in kb_]
    m["shape_keys"] = {"file": len(na), "session": len(nb), "names_and_order_identical": na == nb, "per_key_max_difference_mm": {}}
    if na != nb:
        P["shape_keys"].append("%s: key names differ: only file %s, only session %s" % (key, [n for n in na if n not in nb][:8], [n for n in nb if n not in na][:8]))
    bd = dict((k[0], k) for k in kb_); worst = 0.0; bit = True
    for n, meta, c in ka:
        if n not in bd:
            continue
        d = float(np.abs(c.astype(float) - bd[n][2].astype(float)).max()); worst = max(worst, d); bit = bit and hb(c) == hb(bd[n][2])
        if d > 0:
            m["shape_keys"]["per_key_max_difference_mm"][n] = round(d * 1000, 6)
        if d > TOL:
            P["shape_keys"].append("%s key %s: coordinates differ by up to %.4f mm" % (key, n, d * 1000))
        if meta != bd[n][1]:
            P["shape_keys"].append("%s key %s: settings %s -> %s" % (key, n, meta, bd[n][1]))
    m["shape_keys"]["max_difference_mm"] = round(worst * 1000, 6); m["shape_keys"]["all_bitwise_identical"] = bool(bit and na == nb)
    if a["modifiers"] != b["modifiers"]:
        P["modifiers"].append("%s: modifier stack %s -> %s" % (key, a["modifiers"], b["modifiers"]))
    if a["parent"] != b["parent"]:
        P["modifiers"].append("%s: parenting / own transform / parent inverse %s -> %s" % (key, a["parent"], b["parent"]))
    rep["meshes"][key] = m
ba, bb = F["bones"], S["bones"]
if set(ba) != set(bb):
    P["bones"].append("bone names differ: only file %s, only session %s" % (sorted(set(ba) - set(bb))[:8], sorted(set(bb) - set(ba))[:8]))
worst = {"head_mm": 0.0, "tail_mm": 0.0, "matrix": 0.0}
for n in sorted(set(ba) & set(bb)):
    dh = float(np.abs(ba[n]["head"] - bb[n]["head"]).max()); dt = float(np.abs(ba[n]["tail"] - bb[n]["tail"]).max()); dm = float(np.abs(ba[n]["matrix"] - bb[n]["matrix"]).max())
    worst = {"head_mm": max(worst["head_mm"], dh * 1000), "tail_mm": max(worst["tail_mm"], dt * 1000), "matrix": max(worst["matrix"], dm)}
    if dh > TOL or dt > TOL or dm > 1e-6:
        P["bones"].append("%s: rest head %.4f mm, tail %.4f mm, rest matrix %.7f" % (n, dh * 1000, dt * 1000, dm))
    if ba[n]["flags"] != bb[n]["flags"]:
        P["bones"].append("%s: parent / connect / inherit %s -> %s" % (n, ba[n]["flags"], bb[n]["flags"]))
rep["bones"] = {"compared_by_name": len(set(ba) & set(bb)), "max_difference": {k: round(v, 7) for k, v in worst.items()}}
for n in sorted(set(F["pose"]) & set(S["pose"])):
    if F["pose"][n] != S["pose"][n]:
        P["pose_settings"].append("%s: rotation mode / constraints %s -> %s" % (n, F["pose"][n], S["pose"][n]))
rep["drivers"] = {"file": F["drivers"], "session": S["drivers"]}
if F["drivers"] != S["drivers"]:
    P["drivers"].append("driver count %d -> %d" % (F["drivers"], S["drivers"]))
rep["problems"] = {k: v[:40] for k, v in P.items()}; rep["categories_with_problems"] = [k for k, v in P.items() if v]
rep["verdict"] = "EQUAL" if not rep["categories_with_problems"] else "DIFFERENT"
if "reference" in ARGS:
    rf = OUT / str(ARGS["reference"]); assert not rf.exists(), rf
    arrs = {"saved_sha256": np.array(rep["saved_file"]["sha256"]), "bone_names": np.array(sorted(ba)), "bone_matrix": np.stack([ba[n]["matrix"] for n in sorted(ba)])}
    for key in NAMES[1:]:
        a = F["meshes"][key]; order = np.argsort(a["groups"])
        arrs[key + "_groups"] = np.array(sorted(a["groups"])); arrs[key + "_W"] = a["W"][:, order]
        arrs[key + "_key_names"] = np.array([k[0] for k in a["keys"]]); arrs[key + "_keys"] = np.stack([k[2] for k in a["keys"]])
    np.savez_compressed(rf, **arrs); rep["reference_written"] = {"path": str(rf), "sha256": sha(rf)}
STATE["motion_state_check"] = {"version": version, "verdict": rep["verdict"]}
dst.write_text(json.dumps(rep, indent=1))
