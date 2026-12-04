"""INDEPENDENT READ-BACK OF A SAVED VERSION, the parts c05 / x02 do not cover (read-only; both files are read from DISK and removed again; nothing in the session is used
as the reference).  For file `b` against file `a`:
  shape keys   every key by name: present in both?  per-key DELTA from its own Basis compared between the files (max difference); for keys only in `b`: vertices moved,
               largest move, which vertex groups own the moved vertices, and whether any protected hand vertex or forearm vertex moves;
  UVs          per-loop UV arrays and loop-vertex indices compared (the faces must be the same faces);
  materials    slots per object and the material index per face compared;
  images       every image datablock the file carries: path as stored, resolved path, packed or external, exists, sha256 of the bytes on disk, which material nodes
               read it; compared with deps/<version>/MANIFEST.json written by the saving step (every external image must be in the manifest with the same hash, and
               every manifest file must be read by the file).
ARGS: a=<older stem>  b=<newer stem>  version=<b's version label>  out=<json under candidate/, new>"""
import hashlib
import numpy as np
OUT = D / "candidate"
dst = OUT / str(ARGS["out"]); assert not dst.exists()
NAMES = ["ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(stem):
    p = OUT / (stem + "_NOT_APPLIED.blend")
    before_img = set(bpy.data.images.keys()); before_mat = set(bpy.data.materials.keys())
    with bpy.data.libraries.load(str(p), link=False) as (s_, d_):
        d_.objects = list(NAMES)
    o = dict(zip(NAMES, d_.objects)); res = {"sha256": sha(p), "objects": {}}
    for key in NAMES[1:]:
        ob = o[key]; me = ob.data; n = len(me.vertices)
        keys = {}
        if me.shape_keys:
            basis = np.empty(n * 3, np.float32); me.shape_keys.key_blocks[0].data.foreach_get("co", basis)
            for kb in me.shape_keys.key_blocks:
                c = np.empty(n * 3, np.float32); kb.data.foreach_get("co", c)
                keys[kb.name] = (c - basis).reshape(-1, 3).astype(float)
        nl = len(me.loops); uv = {}
        for layer in me.uv_layers:
            a_ = np.empty(nl * 2, np.float32); layer.data.foreach_get("uv", a_); uv[layer.name] = a_.reshape(-1, 2)
        lv = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", lv)
        mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi)
        vg = [g.name for g in ob.vertex_groups]; W = np.zeros((n, len(vg)), np.float32)
        for v in me.vertices:
            for ge in v.groups:
                W[v.index, ge.group] = ge.weight
        res["objects"][key] = {"n": n, "keys": keys, "uv": uv, "loop_vertex": lv, "material_index": mi, "slots": [s.material.name if s.material else None for s in ob.material_slots], "groups": vg, "W": W,
                               "value_at_rest": {kb.name: float(kb.value) for kb in me.shape_keys.key_blocks} if me.shape_keys else {}}
    imgs = []
    mats = [m for m in bpy.data.materials if m.name not in before_mat]
    used = {}
    for m in mats:
        if m.node_tree:
            for nd in m.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image:
                    used.setdefault(nd.image.name, []).append(m.name + " / " + nd.name)
    for im in [i for i in bpy.data.images if i.name not in before_img]:
        rp = bpy.path.abspath(im.filepath, library=im.library) if im.filepath else ""
        if rp and not Path(rp).is_absolute():
            rp = str((p.parent / rp.lstrip("/\\")).resolve())
        if im.filepath.startswith("//"):
            rp = str((p.parent / im.filepath[2:]).resolve())
        ex = bool(rp) and Path(rp).is_file()
        imgs.append({"name": im.name, "source": im.source, "stored_path": im.filepath, "resolved": rp, "packed": bool(im.packed_file), "exists": ex, "sha256": sha(rp) if ex else None, "read_by": used.get(im.name, [])})
    res["images"] = imgs
    pose_rest = all(abs(x) < 1e-6 for pb in o["ARM_A_Armature"].pose.bones for x in (list(pb.location) + list(pb.rotation_euler) + [pb.rotation_quaternion.x, pb.rotation_quaternion.y, pb.rotation_quaternion.z]))
    res["armature_pose_is_rest"] = bool(pose_rest)
    for ob in o.values():
        dat = ob.data; bpy.data.objects.remove(ob)
        if dat.users == 0:
            (bpy.data.armatures if isinstance(dat, bpy.types.Armature) else bpy.data.meshes).remove(dat)
    for m in mats:
        if m.users == 0:
            bpy.data.materials.remove(m)
    for im in [i for i in bpy.data.images if i.name not in before_img]:
        if im.users == 0:
            bpy.data.images.remove(im)
    return res


A, B = read(str(ARGS["a"])), read(str(ARGS["b"]))
rep = {"schema": "lead-arm-candidate-readback-extras/1", "older": {"file": str(ARGS["a"]), "sha256": A["sha256"]}, "newer": {"file": str(ARGS["b"]), "sha256": B["sha256"]}, "objects": {}, "problems": []}
HANDK = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")
for key in NAMES[1:]:
    a, b = A["objects"][key], B["objects"][key]
    r = {"vertices": [a["n"], b["n"]], "material_slots": {"older": a["slots"], "newer": b["slots"], "same": a["slots"] == b["slots"]},
         "material_index_per_face_identical": bool(a["material_index"].shape == b["material_index"].shape and (a["material_index"] == b["material_index"]).all()),
         "loop_vertex_indices_identical": bool(a["loop_vertex"].shape == b["loop_vertex"].shape and (a["loop_vertex"] == b["loop_vertex"]).all()),
         "uv_layers": {n_: {"in_both": n_ in a["uv"], "max_difference": float(np.abs(a["uv"][n_] - u).max()) if n_ in a["uv"] and a["uv"][n_].shape == u.shape else None} for n_, u in b["uv"].items()},
         "shape_keys": {"older": len(a["keys"]), "newer": len(b["keys"]), "only_in_newer": sorted(set(b["keys"]) - set(a["keys"])), "only_in_older": sorted(set(a["keys"]) - set(b["keys"])),
                        "nonzero_values_saved_in_newer": {k: v for k, v in b["value_at_rest"].items() if abs(v) > 1e-6}}}
    if a["n"] == b["n"]:
        common = [k for k in b["keys"] if k in a["keys"]]
        dmax = {k: float(np.abs(b["keys"][k] - a["keys"][k]).max()) for k in common}
        r["shape_keys"]["common_keys_delta_max_difference_mm"] = round(max(dmax.values()) * 1000, 4) if dmax else 0.0
        r["shape_keys"]["common_keys_that_differ_by_more_than_0.01mm"] = sorted(k for k, v in dmax.items() if v > 1e-5)
    new = {}
    G = b["groups"]; W = b["W"]
    hand_w = W[:, [i for i, g in enumerate(G) if any(h in g for h in HANDK)]].sum(1) if G else np.zeros(b["n"])
    low_w = W[:, [i for i, g in enumerate(G) if "LowerArm" in g]].sum(1) if G else np.zeros(b["n"])
    for k in r["shape_keys"]["only_in_newer"]:
        dl = np.linalg.norm(b["keys"][k], axis=1); mv = np.where(dl > 1e-6)[0]
        own = {}
        if len(mv):
            top = W[mv].argmax(1)
            for t in np.unique(top):
                own[G[t]] = int((top == t).sum())
        new[k] = {"vertices_moved": int(len(mv)), "largest_move_mm": round(float(dl.max()) * 1000, 2), "moved_vertices_by_dominant_bone": own,
                  "largest_hand_weight_on_a_moved_vertex": round(float(hand_w[mv].max()), 4) if len(mv) else 0.0, "largest_forearm_weight_on_a_moved_vertex": round(float(low_w[mv].max()), 4) if len(mv) else 0.0}
    r["shape_keys"]["new_keys"] = new
    rep["objects"][key] = r
    if not r["material_slots"]["same"] or not r["material_index_per_face_identical"]:
        rep["problems"].append(key + ": material assignment differs")
    if not r["loop_vertex_indices_identical"] or any(v["max_difference"] is None or v["max_difference"] > 1e-6 for v in r["uv_layers"].values()):
        rep["problems"].append(key + ": UVs differ")
    if r["shape_keys"]["only_in_older"] or r["shape_keys"].get("common_keys_that_differ_by_more_than_0.01mm") or r["shape_keys"]["nonzero_values_saved_in_newer"]:
        rep["problems"].append(key + ": existing shape keys differ, were lost, or a key was saved switched on")
    for k, v in new.items():
        if v["largest_hand_weight_on_a_moved_vertex"] > 0.01:
            rep["problems"].append(key + ": new key %s moves hand-weighted vertices" % k)
man = json.loads((OUT / "deps" / str(ARGS["version"]) / "MANIFEST.json").read_text())
flat = json.dumps(man)
rows = []
for im in B["images"]:
    listed = bool(im["sha256"]) and im["sha256"] in flat
    rows.append(dict(im, in_manifest_with_this_hash=listed))
    if im["source"] == "FILE" and not im["packed"] and (not im["exists"] or not listed):
        rep["problems"].append("image %s: %s" % (im["name"], "missing on disk" if not im["exists"] else "not in the manifest with the hash now on disk"))
rep["images_in_the_newer_file"] = rows
rep["images_older_file"] = [{k: im[k] for k in ("name", "resolved", "sha256", "packed")} for im in A["images"]]
hashes_read = {im["sha256"] for im in B["images"] if im["sha256"]}
import re as _re
man_hashes = set(_re.findall(r"[0-9a-f]{64}", flat)) - {B["sha256"]}
rep["manifest"] = {"path": str(OUT / "deps" / str(ARGS["version"]) / "MANIFEST.json"), "sha256": sha(OUT / "deps" / str(ARGS["version"]) / "MANIFEST.json"),
                   "names_this_file": B["sha256"] in flat, "image_hashes_read_by_the_file_and_in_the_manifest": len(hashes_read & man_hashes), "images_read_by_the_file": len(hashes_read)}
if not rep["manifest"]["names_this_file"]:
    rep["problems"].append("the manifest does not name this file's hash")
rep["armature_pose_saved_at_rest"] = {"older": A["armature_pose_is_rest"], "newer": B["armature_pose_is_rest"]}
rep["verdict"] = "CONSISTENT" if not rep["problems"] else "PROBLEMS"
dst.write_text(json.dumps(rep, indent=1))
