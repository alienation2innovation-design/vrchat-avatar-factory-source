"""EFFECTIVE MATERIAL COMPARISON OF TWO SAVED VERSIONS (read-only; both files are read from DISK and removed again).
x03 compares material NAMES and per-face indices only; a versioned copy of the body material therefore reads as a difference and an edited shader with the same name
would not.  This step compares what the materials DO, slot by slot, for ARM_A_Body and ARM_A_Garments:
  nodes        every node by name: type (bl_idname), and its own settings (image file BYTES by sha256, colour space, alpha mode, interpolation, extension, projection,
               normal-map space and uv_map, UV-map node's uv_map, mapping type, blend / math operations, clamp, ...);
  sockets      every UNLINKED input's default value (numbers, vectors, colours), by node and socket identifier;
  links        the set of (from node, from socket) -> (to node, to socket);
  material     blend_method, shadow / backface / alpha settings, use_nodes;
  faces        per-face material index (the assignment).
A difference in the material's NAME, or in an image's PATH or datablock name while the bytes are identical, is listed as `allowed_versioned_difference`, not a problem.
Any other difference is a PROBLEM.  Verdict EQUIVALENT only with no problem.
ARGS: a=<older stem>  b=<newer stem>  out=<json under candidate/, new>"""
import hashlib
import numpy as np
OUT = D / "candidate"
dst = OUT / str(ARGS["out"]); assert not dst.exists()
NAMES = ["ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
NODE_PROPS = ("interpolation", "extension", "projection", "projection_blend", "space", "uv_map", "vector_type", "blend_type", "operation", "use_clamp", "clamp_factor", "clamp_result",
              "data_type", "factor_mode", "distribution", "subsurface_method", "invert", "from_instancer", "layer_name", "attribute_name", "attribute_type", "mode", "mute")
MAT_PROPS = ("use_nodes", "blend_method", "use_backface_culling", "use_backface_culling_shadow", "alpha_threshold", "show_transparent_back", "surface_render_method",
             "use_transparency_overlap", "displacement_method", "use_screen_refraction", "roughness", "metallic", "specular_intensity")


def val(v):
    if isinstance(v, str):
        return v
    try:
        return [round(float(x), 6) for x in v]
    except TypeError:
        pass
    if isinstance(v, (int, float, bool, str)):
        return round(v, 6) if isinstance(v, float) else v
    return str(v)


def read(stem):
    p = OUT / (stem + "_NOT_APPLIED.blend")
    before_img = set(bpy.data.images.keys()); before_mat = set(bpy.data.materials.keys())
    with bpy.data.libraries.load(str(p), link=False) as (s_, d_):
        d_.objects = list(NAMES)
    o = dict(zip(NAMES, d_.objects)); res = {"sha256": sha(p), "objects": {}}
    for key in NAMES[1:]:
        ob = o[key]; me = ob.data
        mi = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("material_index", mi)
        slots = []
        for s in ob.material_slots:
            m = s.material
            if m is None:
                slots.append(None); continue
            g = {"name": m.name, "props": {k: val(getattr(m, k)) for k in MAT_PROPS if hasattr(m, k)}, "nodes": {}, "links": []}
            if m.node_tree:
                for nd in m.node_tree.nodes:
                    e = {"type": nd.bl_idname, "props": {k: val(getattr(nd, k)) for k in NODE_PROPS if hasattr(nd, k)}, "inputs": {}}
                    if nd.bl_idname == "ShaderNodeTexImage":
                        im = nd.image
                        if im is None:
                            e["image"] = None
                        else:
                            rp = str((p.parent / im.filepath[2:]).resolve()) if im.filepath.startswith("//") else bpy.path.abspath(im.filepath)
                            ex = Path(rp).is_file()
                            e["image"] = {"datablock": im.name, "path": rp, "packed": bool(im.packed_file), "exists": ex, "sha256": sha(rp) if ex else None,
                                          "colorspace": im.colorspace_settings.name, "alpha_mode": im.alpha_mode, "source": im.source, "size": list(im.size)}
                    for i, sk in enumerate(nd.inputs):
                        if not sk.is_linked and hasattr(sk, "default_value"):
                            e["inputs"]["%d:%s" % (i, sk.identifier)] = val(sk.default_value)
                    g["nodes"][nd.name] = e
                for lk in m.node_tree.links:
                    g["links"].append("%s.%s -> %s.%s" % (lk.from_node.name, lk.from_socket.identifier, lk.to_node.name, lk.to_socket.identifier))
                g["links"].sort()
            slots.append(g)
        res["objects"][key] = {"slots": slots, "material_index": mi, "uv_layers": [l.name for l in me.uv_layers], "active_render_uv": next((l.name for l in me.uv_layers if l.active_render), None)}
    mats = [m for m in bpy.data.materials if m.name not in before_mat]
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


# strays of an earlier FAILED run of this step (objects loaded from a saved file, in no scene, no users): removed before reading, counted in the report
STRAYS = [ob for ob in bpy.data.objects if ob.users == 0 and ob.name.split(".")[0] in NAMES and "." in ob.name]
N_STRAYS = len(STRAYS)
for ob in STRAYS:
    dat = ob.data; bpy.data.objects.remove(ob)
    if dat is not None and dat.users == 0:
        (bpy.data.armatures if isinstance(dat, bpy.types.Armature) else bpy.data.meshes).remove(dat)
for m in [m for m in bpy.data.materials if m.users == 0 and "." in m.name]:
    bpy.data.materials.remove(m)
for im in [i for i in bpy.data.images if i.users == 0]:
    bpy.data.images.remove(im)
A, B = read(str(ARGS["a"])), read(str(ARGS["b"]))
rep = {"schema": "lead-arm-candidate-material-compare/1", "older": {"file": str(ARGS["a"]), "sha256": A["sha256"]}, "newer": {"file": str(ARGS["b"]), "sha256": B["sha256"]},
       "objects": {}, "problems": [], "allowed_versioned_differences": [], "strays_of_an_earlier_failed_run_removed_first": N_STRAYS}
for key in NAMES[1:]:
    a, b = A["objects"][key], B["objects"][key]
    r = {"slots": [len(a["slots"]), len(b["slots"])], "per_face_material_index_identical": bool(a["material_index"].shape == b["material_index"].shape and (a["material_index"] == b["material_index"]).all()),
         "uv_layers": [a["uv_layers"], b["uv_layers"]], "active_render_uv": [a["active_render_uv"], b["active_render_uv"]], "slot_reports": []}
    if not r["per_face_material_index_identical"]:
        rep["problems"].append(key + ": per-face material index differs")
    if a["uv_layers"] != b["uv_layers"] or a["active_render_uv"] != b["active_render_uv"]:
        rep["problems"].append(key + ": UV layer names or the render UV layer differ")
    if len(a["slots"]) != len(b["slots"]):
        rep["problems"].append(key + ": slot count differs")
    for i, (x, y) in enumerate(zip(a["slots"], b["slots"])):
        tag = "%s slot %d" % (key, i); sr = {"slot": i, "older": x and x["name"], "newer": y and y["name"], "nodes": 0, "links": 0, "images": []}
        if (x is None) != (y is None):
            rep["problems"].append(tag + ": one side has no material"); r["slot_reports"].append(sr); continue
        if x is None:
            r["slot_reports"].append(sr); continue
        if x["name"] != y["name"]:
            rep["allowed_versioned_differences"].append("%s: material name %s -> %s" % (tag, x["name"], y["name"]))
        if x["props"] != y["props"]:
            rep["problems"].append("%s: material settings differ: %s" % (tag, {k: [x["props"].get(k), y["props"].get(k)] for k in set(x["props"]) | set(y["props"]) if x["props"].get(k) != y["props"].get(k)}))
        if set(x["nodes"]) != set(y["nodes"]):
            rep["problems"].append("%s: node sets differ: only older %s, only newer %s" % (tag, sorted(set(x["nodes"]) - set(y["nodes"])), sorted(set(y["nodes"]) - set(x["nodes"]))))
        for n in sorted(set(x["nodes"]) & set(y["nodes"])):
            p_, q_ = x["nodes"][n], y["nodes"][n]; sr["nodes"] += 1
            if p_["type"] != q_["type"]:
                rep["problems"].append("%s node %s: type %s -> %s" % (tag, n, p_["type"], q_["type"]))
            if p_["props"] != q_["props"]:
                rep["problems"].append("%s node %s: settings differ: %s" % (tag, n, {k: [p_["props"].get(k), q_["props"].get(k)] for k in set(p_["props"]) | set(q_["props"]) if p_["props"].get(k) != q_["props"].get(k)}))
            if p_["inputs"] != q_["inputs"]:
                rep["problems"].append("%s node %s: unlinked input values differ: %s" % (tag, n, {k: [p_["inputs"].get(k), q_["inputs"].get(k)] for k in set(p_["inputs"]) | set(q_["inputs"]) if p_["inputs"].get(k) != q_["inputs"].get(k)}))
            if "image" in p_ or "image" in q_:
                u, v = p_.get("image"), q_.get("image")
                sr["images"].append({"node": n, "older": u and {k: u[k] for k in ("path", "sha256", "colorspace", "alpha_mode", "packed", "size")}, "newer": v and {k: v[k] for k in ("path", "sha256", "colorspace", "alpha_mode", "packed", "size")}})
                if (u is None) != (v is None):
                    rep["problems"].append("%s node %s: image bound on one side only" % (tag, n))
                elif u is not None:
                    if not u["exists"] or not v["exists"]:
                        rep["problems"].append("%s node %s: image file missing on disk" % (tag, n))
                    elif u["sha256"] != v["sha256"]:
                        rep["problems"].append("%s node %s: image BYTES differ (%s... -> %s...)" % (tag, n, u["sha256"][:12], v["sha256"][:12]))
                    elif u["path"] != v["path"] or u["datablock"] != v["datablock"]:
                        rep["allowed_versioned_differences"].append("%s node %s: same image bytes %s... at a different path or name (%s -> %s)" % (tag, n, u["sha256"][:12], u["path"], v["path"]))
                    for k in ("colorspace", "alpha_mode", "packed", "source", "size"):
                        if u is not None and v is not None and u[k] != v[k]:
                            rep["problems"].append("%s node %s: image %s %s -> %s" % (tag, n, k, u[k], v[k]))
        sr["links"] = len(y["links"])
        if x["links"] != y["links"]:
            rep["problems"].append("%s: links differ: only older %s, only newer %s" % (tag, sorted(set(x["links"]) - set(y["links"])), sorted(set(y["links"]) - set(x["links"]))))
        r["slot_reports"].append(sr)
    rep["objects"][key] = r
rep["verdict"] = "EQUIVALENT" if not rep["problems"] else "PROBLEMS"
dst.write_text(json.dumps(rep, indent=1))
