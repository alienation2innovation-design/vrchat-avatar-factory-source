"""S2/S8 (Blender writer): assemble the SHIP candidate.  From the rigged, viseme'd LOD body: drop the face objects that ride inside the sealed head (Track B paints the eyes on the body texture), add the garment and
jewelry pieces as ONE merged skinned mesh (<= 2 skinned meshes in total), weight each garment vertex from the body's own weights (inverse distance over its 3 nearest body vertices, 4 influences), give the body its
albedo + normal material and the garment its flat materials (cloth green, gold, gem), and save a NEW versioned .blend.  The albedo is the PROVISIONAL swatch passed in the spec.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/s8_assemble.py -- spec.json
spec = {blend, out_blend, albedo, normal, report, pieces:[{npz, name, material}], materials:{name:{color,metallic,rough}}, label}
"""
import json
import os
import sys

import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
arm = bpy.data.objects["Armature"]
removed = []
for o in list(bpy.data.objects):
    if o.type == "MESH" and o.name != body.name:
        removed.append(o.name)
        bpy.data.objects.remove(o)
    elif o.type == "EMPTY" and o.name == "Head_Anchor":
        removed.append(o.name)
        bpy.data.objects.remove(o)


def principled(name, color=None, metallic=0.0, rough=0.5, albedo=None, normal=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    pb = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    pb.inputs["Metallic"].default_value = metallic
    pb.inputs["Roughness"].default_value = rough
    if albedo:
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = bpy.data.images.load(albedo)
        tx.image.colorspace_settings.name = "sRGB"
        tx.name = "Albedo"
        nt.links.new(tx.outputs["Color"], pb.inputs["Base Color"])
    else:
        pb.inputs["Base Color"].default_value = (*color, 1.0)
    if normal:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = bpy.data.images.load(normal)
        tn.image.colorspace_settings.name = "Non-Color"
        tn.name = "Normal"
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], pb.inputs["Normal"])
    return m


body.data.materials.clear()
body.data.materials.append(principled("Lord_Z_Body", albedo=spec["albedo"], normal=spec["normal"], rough=0.6))
mats = {n: principled("Lord_Z_" + n, color=v["color"], metallic=v.get("metallic", 0.0), rough=v.get("rough", 0.5), albedo=v.get("albedo"), normal=v.get("normal")) for n, v in spec["materials"].items()}

# body weights as arrays
me = body.data
bone_names = [g.name for g in body.vertex_groups]
BW = np.zeros((len(me.vertices), len(bone_names)), np.float32)
for v in me.vertices:
    for g in v.groups:
        BW[v.index, g.group] = g.weight
BV = np.array([tuple(body.matrix_world @ v.co) for v in me.vertices])

# merged garment mesh
Vs, Fs, mat_idx, UVs = [], [], [], []
slot_names = list(mats)
base = 0
pieces_rep = {}
# pieces are merged in material-slot order: the FBX/Unity submesh order is the order of FIRST USE, so the merge order must equal the slot order Unity binds (tools/phase/LordZShip.cs.txt)
for pc in sorted(spec["pieces"], key=lambda q: slot_names.index(q["material"])):
    z = np.load(pc["npz"])
    v, f = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    Vs.append(v)
    UVs.append(z["UV"].astype(float) if "UV" in z.files else np.zeros((len(v), 2)))     # Y4: textured garment pieces carry a UV per vertex (seams already split)
    Fs.append(f + base)
    mat_idx += [slot_names.index(pc["material"])] * len(f)
    pieces_rep[pc["name"]] = {"triangles": int(len(f)), "material": pc["material"]}
    base += len(v)
V = np.vstack(Vs)
F = np.vstack(Fs)
gme = bpy.data.meshes.new("Lord_Z_Garments")
gme.from_pydata(V.tolist(), [], F.tolist())
gme.update()
for n in slot_names:
    gme.materials.append(mats[n])
for p, mi in zip(gme.polygons, mat_idx):
    p.material_index = mi
    p.use_smooth = True
UVA = np.vstack(UVs)
uvl = gme.uv_layers.new(name="UVMap")                                # flat materials ignore it; textured pieces (trousers, panel) use it
vi = np.empty(len(gme.loops), np.int32)
gme.loops.foreach_get("vertex_index", vi)
uvl.data.foreach_set("uv", UVA[vi].astype(np.float32).reshape(-1))
gob = bpy.data.objects.new("Lord_Z_Garments", gme)
bpy.context.scene.collection.objects.link(gob)
# weights: 3 nearest body vertices, inverse distance
GW = np.zeros((len(V), 4))
GI = np.zeros((len(V), 4), int)
for s in range(0, len(V), 1500):
    P = V[s:s + 1500]
    d = np.linalg.norm(P[:, None, :] - BV[None, :, :], axis=2)
    nn = np.argpartition(d, 3, axis=1)[:, :3]
    dd = np.take_along_axis(d, nn, axis=1)
    w = 1.0 / (dd + 1e-4) ** 2
    w /= w.sum(axis=1, keepdims=True)
    acc = np.einsum("nk,nkb->nb", w, BW[nn])
    top = np.argsort(-acc, axis=1)[:, :4]
    tw = np.take_along_axis(acc, top, axis=1)
    tw /= np.maximum(tw.sum(axis=1, keepdims=True), 1e-9)
    GI[s:s + 1500], GW[s:s + 1500] = top, tw
for n in bone_names:
    gob.vertex_groups.new(name=n)
for k in range(4):
    for ci in np.unique(GI[:, k]):
        sel = np.flatnonzero((GI[:, k] == ci) & (GW[:, k] > 1e-5))
        for wv in np.unique(np.round(GW[sel, k], 3)):
            vs = sel[np.round(GW[sel, k], 3) == wv]
            gob.vertex_groups[bone_names[ci]].add([int(x) for x in vs], float(wv), "REPLACE")
gob.parent = arm
mod = gob.modifiers.new("Armature", "ARMATURE")
mod.object = arm
bad = 0
for v in gme.vertices:
    gs = [g for g in v.groups if g.weight > 1e-6]
    if len(gs) > 4 or not gs:
        bad += 1
rep = {"label": spec["label"], "removed_objects": removed, "body_triangles": len(body.data.polygons), "garment_triangles": int(len(F)), "total_triangles": int(len(body.data.polygons) + len(F)),
       "skinned_meshes": 2, "material_slots": 1 + len(slot_names), "bones": len(arm.data.bones), "garment_vertices": int(len(V)), "garment_vertices_unweighted_or_over4": int(bad), "pieces": pieces_rep,
       "shape_keys": [k.name for k in body.data.shape_keys.key_blocks] if body.data.shape_keys else []}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("ASSEMBLED", json.dumps(rep)[:600], flush=True)
