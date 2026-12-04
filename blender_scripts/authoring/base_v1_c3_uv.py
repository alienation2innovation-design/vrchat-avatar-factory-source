"""SINGLE BLENDER WRITER: BASE-v1 candidate 3 UV + bake stage.

    blender -b <c3_geom.blend (read only)> --python base_v1_c3_uv.py -- <spec.json>

  1. UNIFIED UV LAYOUT   one 8192 atlas in four quadrants: Q0 (u 0-.5, v .5-1) Lord Z's retained islands (head, feet, tail, upper arms, eyes) kept IN PLACE at native texel size, Q1 (u .5-1, v .5-1) the new
                         torso/leg region, Q2 (u 0-.5, v 0-.5) the left forearm/hand atlas, Q3 (u .5-1, v 0-.5) the right.  Retained islands are only translated and halved in UV (the atlas is built texel-exact).
  2. TEMPLATE UNWRAP     the new region (template material faces, including every bridge) is unwrapped and packed on a separate UV layer `bake` in [0,1].
  3. NORMAL BAKE         tangent-space normal map from the registered Meshy surface (body-authority triangles only, never the head, hands, feet, tail) onto that region, with a cage; the shorts band is masked afterwards.
  4. EXPORT              per-face arrays for the atlas stage (UV, class, vertex indices) and the writer's own report.
Nothing is deleted from the source; the result is a new file.  The vaulted GLB is not touched (only its registered vertex array, derived from it, is read).
"""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(SPEC["out"]):
    raise SystemExit("REFUSED: output exists; builds are immutable")
REP = {}
body = bpy.data.objects["Beeruz_Body"]
me = body.data
mats = [m.name if m else None for m in me.materials]
cls_of_slot = {}
for i, nme in enumerate(mats):
    if nme == "BASE_template_skin":
        cls_of_slot[i] = 3
    elif nme == "Material_0":
        cls_of_slot[i] = 1
    elif nme == "Material_0.001":
        cls_of_slot[i] = 2
    elif nme and nme.startswith("LB_Beeruz_Body"):
        cls_of_slot[i] = 0
    else:
        cls_of_slot[i] = -1
quad = {0: (0.0, 0.5), 1: (0.0, 0.0), 2: (0.5, 0.0), 3: (0.5, 0.5)}      # class -> (u offset, v offset); every quadrant is 0.5 x 0.5

# ------------------------------------------------------------------------------------------------ 0. hole-closure faces (ear holes) have no well-formed UV (their corners span several islands): they join the new region
uv0 = me.uv_layers[0]
tmpl_slot_i = [i for i, c in cls_of_slot.items() if c == 3][0]
moved_faces = []
for p in me.polygons:
    if cls_of_slot.get(p.material_index) == 0:
        u = np.array([[*uv0.data[l].uv] for l in p.loop_indices])
        if (u.max(0) - u.min(0)).max() > 0.02 or not u.any():
            p.material_index = tmpl_slot_i
            moved_faces.append(p.index)
REP["uv_repair"] = {"hole_closure_faces_moved_to_the_new_region": len(moved_faces)}

# ------------------------------------------------------------------------------------------------ 2. template unwrap on the `bake` layer
bake_uv = me.uv_layers.new(name="bake")
for d in bake_uv.data:
    d.uv = (5.0, 5.0)
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
tmpl_faces = [f.index for f in bm.faces if cls_of_slot.get(f.material_index) == 3]
bm.free()
bpy.ops.object.select_all(action="DESELECT")
body.select_set(True)
bpy.context.view_layer.objects.active = body
bpy.ops.object.mode_set(mode="EDIT")
bm = bmesh.from_edit_mesh(me)
bm.faces.ensure_lookup_table()
for f in bm.faces:
    f.select = cls_of_slot.get(f.material_index) == 3
bm.select_flush(True)
bmesh.update_edit_mesh(me)
me.uv_layers.active = me.uv_layers["bake"]
bpy.context.scene.tool_settings.use_uv_select_sync = True
bpy.ops.uv.smart_project(angle_limit=math.radians(SPEC["unwrap"]["angle_deg"]), island_margin=SPEC["unwrap"]["margin"], correct_aspect=True, scale_to_bounds=False)
bpy.ops.uv.pack_islands(margin=SPEC["unwrap"]["margin"], rotate=False)
bpy.ops.object.mode_set(mode="OBJECT")
bk = me.uv_layers["bake"]
tuv = np.array([[*bk.data[l].uv] for p in me.polygons if cls_of_slot.get(p.material_index) == 3 for l in p.loop_indices])
REP["template_unwrap"] = {"faces": len(tmpl_faces), "uv_min": [round(float(x), 4) for x in tuv.min(0)], "uv_max": [round(float(x), 4) for x in tuv.max(0)]}
# scale the packed islands to fill [0,1]^2 once (pack_islands may leave slack)
lo, hi = tuv.min(0), tuv.max(0)
scale = 1.0 / np.maximum(hi - lo, 1e-6)
sc_min = float(scale.min())
for p in me.polygons:
    if cls_of_slot.get(p.material_index) == 3:
        for l in p.loop_indices:
            u, v = bk.data[l].uv
            bk.data[l].uv = ((u - lo[0]) * sc_min, (v - lo[1]) * sc_min)

# ------------------------------------------------------------------------------------------------ 1. unified UV layout for the shipped layer
uv0 = me.uv_layers[0]                                          # re-fetched: adding a layer and leaving edit mode invalidate earlier layer references
bk = me.uv_layers["bake"]
assert uv0.name != "bake"
faces_out = []
for p in me.polygons:
    c = cls_of_slot.get(p.material_index, -1)
    ou, ov = quad.get(c, (0.0, 0.0))
    for l in p.loop_indices:
        if c == 3:
            u, v = bk.data[l].uv
        else:
            u, v = uv0.data[l].uv
        uv0.data[l].uv = (u * 0.5 + ou, v * 0.5 + ov)
for nme in ("LeftEye", "RightEye"):
    e = bpy.data.objects[nme]
    for d in e.data.uv_layers.active.data:
        d.uv = (d.uv[0] * 0.5, d.uv[1] * 0.5 + 0.5)                              # the eye islands live in Q0 beside Lord Z's retained skin

# ------------------------------------------------------------------------------------------------ 3. normal bake from the registered Meshy body-authority surface
MV = np.load(SPEC["meshy"]["registered_V"]).astype(float)
MT = np.load(SPEC["meshy"]["tris"])["T"]
cen = MV[MT].mean(1)
keep = (cen[:, 2] > 0.10) & (cen[:, 2] < 1.52)
tail = (cen[:, 1] > 0.17) | ((np.abs(cen[:, 0]) < 0.05) & (cen[:, 1] > 0.125))
keep &= ~(tail & (cen[:, 2] < 1.10))
keep &= ~((cen[:, 2] > 0.80) & (cen[:, 2] < 1.20) & (np.abs(cen[:, 0]) > 0.27))
keep &= ~((cen[:, 2] >= 1.20) & (np.abs(cen[:, 0]) > 0.36))
used = np.unique(MT[keep])
remap = -np.ones(len(MV), np.int64)
remap[used] = np.arange(len(used))
hi_me = bpy.data.meshes.new("MESHY_BODYAUTH_HI")
hi_me.from_pydata([tuple(v) for v in MV[used]], [], [tuple(remap[t]) for t in MT[keep]])
hi_me.update()
for p in hi_me.polygons:
    p.use_smooth = True
hi = bpy.data.objects.new("MESHY_BODYAUTH_HI", hi_me)
bpy.context.scene.collection.objects.link(hi)
REP["hi_poly"] = {"tris": int(keep.sum()), "note": "body-authority triangles only; head, hands, feet, tail, arms excluded"}

# low object: only the template-region faces, own mesh, bake UV active
bm = bmesh.new()
bm.from_mesh(me)
bm.faces.ensure_lookup_table()
drop = [f for f in bm.faces if cls_of_slot.get(f.material_index) != 3]
bmesh.ops.delete(bm, geom=drop, context="FACES")
for v in [v for v in bm.verts if not v.link_faces]:
    bm.verts.remove(v)
lo_me = bpy.data.meshes.new("LOW_TEMPLATE_REGION")
bm.to_mesh(lo_me)
bm.free()
lo_me.uv_layers.active = lo_me.uv_layers["bake"]
lo_me.uv_layers["bake"].active_render = True
for p in lo_me.polygons:
    p.use_smooth = True
low = bpy.data.objects.new("LOW_TEMPLATE_REGION", lo_me)
bpy.context.scene.collection.objects.link(low)
res = SPEC["bake"]["resolution"]
img = bpy.data.images.new("BAKE_NORMAL", width=res, height=res, alpha=False, float_buffer=False)
img.colorspace_settings.name = "Non-Color"
mat = bpy.data.materials.new("BAKE_TMP")
mat.use_nodes = True
tn = mat.node_tree.nodes.new("ShaderNodeTexImage")
tn.image = img
mat.node_tree.nodes.active = tn
lo_me.materials.append(mat)
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.render.bake.use_selected_to_active = True
sc.render.bake.cage_extrusion = SPEC["bake"]["cage_m"]
sc.render.bake.max_ray_distance = SPEC["bake"]["max_ray_m"]
sc.render.bake.margin = SPEC["bake"]["margin_px"]
sc.render.bake.normal_space = "TANGENT"
sc.render.bake.target = "IMAGE_TEXTURES"
bpy.ops.object.select_all(action="DESELECT")
hi.select_set(True)
low.select_set(True)
bpy.context.view_layer.objects.active = low
bpy.ops.object.bake(type="NORMAL")
img.filepath_raw = SPEC["bake"]["out_png"]
img.file_format = "PNG"
img.save()
REP["bake"] = {"resolution": res, "cage_m": SPEC["bake"]["cage_m"], "max_ray_m": SPEC["bake"]["max_ray_m"], "png": SPEC["bake"]["out_png"]}
bpy.data.objects.remove(hi, do_unlink=True)
bpy.data.objects.remove(low, do_unlink=True)
bpy.data.meshes.remove(hi_me)
bpy.data.meshes.remove(lo_me)

# ------------------------------------------------------------------------------------------------ 4. export per-face arrays for the atlas stage
n = len(me.vertices)
P = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", P)
gname = {g.index: g.name for g in body.vertex_groups}
cls, vi, uvs, offs, dom = [], [], [], [0], []
for p in me.polygons:
    cls.append(cls_of_slot.get(p.material_index, -1))
    vi.extend(p.vertices)
    uvs.extend([[*uv0.data[l].uv] for l in p.loop_indices])
    offs.append(len(vi))
    cnt = {}
    for v in p.vertices:
        for g in me.vertices[v].groups:
            cnt[gname[g.group]] = cnt.get(gname[g.group], 0.0) + g.weight
    dom.append(max(cnt, key=cnt.get) if cnt else "")
bake_loops = np.array([[*bk.data[l].uv] for p in me.polygons for l in p.loop_indices])
np.savez_compressed(SPEC["out"] + ".faces.npz", cls=np.array(cls), vi=np.array(vi), uv=np.array(uvs), offs=np.array(offs), dom=np.array(dom), V=P.reshape(-1, 3), bake_uv=bake_loops)
me.uv_layers.remove(me.uv_layers["bake"])                   # the shipped mesh carries ONE unified UV layer; the unwrap layout survives inside it (Q1)
bpy.context.scene.render.engine = "BLENDER_EEVEE_NEXT"
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"], compress=True)
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_c3_uv')
json.dump(REP, open(SPEC["out"] + ".report.json", "w"), indent=1)
print("C3_UV_DONE", json.dumps(REP)[:400])
