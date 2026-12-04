"""SINGLE BLENDER WRITER for the CLOTHING-READY base body (long order phases 5-6): the welded asm-v5 body mesh, seam-aware UVs, the normal and ambient-occlusion bakes, the separate face objects
(eyes, teeth, tongue) parented to a head anchor, a .blend and a .glb.

    blender -b --factory-startup --python clothing_ready_package.py -- <spec.json>

Geometry is FROZEN here (nothing below moves a vertex of the body).  It refuses an existing output, a plan whose sha256 differs from the spec, a body with a boundary or non-manifold edge, and a
bake source that is not the hash-bound one.  Seams: the part-boundary rings plus the host-computed connecting paths (spec['seam_npz'], an N x 2 array of vertex ids).
"""
import hashlib
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from blender_scripts.authoring import stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = SPEC["out"]
GLB = SPEC["glb"]
OBJECT_NAME = "Lord_Z_Base_Body"
print("PROGRESS start clothing-ready", flush=True)
if os.path.exists(OUT) or os.path.exists(GLB):
    raise SystemExit("REFUSED: output exists")


def _die(t, v, tb):
    import traceback
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)


sys.excepthook = _die


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def progress(tag):
    print(f"PROGRESS {tag}", flush=True)


plan_sha = sha(SPEC["plan_npz"])
if plan_sha != SPEC["plan_sha256"]:
    raise SystemExit(f"REFUSED: plan {plan_sha} is not the hash-bound plan {SPEC['plan_sha256']}")
z = np.load(SPEC["plan_npz"])
V, F, FL = z["V"].astype(float), z["F"], z["F_len"]
face_part = z["face_part"].astype(int)
part_names = [str(n) for n in z["part_names"]]
seams = np.load(SPEC["seam_npz"])["edges"].astype(int)

bpy.ops.wm.read_factory_settings(use_empty=True)
faces, k = [], 0
for n in FL:
    faces.append(tuple(int(x) for x in F[k:k + n]))
    k += n
me = bpy.data.meshes.new(OBJECT_NAME)
me.from_pydata([tuple(v) for v in V], [], faces)
me.update()
for p in me.polygons:
    p.use_smooth = True
ob = bpy.data.objects.new(OBJECT_NAME, me)
bpy.context.scene.collection.objects.link(ob)
mat = bpy.data.materials.new("BASE_skin_lavender")
mat.diffuse_color = (0.612, 0.467, 0.663, 1.0)
me.materials.append(mat)
vparts = [set() for _ in range(len(V))]
for fi, f in enumerate(faces):
    for vi in f:
        vparts[vi].add(int(face_part[fi]))
for pi, name in enumerate(part_names):
    vg = ob.vertex_groups.new(name="PART_" + name)
    vg.add([i for i in range(len(V)) if pi in vparts[i]], 1.0, "REPLACE")
for key, val in (("af_component", "base-body assembly asm-v5"), ("af_task_id", SPEC["task_id"]), ("af_source_sha256", SPEC["source_sha256"]), ("af_plan_sha256", plan_sha), ("af_status", SPEC["status_label"]), ("af_not", SPEC["not_label"])):
    ob[key] = val

BAKE = SPEC["bake"]
progress("1-built")
bm = bmesh.new()
bm.from_mesh(me)
nb = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
if nb or nm:
    raise SystemExit(f"REFUSED: the body must be watertight and manifold (boundary {nb}, non-manifold {nm})")
# seams: every edge between two different parts + the host's connecting paths
fp = face_part
nseam = 0
bm.edges.ensure_lookup_table()
pair = {(int(min(a, b)), int(max(a, b))) for a, b in seams}
for e in bm.edges:
    lf = e.link_faces
    a, b = e.verts[0].index, e.verts[1].index
    if (len(lf) == 2 and fp[lf[0].index] != fp[lf[1].index]) or (min(a, b), max(a, b)) in pair:
        e.seam = True
        nseam += 1
bm.to_mesh(me)
bm.free()
progress(f"2-seams {nseam}")

res, hres = int(BAKE["resolution"]), int(BAKE["hit_resolution"])
sc = bpy.context.scene
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.unwrap(method="ANGLE_BASED", fill_holes=True, correct_aspect=True, margin=BAKE["island_margin"])
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.average_islands_scale()
bpy.ops.object.mode_set(mode="OBJECT")
# one density correction: each connected piece (a part's left or right component) is scaled about its own UV centroid so its MEDIAN face density equals the median over the pieces; then repacked
uvl = me.uv_layers.active
uv0 = np.empty(len(me.loops) * 2, np.float32)
uvl.data.foreach_get("uv", uv0)
uv0 = uv0.reshape(-1, 2).astype(float)
npoly = len(me.polygons)
seam_keys = {tuple(sorted(e.vertices)) for e in me.edges if e.use_seam}
owner = {}
for p_ in me.polygons:
    for ek in p_.edge_keys:
        if tuple(sorted(ek)) not in seam_keys:
            owner.setdefault(tuple(sorted(ek)), []).append(p_.index)
adj = [[] for _ in range(npoly)]
for fl in owner.values():
    if len(fl) == 2:
        adj[fl[0]].append(fl[1])
        adj[fl[1]].append(fl[0])
piece = -np.ones(npoly, np.int64)
npieces = 0
for st in range(npoly):
    if piece[st] >= 0:
        continue
    stack = [st]
    piece[st] = npieces
    while stack:
        a_ = stack.pop()
        for b_ in adj[a_]:
            if piece[b_] < 0:
                piece[b_] = npieces
                stack.append(b_)
    npieces += 1
rel, loops_of = np.zeros(npoly), []
for p_ in me.polygons:
    li = list(p_.loop_indices)
    loops_of.append(li)
    pts = uv0[li]
    x, y = pts[:, 0], pts[:, 1]
    ua = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    rel[p_.index] = math.sqrt(ua / p_.area) if p_.area > 1e-12 else 0.0
medians = np.array([np.median(rel[piece == k][rel[piece == k] > 0]) for k in range(npieces)])
target = float(np.median(medians))
corr = {}
for k in range(npieces):
    members = np.flatnonzero(piece == k)
    allloops = np.concatenate([loops_of[i] for i in members])
    c = uv0[allloops].mean(axis=0)
    fac = target / medians[k]
    uv0[allloops] = c + (uv0[allloops] - c) * fac
    corr[k] = round(float(fac), 3)
uvl.data.foreach_set("uv", uv0.astype(np.float32).ravel())
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.uv.select_all(action="SELECT")
bpy.ops.uv.pack_islands(margin=BAKE["island_margin"], rotate=False)
bpy.ops.object.mode_set(mode="OBJECT")
progress(f"3-unwrapped pieces {npieces} corrections {sorted(set(corr.values()))}")
uvl = me.uv_layers.active
uv = np.empty(len(me.loops) * 2, np.float32)
uvl.data.foreach_get("uv", uv)
uv = uv.reshape(-1, 2)
dens, ppart = [], {}
uv_area = a3 = 0.0
for p_ in me.polygons:
    pts = uv[list(p_.loop_indices)]
    x, y = pts[:, 0], pts[:, 1]
    ua = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    uv_area += ua
    a3 += p_.area
    if p_.area > 1e-12:
        d = res * math.sqrt(ua / p_.area)
        dens.append(d)
        ppart.setdefault(int(face_part[p_.index]), []).append(d)
dens = np.array(dens)
uvrep = {"layout": "seams on every part ring + connecting paths; unwrap ANGLE_BASED; average_islands_scale; per-piece median-density correction; pack_islands", "piece_density_corrections": corr, "seam_edges": nseam, "uv_min": uv.min(0).tolist(), "uv_max": uv.max(0).tolist(),
         "uv_area_used_fraction": round(uv_area, 4), "resolution": res,
         "texel_density_px_per_m": {"mean_area_weighted": round(res * math.sqrt(uv_area / a3), 1), "min": round(float(dens.min()), 1), "p5": round(float(np.percentile(dens, 5)), 1), "median": round(float(np.median(dens)), 1),
                                    "p95": round(float(np.percentile(dens, 95)), 1), "max": round(float(dens.max()), 1)},
         "median_density_per_part_px_per_m": {part_names[p]: round(float(np.median(v)), 1) for p, v in ppart.items()}}

# ---- bakes -------------------------------------------------------------------------------------------------------------------------------------------------------------------
if sha(BAKE["source_skin_npz"]) != BAKE["source_skin_sha256"]:
    raise SystemExit("REFUSED: bake source is not the hash-bound source")
zs = np.load(BAKE["source_skin_npz"])
sv, sf = zs["V"].astype(float), zs["F"].reshape(-1, 3)
sme = bpy.data.meshes.new("BAKE_SOURCE_skin")
sme.from_pydata([tuple(v) for v in sv], [], [tuple(int(i) for i in f) for f in sf])
sme.update()
for p_ in sme.polygons:
    p_.use_smooth = True
sob = bpy.data.objects.new("BAKE_SOURCE_skin", sme)
sc.collection.objects.link(sob)
em = bpy.data.materials.new("BAKE_SOURCE_emit")
em.use_nodes = True
nt = em.node_tree
for n in list(nt.nodes):
    nt.nodes.remove(n)
e_ = nt.nodes.new("ShaderNodeEmission")
e_.inputs["Color"].default_value = (1, 1, 1, 1)
o_ = nt.nodes.new("ShaderNodeOutputMaterial")
nt.links.new(e_.outputs["Emission"], o_.inputs["Surface"])
sme.materials.append(em)
sc.render.engine = "CYCLES"
sc.cycles.device = "CPU"
sc.cycles.samples = 1
sc.cycles.use_denoising = False
cmat = bpy.data.materials.new("BASE_skin_normal")
cmat.use_nodes = True
cnt = cmat.node_tree
me.materials.clear()
me.materials.append(cmat)
tex = cnt.nodes.new("ShaderNodeTexImage")


def bake_into(img, btype, selected_to_active=True, **kw):
    tex.image = img
    cnt.nodes.active = tex
    for x in bpy.context.selected_objects:
        x.select_set(False)
    if selected_to_active:
        sob.select_set(True)
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.bake(type=btype, use_selected_to_active=selected_to_active, cage_extrusion=BAKE["cage_extrusion_m"], max_ray_distance=BAKE["max_ray_distance_m"], margin=BAKE["margin_px"],
                        margin_type="EXTEND", use_clear=True, **kw)


hit = bpy.data.images.new("body_hit", hres, hres, alpha=False, float_buffer=False)
hit.generated_color = (0, 0, 0, 1)
hit.colorspace_settings.name = "Non-Color"
bake_into(hit, "EMIT")
progress("4-hit")
nrm = bpy.data.images.new("body_normal", res, res, alpha=False, float_buffer=False)
nrm.generated_color = (0.5, 0.5, 1.0, 1)
nrm.colorspace_settings.name = "Non-Color"
bake_into(nrm, "NORMAL", normal_space="TANGENT")
progress("5-normal")
hp = np.empty(hres * hres * 4, np.float32)
hit.pixels.foreach_get(hp)
hm = hp.reshape(hres, hres, 4)[..., 0] > 0.5
f_ = res // hres
hm = np.repeat(np.repeat(hm, f_, axis=0), f_, axis=1)
npx = np.empty(res * res * 4, np.float32)
nrm.pixels.foreach_get(npx)
npx = npx.reshape(res, res, 4)
neutral = np.array([0.5, 0.5, 1.0, 1.0], np.float32)
invalid = hm & (npx[..., 2] < 0.5)
reached_texels = int(hm.sum())
invalid_texels = int(invalid.sum())
npx[invalid] = neutral
npx[~hm] = neutral                      # whole-body source: texels no ray reached stay neutral (never a stray dark/light normal)
npx[..., 3] = 1.0
nrm.pixels.foreach_set(npx.ravel())
nrm.update()
base = os.path.splitext(OUT)[0]
hit.filepath_raw, hit.file_format = base + "-hitmask.png", "PNG"
hit.save()
nrm.filepath_raw, nrm.file_format = base + "-normal.png", "PNG"
nrm.save()
nrm.source = "FILE"
nrm.filepath = base + "-normal.png"
nrm.reload()
# ambient occlusion of the body itself (no source object): a second target image on the same UVs
sc.cycles.samples = int(BAKE.get("ao_samples", 32))
ares = int(BAKE.get("ao_resolution", 2048))
ao = bpy.data.images.new("body_ao", ares, ares, alpha=False, float_buffer=False)
ao.generated_color = (1, 1, 1, 1)
ao.colorspace_settings.name = "Non-Color"
sob.hide_render = True
bpy.data.objects.remove(sob)
bpy.data.meshes.remove(sme)
bpy.data.materials.remove(em)
tex.image = ao
cnt.nodes.active = tex
for x in bpy.context.selected_objects:
    x.select_set(False)
ob.select_set(True)
bpy.context.view_layer.objects.active = ob
bpy.ops.object.bake(type="AO", use_selected_to_active=False, margin=BAKE["margin_px"], margin_type="EXTEND", use_clear=True)
ao.filepath_raw, ao.file_format = base + "-ao.png", "PNG"
ao.save()
progress("6-ao")
np.savez(base + "-uv.npz", UV=uv.astype(np.float32), F_len=np.array([p_.loop_total for p_ in me.polygons], np.int32), face_part=face_part.astype(np.int16))
for n in list(cnt.nodes):
    cnt.nodes.remove(n)
out_n = cnt.nodes.new("ShaderNodeOutputMaterial")
bsdf = cnt.nodes.new("ShaderNodeBsdfPrincipled")
bsdf.inputs["Base Color"].default_value = (0.612, 0.467, 0.663, 1.0)
bsdf.inputs["Roughness"].default_value = 0.6
t2 = cnt.nodes.new("ShaderNodeTexImage")
nrm.filepath = "//" + os.path.basename(base) + "-normal.png"
t2.image = nrm
nmn = cnt.nodes.new("ShaderNodeNormalMap")
nmn.space = "TANGENT"
nmn.uv_map = uvl.name
cnt.links.new(t2.outputs["Color"], nmn.inputs["Color"])
cnt.links.new(nmn.outputs["Normal"], bsdf.inputs["Normal"])
cnt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
sc.render.engine = "BLENDER_WORKBENCH"
uvz_sha = sha(base + "-uv.npz")

BODYONLY = base + "-bodyonly.blend"                    # the board renderer wants exactly one mesh object: the body alone is saved first
bpy.ops.wm.save_as_mainfile(filepath=BODYONLY)
# ---- the face objects: separate meshes parented to a head anchor ------------------------------------------------------------------------------------------------------------------
anchor = bpy.data.objects.new("Head_Anchor", None)
anchor.location = tuple(SPEC["head_anchor"])
sc.collection.objects.link(anchor)
face_rep = {}
for fo in SPEC.get("face_objects", []):
    zf = np.load(fo["npz"])
    fv_, ff_ = zf["V"].astype(float), zf["F"].reshape(-1, 3)
    m2 = bpy.data.meshes.new(fo["name"])
    m2.from_pydata([tuple(v - np.asarray(SPEC["head_anchor"])) for v in fv_], [], [tuple(int(i) for i in f) for f in ff_])
    m2.update()
    for p_ in m2.polygons:
        p_.use_smooth = True
    o2 = bpy.data.objects.new(fo["name"], m2)
    sc.collection.objects.link(o2)
    o2.parent = anchor
    mm = bpy.data.materials.new("FACE_" + fo["name"])
    mm.diffuse_color = tuple(fo["color"]) + (1.0,)
    m2.materials.append(mm)
    o2["af_source"] = fo["source"]
    face_rep[fo["name"]] = {"tris": int(len(ff_)), "source": fo["source"]}
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rep = {"label": SPEC["status_label"], "plan_sha256": plan_sha, "vertices": len(me.vertices), "faces": len(me.polygons), "tris": int(sum(p.loop_total - 2 for p in me.polygons)), "boundary_edges": nb, "non_manifold_edges": nm,
       "uv": uvrep, "uv_npz_sha256": uvz_sha, "bake": {"resolution": res, "reached_normal_texels": reached_texels, "invalid_normal_texels": invalid_texels, "invalid_normal_fraction": float(invalid_texels) / max(1, reached_texels),
                                                          "normal_png": base + "-normal.png", "normal_png_sha256": sha(base + "-normal.png"), "hitmask_png": base + "-hitmask.png", "hitmask_png_sha256": sha(base + "-hitmask.png"),
                                                          "hit_resolution": hres, "source_skin_npz": BAKE["source_skin_npz"], "source_skin_sha256": BAKE["source_skin_sha256"], "source_faces": int(len(sf)),
                                                          "cage_extrusion_m": BAKE["cage_extrusion_m"], "max_ray_distance_m": BAKE["max_ray_distance_m"], "margin_px": BAKE["margin_px"],
                                                          "ao_png": base + "-ao.png", "ao_png_sha256": sha(base + "-ao.png"), "ao_resolution": ares, "ao_samples": int(sc.cycles.samples),
                                                          "uv_npz": base + "-uv.npz"}, "face_objects": face_rep, "bodyonly_blend": BODYONLY, "bodyonly_blend_sha256": sha(BODYONLY)}
bpy.ops.wm.save_as_mainfile(filepath=OUT)
bpy.ops.wm.open_mainfile(filepath=OUT)
me2 = bpy.data.objects[OBJECT_NAME].data
co = np.empty(len(me2.vertices) * 3, np.float32)
me2.vertices.foreach_get("co", co)
rep["readback_max_abs_diff_m"] = float(np.abs(co.reshape(-1, 3) - V).max())
if rep["readback_max_abs_diff_m"] > 1e-6:
    raise SystemExit("REFUSED: saved vertices differ from the plan")
rep["readback_uv_layers"] = [u.name for u in me2.uv_layers]
bpy.ops.export_scene.gltf(filepath=GLB, export_format="GLB", use_selection=False, export_apply=False, export_materials="EXPORT")
progress("7-saved")
rep["output"] = OUT
rep["output_sha256"] = sha(OUT)
rep["glb"] = GLB
rep["glb_sha256"] = sha(GLB)
json.dump(rep, open(OUT + ".report.json", "w"), indent=1)
rep["stage_report"] = str(stage_report.write_stage_report(Path(OUT), stage="clothing_ready_body", extra={"plan_sha256": plan_sha, "glb_sha256": rep["glb_sha256"], "vertices": rep["vertices"], "faces": rep["faces"]}))
json.dump(rep, open(OUT + ".report.json", "w"), indent=1)
print("CLOTHING_READY_DONE", json.dumps({k: rep[k] for k in ("vertices", "faces", "tris", "boundary_edges", "output_sha256", "glb_sha256")}))
