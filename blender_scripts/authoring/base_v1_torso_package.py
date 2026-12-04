"""SINGLE BLENDER WRITER (run through factory.avatar.writer_progress.run_visible_writer): assemble the torso-back-pelvis package candidate from a hash-bound plan.

    blender -b --factory-startup --python base_v1_torso_package.py -- <spec.json>

The geometry was built and MEASURED by factory/avatar/c5_torso.py (numpy); this writer only materialises it, so what is saved is exactly what was measured: one mesh object, one skin material, a vertex group per
interface ring, the bound source identity as custom properties.  It re-measures the topology from the actual Blender mesh (boundary / non-manifold edges, ring edge counts), checks the saved vertices equal the plan,
prints PROGRESS lines on stdout while it works (no renders, no images), and refuses an existing output.
"""
import hashlib
import json
import os
import sys

import bmesh
import bpy
import mathutils
import numpy as np
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
# ONE Blender writer for every unified-body region (neck-shoulders order R4): the region is a spec parameter, torso-back-pelvis by default.  Nothing else about the writer differs.
REGION = SPEC.get("region", "torso-back-pelvis")
OBJECT_NAME = SPEC.get("object_name", "Torso_Back_Pelvis")
CAPTURE_Z = float(SPEC.get("capture_z", 1.0))
OUT = SPEC["out"]
print(f"PROGRESS start {REGION}", flush=True)
if os.path.exists(OUT):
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


plan_sha = sha(SPEC["plan_npz"])
if plan_sha != SPEC["plan_sha256"]:
    raise SystemExit(f"REFUSED: plan {plan_sha} is not the hash-bound plan {SPEC['plan_sha256']}")
z = np.load(SPEC["plan_npz"])
V, F, FL = z["V"].astype(float), z["F"], z["F_len"]
rings = json.load(open(SPEC["rings_json"]))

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
mat.diffuse_color = tuple(c / 255.0 for c in (156, 119, 169)) + (1.0,)
me.materials.append(mat)
for name, r in rings.items():                       # one vertex group per interface ring (the next package attaches to exactly these vertices)
    vg = ob.vertex_groups.new(name="RING_" + name)
    vg.add(list(r["loop"]), 1.0, "REPLACE")
for key, val in (("af_component", REGION), ("af_task_id", SPEC["task_id"]), ("af_source_sha256", SPEC["source_sha256"]), ("af_plan_sha256", plan_sha),
                 ("af_status", SPEC.get("status_label", "PENDING_GARY_VISUAL_APPROVAL")), ("af_not", SPEC.get("not_label", "NOT a production-approved body: candidate for Gary's visual review; nkK1/t1-t3 were never inputs"))):
    ob[key] = val

def progress(tag):
    """One progress line on the writer's stdout (the progress window tails it).  Headless Blender has no viewport: no render is made and no image is written."""
    print(f"PROGRESS {tag}", flush=True)


BAKE = SPEC.get("bake")
BAKE_REPORT = None


def uv_and_bake():
    """Geometry is FROZEN here (nothing below moves a vertex).  1) torso UV island layout with uniform texel density (smart project -> average island scale -> pack) and the density recorded; 2) tangent-space NORMAL bake from the
    bound Meshy source's exposed-skin faces onto the candidate with the settings recorded; 3) a hit pass (white emission baked from the source) so the evidence says which texels the rays actually reached; 4) the candidate material
    carries the baked normal map.  The bake source and every bake scaffold are removed before the candidate is saved."""
    import math
    res, hres = int(BAKE["resolution"]), int(BAKE["hit_resolution"])
    sc = bpy.context.scene
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(BAKE["angle_limit_deg"]), island_margin=BAKE["island_margin"], area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=BAKE["island_margin"], rotate=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    uvl = me.uv_layers.active
    uv = np.empty(len(me.loops) * 2, np.float32)
    uvl.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    dens, uv_area, a3 = [], 0.0, 0.0
    for p_ in me.polygons:
        pts = uv[list(p_.loop_indices)]
        x, y = pts[:, 0], pts[:, 1]
        ua = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        uv_area += ua
        a3 += p_.area
        if p_.area > 1e-12:
            dens.append(res * math.sqrt(ua / p_.area))
    dens = np.array(dens)
    uvrep = {"layout": "smart_project(angle %s deg, margin %s) -> average_islands_scale -> pack_islands" % (BAKE["angle_limit_deg"], BAKE["island_margin"]), "uv_min": uv.min(0).tolist(), "uv_max": uv.max(0).tolist(),
             "uv_area_used_fraction": round(uv_area, 4), "resolution": res,
             "texel_density_px_per_m": {"mean_area_weighted": round(res * math.sqrt(uv_area / a3), 1), "min": round(float(dens.min()), 1), "p5": round(float(np.percentile(dens, 5)), 1),
                                        "median": round(float(np.median(dens)), 1), "p95": round(float(np.percentile(dens, 95)), 1), "max": round(float(dens.max()), 1)}}
    uvrep["texel_density_px_per_m"]["px_per_mm_mean"] = round(uvrep["texel_density_px_per_m"]["mean_area_weighted"] / 1000.0, 3)
    # the bound source (exposed-skin faces only: a bake must never carry the garments' relief into the nude body)
    if sha(BAKE["source_skin_npz"]) != BAKE["source_skin_sha256"]:
        raise SystemExit("REFUSED: bake source is not the hash-bound exposed-skin source")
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
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (1, 1, 1, 1)
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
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

    def bake_into(img, btype, **kw):
        tex.image = img
        cnt.nodes.active = tex
        for x in bpy.context.selected_objects:
            x.select_set(False)
        sob.select_set(True)
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.bake(type=btype, use_selected_to_active=True, cage_extrusion=BAKE["cage_extrusion_m"], max_ray_distance=BAKE["max_ray_distance_m"], margin=BAKE["margin_px"],
                            margin_type="EXTEND", use_clear=True, **kw)

    hit = bpy.data.images.new("torso_hit", hres, hres, alpha=False, float_buffer=False)
    hit.generated_color = (0, 0, 0, 1)
    hit.colorspace_settings.name = "Non-Color"
    bake_into(hit, "EMIT")
    nrm = bpy.data.images.new("torso_normal", res, res, alpha=False, float_buffer=False)
    nrm.generated_color = (0.5, 0.5, 1.0, 1)
    nrm.colorspace_settings.name = "Non-Color"
    bake_into(nrm, "NORMAL", normal_space="TANGENT")
    # FEATHER: at the boundary of the reached texels the source skin patch ends and its edge normals (computed from the patch alone) are not the body's: blend the baked normal to neutral over `feather_px` texels
    hp = np.empty(hres * hres * 4, np.float32)
    hit.pixels.foreach_get(hp)
    hm = hp.reshape(hres, hres, 4)[..., 0] > 0.5
    f = res // hres
    hm = np.repeat(np.repeat(hm, f, axis=0), f, axis=1)
    cur, wsum = hm.copy(), np.zeros(hm.shape, np.float32)
    nf = int(BAKE["feather_px"])
    if BAKE.get("feather_m"):                      # seam order rev 2 R4: the feather is one target row long, in texels at this map's own density
        nf = max(1, int(round(float(BAKE["feather_m"]) * float(uvrep["texel_density_px_per_m"]["mean_area_weighted"]))))
    for _ in range(nf):
        e = cur.copy()
        e[1:, :] &= cur[:-1, :]
        e[:-1, :] &= cur[1:, :]
        e[:, 1:] &= cur[:, :-1]
        e[:, :-1] &= cur[:, 1:]
        cur = e
        wsum += cur
    wt = (wsum / nf).astype(np.float32)
    if BAKE.get("whole_torso"):                    # seam order rev 3 R1: the source carries copies of the derived faces, every texel of the mesh is reached, and there is no patch edge to feather
        wt = hm.astype(np.float32)
    npx = np.empty(res * res * 4, np.float32)
    nrm.pixels.foreach_get(npx)
    npx = npx.reshape(res, res, 4)
    neutral = np.array([0.5, 0.5, 1.0, 1.0], np.float32)
    # G1 is evaluated on the raw reached bake before feathering.  A reached
    # tangent-space texel with blue below 0.5 is invalid/back-facing evidence,
    # not a dark normal that may be blended into the delivered map.
    invalid = hm & (npx[..., 2] < 0.5)
    reached_texels = int(hm.sum())
    invalid_normal_texels = int(invalid.sum())
    invalid_normal_fraction = (
        float(invalid_normal_texels) / max(1, reached_texels))
    npx[invalid] = neutral
    npx = neutral + wt[..., None] * (npx - neutral)
    npx[..., 3] = 1.0
    nrm.pixels.foreach_set(npx.ravel())
    nrm.update()
    base = os.path.splitext(OUT)[0]
    hit.filepath_raw, hit.file_format = base + "-hitmask.png", "PNG"
    hit.save()
    nrm.filepath_raw, nrm.file_format = base + "-normal.png", "PNG"
    nrm.save()
    # A generated image with a filepath is still generated data after the
    # saved blend is reopened.  Rebind the bytes as a real file dependency so
    # the review renderer reads the PNG that was just baked.
    nrm.source = "FILE"
    nrm.filepath = base + "-normal.png"
    nrm.reload()
    # the hit evidence needs a rasteriser (PIL is not in Blender): the UVs go beside the candidate and the host job computes reached-texel coverage per zone from the hit mask + these UVs
    np.savez(base + "-uv.npz", UV=uv.astype(np.float32), F_len=np.array([p_.loop_total for p_ in me.polygons], np.int32))
    cov = {"uv_npz": base + "-uv.npz", "uv_npz_sha256": sha(base + "-uv.npz"), "computed_by": "host job (torso_job.step_bake_evidence)"}
    # candidate material: clay-skin base colour + the baked normal map
    for n in list(cnt.nodes):
        cnt.nodes.remove(n)
    out_n = cnt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = cnt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.612, 0.467, 0.663, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.6
    t2 = cnt.nodes.new("ShaderNodeTexImage")
    nrm.filepath = "//" + os.path.basename(base) + "-normal.png"
    t2.image = nrm
    nm = cnt.nodes.new("ShaderNodeNormalMap")
    nm.space = "TANGENT"
    nm.uv_map = uvl.name
    cnt.links.new(t2.outputs["Color"], nm.inputs["Color"])
    cnt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    cnt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    bpy.data.objects.remove(sob)
    bpy.data.meshes.remove(sme)
    bpy.data.materials.remove(em)
    bpy.data.images.remove(hit)
    sc.render.engine = "BLENDER_WORKBENCH"
    return {"uv": uvrep, "bake": {"type": "NORMAL (tangent space), selected-to-active, Cycles CPU, 1 sample", "resolution": res, "cage_extrusion_m": BAKE["cage_extrusion_m"],
                                  "max_ray_distance_m": BAKE["max_ray_distance_m"], "cage": "none (ray extrusion only)", "margin_px": BAKE["margin_px"], "margin_type": "EXTEND", "feather_px": BAKE["feather_px"],
                                  "source_skin_npz": BAKE["source_skin_npz"], "source_skin_sha256": BAKE["source_skin_sha256"], "source_faces": int(len(sf)), "normal_png": base + "-normal.png",
                                  "reached_normal_texels": reached_texels, "invalid_normal_texels": invalid_normal_texels,
                                  "invalid_normal_fraction": invalid_normal_fraction,
                                  "normal_png_sha256": sha(base + "-normal.png"), "hitmask_png": base + "-hitmask.png", "hitmask_png_sha256": sha(base + "-hitmask.png"), "hit_resolution": hres,
                                  "hit_evidence": cov}}


progress("1-built")
bm = bmesh.new()
bm.from_mesh(me)
nb = sum(1 for e in bm.edges if len(e.link_faces) == 1)
nm = sum(1 for e in bm.edges if len(e.link_faces) > 2)
ring_edges = sum(len(r["loop"]) for r in rings.values())
bm.free()
rep = {"label": SPEC.get("status_label", "PENDING_GARY_VISUAL_APPROVAL"), "component": REGION, "source_sha256": SPEC["source_sha256"], "plan_sha256": plan_sha, "vertices": len(me.vertices), "faces": len(me.polygons),
       "tris": int(sum(p.loop_total - 2 for p in me.polygons)), "boundary_edges": nb, "non_manifold_edges": nm, "ring_edges_expected": ring_edges, "rings": {k: len(v["loop"]) for k, v in rings.items()}}
if nb != ring_edges or nm:
    raise SystemExit(f"REFUSED: Blender topology differs from the plan (boundary {nb} vs rings {ring_edges}, non-manifold {nm})")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
if BAKE:
    rep["uv_and_bake"] = uv_and_bake()
    bm2 = bmesh.new()
    bm2.from_mesh(me)
    if sum(1 for e in bm2.edges if len(e.link_faces) == 1) != ring_edges or len(me.vertices) != len(V):
        raise SystemExit("REFUSED: UV/bake changed the geometry")
    bm2.free()
bpy.ops.wm.save_as_mainfile(filepath=OUT)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='base_v1_torso_package')
# read-back: the saved file's vertices must equal the plan
bpy.ops.wm.open_mainfile(filepath=OUT)
me2 = bpy.data.objects[OBJECT_NAME].data
co = np.empty(len(me2.vertices) * 3, np.float32)
me2.vertices.foreach_get("co", co)
rep["readback_max_abs_diff_m"] = float(np.abs(co.reshape(-1, 3) - V).max())
if rep["readback_max_abs_diff_m"] > 1e-6:
    raise SystemExit("REFUSED: saved vertices differ from the plan")
if BAKE:
    rep["readback_uv_layers"] = [u.name for u in me2.uv_layers]
    if not me2.uv_layers or not me2.materials[0].use_nodes:
        raise SystemExit("REFUSED: the saved candidate lost its UVs or its normal-map material")
progress("2-saved")
rep["output"] = OUT
rep["output_sha256"] = sha(OUT)
json.dump(rep, open(OUT + ".report.json", "w"), indent=1)
print("REGION_PACKAGE_DONE", REGION, json.dumps({k: rep[k] for k in ("vertices", "faces", "tris", "boundary_edges", "output_sha256")}))
