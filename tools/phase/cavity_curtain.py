"""Blender writer: add small DARK CURTAIN panels inside the mouth cavity to backstop sight-lines that escape through the
torn lip-band shard gaps (lz-lip-edge-zigzag 'penetration/mouth_interior': backdrop-grey stripes in the three-quarter
views).  Pure addition: no existing vertex, key, weight, UV or face changes; the panels are static (same position in every
shape key), ride the bone weights of the nearest existing vertex, use the body material, and sample a declared dark atlas
spot.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/cavity_curtain.py -- spec.json
spec = {blend, out_blend, report, object, panels: [{name, corners: [c00, c10, c01, c11] (xyz metres; bilinear sheet),
        grid [nu, nv], uv_anchor [u, v]}], min_clearance_mm (1.0), ray_check {aa_key, yaws_deg [35, -35], span [sx, sy],
        grid [W, H], cam_back_m}, derivation}

WHY.  A ray probe on the exact candidate measured sight-lines entering a shard gap, crossing the HOLLOW head interior (the
old cavity bag was absorbed by the tongue-slot reconstruction; cross-sections show nothing between the tongue island and
the shell at |x| 30..55 mm), and exiting a far-side gap.  The panels fill exactly the measured corridors.  The writer
refuses if any panel vertex comes closer than min_clearance_mm to the existing mesh in ANY key, and reports its own
escape-ray recount (same cameras as the probe) so the screen is part of the evidence.  Both panel sides render under the
double-sided body material; the panels read as the dark interior they sit in."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
clearance = float(spec.get("min_clearance_mm", 1.0)) / 1000.0
panels = spec["panels"]

order_names = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order_names)
n_old = len(me.vertices)
keys = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}

# ---- panel geometry (world = object space here; the armature's object transform is identity for this product) ----
def build_panel(p):
    c00, c10, c01, c11 = [np.asarray(c, float) for c in p["corners"]]
    nu, nv = int(p["grid"][0]), int(p["grid"][1])
    V = []
    for j in range(nv + 1):
        t = j / nv
        a = c00 * (1 - t) + c01 * t
        b = c10 * (1 - t) + c11 * t
        for i in range(nu + 1):
            s = i / nu
            V.append(a * (1 - s) + b * s)
    F = []
    for j in range(nv):
        for i in range(nu):
            k0 = j * (nu + 1) + i
            F.append([k0, k0 + 1, k0 + nu + 2, k0 + nu + 1])
    return np.array(V), F

panel_verts, panel_faces, panel_meta = [], [], []
for p in panels:
    V, F = build_panel(p)
    base = sum(len(v) for v in panel_verts)
    panel_verts.append(V)
    panel_faces.extend([[base + i for i in f] for f in F])
    panel_meta.append({"name": p["name"], "vertices": len(V), "quads": len(F)})
allV = np.vstack(panel_verts)

# ---- clearance in EVERY key: the panels are static; the mesh moves around them ----
tri_all = []
for pl in me.polygons:
    vs = list(pl.vertices)
    for j in range(1, len(vs) - 1):
        tri_all.append([vs[0], vs[j], vs[j + 1]])
rep = {"panels": panel_meta, "new_vertices": int(len(allV)), "new_quads": len(panel_faces), "keys": {}}
problems = []
for kname, P in keys.items():
    bvh = BVHTree.FromPolygons([Vector(x) for x in P], tri_all, all_triangles=True)
    dmin, worst = 1.0, None
    for j, q in enumerate(allV):
        hit = bvh.find_nearest(Vector(q))
        d = hit[3] if hit[0] is not None else 1.0
        if d < dmin:
            dmin, worst = d, (int(j), [round(float(c) * 1000, 1) for c in q])
    rep["keys"][kname] = {"min_clearance_mm": round(dmin * 1000, 2), "worst_panel_vertex": worst}
    if dmin < clearance:
        problems.append("%s: panel clearance %.2f mm < %.2f" % (kname, dmin * 1000, clearance * 1000))
if problems:
    json.dump(dict(rep, refused=problems), open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: " + "; ".join(problems[:4]))

# ---- the writer's own escape-ray recount (before vs after), same construction as the diagnosis probe ----
rc = spec.get("ray_check") or {}
if rc:
    import math
    aa_key = rc.get("aa_key", "vrc.v_aa")
    basisP = keys[KB[0].name]
    aaP = keys[aa_key]
    moved = np.linalg.norm(aaP - basisP, axis=1) > 1e-6
    centre = Vector(aaP[moved].mean(axis=0))
    front = Vector((0, -1, 0))
    W, H = rc.get("grid", [120, 90])
    sx, sy = rc.get("span", [0.062, 0.045])
    camb = float(rc.get("cam_back_m", 0.45))
    tris_aa = [[Vector(x) for x in aaP[t]] for t in []]  # placeholder; BVHs built below
    base_bvh = BVHTree.FromPolygons([Vector(x) for x in aaP], [list(t) for t in tri_all], all_triangles=False)
    def misses(with_panels):
        verts = [Vector(x) for x in aaP]
        polys = [list(t) for t in tri_all]
        if with_panels:
            off = len(verts)
            verts += [Vector(x) for x in allV]
            polys += [[off + i for i in f] for f in panel_faces]
        bvh = BVHTree.FromPolygons(verts, polys, all_triangles=False)
        out = {}
        for yaw in rc.get("yaws_deg", [35.0, -35.0]):
            a = math.radians(yaw)
            rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
            d2 = rot @ np.array([front.x, front.y])
            vdir = Vector((d2[0], d2[1], 0.0)).normalized()
            cam = centre - vdir * camb
            right = vdir.cross(Vector((0, 0, 1))).normalized()
            up = right.cross(vdir).normalized()
            slit = 0
            for iy in range(H):
                for ix in range(W):
                    tx = (ix / (W - 1) - 0.5) * 2 * sx
                    ty = (0.5 - iy / (H - 1)) * 2 * sy
                    target = centre + right * tx + up * ty
                    d = (target - cam).normalized()
                    if bvh.ray_cast(cam, d, 2.0)[0] is not None:
                        continue
                    for t in np.linspace(0.3, 0.62, 13):
                        f = base_bvh.find_nearest(cam + d * t, 0.010)   # proximity ALWAYS against the base mesh: the panels must reduce this count, never join it
                        if f[0] is not None:
                            slit += 1
                            break
            out["yaw%+.0f" % yaw] = slit
        return out
    rep["slit_rays_before"] = misses(False)
    rep["slit_rays_after"] = misses(True)

# ---- write: append the panels (static in every key, nearest existing vertex's weights, anchored dark UVs) ----
custom = {}
if me.has_custom_normals:
    cn = me.corner_normals
    for pl in me.polygons:
        custom[tuple(pl.vertices)] = [tuple(cn[li].vector) for li in pl.loop_indices]
basisP = keys[KB[0].name]
bvh_b = BVHTree.FromPolygons([Vector(x) for x in basisP], tri_all, all_triangles=True)
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
shape_layers = {k.name: bm.verts.layers.shape.get(k.name) for k in KB}
deform = bm.verts.layers.deform.verify()
uv_layer = bm.loops.layers.uv.active
# nearest existing vertex per panel: its exact group weights carry the panel
d2v = np.linalg.norm(basisP[None, :, :] - np.array([pm_v.mean(axis=0) for pm_v in panel_verts])[:, None, :], axis=2)
anchor_vert = d2v.argmin(axis=1)
new_bm = []
pv_panel = np.concatenate([[i] * len(v) for i, v in enumerate(panel_verts)])
for j, q in enumerate(allV):
    v = bm.verts.new(Vector(q))
    for kname, layer in shape_layers.items():
        if layer is not None:
            v[layer] = Vector(q)
    src = me.vertices[int(anchor_vert[pv_panel[j]])]
    tot = sum(g.weight for g in src.groups)
    if tot <= 0:
        raise SystemExit("REFUSED: weight anchor vertex %d of panel %s has no weights" % (int(anchor_vert[pv_panel[j]]), panels[int(pv_panel[j])]["name"]))
    for g in src.groups:
        v[deform][g.group] = g.weight / tot
    new_bm.append(v)
bm.verts.ensure_lookup_table()
mat_index = 0
for fi, f in enumerate(panel_faces):
    pi = int(pv_panel[f[0]])
    anchor = panels[pi].get("uv_anchor", [0.5, 0.5])
    bf = bm.faces.new([new_bm[i] for i in f])
    bf.smooth = True
    bf.material_index = mat_index
    for li, loop in enumerate(bf.loops):
        du, dv = ((0, 0), (0.002, 0), (0.002, 0.002), (0, 0.002))[li % 4]
        loop[uv_layer].uv = (anchor[0] + du, anchor[1] + dv)
bm.to_mesh(me)
bm.free()
me.update()
for k in KB:
    arr = np.empty(len(k.data) * 3, np.float32)
    k.data.foreach_get("co", arr)
    arr = arr.reshape(-1, 3)
    arr[n_old:] = allV.astype(np.float32)
    k.data.foreach_set("co", arr.ravel())
me.vertices.foreach_set("co", np.array([q.co[:] for q in KB[0].data], np.float32).ravel())
me.update()
if custom:
    normals = []
    me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
    vn = {v.index: tuple(v.normal) for v in me.vertices}
    for pl in me.polygons:
        stored = custom.get(tuple(pl.vertices))
        normals.extend(stored if stored is not None else [vn[v] for v in pl.vertices])
    me.normals_split_custom_set(normals)
    me.update()
after = WI.extract_from_bpy(*order_names)
res = WI.verify("reconstruction", before, after, region=[], vmap=np.arange(n_old), new_region=list(range(n_old, len(me.vertices))), expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep["invariants"] = WI.report_block(res)
json.dump(rep, open(spec["report"], "w"), indent=1)
print("CAVITY CURTAIN OK", json.dumps({k: v for k, v in rep.items() if k not in ("invariants", "keys")}))
