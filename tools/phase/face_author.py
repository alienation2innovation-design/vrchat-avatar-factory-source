"""Face authoring on the ship body (Blender writer): the MINIMUM functional surface for blinking and visible lip sync on a sealed, painted-eye head, written as a NEW .blend.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/face_author.py -- spec.json
spec = {blend, out_blend, report, face_npz, albedo_out, normal_out, swatch{x0,y0,cell,size}, eyes{L|R: {poly_xz, lid_cell}}, lid{raise_mm, sink_mm, spacing_mm}, mouth{...}, derivation{...}}

What it adds (everything else, including the resting surface, UVs and every existing vertex position, is unchanged):
  EYELIDS   per eye a grid patch over the painted eye outline (polygon in the front plane, from the matched flat front render), raised 0.8 mm above the skin in the `Blink` keys and, at rest, collapsed onto the upper lid line and sunk 1.2 mm
            under the skin (invisible).  Its colour is the skin colour sampled around the eye (a texel block in an unused corner of the albedo) with a dark lash line along its lower edge.  Keys: Blink, Blink_L, Blink_R.
  MOUTH     the mouth-line region is subdivided (flat, no shape change), a lens-shaped region of skin around the mouth line is SPLIT along an edge path at the mouth line (positions unchanged), and behind the lens a cavity bowl is built from separate vertices
            (so the resting surface shading is untouched).  Teeth and tongue are exact copies of the asm-v5h face objects (DERIVATION: EXACT_SOURCE_EXTRACTION for those parts).  The 15 viseme keys open the lens (each half of the split lens collapses onto its own
            rim), drop the jaw and shape the lips; the cavity follows the rim.  At weight 0 nothing is visible: the lens skin covers the cavity.
Vertices that exist in the input never move in the Basis.  Materials: the new parts use texel cells of the body albedo (no new material slot): skin lid, lash black, teeth, tongue, cavity, right lid."""
import json
import os
import sys

import bmesh
import bpy
import mathutils
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import s5_visemes as VS  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
body = bpy.data.objects["Lord_Z_Base_Body"]
me = body.data
old_keys = [k.name for k in me.shape_keys.key_blocks] if me.shape_keys else []
body.shape_key_clear()
SW = spec["swatch"]
mc = spec["mouth"]
zc = mc["zc"]
report = {"old_shape_keys": old_keys}


def cell_uv(i, frac=0.0):
    c = SW["cell"]
    return ((SW["x0"] + c * (i + 0.5 + frac)) / SW["size"], 1.0 - (SW["y0"] + c * 0.5) / SW["size"])


def sm(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


# ================================================================ stage A: subdivide the mouth region (flat, no shape change)
bmA = bmesh.new()
bmA.from_mesh(me)
bmA.faces.ensure_lookup_table()


def in_ellipse(f, ax, az):
    c = f.calc_center_median()
    return (c.x / ax) ** 2 + ((c.z - zc) / az) ** 2 < 1 and c.y < -0.10


regA = [f for f in bmA.faces if in_ellipse(f, mc["region_ax"], mc["region_az"])]
edgesA = list({e for f in regA for e in f.edges})
for _ in range(mc["subdiv_levels"]):
    bmesh.ops.subdivide_edges(bmA, edges=edgesA, cuts=1, use_grid_fill=True, use_single_edge=False)
    bmA.faces.ensure_lookup_table()
    regA = [f for f in bmA.faces if in_ellipse(f, mc["region_ax"], mc["region_az"])]
    edgesA = list({e for f in regA for e in f.edges})
bmA.to_mesh(me)
me.update()
bmA.free()
n_base_verts = len(me.vertices)
base_pts = np.array([tuple(v.co) for v in me.vertices])
bvh = BVHTree.FromPolygons([tuple(v.co) for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
kdv = KDTree(n_base_verts)
for i, p in enumerate(base_pts):
    kdv.insert(tuple(p), i)
kdv.balance()

bm = bmesh.new()
bm.from_mesh(me)
uv_layer = bm.loops.layers.uv.active
dl = bm.verts.layers.deform.active
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
head_group = body.vertex_groups["Head"].index
base_weights = [dict(bm.verts[i][dl].items()) for i in range(n_base_verts)]


def add_vert(co, weights):
    v = bm.verts.new(co)
    for g, w in weights.items():
        v[dl][g] = w
    return v


def raycast_front(x, z):
    hit = bvh.ray_cast(mathutils.Vector((x, -0.30, z)), mathutils.Vector((0, 1, 0)))
    if hit[0] is None:
        loc, nrm, idx, dist = bvh.find_nearest(mathutils.Vector((x, -0.12, z)))
        return np.array(loc), np.array(nrm)
    return np.array(hit[0]), np.array(hit[1])


# ================================================================ eyelid patches (grid, triangulation and top-chain positions come from tools/phase/face_prep.py)
lid = spec["lid"]
eye_keys = {}
eye_rep = {}
for side, ec in spec["eyes"].items():
    nodes = np.array(ec["nodes_xz"], float)
    tops = np.array(ec["top_xz"], float)
    tt = np.array(ec["t"], float)
    verts, rec = [], []
    for i, (x, z) in enumerate(nodes):
        key_loc, key_n = raycast_front(x, z)
        feather = lid.get("feather_mm")
        rise = lid["raise_mm"] if not feather or "edge_d" not in ec else lid.get("min_raise_mm", 0.0) + (lid["raise_mm"] - lid.get("min_raise_mm", 0.0)) * float(sm(np.clip(ec["edge_d"][i] / (feather / 1000.0), 0, 1)))   # feathered: min_raise (just clear of the painted skin, no z-fight) at the patch border, full height inside
        key_co = key_loc + key_n * (rise / 1000.0)
        b_loc, b_n = raycast_front(tops[i, 0], tops[i, 1])
        basis_co = b_loc - b_n * (lid["sink_mm"] / 1000.0)
        near = kdv.find(tuple(key_loc))[1]
        v = add_vert(tuple(basis_co), base_weights[near])
        s_ = float(np.clip((tt[i] - 0.80) / 0.20, 0, 1))
        rec.append((v, key_co, s_, key_n))
        verts.append(v)
    if lid.get("smooth_iters"):                                              # the raycast returns FACE normals and faces of a low-resolution skin: terraced shading and heights.  Smooth the raised positions and normals over the patch graph (the border nodes stay)
        edges = set()
        for t_ in ec["tris"]:
            for a_, b_ in ((t_[0], t_[1]), (t_[1], t_[2]), (t_[2], t_[0])):
                edges.add((min(a_, b_), max(a_, b_)))
        nbr = {i: [] for i in range(len(rec))}
        for a_, b_ in edges:
            nbr[a_].append(b_); nbr[b_].append(a_)
        fixed = set(i for i in range(len(rec)) if "edge_d" in ec and ec["edge_d"][i] < 1e-7)
        KC = np.array([r_[1] for r_ in rec], float); KN = np.array([r_[3] for r_ in rec], float)
        for _ in range(lid["smooth_iters"]):
            KC2, KN2 = KC.copy(), KN.copy()
            for i in range(len(rec)):
                if i in fixed or not nbr[i]:
                    continue
                KC2[i] = 0.5 * KC[i] + 0.5 * KC[nbr[i]].mean(0)
                KN2[i] = 0.5 * KN[i] + 0.5 * KN[nbr[i]].mean(0)
            KC, KN = KC2, KN2
        KN = KN / np.maximum(np.linalg.norm(KN, axis=1, keepdims=True), 1e-9)
        rec = [(rec[i][0], KC[i], rec[i][2], KN[i]) for i in range(len(rec))]
    lc = ec.get("lid_cell", 0)
    for t_ in ec["tris"]:
        tv = [verts[j] for j in t_]
        kk = [rec[j][1] for j in t_]
        if np.cross(kk[1] - kk[0], kk[2] - kk[0])[1] > 0:                  # the normal must face -y (toward the viewer)
            tv = [tv[0], tv[2], tv[1]]
            t_ = [t_[0], t_[2], t_[1]]
        f = bm.faces.new(tv)
        f.smooth = True
        for l, j in zip(f.loops, t_):
            s_ = rec[j][2]
            l[uv_layer].uv = (cell_uv(lc)[0] * (1 - s_) + cell_uv(ec.get("lash_cell", 1))[0] * s_, cell_uv(lc)[1])
    eye_keys[side] = rec
    eye_rep[side] = {"nodes": int(len(nodes)), "triangles": len(ec["tris"])}
report["eyes"] = eye_rep

# ================================================================ mouth lens: split, rim, bowl, teeth, tongue
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
bm.edges.ensure_lookup_table()
lens = [f for f in bm.faces if f.is_valid and in_ellipse(f, mc["lens_ax"], mc["lens_az"]) and all(v.index < n_base_verts for v in f.verts)]
lens_set = set(lens)
rim_edges = [e for f in lens for e in f.edges if sum(1 for lf in e.link_faces if lf in lens_set) == 1]
adj = {}
for e in rim_edges:
    a, b = e.verts
    adj.setdefault(a, []).append(b)
    adj.setdefault(b, []).append(a)
# upper / lower sheets: lens faces split at the mouth line z = zc; every face joins the sheet of its neighbours (stray islands are re-assigned) and the slit is the set of edges between the sheets
is_upper = {f: f.calc_center_median().z >= zc for f in lens}


def components(sel):
    seen, comps = set(), []
    for f in sel:
        if f in seen:
            continue
        stack, c = [f], []
        seen.add(f)
        while stack:
            g = stack.pop()
            c.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h in lens_set and h in sel and h not in seen:
                        seen.add(h)
                        stack.append(h)
        comps.append(c)
    return comps


for _ in range(4):
    up = {f for f in lens if is_upper[f]}
    comps = components(up)
    main = max(comps, key=lambda c: max(g.calc_center_median().z for g in c))
    for c in comps:
        if c is not main:
            for g in c:
                is_upper[g] = False
    lo = {f for f in lens if not is_upper[f]}
    comps = components(lo)
    main = min(comps, key=lambda c: min(g.calc_center_median().z for g in c))
    for c in comps:
        if c is not main:
            for g in c:
                is_upper[g] = True
path_edges = [e for f in lens for e in f.edges if len(e.link_faces) == 2 and all(lf in lens_set for lf in e.link_faces) and is_upper[e.link_faces[0]] != is_upper[e.link_faces[1]]]
path_edges = list({e for e in path_edges})
assert path_edges, "no slit edges"
split = bmesh.ops.split_edges(bm, edges=path_edges)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
# sheet membership per vertex after the split: a vertex belongs to the sheet of the faces that use it
upper_id = 1
side_of_vertex = {}
for f in lens:
    for v in f.verts:
        side_of_vertex.setdefault(v, set()).add(1 if is_upper[f] else 0)
all_lens_verts = set(side_of_vertex)
# slit copies: vertices that coincide in position with another lens vertex of the other sheet
bykey = {}
for v in all_lens_verts:
    bykey.setdefault(tuple(np.round(tuple(v.co), 8)), []).append(v)
slit = {v for vs in bykey.values() if len(vs) > 1 for v in vs}
bnd_edges = [e for f in lens for e in f.edges if sum(1 for lf in e.link_faces if lf in lens_set) == 1]
bnd_verts = {v for e in bnd_edges for v in e.verts}
rim_set = {v for v in bnd_verts if v not in slit}
adj2 = {}
for e in bnd_edges:
    a, b = e.verts
    if a in rim_set and b in rim_set:
        adj2.setdefault(a, []).append(b)
        adj2.setdefault(b, []).append(a)
start = min(adj2, key=lambda v: v.co.x)
loop = [start]
prevv = None
curv = start
while True:
    nxt = [n for n in adj2[curv] if n is not prevv and n not in loop]
    if not nxt:
        break
    prevv, curv = curv, nxt[0]
    loop.append(curv)
assert len(loop) == len(rim_set), "the outer rim is not one loop (%d of %d)" % (len(loop), len(rim_set))
interior = [v for v in all_lens_verts if v not in rim_set]
interior_upper = [v for v in interior if side_of_vertex[v] == {upper_id}]
interior_lower = [v for v in interior if side_of_vertex[v] != {upper_id}]
report["lens"] = {"faces": len(lens), "rim_verts": len(loop), "interior_upper": len(interior_upper), "interior_lower": len(interior_lower), "slit_verts": len(slit), "path_edges": len(path_edges)}
rim_pts = np.array([tuple(v.co) for v in loop])
cx = np.array([0.0, rim_pts[:, 1].mean(), zc])
inward = np.array([0.0, 1.0, 0.0])
head_w = {head_group: 1.0}
ring0 = [add_vert(tuple(v.co), head_w) for v in loop]                       # duplicates of the rim: the cavity shares NO vertex with the skin
ring_verts = [ring0]
for sc, dep in mc["rings"]:
    ring_verts.append([add_vert(tuple(cx + (p - cx) * sc + inward * dep), head_w) for p in rim_pts])
cap = add_vert(tuple(cx + inward * (mc["rings"][-1][1] + mc["cap_extra"])), head_w)
cav_uv = cell_uv(4)
bowl_faces = []


def tri(a, b, c_, uvc):
    f = bm.faces.new([a, b, c_])
    f.smooth = True
    for l in f.loops:
        l[uv_layer].uv = uvc
    return f


for k in range(len(ring_verts) - 1):
    A, B = ring_verts[k], ring_verts[k + 1]
    for i in range(len(A)):
        j = (i + 1) % len(A)
        bowl_faces.append(tri(A[i], B[i], A[j], cav_uv))
        bowl_faces.append(tri(A[j], B[i], B[j], cav_uv))
for i in range(len(ring_verts[-1])):
    j = (i + 1) % len(ring_verts[-1])
    bowl_faces.append(tri(ring_verts[-1][i], cap, ring_verts[-1][j], cav_uv))
bm.normal_update()
for f in bowl_faces:                                                          # faces look into the cavity: toward the mouth axis, or toward the viewer on the back wall
    cc = np.array(tuple(f.calc_center_median()))
    nn = np.array(tuple(f.normal))
    d = np.array([-cc[0], 0.0, zc - cc[2]])
    if np.dot(nn, d) - 0.5 * nn[1] < 0:
        f.normal_flip()
parts_np = np.load(spec["face_npz"])


def add_mesh_part(name, cell):
    Vp, Fp = parts_np[name + "_V"], parts_np[name + "_F"]
    vs = [add_vert(tuple(p), head_w) for p in Vp]
    for f in Fp:
        nf = bm.faces.new([vs[i] for i in f])
        nf.smooth = True
        for l in nf.loops:
            l[uv_layer].uv = cell_uv(cell)
    return vs


teeth_u = add_mesh_part("TeethUpper", 2)
teeth_l = add_mesh_part("TeethLower", 2)
tongue = add_mesh_part("Tongue", 3)

# ================================================================ write the mesh, then the shape keys
bm.verts.index_update()
IDX = {"rim": [v.index for v in loop], "int_up": [v.index for v in interior_upper], "int_lo": [v.index for v in interior_lower], "ring0": [v.index for v in ring0],
       "rings": [[v.index for v in rv] for rv in ring_verts[1:]], "cap": cap.index, "teeth_u": [v.index for v in teeth_u], "teeth_l": [v.index for v in teeth_l], "tongue": [v.index for v in tongue],
       "eyes": {s: [(v.index, key.tolist(), sv, kn.tolist()) for v, key, sv, kn in rec] for s, rec in eye_keys.items()}}
bm.normal_update()
bm.to_mesh(me)
me.update()
bm.free()
# the lid patches are collapsed (zero-area) in the Basis, so their computed normals are noise (bumpy closed lids): give every vertex its current normal, and the patch vertices the SKIN normal they take when raised
cn = np.array([tuple(v.normal) for v in me.vertices])
for _grp in [IDX["cap"]] + IDX["rings"]:                                   # the cavity bowl lights as one flat dark interior: no fan of converging shading normals (the radial streaks)
    for _vi in np.atleast_1d(_grp):
        cn[_vi] = (0.0, -1.0, 0.0)
for _s, _rec in IDX["eyes"].items():
    for vi, _co, _sv, kn in _rec:
        cn[vi] = kn
me.normals_split_custom_set_from_vertices([tuple(x / max(np.linalg.norm(x), 1e-9)) for x in cn])
nvt = len(me.vertices)
basis = np.empty(nvt * 3, np.float32)
me.vertices.foreach_get("co", basis)
basis = basis.reshape(-1, 3).astype(float)
body.shape_key_add(name="Basis", from_mix=False)
rim_i = np.array(IDX["rim"])
iu = np.array(IDX["int_up"])
il = np.array(IDX["int_lo"])
ring0_i = np.array(IDX["ring0"])
ring_all = np.concatenate([ring0_i] + [np.array(r) for r in IDX["rings"]] + [np.array([IDX["cap"]])])
lower_force = np.concatenate([np.array(IDX["teeth_l"]), np.array(IDX["tongue"])])
upper_force = np.array(IDX["teeth_u"])
amp = mc["amp"]
x, y, z = basis[:, 0], basis[:, 1], basis[:, 2]
front = sm((-0.06 - y) / 0.03)
head_band = sm((z - 1.455) / 0.02) * sm((1.60 - z) / 0.02)
lat = sm((mc.get('lat_edge', 0.040) - np.abs(x)) / mc.get('lat_width', 0.022))
m_jaw = sm((zc + 0.001 - z) / 0.004) * lat * front * head_band
m_jaw[ring_all] = sm((zc + 0.0005 - z[ring_all]) / 0.0035) * lat[ring_all]
m_jaw[lower_force] = 1.0
m_jaw[upper_force] = 0.0
near = sm(1.0 - np.abs(z - zc) / 0.012) * front * head_band
near[ring_all] = sm(1.0 - np.abs(z[ring_all] - zc) / 0.012)
cornr = sm(1.0 - np.abs(np.abs(x) - mc["corner_x"]) / 0.010) * sm(1.0 - np.abs(z - zc) / 0.010) * front
upr = sm((z - zc + 0.001) / 0.004) * sm(1.0 - (z - zc) / 0.012) * sm((0.030 - np.abs(x)) / 0.020) * front * head_band


def fields(jaw, pucker, spread, upper, corner):
    D = np.zeros_like(basis)
    D[:, 2] -= amp["jaw"] * jaw * m_jaw
    D[:, 1] += 0.30 * amp["jaw"] * jaw * m_jaw
    D[:, 0] += -np.sign(x) * amp["pucker"] * pucker * near * sm(np.abs(x) / 0.012)
    D[:, 1] += -0.5 * amp["pucker"] * pucker * near
    D[:, 0] += np.sign(x) * amp["spread"] * spread * near * sm(np.abs(x) / 0.012)
    D[:, 2] += amp["upper"] * upper * upr
    D[:, 2] += amp["corner"] * corner * cornr
    return D


rim_pos = basis[rim_i]
up_rim = np.flatnonzero(rim_pos[:, 2] >= zc - 0.0008)
lo_rim = np.flatnonzero(rim_pos[:, 2] <= zc + 0.0008)


def nearest_in(cands, pts):
    out = np.zeros(len(pts), int)
    for k, p in enumerate(pts):
        dd = (rim_pos[cands, 0] - p[0]) ** 2 + (rim_pos[cands, 2] - p[2]) ** 2
        out[k] = cands[np.argmin(dd)]
    return out


tgt_up = nearest_in(up_rim, basis[iu])
tgt_lo = nearest_in(lo_rim, basis[il])
created = {}
for name in VS.ORDER:
    jaw, pk, sp_, up_, cr_ = VS.VISEMES[name]
    f_open = float(np.clip(mc["open_gain"] * jaw, 0, 1)) if name not in ("sil", "PP") else 0.0
    D = fields(jaw, pk, sp_, up_, cr_)
    K = basis + D
    if f_open > 0:                                                            # smooth the rim in the OPENING keys only (the resting surface and the closed keys are not touched)
        R = K[rim_i].copy()
        if mc.get("rim_taubin"):                                              # Taubin (shrink then inflate) low-pass along the closed rim loop: the staircase left by the face selection goes, the outline keeps its size
            lam, mu = 0.5, -0.53
            for _ in range(mc["rim_taubin"]):
                for fct in (lam, mu):
                    R = R + fct * (0.5 * (np.roll(R, 1, axis=0) + np.roll(R, -1, axis=0)) - R)
        else:
            for _ in range(mc.get("rim_iters", 2)):
                R = 0.5 * R + 0.25 * (np.roll(R, 1, axis=0) + np.roll(R, -1, axis=0))
        K[rim_i] = R * mc["rim_smooth"] + K[rim_i] * (1 - mc["rim_smooth"])
    K[iu] = (1 - f_open) * (basis[iu] + D[iu]) + f_open * K[rim_i[tgt_up]]
    K[il] = (1 - f_open) * (basis[il] + D[il]) + f_open * K[rim_i[tgt_lo]]
    K[ring0_i] = K[rim_i]
    key = body.shape_key_add(name="vrc.v_" + name, from_mix=False)
    key.data.foreach_set("co", K.astype(np.float32).ravel())
    created[name] = {"f_open": f_open, "max_move_mm": round(float(np.linalg.norm(K - basis, axis=1).max() * 1000), 2)}


def eye_key(name, sides):
    K = basis.copy()
    for s in sides:
        for vi, key_co, _sv, _kn in IDX["eyes"][s]:
            K[vi] = key_co
    key = body.shape_key_add(name=name, from_mix=False)
    key.data.foreach_set("co", K.astype(np.float32).ravel())


eye_key("Blink", list(IDX["eyes"]))
eye_key("Blink_L", [s for s in IDX["eyes"] if s == "L"])
eye_key("Blink_R", [s for s in IDX["eyes"] if s == "R"])
for nd in me.materials[0].node_tree.nodes:
    if nd.type == "TEX_IMAGE" and nd.image is not None:
        if nd.name == "Albedo":
            nd.image.filepath = spec["albedo_out"]
            nd.image.reload()
        if nd.name == "Normal":
            nd.image.filepath = spec["normal_out"]
            nd.image.reload()
before = n_base_verts
moved = float(np.abs(basis[:before] - base_pts).max())
report.update({"visemes": created, "vertices": nvt, "faces": len(me.polygons), "base_vertices_moved_m": moved, "shape_keys": [k.name for k in me.shape_keys.key_blocks]})
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(report, open(spec["report"], "w"), indent=1)
print("FACE AUTHOR OK", json.dumps(report)[:600], flush=True)
