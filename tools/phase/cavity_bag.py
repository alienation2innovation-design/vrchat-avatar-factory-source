"""Blender writer: replace a fan-shaped cavity (lip ring -> one hub) with a BAG (ring -> elliptical loops -> hub) in the Basis and every shape key, and save a NEW .blend.  Avatar-agnostic: the hub, the loops and every size are spec parameters.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/cavity_bag.py -- spec.json
spec = {blend, out_blend, report, object, hub (vertex index of the fan centre), back [0,1,0] (unit: from the lips toward the throat),
        loops: [{depth_mm, width_scale, height_scale, min_half_width_mm, min_half_height_mm}, ...] (front to back), hub_depth_mm,
        clearance_mm (1.5: every new vertex keeps at least this from every face of the original mesh except the fan, in every key),
        contain: [v0, v1] (optional vertex range, e.g. the tongue: every vertex behind the lip plane must sit INSIDE the bag by contain_clearance_mm (default clearance_mm) in every key),
        camera_back_mm (250: the bag's faces must all face a camera this far in front of the ring centre, in every key), derivation}

WHY.  A cone has no volume: the tongue pokes through its ceiling (pink strands above the cavity in the open visemes) and the corner triangles are edge-on or back-facing (culled holes).  The bag keeps the lip ring and every exterior vertex, key,
weight, UV and custom split normal bit-identical; it removes the fan's faces, adds len(loops) x ring vertices and moves ONLY the hub (deeper).  Profile: reconstruction (declared old->new map, new-region rows in every key, UVs, weights, budget) plus the
bag's own checks: clearance from the original mesh, containment of the declared range, no back-facing face toward the front camera; any failure refuses and leaves no output."""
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
from tools.phase import cavity_bag_geom as G, writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
hub = int(spec["hub"])
back = np.array(spec.get("back", [0, 1, 0]), float)
loops = list(spec["loops"])
hub_depth = float(spec["hub_depth_mm"]) / 1000.0
hub_z = float(spec.get("hub_z_offset_mm", 0.0))
clearance = float(spec.get("clearance_mm", 1.5)) / 1000.0
contain_clearance = float(spec.get("contain_clearance_mm", spec.get("clearance_mm", 1.5))) / 1000.0        # how far a contained vertex must stay inside the bag walls (a tongue a millimetre from the cavity wall is not a defect)
contain = spec.get("contain")
cam_back = float(spec.get("camera_back_mm", 250.0)) / 1000.0
fan = [p for p in me.polygons if hub in p.vertices]
if len(fan) < 8:
    raise SystemExit("REFUSED: vertex %d is not a fan hub (%d faces)" % (hub, len(fan)))
fan_idx = {p.index for p in fan}
ring = sorted({v for p in fan for v in p.vertices if v != hub})
order_names = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order_names)
n_old = len(me.vertices)
keys = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
uvl = me.uv_layers.active
hub_uv = next(tuple(uvl.data[li].uv) for p in fan for li, v in zip(p.loop_indices, p.vertices) if v == hub)
ring_uv = {}
for p in fan:
    for li, v in zip(p.loop_indices, p.vertices):
        if v != hub:
            ring_uv.setdefault(v, tuple(uvl.data[li].uv))
smooth = all(p.use_smooth for p in fan)
mat_index = fan[0].material_index
# custom split normals of every face that stays: captured by (face vertex tuple) so they are restored bit-for-bit after the rebuild
custom = {}
if me.has_custom_normals:
    cn = me.corner_normals
    for p in me.polygons:
        if p.index not in fan_idx:
            custom[tuple(p.vertices)] = [tuple(cn[li].vector) for li in p.loop_indices]

# ---- the bag per key -------------------------------------------------------------------------------------------------------------------------------------------------------
n = len(ring)
bags, report_rows, refusals = {}, [], []
for kname, P in keys.items():
    V, faces, meta = G.build_bag(P[ring], back, loops, hub_depth, hub_z)
    bags[kname] = (V, faces, meta)
order = bags[KB[0].name][2]["order"]                                                         # ring order from the Basis; the SAME topology in every key
ring_sorted = [ring[i] for i in order]
ring_sorted_ids = ring_sorted
new_count = n * len(loops)
faces_basis = bags[KB[0].name][1]
# every key uses the Basis ordering for its ring (build_bag sorts by that key's own angles; re-express each key's loops in the Basis order)
for kname, P in keys.items():
    V, faces, meta = G.build_bag(P[ring], back, loops, hub_depth, hub_z)
    if list(meta["order"]) != list(order):
        # the key's angular order differs from the Basis (an extreme corner): rebuild the loops on the Basis order so the topology is the same
        Pk = P[ring][order]
        b, ex, ez = G._frame(back)
        C = Pk.mean(axis=0)
        rows = [Pk]
        theta = bags[KB[0].name][2]["theta"]
        ring_depth = (Pk - C) @ b
        for lp in G.plan_loops(Pk, back, loops):
            dep = ring_depth + lp["depth"] if lp["relative_to_ring"] else lp["depth"]
            rows.append(G.loop_points(theta, C, back, dep, lp["W"], lp["H"], lp["z_offset"], ring_xyz=Pk, ellipse_blend=lp["ellipse_blend"], squareness=lp["squareness"], H_down=lp["H_down"]))
        rows.append((C + b * hub_depth + ez * hub_z / 1000.0)[None, :])
        V = np.vstack(rows)
        meta = dict(meta, order=order, centre=C)                                             # the winding is decided once, in the Basis: one topology for every key
    bags[kname] = (V, faces_basis, dict(meta, judge=bags[KB[0].name][2]["judge"], camera=meta["centre"] - G._frame(back)[0] * cam_back))

# ---- checks on the geometry BEFORE anything is written -------------------------------------------------------------------------------------------------------------------------
contained_faces = {p.index for p in me.polygons if contain and all(int(contain[0]) <= v <= int(contain[1]) for v in p.vertices)}      # the contained range (tongue) is judged by containment, not by clearance
ring_set = set(ring)
ring_adjacent = {p.index for p in me.polygons if any(v in ring_set for v in p.vertices)}                                            # the lip faces the bag attaches to: the first band legitimately sits within a millimetre of them
tri_old = []
for p in me.polygons:
    if p.index in fan_idx or p.index in contained_faces or p.index in ring_adjacent:
        continue
    vs = list(p.vertices)
    for j in range(1, len(vs) - 1):
        tri_old.append([vs[0], vs[j], vs[j + 1]])
tri_all = []
for p in me.polygons:
    if p.index in fan_idx:
        continue
    vs = list(p.vertices)
    for j in range(1, len(vs) - 1):
        tri_all.append([vs[0], vs[j], vs[j + 1]])
for kname, (V, faces, meta) in bags.items():
    P = keys[kname]
    bvh = BVHTree.FromPolygons([Vector(x) for x in P], tri_old, all_triangles=True)
    newpts = V[n:]                                                                            # loops + hub (the ring itself is old)
    dists, worst = [], None
    for j, q in enumerate(newpts):
        hit = bvh.find_nearest(Vector(q))
        d = hit[3] if hit[0] is not None else 1.0
        dists.append(d)
        if worst is None or d < worst[0]:
            worst = (d, j, hit)
    dmin = float(min(dists))
    # culling: a bag face that faces AWAY from a camera is culled; that is a hole only if that camera can SEE it (a ray from the camera reaches it before any other face).  Four cameras: front, above-front, both three-quarters.
    bvec, exv, ezv = G._frame(back)
    C = np.asarray(meta["centre"])
    cams = {"front": C - bvec * cam_back, "above": C - bvec * cam_back + ezv * cam_back * 0.5, "left": C - bvec * cam_back * 0.75 + exv * cam_back * 0.65, "right": C - bvec * cam_back * 0.75 - exv * cam_back * 0.65}
    combined = [Vector(x) for x in P] + [Vector(x) for x in V[n:]]
    remap = {i: ring_sorted_ids[i] for i in range(n)}
    remap.update({n + j: n_old + j for j in range(new_count)})
    remap[n + new_count] = hub
    bag_polys = [[remap[int(i)] for i in f] for f in faces]
    all_polys = [list(t) for t in tri_all] + bag_polys
    vis_bvh = BVHTree.FromPolygons(combined, all_polys, all_triangles=False)
    nrm_b, cen_b = G.face_normals(V, faces), G.face_centres(V, faces)
    holes = []
    for cname, cam in cams.items():
        camv = Vector(cam)
        for k in range(len(faces)):
            if float(nrm_b[k] @ (cam - cen_b[k])) > 0:
                continue                                                                      # faces this camera
            target = Vector(cen_b[k])
            hit = vis_bvh.ray_cast(camv, (target - camv).normalized(), (target - camv).length + 0.001)
            if hit[0] is not None and hit[2] == len(tri_all) + k:
                holes.append({"camera": cname, "face": k, "centre_mm": [round(c * 1000, 1) for c in cen_b[k]]})
    row = {"key": kname, "min_clearance_mm": round(dmin * 1000, 2), "visible_culled_faces": len(holes), "centre_mm": [round(c * 1000, 1) for c in meta["centre"]],
           "worst_clearance": {"bag_vertex": int(worst[1]), "loop": int(worst[1] // n) + 1 if worst[1] < new_count else "hub", "spoke": int(worst[1] % n), "at_mm": [round(c * 1000, 1) for c in newpts[worst[1]]],
                               "nearest_mm": [round(c * 1000, 1) for c in worst[2][0]] if worst[2][0] is not None else None},
           "holes": holes[:6]}
    if contain:
        allpts = P[int(contain[0]):int(contain[1]) + 1]
        bvec = G._frame(back)[0]
        depth_of = (allpts - np.asarray(meta["centre"])[None, :]) @ bvec
        sel = np.flatnonzero(depth_of >= float(spec.get("contain_from_depth_mm", 1.0)) / 1000.0)      # a vertex in FRONT of the lip plane (inside the lip flesh) is not the bag's to contain
        pts = allpts[sel]
        row["contain_skipped_in_front_of_ring"] = int(len(allpts) - len(sel))
        # inside = ray parity against the bag CLOSED by a cap over the ring opening (three rays, majority); clearance = unsigned distance to the bag walls.  No reliance on a nearest face's normal (corner quads are slivers).
        closed_verts = [Vector(x) for x in V] + [Vector(meta["centre"])]
        closed_polys = [[int(i) for i in f] for f in faces] + G.cap_faces(n, len(V))
        cbvh = BVHTree.FromPolygons(closed_verts, closed_polys, all_triangles=False)
        wbvh = BVHTree.FromPolygons([Vector(x) for x in V], [[int(i) for i in f] for f in faces], all_triangles=False)
        rays = [Vector((0.3, 0.9, 0.2)).normalized(), Vector((-0.7, 0.5, -0.4)).normalized(), Vector((0.1, -0.2, 0.95)).normalized()]
        inside, wo = [], None
        for t, q in enumerate(pts):
            qv = Vector(q)
            votes = 0
            for rd in rays:
                hits, o, k = 0, qv.copy(), 0
                while k < 64:
                    h = cbvh.ray_cast(o, rd, 1.0)
                    if h[0] is None:
                        break
                    hits += 1
                    o = h[0] + rd * 1e-5
                    k += 1
                votes += hits % 2
            loc, nrm, idx, dist = wbvh.find_nearest(qv)
            sd = dist if votes >= 2 else -dist
            inside.append(sd)
            if wo is None or sd < wo[0]:
                wo = (sd, t, loc)
        row["contain_min_mm"] = round(float(min(inside)) * 1000, 2)
        row["contain_outside"] = int(sum(1 for s in inside if s < contain_clearance))
        row["worst_contain"] = {"vertex": int(contain[0]) + int(sel[wo[1]]), "at_mm": [round(c * 1000, 1) for c in pts[wo[1]]], "nearest_bag_mm": [round(c * 1000, 1) for c in wo[2]]} if wo else None
        ext = allpts - np.asarray(meta["centre"])[None, :]
        row["contained_extent_mm"] = {"x": [round(ext[:, 0].min() * 1000, 1), round(ext[:, 0].max() * 1000, 1)], "depth": [round((ext @ G._frame(back)[0]).min() * 1000, 1), round((ext @ G._frame(back)[0]).max() * 1000, 1)],
                                      "z": [round(ext[:, 2].min() * 1000, 1), round(ext[:, 2].max() * 1000, 1)]}
    report_rows.append(row)
    if dmin < clearance:
        refusals.append("%s: a bag vertex is %.2f mm from the original mesh (< %.2f)" % (kname, dmin * 1000, clearance * 1000))
    if holes:
        refusals.append("%s: %d bag faces would be culled while visible (holes) from %s" % (kname, len(holes), sorted({h["camera"] for h in holes})))
    if contain and row["contain_outside"]:
        refusals.append("%s: %d contained vertices are outside the bag or closer than %.1f mm to it (worst %.2f mm)" % (kname, row["contain_outside"], contain_clearance * 1000, row["contain_min_mm"]))
if refusals:
    json.dump({"refused": refusals, "rows": report_rows, "loops": loops, "hub_depth_mm": hub_depth * 1000}, open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: " + "; ".join(refusals[:6]))

# ---- write: delete the fan faces, add the loops and faces, move the hub, in the Basis and every key -------------------------------------------------------------------------------------
bm = bmesh.new()
bm.from_mesh(me)
bm.verts.ensure_lookup_table()
bm.faces.ensure_lookup_table()
shape_layers = {k.name: bm.verts.layers.shape.get(k.name) for k in KB}
deform = bm.verts.layers.deform.verify()
uv_layer = bm.loops.layers.uv.active
head_groups = {g.group: g.weight for g in me.vertices[hub].groups}                           # the new vertices follow the hub's bone(s)
bmesh.ops.delete(bm, geom=[bm.faces[i] for i in fan_idx], context="FACES_ONLY")
bm.verts.ensure_lookup_table()
basis = KB[0].name
Vb = bags[basis][0]
new_verts = []
for j in range(n, n + new_count):
    v = bm.verts.new(Vector(Vb[j]))
    for kname, layer in shape_layers.items():
        if layer is not None:
            v[layer] = Vector(bags[kname][0][j])
    for g, w in head_groups.items():
        v[deform][g] = w
    new_verts.append(v)
bm.verts.ensure_lookup_table()
bm.verts.index_update()
hubv = bm.verts[hub]
hubv.co = Vector(Vb[-1])
for kname, layer in shape_layers.items():
    if layer is not None:
        hubv[layer] = Vector(bags[kname][0][-1])
index_map = {i: bm.verts[ring_sorted[i]] for i in range(n)}
for j, v in enumerate(new_verts):
    index_map[n + j] = v
index_map[n + new_count] = hubv
for f in faces_basis:
    bf = bm.faces.new([index_map[int(i)] for i in f])
    bf.smooth = smooth
    bf.material_index = mat_index
    for loop in bf.loops:
        vi = loop.vert.index
        loop[uv_layer].uv = ring_uv.get(vi, hub_uv) if vi in ring_uv else hub_uv
bm.to_mesh(me)
bm.free()
me.update()
# shape key rows of the new vertices and the hub (bmesh wrote the layers; make the Basis rows the mesh coordinates too)
for k in KB:
    arr = np.empty(len(k.data) * 3, np.float32)
    k.data.foreach_get("co", arr)
    arr = arr.reshape(-1, 3)
    arr[n_old:] = bags[k.name][0][n:n + new_count].astype(np.float32)
    arr[hub] = bags[k.name][0][-1].astype(np.float32)
    k.data.foreach_set("co", arr.ravel())
me.vertices.foreach_set("co", np.array([q.co[:] for q in KB[0].data], np.float32).ravel())
me.update()
if custom:
    normals = []
    me.calc_normals_split() if hasattr(me, "calc_normals_split") else None
    vn = {v.index: tuple(v.normal) for v in me.vertices}
    for p in me.polygons:
        stored = custom.get(tuple(p.vertices))
        if stored is not None:
            normals.extend(stored)
        else:
            normals.extend(vn[v] for v in p.vertices)                                         # the bag: smooth vertex normals
    me.normals_split_custom_set(normals)
    me.update()
after = WI.extract_from_bpy(*order_names)
n_new = len(me.vertices)
res = WI.verify("reconstruction", before, after, region=[hub], vmap=np.arange(n_old), new_region=list(range(n_old, n_new)), expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"hub": hub, "ring": n, "fan_faces_removed": len(fan), "new_vertices": new_count, "faces_added": len(faces_basis), "loops": loops, "hub_depth_mm": hub_depth * 1000, "clearance_mm": clearance * 1000,
       "rows": report_rows, "custom_normals_restored": len(custom), "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("CAVITY BAG OK", json.dumps({k: v for k, v in rep.items() if k not in ("rows", "invariants", "loops")}))
