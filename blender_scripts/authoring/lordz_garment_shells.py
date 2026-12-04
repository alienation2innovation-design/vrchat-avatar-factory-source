"""SINGLE BLENDER WRITER: rebuild Lord Z's torso garments (belt, vest/shoulders, trousers, stole panels) as separate constructed solids from the approved Meshy master.

    blender -b <base rigged.blend> --python blender_scripts/authoring/lordz_garment_shells.py -- <spec.json> <out.blend>

Per garment (faithful retopology of the Meshy form, never a cut of the body surface):
  1. the Meshy master `Mesh_0` faces named by the component's face set (npz of polygon indices), registered onto the approved body frame by the measured rigid translation;
  2. weld the master's duplicated seam vertices, keep the connected pieces that matter, fill only SMALL holes (misclassified patches) - real openings (neck, hem, armholes) stay open;
  3. Quadriflow quad remesh with the boundary preserved (clean, even quads, intentional flow) to `target_faces`;
  4. boundary loops smoothed (the classification boundary is jagged at master resolution);
  5. FIT: the inner wall may never be inside the approved body: vertices are pushed out along their normal until `outer - wall` clears the body by `clearance`;
  6. modeled thickness: Solidify (inward) + Bevel (rounded rims) - closed inner and outer walls;
  7. UV: smart project + equal-scale islands + packing on the garment's OWN layout; the hidden inner wall maps to a flat swatch (declared), visible faces keep uniform density;
  8. weights from the nearest approved-body vertices; the same Armature modifier and parent as the body.
The approved body, hands, armature, eyes, teeth, tongue are not touched.  The new file is a NEW version; the source file is never written."""
import json
import math
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]
T = np.array(SPEC["master_translation"])
report = {"garments": {}}
outer_meshes = {}


def log(*a):
    print("[shell]", *a, flush=True)


# ---------------------------------------------------------------- master
with bpy.data.libraries.load(SPEC["master_blend"], link=False) as (src, dst):
    names = list(src.objects)
    dst.objects = list(names)
master = next(o for n, o in zip(names, dst.objects) if n == SPEC["master_object"])
mme = master.data
nP = len(mme.polygons)
ls = np.empty(nP, np.int32)
lt = np.empty(nP, np.int32)
mme.polygons.foreach_get("loop_start", ls)
mme.polygons.foreach_get("loop_total", lt)
lv = np.empty(len(mme.loops), np.int32)
mme.loops.foreach_get("vertex_index", lv)
co = np.empty(len(mme.vertices) * 3)
mme.vertices.foreach_get("co", co)
co = co.reshape(-1, 3)
log("master polygons", nP, "vertices", len(co))

# ---------------------------------------------------------------- approved body (fit reference)
bw_verts = [body.matrix_world @ v.co for v in body.data.vertices]
body.data.calc_loop_triangles()
body_bvh = BVHTree.FromPolygons(bw_verts, [tuple(t.vertices) for t in body.data.loop_triangles])
kd = KDTree(len(body.data.vertices))
for i, v in enumerate(bw_verts):
    kd.insert(v, i)
kd.balance()
group_names = [g.name for g in body.vertex_groups]


def subset_mesh(name, face_idx):
    polys = [lv[ls[i]: ls[i] + lt[i]] for i in face_idx]
    used = np.unique(np.concatenate(polys))
    remap = -np.ones(len(co), np.int64)
    remap[used] = np.arange(len(used))
    me = bpy.data.meshes.new(name)
    me.from_pydata((co[used] + T).tolist(), [], [remap[p].tolist() for p in polys])
    me.update()
    return me


def components(bm):
    seen, comps = set(), []
    for f in bm.faces:
        if f.index in seen:
            continue
        stack, comp = [f], []
        seen.add(f.index)
        while stack:
            g = stack.pop()
            comp.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        comps.append(comp)
    return comps


def make_manifold(obj, rounds=12):
    """Remove what QuadriFlow refuses: edges shared by more than two faces, pinched (bow-tie) vertices, loose geometry; recompute consistent normals.  Returns the number of faces removed."""
    me = obj.data
    removed = 0
    for _ in range(rounds):
        bm = bmesh.new()
        bm.from_mesh(me)
        bad = set()
        for e in bm.edges:
            if len(e.link_faces) > 2:
                bad.update(e.link_faces)
        for v in bm.verts:
            if v.link_faces and not v.is_manifold:
                bad.update(v.link_faces)
        if bad:
            bmesh.ops.delete(bm, geom=list(bad), context="FACES")
            removed += len(bad)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-6, edges=bm.edges[:])
        tiny = [f for f in bm.faces if f.is_valid and f.calc_area() < 1e-11]
        if tiny:
            bmesh.ops.delete(bm, geom=tiny, context="FACES")
            removed += len(tiny)
            bad.update(tiny)
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
        if not bad:
            break
    return removed


def extent(obj, tag):
    """one-line bounding box of an object's vertices (stage-by-stage sanity: no stage may fling vertices away)."""
    V = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    log("   extent", tag, V.min(0).round(3).tolist(), V.max(0).round(3).tolist(), "n", len(V))
    if not np.isfinite(V).all():
        raise RuntimeError(f"{obj.name}: non-finite vertices after {tag}")


def point_in_polygon(x, z, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, zi = poly[i]
        xj, zj = poly[j]
        if (zi > z) != (zj > z) and x < (xj - xi) * (z - zi) / (zj - zi + 1e-18) + xi:
            inside = not inside
        j = i
    return inside


def remove_polygons(obj, polys):
    """Analytic outline edits: delete the faces whose centre lies inside a polygon in FRONT/BACK projection (x, z) and that face that way; the remaining boundary is then smoothed along itself into a clean curve (a staircase at face size becomes a smooth edge)."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    kill = []
    for f in bm.faces:
        c = f.calc_center_median()
        for pr in polys:
            sign = -1.0 if pr["facing"] == "front" else (1.0 if pr["facing"] == "back" else 0.0)
            if (sign == 0.0 or f.normal.y * sign > 0.1) and point_in_polygon(c.x, c.z, pr["polygon_xz"]):
                kill.append(f)
                break
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    return len(kill)


def fill_small_holes(bm, max_edges):
    """Fill boundary loops of at most `max_edges` edges (tiny holes the bevel leaves at sharp rim corners); real openings are far longer and stay open.  Returns the number of loops filled."""
    bm.edges.ensure_lookup_table()
    seen, small, nloops = set(), [], 0
    for e0 in [e for e in bm.edges if e.is_boundary]:
        if e0.index in seen:
            continue
        comp, st = [], [e0]
        seen.add(e0.index)
        while st:
            x = st.pop()
            comp.append(x)
            for v in x.verts:
                for y in v.link_edges:
                    if y.is_boundary and y.index not in seen:
                        seen.add(y.index)
                        st.append(y)
        if len(comp) <= max_edges:
            small += comp
            nloops += 1
    if small:
        bmesh.ops.holes_fill(bm, edges=small, sides=max_edges)
    return nloops


def peel_boundary(obj, passes=4, min_boundary_edges=2):
    """Remove one-face-wide spikes and frayed corners: faces with `min_boundary_edges` or more open edges are deleted, `passes` times."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    removed = 0
    for _ in range(passes):
        bad = [f for f in bm.faces if sum(1 for e in f.edges if e.is_boundary) >= min_boundary_edges]
        if not bad:
            break
        bmesh.ops.delete(bm, geom=bad, context="FACES")
        removed += len(bad)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    return removed


def clip_planes(obj, planes):
    """Analytic boundaries: cut the quad mesh with planes (point, normal, keep='below'|'above' relative to the normal) so a hem or waist edge is a clean planar loop, not the jagged classification boundary."""
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for co_, no_, keep in planes:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector(co_), plane_no=Vector(no_), dist=1e-6, clear_outer=(keep == "below"), clear_inner=(keep == "above"))
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(me)
    bm.free()


def select_only(obj):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)


def taubin(obj, iters, lam=0.5, mu=-0.53, boundary_iters=0):
    """Volume-preserving smoothing (alternating shrink/inflate Laplacian steps) of an open surface.  Boundary vertices are held during the interior pass, then the boundary loops are smoothed ALONG themselves (the outline is jagged at master resolution)."""
    me = obj.data
    n = len(me.vertices)
    P = np.empty(n * 3)
    me.vertices.foreach_get("co", P)
    P = P.reshape(-1, 3)
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.edges.ensure_lookup_table()
    bnd_edges = [i for i, e in enumerate(bm.edges) if e.is_boundary]
    bm.free()
    bnd = np.zeros(n, bool)
    if bnd_edges:
        bnd[E[bnd_edges].ravel()] = True

    def step(P, f, edges, mask):
        acc = np.zeros_like(P)
        c = np.zeros(len(P))
        np.add.at(acc, edges[:, 0], P[edges[:, 1]])
        np.add.at(acc, edges[:, 1], P[edges[:, 0]])
        np.add.at(c, edges[:, 0], 1)
        np.add.at(c, edges[:, 1], 1)
        d = acc / np.maximum(c, 1)[:, None] - P
        d[~mask] = 0
        return P + f * d
    for _ in range(iters):
        P = step(P, lam, E, ~bnd)
        P = step(P, mu, E, ~bnd)
    if boundary_iters and bnd_edges:
        BE = E[bnd_edges]
        for _ in range(boundary_iters):
            P = step(P, lam, BE, bnd)
            P = step(P, mu, BE, bnd)
    me.vertices.foreach_set("co", P.ravel())
    me.update()


def vertex_normals_out(obj):
    """area-weighted vertex normals oriented AWAY from the approved body (flipped for the whole object if most point inward); also returns whether the faces already point outward."""
    me = obj.data
    me.calc_loop_triangles()
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    Tn = np.array([t.vertices[:] for t in me.loop_triangles])
    fn = np.cross(V[Tn[:, 1]] - V[Tn[:, 0]], V[Tn[:, 2]] - V[Tn[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, Tn[:, k], fn)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(V), min(800, len(V)), replace=False)
    sgn = 0
    for i in pick:
        loc, nor, idx, dist = body_bvh.find_nearest(Vector(V[i]))
        if loc is not None:
            sgn += 1 if (Vector(V[i]) - loc).dot(Vector(N[i])) > 0 else -1
    return V, (N if sgn >= 0 else -N), sgn >= 0


def fit_outside_body(obj, wall, clearance, rounds=3, max_push=0.012, spread_iters=8, bvh=None, dilate=2):
    """Push the surface out along its outward normal until the INNER wall (outer - wall) clears the approved body by `clearance`.  The approved body already carries the garment volumes as surface, so the needed push is smooth over the garment: the per-vertex
    requirement is DILATED by two rings and Laplacian-smoothed (never below the raw requirement) instead of being applied vertex by vertex (which would grow bumps).  Returns (largest push in m, vertices pushed)."""
    bvh = bvh or body_bvh
    me = obj.data
    V, N, _ = vertex_normals_out(obj)
    E = np.empty(len(me.edges) * 2, np.int64)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    total = np.zeros(len(V))
    for _ in range(rounds):
        need = np.zeros(len(V))
        for i in range(len(V)):
            inner = Vector(V[i] - N[i] * wall)
            loc, nor, idx, dist = bvh.find_nearest(inner)
            if loc is None:
                continue
            signed = (inner - loc).dot(nor)
            if signed < clearance:
                need[i] = min(clearance - signed, max_push)
        if not need.any():
            break
        d = need.copy()
        for _k in range(dilate):                                  # dilate by `dilate` rings
            m = d.copy()
            np.maximum.at(m, E[:, 0], d[E[:, 1]])
            np.maximum.at(m, E[:, 1], d[E[:, 0]])
            d = m
        for _k in range(spread_iters):                            # then smooth
            acc = np.zeros_like(d)
            c = np.zeros(len(d))
            np.add.at(acc, E[:, 0], d[E[:, 1]])
            np.add.at(acc, E[:, 1], d[E[:, 0]])
            np.add.at(c, E[:, 0], 1)
            np.add.at(c, E[:, 1], 1)
            d = 0.5 * d + 0.5 * acc / np.maximum(c, 1)
        d = np.maximum(d, need)
        V = V + N * d[:, None]
        total += d
    me.vertices.foreach_set("co", V.ravel())
    me.update()
    if len(total):
        top = np.argsort(-total)[:5]
        log("fit push mm p50/p90/p99/max", [round(float(np.percentile(total, q)) * 1000, 2) for q in (50, 90, 99, 100)], "worst at", [[round(float(x), 3) for x in V[i]] + [round(float(total[i]) * 1000, 1)] for i in top])
    return (float(total.max()) if len(total) else 0.0), int((total > 1e-6).sum())


for g in SPEC["garments"]:
    name, t0 = g["name"], time.time()
    master_idx = np.unique(np.concatenate([np.load(p)["face_idx"] for p in g["face_sets"]])) if g.get("face_sets") else np.zeros(0, np.int32)
    if g.get("prebuilt"):
        # a STRUCTURED SHEET built on the host from the Meshy source (tools/lordz_vest_field.py): regular quads, exact boundaries, symmetric.  Its mid-surface is lifted by half the wall so the solid is centred on the Meshy cloth.
        pb = np.load(g["prebuilt"])
        me = bpy.data.meshes.new(name + "_src")
        me.from_pydata([tuple(v) for v in pb["verts"]], [], [tuple(int(i) for i in q) for q in pb["quads"]])
        me.update()
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        V, N, _ = vertex_normals_out(obj)
        me.vertices.foreach_set("co", (V + N * g.get("outer_lift_m", g["wall_m"] * 0.5)).ravel())
        me.update()
        log(name, "prebuilt sheet verts", len(me.vertices), "quads", len(me.polygons), "boundary-smooth", g.get("boundary_smooth_iters", 0))
        if g.get("boundary_smooth_iters"):
            taubin(obj, g.get("smooth_iters", 0), boundary_iters=g["boundary_smooth_iters"])
        bm = bmesh.new()
        bm.from_mesh(me)
        n0 = len(bm.verts)
        bnd_v = [v for v in bm.verts if v.is_boundary]
        bmesh.ops.remove_doubles(bm, verts=bnd_v, dist=g.get("weld_m", 0.0012))        # boundary edges shorter than ~1 mm would make bevel slivers (the rim bevel is 0.6 mm): weld them
        bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
        # small INTERIOR holes (a corner cell that the sheet cleanup removed) are filled; the real outline loops are long and stay open
        bm.edges.ensure_lookup_table()
        seen, small = set(), []
        for e0 in [e for e in bm.edges if e.is_boundary]:
            if e0.index in seen:
                continue
            comp, st = [], [e0]
            seen.add(e0.index)
            while st:
                x = st.pop()
                comp.append(x)
                for v in x.verts:
                    for y in v.link_edges:
                        if y.is_boundary and y.index not in seen:
                            seen.add(y.index)
                            st.append(y)
            if len(comp) <= g.get("fill_hole_max_edges", 14):
                small += comp
        if small:
            bmesh.ops.holes_fill(bm, edges=small, sides=g.get("fill_hole_max_edges", 14))
        log(name, "small holes filled: boundary edges", len(small))
        bm.to_mesh(me)
        bm.free()
        log(name, "sliver weld removed vertices", n0 - len(me.vertices))
        qf, quads_qf = "PREBUILT", len(me.polygons)
        skip_quadriflow = True
    elif g.get("derive_from"):
        # a LAYER over another garment: the parent's own OUTER surface (kept before it was solidified), restricted to the faces nearest the Meshy face set, lifted off it by `lift_m`
        par = outer_meshes[g["derive_from"]]
        me = par.copy()
        me.name = name + "_src"
        bm = bmesh.new()
        bm.from_mesh(me)
        if g.get("prism"):
            # an analytic outline (a polygon in front projection, derived from the Meshy panel's own hull): facing faces near it, then PLANE cuts along every polygon edge so the outline is made of exact straight lines
            poly = [tuple(q) for q in g["prism"]["polygon_xz"]]
            sign = -1.0 if g["prism"]["facing"] == "front" else 1.0
            cx, cz = sum(q[0] for q in poly) / len(poly), sum(q[1] for q in poly) / len(poly)
            inflate = 0.03
            keep_f = []
            for f in bm.faces:
                c_ = f.calc_center_median()
                if f.normal.y * sign > 0.15 and abs(c_.x - cx) < max(abs(q[0] - cx) for q in poly) + inflate and min(q[1] for q in poly) - inflate < c_.z < max(q[1] for q in poly) + inflate:
                    keep_f.append(f)
            drop = [f for f in bm.faces if f not in set(keep_f)]
            bmesh.ops.delete(bm, geom=drop, context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
            for i in range(len(poly)):
                (x0, z0), (x1, z1) = poly[i], poly[(i + 1) % len(poly)]
                dx, dz = x1 - x0, z1 - z0
                nx, nz = dz, -dx
                if (nx * ((x0 + x1) / 2 - cx) + nz * ((z0 + z1) / 2 - cz)) < 0:
                    nx, nz = -nx, -nz
                geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
                bmesh.ops.bisect_plane(bm, geom=geom, plane_co=Vector((x0, 0.0, z0)), plane_no=Vector((nx, 0.0, nz)).normalized(), dist=1e-6, clear_outer=True)
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        else:
            sm = subset_mesh(name + "_master", master_idx)
            sm.calc_loop_triangles()
            sbvh = BVHTree.FromPolygons([Vector(v.co) for v in sm.vertices], [tuple(t.vertices) for t in sm.loop_triangles])
            reach = g.get("reach_m", 0.008)
            far = [f for f in bm.faces if (lambda r: r[3] is None or r[3] > reach)(sbvh.find_nearest(f.calc_center_median()))]
            bmesh.ops.delete(bm, geom=far, context="FACES")
            bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        bm.to_mesh(me)
        bm.free()
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        log(name, "derived from", g["derive_from"], "faces", len(me.polygons))
        sel_bm = bmesh.new()
        sel_bm.from_mesh(me)
        comps = components(sel_bm)
        comps.sort(key=len, reverse=True)
        keep = [c for c in comps if len(c) >= g.get("min_component_faces", 150)]
        sel_bm.faces.ensure_lookup_table()
        bmesh.ops.delete(sel_bm, geom=[f for c in comps if c not in keep for f in c], context="FACES")
        bmesh.ops.delete(sel_bm, geom=[v for v in sel_bm.verts if not v.link_faces], context="VERTS")
        sel_bm.to_mesh(me)
        sel_bm.free()
        removed = make_manifold(obj)
        npeel = peel_boundary(obj, g.get("peel_passes", 4))
        log(name, "derived layer: components kept", len(keep), "manifold removed", removed, "peeled", npeel)
        # lift off the parent along its outward normals
        V, N, _ = vertex_normals_out(obj)
        me.vertices.foreach_set("co", (V + N * g.get("lift_m", 0.0006)).ravel())
        me.update()
        taubin(obj, g.get("smooth_iters", 25), boundary_iters=g.get("boundary_smooth_iters", 40))
        make_manifold(obj)
        peel_boundary(obj, 2)
        qf, quads_qf = "DERIVED", sum(1 for p in me.polygons if len(p.vertices) == 4)
        skip_quadriflow = True
    else:
        skip_quadriflow = False
        me = subset_mesh(name + "_src", master_idx)
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
    if not skip_quadriflow:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5)
        bm.faces.ensure_lookup_table()
        comps = components(bm)
        comps.sort(key=len, reverse=True)
        keep = [c for c in comps if len(c) >= max(g.get("min_component_faces", 800), 0.01 * len(comps[0]))]
        drop = [f for c in comps if c not in keep for f in c]
        if drop:
            bmesh.ops.delete(bm, geom=drop, context="FACES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        log(name, "faces", len(master_idx), "components kept", len(keep), "of", len(comps))
        bm.to_mesh(me)
        bm.free()
        # fill SMALL holes only
        select_only(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.fill_holes(sides=g.get("fill_hole_sides", 60))
        bpy.ops.object.mode_set(mode="OBJECT")
        # decimate before quadriflow (the master is ~0.5 mm faces; quadriflow wants a workable size), then make the result manifold
        if len(me.polygons) > g.get("pre_decimate_to", 60000):
            mod = obj.modifiers.new("dec", "DECIMATE")
            mod.ratio = g.get("pre_decimate_to", 60000) / len(me.polygons)
            bpy.ops.object.modifier_apply(modifier=mod.name)
        removed = make_manifold(obj)
        select_only(obj)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.fill_holes(sides=g.get("fill_hole_sides", 60))
        bpy.ops.object.mode_set(mode="OBJECT")
        removed += make_manifold(obj)
        log(name, "manifold cleanup removed faces", removed)
        log(name, "after cleanup+decimate faces", len(me.polygons), f"{time.time() - t0:.0f}s")
        select_only(obj)
        try:
            r = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=g["target_faces"], use_preserve_boundary=True, use_mesh_symmetry=False, use_preserve_sharp=False, smooth_normals=True, seed=g.get("seed", 0))
            qf = r
        except Exception as exc:
            qf = f"FAILED {exc}"
        log(name, "quadriflow", qf, "faces now", len(obj.data.polygons), "quads", sum(1 for p in obj.data.polygons if len(p.vertices) == 4), f"{time.time() - t0:.0f}s")
        quads_qf = sum(1 for p in obj.data.polygons if len(p.vertices) == 4)
        extent(obj, "after quadriflow")
        if g.get("clip_z"):
            zlo, zhi = g["clip_z"]
            planes = ([([0, 0, zhi], [0, 0, 1], "below")] if zhi is not None else []) + ([([0, 0, zlo], [0, 0, 1], "above")] if zlo is not None else [])
            clip_planes(obj, planes)
            extent(obj, "after planar clip")
        if g.get("remove_polygons"):
            log(name, "outline polygons removed faces", remove_polygons(obj, g["remove_polygons"]))
        npeel = peel_boundary(obj, g.get("peel_passes", 4))
        log(name, "boundary peeled faces", npeel)
        taubin(obj, g.get("smooth_iters", 25), boundary_iters=g.get("boundary_smooth_iters", 40))   # smoothing AFTER the remesh: QuadriFlow rejects the smoothed triangle soup, and its ~4 mm quads already low-pass Meshy's noise
        make_manifold(obj)
    log(name, "smoothed on the quad mesh (taubin", g.get("smooth_iters", 25), "boundary", g.get("boundary_smooth_iters", 40), ")")
    wall, clr = g["wall_m"], g["clearance_m"]
    extent(obj, "after taubin")
    fit_bvh = None
    if g.get("body_filter_centre"):
        # the approved body carries thin legacy cloth sheets whose INNER faces look into the torso: against those, a vertex outside the sheet would read as 'inside the body'.  Only body faces that look away from the garment's centre count.
        C = Vector(g["body_filter_centre"])
        arm_idx = {gr.index for gr in body.vertex_groups if any(k in gr.name for k in ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))} if g.get("body_filter_exclude_limbs") else set()
        vlimb = np.array([sum(gg.weight for gg in v.groups if gg.group in arm_idx) for v in body.data.vertices]) if arm_idx else np.zeros(len(body.data.vertices))
        keep_t = [t for t in body.data.loop_triangles if (sum((bw_verts[i] for i in t.vertices), Vector()) / 3 - C).dot(body.matrix_world.to_3x3() @ t.normal) > 0.0 and vlimb[list(t.vertices)].mean() < 0.5]
        fit_bvh = BVHTree.FromPolygons(bw_verts, [tuple(t.vertices) for t in keep_t])
        log(name, "fit body faces (away from the centre, limbs excluded):", len(keep_t), "of", len(body.data.loop_triangles))
    if g.get("fit_against"):               # a layered garment (stole over trousers) must clear the garments below it as well as the body
        fv, ft = list(bw_verts), [tuple(t.vertices) for t in body.data.loop_triangles]
        for other in g["fit_against"]:
            oo = bpy.data.objects[other]
            oo.data.calc_loop_triangles()
            b0 = len(fv)
            fv += [oo.matrix_world @ v.co for v in oo.data.vertices]
            ft += [tuple(b0 + i for i in t.vertices) for t in oo.data.loop_triangles]
        fit_bvh = BVHTree.FromPolygons(fv, ft)
    if g.get("no_fit"):
        max_push, n_push = 0.0, 0           # the garment keeps its Meshy placement; the declared body region (lordz_body_under_garments) clears the old clothing volume instead
    else:
        max_push, n_push = fit_outside_body(obj, wall, clr, bvh=fit_bvh, dilate=g.get("fit_dilate", 2), spread_iters=g.get("fit_spread", 8))
    for rnd in range(g.get("fit_smooth_rounds", 0)):
        # smooth the envelope, then restore the clearance: the surface ends as a soft cover over the body relief instead of a dimple per protrusion
        taubin(obj, g.get("fit_smooth_iters", 15))
        mp2, np2 = fit_outside_body(obj, wall, clr, bvh=fit_bvh, dilate=g.get("fit_dilate", 2), spread_iters=g.get("fit_spread", 8))
        log(name, "fit smooth round", rnd, "extra push mm", round(mp2 * 1000, 2), "vertices", np2)
        max_push = max(max_push, mp2)
    extent(obj, "after fit")
    log(name, "fit: max push mm", round(max_push * 1000, 2), "vertices pushed", n_push)
    me = obj.data
    for p in me.polygons:
        p.use_smooth = True
    select_only(obj)
    _, _, outward = vertex_normals_out(obj)          # normals must face outward BEFORE solidify (offset -1 = inward)
    if g.get("prebuilt"):
        outward = True                               # a sheet built by a field tool is oriented outward by construction; the body-proximity vote is wrong wherever the old clothing volume stands outside the new cloth (it inverted the belt)
    if not outward:
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        bm.to_mesh(me)
        bm.free()
    outer_meshes[name] = me.copy()
    if g.get("outer_proxy"):                 # the outer sheet (outward normals) travels in the file for the body-region stage, which deletes it again
        px = bpy.data.objects.new(name + "__outer_proxy", me.copy())
        bpy.context.scene.collection.objects.link(px)
        px.hide_render = True
        px.hide_viewport = True
    sol = obj.modifiers.new("solid", "SOLIDIFY")
    sol.thickness, sol.offset, sol.use_even_offset, sol.use_rim, sol.nonmanifold_thickness_mode = wall, -1.0, False, True, "FIXED"   # EVEN mode flings vertices at sharp boundary corners
    bpy.ops.object.modifier_apply(modifier=sol.name)
    bev = obj.modifiers.new("bevel", "BEVEL")
    bev.limit_method, bev.angle_limit, bev.width, bev.segments, bev.offset_type = "ANGLE", math.radians(35), g["bevel_m"], g["bevel_segments"], "OFFSET"
    bpy.ops.object.modifier_apply(modifier=bev.name)
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    nfill = fill_small_holes(bm, g.get("fill_hole_max_edges", 24))
    if nfill:
        bm.to_mesh(me)
    bm.free()
    log(name, "bevel corner holes filled", nfill)
    log(name, "solid+bevel faces", len(me.polygons))
    extent(obj, "after solid+bevel")
    if g.get("form_only"):
        # NEUTRAL REST FORM checkpoint: geometry only.  No UV, no weights, no material - those follow only after the form passes visual inspection (matched clay and wireframe beside the Meshy source).
        report["garments"][name] = {"form_only": True, "input_master_faces": int(len(master_idx)), "construction": str(qf), "quads_after_construction": quads_qf, "faces_final": len(me.polygons), "quads_final": sum(1 for p in me.polygons if len(p.vertices) == 4), "wall_m": wall, "bevel_m": g["bevel_m"], "bevel_segments": g["bevel_segments"]}
        continue
    # ---- UV: the inner wall (faces looking at the body) maps to a flat swatch (hidden, declared); the rest is unwrapped with equal island scale and packed
    cen = np.array([tuple(p.center) for p in me.polygons])
    nor = np.array([tuple(p.normal) for p in me.polygons])
    inner_face = np.zeros(len(cen), bool)
    for i, (c, nrm) in enumerate(zip(cen, nor)):
        loc, bn, idx, dist = body_bvh.find_nearest(Vector(c))
        if loc is not None and (Vector(c) - loc).dot(Vector(nrm)) < 0:
            inner_face[i] = True
    select_only(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(me)
    bm.faces.ensure_lookup_table()
    for f in bm.faces:
        f.select = not inner_face[f.index]
    bmesh.update_edit_mesh(me)
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    bpy.ops.uv.smart_project(angle_limit=math.radians(g.get("uv_angle_deg", 66)), island_margin=0.002, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(margin=g.get("uv_margin", 0.004), rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")
    uvl = me.uv_layers.active.data
    for i, p in enumerate(me.polygons):
        for li in p.loop_indices:
            if inner_face[i]:
                uvl[li].uv = (0.995, 0.995)
            else:
                u, v = uvl[li].uv
                uvl[li].uv = (u * 0.99, v * 0.99)        # packed islands stay inside [0, 0.99]: the swatch corner stays free
    # ---- weights from the approved body (nearest vertices, inverse distance, 4 influences)
    for gn in group_names:
        obj.vertex_groups.new(name=gn)
    bw = body.data.vertices
    for vtx in me.vertices:
        co_w = obj.matrix_world @ vtx.co
        acc = {}
        for (pos, bi, dist) in kd.find_n(co_w, 6):
            w = 1.0 / (dist + 1e-4)
            for gr in bw[bi].groups:
                acc[gr.group] = acc.get(gr.group, 0.0) + gr.weight * w
        top = sorted(acc.items(), key=lambda x: -x[1])[:4]
        sm = sum(w for _, w in top) or 1.0
        for gi, w in top:
            obj.vertex_groups[body.vertex_groups[gi].name].add([vtx.index], w / sm, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    obj.parent = arm
    obj.matrix_parent_inverse = body.matrix_parent_inverse.copy() if body.parent == arm else arm.matrix_world.inverted()
    report["garments"][name] = {"input_master_faces": int(len(master_idx)), "quadriflow": str(qf), "quads_after_quadriflow": quads_qf, "fit_max_push_mm": max_push * 1000, "fit_vertices_pushed": n_push, "faces_final": len(me.polygons),
                                "quads_final": sum(1 for p in me.polygons if len(p.vertices) == 4), "inner_wall_faces": int(inner_face.sum()), "seconds": time.time() - t0, "wall_m": wall, "bevel_m": g["bevel_m"], "bevel_segments": g["bevel_segments"]}
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_garment_shells')
json.dump(report, open(OUT + ".report.json", "w"), indent=1)
print("GARMENT SHELLS WRITTEN", OUT)
