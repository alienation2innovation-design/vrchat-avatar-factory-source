"""SINGLE BLENDER WRITER: rebuild Lord Z's tube-class garments (forearm cuffs, upper-arm bands) as separate, intentionally constructed solids.

    blender -b <base rigged.blend> --python blender_scripts/authoring/lordz_garment_tubes.py -- <spec.json> <out.blend>

Per garment (grid-projection retopology, NOT a cylinder and NOT a body-surface shell):
  * a structured quad grid of rings (along the arm axis) x segments (around it);
  * OUTER radius per (ring, segment) = the Meshy garment surface (form authority; farthest ray hit), smoothed so Meshy's raw surface noise does not become geometry;
  * INNER radius per (ring, segment) = the approved body surface (ray hit) + clearance, never inside it, and always at least `thickness_min` below the outer surface;
  * a closed solid: the cross-section is one profile loop (inner wall -> rounded distal rim -> outer wall -> rounded proximal rim), swept around the axis: watertight, all quads;
  * ANALYTIC UVs at physical scale (one island, seam hidden on the inner wall) so texel density is uniform by construction and nothing overlaps;
  * weights taken from the nearest approved-body vertices (inverse-distance, 4 influences, normalized), the same Armature modifier and parent as the body.
The base file's body, hands, armature, eyes, teeth and tongue are not touched.  The legacy cuff objects named in `spec["remove_objects"]` are removed from the NEW file only (the source file is never written).
Nothing else is saved; the result is a new versioned blend."""
import json
import math
import sys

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
report = {"garments": {}}


def world_mesh(o):
    me = o.data
    me.calc_loop_triangles()
    mw = o.matrix_world
    return [mw @ v.co for v in me.vertices], [tuple(t.vertices) for t in me.loop_triangles]


def bvh_of(objs):
    verts, tris = [], []
    for o in objs:
        v, t = world_mesh(o)
        b = len(verts)
        verts += v
        tris += [tuple(b + i for i in tt) for tt in t]
    return BVHTree.FromPolygons(verts, tris), verts


def load_source(path, names):
    with bpy.data.libraries.load(path, link=False) as (src, dst):
        orig = list(src.objects)
        dst.objects = list(orig)   # Blender fills the assigned list IN PLACE with the loaded objects: keep the names separate
    return [o for n, o in zip(orig, dst.objects) if o is not None and o.type == "MESH" and n in names]


def hits_along(bvh, origin, direction, rmax):
    out, pos, left = [], Vector(origin), rmax
    for _ in range(12):
        loc, nor, idx, dist = bvh.ray_cast(pos, direction, left)
        if loc is None:
            break
        out.append((loc - origin).length)
        step = dist + 1e-5
        pos = loc + direction * 1e-5
        left -= step
        if left <= 0:
            break
    return out


def smooth(a, sig_t, sig_th):
    """Gaussian smoothing of an (rings, segments) array: wrap-around in angle, edge-clamped along the axis."""
    def k(sig):
        if sig <= 0:
            return np.array([1.0])
        r = int(math.ceil(3 * sig))
        x = np.arange(-r, r + 1)
        w = np.exp(-0.5 * (x / sig) ** 2)
        return w / w.sum()
    ks = k(sig_th)
    r = len(ks) // 2
    ext = np.concatenate([a[:, -r:], a, a[:, :r]], axis=1) if r else a
    a = np.stack([np.convolve(row, ks, mode="valid") for row in ext]) if r else a
    kt = k(sig_t)
    r = len(kt) // 2
    ext = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], axis=0) if r else a
    return np.stack([np.convolve(col, kt, mode="valid") for col in ext.T]).T if r else a


def median3(a):
    """3x3 median (wrap-around in angle, clamped along the axis): removes single-ray spikes that would otherwise become creases."""
    p = np.pad(a, ((1, 1), (0, 0)), mode="edge")
    st = np.stack([np.roll(p, dj, 1)[1 + di: p.shape[0] - 1 + di] for di in (-1, 0, 1) for dj in (-1, 0, 1)])
    return np.median(st, axis=0)


def fill_nan(a):
    a = a.copy()
    bad = np.isnan(a)
    if bad.all():
        raise RuntimeError("no ray hit at all")
    for _ in range(40):
        if not np.isnan(a).any():
            break
        p = np.pad(a, ((1, 1), (0, 0)), mode="edge")
        nb = np.stack([np.roll(p, 1, 1)[1:-1], np.roll(p, -1, 1)[1:-1], p[:-2], p[2:]])
        m = np.nanmean(np.where(np.isnan(nb), np.nan, nb), axis=0) if (~np.isnan(nb)).any() else a
        a = np.where(np.isnan(a), m, a)
    return a


def _standoff_dev(Ro_f, Ri, Ro, Ra):
    """Stand-off of the garment over ITS OWN approved arm against the Meshy garment's stand-off over the Meshy arm, interior rings.  Rays where the Meshy garment stands off by more than 8 mm MORE than the construction (a buckle, a clasp, an ornament that is a separate owned feature) are not
    form deviation of the cloth: they are counted as `unmodeled_source_protrusion_fraction` and the deviation statistics are taken over the rest."""
    g = (Ro_f - Ri)[2:-2]
    sm = np.clip(Ro - Ra, 0, None)[2:-2]
    d = np.abs(g - sm)
    prot = (sm - g) > 0.008
    keep = ~prot
    dd = d[keep] if keep.any() else d.ravel()
    return {"basis": "stand-off over its own approved arm vs the Meshy stand-off over the Meshy arm, interior rings, protrusions of more than 8 mm (separate owned ornaments) excluded and counted", "p50": float(np.percentile(dd, 50) * 1000), "p99": float(np.percentile(dd, 99) * 1000),
            "max": float(dd.max() * 1000), "unmodeled_source_protrusion_fraction": float(prot.mean())}


body_bvh, body_verts = bvh_of([body])
kd = KDTree(len(body.data.vertices))
for i, v in enumerate(body.data.vertices):
    kd.insert(body.matrix_world @ v.co, i)
kd.balance()
group_names = [g.name for g in body.vertex_groups]
for g in SPEC["garments"]:
    name = g["name"]
    org, ax = Vector(g["origin"]), Vector(g["axis"]).normalized()
    toward = Vector(g["toward_body"])
    u = (toward - ax * toward.dot(ax)).normalized()
    v = ax.cross(u)
    srcs = load_source(g["source_blend"], g["source_objects"])
    sbvh, sverts = bvh_of(srcs)
    P = np.array([tuple(x) for x in sverts])
    tt = (P - np.array(org)) @ np.array(ax)
    t0, t1 = float(np.percentile(tt, 0.5)) + g["inset_m"], float(np.percentile(tt, 99.5)) - g["inset_m"]
    if "t_range" in g:
        t0, t1 = g["t_range"]
    N, S = g["rings"], g["segments"]
    ts = np.linspace(t0, t1, N + 1)
    ths = np.arange(S) * 2 * math.pi / S
    Ro = np.full((N + 1, S), np.nan)
    Rb = np.full((N + 1, S), np.nan)
    Ra = np.full((N + 1, S), np.nan)
    abvh = bvh_of(load_source(g["source_blend"], g["arm_source_objects"]))[0] if g.get("arm_source_objects") else None
    for i, t in enumerate(ts):
        c = org + ax * float(t)
        for j, th in enumerate(ths):
            d = u * math.cos(th) + v * math.sin(th)
            h = hits_along(sbvh, c, d, g["rmax"])
            if h:
                Ro[i, j] = max(h)
            h = [x for x in hits_along(body_bvh, c, d, g["rmax"]) if x > 0.012]    # FIRST surface the ray leaves the arm through (the farthest hit can be the torso)
            if h:
                Rb[i, j] = min(h)
            if abvh is not None:
                h = [x for x in hits_along(abvh, c, d, g["rmax"]) if x > 0.012]
                if h:
                    Ra[i, j] = min(h)
    Ro, Rb_raw = median3(fill_nan(Ro)), fill_nan(Rb)
    Rb = median3(Rb_raw)
    fit = abvh is not None
    if fit:
        Ra = median3(fill_nan(Ra))
    if g.get("clamp_ratio"):   # raw Meshy irregularities (folds, flaps) are not garment form: bound every ring to a band around its own median radius
        lo_r, hi_r = g["clamp_ratio"]
        med = np.median(Ro, axis=1, keepdims=True)
        Ro = np.clip(Ro, med * lo_r, med * hi_r)
    Ro_s = smooth(Ro, g["smooth_t"], g["smooth_th"])
    if fit:
        # FIT TO THE APPROVED BODY WITH THE MESHY STANDOFF: the garment keeps the thickness/stand-off the Meshy garment has over the Meshy arm, but sits on the approved body (no hollow, no floating shell)
        standoff = smooth(np.clip(Ro - Ra, g["standoff_min_m"], g["standoff_max_m"]), g["smooth_t"], g["smooth_th"])
        if g.get("standoff_axial_only"):
            # INTENTIONAL profile: the stand-off over the arm is a function of the position along the axis only (the Meshy median per ring, its bead and groove profile preserved);
            # the angular wrinkles of the generated surface are not garment form and would make crumpled rims
            so = np.median(np.clip(Ro - Ra, g["standoff_min_m"], g["standoff_max_m"]), axis=1, keepdims=True)
            so = smooth(np.repeat(so, 2, axis=1), g["smooth_t"], 0.0)[:, :1]
            standoff = np.repeat(so, Ro.shape[1], axis=1)
        Rb_s = np.maximum(smooth(Rb, g["body_smooth_t"], g["body_smooth_th"]), np.minimum(Rb_raw, Rb + 0.004))
        if g.get("fourier_tube"):
            # INTENTIONAL cross-section: per ring a 2nd-order Fourier (round/elliptical) profile fitted to the arm radius, lifted so that it encloses `fourier_cover` of the samples, coefficients smoothed along the axis:
            # the garment follows the arm's shape but not the retopologised skin's wobble (and never sinks into more than the uncovered share of it)
            th_ = ths[None, :]
            basis = np.stack([np.ones(S), np.cos(th_[0]), np.sin(th_[0]), np.cos(2 * th_[0]), np.sin(2 * th_[0])], 1)
            coef = np.stack([np.linalg.lstsq(basis, Rb_s[i], rcond=None)[0] for i in range(Rb_s.shape[0])])
            coef = np.stack([np.convolve(np.pad(coef[:, k], (3, 3), mode="edge"), np.ones(7) / 7, mode="valid") for k in range(5)], 1)
            Rf = coef @ basis.T
            lift = np.percentile(Rb_s - Rf, g.get("fourier_cover", 98.0), axis=1, keepdims=True)
            Rb_s = Rf + np.maximum(lift, 0.0)
   # smooth, but never under the raw body surface (single-ray spikes beyond 4 mm are noise)
        Ri = Rb_s + g["clearance_m"]
        Ro_f = Ri + np.maximum(standoff, g["thickness_min_m"])
    else:
        Rb_s = np.maximum(smooth(Rb, 0.6, 0.8), Rb)
        Ri = Rb_s + g["clearance_m"]
        Ro_f = np.maximum(Ro_s, Ri + g["thickness_min_m"])
        Ri = np.maximum(np.minimum(Ri, Ro_f - g["thickness_min_m"]), Ro_f - g["wall_max_m"])
    np.savez(OUT + "." + name + ".radii.npz", Ro=Ro, Rb=Rb, Ra=(Ra if fit else Ro), ts=ts, ths=ths)
    # ---------------- profile loop per segment: inner wall (mid -> distal), distal rim, outer wall (distal -> proximal), proximal rim, inner wall (proximal -> mid)
    mid = N // 2
    R_SEG = g["rim_segments"]

    def rim(i, outer_to_inner, sign):
        """interior points of a half-round rim between the outer and inner edge at ring i (sign +1 distal, -1 proximal); returns array (R_SEG-1, S, 2) of (t, r)"""
        pts = []
        for k in range(1, R_SEG):
            ph = math.pi * k / R_SEG
            f = (1 - math.cos(ph)) / 2                      # 0 at the start edge -> 1 at the end edge
            a = (1 - f) if outer_to_inner else f
            r = Ri[i] + (Ro_f[i] - Ri[i]) * a
            bulge = (Ro_f[i] - Ri[i]) * 0.5 * math.sin(ph) * g["rim_bulge"]
            pts.append(np.stack([ts[i] + sign * bulge, r], axis=-1))
        return np.array(pts)
    prof_t, prof_r, tag = [], [], []

    def add(tvals, rvals, tg):
        prof_t.append(tvals)
        prof_r.append(rvals)
        tag.append(tg)
    for i in range(mid, N + 1):
        add(np.full(S, ts[i]), Ri[i], "in")
    rd = rim(N, False, +1)                                   # distal rim, inner -> outer
    for k in range(rd.shape[0]):
        add(rd[k, :, 0], rd[k, :, 1], "rim")
    for i in range(N, -1, -1):
        add(np.full(S, ts[i]), Ro_f[i], "out")
    rp = rim(0, True, -1)                                    # proximal rim, outer -> inner
    for k in range(rp.shape[0]):
        add(rp[k, :, 0], rp[k, :, 1], "rim")
    for i in range(0, mid):
        add(np.full(S, ts[i]), Ri[i], "in")
    K = len(prof_t)
    bm = bmesh.new()
    vid = [[None] * S for _ in range(K)]
    for k in range(K):
        for j in range(S):
            d = u * math.cos(ths[j]) + v * math.sin(ths[j])
            vid[k][j] = bm.verts.new(org + ax * float(prof_t[k][j]) + d * float(prof_r[k][j]))
    for k in range(K):
        for j in range(S):
            bm.faces.new([vid[k][j], vid[(k + 1) % K][j], vid[(k + 1) % K][(j + 1) % S], vid[k][(j + 1) % S]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    # outward = away from the axis on the outer wall: flip everything if the outer wall's normals point inward
    outer_k = [k for k in range(K) if tag[k] == "out"][len(tag) // 8]
    f0 = next(f for f in bm.faces if vid[outer_k][0] in f.verts and vid[(outer_k + 1) % K][0] in f.verts)
    cc = f0.calc_center_median() - org
    cc -= ax * cc.dot(ax)
    if f0.normal.dot(cc) < 0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    # ---------------- UV: physical scale, one island, seam on the inner wall
    uvl = bm.loops.layers.uv.new("UVMap")
    arc = np.zeros(K + 1)
    pts = np.array([[tuple(vid[k][0].co)] for k in range(K)])[:, 0, :]
    for k in range(K):
        arc[k + 1] = arc[k] + np.linalg.norm(pts[(k + 1) % K] - pts[k])
    Lp = float(arc[K])
    Cm = 2 * math.pi * float(np.mean(Ro_f))
    side = g["atlas_px"]
    margin = g["uv_margin_px"] / side
    sc = (1 - 2 * margin) / max(Cm, Lp)
    vidx = {}
    for k in range(K):
        for j in range(S):
            vidx[vid[k][j].index] = (k, j)
    for f in bm.faces:
        ks = [vidx[l.vert.index][0] for l in f.loops]
        js = [vidx[l.vert.index][1] for l in f.loops]
        wrap_k = (max(ks) - min(ks)) > 1
        wrap_j = (max(js) - min(js)) > 1
        for l in f.loops:
            k, j = vidx[l.vert.index]
            kk = k + (K if (wrap_k and k < K // 2) else 0)
            jj = j + (S if (wrap_j and j < S // 2) else 0)
            ak = arc[kk] if kk <= K else Lp + arc[kk - K]
            l[uvl].uv = (margin + (Cm * jj / S) * sc, margin + ak * sc)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    for p in me.polygons:
        p.use_smooth = True
    # ---------------- weights from the approved body (nearest vertices, inverse distance, 4 influences)
    for gn in group_names:
        obj.vertex_groups.new(name=gn)
    gidx = {gn: obj.vertex_groups[gn].index for gn in group_names}
    bw = body.data.vertices
    for vtx in me.vertices:
        co = obj.matrix_world @ vtx.co
        near = kd.find_n(co, 6)
        acc = {}
        for (pos, bi, dist) in near:
            w = 1.0 / (dist + 1e-4)
            for gr in bw[bi].groups:
                acc[gr.group] = acc.get(gr.group, 0.0) + gr.weight * w
        top = sorted(acc.items(), key=lambda x: -x[1])[:4]
        s = sum(w for _, w in top)
        for gi, w in top:
            obj.vertex_groups[body.vertex_groups[gi].name].add([vtx.index], w / s, "REPLACE")
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    obj.parent = arm
    obj.matrix_parent_inverse = body.matrix_parent_inverse.copy() if body.parent == arm else arm.matrix_world.inverted()
    report["garments"][name] = {"rings": N, "segments": S, "t_range_m": [float(t0), float(t1)], "faces": len(me.polygons), "verts": len(me.vertices), "profile_points": K, "outer_radius_mm": [float(Ro_f.min() * 1000), float(Ro_f.mean() * 1000), float(Ro_f.max() * 1000)],
                                "inner_radius_mm": [float(Ri.min() * 1000), float(Ri.mean() * 1000), float(Ri.max() * 1000)], "wall_mm": [float((Ro_f - Ri).min() * 1000), float((Ro_f - Ri).mean() * 1000), float((Ro_f - Ri).max() * 1000)],
                                "meshy_vs_smoothed_outer_mm": float(np.abs(Ro - Ro_s).mean() * 1000), "fit_to_body": bool(fit), "gap_outer_to_body_mm": [float((Ro_f - Rb).min() * 1000), float((Ro_f - Rb).mean() * 1000), float((Ro_f - Rb).max() * 1000)],
                                "meshy_outer_minus_fitted_outer_mm": [float((Ro_s - Ro_f).min() * 1000), float((Ro_s - Ro_f).mean() * 1000), float((Ro_s - Ro_f).max() * 1000)], "standoff_form_deviation_mm": (_standoff_dev(Ro_f, Ri, Ro, Ra) if fit else None), "uv_circumference_m": Cm, "uv_profile_length_m": Lp, "uv_scale_px_per_m": float(sc * side)}
for n in SPEC.get("remove_objects", []):
    o = bpy.data.objects.get(n)
    if o is not None:
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_garment_tubes')
json.dump(report, open(OUT + ".report.json", "w"), indent=1)
print("GARMENT TUBES WRITTEN", OUT)
