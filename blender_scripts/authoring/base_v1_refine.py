"""SINGLE BLENDER WRITER: BASE-v1 candidate 2 = candidate 1 refined toward the Gary-approved body blueprint (visual direction) and made clean.

    blender -b <base_v1_candidate1.blend (read only: the result is written to a NEW file)> --python base_v1_refine.py -- <spec.json>

Steps (each recorded in <out>.report.json):
  1. SILHOUETTE FIT   the template torso and legs (faces on the template material only) are fitted, per height, to the half-widths and front/back depths read from the approved blueprint plates through the declared
                      cameras (visual direction, NOT measurement; the blueprint pixels were generated).  Joins (ankles, arms, neck, tail) are ramped to zero so the measured Lord Z rings stay exact.
                      Every shape key is moved with its vertex (keys store absolute positions).
  2. CLEAN ZONES      torn remnants on Lord Z's own head mesh (ear-rim flaps left by the removed earrings, the torn collar band at the neck) are removed by roughness-driven smoothing; nothing outside the zones moves.
  3. CLEAN SKIN       every legacy clothing/jewelry texture is dropped from the file: the body uses ONE flat lavender-purple skin material (no image), the eyes use a new image cropped from the eye island only.
  4. TEMP SHORTS      plain black shorts as a SEPARATE object (own material, own weights, not part of the body mesh) for review modesty; temporary, outside the body authority.
Nothing is deleted from the source file; the output is a new file.
"""
import hashlib
import json
import math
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
import os
if os.path.exists(SPEC["out"]) or os.path.exists(SPEC["out"] + ".report.json"):
    raise SystemExit("REFUSED: the output already exists; builds are immutable, choose a new directory")
REP = {"steps": {}}
body = bpy.data.objects["Beeruz_Body"]
me = body.data


def log(*a):
    print("[base-v1-refine]", *a, flush=True)


def smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def key_arrays():
    return [(kb, np.empty(len(me.vertices) * 3, np.float32)) for kb in (me.shape_keys.key_blocks if me.shape_keys else [])]


def move_all(delta):
    """Move basis AND every key block by delta (n,3): a shape key stores absolute positions."""
    n = len(me.vertices)
    flat = np.empty(n * 3, np.float32)
    for kb in (me.shape_keys.key_blocks if me.shape_keys else []):
        kb.data.foreach_get("co", flat)
        kb.data.foreach_set("co", (flat.reshape(-1, 3) + delta).astype(np.float32).ravel())
    if not me.shape_keys:
        me.vertices.foreach_get("co", flat)
        me.vertices.foreach_set("co", (flat.reshape(-1, 3) + delta).astype(np.float32).ravel())
    else:
        me.vertices.foreach_get("co", flat)
        me.vertices.foreach_set("co", (flat.reshape(-1, 3) + delta).astype(np.float32).ravel())
    me.update()


# ------------------------------------------------------------------------------------------------ 0. strip fused jewelry geometry from Lord Z's own mesh
# Classifier: the legacy atlas' own metallic map.  A face of Lord Z's skin material whose texels are metallic (> 0.5) is jewelry (earring, ear chain, collar, necklace, forehead ornament, toe ring, upper-arm band, forearm cuff).
# They were fused into the generated mesh; they are removed here, and each hole is closed again (two loops of a band are bridged, a single loop is filled) so the base stays one closed surface.
def strip_jewelry():
    atlas_mat = bpy.data.materials["LB_Beeruz_Body"]
    met = [nd.image for nd in atlas_mat.node_tree.nodes if nd.type == "TEX_IMAGE" and "metallic" in nd.image.name][0]
    Wm, Hm = met.size
    mb = np.empty(Wm * Hm * 4, np.float32)
    met.pixels.foreach_get(mb)
    mb = mb.reshape(Hm, Wm, 4)[..., 0]
    key_names = [kb.name for kb in me.shape_keys.key_blocks] if me.shape_keys else []
    bm_ = bmesh.new()
    bm_.from_mesh(me)
    bm_.faces.ensure_lookup_table()
    uvl = bm_.loops.layers.uv.active
    shape_l = list(bm_.verts.layers.shape.values())
    skin_slot = [i for i, m in enumerate(me.materials) if m and m.name == "LB_Beeruz_Body"][0]
    metal = set()
    for f in bm_.faces:
        if f.material_index != skin_slot:
            continue
        vals = [mb[int(min(Hm - 1, max(0, l[uvl].uv[1] * Hm))), int(min(Wm - 1, max(0, l[uvl].uv[0] * Wm)))] for l in f.loops]
        if np.mean(vals) > SPEC["jewelry"]["metal_threshold"]:
            metal.add(f)
    # only GEOMETRIC jewelry is touched (ear rings/chains, upper-arm bands, forearm cuffs, collar); metal texels on the face (eyeliner, forehead ornament), feet (toe rings) and body are PAINT on real skin
    # geometry: those faces stay (the eye apertures, forehead and toes are real anatomy) and the clean-skin material replaces the paint
    allow = SPEC["jewelry"]["delete_zones"]

    def allowed(c):
        return any(all(lo[i] <= c[i] <= hi[i] for i in range(3)) for lo, hi in ((z_["min"], z_["max"]) for z_ in allow))
    metal = {f for f in metal if allowed(f.calc_center_median())}
    for _ in range(SPEC["jewelry"]["grow_rings"]):
        add = set()
        for f in metal:
            for e in f.edges:
                for h in e.link_faces:
                    if h not in metal and h.material_index == skin_slot and allowed(h.calc_center_median()):
                        add.add(h)
        metal |= add
    # the whole collar band of the neck tube (it carried the necklace) is one more band
    nb = SPEC["jewelry"].get("neck_band")
    band_neck = set()
    if nb:
        cx, cy = nb["axis_xy"]
        for f in bm_.faces:
            c = f.calc_center_median()
            if nb["z0"] <= c.z <= nb["z1"] and math.hypot(c.x - cx, c.y - cy) < nb["radius"] and not (c.y < nb.get("jaw_y", -9) and c.z > nb.get("jaw_z", 9)):
                band_neck.add(f)

    def components(fset):
        seen, comps = set(), []
        for f in fset:
            if f in seen:
                continue
            st, c = [f], []
            seen.add(f)
            while st:
                g = st.pop()
                c.append(g)
                for e in g.edges:
                    for h in e.link_faces:
                        if h in fset and h not in seen:
                            seen.add(h)
                            st.append(h)
            comps.append(c)
        comps.sort(key=len, reverse=True)
        return comps

    def boundary_loops(c):
        cs = set(c)
        edges = list({e for f in c for e in f.edges if any(h not in cs for h in e.link_faces)})
        par = {}

        def fnd(x):
            while par.setdefault(x, x) != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for e in edges:
            a_, b_ = fnd(e.verts[0]), fnd(e.verts[1])
            if a_ != b_:
                par[a_] = b_
        g = {}
        for e in edges:
            g.setdefault(fnd(e.verts[0]), []).append(e)
        return [list({v for e in es for v in e.verts}) for es in g.values()]

    def smoothstep(x):
        x = min(1.0, max(0.0, x))
        return x * x * (3 - 2 * x)

    def flatten_band(c, LA, LB):
        """Replace a jewelry band on a limb/neck tube by the smooth tube between its two end loops (no topology change: faces, UVs, weights and shape keys stay; interior vertices are re-seated)."""
        cA = np.mean([[*v.co] for v in LA], axis=0)
        cB = np.mean([[*v.co] for v in LB], axis=0)
        ax = cB - cA
        L = float(np.linalg.norm(ax))
        ax /= L
        ref = np.array([1.0, 0, 0]) if abs(ax[0]) < 0.9 else np.array([0, 1.0, 0])
        u = np.cross(ax, ref)
        u /= np.linalg.norm(u)
        w2 = np.cross(ax, u)
        nbins = 48

        def profile(Lp, cen):
            ang, rad = [], []
            for v in Lp:
                d = np.array([*v.co]) - cen
                d -= (d @ ax) * ax
                ang.append(math.atan2(d @ w2, d @ u))
                rad.append(float(np.linalg.norm(d)))
            ang, rad = np.array(ang), np.array(rad)
            th = -math.pi + 2 * math.pi * (np.arange(nbins) + 0.5) / nbins
            out = np.zeros(nbins)
            for k in range(nbins):
                dd = np.abs((ang - th[k] + math.pi) % (2 * math.pi) - math.pi)
                sel = dd < (math.pi / nbins) * 1.6
                if not sel.any():
                    sel = dd <= dd.min() + 1e-9
                out[k] = np.median(rad[sel])
            return th, out
        thA, rA = profile(LA, cA)
        thB, rB = profile(LB, cB)
        keep = set(LA) | set(LB)
        moved = 0
        verts = {v for f in c for v in f.verts if v not in keep}
        for v in verts:
            p = np.array([*v.co]) - cA
            t = (p @ ax) / L
            tt = min(1.0, max(0.0, t))
            d = p - (p @ ax) * ax
            th = math.atan2(d @ w2, d @ u)
            kA = int(((th + math.pi) / (2 * math.pi)) * nbins) % nbins
            r_ = (1 - smoothstep(tt)) * rA[kA] + smoothstep(tt) * rB[kA]
            dirv = np.cos(th) * u + np.sin(th) * w2
            tgt = cA + ax * (tt * L) + dirv * r_
            delta = Vector(tgt) - v.co
            v.co += delta
            for lay in shape_l:
                v[lay] = v[lay] + delta
            moved += 1
        return moved

    comps = components(metal)
    flat_info, delete_faces, flattened_faces = [], set(), set()
    for c in comps:
        loops_ = [lp for lp in boundary_loops(c) if len(lp) >= 12]
        if len(loops_) == 2:
            lp_sorted = sorted(loops_, key=lambda lp: float(np.mean([v.co.z for v in lp])), reverse=True)
            n_ = flatten_band(c, lp_sorted[1], lp_sorted[0])
            flat_info.append({"faces": len(c), "verts_reseated": n_, "loop_sizes": [len(lp_sorted[0]), len(lp_sorted[1])]})
            flattened_faces |= set(c)
        else:
            delete_faces |= set(c)
    neck_info = None
    if band_neck:
        for c in components(band_neck - flattened_faces):
            loops_ = [lp for lp in boundary_loops(c) if len(lp) >= 12]
            if len(loops_) >= 2:
                lp_sorted = sorted(loops_, key=len, reverse=True)[:2]
                lp_sorted = sorted(lp_sorted, key=lambda lp: float(np.mean([v.co.z for v in lp])), reverse=True)
                n_ = flatten_band(c, lp_sorted[1], lp_sorted[0])
                neck_info = {"faces": len(c), "verts_reseated": n_, "loop_sizes": [len(lp_sorted[0]), len(lp_sorted[1])]}
                break
    # remaining (small, single-hole) jewelry bits: delete and close the hole
    bmesh.ops.delete(bm_, geom=list(delete_faces), context="FACES_ONLY")
    for v in [v for v in bm_.verts if not v.link_faces]:
        bm_.verts.remove(v)
    bm_.edges.ensure_lookup_table()
    bverts = list({v for e in bm_.edges if len(e.link_faces) == 1 for v in e.verts})
    if bverts:
        bmesh.ops.remove_doubles(bm_, verts=bverts, dist=SPEC["jewelry"].get("weld_m", 2e-5))
    bm_.edges.ensure_lookup_table()
    es_left = [e for e in bm_.edges if len(e.link_faces) == 1]
    filled = 0
    if es_left:
        r = bmesh.ops.holes_fill(bm_, edges=es_left, sides=int(SPEC["jewelry"].get("final_fill_sides", 24)))
        filled = len(r["faces"])
    for _round in range(3):
        left_e = [e for e in bm_.edges if len(e.link_faces) == 1]
        if not left_e:
            break
        par = {}

        def fnd2(x):
            while par.setdefault(x, x) != x:
                par[x] = par[par[x]]
                x = par[x]
            return x
        for e in left_e:
            a_, b_ = fnd2(e.verts[0]), fnd2(e.verts[1])
            if a_ != b_:
                par[a_] = b_
        grp = {}
        for e in left_e:
            grp.setdefault(fnd2(e.verts[0]), []).append(e)
        for es in grp.values():
            if len(es) <= 12:
                for fn in (lambda: bmesh.ops.contextual_create(bm_, geom=es), lambda: bmesh.ops.triangle_fill(bm_, edges=es, use_beauty=True)):
                    try:
                        n0_ = len(bm_.faces)
                        fn()
                        if len(bm_.faces) > n0_:
                            break
                    except Exception:
                        pass
    for f in bm_.faces:
        if f.material_index >= len(me.materials):
            f.material_index = skin_slot
    bmesh.ops.recalc_face_normals(bm_, faces=bm_.faces)
    for f in bm_.faces:
        f.smooth = True
    left = sum(1 for e in bm_.edges if len(e.link_faces) == 1)
    bm_.to_mesh(me)
    bm_.free()
    me.update()
    assert [kb.name for kb in me.shape_keys.key_blocks] == key_names, "shape keys lost"
    return {"metal_components": len(comps), "flattened_bands": flat_info, "neck_band": neck_info, "faces_deleted_and_closed": len(delete_faces), "holes_filled": filled, "boundary_edges_left": left}


REP["steps"]["strip_jewelry"] = strip_jewelry()
log("strip jewelry", {k: v for k, v in REP["steps"]["strip_jewelry"].items() if k != "components"})

n = len(me.vertices)
V = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", V)
V = V.reshape(-1, 3).astype(float)
tmpl_slot = [i for i, m in enumerate(me.materials) if m and m.name == "BASE_template_skin"][0]
face_slot = np.array([p.material_index for p in me.polygons])
only_t = np.ones(n, bool)
touched = np.zeros(n, bool)
for p in me.polygons:
    for vi in p.vertices:
        if p.material_index == tmpl_slot:
            touched[vi] = True
        else:
            only_t[vi] = False
T = touched & only_t                                              # vertices that belong ONLY to template-material faces
log("template-only vertices", int(T.sum()))

# ------------------------------------------------------------------------------------------------ 1. silhouette fit
prof = json.load(open(SPEC["blueprint_profile"]))
FR = {int(k): v for k, v in prof["front"].items()}
SD = {int(k): v for k, v in prof["side"].items()}
zs_mm = sorted(FR)


def leg_edges(z):
    xs = FR[z]
    rs = [r for r in xs if abs((r[0] + r[1]) / 2) > 0.06 and abs(r[1] - r[0]) > 0.04]
    left = [r for r in rs if r[0] > 0]
    right = [r for r in rs if r[1] < 0]
    if not left or not right:
        return None
    return left[0][0], left[0][1], right[0][0], right[0][1]       # inner, outer of the +x leg;   inner, outer of the -x leg (negative values)


def central_hw(z):
    for a_, b_ in FR[z]:
        if a_ < 0 < b_:
            return min(-a_, b_)
    return None


def side_edges(z):
    rs = [r for r in SD[z] if r[0] < 0.2]
    if not rs:
        return None
    first = rs[0]
    return first[0], (max(r[1] for r in rs) if z >= 1000 else first[1])


Z0, Z1 = SPEC["fit"]["z_min"], SPEC["fit"]["z_max"]
rows = []
for zmm in zs_mm:
    zc = zmm / 1000.0
    if not (Z0 <= zc <= Z1):
        continue
    sel = T & (np.abs(V[:, 2] - zc) < 0.012) & (np.abs(V[:, 0]) < 0.27) & (V[:, 1] < 0.2)
    if sel.sum() < 12:
        continue
    cur = {"z": zc}
    sx = V[sel]
    cur["yf_c"], cur["yb_c"] = float(sx[:, 1].min()), float(sx[:, 1].max())
    pos, neg = sx[sx[:, 0] > 0.0], sx[sx[:, 0] < 0.0]
    cur["inner_c"], cur["outer_c"] = float(pos[:, 0].min()), float(pos[:, 0].max())
    cur["hw_c"] = float(np.abs(sx[:, 0]).max())
    # tgt
    le = leg_edges(zmm) if zc <= SPEC["fit"]["leg_split_z"] else None
    cur["leg"] = None if le is None else {"in_t": le[0], "out_t": le[1]}
    hw = central_hw(zmm) if zc >= SPEC["fit"]["leg_split_z"] - 0.03 and zc <= SPEC["fit"]["x_top_z"] else None
    cur["hw_t"] = hw
    se = side_edges(zmm)
    cur["yf_t"] = se[0] if se else None
    skip = SPEC["fit"].get("back_skip", [9, 9])
    cur["yb_t"] = se[1] if (se and zc <= SPEC["fit"]["back_max_z"] and not (skip[0] < zc < skip[1])) else None
    rows.append(cur)
zg = np.array([r["z"] for r in rows])


def series(key, sub=None):
    out = []
    for r in rows:
        v = r[key] if sub is None else (r[key][sub] if r[key] else None)
        out.append(np.nan if v is None else v)
    return np.array(out, float)


def interp_smooth(vals, sigma=0.04):
    """fill gaps linearly, then gaussian-smooth along z."""
    ok = ~np.isnan(vals)
    if ok.sum() < 2:
        return None
    f = np.interp(zg, zg[ok], vals[ok])
    k = np.exp(-0.5 * ((zg[:, None] - zg[None, :]) / sigma) ** 2)
    return (k @ f) / k.sum(1)


# per-z affine maps (current -> target) as scale/offset
in_t = series("leg", "in_t")
out_t = series("leg", "out_t")
inner_c = np.array([r["inner_c"] for r in rows])
outer_c = np.array([r["outer_c"] for r in rows])
sx_leg = np.full(len(rows), np.nan)
bx_leg = np.full(len(rows), np.nan)
good = ~np.isnan(in_t)
sx_leg[good] = (out_t[good] - in_t[good]) / (outer_c[good] - inner_c[good])
bx_leg[good] = in_t[good] - sx_leg[good] * inner_c[good]
sx_leg_s, bx_leg_s = interp_smooth(sx_leg, 0.03), interp_smooth(bx_leg, 0.03)
hw_t = series("hw_t")
hw_c = np.array([r["hw_c"] for r in rows])
sx_t = np.full(len(rows), np.nan)
okh = ~np.isnan(hw_t)
sx_t[okh] = hw_t[okh] / hw_c[okh]
sx_t_s = interp_smooth(sx_t, 0.04)
yf_t, yb_t = series("yf_t"), series("yb_t")
yf_c, yb_c = np.array([r["yf_c"] for r in rows]), np.array([r["yb_c"] for r in rows])
dyf = interp_smooth(yf_t - yf_c, 0.03)                                   # how far the front must move (negative = forward)
dyb = interp_smooth(yb_t - yb_c, 0.03)
clampx = SPEC["fit"]["scale_clamp"]
if sx_leg_s is not None:
    sx_leg_s = np.clip(sx_leg_s, *clampx)
sx_t_s = np.clip(sx_t_s, *clampx)
REP["steps"]["profile_targets"] = {"z_m": [round(float(z), 3) for z in zg], "leg_scale": None if sx_leg_s is None else [round(float(v), 3) for v in sx_leg_s], "torso_scale": [round(float(v), 3) for v in sx_t_s],
                                   "front_shift_mm": [round(float(v * 1000), 1) for v in dyf], "back_shift_mm": [round(float(v * 1000), 1) for v in dyb]}

W = SPEC["fit"]
zv = V[:, 2]
w_z = smooth01((zv - W["ramp_bottom"][0]) / (W["ramp_bottom"][1] - W["ramp_bottom"][0])) * smooth01((W["ramp_top"][1] - zv) / (W["ramp_top"][1] - W["ramp_top"][0]))
w_x = smooth01((0.30 - np.abs(V[:, 0])) / 0.06)                             # keep clear of the arm joins
w = T * w_z * w_x
new = V.copy()
leg_s = np.interp(zv, zg, sx_leg_s) if sx_leg_s is not None else np.ones(n)
leg_b = np.interp(zv, zg, bx_leg_s) if bx_leg_s is not None else np.zeros(n)
tor_s = np.interp(zv, zg, sx_t_s)
side = np.sign(V[:, 0])
x_leg = np.where(side > 0, leg_s * V[:, 0] + leg_b, -(leg_s * (-V[:, 0]) + leg_b))   # mirror for the -x leg (profile is symmetric by construction of the template)
x_tor = V[:, 0] * tor_s
mix = smooth01((zv - W["leg_split_z"]) / W["leg_blend"])                            # 0 = legs, 1 = pelvis/torso
x_new = (1 - mix) * x_leg + mix * x_tor
new[:, 0] = V[:, 0] + (x_new - V[:, 0]) * w
yfs, ybs = np.interp(zv, zg, dyf), np.interp(zv, zg, dyb)
yfc, ybc = np.interp(zv, zg, yf_c), np.interp(zv, zg, yb_c)
frac = np.clip((ybc - V[:, 1]) / np.maximum(ybc - yfc, 1e-4), 0.0, 1.0)             # 1 = at the current front surface, 0 = at the current back
use_back = (zv <= W["back_max_z"]) & ~((zv > W.get("back_skip", [9, 9])[0]) & (zv < W.get("back_skip", [9, 9])[1]))
dy = frac * yfs + (1 - frac) * np.where(use_back, ybs, 0.0)
new[:, 1] = V[:, 1] + dy * w
disp = new - V
mx = float(np.abs(disp).max())
disp = np.clip(disp, -W["max_shift_m"], W["max_shift_m"])

# smooth the displacement field over the template surface (keeps the anatomy, drops the profile quantisation)
adj = [set() for _ in range(n)]
for p in me.polygons:
    vs = list(p.vertices)
    for a_ in range(len(vs)):
        adj[vs[a_]].add(vs[(a_ + 1) % len(vs)])
        adj[vs[(a_ + 1) % len(vs)]].add(vs[a_])
Tn = [[j for j in adj[i] if T[j]] for i in range(n)]
for _ in range(W["field_smooth_iters"]):
    nd = disp.copy()
    for i in np.nonzero(T)[0]:
        if Tn[i]:
            nd[i] = 0.4 * disp[i] + 0.6 * disp[Tn[i]].mean(0)
    disp = nd
move_all(disp)
REP["steps"]["silhouette_fit"] = {"verts_moved": int((np.linalg.norm(disp, axis=1) > 1e-4).sum()), "max_shift_mm": round(float(np.linalg.norm(disp, axis=1).max() * 1000), 1), "unclamped_max_mm": round(mx * 1000, 1)}
log("silhouette fit", REP["steps"]["silhouette_fit"])

# shoulder / trapezius / deltoid mass: lift the template shoulder top toward the approved plate's outer width (outline of everything at that height, arms included), template vertices only
sf = SPEC.get("shoulder_fit")
if sf:
    V3 = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", V3)
    V3 = V3.reshape(-1, 3).astype(float)
    zb, df = [], []
    for zmm in zs_mm:
        zc = zmm / 1000.0
        if not (sf["z0"] <= zc <= sf["z1"]):
            continue
        rr = [r for r in FR[zmm] if r[0] < 0 < r[1]]
        if not rr:
            continue
        bp_out = min(-rr[0][0], rr[0][1])
        band = (np.abs(V3[:, 2] - zc) < 0.012) & (V3[:, 1] < 0.2)
        cur_out = float(np.abs(V3[band, 0]).max())
        zb.append(zc)
        df.append(bp_out - cur_out)
    zb, df = np.array(zb), np.array(df)
    ds = np.convolve(np.pad(df, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    dz = np.interp(V3[:, 2], zb, ds)
    wz_ = smooth01((V3[:, 2] - sf["ramp_up"][0]) / (sf["ramp_up"][1] - sf["ramp_up"][0])) * smooth01((sf["ramp_down"][1] - V3[:, 2]) / (sf["ramp_down"][1] - sf["ramp_down"][0]))
    wx_ = smooth01((np.abs(V3[:, 0]) - sf["x_in"]) / (sf["x_full"] - sf["x_in"]))
    dd = np.zeros((n, 3))
    dd[:, 0] = np.sign(V3[:, 0]) * np.clip(dz, 0.0, sf["max_m"]) * wz_ * wx_ * T
    for _ in range(8):
        nd = dd.copy()
        for i in np.nonzero(T)[0]:
            if Tn[i]:
                nd[i] = 0.4 * dd[i] + 0.6 * dd[Tn[i]].mean(0)
        dd = nd
    move_all(dd)
    REP["steps"]["shoulder_fit"] = {"z": [round(float(z), 3) for z in zb], "outline_gap_mm": [round(float(v * 1000), 1) for v in df], "max_shift_mm": round(float(np.linalg.norm(dd, axis=1).max() * 1000), 1)}
    log("shoulder fit", REP["steps"]["shoulder_fit"]["max_shift_mm"])

# ------------------------------------------------------------------------------------------------ 2. clean zones (Lord Z head mesh only)
V2 = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", V2)
V2 = V2.reshape(-1, 3).astype(float)
lap = np.array([V2[list(adj[i])].mean(0) if adj[i] else V2[i] for i in range(n)])
rough0 = np.linalg.norm(V2 - lap, axis=1)
zones = SPEC["clean_zones"]
rep_zones = {}
for zn in zones:
    lo, hi = np.array(zn["box_min"]), np.array(zn["box_max"])
    inside = np.all((V2 >= lo) & (V2 <= hi), axis=1) & (~T if not zn.get("include_template") else True)
    # roughness driven: only vertices rougher than the threshold, grown by rings, are smoothed
    core = inside & (rough0 > zn["rough_m"])
    mask = core.copy()
    for _ in range(zn["grow"]):
        nxt = mask.copy()
        for i in np.nonzero(mask)[0]:
            for j in adj[i]:
                if inside[j]:
                    nxt[j] = True
        mask = nxt
    before = V2.copy()
    cur = V2.copy()
    for it in range(zn["iterations"]):
        for lam in (0.5, -0.53):
            avg = np.array([cur[list(adj[i])].mean(0) if adj[i] else cur[i] for i in range(n)])
            cur = np.where(mask[:, None], cur + lam * (avg - cur), cur)
    moved = cur - before
    move_all(moved)
    V2 = cur
    rep_zones[zn["name"]] = {"rough_core_verts": int(core.sum()), "smoothed_verts": int(mask.sum()), "max_move_mm": round(float(np.linalg.norm(moved, axis=1).max() * 1000), 2)}
REP["steps"]["clean_zones"] = rep_zones
log("clean zones", rep_zones)

# ------------------------------------------------------------------------------------------------ 2b. despike: ridges left by the zipped/flattened seams (edges folded by more than the threshold) are relaxed locally
dsp = SPEC.get("despike")
if dsp:
    rep_d = {}
    for zn in dsp["zones"]:
        lo, hi = np.array(zn["box_min"]), np.array(zn["box_max"])
        tot_moved = 0.0
        for it in range(zn["iterations"]):
            bmd = bmesh.new()
            bmd.from_mesh(me)
            bmd.normal_update()
            bmd.verts.ensure_lookup_table()
            bad_v = set()
            for e in bmd.edges:
                if len(e.link_faces) != 2:
                    continue
                mid = (np.array(e.verts[0].co) + np.array(e.verts[1].co)) / 2
                if not (np.all(mid >= lo) and np.all(mid <= hi)):
                    continue
                f1, f2 = e.link_faces
                if math.degrees(f1.normal.angle(f2.normal)) > zn["angle_deg"]:
                    bad_v.add(e.verts[0].index)
                    bad_v.add(e.verts[1].index)
            if not bad_v:
                bmd.free()
                break
            grow = set(bad_v)
            for i in bad_v:
                for e in bmd.verts[i].link_edges:
                    grow.add(e.other_vert(bmd.verts[i]).index)
            bmd.free()
            Vc = np.empty(n * 3, np.float32)
            me.vertices.foreach_get("co", Vc)
            Vc = Vc.reshape(-1, 3).astype(float)
            delta = np.zeros((n, 3))
            for i in grow:
                if adj[i]:
                    delta[i] = 0.5 * (Vc[list(adj[i])].mean(0) - Vc[i])
            tot_moved = max(tot_moved, float(np.linalg.norm(delta, axis=1).max()))
            move_all(delta)
        rep_d[zn["name"]] = {"iterations_run": it + 1, "last_spike_vertices": len(bad_v), "max_step_mm": round(tot_moved * 1000, 2)}
    REP["steps"]["despike"] = rep_d
    log("despike", rep_d)

# ------------------------------------------------------------------------------------------------ 3. clean skin
skin = bpy.data.materials.new("BASE_skin_lavender")
skin.use_nodes = True
bsdf = skin.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (*SPEC["skin_linear"], 1.0)
bsdf.inputs["Roughness"].default_value = 0.62
skin.diffuse_color = (*SPEC["skin_linear"], 1.0)
legacy_imgs = sorted({nd.image.name: nd.image.size[:] for m in me.materials if m and m.use_nodes for nd in m.node_tree.nodes if nd.type == "TEX_IMAGE" and nd.image}.items())

# eyes: crop the eye UV islands out of the legacy base-colour atlas into a NEW small image (no clothing texels can be in it: the eye UV islands are the only pixels kept)
eye_src = bpy.data.materials["LB_Beeruz_Body"]
atlas = [nd.image for nd in eye_src.node_tree.nodes if nd.type == "TEX_IMAGE" and "basecolor" in nd.image.name][0]
W_, H_ = atlas.size
buf = np.empty(W_ * H_ * 4, np.float32)
atlas.pixels.foreach_get(buf)
buf = buf.reshape(H_, W_, 4)
eyes = [bpy.data.objects["LeftEye"], bpy.data.objects["RightEye"]]
umin = np.array([9, 9.0])
umax = np.array([-9, -9.0])
for e in eyes:
    uv = np.array([[l.uv[0], l.uv[1]] for l in e.data.uv_layers.active.data])
    umin, umax = np.minimum(umin, uv.min(0)), np.maximum(umax, uv.max(0))
x0, x1 = int(math.floor(umin[0] * W_)), int(math.ceil(umax[0] * W_))
y0, y1 = int(math.floor(umin[1] * H_)), int(math.ceil(umax[1] * H_))
new_img = bpy.data.images.new("BASE_eye_color", width=W_, height=H_, alpha=False)
fill = np.zeros((H_, W_, 4), np.float32)
fill[..., :3] = SPEC["skin_linear"]
fill[..., 3] = 1.0
fill[y0:y1, x0:x1] = buf[y0:y1, x0:x1]
new_img.pixels.foreach_set(fill.ravel())
new_img.pack()
eye_mat = bpy.data.materials.new("BASE_eye")
eye_mat.use_nodes = True
tn = eye_mat.node_tree.nodes.new("ShaderNodeTexImage")
tn.image = new_img
eye_mat.node_tree.links.new(tn.outputs["Color"], eye_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
eye_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.25
for e in eyes:
    e.data.materials.clear()
    e.data.materials.append(eye_mat)
REP["steps"]["eye_crop"] = {"pixels": [x0, y0, x1, y1], "uv_island_min": [round(float(v), 3) for v in umin], "uv_island_max": [round(float(v), 3) for v in umax]}

# body: one skin slot for every face
me.materials.clear()
me.materials.append(skin)
for p in me.polygons:
    p.material_index = 0
for g in list(bpy.data.materials):
    if g.name not in (skin.name, eye_mat.name, "LB_Beeruz_Teeth", "LB_Beeruz_Tongue"):
        bpy.data.materials.remove(g)
for im in list(bpy.data.images):
    if im.name != new_img.name and im.users == 0:
        bpy.data.images.remove(im)
REP["steps"]["clean_skin"] = {"legacy_images_dropped": [f"{k} {v}" for k, v in legacy_imgs], "body_materials": [m.name for m in me.materials], "images_left": [i.name for i in bpy.data.images]}

# ------------------------------------------------------------------------------------------------ 3b. weights: blend across the former joins, cap at 4 influences
ws_spec = SPEC.get("weight_smooth")
if ws_spec:
    gcount = len(body.vertex_groups)
    Wm = np.zeros((n, gcount), np.float64)
    for v in me.vertices:
        for g in v.groups:
            Wm[v.index, g.group] = g.weight
    Vw = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", Vw)
    Vw = Vw.reshape(-1, 3).astype(float)
    adjl = [sorted(adj[i]) for i in range(n)]
    rep_w = {}
    for zn in ws_spec["zones"]:
        lo, hi = np.array(zn["box_min"]), np.array(zn["box_max"])
        m = np.all((Vw >= lo) & (Vw <= hi), axis=1)
        idx = np.nonzero(m)[0]
        before = Wm[idx].copy()
        for _ in range(zn["iterations"]):
            new = Wm.copy()
            for i in idx:
                if adjl[i]:
                    new[i] = (1 - zn["alpha"]) * Wm[i] + zn["alpha"] * Wm[adjl[i]].mean(0)
            Wm = new
        rep_w[zn["name"]] = {"vertices": int(len(idx)), "max_weight_change": round(float(np.abs(Wm[idx] - before).max()), 3)}
    # cap at 4 influences (the Unity/VRChat skinning limit) and renormalise
    capped = 0
    for i in range(n):
        nz = np.nonzero(Wm[i] > 1e-5)[0]
        if len(nz) > 4:
            keep_ = nz[np.argsort(-Wm[i, nz])[:4]]
            row = np.zeros(gcount)
            row[keep_] = Wm[i, keep_]
            Wm[i] = row
            capped += 1
        tot_ = Wm[i].sum()
        if tot_ > 0:
            Wm[i] /= tot_
        Wm[i][Wm[i] < 1e-5] = 0.0
    for vg in body.vertex_groups:
        vg.remove(list(range(n)))
    for i in range(n):
        for gi in np.nonzero(Wm[i] > 0)[0]:
            body.vertex_groups[int(gi)].add([i], float(Wm[i, gi]), "REPLACE")
    REP["steps"]["weight_smooth"] = {"zones": rep_w, "vertices_capped_to_4_influences": capped}
    log("weights", REP["steps"]["weight_smooth"])

# ------------------------------------------------------------------------------------------------ 4. temporary shorts (a SEPARATE object, outside the body authority)
sh = SPEC["shorts"]
from mathutils.kdtree import KDTree
me.calc_normals() if hasattr(me, "calc_normals") else None
fsel = [p_ for p_ in me.polygons if all(T[v] for v in p_.vertices) and sh["z0"] <= p_.center.z <= sh["z1"] and abs(p_.center.x) < 0.3]
vmap, sv, sf_ = {}, [], []
for p_ in fsel:
    ids = []
    for v in p_.vertices:
        if v not in vmap:
            vmap[v] = len(sv)
            nrm_ = me.vertices[v].normal
            sv.append(tuple(np.array(me.vertices[v].co) + np.array(nrm_) * sh["offset_m"]))
        ids.append(vmap[v])
    sf_.append(ids)
sme = bpy.data.meshes.new("TEMP_Shorts")
sme.from_pydata(sv, [], sf_)
sme.update()
sob = bpy.data.objects.new("TEMP_Shorts", sme)
bpy.context.scene.collection.objects.link(sob)
mat_s = bpy.data.materials.new("TEMP_shorts_black")
mat_s.use_nodes = True
mat_s.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*sh["linear_rgb"], 1.0)
mat_s.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
mat_s.diffuse_color = (*sh["linear_rgb"], 1.0)
sme.materials.append(mat_s)
for p_ in sme.polygons:
    p_.use_smooth = True
bpy.context.view_layer.objects.active = sob
sob.select_set(True)
md_ = sob.modifiers.new("Solidify", "SOLIDIFY")
md_.thickness = sh["thickness_m"]
md_.offset = 1.0
md_.use_even_offset = True
bpy.ops.object.modifier_apply(modifier="Solidify")
kd = KDTree(n)
for i in range(n):
    kd.insert(me.vertices[i].co, i)
kd.balance()
gname = {g.index: g.name for g in body.vertex_groups}
for g in body.vertex_groups:
    sob.vertex_groups.new(name=g.name)
for v in sme.vertices:
    co_, idx_, d_ = kd.find(v.co)
    tot = 0.0
    for g in me.vertices[idx_].groups:
        sob.vertex_groups[gname[g.group]].add([v.index], g.weight, "REPLACE")
amod = sob.modifiers.new("Armature", "ARMATURE")
amod.object = bpy.data.objects["Beeruz_Armature"]
sob["af_role"] = "TEMPORARY review shorts: NOT part of BASE-v1, not approved, not body authority; removed before any body hash is frozen"
REP["steps"]["temp_shorts"] = {"faces_selected": len(fsel), "verts_after_solidify": len(sme.vertices), "offset_mm": sh["offset_m"] * 1000, "thickness_mm": sh["thickness_m"] * 1000, "material": mat_s.name}
log("shorts", REP["steps"]["temp_shorts"])
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_refine')
json.dump(REP, open(SPEC["out"] + ".report.json", "w"), indent=1, default=str)
print("REFINE_STAGE_SAVED")
