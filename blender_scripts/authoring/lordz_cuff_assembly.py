"""SINGLE BLENDER WRITER: assemble each Lord Z cuff from its design card as SEPARATE OWNED OBJECTS (geometry-only prototype).

    blender -b <base rigged.blend> --python blender_scripts/authoring/lordz_cuff_assembly.py -- <spec.json> <out.blend>

spec: {"card": avatar-projects/lord-z/designs/cuff.json, "measure_prefix": <prefix of lordz_cuff_source_measure npz files>, "remove_objects": [...], "knobs": {...}}

Per side (left and right measured and built separately, nothing mirrored), four owned objects, none painted:
  Garment_Cuff_<Side>        the HIDDEN BASE BAND: skin envelope of the approved arm + clearance, + wall, rounded end edges.  The radial / ring-field method is used here and nowhere else; the band carries no relief.
  Trim_Cuff_<Side>_Rings     every measured bead ring and every edge rim of the Meshy sheet as a separate closed swept-profile solid on the band: station, width and per-azimuth height from the source, gold trim as GEOMETRY.
  Ornament_Cuff_<Side>_Gems  PLACEHOLDER gems (the source sheet holds no gem, bezel, side gem or clasp): three emblem positions, raised diamond bezel, faceted gem, two side bead gems, conformed to the band.
  Garment_Wrap_<Side>        the required pale wrap: a separate thin layer on the skin distal of the band.
Weights are RIGID LowerArm (the refused smooth LowerArm-to-Hand ramp is not used).  Materials are flat placeholder colours (candidate04 appearance is PENDING).  The body, hands, wrists and armature are not touched; the legacy cuff objects are removed from this NEW file only.  Writes <out>.report.json and <out>.owned.json (the objects this build owns)."""
import json
import math
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
OUT = sys.argv[sys.argv.index("--") + 2]
CARD = json.load(open(SPEC["card"]))
KN = {"K": 72, "row_mm": 2.0, "inner_stride": 3, "ring_profile_pts": 6, "wall_mm": CARD["silhouette"]["wall_mm"], "clearance_mm": CARD["silhouette"]["clearance_mm"], "rim_segments": 4, "rim_bulge": 0.9,
      "wrap_len_mm": 48.0, "wrap_thick_mm": 1.4, "wrap_clear_mm": 0.4, "ring_floor_mm": 0.6, "ring_cap_mm": 2.5, "gem_bezel_a_mm": 9.0, "gem_bezel_b_mm": 16.0, "gem_frame_mm": 1.4, "gem_bezel_h_mm": 1.8, "gem_h_mm": 3.2, "side_gem_r_mm": 2.4}
KN.update(SPEC.get("knobs", {}))
body = bpy.data.objects["Beeruz_Body"]
arm = bpy.data.objects["Beeruz_Armature"]
report = {"knobs": KN, "sides": {}}
owned = {"objects": []}
TRIS = {}


def log(*a):
    print("[cuff-asm]", *a, flush=True)


def gauss1(a, sigma, axis, wrap):
    if sigma <= 1e-6:
        return a
    r = max(1, int(math.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    a = np.moveaxis(a, axis, 0)
    pad = np.concatenate([a[-r:], a, a[:r]], 0) if wrap else np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], 0)
    out = np.zeros_like(a, dtype=float)
    for o, w in enumerate(k):
        out += w * pad[o:o + a.shape[0]]
    return np.moveaxis(out, 0, axis)


def gauss2(a, si, sj):
    return gauss1(gauss1(a, si, 0, True), sj, 1, False)


def max_filter(a, ri, rj):
    out = a.copy()
    for di in range(-ri, ri + 1):
        for dj in range(-rj, rj + 1):
            sh = np.roll(a, di, 0)
            if dj > 0:
                sh = np.concatenate([np.repeat(sh[:, :1], dj, 1), sh[:, :-dj]], 1)
            elif dj < 0:
                sh = np.concatenate([sh[:, -dj:], np.repeat(sh[:, -1:], -dj, 1)], 1)
            out = np.maximum(out, sh)
    return out


def body_bvh_filtered(axis, centre):
    """skin faces the sleeve is worn on: those that look AWAY from the axis line (thin legacy sheets and inward leftovers are not skin)"""
    me = body.data
    me.calc_loop_triangles()
    mw = body.matrix_world
    V = np.array([tuple(mw @ v.co) for v in me.vertices])
    keep = []
    for t in me.loop_triangles:
        pa, pb, pc = (V[k] for k in t.vertices)
        c3 = (pa + pb + pc) / 3
        n3 = np.cross(pb - pa, pc - pa)
        ref = centre + axis * float((c3 - centre) @ axis)
        if float((c3 - ref) @ n3) > 0.0:
            keep.append(tuple(t.vertices))
    return BVHTree.FromPolygons([Vector(tuple(v)) for v in V], keep)


def last_hit(bvh, origin, direction, rmax):
    cur, hit, org = Vector(origin), None, Vector(origin)
    for _ in range(10):
        loc, nor, idx, dist = bvh.ray_cast(cur, direction, rmax - (cur - org).length)
        if loc is None:
            break
        hit = loc.copy()
        cur = loc + direction * 1e-5
    return hit


def new_object(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for p in me.polygons:
        p.use_smooth = True
    return ob


def orient_outward(bm):
    bm.faces.ensure_lookup_table()
    vol = sum(f.calc_area() * f.normal.dot(f.calc_center_median()) for f in bm.faces) / 3.0
    if vol < 0:
        for f in bm.faces:
            f.normal_flip()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])


def torus_grid(P, bm, mat_idx=0):
    """P (K, M, 3): a closed periodic grid (K around, M cross-section loop) -> quads"""
    K_, M_ = P.shape[:2]
    verts = [[bm.verts.new(tuple(P[i, c])) for c in range(M_)] for i in range(K_)]
    fs = []
    for i in range(K_):
        i2 = (i + 1) % K_
        for c in range(M_):
            c2 = (c + 1) % M_
            f = bm.faces.new((verts[i][c], verts[i2][c], verts[i2][c2], verts[i][c2]))
            f.material_index = mat_idx
            fs.append(f)
    return fs


def weights_rigid(ob, side, axis, c_dist, ts_prof, wu_prof):
    """RIGID LowerArm: the one exception is the elbow-side end, where the vertex takes the approved body's own UpperArm share at its axial station (0 over the first ~70 mm, rising to ~0.35 at the proximal end), so the end follows the skin through elbow flexion and twist.  No LowerArm-to-Hand ramp exists anywhere."""
    lower = ob.vertex_groups.new(name=f"{side}LowerArm")
    upper = ob.vertex_groups.new(name=f"{side}UpperArm")
    for v in ob.data.vertices:
        t = float((np.array(tuple(ob.matrix_world @ v.co)) - c_dist) @ axis)
        wu = float(np.interp(t, ts_prof, wu_prof))
        lower.add([v.index], 1.0 - wu, "REPLACE")
        if wu > 0.002:
            upper.add([v.index], wu, "REPLACE")
    mod = ob.modifiers.new("Armature", "ARMATURE")
    mod.object = arm
    ob.parent = arm
    ob.matrix_parent_inverse = body.matrix_parent_inverse.copy() if body.parent == arm else arm.matrix_world.inverted()


def mat(name, rgb, metal=0.0, rough=0.5, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1.0)
        b.inputs["Emission Strength"].default_value = 0.6
    return m


for side in ("Left", "Right"):
    sc = CARD["per_side"][side]
    z = np.load(f"{SPEC['measure_prefix']}-{side}.npz")
    axis, c_dist, u0, u1 = z["axis"], z["c_dist"], z["u0"], z["u1"]
    cs_src, ts_src = z["centres"], z["ts"]
    K = int(KN["K"])
    phis = (np.arange(K) + 0.5) * 2 * math.pi / K
    dirs = np.cos(phis)[:, None] * u0[None, :] + np.sin(phis)[:, None] * u1[None, :]               # (K, 3)
    band_a, band_b = sc["band_mm"][0] / 1000, sc["band_mm"][1] / 1000
    if KN.get("band_b_mm"):
        band_b = float(KN["band_b_mm"]) / 1000
    wrap_len = KN["wrap_len_mm"] / 1000
    t_lo, t_hi = band_a - wrap_len - 0.004, band_b
    fit_bvh = body_bvh_filtered(axis, 0.5 * (c_dist + z["c_prox"]))
    # ---- the arm's own centreline and skin envelope per station (rays from the arm centre; five rays per cell; dilated by one cell: the approved skin carries spikes narrower than a cell)
    row = KN["row_mm"] / 1000
    ts = np.arange(t_lo, t_hi + 1e-9, row)
    Nr = len(ts)
    centres = np.array([np.interp(t, ts_src, cs_src[:, k]) for t in ts for k in range(3)]).reshape(Nr, 3)
    for it_ in range(3):                                                    # re-centre on the arm: the centroid of the skin hits
        for j, t in enumerate(ts):
            hits = []
            for ph in np.linspace(0, 2 * math.pi, 36, endpoint=False):
                d = Vector(math.cos(ph) * u0 + math.sin(ph) * u1)
                h = last_hit(fit_bvh, Vector(centres[j]), d, 0.12)
                if h is not None:
                    hits.append(np.array(tuple(h)))
            if hits:
                m_ = np.mean(hits, axis=0)
                centres[j] = centres[j] + ((m_ - centres[j]) - axis * float((m_ - centres[j]) @ axis))
        centres[:, 0] = gauss1(centres[:, 0], 2.0, 0, False)
        centres[:, 1] = gauss1(centres[:, 1], 2.0, 0, False)
        centres[:, 2] = gauss1(centres[:, 2], 2.0, 0, False)
    half_phi = 0.5 * 2 * math.pi / K
    half_t = 0.5 * row
    Rs = np.zeros((K, Nr))
    for j in range(Nr):
        for i in range(K):
            best = 0.0
            for dpi, dtj in ((0, 0), (half_phi, 0), (-half_phi, 0), (0, half_t), (0, -half_t)):
                ph_ = phis[i] + dpi
                d = Vector(math.cos(ph_) * u0 + math.sin(ph_) * u1)
                org = Vector(centres[j] + axis * dtj)
                h = last_hit(fit_bvh, org, d, 0.12)
                if h is not None:
                    best = max(best, (h - org).length)
            Rs[i, j] = best
    Rs = max_filter(Rs, 1, 1)
    Rs = gauss2(Rs, 0.8, 0.8)

    # the approved body's UpperArm share along the forearm (face weights under the skin hits, ring average, smoothed): used only at the elbow-side end
    gnames = {g_.index: g_.name for g_ in body.vertex_groups}
    me_b = body.data
    me_b.calc_loop_triangles()
    tri_list = [tuple(t_.vertices) for t_ in me_b.loop_triangles]
    full_bvh = BVHTree.FromPolygons([body.matrix_world @ v_.co for v_ in me_b.vertices], tri_list)
    wu_prof = np.zeros(Nr)
    for j in range(Nr):
        vals = []
        for ph in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            d = Vector(math.cos(ph) * u0 + math.sin(ph) * u1)
            cur, last = Vector(centres[j]), None
            for _ in range(6):
                hh = full_bvh.ray_cast(cur, d, 0.12)
                if hh[0] is None:
                    break
                last = hh
                cur = hh[0] + d * 1e-5
            if last is not None:
                vals.append(sum(g_.weight for k_ in tri_list[last[2]] for g_ in me_b.vertices[k_].groups if gnames[g_.group] == f"{side}UpperArm") / 3.0)
        wu_prof[j] = float(np.mean(vals)) if vals else 0.0
    wu_prof = np.clip(gauss1(wu_prof, 3.0, 0, False), 0.0, 0.6)

    def P_at(r_arr, jf, i_idx):
        """position at fractional row jf for column i_idx with radius array r_arr (K, Nr)"""
        j0 = int(np.clip(math.floor(jf), 0, Nr - 2))
        w = jf - j0
        rr = r_arr[i_idx, j0] * (1 - w) + r_arr[i_idx, j0 + 1] * w
        c = centres[j0] * (1 - w) + centres[j0 + 1] * w
        return c + dirs[i_idx] * rr

    def row_of(t):
        return (t - ts[0]) / row
    clear, wall = KN["clearance_mm"] / 1000, KN["wall_mm"] / 1000
    # ---- 1. BASE BAND (hidden fit): rows over [band_a, band_b]
    rows_b = [j for j in range(Nr) if band_a - 1e-9 <= ts[j] <= band_b + 1e-9]
    jb0, jb1 = rows_b[0], rows_b[-1]
    Nb = len(rows_b)
    r_in = Rs + clear
    r_out = r_in + wall
    Vo = np.stack([[P_at(r_out, j, i) for j in rows_b] for i in range(K)])                 # (K, Nb, 3)
    Vi = np.stack([[P_at(r_in, j, i) for j in rows_b] for i in range(K)])
    J_in = list(range(0, Nb, int(KN["inner_stride"])))
    if J_in[-1] != Nb - 1:
        J_in.append(Nb - 1)
    rs = int(KN["rim_segments"])

    def arc(Po, Pi, e, bulge):
        out = []
        Q = 0.5 * (Po + Pi) + e * bulge * np.linalg.norm(Po - Pi, axis=1, keepdims=True)
        for s in range(1, rs):
            t = s / rs
            out.append((1 - t) ** 2 * Po + 2 * t * (1 - t) * Q + t ** 2 * Pi)
        return out
    e_d = -(Vo[:, 1] - Vo[:, 0])
    e_d /= np.linalg.norm(e_d, axis=1, keepdims=True)
    e_p = Vo[:, -1] - Vo[:, -2]
    e_p /= np.linalg.norm(e_p, axis=1, keepdims=True)
    prox = arc(Vo[:, -1], Vi[:, Nb - 1], e_p, KN["rim_bulge"])
    dist = arc(Vi[:, 0], Vo[:, 0], e_d, KN["rim_bulge"])
    cross = [Vo[:, j] for j in range(Nb)] + prox + [Vi[:, j] for j in reversed(J_in)] + dist
    Pband = np.stack(cross, 1)
    bm = bmesh.new()
    torus_grid(Pband, bm)
    orient_outward(bm)
    band = new_object(f"Garment_Cuff_{side}", bm)
    # ---- 2. RINGS and EDGE RIMS: separate closed swept-profile solids at the measured stations
    R_src, ts_s, phis_s = z["R"], z["ts"], z["phis"]
    dts = float(ts_s[1] - ts_s[0])
    ring_defs = [dict(r, kind="bead ring") for r in sc["measured_rings"]] + [dict(id=f"edge-rim-{e['edge']}", station_mm=e["station_mm"], width_mm=e["width_mm"], height_mm=e["height_mm"], kind="edge rim", source=e["source"]) for e in sc["edge_rims"]]
    if KN.get("band_b_mm"):                      # a shortened band: its proximal edge rim moves to 2.5 mm inside the new end
        ring_defs = [dict(r_, station_mm=KN["band_b_mm"] - 2.5) if r_.get("id") == "edge-rim-proximal" else r_ for r_ in ring_defs]
    seen_st = []
    uniq = []
    ring_defs = [r_ for r_ in ring_defs if r_["station_mm"] / 1000 + r_["width_mm"] / 2000 <= band_b + 1e-6 and r_["station_mm"] / 1000 - r_["width_mm"] / 2000 >= band_a - 1e-4]
    for rd in sorted(ring_defs, key=lambda r: r["station_mm"]):               # an edge rim that coincides with a measured ring of the same side is that ring
        if seen_st and abs(rd["station_mm"] - seen_st[-1]) < 2.0:
            continue
        seen_st.append(rd["station_mm"])
        uniq.append(rd)
    nprof = int(KN["ring_profile_pts"])
    bmr = bmesh.new()
    built_rings = []
    for rd in uniq:
        tc, w = rd["station_mm"] / 1000, rd["width_mm"] / 1000
        jc = (np.abs(ts_s - tc) <= w / 4).nonzero()[0]
        base_j = np.concatenate([((ts_s >= tc + w / 2 + 0.002) & (ts_s <= tc + w / 2 + 0.005)).nonzero()[0], ((ts_s <= tc - w / 2 - 0.002) & (ts_s >= tc - w / 2 - 0.005)).nonzero()[0]])
        if len(jc) and len(base_j):
            Rc = np.where(np.isfinite(R_src), R_src, np.nan)
            top = np.nanmean(Rc[:, jc], axis=1)
            basel = np.nanmean(Rc[:, base_j], axis=1)
            hmeas = np.nan_to_num(top - basel)
        else:
            hmeas = np.full(len(phis_s), rd["height_mm"] / 1000)
        # source azimuth -> this grid's azimuth (same frame: u0, u1 of the measurement)
        hphi = np.interp(phis, phis_s, hmeas, period=2 * math.pi)
        hphi = gauss1(hphi, 2.0, 0, True)
        # per-azimuth variation of the measured ring (its own unevenness) is kept within +-35 % of the ring's measured mean height; the mean is the card's measured height x 1.3 (the profile statistic is taken over the sleeve's low-pass, the solid stands on the band's own surface)
        shape = np.clip(hphi / max(float(np.mean(np.clip(hphi, 1e-5, None))), 1e-5), 0.65, 1.35)
        hphi = np.clip(rd["height_mm"] / 1000 * 1.3 * shape, KN["ring_floor_mm"] / 1000, KN["ring_cap_mm"] / 1000)
        # cross-section: bump from -w/2 to w/2 (cos^2), then the base returning 0.5 mm below the band's outer surface
        s_pts = np.linspace(-w, w, nprof)                                   # cos^2 over 2w has a half-height width of w: the measured (FWHM) width
        prof = np.cos(np.pi * s_pts / (2 * w)) ** 2
        Pring = np.zeros((K, 2 * nprof, 3))
        for i in range(K):
            for q, (s_, p_) in enumerate(zip(s_pts, prof)):
                jf = row_of(tc + s_)
                base_pt = P_at(r_out, jf, i)
                Pring[i, q] = base_pt + dirs[i] * (p_ * hphi[i])
                Pring[i, 2 * nprof - 1 - q] = base_pt - dirs[i] * 0.0005
        mi = bmr  # one bmesh for all rings of this side
        torus_grid(Pring, bmr, 0)
        built_rings.append({"id": rd["id"], "kind": rd["kind"], "station_mm": rd["station_mm"], "width_mm": rd["width_mm"], "height_mm_mean": float(hphi.mean() * 1000), "height_mm_max": float(hphi.max() * 1000), "source": rd.get("source", "measured")})
    bmesh.ops.recalc_face_normals(bmr, faces=bmr.faces[:])        # several disjoint closed tori: each connected piece is oriented outward on its own
    rings_ob = new_object(f"Trim_Cuff_{side}_Rings", bmr)
    # ---- 3. PLACEHOLDER GEMS (the source has none): conformed to the band at three emblem azimuths
    phi_front = math.atan2(float(np.array([0, -1.0, 0]) @ u1), float(np.array([0, -1.0, 0]) @ u0))               # the avatar's front (-y) in the measurement azimuth
    t_gem = 0.5 * (band_a + band_b)
    a_, b_, fr = KN["gem_bezel_a_mm"] / 1000, KN["gem_bezel_b_mm"] / 1000, KN["gem_frame_mm"] / 1000
    rmean = float(r_out[:, [j for j in rows_b if abs(ts[j] - t_gem) < row]].mean())
    bmg = bmesh.new()
    gem_faces = {"gold": [], "gem": []}

    def conform(x, y, zh, phi_c):
        """local (x around, y along, z outward) -> world on the band's outer surface"""
        ph = phi_c + x / rmean
        i_f = (ph / (2 * math.pi) * K - 0.5) % K
        i0 = int(math.floor(i_f)) % K
        i1 = (i0 + 1) % K
        wf = i_f - math.floor(i_f)
        jf = row_of(t_gem + y)
        p0, p1 = P_at(r_out, jf, i0), P_at(r_out, jf, i1)
        pt = p0 * (1 - wf) + p1 * wf
        dd = dirs[i0] * (1 - wf) + dirs[i1] * wf
        dd /= np.linalg.norm(dd)
        return pt + dd * zh

    def add_poly(pts, mat_i):
        vs = [bmg.verts.new(tuple(p)) for p in pts]
        f = bmg.faces.new(vs)
        f.material_index = mat_i
        return f
    for kq in range(3):
        phi_c = phi_front + kq * 2 * math.pi / 3
        # bezel: a rhombus ring (outer a x b, inner (a-fr) x (b-fr*b/a)) with a raised flat top and walls sunk 0.3 mm into the band
        oa, ob_ = (a_, b_), (a_ - fr, b_ - fr * b_ / a_)
        corners = lambda hw, hh: [(0, hh), (hw, 0), (0, -hh), (-hw, 0)]
        def subdiv(poly, n=4):
            out_ = []
            for p0_, p1_ in zip(poly, poly[1:] + poly[:1]):
                for s in range(n):
                    t = s / n
                    out_.append((p0_[0] * (1 - t) + p1_[0] * t, p0_[1] * (1 - t) + p1_[1] * t))
            return out_
        O = subdiv(corners(*oa))
        I = subdiv(corners(*ob_))
        hb = KN["gem_bezel_h_mm"] / 1000
        n = len(O)
        for k in range(n):
            k2 = (k + 1) % n
            # top (outer edge at z=hb*0.7, inner edge at hb), outer wall, inner wall
            add_poly([conform(*O[k], hb * 0.7, phi_c), conform(*O[k2], hb * 0.7, phi_c), conform(*I[k2], hb, phi_c), conform(*I[k], hb, phi_c)], 1)
            add_poly([conform(*O[k], -0.0003, phi_c), conform(*O[k2], -0.0003, phi_c), conform(*O[k2], hb * 0.7, phi_c), conform(*O[k], hb * 0.7, phi_c)], 1)
            add_poly([conform(*I[k2], 0.0, phi_c), conform(*I[k], 0.0, phi_c), conform(*I[k], hb, phi_c), conform(*I[k2], hb, phi_c)], 1)
        # the gem: a faceted kite (8 triangles around an apex) inside the bezel
        Gc = subdiv(corners(*ob_), 1)
        apex = conform(0, 0, KN["gem_h_mm"] / 1000, phi_c)
        mid = [conform(g[0] * 0.55, g[1] * 0.55, KN["gem_h_mm"] / 1000 * 0.78, phi_c) for g in Gc]
        ring_pts = [conform(g[0], g[1], hb * 0.8, phi_c) for g in Gc]
        for k in range(4):
            k2 = (k + 1) % 4
            add_poly([ring_pts[k], ring_pts[k2], mid[k2], mid[k]], 2)
            bmg.faces.new([bmg.verts.new(tuple(mid[k])), bmg.verts.new(tuple(mid[k2])), bmg.verts.new(tuple(apex))]).material_index = 2
        add_poly([conform(*ob_pt, 0.0, phi_c) for ob_pt in corners(*ob_)][::-1], 2)           # the gem's seat
        # side bead gems: small domes either side of the bezel (UV spheres conformed by lifting their vertices)
        for sx in (-1, 1):
            cx = sx * (a_ + 5.2e-3)
            rr = KN["side_gem_r_mm"] / 1000
            ring_n, seg_n = 5, 10
            prev = None
            base_c = conform(cx, 0, 0.0, phi_c)
            rows_s = []
            for ia in range(ring_n + 1):
                el = (math.pi / 2) * ia / ring_n
                rad = rr * math.cos(el)
                zh = rr * math.sin(el) * 1.0 - 0.0004
                rows_s.append([conform(cx + rad * math.cos(2 * math.pi * sg / seg_n), rad * math.sin(2 * math.pi * sg / seg_n), max(zh, -0.0004), phi_c) for sg in range(seg_n)])
            for ia in range(ring_n):
                for sg in range(seg_n):
                    sg2 = (sg + 1) % seg_n
                    if ia == ring_n - 1:
                        bmg.faces.new([bmg.verts.new(tuple(rows_s[ia][sg])), bmg.verts.new(tuple(rows_s[ia][sg2])), bmg.verts.new(tuple(rows_s[ia + 1][0]))]).material_index = 2
                    else:
                        add_poly([rows_s[ia][sg], rows_s[ia][sg2], rows_s[ia + 1][sg2], rows_s[ia + 1][sg]], 2)
    bmesh.ops.remove_doubles(bmg, verts=bmg.verts[:], dist=1e-6)
    bmesh.ops.recalc_face_normals(bmg, faces=bmg.faces[:])
    gems_ob = new_object(f"Ornament_Cuff_{side}_Gems", bmg)
    # ---- 4. PALE WRAP: separate thin layer on the skin distal of the band
    wt, wc = KN["wrap_thick_mm"] / 1000, KN["wrap_clear_mm"] / 1000
    rows_w = [j for j in range(Nr) if ts[j] <= band_a + 1e-9 and ts[j] >= band_a - wrap_len - 1e-9]
    Nw = len(rows_w)
    Wi = np.stack([[P_at(Rs + wc, j, i) for j in rows_w] for i in range(K)])
    Wo = np.stack([[P_at(Rs + wc + wt, j, i) for j in rows_w] for i in range(K)])
    e_dw = -(Wo[:, 1] - Wo[:, 0])
    e_dw /= np.linalg.norm(e_dw, axis=1, keepdims=True)
    e_pw = Wo[:, -1] - Wo[:, -2]
    e_pw /= np.linalg.norm(e_pw, axis=1, keepdims=True)
    prw = arc(Wo[:, -1], Wi[:, -1], e_pw, 0.9)
    dsw = arc(Wi[:, 0], Wo[:, 0], e_dw, 0.9)
    J_w = list(range(0, Nw, 2)) + ([Nw - 1] if (Nw - 1) % 2 else [])
    cross_w = [Wo[:, j] for j in range(Nw)] + prw + [Wi[:, j] for j in reversed(J_w)] + dsw
    bmw = bmesh.new()
    torus_grid(np.stack(cross_w, 1), bmw)
    orient_outward(bmw)
    wrap_ob = new_object(f"Garment_Wrap_{side}", bmw)
    # ---- materials (flat placeholders) and rigid weights
    cloth = mat(f"MAT_Cuff_Cloth_{side}", (0.012, 0.012, 0.016), 0.0, 0.7)
    gold = mat(f"MAT_Cuff_Gold_{side}", (0.80, 0.60, 0.22), 1.0, 0.28)
    gem = mat(f"MAT_Cuff_Gem_{side}", (0.05, 0.75, 0.30), 0.0, 0.15, emit=(0.05, 0.9, 0.3))
    pale = mat(f"MAT_Cuff_Wrap_{side}", (0.78, 0.68, 0.52), 0.0, 0.8)
    band.data.materials.append(cloth)
    rings_ob.data.materials.append(gold)
    gems_ob.data.materials.append(gold)
    gems_ob.data.materials.append(gold)
    gems_ob.data.materials.append(gem)
    for p in gems_ob.data.polygons:
        p.material_index = min(max(p.material_index, 0), 2)
    wrap_ob.data.materials.append(pale)
    band["af_frame_origin"] = [float(x) for x in c_dist + axis * 0.5 * (band_a + band_b)]
    band["af_frame_axis_distal"] = [float(x) for x in -axis]
    for ob in (band, rings_ob, gems_ob, wrap_ob):
        weights_rigid(ob, side, axis, c_dist, ts, wu_prof)
        owned["objects"].append({"object": ob.name, "side": side, "faces": len(ob.data.polygons)})
    report["sides"][side] = {"axis": axis.tolist(), "band_mm": sc["band_mm"], "rows_band": Nb, "columns": K, "rings_built": built_rings, "skin_radius_mm": {"p5": float(np.percentile(Rs[:, jb0:jb1], 5) * 1000), "p50": float(np.percentile(Rs[:, jb0:jb1], 50) * 1000), "p95": float(np.percentile(Rs[:, jb0:jb1], 95) * 1000)},
                             "triangles": {ob.name: 2 * len(ob.data.polygons) for ob in (band, rings_ob, gems_ob, wrap_ob)}, "upper_arm_share_end": float(wu_prof[-1]), "wrap": {"rows": Nw, "length_mm": float((ts[rows_w[-1]] - ts[rows_w[0]]) * 1000)}}
    log(side, json.dumps(report["sides"][side]["triangles"]), "rings", [(r["id"], round(r["height_mm_mean"], 2)) for r in built_rings])
for n in SPEC.get("remove_objects", []):
    o = bpy.data.objects.get(n)
    if o is not None:
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_cuff_assembly')
json.dump(report, open(OUT + ".report.json", "w"), indent=1)
json.dump(owned, open(OUT + ".owned.json", "w"), indent=1)
print("CUFF ASSEMBLY WRITTEN", OUT)
