"""Blender writer (TOPOLOGY_PRESERVING profile): redistribute a garment leg's RADIAL PROFILE per height band toward a declared target line, and save a NEW .blend.
The `profile_redistribute` method (item class cloth) for lz-trouser-silhouette (Gary 2026-11-03: "pants still have points and should fall straight downward").

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/garment_profile_author.py -- spec.json

spec = {blend, out_blend, report, garment, body, material, legs: [{name, side_sign, z_top_m, z_bottom_m}], band_m, outer_percentile, target: {kind: "linear_hip_to_hem",
        hip_z_m, hem_z_m, hem_margin_m}, clearance_m, closure: {taper_max_to_hem_mm_max, max_station_fraction_max}}

What it does, per leg: (1) selects the cloth vertices of the named material whose x has the leg's sign and whose rest z lies in [z_bottom, z_top]; (2) per
`band_m` height band computes the band's centroid (x, y) and its outer radius r(z) = the `outer_percentile` of the radial offsets from that centroid (the
silhouette the 2026-11-03 profile measurement read, hip 199 -> maximum 293 at z 0.58 -> hem 229 mm on z4a); (3) target r_t(z) = the straight line from
r(hip_z) to r(hem_z) (the approved B2 line: no mid-thigh maximum, volume low, gather kept), never below the body's own radius in the band + clearance;
(4) scales every vertex's radial offset about its band centroid by r_t(z)/r(z), smoothed over neighbouring bands, with the hip band and the hem band
pinned (scale 1) so the sash seam and the gather are untouched; (5) writes the Basis and every shape-key row by the same per-vertex displacement (a
collapse key stays absolute), measures the new profile and REFUSES unless the closure holds (taper max->hem and maximum-station fraction).  The body,
weights, UVs, materials, key inventory and everything outside the selection are proved bit-identical (tools/phase/writer_invariants.py).

target kind `forward_depth_line` (dr-0482, 2026-11-07): tools/phase/trouser_taper.straighten_depth; target = {kind, z_low_m, z_high_m, pivot_forward_m, fullness_m, ...}; only y moves.

target kind `outer_lateral_line` (plan v6, 2026-11-05) replaces steps 2-4 by tools/phase/trouser_taper.straighten: only x moves, only on the outer side of a pivot line and only inward, with no body
clamp; the closure adds a smoothness gate (fold angles before/after) and a clearance floor against the body's triangle surface.  target = {kind, hip_z_m, hem_z_m, pivot_x_m, low_z_m, low_margin_m, ...}.
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: out_blend exists: %s" % spec["out_blend"])
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
gar = bpy.data.objects[spec.get("garment", "Lord_Z_Garments")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
me = gar.data
objects_all = [o.name for o in bpy.data.objects if o.type == "MESH"]
before = WI.extract_from_bpy(gar.name, *[n for n in objects_all if n != gar.name])
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)
for o in (gar, body):
    if not np.allclose(np.array(o.matrix_world), np.eye(4), atol=1e-6):
        raise SystemExit("REFUSED: %s carries a non-identity world matrix" % o.name)
BV = np.array([v.co[:] for v in body.data.vertices], float)
bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get(), deform=False)
V = np.array([v.co[:] for v in me.vertices], float)
mat_idx = [i for i, m in enumerate(me.materials) if m and m.name == spec["material"]]
if not mat_idx:
    raise SystemExit("REFUSED: material %s not on %s" % (spec["material"], gar.name))
mat_verts = set()
for p in me.polygons:
    if p.material_index in mat_idx:
        mat_verts.update(p.vertices)
keys = me.shape_keys.key_blocks if me.shape_keys else []
band = float(spec.get("band_m", 0.01)); pct = float(spec.get("outer_percentile", 90)); clearance = float(spec.get("clearance_m", 0.008))
tgt = spec["target"]; clo = spec.get("closure", {})
report = {"profile": "topology_preserving", "legs": {}}
region_all = []
D_all = np.zeros_like(V)


def deepest_inside(P):
    deep = 0.0
    for p in P:
        loc, nrm, idx, dist = bvh.find_nearest(Vector(p))
        if loc is not None:
            s = (Vector(p) - loc).dot(nrm)
            if s < 0:
                deep = max(deep, -s)
    return deep * 1000.0


if tgt["kind"] == "outer_lateral_line":
    # PLAN v6 (2026-11-05): OUTER-LATERAL-ONLY straightening.  The mapping is the pure function tools/phase/trouser_taper.straighten (unit-tested, and predicted on the cached snapshot before this
    # writer ran): only x moves, only outside the pivot line, only inward; depth, height, the inner leg, the sash seam and the ankle gather stay put.  There is NO body clamp: attempt-4's clamp is what
    # made the legs lumpy.  Instead three measures decide, each against this exact input: the recorded closure (taper, station), the SMOOTHNESS GATE (fold angles of the cloth's own triangles before and
    # after) and the clearance to the body's triangle surface.  A target that fails one of them refuses and writes nothing.
    from tools.phase import trouser_taper as TT
    cloth = np.array(sorted(mat_verts), dtype=int)
    mprm = {k: spec[k] for k in ("band_m", "outer_percentile") if k in spec}
    mprm.update({k: tgt[k] for k in ("hip_z_m", "hem_z_m", "z_top_m", "z_bottom_m") if k in tgt})
    sprm = {k: tgt[k] for k in TT.STRAIGHTEN_DEFAULTS if k in tgt}
    m0 = TT.measure(V, cloth, **mprm)
    try:
        D_new, tables, moved_idx = TT.straighten(V, cloth, body=BV, **mprm, **sprm)
    except TT.TaperRefused as exc:
        raise SystemExit("REFUSED: %s" % exc)
    V2 = V + D_new
    m1 = TT.measure(V2, cloth, **mprm)
    tris = []
    for pl in me.polygons:
        if pl.material_index in mat_idx:
            vs = list(pl.vertices)
            tris.extend((vs[0], vs[i], vs[i + 1]) for i in range(1, len(vs) - 1))
    tris = np.asarray(tris, dtype=int)
    sm0, sm1 = TT.smoothness(V, tris), TT.smoothness(V2, tris)

    def signed_mm(Q):
        out = np.full(len(Q), np.nan)
        for q in range(len(Q)):
            loc, nrm, _i, dist = bvh.find_nearest(Vector(Q[q]))
            if loc is not None:
                out[q] = (Vector(Q[q]) - loc).dot(nrm) * 1000.0
        return out
    c0, c1 = signed_mm(V[moved_idx]), signed_mm(V2[moved_idx])
    gate = clo.get("smoothness", {})
    floor_mm = float(clo.get("min_clearance_mm", 3.0))
    worse = (c1 < floor_mm) & (c1 < c0 - 1e-6)                                    # a vertex that ends under the floor AND got closer than it was (one that was already closer and did not move toward the skin is not this job's)
    probs = []
    for name, v in m1["legs"].items():
        if v["taper_max_to_hem_mm"] > float(clo.get("taper_max_to_hem_mm_max", 20.0)):
            probs.append("%s: taper %.1f mm exceeds %.1f" % (name, v["taper_max_to_hem_mm"], clo.get("taper_max_to_hem_mm_max", 20.0)))
        if v["max_station_fraction"] > float(clo.get("max_station_fraction_max", 0.34)):
            probs.append("%s: the widest band sits at %.2f of the leg (max %.2f)" % (name, v["max_station_fraction"], clo.get("max_station_fraction_max", 0.34)))
    if sm1["p95_deg"] > sm0["p95_deg"] + float(gate.get("p95_increase_deg_max", 2.0)):
        probs.append("smoothness gate: fold angle p95 %.2f -> %.2f deg" % (sm0["p95_deg"], sm1["p95_deg"]))
    if sm1["over_60"] > sm0["over_60"] + int(gate.get("over_60_increase_max", 0)):
        probs.append("smoothness gate: folds sharper than 60 deg %d -> %d" % (sm0["over_60"], sm1["over_60"]))
    if worse.any():
        probs.append("%d vertices end closer than %.1f mm to the skin (minimum %.2f mm)" % (int(worse.sum()), floor_mm, float(np.nanmin(c1[worse]))))
    report["method"] = "outer_lateral_line"
    report["legs"] = {name: {"before": m0["legs"][name], "after": m1["legs"][name], **tables[name]} for name in tables}
    report["smoothness"] = {"before": sm0, "after": sm1, "gate": gate}
    report["clearance_mm"] = {"floor": floor_mm, "before_min": round(float(np.nanmin(c0)), 2), "after_min": round(float(np.nanmin(c1)), 2), "after_p5": round(float(np.nanpercentile(c1, 5)), 2), "under_floor_and_closer": int(worse.sum())}
    report["moved_vertices"] = int(len(moved_idx))
    report["closure"] = clo
    if probs:
        json.dump(report, open(spec["report"], "w"), indent=1)
        raise SystemExit("REFUSED: " + "; ".join(probs))
    D_all[:] = D_new
    region_all.extend(int(i) for i in moved_idx)
    # OTHER PIECES ON THE LEG (spec carry_toggle_keys): the vertices a named toggle key collapses (a side flap, the hanging sash tail) get the cloth's own lateral scale at their height, so they keep lying on
    # the trousers instead of hanging where the bulge used to be.  Same clearance rule as the cloth; they are part of the declared region.
    carried = {}
    if spec.get("carry_toggle_keys"):
        cloth_set = set(int(i) for i in cloth)
        for kn in spec["carry_toggle_keys"]:
            kb_c = next((k for k in keys if k.name == kn), None)
            if kb_c is None:
                raise SystemExit("REFUSED: carry key %s is not on %s" % (kn, gar.name))
            rows_c = np.array([d.co[:] for d in kb_c.data], float)
            members = [int(i) for i in np.nonzero(np.linalg.norm(rows_c - V, axis=1) > 1e-6)[0] if int(i) not in cloth_set]
            Dc = TT.carry(V, members, tables, pivot_x_m=float(sprm.get("pivot_x_m", TT.STRAIGHTEN_DEFAULTS["pivot_x_m"])))
            mv = np.array([i for i in members if abs(Dc[i, 0]) > 1e-9], dtype=int)
            if len(mv):
                cb, ca = signed_mm(V[mv]), signed_mm(V[mv] + Dc[mv])
                bad = (ca < floor_mm) & (ca < cb - 1e-6)
                if bad.any():
                    json.dump(report, open(spec["report"], "w"), indent=1)
                    raise SystemExit("REFUSED: %d carried vertices of %s end closer than %.1f mm to the skin (minimum %.2f mm)" % (int(bad.sum()), kn, floor_mm, float(np.nanmin(ca[bad]))))
                D_all[mv] = Dc[mv]
                region_all.extend(int(i) for i in mv)
            carried[kn] = {"members": len(members), "moved": int(len(mv)), "max_move_mm": round(float(np.abs(Dc[:, 0]).max()) * 1000, 1)}
    report["carried"] = carried

if tgt["kind"] == "forward_depth_line":
    # dr-0482 (2026-11-07): attempt-11 moved only x, so the forward bump of the front survived and is what shows in walking.  Pure mapping tools/phase/trouser_taper.straighten_depth: only y, only forward of the
    # pivot, only toward the body.  fullness_m is a declared parameter.  The closure refuses on the depth prominence, the smoothness gate and the clearance to the body's triangles; pieces on the leg are carried.
    from tools.phase import trouser_taper as TT
    cloth = np.array(sorted(mat_verts), dtype=int)
    dprm = {k: tgt[k] for k in ("z_low_m", "z_high_m", "pivot_forward_m", "fullness_m")}
    gprm = {k: tgt[k] for k in ("scale_floor", "smooth_bands", "z_bottom_m", "z_top_m") if k in tgt}
    try:
        D_new, tables, moved_idx = TT.straighten_depth(V, cloth, **dprm, **gprm)
    except TT.TaperRefused as exc:
        raise SystemExit("REFUSED: %s" % exc)
    V2 = V + D_new
    tris = []
    for pl in me.polygons:
        if pl.material_index in mat_idx:
            vs = list(pl.vertices)
            tris.extend((vs[0], vs[i], vs[i + 1]) for i in range(1, len(vs) - 1))
    tris = np.asarray(tris, dtype=int)
    sm0, sm1 = TT.smoothness(V, tris), TT.smoothness(V2, tris)

    def signed_mm(Q):
        out = np.full(len(Q), np.nan)
        for q in range(len(Q)):
            loc, nrm, _i, dist = bvh.find_nearest(Vector(Q[q]))
            if loc is not None:
                out[q] = (Vector(Q[q]) - loc).dot(nrm) * 1000.0
        return out
    c0, c1 = signed_mm(V[moved_idx]), signed_mm(V2[moved_idx])
    gate = clo.get("smoothness", {}); floor_mm = float(clo.get("min_clearance_mm", 3.0))
    worse = (c1 < floor_mm) & (c1 < c0 - 1e-6)
    probs = []
    prom = {}
    for name, sign in (("left", 1.0), ("right", -1.0)):
        s_ = cloth[np.sign(V[cloth, 0]) == sign]
        prom[name] = {"before_mm": round(TT.depth_prominence(V[s_], z_low_m=dprm["z_low_m"], z_high_m=dprm["z_high_m"]) * 1000, 1), "after_mm": round(TT.depth_prominence(V2[s_], z_low_m=dprm["z_low_m"], z_high_m=dprm["z_high_m"]) * 1000, 1)}
        if prom[name]["after_mm"] > float(clo.get("depth_prominence_mm_max", 20.0)):
            probs.append("%s: depth prominence %.1f mm exceeds %.1f" % (name, prom[name]["after_mm"], clo.get("depth_prominence_mm_max", 20.0)))
    if sm1["p95_deg"] > sm0["p95_deg"] + float(gate.get("p95_increase_deg_max", 2.0)):
        probs.append("smoothness gate: fold angle p95 %.2f -> %.2f deg" % (sm0["p95_deg"], sm1["p95_deg"]))
    if sm1["over_60"] > sm0["over_60"] + int(gate.get("over_60_increase_max", 0)):
        probs.append("smoothness gate: folds sharper than 60 deg %d -> %d" % (sm0["over_60"], sm1["over_60"]))
    if worse.any():
        probs.append("%d vertices end closer than %.1f mm to the skin (minimum %.2f mm)" % (int(worse.sum()), floor_mm, float(np.nanmin(c1[worse]))))
    report["method"] = "forward_depth_line"
    report["legs"] = tables
    report["depth_prominence"] = prom
    report["smoothness"] = {"before": sm0, "after": sm1, "gate": gate}
    report["clearance_mm"] = {"floor": floor_mm, "before_min": round(float(np.nanmin(c0)), 2), "after_min": round(float(np.nanmin(c1)), 2), "after_p5": round(float(np.nanpercentile(c1, 5)), 2), "under_floor_and_closer": int(worse.sum())}
    report["moved_vertices"] = int(len(moved_idx))
    report["closure"] = clo
    if probs:
        json.dump(report, open(spec["report"], "w"), indent=1)
        raise SystemExit("REFUSED: " + "; ".join(probs))
    D_all[:] = D_new
    region_all.extend(int(i) for i in moved_idx)
    carried = {}
    cloth_set = set(int(i) for i in cloth)
    for kn in spec.get("carry_toggle_keys") or []:
        kb_c = next((k for k in keys if k.name == kn), None)
        if kb_c is None:
            raise SystemExit("REFUSED: carry key %s is not on %s" % (kn, gar.name))
        rows_c = np.array([d.co[:] for d in kb_c.data], float)
        members = [int(i) for i in np.nonzero(np.linalg.norm(rows_c - V, axis=1) > 1e-6)[0] if int(i) not in cloth_set]
        Dc = TT.carry_depth(V, members, tables, pivot_forward_m=dprm["pivot_forward_m"])
        mv = np.array([i for i in members if abs(Dc[i, 1]) > 1e-9], dtype=int)
        if len(mv):
            cb, ca = signed_mm(V[mv]), signed_mm(V[mv] + Dc[mv])
            bad = (ca < floor_mm) & (ca < cb - 1e-6)
            if bad.any():
                json.dump(report, open(spec["report"], "w"), indent=1)
                raise SystemExit("REFUSED: %d carried vertices of %s end closer than %.1f mm to the skin (minimum %.2f mm)" % (int(bad.sum()), kn, floor_mm, float(np.nanmin(ca[bad]))))
            D_all[mv] = Dc[mv]
            region_all.extend(int(i) for i in mv)
        carried[kn] = {"members": len(members), "moved": int(len(mv)), "max_move_mm": round(float(np.abs(Dc[:, 1]).max()) * 1000, 1)}
    report["carried"] = carried

for leg in ([] if tgt["kind"] in ("outer_lateral_line", "forward_depth_line") else spec["legs"]):
    sg = float(leg["side_sign"])
    sel = np.array(sorted(v for v in mat_verts if np.sign(V[v, 0]) == sg and leg["z_bottom_m"] <= V[v, 2] <= leg["z_top_m"]), dtype=int)
    if len(sel) < 50:
        raise SystemExit("REFUSED: %s selects only %d vertices" % (leg["name"], len(sel)))
    P = V[sel]
    edges = np.arange(leg["z_bottom_m"], leg["z_top_m"] + band, band)
    centres = (edges[:-1] + edges[1:]) / 2
    # the profile is measured the way dr-0412 measured it (the trouser_profile study): OUTER X from the body midline per band, the silhouette a
    # front view shows; the band centroid is still the centre the radial scaling acts about.  The body's own outer x per band (this side) plus
    # the clearance is the floor the cloth may never go under.
    r_cur = np.full(len(centres), np.nan); cxy = np.zeros((len(centres), 2)); r_body = np.full(len(centres), np.nan)
    for k, (z0, z1) in enumerate(zip(edges[:-1], edges[1:])):
        m = (P[:, 2] >= z0) & (P[:, 2] < z1)
        if m.sum() >= 4:
            cxy[k] = P[m, :2].mean(axis=0)
            r_cur[k] = np.percentile(np.abs(P[m, 0]), pct)
            mb = (BV[:, 2] >= z0) & (BV[:, 2] < z1) & (np.sign(BV[:, 0]) == sg) & (np.abs(BV[:, 0] - cxy[k, 0]) < 0.25)
            if mb.any():
                r_body[k] = np.abs(BV[mb, 0]).max()
    fillz = lambda a: np.interp(centres, centres[~np.isnan(a)], a[~np.isnan(a)])
    r_cur = fillz(r_cur); r_body = fillz(r_body) if (~np.isnan(r_body)).any() else np.zeros_like(r_cur)
    kh = int(np.argmin(np.abs(centres - tgt["hip_z_m"]))); kb = int(np.argmin(np.abs(centres - tgt["hem_z_m"])))
    if tgt["kind"] == "linear_hip_to_hem":
        r_t = np.interp(centres, [centres[kb], centres[kh]], [r_cur[kb], r_cur[kh]])
    elif tgt["kind"] == "vertical_from_widest":
        # the approved line: the cloth hangs STRAIGHT DOWN from the thigh's widest station (the body's widest band in the span) to the gather;
        # above it the cloth keeps its own line (waist/sash).  attempt-0 drew the line from the waist band and the body floor made it a slope:
        # the waist is narrower than the thigh and no trouser can be.
        span_k = (centres >= centres[kb]) & (centres <= centres[kh])
        kw = int(np.argmax(np.where(span_k, r_body, -1)))
        r_line = max(float(r_body[kw]) + clearance, float(tgt.get("line_x_m", 0.0)))
        r_t = r_cur.copy(); r_t[centres <= centres[kw]] = r_line
    else:
        raise SystemExit("REFUSED: unknown target kind %s" % tgt["kind"])
    r_t = np.maximum(r_t, r_body + clearance)                                      # never inside the body + clearance
    scale = np.ones_like(r_cur)
    inner = (centres > centres[kb] + tgt.get("hem_margin_m", 0.02)) & (centres < centres[kh] - tgt.get("hip_margin_m", 0.02))
    cx_abs = np.abs(cxy[:, 0])
    # attempt-1 showed the bulge at z 0.42-0.68 IS the thigh (cloth outer x 270-287 mm over a body floor of ~the same): the cloth cannot be pulled
    # straighter than the skin.  The approved line hangs the cloth straight DOWN from the widest station, so below it the cloth is pushed OUT to
    # the line (scale > 1, capped) and above it only ever pulled in; both bounded so the hem margin and sash seam stay pinned.
    s_max = float(tgt.get("push_out_scale_max", 1.35))
    scale[inner] = np.clip((r_t[inner] - cx_abs[inner]) / np.maximum(r_cur[inner] - cx_abs[inner], 1e-6), 0.5, s_max)
    w = int(spec.get("smooth_bands", 5))
    scale_s = np.array([np.mean(scale[max(0, k - w // 2):k + w // 2 + 1]) for k in range(len(scale))])
    scale_s[~inner] = 1.0
    s_v = np.interp(P[:, 2], centres, scale_s)
    cx = np.interp(P[:, 2], centres, cxy[:, 0]); cy = np.interp(P[:, 2], centres, cxy[:, 1])
    off = P[:, :2] - np.column_stack([cx, cy])
    newxy = np.column_stack([cx, cy]) + off * s_v[:, None]
    D = np.zeros_like(P); D[:, :2] = newxy - P[:, :2]
    moved = P + D
    # BODY-AWARE CLAMP (attempt-3: the outer line was met but the scaling about the band centroid also drew the inner/front/back cloth 43 mm into
    # the thigh).  Every moved vertex is measured against the body BVH; one that ends closer than `cloth_clearance_m` to the skin (or inside it)
    # is pushed back out along the skin normal to that clearance.  The outer silhouette is unaffected (it is far from the skin by construction).
    cc = float(spec.get("cloth_clearance_m", 0.006))
    pushed = 0
    for q in range(len(moved)):
        loc, nrm, idx, dist = bvh.find_nearest(Vector(moved[q]))
        if loc is None:
            continue
        signed = (Vector(moved[q]) - loc).dot(nrm)
        if signed < cc:
            moved[q] = np.array(loc) + np.array(nrm) * cc; pushed += 1
    D = moved - P
    # measure the new profile the way the 2026-11-03 study did: outer_x per band from the hip band to the hem band
    r_new = np.full(len(centres), np.nan)
    for k, (z0, z1) in enumerate(zip(edges[:-1], edges[1:])):
        m = (moved[:, 2] >= z0) & (moved[:, 2] < z1)
        if m.sum() >= 4:
            r_new[k] = np.percentile(np.abs(moved[m, 0]), pct)
    r_new = fillz(r_new)
    span = (centres >= centres[kb]) & (centres <= centres[kh])
    kmax_new = int(np.argmax(np.where(span, r_new, -1))); kmax_old = int(np.argmax(np.where(span, r_cur, -1)))
    frac_new = float((centres[kmax_new] - centres[kb]) / max(centres[kh] - centres[kb], 1e-9)); frac_old = float((centres[kmax_old] - centres[kb]) / max(centres[kh] - centres[kb], 1e-9))
    taper_new = float(r_new[kmax_new] - r_new[kb]) * 1000; taper_old = float(r_cur[kmax_old] - r_cur[kb]) * 1000
    deep = deepest_inside(moved)
    ok_leg = taper_new <= float(clo.get("taper_max_to_hem_mm_max", 20.0)) and frac_new <= float(clo.get("max_station_fraction_max", 0.34)) and deep <= float(clo.get("max_inside_mm", 1.0))
    report["legs"][leg["name"]] = {"selected_vertices": int(len(sel)), "bands": int(len(centres)), "hip_z_m": float(centres[kh]), "hem_z_m": float(centres[kb]),
        "body_outer_x_mm": [round(x * 1000, 1) for x in r_body], "target_line_mm": [round(x * 1000, 1) for x in r_t], "scale_per_band": [round(float(x), 3) for x in scale_s],
        "outer_r_before_mm": {"hip": round(r_cur[kh] * 1000, 1), "max": round(r_cur[kmax_old] * 1000, 1), "max_z_m": round(float(centres[kmax_old]), 3), "hem": round(r_cur[kb] * 1000, 1), "taper_max_to_hem_mm": round(taper_old, 1), "max_station_fraction": round(frac_old, 2)},
        "outer_r_after_mm": {"hip": round(r_new[kh] * 1000, 1), "max": round(r_new[kmax_new] * 1000, 1), "max_z_m": round(float(centres[kmax_new]), 3), "hem": round(r_new[kb] * 1000, 1), "taper_max_to_hem_mm": round(taper_new, 1), "max_station_fraction": round(frac_new, 2)},
        "scale_min": round(float(scale_s.min()), 3), "max_inward_move_mm": round(float(np.linalg.norm(D, axis=1).max()) * 1000, 1), "deepest_inside_body_mm": round(deep, 2), "body_clamp_pushed_vertices": int(pushed), "cloth_clearance_mm": round(cc * 1000, 1), "closure": clo, "closure_met": bool(ok_leg),
        "profile_before_mm": [round(x * 1000, 1) for x in r_cur], "profile_after_mm": [round(x * 1000, 1) for x in r_new], "band_z_m": [round(float(z), 3) for z in centres]}
    D_all[sel] = D
    region_all.extend(int(i) for i in sel)
    if not ok_leg:
        json.dump(report, open(spec["report"], "w"), indent=1)
        raise SystemExit("REFUSED: %s: taper %.1f mm (max %.1f), max station fraction %.2f (max %.2f), inside %.2f mm" % (leg["name"], taper_new, clo.get("taper_max_to_hem_mm_max", 20.0), frac_new, clo.get("max_station_fraction_max", 0.34), deep))

sel_all = np.array(sorted(set(region_all)), dtype=int)
for i in sel_all:
    me.vertices[int(i)].co = Vector(V[i] + D_all[i])
key_notes = {}
if keys:
    basis = keys[0]
    for kb_ in keys:
        rows = np.array([kb_.data[int(i)].co[:] for i in sel_all], float)
        spread = float(np.linalg.norm(rows - rows.mean(axis=0), axis=1).max())
        if kb_ == basis:
            new_rows = V[sel_all] + D_all[sel_all]
        elif spread < 0.02 and np.linalg.norm(rows.mean(axis=0) - V[sel_all].mean(axis=0)) > 0.05:
            new_rows = rows; key_notes[kb_.name] = "collapse key kept absolute"
        elif spec.get("restore_keys") and any(kb_.name in v for v in spec["restore_keys"].values()):
            from tools.phase import trouser_taper as _TT
            new_rows = rows + _TT.key_displacement(V[sel_all], D_all[sel_all], kb_.name, spec["restore_keys"])
            key_notes[kb_.name] = "pose corrective: absolute rows kept on its own side (the pre-straightening shape returns as the hip bends)"
        else:
            new_rows = rows + D_all[sel_all]
        for i, v in zip(sel_all, new_rows):
            kb_.data[int(i)].co = Vector(v)
report["keys"] = key_notes
me.update()
after = WI.extract_from_bpy(gar.name, *[n for n in objects_all if n != gar.name])
# Profile region_rekey = topology_preserving, except that the DECLARED REGION's vertices may change which keys move them (restore_keys: the hip correctives keep their absolute rows, so they now move the
# straightened vertices).  Without restore_keys nothing may change any key's moved set anywhere, exactly as before: that stricter check is run here as well.
inv = WI.verify("region_rekey", before, after, region=np.array(sel_all, dtype=np.int64), objects=after.get("objects"))
if not spec.get("restore_keys"):
    strict = WI.check_moved_sets(before, after)
    inv["report_block"].setdefault("checks", []).append(strict)
    if not strict.get("ok"):
        inv["report_block"]["ok"] = False
if not np.array_equal(np.array([v.co[:] for v in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
report["invariants"] = inv["report_block"]
report["region_vertices"] = int(len(sel_all))
json.dump(report, open(spec["report"], "w"), indent=1)
if not report["invariants"].get("ok"):
    raise SystemExit("REFUSED: invariants failed: %s" % json.dumps(report["invariants"])[:800])
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
if tgt["kind"] == "outer_lateral_line":
    print("PROFILE OK", json.dumps({"legs": {k: {"taper_before": v["before"]["taper_max_to_hem_mm"], "taper_after": v["after"]["taper_max_to_hem_mm"], "station_after": v["after"]["max_station_fraction"], "scale_min": v["scale_min"], "max_move_mm": v["max_move_mm"]} for k, v in report["legs"].items()},
                                    "smoothness": report["smoothness"], "clearance_mm": report["clearance_mm"]}))
elif tgt["kind"] == "forward_depth_line":
    print("PROFILE OK", json.dumps({"depth_prominence": report["depth_prominence"], "smoothness": report["smoothness"], "clearance_mm": report["clearance_mm"], "carried": report["carried"], "moved": report["moved_vertices"]}))
else:
    print("PROFILE OK", json.dumps({k: {x: v[x] for x in ("outer_r_before_mm", "outer_r_after_mm", "scale_min", "max_inward_move_mm", "deepest_inside_body_mm")} for k, v in report["legs"].items()}))
