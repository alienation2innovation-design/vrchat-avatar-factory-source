"""Blender writer (TOPOLOGY_PRESERVING profile): RIGID REFIT of a small accessory that lives inside a garment mesh -- an ear hoop -- to its
anchor on the CURRENT body, and save a NEW .blend.  The `rigid_refit` method of `contracts/pipeline/repair-methods.json` (item class rigid_jewelry).

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/rigid_refit_author.py -- spec.json

spec = {blend, out_blend, report, garment, body, armature, items: [{name, select: {material, near_bone, radius_m, below_bone_z_m, expect_vertices},
        target: {kind: "ear_lobe", bone, lift_normal_m, pierce_m}, closure: {min_skin_mm_max, max_inside_mm}}]}

What it does, per item: (1) selects the accessory's vertices = every face of the named material whose vertices all lie within `radius_m` of the
named bone head and below it by at most `below_bone_z_m`; refuses unless the count equals `expect_vertices` (the Lead measured it on the
exact input); (2) fits the ring (centre, plane axis, radius); (3) derives the ear-lobe anchor the way `tools/phase/h6_anchors.py` did on the
body of record -- the LOWEST OUTER vertex of the ear base within 45 mm of the Ear1 head -- and the body's own vertex normal there; (4) applies
ONE rigid transform (rotation taking the ring axis onto the lobe normal with the hoop's up kept vertical, translation putting the ring's top
`pierce_m` inside the lobe and the ring `lift_normal_m` off the skin along the normal) to the Basis rows AND to every shape-key row of the
selected vertices -- a key that collapses the item (its rows sit within 5 mm of one point) keeps its absolute rows, every other key keeps its
delta -- so weights, UVs, materials, key inventory and every vertex outside the selection stay bit-identical (tools/phase/writer_invariants.py
topology_preserving, region = the selection); (5) measures the result against the body's triangle surface (BVH): minimum unsigned distance
and the deepest vertex inside the skin, and REFUSES unless both meet the spec's closure.  Nothing else in the file is touched; the body is
proved unchanged.  Appearance (ring size, tube, material) is untouched: only where the hoop hangs changes.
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
arm = bpy.data.objects[spec.get("armature", "Armature")]
me = gar.data
objects_all = [o.name for o in bpy.data.objects if o.type == "MESH"]
before = WI.extract_from_bpy(gar.name, *[n for n in objects_all if n != gar.name])
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)
MW = np.array(gar.matrix_world)
if not np.allclose(MW, np.eye(4), atol=1e-6):
    raise SystemExit("REFUSED: the garment object carries a non-identity world matrix; refit in object space is not world space")
if not np.allclose(np.array(body.matrix_world), np.eye(4), atol=1e-6):
    raise SystemExit("REFUSED: the body object carries a non-identity world matrix")

BV = np.array([v.co[:] for v in body.data.vertices], float)
BN = np.array([v.normal[:] for v in body.data.vertices], float)
bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get(), deform=False)
V = np.array([v.co[:] for v in me.vertices], float)
mat_index = {i: (m.name if m else None) for i, m in enumerate(me.materials)}
keys = me.shape_keys.key_blocks if me.shape_keys else []


def bone_head(name):
    b = arm.data.bones[name]
    return np.array(arm.matrix_world @ b.head_local, float)


def frame(axis, up=(0.0, 0.0, 1.0)):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    e1 = np.cross(a, np.asarray(up, float)); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return np.column_stack([e1, e2, a])


def surface_metrics(P):
    """(min unsigned distance mm, deepest inside mm, nearest skin point of the minimum) against the body triangle surface."""
    dmin, deep, pmin = 1e9, 0.0, None
    for p in P:
        loc, nrm, idx, dist = bvh.find_nearest(Vector(p))
        if loc is None:
            continue
        signed = (Vector(p) - loc).dot(nrm)  # negative = inside
        if dist < dmin:
            dmin, pmin = dist, loc
        if signed < 0:
            deep = max(deep, -signed)
    return dmin * 1000.0, deep * 1000.0, (None if pmin is None else [round(c, 4) for c in pmin])


report = {"profile": "topology_preserving", "items": {}}
region_all = []
for item in spec["items"]:
    sel = item["select"]
    head = bone_head(sel["near_bone"])
    mats_sel = sel["material"] if isinstance(sel["material"], list) else [sel["material"]]      # a list: the piece spans materials (a cuff band + its gem plate + the gem)
    gold = [i for i, n in mat_index.items() if n in mats_sel]
    # The accessory is the WHOLE connected component of material faces reached from the faces inside the search sphere: attempt-4
    # (2026-11-04) selected by radius alone, took 378 of the hoop's 576 vertices, and moved half a ring -- the matched views showed a
    # torn tube from the cheek to the lobe while every topology invariant passed.  Flood-fill over shared vertices, then refuse any
    # material face that is only partially inside the selection.
    fdict, v2f, seeds = {}, {}, []
    for p in me.polygons:
        if p.material_index in gold:
            vs = list(p.vertices)
            fdict[p.index] = vs
            for v in vs:
                v2f.setdefault(v, []).append(p.index)
            if all(np.linalg.norm(V[v] - head) < sel["radius_m"] and V[v][2] < head[2] + sel.get("below_bone_z_m", 0.01) for v in vs):
                seeds.append(p.index)
    comp, stack = set(), list(seeds)
    while stack:
        fi = stack.pop()
        if fi in comp:
            continue
        comp.add(fi)
        for v in fdict[fi]:
            stack.extend(fj for fj in v2f[v] if fj not in comp)
    chosen = {v for fi in comp for v in fdict[fi]}
    partial = [fi for fi, vs in fdict.items() if fi not in comp and any(v in chosen for v in vs)]
    if partial:
        raise SystemExit("REFUSED: %s: %d %s faces share vertices with the selection but are outside it (the component is not closed)" % (item["name"], len(partial), sel["material"]))
    idx = np.array(sorted(chosen), dtype=int)
    if len(idx) != int(sel["expect_vertices"]):
        raise SystemExit("REFUSED: %s selects %d vertices, the Lead measured %d on this input" % (item["name"], len(idx), sel["expect_vertices"]))
    P = V[idx]
    c = P.mean(axis=0)
    _u, _s, vt = np.linalg.svd(P - c)
    axis = vt[2]
    r = np.linalg.norm((P - c) - np.outer((P - c) @ axis, axis), axis=1)
    R_ring = float(np.median(r))
    tgt = item["target"]
    if tgt["kind"] not in ("ear_lobe", "ring_conform", "translate_to_skin"):
        raise SystemExit("REFUSED: unknown target kind %s" % tgt["kind"])
    if tgt["kind"] == "ring_conform":
        # RING CONFORM (the j5_bands rule re-applied to the current limb: a ring fitted to the limb's own cross-section, not a circle):
        # per 5-degree sector about the ring's own axis, the band's INNER surface is moved radially so it sits `clearance_m` off the
        # skin's outer radius in that sector; the radial offset is smoothed around the ring and applied to every vertex of the sector
        # (rims, rolled edges and wall alike), so thickness and profile are preserved and only the band's cross-section changes.
        # The 2026-11-04 study measured z4a's cuffs as circles around elliptical wrists (sector gaps 3.7..29 mm); a constant inset
        # cannot fit them.  Axial position is untouched, so the distal-rim-to-hand clearance of the placement contract is unchanged.
        clo = item.get("closure", {})
        clearance = float(tgt.get("clearance_m", 0.002))
        e1 = np.cross(axis, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(axis, e1)
        def polar(Q):
            rel = Q - c; tt = rel @ axis; x = rel @ e1; y = rel @ e2
            return tt, np.hypot(x, y), np.degrees(np.arctan2(y, x)) % 360.0, x, y
        t, r, th, _x, _y = polar(P)
        band_mask = np.array([any(me.polygons[fi].material_index == gold[0] for fi in v2f.get(int(v), [])) for v in idx])  # vertices of the band's own material
        span = float(t[band_mask].max() - t[band_mask].min())
        tb, rb, thb, _bx, _by = polar(BV)
        skin = (np.abs(tb) <= span / 2 + 0.002) & (rb < 0.07)
        nb = 72
        skin_r = np.full(nb, np.nan); inner_r = np.full(nb, np.nan)
        for k in range(nb):
            lo, hi = k * 5.0, (k + 1) * 5.0
            mb = skin & (thb >= lo) & (thb < hi); mr = band_mask & (th >= lo) & (th < hi)
            if mb.any(): skin_r[k] = rb[mb].max()
            if mr.any(): inner_r[k] = r[mr].min()
        # fill the sectors the low-poly wrist leaves empty by circular linear interpolation, then smooth (circular, 5 bins)
        def fill(a):
            a = a.copy(); ok = ~np.isnan(a)
            if ok.sum() < 8:
                raise SystemExit("REFUSED: %s: only %d of %d sectors have skin under the ring" % (item["name"], int(ok.sum()), nb))
            ang = np.arange(nb) * 5.0
            a[~ok] = np.interp(ang[~ok], np.concatenate([ang[ok] - 360, ang[ok], ang[ok] + 360]), np.tile(a[ok], 3))
            return a
        skin_r = fill(skin_r); inner_r = fill(inner_r)
        sm = lambda a, w=5: np.array([np.mean(np.take(a, range(k - w // 2, k + w // 2 + 1), mode="wrap")) for k in range(nb)])
        mx = lambda a, w=5: np.array([np.max(np.take(a, range(k - w // 2, k + w // 2 + 1), mode="wrap")) for k in range(nb)])
        skin_s = mx(skin_r)                                                              # the skin's envelope, never averaged DOWN over a bump (attempt-1 dipped 0.3 mm into it)
        delta = sm((skin_s + clearance) - inner_r)                                      # radial move per sector (negative = inward), smoothed
        ang = np.arange(nb) * 5.0 + 2.5
        radial = np.column_stack([_x, _y]) / np.maximum(r, 1e-9)[:, None]
        def place(extra):
            dv_ = np.interp(th, np.concatenate([ang - 360, ang, ang + 360]), np.tile(delta + extra, 3))
            D_ = (radial[:, 0] * dv_)[:, None] * e1 + (radial[:, 1] * dv_)[:, None] * e2
            return dv_, D_, P + D_
        # the sector table cannot see the rolled rims between bins: measure the whole piece against the body BVH and add a uniform outward
        # offset (0 .. 3 mm, 0.1 mm steps) until nothing is inside the skin beyond the closure bound -- measured, not assumed
        dv, D, moved = place(0.0); dmin_after, deep_after, pmin_after = surface_metrics(moved); extra_used = 0.0
        for k in range(1, 31):
            if deep_after <= float(clo.get("max_inside_mm", 0.5)):
                break
            extra_used = k * 0.0001
            dv, D, moved = place(extra_used); dmin_after, deep_after, pmin_after = surface_metrics(moved)
        t2, r2, th2, _, _ = polar(moved)
        gap_after = np.full(nb, np.nan)
        for k in range(nb):
            lo, hi = k * 5.0, (k + 1) * 5.0
            mr = band_mask & (th2 >= lo) & (th2 < hi)
            if mr.any(): gap_after[k] = r2[mr].min() - skin_s[k]
        gap_before = inner_r - skin_s
        ga = gap_after[~np.isnan(gap_after)]
        gap_min_max = float(clo.get("gap_min_mm_min", 0.5)); gap_med_max = float(clo.get("gap_median_mm_max", 4.0))
        ok_item = (ga.min() * 1000 >= gap_min_max) and (float(np.median(ga)) * 1000 <= gap_med_max) and deep_after <= float(clo.get("max_inside_mm", 0.5))
        rec_item = {"selected_vertices": int(len(idx)), "ring_centre_m": [round(x, 4) for x in c], "ring_axis": [round(x, 3) for x in axis], "axial_span_mm": round(span * 1000, 1),
                    "clearance_target_mm": round(clearance * 1000, 2),
                    "sector_gap_before_mm": {"min": round(float(np.nanmin(gap_before)) * 1000, 1), "median": round(float(np.nanmedian(gap_before)) * 1000, 1), "max": round(float(np.nanmax(gap_before)) * 1000, 1)},
                    "sector_gap_after_mm": {"min": round(float(ga.min()) * 1000, 1), "median": round(float(np.median(ga)) * 1000, 1), "max": round(float(ga.max()) * 1000, 1)},
                    "radial_move_mm": {"min": round(float(dv.min()) * 1000, 1), "median": round(float(np.median(dv)) * 1000, 1), "max": round(float(dv.max()) * 1000, 1)}, "uniform_outward_extra_mm": round(extra_used * 1000, 2),
                    "min_skin_mm_after": round(dmin_after, 2), "deepest_inside_mm_after": round(deep_after, 2), "closure": clo, "closure_met": bool(ok_item),
                    "method_note": "j5_bands cross-section fit re-applied as a per-sector radial offset of the existing band; profile and axial position preserved"}
        for i, v in zip(idx, moved):
            me.vertices[int(i)].co = Vector(v)
        key_notes = {}
        if keys:
            basis = keys[0]
            for kb in keys:
                rows = np.array([kb.data[int(i)].co[:] for i in idx], float)
                spread = float(np.linalg.norm(rows - rows.mean(axis=0), axis=1).max())
                if kb == basis:
                    new_rows = moved
                elif spread < 0.005 and np.linalg.norm(rows.mean(axis=0) - c) > 0.05:
                    new_rows = rows; key_notes[kb.name] = "collapse key kept absolute"
                else:
                    new_rows = rows + D
                for i, v in zip(idx, new_rows):
                    kb.data[int(i)].co = Vector(v)
        rec_item["keys"] = key_notes
        report["items"][item["name"]] = rec_item
        region_all.extend(int(i) for i in idx)
        if not ok_item:
            json.dump(report, open(spec["report"], "w"), indent=1)
            raise SystemExit("REFUSED: %s after conform: sector gap min %.1f / median %.1f mm, deepest inside %.2f mm vs closure %s" % (item["name"], ga.min() * 1000, np.median(ga) * 1000, deep_after, clo))
        continue
    if tgt["kind"] == "translate_to_skin":
        # TRANSLATE ONLY (hoop plan v6, 2026-11-04 anchor study): the ring already hangs where the approved view has it and keeps its position class, its tilt and its
        # size; the defect is the gap to the skin.  ONE translation of the whole component along the direction from the ring's nearest vertex to its nearest skin point
        # (re-derived once after the first move, because the closest pair changes as the ring arrives).  The travel is searched in 0.1 mm steps against the body's
        # triangle surface for the placement whose deepest vertex is nearest `pierce_m` inside the skin while the closure holds; a travel above `max_translation_m`
        # refuses (the ring would be leaving its place, which is another repair).  No rotation, no scaling: every vertex of the item gets the same vector.
        clo = item.get("closure", {})
        min_max, inside_max = float(clo.get("min_skin_mm_max", 1.0)), float(clo.get("max_inside_mm", 2.0))
        cap, pierce = float(tgt.get("max_translation_m", 0.015)), float(tgt.get("pierce_m", 0.0015))
        dmin_before, deep_before, _ = surface_metrics(P)

        def nearest_dir(Q):
            best_d, best = 1e9, None
            for q in Q:
                loc, _n, _i, dist = bvh.find_nearest(Vector(q))
                if loc is not None and dist < best_d:
                    best_d, best = dist, np.array(loc, float) - q
            if best is None or np.linalg.norm(best) < 1e-9:
                return None
            return best / np.linalg.norm(best)

        d0 = nearest_dir(P)
        if d0 is None:
            raise SystemExit("REFUSED: %s: the ring already touches the skin or no skin is near it" % item["name"])

        def search(direction, start):
            found = None
            for k in range(0, int(round(cap / 0.0001)) + 1):
                t_ = k * 0.0001
                vec = start + direction * t_
                if np.linalg.norm(vec) > cap + 1e-9:
                    break
                dm, dp, pm = surface_metrics(P + vec)
                if dm <= min_max and dp <= inside_max and (found is None or abs(dp - pierce * 1000) < abs(found[1] - pierce * 1000)):
                    found = (vec, dp, dm, pm)
            return found

        got = search(d0, np.zeros(3))
        if got is None:
            # first leg only brought the nearest vertex to the skin; refine the direction once from the arrived position (0.6 of the gap) and search again
            half = d0 * (dmin_before / 1000.0) * 0.6
            d1 = nearest_dir(P + half)
            got = search(d1, half) if d1 is not None else None
        if got is None:
            json.dump(report, open(spec["report"], "w"), indent=1)
            raise SystemExit("REFUSED: %s: no translation within %.1f mm brings the ring onto the skin inside the closure %s (before: min skin %.2f mm)" % (item["name"], cap * 1000, clo, dmin_before))
        vec, deep_after, dmin_after, pmin_after = got
        moved = P + vec
        for i, v in zip(idx, moved):
            me.vertices[int(i)].co = Vector(v)
        key_notes = {}
        if keys:
            basis = keys[0]
            for kb in keys:
                rows = np.array([kb.data[int(i)].co[:] for i in idx], float)
                spread = float(np.linalg.norm(rows - rows.mean(axis=0), axis=1).max())
                if kb == basis:
                    new_rows = moved
                elif spread < 0.005 and np.linalg.norm(rows.mean(axis=0) - c) > 0.05:
                    new_rows = rows; key_notes[kb.name] = "collapse key kept absolute"
                else:
                    new_rows = rows + vec
                for i, v in zip(idx, new_rows):
                    kb.data[int(i)].co = Vector(v)
        report["items"][item["name"]] = {
            "selected_vertices": int(len(idx)), "ring_centre_before_m": [round(x, 4) for x in c], "ring_axis": [round(x, 3) for x in axis], "ring_radius_mm": round(R_ring * 1000, 1),
            "translation_vector_mm": [round(float(x) * 1000, 2) for x in vec], "translation_mm": round(float(np.linalg.norm(vec)) * 1000, 2), "rotation_deg": 0.0,
            "min_skin_mm_before": round(dmin_before, 2), "min_skin_mm_after": round(dmin_after, 2), "deepest_inside_mm_before": round(deep_before, 2), "deepest_inside_mm_after": round(deep_after, 2),
            "nearest_skin_point_after_m": pmin_after, "closure": clo, "closure_met": True, "keys": key_notes,
            "method_note": "translate only: position class, tilt and size kept; travel searched in 0.1 mm steps against the body triangle surface"}
        region_all.extend(int(i) for i in idx)
        continue
    th = bone_head(tgt["bone"])
    sg = 1.0 if th[0] > 0 else -1.0
    earv = np.where((np.linalg.norm(BV - th, axis=1) < tgt.get("ear_base_radius_m", 0.045)) & (sg * BV[:, 0] >= sg * th[0] - tgt.get("outer_band_m", 0.012)))[0]
    # edge: "back" restricts the anchor to the ear base's rear edge (the body faces -y: behind = larger y), where the approved A_left view
    # hangs the hoop from the ear junction clear of the head; attempt-5 (no edge filter) found the lowest point on the FRONT edge and the ring
    # lay flat along the cheek.
    if tgt.get("edge") == "back":
        earv = earv[BV[earv, 1] >= th[1] + float(tgt.get("edge_offset_m", 0.005))]
    elif tgt.get("edge") == "front":
        earv = earv[BV[earv, 1] <= th[1] - float(tgt.get("edge_offset_m", 0.005))]
    if len(earv) == 0:
        raise SystemExit("REFUSED: no ear-base vertices around %s (edge filter %s)" % (tgt["bone"], tgt.get("edge")))
    li = int(earv[np.argmin(BV[earv, 2])])
    lobe, n = BV[li], BN[li] / max(np.linalg.norm(BN[li]), 1e-9)
    if sg * n[0] < 0:
        n = -n  # outward, toward this side
    # the j5c placement rule, re-applied to the current body: hoop plane parallel to the head side (axis = lobe normal), top of the ring through the lobe
    axis_new = n if (axis @ n) >= 0 else -n       # the ring is symmetric about its plane: take the sign that keeps the rotation minimal
    F_old, F_new = frame(axis), frame(axis_new)
    Rm = F_new @ F_old.T
    lift0, pierce = float(tgt.get("lift_normal_m", 0.0)), float(tgt.get("pierce_m", 0.0015))
    clo = item.get("closure", {})
    min_max, inside_max = float(clo.get("min_skin_mm_max", 1.0)), float(clo.get("max_inside_mm", 2.0))
    dmin_before, deep_before, _ = surface_metrics(P)
    # The lobe surface is not a plane: the same pierce threads one ear and buries the other (attempt-3: Left 1.43 mm inside, Right 3.18).
    # Search the lift along the lobe normal (-3 .. +4 mm, 0.1 mm) for the placement that keeps the ring threaded (min skin <= closure) with the
    # deepest vertex inside the bound; among those take the deepest threading (closest to the j5c "top through the lobe" rule).  Measured, not assumed.
    best = None
    for k in range(-30, 41):
        lift = lift0 + k * 0.0001
        c_try = lobe + n * lift + np.array([0.0, 0.0, -(R_ring - pierce)])
        m_try = (P - c) @ Rm.T + c_try
        dmin_t, deep_t, pmin_t = surface_metrics(m_try)
        if dmin_t <= min_max and deep_t <= inside_max and (best is None or deep_t > best[0]):
            best = (deep_t, lift, c_try, m_try, dmin_t, pmin_t)
    if best is None:
        lift = lift0
        c_new = lobe + n * lift + np.array([0.0, 0.0, -(R_ring - pierce)])
        moved = (P - c) @ Rm.T + c_new
        dmin_after, deep_after, pmin_after = surface_metrics(moved)
    else:
        deep_after, lift, c_new, moved, dmin_after, pmin_after = best
    ok_item = dmin_after <= min_max and deep_after <= inside_max
    # write: Basis / mesh rows and every key row of the selection
    T = lambda Q: (Q - c) @ Rm.T + c_new
    for i, v in zip(idx, moved):
        me.vertices[int(i)].co = Vector(v)
    key_notes = {}
    if keys:
        basis = keys[0]
        for kb in keys:
            rows = np.array([kb.data[int(i)].co[:] for i in idx], float)
            spread = float(np.linalg.norm(rows - rows.mean(axis=0), axis=1).max())
            if kb == basis:
                new_rows = moved
            elif spread < 0.005 and np.linalg.norm(rows.mean(axis=0) - c) > 0.05:
                new_rows = rows  # a collapse key: the item folds to one point (its toggle); stays absolute
                key_notes[kb.name] = "collapse key kept absolute"
            else:
                new_rows = T(rows)  # any other key keeps its delta
            for i, v in zip(idx, new_rows):
                kb.data[int(i)].co = Vector(v)
    report["items"][item["name"]] = {
        "selected_vertices": int(len(idx)), "ring_centre_before_m": [round(x, 4) for x in c], "ring_axis_before": [round(x, 3) for x in axis], "ring_radius_mm": round(R_ring * 1000, 1),
        "lobe_point_m": [round(x, 4) for x in lobe], "lobe_normal": [round(x, 3) for x in n], "ring_centre_after_m": [round(x, 4) for x in c_new],
        "translation_mm": round(float(np.linalg.norm(c_new - c)) * 1000, 1), "rotation_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1)))), 1),
        "lift_normal_mm_used": round(lift * 1000, 2), "pierce_mm": round(pierce * 1000, 2), "lift_search": "measured against the body BVH, -3..+4 mm about the spec lift, deepest threading within closure",
        "min_skin_mm_before": round(dmin_before, 2), "min_skin_mm_after": round(dmin_after, 2), "deepest_inside_mm_before": round(deep_before, 2), "deepest_inside_mm_after": round(deep_after, 2),
        "nearest_skin_point_after_m": pmin_after, "closure": clo, "closure_met": bool(ok_item), "keys": key_notes}
    region_all.extend(int(i) for i in idx)
    if not ok_item:
        json.dump(report, open(spec["report"], "w"), indent=1)
        raise SystemExit("REFUSED: %s after refit: min skin %.2f mm, deepest inside %.2f mm vs closure %s" % (item["name"], dmin_after, deep_after, clo))

me.update()
after = WI.extract_from_bpy(gar.name, *[n for n in objects_all if n != gar.name])
inv = WI.verify("topology_preserving", before, after, region=np.array(sorted(set(region_all)), dtype=np.int64), objects=after.get("objects"))
if not np.array_equal(np.array([v.co[:] for v in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
report["invariants"] = inv["report_block"] if isinstance(inv, dict) and "report_block" in inv else inv
report["region_vertices"] = len(set(region_all))
json.dump(report, open(spec["report"], "w"), indent=1)
if not (report["invariants"].get("ok") if isinstance(report["invariants"], dict) else False):
    raise SystemExit("REFUSED: invariants failed: %s" % json.dumps(report["invariants"])[:800])
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
print("RIGID_REFIT OK", json.dumps({k: v for k, v in report["items"].items()}))
