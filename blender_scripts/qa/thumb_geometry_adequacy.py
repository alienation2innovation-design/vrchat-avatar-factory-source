# -*- coding: utf-8 -*-
"""THUMB_GEOMETRY_ADEQUACY -- read-only (Gary's authorisation B, 2026-09-24).

Run:  blender -b --python-exit-code 3 -P blender_scripts/qa/thumb_geometry_adequacy.py
Writes nothing. Prints one JSON document between AF_TH_BEGIN / AF_TH_END.

Audits each thumb on the exact accepted candidate AND on that same thumb's own
source/master surface, found by MEASURED PROXIMITY to that thumb only. The
opposite thumb is never consulted.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
sys.path.insert(0, str(REPO))
import bpy
from mathutils.kdtree import KDTree

from blender_scripts.authoring.lord_z import rig_correct_hands as RCH
from blender_scripts.authoring.lord_z import hand_medial as hm

BLEND = REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/candidate.blend"
MASTER_PROX_M = 0.004


def world(o):
    me = o.data
    n = len(me.vertices)
    c = np.empty(n * 3)
    me.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return c @ M[:3, :3].T + M[:3, 3]


def loop_tris(o):
    me = o.data
    me.calc_loop_triangles()
    return np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)


def section_scan(P, tip, base_hint, r_hint):
    """Sections along the digit's own axis: radius profile, fit quality, two-sidedness."""
    axis = np.asarray(tip) - np.asarray(base_hint)
    L = float(np.linalg.norm(axis))
    if L < 1e-9:
        return {"error": "degenerate axis"}
    axis = axis / L
    s = (P - np.asarray(base_hint)) @ axis
    lo, hi = float(s.min()), float(s.max())
    band = max(0.5 * r_hint, 0.002)
    step = max(0.25 * r_hint, 0.0015)
    rows = []
    lvl = lo
    while lvl <= hi:
        sel = np.abs(s - lvl) <= band
        k = int(sel.sum())
        row = {"s_mm": round((lvl - lo) * 1000, 2), "verts": k}
        if k >= hm.SECTION_MIN_VERTICES:
            B = P[sel]
            c = hm._ring_centre(B, B.mean(axis=0), axis)
            if c is not None:
                rel = B - c
                rel = rel - np.outer(rel @ axis, axis)
                nn = np.linalg.norm(rel, axis=1)
                keep = nn > 1e-9
                if int(keep.sum()) >= hm.SECTION_MIN_VERTICES:
                    e1 = np.cross(axis, [0.0, 0.0, 1.0])
                    if float(np.linalg.norm(e1)) < 1e-6:
                        e1 = np.cross(axis, [0.0, 1.0, 0.0])
                    e1 = e1 / float(np.linalg.norm(e1))
                    e2 = np.cross(axis, e1)
                    ang = np.sort(np.degrees(np.arctan2(rel[keep] @ e2, rel[keep] @ e1)) % 360.0)
                    gap = float(np.diff(np.concatenate([ang, [ang[0] + 360.0]])).max())
                    row.update({"ring_radius_mm": round(float(nn[keep].mean()) * 1000, 2),
                                "fit_residual_mm": round(float(np.std(nn[keep])) * 1000, 3),
                                "max_angular_gap_deg": round(gap, 1),
                                "two_sided": bool(gap < hm.SECTION_MAX_GAP_DEG)})
        rows.append(row)
        lvl += step
    good = [r for r in rows if r.get("two_sided")]
    radii = [r["ring_radius_mm"] for r in good]
    waist = False
    if len(radii) >= 5:
        inner = radii[1:-1]
        waist = bool(inner and min(inner) < 0.85 * max(radii))
    return {"sections_scanned": len(rows), "sections_two_sided": len(good), "shaft_samples": len(radii),
            "ring_radius_mm_range": [round(min(radii), 2), round(max(radii), 2)] if radii else None,
            "fit_residual_mm_median": round(float(np.median([r["fit_residual_mm"] for r in good])), 3) if good else None,
            "fit_residual_mm_max": round(max(r["fit_residual_mm"] for r in good), 3) if good else None,
            "waist_detected": waist,
            "radius_profile_mm": [r.get("ring_radius_mm") for r in rows]}


def main():
    bpy.ops.wm.open_mainfile(filepath=str(BLEND), load_ui=False)
    rig = bpy.data.objects["Beeruz_Armature"]
    cand = bpy.data.objects["af_candidate"]
    # THE APPROVED SOURCE: the GATE-LB-VR1-VISUAL Meshy master, bound by hash
    # as this operation's own appearance authority. Imported and moved into the
    # candidate's frame by the contract's DECLARED offset -- not fitted.
    from blender_scripts.authoring.lord_z import retopo_head
    import json as _json
    rec = _json.loads((REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/receipt.json").read_text(encoding="utf-8"))
    glb = Path(rec["appearance_authority"]["path"])
    before = set(o.name for o in bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    imported = [o for o in bpy.data.objects if o.name not in before and o.type == "MESH"]
    if not imported:
        raise SystemExit("the approved source imported no mesh")
    master = max(imported, key=lambda o: len(o.data.vertices))
    contract = retopo_head.load_contract(str(REPO))
    offset = np.array(contract["interfaces"]["frame"]["candidate_to_master_offset_m"], dtype=np.float64)
    co_w = world(cand)
    # MEASURED, not assumed: the contract names this "candidate_to_master", but
    # the GLB imports in a frame where ADDING it aligns the two bounding-box
    # centres to 0.8 mm, while subtracting leaves them 1919.6 mm apart.
    mw = world(master) + offset
    tris = loop_tris(cand); mtris = loop_tris(master)
    me = cand.data; n = len(me.vertices)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    el = np.linalg.norm(co_w[ev[:, 0]] - co_w[ev[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), L in zip(ev, el):
        adj[a].append((int(b), L)); adj[b].append((int(a), L))
    A = np.array(rig.matrix_world)
    kd = KDTree(len(mw))
    for i, p in enumerate(mw):
        kd.insert(p.tolist(), i)
    kd.balance()

    out = {"master_total_vertices": int(len(mw)), "master_total_faces": int(len(mtris)),
           "candidate_total_vertices": int(n), "candidate_total_faces": int(len(tris)),
           "master_proximity_m": MASTER_PROX_M, "sides": {}}
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        b = rig.data.bones[side + "Hand"]
        hh = np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]
        ht = np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3]
        ax = (ht - hh) / np.linalg.norm(ht - hh)
        t = (co_w - hh) @ ax
        region = np.nonzero((t > -0.03) & (sgn * co_w[:, 0] > 0.45))[0]
        wrist = [int(v) for v in region if 0.0 < t[v] < 0.008]
        _rec, digits, g = RCH.segment_hand(co_w, adj, np.array([v for v in region if t[v] > 0.0]), wrist)
        dv = {int(v) for d in digits.values() if d for v in d["vertices"]}
        palm = np.array([v for v in region if int(v) not in dv])
        P0 = co_w[palm] - co_w[palm].mean(axis=0)
        _u, _s, vt = np.linalg.svd(P0, full_matrices=False)
        nrm = vt[2]
        if nrm @ np.array([0.0, -1.0, 0.0]) < 0:
            nrm = -nrm
        named = RCH.name_digits(digits, adj, np.array([v for v in region if t[v] > 0.0]))
        d = named["Thumb"]
        rows = np.array(sorted(int(x) for x in d["vertices"]))
        V = co_w[rows]
        tip = co_w[int(d["tip"])]
        r = float(d["shaft_median_r"])
        root = np.asarray(d["root"])
        owned = set(int(x) for x in rows)
        cfaces = int(sum(1 for tr in tris if all(int(x) in owned for x in tr)))
        midx = set()
        for p in V:
            for hit in kd.find_range(p.tolist(), MASTER_PROX_M):
                midx.add(int(hit[1]))
        midx = np.array(sorted(midx), dtype=np.int64)
        MV = mw[midx] if len(midx) else np.zeros((0, 3))
        ms = set(int(x) for x in midx)
        mfaces = int(sum(1 for tr in mtris if all(int(x) in ms for x in tr))) if len(midx) else 0
        gv = np.array([g.get(int(v), np.nan) for v in rows])
        entry = {
            "candidate": {"owned_vertices": int(len(rows)), "wholly_owned_faces": cfaces,
                          "shaft_median_r_mm": round(r * 1000, 2),
                          "thenar_vertices": len(d.get("thenar") or []),
                          "labelled_before_cut": int(d.get("labelled") or 0),
                          "web_boundary_vertices": int(d.get("web") or 0),
                          "g_web_mm": d.get("g_web_mm"), "cut_mm": d.get("cut_mm"),
                          "length_mm": round(float(d.get("length") or 0.0) * 1000, 1)},
            "source_master": {"vertices_in_correspondence": int(len(midx)), "wholly_owned_faces": mfaces},
            "candidate_scan": section_scan(V, tip, root, r),
        }
        entry["source_scan"] = (section_scan(MV, tip, root, r) if len(MV) >= hm.SECTION_MIN_VERTICES
                                else {"error": "too few master vertices in correspondence"})
        try:
            sec = hm.proximal_section(V, gv, tip, r)
            entry["proximal_section"] = {"found": True, "proof": sec["proof"]}
        except hm.MedialAxisError as e:
            entry["proximal_section"] = {"found": False, "why": str(e)[:200]}
        # OWNERSHIP OR RESOLUTION? The thenar vertices are labelled to THIS
        # thumb by the same watershed and then reclassified as palm by a fixed
        # 18 mm radius rule. If restoring only this thumb's own labelled
        # vertices makes a proximal section measurable, the failure is
        # ownership classification and not geometric under-resolution.
        then = sorted(int(x) for x in (d.get("thenar") or []))
        if then:
            rows2 = np.array(sorted(set(int(x) for x in rows) | set(then)), dtype=np.int64)
            V2 = co_w[rows2]
            gv2 = np.array([g.get(int(v), np.nan) for v in rows2])
            try:
                sec2 = hm.proximal_section(V2, gv2, tip, r)
                entry["proximal_section_with_own_labelled_vertices"] = {
                    "found": True, "vertices": int(len(rows2)), "proof": sec2["proof"]}
            except hm.MedialAxisError as e2:
                entry["proximal_section_with_own_labelled_vertices"] = {
                    "found": False, "vertices": int(len(rows2)), "why": str(e2)[:200]}
            entry["candidate_scan_with_own_labelled_vertices"] = section_scan(V2, tip, root, r)
        out["sides"][side] = entry
    print("AF_TH_BEGIN")
    print(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("AF_TH_END")


main()
