# -*- coding: utf-8 -*-
"""RIGHT LITTLE density/stability sweep -- read-only (Gary's budget ruling).

The thumb's question was "does a proximal section exist at all". The Little's
is different: it HAS a valid section and an excellent turn, and fails only on
CENTRING (excess 49.59 against a 30 limit). So the sweep runs the FULL gate
chain at each density -- section, medial path, turn, centring, hinge family --
because passing the section says nothing about passing the gate that failed.

Also reports the exact owned face count each patch would replace, so the
combined net delta against the 422-triangle headroom is arithmetic, not an
estimate.

Writes nothing, and touches no candidate.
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
from blender_scripts.authoring.lord_z import retopo_head

BLEND = REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/candidate.blend"
PROX_M = 0.004
RATIOS = (1.0, 0.70, 0.50, 0.35, 0.25, 0.18, 0.12, 0.08)
TARGETS = (("Right", "Little"), ("Right", "Thumb"))


def world(o):
    me = o.data
    c = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", c); c = c.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return c @ M[:3, :3].T + M[:3, 3]


def full_gates(P, tip, r, fracs, palm_normal, hh):
    """Every gate the digit is held to, on a candidate point set."""
    gv = np.linalg.norm(P - hh, axis=1)
    try:
        sec = hm.proximal_section(P, gv, tip, r)
    except hm.MedialAxisError as e:
        return {"section": "RAISE", "why": str(e)[:90]}
    origin = sec["centre"]
    Pd = P[gv >= sec["level_m"]]
    if len(Pd) < 8:
        return {"section": "FOUND", "path": "RAISE", "why": "too few vertices distal to the section"}
    try:
        path = hm.derive_medial_path(Pd, origin, tip, r)
        rep = hm.path_report(path, Pd, tip - origin, hm.BAND_RADIUS_GAIN * r)
        j = hm.joints_on_path(path, fracs)
        hinge = hm.hinge_axis(origin, tip, palm_normal)
        fam = hm.axis_family_report(hinge, [j[i + 1] - j[i] for i in range(3)])
    except hm.MedialAxisError as e:
        return {"section": "FOUND", "path": "RAISE", "why": str(e)[:90]}
    try:
        hm.validate_path(rep, "x"); verdict = "PASS"
    except hm.MedialAxisError as e:
        verdict = "RAISE"
    return {"section": "FOUND", "verdict": verdict,
            "turn_med": rep["turn_deg_median"], "turn_max": rep["turn_deg_max"],
            "excess": rep["gap_excess_over_achievable_deg"],
            "gap": rep["max_angular_gap_deg"], "floor": rep["achievable_gap_at_band_centroid_deg"],
            "axis_worst": fam["worst_axis_disagreement_deg"],
            "section_gap": sec["proof"]["max_angular_gap_deg"],
            "section_stability_mm": sec["proof"]["stable_under_band_change_mm"]}


def main():
    bpy.ops.wm.open_mainfile(filepath=str(BLEND), load_ui=False)
    rig = bpy.data.objects["Beeruz_Armature"]; cand = bpy.data.objects["af_candidate"]
    co_w = world(cand); me = cand.data; n = len(me.vertices)
    me.calc_loop_triangles()
    tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    el = np.linalg.norm(co_w[ev[:, 0]] - co_w[ev[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), L in zip(ev, el):
        adj[a].append((int(b), L)); adj[b].append((int(a), L))
    A = np.array(rig.matrix_world)
    rec = json.loads((REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/receipt.json").read_text(encoding="utf-8"))
    offset = np.array(retopo_head.load_contract(str(REPO))["interfaces"]["frame"]["candidate_to_master_offset_m"])
    before = set(o.name for o in bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=rec["appearance_authority"]["path"])
    src = max([o for o in bpy.data.objects if o.name not in before and o.type == "MESH"],
              key=lambda o: len(o.data.vertices))
    src_w = world(src) + offset
    kd = KDTree(len(src_w))
    for i, p in enumerate(src_w):
        kd.insert(p.tolist(), i)
    kd.balance()
    src.data.calc_loop_triangles()

    out = {"candidate_faces": int(len(tris)), "ceiling": 70000, "headroom": 70000 - int(len(tris)), "targets": {}}
    for side, dg in TARGETS:
        sgn = 1.0 if side == "Left" else -1.0
        b = rig.data.bones[side + "Hand"]
        hh = np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]
        ht = np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3]
        ax = (ht - hh) / np.linalg.norm(ht - hh); t = (co_w - hh) @ ax
        region = np.nonzero((t > -0.03) & (sgn * co_w[:, 0] > 0.45))[0]
        wrist = [int(v) for v in region if 0.0 < t[v] < 0.008]
        _r, digits, g = RCH.segment_hand(co_w, adj, np.array([v for v in region if t[v] > 0.0]), wrist)
        dv = {int(v) for d in digits.values() if d for v in d["vertices"]}
        palm = np.array([v for v in region if int(v) not in dv])
        P0 = co_w[palm] - co_w[palm].mean(axis=0)
        _u, _s, vt = np.linalg.svd(P0, full_matrices=False); nrm = vt[2]
        if nrm @ np.array([0.0, -1.0, 0.0]) < 0:
            nrm = -nrm
        named = RCH.name_digits(digits, adj, np.array([v for v in region if t[v] > 0.0]))
        d = named[dg]
        rows = sorted(int(x) for x in d["vertices"])
        owned = set(rows)
        owned_faces = int(sum(1 for tr in tris if all(int(x) in owned for x in tr)))
        V = co_w[np.array(rows)]; r = float(d["shaft_median_r"]); tip = co_w[int(d["tip"])]
        fr = RCH.FRACTIONS["thumb" if dg == "Thumb" else "finger"]
        midx = set()
        for p in V:
            for hit in kd.find_range(p.tolist(), PROX_M):
                midx.add(int(hit[1]))
        midx = np.array(sorted(midx), dtype=np.int64)
        sub = {int(v): i for i, v in enumerate(midx)}
        faces = [[sub[int(x)] for x in tri.vertices] for tri in src.data.loop_triangles
                 if all(int(x) in sub for x in tri.vertices)]
        mesh = bpy.data.meshes.new("p"); mesh.from_pydata([tuple(src_w[i]) for i in midx], [], faces); mesh.update()
        obj = bpy.data.objects.new("p", mesh); bpy.context.scene.collection.objects.link(obj)
        sweep = []
        for ratio in RATIOS:
            work = obj.data.copy(); o2 = bpy.data.objects.new("w", work)
            bpy.context.scene.collection.objects.link(o2)
            if ratio < 1.0:
                m = o2.modifiers.new("dec", "DECIMATE"); m.ratio = ratio
                dgph = bpy.context.evaluated_depsgraph_get()
                evm = o2.evaluated_get(dgph).to_mesh()
                P = np.array([list(v.co) for v in evm.vertices]); nf = len(evm.polygons)
                o2.evaluated_get(dgph).to_mesh_clear()
            else:
                P = np.array([list(v.co) for v in work.vertices]); nf = len(work.polygons)
            row = {"ratio": ratio, "faces": int(nf), "vertices": int(len(P)),
                   "net_triangles": int(nf) - owned_faces}
            row.update(full_gates(P, tip, r, fr, nrm, hh) if len(P) >= 8 else {"section": "too few"})
            # SILHOUETTE: how far the decimated patch departs from the source
            # surface it is derived from. Preserving the approved silhouette is
            # a requirement, so the operating point is chosen on this, not taste.
            if len(P) >= 8:
                from mathutils.bvhtree import BVHTree
                from mathutils import Vector
                tree = BVHTree.FromPolygons([tuple(src_w[i]) for i in midx], faces, all_triangles=True)
                dev = []
                for q in P:
                    loc, _n, _i, dd = tree.find_nearest(Vector(tuple(q)))
                    if dd is not None:
                        dev.append(float(dd))
                if dev:
                    dev = np.array(dev)
                    row["deviation_from_source_mm"] = {"max": round(float(dev.max()) * 1000, 3),
                                                       "rms": round(float(np.sqrt((dev ** 2).mean())) * 1000, 3),
                                                       "p95": round(float(np.percentile(dev, 95)) * 1000, 3)}
            sweep.append(row)
            bpy.data.objects.remove(o2, do_unlink=True)
        out["targets"]["%s %s" % (side, dg)] = {
            "owned_vertices": len(rows), "owned_faces_replaced": owned_faces,
            "source_patch_vertices": int(len(midx)), "source_patch_faces": int(len(faces)),
            "current_candidate_verdict": ("RAISE (centring, excess 49.59)" if dg == "Little" else "no measurable origin"),
            "sweep": sweep}
        bpy.data.objects.remove(obj, do_unlink=True)
    print("AF_LD_BEGIN")
    print(json.dumps(out, indent=1))
    print("AF_LD_END")


main()
