# -*- coding: utf-8 -*-
"""MINIMUM VIABLE THUMB DENSITY -- read-only (Gary's authorisation B + the budget rule).

The candidate is at 69,578 triangles against a 70,000 ceiling: 422 of
headroom, with the contract's own allocation at 68,495, so the declared 1,505
reserve is already 1,083 spent. A source-density Right thumb is 884 faces
against the 48 it owns -- about +836, twice the headroom.

So the question is not "can the source resolve a thumb" (the audit already
showed it does) but "what is the SMALLEST face count that produces a stable
proximal section", because that is what decides whether a reconstruction fits
at all. Measured by decimating the source thumb patch and re-running the same
gates the digits are held to.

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

BLEND = REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/candidate.blend"
PROX_M = 0.004
RATIOS = (1.0, 0.70, 0.50, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)


def world(o):
    me = o.data
    c = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", c); c = c.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return c @ M[:3, :3].T + M[:3, 3]


def main():
    bpy.ops.wm.open_mainfile(filepath=str(BLEND), load_ui=False)
    rig = bpy.data.objects["Beeruz_Armature"]; cand = bpy.data.objects["af_candidate"]
    co_w = world(cand); me = cand.data; n = len(me.vertices)
    ev = np.empty(len(me.edges) * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    el = np.linalg.norm(co_w[ev[:, 0]] - co_w[ev[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), L in zip(ev, el):
        adj[a].append((int(b), L)); adj[b].append((int(a), L))
    A = np.array(rig.matrix_world)

    rec = json.loads((REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/receipt.json").read_text(encoding="utf-8"))
    from blender_scripts.authoring.lord_z import retopo_head
    offset = np.array(retopo_head.load_contract(str(REPO))["interfaces"]["frame"]["candidate_to_master_offset_m"])
    before = set(o.name for o in bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=rec["appearance_authority"]["path"])
    imported = [o for o in bpy.data.objects if o.name not in before and o.type == "MESH"]
    src = max(imported, key=lambda o: len(o.data.vertices))
    src_w = world(src) + offset
    kd = KDTree(len(src_w))
    for i, p in enumerate(src_w):
        kd.insert(p.tolist(), i)
    kd.balance()

    out = {"candidate_faces": 69578, "ceiling": 70000, "headroom_faces": 422,
           "contract_allocation": 68495, "reserve_declared": 1505, "reserve_already_spent": 1083, "sides": {}}
    for side, sgn in (("Right", -1.0), ("Left", 1.0)):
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
        d = named["Thumb"]
        rows = np.array(sorted(int(x) for x in d["vertices"]))
        V = co_w[rows]; r = float(d["shaft_median_r"]); tip = co_w[int(d["tip"])]
        midx = set()
        for p in V:
            for hit in kd.find_range(p.tolist(), PROX_M):
                midx.add(int(hit[1]))
        midx = np.array(sorted(midx), dtype=np.int64)
        # build a standalone patch object from the source correspondence
        patch = bpy.data.meshes.new("patch_%s" % side)
        sub = {int(v): i for i, v in enumerate(midx)}
        mm = src.data
        faces = []
        mm.calc_loop_triangles()
        for tri in mm.loop_triangles:
            vs = [int(x) for x in tri.vertices]
            if all(x in sub for x in vs):
                faces.append([sub[x] for x in vs])
        patch.from_pydata([tuple(src_w[i]) for i in midx], [], faces)
        patch.update()
        obj = bpy.data.objects.new("patch_%s" % side, patch)
        bpy.context.scene.collection.objects.link(obj)
        rows_out = []
        for ratio in RATIOS:
            work = obj.data.copy()
            o2 = bpy.data.objects.new("w", work)
            bpy.context.scene.collection.objects.link(o2)
            if ratio < 1.0:
                m = o2.modifiers.new("dec", "DECIMATE"); m.ratio = ratio
                dg = bpy.context.evaluated_depsgraph_get()
                evm = o2.evaluated_get(dg).to_mesh()
                P = np.array([list(v.co) for v in evm.vertices])
                nf = len(evm.polygons)
                o2.evaluated_get(dg).to_mesh_clear()
            else:
                P = np.array([list(v.co) for v in work.vertices]); nf = len(work.polygons)
            row = {"ratio": ratio, "faces": int(nf), "vertices": int(len(P))}
            if len(P) >= 8:
                gv = np.linalg.norm(P - hh, axis=1)      # a monotone proxy along the digit
                try:
                    sec = hm.proximal_section(P, gv, tip, r)
                    row["proximal_section"] = "FOUND"
                    row["gap_deg"] = sec["proof"]["max_angular_gap_deg"]
                    row["stability_mm"] = sec["proof"]["stable_under_band_change_mm"]
                except hm.MedialAxisError as e:
                    row["proximal_section"] = "RAISE"; row["why"] = str(e)[:80]
            else:
                row["proximal_section"] = "too few vertices"
            rows_out.append(row)
            bpy.data.objects.remove(o2, do_unlink=True)
        out["sides"][side] = {"owned_faces_in_candidate": int(sum(1 for tr in
                              [[int(x) for x in tt.vertices] for tt in me.loop_triangles]
                              if all(x in set(int(q) for q in rows) for x in tr))) if False else None,
                              "source_patch_faces": int(len(faces)), "source_patch_vertices": int(len(midx)),
                              "decimation": rows_out}
        bpy.data.objects.remove(obj, do_unlink=True)
    print("AF_DF_BEGIN")
    print(json.dumps(out, indent=1))
    print("AF_DF_END")


main()
