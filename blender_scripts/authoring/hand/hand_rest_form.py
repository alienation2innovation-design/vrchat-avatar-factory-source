"""P-8k hand REST FORM: station cut + region-aware reduction, as a stage.

Recovered 2026-09-26 (Replay R1) from `laneA_prep.py`, a script that lived in
another session's scratchpad and produced the station-cut hands Gary accepted
as the rest form on 2026-09-24 (STATION_RED 4,399 / 3,999 triangles). That
script was never committed, so the accepted geometry had no executable
producer. This is the same method, with one deliberate difference: it adds
NO debug material. laneA put the extra proximal band on `AF_EXTRA_BAND_*`,
and that material rode into candidate 879702f1 (a recorded known failure).

Per side, from one P-8k source blend (a whole body whose `side` hand is the
refined P-8k hand):

  1. cut the hand at the SOURCE's own station (`--station-t` along
     LowerArm -> Hand), flooding distal faces from the cut so the arm's far
     side and the legs cannot be taken;
  2. build a protection field: per-vertex mean |dihedral| normalised at its
     own p95, raised to 1 near digit TIPS (20 mm), measured WEB saddles
     (12 mm) and a pinned 6 mm wrist band;
  3. collapse-decimate to `--target` triangles with the protection field
     INVERTED (both senses were run on 2026-09-24; inverted kept protected
     regions 3-4x closer to the source);
  4. measure it: components, boundary cycles, non-manifold, degenerate faces,
     self-intersections, five distinct digits by persistence;
  5. save `rest-form.blend` (the hand only, its own materials) and export
     `part.glb` for `connector/assemble_region.py`.

    blender -b --python blender_scripts/authoring/hand/hand_rest_form.py -- \
        --source <P-8k side blend> --source-sha256 <sha> --side Left \
        --station-t 0.7375 --target 4399 --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-hand-rest-form/1"
TIP_REACH_M, WEB_REACH_M, WRIST_BAND_M = 0.020, 0.012, 0.006
CUT_RADIUS_M = 0.075


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _wp(o):
    me = o.data
    c = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return c @ M[:3, :3].T + M[:3, 3]


def _tris(o):
    me = o.data
    me.calc_loop_triangles()
    t = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", t)
    return t.reshape(-1, 3)


def flood_distal(points, tris, plane_pt, axis, radius=CUT_RADIUS_M):
    """Faces wholly distal of the plane, flooded from faces near the cut."""
    s = (points - plane_pt) @ axis
    distal_f = (s[tris] > 0.0).all(axis=1)
    centres = points[tris].mean(axis=1)
    by_edge = {}
    for fi, t in enumerate(tris):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            by_edge.setdefault((int(min(t[i], t[j])), int(max(t[i], t[j]))), []).append(fi)
    seed = [int(i) for i in np.nonzero(distal_f)[0]
            if np.linalg.norm(centres[i] - plane_pt) <= radius]
    seen, st = set(seed), list(seed)
    while st:
        f = st.pop()
        t = tris[f]
        for i, j in ((0, 1), (1, 2), (2, 0)):
            for g in by_edge[(int(min(t[i], t[j])), int(max(t[i], t[j])))]:
                if g not in seen and distal_f[g]:
                    seen.add(g)
                    st.append(g)
    return seen


def main() -> int:
    import bmesh
    import bpy
    from blender_scripts.authoring.lord_z import rig_correct_hands as RCH
    from blender_scripts.authoring.lord_z import hand_integration as HI

    a = _args()
    source = Path(a["source"])
    side = a["side"]
    station_t = float(a["station_t"])
    target = int(a["target"])
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    got = _sha(source)
    if a.get("source_sha256") and got != a["source_sha256"]:
        raise SystemExit(f"the source hashes {got[:12]}, not the bound {a['source_sha256'][:12]}")
    report = {"schema": SCHEMA, "side": side,
              "source": {"path": source.as_posix(), "sha256": got},
              "parameters": {"station_t": station_t, "target_triangles": target,
                             "tip_reach_m": TIP_REACH_M, "web_reach_m": WEB_REACH_M,
                             "wrist_band_m": WRIST_BAND_M, "invert_vertex_group": True,
                             "protection": "mean |dihedral| normalised at its own p95"},
              "recovered_from": "laneA_prep.py (session scratchpad, sha256 cbb4e042b304...)",
              "refusals": []}

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    body = bpy.data.objects["Beeruz_Body"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0, 0, 0)
        pb.location = (0, 0, 0)
        pb.scale = (1, 1, 1)
    bpy.context.view_layer.update()
    A = np.array(rig.matrix_world)
    lo = rig.data.bones[side + "LowerArm"]
    hb = rig.data.bones[side + "Hand"]
    lo_h = np.array(lo.head_local) @ A[:3, :3].T + A[:3, 3]
    hd_h = np.array(hb.head_local) @ A[:3, :3].T + A[:3, 3]
    chord = hd_h - lo_h
    L = float(np.linalg.norm(chord))
    u = chord / L
    station = lo_h + chord * station_t

    pts, tris = _wp(body), _tris(body)
    keep = flood_distal(pts, tris, station, u)
    keepv = {int(x) for f in keep for x in tris[f]}
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.duplicate()
    src = bpy.context.active_object
    src.name = "HAND_SRC_%s" % side
    src.modifiers.clear()
    if src.data.shape_keys:
        for kb in list(src.data.shape_keys.key_blocks)[::-1]:
            src.shape_key_remove(kb)
    for vg in list(src.vertex_groups):
        src.vertex_groups.remove(vg)          # weights are authored later, on the body
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index not in keepv], context="VERTS")
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    comps, seen = [], set()
    for f0 in bm.faces:
        if f0.index in seen:
            continue
        grp, st = [], [f0]
        seen.add(f0.index)
        while st:
            f = st.pop()
            grp.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index)
                        st.append(g)
        comps.append(grp)
    comps.sort(key=len, reverse=True)
    if len(comps) > 1:
        bmesh.ops.delete(bm, geom=[f for g in comps[1:] for f in g], context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(src.data)
    bm.free()
    src.data.update()
    src_tris = len(_tris(src))
    report["station"] = {"point_m": [float(x) for x in station], "axis": [float(x) for x in u],
                         "proximal_of_hand_head_mm": round((1.0 - station_t) * L * 1000, 3),
                         "faces_kept": len(keep), "source_triangles": src_tris,
                         "components_dropped": max(0, len(comps) - 1)}

    # --- protection field ---------------------------------------------------
    spts = _wp(src)
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table()
    curv = np.zeros(len(bm.verts))
    w = np.zeros(len(bm.verts))
    adj = [[] for _ in range(len(spts))]
    for e in bm.edges:
        i, j = e.verts[0].index, e.verts[1].index
        Le = e.calc_length()
        adj[i].append((j, Le))
        adj[j].append((i, Le))
        if len(e.link_faces) == 2:
            ang = abs(e.calc_face_angle_signed(0.0))
            for v in e.verts:
                curv[v.index] += ang * Le
                w[v.index] += Le
    curv = curv / np.maximum(w, 1e-12)
    prot = np.clip(curv / (float(np.percentile(curv, 95)) or 1.0), 0.0, 1.0)
    th = (spts - station) @ u
    wrist_ring = [int(i) for i in range(len(spts)) if th[i] < WRIST_BAND_M]
    rec, digits, _g = RCH.segment_hand(spts, adj, np.arange(len(spts)), wrist_ring)
    named = RCH.name_digits(digits, adj, np.arange(len(spts)))
    if not named or len(named) != 5:
        report["refusals"].append("the source hand does not segment into five named digits: %s"
                                  % (sorted(named) if named else named))

    def geo(seeds, limit):
        import heapq
        d = {int(s): 0.0 for s in seeds}
        h = [(0.0, int(s)) for s in seeds]
        heapq.heapify(h)
        while h:
            dist, v = heapq.heappop(h)
            if dist > d.get(v, 1e9) or dist > limit:
                continue
            for o, Le in adj[v]:
                nd = dist + Le
                if nd < d.get(o, 1e9) and nd <= limit:
                    d[o] = nd
                    heapq.heappush(h, (nd, o))
        return d

    if named:
        for i, d in geo([int(x["tip"]) for x in named.values()], TIP_REACH_M).items():
            prot[i] = max(prot[i], 1.0 - d / TIP_REACH_M)
        webs = sorted({int(v) for d in named.values() for v in (d.get("web_vertices") or [])})
        for i, d in geo(webs, WEB_REACH_M).items():
            prot[i] = max(prot[i], 1.0 - d / WEB_REACH_M)
    for i in wrist_ring:
        prot[i] = 1.0
    bm.free()
    vg = src.vertex_groups.new(name="af_protect")
    for i, x in enumerate(prot):
        vg.add([i], float(x), "REPLACE")
    report["digits_web_to_tip_mm"] = ({k: round(float(d["length"]) * 1000, 1) for k, d in named.items()}
                                      if named else None)
    report["tip_persistence"] = rec.get("persistence_spectrum_mm")

    # --- reduction --------------------------------------------------------------
    m = src.modifiers.new("af_rest_form", "DECIMATE")
    m.decimate_type = "COLLAPSE"
    m.ratio = min(target / float(src_tris), 1.0)
    m.use_collapse_triangulate = True
    m.vertex_group = "af_protect"
    m.invert_vertex_group = True
    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True)
    bpy.context.view_layer.objects.active = src
    bpy.ops.object.modifier_apply(modifier=m.name)
    src.vertex_groups.remove(src.vertex_groups["af_protect"])
    src.name = "HAND_REST_%s" % side
    red_pts, red_tris = _wp(src), _tris(src)

    # --- measure the rest form -------------------------------------------------
    bm = bmesh.new()
    bm.from_mesh(src.data)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    topo = HI._topology(bm)
    boundary = [e for e in bm.edges if len(e.link_faces) == 1]
    bm.free()
    crossings = HI._crossing_keys(red_pts, red_tris)
    radj = [[] for _ in range(len(red_pts))]
    for t in red_tris:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            Le = float(np.linalg.norm(red_pts[t[i]] - red_pts[t[j]]))
            radj[int(t[i])].append((int(t[j]), Le))
    rth = (red_pts - station) @ u
    rring = [int(i) for i in range(len(red_pts)) if rth[i] < WRIST_BAND_M]
    rrec, rdig, _ = RCH.segment_hand(red_pts, radj, np.arange(len(red_pts)), rring)
    rnamed = RCH.name_digits(rdig, radj, np.arange(len(red_pts)))
    report["rest_form"] = {
        "triangles": int(len(red_tris)), "vertices": int(len(red_pts)),
        "topology": topo, "boundary_edges": len(boundary),
        "self_intersections": len(crossings),
        "five_named_digits": bool(rnamed) and len(rnamed) == 5,
        "digit_lengths_mm": ({k: round(float(d["length"]) * 1000, 1) for k, d in rnamed.items()}
                             if rnamed else None),
        "materials": [s.material.name if s.material else None for s in src.material_slots],
    }
    if topo.get("face_components") != 1:
        report["refusals"].append("the rest form is %s components" % topo.get("face_components"))
    if crossings:
        report["refusals"].append("the rest form has %d self-intersections" % len(crossings))
    if not report["rest_form"]["five_named_digits"]:
        report["refusals"].append("the reduced hand no longer carries five named digits")
    debug = [n for n in report["rest_form"]["materials"] if n and HI.refuse_debug_materials([n])]
    if debug:
        report["refusals"].append("debug material(s) %s on the rest form" % debug)

    # --- save only the hand ----------------------------------------------------
    for o in list(bpy.data.objects):
        if o is not src:
            bpy.data.objects.remove(o, do_unlink=True)
    blend = out / "rest-form.blend"
    glb = out / "part.glb"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
    bpy.ops.object.select_all(action="DESELECT")
    src.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(glb), use_selection=True, export_apply=True,
                              export_yup=True)
    report["outputs"] = {"blend": {"path": blend.as_posix(), "sha256": _sha(blend)},
                         "glb": {"path": glb.as_posix(), "sha256": _sha(glb)}}
    # the report IS the stage report: `write_stage_report` hashes the blend it
    # sits beside (rest-form.json) and adds `stage` and `output`
    from blender_scripts.authoring import stage_report
    stage_report.write_stage_report(blend, stage="hand hand_rest_form",
                                    extra=json.loads(json.dumps(report, default=str)))
    print(json.dumps({"side": side, "triangles": report["rest_form"]["triangles"],
                      "refusals": report["refusals"]}))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
