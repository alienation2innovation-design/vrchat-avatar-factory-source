"""Gate the forearm-garment REPLACE candidate against Gary's inventory.

Read-only. Every check is measured on the candidate and compared with
foundation B and the Meshy master's own bounds. A numeric PASS here is
not a visual PASS -- Gary judges appearance.

    blender --background --python \\
        blender_scripts/qa/forearm_garment_gate.py -- \\
        --candidate <x.blend> --b <B.blend> --mask <v3.json> \\
        --bounds "{\\"Left\\":[83.2,199.0],\\"Right\\":[82.2,197.5]}" \\
        --out <dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import classes_per_material, GARMENT_CLASSES  # noqa
from ornament_recover import mesh_arrays  # noqa
from forearm_garment_build import limb_frame, cyl  # noqa

ENVELOPE_R_MM = 75.0
ENVELOPE_S_MM = (20.0, 250.0)
MAX_FACE_SPAN_MM = 14.0
BOUNDS_TOL_MM = 3.0
STATIONS = np.arange(60.0, 210.0, 2.0)
SECTORS = 48


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def components(pv, nv):
    par = list(range(nv))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    for q in pv:
        r = find(q[0])
        for v in q[1:]:
            s = find(v)
            if s != r:
                par[s] = r
    return len({find(q[0]) for q in pv})


def edge_census(pv):
    ec = {}
    for q in pv:
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            ec[e] = ec.get(e, 0) + 1
    return (sum(1 for c in ec.values() if c == 1),
            sum(1 for c in ec.values() if c > 2))


def world(ob, basis=True):
    me = ob.data
    n = len(me.vertices)
    buf = np.empty(n * 3, dtype=np.float64)
    if basis and me.shape_keys:
        me.shape_keys.key_blocks[0].data.foreach_get("co", buf)
    else:
        me.vertices.foreach_get("co", buf)
    mw = np.array(ob.matrix_world, dtype=np.float64)
    return buf.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]


def main() -> int:  # noqa: C901
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bounds = json.loads(args["bounds"])
    mask = json.loads(Path(args["mask"]).read_text(encoding="utf-8"))

    # --- foundation B, for the preservation proof ---------------------
    bpy.ops.wm.open_mainfile(filepath=str(Path(args["b"]).resolve()),
                             load_ui=False)
    bpy.context.view_layer.update()
    bbody = max((o for o in bpy.data.objects if o.type == "MESH"),
                key=lambda o: len(o.data.polygons))
    bme = bbody.data
    bn = len(bme.vertices)
    b_keys = {}
    for kb in bme.shape_keys.key_blocks:
        buf = np.empty(bn * 3, dtype=np.float64)
        kb.data.foreach_get("co", buf)
        b_keys[kb.name] = buf.reshape(bn, 3)
    b_pv = [list(p.vertices) for p in bme.polygons]
    b_faceverts = {i: tuple(q) for i, q in enumerate(b_pv)}
    b_boundary, b_nonmanifold = edge_census(b_pv)
    # B's own resolution in the region being replaced. A reconstructed
    # face is only a "giant facet" if it is coarser than the surface it
    # is stitched to -- B's own forearm carries edges past 30 mm, and a
    # loft that meets one of those has to contain it.
    barm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    bM = np.array(barm.matrix_world, dtype=np.float64)
    bw0 = world(bbody)
    b_span = 0.0
    for side in ("Left", "Right"):
        ids = [int(i) for i in mask["sides"][side]["face_ids"]]
        hh, prox, e1, e2 = limb_frame(barm, bM, side)
        for fi in ids:
            q = bw0[b_pv[fi]]
            b_span = max(b_span, float(np.max(np.linalg.norm(
                q[:, None, :] - q[None, :, :], axis=-1))) * 1000.0)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args["candidate"]).resolve()),
                             load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    gar = {o.name[-1]: o for o in meshes
           if o.name.startswith("ForearmGarment_")}

    rep = {"schema": "af-forearm-garment-gate/1", "read_only": True,
           "candidate": Path(args["candidate"]).parent.name,
           "checks": {}, "refusals": [],
           "approves": "NOTHING. A numeric PASS is not a visual PASS."}

    # 1. inventory ------------------------------------------------------
    names = sorted(o.name for o in meshes)
    rep["checks"]["inventory"] = {
        "meshes": names,
        "forearm_garment_objects": sorted(
            o.name for o in meshes if o.name.startswith("ForearmGarment_")),
        "separate_armband_objects": [
            o.name for o in meshes
            if "armband" in o.name.lower() or "trim" in o.name.lower()],
        "hidden_from_render": [o.name for o in bpy.data.objects
                               if getattr(o, "hide_render", False)]}
    if len(gar) != 2:
        rep["refusals"].append("there are %d forearm garment objects, not 2"
                               % len(gar))
    if rep["checks"]["inventory"]["separate_armband_objects"]:
        rep["refusals"].append("a separate armband object exists")
    if rep["checks"]["inventory"]["hidden_from_render"]:
        rep["refusals"].append("scaffolding is hidden in the scene")

    # 2. one connected garment per side, at the master's bounds ---------
    rep["checks"]["garment"] = {}
    for side in ("Left", "Right"):
        g = gar.get(side[0])
        if g is None:
            continue
        pv = [list(p.vertices) for p in g.data.polygons]
        nv = len(g.data.vertices)
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        gw = world(g, basis=False)
        s, r, _t = cyl(gw, hh, prox, e1, e2)
        b1, b2 = edge_census(pv)
        ncomp = components(pv, nv)
        lo, hi = float(s.min()), float(s.max())
        ent = {"object": g.name, "faces": len(pv), "vertices": nv,
               "connected_components": ncomp,
               "station_mm": [round(lo, 2), round(hi, 2)],
               "meshy_target_mm": bounds[side],
               "distal_error_mm": round(lo - bounds[side][0], 2),
               "proximal_error_mm": round(hi - bounds[side][1], 2),
               "boundary_edges": b1, "non_manifold_edges": b2,
               "shape_keys": len(g.data.shape_keys.key_blocks)
               if g.data.shape_keys else 0}
        if ncomp != 1:
            rep["refusals"].append(
                "%s garment is %d connected components, not 1"
                % (side, ncomp))
        if abs(ent["distal_error_mm"]) > BOUNDS_TOL_MM \
                or abs(ent["proximal_error_mm"]) > BOUNDS_TOL_MM:
            rep["refusals"].append(
                "%s garment bounds %s miss the Meshy target %s by more "
                "than %.1f mm" % (side, ent["station_mm"], bounds[side],
                                  BOUNDS_TOL_MM))
        rep["checks"]["garment"][side] = ent

    # 3. zero old fused-garment residual on the body --------------------
    A = mesh_arrays(body)
    cls = classes_per_material(bpy, body, A, 2)
    bw = world(body)
    pv = [list(p.vertices) for p in body.data.polygons]
    cen = np.array([bw[q].mean(axis=0) for q in pv])
    att = body.data.attributes.get("af_source_face")
    src = (np.array([int(d.value) - 1 for d in att.data], dtype=np.int64)
           if att is not None else np.full(len(pv), -2, dtype=np.int64))
    rep["checks"]["residual"] = {}
    masked_all = {side: set(int(i) for i in
                            mask["sides"][side]["face_ids"])
                  for side in ("Left", "Right")}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, _t = cyl(cen, hh, prox, e1, e2)
        env = ((r <= ENVELOPE_R_MM) & (s >= ENVELOPE_S_MM[0])
               & (s <= ENVELOPE_S_MM[1]))
        gfaces = np.where(env & np.isin(cls, list(GARMENT_CLASSES)))[0]
        surviving = [int(i) for i in gfaces
                     if src[i] >= 0 and int(src[i]) in masked_all[side]]
        rep["checks"]["residual"][side] = {
            "garment_class_faces_on_the_body_in_the_envelope":
                int(len(gfaces)),
            "surviving_bound_mask_source_face_ids": len(surviving),
            "rule": ("identity is source-face lineage from the bound "
                     "mask, never a colour class")}
        if surviving:
            rep["refusals"].append(
                "%s: %d faces from the bound mask survive"
                % (side, len(surviving)))

    # 4. layers, stacking and crossings ---------------------------------
    bvh = {}
    for o in meshes:
        w = world(o, basis=(o is body))
        tri, idx = [], []
        for fi, p in enumerate(o.data.polygons):
            vs = list(p.vertices)
            for k in range(1, len(vs) - 1):
                tri.append((vs[0], vs[k], vs[k + 1]))
                idx.append(fi)
        bvh[o.name] = (BVHTree.FromPolygons([tuple(x) for x in w], tri,
                                            all_triangles=True), idx)
    rep["checks"]["layers"] = {}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        gname = "ForearmGarment_%s" % side[0]
        stacked = 0
        crossings = 0
        samples = 0
        maxlayers = 0
        for st in STATIONS:
            for k in range(SECTORS):
                th = 2 * np.pi * k / SECTORS
                o0 = hh + prox * (st / 1000.0)
                d = e1 * np.cos(th) + e2 * np.sin(th)
                samples += 1
                ghits, bhits = [], []
                t = 0.0
                for _ in range(8):
                    hit = bvh[gname][0].ray_cast(
                        Vector(o0 + d * t), Vector(d), 0.30)
                    if hit[0] is None:
                        break
                    t += hit[3] + 1e-5
                    ghits.append(t)
                t = 0.0
                for _ in range(8):
                    hit = bvh[body.name][0].ray_cast(
                        Vector(o0 + d * t), Vector(d), 0.30)
                    if hit[0] is None:
                        break
                    t += hit[3] + 1e-5
                    bhits.append(t)
                maxlayers = max(maxlayers, len(ghits))
                if len(ghits) > 2:
                    stacked += 1
                if ghits and bhits and max(bhits) > min(ghits):
                    crossings += 1
        rep["checks"]["layers"][side] = {
            "samples": samples,
            "max_garment_crossings_on_one_ray": maxlayers,
            "samples_with_more_than_two_garment_crossings": stacked,
            "samples_where_the_body_is_outside_the_garment": crossings,
            "rule": ("one closed shell is two crossings; more than two "
                     "is a stacked or nested surface")}
        if stacked:
            rep["refusals"].append(
                "%s: %d samples cross the garment more than twice"
                % (side, stacked))
        if crossings:
            rep["refusals"].append(
                "%s: %d samples put body surface outside the garment"
                % (side, crossings))

    # 5. the reconstruction: continuity and facet size -------------------
    b1, b2 = edge_census(pv)
    spans = []
    newf = np.where(src == -1)[0]
    for fi in newf:
        q = bw[pv[fi]]
        spans.append(float(np.max(np.linalg.norm(
            q[:, None, :] - q[None, :, :], axis=-1))) * 1000.0)
    spans = np.array(spans) if len(spans) else np.zeros(1)
    limit = max(MAX_FACE_SPAN_MM, b_span)
    over = int((spans > limit).sum())
    rep["checks"]["reconstruction"] = {
        "reconstructed_faces": int(len(newf)),
        "body_boundary_edges": b1,
        "body_boundary_edges_on_b": b_boundary,
        "body_non_manifold_edges": b2,
        "body_non_manifold_edges_on_b": b_nonmanifold,
        "max_face_span_mm": round(float(spans.max()), 2),
        "p50_face_span_mm": round(float(np.median(spans)), 2),
        "p99_face_span_mm": round(float(np.percentile(spans, 99)), 2),
        "widest_face_b_removed_in_the_same_region_mm": round(b_span, 2),
        "limit_mm": round(limit, 2),
        "faces_wider_than_the_limit": over}
    if b1 > b_boundary:
        rep["refusals"].append("the body has %d boundary edges and B had "
                               "%d -- the reconstructed skin is not closed"
                               % (b1, b_boundary))
    if b2 > b_nonmanifold:
        rep["refusals"].append("the body has %d non-manifold edges, B had "
                               "%d" % (b2, b_nonmanifold))
    if over:
        rep["refusals"].append(
            "%d reconstructed faces are wider than %.1f mm, which is "
            "coarser than the surface they replace" % (over, limit))

    # 6. nothing undeclared changed -------------------------------------
    cme = body.data
    cn = len(cme.vertices)
    oatt = cme.attributes.get("af_orig_index")
    orig = (np.array([int(d.value) - 1 for d in oatt.data], dtype=np.int64)
            if oatt is not None else np.full(cn, -1, dtype=np.int64))
    keep = np.where(orig >= 0)[0]
    worst = 0.0
    worst_key = None
    for kb in cme.shape_keys.key_blocks:
        ref = b_keys.get(kb.name)
        if ref is None:
            continue
        buf = np.empty(cn * 3, dtype=np.float64)
        kb.data.foreach_get("co", buf)
        cur = buf.reshape(cn, 3)[keep]
        d = np.linalg.norm(cur - ref[orig[keep]], axis=1).max() * 1000.0
        if d > worst:
            worst, worst_key = float(d), kb.name
    survivors = set(int(x) for x in src if x >= 0)
    changed_topo = sum(
        1 for fi, q in enumerate(pv)
        if src[fi] >= 0
        and tuple(orig[v] for v in q) != b_faceverts.get(int(src[fi]))) \
        if oatt is not None else -1
    rep["checks"]["preservation"] = {
        "shape_keys": len(cme.shape_keys.key_blocks),
        "shape_keys_on_b": len(b_keys),
        "preserved_original_vertices": int(len(keep)),
        "max_drift_outside_the_mask_mm": round(worst, 6),
        "worst_key": worst_key,
        "surviving_original_faces": len(survivors),
        "original_faces_on_b": len(b_pv),
        "faces_removed": len(b_pv) - len(survivors),
        "faces_whose_vertex_set_changed": changed_topo}
    if len(cme.shape_keys.key_blocks) != len(b_keys):
        rep["refusals"].append("the candidate has %d shape keys, B has %d"
                               % (len(cme.shape_keys.key_blocks),
                                  len(b_keys)))
    if worst > 1e-4:
        rep["refusals"].append(
            "%.6f mm of drift outside the mask on key %s"
            % (worst, worst_key))
    if changed_topo:
        rep["refusals"].append("%d surviving faces changed vertex set"
                               % changed_topo)

    rep["verdict"] = "PASS" if not rep["refusals"] else "REFUSED"
    (out_dir / "forearm-garment-gate.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": rep["verdict"],
                      "refusals": rep["refusals"],
                      "checks": rep["checks"]}, indent=2))
    return 0 if not rep["refusals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
