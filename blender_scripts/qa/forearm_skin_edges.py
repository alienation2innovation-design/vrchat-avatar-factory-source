"""Every refusing edge, on the four review cameras. Read-only.

Gary's two open gates are normal-continuity gates, and a fold that no
camera can see is a different problem from one sitting on the outer
view. This marks each refusing edge, says whether the frozen garment
occludes it, and renders the marks over the same cameras the review
uses.

    red      a fold over 90 degrees
    orange   a rim edge above the intact arm skin's p90, which is what
             makes the rim p90 fail

    blender --background --python \\
        blender_scripts/qa/forearm_skin_edges.py -- \\
        --candidate <x.blend> --cameras <cameras.json> --out <dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from forearm_garment_build import limb_frame, cyl  # noqa
from showcase_compare_board import look_at, _shade  # noqa

FOLD_DEG = 90.0
RIBBON_HALF_MM = 0.55
RIBBON_LIFT_MM = 0.45
VIEWS = ("front", "outer", "back", "three_quarter")
RES = 1000


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def main() -> int:  # noqa: C901
    import bpy
    from mathutils import Vector, Matrix
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = json.loads(Path(args["cameras"]).read_text(encoding="utf-8"))

    bpy.ops.wm.open_mainfile(filepath=str(Path(args["candidate"]).resolve()),
                             load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)

    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    me.shape_keys.key_blocks[0].data.foreach_get("co", vb)
    w = vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    pv = [list(p.vertices) for p in me.polygons]
    nf = len(pv)
    cen = np.array([w[q].mean(axis=0) for q in pv])
    fn = np.empty(nf * 3, dtype=np.float64)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(nf, 3) @ mw[:3, :3].T
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    src = np.array([int(d.value) - 1
                    for d in me.attributes["af_source_face"].data],
                   dtype=np.int64)
    isnew = np.zeros(nf, dtype=bool)
    isnew[np.where(src == -1)[0]] = True

    env = np.zeros(nf, dtype=bool)
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, _t = cyl(cen, hh, prox, e1, e2)
        env |= (r <= 75.0) & (s >= 20.0) & (s <= 250.0)

    ef = {}
    for fi, q in enumerate(pv):
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            ef.setdefault(e, []).append(fi)
    intact_ang = []
    rows = []
    for e, fs in ef.items():
        if len(fs) != 2:
            continue
        ang = float(np.degrees(np.arccos(
            np.clip(float(fn[fs[0]] @ fn[fs[1]]), -1.0, 1.0))))
        a_new, b_new = isnew[fs[0]], isnew[fs[1]]
        if not a_new and not b_new:
            if env[fs[0]] and env[fs[1]]:
                intact_ang.append(ang)
            continue
        rows.append({"edge": e, "faces": fs, "deg": ang,
                     "kind": "at_a_rim" if a_new != b_new
                     else "inside_the_reconstruction"})
    ref_p90 = float(np.percentile(np.array(intact_ang), 90))

    flagged = []
    for r0 in rows:
        red = r0["deg"] > FOLD_DEG
        orange = (r0["kind"] == "at_a_rim" and r0["deg"] > ref_p90
                  and not red)
        if not (red or orange):
            continue
        r0["mark"] = "red" if red else "orange"
        flagged.append(r0)

    # visibility, against every production mesh
    bvhs = []
    for o in meshes:
        mo = np.array(o.matrix_world, dtype=np.float64)
        nn = len(o.data.vertices)
        bb = np.empty(nn * 3, dtype=np.float64)
        if o is body:
            o.data.shape_keys.key_blocks[0].data.foreach_get("co", bb)
        else:
            o.data.vertices.foreach_get("co", bb)
        ww = bb.reshape(nn, 3) @ mo[:3, :3].T + mo[:3, 3]
        tri = []
        for p in o.data.polygons:
            vs = list(p.vertices)
            for k in range(1, len(vs) - 1):
                tri.append((vs[0], vs[k], vs[k + 1]))
        bvhs.append((o.name,
                     BVHTree.FromPolygons([tuple(x) for x in ww], tri,
                                          all_triangles=True)))

    rep = {"schema": "af-forearm-skin-edges/1", "read_only": True,
           "candidate": Path(args["candidate"]).parent.name,
           "intact_arm_skin_p90_deg": round(ref_p90, 3),
           "fold_threshold_deg": FOLD_DEG,
           "counts": {}, "edges": []}

    for r0 in flagged:
        a, b = r0["edge"]
        mid = (w[a] + w[b]) * 0.5
        nrm = fn[r0["faces"][0]] + fn[r0["faces"][1]]
        ln = np.linalg.norm(nrm)
        nrm = nrm / ln if ln > 1e-9 else fn[r0["faces"][0]]
        side = min(("Left", "Right"),
                   key=lambda s2: abs(cyl(mid, *limb_frame(arm, M, s2))[1][0]))
        st, rr, _tt = cyl(mid, *limb_frame(arm, M, side))
        vis = {}
        for vn in VIEWS:
            dv = np.array(cams["wrist"][side]["dirs"][vn], dtype=np.float64)
            dv = dv / np.linalg.norm(dv)
            towards = -dv
            if float(nrm @ towards) <= 0.0:
                vis[vn] = "back_facing"
                continue
            origin = mid + nrm * 0.0006
            blocked = None
            for nm, bv in bvhs:
                hit = bv.ray_cast(Vector(origin), Vector(towards), 3.0)
                if hit[0] is not None:
                    blocked = nm
                    break
            vis[vn] = "visible" if blocked is None \
                else ("occluded_by_%s" % blocked)
        r0["visibility"] = vis
        rep["edges"].append({
            "verts": [int(a), int(b)], "deg": round(r0["deg"], 2),
            "kind": r0["kind"], "mark": r0["mark"], "side": side,
            "station_mm": round(float(st[0]), 2),
            "radius_mm": round(float(rr[0]), 2),
            "visibility": vis,
            "visible_on_any_review_camera": any(
                v == "visible" for v in vis.values())})

    vis_any = [e for e in rep["edges"] if e["visible_on_any_review_camera"]]
    rep["counts"] = {
        "flagged": len(rep["edges"]),
        "red_folds_over_%.0f_deg" % FOLD_DEG: sum(
            1 for e in rep["edges"] if e["mark"] == "red"),
        "orange_rim_over_intact_p90": sum(
            1 for e in rep["edges"] if e["mark"] == "orange"),
        "visible_on_at_least_one_review_camera": len(vis_any),
        "visible_red": sum(1 for e in vis_any if e["mark"] == "red"),
        "visible_orange": sum(1 for e in vis_any if e["mark"] == "orange"),
        "by_side": {s: sum(1 for e in vis_any if e["side"] == s)
                    for s in ("Left", "Right")},
        "visible_station_span_mm": (
            [round(min(e["station_mm"] for e in vis_any), 1),
             round(max(e["station_mm"] for e in vis_any), 1)]
            if vis_any else None)}

    # ---- the overlay: a coloured ribbon per flagged edge -------------
    verts, faces, cols = [], [], []
    for r0 in flagged:
        a, b = r0["edge"]
        pa, pb = w[a], w[b]
        d = pb - pa
        ln = np.linalg.norm(d)
        if ln < 1e-9:
            continue
        d /= ln
        nrm = fn[r0["faces"][0]] + fn[r0["faces"][1]]
        m = np.linalg.norm(nrm)
        nrm = nrm / m if m > 1e-9 else fn[r0["faces"][0]]
        perp = np.cross(d, nrm)
        m = np.linalg.norm(perp)
        if m < 1e-9:
            continue
        perp /= m
        off = nrm * (RIBBON_LIFT_MM / 1000.0)
        hw = perp * (RIBBON_HALF_MM / 1000.0)
        i0 = len(verts)
        verts.extend([pa + off - hw, pa + off + hw,
                      pb + off + hw, pb + off - hw])
        faces.append((i0, i0 + 1, i0 + 2, i0 + 3))
        cols.append(0 if r0["mark"] == "red" else 1)
    ov = bpy.data.meshes.new("RefusingEdges")
    ov.from_pydata([tuple(v) for v in verts], [], faces)
    mr = bpy.data.materials.new("EDGE_red")
    mr.diffuse_color = (0.98, 0.10, 0.08, 1.0)
    mo = bpy.data.materials.new("EDGE_orange")
    mo.diffuse_color = (1.0, 0.62, 0.05, 1.0)
    ov.materials.append(mr)
    ov.materials.append(mo)
    ov.polygons.foreach_set("material_index",
                            np.array(cols, dtype=np.int32))
    ov.polygons.foreach_set("use_smooth",
                            np.zeros(len(faces), dtype=np.int32))
    ov.update()
    ovo = bpy.data.objects.new("RefusingEdges", ov)
    bpy.context.collection.objects.link(ovo)

    grey = bpy.data.materials.new("OV_grey")
    grey.diffuse_color = (0.72, 0.72, 0.76, 1.0)
    gold = bpy.data.materials.new("OV_garment")
    gold.diffuse_color = (0.40, 0.40, 0.44, 1.0)
    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(
            gold if o.name.startswith("ForearmGarment_") else grey)
        o.data.polygons.foreach_set(
            "material_index", np.zeros(len(o.data.polygons),
                                       dtype=np.int32))
        o.data.polygons.foreach_set(
            "use_smooth", np.ones(len(o.data.polygons), dtype=np.int32))
        o.data.update()

    sc = bpy.context.scene
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.view_settings.view_transform = "Standard"
    sc.display.shading.light = "STUDIO"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_shadows = False
    _shade(sc, "clay")
    sc.display.shading.color_type = "MATERIAL"
    cd = bpy.data.cameras.new("ov")
    cd.type = "ORTHO"
    cam = bpy.data.objects.new("ov", cd)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cd.clip_start, cd.clip_end = 0.005, 60.0
    for side in ("Left", "Right"):
        spec = cams["wrist"][side]
        tgt = np.array(spec["target"])
        for vn in VIEWS:
            dv = np.array(spec["dirs"][vn], dtype=np.float64)
            look_at(Matrix, Vector, cam, tgt + dv * 6.0, tgt)
            cd.ortho_scale = spec["ortho"]
            sc.render.filepath = str(
                out_dir / ("EDGEMAP__%s_%s.png" % (side.lower(), vn)))
            bpy.ops.render.render(write_still=True)

    (out_dir / "refusing-edges.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"counts": rep["counts"],
                      "intact_p90": rep["intact_arm_skin_p90_deg"],
                      "worst": sorted(rep["edges"],
                                      key=lambda e: -e["deg"])[:10]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
