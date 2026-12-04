"""Gate the simple forearm assembly, including at pose. Read-only.

The rule this build exists to satisfy is visual and absolute: no
procedurally made surface may be visible outside a garment rim. So the
substrate is painted a unique colour and COUNTED IN PIXELS from every
review camera, at neutral and at 45, 90 and 120 degrees of elbow
flexion. A seam that is covered at rest and opens at 90 is a failure.

    blender --background --python \\
        blender_scripts/qa/forearm_simple_gate.py -- \\
        --candidate <x.blend> --b <B.blend> --frozen <json> \\
        --cameras <cameras.json> --out <dir>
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
from forearm_skin_diagnose import object_digest  # noqa
from showcase_compare_board import look_at  # noqa

VIEWS = ("front", "outer", "back", "three_quarter")
POSES = (0.0, 45.0, 90.0, 120.0)
RES = 900
ENV_R_MM = 80.0
ENV_S_MM = (20.0, 250.0)
SUB_RGB = (1.0, 0.0, 1.0)
STATIONS = np.arange(60.0, 215.0, 2.5)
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


def main() -> int:  # noqa: C901
    import bpy
    from mathutils import Vector, Matrix
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cams = json.loads(Path(args["cameras"]).read_text(encoding="utf-8"))
    frozen = json.loads(
        Path(args["frozen"]).read_text(encoding="utf-8"))["frozen"]

    bpy.ops.wm.open_mainfile(filepath=str(Path(args["b"]).resolve()),
                             load_ui=False)
    bbody = max((o for o in bpy.data.objects if o.type == "MESH"),
                key=lambda o: len(o.data.polygons))
    bn = len(bbody.data.vertices)
    bbuf = np.empty(bn * 3, dtype=np.float64)
    bbody.data.shape_keys.key_blocks[0].data.foreach_get("co", bbuf)
    bmw = np.array(bbody.matrix_world, dtype=np.float64)
    bw0 = bbuf.reshape(bn, 3) @ bmw[:3, :3].T + bmw[:3, 3]
    b_keys = len(bbody.data.shape_keys.key_blocks)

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
    gar = {o.name[-1]: o for o in meshes
           if o.name.startswith("ForearmGarment_")}

    rep = {"schema": "af-forearm-simple-gate/1", "read_only": True,
           "candidate": Path(args["candidate"]).parent.name,
           "checks": {}, "refusals": [],
           "approves": "NOTHING. A numeric PASS is not a visual PASS."}

    # 1. one garment per side, reused unchanged
    ent = {}
    for side in ("Left", "Right"):
        o = gar.get(side[0])
        if o is None:
            rep["refusals"].append("%s garment is missing" % side)
            continue
        d = object_digest(o)
        pvg = [list(p.vertices) for p in o.data.polygons]
        nc = components(pvg, len(o.data.vertices))
        ent[side] = {"object": o.name, "faces": len(pvg),
                     "connected_components": nc, "digest_sha256": d,
                     "matches_frozen":
                         d == frozen.get(o.name, {}).get("digest_sha256")}
        if nc != 1:
            rep["refusals"].append("%s garment is %d components" % (side, nc))
        if not ent[side]["matches_frozen"]:
            rep["refusals"].append("%s garment is not the frozen one" % side)
    rep["checks"]["garment"] = ent
    if len(gar) != 2:
        rep["refusals"].append("%d garment objects, not 2" % len(gar))

    # 2. the old fused garment is gone from the arm
    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    me.shape_keys.key_blocks[0].data.foreach_get("co", vb)
    w = vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    pv = [list(p.vertices) for p in me.polygons]
    nf = len(pv)
    cen = np.array([w[q].mean(axis=0) for q in pv])
    cls = classes_per_material(bpy, body, mesh_arrays(body), 2)
    src = np.array([int(d.value) - 1
                    for d in me.attributes["af_source_face"].data],
                   dtype=np.int64)
    orig = np.array([int(d.value) - 1
                     for d in me.attributes["af_orig_index"].data],
                    dtype=np.int64)
    sub = np.where(src == -1)[0]
    frames = {s: limb_frame(arm, M, s) for s in ("Left", "Right")}
    onarm = np.zeros(nf, dtype=bool)
    for s in ("Left", "Right"):
        sA, rA, _t = cyl(cen, *frames[s])
        onarm |= ((rA <= ENV_R_MM) & (sA >= ENV_S_MM[0])
                  & (sA <= ENV_S_MM[1]))
    left = int((onarm & np.isin(cls, list(GARMENT_CLASSES))).sum())
    rep["checks"]["old_fused_garment"] = {
        "garment_class_faces_left_on_the_arm": left,
        "substrate_faces": int(len(sub))}
    if left:
        rep["refusals"].append(
            "%d garment-class faces remain on the arm" % left)

    # 3. every original vertex exactly where B has it
    keep = np.where(orig >= 0)[0]
    worst = float(np.linalg.norm(w[keep] - bw0[orig[keep]],
                                 axis=1).max()) * 1000.0
    b1, b2 = edge_census(pv)
    rep["checks"]["preservation"] = {
        "original_vertices": int(len(keep)),
        "max_move_mm": round(worst, 6),
        "shape_keys": len(me.shape_keys.key_blocks),
        "shape_keys_on_b": b_keys,
        "boundary_edges": b1, "non_manifold_edges": b2}
    if worst > 1e-4:
        rep["refusals"].append("an original vertex moved %.6f mm" % worst)
    if b1:
        rep["refusals"].append("%d boundary edges -- the body has holes"
                               % b1)
    if b2:
        rep["refusals"].append("%d non-manifold edges" % b2)
    if len(me.shape_keys.key_blocks) != b_keys:
        rep["refusals"].append("shape keys %d, B has %d"
                               % (len(me.shape_keys.key_blocks), b_keys))

    # 4. crossings: no body surface outside the garment
    bvh = {}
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
        bvh[o.name] = BVHTree.FromPolygons([tuple(x) for x in ww], tri,
                                           all_triangles=True)
    rep["checks"]["crossings"] = {}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = frames[side]
        gname = "ForearmGarment_%s" % side[0]
        cross = 0
        stacked = 0
        for st in STATIONS:
            for k in range(SECTORS):
                th = 2 * np.pi * k / SECTORS
                o0 = hh + prox * (st / 1000.0)
                dv = e1 * np.cos(th) + e2 * np.sin(th)

                def hits(nm):
                    out, t = [], 0.0
                    for _ in range(8):
                        h = bvh[nm].ray_cast(Vector(o0 + dv * t),
                                             Vector(dv), 0.30)
                        if h[0] is None:
                            break
                        t += h[3] + 1e-5
                        out.append(t)
                    return out
                gh, bh = hits(gname), hits(body.name)
                if len(gh) > 2:
                    stacked += 1
                if gh and bh and max(bh) > min(gh):
                    cross += 1
        rep["checks"]["crossings"][side] = {
            "samples": len(STATIONS) * SECTORS,
            "body_outside_the_garment": cross,
            "stacked_garment_samples": stacked}
        if cross:
            rep["refusals"].append(
                "%s: %d samples put body surface outside the garment"
                % (side, cross))
        if stacked:
            rep["refusals"].append("%s: %d stacked garment samples"
                                   % (side, stacked))

    # 5. substrate visible pixels, at every pose and every camera
    for o in meshes:
        me2 = o.data
        me2.materials.clear()
        if o is body:
            grey = bpy.data.materials.new("G_body")
            grey.diffuse_color = (0.72, 0.72, 0.76, 1.0)
            magenta = bpy.data.materials.new("G_substrate")
            magenta.diffuse_color = SUB_RGB + (1.0,)
            me2.materials.append(grey)
            me2.materials.append(magenta)
            me2.polygons.foreach_set(
                "material_index", np.where(src == -1, 1, 0).astype(np.int32))
        else:
            m = bpy.data.materials.new("G_%s" % o.name)
            m.diffuse_color = (0.30, 0.30, 0.34, 1.0)
            me2.materials.append(m)
            me2.polygons.foreach_set(
                "material_index",
                np.zeros(len(me2.polygons), dtype=np.int32))
        me2.update()

    sc = bpy.context.scene
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.view_settings.view_transform = "Standard"
    sc.display.shading.light = "FLAT"
    sc.display.shading.color_type = "MATERIAL"
    sc.display.shading.show_shadows = False
    cd = bpy.data.cameras.new("sg")
    cd.type = "ORTHO"
    cam = bpy.data.objects.new("sg", cd)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cd.clip_start, cd.clip_end = 0.005, 60.0

    vis = {}
    for side in ("Left", "Right"):
        pb = arm.pose.bones.get("%sLowerArm" % side)
        if pb is not None:
            pb.rotation_mode = "XYZ"
        for ang in POSES:
            if pb is not None:
                pb.rotation_euler = (np.radians(ang), 0.0, 0.0)
            bpy.context.view_layer.update()
            spec = cams["wrist"][side]
            tgt = np.array(spec["target"])
            worst_px = 0
            per = {}
            for vn in VIEWS:
                dv = np.array(spec["dirs"][vn], dtype=np.float64)
                look_at(Matrix, Vector, cam, tgt + dv * 6.0, tgt)
                cd.ortho_scale = spec["ortho"]
                p = out_dir / ("POSE__%s_%s_%03d.png"
                               % (side.lower(), vn, int(ang)))
                sc.render.filepath = str(p)
                bpy.ops.render.render(write_still=True)
                im = bpy.data.images.load(str(p))
                px = np.array(im.pixels[:], dtype=np.float32).reshape(-1, 4)
                bpy.data.images.remove(im)
                hit = ((px[:, 3] > 0.5) & (px[:, 0] > 0.75)
                       & (px[:, 1] < 0.35) & (px[:, 2] > 0.75))
                per[vn] = int(hit.sum())
                worst_px = max(worst_px, int(hit.sum()))
            vis.setdefault(side, {})["%03d" % int(ang)] = {
                "per_view_substrate_pixels": per, "worst": worst_px}
            if worst_px:
                rep["refusals"].append(
                    "%s at %d deg: %d substrate pixels are visible"
                    % (side, int(ang), worst_px))
        if pb is not None:
            pb.rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()
    rep["checks"]["substrate_visibility"] = {
        "rule": ("zero substrate pixels from every review camera at "
                 "every pose"),
        "poses_deg": list(POSES), "views": list(VIEWS), "by_side": vis}

    rep["verdict"] = "PASS" if not rep["refusals"] else "REFUSED"
    (out_dir / "simple-gate.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": rep["verdict"],
                      "refusals": rep["refusals"],
                      "checks": {k: v for k, v in rep["checks"].items()
                                 if k != "substrate_visibility"},
                      "substrate": vis}, indent=2))
    return 0 if not rep["refusals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
