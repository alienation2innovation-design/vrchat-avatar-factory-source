"""Six matched diagnostic treatments of the forearm skin, and the
comparison board. Read-only.

    --treatments   smooth clay, flat clay, wireframe, normals,
                   textured with the normal map disconnected, and
                   source-face / created-face id
    --compare      one subject per invocation, for
                   [MESHY TARGET | CURRENT REJECTED | SKIN-CORRECTED |
                    WIREFRAME]

Matched means the same camera arithmetic for every treatment and every
subject, so a difference in the picture is a difference in the mesh.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_board.py -- \\
        --blend <x.blend> --tag <NAME> --out <dir> \\
        [--cameras <cameras.json>] [--offset "[x,y,z]"] \\
        [--only <treatment>]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from showcase_compare_board import look_at, _shade  # noqa

VIEWS = ("front", "outer", "back", "three_quarter")
RES = 1000
ORTHO_WRIST = 0.26

TREATMENTS = ("clay_smooth", "clay_flat", "wireframe", "normals",
              "textured", "textured_no_normalmap",
              "source_authority_normal", "faceid")


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def frames_of(arm, M):
    out = {}
    for side in ("Left", "Right"):
        hh = np.array(arm.data.bones["%sHand" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        lh = np.array(arm.data.bones["%sLowerArm" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        ax = (hh - lh) / np.linalg.norm(hh - lh)
        out[side] = (hh, -ax)
    return out


def main() -> int:  # noqa: C901
    import bpy
    from mathutils import Vector, Matrix

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args["tag"]
    only = args.get("only")

    bpy.ops.wm.open_mainfile(filepath=str(Path(args["blend"]).resolve()),
                             load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]

    cams = json.loads(Path(args["cameras"]).read_text(encoding="utf-8")) \
        if args.get("cameras") else None
    if cams is None:
        arm = arms[0]
        M = np.array(arm.matrix_world, dtype=np.float64)
        cams = {"wrist": {}, "character": {}}
        for side, (hh, prox) in frames_of(arm, M).items():
            tgt = hh + prox * 0.100
            outw = np.array([1.0, 0.0, 0.0]) if side == "Left" \
                else np.array([-1.0, 0.0, 0.0])
            cams["wrist"][side] = {
                "target": tgt.tolist(),
                "dirs": {"front": [0.0, -1.0, 0.0],
                         "outer": outw.tolist(),
                         "back": [0.0, 1.0, 0.0],
                         "three_quarter": [-0.7, -0.7, 0.0]},
                "ortho": ORTHO_WRIST}
        pts = np.concatenate([
            np.array([v.co[:] for v in o.data.vertices])
            @ np.array(o.matrix_world)[:3, :3].T
            + np.array(o.matrix_world)[:3, 3] for o in meshes])
        c2 = (pts.min(axis=0) + pts.max(axis=0)) * 0.5
        sp2 = float((pts.max(axis=0) - pts.min(axis=0)).max())
        cams["character"] = {"centre": c2.tolist(), "span": sp2,
                             "ortho": sp2 * 1.05}
        (out_dir / "cameras.json").write_text(
            json.dumps(cams, indent=2) + "\n", encoding="utf-8",
            newline="\n")

    if args.get("offset"):
        off = np.array(json.loads(args["offset"]), dtype=np.float64)
        for o in meshes:
            o.location = (o.location[0] + off[0], o.location[1] + off[1],
                          o.location[2] + off[2])
        bpy.context.view_layer.update()

    sc = bpy.context.scene
    sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.film_transparent = True
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.file_format = "PNG"
    cd = bpy.data.cameras.new("sb")
    cd.type = "ORTHO"
    cam = bpy.data.objects.new("sb", cd)
    bpy.context.collection.objects.link(cam)
    sc.camera = cam
    cd.clip_start, cd.clip_end = 0.005, 60.0

    body = max(meshes, key=lambda o: len(o.data.polygons))
    saved_mats = {o.name: [m for m in o.data.materials] for o in meshes}
    saved_mi = {}
    for o in meshes:
        mi = np.empty(len(o.data.polygons), dtype=np.int32)
        o.data.polygons.foreach_get("material_index", mi)
        saved_mi[o.name] = mi

    def restore():
        for o in meshes:
            o.data.materials.clear()
            for m in saved_mats[o.name]:
                o.data.materials.append(m)
            o.data.polygons.foreach_set("material_index", saved_mi[o.name])
            o.data.update()

    def shoot(treat):
        for side in ("Left", "Right"):
            spec = cams["wrist"][side]
            tgt = np.array(spec["target"])
            for vn in VIEWS:
                dv = np.array(spec["dirs"][vn])
                look_at(Matrix, Vector, cam, tgt + dv * 6.0, tgt)
                cd.ortho_scale = spec["ortho"]
                sc.render.filepath = str(
                    out_dir / ("%s__%s_%s__%s.png"
                               % (tag, side.lower(), vn, treat)))
                bpy.ops.render.render(write_still=True)
        ch = cams["character"]
        c2 = np.array(ch["centre"])
        for vn, dv in (("front", np.array([0.0, -1.0, 0.0])),
                       ("three_quarter", np.array([-0.7, -0.7, 0.0]))):
            look_at(Matrix, Vector, cam, c2 + dv * (ch["span"] * 4.0 + 1.2),
                    c2)
            cd.ortho_scale = ch["ortho"]
            sc.render.filepath = str(
                out_dir / ("%s__character_%s__%s.png" % (tag, vn, treat)))
            bpy.ops.render.render(write_still=True)

    def workbench(light, color_type, wire=False):
        sc.render.engine = "BLENDER_WORKBENCH"
        sc.view_settings.view_transform = "Standard"
        sc.display.shading.show_shadows = False
        sc.display.shading.light = light
        sc.display.shading.color_type = color_type
        sc.display.shading.show_object_outline = False
        sc.display.shading.show_xray = False
        try:
            sc.display.shading.show_cavity = False
        except AttributeError:
            pass
        for o in meshes:
            o.show_wire = wire
            o.show_all_edges = wire

    want = TREATMENTS if not only else (only,)

    if "clay_smooth" in want:
        for o in meshes:
            o.data.polygons.foreach_set(
                "use_smooth",
                np.ones(len(o.data.polygons), dtype=np.int32))
            o.data.update()
        workbench("STUDIO", "SINGLE")
        _shade(sc, "clay")
        shoot("clay_smooth")

    if "clay_flat" in want:
        for o in meshes:
            o.data.polygons.foreach_set(
                "use_smooth",
                np.zeros(len(o.data.polygons), dtype=np.int32))
            o.data.update()
        workbench("STUDIO", "SINGLE")
        _shade(sc, "clay")
        shoot("clay_flat")

    if "wireframe" in want:
        # Neither show_wire nor Workbench's WIREFRAME shading type
        # reaches an F12 render -- both are viewport overlays. A
        # Wireframe MODIFIER is real geometry and does.
        dups = []
        for o in list(meshes):
            d = o.copy()
            d.data = o.data.copy()
            d.name = "WF_" + o.name
            bpy.context.collection.objects.link(d)
            for m in list(d.modifiers):
                d.modifiers.remove(m)
            wfm = d.modifiers.new("WF", "WIREFRAME")
            wfm.thickness = 0.0007
            wfm.use_replace = True
            wfm.use_boundary = True
            mat = bpy.data.materials.new("WF_line")
            mat.diffuse_color = (0.08, 0.08, 0.10, 1.0)
            d.data.materials.clear()
            d.data.materials.append(mat)
            d.data.polygons.foreach_set(
                "material_index",
                np.zeros(len(d.data.polygons), dtype=np.int32))
            d.data.update()
            o.hide_render = True
            dups.append(d)
        workbench("FLAT", "MATERIAL")
        shoot("wireframe")
        for d in dups:
            bpy.data.objects.remove(d, do_unlink=True)
        for o in meshes:
            o.hide_render = False

    if "normals" in want:
        # face normal as colour, so a fold reads as a colour break
        for o in meshes:
            me2 = o.data
            nf = len(me2.polygons)
            fn = np.empty(nf * 3, dtype=np.float64)
            me2.polygons.foreach_get("normal", fn)
            fn = fn.reshape(nf, 3)
            me2.materials.clear()
            cols = {}
            mi = np.empty(nf, dtype=np.int32)
            for i in range(nf):
                key = tuple(np.round((fn[i] * 0.5 + 0.5) * 12).astype(int))
                if key not in cols:
                    m = bpy.data.materials.new("N_%d" % len(cols))
                    m.diffuse_color = tuple(
                        float(x) / 12.0 for x in key) + (1.0,)
                    me2.materials.append(m)
                    cols[key] = len(cols)
                mi[i] = cols[key]
            me2.polygons.foreach_set("material_index", mi)
            me2.polygons.foreach_set(
                "use_smooth", np.zeros(nf, dtype=np.int32))
            me2.update()
        workbench("FLAT", "MATERIAL")
        shoot("normals")
        restore()

    if "faceid" in want:
        pal = [(0.95, 0.55, 0.45), (0.25, 0.75, 0.95),
               (0.95, 0.85, 0.30), (0.55, 0.55, 0.60)]
        att = body.data.attributes.get("af_source_face")
        src = np.array([int(d.value) - 1 for d in att.data],
                       dtype=np.int64) if att else None
        for o in meshes:
            me2 = o.data
            me2.materials.clear()
            if o is body and src is not None:
                for nm, c in (("original_body", pal[0]),
                              ("reconstructed_skin", pal[1])):
                    m = bpy.data.materials.new("F_" + nm)
                    m.diffuse_color = c + (1.0,)
                    me2.materials.append(m)
                me2.polygons.foreach_set(
                    "material_index",
                    np.where(src < 0, 1, 0).astype(np.int32))
            else:
                c = pal[2] if o.name.startswith("ForearmGarment_") \
                    else pal[3]
                m = bpy.data.materials.new("F_%s" % o.name)
                m.diffuse_color = c + (1.0,)
                me2.materials.append(m)
                me2.polygons.foreach_set(
                    "material_index",
                    np.zeros(len(me2.polygons), dtype=np.int32))
            me2.polygons.foreach_set(
                "use_smooth", np.zeros(len(me2.polygons), dtype=np.int32))
            me2.update()
        workbench("FLAT", "MATERIAL")
        shoot("faceid")
        restore()

    if "source_authority_normal" in want:
        # What the AUTHORITY looks like: the intact skin with its own
        # shipping normal map, and the reconstruction left flat. Any
        # detail in this frame is the source's; any ribbing that is in
        # the shipping frame and not in this one is the transfer's.
        att = body.data.attributes.get("af_source_face")
        if att is not None:
            src = np.array([int(d.value) - 1 for d in att.data],
                           dtype=np.int64)
            flat_mat = bpy.data.materials.new("SA_flat")
            flat_mat.use_nodes = True
            fb = next(nd for nd in flat_mat.node_tree.nodes
                      if nd.type == "BSDF_PRINCIPLED")
            fb.inputs["Base Color"].default_value = (0.36, 0.26, 0.37, 1.0)
            fb.inputs["Roughness"].default_value = 0.6
            body.data.materials.append(flat_mat)
            fslot = len(body.data.materials) - 1
            mi2 = np.empty(len(body.data.polygons), dtype=np.int32)
            body.data.polygons.foreach_get("material_index", mi2)
            mi2[src == -1] = fslot
            body.data.polygons.foreach_set("material_index", mi2)
            body.data.polygons.foreach_set(
                "use_smooth",
                np.ones(len(body.data.polygons), dtype=np.int32))
            body.data.update()
        sc.render.engine = "BLENDER_EEVEE_NEXT"
        sc.view_settings.view_transform = "Standard"
        wd2 = bpy.data.worlds.new("SA")
        wd2.use_nodes = True
        wd2.node_tree.nodes["Background"].inputs[0].default_value =             (0.55, 0.55, 0.58, 1.0)
        wd2.node_tree.nodes["Background"].inputs[1].default_value = 1.6
        sc.world = wd2
        shoot("source_authority_normal")
        restore()

    if "textured" in want:
        for o in meshes:
            o.data.polygons.foreach_set(
                "use_smooth",
                np.ones(len(o.data.polygons), dtype=np.int32))
            o.data.update()
        sc.render.engine = "BLENDER_EEVEE_NEXT"
        sc.view_settings.view_transform = "Standard"
        wd0 = bpy.data.worlds.new("SB0")
        wd0.use_nodes = True
        wd0.node_tree.nodes["Background"].inputs[0].default_value =             (0.55, 0.55, 0.58, 1.0)
        wd0.node_tree.nodes["Background"].inputs[1].default_value = 1.6
        sc.world = wd0
        shoot("textured")

    if "textured_no_normalmap" in want:
        for o in meshes:
            for m in o.data.materials:
                if not m or not m.use_nodes:
                    continue
                for nd in m.node_tree.nodes:
                    if nd.type != "BSDF_PRINCIPLED":
                        continue
                    sock = nd.inputs.get("Normal")
                    if sock is not None:
                        for lk in list(sock.links):
                            m.node_tree.links.remove(lk)
            o.data.polygons.foreach_set(
                "use_smooth",
                np.ones(len(o.data.polygons), dtype=np.int32))
            o.data.update()
        sc.render.engine = "BLENDER_EEVEE_NEXT"
        sc.view_settings.view_transform = "Standard"
        wd = bpy.data.worlds.new("SB")
        wd.use_nodes = True
        wd.node_tree.nodes["Background"].inputs[0].default_value = \
            (0.55, 0.55, 0.58, 1.0)
        wd.node_tree.nodes["Background"].inputs[1].default_value = 1.6
        sc.world = wd
        shoot("textured_no_normalmap")

    print(json.dumps({"tag": tag, "treatments": list(want),
                      "meshes": sorted(o.name for o in meshes)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
