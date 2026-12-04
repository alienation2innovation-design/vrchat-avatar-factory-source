"""SHOW the pinch the Unity probe measured: the posed hand Unity skinned, the pad
regions it judged, and the closest pair it found.

Reads `<motion-probe-report>-pinch-poses.json` (written by MotionProbe.cs:
positions in Unity world metres, triangles, a region label per vertex) and the
report's `pinch.sides.<side>.best` (gap, penetration, closest points). Builds a
mesh per side in Blender -- Unity's left-handed Y-up frame mapped to Blender's
right-handed Z-up by (x, y, z) -> (x, z, y), a reflection, so the winding still
faces out -- colours it by region, marks the two closest points, and renders it
from the palm normal, the back of the hand and across the contact line.

Regions: grey hand; ORANGE thumb pad (Distal-dominant vertices); BLUE partner
pad (Distal-dominant triangles); light orange / light blue the rest of each
chain. Red and cyan spheres: the closest thumb / partner points.

    blender -b --factory-startup --python blender_scripts/qa/pinch_pose_board.py -- \
        --report <motion-probe-report.json> --poses <...-pinch-poses.json> --out <dir>

Read-only with respect to every candidate: it opens none.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

COLOURS = {0: (0.62, 0.62, 0.62), 2: (1.0, 0.45, 0.05), 3: (0.1, 0.35, 1.0),
           4: (1.0, 0.8, 0.55), 5: (0.6, 0.75, 1.0)}


def unity_to_blender(p):
    p = np.asarray(p, dtype=np.float64)
    return np.stack([p[..., 0], p[..., 2], p[..., 1]], axis=-1)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def main() -> int:
    import bpy
    from mathutils import Vector
    a = _args()
    report = json.loads(Path(a["report"]).read_text(encoding="utf-8"))
    poses = json.loads(Path(a["poses"]).read_text(encoding="utf-8"))
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    res = int(a.get("res", 900))
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "VERTEX"
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.film_transparent = False
    written = {}
    for side_doc in poses["sides"]:
        side = side_doc["side"]
        best = report["pinch"]["sides"][side]["best"]
        P = unity_to_blender(side_doc["positions"])
        tris = side_doc["triangles"]
        region = side_doc["region"]
        me = bpy.data.meshes.new("pinch_" + side)
        me.from_pydata([tuple(p) for p in P], [], [tuple(t) for t in tris])
        me.update()
        col = me.color_attributes.new("region", "FLOAT_COLOR", "POINT")
        for i, r in enumerate(region):
            col.data[i].color = (*COLOURS.get(int(r), COLOURS[0]), 1.0)
        for poly in me.polygons:
            poly.use_smooth = True
        ob = bpy.data.objects.new("pinch_" + side, me)
        scene.collection.objects.link(ob)
        markers = []
        for key, rgb in (("thumb_point", (1, 0, 0)), ("partner_point", (0, 1, 1))):
            loc = unity_to_blender(best[key])
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0012, location=Vector(loc))
            s = bpy.context.active_object
            sc = s.data.color_attributes.new("region", "FLOAT_COLOR", "POINT")
            for d in sc.data:
                d.color = (*rgb, 1.0)
            markers.append(s)
        # frame on the thumb + partner chains
        chain = P[[i for i, r in enumerate(region) if int(r) in (2, 3, 4, 5)]]
        centre = chain.mean(axis=0)
        span = float(np.linalg.norm(chain.max(axis=0) - chain.min(axis=0)))
        allp = P - P.mean(axis=0)
        normal = np.linalg.svd(allp, full_matrices=False)[2][2]
        tp, pp = unity_to_blender(best["thumb_point"]), unity_to_blender(best["partner_point"])
        line = pp - tp
        across = np.cross(normal, line if np.linalg.norm(line) > 1e-9 else np.array([1.0, 0, 0]))
        across /= max(np.linalg.norm(across), 1e-12)
        cam_data = bpy.data.cameras.new("cam")
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = span * 1.25
        cam = bpy.data.objects.new("cam", cam_data)
        scene.collection.objects.link(cam)
        scene.camera = cam
        for view, d in (("palm", normal), ("back", -normal), ("across_contact", across)):
            loc = centre + d * span * 3.0
            cam.location = Vector(loc)
            cam.rotation_euler = (Vector(centre) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
            path = out / ("%s_%s.png" % (side.lower(), view))
            scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)
            written["%s_%s" % (side, view)] = path.as_posix()
        for o in [ob, cam] + markers:
            bpy.data.objects.remove(o, do_unlink=True)
    summary = {"schema": "af-pinch-pose-board/1", "report": a["report"], "poses": a["poses"], "images": written,
               "legend": {"orange": "thumb pad (thumb Distal-dominant vertices)",
                          "blue": "partner pad (partner Distal-dominant triangles)",
                          "light orange / light blue": "rest of each chain", "grey": "rest of the hand",
                          "red / cyan spheres": "closest thumb / partner points"},
               "gaps": {s: report["pinch"]["sides"][s]["best"] for s in report["pinch"]["sides"]}}
    (out / "pinch-board.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("<<<PINCH_BOARD_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
