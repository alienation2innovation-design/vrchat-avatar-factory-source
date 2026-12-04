"""geom3 matched renders (READ ONLY; the blend is opened in memory, never saved).

Stage args (after --): <blend> <out_dir> <tag> --shading clay,flat,texture
    --poses rest,fist,little100,mid75 --views palm,dorsal,ulnar,hypo,knuckle --sides Left,Right --res 900

Cameras are built from the palm frame of each side (bones are identical in every
candidate, so a before/after pair is matched by construction). clay = smooth
shading as authored, flat = per-face normals (in memory), texture = the
authored material. Only the body mesh is rendered."""
import argparse, json, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
import bpy, numpy as np
from mathutils import Matrix, Vector
from blender_scripts.authoring.hand import geom3_lib as G
from factory.motion import hand as hand_mod
from blender_scripts.authoring.hand.hr_thumb_probe import records

ap = argparse.ArgumentParser()
ap.add_argument("blend"); ap.add_argument("out_dir"); ap.add_argument("tag")
ap.add_argument("--regions", required=True)
ap.add_argument("--shading", default="clay,flat")
ap.add_argument("--poses", default="rest,fist")
ap.add_argument("--views", default="palm,dorsal")
ap.add_argument("--sides", default="Left")
ap.add_argument("--res", type=int, default=900)
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])

c = G.Ctx(a.blend, a.regions)
body = c.mesh
for o in bpy.data.objects:
    if o.type in ("MESH", "EMPTY", "CURVE") and o != body:
        o.hide_render = True
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = scene.render.resolution_y = a.res
scene.render.image_settings.file_format = "PNG"
scene.render.film_transparent = False
sh = scene.display.shading
sh.light = "STUDIO"; sh.show_cavity = False
world = bpy.data.worlds[0] if bpy.data.worlds else bpy.data.worlds.new("w")
scene.world = world; world.color = (0.9, 0.9, 0.92)
cam = bpy.data.objects.new("g3cam", bpy.data.cameras.new("g3cam"))
cam.data.type = "ORTHO"; cam.data.clip_start, cam.data.clip_end = 0.5, 0.75
scene.collection.objects.link(cam); scene.camera = cam

POSES = {"rest": None, "fist": dict(G.CUSTOM_FIST)}
for a_ in (90, 100, 105, 110, 112, 115, 120):
    POSES[f"little{a_}"] = dict(G.CUSTOM_FIST, Little=(a_, 75, 45))
for a_ in (45, 64, 75, 90):
    POSES[f"mid{a_}"] = {"Middle": (a_, 0, 0)}

def frame(side):
    f = hand_mod.palm_frame(records(c.arm, side))
    F, S, N = (Vector(f[k]) for k in ("F", "S", "N"))
    centre = (Vector(f["knuckle_centroid"]) + Vector(f["wrist"])) / 2.0
    return F, S, N, centre, f

def aim(target, view_from, up, ortho):
    z = Vector(view_from).normalized()
    y = (Vector(up) - Vector(up).dot(z) * z).normalized()
    x = y.cross(z)
    cam.matrix_world = Matrix((x, y, z)).transposed().to_4x4()
    cam.location = Vector(target) + z * 0.6
    cam.data.ortho_scale = ortho
    bpy.context.view_layer.update()

def setshade(mode):
    for p in body.data.polygons:
        p.use_smooth = (mode != "flat")
    sh.color_type = "TEXTURE" if mode == "texture" else "SINGLE"
    sh.single_color = (0.62, 0.62, 0.64)

written = []
for side in a.sides.split(","):
    F, S, N, centre, fr = frame(side)
    # little-finger side of the palm is the +/-S direction toward the Little knuckle
    lk = Vector(c.bone[f"{side}LittleProximal"][0]); ik = Vector(c.bone[f"{side}IndexProximal"][0])
    sgn = 1.0 if (lk - ik).dot(S) > 0 else -1.0
    U = S * sgn                                   # toward the little finger (ulnar)
    mk = Vector(c.bone[f"{side}MiddleProximal"][0])
    hypo = (Vector(c.bone[f"{side}Hand"][0]) * 0.55 + lk * 0.45)
    cc = centre + F * 0.025
    VIEWS = {"palm": (cc, N, F, 0.32), "dorsal": (cc, -N, F, 0.32),
             "ulnar": (cc, U, F, 0.32),
             "hypo": (hypo + U * 0.01, N, F, 0.11),
             "hypoU": (hypo, U, F, 0.11),
             "knuckle": (mk, N, F, 0.09), "knuckleU": (mk, -U, F, 0.09)}
    for pose in a.poses.split(","):
        c.pose(POSES[pose] if pose in POSES else None)
        bpy.context.view_layer.update()
        for mode in a.shading.split(","):
            setshade(mode)
            for view in a.views.split(","):
                t, vf, up, ortho = VIEWS[view]
                aim(t, vf, up, ortho)
                path = Path(a.out_dir) / f"{a.tag}_{mode}_{side}_{pose}_{view}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                scene.render.filepath = str(path)
                bpy.ops.render.render(write_still=True)
                written.append(str(path))
print("<<<G3R>>>" + json.dumps(written) + "<<<END>>>")
