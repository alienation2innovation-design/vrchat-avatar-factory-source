"""Hand repair 2 render: matched Left/Right hand renders in the PALM FRAME,
clay OR textured (READ ONLY; hr_render extended: fist, opposition poses,
--shading). Original docstring follows.

Matched Left/Right hand clay renders in the PALM FRAME (READ ONLY).

Stage args: --blend <path> --out-dir <dir> --tag <name>
            [--avatar lord-z] [--poses rest,pinch,grip] [--res 800]

Each side is photographed from its own palm frame (F = toward the
fingers = image up, N = palm normal, S = across the palm), so a Left
and a Right image of the same pose are matched by construction, not by
world camera. Views: `Nplus`, `Nminus` (the two faces of the palm plane)
and `Splus` (looking along the palm's S axis, the thumb-edge view that
shows how far the thumb sits out of the finger plane). Workbench, one
grey clay colour, fixed orthographic scale, no per-image framing.

The blend is opened in memory and never saved.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from blender_scripts.authoring.motion import common as motion_common  # noqa: E402
from blender_scripts.authoring.motion import deform as deform_mod  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import hand as hand_mod  # noqa: E402
from factory.motion import pinchboards  # noqa: E402

ORTHO = 0.26
#: The camera stands 0.6 m off the hand and clips everything nearer than
#: 0.5 m, so a torso or thigh between the lens and the palm is cut away
#: instead of filling the frame.
CAM_DIST, CLIP_NEAR, CLIP_FAR = 0.6, 0.5, 0.75


def setup(res, shading_mode="clay"):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    shading = scene.display.shading
    shading.light = "STUDIO"
    if shading_mode == "texture":
        shading.color_type = "TEXTURE"
    else:
        shading.color_type = "SINGLE"
        shading.single_color = (0.62, 0.62, 0.64)
    shading.show_cavity = True
    world = bpy.data.worlds[0] if bpy.data.worlds else bpy.data.worlds.new("w")
    scene.world = world
    world.color = (0.9, 0.9, 0.92)
    cam = bpy.data.objects.new("hr_cam", bpy.data.cameras.new("hr_cam"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = ORTHO
    cam.data.clip_start, cam.data.clip_end = CLIP_NEAR, CLIP_FAR
    bpy.context.scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def aim(cam, target, view_from, up):
    z = Vector(view_from).normalized()
    y = (Vector(up) - Vector(up).dot(z) * z).normalized()
    x = y.cross(z)
    cam.matrix_world = Matrix((x, y, z)).transposed().to_4x4()
    cam.location = Vector(target) + z * CAM_DIST
    bpy.context.view_layer.update()


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--poses", default="rest,pinch,grip,fist,opp")
    ap.add_argument("--res", type=int, default=800)
    ap.add_argument("--shading", default="clay", choices=("clay", "texture"))
    ap.add_argument("--views", default="Nplus,Nminus,Splus")
    ap.add_argument("--bend", default="elected",
                    choices=("elected", "anatomical"))
    a = ap.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=a.blend, load_ui=False)
    anatomy = motion_common.Anatomy.load(a.avatar, REPO_ROOT)
    armature = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    body = deform_mod.body_mesh()
    for obj in bpy.data.objects:
        if obj.type in ("MESH", "EMPTY", "CURVE") and obj != body:
            obj.hide_render = True
    cam = setup(a.res, a.shading)
    world = armature.matrix_world

    frames = {}
    for side in anatomy.sides:
        bones = records(armature, side)
        f = hand_mod.palm_frame(bones)
        frames[side] = {k: Vector(f[k]) for k in ("F", "S", "N")}
        frames[side]["centre"] = (Vector(f["knuckle_centroid"])
                                  + Vector(f["wrist"])) / 2.0

    def render(side, pose, view):
        fr = frames[side]
        target = world @ fr["centre"]
        n, s, f = (world.to_3x3() @ fr[k] for k in ("N", "S", "F"))
        views = {"Nplus": n, "Nminus": -n, "Splus": s}
        aim(cam, target, views[view], f)
        path = out / f"{a.tag}{'' if a.bend == 'elected' else '-anat'}_{a.shading}_{side}_{pose}_{view}.png"
        bpy.context.scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        return path

    poses = a.poses.split(",")
    written = []
    for side in anatomy.sides:
        digits = anatomy.digits_on(side)
        thumb = next(d for d in digits if hs.is_opposable(anatomy, d))
        fingers = [d for d in digits if d != thumb]
        hs._clear(armature)
        if a.bend == "anatomical":
            from blender_scripts.authoring.hand import hr2_bends
            bends = {d: hr2_bends.anatomical_bend(anatomy, armature, side, d)
                     for d in fingers}
        else:
            bends = {d: hs.measure_bend(anatomy, armature, side, d)
                     for d in fingers}
        hs._clear(armature)
        bends[thumb] = hs.measure_bend_toward(
            anatomy, armature, side, thumb,
            hs._tip_bone(anatomy, side, fingers[0]))
        for pose in poses:
            hs._clear(armature)
            if pose == "fist":
                # the gate's fist: every digit closed by measure_bend
                fb = {}
                for d in fingers + [thumb]:
                    hs._clear(armature)
                    fb[d] = (bends[d] if (a.bend == "anatomical"
                                          and d in fingers)
                             else hs.measure_bend(anatomy, armature, side, d))
                hs._clear(armature)
                for d in fingers + [thumb]:
                    hs._pose_digit(anatomy, armature, side, d, 1.0, fb[d])
            elif pose == "opp":
                # thumb alone, swept to the pinch table: the opposition arc
                spec = pinchboards.resolve_probe("pinch")
                hs._pose_digit_table(anatomy, armature, side, thumb,
                                     spec["curl"]["thumb"], bends[thumb])
            elif pose != "rest":
                spec = pinchboards.resolve_probe(pose)
                closed = hs.closed_digits(pose, spec, fingers)
                hs._pose_digit_table(anatomy, armature, side, thumb,
                                     spec["curl"]["thumb"], bends[thumb])
                for d in closed:
                    hs._pose_digit_table(anatomy, armature, side, d,
                                         spec["curl"]["finger"], bends[d])
            bpy.context.view_layer.update()
            for view in a.views.split(","):
                written.append(str(render(side, pose, view)))
        hs._clear(armature)
    print("<<<HRRENDER>>>" + str(len(written)) + "<<<END>>>")


if __name__ == "__main__":
    main()
