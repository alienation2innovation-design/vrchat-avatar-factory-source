"""z-blender-1: deterministic review renders.

Workbench, orthographic, fixed cameras, flat studio light. Solid shading
rather than the texture, because this review is about ANATOMY: a texture
hides a silhouette and the build Gary rejected passed 18 numeric gates
while looking wrong.

Poses:
  tpose  -- the rig's rest pose, unmodified
  hang   -- the concept sheet's relaxed hang (arms down, ~15 deg splay),
            which is the pose the arm spec's section 6 silhouette
            acceptance test is defined in. It is a POSE, not an edit:
            nothing is saved.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Euler, Quaternion

SRC = Path(sys.argv[sys.argv.index("--src") + 1])
OUTDIR = Path(sys.argv[sys.argv.index("--outdir") + 1])
TAG = sys.argv[sys.argv.index("--tag") + 1]
POSE = sys.argv[sys.argv.index("--pose") + 1] if "--pose" in sys.argv else "tpose"
RES = int(sys.argv[sys.argv.index("--res") + 1]) if "--res" in sys.argv else 900

bpy.ops.wm.open_mainfile(filepath=str(SRC))
arm_ob = next(o for o in bpy.data.objects if o.type == "ARMATURE")

scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = RES
scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.render.film_transparent = False
sh = scene.display.shading
sh.light = "STUDIO"
sh.color_type = "SINGLE"
sh.single_color = (0.72, 0.70, 0.68)
sh.show_cavity = True
sh.cavity_type = "BOTH"
sh.show_shadows = False
scene.display.render_aa = "8"


def pose_hang():
    """Rotate each UpperArm from the T-pose down to a relaxed hang."""
    bpy.context.view_layer.objects.active = arm_ob
    bpy.ops.object.mode_set(mode="POSE")
    # local Y runs ALONG a bone, so the armature-space axis must be
    # converted into each bone's own rest frame or the arm twists
    # instead of lowering.
    bl = arm_ob.data.bones

    def local_axis(bone_name, world_axis):
        m = bl[bone_name].matrix_local.to_3x3().inverted()
        return (m @ world_axis).normalized()

    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        for bone_name, deg in ((side + "UpperArm", 75.0),
                               (side + "LowerArm", 6.0)):
            pb = arm_ob.pose.bones[bone_name]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion(
                local_axis(bone_name, Vector((0.0, 1.0, 0.0))),
                math.radians(deg) * sign)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


if POSE == "hang":
    pose_hang()

# ---- camera ---------------------------------------------------------
cam_data = bpy.data.cameras.new("z_cam")
cam_data.type = "ORTHO"
cam = bpy.data.objects.new("z_cam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam


def look(target: Vector, direction: Vector, ortho: float, dist=6.0):
    d = direction.normalized()
    cam.location = target + d * dist
    # point -Z at the target, +Y up
    z = d
    up = Vector((0.0, 0.0, 1.0))
    if abs(z.dot(up)) > 0.999:
        up = Vector((0.0, 1.0, 0.0))
    x = up.cross(z).normalized()
    y = z.cross(x).normalized()
    m = [[x.x, y.x, z.x, 0.0], [x.y, y.y, z.y, 0.0],
         [x.z, y.z, z.z, 0.0], [0.0, 0.0, 0.0, 1.0]]
    from mathutils import Matrix
    cam.matrix_world = (Matrix.Translation(cam.location)
                        @ Matrix(m).to_3x3().to_4x4())
    cam_data.ortho_scale = ortho


bones = arm_ob.data.bones
mid = Vector((0.0, 0.0, 0.95))
lsh = Vector(bones["LeftUpperArm"].head_local)
lhand = Vector(bones["LeftHand"].head_local)
larm_mid = (lsh + lhand) * 0.5
lknuck = Vector(bones["LeftMiddleProximal"].head_local)

FRONT = Vector((0.0, -1.0, 0.0))
SIDE = Vector((1.0, 0.0, 0.0))
TQ = Vector((-0.70, -0.71, 0.0))

shots = [
    ("front", mid, FRONT, 2.05),
    ("threequarter", mid, TQ, 2.05),
    ("side", mid, SIDE, 2.05),
    ("arm-closeup-front", larm_mid, FRONT, 0.75),
    ("arm-closeup-top", larm_mid, Vector((0.0, 0.0, 1.0)), 0.75),
    ("shoulder-closeup", lsh + Vector((0.03, 0, 0.02)), FRONT, 0.42),
    ("hand-closeup", lknuck, FRONT, 0.34),
    ("hand-closeup-dorsal", lknuck, Vector((0.0, 0.0, 1.0)), 0.34),
]

OUTDIR.mkdir(parents=True, exist_ok=True)
written = []
for name, target, direction, ortho in shots:
    look(target, direction, ortho)
    path = OUTDIR / f"{TAG}__{POSE}__{name}.png"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    written.append(str(path))

print("RENDERED", json.dumps(written))
