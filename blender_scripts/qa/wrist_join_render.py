"""Render the JOIN: the generated hand set on the live forearm.

WHAT THIS SHOWS. The generated hand is scaled by ONE uniform factor --
145.493 mm/unit, the scale that satisfies the live 122.998 mm Hand bone
span -- and its wrist ring is placed at the live Hand bone head, which
is the wrist joint. The live hand region is removed on an IN-MEMORY
COPY so the two are not overlaid.

The step is then whatever it is: 209.9 mm of generated wrist meeting
349.5 mm of live wrist on the left, 364.2 mm on the right.

NOTHING IS SAVED. The blend is opened, modified in memory, rendered and
discarded. No geometry is written, no shape key is set, no file is
overwritten. The vaulted GLB is read only.

NO ANISOTROPIC SCALE. One factor on all three axes, so what the picture
shows is the proportion difference and not a squash chosen to hide it.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.qa import wrist_interface_probe as W   # noqa: E402

#: mm per generated unit, from the Hand-bone fit. Uniform, on purpose.
SCALE_MM_PER_UNIT = 145.493

#: the generated wrist ring, as a fraction along its own principal axis
WRIST_T = 0.85

HAND_REGION = {"left": 7, "right": 8}

VIEWS = {
    "join_top":    (90.0, 55.0),
    "join_side":   (0.0, 8.0),
    "join_three_quarter": (45.0, 25.0),
}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _generated_frame(glb_path):
    """Load the GLB, weld it, and return its wrist ring frame.

    WELDED FIRST. On the raw export every UV seam breaks a contour, and
    the principal axis and the ring both come out of the contour
    structure -- so an unwelded read gives a wrist station that is not
    the wrist.
    """
    import bpy
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    new = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not new:
        raise SystemExit("the GLB carried no mesh")

    import bmesh
    for obj in new:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        extent = max(obj.dimensions)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                 dist=float(extent) * 1e-5)
        bm.to_mesh(obj.data)
        bm.free()

    pts = []
    for obj in new:
        m = np.asarray(obj.matrix_world)
        v = np.array([tuple(x.co) for x in obj.data.vertices],
                     dtype=np.float64)
        pts.append(v @ m[:3, :3].T + m[:3, 3])
    points = np.vstack(pts)

    centre = points.mean(axis=0)
    _u, _s, vt = np.linalg.svd(points - centre, full_matrices=False)
    axis = vt[0]
    proj = (points - centre) @ axis
    lo, hi = float(proj.min()), float(proj.max())

    # Orient so the FINGERS are at low t: the finger end is the end whose
    # cross-axis spread is smaller.
    rest = vt[1:]
    lo_w = float(np.abs((points[proj <= np.percentile(proj, 10)] - centre)
                        @ rest.T).max())
    hi_w = float(np.abs((points[proj >= np.percentile(proj, 90)] - centre)
                        @ rest.T).max())
    if lo_w > hi_w:
        axis, proj = -axis, -proj
        lo, hi = float(proj.min()), float(proj.max())

    level = lo + (hi - lo) * WRIST_T
    band = np.abs(proj - level) < (hi - lo) * 0.01
    ring_centre = points[band].mean(axis=0) if band.any() else centre
    return new, axis, ring_centre, (hi - lo)


def main() -> int:
    import bmesh
    import bpy

    args = _args()
    subject = Path(args["subject"])
    glb = Path(args["glb"])
    out_dir = Path(args["out"])
    side = args.get("side", "left")
    size = int(args.get("size", 1100))
    out_dir.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)

    body = bpy.data.objects.get("Beeruz_Body")
    armature = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    bones = W._bone_points(armature)
    hand_bone = f"{side.capitalize()}Hand"
    lower_bone = f"{side.capitalize()}LowerArm"
    origin = bones[hand_bone]["head"]
    direction = origin - bones[lower_bone]["head"]
    direction = direction / float(np.linalg.norm(direction))

    # --- remove the live hand, IN MEMORY ONLY ------------------------
    region = W._int_attribute(body, "lb_region")
    removed = 0
    if region is not None:
        bm = bmesh.new()
        bm.from_mesh(body.data)
        bm.verts.ensure_lookup_table()
        doomed = [bm.verts[i] for i, r in enumerate(region)
                  if int(r) == HAND_REGION[side] and i < len(bm.verts)]
        removed = len(doomed)
        bmesh.ops.delete(bm, geom=doomed, context="VERTS")
        bm.to_mesh(body.data)
        bm.free()
        body.data.update()

    # --- place the generated hand ------------------------------------
    objs, axis, ring_centre, span = _generated_frame(glb)
    scale = SCALE_MM_PER_UNIT / 1000.0

    # axis points fingertips -> wrist; the hand must extend DISTALLY, so
    # the fingertip direction (-axis) maps onto the arm's own direction.
    src = -np.asarray(axis, dtype=np.float64)
    dst = np.asarray(direction, dtype=np.float64)
    v = np.cross(src, dst)
    c = float(np.dot(src, dst))
    if np.linalg.norm(v) < 1e-12:
        rot = np.eye(3) if c > 0 else -np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))

    from mathutils import Matrix
    M = Matrix.Identity(4)
    for r in range(3):
        for col in range(3):
            M[r][col] = float(rot[r][col] * scale)
    offset = np.asarray(origin) - rot @ (np.asarray(ring_centre) * scale)
    for r in range(3):
        M[r][3] = float(offset[r])

    for obj in objs:
        obj.matrix_world = M @ obj.matrix_world

    # --- camera and light on the joint -------------------------------
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = size
    scene.render.resolution_y = size
    scene.render.film_transparent = False
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "SINGLE"
    shading.single_color = (0.62, 0.62, 0.64)

    cam_data = bpy.data.cameras.new("join_cam")
    cam = bpy.data.objects.new("join_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = float(args.get("lens", 50.0))

    # FRAME THE JOIN, slightly distal of the bone head so the live
    # forearm and the placed hand are both in shot. The step is at the
    # boundary, and a camera centred on the bone head puts half the
    # picture inside the arm.
    target = np.asarray(origin) + np.asarray(direction) * float(
        args.get("target_offset", 0.03))
    distance = float(args.get("distance", 0.95))
    written = []
    for name, (az, el) in VIEWS.items():
        a, e = math.radians(az), math.radians(el)
        eye = target + np.array([
            math.cos(e) * math.cos(a), math.cos(e) * math.sin(a),
            math.sin(e)]) * distance
        cam.location = tuple(float(x) for x in eye)
        look = target - eye
        look = look / np.linalg.norm(look)
        from mathutils import Vector
        cam.rotation_euler = Vector(
            (float(-look[0]), float(-look[1]), float(-look[2]))
        ).to_track_quat("Z", "Y").to_euler()
        path = out_dir / f"{name}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        written.append(path.name)

    report = {
        "schema": "af-h4-wrist-join-render/1",
        "side": side,
        "subject": {"path": subject.as_posix(),
                    "sha256": W.sha256_file(subject)},
        "glb": {"path": glb.as_posix(), "sha256": W.sha256_file(glb)},
        "uniform_scale_mm_per_unit": SCALE_MM_PER_UNIT,
        "anisotropic": False,
        "live_hand_vertices_removed_in_memory": removed,
        "nothing_saved": ("the blend was opened, modified in memory, "
                          "rendered and discarded; no file was written "
                          "except the PNGs and this report"),
        "expected_step": {
            "generated_wrist_mm": 209.9,
            "live_wrist_mm": {"left": 349.503, "right": 364.156},
            "generated_as_percent_of_live": {"left": 60, "right": 58}},
        "views": written,
    }
    (out_dir / "join.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"removed": removed, "views": written}))
    print("<<<WRIST_JOIN_RENDER_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
