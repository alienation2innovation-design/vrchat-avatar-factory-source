"""F9 -- the five review sheets, plus a diagnostic the numbers need.

Four of the sheets are the ones the brief names. The fifth thing here
is not a beauty shot: FLIP, which paints every face whose normal
reverses against rest in red over the clay. The QA stage counts those
faces, but a count cannot tell a reviewer whether 69 reversed faces are
an invisible crease inside a fold or a lip turning inside out. Painting
them settles it.

The expression sheet is rendered TEXTURED, because the question it has
to answer -- "is this still Lord Beeruz?" -- is about identity. Every
other sheet is clay, because their questions are about form, and a
lavender-on-lavender mouth interior reads as a hole in a texture pass.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import boards  # noqa: E402
from blender_scripts.authoring.lb_face import (common, f2_qa,  # noqa: E402
                                               shapelib)

#: The three-point rig is aimed at the body centre and is far too hot
#: on a head-sized crop: at -0.7 the clay rendered as flat white and
#: no form was readable at all.
CLAY_EXPOSURE = -3.4
PANEL_PX = 560
CLOSE_PX = 760

#: Clay colours. The shell is deliberately dull so the parts inside the
#: mouth read against it; teeth and tongue are the two things the
#: close-up sheet exists to show.
CLAY = {
    common.SHELL: (0.130, 0.125, 0.120),
    common.EYE_L: (0.400, 0.400, 0.420),
    common.EYE_R: (0.400, 0.400, 0.420),
    common.TEETH_UP: (0.620, 0.600, 0.560),
    common.TEETH_LO: (0.520, 0.505, 0.470),
    common.TONGUE: (0.360, 0.110, 0.120),
}

VIEWS = {
    "front": (0.0, -1.0, 0.0),
    "three_quarter": (-0.7071, -0.7071, 0.0),
    "profile": (-1.0, 0.0, 0.0),
}


def clay_material(name, rgb):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = material.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    return material


def paint_clay(objects):
    for name, obj in objects.items():
        obj.data.materials.clear()
        obj.data.materials.append(clay_material(f"lb_clay_{name}",
                                                CLAY[name]))


def shoot(objects, bounds, pose, view, *, focus_z, span, px, exposure,
          path, hide=(), offset_y=0.0):
    """Render one pose.

    ``offset_y`` matters more than it looks. ``make_camera`` centres on
    the bounding box in every axis ``focus_z`` does not override, and
    the body's Y midpoint sits ~124 mm BEHIND the muzzle -- the tail
    pulls it back. A front view never notices, because Y is the view
    axis. A three-quarter or profile crop does: at a 219 mm span the
    mouth was pushed to the edge of frame, and the cutaway pass rendered
    an empty black square because the teeth were outside it entirely.
    """
    for name, obj in objects.items():
        obj.hide_render = name in hide
    f2_qa.set_values(objects, pose)
    cam, _ = common.make_camera(bounds, VIEWS[view], focus_z=focus_z,
                                span=span, offset_y=offset_y,
                                name="lb_face_cam")
    rendered = common.render_to(path, cam, px=px, exposure=exposure)
    bpy.data.objects.remove(cam, do_unlink=True)
    for obj in objects.values():
        obj.hide_render = False
    return boards.load_png(rendered)[:, :, :3]


def caption(image, index, total, rgb):
    width = image.shape[1]
    bar = boards.label_bar(width, 34, [(index / total,
                                        (index + 1) / total, rgb)])
    return np.concatenate([image, bar], axis=0)


def sheet(out_dir, label, panels, columns, records, extra=None):
    board = out_dir / "boards"
    path = boards.save_png(board / f"{label}_sheet.png",
                           boards.grid(panels, columns=columns))
    entry = {"sheet": path, "columns": columns, "reading_order": records}
    if extra:
        entry.update(extra)
    return entry


def flip_polygons(shell, basis, triangles, poly_index, rest_normal, valid,
                  objects, pose):
    f2_qa.set_values(objects, pose)
    coords = f2_qa.evaluate(shell)
    normal, _ = f2_qa.face_normals(coords, triangles)
    bad = np.zeros(len(triangles), dtype=bool)
    bad[valid] = (normal * rest_normal).sum(axis=1)[valid] < 0
    del basis
    return sorted({int(p) for p in poly_index[bad]})


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    px = int(job.get("px", PANEL_PX))
    started = time.time()

    common.open_stage(out_dir / "stages" / "f1_shapes.blend")
    objects = {name: bpy.data.objects[name] for name in common.MESH_ORDER}
    shell = objects[common.SHELL]
    rig = bpy.data.objects[common.ARMATURE]
    bounds = common.world_bounds(list(objects.values()))
    height = bounds["height_z_m"]
    common.setup_world()
    common.add_lights(bounds)

    # Landmarks decide where the cameras point. A hard-coded head height
    # would silently drift the day the proportions change.
    land = json.loads((out_dir / "f0_landmarks.json")
                      .read_text(encoding="utf-8"))
    eye_z = float(land["eyes"]["Left"]["centre"][2])
    mouth_z = float(land["mouth"]["centre"][2])
    head_focus = ((eye_z + mouth_z) / 2 + 0.035) / height
    eye_focus = eye_z / height
    mouth_focus = mouth_z / height
    centre_y = (bounds["min"][1] + bounds["max"][1]) / 2.0
    mouth_dy = float(land["mouth"]["centre"][1]) - centre_y
    eye_dy = float(land["eyes"]["Left"]["centre"][1]) - centre_y
    head_dy = (mouth_dy + eye_dy) / 2.0
    # A 200 mm crop centred on the mouth reaches the eyes and cuts
    # them in half, which reads as damage rather than as framing.
    viseme_focus = (mouth_z - 0.004) / height
    cutaway_focus = (mouth_z - 0.016) / height
    report = {"stage": "f9_board", "frozen": common.frozen_manifests(),
              "camera": {"head_focus_fraction": round(head_focus, 5),
                         "eye_focus_fraction": round(eye_focus, 5),
                         "mouth_focus_fraction": round(mouth_focus, 5),
                         "height_m": round(height, 6)},
              "sheets": {}}

    # =================================================================
    # 1. EXPRESSIONS -- textured, because the question is identity
    # =================================================================
    order = ["exp_neutral"] + [n for n in shapelib.EXPRESSIONS
                               if n != "exp_neutral"]
    for view, columns in (("front", 4), ("three_quarter", 4)):
        panels, records = [], []
        for index, name in enumerate(order):
            image = shoot(objects, bounds, {name: 1.0}, view,
                          focus_z=head_focus, span=0.27, px=px,
                          exposure=-1.4, offset_y=head_dy,
                          path=out_dir / "boards" / "expressions"
                          / f"{view}_{index:02d}_{name}.png")
            panels.append(caption(image, index, len(order),
                                  (0.95, 0.60, 0.20)))
            records.append({"panel": index, "shape": name, "value": 1.0})
        report["sheets"][f"expressions_{view}"] = sheet(
            out_dir, f"expressions_{view}", panels, columns, records,
            {"shading": "TEXTURED -- the frozen 0.2.0 PBR bake",
             "question": "is this still the approved character?"})

    # =================================================================
    # 2. GAZE -- TEXTURED, and it has to be
    # =================================================================
    # Gaze is a bone rotation, not a shape, so it needs its own pass --
    # and it must run before the clay. An eyeball is a sphere rotating
    # about its own centre: not one vertex moves, so on grey clay all
    # five panels came out identical and the sheet read as "the gaze
    # does not work". The iris is painted into the frozen bake, so the
    # texture is the only thing that shows where the eye is looking.
    # Positive local X raises the gaze -- see f2_qa. Left and right are
    # the CHARACTER's, so on a front view look_left moves the irises to
    # the viewer's right.
    gaze_poses = (("centre", "X", 0.0), ("look_up", "X", 18.0),
                  ("look_down", "X", -18.0), ("look_left", "Z", 22.0),
                  ("look_right", "Z", -22.0))
    panels, records = [], []
    f2_qa.set_values(objects, {})
    for index, (name, axis, degrees) in enumerate(gaze_poses):
        for bone in rig.pose.bones:
            bone.rotation_mode = "XYZ"
            bone.rotation_euler = (0.0, 0.0, 0.0)
        for bone_name in ("LeftEye", "RightEye"):
            euler = [0.0, 0.0, 0.0]
            euler["XYZ".index(axis)] = math.radians(degrees)
            rig.pose.bones[bone_name].rotation_euler = euler
        bpy.context.view_layer.update()
        follow = {}
        if name == "look_up":
            follow = {"LookUp": 0.7}
        elif name == "look_down":
            follow = {"LookDown": 0.7}
        image = shoot(objects, bounds, follow, "front", focus_z=eye_focus,
                      span=0.16, px=px, exposure=-1.6,
                      offset_y=eye_dy,
                      path=out_dir / "boards" / "eyes"
                      / f"gaze_{index:02d}_{name}.png")
        panels.append(caption(image, index, len(gaze_poses),
                              (1.0, 0.85, 0.30)))
        records.append({"panel": index, "pose": name, "bone_axis": axis,
                        "degrees": degrees, "eyelid_follow": follow})
    for bone in rig.pose.bones:
        bone.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()
    report["sheets"]["gaze"] = sheet(
        out_dir, "gaze", panels, 5, records,
        {"shading": "TEXTURED -- the iris is in the bake, and rotating "
                    "a sphere about its own centre moves no geometry",
         "note": "eye BONES rotated; the lid-follow blendshape rides "
                 "along at 0.7 on the vertical poses"})

    # everything below is clay
    paint_clay(objects)

    # =================================================================
    # 3. VISEMES -- the complete Oculus set, in order 0..14
    # =================================================================
    panels, records = [], []
    for index, name in enumerate(shapelib.VISEME_ORDER):
        key = f"vrc.v_{name}"
        image = shoot(objects, bounds, {key: 1.0}, "front",
                      focus_z=viseme_focus, span=0.085, px=px,
                      exposure=CLAY_EXPOSURE, offset_y=mouth_dy,
                      path=out_dir / "boards" / "visemes"
                      / f"{index:02d}_{name}.png")
        panels.append(caption(image, index, len(shapelib.VISEME_ORDER),
                              (0.25, 0.80, 1.0)))
        records.append({"panel": index, "viseme_index": index,
                        "shape": key,
                        "recipe": shapelib.VISEMES[name]})
    report["sheets"]["visemes"] = sheet(
        out_dir, "visemes", panels, 5, records,
        {"note": "panel order IS the VRChat viseme index, 0=sil .. 14=ou"})

    panels, records = [], []
    for index, name in enumerate(shapelib.VISEME_ORDER):
        key = f"vrc.v_{name}"
        image = shoot(objects, bounds, {key: 1.0}, "profile",
                      focus_z=viseme_focus, span=0.105, px=px,
                      exposure=CLAY_EXPOSURE, offset_y=mouth_dy + 0.020,
                      path=out_dir / "boards" / "visemes"
                      / f"profile_{index:02d}_{name}.png")
        panels.append(caption(image, index, len(shapelib.VISEME_ORDER),
                              (0.25, 0.80, 1.0)))
        records.append({"panel": index, "shape": key})
    report["sheets"]["visemes_profile"] = sheet(
        out_dir, "visemes_profile", panels, 5, records,
        {"why": "lip protrusion and tongue height only exist in profile"})

    # =================================================================
    # 4. EYES -- blink, wink, wide, squint and lid follow
    # =================================================================
    eye_poses = [
        ("rest", {}), ("Blink", {"Blink": 1.0}),
        ("EyeClosedLeft", {"EyeClosedLeft": 1.0}),
        ("EyeClosedRight", {"EyeClosedRight": 1.0}),
        ("exp_wink_left", {"exp_wink_left": 1.0}),
        ("exp_wink_right", {"exp_wink_right": 1.0}),
        ("EyeWide", {"EyeWideLeft": 1.0, "EyeWideRight": 1.0}),
        ("EyeSquint", {"EyeSquintLeft": 1.0, "EyeSquintRight": 1.0}),
        ("LookUp", {"LookUp": 1.0}), ("LookDown", {"LookDown": 1.0}),
        ("blink_half", {"Blink": 0.5}),
        ("exp_sleepy", {"exp_sleepy": 1.0}),
    ]
    panels, records = [], []
    for index, (name, pose) in enumerate(eye_poses):
        image = shoot(objects, bounds, pose, "front", focus_z=eye_focus,
                      span=0.16, px=px, exposure=CLAY_EXPOSURE,
                      offset_y=eye_dy,
                      path=out_dir / "boards" / "eyes"
                      / f"{index:02d}_{name}.png")
        panels.append(caption(image, index, len(eye_poses),
                              (0.45, 1.0, 0.55)))
        records.append({"panel": index, "pose": name, "values": pose})
    report["sheets"]["eyes"] = sheet(out_dir, "eyes", panels, 4, records)

    # =================================================================
    # 5. COMBINATIONS -- speech under emotion, and jaw interactions
    # =================================================================
    panels, records = [], []
    combos = list(shapelib.COMBINATIONS.items())
    for index, (name, recipe) in enumerate(combos):
        image = shoot(objects, bounds, recipe, "three_quarter",
                      focus_z=head_focus, span=0.24, px=px,
                      exposure=CLAY_EXPOSURE,
                      offset_y=head_dy,
                      path=out_dir / "boards" / "combinations"
                      / f"{index:02d}_{name}.png")
        panels.append(caption(image, index, len(combos), (1.0, 0.45, 0.85)))
        records.append({"panel": index, "pose": name, "recipe": recipe})
    report["sheets"]["combinations"] = sheet(
        out_dir, "combinations", panels, 4, records,
        {"question": "does speech survive the emotion, or get swallowed?"})

    # =================================================================
    # 6. MOUTH / TEETH / TONGUE -- with the shell, and without it
    # =================================================================
    close_poses = [
        ("rest", {}), ("jaw_open", {"JawOpen": 1.0}),
        ("vrc.v_aa", {"vrc.v_aa": 1.0}), ("vrc.v_th", {"vrc.v_th": 1.0}),
        ("vrc.v_dd", {"vrc.v_dd": 1.0}), ("vrc.v_ou", {"vrc.v_ou": 1.0}),
        ("jaw_plus_mouthclosed",
         {"JawOpen": 1.0, "MouthClosed": 1.0}),
        ("speech_aa_plus_happy",
         shapelib.COMBINATIONS["speech_aa_plus_happy"]),
    ]
    panels, records = [], []
    for index, (name, pose) in enumerate(close_poses):
        with_shell = shoot(
            objects, bounds, pose, "three_quarter", focus_z=mouth_focus,
            span=0.115, px=CLOSE_PX, exposure=CLAY_EXPOSURE,
            offset_y=mouth_dy,
            path=out_dir / "boards" / "mouth" / f"{index:02d}_{name}.png")
        # The teeth are a 45.6 x 7.9 x 5.3 mm arc and the tongue is
        # 22 x 32 x 5.8 mm. Edge-on in profile, inside a 219 mm frame,
        # both rendered as specks, so this crop is a tight three-quarter
        # on the parts and nothing else -- the question it answers is
        # whether the tongue sits between the tooth rows, and that is
        # not visible at head scale.
        #
        # It is centred BELOW the rest mouth and framed to 105 mm rather
        # than to the parts at rest: the lower teeth swing about 35 mm
        # down at full jaw, and a frame fitted to the closed mouth threw
        # them out of shot in every open pose.
        without = shoot(
            objects, bounds, pose, "three_quarter", focus_z=cutaway_focus,
            span=0.055, px=CLOSE_PX, exposure=CLAY_EXPOSURE,
            offset_y=mouth_dy - 0.004,
            path=out_dir / "boards" / "mouth"
            / f"{index:02d}_{name}_cutaway.png",
            hide=(common.SHELL, common.EYE_L, common.EYE_R))
        pair = boards.stack_pair(with_shell, without,
                                 left_tag=(0.95, 0.60, 0.20),
                                 right_tag=(0.25, 0.80, 1.0))
        panels.append(caption(pair, index, len(close_poses),
                              (0.95, 0.95, 0.35)))
        records.append({"panel": index, "pose": name, "values": pose,
                        "left": "three-quarter, shell visible",
                        "right": "profile, shell hidden -- teeth and "
                                 "tongue alone"})
    report["sheets"]["mouth"] = sheet(
        out_dir, "mouth", panels, 2, records,
        {"why": "clipping is invisible from outside; the cutaway is the "
                "only view that proves the tongue is where it claims"})

    # =================================================================
    # 7. FLIP DIAGNOSTIC -- the reversed faces, painted
    # =================================================================
    f2_qa.set_values(objects, {})
    basis = f2_qa.evaluate(shell)
    shell.data.calc_loop_triangles()
    count = len(shell.data.loop_triangles)
    triangles = np.empty(count * 3, dtype=np.int32)
    shell.data.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(count, 3)
    poly_index = np.empty(count, dtype=np.int32)
    shell.data.loop_triangles.foreach_get("polygon_index", poly_index)
    rest_normal, valid = f2_qa.face_normals(basis, triangles)

    red = clay_material("lb_flip_red", (0.85, 0.05, 0.05))
    red.node_tree.nodes["Principled BSDF"].inputs[
        "Emission Color"].default_value = (0.9, 0.05, 0.05, 1.0)
    red.node_tree.nodes["Principled BSDF"].inputs[
        "Emission Strength"].default_value = 1.5
    shell.data.materials.append(red)
    flip_slot = len(shell.data.materials) - 1

    flip_poses = [
        ("MouthClosed", {"MouthClosed": 1.0}),
        ("jaw_plus_mouthclosed", {"JawOpen": 1.0, "MouthClosed": 1.0}),
        ("Blink", {"Blink": 1.0}),
        ("exp_angry", {"exp_angry": 1.0}),
    ]
    panels, records = [], []
    for index, (name, pose) in enumerate(flip_poses):
        bad = flip_polygons(shell, basis, triangles, poly_index,
                            rest_normal, valid, objects, pose)
        for poly in shell.data.polygons:
            poly.material_index = 0
        for poly in bad:
            shell.data.polygons[poly].material_index = flip_slot
        focus = mouth_focus if name.startswith(("Mouth", "jaw")) \
            else eye_focus
        image = shoot(objects, bounds, pose, "three_quarter",
                      focus_z=focus, span=0.17, px=CLOSE_PX,
                      exposure=CLAY_EXPOSURE,
                      offset_y=(mouth_dy if focus == mouth_focus else eye_dy),
                      path=out_dir / "boards" / "flips"
                      / f"{index:02d}_{name}.png")
        panels.append(caption(image, index, len(flip_poses),
                              (1.0, 0.15, 0.15)))
        records.append({"panel": index, "pose": name,
                        "reversed_polygons": len(bad)})
    for poly in shell.data.polygons:
        poly.material_index = 0
    report["sheets"]["flips"] = sheet(
        out_dir, "flips", panels, 2, records,
        {"legend": "red = a face whose normal reverses against rest",
         "why": "a flip COUNT cannot tell an invisible crease inside a "
                "fold from a lip turning inside out; this can"})

    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / "f9_board.json", report)
    common.announce({"stage": "f9_board", "ok": True,
                     "sheets": sorted(report["sheets"]),
                     "wall_seconds": report["wall_seconds"]})


if __name__ == "__main__":
    main()
