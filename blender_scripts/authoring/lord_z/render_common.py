"""Matched rendering: one camera rig, used by every board in this lineage.

A comparison is only a comparison if both subjects went through the SAME
camera with the SAME lighting and the SAME shading. That is not a style
preference -- `tools/af/board_compare.py` refuses two boards whose camera
blocks differ, and the reason it has to is that a framing difference and
a shape difference look identical in a render.

So the camera set comes from the foundation contract, not from a
constant here, and every render records the exact block that produced
it. `factory/qa/boardevidence.py` recomputes a digest of that block for
each subject and requires the two to agree.

`bpy` is imported INSIDE each function, never at module scope, so the
dispatcher and the host tests can import this without Blender. That is
also check 4 of this module's LEASED HELPER declaration in
`contracts/pipeline/blend-write-paths.json`: nothing here happens on
import, so every Blender call it exposes runs inside a registered stage,
which runs only inside the capacity-one WriterLease.

AND EVERY RENDER NAMES ITS SUBJECTS. `frame_all_objects()` used to live
here and un-hid every mesh in the file "so nothing is hidden by
accident"; its own docstring said an allow-list was the caller's job, and
no caller did it. That is how the opposite arm and most of a torso ended
up in a hand tile on a board I showed Gary. `render_to` now REQUIRES an
allow-list, hides everything else, reads the visible set back from the
scene AFTER hiding, and refuses through `factory.qa.allowlist`.
"""
from __future__ import annotations

import math
from pathlib import Path

#: Deliberately modest. An equivalence board is read for DIFFERENCES,
#: and 1.96M triangles at 8 cameras x 2 subjects is 16 renders.
BOARD_RESOLUTION = (900, 900)

#: Solid shading with a fixed studio light: deterministic, fast, and it
#: shows silhouette and form without a material's help. A textured board
#: is a separate treatment and says so.
TREATMENT_ENGINE = {
    "clay": "BLENDER_WORKBENCH",
    "wireframe": "BLENDER_WORKBENCH",
    "textured": "BLENDER_EEVEE_NEXT",
}

#: BRIGHT_VIVID_REVIEW -- the permanent textured-review setup.
#:
#: WHAT WAS WRONG. A textured board rendered in EEVEE with NO LIGHT IN
#: THE SCENE AT ALL: the only illumination was a world colour of
#: (0.08, 0.08, 0.09), and colour management was never touched, so
#: whatever view transform the file happened to carry decided the
#: result. Workbench's studio light reaches clay and wireframe only and
#: never lit a textured frame. The boards were dark, and a dark board
#: is not colour-review evidence.
#:
#: Every value below is fixed here and copied into the receipt, so a
#: board can be reproduced and two boards can be compared.
TEXTURED_WORLD_COLOUR = (0.35, 0.35, 0.37)
TEXTURED_WORLD_STRENGTH = 1.0

#: Neutral white, all three. Nothing here tints the subject: the
#: approved master is the colour authority and lighting may not stand
#: in for a material.
LIGHT_COLOUR = (1.0, 1.0, 1.0)

#: Watts per metre-squared of subject distance, so the exposure holds
#: whether the camera is framing a whole body or one hand.
KEY_WATTS_PER_M2 = 120.0
FILL_WATTS_PER_M2 = 45.0
RIM_WATTS_PER_M2 = 95.0
KEY_SIZE_SHARE = 0.9
FILL_SIZE_SHARE = 1.4
RIM_SIZE_SHARE = 0.7

#: Where each light sits, in the CAMERA's frame, as multiples of the
#: camera-to-subject distance: (toward the camera, to the right, up).
#: Camera-relative so the target and the candidate are lit identically
#: from every view -- the same reason the clay studio light was moved
#: into camera space.
KEY_AT = (0.90, 0.85, 0.70)
FILL_AT = (1.00, -0.95, 0.10)
RIM_AT = (-0.70, -0.35, 1.00)

#: Colour management, in preference order. Khronos PBR Neutral keeps
#: saturation and still rolls the highlights off, which is what a gold
#: trim against black fabric needs; AgX desaturates hard and Standard
#: clips the gold.  The fixed positive exposure is part of the review
#: contract: the former 0.0 setting produced a foreground median of 0.084
#: and left more than 80 percent of the avatar below luminance 0.18.
VIEW_TRANSFORMS = ("Khronos PBR Neutral", "Standard", "AgX", "Filmic")
LOOK = "None"
EXPOSURE = 1.5
GAMMA = 1.0


def camera_block(camera, *, treatment, resolution):
    """The exact block `boardevidence` digests, from the live camera."""
    location = tuple(round(float(v), 9) for v in camera.location)
    rotation = tuple(round(float(v), 9) for v in camera.rotation_euler)
    forward = camera.matrix_world.to_quaternion() @ _minus_z()
    return {
        "location": list(location),
        "rotation_euler": list(rotation),
        # A Blender Object refuses a plain attribute, so the look-at
        # travels as an ID custom property. It is part of the camera
        # block because two cameras at one position pointing at
        # different targets are not the same camera.
        "target": [round(float(v), 9)
                   for v in (camera.get("af_target") or (0.0, 0.0, 0.0))],
        "direction": [round(float(v), 9) for v in forward],
        "framing": "full",
        "shading": treatment,
        "ortho_scale": round(float(camera.data.lens), 6),
        "resolution": list(resolution),
    }


def _minus_z():
    from mathutils import Vector
    return Vector((0.0, 0.0, -1.0))


def place_camera(name, spec):
    """One camera from a foundation `review_cameras` entry."""
    import bpy
    from mathutils import Vector

    data = bpy.data.cameras.new(f"cam_{name}")
    data.lens = float(spec["focal_mm"])
    camera = bpy.data.objects.new(f"cam_{name}", data)
    bpy.context.scene.collection.objects.link(camera)
    position = Vector([float(v) for v in spec["position_m"]])
    target = Vector([float(v) for v in spec["look_at_m"]])
    camera.location = position
    # A CLOSE camera needs a near clip to match: Blender's default 0.1 m sliced
    # the near wall of a cuff viewed from 0.14 m, and the renders showed the
    # garment's inner wall as if it covered the ornament (2026-09-25). Cameras
    # 0.5 m or more from their target keep the default, so existing boards are
    # unchanged.
    distance = (target - position).length
    if distance < 0.5:
        data.clip_start = min(data.clip_start, distance / 50.0)
    direction = (target - position).normalized()
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    camera["af_target"] = [float(v) for v in target]
    return camera


def colour_management(scene) -> dict:
    """Fix the view transform, look, exposure and gamma. Recorded."""
    view = scene.view_settings
    chosen, available = None, []
    try:
        available = [item.identifier for item in
                     view.bl_rna.properties["view_transform"].enum_items]
    except Exception:
        available = []
    # ASSIGNED, NOT LOOKED UP. The view-transform enum is dynamic -- it
    # comes from the OCIO config -- and querying it through bl_rna
    # returned ['NONE'], which made every candidate look unavailable
    # and refused a setup that works. Trying the assignment is the
    # only honest test.
    for name in VIEW_TRANSFORMS:
        try:
            view.view_transform = name
            chosen = name
            break
        except TypeError:
            continue
    if chosen is None:
        raise Jobless("none of %s could be assigned as the view "
                      "transform" % (list(VIEW_TRANSFORMS),))
    try:
        view.look = LOOK
    except TypeError:
        view.look = "None"
    view.exposure = EXPOSURE
    view.gamma = GAMMA
    scene.sequencer_colorspace_settings.name = "sRGB"
    scene.render.image_settings.color_management = "FOLLOW_SCENE"
    return {
        "view_transform": chosen,
        "view_transforms_offered": available,
        "look": str(view.look), "exposure": float(view.exposure),
        "gamma": float(view.gamma),
        "display_device": str(scene.display_settings.display_device),
        "image_colour_management": "FOLLOW_SCENE",
    }


class Jobless(RuntimeError):
    """Raised when the render setup cannot be established."""


def review_lights():
    """The key, fill and rim, created once and reused."""
    import bpy

    made = []
    for name, watts, share in (("af_key", KEY_WATTS_PER_M2, KEY_SIZE_SHARE),
                               ("af_fill", FILL_WATTS_PER_M2,
                                FILL_SIZE_SHARE),
                               ("af_rim", RIM_WATTS_PER_M2,
                                RIM_SIZE_SHARE)):
        obj = bpy.data.objects.get(name)
        if obj is None:
            data = bpy.data.lights.new(name=name, type="AREA")
            obj = bpy.data.objects.new(name, data)
            bpy.context.scene.collection.objects.link(obj)
        obj.data.type = "AREA"
        obj.data.shape = "SQUARE"
        obj.data.color = LIGHT_COLOUR
        obj.hide_render = False
        obj.hide_viewport = False
        made.append((obj, watts, share))
    return made


def aim_lights(camera) -> dict:
    """Put the three lights around whatever this camera is looking at.

    Camera-relative, so the target and the candidate are lit the same
    way from every view. Energy scales with the square of the distance
    so a hand close-up is exposed like a whole body.
    """
    import bpy
    from mathutils import Vector

    target = Vector([float(v) for v in camera["af_target"]])
    eye = camera.matrix_world.translation
    to_camera = (eye - target)
    distance = float(to_camera.length)
    if distance <= 1e-6:
        raise Jobless("the camera sits on its own target")
    to_camera = to_camera.normalized()
    rotation = camera.matrix_world.to_3x3()
    right = (rotation @ Vector((1.0, 0.0, 0.0))).normalized()
    up = (rotation @ Vector((0.0, 1.0, 0.0))).normalized()

    recorded = {}
    for (obj, watts, share), at in zip(
            review_lights(), (KEY_AT, FILL_AT, RIM_AT)):
        offset = (to_camera * at[0] + right * at[1] + up * at[2])
        obj.location = target + offset * distance
        direction = (target - obj.location).normalized()
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        obj.data.size = max(distance * share, 0.05)
        obj.data.energy = watts * distance * distance
        recorded[obj.name] = {
            "position_m": [round(float(v), 6) for v in obj.location],
            "energy_w": round(float(obj.data.energy), 3),
            "size_m": round(float(obj.data.size), 4),
            "colour": list(LIGHT_COLOUR),
            "watts_per_m2": watts,
        }
    recorded["camera_to_subject_m"] = round(distance, 4)
    return recorded


def lighting_block(scene) -> dict:
    """Everything a person would need to reproduce this exposure."""
    return {
        "setup": "BRIGHT_VIVID_REVIEW_V2",
        "profile": "BRIGHT_VIVID_REVIEW_V2",
        "engine": str(scene.render.engine),
        "exposure_ev": EXPOSURE,
        "world_colour": list(TEXTURED_WORLD_COLOUR),
        "world_strength": TEXTURED_WORLD_STRENGTH,
        "key_watts_per_m2": KEY_WATTS_PER_M2,
        "fill_watts_per_m2": FILL_WATTS_PER_M2,
        "rim_watts_per_m2": RIM_WATTS_PER_M2,
        "light_colour": list(LIGHT_COLOUR),
        "positions_in_camera_frame": {
            "key": list(KEY_AT), "fill": list(FILL_AT),
            "rim": list(RIM_AT),
            "units": "multiples of the camera-to-subject distance, as "
                     "(toward the camera, right, up)"},
        "the_rule": ("the approved master is the colour authority. "
                     "Lighting is never adjusted per subject and "
                     "materials are never recoloured to compensate for "
                     "it."),
    }


def configure_scene(*, treatment, resolution=BOARD_RESOLUTION):
    """Identical scene, lighting and shading for every subject."""
    import bpy

    scene = bpy.context.scene
    scene.render.engine = TREATMENT_ENGINE.get(treatment,
                                               "BLENDER_WORKBENCH")
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    world = bpy.data.worlds.new("af_world")
    world.use_nodes = False
    textured = scene.render.engine != "BLENDER_WORKBENCH"
    world.color = (TEXTURED_WORLD_COLOUR if textured
                   else (0.08, 0.08, 0.09))
    scene.world = world
    if textured:
        # THE PERMANENT TEXTURED-REVIEW DEFAULT. Without this a textured
        # frame had no light source whatsoever.
        colour_management(scene)
        review_lights()
    else:
        for name in ("af_key", "af_fill", "af_rim"):
            light = bpy.data.objects.get(name)
            if light is not None:
                light.hide_render = True
    if scene.render.engine == "BLENDER_WORKBENCH":
        shading = scene.display.shading
        # TYPE FIRST. Several of these properties are mode-scoped: in
        # WIREFRAME mode `studio_light` has an EMPTY enum and
        # `color_type` does not accept SOLID's values, so setting them
        # before the type -- or at all in that mode -- raises.
        # ALWAYS SOLID. A wireframe BOARD is made with a Wireframe
        # MODIFIER (see `wireframe_modifier`), never with viewport
        # WIREFRAME shading: workbench wireframe mode renders hairlines
        # that vanish at board scale, which is the blank-panel failure
        # this replaced. The repo already knew this -- "a wireframe
        # render needs a Wireframe modifier; viewport overlays never
        # reach an F12 render" -- and I used the overlay anyway.
        shading.type = "SOLID"
        shading.light = "STUDIO"
        # CAMERA-SPACE LIGHTING. With world-space studio light the two
        # ears face opposite directions, so the LEFT one catches the key
        # light and the RIGHT one sits in shadow with its unlit interior
        # showing through the shell. Stage 1's right blade was rendered
        # that way and I called it clean; it was barely judgeable. With
        # the light carried by the camera both sides are lit alike, so a
        # left/right comparison is a comparison of FORM.
        if hasattr(shading, "use_world_space_lighting"):
            shading.use_world_space_lighting = False
        shading.color_type = "SINGLE"
        shading.single_color = (0.62, 0.62, 0.66)
        shading.show_shadows = True
        shading.show_cavity = True
    return scene


def wireframe_modifier(thickness=0.0012):
    """Give every mesh a Wireframe modifier, and report what to undo.

    A viewport overlay never reaches an F12 render. The modifier makes
    the wire real geometry, which is the only way a wireframe board
    survives rendering.
    """
    import bpy

    added = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not obj.data.polygons:
            continue
        mod = obj.modifiers.new(name="af_wireframe", type="WIREFRAME")
        mod.thickness = float(thickness)
        mod.use_replace = True
        mod.use_boundary = True
        added.append((obj, mod))
    return added


def drop_modifiers(added):
    for obj, mod in added:
        try:
            obj.modifiers.remove(mod)
        except (RuntimeError, ReferenceError):
            pass


def scene_subject(subject, allow_list=None):
    """The meshes of the open file that ARE `subject`, or a refusal.

    Two honest cases, decided by `factory.qa.allowlist.logical_subject`:

      * `allow_list=None`: the file holds ONE subject and nothing else
        (a GLB imported into an empty scene). Every mesh is the subject
        -- and the file is CHECKED for foreign objects first. A default
        `Cube`, a `*_LOCKED` rollback or the other subject's marker
        (`af_master` in a candidate file) is a refusal, not a declaration.
      * `allow_list=[...]`: a WORK FILE. The caller names, from the
        subject's provenance, exactly which objects are the subject;
        everything else is hidden by `show_only` and recorded as excluded.

    It used to return every mesh and declare it the subject, which is
    how a nine-mesh work file rendered as "the candidate" and the picture
    was the cube (`lord-z-brightdiag-20260920T232649Z`).

    Returns `(allow_list, subject_of)`; `scene_subject_report` gives the
    full classification for a receipt.
    """
    report = scene_subject_report(subject, allow_list)
    return report["allow_list"], report["subject_of"]


def scene_subject_report(subject, allow_list=None) -> dict:
    import bpy
    from factory.qa import allowlist as allow

    names = sorted(obj.name for obj in bpy.data.objects if obj.type == "MESH")
    return allow.logical_subject(subject, names, allow_list)


def show_only(allow_list):
    """Hide every mesh that is not on the list; show the ones that are.

    Returns the visible set READ BACK FROM THE SCENE, not the list it was
    given, because the whole point is to compare the two.
    """
    import bpy

    wanted = set(allow_list or ())
    visible = []
    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        keep = obj.name in wanted
        obj.hide_render = not keep
        obj.hide_viewport = not keep
        if keep:
            visible.append(obj.name)
    return sorted(visible)


def render_to(path, camera, *, treatment, allow_list, subject, tile,
              subject_of, annotations=(), resolution=BOARD_RESOLUTION):
    """One image, of ONE subject, and the camera block that produced it.

    `allow_list` is enforced, not advisory: everything else is hidden
    here, and the visible set is read back from the scene afterwards and
    checked. A tile that cannot name its subjects does not render.
    """
    import bpy
    from factory.qa import allowlist as allow

    visible = show_only(allow_list)
    allow.require(allow_list, visible, subject=subject, tile=tile,
                  subject_of=subject_of, annotations=annotations)

    scene = bpy.context.scene
    scene.camera = camera
    lights = None
    if scene.render.engine != "BLENDER_WORKBENCH":
        lights = aim_lights(camera)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    block = camera_block(camera, treatment=treatment, resolution=resolution)
    block["visible"] = visible
    if lights is not None:
        block["lighting"] = lights
        block["colour_management"] = {
            "view_transform": str(scene.view_settings.view_transform),
            "look": str(scene.view_settings.look),
            "exposure": float(scene.view_settings.exposure),
            "gamma": float(scene.view_settings.gamma),
        }
    return block


def render_all(out_dir, cameras, *, treatment, prefix, allow_list, subject,
               tile, subject_of, resolution=BOARD_RESOLUTION):
    """Every canonical camera, ONE subject. Returns {camera_id: row}."""
    configure_scene(treatment=treatment, resolution=resolution)
    rows = {}
    for name, spec in cameras.items():
        camera = place_camera(name, spec)
        path = Path(out_dir) / f"{prefix}-{name}-{treatment}.png"
        block = render_to(path, camera, treatment=treatment,
                          allow_list=allow_list, subject=subject, tile=tile,
                          subject_of=subject_of, resolution=resolution)
        rows[name] = {"path": str(path), "camera": block,
                      "subject": subject, "tile": tile}
    return rows
