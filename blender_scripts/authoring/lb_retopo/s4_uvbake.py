"""S4 -- production UVs, and the approved surface baked onto them.

The retopology has to LOOK like the approved Meshy asset, not merely
share its silhouette, so every visible channel is transferred from the
master rather than reinvented: base colour, metallic, roughness, and the
normal detail that carries the vest edging, the chains, the leaf
embroidery and the skin grain the 12 mm quads cannot hold as geometry.

Everything is baked through EMISSION rather than through Cycles' colour
passes. Rewiring the master's own material so that its Material Output
carries exactly the channel being transferred makes each bake an exact
texture transfer with no lighting model in the way -- the same trick the
metallic channel forces anyway, since Cycles has no metallic bake pass.

UV LAYOUT. The shell and the two eyeballs share one atlas so that they
can share one material. The shell is unwrapped by angle and packed into
the lower 88% of UV space; each eye takes a reserved box in the top
strip, mapped by a polar fisheye about its own forward axis so that the
iris -- the only part anyone ever sees -- lands in the middle of its
island at full resolution.

The teeth and the tongue are NOT baked. They are geometry the master
does not contain, so there is nothing on it to transfer; they get flat
materials and are counted honestly in the material total.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_retopo import boards, common  # noqa: E402

BODY_MATERIAL = "LB_Beeruz_Body"
TEETH_MATERIAL = "LB_Beeruz_Teeth"
TONGUE_MATERIAL = "LB_Beeruz_Tongue"

#: (name, source, colourspace, size)
CHANNELS = (
    ("basecolor", "base_color", "sRGB", 4096),
    ("metallic", "metallic", "Non-Color", 2048),
    ("roughness", "roughness", "Non-Color", 2048),
    ("normal", "normal", "Non-Color", 4096),
)

#: SQUARE, deliberately. A polar map into a 0.28 x 0.095 box is a disc
#: squashed 3:1, and the outer iris came back as vertical banding
#: because the island had three times fewer texels vertically than
#: horizontally. 0.12 x 0.12 at 4096 is 491 px per eye, which is more
#: than an iris needs.
EYE_BOXES = {
    common.EYE_L_OBJECT: (0.020, 0.875, 0.140, 0.995),
    common.EYE_R_OBJECT: (0.170, 0.875, 0.290, 0.995),
}
SHELL_V_TOP = 0.860


def enable_gpu():
    prefs = bpy.context.preferences.addons.get("cycles")
    if prefs is None:
        return {"gpu": False, "why": "cycles add-on missing"}
    cprefs = prefs.preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            cprefs.compute_device_type = backend
        except Exception:
            continue
        devices = list(cprefs.get_devices_for_type(backend))
        if not devices:
            continue
        chosen = []
        for device in devices:
            device.use = device.type != "CPU"
            if device.use:
                chosen.append(device.name)
        if chosen:
            bpy.context.scene.cycles.device = "GPU"
            return {"gpu": True, "backend": backend, "devices": chosen}
    return {"gpu": False, "why": "no GPU device reported"}


def smart_unwrap(obj, angle_deg=66.0, margin=0.0025, repack=False):
    common.activate(obj)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(angle_deg),
                             island_margin=margin,
                             correct_aspect=True, scale_to_bounds=False)
    # smart_project packs its own islands, and packing them AGAIN made
    # 1.7% of the covered atlas double-covered by 1,194 face pairs --
    # which is what put a stepped band of skin colour down the back of
    # the trouser leg. If a second pack is asked for, it is asked for
    # with the concave shape method and the result is probed (s7_uvprobe)
    # rather than assumed.
    if repack:
        bpy.ops.uv.pack_islands(margin=margin, rotate=True,
                                shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")


def squeeze_uv_v(obj, top):
    """Compress a finished layout into the lower part of UV space."""
    mesh = obj.data
    layer = mesh.uv_layers.active
    count = len(mesh.loops)
    uv = np.empty(count * 2, dtype=np.float64)
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(count, 2)
    uv[:, 1] *= top
    layer.data.foreach_set("uv", uv.reshape(-1))


def fisheye_uv(obj, box):
    """Polar map of a sphere about its own forward axis, into ``box``.

    Distance from the island's centre is the polar angle from the eye's
    forward direction, so the iris occupies the middle of the island and
    the never-seen back pole is smeared around the rim. A plain
    equirectangular sphere map would put the iris on a distorted edge.
    """
    mesh = obj.data
    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")
    layer = mesh.uv_layers.active

    matrix = np.array(obj.matrix_world, dtype=np.float64)
    rotation = matrix[:3, :3]
    scale = np.linalg.norm(rotation, axis=0)
    rotation = rotation / np.maximum(scale, 1e-12)
    forward = rotation @ np.array([0.0, 0.0, 1.0])
    side = rotation @ np.array([1.0, 0.0, 0.0])
    up = np.cross(forward, side)

    count = len(mesh.vertices)
    co = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(count, 3) @ rotation.T
    norm = np.maximum(np.linalg.norm(co, axis=1), 1e-12)
    direction = co / norm[:, None]

    theta = np.arccos(np.clip(direction @ forward, -1.0, 1.0))
    phi = np.arctan2(direction @ up, direction @ side)
    # Piecewise radius: the FRONT hemisphere gets the inner 85% of the
    # island, the never-seen back hemisphere gets the outer 15%. A plain
    # r = theta/pi spends half the island's radius -- three quarters of
    # its AREA -- on the back of an eyeball, and the first attempt at
    # fixing that by doubling r simply pushed the whole back hemisphere
    # outside the box, where clipping collapsed 102 of 336 faces to zero
    # UV area.
    half = math.pi / 2.0
    radius = np.where(theta <= half,
                      0.85 * (theta / half),
                      0.85 + 0.15 * ((theta - half) / half))

    u0, v0, u1, v1 = box
    half_u = (u1 - u0) / 2.0
    half_v = (v1 - v0) / 2.0
    cu = (u0 + u1) / 2.0
    cv = (v0 + v1) / 2.0

    uvs = np.empty((len(mesh.loops), 2), dtype=np.float64)
    loop_vert = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vert)
    for poly in mesh.polygons:
        indices = list(range(poly.loop_start,
                             poly.loop_start + poly.loop_total))
        angles = [phi[loop_vert[i]] for i in indices]
        # Faces that straddle the phi seam get their small angles lifted
        # by a turn, otherwise they stretch right across the island.
        if max(angles) - min(angles) > math.pi:
            angles = [a + 2 * math.pi if a < 0 else a for a in angles]
        for slot, index in enumerate(indices):
            r = radius[loop_vert[index]]
            uvs[index] = (cu + half_u * r * math.cos(angles[slot]),
                          cv + half_v * r * math.sin(angles[slot]))
    layer.data.foreach_set("uv", uvs.reshape(-1))


def make_image(name, size, colourspace, fill):
    image = bpy.data.images.new(name, width=size, height=size, alpha=False,
                                float_buffer=False)
    image.colorspace_settings.name = colourspace
    image.generated_color = fill
    return image


def body_material(images):
    mat = bpy.data.materials.new(BODY_MATERIAL)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    nodes = {}
    for key, socket in (("basecolor", "Base Color"), ("metallic", "Metallic"),
                        ("roughness", "Roughness")):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = images[key]
        node.location = (-600, 300 - 300 * len(nodes))
        tree.links.new(node.outputs["Color"], bsdf.inputs[socket])
        nodes[key] = node

    normal_tex = tree.nodes.new("ShaderNodeTexImage")
    normal_tex.image = images["normal"]
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(normal_tex.outputs["Color"], normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    nodes["normal"] = normal_tex
    return mat, nodes


def flat_material(name, colour, roughness=0.35, metallic=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def image_to_array(image):
    import numpy as np
    width, height = image.size
    buf = np.empty(width * height * image.channels, dtype=np.float32)
    image.pixels.foreach_get(buf)
    return buf.reshape(height, width, image.channels)


def array_to_image(image, array):
    image.pixels.foreach_set(array.reshape(-1))


def fill_unbaked(array, hit, fallback, iterations=24):
    """Grow baked colour into texels the bake never reached.

    Some of the retopology's surface has NOTHING on the master to
    transfer: the inside of the mouth bag, the back of an eyeball, the
    lip roll. Those texels keep the image's fill value, which is black,
    and black patches on a lavender muzzle read as holes in the face.
    A dedicated white-emission bake gives an exact HIT MASK -- the one
    way to tell an unreached texel from a legitimately near-black one,
    since the garment's own base colour is 0.003 linear -- and the
    baked neighbourhood is then grown into the gaps.

    Whatever is still unreached after the dilation takes ``fallback``,
    so nothing is ever left at the fill value.
    """
    import numpy as np

    out = array.copy()
    mask = hit.copy()
    for _ in range(iterations):
        if mask.all():
            break
        source = np.zeros_like(out)
        weight = np.zeros(mask.shape, dtype=np.float32)
        for shift, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            rolled_mask = np.roll(mask, shift, axis=axis)
            rolled_data = np.roll(out, shift, axis=axis)
            source += rolled_data * rolled_mask[..., None]
            weight += rolled_mask
        grow = (~mask) & (weight > 0)
        if not grow.any():
            break
        out[grow] = source[grow] / weight[grow][:, None]
        mask |= grow
    if not mask.all():
        out[~mask] = fallback
    return out, mask


def rewire_master(master, channel):
    """Point the master's Material Output at exactly one channel."""
    mat = master.data.materials[0]
    tree = mat.node_tree
    output = next(n for n in tree.nodes
                  if n.bl_idname == "ShaderNodeOutputMaterial")
    emission = tree.nodes.get("lb_bake_emit")
    if emission is None:
        emission = tree.nodes.new("ShaderNodeEmission")
        emission.name = "lb_bake_emit"
        emission.inputs["Strength"].default_value = 1.0

    base = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeTexImage"
                and n.image.name == "Image_0")
    separate = next(n for n in tree.nodes
                    if n.bl_idname == "ShaderNodeSeparateColor")

    for link in list(emission.inputs["Color"].links):
        tree.links.remove(link)
    if channel == "base_color":
        tree.links.new(base.outputs["Color"], emission.inputs["Color"])
    elif channel == "metallic":
        tree.links.new(separate.outputs["Blue"], emission.inputs["Color"])
    elif channel == "roughness":
        tree.links.new(separate.outputs["Green"], emission.inputs["Color"])
    elif channel == "hit_mask":
        emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    else:
        raise ValueError(channel)
    tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])


def restore_master(master):
    mat = master.data.materials[0]
    tree = mat.node_tree
    output = next(n for n in tree.nodes
                  if n.bl_idname == "ShaderNodeOutputMaterial")
    bsdf = next(n for n in tree.nodes
                if n.bl_idname == "ShaderNodeBsdfPrincipled")
    tree.links.new(bsdf.outputs["BSDF"], output.inputs["Surface"])


def projection_cage(obj, name, distance=0.045):
    """A copy of ``obj`` pushed straight out along its own forward axis.

    THIS IS WHY THE EYEBALLS NEED A CAGE. Selected-to-active fires each
    ray along the low-poly's own NORMAL, and a sphere's normals do not
    all point out of the head: past about 45 degrees of polar angle the
    medial ones aim across the skull, so no ray budget can reach the
    master and 63-65% of the VISIBLE eyeball came back as hole-fill even
    with a 60 mm ray. A cage replaces the direction: Blender traces from
    each cage vertex to its low-poly partner, so a cage that is the
    eyeball translated bodily forward gives every vertex the SAME
    forward ray, which is an orthographic projection of the painted iris
    onto the sphere -- exactly the transfer this asset needs, since the
    master's eye is a flat painted almond and not a ball.
    """
    matrix = np.array(obj.matrix_world, dtype=np.float64)
    rotation = matrix[:3, :3]
    rotation = rotation / np.maximum(np.linalg.norm(rotation, axis=0), 1e-12)
    forward = rotation @ np.array([0.0, 0.0, 1.0])

    mesh = obj.data.copy()
    mesh.name = name
    cage = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(cage)
    cage.matrix_world = obj.matrix_world.copy()
    cage.location = obj.location + Vector(forward * distance)
    cage.hide_render = True
    return cage


def bake_into(master, low_objects, node, bake_type, *, extrusion, ray,
              margin=8, cages=None, extra_sources=()):
    """Selected-to-active bake of `master` (and `extra_sources`, more
    objects selected beside it -- the wrist repair's folded strip clones)
    into each low object's active image node."""
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    settings = scene.render.bake
    settings.use_selected_to_active = True
    settings.use_cage = False
    settings.cage_object = None
    settings.cage_extrusion = extrusion
    settings.max_ray_distance = ray
    settings.margin = margin
    # ADJACENT_FACES, not EXTEND. Extending every island's padding
    # outward lets neighbouring islands overwrite each other's margins,
    # and texture filtering then samples the pollution: the tail, whose
    # island is long and thin so that its interior is near an edge
    # everywhere, came out banded down its whole length.
    try:
        settings.margin_type = "ADJACENT_FACES"
    except (AttributeError, TypeError):
        pass
    settings.use_clear = False
    if bake_type == "NORMAL":
        settings.normal_space = "TANGENT"

    for low in low_objects:
        cage = (cages or {}).get(low.name)
        settings.use_cage = cage is not None
        settings.cage_object = cage
        material = low.data.materials[0]
        material.node_tree.nodes.active = node[low.name]
        for obj in bpy.context.view_layer.objects:
            obj.select_set(False)
        master.select_set(True)
        for source in extra_sources:
            source.select_set(True)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        bpy.ops.object.bake(type=bake_type)


def save_image(image, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    image.filepath_raw = str(Path(path).resolve())
    image.file_format = "PNG"
    image.save()
    return str(Path(path).resolve())


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()
    # A variant writes to its own directories so that a layout
    # experiment can be BAKED and looked at without overwriting the
    # sealed deliverable while the decision is still open.
    variant = str(job.get("variant", "")).strip()
    suffix = f"_{variant}" if variant else ""
    texture_dir = out_dir / ("textures" + suffix)

    master = common.open_master()
    report = {"stage": "s4_uvbake", "gpu": enable_gpu()}

    source = out_dir / "stages" / "r3_limbs.blend"
    names = [common.SHELL_OBJECT, common.EYE_L_OBJECT, common.EYE_R_OBJECT,
             common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT,
             common.TONGUE_OBJECT]
    appended = boards.append_objects(source, names)
    objects = {obj.name: obj for obj in appended}
    shell = objects[common.SHELL_OBJECT]
    eyes = [objects[common.EYE_L_OBJECT], objects[common.EYE_R_OBJECT]]

    # --- UVs ----------------------------------------------------------
    t0 = time.time()
    # 40 degrees, not 66. MEASURED: at 66 the angle-based projection
    # merges the layered lower back -- trouser, sash panel and tail base
    # sit within 20-70 mm of each other with near-parallel normals --
    # into single islands that then FOLD ONTO THEMSELVES. 1.72% of the
    # covered atlas came back double-covered by 1,194 face pairs, which
    # is what painted a stepped band of skin colour down the back of the
    # trouser leg. At 40 that falls to 0.05% and 36 pairs, and the band
    # is gone. Verified by s7_uvprobe, not by eye alone.
    smart_unwrap(shell, angle_deg=float(job.get("uv_angle", 40.0)),
                 # REPACK by default: smart_project's own packing leaves 26.8%
                 # of the atlas used; a concave repack at the same angle
                 # reaches 35.2% with the overlap unchanged (0.042% vs
                 # 0.048%) and the texel-density spread unchanged (1.17).
                 # Judged on the render, not the metric: leaf-region
                 # sharpness recovers from 0.88 of the master to 0.93.
                 repack=bool(job.get("uv_repack", True)),
                 # A 5 mm island margin at 40 degrees costs most of the
                 # atlas: many small islands each pay the gap twice, and
                 # usable UV area fell to 9.8%, which is 1.35 mm per
                 # texel. 1.8 mm brings it back to 23.1% (0.88 mm per
                 # texel) with the overlap unchanged at 0.05% -- the
                 # gap was never what was folding the islands.
                 margin=float(job.get("uv_margin", 0.0012)))
    squeeze_uv_v(shell, SHELL_V_TOP)
    for eye in eyes:
        fisheye_uv(eye, EYE_BOXES[eye.name])
    for name in (common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT,
                 common.TONGUE_OBJECT):
        smart_unwrap(objects[name], angle_deg=66.0, margin=0.02)
    report["uv"] = {
        "shell_seconds": round(time.time() - t0, 1),
        "shell_islands_packed_into_v": SHELL_V_TOP,
        "eye_boxes": {k: list(v) for k, v in EYE_BOXES.items()},
        "layout": "shell by angle-based smart projection into the lower "
                  f"{SHELL_V_TOP:.0%} of UV space; each eye polar-mapped "
                  "into a reserved box in the top strip so shell and eyes "
                  "share one atlas and one material",
    }

    # --- materials and target images ----------------------------------
    images = {}
    for key, _channel, colourspace, size in CHANNELS:
        fill = ((0.5, 0.5, 1.0, 1.0) if key == "normal"
                else (0.0, 0.0, 0.0, 1.0))
        images[key] = make_image(f"LB_beeruz_{key}", size, colourspace, fill)

    material, nodes = body_material(images)
    baked_objects = [shell] + eyes
    for obj in baked_objects:
        obj.data.materials.clear()
        obj.data.materials.append(material)

    teeth_material = flat_material(TEETH_MATERIAL, (0.62, 0.60, 0.56),
                                   roughness=0.30)
    tongue_material = flat_material(TONGUE_MATERIAL, (0.24, 0.055, 0.075),
                                    roughness=0.42)
    for name in (common.TEETH_UP_OBJECT, common.TEETH_LO_OBJECT):
        objects[name].data.materials.clear()
        objects[name].data.materials.append(teeth_material)
    objects[common.TONGUE_OBJECT].data.materials.clear()
    objects[common.TONGUE_OBJECT].data.materials.append(tongue_material)

    # --- bakes ---------------------------------------------------------
    # Short rays. A 30 mm ray budget is far more than this retopology
    # needs -- its p95 deviation from the approved surface is 2.6 mm --
    # and it is enough for a ray leaving the back of the trouser leg to
    # cross the 20 mm gap and land on the TAIL, which baked a stepped
    # band of skin down the back of the garment. 12 mm covers every real
    # gap; anything a shorter ray now misses is caught by the hit-mask
    # hole fill instead of being filled with the wrong surface.
    extrusion = float(job.get("cage_extrusion", 0.003))
    ray = float(job.get("max_ray_distance", 0.012))
    # Padding has to stay inside the gap the UV layout leaves, or two
    # islands' margins meet and each overwrites the other's.
    # 4 px, inside the 4.9 px island gap a 1.2 mm UV margin leaves
    # at 4096, so two islands' padding cannot meet.
    bake_margin = int(job.get("bake_margin", 4))

    # THE EYEBALLS NEED THEIR OWN RAY BUDGET, and this is why the shell's
    # short ray cannot simply be shared. An eyeball of radius 23 mm is
    # tangent to the head at the iris centre, so only its front pole is
    # within a few millimetres of the master; by the aperture rim at 74
    # degrees the sphere is already more than 12 mm inside the skull. Run
    # under the shell's settings, the bake reached only 27% of the
    # VISIBLE cap and the rest of Gary's painted iris was dilated in from
    # that patch. The shell keeps its short ray because its neighbours
    # are close enough to jump to; the eyeball has no neighbours inside
    # the skull, so a long ray there is safe.
    eye_extrusion = float(job.get("eye_cage_extrusion", 0.002))
    eye_ray = float(job.get("eye_max_ray_distance", 0.060))
    eyeball_set = {common.EYE_L_OBJECT, common.EYE_R_OBJECT}
    shell_group = [o for o in baked_objects if o.name not in eyeball_set]
    eye_group = [o for o in baked_objects if o.name in eyeball_set]
    cage_distance = float(job.get("eye_cage_distance", 0.045))
    eye_cages = {obj.name: projection_cage(obj, f"lb_cage_{obj.name}",
                                           cage_distance)
                 for obj in eye_group}
    passes = ((shell_group, extrusion, ray, None),
              (eye_group, eye_extrusion, eye_ray, eye_cages))

    timings = {}
    for key, channel, _cs, _size in CHANNELS:
        node_for = {obj.name: nodes[key] for obj in baked_objects}
        t0 = time.time()
        if key == "normal":
            restore_master(master)
            for group, group_extrusion, group_ray, group_cages in passes:
                if group:
                    bake_into(master, group, node_for, "NORMAL",
                              extrusion=group_extrusion, ray=group_ray,
                              margin=bake_margin, cages=group_cages)
        else:
            rewire_master(master, channel)
            for group, group_extrusion, group_ray, group_cages in passes:
                if group:
                    bake_into(master, group, node_for, "EMIT",
                              extrusion=group_extrusion, ray=group_ray,
                              margin=bake_margin, cages=group_cages)
        timings[key] = round(time.time() - t0, 1)
    restore_master(master)

    # --- hit mask, one per resolution ---------------------------------
    masks = {}
    mask_paths = {}
    for size in sorted({size for _k, _c, _cs, size in CHANNELS}):
        mask_image = make_image(f"LB_hitmask_{size}", size, "Non-Color",
                                (0.0, 0.0, 0.0, 1.0))
        node_for = {}
        for obj in baked_objects:
            node = material.node_tree.nodes.new("ShaderNodeTexImage")
            node.image = mask_image
            node_for[obj.name] = node
        rewire_master(master, "hit_mask")
        t0 = time.time()
        # Same split as the channel bakes, or the mask would describe a
        # bake that did not happen.
        for group, group_extrusion, group_ray, group_cages in passes:
            if group:
                bake_into(master, group, node_for, "EMIT",
                          extrusion=group_extrusion, ray=group_ray,
                          margin=bake_margin, cages=group_cages)
        timings[f"hit_mask_{size}"] = round(time.time() - t0, 1)
        masks[size] = image_to_array(mask_image)[:, :, 0] > 0.5
        mask_paths[size] = save_image(
            mask_image, texture_dir / f"beeruz_hitmask_{size}.png")
        for node in node_for.values():
            material.node_tree.nodes.remove(node)
        bpy.data.images.remove(mask_image)
    restore_master(master)

    fill_report = {}
    for key, _c, _cs, size in CHANNELS:
        image = images[key]
        array = image_to_array(image)
        hit = masks[size]
        if key == "normal":
            fallback = np.array([0.5, 0.5, 1.0, 1.0][:image.channels],
                                dtype=np.float32)
        else:
            reached = array[hit]
            fallback = (reached.mean(axis=0) if len(reached)
                        else np.zeros(image.channels, dtype=np.float32))
        filled, covered = fill_unbaked(array, hit, fallback)
        array_to_image(image, filled)
        fill_report[key] = {
            "hit_pct": round(float(hit.mean() * 100), 3),
            "after_fill_pct": round(float(covered.mean() * 100), 3),
            "fallback": [round(float(v), 5) for v in fallback],
        }
    report["hit_masks"] = {
        "what": "where the bake actually reached the master. Kept on "
                "disk because it is the only way to tell an unreached "
                "texel from a legitimately near-black one.",
        "images": {str(k): v for k, v in mask_paths.items()},
    }
    report["hole_fill"] = {
        "why": "the retopology has surface with nothing on the master to "
               "transfer -- the mouth bag, the back of each eyeball, the "
               "lip roll. Those texels stayed at the image fill value, "
               "and black patches on a lavender muzzle read as holes in "
               "the face.",
        "channels": fill_report,
    }

    written = {}
    for key, _c, _cs, _size in CHANNELS:
        written[key] = save_image(images[key],
                                  texture_dir / f"beeruz_{key}.png")
    report["bake"] = {
        "method": "selected-to-active; base colour, metallic and roughness "
                  "transferred as EMIT after rewiring the master's own "
                  "Material Output to that single channel (Cycles has no "
                  "metallic pass, and EMIT removes the lighting model from "
                  "the other two as well); normal baked native in tangent "
                  "space",
        "cage_extrusion_m": extrusion,
        "max_ray_distance_m": ray,
        "eye_cage_extrusion_m": eye_extrusion,
        "eye_max_ray_distance_m": eye_ray,
        "eye_cage_distance_m": cage_distance,
        "eye_ray_direction": "a translated cage, so every eyeball ray "
                             "runs along the eye's forward axis "
                             "instead of along its own normal",
        "why_two_ray_budgets": "the shell's neighbours are close enough "
                               "for a long ray to jump to (the trouser "
                               "leg reached the tail at 30 mm); the "
                               "eyeball is alone inside the skull and is "
                               "more than 12 mm deep at its aperture rim",
        "margin_px": bake_margin,
        "seconds": timings,
        "images": written,
        "sizes": {key: size for key, _c, _cs, size in CHANNELS},
    }

    # --- coverage check -------------------------------------------------
    coverage = {}
    for key, _c, _cs, size in CHANNELS:
        image = images[key]
        buf = np.empty(size * size * image.channels, dtype=np.float32)
        image.pixels.foreach_get(buf)
        buf = buf.reshape(-1, image.channels)
        if key == "normal":
            filled = np.abs(buf[:, 2] - 1.0) > 1e-4
            filled |= np.abs(buf[:, 0] - 0.5) > 1e-4
        else:
            filled = buf[:, :3].max(axis=1) > 1e-4
        coverage[key] = {
            "filled_pct": round(float(filled.mean() * 100), 3),
            "mean_rgb": [round(float(buf[filled, c].mean()), 4)
                         if filled.any() else None for c in range(3)],
        }
    report["texture_coverage"] = coverage

    for cage in eye_cages.values():
        bpy.data.objects.remove(cage, do_unlink=True)
    master.hide_render = True
    master.hide_viewport = True
    blend = out_dir / "stages" / ("r4_textured" + suffix + ".blend")
    common.save_as(blend)
    report["blend"] = blend.as_posix()
    report["materials"] = sorted({m.name for obj in objects.values()
                                  for m in obj.data.materials if m})
    report["wall_seconds"] = round(time.time() - started, 1)
    common.write_json(out_dir / ("s4_uvbake" + suffix + ".json"), report)
    common.announce({"stage": "s4_uvbake", "ok": True,
                     "blend": blend.as_posix(),
                     "coverage": {k: v["filled_pct"]
                                  for k, v in coverage.items()}})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
