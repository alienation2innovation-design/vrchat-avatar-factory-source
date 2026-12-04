"""Bake hand4-a's approved appearance onto the retopology it was reduced to.

Gary's requirement 8, applied to the hand: base colour, normals, roughness
and metallic transferred DIRECTLY from the exact pinned Meshy asset, with
recorded hit/correspondence evidence.

    hand4a master (965,257 v / 1,930,510 t, 4096/4096/2048 textures)
      -> emission-rewired, one channel at a time
      -> baked selected-to-active onto hand4a-retopo (4,543 v / 9,082 t)
      -> onto the retopology's OWN INHERITED UV LAYOUT
      -> LB_Beeruz_Hands, 2048 basecolor / 2048 normal / 1024 metal-rough

WHY THE INHERITED LAYOUT. The decimation carried hand4-a's own UVs
through, and `factory.qa.uvatlas` measured them usable as a bake target:
55.7567% coverage at 2048 square, 235 of 2,338,607 covered texels doubly
covered, nothing outside the unit square. Re-unwrapping would throw away
the one layout that is already in exact correspondence with the master's
painted texture; keeping it makes the base-colour transfer as close to a
resample of the approved image as a bake can be.

WHY IT IS RE-BAKED AT ALL, then, rather than copied. Two reasons, and the
second is the load-bearing one:

  * BUDGET. hand4-a ships 4096 base colour + 4096 normal + 2048
    metallic-roughness. Alongside the body's atlas that is over
    `PC_BUDGETS["texture_memory_mb"] = 75` before a single other texture
    is counted.
  * DETAIL. 1,930,510 triangles became 9,082. Everything that reduction
    cost is geometric, and a TANGENT-space normal bake from the master is
    the only thing that puts it back. A copied normal map carries the
    master's own surface detail and NONE of the shape the decimation
    removed.

EVERYTHING GOES THROUGH EMISSION, exactly as the body's S4 stage does:
the master's Material Output is rewired to carry precisely the channel
being transferred, so each bake is a texture transfer with no lighting
model in the way. Cycles has no metallic bake pass at all, so the trick is
forced there anyway.

THE MASTER'S NODE LAYOUT IS DISCOVERED, NOT ASSUMED. `s4_uvbake.rewire_master`
reaches for a node whose image is literally named `Image_0` and for the one
Separate Color node in the tree. That is true of this GLB today and it is
true by accident: import two glTFs into one session and the second one's
images are `Image_0.001`. Here the wiring is found by walking backwards
from the Principled BSDF's own sockets, which is what the channel actually
means.

    blender -b --factory-startup --python blender_scripts/authoring/lord_z/hand_bake.py -- \
        --master <hand4a.glb> --master_sha256 <expected> \
        --low <hand4a-retopo.glb> --low_sha256 <expected> \
        --unit_to_m 0.145493 --out <dir>

Prints HAND_BAKE_OK. Blender exits 0 on an uncaught exception, so grep for
the sentinel and never for the exit code.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

import bmesh
import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from blender_scripts.authoring.lb_retopo import s4_uvbake as S4  # noqa: E402
from blender_scripts.authoring import stage_report               # noqa: E402

HANDS_MATERIAL = "LB_Beeruz_Hands"
UV_LAYER = "UVMap"
WELD_REL = 1e-5

#: (key, master channel, colourspace, default size, fill)
CHANNELS = (
    ("basecolor", "base_color", "sRGB", 2048, (0.0, 0.0, 0.0, 1.0)),
    ("metallic", "metallic", "Non-Color", 1024, (0.0, 0.0, 0.0, 1.0)),
    ("roughness", "roughness", "Non-Color", 1024, (0.0, 0.0, 0.0, 1.0)),
    ("normal", "normal", "Non-Color", 2048, (0.5, 0.5, 1.0, 1.0)),
)

#: The bake never reaches every texel: a UV island's interior is covered,
#: its outer margin is grown, and the 44% of the atlas no island touches
#: is never written at all. The hit mask is a dedicated white-emission
#: bake, and it is the ONLY way to tell a texel the bake missed from one
#: it legitimately wrote near-black -- the same reason the body needed it.
HIT_KEY = "hit"


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def import_glb(path):
    """Import, collect the meshes, and put the mesh in ONE space.

    glTF import leaves a Y-up -> Z-up rotation on the OBJECT, so
    `obj.data.vertices` and `matrix_world @ co` are two different spaces.
    Both the master and the low go through the same treatment, so they stay
    coincident -- which is the entire premise of a selected-to-active bake.
    """
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    fresh = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
    if not fresh:
        raise SystemExit("the GLB carried no mesh: %s" % path)
    for obj in fresh:
        obj.data.transform(obj.matrix_world)
        obj.matrix_world = Matrix.Identity(4)
    return fresh


def join_into_one(objects, name):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    if len(objects) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = name
    obj.data.name = name
    return obj


def weld(obj, rel=WELD_REL):
    """Weld the UV-island split the glTF container forced.

    A glTF cannot share a vertex between UV islands, so the raw import is
    split along every seam. Welding merges the VERTICES; the UVs live on
    the face corners and survive it, which is why this can be done to a
    bake target without losing the layout being baked into.
    """
    before = len(obj.data.vertices)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                             dist=float(max(obj.dimensions)) * rel)
    bm.to_mesh(obj.data)
    bm.free()
    return before, len(obj.data.vertices)


def discover_channels(material):
    """What the master's own shader says each channel is, by socket.

    Returns {channel: ("link", node, socket)} or {channel: ("const", value)}.
    Nothing here matches on a node NAME or an image name: a channel is
    whatever reaches the Principled BSDF's socket of that name.
    """
    tree = material.node_tree
    bsdf = next((n for n in tree.nodes
                 if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        raise SystemExit("the master material %r has no Principled BSDF: "
                         "nothing here knows what its channels are"
                         % material.name)
    found = {}
    for channel, socket_name in (("base_color", "Base Color"),
                                 ("metallic", "Metallic"),
                                 ("roughness", "Roughness")):
        socket = bsdf.inputs[socket_name]
        if socket.links:
            link = socket.links[0]
            found[channel] = ("link", link.from_node, link.from_socket)
        else:
            value = socket.default_value
            try:
                value = tuple(float(c) for c in value)
            except TypeError:
                value = (float(value),) * 3 + (1.0,)
            found[channel] = ("const", value)
    return bsdf, found


def describe_discovery(found):
    out = {}
    for channel, entry in found.items():
        if entry[0] == "link":
            _kind, node, socket = entry
            image = getattr(node, "image", None)
            out[channel] = {
                "from": "%s.%s" % (node.bl_idname, socket.name),
                "node_name": node.name,
                "image": None if image is None else image.name,
                "image_size": None if image is None else list(image.size),
            }
        else:
            out[channel] = {"from": "constant", "value": list(entry[1])}
    return out


def rewire(master, found, channel):
    """Point every one of the master's materials at exactly one channel."""
    for material in master.data.materials:
        tree = material.node_tree
        output = next(n for n in tree.nodes
                      if n.bl_idname == "ShaderNodeOutputMaterial")
        emission = tree.nodes.get("af_hand_bake_emit")
        if emission is None:
            emission = tree.nodes.new("ShaderNodeEmission")
            emission.name = "af_hand_bake_emit"
            emission.inputs["Strength"].default_value = 1.0
        for link in list(emission.inputs["Color"].links):
            tree.links.remove(link)
        if channel == HIT_KEY:
            emission.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        else:
            entry = found[channel]
            if entry[0] == "link":
                tree.links.new(entry[2], emission.inputs["Color"])
            else:
                value = entry[1]
                emission.inputs["Color"].default_value = (
                    value[0], value[1 % len(value)], value[2 % len(value)],
                    1.0)
        tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])


def restore(master, bsdf_by_material):
    for material in master.data.materials:
        tree = material.node_tree
        output = next(n for n in tree.nodes
                      if n.bl_idname == "ShaderNodeOutputMaterial")
        tree.links.new(bsdf_by_material[material.name].outputs["BSDF"],
                       output.inputs["Surface"])


def hands_material(images):
    """A Principled tree whose four image nodes are the bake targets."""
    mat = bpy.data.materials.new(HANDS_MATERIAL)
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = tree.nodes.new("ShaderNodeBsdfPrincipled")
    tree.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    nodes = {}
    for index, (key, socket) in enumerate((("basecolor", "Base Color"),
                                           ("metallic", "Metallic"),
                                           ("roughness", "Roughness"))):
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = images[key]
        node.location = (-700, 400 - 300 * index)
        tree.links.new(node.outputs["Color"], bsdf.inputs[socket])
        nodes[key] = node

    normal_tex = tree.nodes.new("ShaderNodeTexImage")
    normal_tex.image = images["normal"]
    normal_tex.location = (-900, -500)
    normal_map = tree.nodes.new("ShaderNodeNormalMap")
    normal_map.location = (-500, -500)
    tree.links.new(normal_tex.outputs["Color"], normal_map.inputs["Color"])
    tree.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])
    nodes["normal"] = normal_tex

    # A bake target and nothing else: the hit mask is evidence, not a
    # channel the shader has any use for.
    hit = tree.nodes.new("ShaderNodeTexImage")
    hit.image = images[HIT_KEY]
    hit.location = (-900, -900)
    nodes[HIT_KEY] = hit
    return mat, bsdf, nodes


def pack_metal_rough(metal_array, rough_array, size, name):
    """One glTF metallicRoughness image: G = roughness, B = metallic.

    Blender's exporter will combine two separate images on its own, at a
    resolution it picks. Composing it here means the shipped texture is the
    one that was measured.
    """
    image = S4.make_image(name, size, "Non-Color", (0.0, 0.0, 0.0, 1.0))
    packed = np.zeros((size, size, 4), dtype=np.float32)
    packed[..., 0] = 1.0
    packed[..., 1] = rough_array[..., 0]
    packed[..., 2] = metal_array[..., 0]
    packed[..., 3] = 1.0
    S4.array_to_image(image, packed)
    return image, packed


def rewire_to_packed(mat, nodes, packed_image):
    """Swap the two single-channel nodes for the packed one."""
    tree = mat.node_tree
    bsdf = next(n for n in tree.nodes
                if n.bl_idname == "ShaderNodeBsdfPrincipled")
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = packed_image
    node.location = (-1100, 100)
    separate = tree.nodes.new("ShaderNodeSeparateColor")
    separate.location = (-800, 100)
    tree.links.new(node.outputs["Color"], separate.inputs["Color"])
    tree.links.new(separate.outputs["Green"], bsdf.inputs["Roughness"])
    tree.links.new(separate.outputs["Blue"], bsdf.inputs["Metallic"])
    for key in ("metallic", "roughness"):
        tree.nodes.remove(nodes.pop(key))
    nodes["metallic_roughness"] = node
    return node


def texture_memory_mb(sizes):
    """Block-compressed with mipmaps, the way the platform stores them.

    DXT1 is half a byte a texel and DXT5 one; the mip chain adds a third.
    This is an ESTIMATE and is labelled as one in the report -- nothing in
    the repo measures the shipped figure yet.
    """
    total = 0.0
    for size, bytes_per_texel in sizes:
        total += size * size * bytes_per_texel * (4.0 / 3.0)
    return total / (1024.0 * 1024.0)


def main():
    started = time.time()
    argv = args()
    out_dir = argv["out"]
    os.makedirs(out_dir, exist_ok=True)

    master_path = argv["master"]
    low_path = argv["low"]
    unit_to_m = float(argv.get("unit_to_m", 0.145493))
    extrusion_mm = float(argv.get("extrusion_mm", 2.0))
    ray_mm = float(argv.get("ray_mm", 4.0))
    margin = int(argv.get("margin", 8))

    sizes = {}
    for key, _src, _cs, default, _fill in CHANNELS:
        sizes[key] = int(argv.get(key + "_size", default))
    sizes[HIT_KEY] = sizes["basecolor"]

    report = {
        "schema": "af-hand-bake/1",
        "stage": "0.3.2-hand-bake",
        "blender": bpy.app.version_string,
        "material": HANDS_MATERIAL,
        "uv_layout": ("INHERITED from hand4-a through the decimation; "
                      "proved usable by factory.qa.uvatlas"),
        "sizes": dict(sizes),
    }

    for label, path, expected_key in (("master", master_path, "master_sha256"),
                                      ("low", low_path, "low_sha256")):
        digest = sha256_file(path)
        expected = argv.get(expected_key)
        report[label] = {"path": path.replace("\\", "/"), "sha256": digest}
        if expected and expected != digest:
            report["refusals"] = ["%s hash mismatch: expected %s, got %s"
                                  % (label, expected, digest)]
            with open(os.path.join(out_dir, "bake.json"), "w",
                      newline="\n") as fh:
                json.dump(report, fh, indent=2, sort_keys=True)
            raise SystemExit("%s hash mismatch" % label)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    report["gpu"] = S4.enable_gpu()

    master = join_into_one(import_glb(master_path), "hand4a_master")
    report["master"]["vertices_raw"] = len(master.data.vertices)
    report["master"]["triangles"] = sum(
        len(p.vertices) - 2 for p in master.data.polygons)
    report["master"]["materials"] = [m.name for m in master.data.materials
                                     if m is not None]
    if not master.data.materials or master.data.materials[0] is None:
        raise SystemExit("the master carries no material: there is nothing "
                         "to transfer")

    low = join_into_one(import_glb(low_path), "hand4a_retopo")
    welded_from, welded_to = weld(low)
    report["low"] = dict(report["low"])
    report["low"].update({
        "vertices_raw": welded_from,
        "vertices_welded": welded_to,
        "triangles": sum(len(p.vertices) - 2 for p in low.data.polygons),
        "uv_layers_in": [layer.name for layer in low.data.uv_layers],
    })
    if not low.data.uv_layers:
        raise SystemExit("the retopology has no UV layer: there is nothing "
                         "to bake into")

    # NAME IT LIKE THE BODY'S. `bpy.ops.object.join()` merges UV layers by
    # NAME; a hand whose layer is called anything else arrives in the
    # assembled mesh as a SECOND layer, and every face that is not a hand
    # reads (0, 0) in it.
    low.data.uv_layers[0].name = UV_LAYER
    while len(low.data.uv_layers) > 1:
        low.data.uv_layers.remove(low.data.uv_layers[1])
    report["low"]["uv_layer_out"] = low.data.uv_layers[0].name

    extent = float(max(low.dimensions))
    extrusion = (extrusion_mm / 1000.0) / unit_to_m
    ray = (ray_mm / 1000.0) / unit_to_m
    report["projection"] = {
        "unit_to_m": unit_to_m,
        "extrusion_mm": extrusion_mm, "extrusion_units": extrusion,
        "ray_mm": ray_mm, "ray_units": ray,
        "low_extent_units": extent,
        "low_extent_mm": extent * unit_to_m * 1000.0,
        "margin_px": margin,
        "why": ("the retopology's worst source->candidate distance is "
                "0.594 mm, so the cage has to clear that and stay well "
                "inside a finger's thickness"),
    }

    images = {}
    for key, _src, colourspace, _default, fill in CHANNELS:
        images[key] = S4.make_image(HANDS_MATERIAL + "_" + key, sizes[key],
                                    colourspace, fill)
    images[HIT_KEY] = S4.make_image(HANDS_MATERIAL + "_hit", sizes[HIT_KEY],
                                    "Non-Color", (0.0, 0.0, 0.0, 1.0))

    mat, _bsdf, nodes = hands_material(images)
    low.data.materials.clear()
    low.data.materials.append(mat)

    bsdf_by_material = {}
    found = None
    for material in master.data.materials:
        bsdf, discovered = discover_channels(material)
        bsdf_by_material[material.name] = bsdf
        if found is None:
            found = discovered
    report["master_channels_discovered"] = describe_discovery(found)

    node_for = {}
    timings = {}
    for key, source, _cs, _default, _fill in CHANNELS:
        if key == "normal":
            continue
        node_for[low.name] = nodes[key]
        rewire(master, found, source)
        mark = time.time()
        S4.bake_into(master, [low], node_for, "EMIT", extrusion=extrusion,
                     ray=ray, margin=margin)
        timings[key] = round(time.time() - mark, 3)

    node_for[low.name] = nodes[HIT_KEY]
    rewire(master, found, HIT_KEY)
    mark = time.time()
    S4.bake_into(master, [low], node_for, "EMIT", extrusion=extrusion,
                 ray=ray, margin=margin)
    timings[HIT_KEY] = round(time.time() - mark, 3)

    # THE NORMAL BAKE IS NOT AN EMISSION TRANSFER. It asks Cycles for the
    # master's shaded normal in the low's tangent space, which is what puts
    # 1,930,510 triangles' worth of shape back onto 9,082 -- so the master
    # has to be a shaded surface again first.
    restore(master, bsdf_by_material)
    node_for[low.name] = nodes["normal"]
    mark = time.time()
    S4.bake_into(master, [low], node_for, "NORMAL", extrusion=extrusion,
                 ray=ray, margin=margin)
    timings["normal"] = round(time.time() - mark, 3)
    report["bake_seconds"] = timings

    hit_array = S4.image_to_array(images[HIT_KEY])
    hit_mask = hit_array[..., 0] > 0.5
    covered = int(hit_mask.sum())
    report["hit_mask"] = {
        "size": sizes[HIT_KEY],
        "texels_total": int(hit_mask.size),
        "texels_hit": covered,
        "coverage_percent": round(100.0 * covered / hit_mask.size, 6),
        "why": ("correspondence evidence: a texel counted here is one a ray "
                "from the retopology actually landed on the approved "
                "surface for. It is NOT the same number as the UV atlas "
                "coverage, which only says an island claims the texel."),
    }
    if covered == 0:
        report["refusals"] = [
            "the hit mask is empty: not one ray reached the master, so "
            "every channel below is the image's fill value and none of it "
            "is a measurement"]
        with open(os.path.join(out_dir, "bake.json"), "w", newline="\n") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
        raise SystemExit("the bake transferred nothing")

    texture_dir = os.path.join(out_dir, "textures")
    os.makedirs(texture_dir, exist_ok=True)

    filled = {}
    channel_stats = {}
    for key, _src, _cs, _default, fill in CHANNELS:
        array = S4.image_to_array(images[key])
        if key == "normal":
            fallback = np.array(fill, dtype=np.float32)[:array.shape[2]]
        else:
            hit_at_size = hit_mask
            if array.shape[:2] != hit_mask.shape:
                # The hit mask is baked at the base-colour size; a smaller
                # channel needs it sampled, not resized by interpolation --
                # a blurred mask would claim texels nothing reached.
                step_y = hit_mask.shape[0] // array.shape[0]
                step_x = hit_mask.shape[1] // array.shape[1]
                hit_at_size = hit_mask[::step_y, ::step_x][
                    :array.shape[0], :array.shape[1]]
            median = np.median(array[hit_at_size], axis=0) \
                if hit_at_size.any() else np.array(fill, dtype=np.float32)
            fallback = median.astype(np.float32)
        mask = hit_mask
        if array.shape[:2] != hit_mask.shape:
            step_y = hit_mask.shape[0] // array.shape[0]
            step_x = hit_mask.shape[1] // array.shape[1]
            mask = hit_mask[::step_y, ::step_x][
                :array.shape[0], :array.shape[1]]
        grown, reached = S4.fill_unbaked(array, mask, fallback)
        S4.array_to_image(images[key], grown)
        filled[key] = grown
        inside = grown[mask] if mask.any() else grown.reshape(-1, grown.shape[2])
        channel_stats[key] = {
            "size": sizes[key],
            "texels_hit": int(mask.sum()),
            "texels_after_dilation": int(reached.sum()),
            "texels_left_at_fallback": int(grown[..., 0].size
                                           - int(reached.sum())),
            "fallback": [round(float(c), 6) for c in np.atleast_1d(fallback)],
            "mean_within_hit": [round(float(c), 6)
                                for c in inside.mean(axis=0)],
        }
        channel_stats[key]["png"] = S4.save_image(
            images[key], os.path.join(texture_dir, key + ".png"))
    report["channels"] = channel_stats
    report["hit_mask"]["png"] = S4.save_image(
        images[HIT_KEY], os.path.join(texture_dir, "hit_mask.png"))

    orm_size = min(sizes["metallic"], sizes["roughness"])
    packed_image, _packed = pack_metal_rough(
        filled["metallic"], filled["roughness"], orm_size,
        HANDS_MATERIAL + "_metallic_roughness")
    report["metallic_roughness"] = {
        "size": orm_size,
        "layout": "R unused = 1.0, G = roughness, B = metallic (glTF)",
        "png": S4.save_image(packed_image,
                             os.path.join(texture_dir,
                                          "metallic_roughness.png")),
    }
    rewire_to_packed(mat, nodes, packed_image)

    report["texture_memory_estimate_mb"] = round(texture_memory_mb([
        (sizes["basecolor"], 0.5),      # DXT1
        (sizes["normal"], 1.0),         # DXT5
        (orm_size, 0.5),                # DXT1
    ]), 4)
    report["texture_memory_note"] = (
        "ESTIMATE: block-compressed with a mip chain. Nothing in this repo "
        "measures the shipped figure, so this is not a PASS against "
        "PC_BUDGETS['texture_memory_mb'].")

    bpy.data.objects.remove(master, do_unlink=True)
    for image in list(bpy.data.images):
        if image.users == 0 and image.name != images[HIT_KEY].name:
            bpy.data.images.remove(image)

    bpy.ops.object.select_all(action="DESELECT")
    low.select_set(True)
    bpy.context.view_layer.objects.active = low

    out_glb = os.path.join(out_dir, "hand4a-baked.glb")
    bpy.ops.export_scene.gltf(filepath=out_glb, export_format="GLB",
                              use_selection=True, export_apply=False,
                              export_materials="EXPORT",
                              export_image_format="AUTO")
    out_blend = os.path.join(out_dir, "hand4a-baked.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)
    report["stage_report"] = str(stage_report.write_stage_report(
        out_blend, stage="lord_z_hand_bake",
        extra={"glb": out_glb.replace("\\", "/"),
               "glb_sha256": sha256_file(out_glb)}))

    report["output"] = {
        "glb": out_glb.replace("\\", "/"),
        "glb_sha256": sha256_file(out_glb),
        "glb_bytes": os.path.getsize(out_glb),
        "blend": out_blend.replace("\\", "/"),
        "blend_sha256": stage_report.sha256_of(out_blend),
        "blend_bytes": os.path.getsize(out_blend),
    }
    report["duration_seconds"] = round(time.time() - started, 3)

    with open(os.path.join(out_dir, "bake.json"), "w", newline="\n") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)

    print(json.dumps({
        "hit_coverage_percent": report["hit_mask"]["coverage_percent"],
        "channels": {k: {"texels_hit": v["texels_hit"],
                         "texels_left_at_fallback": v["texels_left_at_fallback"]}
                     for k, v in channel_stats.items()},
        "texture_memory_estimate_mb": report["texture_memory_estimate_mb"],
        "glb_sha256": report["output"]["glb_sha256"],
        "seconds": report["duration_seconds"],
    }, indent=2, sort_keys=True))
    print("HAND_BAKE_OK")
    return 0


if __name__ == "__main__":
    main()
