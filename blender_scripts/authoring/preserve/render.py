# blender_scripts/authoring/preserve/render.py
"""Deterministic orthographic renders: buffers first, RGB as review evidence.

Every function that touches `bpy` imports it inside the function, so the
encoders and decoders at the bottom are host-importable and host-tested
(`tests/unit/preserve/test_buffers.py`); the Blender stage is
`preserve_buffers_stage.py`.

WHY THE ID AND NORMAL BUFFERS ARE ATTRIBUTE COLOURS. Workbench -- the one
engine whose repeated renders of one scene are bit-identical with
anti-aliasing OFF -- exposes only the Combined and Depth passes and ignores
node materials, so the plan's emission-driven `id_material` (kept below for
EEVEE/Cycles callers) cannot produce an id buffer under it. The stage
therefore writes each integer or vector field into a FACE-CORNER float
colour attribute, renders it FLAT-lit with `color_type = "VERTEX"`, and
decodes the float EXR back. An integer is spread over three 8-bit channels
(24 bits, exact after rounding even through a half-float colour buffer); a
unit normal is `(n + 1) / 2` per channel, which a half-float buffer
quantises to ~0.1 degree -- the render-noise calibration measures that
floor rather than anyone asserting it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ID_BACKGROUND = -1
_CHANNEL = 255.0


# --- encoders / decoders (host-importable, pure numpy) ----------------------

def encode_ids(values) -> np.ndarray:
    """Non-negative ints (< 2**24) -> (N,3) linear colour in [0,1]."""
    v = np.asarray(values, dtype=np.int64)
    if v.size and (v.min() < 0 or v.max() >= 1 << 24):
        raise ValueError("ids must lie in [0, 2**24)")
    return np.stack([(v & 255), (v >> 8) & 255, (v >> 16) & 255], axis=-1).astype(np.float64) / _CHANNEL


def decode_ids(rgb: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """(H,W,3) linear colour -> (H,W) int32 ids; background (alpha == 0 or
    the rendered pixel absent) is ID_BACKGROUND."""
    rgb = np.asarray(rgb, dtype=np.float64)
    ch = np.rint(np.clip(rgb, 0.0, 1.0) * _CHANNEL).astype(np.int64)
    ids = ch[..., 0] | (ch[..., 1] << 8) | (ch[..., 2] << 16)
    if alpha is not None:
        ids = np.where(np.asarray(alpha) > 0.5, ids, ID_BACKGROUND)
    return ids.astype(np.int32)


def encode_normals(normals) -> np.ndarray:
    n = np.asarray(normals, dtype=np.float64)
    return np.clip((n + 1.0) * 0.5, 0.0, 1.0)


def decode_normals(rgb: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    n = np.asarray(rgb, dtype=np.float64) * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(norm > 1e-9, n / np.where(norm > 1e-9, norm, 1.0), 0.0)
    if alpha is not None:
        n = np.where((np.asarray(alpha) > 0.5)[..., None], n, np.nan)
    return n.astype(np.float32)


def face_normals(V, F) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return n / np.where(norm > 1e-18, norm, 1.0)


def render_digest_body(*, engine: str, size_px: int, world_rgb, view_transform: str, passes,
                       render_aa: str, light: str, blender_version: str) -> dict:
    return {"schema": "af-preserve-render-digest/1", "engine": engine, "size_px": int(size_px),
            "world_rgb": [float(c) for c in world_rgb], "view_transform": view_transform,
            "passes": list(passes), "render_aa": render_aa, "light": light,
            "blender_version": blender_version}


# --- bpy ------------------------------------------------------------------

def orthographic_camera(name: str, centre, right, up, scale_m: float, size_px: int):
    """A camera looking along `-cross(right, up)` at `centre`, orthographic,
    `scale_m` metres across `size_px` pixels."""
    import bpy
    from mathutils import Matrix, Vector
    right = Vector(right).normalized(); up = Vector(up).normalized()
    view = -right.cross(up)                     # camera looks along -Z of its frame
    cam_data = bpy.data.cameras.new(name)
    cam_data.type = "ORTHO"; cam_data.ortho_scale = float(scale_m)
    cam_data.clip_start = 0.001; cam_data.clip_end = 100.0
    cam = bpy.data.objects.new(name, cam_data)
    bpy.context.collection.objects.link(cam)
    rot = Matrix((right, up, -view)).transposed().to_4x4()   # columns: X=right, Y=up, Z=-view
    cam.matrix_world = Matrix.Translation(Vector(centre) - view * 5.0) @ rot
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.resolution_x = scene.render.resolution_y = int(size_px)
    scene.render.resolution_percentage = 100
    return cam


def configure_deterministic(scene, *, engine: str = "BLENDER_WORKBENCH", world_rgb=(0.0, 0.0, 0.0)):
    """No anti-aliasing, no dither, no view transform, float EXR out: two
    renders of one scene must differ by nothing but the renderer's own
    noise, which `buffers.render_noise` then measures."""
    import bpy
    scene.render.engine = engine
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = "sRGB"
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.dither_intensity = 0.0
    scene.render.use_motion_blur = False
    scene.render.filter_size = 0.01
    if engine == "BLENDER_WORKBENCH":
        scene.display.render_aa = "OFF"
        shading = scene.display.shading
        shading.show_shadows = False
        shading.show_cavity = False
        shading.show_object_outline = False
        shading.show_specular_highlight = False
        shading.show_backface_culling = False
        shading.use_dof = False
    if scene.world is None:
        scene.world = bpy.data.worlds.new("preserve_world")
    scene.world.use_nodes = False
    scene.world.color = tuple(float(c) for c in world_rgb)
    view_layer = scene.view_layers[0]
    view_layer.use_pass_z = True
    view_layer.use_pass_normal = True          # honoured by EEVEE/Cycles; Workbench has no Normal pass


def clay_material(obj, grey: float = 0.62):
    import bpy
    mat = bpy.data.materials.new("preserve_clay")
    mat.diffuse_color = (grey, grey, grey, 1.0)
    mat.roughness = 1.0
    obj.data.materials.clear(); obj.data.materials.append(mat)
    return mat


def id_material(obj, attribute: str):
    """An emission material driven by an `Attribute` node (EEVEE/Cycles).
    Workbench ignores it; the stage uses `attribute_colour` there."""
    import bpy
    mat = bpy.data.materials.new(f"preserve_id_{attribute}")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes; links = mat.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    attr = nodes.new("ShaderNodeAttribute"); attr.attribute_name = attribute
    emit = nodes.new("ShaderNodeEmission"); out = nodes.new("ShaderNodeOutputMaterial")
    links.new(attr.outputs["Fac"], emit.inputs["Color"]); links.new(emit.outputs[0], out.inputs[0])
    obj.data.materials.clear(); obj.data.materials.append(mat)
    return mat


def attribute_colour(obj, name: str, per_face_rgb: np.ndarray):
    """Write one linear RGB per FACE into a FACE-CORNER float colour
    attribute and make it the active colour, so Workbench `VERTEX` colour
    mode renders exactly that colour across each face."""
    mesh = obj.data
    rgb = np.asarray(per_face_rgb, dtype=np.float64)
    if rgb.shape != (len(mesh.polygons), 3):
        raise ValueError(f"{name}: expected {(len(mesh.polygons), 3)} colours, got {rgb.shape}")
    existing = mesh.color_attributes.get(name)
    if existing is not None:
        mesh.color_attributes.remove(existing)
    attr = mesh.color_attributes.new(name=name, type="FLOAT_COLOR", domain="CORNER")
    loop_face = np.empty(len(mesh.loops), dtype=np.int64)
    starts = np.empty(len(mesh.polygons), dtype=np.int64)
    totals = np.empty(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    for f, (s, t) in enumerate(zip(starts.tolist(), totals.tolist())):
        loop_face[s:s + t] = f
    colours = np.concatenate([rgb[loop_face], np.ones((len(mesh.loops), 1))], axis=1)
    attr.data.foreach_set("color", colours.ravel().astype(np.float32))
    mesh.color_attributes.active_color = attr
    index = list(mesh.color_attributes).index(attr)
    mesh.color_attributes.active_color_index = index
    mesh.color_attributes.render_color_index = index      # what a RENDER reads, not the viewport
    mesh.update()
    return attr


def render_buffers(out_dir: Path, tag: str) -> dict:
    """Render once; return the Image, Depth and (when the engine provides
    it) Normal passes as arrays via the compositor's File Output node
    (EXR, one file per pass). Row 0 is the TOP of the image."""
    import bpy
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    for n in list(tree.nodes):
        tree.nodes.remove(n)
    rl = tree.nodes.new("CompositorNodeRLayers")
    fo = tree.nodes.new("CompositorNodeOutputFile")
    fo.base_path = str(out_dir); fo.format.file_format = "OPEN_EXR"; fo.format.color_depth = "32"
    fo.format.color_mode = "RGBA"
    fo.file_slots.clear()
    slots = [("rgb", "Image"), ("depth", "Depth")]
    if "Normal" in rl.outputs:
        slots.append(("normal", "Normal"))
    for slot, output in slots:
        fo.file_slots.new(f"{tag}-{slot}-")
        tree.links.new(rl.outputs[output], fo.inputs[f"{tag}-{slot}-"])
    composite = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], composite.inputs["Image"])
    bpy.ops.render.render(write_still=False)
    frame = scene.frame_current
    out = {}
    for slot, _output in slots:
        path = out_dir / f"{tag}-{slot}-{frame:04d}.exr"
        img = bpy.data.images.load(str(path))
        w, h = img.size
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        out[slot] = px.reshape(h, w, 4)[::-1].copy()
        bpy.data.images.remove(img)
    depth = out["depth"][..., 0].astype(np.float32)
    alpha = out["rgb"][..., 3]
    depth = np.where((depth >= 1e9) | (alpha <= 0.5), np.nan, depth)   # background is 1e10 in the Z pass
    result = {"depth": depth, "rgba": out["rgb"], "alpha": alpha}
    if "normal" in out:
        result["normal"] = out["normal"][..., :3]
    return result


def to_srgb8(linear_rgb: np.ndarray) -> np.ndarray:
    """Linear scene colour -> 8-bit sRGB for a review image. The float
    buffers are the evidence; this is what a reviewer looks at."""
    c = np.clip(np.asarray(linear_rgb, dtype=np.float64), 0.0, 1.0)
    s = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return np.rint(s * 255.0).astype(np.uint8)
