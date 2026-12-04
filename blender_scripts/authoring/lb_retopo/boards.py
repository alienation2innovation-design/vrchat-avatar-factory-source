"""Checkpoint boards: the approved master beside the retopology.

Two rules make these boards worth looking at.

ONE SCENE, ONE CAMERA, ONE LIGHT RIG. The master and the candidate are
loaded into the same file and rendered through the same camera objects
with the same lights, alternating which one is visible. A side-by-side
built from two renders made in two sessions compares two setups as much
as two meshes, and this project has already learned that a PNG file hash
is not picture identity.

WIREFRAMES ARE RASTERISED HERE. Blender in --background draws no
wireframe at all: Workbench WIREFRAME shading renders zero lit pixels,
bpy.ops.render.opengl has no GL context, and Freestyle is both blank and
absurdly slow. So the candidate's real edges are projected through the
SAME orthographic camera and drawn over the shaded pass with numpy.
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from blender_scripts.authoring.lb_retopo import common


def load_png(path):
    img = bpy.data.images.load(str(Path(path).resolve()), check_existing=False)
    w, h = img.size
    buf = np.empty(w * h * img.channels, dtype=np.float32)
    img.pixels.foreach_get(buf)
    out = buf.reshape(h, w, img.channels).copy()
    bpy.data.images.remove(img)
    return out


def save_png(path, array):
    array = np.clip(array, 0.0, 1.0).astype(np.float32)
    h, w = array.shape[0], array.shape[1]
    if array.shape[2] == 3:
        array = np.concatenate(
            [array, np.ones((h, w, 1), dtype=np.float32)], axis=2)
    img = bpy.data.images.new("lb_out", width=w, height=h, alpha=True,
                              float_buffer=False)
    img.pixels.foreach_set(array.reshape(-1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(Path(path).resolve())
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)
    return str(Path(path).resolve())


def project(obj, cam_matrix, extent, px):
    mesh = obj.data
    count = len(mesh.vertices)
    if not count:
        return None, None
    co = np.empty(count * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(count, 3)
    model = np.array(obj.matrix_world, dtype=np.float64)
    world = co @ model[:3, :3].T + model[:3, 3]
    view = np.array(cam_matrix.inverted(), dtype=np.float64)
    cam = world @ view[:3, :3].T + view[:3, 3]
    # Row 0 of a Blender image buffer is the BOTTOM scanline, so screen Y
    # is NOT inverted here. Inverting it (the usual top-left convention)
    # drew the whole wireframe upside down over a right-way-up shaded
    # render, which reads as a second ghost figure rather than as an
    # obvious flip -- an A-pose upside down still has four limbs in
    # roughly plausible places.
    half = extent / 2.0
    sx = (cam[:, 0] / half * 0.5 + 0.5) * px
    sy = (cam[:, 1] / half * 0.5 + 0.5) * px
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", edges)
    return np.stack([sx, sy], axis=1), edges.reshape(-1, 2)


def wire_overlay(shaded, objects, cam, extent, px, *, colour=(1.0, 1.0, 1.0),
                 alpha=0.55, samples=28):
    canvas = np.zeros((px, px), dtype=bool)
    for obj in objects:
        if obj.type != "MESH":
            continue
        screen, pairs = project(obj, cam.matrix_world, extent, px)
        if screen is None or not len(pairs):
            continue
        a = screen[pairs[:, 0]]
        b = screen[pairs[:, 1]]
        t = np.linspace(0.0, 1.0, samples)[None, :, None]
        pts = a[:, None, :] * (1 - t) + b[:, None, :] * t
        xs = np.clip(pts[:, :, 0].astype(np.int32), 0, px - 1)
        ys = np.clip(pts[:, :, 1].astype(np.int32), 0, px - 1)
        canvas[ys.reshape(-1), xs.reshape(-1)] = True
    out = shaded.copy()
    for channel in range(3):
        layer = out[:, :, channel]
        layer[canvas] = layer[canvas] * (1 - alpha) + colour[channel] * alpha
    return out


def label_bar(width, height=46, text_blocks=()):
    """A crude but readable caption strip: filled cells, not a font.

    There is no text rasteriser in --background, so each panel is
    captioned by a coloured tab whose position and colour identify it.
    The legend lives in the stage's JSON, which is where a reader who
    needs certainty should look anyway.
    """
    bar = np.zeros((height, width, 3), dtype=np.float32)
    bar[:] = 0.08
    for start, end, colour in text_blocks:
        bar[6:height - 6, int(start * width):int(end * width)] = colour
    return bar


def stack_pair(left, right, *, left_tag=(0.95, 0.55, 0.15),
               right_tag=(0.25, 0.75, 1.0)):
    """Master on the left, candidate on the right, with identity tabs."""
    h = max(left.shape[0], right.shape[0])
    w = left.shape[1] + right.shape[1]
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    canvas[:left.shape[0], :left.shape[1]] = left[:, :, :3]
    canvas[:right.shape[0], left.shape[1]:] = right[:, :, :3]
    bar = label_bar(w, 46, [(0.02, 0.22, left_tag), (0.52, 0.72, right_tag)])
    # Bottom-up rows: the caption strip goes LAST to appear at the top.
    return np.concatenate([canvas, bar], axis=0)


def grid(panels, columns=2, gap=8):
    if not panels:
        return None
    h = max(p.shape[0] for p in panels)
    w = max(p.shape[1] for p in panels)
    rows = int(np.ceil(len(panels) / columns))
    canvas = np.zeros((rows * (h + gap) - gap, columns * (w + gap) - gap, 3),
                      dtype=np.float32)
    canvas[:] = 0.05
    for index, panel in enumerate(panels):
        r, c = divmod(index, columns)
        r = rows - 1 - r          # bottom-up rows: keep reading order
        top, left = r * (h + gap), c * (w + gap)
        canvas[top:top + panel.shape[0],
               left:left + panel.shape[1]] = panel[:, :, :3]
    return canvas


def append_objects(blend_path, names):
    """Append named objects out of a stage .blend into the current file.

    All names go in ONE call. Appending them one at a time makes a fresh
    copy of every shared datablock per object, so a three-material
    avatar came back reporting six -- LB_Beeruz_Body, .001 and .002 --
    and the material count is a delivery figure, not a detail.
    """
    directory = str(Path(blend_path).resolve()) + "/Object/"
    before = set(bpy.data.objects.keys())
    bpy.ops.wm.append(directory=directory,
                      files=[{"name": name} for name in names],
                      link=False)
    new = sorted(set(bpy.data.objects.keys()) - before)
    return [bpy.data.objects[n] for n in new]


def unnormalise(objects, offset):
    """Put a normalised candidate back in the master's frame.

    The delivered asset stands with its feet at Z = 0 over its own ankle
    line; the approved master still sits where Meshy left it. Comparing
    them means undoing exactly the translation S5 applied -- a
    translation, and nothing else, which is why S5 records it and why
    the height is checked to be unchanged.
    """
    from mathutils import Vector
    shift = Vector(offset)
    for obj in objects:
        obj.location = obj.location + shift
    return [round(float(v), 6) for v in shift]


def set_visible(objects, visible):
    for obj in objects:
        obj.hide_render = not visible
        obj.hide_viewport = not visible


#: (name, direction, focus fraction from the feet, span, x offset).
#: ``focus`` and ``span`` of None means "frame the whole figure".
VIEW_SETS = {
    "standard": (
        ("front", (0.0, -1.0, 0.0), None, None, 0.0),
        ("three_quarter", (-0.7071, -0.7071, 0.0), None, None, 0.0),
        ("profile", (-1.0, 0.0, 0.0), None, None, 0.0),
        ("back", (0.0, 1.0, 0.0), None, None, 0.0),
    ),
    "face": (
        ("face_front", (0.0, -1.0, 0.0), 0.845, 0.20, 0.0),
        ("face_quarter", (-0.6, -0.8, 0.0), 0.845, 0.20, 0.0),
        ("face_profile", (-1.0, 0.0, 0.0), 0.845, 0.20, 0.0),
        ("muzzle", (0.0, -1.0, 0.0), 0.818, 0.10, 0.0),
    ),
    "eyes": (
        ("eye_left", (0.0, -1.0, 0.0), 0.8485, 0.055, 0.064),
        ("eye_left_quarter", (-0.45, -0.89, 0.0), 0.8485, 0.055, 0.064),
        ("eye_right", (0.0, -1.0, 0.0), 0.8485, 0.055, -0.064),
        ("mouth", (0.0, -1.0, 0.0), 0.8005, 0.070, 0.0),
    ),
    "ears": (
        ("ear_left", (0.0, -1.0, 0.0), 0.925, 0.20, 0.100),
        ("ear_left_quarter", (-0.7071, -0.7071, 0.0), 0.925, 0.20, 0.100),
        ("ear_right", (0.0, -1.0, 0.0), 0.925, 0.20, -0.100),
        ("ear_back", (0.0, 1.0, 0.0), 0.925, 0.30, 0.0),
    ),
    "hands": (
        ("hand_left", (0.0, -1.0, 0.0), 0.455, 0.16, -0.62),
        ("hand_left_top", (0.0, -0.3, -0.95), 0.455, 0.16, -0.62),
        ("hand_right", (0.0, -1.0, 0.0), 0.455, 0.16, 0.62),
        ("feet", (0.0, -1.0, 0.0), 0.055, 0.22, 0.0),
    ),
    "deform": (
        ("hips", (0.0, -1.0, 0.0), 0.52, 0.34, 0.0),
        ("hips_quarter", (-0.7071, -0.7071, 0.0), 0.52, 0.34, 0.0),
        ("knees", (0.0, -1.0, 0.0), 0.28, 0.30, 0.0),
        ("shoulder", (-0.5, -0.85, 0.0), 0.70, 0.34, 0.0),
    ),
}
