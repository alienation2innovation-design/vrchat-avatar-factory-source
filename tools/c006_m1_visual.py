"""Render the exact c006 M1 host-plan measurement as a review board."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
TORSO = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"
BASE = TORSO / "c006-baseline-r4"
EVIDENCE = TORSO / "c006-experiments/c006-measure-m1"


def _font(name, size):
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size)


def _basis(azimuth_deg=90.0, elevation_deg=8.0):
    azimuth = np.radians(azimuth_deg)
    elevation = np.radians(elevation_deg)
    camera = np.array([np.cos(elevation) * np.cos(azimuth),
                       np.cos(elevation) * np.sin(azimuth),
                       np.sin(elevation)])
    right = np.cross(np.array([0.0, 0.0, 1.0]), camera)
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    up /= np.linalg.norm(up)
    return right, up, camera


def _project(points, panel, bounds, basis):
    right, up, camera = basis
    projected = np.column_stack((points @ right, points @ up))
    x0, y0, x1, y1 = panel
    low, high = bounds
    span = np.maximum(high - low, 1e-9)
    scale = min((x1 - x0) / span[0], (y1 - y0) / span[1]) * 0.94
    centre = (low + high) * 0.5
    panel_centre = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5])
    screen = (projected - centre) * np.array([scale, -scale]) + panel_centre
    return screen, points @ camera


def _bounds(points, basis, padding=0.05):
    right, up, _camera = basis
    projected = np.column_stack((points @ right, points @ up))
    low, high = projected.min(axis=0), projected.max(axis=0)
    pad = np.maximum((high - low) * padding, 1e-5)
    return low - pad, high + pad


def _draw_mesh(draw, vertices, faces, panel, bounds, basis,
               base=(143, 113, 190), alpha=255, edge=None, stride=1):
    screen, depth = _project(vertices, panel, bounds, basis)
    triangles = np.asarray(faces, np.int64)[::stride]
    tri_points = vertices[triangles]
    normals = np.cross(tri_points[:, 1] - tri_points[:, 0],
                       tri_points[:, 2] - tri_points[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-18)
    light = np.array([-0.3, 0.75, 0.58])
    intensity = np.clip(0.46 + 0.54 * np.abs(normals @ light), 0.3, 1.0)
    order = np.argsort(depth[triangles].mean(axis=1))
    for index in order:
        face = triangles[index]
        colour = tuple(int(np.clip(channel * intensity[index], 0, 255))
                       for channel in base) + (alpha,)
        polygon = [tuple(screen[int(vertex)]) for vertex in face]
        draw.polygon(polygon, fill=colour)
        if edge:
            draw.line(polygon + [polygon[0]], fill=edge, width=1)


def _line(draw, points, panel, bounds, basis, colour, width):
    screen, _depth = _project(np.asarray(points), panel, bounds, basis)
    draw.line([tuple(point) for point in screen], fill=colour, width=width)
    for point in screen:
        x, y = map(float, point)
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=(255, 241, 77, 255))


def _target(draw, point, panel, bounds, basis, radius=24):
    screen, _depth = _project(np.asarray(point)[None, :], panel, bounds, basis)
    x, y = map(float, screen[0])
    draw.ellipse((x - radius, y - radius, x + radius, y + radius),
                 outline=(255, 48, 79, 255), width=4)
    draw.line((x - radius - 8, y, x + radius + 8, y),
              fill=(255, 48, 79, 255), width=2)
    draw.line((x, y - radius - 8, x, y + radius + 8),
              fill=(255, 48, 79, 255), width=2)


def render():
    data = np.load(BASE / "plan-c006-baseline.npz", allow_pickle=True)
    vertices = np.asarray(data["V"], float)
    faces = np.asarray(data["F"], np.int64).reshape((-1, 3))
    source_vertices = np.asarray(data["source_surface_V"], float)
    source_faces = np.asarray(data["source_surface_F"], np.int64)
    receipt = json.loads((EVIDENCE / "receipt.json").read_text("utf-8"))
    edge = np.asarray(receipt["edge"], np.int64)
    candidate_ids = np.asarray(receipt["candidate_face_ids"], np.int64)
    source_ids = np.asarray(receipt["source_face_ids"], np.int64)
    midpoint = vertices[edge].mean(axis=0)

    image = Image.new("RGBA", (1800, 1100), (15, 17, 21, 255))
    draw = ImageDraw.Draw(image, "RGBA")
    title = _font("arialbd.ttf", 32)
    heading = _font("arialbd.ttf", 21)
    mono = _font("consola.ttf", 18)
    draw.text((42, 28), "C006 M1 — exact host-plan measurement",
              fill="white", font=title)

    basis = _basis(90.0, 8.0)
    full_panel = (35, 90, 1030, 1055)
    draw.rounded_rectangle(full_panel, radius=18, fill=(27, 29, 35, 255),
                           outline=(74, 78, 92, 255), width=2)
    full_bounds = _bounds(vertices, basis, 0.06)
    _draw_mesh(draw, vertices, faces, full_panel, full_bounds, basis,
               base=(151, 121, 200), stride=1)
    _draw_mesh(draw, vertices, faces[candidate_ids], full_panel, full_bounds,
               basis, base=(255, 155, 66), edge=(255, 235, 205, 255))
    _line(draw, vertices[edge], full_panel, full_bounds, basis,
          (255, 48, 79, 255), 8)
    _target(draw, midpoint, full_panel, full_bounds, basis, radius=25)
    draw.text((62, 112), "Frozen R4 torso plan — back view",
              fill="white", font=heading)
    draw.text((62, 140), "red = failing edge 11198–11199",
              fill=(255, 150, 165, 255), font=mono)

    close_panel = (1060, 90, 1765, 525)
    draw.rounded_rectangle(close_panel, radius=18, fill=(27, 29, 35, 255),
                           outline=(74, 78, 92, 255), width=2)
    local = np.linalg.norm(vertices[faces].mean(axis=1) - midpoint, axis=1) < 0.014
    local_faces = faces[local]
    local_points = vertices[np.unique(local_faces)]
    close_bounds = _bounds(local_points, basis, 0.16)
    _draw_mesh(draw, vertices, local_faces, close_panel, close_bounds, basis,
               base=(115, 91, 158), edge=(190, 170, 220, 150))
    _draw_mesh(draw, vertices, faces[candidate_ids], close_panel, close_bounds,
               basis, base=(255, 155, 66), edge=(255, 235, 205, 255))
    _line(draw, vertices[edge], close_panel, close_bounds, basis,
          (255, 48, 79, 255), 8)
    _target(draw, midpoint, close_panel, close_bounds, basis, radius=28)
    draw.text((1085, 112), "Candidate band faces — 65.745°",
              fill="white", font=heading)

    source_panel = (1060, 550, 1765, 915)
    draw.rounded_rectangle(source_panel, radius=18, fill=(27, 29, 35, 255),
                           outline=(74, 78, 92, 255), width=2)
    source_triangles = source_vertices[source_faces[source_ids]].reshape((-1, 3))
    source_bounds = _bounds(source_triangles, basis, 1.5)
    _draw_mesh(draw, source_vertices, source_faces[source_ids], source_panel,
               source_bounds, basis, base=(70, 194, 211),
               edge=(199, 248, 255, 255))
    projected = np.asarray(receipt["source_projection_points_m"], float)
    screen, _depth = _project(projected, source_panel, source_bounds, basis)
    for x, y in screen:
        draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 241, 77, 255))
    draw.text((1085, 572), "Meshy source faces hit — 6.875°",
              fill="white", font=heading)

    text = ("M1 RESULT\n"
            "candidate 65.744779°   source 6.875345°\n"
            "back · z 1.053638 m · |x| 0.077462 m\n"
            "STOP_REAL_BAND_FOLD — no socket or c006 built")
    draw.rounded_rectangle((1060, 935, 1765, 1065), radius=14,
                           fill=(36, 40, 50, 255), outline=(255, 48, 79, 255), width=2)
    draw.multiline_text((1082, 950), text, fill="white", font=mono, spacing=5)

    output = EVIDENCE / "M1-VISUAL.png"
    image.convert("RGB").save(output, quality=95)
    return output


if __name__ == "__main__":
    print(render())
