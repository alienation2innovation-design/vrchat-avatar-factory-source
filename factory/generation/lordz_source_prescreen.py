"""Deterministic Lord Z Meshy-generation match against approved plates.

This is a generation prescreen, not Gary's visual approval.  It registers the
generated surface to the four approved orthographic-style plates, rasterises the
actual GLB triangles, and requires every view to meet frozen silhouette limits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


VIEWS = ("front", "left", "back", "right")
MIN_IOU = {"front": 0.90, "left": 0.75, "back": 0.90, "right": 0.75}
REFERENCE_DIR = Path("assets/reference/lord-z/base-body-blueprint/v1")
TARGET_HEIGHT_M = 1.9003105
RASTER_DIVISOR = 2


class PrescreenRefused(RuntimeError):
    pass


def classify(metrics: dict) -> dict:
    missing = [view for view in VIEWS if view not in metrics]
    if missing:
        raise PrescreenRefused(f"plate-match prescreen missing views {missing}")
    failed = [view for view in VIEWS
              if float(metrics[view]) < MIN_IOU[view]]
    return {"verdict": "PRESCREEN_FAIL" if failed else "PRESCREEN_PASS",
            "failed_views": failed, "minimum_iou": dict(MIN_IOU)}


def report(*, metrics: dict, avatar_id: str, campaign_id: str, slot_id: str,
           task_id: str, glb_sha256: str, blueprint_plates: dict,
           registration: dict | None = None) -> dict:
    result = classify(metrics)
    return {
        "schema": "af-generation-plate-match-prescreen/1",
        "avatar_id": avatar_id, "campaign_id": campaign_id,
        "slot_id": slot_id, "task_id": task_id,
        "glb_sha256": glb_sha256,
        "blueprint_plate_sha256s": {
            view: blueprint_plates[view]["sha256"] for view in VIEWS},
        "verdict": result["verdict"],
        "failed_views": result["failed_views"],
        "metrics": {"silhouette_iou": {view: float(metrics[view])
                                         for view in VIEWS}},
        "limits": {"silhouette_iou_min": dict(MIN_IOU)},
        "registration": registration or {},
        "meaning": ("automatic plate-match prescreen of the actual generated "
                    "surface; generation source selection only, never visual "
                    "approval, topology approval, rig approval or sale clearance"),
    }


def _mesh(glb_path: Path):
    import trimesh
    scene = trimesh.load(glb_path, force="scene", process=False)
    geometries = list(scene.geometry.values())
    if not geometries:
        raise PrescreenRefused("plate-match prescreen found no mesh geometry")
    mesh = trimesh.util.concatenate(geometries)
    vertices = np.asarray(mesh.vertices, dtype=float)
    # Meshy glTF: X right, Y up, Z front. Factory body frame: X right,
    # Y back, Z up. Translation is solved below.
    vertices = np.stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1)
    return vertices, np.asarray(mesh.faces, dtype=np.int64)


def _plate_mask(path: Path) -> np.ndarray:
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    mask = np.abs(pixels - 255).sum(axis=2) > 40
    # Approved plates carry header text and a scale bar outside the model.
    # Their calibrated image size is fixed; proportional cuts keep those
    # annotations out without changing the character silhouette.
    height = mask.shape[0]
    mask[:round(height * 230 / 3072)] = False
    mask[round(height * 2900 / 3072):] = False
    return mask


def _raster(vertices: np.ndarray, faces: np.ndarray, view: str,
            *, width: int, height: int, mm_per_pixel: float,
            target_world: tuple[float, float, float]) -> np.ndarray:
    tx, ty, tz = target_world
    x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]
    horizontal = {"front": x - tx, "back": -(x - tx),
                  "left": y - ty, "right": -(y - ty)}[view]
    px = width / 2 + horizontal / mm_per_pixel
    py = height / 2 - (z - tz) / mm_per_pixel
    points = np.column_stack([px, py]) / RASTER_DIVISOR
    image = Image.new("L", (width // RASTER_DIVISOR,
                             height // RASTER_DIVISOR), 0)
    draw = ImageDraw.Draw(image)
    for triangle in points[faces]:
        draw.polygon([tuple(triangle[0]), tuple(triangle[1]),
                      tuple(triangle[2])], fill=255)
    return np.asarray(image) > 0


def _iou(one: np.ndarray, two: np.ndarray) -> float:
    return float(np.logical_and(one, two).sum() /
                 max(int(np.logical_or(one, two).sum()), 1))


def measure(glb_path, blueprint_plates: dict, *, repo_root) -> tuple[dict, dict]:
    root = Path(repo_root)
    cameras = json.loads((root / REFERENCE_DIR / "cameras.json").read_text("utf-8"))
    mm = float(cameras["millimetres_per_pixel"]) / 1000.0
    target = tuple(float(v) for v in cameras["target_world_m"])
    first_plate = Image.open(blueprint_plates["front"]["path"])
    width, height = first_plate.size
    plate_masks = {}
    for view in VIEWS:
        raw = _plate_mask(Path(blueprint_plates[view]["path"]))
        plate_masks[view] = np.asarray(Image.fromarray(raw.astype(np.uint8) * 255)
                                       .resize((width // RASTER_DIVISOR,
                                                height // RASTER_DIVISOR))) > 0
    vertices, faces = _mesh(Path(glb_path))
    scale = TARGET_HEIGHT_M / float(np.ptp(vertices[:, 2]))
    best = None
    for flip in (False, True):
        fitted = vertices.copy()
        if flip:
            fitted[:, 0] *= -1
            fitted[:, 1] *= -1
        fitted *= scale
        fitted[:, 2] -= fitted[:, 2].min()
        front = _raster(fitted, faces, "front", width=width, height=height,
                        mm_per_pixel=mm, target_world=target)
        left = _raster(fitted, faces, "left", width=width, height=height,
                       mm_per_pixel=mm, target_world=target)
        dx = max(range(-60, 61, 2),
                 key=lambda value: _iou(np.roll(front, value, axis=1),
                                        plate_masks["front"]))
        dy = max(range(-160, 161, 4),
                 key=lambda value: _iou(np.roll(left, value, axis=1),
                                        plate_masks["left"]))
        score = (_iou(np.roll(front, dx, axis=1), plate_masks["front"]) +
                 _iou(np.roll(left, dy, axis=1), plate_masks["left"]))
        if best is None or score > best[0]:
            best = (score, flip, dx, dy, fitted)
    _, flip, dx, dy, fitted = best
    fitted = fitted.copy()
    fitted[:, 0] += dx * RASTER_DIVISOR * mm
    fitted[:, 1] += dy * RASTER_DIVISOR * mm
    metrics = {
        view: _iou(_raster(fitted, faces, view, width=width, height=height,
                           mm_per_pixel=mm, target_world=target),
                   plate_masks[view])
        for view in VIEWS
    }
    registration = {
        "uniform_scale": scale, "flip_yaw_180": flip,
        "translate_after_scale_m": [dx * RASTER_DIVISOR * mm,
                                    dy * RASTER_DIVISOR * mm, 0.0],
        "feet_to_z0": True,
    }
    return metrics, registration


def run(*, repo_root, avatar_id: str, campaign_id: str, slot_id: str,
        task_id: str, glb_path, glb_sha256: str, blueprint_plates: dict,
        **_unused) -> dict:
    metrics, registration = measure(
        glb_path, blueprint_plates, repo_root=repo_root)
    return report(
        metrics=metrics, avatar_id=avatar_id, campaign_id=campaign_id,
        slot_id=slot_id, task_id=task_id, glb_sha256=glb_sha256,
        blueprint_plates=blueprint_plates, registration=registration)
