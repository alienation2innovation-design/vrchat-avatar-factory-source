"""Deterministic pose/deformation checks (bpy).

Rotates shoulders, elbows, hips, and knees by fixed angles, evaluates
the armature-deformed mesh, and measures deformation quality:
- max edge stretch ratio vs rest (tearing/spikes),
- min edge compression ratio (pinching),
- min face area ratio (collapapsing faces).
Machine thresholds catch structural failures; they never replace Gary's
visual judgment (a posed preview render accompanies them).

The pose is fully reset afterwards (matrix_basis back to identity), so
the saved .blend and the structural fingerprint see the rest pose only.
"""

from __future__ import annotations

import math

import bpy
from mathutils import Matrix

# Frozen deterministic test poses: bone -> (world axis, degrees).
POSE_TESTS: dict[str, list[tuple[str, tuple[float, float, float], float]]] = {
    "shoulders_down": [
        ("UpperArm.L", (0.0, 1.0, 0.0), 60.0),
        ("UpperArm.R", (0.0, -1.0, 0.0), 60.0),
        ("Shoulder.L", (0.0, 1.0, 0.0), 10.0),
        ("Shoulder.R", (0.0, -1.0, 0.0), 10.0),
    ],
    "elbows_bend": [
        ("LowerArm.L", (0.0, 0.0, -1.0), 90.0),
        ("LowerArm.R", (0.0, 0.0, 1.0), 90.0),
    ],
    "hips_flex": [
        ("UpperLeg.L", (1.0, 0.0, 0.0), -45.0),
        ("UpperLeg.R", (1.0, 0.0, 0.0), -45.0),
    ],
    "knees_bend": [
        ("LowerLeg.L", (1.0, 0.0, 0.0), 90.0),
        ("LowerLeg.R", (1.0, 0.0, 0.0), 90.0),
    ],
}

# Calibrated on the three M1A presets, then frozen (see plan risk #3).
# Observed across the presets: stretch <= 1.32, compress >= 0.44,
# area ratio >= 0.44 — thresholds carry ~1.5x margin so legitimate
# extreme-parameter builds pass while tears/collapses cannot.
MAX_EDGE_STRETCH = 2.0
MIN_EDGE_COMPRESS = 0.20
MIN_AREA_RATIO = 0.10

# The combined display pose used for the preview_pose.png render.
PREVIEW_POSE: list[tuple[str, tuple[float, float, float], float]] = [
    ("UpperArm.L", (0.0, 1.0, 0.0), 55.0),
    ("UpperArm.R", (0.0, -1.0, 0.0), 55.0),
    ("LowerArm.L", (0.0, 0.0, -1.0), 35.0),
    ("UpperLeg.L", (1.0, 0.0, 0.0), -30.0),
    ("LowerLeg.L", (1.0, 0.0, 0.0), 40.0),
]


def apply_pose(armature_obj: bpy.types.Object, rotations) -> None:
    for bone_name, axis, degrees in rotations:
        pose_bone = armature_obj.pose.bones[bone_name]
        rest = armature_obj.data.bones[bone_name].matrix_local
        head = rest.to_translation()
        # Rotate about the bone's own head in armature space, expressed
        # in the bone's local basis (what matrix_basis expects).
        rotation = (
            Matrix.Translation(head)
            @ Matrix.Rotation(math.radians(degrees), 4, axis)
            @ Matrix.Translation(-head)
        )
        pose_bone.matrix_basis = rest.inverted() @ rotation @ rest


def reset_pose(armature_obj: bpy.types.Object) -> None:
    for pose_bone in armature_obj.pose.bones:
        pose_bone.matrix_basis = Matrix.Identity(4)


def _edge_lengths(mesh) -> list[float]:
    verts = mesh.vertices
    return [
        (verts[e.vertices[0]].co - verts[e.vertices[1]].co).length
        for e in mesh.edges
    ]


def _face_areas(mesh) -> list[float]:
    return [poly.area for poly in mesh.polygons]


def run_pose_checks(armature_obj: bpy.types.Object, body_obj: bpy.types.Object) -> dict:
    """Run every POSE_TESTS entry; returns {status, poses: {...}}."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    rest_edges = _edge_lengths(body_obj.data)
    rest_areas = _face_areas(body_obj.data)

    results: dict[str, dict] = {}
    all_ok = True
    for pose_name, rotations in sorted(POSE_TESTS.items()):
        apply_pose(armature_obj, rotations)
        bpy.context.view_layer.update()
        depsgraph.update()
        evaluated = body_obj.evaluated_get(depsgraph)
        posed_mesh = evaluated.to_mesh()
        try:
            posed_edges = _edge_lengths(posed_mesh)
            posed_areas = _face_areas(posed_mesh)
        finally:
            evaluated.to_mesh_clear()
        reset_pose(armature_obj)
        bpy.context.view_layer.update()
        depsgraph.update()

        stretch = 0.0
        compress = float("inf")
        for rest_len, posed_len in zip(rest_edges, posed_edges):
            if rest_len > 1e-9:
                ratio = posed_len / rest_len
                stretch = max(stretch, ratio)
                compress = min(compress, ratio)
        area_ratio = float("inf")
        for rest_area, posed_area in zip(rest_areas, posed_areas):
            if rest_area > 1e-12:
                area_ratio = min(area_ratio, posed_area / rest_area)

        ok = (
            stretch <= MAX_EDGE_STRETCH
            and compress >= MIN_EDGE_COMPRESS
            and area_ratio >= MIN_AREA_RATIO
        )
        all_ok = all_ok and ok
        results[pose_name] = {
            "ok": bool(ok),
            "max_edge_stretch": round(stretch, 4),
            "min_edge_compress": round(compress, 4),
            "min_area_ratio": round(area_ratio, 4),
        }

    return {
        "status": "pass" if all_ok else "fail",
        "thresholds": {
            "max_edge_stretch": MAX_EDGE_STRETCH,
            "min_edge_compress": MIN_EDGE_COMPRESS,
            "min_area_ratio": MIN_AREA_RATIO,
        },
        "poses": results,
    }
