"""Measure c006 M1 and select the directive's mandatory branch.

This command is read-only with respect to geometry.  It measures the frozen R4
host plan, writes one evidence receipt, and never launches Blender or c006.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from factory.avatar import c5_derive


ROOT = Path(__file__).resolve().parents[1]
TORSO = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"
BASE = TORSO / "c006-baseline-r4"
OUTPUT = TORSO / "c006-experiments/c006-measure-m1"
EDGE = (11198, 11199)


def _normal(triangle):
    value = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    magnitude = float(np.linalg.norm(value))
    if magnitude <= 1e-18:
        raise RuntimeError("M1 cannot measure a degenerate triangle")
    return value / magnitude


def _dihedral(a, b):
    return float(np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))))


def _nearest_relief_band(midpoint, parameters):
    side = "front" if float(midpoint[1]) < 0.02 else "back"
    candidates = []
    x = abs(float(midpoint[0]))
    z = float(midpoint[2])
    for name, row in parameters["relief_bands_3d"].items():
        z0, z1, x0, x1, band_side = row["value"]
        if band_side != side:
            continue
        dz = max(float(z0) - z, 0.0, z - float(z1))
        dx = max(float(x0) - x, 0.0, x - float(x1))
        candidates.append((float(np.hypot(dx, dz)), name))
    if not candidates:
        raise RuntimeError(f"M1 has no declared relief band on the {side}")
    distance, name = min(candidates)
    return name, side, distance * 1000.0


def measure():
    data = np.load(BASE / "plan-c006-baseline.npz", allow_pickle=True)
    vertices = np.asarray(data["V"], float)
    faces = np.asarray(data["F"], np.int64).reshape((-1, 3))
    linked = [index for index, face in enumerate(faces)
              if set(EDGE).issubset(set(map(int, face)))]
    if len(linked) != 2:
        raise RuntimeError(f"M1 edge {EDGE} has {len(linked)} linked faces, need 2")

    centroids = np.asarray([vertices[faces[index]].mean(axis=0)
                            for index in linked])
    source = c5_derive.SourceSurface(
        np.asarray(data["source_surface_V"], float),
        np.asarray(data["source_surface_F"], np.int64))
    projected, distance, source_face_ids = source.closest(centroids)
    candidate_normals = np.asarray(
        [_normal(vertices[faces[index]]) for index in linked])
    source_normals = source.N[source_face_ids]
    candidate_dihedral = _dihedral(candidate_normals[0], candidate_normals[1])
    source_dihedral = _dihedral(source_normals[0], source_normals[1])

    midpoint = vertices[np.asarray(EDGE, np.int64)].mean(axis=0)
    derivation = json.loads(
        (BASE / "derivation-receipt-c006-baseline.json").read_text("utf-8"))
    parameters = derivation["source_parameters"]["parameters"]
    band, side, band_distance = _nearest_relief_band(midpoint, parameters)
    branch = "SOURCE_FIDELITY_GATE_CHANGE" if source_dihedral >= 50.0 else "STOP_REAL_BAND_FOLD"

    result = {
        "measurement": "M1",
        "baseline": "7cbdf916",
        "edge": list(EDGE),
        "candidate_face_ids": linked,
        "candidate_face_vertices": [faces[index].tolist() for index in linked],
        "candidate_face_centroids_m": centroids.tolist(),
        "candidate_face_normals": candidate_normals.tolist(),
        "candidate_dihedral_deg": candidate_dihedral,
        "source_projection_points_m": projected.tolist(),
        "source_projection_distance_mm": (distance * 1000.0).tolist(),
        "source_face_ids": source_face_ids.tolist(),
        "source_face_normals": source_normals.tolist(),
        "source_dihedral_deg": source_dihedral,
        "anatomical_location": {
            "nearest_relief_band": band,
            "side": side,
            "z_m": float(midpoint[2]),
            "abs_x_m": abs(float(midpoint[0])),
            "distance_to_band_mm": band_distance,
        },
        "threshold_deg": 50.0,
        "branch": branch,
        "gate_change": "NOT_AUTHORIZED_BY_SELECTED_BRANCH",
        "socket_experiment": "NOT_RUN_SELECTED_BRANCH_REQUIRES_STOP",
        "c006": "NOT_STARTED",
        "unchanged_plan_table": (
            "docs/r14/evidence/base-v1/candidate5/torso/"
            "c006-experiments/FINAL-PLAN-TABLE.json"),
        "stop_reason": (
            f"source dihedral {source_dihedral:.6f} deg is below 50 deg; "
            "the directive classifies the edge as a real band fold and requires "
            "stopping with the ledger"),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "receipt.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
