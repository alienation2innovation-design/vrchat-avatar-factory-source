"""Read archived z4m Basis arrays and print a reproducible three-section comparison."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _find(marker):
    """the nearest ancestor of the working directory or of this file that contains `marker` (Lead correction 2026-11-16: the original derived both roots from its
    audit-folder depth and failed when run from the coordinating checkout; the measurement code below is unchanged)"""
    for start in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        for folder in (start, *start.parents):
            if (folder / marker).exists():
                return folder
    raise SystemExit("cannot find %s above the working directory or this file" % marker)


ROOT = (_find("builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m") / "builds").resolve().parent   # the ONE runtime builds tree (a checkout reaches it through a link)
DIAG = ROOT / "builds/_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m"
PACKAGE = _find("avatar-projects/lord-z/reference-package") / "avatar-projects/lord-z/reference-package"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def spans(points, axis):
    centered = points - points.mean(0)
    centered -= np.outer(centered @ axis, axis)
    _, frames = np.linalg.eigh(centered.T @ centered)
    return np.ptp(centered @ frames[:, [2, 1]], axis=0) * 1000


def geometry_at(distance_mm, vertices, triangles, edges, face_edges, elbow, axis):
    origin = elbow + distance_mm / 1000 * axis
    distance = (vertices - origin) @ axis
    if np.any(distance == 0):
        raise ValueError("Plane passes exactly through a vertex. Review this cut.")
    first, last = edges.T
    crossing = distance[first] * distance[last] < 0
    first, last = first[crossing], last[crossing]
    points = vertices[first] + (vertices[last] - vertices[first]) * (
        distance[first] / (distance[first] - distance[last])
    )[:, None]
    # Associate each crossing with the hit on the other edge of its own triangle.
    # Weld coincident hits at UV seams to one micrometre for tracing closed loops.
    unique, vector = np.unique(np.round(points * 1e6).astype(np.int64),
                               axis=0, return_inverse=True)
    node_ids = np.full(len(edges), -1)
    node_ids[crossing] = vector.ravel()
    hits = node_ids[face_edges]
    hits = hits[(hits >= 0).any(axis=1)]
    if np.any((hits >= 0).sum(axis=1) != 2):
        raise ValueError("Ambiguous face/plane intersection")
    neighbours = defaultdict(set)
    for left, right in hits[hits >= 0].reshape(-1, 2):
        if left != right:
            neighbours[left].add(right)
            neighbours[right].add(left)
    # Use the surface that passes closest to the recorded left elbow/forearm axis.
    nodes = unique / 1e6
    seed = min(neighbours, key=lambda n: np.linalg.norm(nodes[n] - origin))
    ordered = []
    previous = None
    current = seed
    while current not in ordered:
        ordered.append(current)
        adjacent = neighbours[current]
        if len(adjacent) != 2:
            raise ValueError("Selected cut is open or branches")
        following = min(adjacent - {previous})
        previous, current = current, following
    if current != seed or len(ordered) < 8:
        raise ValueError("Incomplete contour")
    contour = nodes[ordered]
    relative = contour - origin
    radius = np.linalg.norm(relative, axis=1)
    if radius.max() > 0.09:
        raise ValueError("Selected contour exceeds the local arm window")
    directions = relative / radius[:, None]
    following = np.roll(directions, -1, axis=0)
    winding = np.arctan2(np.cross(directions, following) @ axis,
                         (directions * following).sum(axis=1)).sum() / (2 * np.pi)
    if abs(abs(winding) - 1) > 0.001:
        raise ValueError("Selected contour does not enclose the recorded axis")
    # Reproduce the original k01 edge selection and angular ordering for controls.
    local = points[(np.linalg.norm(points - origin, axis=1) < 0.09)
                   & (points[:, 0] - origin[0] > -0.06)]
    u = np.cross(axis, [0, 1, 0])
    u /= np.linalg.norm(u)
    q = local - local.mean(0)
    seq = np.argsort(np.arctan2(q @ np.cross(axis, u), q @ u))
    angular = np.linalg.norm(np.roll(q[seq], -1, axis=0) - q[seq], axis=1).sum() * 1000
    width, depth = spans(local, axis)
    closed_width, closed_depth = spans(contour, axis)
    perimeter = np.linalg.norm(np.roll(contour, -1, axis=0) - contour, axis=1).sum() * 1000
    return {
        "offset_mm_towards_wrist": round(distance_mm, 4),
        "closed_contour": {"unique_hits": len(ordered), "winding_abs": round(abs(winding), 4),
                           "width_mm": round(closed_width, 2), "depth_mm": round(closed_depth, 2),
                           "perimeter_mm": round(perimeter, 2)},
        "historical_method": {"edge_hits": len(local), "width_mm": round(width, 2),
                              "depth_mm": round(depth, 2), "girth_mm": round(angular, 2)}
    }


def main():
    binding = read(PACKAGE / "evidence/forearm-left/c2_reference_prep.json")
    survey_path = DIAG / "lineage_survey.json"
    survey = read(survey_path)["z4m"]
    candidate = binding["candidate_sha256"]
    arrays = DIAG / "arr_z4m.npz"
    copy = DIAG / "z4m_COPY_DIAGNOSTIC.blend"
    paths = [Path(survey["path"]), copy, arrays, survey_path, DIAG / "lin_z4m.npz",
             DIAG / "FOREARM_TARGET_R2/measure.json"]
    hashes = {p.as_posix(): digest(p) for p in paths}
    if not (candidate == hashes[paths[0].as_posix()] == hashes[copy.as_posix()]
            == survey["sha256_before"] == survey["sha256_after"]):
        raise ValueError("Candidate binding mismatch")
    if hashes[arrays.as_posix()] != binding["inputs"][arrays.name]:
        raise ValueError("Archived surface binding mismatch")
    if survey["world_scale"] != [1, 1, 1]:
        raise ValueError("Local metre units cannot be used")
    joints = survey["joints_m"]
    elbow = np.array(joints["LeftLowerArm"])
    delta = np.array(joints["LeftHand"]) - elbow
    span = np.linalg.norm(delta)
    axis = delta / span
    with np.load(arrays) as surface, np.load(paths[4]) as independent:
        vertices, triangles = surface["rest"], surface["tri"]
        if not (np.array_equal(vertices, independent["co"]) and
                np.array_equal(triangles, independent["tri"])):
            raise ValueError("Archived surface differs from the separate lineage extraction")
    # Keep face-to-edge correspondence while eliminating shared edges.
    pairs = np.stack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]], axis=1)
    edges, inverse = np.unique(np.sort(pairs.reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    face_edges = inverse.reshape(len(triangles), 3)
    rows = [geometry_at(mm, vertices, triangles, edges, face_edges, elbow, axis)
            for mm in (-10, 0, 10, span * 100)]
    archived = read(paths[5])["Left"]["sections"]
    controls = []
    for index, station in [(1, 0), (3, 0.1)]:
        expected = next(row for row in archived if row["s"] == station)
        actual = rows[index]["historical_method"]
        errors = {k: round(actual[k] - expected[k], 2) for k in ("width_mm", "depth_mm", "girth_mm")}
        controls.append({"fraction": station, "expected_mm": {k: expected[k] for k in errors},
                         "observed_minus_recorded_mm": errors})
        if max(map(abs, errors.values())) > 0.2:
            raise ValueError(f"Archive control outside 0.2 mm at {station}: {errors}")
    print(json.dumps({
        "subject": "Lord Z z4m, left elbow, neutral Basis", "candidate_sha256": candidate,
        "method": "Three parallel sections around the recorded LeftLowerArm bone head, normal to the elbow-to-wrist axis. PCA spans and triangle-connected contour perimeter. Units mm. Joint inputs recorded to 0.00001 m. Duplicate surface positions welded to 0.001 mm only for tracing the contour.",
        "limits": "Existing neutral geometry only. The joint location is a coordinate origin. These measurements do not establish anatomical pivot, reference quality, appearance, seam preservation after a repair or motion.",
        "origin_m": elbow.tolist(), "axis_towards_wrist": axis.tolist(),
        "inputs_sha256": hashes, "stations": rows[:3], "control_10_percent": rows[3],
        "control_acceptance_mm": 0.2, "controls": controls
    }, indent=2))


if __name__ == "__main__":
    main()
