"""Welded body cage: surface extraction + parametric vertex placement.

Pure math, no bpy. The owned cage topology lives in data/body_cage.json
as a face-adjacent solid-cell complex; extracting its surface yields one
closed, manifold, consistently-outward-wound quad cage BY CONSTRUCTION
(faces are emitted between a solid cell and empty space, oriented away
from the solid). Spec parameters only move vertices — topology is a
constant of the data file.

Vertex placement maps grid coordinates onto the anatomical profile
field from rings.landmarks. A vertex shared by several body parts is
placed by exactly one rule (fixed priority), which is what welds limb
roots onto the torso surface instead of intersecting tubes.
"""

from __future__ import annotations

import json
from pathlib import Path

from builder.v2 import rings

CAGE_DATA_PATH = Path(__file__).resolve().parent / "data" / "body_cage.json"

# Placement/weight rule priority for vertices shared between parts.
PART_PRIORITY = ("torso", "legs", "arms", "hands", "head", "feet")

# Catmull-Clark pulls the limit surface inside the cage; coarser rings
# shrink more (a 4-vertex limb ring far more than a 10-vertex torso
# ring). These deterministic factors pre-inflate cage placement so the
# SUBDIVIDED surface lands on the intended anatomical extents.
_COMP_LEG = 1.40     # 4-vertex leg rings
_COMP_ARM = 1.75     # 4-vertex arm rings; long thin spans shrink hardest
_COMP_TORSO = 1.10   # 10-vertex torso rings
_COMP_NECK = 1.25    # 6-vertex neck ring
_COMP_HEAD = 1.28    # 6-vertex head rings
_COMP_FOOT = 1.45    # boxy foot corners

# Face templates per direction: corner offsets within a cell, wound so
# the normal points from the solid cell toward the empty neighbor.
_FACE_TEMPLATES = {
    (1, 0, 0): ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
    (-1, 0, 0): ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
    (0, 1, 0): ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
    (0, -1, 0): ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
    (0, 0, 1): ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    (0, 0, -1): ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
}
_DIRECTIONS = tuple(sorted(_FACE_TEMPLATES))  # fixed deterministic order


def load_cage_data(path: str | Path = CAGE_DATA_PATH) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    cells = [((c[0], c[1], c[2]), c[3]) for c in data["cells"]]
    if len({cell for cell, _ in cells}) != len(cells):
        raise ValueError("body cage data contains duplicate cells")
    return {"cells": cells, "tags": data.get("tags", {}), "version": data["cage_version"]}


def extract_surface(cage_data: dict) -> dict:
    """Extract the welded surface of the solid-cell complex.

    Returns grid_verts (list of integer grid coords), faces (quads as
    vertex-index tuples), face_parts (part label per face), and
    vert_parts (set of adjacent part labels per vertex).
    """
    solid = {cell: part for cell, part in cage_data["cells"]}
    vert_index: dict[tuple[int, int, int], int] = {}
    grid_verts: list[tuple[int, int, int]] = []
    faces: list[tuple[int, int, int, int]] = []
    face_parts: list[str] = []
    vert_parts: list[set[str]] = []

    def vid(coord: tuple[int, int, int], part: str) -> int:
        index = vert_index.get(coord)
        if index is None:
            index = len(grid_verts)
            vert_index[coord] = index
            grid_verts.append(coord)
            vert_parts.append(set())
        vert_parts[index].add(part)
        return index

    for cell in sorted(solid):
        part = solid[cell]
        x, y, z = cell
        for direction in _DIRECTIONS:
            neighbor = (x + direction[0], y + direction[1], z + direction[2])
            if neighbor in solid:
                continue
            quad = tuple(
                vid((x + ox, y + oy, z + oz), part)
                for ox, oy, oz in _FACE_TEMPLATES[direction]
            )
            faces.append(quad)
            face_parts.append(part)

    return {
        "grid_verts": grid_verts,
        "faces": faces,
        "face_parts": face_parts,
        "vert_parts": vert_parts,
    }


def _primary_part(parts: set[str]) -> str:
    for part in PART_PRIORITY:
        if part in parts:
            return part
    raise ValueError(f"vertex with unknown parts {sorted(parts)}")


def _torso_plane(lm: dict, gz: int) -> tuple[float, float, float, dict[int, float]]:
    """(w, d, z, |gx|->normalized-x anchors) for torso planes 5..11."""
    z = lm["z"]
    uniform = {0: 0.0, 1: 0.5, 2: 1.0}
    ct, cn = _COMP_TORSO, _COMP_NECK
    planes = {
        5: (lm["hip_w"] * 0.99 * ct, lm["hip_d"] * 0.92 * ct, z["crotch"], {0: 0.0, 1: 0.18, 2: 1.0}),
        6: (lm["hip_w"] * ct, lm["hip_d"] * ct, z["hip"], uniform),
        7: (lm["waist_w"] * ct, lm["waist_d"] * ct, z["waist"], uniform),
        8: (lm["chest_w"] * ct, lm["chest_d"] * ct, z["chest"], uniform),
        9: (lm["shoulder_w"] * 0.92 * ct, lm["chest_d"] * 0.88 * ct, z["upperchest"], uniform),
        10: (lm["shoulder_w"] * 0.95 * ct, lm["chest_d"] * 0.75 * ct, z["neckbase"], uniform),
        11: (lm["neck_r"] * cn, lm["neck_r"] * cn, z["head"], {0: 0.0, 1: 1.0}),
    }
    return planes[gz]


def _leg_u(gx: int) -> tuple[float, float]:
    """(side_sign, u in [-1,1]) for a leg/foot column grid x."""
    if gx >= 1:
        return 1.0, 2.0 * (gx - 1) - 1.0
    return -1.0, 2.0 * (gx + 2) - 1.0


def _leg_plane(lm: dict, gz: int) -> tuple[float, float]:
    z = lm["z"]
    table = {
        1: (z["ankle"], lm["ankle_r"] * _COMP_LEG),
        2: ((z["ankle"] + z["knee"]) / 2.0, lm["calf_r"] * _COMP_LEG),
        3: (z["knee"], lm["knee_r"] * _COMP_LEG),
        4: ((z["knee"] + z["crotch"]) / 2.0, lm["thigh_r"] * _COMP_LEG),
    }
    return table[gz]


def _arm_plane(lm: dict, agx: int) -> tuple[float, float, float]:
    """(x, ry, rz) for arm planes |gx| = 3..7."""
    elbow_x = lm["shoulder_joint_x"] + lm["upper_arm_len"]
    wrist_x = elbow_x + lm["forearm_len"]
    cl = _COMP_ARM
    table = {
        3: (lm["shoulder_joint_x"] + 0.40 * lm["upper_arm_len"], lm["deltoid_r"] * cl, lm["deltoid_r"] * cl),
        4: (elbow_x, lm["elbow_r"] * cl, lm["elbow_r"] * cl),
        5: (elbow_x + 0.5 * lm["forearm_len"], lm["forearm_r"] * cl, lm["forearm_r"] * cl),
        6: (wrist_x, lm["wrist_r"] * 1.25 * cl, lm["wrist_r"] * 0.95 * cl),
        7: (wrist_x + lm["hand_len"], lm["wrist_r"] * 1.35 * cl, lm["wrist_r"] * 0.80 * cl),
    }
    return table[agx]


def place_vertex(grid: tuple[int, int, int], parts: set[str], lm: dict) -> tuple[float, float, float]:
    gx, gy, gz = grid
    part = _primary_part(parts)
    s = lm["s"]
    z = lm["z"]

    if part == "torso":
        w, d, zz, anchors = _torso_plane(lm, gz)
        nx = anchors[abs(gx)] * (1.0 if gx >= 0 else -1.0)
        v = 2.0 * gy - 1.0
        x = nx * w * (1.0 - 0.3 * v * v) ** 0.5
        y = v * d * (1.0 - 0.3 * nx * nx) ** 0.5
        return (x, y, zz)

    if part == "legs":
        side, u = _leg_u(gx)
        zz, radius = _leg_plane(lm, gz)
        v = 2.0 * gy - 1.0
        ox, oy = rings.superellipse(u, v, radius, radius)
        return (side * lm["leg_cx"] + ox, oy, zz)

    if part in ("arms", "hands"):
        side = 1.0 if gx > 0 else -1.0
        x_a, ry, rz = _arm_plane(lm, abs(gx))
        u = 2.0 * gy - 1.0
        v = 2.0 * (gz - 9) - 1.0
        oy, oz = rings.superellipse(u, v, ry, rz)
        return (side * x_a, oy, z["shoulder"] + oz)

    if part == "head":
        head_h = z["top"] - z["head"]
        if gz == 12:
            w, d, zz = lm["head_w"] * _COMP_HEAD, lm["head_d"] * _COMP_HEAD, z["head"] + 0.55 * head_h
        elif gz == 13:
            w, d, zz = lm["head_w"] * 0.62 * _COMP_HEAD, lm["head_d"] * 0.62 * _COMP_HEAD, z["top"]
        else:  # pragma: no cover - plane 11 is owned by the torso rule
            raise ValueError(f"head rule cannot place plane {gz}")
        nx = float(gx)  # head planes use gx in {-1, 0, 1} directly
        v = 2.0 * gy - 1.0
        x = nx * w * (1.0 - 0.3 * v * v) ** 0.5
        y = v * d * (1.0 - 0.3 * nx * nx) ** 0.5
        return (x, y, zz)

    if part == "feet":
        side, u = _leg_u(gx)
        foot_hw = lm["ankle_r"] * 1.25 * _COMP_FOOT
        x = side * lm["leg_cx"] + u * foot_hw
        y_anchor = {1: 0.070, 0: -0.014, -1: -0.125}[gy]
        y = y_anchor * s
        if gz == 0:
            zz = 0.0
        else:  # toe-top edge (gz == 1, gy == -1); other z=1 verts are leg-rule
            zz = 0.050 * s
        return (x, y, zz)

    raise ValueError(f"no placement rule for part {part!r}")  # pragma: no cover


def build_cage(body: dict, cage_data: dict | None = None) -> dict:
    """Extract + place the cage for one spec body. Deterministic."""
    if cage_data is None:
        cage_data = load_cage_data()
    surface = extract_surface(cage_data)
    lm = rings.landmarks(body)
    verts = [
        place_vertex(grid, parts, lm)
        for grid, parts in zip(surface["grid_verts"], surface["vert_parts"])
    ]
    return {
        "verts": verts,
        "faces": surface["faces"],
        "face_parts": surface["face_parts"],
        "grid_verts": surface["grid_verts"],
        "vert_parts": surface["vert_parts"],
        "landmarks": lm,
        "cage_version": cage_data["version"],
        "tags": cage_data["tags"],
    }
