"""M1A-R4-S1 landmark proposal tool (authoring, pure math, no bpy).

Generates the vertex-index-set landmark contract for the canonical
production base (`landmarks.json`) plus machine diagnostics. Run with
plain Python from the repo root:

  python blender_scripts/authoring/propose_landmarks.py

The rules below are deterministic functions of the frozen canonical
geometry, calibrated once against candidate-01 (constants reviewed via
the color-coded overlay renders + diagnostics that gate S1). Only the
REVIEWED output data is frozen and committed; this tool exists so the
proposal is reproducible and auditable, not to run at build time.

Left/right guarantee: every left-side set is selected by rule, and the
right-side twin is produced through the PROVEN symmetry map — so L/R
mirror agreement is exact by construction and independently re-verified
by base_data.validate_landmarks.

Landmark sets (67): 7 centerline (pelvis, waist, chest, upperchest,
neck_base, head_base, head_top), 10 paired (eye_socket, clavicle,
shoulder, elbow, wrist, hip, knee, ankle, ball, toe_tip), and 40 finger
joints ({thumb,index,middle,ring,little}_{mcp,pip,dip,tip}).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "blender_scripts"))

from builder.v2 import base_data, symmetry  # noqa: E402

# ---- calibrated selection constants (frozen with the data) ----------
# Torso z-slabs (metres, canonical space: feet z=0, height 1.639285).
PELVIS_Z = (0.79, 0.85)
WAIST_Z = (1.00, 1.04)
CHEST_Z = (1.12, 1.15)
UPPERCHEST_Z = (1.23, 1.26)
NECK_BASE_Z = (1.385, 1.405)
HEAD_BASE_Z = (1.445, 1.465)
HEAD_TOP_MARGIN = 0.02
TORSO_MAX_ABS_X = 0.17
NECK_MAX_ABS_X = 0.07
HEAD_BASE_MIN_Y = -0.10  # excludes the chin/jaw front
ARM_FIELD_TORSO_CUTOFF = 0.72  # geodesic m from middle fingertip

# Arm joints: geodesic-field bands from the middle fingertip. The thumb
# reaches surface distance ~0.22 from the middle fingertip, so the
# wrist band explicitly excludes the thumb's BFS ball.
WRIST_BAND = (0.205, 0.235)
THUMB_EXCLUSION_RINGS = 12
ELBOW_BAND = (0.465, 0.50)
SHOULDER_BAND = (0.66, 0.705)
SHOULDER_MIN_Z = 1.20
SHOULDER_MIN_X = 0.12
CLAVICLE_Z = (1.335, 1.375)
CLAVICLE_X = (0.025, 0.115)
CLAVICLE_MAX_Y = 0.02

# Legs/feet: z-slabs plus side split.
SIDE_MIN_X = 0.02
HIP_Z = (0.79, 0.85)
HIP_X = (0.05, 0.20)
KNEE_Z = (0.44, 0.50)
ANKLE_Z = (0.085, 0.115)
BALL_MAX_Z = 0.04
BALL_Y = (-0.088, -0.048)
TOE_TIP_MAX_Z = 0.018
TOE_TIP_MAX_Y = -0.105

# Eye sockets: ball selection around the (symmetrized) source eye
# centers, computed from the reference eye objects' transforms.
EYE_CENTER_L = (0.032853, -0.120902, 1.532425)
EYE_RADIUS = 0.013

# Finger joints: BFS ring depths from each digit tip. Tip = depths 0-1.
# Calibrated on the digit ring structure (ring sizes stay ~8-11 along
# the digit and grow past 12 at the palm merge); joint depths follow
# anatomical phalanx fractions of each digit's measured arc length.
# For the thumb: "dip" is the IP joint, "pip" the MCP joint, "mcp" the
# CMC/base — the names keep the uniform 4-joint contract per digit.
DIGIT_JOINT_DEPTHS = {
    "thumb": {"dip": 6, "pip": 8, "mcp": 11},
    "index": {"dip": 5, "pip": 7, "mcp": 11},
    "middle": {"dip": 6, "pip": 8, "mcp": 12},
    "ring": {"dip": 5, "pip": 8, "mcp": 12},
    "little": {"dip": 5, "pip": 7, "mcp": 11},
}


def bfs_depth_rings(adjacency, seed: int, max_depth: int) -> list[list[int]]:
    rings = [[seed]]
    depth = {seed: 0}
    frontier = [seed]
    for d in range(1, max_depth + 1):
        nxt = sorted({n for v in frontier for n in adjacency[v] if n not in depth})
        if not nxt:
            break
        for n in nxt:
            depth[n] = d
        rings.append(nxt)
        frontier = nxt
    return rings


def propose(base: dict, sym: dict) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    partner = sym["partner"]
    adjacency = symmetry.vertex_adjacency(len(verts), faces)

    tips = symmetry.find_fingertips(verts, adjacency)
    field_l = symmetry.geodesic_field(verts, adjacency, tips["left"]["middle"])
    field_r = symmetry.geodesic_field(verts, adjacency, tips["right"]["middle"])

    height = max(v[2] for v in verts)

    def torso_clear(i: int) -> bool:
        return field_l[i] > ARM_FIELD_TORSO_CUTOFF and field_r[i] > ARM_FIELD_TORSO_CUTOFF

    def z_slab(lo, hi, extra=None):
        return sorted(
            i
            for i, v in enumerate(verts)
            if lo <= v[2] < hi and (extra is None or extra(i, v))
        )

    sets: dict[str, list[int]] = {}

    # ---- centerline ----
    sets["pelvis"] = z_slab(*PELVIS_Z, lambda i, v: abs(v[0]) < 0.25 and torso_clear(i))
    sets["waist"] = z_slab(*WAIST_Z, lambda i, v: abs(v[0]) < TORSO_MAX_ABS_X and torso_clear(i))
    sets["chest"] = z_slab(*CHEST_Z, lambda i, v: abs(v[0]) < TORSO_MAX_ABS_X and torso_clear(i))
    sets["upperchest"] = z_slab(
        *UPPERCHEST_Z, lambda i, v: abs(v[0]) < TORSO_MAX_ABS_X and torso_clear(i)
    )
    sets["neck_base"] = z_slab(*NECK_BASE_Z, lambda i, v: abs(v[0]) < NECK_MAX_ABS_X)
    sets["head_base"] = z_slab(*HEAD_BASE_Z, lambda i, v: v[1] > HEAD_BASE_MIN_Y)
    sets["head_top"] = z_slab(height - HEAD_TOP_MARGIN, height + 1.0)

    # ---- paired sets: left by rule, right through the proven map ----
    def paired(name: str, left_indices: list[int]) -> None:
        if not left_indices:
            raise SystemExit(f"landmark rule produced an empty set: {name}.L")
        sets[name + ".L"] = sorted(left_indices)
        sets[name + ".R"] = sorted(partner[i] for i in left_indices)

    def dist(a, b):
        return (
            (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
        ) ** 0.5

    paired(
        "eye_socket",
        [i for i, v in enumerate(verts) if dist(v, EYE_CENTER_L) < EYE_RADIUS],
    )
    paired(
        "clavicle",
        z_slab(
            *CLAVICLE_Z,
            lambda i, v: CLAVICLE_X[0] <= v[0] < CLAVICLE_X[1]
            and v[1] < CLAVICLE_MAX_Y
            and torso_clear(i),
        ),
    )
    paired(
        "shoulder",
        [
            i
            for i, v in enumerate(verts)
            if SHOULDER_BAND[0] <= field_l[i] < SHOULDER_BAND[1]
            and v[2] > SHOULDER_MIN_Z
            and v[0] > SHOULDER_MIN_X
        ],
    )
    paired(
        "elbow",
        [i for i in range(len(verts)) if ELBOW_BAND[0] <= field_l[i] < ELBOW_BAND[1]],
    )
    thumb_ball = symmetry.bfs_ball(adjacency, tips["left"]["thumb"], THUMB_EXCLUSION_RINGS)
    paired(
        "wrist",
        [
            i
            for i in range(len(verts))
            if WRIST_BAND[0] <= field_l[i] < WRIST_BAND[1] and i not in thumb_ball
        ],
    )
    paired(
        "hip",
        z_slab(*HIP_Z, lambda i, v: HIP_X[0] <= v[0] < HIP_X[1]),
    )
    paired("knee", z_slab(*KNEE_Z, lambda i, v: v[0] > SIDE_MIN_X))
    paired("ankle", z_slab(*ANKLE_Z, lambda i, v: v[0] > SIDE_MIN_X))
    paired(
        "ball",
        [
            i
            for i, v in enumerate(verts)
            if v[0] > SIDE_MIN_X and v[2] < BALL_MAX_Z and BALL_Y[0] <= v[1] < BALL_Y[1]
        ],
    )
    paired(
        "toe_tip",
        [
            i
            for i, v in enumerate(verts)
            if v[0] > SIDE_MIN_X and v[2] < TOE_TIP_MAX_Z and v[1] < TOE_TIP_MAX_Y
        ],
    )

    # ---- finger joints ----
    for digit, depths in DIGIT_JOINT_DEPTHS.items():
        tip_vertex = tips["left"][digit]
        rings = bfs_depth_rings(adjacency, tip_vertex, depths["mcp"])
        paired(f"{digit}_tip", sorted(rings[0] + rings[1]))
        for joint in ("dip", "pip", "mcp"):
            paired(f"{digit}_{joint}", rings[depths[joint]])

    return {"asset": "production-base-body landmarks", "sets": sets}


def diagnostics(base: dict, landmarks: dict, sym: dict) -> dict:
    verts = [tuple(v) for v in base["verts"]]
    partner = sym["partner"]
    out = {}
    for name, indices in sorted(landmarks["sets"].items()):
        n = len(indices)
        cx = sum(verts[i][0] for i in indices) / n
        cy = sum(verts[i][1] for i in indices) / n
        cz = sum(verts[i][2] for i in indices) / n
        entry = {"count": n, "centroid": [round(cx, 6), round(cy, 6), round(cz, 6)]}
        if name.endswith(".L"):
            twin = landmarks["sets"][name[:-2] + ".R"]
            entry["mirrors_exactly"] = sorted(partner[i] for i in indices) == twin
            entry["side_correct"] = cx > 0.0
        elif name.endswith(".R"):
            entry["side_correct"] = cx < 0.0
        else:
            entry["self_mirrored"] = sorted(partner[i] for i in indices) == sorted(indices)
        out[name] = entry
    return out


def main() -> None:
    base = base_data.load_base_body()
    sym = base_data.load_symmetry_map()
    landmarks = propose(base, sym)

    checks = base_data.validate_landmarks(base, landmarks, sym)
    ok = base_data.all_checks_pass(checks)
    for c in checks:
        flag = "PASS" if c["ok"] else "FAIL"
        print(f"{flag} {c['name']}: expected {c['expected']}, actual {c['actual']}")
    if not ok:
        raise SystemExit("landmark validation failed - NOT writing landmarks.json")

    diag = diagnostics(base, landmarks, sym)
    for name, entry in diag.items():
        print(name, entry)

    out_path = base_data.PRODUCTION_BASE_DIR / "landmarks.json"
    base_data.write_data_file(out_path, landmarks)
    print(f"wrote {out_path} ({len(landmarks['sets'])} sets)")


if __name__ == "__main__":
    main()
