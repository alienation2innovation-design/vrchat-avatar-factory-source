"""S2 deformation QA: pure-math skinning, metrics, thresholds (no bpy).

The deterministic deformation harness for the canonical production body.
Two jobs:

1. **Reference linear-blend skinning.** `pose_bone_matrices` +
   `skin_vertices` implement exactly the armature math Blender's
   Armature modifier applies (hierarchical rest->pose transforms, LBS,
   no preserve-volume). The full pose matrix therefore runs HOST-SIDE:
   unit tests exercise every pose without Blender, and the Blender
   integration proves the in-Blender evaluated mesh matches this
   reference within float32 tolerance — the QA .blend can never drift
   from the deterministic math.

2. **Deformation metrics + frozen gates.** `deformation_metrics`
   measures what is honestly measurable (non-finite coordinates, edge
   stretch/compression, face-area collapse, symmetry deviation);
   `classify_metrics` applies the frozen threshold table. The metrics
   flag suspicious regions — they do NOT claim to prove the absence of
   pinching, candy-wrapper twist, self-intersection, or ugliness.
   Those remain HUMAN review (the S2 render pack + Gary's gate).

Pose rotations are specified as (world-space axis at rest, angle in
degrees) per bone and applied about the bone's rest head, composed
root-down — the exact semantics of a Blender pose-bone quaternion in
its rest frame. Mirrored poses therefore deform the exactly-mirrored
body into exactly-mirrored shapes (proven by the mirror-pair gate).

Threshold calibration (empirical basis, then FROZEN — the S1 pattern):
measured over the full 71-pose matrix on the approved canonical body
with the weights3-1.1.0 production weights (mask-boundary taper
ceilings — the FIRST run of this matrix exposed one-edge weight cliffs
of 7.4x stretch at hard mask boundaries, which were fixed as a
deterministic generator refinement, not by loosening gates). The
frozen baseline after the fix: normal-range poses stay <= 1.91 max
edge stretch; the extreme poses (130 deg overhead raise, 135 deg
elbow, 130 deg knee, deep crouch) reach 2.59 stretch / 0.040
compression / 0.032 area ratio at the opening armpit and closing
elbow/knee folds — real LBS behavior at near-max articulation, kept
under WARN so every extreme pose is flagged for HUMAN review in the
render pack. FAIL bounds sit just past the worst approved observation:
crossing them means a regression (a new cliff, a broken blend), never
noise. Mirror deviation for symmetric poses is exact in double
precision (observed <= 3e-16; 1e-9 covers accumulated float error).
"""

from __future__ import annotations

import math

from builder.v2.skeleton2 import BONE_PARENTS_V2

# ---- frozen numeric gates (see calibration note above) --------------
THRESHOLDS = {
    # per-edge length ratio deformed/rest
    "max_edge_stretch": {"warn": 2.00, "fail": 2.80},
    "min_edge_compression": {"warn": 0.25, "fail": 0.03},
    # per-face area ratio deformed/rest
    "min_face_area_ratio": {"warn": 0.30, "fail": 0.02},
    # symmetric poses: worst |deformed(v) - mirror(deformed(partner))| (m)
    "max_mirror_deviation_m": {"warn": 1e-9, "fail": 1e-6},
    # reset / repeat identity: worst coordinate delta (m)
    "max_reset_deviation_m": {"warn": 0.0, "fail": 1e-9},
    "max_repeat_deviation_m": {"warn": 0.0, "fail": 1e-9},
    # The same gates measured on BLENDER-evaluated vertices, which are
    # stored in float32: quantization alone is ~2e-7 m at this body's
    # coordinate scale (2^-23 * 1.6 m), so the double-precision bounds
    # above would flag pure storage noise. Real asymmetry or a failed
    # reset shows up at millimetre scale — orders of magnitude past
    # these bounds. (Observed on the pinned Blender: mirror pairs
    # <= 6e-8, reset <= 3e-7, repeat exactly 0.)
    "max_mirror_deviation_f32_m": {"warn": 1e-6, "fail": 1e-4},
    "max_reset_deviation_f32_m": {"warn": 1e-6, "fail": 1e-4},
    "max_repeat_deviation_f32_m": {"warn": 0.0, "fail": 1e-6},
}

# Blender-vs-reference agreement: float32 vertex storage + f32 matrix
# products; 1e-4 m (0.1 mm) is far above f32 noise on a 1.64 m body and
# far below any real deformation difference.
BLENDER_MATCH_TOLERANCE_M = 1e-4


# ---- minimal 4x4/vec3 helpers (no numpy in the Blender runtime) -----

def _mat_identity():
    return [[1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0]]


def _mat_mul(a, b):
    return [
        [
            a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j] + a[i][3] * b[3][j]
            for j in range(4)
        ]
        for i in range(4)
    ]


def _mat_apply(m, v):
    x, y, z = v
    return (
        m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3],
        m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3],
        m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3],
    )


def axis_angle_matrix(axis, angle_deg: float):
    """4x4 rotation about the origin; axis is normalized here."""
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    if n == 0.0:
        raise ValueError("rotation axis must be non-zero")
    ax, ay, az = ax / n, ay / n, az / n
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    ic = 1.0 - c
    return [
        [c + ax * ax * ic, ax * ay * ic - az * s, ax * az * ic + ay * s, 0.0],
        [ay * ax * ic + az * s, c + ay * ay * ic, ay * az * ic - ax * s, 0.0],
        [az * ax * ic - ay * s, az * ay * ic + ax * s, c + az * az * ic, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _rot_about_point(axis, angle_deg: float, point):
    rot = axis_angle_matrix(axis, angle_deg)
    px, py, pz = point
    pre = _mat_identity()
    pre[0][3], pre[1][3], pre[2][3] = px, py, pz
    post = _mat_identity()
    post[0][3], post[1][3], post[2][3] = -px, -py, -pz
    return _mat_mul(pre, _mat_mul(rot, post))


# ---- reference armature math ----------------------------------------

def pose_bone_matrices(layout: dict, rotations: dict) -> dict:
    """Per-bone rest->posed world matrices for one pose.

    `rotations`: {bone: {"axis": (x,y,z), "angle_deg": a}} — the axis is
    world-space AT REST and the rotation happens about the bone's rest
    head, composed root-down (so a child's rotation rides its posed
    parent), exactly like a Blender pose-bone rotation in its rest
    frame. Bones without an entry inherit their parent's transform.
    """
    unknown = sorted(set(rotations) - set(layout["bones"]))
    if unknown:
        raise ValueError(f"pose rotates unknown bones: {unknown}")
    world: dict[str, list] = {}
    for name in layout["bones"]:  # BONE_NAMES_V2 order = parents first
        parent = BONE_PARENTS_V2[name]
        base = world[parent] if parent is not None else _mat_identity()
        spec = rotations.get(name)
        if spec is None:
            world[name] = base
        else:
            local = _rot_about_point(
                spec["axis"], spec["angle_deg"], layout["bones"][name]["head"]
            )
            world[name] = _mat_mul(base, local)
    return world


def skin_vertices(verts, weights, bone_matrices) -> list[tuple[float, float, float]]:
    """Linear-blend skinning: v' = sum_b w_b * (M_b @ v)."""
    if len(weights) != len(verts):
        raise ValueError("weights/verts length mismatch")
    out = []
    for v, wdict in zip(verts, weights):
        x = y = z = 0.0
        for bone, w in wdict.items():
            px, py, pz = _mat_apply(bone_matrices[bone], v)
            x += w * px
            y += w * py
            z += w * pz
        out.append((x, y, z))
    return out


# ---- metrics ---------------------------------------------------------

def edge_list(faces) -> list[tuple[int, int]]:
    edges = set()
    for face in faces:
        n = len(face)
        for corner in range(n):
            a, b = face[corner], face[(corner + 1) % n]
            edges.add((a, b) if a < b else (b, a))
    return sorted(edges)


def _dist(a, b) -> float:
    return math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )


def _face_area(verts, face) -> float:
    """Polygon area via the cross-product fan (same as mesh_checks)."""
    if len(face) < 3:
        return 0.0
    ox, oy, oz = verts[face[0]]
    total = (0.0, 0.0, 0.0)
    for i in range(1, len(face) - 1):
        ax, ay, az = verts[face[i]]
        bx, by, bz = verts[face[i + 1]]
        ux, uy, uz = ax - ox, ay - oy, az - oz
        vx, vy, vz = bx - ox, by - oy, bz - oz
        total = (
            total[0] + (uy * vz - uz * vy),
            total[1] + (uz * vx - ux * vz),
            total[2] + (ux * vy - uy * vx),
        )
    return 0.5 * math.sqrt(total[0] ** 2 + total[1] ** 2 + total[2] ** 2)


def deformation_metrics(
    rest_verts, deformed_verts, faces, edges=None, worst_n: int = 8
) -> dict:
    """Deterministic per-pose metrics with flagged worst offenders."""
    if len(rest_verts) != len(deformed_verts):
        raise ValueError("rest/deformed vertex count mismatch")

    non_finite = [
        i for i, v in enumerate(deformed_verts)
        if not all(math.isfinite(c) for c in v)
    ]
    if non_finite:
        return {
            "non_finite_vertices": non_finite[:worst_n],
            "non_finite_count": len(non_finite),
        }

    if edges is None:
        edges = edge_list(faces)
    stretch_worst: list[tuple[float, tuple[int, int]]] = []
    compress_worst: list[tuple[float, tuple[int, int]]] = []
    max_stretch, min_compress = 0.0, math.inf
    for a, b in edges:
        rest = _dist(rest_verts[a], rest_verts[b])
        if rest <= 0.0:
            continue
        ratio = _dist(deformed_verts[a], deformed_verts[b]) / rest
        if ratio > max_stretch:
            max_stretch = ratio
        if ratio < min_compress:
            min_compress = ratio
        stretch_worst.append((ratio, (a, b)))
        compress_worst.append((ratio, (a, b)))
    stretch_worst.sort(key=lambda t: (-t[0], t[1]))
    compress_worst.sort(key=lambda t: (t[0], t[1]))

    min_area_ratio, area_worst = math.inf, []
    for fi, face in enumerate(faces):
        rest = _face_area(rest_verts, face)
        if rest <= 0.0:
            continue
        ratio = _face_area(deformed_verts, face) / rest
        area_worst.append((ratio, fi))
        if ratio < min_area_ratio:
            min_area_ratio = ratio
    area_worst.sort(key=lambda t: (t[0], t[1]))

    return {
        "non_finite_count": 0,
        "max_edge_stretch": round(max_stretch, 6),
        "min_edge_compression": round(min_compress, 6),
        "min_face_area_ratio": round(min_area_ratio, 6),
        "worst_stretched_edges": [
            {"edge": list(e), "ratio": round(r, 4)} for r, e in stretch_worst[:worst_n]
        ],
        "worst_compressed_edges": [
            {"edge": list(e), "ratio": round(r, 4)} for r, e in compress_worst[:worst_n]
        ],
        "worst_collapsed_faces": [
            {"face": f, "ratio": round(r, 4)} for r, f in area_worst[:worst_n]
        ],
    }


def knee_silhouette_basin(
    rest_verts, deformed_verts, faces, layout, side: str = ".L"
) -> dict:
    """The lava-lamp detector (developed in R2b, adopted as REGRESSION
    DATA in T2 — it never gates on its own): the deepest PINCH in the
    knee's side-view thickness profile under flexion.

    The rejected R2 knee measured (45 deg) a side-view thickness of
    124 -> 103 -> 129 mm across the joint: two blobs separated by a
    waist — the literal lava lamp. This metric edge-rasterizes the
    posed knee band into the y-z plane (so stretched spans between
    sparse vertex rings cannot alias), builds the silhouette thickness
    t(z) = front extent + back extent per posed-z bin, and returns the
    deepest water-filling basin of t(z): a thickness minimum enclosed
    by thicker silhouette both above and below. A monotone taper (the
    natural thigh->knee->shin) scores ~0. Deterministic and
    mirror-consistent.
    """
    pivot = layout["bones"]["LowerLeg" + side]["head"]
    kx, ky, kz = pivot
    inband = set(
        i for i, (x, y, z) in enumerate(rest_verts)
        if abs(x - kx) < 0.055 and kz - 0.12 <= z <= kz + 0.09
    )
    if len(inband) < 12:
        return {"max_basin_m": 0.0, "samples": 0}
    band_edges = set()
    for face in faces:
        n = len(face)
        for corner in range(n):
            a, b = face[corner], face[(corner + 1) % n]
            if a in inband and b in inband:
                band_edges.add((a, b) if a < b else (b, a))
    bins: dict[int, list] = {}
    for a, b in band_edges:
        pa, pb = deformed_verts[a], deformed_verts[b]
        length = math.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3)))
        steps = max(1, int(length / 0.004))
        for s in range(steps + 1):
            t = s / steps
            py = pa[1] + t * (pb[1] - pa[1])
            pz = pa[2] + t * (pb[2] - pa[2])
            k = int(math.floor(pz / 0.007))
            entry = bins.get(k)
            if entry is None:
                bins[k] = [-py, py]
            else:
                if -py > entry[0]:
                    entry[0] = -py
                if py > entry[1]:
                    entry[1] = py
    keys = sorted(bins, reverse=True)
    thickness = [bins[k][0] + bins[k][1] for k in keys]
    n = len(thickness)
    # trim the tapering tips of the band (partial rings at the ends)
    lo = 2
    hi = n - 3
    if hi - lo < 3:
        return {"max_basin_m": 0.0, "samples": n}
    worst = 0.0
    worst_bin = None
    prefix = thickness[lo]
    suffix_max = [0.0] * n
    m = 0.0
    for j in range(hi, lo, -1):
        suffix_max[j] = m
        m = max(m, thickness[j])
    for j in range(lo + 1, hi):
        depth = min(prefix, suffix_max[j]) - thickness[j]
        if depth > worst:
            worst = depth
            worst_bin = keys[j]
        prefix = max(prefix, thickness[j])
    return {
        "max_basin_m": worst,
        "worst_bin_posed_z": worst_bin,
        "samples": n,
    }


def axilla_web_metric(rest_verts, deformed_verts, faces, layout,
                      side: str = ".L") -> dict:
    """The underarm-web detector (developed in the m1a-r7
    investigation, permanent REGRESSION DATA — never a lone gate).

    The rejected T-pose axilla measured a 57.3 mm membrane bridging
    the torso-wall / arm-underside corner. This metric edge-rasterizes
    the deformed surface in a slab around the pit's y-plane, keeps the
    axilla box, derives the concave corner path (vertical torso wall +
    horizontal arm underside), and returns the max/mean distance of
    bridging points from the nearer corner leg. A deep human fold hugs
    the corner (~0); a membrane bridges it. Mirror-consistent and
    deterministic.
    """
    sh = layout["bones"]["UpperArm" + side]["head"]
    sign = 1.0 if side == ".L" else -1.0
    y0, shz = sh[1], sh[2]
    shx = sh[0]
    pts = []
    for face in faces:
        n = len(face)
        for c in range(n):
            a, b = face[c], face[(c + 1) % n]
            if a > b:
                continue
            pa, pb = deformed_verts[a], deformed_verts[b]
            if abs(pa[1] - y0) > 0.03 and abs(pb[1] - y0) > 0.03:
                continue
            length = math.sqrt(sum((pa[i] - pb[i]) ** 2 for i in range(3)))
            steps = max(1, int(length / 0.003))
            for s in range(steps + 1):
                t = s / steps
                p = tuple(pa[i] + t * (pb[i] - pa[i]) for i in range(3))
                if abs(p[1] - y0) < 0.012:
                    pts.append((p[0] * sign, p[1], p[2]))
    box = [p for p in pts
           if shx * sign - 0.04 < p[0] < shx * sign + 0.13
           and shz - 0.16 < p[2] < shz - 0.015]
    lower = [p for p in box if p[2] < shz - 0.10]
    outboard = [p for p in box if p[0] > shx * sign + 0.07]
    if not lower or not outboard:
        return {"max_web_m": 0.0, "mean_web_m": 0.0, "samples": 0}
    x_wall = min(p[0] for p in lower)
    z_arm = min(p[2] for p in outboard)
    worst = 0.0
    total = 0.0
    count = 0
    for p in box:
        if p[0] > x_wall + 0.002 and p[2] < z_arm - 0.002:
            d = min(p[0] - x_wall, z_arm - p[2])
            worst = max(worst, d)
            total += d
            count += 1
    return {
        "max_web_m": worst,
        "mean_web_m": (total / count) if count else 0.0,
        "samples": count,
    }


def max_coordinate_deviation(verts_a, verts_b) -> float:
    worst = 0.0
    for a, b in zip(verts_a, verts_b):
        for i in range(3):
            d = abs(a[i] - b[i])
            if d > worst:
                worst = d
    return worst


def mirror_deviation(deformed_a, deformed_b, partner, worst_n: int = 8) -> dict:
    """Worst |deformed_a(v) - x-mirror(deformed_b(partner(v)))| in m.

    For a symmetric pose pass the SAME deformed mesh twice; for a
    mirror-pair pass the left pose's mesh and the right pose's mesh.
    """
    worst = 0.0
    offenders: list[tuple[float, int]] = []
    for v, p in enumerate(partner):
        ax, ay, az = deformed_a[v]
        bx, by, bz = deformed_b[p]
        d = max(abs(ax + bx), abs(ay - by), abs(az - bz))
        offenders.append((d, v))
        if d > worst:
            worst = d
    offenders.sort(key=lambda t: (-t[0], t[1]))
    return {
        "max_mirror_deviation_m": worst,
        "worst_vertices": [
            {"vertex": v, "deviation_m": d} for d, v in offenders[:worst_n]
        ],
    }


# ---- classification --------------------------------------------------

def classify_value(name: str, value: float) -> str:
    """PASS/WARN/FAIL for one metric against the frozen table."""
    gates = THRESHOLDS[name]
    if name.startswith(("min_",)):
        if value <= gates["fail"]:
            return "FAIL"
        if value <= gates["warn"]:
            return "WARN"
        return "PASS"
    if value >= gates["fail"]:
        return "FAIL"
    if value > gates["warn"]:
        return "WARN"
    return "PASS"


def classify_metrics(metrics: dict, extra: dict | None = None) -> dict:
    """Per-metric verdicts + overall (FAIL > WARN > PASS). `extra` maps
    threshold names to already-computed scalars (mirror/reset/repeat)."""
    verdicts: dict[str, str] = {}
    if metrics.get("non_finite_count", 0):
        verdicts["non_finite"] = "FAIL"
    for name in ("max_edge_stretch", "min_edge_compression", "min_face_area_ratio"):
        if name in metrics:
            verdicts[name] = classify_value(name, metrics[name])
    for name, value in (extra or {}).items():
        verdicts[name] = classify_value(name, value)
    if any(v == "FAIL" for v in verdicts.values()):
        overall = "FAIL"
    elif any(v == "WARN" for v in verdicts.values()):
        overall = "WARN"
    else:
        overall = "PASS"
    return {"overall": overall, "verdicts": verdicts}
