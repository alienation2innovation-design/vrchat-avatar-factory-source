"""m1a-r5 local knee anatomy refinement (pure math, no bpy).

The R2b investigation proved by measurement that the rejected 45-deg
"lava lamp" knee is a NEUTRAL-GEOMETRY ceiling: the canonical knee is
a featureless taper tube (per-loop AP: shin 79 -> knee 107-116 ->
thigh 133 mm) with no condylar/patellar volume for two-bone LBS to
carry through the fold, and 63 weight-profile candidates moved the
measured 45-deg thickness basin by <= 3 mm. This module reopens the S1
geometry freeze LOCALLY: vertex POSITIONS ONLY, inside a bounded knee
ROI, expressed as a small vocabulary of interpretable anatomical
displacement lobes.

HARD CONTRACT (all test-enforced):
  - vertex count/order, faces, topology, UV bytes: unchanged
  - symmetry map, landmark index sets: unchanged bytes
  - every vertex outside the ROI: byte-identical
  - the right knee is derived from the left through the frozen
    symmetry map (exact bilateral symmetry by construction)
  - the approved skelfit-2.0.0 absolute knee pivot stays put: the
    lobes are balanced so the recomputed pivot moves < 2 mm (the
    front/rear additions cancel in the min_y + 0.65*depth derivation)

Every smooth profile is piecewise-polynomial (smoothstep-based) — no
libm-transcendental calls whose last-ulp behavior could differ between
interpreters (the skelfit-2.0.0 fsum lesson).

The displacement frame is anchored at the APPROVED skelfit-2.0.0 knee
pivot recorded as frozen literals below, so the frame cannot drift
with the geometry it edits; a drift-guard test asserts the literals
still match the live fit on the r4 source.
"""

from __future__ import annotations

import math

from builder.v2 import base_data

KNEE_ANATOMY_VERSION = "knee-anatomy-1.0.0"
GEOMETRY_REVISION_R4 = "m1a-r4"
GEOMETRY_REVISION_R5 = "m1a-r5-knee-anatomy"

# Frozen r4 canonical-mesh hash: the refinement SOURCE. The S1
# ingestion chain must keep reproducing exactly this before the knee
# refinement is applied on top.
R4_CANONICAL_MESH_HASH = (
    "bab7f3e798863ad206047c4cc8f6119f50fd74f55170e7065c6c2c2dabf38946"
)

# The approved skelfit-2.0.0 LowerLeg.L head (the knee pivot), frozen
# as literals (drift-guarded against the live fit by tests).
APPROVED_PIVOT_L = (0.10728466666666667, 0.018993650000000015, 0.46440197222222224)
# Maximum allowed 3D displacement of the recomputed pivot on refined
# geometry (the R1-approved placement is protected; exceeding this is
# a hard STOP, never a silent refit).
PIVOT_TOLERANCE_M = 0.002
PIVOT_FRACTION_WINDOW = (0.60, 0.70)

# ---- ROI (per side, rest coordinates) -------------------------------
ROI_Z_MIN = 0.360
ROI_Z_MAX = 0.580
ROI_FALLOFF_M = 0.035          # smoothstep bands inside each ROI end
ROI_SIDE_MIN_ABS_X = 0.02      # legs are strictly lateral here

# ---- anatomical lobe geometry (fixed structure; amplitudes vary per
# candidate). dz values are relative to the pivot z; angles are in the
# xy plane around the knee column (0 = +x lateral-left, 90 = +y rear,
# -90/270 = -y front), half-widths with smoothstep edges.
LOBES = {
    # kneecap prominence: forward push centred just above the pivot
    "patella": {
        "dz": 0.020, "sigma": 0.030,
        "angle_center_deg": -90.0, "angle_half_deg": 38.0,
        "direction": "front",
    },
    # femoral condyle fullness: outward medial+lateral at the hinge
    "condyle_ml": {
        "dz": -0.005, "sigma": 0.030,
        "angle_center_deg": None,  # both ML sectors (see code)
        "angle_half_deg": 42.0,
        "direction": "ml_outward",
    },
    # posterior fold volume: rearward push at/below the pivot — the
    # crease-level cross-section that must survive flexion
    "posterior_volume": {
        "dz": -0.012, "sigma": 0.030,
        "angle_center_deg": 90.0, "angle_half_deg": 46.0,
        "direction": "back",
    },
    # popliteal hollow: gentle inward scoop just above the pivot rear
    "popliteal_hollow": {
        "dz": 0.018, "sigma": 0.020,
        "angle_center_deg": 90.0, "angle_half_deg": 26.0,
        "direction": "front",   # inward for a rear vertex = -y ... +? see code
    },
    # tibial tuberosity: small forward bump on the upper shin
    "tuberosity": {
        "dz": -0.048, "sigma": 0.018,
        "angle_center_deg": -90.0, "angle_half_deg": 26.0,
        "direction": "front",
    },
}

# ---- the K1 candidate lineup (amplitudes in metres) ------------------
# Same deterministic system, three intensities. posterior_volume is
# tied near 0.54x patella so the recomputed pivot stays put (the
# 0.65/0.35 depth-fraction balance).
CANDIDATES = {
    "A_subtle": {
        "patella": 0.004, "condyle_ml": 0.003, "posterior_volume": 0.0025,
        "popliteal_hollow": 0.0015, "tuberosity": 0.0015,
    },
    "B_balanced": {
        "patella": 0.007, "condyle_ml": 0.005, "posterior_volume": 0.0042,
        "popliteal_hollow": 0.0025, "tuberosity": 0.0025,
    },
    "C_pronounced": {
        "patella": 0.010, "condyle_ml": 0.007, "posterior_volume": 0.006,
        "popliteal_hollow": 0.0035, "tuberosity": 0.0035,
    },
}


def _smoothstep01(t: float) -> float:
    t = 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else t)
    return t * t * (3.0 - 2.0 * t)


def _bump(t: float) -> float:
    """Smooth symmetric bump on [-1, 1]: 1 at 0, 0 at |t|>=1, zero
    slope at both ends (piecewise polynomial, no transcendentals)."""
    a = abs(t)
    return _smoothstep01(1.0 - a)


def _roi_weight(z: float) -> float:
    if z <= ROI_Z_MIN or z >= ROI_Z_MAX:
        return 0.0
    lo = _smoothstep01((z - ROI_Z_MIN) / ROI_FALLOFF_M)
    hi = _smoothstep01((ROI_Z_MAX - z) / ROI_FALLOFF_M)
    return lo * hi


def _angle_deg(x: float, y: float, kx: float, ky: float, side_sign: float):
    """Polar angle of a vertex around the knee column, in the LEFT
    knee's convention (side_sign mirrors x for the right knee so both
    sides share one table). atan2 is a libm call: canonical r5
    generation therefore runs HOST-side only (refine_knee.py), keeping
    byte-identity single-interpreter — the Blender-side S1 chain
    regenerates only the r4 stage.
    """
    dx = (x - kx) * side_sign
    dy = y - ky
    return math.degrees(math.atan2(dy, dx))


def _angle_window(angle: float, center: float, half: float) -> float:
    """Smooth angular window with smoothstep edges (degrees)."""
    delta = abs((angle - center + 180.0) % 360.0 - 180.0)
    if delta >= half:
        return 0.0
    return _smoothstep01((half - delta) / (half * 0.45))


def displacement(x: float, y: float, z: float, amplitudes: dict,
                 side_sign: float) -> tuple[float, float, float]:
    """Deterministic displacement for one LEFT-frame vertex (pass
    side_sign=+1 for the left knee; the right knee is produced by
    mirroring the left result, never by calling this directly)."""
    kx, ky, kz = APPROVED_PIVOT_L
    roi = _roi_weight(z)
    if roi <= 0.0:
        return (0.0, 0.0, 0.0)
    angle = _angle_deg(x, y, kx, ky, side_sign)
    dx = dy = 0.0
    for name, lobe in LOBES.items():
        amp = amplitudes.get(name, 0.0)
        if amp == 0.0:
            continue
        gz = _bump((z - (kz + lobe["dz"])) / lobe["sigma"])
        if gz <= 0.0:
            continue
        if lobe["angle_center_deg"] is None:  # both ML sectors
            w = max(
                _angle_window(angle, 0.0, lobe["angle_half_deg"]),
                _angle_window(angle, 180.0, lobe["angle_half_deg"]),
            )
        else:
            w = _angle_window(angle, lobe["angle_center_deg"],
                              lobe["angle_half_deg"])
        if w <= 0.0:
            continue
        mag = amp * gz * w * roi
        if lobe["direction"] == "front":
            if name == "popliteal_hollow":
                dy -= mag  # rear sector pushed forward = inward scoop
            else:
                dy -= mag  # forward = -y
        elif lobe["direction"] == "back":
            dy += mag
        elif lobe["direction"] == "ml_outward":
            outward = 1.0 if (x - kx) * side_sign >= 0.0 else -1.0
            dx += mag * outward * side_sign
    return (dx, dy, 0.0)


def refine(base: dict, sym: dict, amplitudes: dict) -> dict:
    """Apply the knee anatomy to a copy of `base` (r4 -> refined).

    Left ROI vertices get the displacement; each one's symmetry-map
    partner receives the exact x-mirror — bilateral symmetry holds by
    construction. Positions only; faces/uv/order untouched. Rounded to
    the canonical 6 decimals (sign-symmetric, so mirroring survives).
    """
    verts = [list(v) for v in base["verts"]]
    partner = sym["partner"]
    nd = base_data.ROUND_DECIMALS
    moved = 0
    for i, (x, y, z) in enumerate(verts):
        if x < ROI_SIDE_MIN_ABS_X:   # left side only; right via partner
            continue
        if not (ROI_Z_MIN < z < ROI_Z_MAX):
            continue
        dx, dy, dz = displacement(x, y, z, amplitudes, 1.0)
        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            continue
        p = partner[i]
        if p == i:  # pragma: no cover - no centerline verts in the ROI
            raise ValueError(f"unexpected centerline vertex {i} in knee ROI")
        nx = round(x + dx, nd)
        ny = round(y + dy, nd)
        nz = round(z + dz, nd)
        verts[i] = [nx, ny, nz]
        verts[p] = [round(-(x + dx), nd), ny, nz]
        moved += 1

    refined = dict(base)
    refined["verts"] = [list(v) for v in verts]
    return refined


def candidate_geometry(base: dict, sym: dict, name: str) -> dict:
    if name not in CANDIDATES:
        raise ValueError(f"unknown knee candidate {name!r}")
    return refine(base, sym, CANDIDATES[name])


# ---- measurements ----------------------------------------------------

def knee_measurements(base: dict, landmarks: dict) -> dict:
    """Anatomical measurements of a (possibly refined) body's left
    knee, incl. where the approved absolute pivot lands on it."""
    verts = [tuple(v) for v in base["verts"]]
    ring = [verts[i] for i in landmarks["sets"]["knee.L"]]
    ys = [p[1] for p in ring]
    xs = [p[0] for p in ring]
    y_front, y_back = min(ys), max(ys)
    depth = y_back - y_front
    kx, ky, kz = APPROVED_PIVOT_L
    fraction = (ky - y_front) / depth
    # recomputed skelfit pivot on THIS geometry
    cx = math.fsum(p[0] for p in ring) / len(ring)
    cz = math.fsum(p[2] for p in ring) / len(ring)
    new_pivot = (cx, y_front + 0.65 * depth, cz)
    pivot_shift = math.sqrt(sum((new_pivot[i] - APPROVED_PIVOT_L[i]) ** 2
                                for i in range(3)))
    def station(zc, half=0.008):
        pts = [p for p in verts
               if abs(p[2] - zc) < half and p[0] > ROI_SIDE_MIN_ABS_X
               and ROI_Z_MIN - 0.05 < p[2] < ROI_Z_MAX + 0.05]
        if not pts:
            return None
        return {
            "ap": round((max(q[1] for q in pts) - min(q[1] for q in pts)) * 1000, 1),
            "ml": round((max(q[0] for q in pts) - min(q[0] for q in pts)) * 1000, 1),
            "front_y": round(min(q[1] for q in pts) * 1000, 1),
            "back_y": round(max(q[1] for q in pts) * 1000, 1),
        }
    return {
        "knee_ring": {
            "front_y_mm": round(y_front * 1000, 1),
            "back_y_mm": round(y_back * 1000, 1),
            "ap_depth_mm": round(depth * 1000, 1),
            "ml_width_mm": round((max(xs) - min(xs)) * 1000, 1),
        },
        "approved_pivot_depth_fraction": round(fraction, 3),
        "recomputed_pivot_shift_mm": round(pivot_shift * 1000, 2),
        "stations": {
            "shin_402": station(0.402),
            "tuberosity_427": station(0.427),
            "condyle_451": station(0.451),
            "patella_478": station(0.478),
            "patella_top_507": station(0.507),
            "quad_538": station(0.538),
        },
    }


# ====================================================================
# ANATOMY V2 (T2) — deliberate per-loop anatomy on the m1a-r6 dense
# knee topology. The K1 v1 lobes above stay byte-frozen (their
# candidate hashes are pinned); v2 exists only for the r6 proposed
# mesh and uses the four inserted loops as dedicated anatomical
# controls instead of broad fields:
#   z 0.507/0.492  suprapatellar recess + patella TOP border
#   z 0.478        patella mass (plate centre)
#   z 0.462        patella APEX + posterior CREASE line
#   z 0.440/0.451  patellar tendon ridge + condyle base
#   z 0.415/0.427  tibial tuberosity
# Narrow z-profiles (sigma 12-18 mm) are only possible because the
# loop pitch is now 11-15 mm — on r4 they would alias.
ANATOMY_V2_VERSION = "knee-anatomy-2.0.0"

# feature: (dz-centre, sigma, angle-centre, angle-half, direction,
#           base amplitude in metres at intensity 1.0)
# directions: 'front' = -y push, 'back' = +y push, 'scoop' = +y pull
# on front verts / -y pull on rear verts (inward), 'ml' = outward x.
LOBES_V2 = {
    # the kneecap: strong plate at 478, apex at 462, top at 492
    "patella_plate":   {"dz": 0.014, "sigma": 0.017, "ac": -90.0, "ah": 34.0,
                        "dir": "front", "amp": 0.0075},
    "patella_apex":    {"dz": -0.002, "sigma": 0.010, "ac": -90.0, "ah": 26.0,
                        "dir": "front", "amp": 0.0035},
    # slight hollow ABOVE the kneecap so the top border reads
    "suprapatellar":   {"dz": 0.036, "sigma": 0.013, "ac": -90.0, "ah": 30.0,
                        "dir": "back", "amp": 0.0022},
    # the tendon ridge below the apex, narrow, with the condyle-base
    # loop carrying it down to the tuberosity
    "tendon_ridge":    {"dz": -0.021, "sigma": 0.012, "ac": -90.0, "ah": 15.0,
                        "dir": "front", "amp": 0.0028},
    # paratendon hollows: slight recession beside the tendon
    "paratendon_l":    {"dz": -0.021, "sigma": 0.012, "ac": -55.0, "ah": 16.0,
                        "dir": "back", "amp": 0.0016},
    "paratendon_m":    {"dz": -0.021, "sigma": 0.012, "ac": -125.0, "ah": 16.0,
                        "dir": "back", "amp": 0.0016},
    "tuberosity":      {"dz": -0.048, "sigma": 0.013, "ac": -90.0, "ah": 22.0,
                        "dir": "front", "amp": 0.0028},
    # femoral condyles: ML fullness across the hinge band
    "condyle_ml":      {"dz": -0.006, "sigma": 0.020, "ac": None, "ah": 40.0,
                        "dir": "ml", "amp": 0.0055},
    # posterior: full masses above and below a pre-creased fold line
    "post_upper_mass": {"dz": 0.020, "sigma": 0.015, "ac": 90.0, "ah": 42.0,
                        "dir": "back", "amp": 0.0038},
    "post_lower_mass": {"dz": -0.026, "sigma": 0.015, "ac": 90.0, "ah": 42.0,
                        "dir": "back", "amp": 0.0038},
    "crease_line":     {"dz": -0.002, "sigma": 0.008, "ac": 90.0, "ah": 34.0,
                        "dir": "front", "amp": 0.0030},  # inward pre-crease
}

# candidate lineup: one architecture, three intensities
CANDIDATES_V2 = {
    "subtle": 0.6,
    "balanced": 1.0,
    "pronounced": 1.4,
}


def displacement_v2(x: float, y: float, z: float, intensity: float,
                    side_sign: float) -> tuple[float, float, float]:
    kx, ky, kz = APPROVED_PIVOT_L
    roi = _roi_weight(z)
    if roi <= 0.0:
        return (0.0, 0.0, 0.0)
    angle = _angle_deg(x, y, kx, ky, side_sign)
    dx = dy = 0.0
    for lobe in LOBES_V2.values():
        gz = _bump((z - (kz + lobe["dz"])) / lobe["sigma"])
        if gz <= 0.0:
            continue
        if lobe["ac"] is None:
            w = max(_angle_window(angle, 0.0, lobe["ah"]),
                    _angle_window(angle, 180.0, lobe["ah"]))
        else:
            w = _angle_window(angle, lobe["ac"], lobe["ah"])
        if w <= 0.0:
            continue
        mag = intensity * lobe["amp"] * gz * w * roi
        d = lobe["dir"]
        if d == "front":
            dy -= mag
        elif d == "back":
            dy += mag
        elif d == "ml":
            outward = 1.0 if (x - kx) * side_sign >= 0.0 else -1.0
            dx += mag * outward * side_sign
    return (dx, dy, 0.0)


def refine_v2(base_r6: dict, partner: list[int], intensity: float) -> dict:
    """Apply anatomy-v2 to a copy of the r6 (loop-inserted) body.
    Same left-authored / partner-mirrored contract as v1."""
    verts = [list(v) for v in base_r6["verts"]]
    nd = base_data.ROUND_DECIMALS
    for i, (x, y, z) in enumerate(verts):
        if x < ROI_SIDE_MIN_ABS_X:
            continue
        if not (ROI_Z_MIN < z < ROI_Z_MAX):
            continue
        dx, dy, dz = displacement_v2(x, y, z, intensity, 1.0)
        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            continue
        p = partner[i]
        if p == i:  # pragma: no cover
            raise ValueError(f"unexpected centerline vertex {i} in knee ROI")
        nx = round(x + dx, nd)
        ny = round(y + dy, nd)
        nz = round(z + dz, nd)
        verts[i] = [nx, ny, nz]
        verts[p] = [round(-(x + dx), nd), ny, nz]
    refined = dict(base_r6)
    refined["verts"] = [list(v) for v in verts]
    return refined


def candidate_v2(base_r6: dict, partner: list[int], name: str) -> dict:
    if name not in CANDIDATES_V2:
        raise ValueError(f"unknown v2 knee candidate {name!r}")
    return refine_v2(base_r6, partner, CANDIDATES_V2[name])


def roi_report(base_r4: dict, refined: dict) -> dict:
    """Byte-level change report: which vertices moved, max deltas,
    seam smoothness (max displacement difference between edge-adjacent
    moved vertices is checked by the tests via adjacency)."""
    moved = []
    max_d = 0.0
    for i, (a, b) in enumerate(zip(base_r4["verts"], refined["verts"])):
        if a != b:
            d = max(abs(a[k] - b[k]) for k in range(3))
            moved.append(i)
            if d > max_d:
                max_d = d
    return {"moved_count": len(moved), "moved": moved,
            "max_delta_mm": round(max_d * 1000, 2)}
