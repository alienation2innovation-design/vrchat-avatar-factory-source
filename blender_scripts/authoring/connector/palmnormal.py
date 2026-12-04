"""The PALM-NORMAL roll reference: one instrument for the body's own hand
and for the replacement part.

PROPOSED for blender_scripts/authoring/connector/ (lane L1, iteration 3;
namespace copy under builds/_lead/p1-rollref/ until the Lead moves it).
Pure numpy: importable by the extractor, the assembler and a bare
pytest, with no Blender in it.

WHY THIS REPLACES Hand -> ThumbProximal. The tracked extractor records
the body's roll reference as the Hand head -> ThumbProximal head vector
perpendicular to the cut. On this body that vector is a SHARED offset
of the Hand head below/behind the whole metacarpal row (MiddleProximal
projects to within 0.7 deg of it), and the body hand carries no thumb
along that bone at all. Matching hand4-a's real structural thumb to it
rolled the palm from DOWN to FORWARD-AND-30-DEG-DOWN (+63.04 deg right,
-54.45 deg left; builds/_lead/p1-roll/ROLL-MEASUREMENT.json). The
reference that reproduces the established appearance is the body
hand's OWN palm normal, and the same instrument on the part is what it
is matched to.

THE INSTRUMENT (iteration 2's primary, unchanged):
  palm normal = minor principal axis of EVERY vertex of the hand distal
  of the Hand bone head (station > 46 mm past the canonical seam),
  signed PALMAR by claw curl. Alternatives (palm-slab PCA, finger-row
  normal, dorsum plane) are measured beside it and their spread is the
  BAND -- stated, never hidden.

SIGN ELECTION -- claw curl. Each finger lobe beyond the finger split
(a mesh-connected component of the vertices distal of the finger-split
station) has a TIP: its farthest-station vertex, which on this
character is a claw. The mean of the tips lies on the palmar side of
the knuckle row (the centroids of the contours at the finger-split
station) along the palm normal: claws curl toward the palm. This is
iteration 2's `finger_row.fingertip_curl_along_normal_mm`, which read
+21.8 mm on the body's right hand and +9.86 mm on hand4-a; it needs
>= 2 lobes and RAISES otherwise. One independent check is recorded
beside it -- the thumb-split lobe's side of the knuckle row; a check
below CHECK_FLOOR_MM is UNINFORMATIVE, an informative disagreement
RAISES. The election RAISES when the curl is below CURL_FLOOR_MM.

WHAT WAS TRIED FIRST AND REFUSED BY THE DATA: the mean of every vertex
in the distal 10 % of the station range against the knuckle row. On
hand4-a that band is the distal phalanges, which EXTEND dorsally
(+6.5 mm) while only the claw tips hook palmar (-9.8 mm along the same
normal); the instrument disputed its own sign and the assembler
refused (builds/_lead/p1-rollref/assembly/right/assemble.log, pass 1).
A band mean is not a claw-curl instrument. Nothing here borrows,
mirrors or falls back.

CHIRALITY. Aligning the part's palm normal to the body's fixes the roll
but not the handedness: a mirrored hand aligned this way has its thumb
reflected across the (axis, palm-normal) plane. The thumb direction --
the same first-two-contour split on both hands -- is therefore kept as
a CHECK: both thumbs must lie on the same side of the palm plane's
radial axis, with a margin that exceeds the measurement band. It is not
the roll reference any more.
"""
from __future__ import annotations

import math

import numpy as np

SWEEP_STATIONS = 240
NOISE_FRACTION = 0.02
HAND_HEAD_STATION_M = 0.046
TIP_BAND_FRACTION = 0.10      # distal 10 % of the station range (reported only)
MIN_TIP_LOBES = 2             # finger lobes needed to elect a sign
CURL_FLOOR_MM = 3.0           # below this the claw curl elects no sign
CHECK_FLOOR_MM = 3.0          # below this a check is uninformative
DORSUM_FACING_DEG = 40.0
DORSUM_CONVERGED_DEG = 2.0    # the iterated plane must settle to this
DORSUM_ITERATIONS = 3

INSTRUMENT = ("minor principal axis of every vertex distal of the Hand "
              "bone head (station > 46 mm past the canonical seam), "
              "signed palmar by claw curl; alternatives: palm-slab PCA, "
              "finger-row normal, dorsum plane; band = their spread")


class PalmNormalRaise(ValueError):
    """The instrument cannot deliver a measurement. Never a fallback."""


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise PalmNormalRaise("cannot normalise a zero vector")
    return v / n


def wrap_deg(a):
    a = float(a)
    while a <= -180.0:
        a += 360.0
    while a > 180.0:
        a -= 360.0
    return a


def perp(d, axis):
    d = np.asarray(d, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    return unit(d - axis * float(d @ axis))


def uv_angle_deg(d, axis, u, v):
    """Angle of `d` in the (u, v) plane after projecting out `axis`."""
    d = np.asarray(d, dtype=np.float64)
    d = d - np.asarray(axis) * float(d @ np.asarray(axis))
    return math.degrees(math.atan2(float(d @ np.asarray(v)),
                                   float(d @ np.asarray(u))))


def acos_deg(x):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(x)))))


# ---------------------------------------------------------------- contours
def contours_at(points, triangles, plane_point, plane_normal):
    """Closed polylines where the plane cuts the triangle soup.

    Same code as builds/_lead/p1-retopo/p1_production_candidates.py and
    builds/_lead/p1-roll/p1_roll_measure.py.
    """
    signed = (points - plane_point) @ plane_normal
    st = signed[triangles]
    positive = st > 0.0
    count = positive.sum(axis=1)
    crossed = np.nonzero((count == 1) | (count == 2))[0]
    if not len(crossed):
        return []
    parent = {}

    def find(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    segs = []
    for index in crossed:
        tri = triangles[index]
        keys = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if positive[index, i] != positive[index, j]:
                a, b = int(tri[i]), int(tri[j])
                key = (a, b) if a < b else (b, a)
                parent.setdefault(key, key)
                keys.append(key)
        if len(keys) == 2:
            ra, rb = find(keys[0]), find(keys[1])
            if ra != rb:
                parent[ra] = rb
            segs.append((keys[0], keys[1]))

    def cut(key):
        a, b = key
        sa, sb = signed[a], signed[b]
        d = sb - sa
        t = -sa / d if abs(d) > 1e-30 else 0.5
        return points[a] + (points[b] - points[a]) * t

    groups = {}
    for ka, kb in segs:
        groups.setdefault(find(ka), []).append((ka, kb))
    out = []
    for keys in groups.values():
        pa = np.array([cut(k[0]) for k in keys])
        pb = np.array([cut(k[1]) for k in keys])
        pts = np.vstack([pa, pb])
        span = pts.max(axis=0) - pts.min(axis=0)
        out.append({"perimeter": float(np.linalg.norm(pa - pb, axis=1).sum()),
                    "centroid": pts.mean(axis=0),
                    "diagonal": float(np.linalg.norm(span))})
    out.sort(key=lambda r: r["perimeter"], reverse=True)
    return out


def components(sel, edges, n):
    inside = np.zeros(n, dtype=bool)
    inside[sel] = True
    keep = edges[inside[edges[:, 0]] & inside[edges[:, 1]]]
    parent = np.arange(n)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in keep:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for v in sel:
        groups.setdefault(find(int(v)), []).append(int(v))
    out = [np.array(g) for g in groups.values()]
    out.sort(key=len, reverse=True)
    return out


# ---------------------------------------------------------------- pca
def minor_axis(points):
    """(unit minor axis, singular values / sqrt(n), flatness s2/s1)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 4:
        raise PalmNormalRaise("fewer than 4 points for a plane fit")
    c = pts.mean(axis=0)
    _u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    if s[1] <= 0.0:
        raise PalmNormalRaise("degenerate point set: no second axis")
    return unit(vt[2]), (s / math.sqrt(len(pts))), float(s[2] / s[1]), c


def elect_sign(n_unsigned, curl_mm, floor_mm=CURL_FLOOR_MM):
    """Sign `n_unsigned` so the claw curl is positive (palmar).

    `curl_mm` is (tip_mean - knuckle) . n_unsigned in millimetres. Below
    the floor there is no election: RAISE, never a default.
    """
    if not math.isfinite(curl_mm):
        raise PalmNormalRaise("claw curl is not finite")
    if abs(curl_mm) < floor_mm:
        raise PalmNormalRaise(
            "claw curl %.3f mm is below the %.1f mm floor: the tips do not "
            "lie clearly on either side of the knuckle row, so no palmar "
            "sign can be elected" % (curl_mm, floor_mm))
    n = np.asarray(n_unsigned, dtype=np.float64)
    return n if curl_mm > 0.0 else -n


def check_sign(elected_curl_mm, checks, floor_mm=CHECK_FLOOR_MM):
    """Independent checks: informative ones must agree with the election.

    `checks` maps name -> signed millimetres ALONG THE ELECTED normal
    (positive = palmar) or None (not measured). Returns the verdict per
    check; RAISES on an informative disagreement.
    """
    out = {}
    for name, value in checks.items():
        if value is None or not math.isfinite(value):
            out[name] = {"value_mm": None, "verdict": "NOT_MEASURED"}
            continue
        if abs(value) < floor_mm:
            out[name] = {"value_mm": float(value),
                         "verdict": "UNINFORMATIVE_BELOW_FLOOR"}
            continue
        agrees = (value > 0.0) == (elected_curl_mm > 0.0)
        out[name] = {"value_mm": float(value),
                     "verdict": "AGREES" if agrees else "DISAGREES"}
    bad = [k for k, v in out.items() if v["verdict"] == "DISAGREES"]
    if bad:
        raise PalmNormalRaise(
            "the palmar sign elected by claw curl (%.3f mm) is disputed "
            "by %s: %s. A sign the instruments dispute is not a "
            "measurement." % (elected_curl_mm, bad,
                              {k: out[k]["value_mm"] for k in bad}))
    return out


def band_deg(primary_uv_deg, alternatives_uv_deg):
    """Spread of the alternative instruments about the primary, degrees.

    `alternatives_uv_deg`: name -> angle or None. The band is the
    LARGEST absolute wrapped difference; with no alternative measured
    the band is NOT_MEASURED (None), which callers must treat as a
    refusal, not as zero.
    """
    diffs = [abs(wrap_deg(a - primary_uv_deg))
             for a in alternatives_uv_deg.values() if a is not None]
    return max(diffs) if diffs else None


# ---------------------------------------------------------------- measure
def measure_palm_normal(points, triangles, edges, origin, axis, u, v,
                        station_lo_m=HAND_HEAD_STATION_M, normals=None,
                        stations=SWEEP_STATIONS, unit_to_m=1.0,
                        lobe_groups=None):
    """The whole record for one hand. Every direction is WORLD space.

    points/triangles/edges: the mesh that carries the hand (the whole
    body before the cut, or the part after its own weld); only the
    vertices with station > station_lo_m along `axis` from `origin`
    are the hand. `unit_to_m` converts the mesh's units to metres so
    the millimetre floors mean millimetres on a part that is still in
    generator units (hand4-a: 0.145493 m per unit). Raises
    PalmNormalRaise instead of guessing.

    `lobe_groups` OPTIONALLY supplies the digit lobes as explicit vertex
    index arrays instead of letting mesh connectivity find them. It
    exists because connectivity is a property of the TESSELLATION, not
    of the anatomy: on the 1.9-million-face generated master the four
    digits separate into components beyond the finger split, and on the
    2,650-triangle retopologised hand of the same character they do not
    -- one 1,544-vertex lobe, because the coarse web still joins them.
    The digits are no less real at either density. A caller that already
    knows which vertices belong to which digit -- a rigged body knows,
    from its own finger weights -- may say so, and the record then
    states `lobe_source` so no reader has to infer which it was.

    It changes WHICH VERTICES ARE GROUPED, never where they are: the
    tips are still the maximum-station vertex of each lobe, the sign is
    still elected from the claw curl, and every refusal still applies.

    PASS A HAND, NOT A BODY, WHENEVER THE ARM HANGS. Everything here --
    the selection, and every `contours_at` sweep -- treats "the hand" as
    the vertices beyond `station_lo_m` along `axis`. That is an INFINITE
    HALF-SPACE, not a region, and it is only the hand while nothing else
    lies beyond the wrist plane. On the A2 chain-repair body the forearm
    axis was horizontal (normal z = 0.0 exactly) and the plane cleared
    the torso, so the assumption held silently. It does not hold on a
    body whose arms HANG. Measured on 0.4.0-pc-face, axis
    (0.634, -0.178, -0.752): the half-space ran 46 mm to 565 mm and
    swept in the LEGS. The two-contour station the sweep called the
    thumb split at 272 mm was two legs; the three-contour station it
    called the finger split at 287 mm was below the feet; and the
    digits, which live between 128 mm and 208 mm, sat entirely proximal
    of both. Restricting the SELECTION alone does not repair it, because
    the contour sweep still cuts every triangle it is given: at the
    wrist the plane crosses the torso, the far arm and both legs, and
    the count never falls to the 1 or 2 the thumb split needs.

    So hand the instrument the hand -- the mesh-connected component the
    hand bone sits in, reindexed -- which is the "part after its own
    weld" case in the paragraph above, and the case it was built for.
    """
    mm = float(unit_to_m) * 1000.0
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    edges = np.asarray(edges, dtype=np.int64)
    origin = np.asarray(origin, dtype=np.float64)
    axis = unit(axis)
    u = unit(u)
    v = unit(v)

    def ang(d):
        return uv_angle_deg(d, axis, u, v)

    station = (points - origin) @ axis
    sel = np.nonzero(station > station_lo_m + 1e-6)[0]
    if len(sel) < 50:
        raise PalmNormalRaise("only %d vertices distal of the station; "
                              "no hand to measure" % len(sel))
    hand = points[sel]
    extent = float(np.max(hand.max(axis=0) - hand.min(axis=0)))
    noise = extent * NOISE_FRACTION
    s_lo = float(station_lo_m)
    s_hi = float(station[sel].max())

    sweep = []
    for k in range(stations):
        s = s_lo + (s_hi - s_lo) * (k + 0.5) / stations
        cs = [c for c in contours_at(points, triangles, origin + axis * s,
                                     axis) if c["diagonal"] > noise]
        sweep.append({"s_m": s, "contours": len(cs), "rows": cs})

    two = next((r for r in sweep if r["contours"] == 2), None)
    if two is None:
        raise PalmNormalRaise("no two-contour station: the thumb split is "
                              "not found")
    big, small = two["rows"][0], two["rows"][1]
    thumb_dir = perp(np.asarray(small["centroid"]) - np.asarray(big["centroid"]),
                     axis)
    many = next((r for r in sweep if r["s_m"] > two["s_m"]
                 and r["contours"] >= 3), None)
    if many is None:
        raise PalmNormalRaise("no >=3-contour station past the thumb split: "
                              "the finger split is not found")
    knuckle = np.mean([np.asarray(r["centroid"]) for r in many["rows"]],
                      axis=0)

    # --- primary: whole-hand PCA ------------------------------------
    n_all, sv_all, flat_all, c_all = minor_axis(hand)

    # finger lobes beyond the finger split, and their tips (the claws)
    beyond = sel[station[sel] > many["s_m"] + 1e-6]
    if lobe_groups is None:
        lobe_source = "mesh_connectivity"
        lobes = components(beyond, edges, len(points)) if len(beyond) else []
        floor = max(20, int(0.01 * len(beyond)))
        big_lobes = [l for l in lobes if len(l) >= floor]
    else:
        # Supplied lobes are intersected with the same distal band the
        # connectivity path uses, so both routes elect the sign from
        # vertices beyond the finger split and nothing else.
        lobe_source = "caller_supplied"
        band = set(int(i) for i in beyond)
        lobes = []
        for group in lobe_groups:
            keep = np.asarray([int(i) for i in np.asarray(group).ravel()
                               if int(i) in band], dtype=np.int64)
            if len(keep):
                lobes.append(keep)
        floor = 4
        big_lobes = [l for l in lobes if len(l) >= floor]
    if len(big_lobes) < MIN_TIP_LOBES:
        raise PalmNormalRaise(
            "%d finger lobes beyond the finger split (sizes %s, source %s, "
            "floor %d); at least %d are needed to elect a palmar sign from "
            "the claw tips"
            % (len(big_lobes), [len(l) for l in lobes[:8]], lobe_source,
               floor, MIN_TIP_LOBES))
    tips = np.asarray([points[l[int(np.argmax(station[l]))]]
                       for l in big_lobes])
    curl_raw = float((tips.mean(axis=0) - knuckle) @ n_all) * mm
    n_signed = elect_sign(n_all, curl_raw)
    curl = abs(curl_raw)
    # checks along the ELECTED normal
    thumb_side = float((np.asarray(small["centroid"]) - knuckle) @ n_signed) * mm
    # reported, NOT a check (see the module docstring): the distal-band
    # mean reads the phalanges' extension, not the claws' curl
    tip_band = sel[station[sel] > s_hi - (s_hi - s_lo) * TIP_BAND_FRACTION]
    tip_band_offset = float((points[tip_band].mean(axis=0) - knuckle)
                            @ n_signed) * mm

    # --- alternatives ------------------------------------------------
    alternatives = {}
    detail = {}
    slab = sel[station[sel] <= many["s_m"]]
    n_slab, sv_slab, flat_slab, c_slab = minor_axis(points[slab])
    if float(n_slab @ n_signed) < 0.0:
        n_slab = -n_slab
    alternatives["pca_palm_slab"] = ang(n_slab)
    detail["pca_palm_slab"] = {
        "vertices": int(len(slab)),
        "slab_station_range_mm": [s_lo * mm, many["s_m"] * mm],
        "flatness_ratio_s2_over_s1": flat_slab,
        "axis_component": float(n_slab @ axis)}

    row_curl = None
    if len(big_lobes) >= 3:
        T = np.column_stack([(tips - origin) @ u, (tips - origin) @ v])
        Tc = T - T.mean(axis=0)
        _u2, s2, vt2 = np.linalg.svd(Tc, full_matrices=False)
        row_world = u * vt2[0][0] + v * vt2[0][1]
        n_row = unit(np.cross(axis, row_world))
        if float(n_row @ n_signed) < 0.0:
            n_row = -n_row
        row_curl = float((tips.mean(axis=0) - knuckle) @ n_row) * mm
        alternatives["finger_row"] = ang(n_row)
        detail["finger_row"] = {"lobes": int(len(big_lobes)),
                                "row_fit_residual_mm":
                                    float(s2[1] / math.sqrt(len(tips))) * mm
                                    if len(s2) > 1 else None,
                                "tip_curl_along_row_normal_mm": row_curl}
    else:
        alternatives["finger_row"] = None
        detail["finger_row"] = {"NOT_MEASURED": "%d finger lobes beyond "
                                                "the finger split, fewer "
                                                "than 3" % len(big_lobes)}

    if normals is not None:
        normals = np.asarray(normals, dtype=np.float64)
        slab_pts = points[slab]
        e2 = np.linalg.svd(slab_pts - c_slab, full_matrices=False)[2][1]
        across = (slab_pts - c_slab) @ e2
        half = float(np.percentile(np.abs(across), 90))
        n_d = -n_signed
        why_not = None
        iters = []
        for _it in range(DORSUM_ITERATIONS):
            facing = normals[slab] @ n_d > math.cos(math.radians(DORSUM_FACING_DEG))
            central = np.abs(across) < 0.6 * half
            keep = slab[facing & central]
            if len(keep) < 20:
                why_not = "fewer than 20 dorsal-facing central vertices"
                break
            n_new, sv3, _f, _c = minor_axis(points[keep])
            if float(n_new @ n_d) < 0.0:
                n_new = -n_new
            iters.append({"vertices": int(len(keep)),
                          "plane_rms_mm": float(sv3[2]) * mm,
                          "change_deg": acos_deg(n_new @ n_d)})
            n_d = n_new
        # A FIT THAT IS STILL MOVING IS NOT A MEASUREMENT. On the coarse
        # body hand (right) the iterated plane went 42 -> 16 -> 14 deg at
        # 11.5 mm RMS and, taken as an alternative, put 30 deg into the
        # band; iteration 2's copy of this instrument RAISED on that hand.
        # The plane must settle to DORSUM_CONVERGED_DEG or it is
        # NOT_MEASURED, and the band says so instead of absorbing it.
        if why_not is None and (not iters or iters[-1]["change_deg"]
                                > DORSUM_CONVERGED_DEG):
            why_not = ("did not converge: last change %.2f deg > %.1f deg "
                       "over %d iterations" % (iters[-1]["change_deg"] if iters
                                               else float("nan"),
                                               DORSUM_CONVERGED_DEG,
                                               len(iters)))
        if why_not is None:
            alternatives["dorsum_plane"] = ang(-n_d)
            detail["dorsum_plane"] = {"iterations": iters}
        else:
            alternatives["dorsum_plane"] = None
            detail["dorsum_plane"] = {"NOT_MEASURED": why_not,
                                      "iterations": iters}
    else:
        alternatives["dorsum_plane"] = None
        detail["dorsum_plane"] = {"NOT_MEASURED": "no vertex normals given"}

    primary_uv = ang(n_signed)
    band = band_deg(primary_uv, alternatives)
    if band is None:
        raise PalmNormalRaise("no alternative instrument could be measured: "
                              "the band is unknown, not zero")
    # every check is measured ALONG THE ELECTED normal, as is the curl
    # itself (+curl by construction), so agreement means "positive".
    checks = check_sign(curl, {"thumb_split_side_mm": thumb_side})
    n_perp = perp(n_signed, axis)
    return {
        "instrument": INSTRUMENT,
        "vertices": int(len(sel)),
        "station_from_m": s_lo * float(unit_to_m),
        "unit_to_m": float(unit_to_m),
        "station_range_mm": [s_lo * mm, s_hi * mm],
        "direction_world": [float(c) for c in n_perp],
        "direction_local_uv": [float(n_perp @ u), float(n_perp @ v)],
        "uv_angle_deg": primary_uv,
        "raw_minor_axis_world": [float(c) for c in n_signed],
        "axis_component": float(n_signed @ axis),
        "flatness_ratio_s2_over_s1": flat_all,
        "singular_values_mm": [float(x) * mm for x in sv_all],
        "sign": {
            "rule": ("palmar = the side of the knuckle row (finger-split "
                     "contour centroids) that the finger-lobe TIPS (the "
                     "farthest-station vertex of each mesh-connected lobe "
                     "beyond the finger split, i.e. the claws) lie on: "
                     "claws curl toward the palm"),
            "claw_curl_mm": curl,
            "curl_floor_mm": CURL_FLOOR_MM,
            "tip_lobes": int(len(big_lobes)),
            "tip_lobe_sizes": [int(len(l)) for l in big_lobes],
            "lobe_source": lobe_source,
            "lobe_size_floor": int(floor),
            "checks": checks,
            "check_floor_mm": CHECK_FLOOR_MM,
            "distal_band_offset_mm_not_a_check": tip_band_offset,
            "distal_band_vertices": int(len(tip_band)),
        },
        "band_deg": band,
        "alternatives_uv_angle_deg": alternatives,
        "alternatives_detail": detail,
        "thumb_split": {
            "rule": ("first station distal of the Hand head opening TWO "
                     "contours; direction = small centroid - big centroid "
                     "perpendicular to the axis (the partaxis.py rule)"),
            "direction_world": [float(c) for c in thumb_dir],
            "direction_local_uv": [float(thumb_dir @ u), float(thumb_dir @ v)],
            "uv_angle_deg": ang(thumb_dir),
            "station_mm": two["s_m"] * mm,
            "separated_perimeter_ratio": small["perimeter"] / big["perimeter"],
        },
        "finger_split": {"station_mm": many["s_m"] * mm,
                         "contours": many["contours"]},
        "noise_contour_diagonal_mm": noise * mm,
        "sweep_stations": stations,
    }


# ---------------------------------------------------------------- connector
PALM_NORMAL_KEYS = ("instrument", "vertices", "station_from_m",
                    "direction_world", "direction_local_uv", "uv_angle_deg",
                    "axis_component", "flatness_ratio_s2_over_s1", "sign",
                    "band_deg", "alternatives_uv_angle_deg", "thumb_split")


def connector_field(record):
    """The part of the record the connector carries (schema `palm_normal`)."""
    out = {k: record[k] for k in PALM_NORMAL_KEYS}
    out["sign"] = {"rule": record["sign"]["rule"],
                   "claw_curl_mm": record["sign"]["claw_curl_mm"],
                   "checks": {k: v["verdict"]
                              for k, v in record["sign"]["checks"].items()}}
    out["thumb_split"] = {k: record["thumb_split"][k] for k in
                          ("direction_world", "direction_local_uv",
                           "uv_angle_deg", "station_mm")}
    return out


# ---------------------------------------------------------------- alignment
def orthonormal_frame(primary, secondary):
    e1 = unit(primary)
    e2 = np.asarray(secondary, dtype=np.float64)
    e2 = e2 - e1 * float(np.dot(e2, e1))
    e2 = unit(e2)
    return np.column_stack([e1, e2, np.cross(e1, e2)])


def alignment_rotation(part_axis, part_palm, body_axis, body_palm):
    """The proper rotation taking (part axis, part palm normal) onto the
    body's pair. Fully determined by two vector pairs; det = +1."""
    rot = orthonormal_frame(body_axis, body_palm) @ orthonormal_frame(
        part_axis, part_palm).T
    det = float(np.linalg.det(rot))
    if abs(det - 1.0) > 1e-6:
        raise PalmNormalRaise("the alignment is not a proper rotation "
                              "(det %.9f)" % det)
    return rot


def roll_residual_deg(placed_palm, body_palm, axis, u, v):
    """Signed angle (deg, right-handed about `axis`) from the body's palm
    normal to the placed part's, in the (u, v) plane."""
    return wrap_deg(uv_angle_deg(placed_palm, axis, u, v)
                    - uv_angle_deg(body_palm, axis, u, v))


def chirality_check(thumb_body, thumb_part_placed, palm_body, axis,
                    band):
    """The thumb as a CHIRALITY check on a palm-normal roll solution.

    radial = axis x palm_normal spans the palm plane across the hand.
    A mirrored part aligned by its palm normal has its thumb reflected
    across the (axis, palm) plane, i.e. its radial component changes
    sign. Both thumbs must lie on the SAME side, and each must sit far
    enough from the mirror plane that the band cannot flip the answer:
    a thumb within `band` of the palm normal decides nothing. RAISES
    on a disagreement or an undecidable margin.
    """
    axis = unit(axis)
    palm = perp(palm_body, axis)
    radial = unit(np.cross(axis, palm))
    tb = perp(thumb_body, axis)
    tp = perp(thumb_part_placed, axis)
    if band is None or not math.isfinite(band):
        raise PalmNormalRaise("chirality cannot be checked against an "
                              "unknown band")
    # angle of each thumb from the mirror (axis, palm) plane, in degrees
    off_body = math.degrees(math.asin(max(-1.0, min(1.0, float(tb @ radial)))))
    off_part = math.degrees(math.asin(max(-1.0, min(1.0, float(tp @ radial)))))
    same_side = (off_body > 0.0) == (off_part > 0.0)
    margin = min(abs(off_body), abs(off_part)) - float(band)
    disagreement = acos_deg(tb @ tp)
    out = {
        "rule": ("both thumbs on the same side of the (axis, palm-normal) "
                 "plane, each farther from it than the band"),
        "radial_world": [float(c) for c in radial],
        "body_thumb_off_plane_deg": off_body,
        "part_thumb_off_plane_deg": off_part,
        "same_side": bool(same_side),
        "band_deg": float(band),
        "margin_deg": margin,
        "thumb_disagreement_deg": disagreement,
        "thumb_disagreement_within_band": bool(disagreement <= band),
    }
    if not same_side:
        raise PalmNormalRaise(
            "CHIRALITY: the body's thumb lies %.2f deg off the palm plane "
            "and the placed part's %.2f deg on the OTHER side -- the part "
            "is the wrong hand, or mirrored" % (off_body, off_part))
    if margin <= 0.0:
        raise PalmNormalRaise(
            "CHIRALITY undecidable: a thumb sits %.2f deg from the palm "
            "plane, inside the %.2f deg band" % (min(abs(off_body),
                                                    abs(off_part)), band))
    return out
