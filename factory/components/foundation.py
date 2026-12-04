"""Derive the shared foundation from a raw measurement receipt.

The Blender probe (`blender_scripts/authoring/lord_z/foundation_probe.py`)
emits cross-sections and vertex-group extents in the sources' own
frames. THIS module turns them into the foundation document: stations,
planes, frames, perimeters, protected bands, scale, chirality, cameras
and budgets -- on the host, deterministically, so the derivation is
testable on a synthetic figure whose stations are known.

EVERY DERIVED VALUE NAMES ITS METHOD AND CONFIDENCE, and a station the
slices do not support is the literal "UNMEASURED". A T-posed source
whose arms never leave the torso contour has no horizontal shoulder,
elbow or wrist station and this module says so rather than inventing
one; the component that owns that seam derives it at construction time
in its own frame.

WHAT IS A DECISION HERE, NOT A MEASUREMENT: the target stature (the
approved concept sheet's ~2.1 m, subject to VRChat usability), the PC
budgets (VRChat's "Good" rank), the protected band width and the
review camera layout. Each is recorded with its reason.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from factory.components import catalog
from factory.motion.contracts import ContractError

REPO_ROOT = Path(__file__).resolve().parents[2]

RECEIPT_SCHEMA = "af-lord-z-foundation-measurement/1"

#: Approved concept stature (briefs/lord-z.md, from the sheet's scale
#: panel). A decision, recorded as one.
TARGET_STATURE_M = 2.1

#: VRChat PC performance rank "Good" ceilings. A decision: the PC master
#: keeps fidelity for later Quest derivation without exceeding Good.
PC_BUDGETS = {"triangles": 70000, "materials": 4, "texture_memory_mb": 75,
              "bones": 150, "blendshapes": 120}

#: Half-width of the frozen neighbour band on each side of a seam.
PROTECTED_BAND_M = 0.025

UNMEASURED = "UNMEASURED"


class FoundationError(ContractError):
    """A receipt this derivation refuses."""


# --- slice helpers ----------------------------------------------------------------

def _rows(slices: dict) -> list[dict]:
    return list(slices.get("rows") or [])


def _central(row: dict, cx: float):
    """The component straddling the body's centre line; the largest of
    them when several do. Falls back to the nearest centroid."""
    comps = row["components"]
    if not comps:
        return None
    straddling = [c for c in comps if c["min"][0] <= cx <= c["max"][0]]
    if straddling:
        return max(straddling, key=lambda c: c["count"])
    return min(comps, key=lambda c: abs(c["centroid"][0] - cx))


def _width(comp) -> float:
    return float(max(comp["extent"][0], comp["extent"][1])) if comp else 0.0


def _laterals(row: dict, central, cx: float, side: int) -> list:
    """Components clearly beside the central one on `side` (+1/-1)."""
    if central is None:
        return []
    half = central["extent"][0] / 2.0
    out = []
    for c in row["components"]:
        if c is central:
            continue
        dx = (c["centroid"][0] - cx) * side
        if dx > half * 0.6 and (c["min"][0] > central["max"][0] - 1e-9
                                if side > 0 else
                                c["max"][0] < central["min"][0] + 1e-9):
            out.append(c)
    return out


def _behind(row: dict, central, side_comps: list) -> list:
    """Components behind the central one (+Y is the character's back
    in the Blender frame with -Y forward)."""
    if central is None:
        return []
    out = []
    for c in row["components"]:
        if c is central or any(c is s for s in side_comps):
            continue
        if c["min"][1] > central["max"][1] - 1e-9:
            out.append(c)
    return out


def _station(z, method, confidence, **extra) -> dict:
    row = {"z_m": z, "method": method, "confidence": confidence}
    row.update(extra)
    return row


def _unmeasured_station(method: str, why: str) -> dict:
    return {"z_m": UNMEASURED, "method": method, "confidence": UNMEASURED,
            "why": why}


def _frame_at(origin, normal, x_hint) -> dict:
    n = np.array(normal, dtype=float)
    n /= np.linalg.norm(n)
    x = np.array(x_hint, dtype=float)
    x -= n * float(x @ n)
    if np.linalg.norm(x) < 1e-9:
        x = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        x -= n * float(x @ n)
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    return {"origin_m": [float(v) for v in origin],
            "x": [float(v) for v in x], "y": [float(v) for v in y],
            "z": [float(v) for v in n]}


def _perimeter_from_width(comp) -> float:
    """An ellipse-perimeter estimate from a component's XY extent."""
    a = comp["extent"][0] / 2.0
    b = comp["extent"][1] / 2.0
    h = ((a - b) ** 2) / ((a + b) ** 2) if (a + b) > 0 else 0.0
    return float(math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h))))


# --- the body derivation ---------------------------------------------------------

def _derive_body(slices: dict, whole: dict) -> dict:
    rows = _rows(slices)
    if len(rows) < 20:
        raise FoundationError("the full-body slice set is too small to derive")
    zmin, span = float(slices["min"]), float(slices["span"])
    cx = float(whole["centroid"][0])
    out: dict = {"stations": {}, "notes": []}

    def z_of(t):
        return zmin + t * span

    # --- head first, then the neck below it --------------------------
    #
    # The ears reach the top of the box as two narrow contours, so "the
    # narrowest thing near the top" is an ear. The skull is the WIDEST
    # single contour straddling the centre line in the upper band; the
    # neck is the narrowest such contour below it.
    def straddling(r):
        comps = [c for c in r["components"]
                 if c["min"][0] <= cx <= c["max"][0]]
        return max(comps, key=lambda c: c["count"]) if comps else None

    upper = [(r, straddling(r)) for r in rows if 0.60 <= r["t"] <= 0.99]
    upper = [(r, c) for r, c in upper if c is not None]
    # walk DOWN from the top: the skull is the running-max contour at the
    # moment the width first falls below 75% of it (the neck side); the
    # shoulders below are wider still, which is why "widest in the band"
    # would pick them and why the walk stops at the first drop
    head = None
    running = None
    for r, c in sorted(upper, key=lambda p: -p[0]["t"]):
        w = _width(c)
        if running is None or w > _width(running[1]):
            running = (r, c)
        elif w < 0.75 * _width(running[1]):
            head = running
            break
    widths = []
    if head is not None:
        head_t, head_w = head[0]["t"], _width(head[1])
        widths = [(_width(c), r) for r, c in upper
                  if head_t - 0.20 <= r["t"] < head_t]
        out["head"] = {"t": head_t, "width_m": head_w,
                       "centroid": head[1]["centroid"]}
    if widths:
        w_neck, neck_row = min(widths, key=lambda p: p[0])
        neck_t = neck_row["t"]
        confidence = "HIGH" if w_neck < 0.75 * head_w else "LOW"
        widths = [(w, r) for w, r in widths] + [(head_w, head[0])]
        # top of the neck band: first row above the minimum whose width
        # exceeds 1.3x the neck width
        head_neck_t = next((r["t"] for w, r in widths
                            if r["t"] > neck_t and w > 1.3 * w_neck), None)
        # base of the neck: first row below the minimum whose width
        # exceeds 1.6x the neck width (the shoulder flare)
        below = [(w, r) for w, r in widths if r["t"] < neck_t]
        below.sort(key=lambda p: -p[1]["t"])
        neck_torso_t = next((r["t"] for w, r in below if w > 1.6 * w_neck), None)
        neck_c = straddling(neck_row)
        out["neck"] = {"t": neck_t, "width_m": w_neck, "confidence": confidence,
                       "centroid": neck_c["centroid"], "head_t": head_t,
                       "head_width_m": head_w}
        out["stations"]["head-neck"] = (
            _station(z_of(head_neck_t), "top of the narrow neck band "
                     "(width > 1.3x neck minimum)", confidence,
                     t=head_neck_t, width_m=w_neck)
            if head_neck_t is not None else
            _unmeasured_station("neck band", "no widening above the neck"))
        out["stations"]["neck-torso"] = (
            _station(z_of(neck_torso_t), "base of the neck: first row below "
                     "the minimum wider than 1.6x it", confidence,
                     t=neck_torso_t, width_m=w_neck)
            if neck_torso_t is not None else
            _unmeasured_station("neck band", "no shoulder flare below the neck"))
    else:
        out["stations"]["head-neck"] = _unmeasured_station(
            "head-first neck search", "no single contour straddles the "
            "centre line in the upper band")
        out["stations"]["neck-torso"] = _unmeasured_station(
            "head-first neck search", "no single contour straddles the "
            "centre line in the upper band")

    # --- legs first: two components merging into the pelvis -----------
    crotch_t = _derive_legs(rows, cx, z_of, out)

    # --- arms: lateral components between the crotch and the neck ------
    arm_floor = crotch_t if crotch_t is not None else 0.35
    for side, name in ((+1, "left"), (-1, "right")):
        track = []
        for r in rows:
            if not (arm_floor < r["t"] < 0.80):
                continue
            c = _central(r, cx)
            lat = _laterals(r, c, cx, side)
            if lat:
                best = max(lat, key=lambda k: k["count"])
                track.append((r["t"], best))
        if not track:
            for stem in ("shoulder", "elbow", "wrist"):
                out["stations"][f"{stem}-{name}"] = _unmeasured_station(
                    "lateral contour tracking",
                    f"no {name} arm contour leaves the torso in any horizontal "
                    f"slice (T-pose or fused); the owning component derives "
                    f"this seam in its own frame")
            continue
        track.sort(key=lambda p: -p[0])
        top_t = track[0][0]
        bottom_t = track[-1][0]
        arm_span = top_t - bottom_t
        top_c = track[0][1]
        out["stations"][f"shoulder-{name}"] = _station(
            z_of(top_t), "highest slice where a separate arm contour exists "
            "-- the armpit/drape separation, NOT the deltoid seam; the "
            "neck-shoulders component authors the seam above it",
            "LOW", t=top_t,
            centroid=[top_c["centroid"][0], top_c["centroid"][1], z_of(top_t)],
            width_m=_width(top_c), perimeter_m=_perimeter_from_width(top_c))
        if arm_span <= 0.1:
            for stem in ("elbow", "wrist"):
                out["stations"][f"{stem}-{name}"] = _unmeasured_station(
                    "lateral contour tracking",
                    f"the {name} arm contour spans only {arm_span:.3f} of the "
                    f"height; too short to place a wrist or elbow")
            continue

        def narrowest(lo_frac, hi_frac):
            """A LOCAL minimum strictly inside the window, with wider
            contours on both sides; a monotone taper (a fingertip, a
            drape) is not a joint and returns None."""
            window = [(t, c) for t, c in track
                      if bottom_t + lo_frac * arm_span <= t
                      <= bottom_t + hi_frac * arm_span]
            if len(window) < 3:
                return None
            best = min(window, key=lambda p: _width(p[1]))
            below = [c for t, c in track if t < best[0]]
            above = [c for t, c in track if t > best[0]]
            if not below or not above:
                return None
            w = _width(best[1])
            if max(_width(c) for c in below) <= w * 1.05 or \
                    max(_width(c) for c in above) <= w * 1.05:
                return None
            return best

        wrist = narrowest(0.05, 0.35)
        elbow = narrowest(0.45, 0.75)
        for stem, hit, conf in (("wrist", wrist, "MEDIUM"),
                                ("elbow", elbow, "LOW")):
            if hit is None:
                out["stations"][f"{stem}-{name}"] = _unmeasured_station(
                    "lateral contour tracking",
                    f"no local minimum with wider contours on both sides "
                    f"in the {stem} window of the {name} arm track; a "
                    f"hanging arm's horizontal sections taper into the "
                    f"fingertips without a resolvable joint")
                continue
            t, c = hit
            # tangent of the arm from neighbouring centroids
            neighbours = [(tt, cc) for tt, cc in track if abs(tt - t) <= 0.03]
            if len(neighbours) >= 2:
                hi = max(neighbours, key=lambda p: p[0])
                lo = min(neighbours, key=lambda p: p[0])
                tangent = np.array([hi[1]["centroid"][0] - lo[1]["centroid"][0],
                                    hi[1]["centroid"][1] - lo[1]["centroid"][1],
                                    z_of(hi[0]) - z_of(lo[0])])
            else:
                tangent = np.array([0.0, 0.0, 1.0])
            if np.linalg.norm(tangent) < 1e-9:
                tangent = np.array([0.0, 0.0, 1.0])
            tangent /= np.linalg.norm(tangent)
            origin = [c["centroid"][0], c["centroid"][1], z_of(t)]
            out["stations"][f"{stem}-{name}"] = _station(
                z_of(t), f"narrowest lateral contour in the {stem} search "
                f"window of the arm track", conf, t=t, centroid=origin,
                width_m=_width(c), tangent=[float(v) for v in tangent],
                perimeter_m=_perimeter_from_width(c))

    # --- tail: a contour behind the pelvis --------------------------------
    tail_rows = list(out.get("tail_candidates", []))
    for r in rows:
        if not (0.25 <= r["t"] <= 0.75) or                 (crotch_t is not None and r["t"] <= crotch_t):
            continue
        c = _central(r, cx)
        if c is None:
            continue
        sides = _laterals(r, c, cx, +1) + _laterals(r, c, cx, -1)
        back = _behind(r, c, sides)
        if back:
            tail_rows.append((r["t"], max(back, key=lambda k: k["count"])))
    if tail_rows:
        t, c = max(tail_rows, key=lambda p: p[0])
        out["stations"]["tail-root"] = _station(
            z_of(t), "highest slice with a separate contour behind the pelvis",
            "MEDIUM", t=t, centroid=[c["centroid"][0], c["centroid"][1], z_of(t)],
            width_m=_width(c), perimeter_m=_perimeter_from_width(c))
    else:
        out["stations"]["tail-root"] = _unmeasured_station(
            "rear contour tracking", "no slice shows a contour behind the "
            "pelvis; the tail may be fused to the body in the source")
    return out


def _derive_legs(rows, cx, z_of, out) -> float | None:
    """Hip and knee stations from the two-leg rows; returns the crotch t."""
    leg_rows = []
    for r in rows:
        if r["t"] >= 0.6:
            continue
        big = [c for c in r["components"] if c["count"] >= 6]
        lefts = [c for c in big if c["min"][0] > cx - 1e-9]
        rights = [c for c in big if c["max"][0] < cx + 1e-9]
        straddling = [c for c in big if c not in lefts and c not in rights]
        if not lefts or not rights:
            continue
        legs_max_y = max(c["max"][1] for c in lefts + rights)
        # a component across the centre line is a torso (no legs here)
        # unless it lies entirely BEHIND both legs, which is a tail
        if any(c["min"][1] <= legs_max_y for c in straddling):
            continue
        for c in straddling:
            out.setdefault("tail_candidates", []).append((r["t"], c))
        leg_rows.append((r["t"], max(lefts, key=lambda k: k["count"]),
                         max(rights, key=lambda k: k["count"])))
    if not leg_rows:
        for name in ("left", "right"):
            out["stations"][f"hip-{name}"] = _unmeasured_station(
                "leg contour tracking", "no slice shows two separate legs")
            out["stations"][f"knee-{name}"] = _unmeasured_station(
                "leg contour tracking", "no slice shows two separate legs")
        return None
    leg_rows.sort(key=lambda p: p[0])
    crotch_t = leg_rows[-1][0]
    ankle_t = leg_rows[0][0]
    leg_span = crotch_t - ankle_t
    out["legs"] = {"separate_from_t": ankle_t, "separate_to_t": crotch_t}
    if crotch_t < 0.35:
        # the legs are separate only near the floor: the trousers fuse
        # them above. The hip and knee are hidden anatomy and are NOT
        # inferred through fused clothing.
        for name in ("left", "right"):
            why = (f"the legs are separate contours only up to t="
                   f"{crotch_t:.3f} of the height; above that the "
                   f"trousers fuse them, so the hip and knee stations are "
                   f"hidden anatomy the thighs component authors, not "
                   f"a value inferred through clothing")
            out["stations"][f"hip-{name}"] = _unmeasured_station(
                "leg contour tracking (fused trousers)", why)
            out["stations"][f"knee-{name}"] = _unmeasured_station(
                "leg contour tracking (fused trousers)", why)
        return None
    for name, idx in (("left", 1), ("right", 2)):
        c = leg_rows[-1][idx]
        out["stations"][f"hip-{name}"] = _station(
            z_of(crotch_t), "highest slice with two separate leg contours",
            "MEDIUM", t=crotch_t,
            centroid=[c["centroid"][0], c["centroid"][1], z_of(crotch_t)],
            width_m=_width(c), perimeter_m=_perimeter_from_width(c))
        window = [(t, (l, rr)[idx - 1]) for t, l, rr in leg_rows
                  if ankle_t + 0.35 * leg_span <= t <= ankle_t + 0.65 * leg_span]
        if window and leg_span > 0.15:
            t, c = min(window, key=lambda p: _width(p[1]))
            out["stations"][f"knee-{name}"] = _station(
                z_of(t), "narrowest leg contour in the middle of the leg span",
                "MEDIUM", t=t,
                centroid=[c["centroid"][0], c["centroid"][1], z_of(t)],
                width_m=_width(c), perimeter_m=_perimeter_from_width(c))
        else:
            out["stations"][f"knee-{name}"] = _unmeasured_station(
                "leg contour tracking", "no leg span to search")
    out["legs"] = {"crotch_t": crotch_t, "ankle_t": ankle_t}
    return crotch_t


# --- P-8k seam rings ----------------------------------------------------------------

def _seam_ring(mesh: dict) -> tuple[str, dict] | None:
    groups = mesh.get("vertex_groups") or {}
    candidates = []
    for name, row in groups.items():
        lname = name.lower()
        if ("ring" in lname or "seam" in lname) and row.get("coords") \
                and 20 <= int(row.get("count", 0)) <= 400:
            candidates.append((int(row["count"]), name, row))
    if not candidates:
        return None
    candidates.sort()
    _, name, row = candidates[0]
    return name, row


def _ring_geometry(coords) -> dict:
    pts = np.array(coords, dtype=float)
    centroid = pts.mean(axis=0)
    centred = pts - centroid
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    normal = vt[2]
    u, v = vt[0], vt[1]
    angles = np.arctan2(centred @ v, centred @ u)
    order = np.argsort(angles)
    ordered = pts[order]
    closed = np.vstack([ordered, ordered[:1]])
    perimeter = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())
    return {"centroid": [float(x) for x in centroid],
            "normal": [float(x) for x in normal],
            "perimeter_m": perimeter, "vertices": int(pts.shape[0]),
            "radius_mean_m": float(np.linalg.norm(centred, axis=1).mean())}


def _group_centroid(mesh: dict, name: str):
    row = (mesh.get("vertex_groups") or {}).get(name)
    if row and row.get("count"):
        return np.array(row["centroid"], dtype=float)
    return None


def _hand_region_ring(mesh: dict, side: str):
    """The welded hand-region boundary the probe read back from the
    candidate's own weights, when it carries one of plausible size."""
    region = (mesh.get("hand_regions") or {}).get(side)
    if not region or not region.get("boundary_coords"):
        return None
    n = int(region.get("boundary_vertices", 0))
    if not 20 <= n <= 400:
        return None
    return region


def _derive_p8k(measured: dict, side: str) -> dict:
    meshes = measured.get("meshes") or []
    for mesh in meshes:
        region = _hand_region_ring(mesh, side)
        found = _seam_ring(mesh) if region is None else None
        if region is None and found is None:
            continue
        if region is not None:
            name = f"hand_regions.{side}.boundary (dominant-weight region)"
            coords = region["boundary_coords"]
            hand = np.array(region["region_centroid"], dtype=float)
        else:
            name, row = found
            coords = row["coords"]
            hand = _group_centroid(mesh, f"{side.capitalize()}Hand")
        geom = _ring_geometry(coords)
        thumb = _group_centroid(mesh, f"{side.capitalize()}ThumbProximal")
        normal = np.array(geom["normal"])
        if hand is not None:
            toward = hand - np.array(geom["centroid"])
            if float(toward @ normal) < 0:
                normal = -normal
        x_hint = (thumb - np.array(geom["centroid"])) if thumb is not None \
            else np.array([0.0, -1.0, 0.0])
        frame = _frame_at(geom["centroid"], normal, x_hint)
        return {
            "confidence": "HIGH" if region is not None else "MEDIUM",
            "vertex_group": name, "mesh": mesh["name"],
            "vertices": geom["vertices"],
            "centroid": geom["centroid"],
            "normal": [float(v) for v in normal],
            "normal_oriented_toward": ("hand" if hand is not None
                                       else "unoriented"),
            "perimeter_m": geom["perimeter_m"],
            "radius_mean_m": geom["radius_mean_m"],
            "frame": frame,
            "x_axis_from": ("thumb proximal group" if thumb is not None
                            else "default -Y"),
            "hand_centroid": ([float(v) for v in hand]
                              if hand is not None else UNMEASURED),
            "frame_note": "the donor body's frame (P-8k), not the master's; "
                          "the hands component places this loop through the "
                          "forearm interface at construction time",
        }
    return {"confidence": UNMEASURED,
            "why": "the P-8k candidate carries neither a dominant-weight "
                   "hand region with a 20-400 vertex boundary nor a vertex "
                   "group named like a seam ring"}


# --- assembling the document -----------------------------------------------------

#: The eight canonical review stations, as (id, degrees clockwise from
#: front). Gary ruled them on 2026-09-17. `front` is on -Y and
#: `profile-left` on +X, so the ring runs front, front-left, left,
#: rear-left, back, rear-right, right, front-right.
CANONICAL_CAMERA_RING = (
    ("front", 0.0),
    ("three-quarter-front-left", 45.0),
    ("profile-left", 90.0),
    ("three-quarter-rear-left", 135.0),
    ("back", 180.0),
    ("three-quarter-rear-right", 225.0),
    ("profile-right", 270.0),
    ("three-quarter-front-right", 315.0),
)

#: Every canonical station sits on this radius, in body heights.
CAMERA_RADIUS_H = 2.2


def _cameras(height: float, zmin: float, neck_z, cx: float) -> dict:
    """Eight canonical stations on ONE circle, plus a detail camera.

    The two REAR three-quarters were added on Gary's 2026-09-17 ruling:
    the back garment, the leaf motif, the side seams and the tail are
    not judgeable without them.

    ONE RADIUS AND ONE LOOK-AT, and that is a correction rather than a
    restatement. The previous generator put the four cardinals at 2.2*h
    and the single three-quarter at 1.6*h on BOTH axes -- a radius of
    1.6*sqrt(2) = 2.263*h, 2.8% further out. Every matched board that
    compared a cardinal against the three-quarter therefore carried a
    framing difference it had no way to tell apart from a shape
    difference. That is exactly what `tools/af/board_compare.py` refuses
    between two boards, and nothing was catching it within one.

    `face` keeps its own look-at, at head height, and is NOT canonical:
    it is a detail camera and never stands in for a station.
    """
    h = height
    mid = zmin + 0.5 * h
    if isinstance(neck_z, float):
        head_z = neck_z + 0.6 * (zmin + h - neck_z)
    else:
        head_z = zmin + 0.9 * h
    radius = CAMERA_RADIUS_H * h
    look = [cx, 0.0, mid]
    cameras = {}
    for name, degrees in CANONICAL_CAMERA_RING:
        angle = math.radians(degrees)
        cameras[name] = {
            "position_m": [cx + radius * math.sin(angle),
                           -radius * math.cos(angle), mid],
            "look_at_m": list(look),
            "focal_mm": 50,
        }
    cameras["face"] = {"position_m": [cx, -0.55 * h, head_z],
                       "look_at_m": [cx, 0.0, head_z], "focal_mm": 85}
    return cameras


def _walk_unmeasured(node, prefix="") -> list[str]:
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.extend(_walk_unmeasured(v, f"{prefix}.{k}" if prefix else k))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.extend(_walk_unmeasured(v, f"{prefix}[{i}]"))
    elif node == UNMEASURED:
        out.append(prefix)
    return out


def derive_foundation(receipt: dict, *, receipt_path: str,
                      receipt_sha256: str) -> dict:
    if not isinstance(receipt, dict) or receipt.get("schema") != RECEIPT_SCHEMA:
        raise FoundationError(
            f"measurement receipt schema must be {RECEIPT_SCHEMA!r}, not "
            f"{(receipt or {}).get('schema')!r}")
    measured = receipt.get("measured") or {}
    for role in ("full_body", "hand4a_right", "p8k_left", "p8k_right"):
        if role not in measured:
            raise FoundationError(f"receipt lacks the {role} measurement")
    body = measured["full_body"]["measurement"]
    whole = body["whole"]
    slices = body["slices_z"]
    zmin = float(slices["min"])
    height = float(slices["span"])
    cx = float(whole["centroid"][0])
    derived = _derive_body(slices, whole)
    stations = derived["stations"]

    p8k = {side: _derive_p8k(measured[f"p8k_{side}"]["measurement"], side)
           for side in ("left", "right")}
    left_hand = p8k["left"].get("hand_centroid")
    if isinstance(left_hand, list):
        left_is = "+X" if left_hand[0] > 0 else "-X"
        chirality_by = ("the P-8k left candidate's LeftHand vertex-group "
                        "centroid x sign in the donor frame; the master is "
                        "imported through the same glTF->Blender axis mapping")
    else:
        left_is = UNMEASURED
        chirality_by = "no LeftHand group centroid in the P-8k left candidate"

    interfaces = {}
    for iid, spec in catalog.INTERFACE_SPECS.items():
        row = {"kind": spec.kind, "between": list(spec.between),
               "owner": spec.owner, "protected_band_m": PROTECTED_BAND_M,
               "why": spec.what}
        if spec.kind == "seam":
            st = stations[iid]
            row["station"] = st
            if st["z_m"] == UNMEASURED:
                row["plane_normal"] = UNMEASURED
                row["perimeter_m"] = UNMEASURED
                row["local_frame"] = UNMEASURED
            else:
                tangent = st.get("tangent", [0.0, 0.0, 1.0])
                origin = st.get("centroid", [cx, float(whole["centroid"][1]),
                                             st["z_m"]])
                row["plane_normal"] = [float(v) for v in tangent]
                row["perimeter_m"] = float(st.get(
                    "perimeter_m", _perimeter_from_width(
                        {"extent": [st.get("width_m", 0.0),
                                    st.get("width_m", 0.0)]})))
                row["local_frame"] = _frame_at(origin, tangent, [1.0, 0.0, 0.0])
            if iid.startswith("wrist-"):
                side = iid.split("-")[1]
                row["measured"] = {"p8k_seam_ring": p8k[side]}
        else:
            row["station"] = _unmeasured_station(
                "attachment", "an attachment interface has no seam station; "
                "the garment/item declares its attachment points")
            row["plane_normal"] = UNMEASURED
            row["perimeter_m"] = UNMEASURED
            row["local_frame"] = UNMEASURED
        interfaces[iid] = row

    neck_z = stations["neck-torso"]["z_m"]
    doc = {
        "schema": catalog.FOUNDATION_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "units": "m",
        "why": "one shared foundation before any visible authoring, derived "
               "from the bound sources' own measurements; decisions are "
               "labelled as decisions and unknowns as UNMEASURED",
        "measurement": {
            "receipt_path": receipt_path,
            "receipt_sha256": receipt_sha256,
            "sources": [{"source_id": measured[r]["source_id"],
                         "sha256": measured[r]["sha256"]}
                        for r in ("full_body", "hand4a_right", "p8k_left",
                                  "p8k_right")],
        },
        "coordinate_system": {
            "blender": {"up": "+Z", "forward": "-Y", "handedness": "right",
                        "source_import": "glTF importer, Y-up to Z-up"},
            "unity": {"up": "+Y", "forward": "+Z", "handedness": "left"},
            "conversion": "FBX export with -Z forward, Y up; the exporter "
                          "records the exact settings in its receipt",
        },
        "rest_pose": {
            "convention": "as-generated pose of the master for authoring; "
                          "re-rested to a measured T-pose at rig_weights, "
                          "because AvatarBuilder takes the supplied rest pose "
                          "as its muscle reference",
            "measured_arm_abduction_deg": UNMEASURED,
        },
        "scale": {
            "raw_height_m": height,
            "target_stature_m": TARGET_STATURE_M,
            "scale_factor": TARGET_STATURE_M / height,
            "why": "DECISION: the approved concept sheet's ~2.1 m stature, "
                   "applied uniformly at assembly; VRChat usability is "
                   "judged on the exact local candidate. MEASURED FACT: the "
                   "generated masters are box-normalised by the provider -- "
                   "the full body AND the hand each span about the same "
                   "extent on their longest axis -- so raw GLB units are "
                   "not metres and the hand source carries no scale of its "
                   "own; the hands component derives its scale from the "
                   "wrist interface, never from the GLB extent.",
        },
        "chirality": {
            "character_left_is": left_is,
            "verified_by": chirality_by,
            "left_hand_derivation": "reflect the right source about x = c_x "
                                    "with Translation(c_x,0,0) @ diag(-1,1,1,1) "
                                    "@ Translation(-c_x,0,0) and reverse every "
                                    "face winding; the left then verifies "
                                    "independently",
        },
        "skeleton_roots": {
            "hips": ({"z_m": stations["hip-left"]["z_m"], "method":
                      "the crotch station; the rig places Hips above it "
                      "by a measured fraction at rig_weights",
                      "confidence": "LOW"}
                     if stations["hip-left"]["z_m"] != UNMEASURED
                     else {"z_m": UNMEASURED, "confidence": UNMEASURED}),
            "floor_z_m": zmin,
            "head_top_z_m": zmin + height,
        },
        "components": list(catalog.COMPONENT_IDS),
        "dependencies": {k: list(v) for k, v in catalog.DEPENDENCIES.items()},
        "interfaces": interfaces,
        "protected_regions": {
            cid: {"bands": [f"{iid}:{PROTECTED_BAND_M}"
                            for iid in catalog.interfaces_of(cid)]}
            for cid in catalog.COMPONENT_IDS},
        "surface_ownership": {cid: list(catalog.OWNED_SURFACES[cid])
                              for cid in catalog.COMPONENT_IDS},
        "underlying_body_coverage": {
            "upper-garments": {"body_regions": ["torso", "upper-arms"],
                               "status": "TO_BE_AUTHORED"},
            "trousers-sash-panels": {"body_regions": ["pelvis", "thighs",
                                                       "lower-legs"],
                                     "status": "TO_BE_AUTHORED"},
        },
        "review_cameras": _cameras(height, zmin, neck_z, cx),
        "budgets": dict(PC_BUDGETS),
        "landmarks": {
            "neck": derived.get("neck", UNMEASURED),
            "legs": derived.get("legs", UNMEASURED),
            "full_body_extent_m": whole["extent"],
            "full_body_triangles": body.get("triangles"),
            "hand4a_triangles": measured["hand4a_right"]["measurement"].get(
                "triangles"),
            "hand4a_extent_raw": measured["hand4a_right"]["measurement"][
                "whole"]["extent"],
            "hand4a_scale_note": "box-normalised like the body; scale is "
                                 "derived from the wrist interface",
        },
        "unmeasured": [],
    }
    doc["unmeasured"] = sorted(
        p for p in _walk_unmeasured({k: v for k, v in doc.items()
                                     if k != "unmeasured"})
        if not p.startswith("interfaces."))
    return doc


def write_json(path: Path, doc) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return path


def write_contract_tree(foundation_doc: dict, repo_root) -> dict:
    """foundation.json, plans/*.json and assembly.json under the root."""
    base = Path(repo_root) / Path(*catalog.CONTRACTS_DIR.split("/"))
    digest = catalog.foundation_digest_of(foundation_doc)
    written = {"foundation": write_json(base / "foundation.json", foundation_doc)}
    for cid, plan in catalog.derive_plans(foundation_doc, digest).items():
        written[cid] = write_json(base / "plans" / f"{cid}.json", plan)
    written["assembly"] = write_json(
        base / "assembly.json", catalog.derive_assembly(foundation_doc, digest))
    return written
