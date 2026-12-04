"""FEATURE-WEIGHTED control-carrier builder and its declarations (host only: numpy; no Blender, no Unity, no spending, no publishing).

WHY.  The reviewed production interface is not a uniformly clustered mesh: it is fine at the eyes and coarse elsewhere, and it spends 14.6k triangles in the head box.  Codex ruling (Item 1):
``optimized_carrier`` must cover the actual FEATURE-WEIGHTED production construction family; a "good" carrier needs >= 35,000 triangles in the DECLARED head box and >= 3 resolved carrier cells
across the NARROWEST eye opening; triangles are reallocated to the eye ring, mouth, cheeks, forehead and jaw so the topology is representative rather than uniformly clustered; two declared
derivation positives and one independent held-out positive.  This module builds those carriers and refuses the ones that fail the floor.  It makes NO measurement and derives NO limit.

THE BUILDER.  ``decimate_feature_weighted`` is deterministic quadric vertex clustering (the same algorithm as ``face_carrier_bake.decimate_cluster``: seeded grid offset, normal-aware buckets,
area-weighted plane quadrics regularised toward the cluster mean, clamped to one cell) with a PER-VERTEX cell size: ``base_cell * profile[region]``.  The region of a source vertex comes from a
DECLARED density map (``REGIONS``) placed in the head frame derived from the frozen camera set (interocular distance, eye centres, head box).  Clusters never span two regions (the region is part of
the cluster key), so a fine region keeps its resolution next to a coarse one.  ``base_cell`` is found by bisection so that the carrier has ``target_vertices`` vertices.

THE DECLARED HEAD BOX (hashed, ``head_box_declaration``).  centre x = mean of the two eye centres, half width = head.width / 2; y from the lower edge of the frozen ``face_front`` view
(target y - ortho_scale / 2: it contains nose, mouth and chin) to ``head.top_y``; z = head.centre_z +- head.depth / 2.  All inputs are in ``derived-cameras-proposal.json`` (sha256 recorded).
The earlier 0.2 m cube around the head centre (LEGACY cube) stops at y = 0.737 and therefore excludes the nose tip (0.733), the mouth (about 0.714) and the chin (about 0.69); it is still reported
for continuity and for the 14.6k figure, but the floor is counted on the declared box.  A triangle counts when all three vertices lie inside the box (as ``head_density`` always did).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from factory.qa import face_carrier_bake as CB
from tools import relay_fidelity_calibrate as C

TOOL_NAME = "tools.relay_fidelity_featureweighted"
TOOL_VERSION = "1"
FLOOR_HEAD_BOX_TRIANGLES = 35_000                  # Codex ruling, Item 1
FLOOR_EYE_CELLS = 3.0                              # resolved carrier cells across the NARROWEST eye opening
EYE_RING_RADIUS_MM = 24.0                          # eye ring: within this distance of an eye centre (the opening is 34 x 13 mm)
LEGACY_CUBE_CENTRE = (-0.000463331, 0.836947994, -0.034926996)
LEGACY_CUBE_HALF = 0.1
CAMERAS_FILE = "docs/afgen/relay-baseline/derived-cameras-proposal.json"

# the density map: regions in PRIORITY order (the first that contains a vertex wins).  Offsets are in units of d_io (the interocular distance, about 69.9 mm) from the eye line; x is
# symmetric about the eye midpoint; "front" means z >= head.centre_z.  These are DECLARED, anatomical placements, not detections.
REGIONS = (
    ("eye", "within EYE_RING_RADIUS_MM of either eye centre, front half"),
    ("mouth", "front half, |x| <= 0.65 d_io, y in [eye_y - 1.45 d_io, eye_y - 0.45 d_io]: nose tip, philtrum, lips, chin top"),
    ("cheeks", "front half, 0.30 d_io <= |x| <= 1.5 d_io, y in [eye_y - 0.75 d_io, eye_y - 0.05 d_io]"),
    ("forehead", "front half, |x| <= 1.3 d_io, y in [eye_y + 0.15 d_io, eye_y + 1.3 d_io]: brow, forehead, fringe"),
    ("jaw", "front half, |x| <= 1.6 d_io, y below eye_y - 0.45 d_io down to the box floor"),
    ("head_other", "the rest of the declared head box (hair, ears, headset, back of the head, neck)"),
    ("body", "everything outside the declared head box"),
)
REGION_NAMES = tuple(r[0] for r in REGIONS)

# cell-size RATIOS to the base cell (smaller = finer).  Three different weightings: FW1 / FW2 derive, FW3 is the independent held-out profile.
PROFILES = {
    "fw-a": {"eye": 0.55, "mouth": 0.65, "cheeks": 0.80, "forehead": 0.80, "jaw": 0.80, "head_other": 1.00, "body": 3.0},
    "fw-b": {"eye": 0.50, "mouth": 0.60, "cheeks": 0.70, "forehead": 0.90, "jaw": 0.75, "head_other": 1.20, "body": 3.5},
    "fw-c": {"eye": 0.60, "mouth": 0.55, "cheeks": 0.85, "forehead": 0.70, "jaw": 0.90, "head_other": 0.90, "body": 2.5},
    "fw-d": {"eye": 0.52, "mouth": 0.62, "cheeks": 0.75, "forehead": 0.75, "jaw": 0.85, "head_other": 1.10, "body": 3.2},      # Phase 3 held-out profile, declared before FW4 was built
    "fw-e": {"eye": 0.54, "mouth": 0.58, "cheeks": 0.78, "forehead": 0.82, "jaw": 0.80, "head_other": 1.05, "body": 3.4},      # Phase 4 held-out profile, declared before FW5 was built
}


class FeatureWeightedRefused(Exception):
    pass


def canon(o) -> str:
    return C.canon(o)


# ============================================================ declarations
def load_geometry(repo_root) -> dict:
    """The head frame, the declared head box and the narrowest eye opening, all from the frozen camera set (input sha256 recorded)."""
    p = Path(repo_root) / CAMERAS_FILE
    raw = p.read_bytes()
    d = json.loads(raw.decode("utf-8"))
    eyes = d["eyes"]
    L, Rr = np.array(eyes["left"]["centre_source_m"], float), np.array(eyes["right"]["centre_source_m"], float)
    head = d["head"]
    face = next(c for c in d["cameras"]["definitions"] if c["name"] == "face_front")
    bottom_y = float(face["target"][1]) - float(face["ortho_scale"]) / 2.0
    cx = float((L[0] + Rr[0]) / 2.0)
    box_lo = np.array([cx - head["width"] / 2.0, bottom_y, head["centre_z"] - head["depth"] / 2.0])
    box_hi = np.array([cx + head["width"] / 2.0, head["top_y"], head["centre_z"] + head["depth"] / 2.0])
    opening = {"left": float(eyes["left"]["opening_height_mm"]), "right": float(eyes["right"]["opening_height_mm"])}
    return {"eyes": {"left": L, "right": Rr}, "d_io": float(np.linalg.norm(L - Rr)), "eye_y": float((L[1] + Rr[1]) / 2.0), "eye_mid_x": cx, "centre_z": float(head["centre_z"]),
            "box_lo": box_lo, "box_hi": box_hi, "opening_height_mm": opening, "narrowest_opening_mm": min(opening.values()), "cameras_file_sha256": hashlib.sha256(raw).hexdigest(),
            "cameras_file": CAMERAS_FILE, "face_front_floor_y": bottom_y}


def head_box_declaration(geom) -> dict:
    return {"schema": "relay-declared-head-box/1", "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "cameras_file": geom["cameras_file"], "cameras_file_sha256": geom["cameras_file_sha256"],
            "rule": "x = eye midpoint +- head.width/2; y = [face_front target.y - ortho_scale/2, head.top_y]; z = head.centre_z +- head.depth/2; a triangle counts when all three vertices are inside",
            "box_lo_m": [round(float(v), 6) for v in geom["box_lo"]], "box_hi_m": [round(float(v), 6) for v in geom["box_hi"]],
            "legacy_cube": {"centre_m": list(LEGACY_CUBE_CENTRE), "half_m": LEGACY_CUBE_HALF, "note": "stops at y = 0.737, above the nose tip, mouth and chin; reported, not the floor"},
            "narrowest_eye_opening_mm": geom["narrowest_opening_mm"], "eye_opening_height_mm": geom["opening_height_mm"], "interocular_mm": round(geom["d_io"] * 1000.0, 3),
            "regions": [{"name": n, "rule": r} for n, r in REGIONS], "eye_ring_radius_mm": EYE_RING_RADIUS_MM}


def floor_declaration() -> dict:
    return {"schema": "relay-carrier-quality-floor/2", "declared_by": "Codex ruling (Item 1) via the Lead", "supersedes": "relay-carrier-quality-floor/1 (eye-opening >= 2.5 cells on a uniform clustering)",
            "head_box_triangles_min": FLOOR_HEAD_BOX_TRIANGLES, "eye_cells_min": FLOOR_EYE_CELLS,
            "eye_cells_definition": "narrowest eye opening height / carrier cell at the eye ring, taken as the SMALLER of (a) the declared eye-ring cell of the build and (b) the measured median edge of the triangles inside the eye ring",
            "applies_to": "every positive (derivation or held out) of kind good; a candidate that fails either term is REFUSED as a positive, never silently demoted",
            "legacy_rows": "the uniform-clustering carriers G01, G02, P1, P4 and X01 are RECORDED LEGACY rows (history, measured earlier); none is a derivation positive of this class, whether or not it meets the floor (the ruling requires the feature-weighted family)",
            "interface_consequence": "the reviewed interface has 14.6k triangles in the legacy cube; it falls BELOW the 35,000 floor and is not covered by this class"}


def floor_sha256() -> str:
    return canon(floor_declaration())


# ============================================================ the density map
def region_ids(P, geom) -> np.ndarray:
    """Region index (into REGION_NAMES) of every point; first matching region in priority order."""
    P = np.asarray(P, float)
    d = geom["d_io"]
    x = P[:, 0] - geom["eye_mid_x"]
    y = P[:, 1]
    front = P[:, 2] >= geom["centre_z"]
    eye_y = geom["eye_y"]
    inbox = (P >= geom["box_lo"]).all(1) & (P <= geom["box_hi"]).all(1)
    out = np.full(len(P), REGION_NAMES.index("body"), np.int8)
    out[inbox] = REGION_NAMES.index("head_other")
    ax = np.abs(x)
    jaw = inbox & front & (ax <= 1.6 * d) & (y <= eye_y - 0.45 * d)
    forehead = inbox & front & (ax <= 1.3 * d) & (y >= eye_y + 0.15 * d) & (y <= eye_y + 1.3 * d)
    cheeks = inbox & front & (ax >= 0.30 * d) & (ax <= 1.5 * d) & (y >= eye_y - 0.75 * d) & (y <= eye_y - 0.05 * d)
    mouth = inbox & front & (ax <= 0.65 * d) & (y >= eye_y - 1.45 * d) & (y <= eye_y - 0.45 * d)
    eye = front & (np.minimum(np.linalg.norm(P - geom["eyes"]["left"], axis=1), np.linalg.norm(P - geom["eyes"]["right"], axis=1)) <= EYE_RING_RADIUS_MM / 1000.0)
    for name, m in (("jaw", jaw), ("forehead", forehead), ("cheeks", cheeks), ("mouth", mouth), ("eye", eye)):      # later assignments win: reverse priority order
        out[m] = REGION_NAMES.index(name)
    return out


# ============================================================ the builder
def decimate_feature_weighted(src, *, target_vertices, profile, seed, geom, name="BakedMaterial"):
    """Deterministic feature-weighted quadric vertex clustering.  `src` is a face_carrier_bake.SourceSurface (or any object with P, N, F_oriented, median_edge).  `profile` is a dict region -> cell
    ratio (a PROFILES key or an explicit dict).  Returns a face_carrier_bake.CarrierMesh with the source vertex positions replaced by the quadric minimisers (not yet projected onto the source)."""
    prof = PROFILES[profile] if isinstance(profile, str) else dict(profile)
    if set(prof) != set(REGION_NAMES) or not all(v > 0 for v in prof.values()):
        raise FeatureWeightedRefused(f"a profile needs a positive cell ratio for every region {REGION_NAMES}")
    rng = np.random.default_rng(int(seed))
    off = rng.random(3)
    P, F = np.asarray(src.P, float), np.asarray(src.F_oriented)
    N = np.asarray(src.N, float)
    reg = region_ids(P, geom).astype(np.int64)
    ratio = np.array([prof[n] for n in REGION_NAMES])[reg]
    ax = np.abs(N).argmax(1)
    bucket = (ax * 2 + (N[np.arange(len(P)), ax] < 0)).astype(np.int64)

    def cluster(sc):
        size = (sc * ratio)[:, None]
        g = np.floor(P / size + off).astype(np.int64)
        g -= g.min(0)
        key = (((g[:, 2] * (1 << 21) + g[:, 1]) * (1 << 21) + g[:, 0]) * 8 + reg) * 8 + bucket
        u, inv = np.unique(key, return_inverse=True)
        return inv.reshape(-1), len(u)

    def survivors(inv):
        c = inv[F]
        keep = (c[:, 0] != c[:, 1]) & (c[:, 1] != c[:, 2]) & (c[:, 0] != c[:, 2])
        return c[keep]

    lo, hi = float(src.median_edge) * 0.25, float(np.linalg.norm(P.max(0) - P.min(0)))
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        used = len(np.unique(survivors(cluster(mid)[0])))
        if used > target_vertices:
            lo = mid
        else:
            hi = mid
        if used <= target_vertices and used >= 0.995 * target_vertices:
            break
    inv, k = cluster(hi)
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = 0.5 * np.linalg.norm(cr, axis=1)
    nn = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-30)
    dd = -(nn * a).sum(1)
    pl = np.concatenate([nn, dd[:, None]], 1)
    Q = np.zeros((k, 4, 4))
    wsum = np.zeros(k)
    for corner in range(3):
        cid = inv[F[:, corner]]
        wsum += np.bincount(cid, weights=ar, minlength=k)
        for i in range(4):
            for j in range(i, 4):
                v = np.bincount(cid, weights=ar * pl[:, i] * pl[:, j], minlength=k)
                Q[:, i, j] += v
                if i != j:
                    Q[:, j, i] += v
    nv = np.maximum(np.bincount(inv, minlength=k), 1)
    mean = np.stack([np.bincount(inv, weights=P[:, a_], minlength=k) for a_ in range(3)], 1) / nv[:, None]
    lam = 0.05 * np.maximum(wsum, 1e-30)
    A = Q[:, :3, :3] + lam[:, None, None] * np.eye(3)
    bvec = -(Q[:, :3, 3] + lam[:, None] * mean)
    with np.errstate(all="ignore"):
        x = np.linalg.solve(A, bvec[..., None])[..., 0]
    creg = np.zeros(k, np.int64)
    creg[inv] = reg                                                   # a cluster lies in exactly one region (part of the key)
    cell = hi * np.array([prof[n] for n in REGION_NAMES])[creg]
    far = (np.linalg.norm(x - mean, axis=1) > cell) | ~np.isfinite(x).all(1)
    x = np.where(far[:, None], mean, x)
    tri = survivors(inv)
    nm_all = np.stack([np.bincount(inv, weights=N[:, a_], minlength=k) for a_ in range(3)], 1)
    nm_all /= np.maximum(np.linalg.norm(nm_all, axis=1, keepdims=True), 1e-30)
    gnorm = np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]])
    agree = (gnorm * nm_all[tri].sum(1)).sum(1) >= 0
    flipped = int((~agree).sum())
    tri = np.where(agree[:, None], tri, tri[:, [0, 2, 1]])
    srt = np.sort(tri, axis=1)
    _, first = np.unique(srt, axis=0, return_index=True)
    tri = tri[np.sort(first)]
    used = np.unique(tri)
    remap = np.full(k, -1, np.int64)
    remap[used] = np.arange(len(used))
    nmean = nm_all[used]
    mesh = CB.CarrierMesh(x[used], remap[tri], nmean, None, np.zeros(len(tri), np.int32), [name],
                          {"method": "feature_weighted_vertex_clustering", "profile": profile if isinstance(profile, str) else "explicit", "profile_ratios": prof, "target_vertices": int(target_vertices),
                           "seed": int(seed), "base_cell_m": float(hi), "region_cell_m": {n: float(hi * prof[n]) for n in REGION_NAMES}, "source_vertices": int(len(P)),
                           "source_triangles": int(len(F)), "vertices": int(len(used)), "triangles": int(len(tri)), "fold_overs_flipped": flipped, "grid_offset": [float(v) for v in off],
                           "stored_normals": "mean of the cluster's source vertex normals (replaced by the transferred normals in the reconstruction)"})
    return mesh


# ============================================================ floor measurements and refusals
def box_triangles(mesh, lo, hi) -> int:
    m = ((mesh.P >= np.asarray(lo)) & (mesh.P <= np.asarray(hi))).all(1)
    return int(m[mesh.F].all(1).sum())


def floor_report(mesh, geom) -> dict:
    """The facts the floor needs, from the BUILT mesh (never from a result): declared-box triangles, the legacy-cube triangles, the eye-ring cell (declared and measured) and the cells across the
    narrowest eye opening."""
    cube_lo = np.array(LEGACY_CUBE_CENTRE) - LEGACY_CUBE_HALF
    cube_hi = np.array(LEGACY_CUBE_CENTRE) + LEGACY_CUBE_HALF
    n_box = box_triangles(mesh, geom["box_lo"], geom["box_hi"])
    n_cube = box_triangles(mesh, cube_lo, cube_hi)
    cen = mesh.P[mesh.F].mean(1)
    zone = (np.minimum(np.linalg.norm(cen - geom["eyes"]["left"], axis=1), np.linalg.norm(cen - geom["eyes"]["right"], axis=1)) <= EYE_RING_RADIUS_MM / 1000.0) & (cen[:, 2] >= geom["centre_z"])
    f = mesh.F[zone]
    e = np.linalg.norm(np.concatenate([mesh.P[f[:, 1]] - mesh.P[f[:, 0]], mesh.P[f[:, 2]] - mesh.P[f[:, 1]]]), axis=1) * 1000.0 if len(f) else np.zeros(0)
    measured_edge = float(np.median(e)) if len(e) else float("nan")
    declared = mesh.info.get("region_cell_m", {}).get("eye")
    declared_mm = None if declared is None else declared * 1000.0
    op = geom["narrowest_opening_mm"]
    cells_declared = None if declared_mm is None else op / declared_mm
    cells_measured = op / measured_edge if measured_edge == measured_edge and measured_edge > 0 else None
    cands = [c for c in (cells_declared, cells_measured) if c is not None]
    cells = min(cands) if cands else None
    return {"head_box_triangles": n_box, "legacy_cube_triangles": n_cube, "eye_ring_triangles": int(len(f)), "eye_cell_declared_mm": None if declared_mm is None else round(declared_mm, 4),
            "eye_edge_median_measured_mm": round(measured_edge, 4) if measured_edge == measured_edge else None, "narrowest_eye_opening_mm": op,
            "eye_cells_declared": None if cells_declared is None else round(cells_declared, 3), "eye_cells_measured": None if cells_measured is None else round(cells_measured, 3),
            "eye_cells": None if cells is None else round(cells, 3), "meets_head_box_floor": n_box >= FLOOR_HEAD_BOX_TRIANGLES, "meets_eye_floor": cells is not None and cells >= FLOOR_EYE_CELLS,
            "meets_floor": n_box >= FLOOR_HEAD_BOX_TRIANGLES and cells is not None and cells >= FLOOR_EYE_CELLS, "region_triangles": region_triangle_counts(mesh, geom)}


def region_triangle_counts(mesh, geom) -> dict:
    reg = region_ids(mesh.P[mesh.F].mean(1), geom)
    return {n: int((reg == i).sum()) for i, n in enumerate(REGION_NAMES)}


def enforce_floor(report, cid="carrier") -> None:
    """Refuse a positive that fails EITHER term of the floor."""
    bad = []
    if not report["meets_head_box_floor"]:
        bad.append(f"{report['head_box_triangles']} triangles in the declared head box < {FLOOR_HEAD_BOX_TRIANGLES}")
    if not report["meets_eye_floor"]:
        bad.append(f"{report['eye_cells']} cells across the narrowest eye opening < {FLOOR_EYE_CELLS}")
    if bad:
        raise FeatureWeightedRefused(f"{cid}: refused as a positive: " + "; ".join(bad))


# ============================================================ the declared carriers (declared BEFORE any build; hashed with the control set)
FW_BASE_ID = "FW1_fw_a_52k_seed11"
_FW_SPECS = (
    {"id": FW_BASE_ID, "polarity": "positive", "profile": "fw-a", "target": 52_000, "seed": 11,
     "description": "FEATURE-WEIGHTED derivation positive FW1: profile fw-a (eye 0.55, mouth 0.65, cheeks/forehead/jaw 0.80, head_other 1.0, body 3.0), 52,000 vertices, seed 11; also the base the negatives are rebuilt from"},
    {"id": "FW2_fw_b_37k_seed22", "polarity": "positive", "profile": "fw-b", "target": 37_000, "seed": 22,
     "description": "FEATURE-WEIGHTED derivation positive FW2: profile fw-b (eye 0.50, mouth 0.60, cheeks 0.70, forehead 0.90, jaw 0.75, head_other 1.2, body 3.5), 37,000 vertices, seed 22: the low-budget end of the declared range"},
    {"id": "FW3_fw_c_50k_seed33_heldout", "polarity": "retired_heldout", "profile": "fw-c", "target": 50_000, "seed": 33,
     "description": "INDEPENDENT HELD-OUT positive FW3: its own weighting profile fw-c (eye 0.60, mouth 0.55, cheeks 0.85, forehead 0.70, jaw 0.90, head_other 0.9, body 2.5) and seed 33, 50,000 vertices; never measured until the derivation is frozen and hashed (Phase 2). RETIRED in Phase 3: its numbers on the open keys were seen before the Phase 3 negatives and keys were designed, so it is no longer a clean held-out; it stays a recorded row"},
    {"id": "FW4_fw_d_45k_seed44_heldout", "polarity": "retired_heldout", "profile": "fw-d", "target": 45_000, "seed": 44,
     "description": "Phase 3 held-out positive FW4: profile fw-d (eye 0.52, mouth 0.62, cheeks 0.75, forehead 0.75, jaw 0.85, head_other 1.10, body 3.2), seed 44, 45,000 vertices; measured once against the Phase 3 limits. RETIRED in Phase 4: its numbers on the open keys were seen before the Phase 4 keys, controls and dispositions were designed, so it is no longer a clean held-out; it stays a recorded row and takes no part in the Phase 4 derivation"},
    {"id": "FW5_fw_e_46k_seed45_heldout", "polarity": "heldout", "profile": "fw-e", "target": 46_000, "seed": 45,
     "description": "FRESH HELD-OUT positive FW5 (Phase 4): profile fw-e (eye 0.54, mouth 0.58, cheeks 0.78, forehead 0.82, jaw 0.80, head_other 1.05, body 3.4), seed 45, 46,000 vertices; declared and hashed BEFORE it is built; measured exactly once against the frozen limits with no threshold change"},
)


def control_specs() -> list:
    return [dict(s) for s in _FW_SPECS]


def repo_root_of(file) -> str:
    return str(Path(file).resolve().parents[1])


def build_mesh(S, spec, geom):
    """Build one declared carrier topology and its floor facts.  Returns (CarrierMesh with info['floor'] set, floor report)."""
    mesh = decimate_feature_weighted(S, target_vertices=spec["target"], profile=spec["profile"], seed=spec["seed"], geom=geom)
    rep = floor_report(mesh, geom)
    mesh.info["floor"] = rep
    return mesh, rep


def declaration(repo_root) -> dict:
    """Everything declared before any build: the head box, the floor, the density map, the profiles and the carriers, with their hashes."""
    g = load_geometry(repo_root)
    d = {"schema": "relay-featureweighted-declaration/1", "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "head_box": head_box_declaration(g), "floor": floor_declaration(), "profiles": PROFILES,
         "carriers": control_specs(), "legacy_rows": "G01, G02, P1, P4, X01: uniform clustering, recorded history, not in this derivation"}
    d["head_box_sha256"] = canon(d["head_box"])
    d["floor_sha256"] = canon(d["floor"])
    d["profiles_sha256"] = canon(PROFILES)
    d["carriers_sha256"] = canon(d["carriers"])
    d["declaration_sha256"] = canon({k: v for k, v in d.items() if k != "declaration_sha256"})
    return d


# ============================================================ build-only CLI (Phase 1 timing; no measurement, no derivation)
def _build_cli(argv=None) -> int:
    import argparse
    import sys
    import threading
    import time
    ap = argparse.ArgumentParser(description="Build ONE declared feature-weighted carrier (reconstruct + emit GLB); no measurement.")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--id", default=FW_BASE_ID)
    ap.add_argument("--heartbeat-s", type=float, default=60.0)
    a = ap.parse_args(argv)
    from tools import relay_fidelity_carrier_control as K
    spec = next((s for s in K.control_table(None, None) if s["id"] == a.id), None)
    if spec is None or not spec.get("profile"):
        print(f"REFUSED: {a.id!r} is not a declared feature-weighted carrier", file=sys.stderr)
        return 2
    out = Path(a.out_dir) / a.id
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    state = {"phase": "source surface"}
    stop = threading.Event()

    def beat():
        while not stop.wait(a.heartbeat_s):
            print(f"[heartbeat] {int(time.time() - t0)} s elapsed; phase={state['phase']}", flush=True)
    threading.Thread(target=beat, daemon=True).start()
    try:
        S = CB.SourceSurface.from_glb(a.source)
        t_surface = time.time() - t0
        state["phase"] = "decimate + reconstruct"
        st = CB.Settings(max_distance=K.MAX_DISTANCE, atlas_size=4096, normal_mode="stored")
        t1 = time.time()
        pack = K.build_good(S, {**spec}, st, print)
        t_build = time.time() - t1
        state["phase"] = "emit glb"
        t2 = time.time()
        glb = out / "carrier.glb"
        sha = pack.emit(glb, {"synthetic_control": True, "calibration": True, "control_id": a.id, "label": "calibration/synthetic-control", "not_a_relay_candidate": True, "build_only": True})
        t_emit = time.time() - t2
    except FeatureWeightedRefused as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    finally:
        stop.set()
    rec = {"id": a.id, "glb_sha256": sha, "glb_bytes": glb.stat().st_size, "floor": pack.mesh.info.get("floor"), "head_density": K.head_density(pack.mesh),
           "timings_s": {"source_surface": round(t_surface, 1), "decimate": pack.timings.get("decimate_s"), "reconstruct": pack.timings.get("reconstruct_s"), "build_total": round(t_build, 1),
                         "emit": round(t_emit, 1), "wall": round(time.time() - t0, 1)}, "spec": K.spec_params(spec), "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "measured": False,
           "note": "BUILD ONLY: nothing was measured and no limit was derived"}
    (out / "build.json").write_text(json.dumps(rec, indent=1, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(rec, indent=1, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(_build_cli())
