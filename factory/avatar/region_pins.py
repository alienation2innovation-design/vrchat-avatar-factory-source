"""Input-ring pins (opening order A1, generalised): a region's input ring is a neighbour's ring, vertex for vertex, and the plan records which neighbour candidate it was read from.

A pin = {name, candidate_sha256, current_source {path, key}, export_path, export_sha256, ring_ids, ring_sha256, ring_vertices}.  `pin_problems` makes the plan INVALID when the neighbour's current candidate (read from
`current_source`) is no longer the pinned one, when the export bytes changed, or when the ring re-read from the export no longer hashes to the recorded one - a detector, not a convention.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from factory.avatar import neck_region as N


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read_key(path, key):
    d = json.loads(Path(path).read_text("utf-8"))
    for k in key:
        d = d[k]
    return d


def pin_from_export(name, export_npz, ring_ids, *, current_source, candidate_sha256=None) -> dict:
    """Pin ring `ring_ids` (vertex ids into the export) of the neighbour export `export_npz`.  `current_source` = {path, key}: where the neighbour's CURRENT candidate sha256 is recorded."""
    z = np.load(export_npz)
    ids = [int(i) for i in ring_ids]
    pts = z["V"].astype(np.float64)[np.asarray(ids)]
    sha = candidate_sha256 or _read_key(current_source["path"], current_source["key"])
    return {"name": name, "candidate_sha256": sha, "current_source": {"path": str(current_source["path"]), "key": list(current_source["key"])}, "export_path": str(export_npz), "export_sha256": _sha(export_npz),
            "ring_ids": ids, "ring_sha256": N.ring_sha256(pts), "ring_vertices": len(ids), **_first_row(z, ids)}


def _first_row(z, ids) -> dict:
    """Part D D2: the neighbour's own first-row offset and count at this ring, recorded on the pin so the region built against it uses the same offset (join_offset_ratio <= 1.1)."""
    fr = N.first_row_offset(z["V"].astype(np.float64), z["F"].reshape(-1, 3).astype(np.int64), ids)
    return {"first_row_offset_m": fr["offset_m"], "first_row_count": fr["count"]}


def pin_points(pin) -> np.ndarray:
    z = np.load(pin["export_path"])
    return z["V"].astype(np.float64)[np.asarray(pin["ring_ids"], np.int64)]


def pin_problems(pins) -> list:
    out = []
    if not pins:
        return ["no input pin: a dependent region's input ring must be pinned to its neighbour's candidate"]
    for p in pins:
        nm = p.get("name", "?")
        try:
            current = _read_key(p["current_source"]["path"], p["current_source"]["key"])
        except Exception as exc:                                                    # noqa: BLE001
            out.append(f"pin {nm}: the neighbour's current candidate is unreadable ({exc})")
            continue
        if current != p.get("candidate_sha256"):
            out.append(f"pin {nm}: read from neighbour candidate {str(p.get('candidate_sha256'))[:12]}, the current one is {str(current)[:12]}: the plan is invalid until it is re-read")
            continue
        if not Path(p["export_path"]).is_file() or _sha(p["export_path"]) != p.get("export_sha256"):
            out.append(f"pin {nm}: the neighbour export on disk is not the export the ring was read from")
            continue
        if N.ring_sha256(pin_points(p)) != p.get("ring_sha256"):
            out.append(f"pin {nm}: the ring re-read from the neighbour export does not hash to the recorded ring")
    return out


def ring_ids_from_rings_json(rings_json, name):
    return json.loads(Path(rings_json).read_text("utf-8"))[name]["loop"]


def torso_loop_ids(export_npz, *, plane_z=None, near=None, radius=None, tol_m=1e-6):
    """Ids of the torso export's boundary loop that lies on z = plane_z (hips) or whose centroid is within `radius` of `near` (the tail root)."""
    z = np.load(export_npz)
    V = z["V"].astype(np.float64)
    F = z["F"].reshape(-1, 3).astype(np.int64)
    loops = N.boundary_loops(F)
    cands = []
    for lp in loops:
        P = V[np.asarray(lp)]
        if plane_z is not None and float(np.abs(P[:, 2] - plane_z).max()) < tol_m:
            cands.append((lp, P))
        elif near is not None and float(np.linalg.norm(P.mean(axis=0) - np.asarray(near, float))) < radius:
            cands.append((lp, P))
    return cands
