# factory/preserve/snapshot.py
"""Sealed digests of the PROTECTED coordinate set, before and after every
vertex-moving operation (spec 3.7 item 3)."""
from __future__ import annotations

import hashlib

import numpy as np

QUANTUM_M = 1e-6
#: the same number as blender_scripts/authoring/motion/region_contract.py
IMMUTABLE_MAX_DISPLACEMENT_MM = 0.01


def protected_snapshot(coords, indices) -> str:
    co = np.asarray(coords, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64)
    q = np.round(co[idx] / QUANTUM_M).astype(np.int64)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(idx).tobytes())
    h.update(np.ascontiguousarray(q).tobytes())
    return h.hexdigest()


def max_displacement_mm(before, after, indices) -> float:
    b = np.asarray(before, dtype=np.float64); a = np.asarray(after, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return 0.0
    return float(np.linalg.norm(a[idx] - b[idx], axis=1).max() * 1000.0)
