"""Functional-eye source classification and routing (pure host code, no Blender).

A Meshy source either carries REAL eyeball geometry (separate, closed, near-spherical eye meshes
-> preserve and validate them) or only PAINTED eyes on the face texture (-> author clean eyeballs,
sockets and lids). The painted facial-eye patch is NEVER projected around a sphere: that method
produced the rejected Relay candidate 9b97fde0 (radial streaking, polar stretch, blurred iris).

    cls = classify_glb(path)                       # REAL_EYEBALL_GEOMETRY | PAINTED_EYE_WITHOUT_EYEBALL
    route = route_for(cls)                         # the stage plan + the forbidden methods
    require_clean_texture_method(cls, method)      # raises RoutingRefused on patch projection
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

REAL = "REAL_EYEBALL_GEOMETRY"
PAINTED = "PAINTED_EYE_WITHOUT_EYEBALL"

#: texture methods that may never be used to texture an authored eyeball
FORBIDDEN_TEXTURE_METHODS = ("project_painted_patch", "polar_projection", "rejected_projected_eye_atlas",
                             "uv_transfer_from_face_patch")
#: the only accepted method: purpose-authored textures with a front-facing iris UV region
CLEAN_TEXTURE_METHOD = "authored_front_facing_iris_uv"

#: the rejected candidate, kept only as a must-fail fixture
REJECTED_CANDIDATE_SHA256 = "9b97fde0bec814d6c8bb81c5450e5f9633b3a4fe7c903471963ec9af8a177da7"
#: failure classes the rejected candidate must keep tripping (each needs a registered check)
MUST_FAIL_CLASSES = ("radial_texture_streaking", "excessive_uv_distortion", "incoherent_iris_pupil",
                     "jagged_eyelid_silhouette", "exposed_or_doubled_socket", "eyeball_lid_intersection",
                     "invalid_live_preview_framing")


class RoutingRefused(Exception):
    """The requested eye method is forbidden for this source classification."""


def _read_glb(path):
    b = Path(path).read_bytes()
    if b[:4] != b"glTF":
        raise ValueError(f"{path} is not a binary glTF")
    off, js, binchunk = 12, None, b""
    while off < len(b):
        n, t = struct.unpack_from("<II", b, off)
        body = b[off + 8: off + 8 + n]
        if t == 0x4E4F534A:
            js = json.loads(body)
        elif t == 0x004E4942:
            binchunk = body
        off += 8 + n
    return js, binchunk


def _positions(js, binchunk, mesh):
    pts = []
    for prim in mesh.get("primitives", []):
        acc = js["accessors"][prim["attributes"]["POSITION"]]
        bv = js["bufferViews"][acc["bufferView"]]
        stride = bv.get("byteStride") or 12
        base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        raw = np.frombuffer(binchunk, np.uint8, count=acc["count"] * stride, offset=base).reshape(acc["count"], stride)
        pts.append(raw[:, :12].copy().view("<f4").reshape(-1, 3))
    return np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)


def sphericity(points) -> dict:
    """Radial coefficient of variation about the least-squares sphere centre (0 = perfect sphere)."""
    p = np.asarray(points, float)
    if len(p) < 32:
        return {"n": len(p), "cv": 1.0, "radius": 0.0}
    A = np.c_[2 * p, np.ones(len(p))]
    sol = np.linalg.lstsq(A, (p ** 2).sum(1), rcond=None)[0]
    c = sol[:3]
    r = np.linalg.norm(p - c, axis=1)
    return {"n": len(p), "cv": float(r.std() / max(r.mean(), 1e-12)), "radius": float(r.mean())}


def eyeball_candidates(glb_path, max_cv=0.06):
    """Eye-named, separate, closed-enough, near-spherical meshes of plausible size (relative to the model)."""
    js, binchunk = _read_glb(glb_path)
    meshes = {i: m for i, m in enumerate(js.get("meshes", []))}
    allpts = [_positions(js, binchunk, m) for m in meshes.values()]
    allpts = [a for a in allpts if len(a)]
    top = np.concatenate(allpts) if allpts else np.zeros((0, 3))
    height = float(np.ptp(top, axis=0).max()) if len(top) else 0.0
    out = []
    for node in js.get("nodes", []):
        mi = node.get("mesh")
        name = str(node.get("name", "")) + " " + str(meshes.get(mi, {}).get("name", ""))
        if mi is None or "eye" not in name.lower() or "brow" in name.lower() or "lash" in name.lower():
            continue
        s = sphericity(_positions(js, binchunk, meshes[mi]))
        rel = 2 * s["radius"] / height if height else 0.0
        if s["cv"] <= max_cv and 0.003 <= rel <= 0.08:
            out.append({"node": node.get("name"), **s, "relative_diameter": rel})
    return out


def classify_glb(glb_path) -> str:
    """REAL when two or more separate spherical eyeballs exist (one per side), else PAINTED."""
    return REAL if len(eyeball_candidates(glb_path)) >= 2 else PAINTED


def route_for(classification: str) -> dict:
    if classification == REAL:
        return {"classification": REAL, "plan": ["preserve_eyeballs", "validate_eyeballs", "author_aperture_socket_lids",
                                                  "verify_blink_and_look"],
                "forbidden_texture_methods": list(FORBIDDEN_TEXTURE_METHODS)}
    if classification == PAINTED:
        return {"classification": PAINTED, "plan": ["author_clean_eyeballs", "author_sockets_and_lids",
                                                     "preserve_eyeliner_surface", "author_clean_textures",
                                                     "verify_blink_and_look"],
                "texture_method": CLEAN_TEXTURE_METHOD,
                "forbidden_texture_methods": list(FORBIDDEN_TEXTURE_METHODS)}
    raise RoutingRefused(f"unknown eye classification {classification!r}; refusing rather than guessing")


def require_clean_texture_method(classification: str, method: str) -> str:
    """Refuse patch projection for ANY classification; PAINTED sources must use the clean authored method."""
    if method in FORBIDDEN_TEXTURE_METHODS:
        raise RoutingRefused(f"texture method {method!r} is forbidden: the painted facial-eye patch is never "
                             f"projected around a sphere (rejected Relay candidate 9b97fde0)")
    if classification == PAINTED and method != CLEAN_TEXTURE_METHOD:
        raise RoutingRefused(f"{classification} sources must use {CLEAN_TEXTURE_METHOD!r}, not {method!r}")
    route_for(classification)
    return method
