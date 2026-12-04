"""Shared helpers for the BASE-v1 authoring scripts (retarget, cut, join) - imported by path, not an addon.

Frames: Lord Z (approved body b328e382) is z-up, metres, facing -Y; the Body A template is z-up, metres, facing -Y with its own fitted skeleton.  `NAME_MAP` maps template bone names to Lord Z bone names.
"""
import json
import math

import numpy as np

NAME_MAP = {"Hips": "Hips", "Spine": "Spine", "Chest": "Chest", "UpperChest": "UpperChest", "Neck": "Neck", "Head": "Head"}
for _s, _side in ((".L", "Left"), (".R", "Right")):
    NAME_MAP.update({f"Shoulder{_s}": f"{_side}Shoulder", f"UpperArm{_s}": f"{_side}UpperArm", f"LowerArm{_s}": f"{_side}LowerArm", f"Hand{_s}": f"{_side}Hand",
                     f"UpperLeg{_s}": f"{_side}UpperLeg", f"LowerLeg{_s}": f"{_side}LowerLeg", f"Foot{_s}": f"{_side}Foot", f"Toe{_s}": f"{_side}Toes"})


def rot_between(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def retarget(V, W, bones, tmpl_skel, target_bones, lateral=None, lat_limits=(0.85, 1.30)):
    """Linear-blend retarget of the template: per template bone an anisotropic transform (rotate the bone direction onto the target's, scale along the bone by the length ratio, laterally by `lateral[bone]` or
    the length ratio clamped to lat_limits), blended by the template's own weights.  Returns (V', per-bone info)."""
    info = {}
    out = np.zeros_like(V)
    wsum = np.zeros(len(V))
    for bi, b in enumerate(bones):
        tgt = NAME_MAP.get(b)
        if tgt is None or tgt not in target_bones or b not in tmpl_skel:
            continue
        th, tt = np.array(tmpl_skel[b]["head"], float), np.array(tmpl_skel[b]["tail"], float)
        gh, gt = np.array(target_bones[tgt]["head"], float), np.array(target_bones[tgt]["tail"], float)
        tl, gl = np.linalg.norm(tt - th), np.linalg.norm(gt - gh)
        if tl < 1e-6 or gl < 1e-6:
            continue
        ta, ga = (tt - th) / tl, (gt - gh) / gl
        R = rot_between(ta, ga)
        s_len = gl / tl
        s_lat = (lateral or {}).get(b, min(max(s_len, lat_limits[0]), lat_limits[1]))
        w = W[:, bi].astype(float)
        sel = w > 1e-6
        q = V[sel] - th
        along = np.outer(q @ ta, ta)
        lat = q - along
        q2 = along * s_len + lat * s_lat
        out[sel] += w[sel, None] * (gh + q2 @ R.T)
        wsum[sel] += w[sel]
        info[b] = {"target": tgt, "s_len": round(float(s_len), 4), "s_lat": round(float(s_lat), 4), "rot_deg": round(math.degrees(math.acos(max(-1, min(1, float(ta @ ga))))), 2)}
    missing = wsum < 1e-6
    out[~missing] /= wsum[~missing, None]
    out[missing] = V[missing]
    return out, info, int(missing.sum())
