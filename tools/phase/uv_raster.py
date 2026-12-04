"""Pure numpy helpers shared by the texture writers and their independent measurements: rasterise the UV footprint of a set of faces, and apply a product skin-hue rule to texels.  No bpy import, avatar-agnostic.

    footprint(uvs_per_face, W, H, slop=0.02)  -> bool mask (H, W): texels covered by the faces' UV triangles (rows are image rows, v up)
    components(mask)                         -> list of [(y, x), ...] 4-connected texel groups (one per UV island)
    dilate(mask, n)                          -> mask grown by n texels (the gutter a bilinear sample reads at a seam)
    off_hue(px, hue_rule)                    -> bool (H, W): texels that break the rule {"order": ["B","R","G"], "min_step": [15, 8]}
"""
from __future__ import annotations

import numpy as np

CH = {"R": 0, "G": 1, "B": 2}


def footprint(uvs_per_face, W, H, slop=0.02):
    mask = np.zeros((H, W), bool)
    for uv in uvs_per_face:
        uv = np.asarray(uv, float)
        for k in range(1, len(uv) - 1):
            t = np.array([uv[0], uv[k], uv[k + 1]]) * np.array([W - 1, H - 1])
            x0, x1 = int(np.floor(t[:, 0].min())), int(np.ceil(t[:, 0].max()))
            y0, y1 = int(np.floor(t[:, 1].min())), int(np.ceil(t[:, 1].max()))
            x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            d = (t[1, 1] - t[2, 1]) * (t[0, 0] - t[2, 0]) + (t[2, 0] - t[1, 0]) * (t[0, 1] - t[2, 1])
            if abs(d) < 1e-9:
                continue
            a = ((t[1, 1] - t[2, 1]) * (gx - t[2, 0]) + (t[2, 0] - t[1, 0]) * (gy - t[2, 1])) / d
            b = ((t[2, 1] - t[0, 1]) * (gx - t[2, 0]) + (t[0, 0] - t[2, 0]) * (gy - t[2, 1])) / d
            mask[y0:y1 + 1, x0:x1 + 1] |= (a >= -slop) & (b >= -slop) & (1 - a - b >= -slop)
    return mask


def components(mask):
    ys, xs = np.nonzero(mask)
    pts = set(zip(ys.tolist(), xs.tolist()))
    seen, out = set(), []
    for pt in pts:
        if pt in seen:
            continue
        stack, members = [pt], []
        seen.add(pt)
        while stack:
            y, x = stack.pop()
            members.append((y, x))
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in pts and q not in seen:
                    seen.add(q)
                    stack.append(q)
        out.append(members)
    return out


def dilate(mask, n=1):
    m = mask.copy()
    for _ in range(int(n)):
        g = m.copy()
        g[1:, :] |= m[:-1, :]
        g[:-1, :] |= m[1:, :]
        g[:, 1:] |= m[:, :-1]
        g[:, :-1] |= m[:, 1:]
        m = g
    return m


def off_hue(px, hue_rule):
    """True where a texel breaks the product's skin hue: channel order hue_rule['order'][0] > [1] > [2] by at least the two min steps."""
    o = [CH[c] for c in hue_rule["order"]]
    s0, s1 = hue_rule["min_step"]
    px = np.asarray(px, float)
    return ~((px[..., o[0]] - px[..., o[1]] >= s0) & (px[..., o[1]] - px[..., o[2]] >= s1))
