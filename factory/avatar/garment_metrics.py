"""Host-side UV measurements for the garment-construction record (pure numpy/scipy on arrays extracted by blender_scripts/qa/lordz_garment_extract.py):

  overlap_texels            texels owned by more than one triangle in the visible layout (the hidden-inner-wall swatch is counted separately and is explained);
  island_count, padding     connected UV islands (faces sharing an edge with identical UVs) and the smallest gap between two islands in texels;
  texel_density_per_m2      UV texels per square metre of visible surface, area-weighted;
  texel_density_cv          the spread of the per-face density (area-weighted coefficient of variation).

`visible` excludes faces whose UVs all lie in the reserved swatch corner (u and v >= `hidden_uv_min`): the hidden inner wall of a solid garment.  No measurement here writes a file."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt


def _raster(uv_px, N):
    """(tri id map, overlap texel count) for triangles given in pixel coordinates (N x N); texel centres at +0.5, interior overlaps only."""
    tid = np.full((N, N), -1, np.int32)
    over = 0
    for t in range(len(uv_px)):
        a, b, c = uv_px[t]
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(area) < 1e-12:
            continue
        x0, x1 = max(int(np.ceil(min(a[0], b[0], c[0]) - 0.5)), 0), min(int(np.floor(max(a[0], b[0], c[0]) - 0.5)), N - 1)
        y0, y1 = max(int(np.ceil(min(a[1], b[1], c[1]) - 0.5)), 0), min(int(np.floor(max(a[1], b[1], c[1]) - 0.5)), N - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = (np.arange(y0, y1 + 1) + 0.5)[:, None]
        w0 = ((b[0] - xs) * (c[1] - ys) - (c[0] - xs) * (b[1] - ys)) / area
        w1 = ((c[0] - xs) * (a[1] - ys) - (a[0] - xs) * (c[1] - ys)) / area
        w2 = 1.0 - w0 - w1
        m = (w0 > 1e-6) & (w1 > 1e-6) & (w2 > 1e-6)
        if not m.any():
            continue
        sub = tid[y0:y1 + 1, x0:x1 + 1]
        over += int((m & (sub >= 0)).sum())
        sub[m & (sub < 0)] = t
    return tid, over


def islands(tris, uv):
    """island id per triangle: triangles sharing a mesh edge AND identical UVs along it belong to one UV island."""
    n = len(tris)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    edge = {}
    for t in range(n):
        for k in range(3):
            va, vb = int(tris[t][k]), int(tris[t][(k + 1) % 3])
            ua, ub = tuple(np.round(uv[t][k], 6)), tuple(np.round(uv[t][(k + 1) % 3], 6))
            key = (min(va, vb), max(va, vb))
            sig = (ua, ub) if va < vb else (ub, ua)
            edge.setdefault(key, []).append((t, sig))
    for lst in edge.values():
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                if lst[i][1] == lst[j][1]:
                    ra, rb = find(lst[i][0]), find(lst[j][0])
                    if ra != rb:
                        parent[ra] = rb
    roots = {}
    return np.array([roots.setdefault(find(t), len(roots)) for t in range(n)])


def uv_metrics(verts, tris, uv, N=2048, hidden_uv_min=0.99, padding_search=12) -> dict:
    """UV measurements of one garment.  `uv` (m,3,2) in Blender V-up convention (the V flip does not change any of these)."""
    uv = np.asarray(uv, float)
    tris = np.asarray(tris)
    hidden = (uv[:, :, 0] >= hidden_uv_min).all(1) & (uv[:, :, 1] >= hidden_uv_min).all(1)
    vis = ~hidden
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    area3 = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    px = uv * N
    area_px = 0.5 * np.abs((px[:, 1, 0] - px[:, 0, 0]) * (px[:, 2, 1] - px[:, 0, 1]) - (px[:, 2, 0] - px[:, 0, 0]) * (px[:, 1, 1] - px[:, 0, 1]))
    ok = vis & (area3 > 1e-12) & (area_px > 1e-9)
    dens = area_px[ok] / area3[ok]
    w = area3[ok]
    mean = float((dens * w).sum() / w.sum()) if len(dens) else 0.0
    cv = float(np.sqrt(((dens - mean) ** 2 * w).sum() / w.sum()) / mean) if mean > 0 else 0.0
    tid, over = _raster(px[vis], N)
    vis_idx = np.nonzero(vis)[0]
    isl = islands(tris[vis], uv[vis])
    idmap = np.where(tid >= 0, isl[np.clip(tid, 0, len(isl) - 1)], -1) if len(isl) else np.full((N, N), -1)
    reach, pad = int(padding_search), float(padding_search)
    for i in range(int(isl.max()) + 1 if len(isl) else 0):
        ys, xs = np.nonzero(idmap == i)
        if not len(ys):
            continue
        y0, y1, x0, x1 = max(int(ys.min()) - reach, 0), min(int(ys.max()) + reach + 1, N), max(int(xs.min()) - reach, 0), min(int(xs.max()) + reach + 1, N)
        crop = idmap[y0:y1, x0:x1]
        d = distance_transform_edt(crop != i)
        other = (crop >= 0) & (crop != i)
        if other.any():
            pad = min(pad, float(d[other].min()))
    return {"n_visible_faces": int(vis.sum()), "hidden_swatch_faces": int(hidden.sum()), "overlap_texels": int(over), "island_count": int(isl.max() + 1) if len(isl) else 0, "padding_texels_min": float(pad),
            "texel_density_per_m2": mean * 1.0, "texel_density_cv": cv, "atlas_px": N}
