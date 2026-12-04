"""Host-side preparation for tools/phase/face_author.py (numpy, scipy, cv2): everything that does not need Blender.

  eye_outline(flat_front_png, ...)      the painted eye of each side from a FLAT, texture-only ORTHOGRAPHIC front render of the head (pixel -> avatar frame is the render's own scale), as the convex hull of the iris-coloured pixels and the dark pixels
                                        attached to them (so the pupil and the lash line are covered), dilated a few pixels
  lid_grid(poly_xz, spacing_m)           a Delaunay grid inside that outline: node positions in the front plane, the position each node takes on the upper lid line (the collapsed state), a 0..1 coordinate down the opening, the triangles
  swatch(albedo, normal, ...)            copies of the albedo and the normal map with a row of texel cells in an UNUSED corner of the UV layout (skin lid L, lash black, teeth, tongue, cavity, skin lid R) and a flat normal under them
The product supplies the colours and the eye colour thresholds; nothing here names an avatar."""
from __future__ import annotations

import json

import numpy as np


def eye_outline(png, centre_z, scale_m_per_px, green=(25, 60), dark_sum=170, grow=16, min_px=3000, hull_dilate_px=4):
    import cv2
    from scipy import ndimage as ndi
    im = cv2.imread(png)
    h, w = im.shape[:2]
    b, g, r = [im[..., i].astype(int) for i in range(3)]
    iris = (g > r + green[0]) & (g > b + green[1])
    dark = (r + g + b) < dark_sum
    lab, n = ndi.label(ndi.binary_dilation(iris, iterations=3))
    out = {}
    for k in range(1, n + 1):
        m = lab == k
        if m.sum() < min_px:
            continue
        ys, xs = np.nonzero(m)
        side = "L" if xs.mean() > w / 2 else "R"
        core = ndi.binary_closing(m | (dark & ndi.binary_dilation(m, iterations=grow)), iterations=8)
        l2, _ = ndi.label(core)
        core = l2 == l2[int(ys.mean()), int(xs.mean())]
        cnts, _ = cv2.findContours(core.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)[:, 0, :].astype(float)
        d = hull - hull.mean(0)
        hull = hull + d / np.linalg.norm(d, axis=1, keepdims=True) * hull_dilate_px
        x = (hull[:, 0] - w / 2) * scale_m_per_px
        z = centre_z - (hull[:, 1] - h / 2) * scale_m_per_px
        out[side] = np.stack([x, z], 1)
    return out


def _inside(poly, p):
    x, y = p
    ok = False
    j = len(poly) - 1
    for i in range(len(poly)):
        if ((poly[i, 1] > y) != (poly[j, 1] > y)) and (x < (poly[j, 0] - poly[i, 0]) * (y - poly[i, 1]) / (poly[j, 1] - poly[i, 1]) + poly[i, 0]):
            ok = not ok
        j = i
    return ok


def lid_grid(poly, spacing_m):
    from scipy.spatial import Delaunay
    poly = np.asarray(poly, float)
    c2 = poly.mean(0)
    w_, v_ = np.linalg.eigh(np.cov((poly - c2).T))
    a1, a2 = v_[:, 1], v_[:, 0]
    if a2[1] < 0:
        a2 = -a2                                                           # a2 points up (+z)
    bpts = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        k = max(1, int(np.linalg.norm(b - a) / spacing_m))
        bpts += [a + (b - a) * (t / k) for t in range(k)]
    bpts = np.array(bpts)
    gx = np.arange(poly[:, 0].min(), poly[:, 0].max(), spacing_m)
    gz = np.arange(poly[:, 1].min(), poly[:, 1].max(), spacing_m)
    inner = np.array([(x, z) for x in gx for z in gz if _inside(poly, (x, z)) and np.min(np.linalg.norm(bpts - (x, z), axis=1)) > 0.5 * spacing_m])
    nodes = np.vstack([bpts, inner])
    tri = Delaunay(nodes)
    keep = [t.tolist() for t in tri.simplices if _inside(poly, nodes[t].mean(0))]
    uh = np.stack([(nodes - c2) @ a1, -((nodes - c2) @ a2)], 1)                # h grows downward
    dense = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        dense += [np.array([(a + (b - a) * t - c2) @ a1, -((a + (b - a) * t - c2) @ a2)]) for t in np.linspace(0, 1, 12, endpoint=False)]
    dense = np.array(dense)
    edges = np.linspace(dense[:, 0].min() - 1e-9, dense[:, 0].max() + 1e-9, 14)
    tu, th = [], []
    for k in range(13):
        m = (dense[:, 0] >= edges[k]) & (dense[:, 0] < edges[k + 1])
        if m.any():
            tu.append(dense[m, 0].mean())
            th.append(dense[m, 1].min())
    htop = np.interp(uh[:, 0], tu, th)
    tops = c2 + np.outer(uh[:, 0], a1) + np.outer(-htop, a2)
    t = (uh[:, 1] - uh[:, 1].min()) / max(uh[:, 1].max() - uh[:, 1].min(), 1e-9)
    return {"nodes_xz": nodes.tolist(), "top_xz": tops.tolist(), "t": t.tolist(), "tris": keep}


def regrid_eye(nodes_xz, dilate_m, spacing_m=None, tip_gain=0.0):
    """A lid patch that covers the painted outline's dark rim: the convex hull of an existing patch (the outline IS a convex hull), pushed out from its centroid by dilate_m, re-gridded.  Each node also carries edge_d, its distance to the patch
    boundary, which the author uses to feather the raised height to zero at the border (no step against the surrounding skin)."""
    from scipy.spatial import ConvexHull, cKDTree
    nodes = np.asarray(nodes_xz, float)
    if spacing_m is None:
        d, _ = cKDTree(nodes).query(nodes, k=2)
        spacing_m = float(np.median(d[:, 1]))
    hull = nodes[ConvexHull(nodes).vertices]
    c = hull.mean(0)
    dv = hull - c
    u = dv / np.linalg.norm(dv, axis=1, keepdims=True)
    major = np.linalg.eigh(np.cov(dv.T))[1][:, 1]
    hull = hull + u * (dilate_m * (1.0 + tip_gain * np.abs(u @ major)))[:, None]       # the painted liner trails out past the hull at the eye's two tips: dilate more along the major axis
    g = lid_grid(hull, spacing_m)
    n2 = np.asarray(g["nodes_xz"], float)
    seg = [(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))]
    def dist(p):
        best = 1e9
        for a, b in seg:
            ab = b - a
            t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
            best = min(best, float(np.linalg.norm(p - (a + t * ab))))
        return best
    g["edge_d"] = [dist(p) for p in n2]
    g["polygon_xz"] = hull.tolist()
    g["spacing_m"] = spacing_m
    return g


CELLS = ("lid_L", "lash", "teeth", "tongue", "cavity", "lash_R", "lid_R")


def swatch(albedo_png, normal_png, albedo_out, normal_out, x0, y0, cell, colors):
    """colors: {cell name: (r, g, b)} for CELLS; refuses when the block overlaps used UV space is the CALLER's check (occupancy is computed from the mesh)."""
    from PIL import Image
    a = np.asarray(Image.open(albedo_png).convert("RGB")).copy()
    n = np.asarray(Image.open(normal_png).convert("RGB")).copy()
    for i, name in enumerate(CELLS):
        a[y0:y0 + cell, x0 + i * cell:x0 + (i + 1) * cell] = colors[name]
        n[y0:y0 + cell, x0 + i * cell:x0 + (i + 1) * cell] = (128, 128, 255)
    Image.fromarray(a).save(albedo_out)
    Image.fromarray(n).save(normal_out)
