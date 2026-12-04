"""Geometry of a cavity BAG (pure numpy, no Blender): the loops that replace a fan-shaped cavity, their faces, and the checks a bag must pass.  Avatar-agnostic; every size is a parameter.

A mouth interior modelled as one triangle fan (lip ring -> one hub) is a cone with no volume: a tongue of any thickness pokes through its ceiling or floor, and near the corners the fan triangles are edge-on or back-facing (culled holes).  A bag is the
same ring followed by elliptical loops at increasing depth and a hub at the end: ring -> L1 -> L2 -> ... -> hub.  Each loop's half-width / half-height are the larger of (a scale of the ring's own extent in that key) and (an absolute minimum), so a closed
mouth still has room for the tongue and an open one grows with the opening.

    order_ring(ring_xyz, back)                    -> (order, theta): ring vertices sorted by angle around their centroid in the plane normal to `back`
    loop_points(theta, C, back, depth, W, H)      -> (n, 3) ellipse points at `depth` behind C
    bag_faces(n, n_loops)                         -> list of faces over indices [ring 0..n-1 | loop1 n..2n-1 | ... | hub]; consistent winding (orientation chosen by orient_faces)
    front_facing(verts, faces, cam)               -> fraction of faces whose normal faces `cam` (a camera inside/in front of the opening)
    signed_clearance(points, verts, faces)        -> per point: signed distance to the nearest face (positive on the normal's side)
"""
from __future__ import annotations

import numpy as np


def _frame(back):
    b = np.asarray(back, float)
    b = b / np.linalg.norm(b)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up, b))) > 0.9:
        up = np.array([0.0, 1.0, 0.0])
    ex = np.cross(up, b)
    ex /= np.linalg.norm(ex)
    ez = np.cross(b, ex)
    ez /= np.linalg.norm(ez)
    return b, ex, ez


def order_ring(ring_xyz, back):
    """Indices into ring_xyz sorted by angle around the ring's centroid in the plane normal to `back`, and the angles."""
    P = np.asarray(ring_xyz, float)
    b, ex, ez = _frame(back)
    C = P.mean(axis=0)
    d = P - C
    theta = np.arctan2(d @ ez, d @ ex)
    order = np.argsort(theta)
    return order, theta[order]


def ring_extent(ring_xyz, back):
    """(half_width, half_height) of the ring in the plane normal to `back`."""
    P = np.asarray(ring_xyz, float)
    b, ex, ez = _frame(back)
    d = P - P.mean(axis=0)
    return (float(d @ ex).max() - float(d @ ex).min()) / 2.0 if False else (float((d @ ex).max() - (d @ ex).min()) / 2.0, float((d @ ez).max() - (d @ ez).min()) / 2.0)


def loop_points(theta, C, back, depth, W, H, z_offset=0.0, ring_xyz=None, ellipse_blend=1.0, squareness=1.0, H_down=None):
    """Points of one loop: an ellipse (W, H) at `depth` behind C, blended with a SCALED COPY of the ring (its own shape stretched to W x H) by `ellipse_blend` (1 = ellipse, 0 = the ring's shape).  The first band behind the lips keeps
    the lip shape so its quads are a parallel extrusion (no twist at the mouth corners); deeper loops round off toward an ellipse."""
    b, ex, ez = _frame(back)
    C = np.asarray(C, float)
    th = np.asarray(theta, float)
    p = float(squareness)
    cx, sz = np.cos(th), np.sin(th)
    if p != 1.0:                                                                              # superellipse: p < 1 flattens floor and ceiling into a trough that holds a flat tongue
        cx, sz = np.sign(cx) * np.abs(cx) ** p, np.sign(sz) * np.abs(sz) ** p
    Hv = np.where(sz < 0, float(H_down) if H_down is not None else H, H)                      # the floor may be deeper than the ceiling without shifting the corners (no z offset at the lips)
    ell = np.outer(cx * W, ex) + np.outer(sz * Hv, ez)
    if ring_xyz is not None and ellipse_blend < 1.0:
        d = np.asarray(ring_xyz, float) - C[None, :]
        hw, hh = ring_extent(ring_xyz, back)
        dz = d @ ez
        Hs = np.where(dz < 0, float(H_down) if H_down is not None else H, H)
        shaped = np.outer((d @ ex) * (W / hw if hw > 0 else 0.0), ex) + np.outer(dz * (Hs / hh if hh > 0 else 0.0), ez)
        ell = ellipse_blend * ell + (1.0 - ellipse_blend) * shaped
    dep = np.asarray(depth, float)
    if dep.ndim == 0:
        dep = np.full(len(th), float(dep))
    return C[None, :] + np.outer(dep, b) + ez[None, :] * z_offset + ell


def bag_faces(n, n_loops):
    """Faces over the index layout [ring(n) | loop_1(n) | ... | loop_L(n) | hub]: quads between consecutive rings, triangles from the last loop to the hub."""
    faces = []
    rings = [list(range(k * n, (k + 1) * n)) for k in range(n_loops + 1)]
    hub = n * (n_loops + 1)
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            faces.append([a[i], a[j], b[j], b[i]])
    last = rings[-1]
    for i in range(n):
        faces.append([last[i], last[(i + 1) % n], hub])
    return faces


def face_normals(verts, faces):
    V = np.asarray(verts, float)
    out = np.zeros((len(faces), 3))
    for k, f in enumerate(faces):
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        nrm = np.cross(b - a, c - a)
        if len(f) == 4:
            nrm = nrm + np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[0]])
        ln = np.linalg.norm(nrm)
        out[k] = nrm / ln if ln > 0 else 0.0
    return out


def face_centres(verts, faces):
    V = np.asarray(verts, float)
    return np.array([V[f].mean(axis=0) for f in faces])


def front_facing(verts, faces, cam):
    """Fraction of faces whose normal points toward `cam`."""
    n = face_normals(verts, faces)
    c = face_centres(verts, faces)
    d = np.asarray(cam, float)[None, :] - c
    return float(((n * d).sum(axis=1) > 0).mean()) if len(faces) else 1.0


def orient_faces(verts, faces, cam):
    """Flip every face if fewer than half face the camera (one consistent orientation: the bag's inside)."""
    if front_facing(verts, faces, cam) < 0.5:
        return [list(reversed(f)) for f in faces]
    return [list(f) for f in faces]


def _tri_closest(p, a, b, c):
    """Closest point on triangle abc to p (Ericson, real-time collision detection)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return a + v * ab
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return a + w * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b)
    denom = 1.0 / (va + vb + vc)
    v, w = vb * denom, vc * denom
    return a + ab * v + ac * w


def signed_clearance(points, verts, faces):
    """Per point: distance to the nearest face of (verts, faces), signed by that face's normal (positive on the side the normal points to).  Brute force: for small face sets (tests, bags); Blender writers use a BVH."""
    V = np.asarray(verts, float)
    tris = []
    for f in faces:
        for j in range(1, len(f) - 1):
            tris.append((f[0], f[j], f[j + 1]))
    N = face_normals(V, [list(t) for t in tris])
    out = np.zeros(len(points))
    for k, p in enumerate(np.asarray(points, float)):
        best, bn = None, None
        for t, nrm in zip(tris, N):
            q = _tri_closest(p, V[t[0]], V[t[1]], V[t[2]])
            d = float(np.linalg.norm(p - q))
            if best is None or d < best:
                best, bn = d, (p - q) @ nrm
        out[k] = best if bn >= 0 else -best
    return out


def plan_loops(ring_xyz, back, loops):
    """Loop parameters resolved for one key: [{depth, W, H}] from the ring's extent and each loop's {depth_mm, width_scale, height_scale, min_half_width_mm, min_half_height_mm}."""
    hw, hh = ring_extent(ring_xyz, back)
    out = []
    for lp in loops:
        W = max(float(lp.get("width_scale", 1.0)) * hw, float(lp.get("min_half_width_mm", 0.0)) / 1000.0)
        H = max(float(lp.get("height_scale", 1.0)) * hh, float(lp.get("min_half_height_mm", 0.0)) / 1000.0)
        Hd = max(float(lp.get("height_scale_down", lp.get("height_scale", 1.0))) * hh, float(lp.get("min_half_height_down_mm", lp.get("min_half_height_mm", 0.0))) / 1000.0)
        out.append({"depth": float(lp["depth_mm"]) / 1000.0, "W": W, "H": H, "H_down": Hd, "z_offset": float(lp.get("z_offset_mm", 0.0)) / 1000.0, "ellipse_blend": float(lp.get("ellipse_blend", 1.0)), "squareness": float(lp.get("squareness", 1.0)),
                    "relative_to_ring": bool(lp.get("relative_to_ring", False))})
    return out


def cap_faces(n, centre_index):
    """Triangles closing the ring opening (a fan from an extra vertex at the ring centroid), so the bag can be tested as a closed volume."""
    return [[i, (i + 1) % n, centre_index] for i in range(n)]


def orient_inward(verts, faces, C, back):
    """Every face oriented so its normal points toward the bag's axis (the line through C along `back`): one consistent INSIDE, face by face, so a twisted band cannot flip a quad."""
    V = np.asarray(verts, float)
    b = _frame(back)[0]
    C = np.asarray(C, float)
    out = []
    for f in faces:
        c = V[f].mean(axis=0)
        axis_pt = C + b * float((c - C) @ b)
        a, bb, cc = V[f[0]], V[f[1]], V[f[2]]
        n = np.cross(bb - a, cc - a)
        if len(f) == 4:
            n = n + np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[0]])
        out.append(list(reversed(f)) if float(n @ (axis_pt - c)) < 0 else list(f))
    return out


def build_bag(ring_xyz, back, loops, hub_depth, hub_z_offset=0.0):
    """All bag vertices for one key, in the layout bag_faces expects: ring (given order) | loops | hub.  Returns (verts(n*(L+1)+1, 3), faces, meta)."""
    P = np.asarray(ring_xyz, float)
    order, theta = order_ring(P, back)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    P = P[order]
    b, ex, ez = _frame(back)
    C = P.mean(axis=0)
    rows = [P]
    sizes = [ring_extent(P, back)]
    ring_depth = (P - C) @ b
    for lp in plan_loops(P, back, loops):
        dep = ring_depth + lp["depth"] if lp["relative_to_ring"] else lp["depth"]             # the first loop steps a fixed distance behind EACH ring vertex (the lip ring is tilted); deeper loops sit on planes
        rows.append(loop_points(theta, C, back, dep, lp["W"], lp["H"], lp["z_offset"], ring_xyz=P, ellipse_blend=lp["ellipse_blend"], squareness=lp["squareness"], H_down=lp["H_down"]))
        sizes.append((lp["W"], max(lp["H"], lp["H_down"])))
    rows.append((C + b * hub_depth + ez * (float(hub_z_offset) / 1000.0 if hub_z_offset else 0.0))[None, :])
    V = np.vstack(rows)
    n = len(P)
    faces = bag_faces(n, len(loops))
    # a loop that FLARES (wider or taller than the loop in front of it) is hidden behind the lip rim from any camera that sees into the mouth; only narrowing walls and the hub cone are judged for culling
    judge = np.ones(len(faces), bool)
    for k in range(len(loops)):
        if sizes[k + 1][0] > sizes[k][0] * 1.001 or sizes[k + 1][1] > sizes[k][1] * 1.001:
            judge[k * n:(k + 1) * n] = False
    cam = C - b * 0.25
    faces = orient_inward(V, faces, C, back)
    return V, faces, {"order": order, "inverse": inv, "centre": C, "camera": cam, "theta": theta, "judge": judge, "sizes": sizes}
