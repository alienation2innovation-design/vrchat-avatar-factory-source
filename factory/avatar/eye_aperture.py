"""Eye apertures authored from the Meshy design images (Meshy-images order, standing rule: reference images > source mesh).

The head sculpt has the lids closed over the eyes; the design images show open eyes.  This module (1) reads the eye opening from the calibrated FRONT design plate (the green iris region, dilated to the lid
line) and gives it in world metres (x, z); (2) cuts that opening out of the head surface: the front-facing faces whose centroid projects inside it are removed; (3) closes the hole as a short socket: the rim
ring is carried radially inward onto a sphere just inside the eyeball and capped there (hidden behind the eyeball), so the mesh stays watertight and the eyeball shows through the opening.
The eyeball itself is placed at the aperture centre and scaled about its centre until every one of its vertices is at least `CLEARANCE_MM` inside the ORIGINAL (uncut) skin: the aperture is the only
place the skin is open, and `face_object_penetration` measures against the uncut skin."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage

from factory.avatar import reference_images as RI

CLEARANCE_MM = 0.5
CAP_INSET_MM = 0.3


def _contains(poly, pts):
    """Vectorised even-odd point-in-polygon."""
    poly = np.asarray(poly, float)
    pts = np.asarray(pts, float)
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi)
        inside ^= cross
        j = i
    return inside


def aperture_polygons(avatar="lord-z", dilate_px=1, plate_box=(800, 500, 1300, 800)):
    """{'left': polygon (N,2) world (x, z), 'right': ...} plus centres, from the front plate.  'left' is the character's left (+x)."""
    b = RI.binding(avatar)
    cams = b["cameras"]
    mm = float(cams["views"]["front"]["millimetres_per_pixel"]) / 1000.0
    im = np.array(Image.open(RI.BLUEPRINT / "variant-A-front.png").convert("RGB")).astype(float) / 255.0
    x0, y0, x1, y1 = plate_box
    sub = im[y0:y1, x0:x1]
    r, g, bl = sub[..., 0], sub[..., 1], sub[..., 2]
    green = (g > 0.55) & (g > r * 1.25) & (g > bl * 1.8)
    lab, n = ndimage.label(ndimage.binary_dilation(green, iterations=2))
    out = {}
    for i in range(1, n + 1):
        comp = ndimage.binary_dilation(lab == i, iterations=dilate_px)
        ys, xs = np.nonzero(comp)
        pts = np.stack([xs + x0, ys + y0], 1).astype(float)
        from scipy.spatial import ConvexHull
        hull = pts[ConvexHull(pts).vertices]
        wx = (hull[:, 0] - cams["resolution"][0] / 2.0) * mm
        wz = float(cams["target_world_m"][2]) + (cams["resolution"][1] / 2.0 - hull[:, 1]) * mm
        poly = np.stack([wx + (-0.0004278719425201416), wz], 1)
        c = poly.mean(axis=0)
        out["left" if c[0] > 0 else "right"] = {"polygon": poly, "centre": c, "width_mm": float((poly[:, 0].max() - poly[:, 0].min()) * 1000), "height_mm": float((poly[:, 1].max() - poly[:, 1].min()) * 1000)}
    return out


def _boundary_loops(F):
    from factory.avatar import neck_region as N
    return N.boundary_loops(np.asarray(F, np.int64))


def cut_and_close(V, F, polygon_xz, eye_centre, eye_radius_m, *, depth_window_m=0.012):
    """Return (V2, F2, report).  Faces removed: front-facing (normal y < -0.3), centroid inside the polygon in (x, z), within `depth_window_m` of the foremost surface there."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    tri = V[F]
    cen = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    inside = _contains(polygon_xz, cen[:, [0, 2]])
    cand = inside & (nrm[:, 1] < -0.3)
    if not cand.any():
        raise RuntimeError("no head face lies inside the aperture")
    yfront = cen[cand, 1].min()
    cand &= cen[:, 1] < yfront + depth_window_m
    keep = ~cand
    # a removed region must leave ONE clean loop: peel off kept faces that pinch the boundary (a vertex with more than two boundary edges), and fill single kept faces that are enclosed
    for _ in range(40):
        F1 = F[keep]
        e = np.sort(np.vstack([F1[:, [0, 1]], F1[:, [1, 2]], F1[:, [2, 0]]]), axis=1)
        u, c = np.unique(e, axis=0, return_counts=True)
        bnd = u[c == 1]
        cnt = np.bincount(bnd.ravel(), minlength=len(V))
        # only the aperture's own boundary matters: vertices near the opening
        pinch = np.flatnonzero((cnt > 2) & (np.linalg.norm(V[:, [0, 2]] - np.asarray(eye_centre)[[0, 2]], axis=1) < 0.05))
        if not len(pinch):
            break
        touch = np.flatnonzero(keep & np.isin(F, pinch).any(axis=1))
        keep[touch] = False
    F1 = F[keep]
    cand = ~keep
    loops = _boundary_loops(F1) if True else []
    # the head's own open ring (neck) is also a loop: the aperture loop is the one near the eye
    ring = None
    for lp in loops:
        P = V[np.asarray(lp)]
        if np.linalg.norm(P.mean(axis=0)[[0, 2]] - np.asarray(eye_centre)[[0, 2]]) < 0.03:
            ring = [int(x) for x in lp]
    if ring is None:
        raise RuntimeError("the aperture hole is not a closed loop near the eye")
    ec = np.asarray(eye_centre, float)
    P = V[np.asarray(ring)]
    rad = np.linalg.norm(P - ec, axis=1)
    r_in = eye_radius_m - CAP_INSET_MM / 1000.0
    Q = ec + (P - ec) / rad[:, None] * r_in
    n = len(ring)
    base = len(V)
    axis = P.mean(axis=0) - ec
    axis /= np.linalg.norm(axis)
    apex = ec + axis * r_in
    V2 = np.vstack([V, Q, apex[None, :]])
    q_ids = list(range(base, base + n))
    apex_id = base + n
    new_faces = []
    for i in range(n):
        j = (i + 1) % n
        a, b = ring[i], ring[j]
        new_faces.append([a, b, q_ids[j]])
        new_faces.append([a, q_ids[j], q_ids[i]])
        new_faces.append([q_ids[i], q_ids[j], apex_id])
    Fn = np.asarray(new_faces, np.int64)
    # orient the socket like the skin: the wall's outward normal must point away from the eye axis, the cap's toward the front
    def directed(Fs):
        return {(int(f[k]), int(f[(k + 1) % 3])) for f in Fs for k in range(3)}
    d1 = directed(F1)
    if (ring[0], ring[1]) in d1:                       # skin already traverses ring[0] -> ring[1]: the socket must go the other way
        Fn = Fn[:, ::-1].copy()
    F2 = np.vstack([F1, Fn])
    return V2, F2, {"ring": ring, "removed_faces": int(cand.sum()), "ring_vertices": n, "wall_depth_mm": float(np.mean(rad - r_in) * 1000), "foremost_y": float(yfront)}


def clearance_inside_skin(points, V, F):
    """Signed distance of `points` to the skin (negative = inside), via tools-free nearest-sample sign (same instrument as clearance.signed_clearance)."""
    from tools.phase import clearance as CL
    return CL.signed_clearance(np.asarray(points, float), V, F) * 1000.0


def lid_surface_y(V, F, polygon_xz, depth_window_m=0.012):
    """Median y of the skin faces the aperture will remove (the lid surface over the opening)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    tri = V[F]
    cen = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    cand = _contains(polygon_xz, cen[:, [0, 2]]) & (nrm[:, 1] < -0.3)
    yfront = cen[cand, 1].min()
    cand &= cen[:, 1] < yfront + depth_window_m
    return float(np.median(cen[cand, 1]))


def place_eye(eye_points, polygon_xz, y_lid, V, F, *, clearance_mm=CLEARANCE_MM, min_scale=0.8, step_mm=0.5, max_forward_mm=30.0):
    """Place the eyeball behind the opening as far FORWARD as it can go.  For each scale (<= 1, from 1.0 down to `min_scale`, about the eyeball centre) the eye is pushed forward (-y) from its fitted depth in
    `step_mm` steps while every eyeball vertex OUTSIDE the opening (x,z not inside the opening polygon, front hemisphere exempt) stays >= clearance_mm inside the uncut skin; the (scale, shift) with the
    shallowest pole (closest to the lid surface `y_lid`) wins.  Inside the opening the skin is removed, so those vertices are the visible eye and are exempt."""
    P = np.asarray(eye_points, float)
    c0 = P.mean(axis=0)
    rel = P - c0
    poly = np.asarray(polygon_xz, float)
    cxz = poly.mean(axis=0)
    best = None
    for m in np.arange(1.0, min_scale - 1e-9, -0.05):
        last = None
        for k in range(0, int(max_forward_mm / step_mm) + 1):
            centre = np.array([cxz[0], c0[1] - k * step_mm / 1000.0, cxz[1]])
            Y = centre + rel * m
            sc = clearance_inside_skin(Y, V, F)
            exempt = _contains(poly, Y[:, [0, 2]]) & (Y[:, 1] < centre[1])
            if (sc[~exempt] <= -clearance_mm).all():
                last = (k, Y, sc, exempt)
            elif last is not None:
                break
        if last is not None:
            pole = last[1][:, 1].min()
            if best is None or pole < best[0] - 1e-9:
                best = (pole, m, last)
    if best is None:
        raise RuntimeError("no eyeball placement stays inside the skin outside the opening")
    pole, m, (k, Y, sc, exempt) = best
    return Y, {"scale": float(m), "radius_mm": float(np.linalg.norm(Y - Y.mean(axis=0), axis=1).max() * 1000), "forward_shift_mm": float(k * step_mm), "pole_behind_lid_mm": float((pole - y_lid) * 1000),
               "max_signed_outside_aperture_mm": float(sc[~exempt].max()), "vertices_in_opening": int(exempt.sum()), "of": int(len(sc)), "all_inside_outside_opening": True, "centre": Y.mean(axis=0).tolist()}


def _poly_distance(poly, pts):
    """Distance in the x,z plane from points to the polygon outline (m)."""
    poly = np.asarray(poly, float)
    pts = np.asarray(pts, float)
    d = np.full(len(pts), np.inf)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-18), 0, 1)
        d = np.minimum(d, np.linalg.norm(pts - (a + t[:, None] * ab), axis=1))
    return d


def lid_prepare(V, F, source, polygon_xz, *, refine_rounds=1, near_m=0.024, bowl_m=0.012, bowl_max_m=0.0):
    """Refine the lid region (conforming split + projection onto the source) and ease the lid bulge back (+y, toward the eye) with a smoothstep over `bowl_m` of x,z distance from the opening, at most `bowl_max_m`:
    the design's lids are flush with the eye.  Only faces/vertices on the front of the head near the opening are touched.  Returns (V, F, report)."""
    from factory.avatar import patch_refine as PRF
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    c = np.asarray(polygon_xz, float).mean(axis=0)
    added = 0
    for _ in range(refine_rounds):
        tri = V[F]
        cen = tri.mean(axis=1)
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
        mask = (np.linalg.norm(cen[:, [0, 2]] - c, axis=1) < near_m) & (nrm[:, 1] < -0.1)
        n0 = len(F)
        V, F, _ = PRF.refine_patch(V, F, mask, source, project_window_m=0.0015)
        added += len(F) - n0
    d = _poly_distance(polygon_xz, V[:, [0, 2]])
    ymin = V[(np.linalg.norm(V[:, [0, 2]] - c, axis=1) < 0.02), 1].min()
    front = V[:, 1] < ymin + 0.02                                    # the lid skin, not the head behind it
    t = np.clip(1.0 - d / bowl_m, 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)
    shift = np.where(front, bowl_max_m * w, 0.0)
    V = V.copy()
    V[:, 1] += shift
    return V, F, {"faces_added": int(added), "bowl_vertices": int((shift > 0).sum()), "bowl_max_shift_mm": float(shift.max() * 1000), "bowl_mm": bowl_m * 1000}


def _loop_polygon_fit(V, ring, polygon_xz, pull=1.0):
    """Move the rim loop's x,z onto the nearest point of the design outline (y kept): the cut follows the plate's almond, not the triangle edges."""
    P = V[np.asarray(ring)].copy()
    poly = np.asarray(polygon_xz, float)
    for k in range(len(P)):
        best, bd = None, 1e9
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            ab = b - a
            t = np.clip(((P[k, [0, 2]] - a) @ ab) / max(ab @ ab, 1e-18), 0, 1)
            q = a + t * ab
            d = np.linalg.norm(P[k, [0, 2]] - q)
            if d < bd:
                best, bd = q, d
        P[k, [0, 2]] = P[k, [0, 2]] + pull * (best - P[k, [0, 2]])
    return P


def author_eye(V, F, polygon_xz, eye_points, eye_faces, *, rim_mm=2.0, step_mm=0.25, tangent_tol_mm=0.5, max_back_mm=20.0):
    """Eyes order E1.  The head's closed lid bulge IS the eyeball volume.  (1) The design aperture is cut out of the bulge (the removed faces' rim loop is fitted to the plate outline and resampled evenly); (2) the LB-FACE1
    eyeball (scale unchanged) is moved forward along the socket axis (-y) until its apex is tangent to the pre-cut bulge apex, then back in `step_mm` steps until neither the body's faces nor the rim cross it;
    (3) the rim is lofted inward by `rim_mm` (one row) and capped so the lid has thickness and the body has no open edge.  Returns (V2, F2, eyeball points, report)."""
    from factory.avatar import ring_clean as RC, self_intersection as SI
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    poly = np.asarray(polygon_xz, float)
    tri = V[F]
    cen = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    cand = _contains(poly, cen[:, [0, 2]]) & (nrm[:, 1] < -0.3)
    yfront = cen[cand, 1].min()
    cand &= cen[:, 1] < yfront + 0.012
    bulge_apex_y = float(V[np.unique(F[cand])][:, 1].min())            # the pre-cut bulge's front-most vertex over the opening
    ec_xz = poly.mean(axis=0)
    P = np.asarray(eye_points, float)
    rel = P - P.mean(axis=0)
    R = float(np.linalg.norm(rel, axis=1).max())
    # (1) the cut (peeling pinch faces like cut_and_close) -- reuse its machinery for the removal, then fit the loop to the outline
    V1, F1, crep = cut_and_close(V, F, poly, np.array([ec_xz[0], bulge_apex_y + R, ec_xz[1]]), R)
    n_rim = crep["ring_vertices"]
    # cut_and_close appended the inner ring + apex; rebuild a short rim instead: drop those faces and vertices
    nF_skin = len(F1) - 3 * n_rim
    skin_faces = F1[:nF_skin]
    ring = None
    loops = _boundary_loops(skin_faces)
    for lp in loops:
        if np.linalg.norm(V[np.asarray(lp)].mean(axis=0)[[0, 2]] - ec_xz) < 0.03:
            ring = [int(x) for x in lp]
    Vs = V.copy()
    Vs[ring] = _loop_polygon_fit(V, ring, poly)
    # even resample of the rim (+-2 rows re-lofted), rows outside untouched
    spacing = 0.7 * float(np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)))
    out = RC.resample_ring(Vs, skin_faces, ring, spacing_m=spacing, rows=2)
    Vr, Fr, ring_r = out["vertices"], out["faces"], list(out["ring"])
    axis = np.array([0.0, 1.0, 0.0])
    n = len(ring_r)
    base = len(Vr)
    P_rim = Vr[ring_r]
    inner = P_rim + axis * (rim_mm / 1000.0)
    cap_c = inner.mean(axis=0)
    Vn = np.vstack([Vr, inner, cap_c[None, :]])
    q_ids = list(range(base, base + n))
    apex_id = base + n
    nf = []
    for i in range(n):
        j = (i + 1) % n
        a, b = ring_r[i], ring_r[j]
        nf += [[a, b, q_ids[j]], [a, q_ids[j], q_ids[i]], [q_ids[i], q_ids[j], apex_id]]
    nf = np.asarray(nf, np.int64)
    directed = {(int(f[k]), int(f[(k + 1) % 3])) for f in Fr for k in range(3)}
    if (ring_r[0], ring_r[1]) in directed:
        nf = nf[:, ::-1].copy()
    Fn = np.vstack([Fr, nf])
    # (2) eyeball: forward until tangent, then back until clear
    cx, cz = ec_xz
    y_tangent = bulge_apex_y + R                                          # centre y when apex y == bulge apex y
    back = 0.0
    steps = 0
    nb = len(Fn)
    while back <= max_back_mm:
        Y = np.array([cx, y_tangent + back / 1000.0, cz]) + rel
        Vall = np.vstack([Vn, Y])
        Fall = np.vstack([Fn, np.asarray(eye_faces, np.int64) + len(Vn)])
        r = SI.census(Vall, Fall, max_report=50000)
        h = r["hits"]
        # the lid CAP (the closure behind the opening) is where the eyeball comes through the lid: that contact curve is intended; the skin and the rim walls must not cross the eyeball
        cap_face = np.zeros(len(Fall), bool)
        cap_face[len(Fr) + 2: len(Fn): 3] = True
        cross_body_eye = int(sum(1 for i, j in h if (i < nb) != (j < nb) and not (cap_face[i] or cap_face[j])))
        cap_contacts = int(sum(1 for i, j in h if (i < nb) != (j < nb) and (cap_face[i] or cap_face[j])))
        if cross_body_eye == 0:
            break
        back += step_mm
        steps += 1
    apex_offset = (Y[:, 1].min() - bulge_apex_y) * 1000.0
    ok = cross_body_eye == 0
    return Vn, Fn, Y, {"bulge_apex_y": bulge_apex_y, "eye_radius_mm": R * 1000, "apex_offset_mm": float(apex_offset), "back_steps": steps, "back_mm": back, "eye_body_crossings": cross_body_eye, "eye_cap_contacts": cap_contacts, "clear": ok,
                       "rim_vertices": n, "rim_mm": rim_mm, "cut": crep, "centre_xz": [float(cx), float(cz)], "aperture_mm": [float((poly[:, 0].max() - poly[:, 0].min()) * 1000), float((poly[:, 1].max() - poly[:, 1].min()) * 1000)]}


def wrap_eye(V, F, polygon_xz, eye_points, *, d_over_h=1.35, clearance_mm=0.5, influence_mm=6.0, blend_mm=10.0, front_band_mm=40.0, cos_lo=0.35, cos_hi=0.7, bowl=False, bowl_clearance_mm=0.35, bowl_theta_end_deg=100.0, from_width=False, d_over_w=1.3, sphere_override=None):
    """v5f order F2: the lids wrap the eyeball.  The eyeball (the reused LB-FACE1 object, scaled; scaling is allowed, regenerating is not) has diameter D = d_over_h x the aperture height and its apex at the closed
    lid bulge's apex.  Every head vertex of the lid region inside the sphere's influence (distance to the centre < D/2 + influence_mm) is projected RADIALLY onto the sphere of radius D/2 + clearance_mm; farther out a
    smoothstep blends the displacement away over `blend_mm` (C1).  The aperture is then cut and closed (cut_and_close: the rim walls end on a sphere just inside the eyeball, capped there, hidden), so the lid lies on the eyeball
    by construction.  Returns (V2, F2, eyeball points, report with eye_wrap numbers)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    poly = np.asarray(polygon_xz, float)
    height_m = float(poly[:, 1].max() - poly[:, 1].min())
    width_m = float(poly[:, 0].max() - poly[:, 0].min())
    R = 0.5 * d_over_h * height_m
    if sphere_override is not None:
        R = float(sphere_override[0])
    if from_width:                                          # v5h I1 fallback: D = 1.3 x the aperture WIDTH, the aperture plane cuts the sphere at the aperture's widest chord
        R = 0.5 * d_over_w * width_m
    P = np.asarray(eye_points, float)
    rel0 = P - P.mean(axis=0)
    R0 = float(np.linalg.norm(rel0, axis=1).max())
    rel = rel0 * (R / R0)
    tri = V[F]
    cen = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    cand = _contains(poly, cen[:, [0, 2]]) & (nrm[:, 1] < -0.3)
    yfront = cen[cand, 1].min()
    cand &= cen[:, 1] < yfront + 0.012
    bulge_apex_y = float(V[np.unique(F[cand])][:, 1].min())
    cxz = poly.mean(axis=0)
    c = np.array([cxz[0], bulge_apex_y + R, cxz[1]])
    plane_y = None
    if sphere_override is not None:
        c = np.asarray(sphere_override[1], float)
    if from_width:
        pv = np.asarray(poly, float)
        dd = np.min(np.linalg.norm(V[:, None, [0, 2]] - pv[None, :, :], axis=2), axis=1) if len(V) * len(pv) < 4e7 else None
        near = (dd < 0.0015) & (V[:, 1] < bulge_apex_y + 0.03) if dd is not None else cand_rim_fallback(V, bulge_apex_y)
        plane_y = float(np.median(V[near, 1]))
        c = np.array([cxz[0], plane_y + float(np.sqrt(max(R * R - (0.5 * width_m) ** 2, 0.0))), cxz[1]])
    # (1) project the lid region onto the sphere (radial), blended back to the sculpt over blend_mm
    d = np.linalg.norm(V - c, axis=1)
    front = (V[:, 1] < c[1] + 0.002) & (np.linalg.norm(V[:, [0, 2]] - cxz, axis=1) < front_band_mm / 1000.0)
    inf = R + influence_mm / 1000.0
    t = np.clip((d - inf) / (blend_mm / 1000.0), 0.0, 1.0)
    w = np.where(front, 1.0 - t * t * (3.0 - 2.0 * t), 0.0)
    cos_t = -(V[:, 1] - c[1]) / np.maximum(d, 1e-9)                     # angle from the socket axis: only the lid cap in front of the eyeball is wrapped, never the skin that curls away from it
    ta = np.clip((cos_t - cos_lo) / (cos_hi - cos_lo), 0.0, 1.0)
    w = w * ta * ta * (3.0 - 2.0 * ta)
    target = c + (V - c) / np.maximum(d, 1e-9)[:, None] * (R + clearance_mm / 1000.0)
    V1 = V + w[:, None] * (target - V)
    # (2) cut the aperture and close the socket just inside the eyeball
    if bowl:                                  # v5g G1: no skin vertex may sit inside the bowl's sphere; then the socket is a bowl, not a flat cap
        d1 = np.linalg.norm(V1 - c, axis=1)
        low = (w > 0) & (d1 < R + clearance_mm / 1000.0)
        V1 = V1.copy()
        V1[low] = c + (V1[low] - c) / d1[low][:, None] * (R + clearance_mm / 1000.0)
    V2, F2, crep = cut_and_close(V1, F, poly, c, R + clearance_mm / 1000.0 + 0.0003)
    if bowl:
        nr = crep["ring_vertices"]
        V2, F2 = V2[:-(nr + 1)], F2[:-3 * nr]
        V2, F2, brep = bowl_close(V2, F2, crep["ring"], c, R, clearance_mm=bowl_clearance_mm, theta_end_deg=bowl_theta_end_deg)
        crep = {**{k: v for k, v in crep.items() if k != "ring"}, **brep}
    # the closing wall ends at (radius - 0.3 mm) of the passed radius: with R + 0.5 + 0.3 mm passed, it ends at R + 0.5 mm; make it end inside the eyeball instead
    Y = c + rel
    n_head = len(V)
    dd = np.linalg.norm(V2[:n_head] - c, axis=1)
    inside = (w > 0) & (dd < inf + 0.002)
    clear = (dd[inside & (w >= 1.0)] - R) * 1000.0
    area_removed = crep["removed_faces"]
    rep = {"eye_radius_mm": R * 1000, "eye_diameter_mm": 2 * R * 1000, "aperture_mm": [width_m * 1000, height_m * 1000], "bulge_apex_y_m": bulge_apex_y, "apex_offset_mm": float((Y[:, 1].min() - bulge_apex_y) * 1000),
           "lid_clearance_mm": {"min": float(clear.min()) if len(clear) else None, "max": float(clear.max()) if len(clear) else None, "vertices": int(len(clear))}, "wrapped_vertices": int((w > 0).sum()), "fully_projected_vertices": int((w >= 1.0).sum()), "cut": crep, "centre": c.tolist(), "path": "sphere_from_width" if from_width else "sphere_from_height", "aperture_plane_y_m": plane_y}
    return V2, F2, Y, rep


def cand_rim_fallback(V, y0):
    return V[:, 1] < y0 + 0.01


def resolve_crossings(V, F, protect, *, rounds=40):
    """Relax (uniform Laplacian, 0.5) the vertices of every crossing pair and their one-ring until the body has no self-crossing; `protect` vertices (the wall/cap just built) never move.  Returns (V, remaining, rounds_used)."""
    import scipy.sparse as sp
    from factory.avatar import self_intersection as SI
    V = np.asarray(V, float).copy()
    F = np.asarray(F, np.int64)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V),) * 2).tocsr()
    a = ((a + a.T) > 0).astype(float).tocsr()
    deg = np.asarray(a.sum(axis=1)).ravel()
    used = 0
    for used in range(rounds):
        r = SI.census(V, F, max_report=5000)
        if r["crossing_pairs"] == 0:
            return V, 0, used
        ids = np.unique(F[np.unique(r["hits"].ravel())].ravel())
        grow = np.zeros(len(V), bool)
        grow[ids] = True
        grow = ((a @ grow.astype(float)) > 0) | grow
        grow &= ~np.asarray(protect, bool)
        avg = (a @ V) / np.maximum(deg, 1)[:, None]
        V[grow] = 0.5 * V[grow] + 0.5 * avg[grow]
    return V, int(SI.census(V, F)["crossing_pairs"]), used + 1


def bowl_close(V, F, ring, c, R, *, clearance_mm=0.35, theta_end_deg=100.0, rows=8):
    """v5g G1: close the aperture loop `ring` with a SOCKET BOWL instead of a flat cap.  Rows of vertices (one per ring vertex) follow each rim vertex's own meridian from the rim to polar angle `theta_end_deg`
    (about 60 % of the sphere) at radius R + `clearance_mm` (the first row eases from the rim radius); a fan to a pole vertex closes the bowl.  The bowl is nested just inside the lid skin (radius R + 0.5 mm)
    and outside the eyeball (radius R), so there is no crossing by construction.  Returns (V2, F2, report)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    c = np.asarray(c, float)
    V = V.copy()
    ring = [int(x) for x in ring]
    rr = np.linalg.norm(V[ring] - c, axis=1)
    lo = rr < R + 0.5 / 1000.0                                    # a rim vertex inside the bowl's sphere would put the bowl through the eyeball
    V[np.asarray(ring)[lo]] = c + (V[np.asarray(ring)[lo]] - c) / rr[lo][:, None] * (R + 0.5 / 1000.0)
    P = V[np.asarray(ring)]
    n = len(ring)
    rel = P - c
    r_rim = np.linalg.norm(rel, axis=1)
    d = rel / r_rim[:, None]
    f = d.mean(axis=0)
    f /= np.linalg.norm(f)
    cos_t = np.clip(d @ f, -1, 1)
    th0 = np.arccos(cos_t)
    e = d - f[None, :] * cos_t[:, None]
    e /= np.maximum(np.linalg.norm(e, axis=1), 1e-12)[:, None]
    rb = R + clearance_mm / 1000.0
    t_back = c - f * rb                                           # the bowl closes at the back pole; rows shrink the rim linearly toward it and are projected onto the bowl sphere
    base = len(V)
    rows_ids = []
    verts = []
    for k in range(1, rows + 1):
        s = k / (rows + 1)
        p = P + (t_back - P) * s
        dd = p - c
        dn = np.linalg.norm(dd, axis=1)
        rad = np.where(dn > 0, dn, 1.0)
        tgt = c + dd / rad[:, None] * rb
        w_ = min(1.0, k / 2.0)
        verts.append(p + (tgt - p) * w_)
        rows_ids.append(list(range(base + (k - 1) * n, base + k * n)))
    pole = t_back
    pole_id = base + rows * n
    V2 = np.vstack([V] + verts + [pole[None, :]])
    new = []
    prev = list(ring)
    for k in range(rows):
        cur = rows_ids[k]
        for i in range(n):
            j = (i + 1) % n
            new.append([prev[i], prev[j], cur[j]])
            new.append([prev[i], cur[j], cur[i]])
        prev = cur
    for i in range(n):
        j = (i + 1) % n
        new.append([prev[i], prev[j], pole_id])
    Fn = np.asarray(new, np.int64)
    skin = {(int(a), int(b)) for t in F for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    if (ring[0], ring[1]) in skin:
        Fn = Fn[:, ::-1].copy()
    return V2, np.vstack([F, Fn]), {"bowl_rows": rows, "bowl_theta_end_deg": float(np.degrees(np.arccos(np.clip((-f) @ (-f), -1, 1)))), "bowl_radius_over_eye_mm": clearance_mm, "bowl_vertices": int(len(verts) * n + 1),
                                    "bowl_clearance_min_mm": float(min((np.linalg.norm(v - c, axis=1) - R).min() for v in verts) * 1000)}


def wrap_eye_ellipsoid(V, F, polygon_xz, eye_points, *, a_over_w=0.55, b_over_h=0.75, depth_clear_mm=None, **kw):
    """v5i J2: the eye is a LENS (ellipsoid with semi-axes a = a_over_w x aperture width, b = b_over_h x aperture height, c = min(b, clearance - 1 mm)), its front apex at the closed-lid bulge apex.  The head is mapped into the ellipsoid's
    normalised space (an anisotropic scale about its centre that turns it into a sphere of radius = the mean semi-axis), the sphere wrap + bowl of `wrap_eye` runs there, and the result is mapped back.  Returns (V2, F2, eyeball points, report)."""
    V = np.asarray(V, float)
    poly = np.asarray(polygon_xz, float)
    width = float(poly[:, 0].max() - poly[:, 0].min())
    height = float(poly[:, 1].max() - poly[:, 1].min())
    a, b = a_over_w * width, b_over_h * height
    c_dep = b if depth_clear_mm is None else min(b, depth_clear_mm / 1000.0)
    F = np.asarray(F, np.int64)
    tri = V[F]
    cen = tri.mean(axis=1)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-30)[:, None]
    cand = _contains(poly, cen[:, [0, 2]]) & (nrm[:, 1] < -0.3)
    yf = cen[cand, 1].min()
    cand &= cen[:, 1] < yf + 0.012
    apex_y = float(V[np.unique(F[cand])][:, 1].min())
    cxz = poly.mean(axis=0)
    ctr = np.array([cxz[0], apex_y + c_dep, cxz[1]])
    Rn = (a + b + c_dep) / 3.0
    S = np.array([Rn / a, Rn / c_dep, Rn / b])                       # x, y, z
    Vn = ctr + (V - ctr) * S
    polyn = np.column_stack([cxz[0] + (poly[:, 0] - cxz[0]) * S[0], cxz[1] + (poly[:, 1] - cxz[1]) * S[2]])
    P = np.asarray(eye_points, float)
    rel = (P - P.mean(axis=0))
    rel = rel / np.linalg.norm(rel, axis=1).max() * Rn
    V2n, F2, Yn, rep = wrap_eye(Vn, F, polyn, P, sphere_override=(Rn, ctr), **kw)
    V2 = ctr + (V2n - ctr) / S
    Y = ctr + (rel * (1.0 / S))
    rep.update({"semi_axes_mm": {"a_width": a * 1000, "b_height": b * 1000, "c_depth": c_dep * 1000}, "normalised_sphere_radius_mm": Rn * 1000, "bulge_apex_y_m": apex_y, "path": "ellipsoid_lens", "centre_m": ctr.tolist()})
    return V2, F2, Y, rep
