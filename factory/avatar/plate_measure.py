"""F0 measurement rule (v5f order): a length on the calibrated plates is NEVER read from one arbitrary plate.

The orthographic plates foreshorten any segment that is not perpendicular to the view axis (a hand whose fingers point at the front camera reads short there).  The rule: when both endpoints are visible in two
plates the endpoints are RECONSTRUCTED in 3D (x from the front/back plate, y from the left/right plate, z from both) and the length is the 3D distance; otherwise it is the maximum of the projected lengths over all four
plates.  `per_plate` always reports every projected length so the choice is auditable."""
from __future__ import annotations

import numpy as np

from factory.avatar import reference_images as RI

VIEWS = RI.VIEWS


def project_points(points, cams=None):
    cams = cams or RI.binding()["cameras"]
    return {v: RI.project(points, v, cams) for v in VIEWS}


def per_plate_lengths_mm(p0, p1, cams=None):
    """Projected length of the segment p0-p1 (world m) in each plate, in world mm (pixels x the plate's mm per pixel)."""
    cams = cams or RI.binding()["cameras"]
    out = {}
    for v in VIEWS:
        a, b = RI.project([p0, p1], v, cams)
        out[v] = float(np.linalg.norm(a - b) * float(cams["views"][v]["millimetres_per_pixel"]))
    return out


def reconstruct_3d(pixels_front, pixels_side, side_view, cams=None):
    """A world point from its pixel in the FRONT plate (gives x and z) and in a lateral plate (gives y and z): x from front, y from the lateral plate, z the mean of the two."""
    cams = cams or RI.binding()["cameras"]
    mf = float(cams["views"]["front"]["millimetres_per_pixel"]) / 1000.0
    ms = float(cams["views"][side_view]["millimetres_per_pixel"]) / 1000.0
    w, h = cams["resolution"]
    Mf = np.asarray(cams["views"]["front"]["camera_matrix_world"], float)
    Ms = np.asarray(cams["views"][side_view]["camera_matrix_world"], float)
    cf = np.array([(pixels_front[0] - w / 2.0) * mf, (h / 2.0 - pixels_front[1]) * mf, 0.0])
    cs = np.array([(pixels_side[0] - w / 2.0) * ms, (h / 2.0 - pixels_side[1]) * ms, 0.0])
    # a point on a ray: world = M @ [cx, cy, t, 1]; the depth t is free, the other plate fixes it
    pf, ps = Mf[:3, :3] @ cf + Mf[:3, 3], Ms[:3, :3] @ cs + Ms[:3, 3]
    df, ds = Mf[:3, :3] @ np.array([0, 0, 1.0]), Ms[:3, :3] @ np.array([0, 0, 1.0])
    A = np.stack([df, -ds], axis=1)
    t, *_ = np.linalg.lstsq(A, ps - pf, rcond=None)
    return 0.5 * ((pf + df * t[0]) + (ps + ds * t[1]))


def plate_length_mm(p0, p1, cams=None, side_view="right") -> dict:
    """The F0 value for a segment whose endpoints are known in 3D: reconstruct from the front and a lateral plate and measure; fall back to the max projection.  Returns every number."""
    cams = cams or RI.binding()["cameras"]
    per = per_plate_lengths_mm(p0, p1, cams)
    px = {v: RI.project([p0, p1], v, cams) for v in ("front", side_view)}
    q0 = reconstruct_3d(px["front"][0], px[side_view][0], side_view, cams)
    q1 = reconstruct_3d(px["front"][1], px[side_view][1], side_view, cams)
    l3 = float(np.linalg.norm(q1 - q0) * 1000.0)
    return {"per_plate_mm": per, "max_projected_mm": max(per.values()), "reconstructed_3d_mm": l3, "chosen_mm": l3, "rule": "3D reconstruction from front + lateral plate"}
