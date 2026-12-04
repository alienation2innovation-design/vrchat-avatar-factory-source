"""One checked view frame for limb review images (offline renders, Blender viewports, reference sheets).

Why this exists (Codex arm-cause audit, 2026-11-17, orientation report): the round-4 and round-5 forearm views labelled "outer" put the camera on the BODY side of the left
arm and "inner" on the outside, the opposite of the reference preparation; and the offline previews used the opposite horizontal screen direction from the native Blender
views.  Both came from mixing two conventions for one vector (camera-to-scene and scene-to-camera).  Nothing here touches a mesh: these are image conventions only.

THE ONE CONVENTION
  * Avatar frame: Z up, the avatar faces -Y, its anatomical left is +X.
  * A view is named by WHERE THE CAMERA STANDS relative to the avatar, and the vector that defines it is always `to_camera` (from the scene toward the camera):
        front    the camera stands in front of the avatar            to_camera ~ -Y
        back     the camera stands behind it                          to_camera ~ +Y
        lateral  the camera stands on the OUTSIDE of that limb        to_camera ~ +X for a left limb, -X for a right limb
        medial   the camera stands on the BODY side of that limb      to_camera ~ -X for a left limb, +X for a right limb
    "outer" and "inner" are accepted as older names of lateral and medial and mean exactly that; they never mean "the palm side" or "the side of the elbow crease".
  * For a limb the four directions are made perpendicular to the limb axis; `up` on screen is the given up direction made perpendicular to `to_camera`.
  * The image basis is right-handed as seen by the viewer: right x up = to_camera.  So in a front view the avatar's left is on the right of the image, and in the lateral
    view of a left limb the avatar's front is on the left of the image.  A basis with the other handedness is a mirrored picture and `check_basis` refuses it.
"""
from __future__ import annotations

import numpy as np

FORWARD = np.array([0.0, -1.0, 0.0])          # the way the avatar faces
UP = np.array([0.0, 0.0, 1.0])
LEFT = np.array([1.0, 0.0, 0.0])              # the avatar's anatomical left
VIEWS = ("front", "back", "lateral", "medial")
ALIASES = {"outer": "lateral", "inner": "medial"}
SIDES = ("left", "right")


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("a zero-length direction has no view")
    return v / n


def canonical(view: str) -> str:
    v = ALIASES.get(str(view).lower(), str(view).lower())
    if v not in VIEWS:
        raise ValueError("unknown view %r (use %s; outer / inner are accepted for lateral / medial)" % (view, ", ".join(VIEWS)))
    return v


def to_camera(view: str, side: str, axis=None) -> np.ndarray:
    """unit vector from the scene toward the camera for `view` of a limb on `side` ("left" / "right").  With `axis` (the limb's own direction, any length) the vector is made
    perpendicular to it, so the four views look square onto the limb; without it the avatar's own directions are returned (whole-character views)."""
    view, side = canonical(view), str(side).lower()
    if side not in SIDES:
        raise ValueError("side must be left or right, not %r" % side)
    out = LEFT if side == "left" else -LEFT                      # away from the body, for that side
    d = {"front": FORWARD, "back": -FORWARD, "lateral": out, "medial": -out}[view]
    if axis is None:
        return d.copy()
    a = _unit(axis)
    if view in ("front", "back"):
        f = _unit(FORWARD - a * float(FORWARD @ a))
        return f if view == "front" else -f
    f = _unit(FORWARD - a * float(FORWARD @ a))                  # lateral / medial: perpendicular to the axis AND to the limb's own front, signed away from the body
    s = _unit(np.cross(a, f))
    s = s if float(s @ out) > 0 else -s
    return s if view == "lateral" else -s


def screen_basis(to_cam, up=UP) -> tuple:
    """(right, up, to_camera) of the image: `up` made perpendicular to the view direction, and right = up x to_camera, so right x up = to_camera (not mirrored)."""
    c = _unit(to_cam)
    u = np.asarray(up, float)
    u = _unit(u - c * float(u @ c))
    r = _unit(np.cross(u, c))
    return r, u, c


def check_basis(right, up, to_cam, tol=1e-6) -> list:
    """reasons this image basis is not the checked convention (empty = it is): orthonormal, and right-handed as seen by the viewer"""
    r, u, c = (np.asarray(x, float) for x in (right, up, to_cam))
    bad = []
    if max(abs(float(np.linalg.norm(x)) - 1.0) for x in (r, u, c)) > tol or max(abs(float(r @ u)), abs(float(r @ c)), abs(float(u @ c))) > tol:
        bad.append("the image basis is not orthonormal")
    elif float(np.cross(r, u) @ c) < 0:
        bad.append("the image is MIRRORED: right x up points away from the camera (the two conventions for the view vector were mixed)")
    return bad


def camera_position_problems(view: str, side: str, to_cam, body_point, limb_point) -> list:
    """check a camera against the BODY, not against its own label: for lateral the camera must be farther from the body than the limb is, for medial nearer; front and back
    are checked against the way the avatar faces.  `body_point` is a point on the body's midline near the limb root, `limb_point` a point on the limb."""
    view = canonical(view)
    c = _unit(to_cam)
    away = np.asarray(limb_point, float) - np.asarray(body_point, float)       # from the body toward the limb
    away = away - UP * float(away @ UP)
    if view in ("lateral", "medial"):
        s = float(c @ _unit(away))
        if (view == "lateral") != (s > 0):
            return ["the %s view of the %s limb has its camera on the %s side" % (view, side, "body" if view == "lateral" else "outside")]
        return []
    s = float(c @ FORWARD)
    return [] if (view == "front") == (s > 0) else ["the %s view has its camera %s the avatar" % (view, "behind" if view == "front" else "in front of")]


def blender_view_rotation(to_cam, up=UP):
    """rows of the 3x3 matrix whose TRANSPOSE is the viewport rotation for this view (columns = right, up, to_camera), for mathutils.Matrix(...).transposed().to_quaternion()"""
    r, u, c = screen_basis(to_cam, up)
    return [list(map(float, r)), list(map(float, u)), list(map(float, c))]
