"""Explicit landmark arm weighting and signed mechanical hinge frames.

Coordinates come from a candidate-bound authoring decision, not proportions.
These operations do not infer anatomical landmarks or approve appearance.
"""
import numpy as np
from factory.limbs.jointmove import distal_fraction


def unit(v):
    v = np.asarray(v, dtype=float)
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError('A nondegenerate finite direction is required')
    return v / length


def distribute_chain(points, old_triplet, shoulder, elbow, wrist, *, shoulder_width, elbow_width, only, arm_support=1.0):
    """Preserve each vertex's Shoulder/UpperArm/LowerArm mass and mask boundary."""
    p, old = np.asarray(points, float), np.asarray(old_triplet, float)
    s, e, w = (np.asarray(v, float) for v in (shoulder, elbow, wrist))
    upper, lower = unit(e-s), unit(w-e)
    bisector = unit(upper+lower)
    arm = distal_fraction((p-s) @ upper, -shoulder_width/2, shoulder_width/2)
    support = np.asarray(arm_support, float)
    if not np.isfinite(support).all() or np.any((support<0) | (support>1)):
        raise ValueError('Arm support must be finite and within [0,1]')
    arm *= support
    fore = distal_fraction((p-e) @ bisector, -elbow_width/2, elbow_width/2)
    mass = old.sum(axis=1)
    new = mass[:, None] * np.stack((1-arm, arm*(1-fore), arm*fore), axis=1)
    return np.where(np.asarray(only, bool)[:, None], new, old)


def flexion_hinge(upper_direction, flexion_direction):
    """Author-supplied flexion direction defines the hinge, not a rest triangle."""
    return unit(np.cross(unit(upper_direction), unit(flexion_direction)))


def rotation_to_flexion(upper_direction, forearm_direction, hinge, target_deg):
    """Solve a single fixed-axis rotation at a measured absolute flexion.

The forearm may carry an out-of-plane component (carrying angle). Preserve
it; do not silently add another rotation to fake the requested flexion.
"""
    u, f, h = (unit(v) for v in (upper_direction, forearm_direction, hinge))
    if abs(u @ h) > 1e-7:
        raise ValueError('Hinge must be perpendicular to the upper arm')
    a, b = u @ f, u @ np.cross(h, f)
    amplitude = float(np.hypot(a, b))
    desired = float(np.cos(np.radians(target_deg)))
    if amplitude < 1e-8 or abs(desired) > amplitude + 1e-10:
        raise ValueError('Requested absolute flexion is unreachable with this carrying angle')
    return float(np.degrees(np.arctan2(b, a) + np.arccos(np.clip(desired/amplitude, -1, 1))))
