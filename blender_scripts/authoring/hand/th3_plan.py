"""Pure (numpy only) planning helpers for the thumb CMC re-seat (th3).

The Humanoid thumb is Proximal-Intermediate-Distal, and its first bone is
anatomically the METACARPAL: its head belongs at the CMC joint on the wrist
side of the thenar mass. The approved hand has the head ~57 mm up the palm,
where the free thumb starts. th3 moves ONLY that head, back along the bone's
own axis, and leaves every other bone where it is.

Nothing here reads a weight-dominance classifier or a gate value.
"""
from __future__ import annotations

import numpy as np


def unit(v):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n == 0.0:
        raise ValueError("zero-length vector")
    return v / n


def smoothstep(a, b, x):
    if b <= a:
        raise ValueError("smoothstep needs a < b")
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def back_project(head, tail, back_mm, unit_scale=1000.0):
    """The point `back_mm` behind `head` along the head->tail axis."""
    u = unit(np.asarray(tail, float) - np.asarray(head, float))
    return np.asarray(head, float) - u * (back_mm / unit_scale)


def to_frame(p, frame):
    d = np.asarray(p, float) - np.asarray(frame["wrist"], float)
    return np.array([d @ np.asarray(frame["F"], float),
                     d @ np.asarray(frame["S"], float),
                     d @ np.asarray(frame["N"], float)])


def from_frame(c, frame):
    return (np.asarray(frame["wrist"], float)
            + c[0] * np.asarray(frame["F"], float)
            + c[1] * np.asarray(frame["S"], float)
            + c[2] * np.asarray(frame["N"], float))


def mirrored(c):
    """Palm-frame coordinates of the mirror image (S reflects, F and N stay)."""
    return np.array([c[0], -c[1], c[2]])


def symmetric_pair(c_left, c_right):
    """The mean of the Left coordinate and the mirrored Right one, returned
    for (Left, Right); the Right is the mirror of the Left by construction."""
    m = (np.asarray(c_left, float) + mirrored(c_right)) / 2.0
    return m, mirrored(m)


def segment_param(P, a, b):
    """(s, p) for points P (n,3): s = clipped fraction along a->b, p = the
    distance to the segment."""
    P = np.asarray(P, float)
    a = np.asarray(a, float)
    ab = np.asarray(b, float) - a
    L2 = float(ab @ ab)
    s_raw = ((P - a) @ ab) / L2
    s = np.clip(s_raw, 0.0, 1.0)
    q = a + np.outer(s, ab)
    return s, np.linalg.norm(P - q, axis=1), s_raw


def support_target(s, p, r0, s_lo, s_hi, cap, r_in=1.0, r_out=2.0):
    """Target weight of the FIRST thumb bone at a thenar point: rises along
    the metacarpal (s), fades with distance from its axis (p in units of the
    measured thumb radius r0). 0 outside the support."""
    return float(cap * smoothstep(s_lo, s_hi, s)
                 * (1.0 - smoothstep(r_in * r0, r_out * r0, p)))


def raise_bone_weight(old: dict, bone: str, target: float):
    """Raise `bone`'s weight to `target` (never lower it), scaling every other
    influence proportionally so the row total is unchanged. None when the
    vertex already carries at least `target`."""
    total = float(sum(old.values()))
    cur = float(old.get(bone, 0.0))
    want = target * total
    if want <= cur + 1e-9:
        return None
    rest = total - cur
    new = {}
    if rest <= 1e-12:
        return {bone: total}
    k = (total - want) / rest
    for b, w in old.items():
        if b != bone:
            new[b] = w * k
    new[bone] = want
    return new


def rotate_about(p, pivot, axis, deg):
    """Rodrigues: rotate point p about the line through pivot along axis."""
    k = unit(axis)
    th = np.radians(deg)
    v = np.asarray(p, float) - np.asarray(pivot, float)
    r = (v * np.cos(th) + np.cross(k, v) * np.sin(th)
         + k * (k @ v) * (1.0 - np.cos(th)))
    return np.asarray(pivot, float) + r


def best_opposition_hinge(pivot, tip, bone_dir, N, finger_dir, probe_deg=45.0,
                          step_deg=0.5, min_palmar=0.35, min_side=0.25,
                          ref=None, F=None, min_along_mm=None):
    """The hinge perpendicular to the bone (a ROLL choice) about which a
    probe_deg turn of the whole thumb moves the tip furthest into the palm
    AND toward the fingers: the official opposition-flexion criterion
    (geometric mean of the two components, each fraction above its floor)
    applied to every roll instead of only the six cardinals of one arbitrary
    roll. Returns (H unit vector, stats) with a positive turn about H
    closing the thumb, or (None, reason)."""
    u = unit(bone_dir)
    ref = np.asarray(ref if ref is not None else (1.0, 0.0, 0.0), float)
    e1 = ref - (ref @ u) * u
    if np.linalg.norm(e1) < 1e-9:
        e1 = np.array([0.0, 0.0, 1.0]) - u[2] * u
    e1 = unit(e1)
    e2 = np.cross(u, e1)
    best = None
    N = unit(N)
    fd = unit(finger_dir)
    for phi in np.arange(0.0, 360.0, step_deg):
        H = np.cos(np.radians(phi)) * e1 + np.sin(np.radians(phi)) * e2
        d = rotate_about(tip, pivot, H, probe_deg) - np.asarray(tip, float)
        tot = float(np.linalg.norm(d))
        if tot <= 0:
            continue
        into, side = float(d @ N), float(d @ fd)
        if into <= 0 or side <= 0:
            continue
        if F is not None and min_along_mm is not None and                 float(d @ unit(F)) * 1000.0 < min_along_mm:
            continue
        if into / tot < min_palmar or side / tot < min_side:
            continue
        score = float(np.sqrt(into * side))
        if best is None or score > best[0]:
            best = (score, H, {"phi_deg": float(phi), "into_mm": into * 1000.0,
                               "finger_side_mm": side * 1000.0,
                               "palmar_fraction": into / tot,
                               "finger_side_fraction": side / tot})
    if best is None:
        return None, "no roll gives a qualifying opposition flexion"
    return best[1], best[2]


def declared_hinge(pivot, tip, target, bone_dir=None):
    """The project's opposition-hinge convention (`digit_axis.elect_closing_axis`
    with no palm normal, basis `tip-to-target`): unit(cross(tip - pivot,
    target - pivot)), oriented so a POSITIVE turn shortens the tip-to-target
    distance. When `bone_dir` is given the hinge is also reduced to its part
    perpendicular to the bone (a roll can only pick a hinge perpendicular to
    the bone's own axis); the angle that costs is returned."""
    pivot = np.asarray(pivot, float)
    reach = np.asarray(tip, float) - pivot
    toward = np.asarray(target, float) - pivot
    H = unit(np.cross(reach, toward))
    fwd = rotate_about(tip, pivot, H, 1.0)
    bwd = rotate_about(tip, pivot, H, -1.0)
    if np.linalg.norm(bwd - target) < np.linalg.norm(fwd - target):
        H = -H
    lost = 0.0
    if bone_dir is not None:
        u = unit(bone_dir)
        Hp = H - (H @ u) * u
        lost = float(np.degrees(np.arccos(np.clip(unit(Hp) @ H, -1, 1))))
        H = unit(Hp)
    return H, lost


def set_bone_weight(old: dict, bone: str, target: float):
    """Set `bone`'s weight to `target` of the row total (up OR down), scaling
    every other influence proportionally so the total is unchanged. None when
    the row already carries `target` (within 1e-9)."""
    total = float(sum(old.values()))
    cur = float(old.get(bone, 0.0))
    want = target * total
    if abs(want - cur) <= 1e-9:
        return None
    rest = total - cur
    if rest <= 1e-12:
        return None            # nothing to hand the difference to
    k = (total - want) / rest
    new = {b: w * k for b, w in old.items() if b != bone}
    if want > 0.0:
        new[bone] = want
    return new
