"""Bone-to-mesh alignment and elbow-hinge measurement, host-side (pure numpy).

WHY: a viewport can show a skeleton offset from the anatomy for two very
different reasons -- the armature is displayed/evaluated differently from the
mesh (object transforms, pose vs rest position, modifiers), or the joints
really sit away from the surface anatomy. Neither is assumed. Everything here
is computed in ONE world frame from a skin export (world-space rest vertices,
normalised weights, bone rest matrices already carried to world), so no object
transform or viewport setting can enter it.

THREE QUESTIONS, THREE MEASURES, each with an honest uncertainty:

  1. WHERE is the elbow? `centreline_elbow`: ring centroids along the arm form
     a centreline; two straight lines are fitted with the break station chosen
     by least squares; their closest-approach point is the mesh's own elbow.
     The bone LowerArm head is compared with it (chord station, mm, 3-D mm).
     This is an ESTIMATE (the break of a ~10-20 deg bend in a muscular arm is
     not sharp); `fit_uncertainty_mm` is the spread of that point over the
     admissible break stations, and no joint is ever moved on it.
  2. WHICH WAY does it bend? `hinge_report`: the rig's bind hinge
     (cross(upper, forearm)), the ANATOMICAL forward-flexion hinge for the
     upper-arm direction (cross(upper, forward)) and the angle between them.
     If a forward flexion is what an animator asks of Forearm Stretch, the
     hand travels in the plane perpendicular to the hinge: the angle between
     the two hinges is the angle between that plane and the forward plane.
  3. WHAT does the mesh say its elbow axis is? `section_axes`: the principal
     axes of arm cross-sections near the elbow (the widest dimension at a real
     elbow lies along its flexion axis). Weak where the section is round
     (ratio near 1) -- the ratio is reported with it.
"""
from __future__ import annotations

import numpy as np


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def angle_between_axes_deg(a, b):
    """Angle between two AXES (direction sign ignored), degrees in [0, 90]."""
    a, b = _unit(a), _unit(b)
    return float(np.degrees(np.arccos(np.clip(abs(float(a @ b)), 0.0, 1.0))))


def bone_heads(bone_rest_world, bones, names):
    """{name: head (3,)} from the export's bone_rest_world 4x4s."""
    ix = {n: i for i, n in enumerate(bones)}
    return {n: np.asarray(bone_rest_world[ix[n]])[:3, 3] for n in names if n in ix}


def arm_mask(co, weights, groups, side, chord_a, chord_b, *, max_radius_m=0.12, min_weight=0.5,
             segment_groups=None):
    """Boolean mask of the vertices that belong to the arm between the shoulder
    and the wrist: near the chord, between its ends, dominated by arm groups."""
    co = np.asarray(co, float)
    d = np.asarray(chord_b, float) - np.asarray(chord_a, float)
    L = float(np.linalg.norm(d))
    d = d / L
    t = (co - chord_a) @ d / L
    perp = co - (np.asarray(chord_a, float) + np.outer(t, d) * L)
    r = np.linalg.norm(perp, axis=1)
    names = segment_groups or (side + "UpperArm", side + "LowerArm", "Z" + side + "LowerArmTwist",
                               "Z" + side + "LowerArmTwist1")
    cols = [groups.index(g) for g in names if g in groups]
    armw = np.asarray(weights)[:, cols].sum(axis=1) if cols else np.zeros(len(co))
    return (t > 0.0) & (t < 1.0) & (r < max_radius_m) & (armw > min_weight), t


def ring_centroids(co, mask, t, stations, half_width=0.02, min_vertices=20):
    """[(station, centroid (3,), n)] for stations with enough vertices."""
    out = []
    for tt in stations:
        s = mask & (np.abs(t - tt) < half_width)
        if int(s.sum()) >= min_vertices:
            out.append((float(tt), np.asarray(co)[s].mean(axis=0), int(s.sum())))
    return out


def _fit_line(X):
    c = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - c)
    return c, vt[0]


def _closest_point_of_lines(c1, d1, c2, d2):
    A = np.array([[d1 @ d1, -d1 @ d2], [d1 @ d2, -d2 @ d2]])
    b = np.array([(c2 - c1) @ d1, (c2 - c1) @ d2])
    if abs(np.linalg.det(A)) < 1e-12:
        return None                       # parallel: no elbow
    s1, s2 = np.linalg.solve(A, b)
    return (c1 + s1 * d1 + c2 + s2 * d2) / 2.0


def centreline_elbow(centroids, chord_a, chord_b, *, edge=3, guard=2):
    """Fit two lines to the centreline; return the mesh's own elbow estimate.

    -> {"status", "point", "station", "bend_deg", "break_station",
        "fit_uncertainty_mm", "candidates"}; `fit_uncertainty_mm` is the
    spread (max distance from the best point) of the intersection over every
    break station whose total fit error is within 1.5x the best."""
    if len(centroids) < 2 * edge + 2:
        return {"status": "UNMEASURED", "why": "too few ring centroids (%d)" % len(centroids)}
    T = np.array([c[0] for c in centroids])
    C = np.array([c[1] for c in centroids])
    a, b = np.asarray(chord_a, float), np.asarray(chord_b, float)
    L = float(np.linalg.norm(b - a))
    d = (b - a) / L
    fits = []
    # GUARD BAND: ring slabs straddling the bend have centroids biased toward the inside of
    # the bend (an analytic 25 deg tube put the elbow 18 mm off with none), so each line is fitted
    # only to stations at least `guard` steps from the break.
    for k in range(edge + guard, len(T) - edge - guard):
        segs = (slice(0, k - guard + 1), slice(k + guard, None))
        if any(len(C[sl]) < 3 for sl in segs):
            continue
        err = 0.0
        for sl in segs:
            X = C[sl]
            _, s, _ = np.linalg.svd(X - X.mean(axis=0))
            err += float((s[1:] ** 2).sum())
        (c1, d1), (c2, d2) = _fit_line(C[segs[0]]), _fit_line(C[segs[1]])
        pt = _closest_point_of_lines(c1, d1, c2, d2)
        if pt is None:
            continue
        fits.append((err, k, pt, float(np.degrees(np.arccos(np.clip(abs(d1 @ d2), 0, 1))))))
    if not fits:
        return {"status": "UNDEFINED", "why": "the two fitted lines are parallel: the centreline has no bend"}
    best = min(fits, key=lambda f: f[0])
    near = [f for f in fits if f[0] <= 1.5 * best[0] + 1e-12]
    spread = max(float(np.linalg.norm(f[2] - best[2])) for f in near)
    pt = best[2]
    return {"status": "MEASURED", "point": pt, "station": float((pt - a) @ d / L), "bend_deg": best[3],
            "break_station": float(T[best[1]]), "fit_uncertainty_mm": 1000.0 * spread,
            "candidates": len(near)}


def hinge_report(upper_head, lower_head, hand_head, forward):
    """The rig's bind hinge, the anatomical forward-flexion hinge for the same
    upper-arm direction, and the angle between them (axes; sign ignored)."""
    u = _unit(np.asarray(lower_head, float) - np.asarray(upper_head, float))
    f = _unit(np.asarray(hand_head, float) - np.asarray(lower_head, float))
    bind = np.cross(u, f)
    bend_deg = float(np.degrees(np.arccos(np.clip(u @ f, -1, 1))))
    if float(np.linalg.norm(bind)) < 1e-9:
        return {"status": "UNDEFINED", "why": "straight elbow: no bind hinge", "bend_deg": bend_deg}
    bind = _unit(bind)
    anat = np.cross(u, _unit(forward))
    if float(np.linalg.norm(anat)) < 1e-9:
        return {"status": "UNDEFINED", "why": "the upper arm points along the forward axis"}
    anat = _unit(anat)
    return {"status": "MEASURED", "bind_hinge": bind, "anatomical_forward_hinge": anat,
            "bind_bend_deg": bend_deg, "angle_between_hinges_deg": angle_between_axes_deg(bind, anat)}


def section_axes(co, mask, t, lo, hi, chord_dir):
    """Principal axes of the arm cross-section over stations [lo, hi):
    -> {"major_axis", "major_mm", "minor_mm", "ratio", "n"} (axes in the
    plane perpendicular to the chord)."""
    s = mask & (t >= lo) & (t < hi)
    if int(s.sum()) < 20:
        return {"status": "UNMEASURED", "n": int(s.sum())}
    X = np.asarray(co)[s]
    Y = X - X.mean(axis=0)
    d = _unit(chord_dir)
    Y = Y - np.outer(Y @ d, d)
    w, v = np.linalg.eigh(Y.T @ Y / len(Y))
    return {"status": "MEASURED", "major_axis": v[:, -1], "major_mm": 2000.0 * float(np.sqrt(w[-1])),
            "minor_mm": 2000.0 * float(np.sqrt(max(w[-2], 1e-18))), "ratio": float(np.sqrt(w[-1] / max(w[-2], 1e-18))),
            "n": int(s.sum())}


def alignment_report(co, weights, groups, bone_rest_world, bones, side, forward):
    """One side, all of the above, in metres / degrees / millimetres as named."""
    U, L, H = side + "UpperArm", side + "LowerArm", side + "Hand"
    h = bone_heads(bone_rest_world, bones, [U, L, H])
    if len(h) != 3:
        return {"status": "MISSING", "why": "an arm bone is absent from the export"}
    mask, t = arm_mask(co, weights, groups, side, h[U], h[H])
    chord = h[H] - h[U]
    clen = float(np.linalg.norm(chord))
    cents = ring_centroids(co, mask, t, np.linspace(0.05, 0.95, 19))
    el = centreline_elbow(cents, h[U], h[H])
    tb = float((h[L] - h[U]) @ chord / clen ** 2)
    out = {"status": "MEASURED", "side": side, "chord_mm": 1000 * clen, "arm_vertices": int(mask.sum()),
           "bone_elbow_station": tb,
           "hinge": hinge_report(h[U], h[L], h[H], forward)}
    if el["status"] == "MEASURED":
        out["mesh_elbow"] = {"station": el["station"], "bend_deg": el["bend_deg"],
                             "fit_uncertainty_mm": el["fit_uncertainty_mm"],
                             "bone_minus_mesh_along_chord_mm": 1000 * (tb - el["station"]) * clen,
                             "bone_to_mesh_distance_mm": 1000 * float(np.linalg.norm(h[L] - el["point"])),
                             "point": el["point"]}
    else:
        out["mesh_elbow"] = el
    hinge = out["hinge"]
    axes = []
    for lo, hi in ((0.35, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.75)):
        s = section_axes(co, mask, t, lo, hi, chord)
        if s["status"] == "MEASURED" and hinge.get("status") == "MEASURED":
            s = dict(s, stations=[lo, hi],
                     angle_to_bind_hinge_deg=angle_between_axes_deg(s["major_axis"], hinge["bind_hinge"]),
                     angle_to_anatomical_hinge_deg=angle_between_axes_deg(s["major_axis"],
                                                                          hinge["anatomical_forward_hinge"]))
        axes.append(s)
    out["section_axes"] = axes
    return out
