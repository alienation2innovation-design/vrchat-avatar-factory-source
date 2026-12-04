"""z34 -- reconcile what the hand actually LOOKS like. Measures only.

    blender --background --factory-startup --python handreconcile.py -- \
        --mode survey --blend <file.blend> --label <name> --index <out.json>

THIS MODULE AUTHORS NOTHING. It has no `save_as_mainfile`, no
`bmesh.ops` that writes back, and no material assignment that outlives
the process. `tests/unit/motion/test_handreconcile.py` asserts that
from the AST rather than from this sentence, because a docstring is
not a control.

WHY IT EXISTS
-------------
Gary rejected `z30-collar-release` ON APPEARANCE and named four things
to reconcile against each other: the thumb emerging beneath an adjacent
digit, the angular protrusions and malformed transitions, the UV
striping, and any RENDERING ARTIFACT that might be doing some of the
work. Three of those four had already been attributed -- twice to the
wrong cause -- so this lane measures each one where it lives:

  * the thumb emergence is a BONE PLACEMENT fact, so it is measured
    from bone heads in the hand's own palm frame (`thumb_emergence`);
  * the striping is a UV fact, so it is measured as the ANISOTROPY of
    the 3D->UV map per triangle (`uv_jacobian_singulars`), which is the
    quantity a stretched texture band actually shows;
  * the protrusions are a GEOMETRY fact, so they are measured as
    dihedral angles and open boundary edges;
  * the render settings are an IMAGE fact, so they are measured off the
    committed PNGs (`headroom_stops`, `local_cv`), never re-argued.

Each of those is a different instrument on purpose. The campaign's two
most expensive errors were both a hypothesis read as a conclusion
because one instrument was asked a question it could not answer.

THE STRIPING METRIC, AND WHY IT IS THE RATIO
--------------------------------------------
`handshell.affine_uv_fit` solves ONE affine `uv = A p + c` for a whole
patch. An affine map has constant singular values, so it stretches the
texture by a FIXED ratio everywhere it is applied. Over a fingertip cap
-- the domain it was written for, and where it interpolates -- that
ratio is near 1. Extrapolated across a 54 mm digit it is not, and the
visible consequence is a texture whose bands are squashed along one
axis and stretched along the other: herringbone.

So the number that predicts striping is `sigma_max / sigma_min` of the
Jacobian, not the area scale. A face can carry the correct number of
texels and still stripe. Reporting area alone is how a UV defect gets
mistaken for a shading one.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
except ImportError:                               # pragma: no cover
    bpy = None

SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: A triangle whose 3D->UV map stretches one axis this many times more
#: than the other is called ANISOTROPIC here. 2.0 is not a threshold
#: anything passes or fails -- nothing in this lane gates -- it is the
#: reporting bucket, chosen because a 2:1 stretch is the point at which
#: a square texel becomes a visibly rectangular one at this render
#: resolution. The full distribution is reported beside it so a reader
#: can pick their own.
ANISOTROPY_BUCKET = 2.0

#: Faces meeting at a dihedral sharper than this are reported as an
#: ANGULAR EDGE. Again a bucket, not a gate.
DIHEDRAL_BUCKET_DEG = 60.0


# ---------------------------------------------------------------------
# pure geometry -- no bpy
# ---------------------------------------------------------------------

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def _norm(a):
    return math.sqrt(_dot(a, a))


def _unit(a):
    n = _norm(a)
    if n < 1e-12:
        return None
    return (a[0] / n, a[1] / n, a[2] / n)


def uv_jacobian_singulars(p0, p1, p2, uv0, uv1, uv2):
    """Singular values of the linear part of the 3D->UV map, largest first.

    The triangle is expressed in an orthonormal basis of its OWN plane,
    which is what makes this a 2x2 problem and the answer independent of
    how the mesh happens to be oriented in world space. Returns
    ``(sigma_max, sigma_min)`` in UV units per metre, or ``None`` when
    the triangle is degenerate in 3D or in UV.

    ``sigma_max / sigma_min`` is the anisotropy: how much more a texture
    band is stretched along one direction than the other. It is 1.0 for
    a similarity (a rotation and a uniform scale), which is the only
    kind of UV map that cannot stripe.
    """
    e1, e2 = _sub(p1, p0), _sub(p2, p0)
    n = _cross(e1, e2)
    if _norm(n) < 1e-18:
        return None
    bx = _unit(e1)
    if bx is None:
        return None
    nz = _unit(n)
    by = _cross(nz, bx)
    # triangle edges in the plane basis
    a11, a21 = _dot(e1, bx), _dot(e1, by)
    a12, a22 = _dot(e2, bx), _dot(e2, by)
    det = a11 * a22 - a12 * a21
    if abs(det) < 1e-18:
        return None
    # UV edges
    d1 = (uv1[0] - uv0[0], uv1[1] - uv0[1])
    d2 = (uv2[0] - uv0[0], uv2[1] - uv0[1])
    # J maps plane coords -> uv;  J * [e1|e2]_plane = [d1|d2]
    inv = ((a22 / det, -a12 / det), (-a21 / det, a11 / det))
    j11 = d1[0] * inv[0][0] + d2[0] * inv[1][0]
    j12 = d1[0] * inv[0][1] + d2[0] * inv[1][1]
    j21 = d1[1] * inv[0][0] + d2[1] * inv[1][0]
    j22 = d1[1] * inv[0][1] + d2[1] * inv[1][1]
    # singular values of the 2x2 J, closed form
    e = (j11 + j22) / 2.0
    f = (j11 - j22) / 2.0
    g = (j21 + j12) / 2.0
    h = (j21 - j12) / 2.0
    q = math.hypot(e, h)
    r = math.hypot(f, g)
    smax, smin = q + r, abs(q - r)
    if smax < 1e-18:
        return None
    return (smax, smin)


def uv_anisotropy(p0, p1, p2, uv0, uv1, uv2):
    """``sigma_max / sigma_min``, or ``None`` when undefined.

    A FOLDED or fully collapsed triangle -- one whose UV image has zero
    area -- returns ``inf`` rather than a number, because that is not a
    large stretch, it is a map with no inverse, and averaging it into a
    mean would quietly hide it.
    """
    sv = uv_jacobian_singulars(p0, p1, p2, uv0, uv1, uv2)
    if sv is None:
        return None
    smax, smin = sv
    if smin < smax * 1e-9:
        return float("inf")
    return smax / smin


def axial_fraction(p, root, tip):
    """Where ``p`` sits along ``root -> tip``, clamped to [0, 1].

    Deliberately the projection onto the chain axis and NOT the distance
    from the root: a digit that curls would otherwise report its tip as
    proximal. Nothing here is posed, but the number has to keep meaning
    the same thing if anything ever is.
    """
    axis = _sub(tip, root)
    n2 = _dot(axis, axis)
    if n2 < 1e-18:
        return None
    t = _dot(_sub(p, root), axis) / n2
    return max(0.0, min(1.0, t))


def dihedral_deg(n0, n1):
    """Angle between two face normals in degrees, 0 = coplanar."""
    u0, u1 = _unit(n0), _unit(n1)
    if u0 is None or u1 is None:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(u0, u1)))))


def palm_basis(hand_head, middle_tip, index_head, little_head):
    """The hand's own orthonormal frame, from the RIG.

    ``f`` along the middle digit, ``s`` across the knuckles from Little
    to Index, ``n = f x s`` the palm normal. Deliberately identical in
    construction to `handboards.hand_frame`, so a number measured here
    and a picture framed there are in the SAME basis.

    NOTE, and it is load-bearing: `n` from this cross product is a
    LEFT-handed normal on the right hand. That is recorded in this
    repository already -- two probes flipped `n` alone and moved
    coordinates 137.6 mm on the Right and 0.0 on the Left. So callers
    must not compare a signed `n` component across sides without saying
    which convention they are in; `thumb_emergence` returns the sign
    convention it used, per side, rather than assuming.
    """
    f = _unit(_sub(middle_tip, hand_head))
    s_raw = _sub(index_head, little_head)
    if f is None:
        return None
    s = _unit(_sub(s_raw, tuple(c * _dot(s_raw, f) for c in f)))
    if s is None:
        return None
    n = _unit(_cross(f, s))
    return {"f": f, "s": s, "n": n, "origin": hand_head}


def thumb_emergence(heads, side, basis, adjacent="Little"):
    """Where the thumb's root sits relative to the adjacent digit's knuckle.

    This is the measurement behind `ZYVRAX-THUMB-FLESH.md` 5.2 item 1,
    "it emerges from beneath the adjacent digit, not from a thenar
    mass", recorded there as 28.2 mm volar and 3.1 mm further out.
    Re-derived here rather than quoted, because the point of this lane
    is whether it is STILL TRUE of the current lineage.

    ``volar_mm`` is positive when the thumb root is on the PALM side of
    the adjacent knuckle -- i.e. tucked underneath it. ``spread_mm`` is
    positive when it is further out across the knuckle row, which is
    where a thenar mass would put it. ``axial_mm`` is positive when it
    is further along the hand toward the fingertips.

    The adjacent digit defaults to ``Little`` and NOT to ``Index``:
    measured along the Hand bone the digit roots run Thumb 86.03,
    Little 107.69, Middle 121.47, Index 130.01 mm, so Little is the
    digit the thumb actually sits under. `contracts/` elects the
    opposition axis toward IndexDistal, the FURTHEST digit, which is a
    separate and already-recorded disagreement.
    """
    tk = "{0}ThumbProximal".format(side)
    ak = "{0}{1}Proximal".format(side, adjacent)
    if tk not in heads or ak not in heads:
        return None
    d = _sub(heads[tk], heads[ak])
    # `n` is f x s, which is palmar-negative on the Left and
    # palmar-positive on the Right (the left-handed-frame fact above).
    n_sign = -1.0 if side == "Left" else 1.0
    return {
        "side": side,
        "thumb_bone": tk,
        "adjacent_bone": ak,
        "volar_mm": round(_dot(d, basis["n"]) * 1000.0 * n_sign, 4),
        "spread_mm": round(_dot(d, basis["s"]) * 1000.0, 4),
        "axial_mm": round(_dot(d, basis["f"]) * 1000.0, 4),
        "separation_mm": round(_norm(d) * 1000.0, 4),
        "n_sign_applied": n_sign,
        "convention": ("volar_mm > 0 means the thumb root is on the palm "
                       "side of the adjacent knuckle; the sign flip is "
                       "the left-handed palm frame on the Right hand"),
    }


def bucket_stats(values, bucket):
    """Count, mean, median, p90, max and over-bucket fraction.

    ``inf`` members are counted separately and EXCLUDED from the mean,
    because one degenerate face must not be able to make a whole region
    report an infinite average and so become unreadable.
    """
    finite = [v for v in values if v is not None and math.isfinite(v)]
    infinite = sum(1 for v in values if v is not None and math.isinf(v))
    none = sum(1 for v in values if v is None)
    if not finite:
        return {"n": 0, "degenerate": infinite, "undefined": none}
    ordered = sorted(finite)
    n = len(ordered)

    def q(p):
        return ordered[min(n - 1, max(0, int(round(p * (n - 1)))))]

    over = sum(1 for v in finite if v > bucket) + infinite
    return {
        "n": n,
        "degenerate": infinite,
        "undefined": none,
        "mean": round(sum(ordered) / n, 5),
        "median": round(q(0.5), 5),
        "p90": round(q(0.9), 5),
        "p99": round(q(0.99), 5),
        "max": round(ordered[-1], 5),
        "over_{0}".format(bucket): over,
        "over_fraction": round(over / float(n + infinite), 5),
    }


# ---------------------------------------------------------------------
# pure image analysis -- numpy, no bpy, no render
# ---------------------------------------------------------------------

def subject_mask(rgb, tol=0.03):
    """Boolean mask of the SUBJECT, background sampled from the corners.

    The background here is a flat grey, not black: reading the mask off
    a luminance threshold puts 810,000 background pixels into the
    subject and every statistic computed on it becomes a statistic about
    the backdrop. That is not hypothetical -- it is what the first pass
    of this analysis did, and the ratio it produced pointed the wrong
    way.
    """
    import numpy as np
    corners = np.concatenate([rgb[:20, :20].reshape(-1, 3),
                              rgb[:20, -20:].reshape(-1, 3),
                              rgb[-20:, :20].reshape(-1, 3),
                              rgb[-20:, -20:].reshape(-1, 3)])
    bg = np.median(corners, axis=0)
    return np.abs(rgb - bg).max(axis=2) > tol, bg


def headroom_stops(rgb, mask):
    """How many stops of range the SUBJECT leaves unused, and clipping.

    Positive ``headroom_stops`` means the frame is DARKER than it could
    be: the brightest part of the subject sits that many stops below
    full scale. This is the instrument for "a defect that is partly a
    render setting must be named as such" -- an under-exposed control
    hides shading, and an over-exposed one hides it just as effectively
    at the other end.
    """
    import numpy as np
    lin = np.asarray(rgb, dtype=np.float64) ** 2.2
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    sub = lum[mask]
    if sub.size == 0:
        return None
    p99 = float(np.percentile(sub, 99.0))
    srgb = (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1]
            + 0.0722 * rgb[..., 2])[mask]
    return {
        "subject_px": int(sub.size),
        "linear_p50": round(float(np.percentile(sub, 50.0)), 6),
        "linear_p99": round(p99, 6),
        "headroom_stops": (round(float(-math.log2(p99)), 4)
                           if p99 > 0 else None),
        "clipped_px": int((srgb > 0.996).sum()),
        "crushed_px": int((srgb < 0.02).sum()),
        "clipped_fraction": round(float((srgb > 0.996).mean()), 5),
        "crushed_fraction": round(float((srgb < 0.02).mean()), 5),
    }


def local_cv(rgb, mask, radius=3, lit_percentile=55.0):
    """Local coefficient of variation over the WELL-LIT subject.

    Standard deviation divided by mean in a small window, which is
    invariant to a global exposure gain -- so a textured frame at -1.0
    stops and a clay frame at -5.0 stops can be compared without either
    being re-rendered. Restricted to the lit part because the crushed
    shadows of an under-exposed control are dominated by sampling noise,
    and noise is high-frequency too.
    """
    import numpy as np
    lin = np.asarray(rgb, dtype=np.float64) ** 2.2
    y = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]

    def box(a):
        n = 2 * radius + 1
        c = np.cumsum(np.cumsum(np.pad(a, radius + 1, mode="edge"), 0), 1)
        s = c[n:, n:] - c[:-n, n:] - c[n:, :-n] + c[:-n, :-n]
        return s[:a.shape[0], :a.shape[1]] / float(n * n)

    mu = box(y)
    var = np.maximum(box(y * y) - mu * mu, 0.0)
    cv = np.sqrt(var) / np.maximum(mu, 1e-9)
    if not mask.any():
        return None, mask
    lit = mask & (y > np.percentile(y[mask], lit_percentile))
    return cv, lit


def frame_delta(rgb_a, rgb_b):
    """RMS, max and over-threshold pixel counts between two frames.

    Exists because every one of z30's 120 frames has a different
    sha256 and TWELVE of them are pixel-identical. A digest answers
    "are these the same bytes"; only this answers "does this look
    different", and the campaign's question is the second one.
    """
    import numpy as np
    a = np.asarray(rgb_a, dtype=np.float64) * 255.0
    b = np.asarray(rgb_b, dtype=np.float64) * 255.0
    d = np.abs(a - b)
    per_px = d.max(axis=2)
    return {
        "rms_levels": round(float(np.sqrt((d ** 2).mean())), 5),
        "max_levels": int(round(float(d.max()))),
        "px_over_2": int((per_px > 2).sum()),
        "px_over_16": int((per_px > 16).sum()),
        "px_total": int(per_px.size),
    }


# ---------------------------------------------------------------------
# the Blender survey -- reads, measures, writes ONE json
# ---------------------------------------------------------------------

def _resolve(kind):                               # pragma: no cover
    hits = [o for o in bpy.data.objects if o.type == kind]
    if not hits:
        raise RuntimeError("no {0} in the scene".format(kind))
    return max(hits, key=lambda o: len(o.data.vertices)) if kind == "MESH" \
        else hits[0]


def _region_labels(ob, bone_names):               # pragma: no cover
    """Dominant-influence label per vertex, restricted to hand bones.

    This is a DOMINANT-INFLUENCE label and nothing more -- the same
    thing `vertex_region` is, and it is recorded here so nobody reads it
    as a claim about geometry. A vertex whose mass is split three ways
    can fail to reach any single bone's plurality by much; it is
    labelled by the argmax regardless, and the runner-up margin is
    reported so a reader can see how firm the label was.
    """
    idx_to_name = {i: g.name for i, g in enumerate(ob.vertex_groups)}
    labels = {}
    for v in ob.data.vertices:
        best_w = 0.0
        best_name = None
        second = 0.0
        for g in v.groups:
            name = idx_to_name.get(g.group)
            if name not in bone_names:
                continue
            if g.weight > best_w:
                second, best_w, best_name = best_w, g.weight, name
            elif g.weight > second:
                second = g.weight
        if best_name is not None:
            labels[v.index] = (best_name, best_w, second)
    return labels


def chain_span(bones, side, region):              # pragma: no cover
    """``(root, tip)`` of a digit chain, or ``None`` for Palm/Transition.

    Root is ``{side}{Digit}Proximal.head`` and tip is
    ``{side}{Digit}Distal.tail`` -- the whole physical digit, so an
    axial fifth means the same span on every digit and the fifths are
    comparable across them.
    """
    if region not in DIGITS:
        return None
    a = "{0}{1}Proximal".format(side, region)
    b = "{0}{1}Distal".format(side, region)
    if a not in bones or b not in bones:
        return None
    return (tuple(bones[a].head_local), tuple(bones[b].tail_local))


def _digit_of(bone_name, side):                   # pragma: no cover
    for d in DIGITS:
        if bone_name.startswith("{0}{1}".format(side, d)):
            return d
    if bone_name == "{0}Hand".format(side):
        return "Palm"
    return None


def survey_main(args):                            # pragma: no cover
    import hashlib
    blend = Path(args.blend)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    bones = arm.data.bones
    me = ob.data

    heads = {b.name: tuple(b.head_local) for b in bones}
    report = {
        "schema": "af-z34-hand-reconcile/1",
        "lane": "z34-visible-form-reconciliation",
        "subject": str(blend),
        "subject_sha256": hashlib.sha256(blend.read_bytes()).hexdigest(),
        "label": args.label,
        "mesh": ob.name,
        "vertices": len(me.vertices),
        "polygons": len(me.polygons),
        "authors_nothing": True,
        "uv_layer": me.uv_layers.active.name if me.uv_layers.active else None,
        "sides": {},
    }

    uvl = me.uv_layers.active
    positions = [tuple(v.co) for v in me.vertices]

    for side in SIDES:
        need = ["{0}Hand".format(side),
                "{0}MiddleDistal".format(side),
                "{0}IndexProximal".format(side),
                "{0}LittleProximal".format(side)]
        if any(n not in bones for n in need):
            report["sides"][side] = {"skipped": "missing bones", "need": need}
            continue
        basis = palm_basis(heads["{0}Hand".format(side)],
                           tuple(bones["{0}MiddleDistal".format(side)]
                                 .tail_local),
                           heads["{0}IndexProximal".format(side)],
                           heads["{0}LittleProximal".format(side)])
        bone_names = {"{0}Hand".format(side)}
        for d in DIGITS:
            for j in JOINTS:
                nm = "{0}{1}{2}".format(side, d, j)
                if nm in bones:
                    bone_names.add(nm)
        labels = _region_labels(ob, bone_names)

        # face -> region by majority of its labelled corners
        per_region_aniso = {}
        per_region_area = {}
        per_region_faces = {}
        per_region_axial = {}
        face_region = {}
        weak_labels = 0
        for poly in me.polygons:
            vids = list(poly.vertices)
            tally = {}
            for vid in vids:
                lab = labels.get(vid)
                if lab is None:
                    continue
                if lab[1] - lab[2] < 0.1:
                    weak_labels += 1
                dg = _digit_of(lab[0], side)
                if dg:
                    tally[dg] = tally.get(dg, 0) + 1
            if not tally:
                continue
            if max(tally.values()) * 2 <= len(vids):
                region = "Transition"
            else:
                region = max(tally.items(), key=lambda kv: kv[1])[0]
            # fan-triangulate and take the worst corner triangle
            worst = None
            for k in range(1, len(vids) - 1):
                tri = (vids[0], vids[k], vids[k + 1])
                lp = [poly.loop_start + vids.index(t) for t in tri]
                try:
                    uvs = [tuple(uvl.data[i].uv) for i in lp]
                except (IndexError, AttributeError):
                    uvs = None
                if uvs is None:
                    continue
                a = uv_anisotropy(positions[tri[0]], positions[tri[1]],
                                  positions[tri[2]], uvs[0], uvs[1], uvs[2])
                if a is None:
                    continue
                if worst is None or a > worst:
                    worst = a
            per_region_aniso.setdefault(region, []).append(worst)
            per_region_area[region] = per_region_area.get(region, 0.0) \
                + poly.area
            per_region_faces[region] = per_region_faces.get(region, 0) + 1
            face_region[poly.index] = region
            # WHERE along the digit does this face sit? The striping
            # hypothesis and the fingertip-cap hypothesis predict
            # different answers, and only position separates them.
            chain = chain_span(bones, side, region)
            if chain is not None:
                t = axial_fraction(tuple(poly.center), chain[0], chain[1])
                fifth = min(4, max(0, int(t * 5.0)))
                per_region_axial.setdefault(region, {}).setdefault(
                    fifth, []).append(worst)

        # dihedral angles across every edge whose two faces are both in
        # the hand
        face_of_edge = {}
        normals = {p.index: tuple(p.normal) for p in me.polygons}
        for p in me.polygons:
            vids = list(p.vertices)
            for i in range(len(vids)):
                e = tuple(sorted((vids[i], vids[(i + 1) % len(vids)])))
                face_of_edge.setdefault(e, []).append(p.index)
        dihedrals = []
        boundary = 0
        nonmanifold = 0
        sharp_by_region = {}
        sharpest = []
        for e, fs in face_of_edge.items():
            if not (e[0] in labels and e[1] in labels):
                continue
            if len(fs) == 1:
                boundary += 1
                continue
            if len(fs) > 2:
                nonmanifold += 1
                continue
            ang = dihedral_deg(normals[fs[0]], normals[fs[1]])
            dihedrals.append(ang)
            if ang is None or ang <= DIHEDRAL_BUCKET_DEG:
                continue
            # A sharp edge is attributed to a region ONLY when both its
            # faces agree; an edge between two regions is its own answer
            # and is reported as a SEAM, because "the thumb has N sharp
            # edges" and "the thumb JOINS the palm along N sharp edges"
            # are different claims and only the second is a transition
            # defect.
            r0 = face_region.get(fs[0])
            r1 = face_region.get(fs[1])
            if r0 is None or r1 is None:
                key = "unlabelled"
            elif r0 == r1:
                key = r0
            else:
                key = "seam:" + "|".join(sorted((r0, r1)))
            sharp_by_region[key] = sharp_by_region.get(key, 0) + 1
            mid = tuple((positions[e[0]][i] + positions[e[1]][i]) * 0.5
                        for i in range(3))
            sharpest.append((round(ang, 3), key,
                             [round(_dot(_sub(mid, basis["origin"]),
                                         basis[k]) * 1000.0, 2)
                              for k in ("f", "s", "n")]))
        sharpest.sort(reverse=True)

        # Every hand bone's head AND tail, in the palm frame and in
        # local coordinates. Dumped rather than reduced because
        # `ZYVRAX-THUMB-FLESH.md` 5.2 item 1 quotes "28.2 mm volar and
        # 3.1 mm further out in X" without saying which two points or
        # which axis, and a lane that guesses one pair and reports a
        # mismatch has refuted nothing. With the raw dump a reader can
        # check every candidate pair themselves.
        bone_dump = {}
        for nm in sorted(bone_names):
            b = bones[nm]
            h, t = tuple(b.head_local), tuple(b.tail_local)
            bone_dump[nm] = {
                "head_local_m": [round(c, 6) for c in h],
                "tail_local_m": [round(c, 6) for c in t],
                "head_palm_mm": [round(_dot(_sub(h, basis["origin"]),
                                            basis[k]) * 1000.0, 4)
                                 for k in ("f", "s", "n")],
                "tail_palm_mm": [round(_dot(_sub(t, basis["origin"]),
                                            basis[k]) * 1000.0, 4)
                                 for k in ("f", "s", "n")],
            }

        report["sides"][side] = {
            "labelled_vertices": len(labels),
            "weak_label_corners": weak_labels,
            "palm_basis": {k: [round(c, 8) for c in basis[k]]
                           for k in ("f", "s", "n")},
            "palm_origin_local_m": [round(c, 6) for c in basis["origin"]],
            "bones": bone_dump,
            "anisotropy_by_digit_and_axial_fifth": {
                r: {str(k): bucket_stats(v, ANISOTROPY_BUCKET)
                    for k, v in sorted(d.items())}
                for r, d in sorted(per_region_axial.items())},
            "sharp_edges_by_region": sharp_by_region,
            "sharpest_edges_palm_mm_fsn": sharpest[:40],
            "thumb_emergence_vs_Little": thumb_emergence(heads, side, basis,
                                                         "Little"),
            "thumb_emergence_vs_Index": thumb_emergence(heads, side, basis,
                                                        "Index"),
            "uv_anisotropy_by_region": {
                r: bucket_stats(v, ANISOTROPY_BUCKET)
                for r, v in sorted(per_region_aniso.items())},
            "faces_by_region": per_region_faces,
            "area_m2_by_region": {r: round(a, 8)
                                  for r, a in sorted(per_region_area.items())},
            "dihedral_deg": bucket_stats(dihedrals, DIHEDRAL_BUCKET_DEG),
            "open_boundary_edges": boundary,
            "nonmanifold_edges": nonmanifold,
        }

    out = Path(args.index)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print("Z34_SURVEY_OK", args.label, len(me.polygons))
    return 0


def cli(argv=None):                               # pragma: no cover
    ap = argparse.ArgumentParser(prog="handreconcile")
    ap.add_argument("--mode", required=True, choices=("survey",))
    ap.add_argument("--blend", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--index", required=True)
    return survey_main(ap.parse_args(argv))


if __name__ == "__main__":                        # pragma: no cover
    _argv = (sys.argv[sys.argv.index("--") + 1:]
             if "--" in sys.argv else sys.argv[1:])
    try:
        _code = cli(_argv)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(_code or 0))
