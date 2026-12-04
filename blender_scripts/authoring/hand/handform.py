"""z37 -- what Gary is pointing at, and a UV repair that changes only UVs.

    blender --background --factory-startup --python handform.py -- \
        --mode probe    --blend <in.blend>  --out <dir>
    blender --background --factory-startup --python handform.py -- \
        --mode uvrepair --blend <in.blend>  --out <dir> \
        --scope <scope.json> --write <candidate.blend>
    blender --background --factory-startup --python handform.py -- \
        --mode score    --blend <any.blend> --out <dir> \
        --partition <base-partition.json>

THREE PARTS, THREE INSTRUMENTS, AND THEY ARE NOT INTERCHANGEABLE
---------------------------------------------------------------
Gary rejected this hand ON APPEARANCE and named two things in the left
lateral CLAY frame at f0 (`C-current-6071c3ee-left-hand-lateral-
f0p00000.png`, sha256 38fbf9f5...): a malformed finger/palm transition
on the pinky side, and a spike-like projection whose attachment is
unclear.

  * WHICH FACES -- a shaded render cannot name a face, so the faces are
    named here by index and by the bone that owns their vertices, and
    the naming is bound to the subject by sha256.

  * PENETRATION vs ATTACHMENT -- these have different repairs, and a
    shaded render cannot tell them apart because both look like one
    surface leaving another. `self_intersections` runs an exact
    triangle-triangle test over the whole hand; `plane_slice` cuts the
    thing open. Those two settle it and nothing else in this repository
    does.

  * THE STRIPING -- is a UV fact (chronicle seq 418, 427: a matched clay
    control shows the identical geometry with no striping, and the UVs
    are byte-identical across z21, z29 and z30, so no weight lever ever
    could have moved it). It is measured as `uv_anisotropy`, borrowed
    from `handreconcile` rather than reimplemented so that this lane's
    numbers and z34's are the same instrument.

THE SCOPE IS DERIVED, NOT INHERITED
-----------------------------------
Chronicle seq 419 approves a bounded candidate-only repair of the
implicated hand/thumb UV mapping and REQUIRES the affected scope to be
derived before anything is written. z34 named the producer --
`handshell.affine_uv_fit`, called at `handshell.py:488` and
`thumbshell.py:292`. This module does not take that on trust and does
not re-run the producer either: `derive_affine_domains` FITS one
`uv = A p + c` over a seed and then admits every face in the whole mesh
whose corners satisfy that same map to `AFFINE_TOL`. A face is in scope
because its UVs demonstrably ARE an affine function of position, which
is a property of the artifact in hand -- not because a document says
which function wrote them.

WHAT THIS MODULE MAY CHANGE
---------------------------
`--mode uvrepair` writes ONE thing: `loop[uv].uv`. It never touches
`vert.co`, never adds or removes an element, never touches a vertex
group, a shape key, an armature or a material. `write_candidate`
re-reads the saved file and asserts every vertex coordinate, every
shape-key point, every vertex-group weight and every bone matrix is
bit-identical to the source before it reports success, because "I only
changed UVs" is a claim and that comparison is the evidence for it.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Exits through `os._exit`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Vector
except ImportError:                               # pragma: no cover
    bpy = Vector = None

from blender_scripts.authoring import stage_report  # noqa: E402
from blender_scripts.authoring.hand import handreconcile as hr  # noqa: E402

SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Little")
JOINTS = ("Proximal", "Intermediate", "Distal")

#: A face is admitted to an affine domain when every one of its corners
#: reproduces the fitted `uv = A p + c` to within this, in UV units.
#: The UVs in a .blend are float32, so the floor on an exact
#: reproduction is around 1e-7; 2e-5 is three orders above that floor
#: and still four orders below the 0.1-ish UV extent of a digit island,
#: so it separates "this map wrote these UVs" from "these UVs happen to
#: be nearly flat here" without either being a judgement call. The
#: residual distribution is reported beside the count so the separation
#: can be checked rather than believed.
AFFINE_TOL = 2.0e-5

#: Two triangles that share a vertex are not tested against each other:
#: they meet by construction and every such pair would report as an
#: intersection. Only DISJOINT triangles can evidence a penetration.
_T0 = time.time()


def _stage(msg):                                  # pragma: no cover
    print("[handform {0:7.1f}s] {1}".format(time.time() - _T0, msg),
          flush=True)


class HandFormError(RuntimeError):
    """Refuse rather than author something that cannot be verified."""


# ---------------------------------------------------------------------
# pure helpers -- no bpy, so they are testable off a Blender lease
# ---------------------------------------------------------------------

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return None if n < 1e-15 else (a[0] / n, a[1] / n, a[2] / n)


def to_frame(p, origin, basis):
    """`p` in the orthonormal frame `basis = (f, s, n)` about `origin`."""
    d = sub(p, origin)
    return (dot(d, basis[0]), dot(d, basis[1]), dot(d, basis[2]))


# --- one affine uv = A p + c, and how well it holds ------------------

def solve_normal_4(ata, atb):
    """Gaussian elimination with partial pivoting, 4x4, two RHS.

    Deliberately the same shape as `handshell._solve4` -- this lane has
    to REPRODUCE the map that wrote the UVs it is auditing, and a
    different solver would leave any disagreement ambiguous between the
    map and the arithmetic.
    """
    n = 4
    m = [list(ata[i]) + list(atb[i]) for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-14:
            return None
        m[col], m[piv] = m[piv], m[col]
        inv = 1.0 / m[col][col]
        for j in range(col, n + 2):
            m[col][j] *= inv
        for r in range(n):
            if r == col:
                continue
            f = m[r][col]
            if f == 0.0:
                continue
            for j in range(col, n + 2):
                m[r][j] -= f * m[col][j]
    return [(m[i][4], m[i][5]) for i in range(n)]


def fit_affine_uv(samples):
    """Least-squares `uv = A p + c` over `[(p3, uv2), ...]`.

    Returns the 4x2 solution (rows = x, y, z, 1) or None. The samples
    are CENTRED first: a hand sits within a few decimetres of the
    origin but not at it, and the uncentred normal equations of a
    4-parameter fit over such a cloud are badly enough conditioned that
    the residual stops being a measurement of the fit.
    """
    if len(samples) < 4:
        return None
    n = float(len(samples))
    cx = sum(s[0][0] for s in samples) / n
    cy = sum(s[0][1] for s in samples) / n
    cz = sum(s[0][2] for s in samples) / n
    ata = [[0.0] * 4 for _ in range(4)]
    atb = [[0.0] * 2 for _ in range(4)]
    for p, uv in samples:
        row = (p[0] - cx, p[1] - cy, p[2] - cz, 1.0)
        for i in range(4):
            for j in range(4):
                ata[i][j] += row[i] * row[j]
            atb[i][0] += row[i] * uv[0]
            atb[i][1] += row[i] * uv[1]
    sol = solve_normal_4(ata, atb)
    if sol is None:
        return None
    # fold the centring back into the constant row so the returned
    # solution is a map on RAW positions and nothing downstream has to
    # remember that a centre was subtracted
    c0 = sol[3][0] - (cx * sol[0][0] + cy * sol[1][0] + cz * sol[2][0])
    c1 = sol[3][1] - (cx * sol[0][1] + cy * sol[1][1] + cz * sol[2][1])
    return [sol[0], sol[1], sol[2], (c0, c1)]


def apply_affine_uv(sol, p):
    return (p[0] * sol[0][0] + p[1] * sol[1][0] + p[2] * sol[2][0] + sol[3][0],
            p[0] * sol[0][1] + p[1] * sol[1][1] + p[2] * sol[2][1] + sol[3][1])


def affine_residuals(sol, samples):
    """Per-sample |uv - (A p + c)|, as a list."""
    out = []
    for p, uv in samples:
        q = apply_affine_uv(sol, p)
        out.append(math.hypot(q[0] - uv[0], q[1] - uv[1]))
    return out


# --- exact triangle-triangle intersection ----------------------------

def _plane_signed(tri, p):
    n = cross(sub(tri[1], tri[0]), sub(tri[2], tri[0]))
    return dot(n, sub(p, tri[0])), n


def tri_tri_intersect(a, b, eps=1e-12):
    """Do two 3D triangles intersect? Moller's interval test.

    Returns the intersection SEGMENT `(p, q)` when they cross, `None`
    when they do not, and the string ``"coplanar"`` when they lie in a
    common plane -- which is reported rather than resolved, because a
    coplanar overlap is a different defect from a penetration and
    silently folding it into either answer is how one becomes the
    other.
    """
    db = [_plane_signed(a, b[i])[0] for i in range(3)]
    na = _plane_signed(a, a[0])[1]
    if all(d > eps for d in db) or all(d < -eps for d in db):
        return None
    da = [_plane_signed(b, a[i])[0] for i in range(3)]
    nb = _plane_signed(b, b[0])[1]
    if all(d > eps for d in da) or all(d < -eps for d in da):
        return None
    if all(abs(d) <= eps for d in db) and all(abs(d) <= eps for d in da):
        return "coplanar" if _coplanar_overlap(a, b, na) else None
    d = cross(na, nb)
    axis = max(range(3), key=lambda i: abs(d[i]))
    if abs(d[axis]) < 1e-18:
        return None

    def interval(tri, dist):
        """Where `tri` crosses the other triangle's plane, projected on
        `axis`.

        Every edge that changes sign contributes a crossing, and every
        vertex ON the plane contributes itself. The textbook
        lone-vertex form of this is shorter and is WRONG when one
        vertex lies exactly on the plane with the other two straddling
        it -- it collapses the interval onto the on-plane vertex. That
        case is not exotic here: two triangles sharing a coincident
        vertex position hit it, and collapsing the interval turns a
        real crossing into a clean miss, which is the direction of
        error this lane can least afford.
        """
        proj = [tri[i][axis] for i in range(3)]
        pts = [proj[i] for i in range(3) if abs(dist[i]) <= eps]
        for i in range(3):
            j = (i + 1) % 3
            if (dist[i] > eps and dist[j] < -eps) \
                    or (dist[i] < -eps and dist[j] > eps):
                t = dist[i] / (dist[i] - dist[j])
                pts.append(proj[i] + (proj[j] - proj[i]) * t)
        if not pts:
            return None
        return (min(pts), max(pts))

    ia = interval(a, da)
    ib = interval(b, db)
    if ia is None or ib is None:
        return None
    lo = max(min(ia), min(ib))
    hi = min(max(ia), max(ib))
    if lo > hi + eps:
        return None
    return (lo, hi)


def _coplanar_overlap(a, b, n):
    """Do two triangles in a COMMON plane actually overlap?

    Without this, every pair of coplanar triangles reads as an
    intersection -- and this hand carries flat plates whose faces are
    coplanar by the hundred, so "coplanar" alone would report thousands
    of crossings that are nothing but a flat panel being flat.
    Separating-axis test on the six edge normals, in the plane's own
    2D coordinates.
    """
    axis = max(range(3), key=lambda i: abs(n[i]))
    ii, jj = [k for k in range(3) if k != axis]
    pa = [(p[ii], p[jj]) for p in a]
    pb = [(p[ii], p[jj]) for p in b]
    for tri in (pa, pb):
        for i in range(3):
            e = (tri[(i + 1) % 3][0] - tri[i][0],
                 tri[(i + 1) % 3][1] - tri[i][1])
            ax = (-e[1], e[0])
            ra = [ax[0] * p[0] + ax[1] * p[1] for p in pa]
            rb = [ax[0] * p[0] + ax[1] * p[1] for p in pb]
            if min(ra) > max(rb) + 1e-15 or min(rb) > max(ra) + 1e-15:
                return False
    return True


# --- cutting the thing open ------------------------------------------

def plane_slice(tris, origin, normal):
    """Segments where `tris` crosses the plane `(origin, normal)`.

    A cross-section is the only instrument in this module that can show
    whether one surface passes THROUGH another or merely leaves it, so
    it returns the raw segments and lets the caller chain them: a
    section that fails to close is itself the finding, and a chainer
    that silently bridged a gap would hide exactly that.
    """
    segs = []
    for tri in tris:
        d = [dot(sub(p, origin), normal) for p in tri]
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            if (d[i] > 0.0) != (d[j] > 0.0):
                t = d[i] / (d[i] - d[j])
                pts.append(add(tri[i], scale(sub(tri[j], tri[i]), t)))
            elif abs(d[i]) < 1e-15:
                pts.append(tri[i])
        # de-duplicate: a crossing through a vertex is found twice
        uniq = []
        for p in pts:
            if not any(norm(sub(p, q)) < 1e-12 for q in uniq):
                uniq.append(p)
        if len(uniq) == 2:
            segs.append((uniq[0], uniq[1]))
    return segs


def chain_segments(segs, tol=1e-6):
    """Chain segments into polylines. Open chains stay open.

    Endpoints are bucketed on a `tol` grid AND the 26 neighbouring
    cells are probed. The neighbour probe is not defensive padding: two
    triangles sharing an edge compute the same crossing point by the
    same arithmetic, so the two copies agree bit for bit -- but a point
    that lands within a rounding step of a cell boundary can still put
    its two copies in adjacent cells, and then a loop that IS closed
    reports as two open chains. A slice of a closed manifold has no
    open chains, so an open chain has to mean something; it cannot be
    allowed to mean "the grid was unlucky".
    """
    def key(p):
        return (int(math.floor(p[0] / tol)), int(math.floor(p[1] / tol)),
                int(math.floor(p[2] / tol)))

    ends = {}
    for i, (a, b) in enumerate(segs):
        for which, p in ((0, a), (1, b)):
            ends.setdefault(key(p), []).append((i, which))

    def candidates(p):
        k = key(p)
        out = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    out.extend(ends.get((k[0] + dx, k[1] + dy, k[2] + dz),
                                        ()))
        return out

    used = set()
    lines = []
    for i in range(len(segs)):
        if i in used:
            continue
        used.add(i)
        chain = [segs[i][0], segs[i][1]]
        for tail in (True, False):
            while True:
                tip = chain[-1] if tail else chain[0]
                nxt = None
                for j, which in candidates(tip):
                    if j in used:
                        continue
                    if norm(sub(segs[j][which], tip)) <= tol:
                        nxt = (j, segs[j][1 - which])
                        break
                if nxt is None:
                    break
                used.add(nxt[0])
                if tail:
                    chain.append(nxt[1])
                else:
                    chain.insert(0, nxt[1])
                if norm(sub(chain[0], chain[-1])) <= tol:
                    break
        lines.append(chain)
    return lines


def plane_fit(points):
    """`(centroid, normal, rms)` of the best-fit plane, by the smallest
    eigenvector of the covariance -- found by inverse iteration so this
    file keeps its promise of needing no numpy."""
    n = float(len(points))
    if n < 3:
        return None
    c = (sum(p[0] for p in points) / n,
         sum(p[1] for p in points) / n,
         sum(p[2] for p in points) / n)
    cov = [[0.0] * 3 for _ in range(3)]
    for p in points:
        d = sub(p, c)
        for i in range(3):
            for j in range(3):
                cov[i][j] += d[i] * d[j]
    best, best_rms = None, None
    for seed in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        v = seed
        for _ in range(64):
            w = tuple(sum(cov[i][j] * v[j] for j in range(3))
                      for i in range(3))
            # subtract the component we already have: power iteration on
            # (tr I - cov) converges to the SMALLEST eigenvector
            tr = cov[0][0] + cov[1][1] + cov[2][2]
            w = tuple(tr * v[i] - w[i] for i in range(3))
            u = unit(w)
            if u is None:
                break
            v = u
        rms = math.sqrt(sum(dot(sub(p, c), v) ** 2 for p in points) / n)
        if best_rms is None or rms < best_rms:
            best, best_rms = v, rms
    return (c, best, best_rms)


# --- the conformal solve --------------------------------------------

def cot_weights(p0, p1, p2):
    """Cotangents of the three corner angles, in corner order.

    NOT CLAMPED, and that is a correction. An obtuse triangle gives a
    negative cotangent and a Dirichlet Laplacian that is on its own
    indefinite, which is why clamping looks prudent -- but the energy
    being assembled is not the Dirichlet energy, it is
    `E_D - 2 * signed_area`, and that equals `area * (s1 - s2)^2` per
    triangle for ANY triangle shape. It is positive semi-definite by
    construction, so the guard protected nothing and cost accuracy
    exactly where accuracy was scarce: the first run clamped 8 corners
    in the Left Index cap, the one patch that then failed to reach the
    target, at median 2.11 against 1.22.

    Only a triangle with no area at all is skipped, and it is counted
    -- it contributes zero energy because its area IS zero, so
    dropping it changes nothing except avoiding a division.
    """
    out = []
    degenerate = 0
    for a, b, c in ((p0, p1, p2), (p1, p2, p0), (p2, p0, p1)):
        e1, e2 = sub(b, a), sub(c, a)
        cr = norm(cross(e1, e2))
        if cr < 1e-18:
            out.append(0.0)
            degenerate += 1
            continue
        out.append(dot(e1, e2) / cr)
    return out, degenerate


def cg_solve(mat, rhs, x0, iters=4000, tol=1e-12):
    """Conjugate gradient on a symmetric system held as dicts.

    Returns `(x, iterations, final_relative_residual)`. The residual is
    RETURNED rather than asserted: a solve that did not converge must
    read as a failed solve at the call site, not as a silently worse
    answer.
    """
    n = len(rhs)
    x = list(x0)

    def mul(v):
        out = [0.0] * n
        for i, row in enumerate(mat):
            acc = 0.0
            for j, a in row.items():
                acc += a * v[j]
            out[i] = acc
        return out

    r = [rhs[i] - v for i, v in enumerate(mul(x))]
    p = list(r)
    rs = sum(t * t for t in r)
    rhs_n = math.sqrt(sum(t * t for t in rhs)) or 1.0
    it = 0
    for it in range(1, iters + 1):
        ap = mul(p)
        denom = sum(p[i] * ap[i] for i in range(n))
        if abs(denom) < 1e-300:
            break
        alpha = rs / denom
        for i in range(n):
            x[i] += alpha * p[i]
            r[i] -= alpha * ap[i]
        rs_new = sum(t * t for t in r)
        if math.sqrt(rs_new) / rhs_n < tol:
            rs = rs_new
            break
        beta = rs_new / rs
        rs = rs_new
        for i in range(n):
            p[i] = r[i] + beta * p[i]
    return x, it, math.sqrt(rs) / rhs_n


def similarity_fit(src, dst):
    """The 2D similarity `s R x + t` least-squares mapping `src -> dst`.

    Returned as `(a, b, tx, ty)` for `u' = a u - b v + tx`,
    `v' = b u + a v + ty`. Orientation preserving BY CONSTRUCTION: a
    reflection would mirror the texture, which is a visual-design
    change and this repair is not allowed to make one.
    """
    n = len(src)
    if n < 2:
        return None
    cs = (sum(p[0] for p in src) / n, sum(p[1] for p in src) / n)
    cd = (sum(p[0] for p in dst) / n, sum(p[1] for p in dst) / n)
    num_a = num_b = den = 0.0
    for s, d in zip(src, dst):
        sx, sy = s[0] - cs[0], s[1] - cs[1]
        dx, dy = d[0] - cd[0], d[1] - cd[1]
        num_a += sx * dx + sy * dy
        num_b += sx * dy - sy * dx
        den += sx * sx + sy * sy
    if den < 1e-30:
        return None
    a, b = num_a / den, num_b / den
    tx = cd[0] - (a * cs[0] - b * cs[1])
    ty = cd[1] - (b * cs[0] + a * cs[1])
    return (a, b, tx, ty)


def apply_similarity(sim, p):
    a, b, tx, ty = sim
    return (a * p[0] - b * p[1] + tx, b * p[0] + a * p[1] + ty)


# --- naming, and whether the rig agrees with the anatomy -------------

def digit_naming_audit(heads, side, basis, origin):
    """Does the bone called `*LittleProximal` sit where a little finger
    sits?

    The palm frame's `s` runs from the LITTLE knuckle to the INDEX one
    by construction, so in that frame the anatomical order along `s` is
    fixed and checkable: Little most negative, Index most positive. The
    check is worth making because this is a FOUR-DIGIT hand -- a viewer
    counting fingers from the outside has no way to know which of the
    three the rig dropped, and "the pinky" in a rejection is a position,
    not a bone name.
    """
    rows = []
    for d in DIGITS:
        nm = "{0}{1}Proximal".format(side, d)
        if nm not in heads:
            continue
        p = to_frame(heads[nm], origin, basis)
        rows.append({"bone": nm, "digit": d, "f_mm": round(p[0] * 1000.0, 4),
                     "s_mm": round(p[1] * 1000.0, 4),
                     "n_mm": round(p[2] * 1000.0, 4)})
    fingers = [r for r in rows if r["digit"] != "Thumb"]
    by_s = sorted(fingers, key=lambda r: r["s_mm"])
    expected = ["Little", "Middle", "Index"]
    observed = [r["digit"] for r in by_s]
    return {
        "rows": rows,
        "finger_order_by_s_ascending": observed,
        "anatomical_order_expected": expected,
        "rig_name_matches_position": observed == expected,
        "outboard_most_finger": observed[0] if observed else None,
        "what_s_means": ("the palm frame's s axis is BUILT from "
                         "IndexProximal.head - LittleProximal.head, so "
                         "this check confirms the middle digit sits "
                         "between them and nothing more; it cannot be "
                         "circular about Index and Little themselves, "
                         "and their separation is reported so the "
                         "spacing can be judged directly"),
        "digit_count": len(rows),
        "finger_count": len(fingers),
    }


def summarise(values):
    """min / median / p90 / p99 / max / mean over finite values, plus
    the count of the non-finite ones kept separate."""
    finite = sorted(v for v in values if v is not None and math.isfinite(v))
    bad = sum(1 for v in values if v is not None and not math.isfinite(v))
    if not finite:
        return {"n": 0, "degenerate": bad}

    def q(p):
        if len(finite) == 1:
            return finite[0]
        k = p * (len(finite) - 1)
        lo = int(math.floor(k))
        hi = min(lo + 1, len(finite) - 1)
        return finite[lo] + (finite[hi] - finite[lo]) * (k - lo)

    return {"n": len(finite), "degenerate": bad,
            "min": round(finite[0], 5), "median": round(q(0.5), 5),
            "p90": round(q(0.9), 5), "p99": round(q(0.99), 5),
            "max": round(finite[-1], 5),
            "mean": round(sum(finite) / len(finite), 5),
            "over_2.0": sum(1 for v in finite if v > 2.0) + bad,
            "over_fraction": round(
                (sum(1 for v in finite if v > 2.0) + bad)
                / float(len(finite) + bad), 5)}


def svg_polylines(groups, width=900, height=700, title=""):
    """A cross-section as an SVG.

    Committed rather than rendered because `builds/` is gitignored and
    a diagnostic image that cannot be committed is not evidence. Vector
    output also means the reader can zoom into a 0.2 mm gap, which is
    the scale at which "touching" and "passing through" differ here.
    """
    pts = [p for g in groups for line in g["lines"] for p in line]
    if not pts:
        return "<svg xmlns='http://www.w3.org/2000/svg'/>"
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    pad = 40.0
    sx = (width - 2 * pad) / max(max(xs) - min(xs), 1e-9)
    sy = (height - 2 * pad) / max(max(ys) - min(ys), 1e-9)
    k = min(sx, sy)
    ox, oy = min(xs), min(ys)

    def tx(p):
        return (pad + (p[0] - ox) * k, height - pad - (p[1] - oy) * k)

    out = ["<svg xmlns='http://www.w3.org/2000/svg' width='{0}' "
           "height='{1}' viewBox='0 0 {0} {1}'>".format(width, height),
           "<rect width='100%' height='100%' fill='#111'/>",
           "<text x='12' y='24' fill='#ddd' font-family='monospace' "
           "font-size='14'>{0}</text>".format(title)]
    for g in groups:
        for line in g["lines"]:
            d = " ".join("{0:.2f},{1:.2f}".format(*tx(p)) for p in line)
            out.append("<polyline points='{0}' fill='none' stroke='{1}' "
                       "stroke-width='{2}'/>".format(d, g["colour"],
                                                     g.get("width", 1.6)))
    for g in groups:
        for lbl in g.get("labels", []):
            x, y = tx(lbl["at"])
            out.append("<circle cx='{0:.2f}' cy='{1:.2f}' r='3' "
                       "fill='{2}'/>".format(x, y, g["colour"]))
            out.append("<text x='{0:.2f}' y='{1:.2f}' fill='{2}' "
                       "font-family='monospace' font-size='12'>{3}</text>"
                       .format(x + 6, y - 6, g["colour"], lbl["text"]))
    y = height - 12
    for g in groups:
        out.append("<text x='12' y='{0}' fill='{1}' font-family='monospace' "
                   "font-size='12'>{2}</text>".format(y, g["colour"],
                                                      g["name"]))
        y -= 16
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------------
# Blender side
# ---------------------------------------------------------------------

def _resolve(kind):                               # pragma: no cover
    hits = [o for o in bpy.data.objects if o.type == kind]
    if not hits:
        raise HandFormError("no {0} in the scene".format(kind))
    return max(hits, key=lambda o: len(o.data.vertices)) if kind == "MESH" \
        else hits[0]


def _sha(path):                                   # pragma: no cover
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _write(obj, path):                            # pragma: no cover
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    return _sha(p)


def _hand_context(ob, arm, side):                 # pragma: no cover
    """Everything downstream needs about one hand: the frame, the bone
    table, the dominant-influence labels and the face partition."""
    bones = arm.data.bones
    need = ["{0}Hand".format(side), "{0}MiddleDistal".format(side),
            "{0}IndexProximal".format(side), "{0}LittleProximal".format(side)]
    if any(n not in bones for n in need):
        return None
    heads = {b.name: tuple(b.head_local) for b in bones}
    tails = {b.name: tuple(b.tail_local) for b in bones}
    frame = hr.palm_basis(heads["{0}Hand".format(side)],
                          tails["{0}MiddleDistal".format(side)],
                          heads["{0}IndexProximal".format(side)],
                          heads["{0}LittleProximal".format(side)])
    if frame is None:
        return None
    # palm_basis returns a DICT; unpacked here once so that every
    # `basis[0]` downstream is the f axis and not a KeyError
    basis = (frame["f"], frame["s"], frame["n"])
    origin = frame["origin"]
    bone_names = {"{0}Hand".format(side)}
    for d in DIGITS:
        for j in JOINTS:
            nm = "{0}{1}{2}".format(side, d, j)
            if nm in bones:
                bone_names.add(nm)
    labels = hr._region_labels(ob, bone_names)
    me = ob.data
    face_region, face_bone = {}, {}
    for poly in me.polygons:
        tally = {}
        for vid in poly.vertices:
            lab = labels.get(vid)
            if lab is None:
                continue
            dg = hr._digit_of(lab[0], side)
            if dg:
                tally[dg] = tally.get(dg, 0) + 1
        if not tally:
            continue
        vids = list(poly.vertices)
        if max(tally.values()) * 2 <= len(vids):
            face_region[poly.index] = "Transition"
        else:
            face_region[poly.index] = max(tally.items(),
                                          key=lambda kv: kv[1])[0]
        bt = {}
        for vid in poly.vertices:
            lab = labels.get(vid)
            if lab is not None:
                bt[lab[0]] = bt.get(lab[0], 0) + 1
        if bt:
            face_bone[poly.index] = max(bt.items(), key=lambda kv: kv[1])[0]
    return {"side": side, "basis": basis, "origin": origin, "heads": heads,
            "tails": tails, "labels": labels, "face_region": face_region,
            "face_bone": face_bone, "bone_names": bone_names}


def _tri_fan(poly):                               # pragma: no cover
    vids = list(poly.vertices)
    return [(vids[0], vids[k], vids[k + 1]) for k in range(1, len(vids) - 1)]


def _loop_uv_map(me, uvl):                        # pragma: no cover
    """`{(face_index, vertex_index): (loop_index, (u, v))}`."""
    out = {}
    for poly in me.polygons:
        for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
            vid = me.loops[li].vertex_index
            out[(poly.index, vid)] = (li, tuple(uvl.data[li].uv))
    return out


def derive_affine_domains(me, uvl, ctx, seeds):   # pragma: no cover
    """Which faces' UVs demonstrably ARE one affine function of position.

    For each seed face set: fit `uv = A p + c` over its corners, then
    sweep the WHOLE mesh and admit every face all of whose corners
    reproduce that map to `AFFINE_TOL`. Sweeping the whole mesh, not
    just the seed's neighbourhood, is deliberate -- it is what makes an
    over-wide seed detectable, and it is the only way the answer can
    come out SMALLER than what it was given.
    """
    luv = _loop_uv_map(me, uvl)
    positions = [tuple(v.co) for v in me.vertices]

    def samples_of(faces):
        out = []
        for fi in faces:
            for vid in me.polygons[fi].vertices:
                hit = luv.get((fi, vid))
                if hit:
                    out.append((positions[vid], hit[1]))
        return out

    def sweep(sol):
        admitted, worst = [], {}
        for poly in me.polygons:
            devs, ok = [], True
            for vid in poly.vertices:
                hit = luv.get((poly.index, vid))
                if hit is None:
                    ok = False
                    break
                q = apply_affine_uv(sol, positions[vid])
                dv = math.hypot(q[0] - hit[1][0], q[1] - hit[1][1])
                devs.append(dv)
                if dv > AFFINE_TOL:
                    ok = False
                    break
            if ok and devs:
                admitted.append(poly.index)
                worst[poly.index] = max(devs)
        return admitted, worst

    domains = []
    for name, seed_faces in seeds:
        sol = fit_affine_uv(samples_of(seed_faces))
        if sol is None:
            domains.append({"name": name, "fitted": False,
                            "seed_face_count": len(seed_faces)})
            continue
        seed_res = affine_residuals(sol, samples_of(seed_faces))
        # REFIT ON WHAT WAS ADMITTED. A seed chosen by anisotropy is a
        # guess about which faces the producer touched; refitting over
        # the admitted set and sweeping again lets the answer come out
        # SMALLER than the seed as well as larger, which is the only
        # way an over-wide seed can be caught rather than confirmed.
        history, admitted, worst = [], [], {}
        for _ in range(6):
            admitted, worst = sweep(sol)
            history.append(len(admitted))
            if len(history) > 1 and history[-1] == history[-2]:
                break
            if len(admitted) < 4:
                break
            nxt = fit_affine_uv(samples_of(admitted))
            if nxt is None:
                break
            sol = nxt
        domains.append({
            "name": name, "fitted": True,
            "seed_faces": sorted(seed_faces),
            "seed_face_count": len(seed_faces),
            "seed_residual_max": max(seed_res) if seed_res else None,
            "seed_residual_rms": (math.sqrt(sum(r * r for r in seed_res)
                                            / len(seed_res))
                                  if seed_res else None),
            "refit_history": history,
            "admitted_faces": admitted,
            "admitted_face_count": len(admitted),
            "admitted_residual_max": (max(worst.values()) if worst else None),
            "admitted_residual_median": (
                sorted(worst.values())[len(worst) // 2] if worst else None),
            "matrix": [[float(c) for c in row] for row in sol],
            "regions": _tally([ctx["face_region"].get(f) for f in admitted]),
        })
    return domains


def _tally(items):
    out = {}
    for i in items:
        k = "unlabelled" if i is None else str(i)
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _grid_pairs(tris, cell):                      # pragma: no cover
    """Candidate pairs from a uniform grid, excluding pairs that share a
    vertex. Brute force over 4,000 triangles is eight million pairs of
    pure-Python arithmetic; the grid is here so the exact test can be
    run over the WHOLE hand rather than over a region chosen in advance
    by the hypothesis it is meant to test."""
    buckets = {}
    for i, (vids, pos) in enumerate(tris):
        lo = [min(p[k] for p in pos) for k in range(3)]
        hi = [max(p[k] for p in pos) for k in range(3)]
        for cx in range(int(math.floor(lo[0] / cell)),
                        int(math.floor(hi[0] / cell)) + 1):
            for cy in range(int(math.floor(lo[1] / cell)),
                            int(math.floor(hi[1] / cell)) + 1):
                for cz in range(int(math.floor(lo[2] / cell)),
                                int(math.floor(hi[2] / cell)) + 1):
                    buckets.setdefault((cx, cy, cz), []).append(i)
    seen = set()
    for members in buckets.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = members[a], members[b]
                if i > j:
                    i, j = j, i
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                if set(tris[i][0]) & set(tris[j][0]):
                    continue
                yield i, j


def self_intersections(tris, cell=0.004):         # pragma: no cover
    """Every pair of DISJOINT triangles that actually cross.

    This is the test that separates "passes through" from "emerges
    from". A closed manifold surface can look, in a shaded render,
    exactly like one form penetrating another while never crossing
    itself at all -- and the repair for those two is not the same, so
    the question is settled here rather than argued from an image.
    """
    hits, coplanar = [], 0
    for i, j in _grid_pairs(tris, cell):
        r = tri_tri_intersect(tris[i][1], tris[j][1])
        if r is None:
            continue
        if r == "coplanar":
            coplanar += 1
            continue
        hits.append((i, j))
    return hits, coplanar


def _mode(items):                                 # pragma: no cover
    if not items:
        return None
    t = {}
    for i in items:
        t[i] = t.get(i, 0) + 1
    return max(t.items(), key=lambda kv: kv[1])[0]


def _components_report(me, ob, ctx, faces, positions,
                       outboard, pf):             # pragma: no cover
    """Connected components of a face set, each one IDENTIFIED rather
    than described: how flat it is, what material it carries, which
    bone owns it, and how far out it reaches. The brief forbids
    proposing anything about the angular plates before saying what they
    are, and a material slot is the cheapest fact that distinguishes
    skin from something that was never skin."""
    fset = set(faces)
    edge_faces = {}
    for f in fset:
        vids = list(me.polygons[f].vertices)
        for i in range(len(vids)):
            e = tuple(sorted((vids[i], vids[(i + 1) % len(vids)])))
            edge_faces.setdefault(e, []).append(f)
    seen, comps = set(), []
    for f in faces:
        if f in seen:
            continue
        stack, comp = [f], []
        seen.add(f)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            vids = list(me.polygons[cur].vertices)
            for i in range(len(vids)):
                e = tuple(sorted((vids[i], vids[(i + 1) % len(vids)])))
                for nb in edge_faces.get(e, ()):
                    if nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        comps.append(sorted(comp))
    out = []
    for comp in sorted(comps, key=len, reverse=True)[:12]:
        pts = [positions[v] for f in comp
               for v in me.polygons[f].vertices]
        fit = plane_fit(pts)
        normals = [tuple(me.polygons[f].normal) for f in comp]
        worst = 0.0
        for i in range(len(normals)):
            for j in range(i + 1, len(normals)):
                a = hr.dihedral_deg(normals[i], normals[j])
                if a is not None and a > worst:
                    worst = a
        n_corners = float(sum(len(me.polygons[f].vertices) for f in comp))
        centre = tuple(sum(positions[v][k] for f in comp
                           for v in me.polygons[f].vertices) / n_corners
                       for k in range(3))
        out.append({
            "faces": comp[:200], "face_count": len(comp),
            "area_mm2": round(sum(me.polygons[f].area for f in comp)
                              * 1.0e6, 4),
            "max_outboard_mm": round(max(outboard[f] for f in comp), 4),
            "plane_fit_rms_mm": round(fit[2] * 1000.0, 5) if fit else None,
            "plane_normal": [round(c, 6) for c in fit[1]] if fit else None,
            "max_pairwise_normal_deg": round(worst, 4),
            "is_planar_slab": bool(fit and fit[2] * 1000.0 < 0.5),
            "material_slots": _tally([me.polygons[f].material_index
                                      for f in comp]),
            "material_names": sorted(set(_slot_name(ob, me.polygons[f]
                                                    .material_index)
                                         for f in comp)),
            "regions": _tally([ctx["face_region"].get(f) for f in comp]),
            "bones": _tally([ctx["face_bone"].get(f) for f in comp]),
            "centroid_palm_mm": pf(centre),
        })
    return {"component_count": len(comps), "components": out}


def _slot_name(ob, index):                        # pragma: no cover
    if index < 0 or index >= len(ob.material_slots):
        return "<out-of-range:{0}>".format(index)
    mat = ob.material_slots[index].material
    return mat.name if mat else "<empty>"


def _seam_report(me, ctx):                        # pragma: no cover
    """Every edge whose two faces sit in different regions: how sharp it
    is and which two regions it joins. A "malformed transition" is a
    statement about a seam, so the seams are enumerated rather than
    located by eye in a render."""
    fr = ctx["face_region"]
    normals = {p.index: tuple(p.normal) for p in me.polygons}
    edge_faces = {}
    for f in fr:
        vids = list(me.polygons[f].vertices)
        for i in range(len(vids)):
            e = tuple(sorted((vids[i], vids[(i + 1) % len(vids)])))
            edge_faces.setdefault(e, []).append(f)
    per_seam = {}
    worst = []
    for e, fs in edge_faces.items():
        if len(fs) != 2:
            continue
        ra, rb = fr[fs[0]], fr[fs[1]]
        if ra == rb:
            continue
        key = "|".join(sorted((ra, rb)))
        ang = hr.dihedral_deg(normals[fs[0]], normals[fs[1]])
        if ang is None:
            continue
        per_seam.setdefault(key, []).append(ang)
        worst.append((ang, key, list(e), list(fs)))
    worst.sort(key=lambda r: -r[0])
    return {
        "by_seam": {k: {"edges": len(v),
                        "max_deg": round(max(v), 4),
                        "over_60_deg": sum(1 for a in v if a > 60.0),
                        "median_deg": round(sorted(v)[len(v) // 2], 4)}
                    for k, v in sorted(per_seam.items())},
        "sharpest": [{"deg": round(a, 4), "seam": k, "edge_verts": e,
                      "faces": fs} for a, k, e, fs in worst[:40]]}


def _uv_report(me, uvl, ctx, positions, bones, side,
               partition=None):                   # pragma: no cover
    """Anisotropy by region and by axial fifth.

    `partition` overrides the face->region map. THAT ARGUMENT IS THE
    POINT: chronicle seq 413 records a lane whose crossing count fell
    because its scored SUBJECT got smaller, not because the defect did.
    Scoring a candidate against its own freshly-derived partition can
    move faces between regions; scoring it against the BASE partition
    cannot.
    """
    fr = partition if partition is not None else ctx["face_region"]
    per_region, per_axial, per_face = {}, {}, {}
    for f, region in fr.items():
        if f >= len(me.polygons):
            continue
        poly = me.polygons[f]
        vids = list(poly.vertices)
        worst = None
        for k in range(1, len(vids) - 1):
            tri = (vids[0], vids[k], vids[k + 1])
            lp = [poly.loop_start + vids.index(t) for t in tri]
            uvs = [tuple(uvl.data[i].uv) for i in lp]
            a = hr.uv_anisotropy(positions[tri[0]], positions[tri[1]],
                                 positions[tri[2]], uvs[0], uvs[1], uvs[2])
            if a is None:
                continue
            if worst is None or a > worst:
                worst = a
        if worst is None:
            continue
        per_face[f] = worst
        per_region.setdefault(region, []).append(worst)
        chain = hr.chain_span(bones, side, region)
        if chain is not None:
            t = hr.axial_fraction(tuple(poly.center), chain[0], chain[1])
            fifth = min(4, max(0, int(t * 5.0)))
            per_axial.setdefault(region, {}).setdefault(
                str(fifth), []).append(worst)
    return {
        "by_region": {k: summarise(v) for k, v in sorted(per_region.items())},
        "by_digit_and_axial_fifth": {
            d: {k: summarise(v) for k, v in sorted(f.items())}
            for d, f in sorted(per_axial.items())},
        "per_face": {str(k): (None if not math.isfinite(v) else round(v, 6))
                     for k, v in sorted(per_face.items())},
    }


def _seed_faces(ctx, uv_report, side, bones, me):  # pragma: no cover
    """Seeds for the affine-domain sweep.

    z34 measured that the striping concentrates in the distal two
    fifths of the three fingers and over the whole thumb, so those
    faces are the SEED -- not the answer. `derive_affine_domains`
    refits over what it admits and sweeps the whole mesh again, so a
    seed that is too wide shrinks and a seed that is too narrow grows.
    """
    fr = ctx["face_region"]
    seeds = []
    thumb = [f for f, r in fr.items() if r == "Thumb"]
    if thumb:
        seeds.append(("{0}.Thumb".format(side), thumb))
    for digit in ("Index", "Middle", "Little"):
        chain = hr.chain_span(bones, side, digit)
        if chain is None:
            continue
        tip = []
        for f, r in fr.items():
            if r != digit:
                continue
            t = hr.axial_fraction(tuple(me.polygons[f].center),
                                  chain[0], chain[1])
            if t is not None and t >= 0.8:
                tip.append(f)
        if len(tip) >= 4:
            seeds.append(("{0}.{1}.tip".format(side, digit), tip))
    return seeds


def _face_neighbours(me, faces):                  # pragma: no cover
    edge_faces = {}
    for f in faces:
        vids = list(me.polygons[f].vertices)
        for i in range(len(vids)):
            e = tuple(sorted((vids[i], vids[(i + 1) % len(vids)])))
            edge_faces.setdefault(e, []).append(f)
    nb = {f: set() for f in faces}
    for fs in edge_faces.values():
        for a in fs:
            for b in fs:
                if a != b:
                    nb[a].add(b)
    return nb


def _ball(nb, seed, hops, cap):                   # pragma: no cover
    seen, front = {seed}, [seed]
    for _ in range(hops):
        nxt = []
        for f in front:
            for g in nb.get(f, ()):
                if g not in seen:
                    seen.add(g)
                    nxt.append(g)
                    if len(seen) >= cap:
                        return sorted(seen)
        front = nxt
        if not front:
            break
    return sorted(seen)


def derive_affine_patches(me, uvl, pool, sweep_pool,
                          min_faces=6):           # pragma: no cover
    """Every maximal face set whose UVs ARE one affine map of position.

    UNSUPERVISED. The seeded form of this (`derive_affine_domains`)
    answers "is THIS set one affine image", which is the right question
    only when the set is already known. It is not known for the thumb:
    the `Thumb` region label covers 257 faces and a whole-region fit
    over them lands at residual 0.675 -- three orders above any
    tolerance -- because the dominant-influence label spans BOTH the
    faces the thumb writer replaced and the attachment faces it
    inherited. Fitting across that boundary measures the boundary, not
    the map.

    So this grows patches instead: take a small ball, REFUSE it
    immediately unless the ball itself is affine to `AFFINE_TOL` (which
    is what makes 2,000 candidate seeds affordable -- an organic
    surface fails that test in forty faces and costs no sweep), then
    fit, sweep, refit until the admitted set stops moving.
    """
    luv = _loop_uv_map(me, uvl)
    positions = [tuple(v.co) for v in me.vertices]
    nb = _face_neighbours(me, sweep_pool)
    corners = {}
    for f in sweep_pool:
        rows = []
        for vid in me.polygons[f].vertices:
            hit = luv.get((f, vid))
            if hit:
                rows.append((positions[vid], hit[1]))
        corners[f] = rows

    def samples_of(faces):
        out = []
        for f in faces:
            out.extend(corners.get(f, ()))
        return out

    def worst_dev(sol, faces):
        w = 0.0
        for f in faces:
            for p, uv in corners.get(f, ()):
                q = apply_affine_uv(sol, p)
                d = math.hypot(q[0] - uv[0], q[1] - uv[1])
                if d > w:
                    w = d
        return w

    def sweep(sol):
        out = {}
        for f in sweep_pool:
            rows = corners.get(f)
            if not rows:
                continue
            worst, ok = 0.0, True
            for p, uv in rows:
                q = apply_affine_uv(sol, p)
                d = math.hypot(q[0] - uv[0], q[1] - uv[1])
                if d > AFFINE_TOL:
                    ok = False
                    break
                if d > worst:
                    worst = d
            if ok:
                out[f] = worst
        return out

    assigned = {}
    patches = []
    rejected_seeds = 0
    for seed in pool:
        if seed in assigned:
            continue
        ball = _ball(nb, seed, 3, 48)
        sol = fit_affine_uv(samples_of(ball))
        if sol is None or worst_dev(sol, ball) > AFFINE_TOL:
            rejected_seeds += 1
            continue
        admitted, history = {}, []
        for _ in range(8):
            admitted = sweep(sol)
            history.append(len(admitted))
            if len(history) > 1 and history[-1] == history[-2]:
                break
            nxt = fit_affine_uv(samples_of(sorted(admitted)))
            if nxt is None:
                break
            sol = nxt
        faces = sorted(admitted)
        if len(faces) < min_faces:
            rejected_seeds += 1
            continue
        pid = len(patches)
        for f in faces:
            assigned[f] = pid
        patches.append({"patch": pid, "seed_face": seed,
                        "faces": faces, "face_count": len(faces),
                        "refit_history": history,
                        "residual_max": (max(admitted.values())
                                         if admitted else None),
                        "matrix": [[float(c) for c in row] for row in sol]})
    return {"patches": patches, "seeds_rejected": rejected_seeds,
            "pool_size": len(pool), "sweep_pool_size": len(sweep_pool),
            "faces_assigned": len(assigned),
            "how": ("a face is in a patch because its UVs reproduce one "
                    "fitted uv = A p + c to {0} UV units, measured on "
                    "this .blend. No producer was re-run and no "
                    "document was taken on trust.".format(AFFINE_TOL))}


def _plate_report(me, ob, ctx, positions):        # pragma: no cover
    """The angular plates: what they ARE, before anything is proposed.

    The brief forbids proposing anything about them until they are
    identified, so the identification is three independent facts per
    component -- how big its faces are against the local median, how
    flat it is, and what material it carries. A coarse un-subdivided
    remnant and an intentional hard-surface panel look the same in a
    render and differ in every one of those.
    """
    fr = ctx["face_region"]
    faces = sorted(fr)
    areas = sorted(me.polygons[f].area for f in faces)
    med = areas[len(areas) // 2]
    big = [f for f in faces if me.polygons[f].area > 8.0 * med]
    nb = _face_neighbours(me, faces)
    normals = {f: tuple(me.polygons[f].normal) for f in faces}
    seen, comps = set(), []
    for f in big:
        if f in seen:
            continue
        stack, comp = [f], []
        seen.add(f)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for g in nb.get(cur, ()):
                if g in seen or g not in set(big):
                    continue
                seen.add(g)
                stack.append(g)
        comps.append(sorted(comp))
    rows = []
    for comp in sorted(comps, key=lambda c: -sum(me.polygons[f].area
                                                 for f in comp))[:14]:
        pts = [positions[v] for f in comp for v in me.polygons[f].vertices]
        fit = plane_fit(pts)
        rim = []
        for f in comp:
            for g in nb.get(f, ()):
                if g not in comp:
                    a = hr.dihedral_deg(normals[f], normals[g])
                    if a is not None:
                        rim.append(a)
        rows.append({
            "faces": comp[:120], "face_count": len(comp),
            "area_mm2": round(sum(me.polygons[f].area for f in comp) * 1e6, 4),
            "median_face_area_mm2": round(
                sorted(me.polygons[f].area for f in comp)[len(comp) // 2]
                * 1e6, 4),
            "times_median_hand_face": round(
                (sum(me.polygons[f].area for f in comp) / len(comp)) / med, 2),
            "corner_counts": _tally([len(me.polygons[f].vertices)
                                     for f in comp]),
            "plane_fit_rms_mm": round(fit[2] * 1000.0, 5) if fit else None,
            "rim_dihedral_max_deg": round(max(rim), 4) if rim else None,
            "rim_dihedral_median_deg": round(
                sorted(rim)[len(rim) // 2], 4) if rim else None,
            "regions": _tally([fr.get(f) for f in comp]),
            "bones": _tally([ctx["face_bone"].get(f) for f in comp]),
            "material_names": sorted(set(_slot_name(ob, me.polygons[f]
                                                    .material_index)
                                         for f in comp)),
        })
    return {"median_hand_face_area_mm2": round(med * 1e6, 5),
            "criterion": "face area > 8x the median hand face area",
            "faces_over_criterion": len(big),
            "component_count": len(comps), "components": rows}


def _sections(me, ctx, positions, support, out_dir, side,
              stations):                          # pragma: no cover
    """Transverse cuts through the palm, drawn in the palm frame's own
    (s, n) plane, with the thumb chain drawn apart from everything else.

    A cross-section is the instrument the brief asks for BY NAME,
    because a shaded render cannot separate a surface that passes
    through another from one that leaves it. At each station the thumb
    tube and the palm slab are either two disjoint closed curves or
    they are not, and that is a thing a reader can see rather than take
    on trust.

    The split is GEOMETRIC -- nearest bone segment per vertex -- and
    not the dominant-influence region label. The label is a statement
    about weights; using it here would let a weighting decision decide
    what a cross-section shows.
    """
    basis, origin = ctx["basis"], ctx["origin"]
    thumb_bones = set("{0}Thumb{1}".format(side, j) for j in JOINTS)
    thumb_faces, other_faces = [], []
    for f in sorted(ctx["face_region"]):
        vids = list(me.polygons[f].vertices)
        hits = sum(1 for v in vids
                   if v in support and support[v][0] in thumb_bones)
        (thumb_faces if hits * 2 > len(vids) else other_faces).append(f)

    def tris_of(faces):
        out = []
        for f in faces:
            for t in _tri_fan(me.polygons[f]):
                out.append((positions[t[0]], positions[t[1]],
                            positions[t[2]]))
        return out

    tt, ot = tris_of(thumb_faces), tris_of(other_faces)
    written = []
    for f_mm in stations:
        o = add(origin, scale(basis[0], f_mm / 1000.0))
        groups = []
        for name, tris, colour in (
                ("everything the thumb chain does not carry",
                 ot, "#8fd3ff"),
                ("faces whose nearest bone is the thumb chain",
                 tt, "#ff9f6b")):
            segs = plane_slice(tris, o, basis[0])
            lines = chain_segments(segs)
            flat = [[(round(dot(sub(p, origin), basis[1]) * 1000.0, 4),
                      round(dot(sub(p, origin), basis[2]) * 1000.0, 4))
                     for p in ln] for ln in lines]
            groups.append({"name": "{0} ({1} segments, {2} chains)".format(
                name, len(segs), len(lines)),
                "colour": colour, "lines": flat,
                "closed": [norm(sub(ln[0], ln[-1])) < 1e-6
                           for ln in lines]})
        title = ("{0} hand REST, transverse section at f = {1:.0f} mm; "
                 "x = s (Little -> Index) mm, y = n (palm normal) mm"
                 .format(side, f_mm))
        svg = svg_polylines(groups, title=title)
        path = Path(out_dir) / "section-{0}-f{1:03.0f}.svg".format(
            side.lower(), f_mm)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(svg + "\n")
        written.append({
            "path": path.name, "f_mm": f_mm, "sha256": _sha(path),
            "title": title,
            "thumb_chains": len(groups[1]["lines"]),
            "other_chains": len(groups[0]["lines"]),
            "thumb_closed": groups[1]["closed"],
            "other_closed": groups[0]["closed"],
            "polylines": [{"name": g["name"], "colour": g["colour"],
                           "lines": g["lines"]} for g in groups]})
    return {"faces_on_thumb_chain": len(thumb_faces),
            "faces_elsewhere": len(other_faces),
            "stations": written}


def render_sections_png(sections, out_dir, px=1000):
    """The same cross-sections as PNGs, so they can be LOOKED at.

    Host-side and PIL-only: no Blender, no lease. The SVG is the
    zoomable record; this is the frame a reader actually sees, and the
    two are drawn from one set of coordinates so they cannot disagree.
    """
    from PIL import Image, ImageDraw
    written = []
    for st in sections["stations"]:
        pts = [p for g in st["polylines"] for ln in g["lines"] for p in ln]
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pad = 60
        k = min((px - 2 * pad) / max(max(xs) - min(xs), 1e-9),
                (px - 2 * pad) / max(max(ys) - min(ys), 1e-9))
        img = Image.new("RGB", (px, px), (17, 17, 17))
        dr = ImageDraw.Draw(img)

        def tx(p):
            return (pad + (p[0] - min(xs)) * k,
                    px - pad - (p[1] - min(ys)) * k)

        for g in st["polylines"]:
            col = tuple(int(g["colour"][i:i + 2], 16) for i in (1, 3, 5))
            for ln in g["lines"]:
                if len(ln) < 2:
                    continue
                dr.line([tx(p) for p in ln], fill=col, width=3)
        # WHERE THE TWO OUTLINES CROSS. This is the whole point of the
        # figure: two surfaces that merely meet share a boundary and
        # their section outlines touch without crossing, while two
        # surfaces where one passes THROUGH the other produce outlines
        # that cross an even number of times. Marking them means the
        # reader is not asked to spot a 0.5 mm overlap by eye.
        marks = section_crossings(st)
        for m in marks:
            x, y0 = tx(m)
            dr.ellipse([x - 7, y0 - 7, x + 7, y0 + 7],
                       outline=(255, 90, 90), width=3)
        dr.text((12, 12), st["title"], fill=(221, 221, 221))
        dr.text((12, 30), "{0} outline crossings marked".format(len(marks)),
                fill=(255, 90, 90))
        y = px - 40
        for g in st["polylines"]:
            col = tuple(int(g["colour"][i:i + 2], 16) for i in (1, 3, 5))
            dr.text((12, y), g["name"], fill=col)
            y -= 16
        path = Path(out_dir) / st["path"].replace(".svg", ".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
        st["outline_crossings"] = len(marks)
        written.append({"path": path.name, "sha256": _sha(path),
                        "outline_crossings": len(marks)})
    return written


def section_crossings(station):
    """2D points where the two groups' section outlines cross."""
    groups = station["polylines"]
    if len(groups) < 2:
        return []

    def segs(g):
        out = []
        for ln in g["lines"]:
            for i in range(len(ln) - 1):
                out.append((ln[i], ln[i + 1]))
        return out

    a, b = segs(groups[0]), segs(groups[1])
    hits = []
    for p1, p2 in a:
        d1 = (p2[0] - p1[0], p2[1] - p1[1])
        for q1, q2 in b:
            d2 = (q2[0] - q1[0], q2[1] - q1[1])
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-12:
                continue
            dx, dy = q1[0] - p1[0], q1[1] - p1[1]
            t = (dx * d2[1] - dy * d2[0]) / den
            u = (dx * d1[1] - dy * d1[0]) / den
            if 1e-9 < t < 1 - 1e-9 and 1e-9 < u < 1 - 1e-9:
                hits.append((p1[0] + d1[0] * t, p1[1] + d1[1] * t))
    return hits


def sectionpng_main(args):                        # pragma: no cover
    """Draw the sections from a committed probe report.

    Separate from `probe` because the pinned Blender's bundled Python
    has no PIL, and a diagnostic that only exists inside a process that
    cannot draw it is not a diagnostic.
    """
    report = json.loads(Path(args.blend).read_text(encoding="utf-8"))
    out = Path(args.out)
    written = {}
    for side, row in report.get("sides", {}).items():
        if "sections" not in row:
            continue
        written[side] = render_sections_png(row["sections"], out)
        row["section_pngs"] = written[side]
    _write(report, Path(args.blend))
    print("Z37_SECTIONPNG_OK",
          sum(len(v) for v in written.values()))
    return 0


def ray_tri(orig, dirn, tri, eps=1e-12):
    """Moller-Trumbore. Returns `t` along `dirn`, or None."""
    e1 = sub(tri[1], tri[0])
    e2 = sub(tri[2], tri[0])
    pv = cross(dirn, e2)
    det = dot(e1, pv)
    if abs(det) < eps:
        return None
    inv = 1.0 / det
    tv = sub(orig, tri[0])
    u = dot(tv, pv) * inv
    if u < -1e-9 or u > 1.0 + 1e-9:
        return None
    qv = cross(tv, e1)
    v = dot(dirn, qv) * inv
    if v < -1e-9 or u + v > 1.0 + 1e-9:
        return None
    t = dot(e2, qv) * inv
    return t if t > eps else None


def _thickness_report(me, ctx, positions, pf, max_mm=40.0):  # pragma: no cover
    """How thick is the solid under each face?

    A shaded render shows an ANGULAR PLATE as a flat panel standing
    proud of the form, and there are two completely different things
    that look like that: a coarse un-subdivided panel of a solid, and a
    SHEET -- two surfaces a fraction of a millimetre apart enclosing no
    volume. They need different repairs and the brief will not accept a
    proposal about the plates until they are identified, so the
    identification is a measurement: fire a ray inward along each
    face's own normal and record where it next hits the mesh.

    A solid finger returns its own diameter. A sheet returns a number
    near zero. Nothing about this is a judgement call.
    """
    faces = sorted(ctx["face_region"])
    tris, cells = [], {}
    cell = 0.004
    for f in faces:
        for t in _tri_fan(me.polygons[f]):
            idx = len(tris)
            pos = (positions[t[0]], positions[t[1]], positions[t[2]])
            tris.append((f, t, pos))
            lo = [min(p[k] for p in pos) for k in range(3)]
            hi = [max(p[k] for p in pos) for k in range(3)]
            for cx in range(int(math.floor(lo[0] / cell)),
                            int(math.floor(hi[0] / cell)) + 1):
                for cy in range(int(math.floor(lo[1] / cell)),
                                int(math.floor(hi[1] / cell)) + 1):
                    for cz in range(int(math.floor(lo[2] / cell)),
                                    int(math.floor(hi[2] / cell)) + 1):
                        cells.setdefault((cx, cy, cz), []).append(idx)

    out = {}
    for f in faces:
        poly = me.polygons[f]
        o = tuple(poly.center)
        d = unit(tuple(-c for c in poly.normal))
        if d is None:
            continue
        own = set(poly.vertices)
        best = None
        steps = int(max_mm / 1000.0 / cell) + 2
        seen = set()
        for st in range(steps):
            p = add(o, scale(d, cell * st))
            c = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)),
                 int(math.floor(p[2] / cell)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for idx in cells.get((c[0] + dx, c[1] + dy,
                                              c[2] + dz), ()):
                            if idx in seen:
                                continue
                            seen.add(idx)
                            g, tv, pos = tris[idx]
                            if own & set(tv):
                                continue
                            t = ray_tri(o, d, pos)
                            if t is not None and t < max_mm / 1000.0:
                                if best is None or t < best:
                                    best = t
            if best is not None and best <= cell * (st + 1):
                break
        if best is not None:
            out[f] = best * 1000.0

    thin = sorted(f for f, t in out.items() if t < 1.0)
    nb = _face_neighbours(me, faces)
    thin_set = set(thin)
    seen, comps = set(), []
    for f in thin:
        if f in seen:
            continue
        stack, comp = [f], []
        seen.add(f)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for g in nb.get(cur, ()):
                if g in thin_set and g not in seen:
                    seen.add(g)
                    stack.append(g)
        comps.append(sorted(comp))
    rows = []
    for comp in sorted(comps, key=len, reverse=True)[:12]:
        pts = [positions[v] for f in comp for v in me.polygons[f].vertices]
        fit = plane_fit(pts)
        n_corners = float(sum(len(me.polygons[f].vertices) for f in comp))
        centre = tuple(sum(positions[v][k] for f in comp
                           for v in me.polygons[f].vertices) / n_corners
                       for k in range(3))
        rows.append({
            "faces": comp[:150], "face_count": len(comp),
            "area_mm2": round(sum(me.polygons[f].area for f in comp) * 1e6, 4),
            "thickness_mm": {
                "min": round(min(out[f] for f in comp), 5),
                "median": round(sorted(out[f] for f in comp)[len(comp) // 2],
                                5),
                "max": round(max(out[f] for f in comp), 5)},
            "plane_fit_rms_mm": round(fit[2] * 1000.0, 5) if fit else None,
            "centroid_palm_mm": pf(centre),
            "regions": _tally([ctx["face_region"].get(f) for f in comp]),
            "bones": _tally([ctx["face_bone"].get(f) for f in comp])})
    vals = sorted(out.values())
    by_region = {}
    for f, t in out.items():
        by_region.setdefault(ctx["face_region"][f], []).append(t)
    return {
        "probe_depth_mm": max_mm,
        "by_region": {k: summarise(v) for k, v in sorted(by_region.items())},
        "per_face": {str(f): round(t, 5) for f, t in sorted(out.items())},
        "faces_measured": len(out),
        "faces_unhit_within_probe_depth": len(faces) - len(out),
        "thickness_mm_quantiles": {
            "min": round(vals[0], 5) if vals else None,
            "p05": round(vals[len(vals) // 20], 5) if vals else None,
            "median": round(vals[len(vals) // 2], 5) if vals else None,
            "max": round(vals[-1], 5) if vals else None},
        "faces_under_1mm": len(thin),
        "faces_under_0p2mm": sum(1 for t in out.values() if t < 0.2),
        "sheet_component_count": len(comps),
        "sheet_components": rows,
        "method": ("ray from each face centroid along -normal, first hit "
                   "on a triangle sharing no vertex with it, capped at "
                   "the probe depth; a face with no hit inside it is "
                   "thicker than the probe and is reported as unhit "
                   "rather than as a large number. The depth is 40 mm "
                   "because 8 mm could not tell a thin ribbon from a "
                   "solid lobe wider than the probe -- it reported both "
                   "as `unhit`, which is not an answer to the question "
                   "the angular plates raise.")}


#: The angular plates, as z34 measured them in the palm frame:
#: `f` 3-36 mm, `s` -50 to -70 mm, `n` -20 to -37 mm. Used here as a
#: SELECTOR, not as a result -- everything reported about the faces it
#: selects is measured on this .blend, and the selector's own yield is
#: reported so an over- or under-wide box is visible rather than
#: assumed. Padded by 4 mm because z34's numbers are quoted to the
#: nearest millimetre and a face straddling the edge should be in.
PLATE_BOX_PALM_MM = {"f": (-1.0, 40.0), "s": (-74.0, -46.0),
                     "n": (-41.0, -16.0)}


def _uv_continuity(me, uvl, ctx):                 # pragma: no cover
    """How far a face's UVs jump from its 3D neighbours'.

    In a proper unwrap two faces that share an edge share that edge's
    UVs, except across a deliberate seam. So the UV distance between
    adjacent face centroids is small nearly everywhere, and a face
    whose every neighbour is half an atlas away is not seamed -- it is
    unmapped. That distinction is the difference between "the plates
    carry a different atlas region", which is a hypothesis, and "the
    plates have no island at all", which is a measurement.
    """
    fr = ctx["face_region"]
    faces = sorted(fr)
    cen = {}
    for f in faces:
        poly = me.polygons[f]
        n = float(poly.loop_total)
        cen[f] = (sum(uvl.data[li].uv[0] for li in
                      range(poly.loop_start,
                            poly.loop_start + poly.loop_total)) / n,
                  sum(uvl.data[li].uv[1] for li in
                      range(poly.loop_start,
                            poly.loop_start + poly.loop_total)) / n)
    nb = _face_neighbours(me, faces)
    jump, by_region = {}, {}
    for f in faces:
        ds = [math.hypot(cen[f][0] - cen[g][0], cen[f][1] - cen[g][1])
              for g in nb.get(f, ()) if g in cen]
        if not ds:
            continue
        jump[f] = min(ds)
        by_region.setdefault(fr[f], []).append(min(ds))
    worst = sorted(jump.items(), key=lambda kv: -kv[1])[:40]
    return {
        "measure": ("per face, the SMALLEST UV distance from its own "
                    "centroid to any 3D-adjacent face's centroid. Small "
                    "means it is stitched to at least one neighbour; "
                    "large means every neighbour is elsewhere in the "
                    "atlas, which no seam produces"),
        "by_region": {k: summarise(v) for k, v in sorted(by_region.items())},
        "faces_over_0p1": sum(1 for v in jump.values() if v > 0.1),
        "faces_over_0p3": sum(1 for v in jump.values() if v > 0.3),
        "worst": [{"face": f, "min_neighbour_uv_distance": round(v, 6),
                   "region": fr[f]} for f, v in worst]}


def _plate_identity(me, ob, ctx, positions, uvl, pf):   # pragma: no cover
    """WHAT the angular plates are -- the question z34 left open.

    z34 PROVED the plates are inherited from at or before 8.0.0 and
    outside the hand silhouette, and explicitly declined to prove their
    identity, recording "welded garment or drape from the generated
    master" as a hypothesis. The brief forbids proposing anything about
    them before they are identified, so this asks four questions whose
    answers are facts rather than readings:

      1. Are they a SEPARATE shell, or welded into the body mesh? --
         connected components over the whole mesh.
      2. What do they enclose? -- the inward thickness probe.
      3. Where do they live in the ATLAS, and WHAT ELSE lives there? --
         if their UV neighbourhood is shared with faces on the torso or
         the hip, that is what "welded garment" would look like from
         the inside; if it is shared with nothing, that is a different
         answer and it is equally admissible.
      4. Are they flat, and how hard are their edges?
    """
    basis, origin = ctx["basis"], ctx["origin"]
    side = ctx["side"]
    # THE n AXIS IS LEFT-HANDED ON THE RIGHT HAND. z34's box was quoted
    # from the LEFT hand, and applying it verbatim to the Right selects
    # ZERO faces -- measured, not feared. The whole box is the same
    # structure; only the palm normal changes sign between sides.
    nlo, nhi = PLATE_BOX_PALM_MM["n"]
    if side == "Right":
        nlo, nhi = -nhi, -nlo
    box = {"f": PLATE_BOX_PALM_MM["f"], "s": PLATE_BOX_PALM_MM["s"],
           "n": (nlo, nhi)}
    plates = []
    for f in sorted(ctx["face_region"]):
        q = to_frame(tuple(me.polygons[f].center), origin, basis)
        q = (q[0] * 1000.0, q[1] * 1000.0, q[2] * 1000.0)
        if all(box[k][0] <= q[i] <= box[k][1]
               for i, k in enumerate(("f", "s", "n"))):
            plates.append(f)
    if not plates:
        return {"selector": box, "faces": 0,
                "note": "z34's palm-frame box selects no face here"}

    # 1. is the WHOLE mesh one shell?
    parent = list(range(len(me.vertices)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for poly in me.polygons:
        vids = list(poly.vertices)
        for v in vids[1:]:
            ra, rb = find(vids[0]), find(v)
            if ra != rb:
                parent[ra] = rb
    roots = {}
    for v in range(len(me.vertices)):
        roots[find(v)] = roots.get(find(v), 0) + 1
    plate_roots = set()
    for f in plates:
        for v in me.polygons[f].vertices:
            plate_roots.add(find(v))

    # 3. the atlas neighbourhood
    uvs = {}
    for poly in me.polygons:
        n = float(poly.loop_total)
        u = sum(uvl.data[li].uv[0] for li in
                range(poly.loop_start, poly.loop_start + poly.loop_total)) / n
        v = sum(uvl.data[li].uv[1] for li in
                range(poly.loop_start, poly.loop_start + poly.loop_total)) / n
        uvs[poly.index] = (u, v)
    pu = [uvs[f][0] for f in plates]
    pv = [uvs[f][1] for f in plates]
    ubox = (min(pu), max(pu), min(pv), max(pv))
    neighbours = [f for f, (u, v) in uvs.items()
                  if ubox[0] <= u <= ubox[1] and ubox[2] <= v <= ubox[3]]
    hand = set(ctx["face_region"])
    foreign = [f for f in neighbours if f not in hand]
    fpts = [positions[v] for f in foreign for v in me.polygons[f].vertices]

    # 2 + 4
    fit = plane_fit([positions[v] for f in plates
                     for v in me.polygons[f].vertices])
    normals = {f: tuple(me.polygons[f].normal) for f in plates}
    nb = _face_neighbours(me, sorted(ctx["face_region"]))
    rim, inner = [], []
    pset = set(plates)
    for f in plates:
        for g in nb.get(f, ()):
            a = hr.dihedral_deg(normals[f], tuple(me.polygons[g].normal))
            if a is None:
                continue
            (inner if g in pset else rim).append(a)
    areas = sorted(me.polygons[f].area * 1e6 for f in plates)
    all_areas = sorted(me.polygons[f].area * 1e6
                       for f in ctx["face_region"])
    return {
        "selector_palm_mm": box,
        "selector_source": ("Z34-VISIBLE-FORM.md section 5, padded 4 mm; "
                            "the faces it selects are measured here"),
        "faces": len(plates), "face_indices": sorted(plates)[:200],
        "area_mm2": round(sum(me.polygons[f].area for f in plates) * 1e6, 4),
        "face_area_mm2": {"median": round(areas[len(areas) // 2], 4),
                          "max": round(areas[-1], 4),
                          "hand_median": round(
                              all_areas[len(all_areas) // 2], 4)},
        "corner_counts": _tally([len(me.polygons[f].vertices)
                                 for f in plates]),
        "regions": _tally([ctx["face_region"].get(f) for f in plates]),
        "bones": _tally([ctx["face_bone"].get(f) for f in plates]),
        "materials": sorted(set(_slot_name(ob, me.polygons[f].material_index)
                                for f in plates)),
        "mesh_shell_count": len(roots),
        "plate_shells": len(plate_roots),
        "welded_into_the_body_mesh": len(roots) == 1,
        "plane_fit_rms_mm": round(fit[2] * 1000.0, 5) if fit else None,
        "plane_normal_palm": (
            [round(c, 6) for c in to_frame(add(origin, fit[1]),
                                           origin, basis)] if fit else None),
        "interior_dihedral_deg": {
            "max": round(max(inner), 4) if inner else None,
            "median": round(sorted(inner)[len(inner) // 2], 4)
            if inner else None},
        "rim_dihedral_deg": {
            "max": round(max(rim), 4) if rim else None,
            "median": round(sorted(rim)[len(rim) // 2], 4) if rim else None,
            "over_60": sum(1 for a in rim if a > 60.0)},
        "atlas": {
            "uv_bbox": [round(c, 6) for c in ubox],
            "faces_sharing_that_uv_box": len(neighbours),
            "of_those_not_in_this_hand": len(foreign),
            "foreign_world_bbox_m": (
                [[round(min(p[k] for p in fpts), 5) for k in range(3)],
                 [round(max(p[k] for p in fpts), 5) for k in range(3)]]
                if fpts else None),
            "foreign_sample_faces": sorted(foreign)[:40],
            "reading": ("faces from elsewhere on the body sharing this "
                        "atlas rectangle are consistent with welded "
                        "non-skin content; an empty list is consistent "
                        "with the plates owning their own atlas region. "
                        "Neither is proof on its own and neither is "
                        "recorded here as one.")},
        "thickness_note": ("see `thickness` for the inward ray probe; a "
                           "ribbon enclosing no volume reports near "
                           "zero and a coarse facet of a solid does not"),
        "per_face": [
            {"face": f,
             "palm_mm": pf(tuple(me.polygons[f].center)),
             "area_mm2": round(me.polygons[f].area * 1e6, 4),
             "uv_centroid": [round(uvs[f][0], 6), round(uvs[f][1], 6)],
             "uv_area": round(_uv_area(me, uvl, f), 9)}
            for f in sorted(plates)],
        "uv_scatter": {
            "note": ("if these faces were one unwrapped island their UV "
                     "centroids would cluster; the spread is reported so "
                     "that can be read off rather than assumed"),
            "u_span": round(ubox[1] - ubox[0], 6),
            "v_span": round(ubox[3] - ubox[2], 6),
            "distinct_uv_cells_at_0p05": len(set(
                (int(uvs[f][0] / 0.05), int(uvs[f][1] / 0.05))
                for f in plates)),
            "total_uv_area": round(sum(_uv_area(me, uvl, f)
                                       for f in plates), 9),
            "total_3d_area_mm2": round(sum(me.polygons[f].area
                                           for f in plates) * 1e6, 4)},
    }


def _uv_area(me, uvl, f):                         # pragma: no cover
    poly = me.polygons[f]
    pts = [tuple(uvl.data[li].uv) for li in
           range(poly.loop_start, poly.loop_start + poly.loop_total)]
    a = 0.0
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        a += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    return abs(a) * 0.5


def uv_vertices(me, uvl, faces, tol=1.0e-5):      # pragma: no cover
    """Group the patch's loops into UV vertices, preserving seams.

    Two loops on the same mesh vertex are the SAME UV vertex only when
    their existing UVs already coincide. That is what keeps an existing
    seam a seam: the repair is allowed to move a seam's two sides, and
    is not allowed to weld them, because welding one would change the
    texture layout rather than repair it.
    """
    by_vert = {}
    loop_of = {}
    for f in faces:
        poly = me.polygons[f]
        for li in range(poly.loop_start, poly.loop_start + poly.loop_total):
            v = me.loops[li].vertex_index
            uv = (uvl.data[li].uv[0], uvl.data[li].uv[1])
            by_vert.setdefault(v, []).append((li, uv))
    index, original, owner = {}, [], []
    for v, rows in sorted(by_vert.items()):
        clusters = []
        for li, uv in rows:
            hit = None
            for c in clusters:
                if abs(c["uv"][0] - uv[0]) <= tol \
                        and abs(c["uv"][1] - uv[1]) <= tol:
                    hit = c
                    break
            if hit is None:
                clusters.append({"uv": uv, "loops": [li]})
            else:
                hit["loops"].append(li)
        for c in clusters:
            j = len(original)
            original.append(c["uv"])
            owner.append(v)
            for li in c["loops"]:
                loop_of[li] = j
            index.setdefault(v, []).append(j)
    return {"loop_to_uvvert": loop_of, "original": original,
            "mesh_vertex_of": owner, "uvverts_of_vertex": index}


def patch_triangles(me, uvl, faces, uvv):         # pragma: no cover
    tri_pos, tri_idx = [], []
    for f in faces:
        poly = me.polygons[f]
        lps = list(range(poly.loop_start,
                         poly.loop_start + poly.loop_total))
        vids = [me.loops[li].vertex_index for li in lps]
        for k in range(1, len(lps) - 1):
            tri_pos.append((tuple(me.vertices[vids[0]].co),
                            tuple(me.vertices[vids[k]].co),
                            tuple(me.vertices[vids[k + 1]].co)))
            tri_idx.append((uvv["loop_to_uvvert"][lps[0]],
                            uvv["loop_to_uvvert"][lps[k]],
                            uvv["loop_to_uvvert"][lps[k + 1]]))
    return tri_pos, tri_idx


def solve_conformal_patch(tri_pos, tri_idx, n_uv, original,
                          pinned, mode="free", w_pin=1.0e3,
                          w_reg=1.0e-9):
    """Minimise discrete conformal energy over one patch.

    `pinned` are the UV vertices that touch faces OUTSIDE the patch.

    `mode="hard"` ELIMINATES them: their UVs cannot move at all, so
    every face bordering the patch keeps the UVs it has and the repair
    introduces no seam anywhere. That is possible without giving up the
    goal because the Riemann mapping theorem says a conformal map onto
    a prescribed simply-connected domain exists -- a fixed boundary
    constrains where the AREA goes, not whether the map can be
    conformal. Whether it holds DISCRETELY, on this boundary, is a
    measurement and it is reported.

    `mode="soft"` lets them move against `w_pin`.

    `mode="free"` pins only TWO vertices -- enough to remove the
    similarity gauge and nothing more -- and then puts the solved
    island back where the old one was with a least-squares SIMILARITY.
    This is the mode that actually works, and the reason is a fact
    about conformal maps that the first two modes get wrong: the
    Riemann mapping theorem fixes the boundary CURVE, not the boundary
    CORRESPONDENCE. A conformal map onto a given domain has three real
    degrees of freedom on its boundary, so prescribing where all
    ninety-six rim vertices land over-determines it enormously, and
    the solver can only answer by distorting the interior instead.
    Measured on a synthetic cap: pinning the whole rim leaves median
    anisotropy at 5.36, and freeing it reaches 1.0.

    The price is a UV discontinuity where the repaired patch meets
    unrepaired faces. That price is REPORTED, per patch, beside the
    discontinuity that is already there -- it is not assumed to be
    small and it is not hidden.
    """
    mat = [dict() for _ in range(2 * n_uv)]
    rhs = [0.0] * (2 * n_uv)

    def acc(i, j, val):
        if val != 0.0:
            mat[i][j] = mat[i].get(j, 0.0) + val

    clamped = 0
    for pos, idx in zip(tri_pos, tri_idx):
        cots, c = cot_weights(*pos)
        clamped += c
        j0, j1, j2 = idx
        for w, (a, b) in zip(cots, ((j1, j2), (j2, j0), (j0, j1))):
            for blk in (0, n_uv):
                acc(a + blk, a + blk, w)
                acc(b + blk, b + blk, w)
                acc(a + blk, b + blk, -w)
                acc(b + blk, a + blk, -w)
        # E_conformal = (1/2) * sum cot|d_uv|^2  -  2 * signed_uv_area.
        # THE 2 IS NOT COSMETIC. With a coefficient of 1 the form is
        # A*(s1^2 + s2^2 - s1*s2), which is positive definite in the
        # SIZE of the map and is minimised by collapsing it; with the 2
        # it is A*(s1 - s2)^2, which is exactly zero for every
        # similarity and measures nothing but anisotropy. Verified
        # against a closed-form triangle in
        # `test_handform.py::test_conformal_energy_is_zero_for_a_similarity`
        # -- the first version of this solver carried the 1, and it
        # took a synthetic fingertip cap from median anisotropy 2.52 to
        # 19.09 while converging beautifully.
        for i, j, sgn in ((j1, j2, 1.0), (j1, j0, -1.0), (j0, j2, -1.0),
                          (j2, j1, -1.0), (j2, j0, 1.0), (j0, j1, 1.0)):
            acc(i, j + n_uv, -sgn)
            acc(j + n_uv, i, -sgn)
    if mode != "free":
        for j in range(n_uv):
            acc(j, j, 2.0 * w_reg)
            acc(j + n_uv, j + n_uv, 2.0 * w_reg)
            rhs[j] += 2.0 * w_reg * original[j][0]
            rhs[j + n_uv] += 2.0 * w_reg * original[j][1]

    pin = set(pinned)
    if mode == "free":
        # two anchors, chosen as far apart in 3D as the patch allows, so
        # the gauge is fixed by a well-separated pair rather than by two
        # neighbours whose separation is comparable to the mesh's own
        # noise. Their VALUES do not matter -- the similarity fit below
        # discards the gauge entirely.
        pos_of_uv = {}
        for pos, idx in zip(tri_pos, tri_idx):
            for k in range(3):
                pos_of_uv.setdefault(idx[k], pos[k])
        cand = sorted(pin) or list(range(n_uv))
        a0 = cand[0]
        a1 = max(cand, key=lambda j: norm(sub(pos_of_uv[j], pos_of_uv[a0])))
        a0 = max(cand, key=lambda j: norm(sub(pos_of_uv[j], pos_of_uv[a1])))
        pin = {a0, a1}
        w_reg = 0.0
        for j in range(n_uv):
            rhs[j] = 0.0
            rhs[j + n_uv] = 0.0
        mode = "hard"
        _free = True
    else:
        _free = False

    if mode == "soft":
        for j in pin:
            acc(j, j, 2.0 * w_pin)
            acc(j + n_uv, j + n_uv, 2.0 * w_pin)
            rhs[j] += 2.0 * w_pin * original[j][0]
            rhs[j + n_uv] += 2.0 * w_pin * original[j][1]
        x0 = [original[j][0] for j in range(n_uv)] \
            + [original[j][1] for j in range(n_uv)]
        x, it, res = cg_solve(mat, rhs, x0)
        return [(x[j], x[j + n_uv]) for j in range(n_uv)], it, res, clamped

    # hard: move the pinned columns to the right-hand side and drop them
    free = [j for j in range(n_uv) if j not in pin]
    if not free:
        return list(original), 0, 0.0, clamped
    pos_of = {}
    for k, j in enumerate(free):
        pos_of[j] = k
        pos_of[j + n_uv] = k + len(free)
    known = {}
    for j in pin:
        known[j] = original[j][0]
        known[j + n_uv] = original[j][1]
    m2 = [dict() for _ in range(2 * len(free))]
    r2 = [0.0] * (2 * len(free))
    for i, row in enumerate(mat):
        if i in known:
            continue
        ri = pos_of[i]
        r2[ri] += rhs[i]
        for j, a in row.items():
            if j in known:
                r2[ri] -= a * known[j]
            else:
                m2[ri][pos_of[j]] = m2[ri].get(pos_of[j], 0.0) + a
    x0 = [original[j][0] for j in free] + [original[j][1] for j in free]
    x, it, res = cg_solve(m2, r2, x0)
    out = list(original)
    for k, j in enumerate(free):
        out[j] = (x[k], x[k + len(free)])
    if _free:
        # MATCH THE ORIENTATION FIRST. The conformal energy
        # E_D - 2A is smaller for a positively-oriented image, so the
        # solver always returns one -- and if this island's existing
        # UVs are negatively oriented, the solved map is the MIRROR of
        # what belongs here. `similarity_fit` is orientation-preserving
        # on purpose (a reflection would mirror the texture, which is a
        # visual-design change this repair may not make), so fitting a
        # mirrored island collapses the scale instead of failing
        # loudly: measured on a synthetic cap whose UVs were already
        # correct, the island came back 30x too small. Flipping u
        # first costs nothing and makes the collapse impossible.
        def total_signed(uvs):
            tot = 0.0
            for idx in tri_idx:
                a, b, c = (uvs[i] for i in idx)
                tot += 0.5 * ((b[0] - a[0]) * (c[1] - a[1])
                              - (c[0] - a[0]) * (b[1] - a[1]))
            return tot

        if total_signed(out) * total_signed(original) < 0.0:
            out = [(-u, v) for u, v in out]
        sim = similarity_fit(out, original)
        if sim is None:
            raise HandFormError("the solved island is degenerate; no "
                                "similarity places it back in the atlas")
        out = [apply_similarity(sim, p) for p in out]
    return out, it, res, clamped


def uv_injectivity(tri_pos, tri_idx, uvs):
    """Signed UV areas: how many triangles FLIPPED, and the smallest.

    A UV map with a flipped triangle has no inverse there and the
    texture folds back on itself. Anisotropy alone cannot see this --
    a folded triangle can report a perfectly ordinary ratio -- so it is
    counted separately and never averaged into anything.
    """
    pos_n = neg_n = zero = 0
    smallest = None
    for idx in tri_idx:
        a, b, c = (uvs[i] for i in idx)
        s = 0.5 * ((b[0] - a[0]) * (c[1] - a[1])
                   - (c[0] - a[0]) * (b[1] - a[1]))
        if abs(s) < 1e-18:
            zero += 1
        elif s > 0:
            pos_n += 1
        else:
            neg_n += 1
        if smallest is None or abs(s) < smallest:
            smallest = abs(s)
    flipped = min(pos_n, neg_n)
    return {"triangles": len(tri_idx), "positive": pos_n, "negative": neg_n,
            "zero_area": zero, "flipped": flipped,
            "smallest_abs_uv_area": smallest}


def patch_anisotropy(tri_pos, tri_idx, uvs):
    vals = []
    for pos, idx in zip(tri_pos, tri_idx):
        a = hr.uv_anisotropy(pos[0], pos[1], pos[2],
                             uvs[idx[0]], uvs[idx[1]], uvs[idx[2]])
        if a is not None:
            vals.append(a)
    return summarise(vals)


def boundary_mismatch(me, uvl, faces, uvv, solved=None):  # pragma: no cover
    """The UV step between the patch and the faces it borders.

    THE COST OF THIS REPAIR IS HERE. A free-boundary solve reaches
    conformality by letting the island's rim move, and where the rim
    moves the texture no longer lines up with the unrepaired face next
    to it. That is a real seam and it is measured, not asserted to be
    small -- and it is measured BEFORE as well as after, because these
    patches were written by a least-squares affine fit and already
    carry a step of their own. The number that matters is the
    difference between the two.
    """
    inside = set(faces)
    per_vert_out = {}
    for f in inside:
        for v in me.polygons[f].vertices:
            for g in _vertex_faces(me, v):
                if g in inside:
                    continue
                poly = me.polygons[g]
                for li in range(poly.loop_start,
                                poly.loop_start + poly.loop_total):
                    if me.loops[li].vertex_index == v:
                        per_vert_out.setdefault(v, []).append(
                            (uvl.data[li].uv[0], uvl.data[li].uv[1]))
    def steps(getter):
        out = []
        for v, outer in per_vert_out.items():
            mine = [getter(j) for j in uvv["uvverts_of_vertex"].get(v, ())]
            if not mine or not outer:
                continue
            out.append(min(math.hypot(a[0] - b[0], a[1] - b[1])
                           for a in mine for b in outer))
        return out
    before = steps(lambda j: uvv["original"][j])
    after = steps(lambda j: solved[j]) if solved is not None else None
    def stat(vals):
        if not vals:
            return None
        sv = sorted(vals)
        return {"boundary_vertices": len(sv),
                "max": round(sv[-1], 6),
                "median": round(sv[len(sv) // 2], 6),
                "over_0p01": sum(1 for x in sv if x > 0.01)}
    return {"before": stat(before), "after": stat(after),
            "measure": ("per boundary vertex, the smallest UV distance "
                        "between a patch loop and an outside loop on the "
                        "same vertex; a seam that already existed shows "
                        "in `before`")}


def _footprint(original, solved):                 # pragma: no cover
    """Does the island still sit where it sat? The approval preserves
    unrelated islands and atlas content, so the repaired island has to
    land back on its own ground rather than somewhere else's."""
    def box(pts):
        return [round(min(p[0] for p in pts), 6),
                round(min(p[1] for p in pts), 6),
                round(max(p[0] for p in pts), 6),
                round(max(p[1] for p in pts), 6)]
    b0, b1 = box(original), box(solved)
    return {"uv_bbox_before": b0, "uv_bbox_after": b1,
            "centroid_shift": [
                round(sum(p[0] for p in solved) / len(solved)
                      - sum(p[0] for p in original) / len(original), 6),
                round(sum(p[1] for p in solved) / len(solved)
                      - sum(p[1] for p in original) / len(original), 6)],
            "width_ratio": round((b1[2] - b1[0])
                                 / max(b0[2] - b0[0], 1e-12), 5),
            "height_ratio": round((b1[3] - b1[1])
                                  / max(b0[3] - b0[1], 1e-12), 5)}


def _mesh_fingerprint(ob, arm):                   # pragma: no cover
    """Everything a UV pass is FORBIDDEN to touch, as one digest each.

    Quantised to 1e-6 before hashing: this repository has already
    measured that a digest taken over raw floats is blind to dict
    insertion order and sensitive to noise a millionth of a millimetre
    below anything that matters. The point of these is to make "I only
    changed UVs" falsifiable, so each one has to change when the thing
    it stands for changes and not otherwise.
    """
    me = ob.data

    def q(x):
        return "{0:.6f}".format(round(float(x), 6) + 0.0)

    h = {}
    d = hashlib.sha256()
    for v in me.vertices:
        d.update(("{0},{1},{2};".format(q(v.co[0]), q(v.co[1]),
                                        q(v.co[2]))).encode())
    h["vertex_coordinates"] = d.hexdigest()
    d = hashlib.sha256()
    for poly in me.polygons:
        d.update(("{0}:{1};".format(
            poly.material_index,
            ",".join(str(i) for i in poly.vertices))).encode())
    h["topology_and_materials"] = d.hexdigest()
    d = hashlib.sha256()
    names = [g.name for g in ob.vertex_groups]
    for v in me.vertices:
        rows = sorted((names[g.group], q(g.weight)) for g in v.groups
                      if g.group < len(names))
        d.update(("{0}|{1};".format(
            v.index, ",".join("{0}={1}".format(a, b)
                              for a, b in rows))).encode())
    h["vertex_group_weights"] = d.hexdigest()
    d = hashlib.sha256()
    if me.shape_keys:
        for blk in me.shape_keys.key_blocks:
            d.update((blk.name + "|").encode())
            for p in blk.data:
                d.update(("{0},{1},{2};".format(q(p.co[0]), q(p.co[1]),
                                                q(p.co[2]))).encode())
    h["shape_keys"] = d.hexdigest()
    h["shape_key_count"] = (len(me.shape_keys.key_blocks)
                            if me.shape_keys else 0)
    d = hashlib.sha256()
    for b in arm.data.bones:
        d.update(("{0}|{1}|{2};".format(
            b.name,
            ",".join(q(c) for c in b.head_local),
            ",".join(q(c) for c in b.tail_local))).encode())
    h["armature_rest"] = d.hexdigest()
    d = hashlib.sha256()
    uvl = me.uv_layers.active
    for li in range(len(me.loops)):
        d.update(("{0},{1};".format(q(uvl.data[li].uv[0]),
                                    q(uvl.data[li].uv[1]))).encode())
    h["uvs"] = d.hexdigest()
    return h


def uvrepair_main(args):                          # pragma: no cover
    blend = Path(args.blend)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    me = ob.data
    uvl = me.uv_layers.active
    if uvl is None:
        raise HandFormError("no active UV layer; nothing to repair")
    before = _mesh_fingerprint(ob, arm)
    _stage("opened {0}".format(blend.name))

    report = {
        "schema": "af-z37-uvrepair/1",
        "lane": "z37-hand-form-and-uv",
        "source": str(blend).replace("\\", "/"),
        "source_sha256": _sha(blend),
        "authority": ("chronicle seq 419 -- a bounded, candidate-only "
                      "repair of the implicated hand/thumb UV mapping, "
                      "scope DERIVED before writing"),
        "changes": "loop UV coordinates only",
        "mode": args.pin,
        "fingerprint_before": before,
        "sides": {},
    }

    all_patch_faces = []
    for side in SIDES:
        ctx = _hand_context(ob, arm, side)
        if ctx is None:
            report["sides"][side] = {"skipped": "missing bones"}
            continue
        hand_faces = sorted(ctx["face_region"])
        hv = [tuple(me.vertices[v].co) for f in hand_faces
              for v in me.polygons[f].vertices]
        lo = [min(p[k] for p in hv) - 0.02 for k in range(3)]
        hi = [max(p[k] for p in hv) + 0.02 for k in range(3)]
        near = [p.index for p in me.polygons
                if all(lo[k] <= p.center[k] <= hi[k] for k in range(3))]
        derived = derive_affine_patches(
            me, uvl, hand_faces, sorted(set(hand_faces) | set(near)))
        _stage("{0}: {1} affine patches, {2} faces".format(
            side, len(derived["patches"]), derived["faces_assigned"]))
        rows = []
        for pat in derived["patches"]:
            faces = pat["faces"]
            uvv = uv_vertices(me, uvl, faces)
            tri_pos, tri_idx = patch_triangles(me, uvl, faces, uvv)
            n_uv = len(uvv["original"])
            inside = set(faces)
            outside_vert = set()
            for f in faces:
                for v in me.polygons[f].vertices:
                    for g in _vertex_faces(me, v):
                        if g not in inside:
                            outside_vert.add(v)
                            break
            pinned = sorted(j for v in outside_vert
                            for j in uvv["uvverts_of_vertex"].get(v, ()))
            base_aniso = patch_anisotropy(tri_pos, tri_idx, uvv["original"])
            base_inj = uv_injectivity(tri_pos, tri_idx, uvv["original"])
            solved, iters, resid, clamped = solve_conformal_patch(
                tri_pos, tri_idx, n_uv, uvv["original"], pinned,
                mode=args.pin)
            new_aniso = patch_anisotropy(tri_pos, tri_idx, solved)
            new_inj = uv_injectivity(tri_pos, tri_idx, solved)
            moved = [math.hypot(solved[j][0] - uvv["original"][j][0],
                                solved[j][1] - uvv["original"][j][1])
                     for j in range(n_uv)]
            pin_moved = [moved[j] for j in pinned] or [0.0]
            rows.append({
                "patch": pat["patch"], "faces": len(faces),
                "uv_vertices": n_uv, "pinned_uv_vertices": len(pinned),
                "triangles": len(tri_idx),
                "cg_iterations": iters,
                "cg_relative_residual": resid,
                "zero_area_corners": clamped,
                "regions": _tally([ctx["face_region"].get(f)
                                   for f in faces]),
                "bones": _tally([ctx["face_bone"].get(f) for f in faces]),
                "anisotropy_before": base_aniso,
                "anisotropy_after": new_aniso,
                "injectivity_before": base_inj,
                "injectivity_after": new_inj,
                "uv_displacement": {
                    "max": round(max(moved), 8) if moved else 0.0,
                    "median": round(sorted(moved)[n_uv // 2], 8)
                    if moved else 0.0,
                    "boundary_max": round(max(pin_moved), 12)},
                "boundary_mismatch": boundary_mismatch(
                    me, uvl, faces, uvv, solved),
                "atlas_footprint": _footprint(uvv["original"], solved),
                "face_indices": faces})
            uvv["_solved"] = solved
            pat["_uvv"] = uvv
            all_patch_faces.extend(faces)
            if resid > 1e-8:
                raise HandFormError(
                    "patch {0} on {1} did not converge: relative residual "
                    "{2:.3g} after {3} iterations. A partly-solved UV map "
                    "is not a repair.".format(pat["patch"], side, resid,
                                              iters))
            if new_inj["flipped"] > base_inj["flipped"]:
                raise HandFormError(
                    "patch {0} on {1} would introduce {2} newly flipped "
                    "triangles; refusing to trade striping for a fold"
                    .format(pat["patch"], side,
                            new_inj["flipped"] - base_inj["flipped"]))
        # WRITE. Nothing above touched the mesh; every refusal happens
        # before the first UV moves, so a refused run leaves a file
        # identical to the one it opened.
        written = 0
        for pat in derived["patches"]:
            uvv = pat["_uvv"]
            for li, j in uvv["loop_to_uvvert"].items():
                uvl.data[li].uv = uvv["_solved"][j]
                written += 1
        _stage("{0}: {1} loops written".format(side, written))
        report["sides"][side] = {
            "affine_patches": len(derived["patches"]),
            "faces_in_scope": derived["faces_assigned"],
            "seeds_rejected": derived["seeds_rejected"],
            "loops_written": written,
            "derivation": derived["how"],
            "patches": rows}

    me.update()
    after = _mesh_fingerprint(ob, arm)
    report["fingerprint_after"] = after
    report["unchanged"] = {k: (before[k] == after[k])
                           for k in before if k != "uvs"}
    report["uvs_changed"] = before["uvs"] != after["uvs"]
    for k, same in report["unchanged"].items():
        if not same:
            raise HandFormError(
                "this pass changed {0}, which it is not allowed to "
                "touch".format(k))

    target = Path(args.write)
    target.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(target), copy=False)
    report["candidate"] = str(target).replace("\\", "/")
    report["candidate_sha256"] = _sha(target)

    # VOUCH FOR IT, beside it. `blender_scripts/authoring/
    # stage_report.py`: a candidate that cannot prove what it is does
    # not get built from, and only the producer can prove it. This
    # writer was SILENT when the Lead merged it, and
    # `test_no_blend_writer_starts_or_stops_vouching` is a RATCHET --
    # the census may only get shorter, so a new silent writer is
    # repaired rather than admitted.
    report["output"] = stage_report.output_record(target)
    report["stage_report"] = str(stage_report.write_stage_report(
        target, stage="hand/handform",
        extra={"schema": report.get("schema"),
               "subject": report.get("subject"),
               "mode": report.get("mode")}))

    # RE-READ IT. The fingerprints above were taken on the in-memory
    # scene, and what ships is the file. A save that dropped a shape key
    # or re-ordered a vertex group would pass every check above.
    bpy.ops.wm.open_mainfile(filepath=str(target))
    ob2 = _resolve("MESH")
    arm2 = _resolve("ARMATURE")
    reread = _mesh_fingerprint(ob2, arm2)
    report["fingerprint_reread"] = reread
    report["reread_matches_written"] = {k: (reread[k] == after[k])
                                        for k in after}
    for k, same in report["reread_matches_written"].items():
        if not same:
            raise HandFormError(
                "the saved file disagrees with what was written, at "
                "{0}".format(k))
    report["faces_in_scope_total"] = len(set(all_patch_faces))
    digest = _write(report, out / "uvrepair.json")
    print("Z37_UVREPAIR_OK", report["candidate_sha256"], digest)
    return 0


_VF_CACHE = {}


def _vertex_faces(me, v):                         # pragma: no cover
    key = id(me)
    cache = _VF_CACHE.get(key)
    if cache is None:
        cache = {}
        for poly in me.polygons:
            for vid in poly.vertices:
                cache.setdefault(vid, []).append(poly.index)
        _VF_CACHE[key] = cache
    return cache.get(v, ())


def score_main(args):                             # pragma: no cover
    """Anisotropy of any .blend, scored against a GIVEN partition.

    The partition argument is the whole point. Chronicle seq 413
    records a lane whose defect count fell because re-deriving its
    region map on the candidate quietly dropped twenty vertices per
    hand from the scored subject. A UV pass cannot move a
    dominant-influence label -- it changes no weight -- but "cannot"
    is a claim, and passing the base partition in makes it true by
    construction instead.
    """
    blend = Path(args.blend)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = json.loads(Path(args.partition).read_text(encoding="utf-8"))
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    me = ob.data
    uvl = me.uv_layers.active
    positions = [tuple(v.co) for v in me.vertices]
    report = {"schema": "af-z37-score/1",
              "subject": str(blend).replace("\\", "/"),
              "subject_sha256": _sha(blend),
              "partition_source": base.get("subject_sha256"),
              "partition_note": (
                  "face -> region taken from the BASE probe, not "
                  "re-derived on this subject"),
              "sides": {}}
    for side in SIDES:
        ctx = _hand_context(ob, arm, side)
        if ctx is None:
            continue
        part = base["sides"][side]["face_region_partition"]
        partition = {int(k): v for k, v in part.items()}
        live = ctx["face_region"]
        report["sides"][side] = {
            "partition_faces": len(partition),
            "partition_identical_to_live": (
                {int(k): v for k, v in part.items()} == live),
            "faces_relabelled_vs_base": sum(
                1 for f, r in partition.items() if live.get(f) != r),
            "uv": _uv_report(me, uvl, ctx, positions, arm.data.bones,
                             side, partition=partition)}
    digest = _write(report, out / "score-{0}.json".format(args.label))
    print("Z37_SCORE_OK", digest)
    return 0


def boards_main(args):                            # pragma: no cover
    """Labelled palm / lateral / oblique views.

    The brief asks for the anatomy NAMED IN THE IMAGE. The names are
    placed from `world_to_camera_view` inside Blender -- the same
    projection that produced the pixels -- and written out as pixel
    coordinates, so the host-side annotator cannot put a label
    somewhere the geometry is not. Lighting and framing are
    `lb_retopo.common`'s and `handboards`', CALLED and not copied, so
    these frames are comparable with every board this campaign has
    already shown Gary.
    """
    from blender_scripts.authoring.hand import handboards as hb
    from blender_scripts.authoring.lb_retopo import common as cm
    from blender_scripts.authoring.hand import handcollar as hc
    from bpy_extras.object_utils import world_to_camera_view

    blend = Path(args.blend)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    bones = arm.data.bones
    me = ob.data

    override = hc._clay_override()
    # -3.0, not handcollar's CLAY_EXPOSURE of -5.0. These frames have to
    # be read BESIDE the ones Gary was already shown, and z34's
    # `clay-corrected` set -- which is where his two observations come
    # from -- was shot at -3.0. Matching it is what makes a comparison
    # a comparison.
    exposure = -3.0 if args.exposure is None else float(args.exposure)
    cm.setup_world()
    cm.add_lights(cm.world_bounds([o for o in bpy.data.objects
                                   if o.type == "MESH"]), prefix="z37")
    px = hb.RENDER_PX
    frames = []
    for side in SIDES:
        ctx = _hand_context(ob, arm, side)
        if ctx is None:
            continue
        heads, tails = ctx["heads"], ctx["tails"]
        marks = []
        for d in DIGITS:
            nm = "{0}{1}Proximal".format(side, d)
            if nm in heads:
                marks.append((nm.replace(side, "") + " knuckle", heads[nm]))
        tp = "{0}ThumbProximal".format(side)
        if tp in heads:
            marks.append(("thumb CMC", heads[tp]))
            marks.append(("thumb MCP", tails[tp]))
        td = "{0}ThumbDistal".format(side)
        if td in tails:
            marks.append(("thumb tip", tails[td]))
        frame = hb.hand_frame(bones, side)
        for vname, direction in hb.views_for(frame):
            cam = hb.place_camera(frame, direction,
                                  "z37_{0}_{1}".format(side, vname))
            path = out / "z37-{0}-{1}.png".format(side.lower(), vname)
            cm.render_to(str(path), cam, px=px, exposure=exposure)
            labels = []
            for name, p in marks:
                uvz = world_to_camera_view(bpy.context.scene, cam,
                                           Vector(p))
                labels.append({"text": name,
                               "px": [round(uvz[0] * px, 2),
                                      round((1.0 - uvz[1]) * px, 2)],
                               "depth_m": round(uvz[2], 6)})
            frames.append({
                "side": side, "view": vname, "path": path.name,
                "sha256": _sha(path), "render_px": px,
                "material": "clay", "exposure": exposure,
                "camera_direction": [round(c, 6) for c in direction],
                "ortho_scale_m": round(frame["span"] * hb.FRAME_SPAN, 6),
                "labels": labels})
            bpy.data.objects.remove(cam, do_unlink=True)
    record = {"schema": "af-z37-labelled-boards/1",
              "subject": str(blend).replace("\\", "/"),
              "subject_sha256": _sha(blend),
              "pose": "REST (no pose applied); this is f0",
              "render_override": override,
              "camera_producer": "handboards.hand_frame / views_for",
              "light_producer": "lb_retopo.common",
              "label_projection": "bpy_extras.world_to_camera_view",
              "mesh": ob.name, "polygons": len(me.polygons),
              "frames": frames}
    _write(record, out / "boards.json")
    print("Z37_BOARDS_OK", len(frames))
    return 0


def label_main(args):                             # pragma: no cover
    """Draw the names onto the frames, host-side, from the projection
    the renderer itself recorded."""
    from PIL import Image, ImageDraw
    index = Path(args.blend)
    record = json.loads(index.read_text(encoding="utf-8"))
    src = index.parent
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for fr in record["frames"]:
        img = Image.open(src / fr["path"]).convert("RGB")
        dr = ImageDraw.Draw(img)
        placed = []
        for lb in sorted(fr["labels"], key=lambda r: r["px"][1]):
            x, y = lb["px"]
            if not (-50 <= x <= img.width + 50
                    and -50 <= y <= img.height + 50):
                continue
            # LEADER LINES, PUSHED APART. Six landmarks on a hand seen
            # edge-on project within a few pixels of each other, and
            # overprinted text names nothing. The dot stays on the
            # geometry; only the caption moves, and the leader says
            # which is which.
            tx_, ty = x + 34, y - 34
            while any(abs(tx_ - px) < 150 and abs(ty - py) < 15
                      for px, py in placed):
                ty -= 17
            placed.append((tx_, ty))
            dr.ellipse([x - 5, y - 5, x + 5, y + 5],
                       outline=(255, 210, 90), width=2)
            dr.line([x, y, tx_ - 4, ty + 12], fill=(255, 210, 90), width=1)
            dr.text((tx_, ty), lb["text"], fill=(255, 210, 90))
        head = "{0} hand, {1}, REST (f0), clay -- {2}".format(
            fr["side"], fr["view"], record["subject_sha256"][:8])
        dr.text((12, 12), head, fill=(230, 230, 230))
        path = out / fr["path"].replace(".png", "-labelled.png")
        img.save(path)
        fr["labelled_path"] = path.name
        fr["labelled_sha256"] = _sha(path)
        written.append(path.name)
    _write(record, index)
    print("Z37_LABEL_OK", len(written))
    return 0


def probe_main(args):                             # pragma: no cover
    blend = Path(args.blend)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    ob = _resolve("MESH")
    arm = _resolve("ARMATURE")
    me = ob.data
    uvl = me.uv_layers.active
    if uvl is None:
        raise HandFormError("no active UV layer; nothing to audit")
    _stage("opened {0}".format(blend.name))

    positions = [tuple(v.co) for v in me.vertices]
    report = {
        "schema": "af-z37-handform-probe/1",
        "lane": "z37-hand-form-and-uv",
        "authors_nothing": True,
        "subject": str(blend).replace("\\", "/"),
        "subject_sha256": _sha(blend),
        "mesh": ob.name, "vertices": len(me.vertices),
        "polygons": len(me.polygons),
        "uv_layer": uvl.name,
        "materials": [{"slot": i, "name": _slot_name(ob, i)}
                      for i in range(len(ob.material_slots))],
        "sides": {},
    }

    for side in SIDES:
        ctx = _hand_context(ob, arm, side)
        if ctx is None:
            report["sides"][side] = {"skipped": "missing bones"}
            continue
        basis, origin = ctx["basis"], ctx["origin"]
        heads, tails = ctx["heads"], ctx["tails"]
        _stage("{0}: {1} labelled faces".format(side, len(ctx["face_region"])))

        def pf(p, _o=origin, _b=basis):
            q = to_frame(p, _o, _b)
            return [round(q[0] * 1000.0, 4), round(q[1] * 1000.0, 4),
                    round(q[2] * 1000.0, 4)]

        row = {"palm_frame": {
            "origin_bone": "{0}Hand".format(side),
            "f": [round(c, 9) for c in basis[0]],
            "s": [round(c, 9) for c in basis[1]],
            "n": [round(c, 9) for c in basis[2]],
            "det_f_s_n": round(dot(cross(basis[0], basis[1]), basis[2]), 9),
            "note": ("f along the middle digit, s across the knuckles "
                     "Little->Index, n = f x s. The palm normal n is "
                     "LEFT-handed on the RIGHT hand of this rig, so a raw "
                     "n-coordinate is not comparable across sides without "
                     "a sign; every volar/dorsal statement states its "
                     "sign rather than assuming one.")}}

        row["naming_audit"] = digit_naming_audit(heads, side, basis, origin)

        tp = "{0}ThumbProximal".format(side)
        ti = "{0}ThumbIntermediate".format(side)
        td = "{0}ThumbDistal".format(side)
        row["thumb_joints"] = {
            "CMC_carpometacarpal": {
                "is": "{0}.head".format(tp),
                "palm_mm": pf(heads[tp]) if tp in heads else None},
            "MCP_metacarpophalangeal": {
                "is": "{0}.tail == {1}.head".format(tp, ti),
                "palm_mm": pf(tails[tp]) if tp in tails else None,
                "gap_to_intermediate_head_mm": (
                    round(norm(sub(tails[tp], heads[ti])) * 1000.0, 6)
                    if tp in tails and ti in heads else None)},
            "IP_interphalangeal": {
                "is": "{0}.tail == {1}.head".format(ti, td),
                "palm_mm": pf(tails[ti]) if ti in tails else None},
            "tip": {"is": "{0}.tail".format(td),
                    "palm_mm": pf(tails[td]) if td in tails else None},
            "metacarpal_length_mm": (
                round(norm(sub(tails[tp], heads[tp])) * 1000.0, 4)
                if tp in heads and tp in tails else None),
            "why_this_matters": (
                "In this rig ThumbProximal is the METACARPAL: its head is "
                "the CMC saddle at the wrist and its tail is the MCP "
                "knuckle. A protrusion near one is not a protrusion near "
                "the other and the two have different repairs, so every "
                "attachment below is reported against BOTH.")}

        row["bones_palm_mm"] = {
            b: {"head": pf(heads[b]), "tail": pf(tails[b])}
            for b in sorted(ctx["bone_names"])}

        segs = [(b, heads[b], tails[b]) for b in sorted(ctx["bone_names"])]

        def nearest_bone(p, _segs=segs):
            best, bd = None, None
            for name, a, b in _segs:
                ab = sub(b, a)
                n2 = dot(ab, ab)
                t = 0.0 if n2 < 1e-18 else max(
                    0.0, min(1.0, dot(sub(p, a), ab) / n2))
                d = norm(sub(p, add(a, scale(ab, t))))
                if bd is None or d < bd:
                    best, bd = name, d
            return best, bd

        hand_faces = sorted(ctx["face_region"])
        hand_verts = sorted(set(v for f in hand_faces
                                for v in me.polygons[f].vertices))
        support = {}
        for vid in hand_verts:
            nb, d = nearest_bone(positions[vid])
            support[vid] = (nb, d * 1000.0)
        per_bone = {}
        for vid, (nb, d) in support.items():
            per_bone.setdefault(nb, []).append(d)
        row["bone_support_mm"] = {
            b: {"vertices": len(v), "max_mm": round(max(v), 4),
                "median_mm": round(sorted(v)[len(v) // 2], 4)}
            for b, v in sorted(per_bone.items())}
        row["bone_support_note"] = (
            "distance from each hand vertex to the NEAREST hand bone "
            "segment. Geometry that follows a bone reports a small "
            "number; geometry with no bone under it reports a large one, "
            "which is what 'an incorrectly placed attachment' would look "
            "like as a measurement rather than as an impression.")
        _stage("{0}: bone support done".format(side))

        little_head = heads["{0}LittleProximal".format(side)]
        little_s = to_frame(little_head, origin, basis)[1]
        face_pf = {f: to_frame(tuple(me.polygons[f].center), origin, basis)
                   for f in hand_faces}
        outboard = {f: (little_s - face_pf[f][1]) * 1000.0
                    for f in hand_faces}
        row["outboard_of_little_knuckle_mm"] = {
            "convention": ("positive means further from the Index side "
                           "than the Little knuckle, along the palm "
                           "frame's s axis"),
            "max_mm": round(max(outboard.values()), 4),
            "faces_over_10mm": sum(1 for v in outboard.values() if v > 10.0),
            "faces_over_20mm": sum(1 for v in outboard.values() if v > 20.0),
            "faces_over_30mm": sum(1 for v in outboard.values() if v > 30.0)}

        plate_faces = [f for f in hand_faces if outboard[f] > 10.0]
        row["outboard_components"] = _components_report(
            me, ob, ctx, plate_faces, positions, outboard, pf)
        _stage("{0}: {1} outboard faces".format(side, len(plate_faces)))

        # The tested set is EVERY face near the hand, not only the faces
        # the labels call hand. A spike that pierced the forearm would
        # be invisible to a hand-only test, and "it does not penetrate"
        # is worth nothing if the thing it might penetrate was excluded
        # from the search.
        hv = [positions[v] for f in hand_faces
              for v in me.polygons[f].vertices]
        lo = [min(p[k] for p in hv) - 0.02 for k in range(3)]
        hi = [max(p[k] for p in hv) + 0.02 for k in range(3)]
        near = [p.index for p in me.polygons
                if all(lo[k] <= p.center[k] <= hi[k] for k in range(3))]
        tris = []
        for f in near:
            for tri in _tri_fan(me.polygons[f]):
                tris.append(((tri[0], tri[1], tri[2]),
                             (positions[tri[0]], positions[tri[1]],
                              positions[tri[2]])))
        hits, coplanar = self_intersections(tris)
        pairs = []
        for i, j in hits[:400]:
            pairs.append({
                "tri_a_verts": list(tris[i][0]),
                "tri_b_verts": list(tris[j][0]),
                "a_bone": _mode([support[v][0] for v in tris[i][0]
                                 if v in support]),
                "b_bone": _mode([support[v][0] for v in tris[j][0]
                                 if v in support])})
        # WHICH surfaces cross matters more than how many pairs do.
        # "the thumb passes through the palm" and "the palm creases into
        # itself" are both self-intersections and they are not the same
        # finding, so the pairs are classified by whether the THUMB
        # CHAIN carries each triangle -- geometrically, by nearest bone.
        thumb_bones = set("{0}Thumb{1}".format(side, j) for j in JOINTS)

        def on_thumb(vids):
            hitc = sum(1 for v in vids
                       if v in support and support[v][0] in thumb_bones)
            return hitc * 2 > len(vids)

        classes = {}
        for i, j in hits:
            a, b = on_thumb(tris[i][0]), on_thumb(tris[j][0])
            key = ("thumb_vs_thumb" if a and b else
                   ("thumb_vs_other" if a or b else "other_vs_other"))
            c = tuple(sum(tris[i][1][k][x] + tris[j][1][k][x]
                          for k in range(3)) / 6.0 for x in range(3))
            classes.setdefault(key, []).append(to_frame(c, origin, basis))

        def extent(pts):
            return {"pairs": len(pts),
                    "f_mm": [round(min(p[0] for p in pts) * 1000.0, 3),
                             round(max(p[0] for p in pts) * 1000.0, 3)],
                    "s_mm": [round(min(p[1] for p in pts) * 1000.0, 3),
                             round(max(p[1] for p in pts) * 1000.0, 3)],
                    "n_mm": [round(min(p[2] for p in pts) * 1000.0, 3),
                             round(max(p[2] for p in pts) * 1000.0, 3)]}

        row["self_intersection"] = {
            "by_class": {k: extent(v) for k, v in sorted(classes.items())},
            "class_note": ("a triangle is 'thumb' when the majority of "
                           "its corners' NEAREST bone is in the thumb "
                           "chain; the extents are the crossing "
                           "midpoints in the palm frame, in mm"),
            "faces_in_search_volume": len(near),
            "search_volume": "hand bounding box expanded by 20 mm",
            "triangles_tested": len(tris),
            "crossing_pairs": len(hits),
            "coplanar_pairs": coplanar,
            "verdict": ("NO_SURFACE_PASSES_THROUGH_ANOTHER" if not hits
                        else "SURFACES_CROSS"),
            "what_it_settles": (
                "A crossing pair is geometry that PENETRATES. Zero "
                "crossings over the whole hand means every protrusion is "
                "geometry that EMERGES from its own attachment, and the "
                "repair is a placement/form repair rather than a "
                "clipping one."),
            "pairs_sample": pairs}
        _stage("{0}: {1} crossing pairs of {2} triangles".format(
            side, len(hits), len(tris)))

        row["seams"] = _seam_report(me, ctx)
        row["uv"] = _uv_report(me, uvl, ctx, positions, arm.data.bones, side)
        seeds = _seed_faces(ctx, row["uv"], side, arm.data.bones, me)
        row["affine_domains"] = derive_affine_domains(me, uvl, ctx, seeds)
        _stage("{0}: {1} seeded affine domains".format(
            side, len(row["affine_domains"])))
        row["affine_patches"] = derive_affine_patches(
            me, uvl, hand_faces, sorted(set(hand_faces) | set(near)))
        for p in row["affine_patches"]["patches"]:
            p["regions"] = _tally([ctx["face_region"].get(f)
                                   for f in p["faces"]])
            p["bones"] = _tally([ctx["face_bone"].get(f) for f in p["faces"]])
        _stage("{0}: {1} unsupervised affine patches over {2} faces".format(
            side, len(row["affine_patches"]["patches"]),
            row["affine_patches"]["faces_assigned"]))
        row["plates"] = _plate_report(me, ob, ctx, positions)
        _stage("{0}: {1} large-face components".format(
            side, row["plates"]["component_count"]))
        row["uv_continuity"] = _uv_continuity(me, uvl, ctx)
        row["plate_identity"] = _plate_identity(me, ob, ctx, positions,
                                                uvl, pf)
        _stage("{0}: plates {1} faces, welded={2}".format(
            side, row["plate_identity"].get("faces"),
            row["plate_identity"].get("welded_into_the_body_mesh")))
        row["thickness"] = _thickness_report(me, ctx, positions, pf)
        _stage("{0}: {1} faces under 1 mm thick in {2} sheets".format(
            side, row["thickness"]["faces_under_1mm"],
            row["thickness"]["sheet_component_count"]))
        stations = [80.0, 88.0, 96.0, 104.0, 112.0, 120.0, 128.0]
        row["sections"] = _sections(me, ctx, positions, support,
                                    Path(args.out) / "sections", side,
                                    stations)
        # PIL is not part of the pinned Blender's bundled Python on
        # every install, and a missing raster writer must not cost the
        # measurement. The polylines are in the report either way; the
        # PNGs can be drawn host-side from exactly those numbers.
        try:
            row["section_pngs"] = render_sections_png(
                row["sections"], Path(args.out) / "sections")
        except ImportError as exc:
            row["section_pngs"] = {"skipped": str(exc),
                                   "recover": "handform --mode sectionpng"}
        _stage("{0}: {1} sections".format(
            side, len(row["sections"]["stations"])))
        row["face_region_partition"] = {
            str(f): r for f, r in sorted(ctx["face_region"].items())}
        report["sides"][side] = row

    digest = _write(report, out / "probe.json")
    print("Z37_PROBE_OK", digest)
    return 0


def cli(argv=None):                               # pragma: no cover
    ap = argparse.ArgumentParser(prog="handform")
    ap.add_argument("--mode", required=True,
                    choices=("probe", "uvrepair", "score", "sectionpng",
                             "boards", "label"))
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scope", default=None)
    ap.add_argument("--partition", default=None)
    ap.add_argument("--write", default=None)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--exposure", type=float, default=None)
    ap.add_argument("--pin", default="free",
                    choices=("free", "hard", "soft"))
    if argv is None:
        argv = (sys.argv[sys.argv.index("--") + 1:]
                if "--" in sys.argv else sys.argv[1:])
    args = ap.parse_args(argv)
    if args.mode == "probe":
        return probe_main(args)
    if args.mode == "uvrepair":
        return uvrepair_main(args)
    if args.mode == "score":
        return score_main(args)
    if args.mode == "sectionpng":
        return sectionpng_main(args)
    if args.mode == "boards":
        return boards_main(args)
    if args.mode == "label":
        return label_main(args)
    raise HandFormError("unreachable mode {0}".format(args.mode))


if __name__ == "__main__":                        # pragma: no cover
    try:
        _rc = cli()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
