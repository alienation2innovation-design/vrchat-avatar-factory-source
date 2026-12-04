"""Scoped functional-eye AUTHORING on the reviewed topology interface (host side, deterministic, numpy).

Per side, independently (nothing mirrored): eye frame from the OPENING loop, one eyeball sphere from authored constraints (never from the painted
arc), a socket (collar from the opening loop to a back shell behind the eyeball), a moving upper lid (the mapped black band, split exactly along
its boundary, weight 1) with a declared transition ring, a lower lid, and four Blink frames as absolute poses.

Coordinates: the glTF / budget frame of the interface mesh (metres, Y up).  An 'eye frame' is (a, u, n): a = declared horizontal axis,
n = outward normal of the opening plane, u = n x a.  Lid motion rotates a vertex about the axis through the eyeball centre c along `a` (its
a-coordinate and its distance to the axis are preserved, so its distance to c is preserved) and adds a non-negative radial offset where the two
lid margins must meet; every offset is clamped so no lid vertex ever comes closer to c than R + lid clearance.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from factory.dcc import relay_eye_topology as TP
from factory.dcc.relay_eye_params import FrozenParameterMissing, Tracked  # noqa: F401
from factory.dcc.relay_eye_author_cut import cut_triangles

SCHEMA = "af-relay-eye-author/1"
SIDES = ("left", "right")

RULES = Tracked("author_rules", dict(
    eyeball_to_aperture_width=0.9,          # R = ratio * half aperture width
    apex_depth_min_mm=1.0,                  # eyeball apex lies at least this far behind the opening plane
    lid_clearance_target_mm=0.6,            # lid vertices keep >= this from the eyeball surface at rest
    lid_clearance_bound_mm=0.3,             # gate bound at every frame
    socket_gap_mm=0.4,                      # shell sphere = eyeball + gap
    collar_rings=3,
    collar_conform_profile=(1.0, 0.7, 0.4, 0.2, 0.1, 0.0, 0.0),
    collar_relax_iterations=0,
    collar_relax_weight=0.5,
    collar_start_tangent=0.0,
    collar_end_tangent=0.0,
    socket_extra_angle_deg=20.0,
    lower_lid_fraction=0.25,                # the lower lid covers this fraction of the closing angle
    transition_ring_mm=3.0,                 # skin ramp above the band (source mm = budget mm * scale; applied in budget mm)
    lower_ring_mm=3.0,
    eyebrow_clear_mm=0.5,
    band_snap_mm=0.3,                       # band polygon vertices this close to the loop are the loop
    blink_fractions=(0.25, 0.5, 0.75, 1.0),
    look_limits_deg=dict(up=15.0, down=10.0, inward=20.0, outward=20.0),
    sphere_subdivisions=4,
    seam_smoothing_mm=2.0,
    seam_radial_smoothing_mm=4.0,
    seam_arch_fraction=0.3,
    margin_conform_mm=2.0,
    margin_smoothing_mm=3.0,
    back_shell_spacing_mm=2.5,
    closure_grid_mm=0.1,                    # grid of the arc-length parameter s of the closing tables
    field_band_stiffness=1.0,               # edges inside the moving band are this many times stiffer in the displacement field (the band moves nearly as one piece)
    margin_kernel_width=0.4,                # width of the kernel of the margin parameter of an exterior vertex, relative to its distance from the margin
    panel_fill_erosion_px=4,                # texels outside the opening take the nearest colour from the opening ERODED by this many 0.1 mm pixels (the aperture outline is excluded) (v9)
    rim_zone_mm=1.0,                        # patch vertices within this distance of a lid margin may be re-sampled from the lid's own colour (v9)
    rim_search_step_mm=0.25,                # step of the search along the lid (up for the upper lid, down for the lower lid) for an acceptable colour
    rim_search_max_mm=3.0,                  # longest search
    fidelity_erosion_px=1,                  # erosion of the opening region of the appearance gate: 1 pixel (0.1 mm) = the whole opening incl. the canthus corners (v9; v8: 2)
    eye_method="procedural",                 # "procedural" = purpose-authored eyeball textures (v10); the painted-patch projection is refused by factory/qa/eye_routing
    eyeball_texture_px=2048,                # side of the procedural eyeball texture
    socket_interior_srgb=(196, 150, 142),   # flat interior colour of the socket collar seen at the canthi
    collar_weight_by_arclength=1.0,         # the translation weight of a collar vertex decays in proportion to its distance along its own path (v8)
    collar_diagonals=1.0,                   # every collar quad is split along the diagonal that survives the Blink frames (v8)
    lid_lid_bin_mm=0.25,                    # lid-lid order is measured per column of this width along the eye axis
))


class AuthorRefused(RuntimeError):
    pass


def need(c, m):
    if not c:
        raise AuthorRefused(m)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- interface

def load_interface(out_dir):
    d = Path(out_dir)
    n = np.load(d / "repaired-working-mesh.npz")
    P = n["positions"].astype(np.float64)
    nb = int(n["n_prefix"])
    tb, tp, tc = n["budget_tris"].astype(np.int64), n["patch_tris"].astype(np.int64), n["cap_tris"].astype(np.int64)
    uv_b, uv_p = n["uv_budget"].astype(np.float64), n["uv_patch"].astype(np.float64)
    owner = np.zeros(len(P), np.int8)               # 0 budget, 1 patch
    owner[np.unique(tp)] = 1
    uv = np.where((owner == 1)[:, None], uv_p, uv_b)
    ov = json.loads((d / "eye-overlay3.json").read_text("utf-8"))
    openings = {s: json.loads((d / ("opening-%s.json" % s)).read_text("utf-8")) for s in SIDES}
    return dict(P=P, N=n["normals"].astype(np.float64), uv=uv, owner=owner, tb=tb, tp=tp, tc=tc, n_prefix=nb, overlay=ov, openings=openings,
                atlas_note="patch material uv = patch atlas; budget material uv = budget texture")


def eye_frame(P, loop_idx, axis_hint, patch_tris):
    """(o, a, u, n) from the opening loop: o = centroid, n = best-fit plane normal (outward), a = declared horizontal axis made orthogonal to n."""
    V = P[loop_idx]
    o = V.mean(0)
    _, _, vt = np.linalg.svd(V - o)
    n = vt[2]
    # outward = the side the adjacent exterior triangles face
    lv = set(int(i) for i in loop_idx)
    adj = [t for t in patch_tris if lv.intersection(int(x) for x in t)]
    nn = np.zeros(3)
    for t in adj:
        nn += np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
    if n @ nn < 0:
        n = -n
    a = np.asarray(axis_hint, float) - (np.asarray(axis_hint, float) @ n) * n
    a /= np.linalg.norm(a)
    u = np.cross(n, a)
    return o, a, u, n


def solve_sphere(o, E, loop_xyz, lid_vertices, rules=RULES):
    """Sphere from authored constraints: R = ratio x half aperture width; centre on the opening axis, depth chosen as the smallest value (>= apex
    minimum) at which every exterior lid-region vertex keeps the target clearance from the eyeball.  Returns centre, R, residual table."""
    a, u, n = E
    L = (loop_xyz - o) @ E.T
    half_w = 0.5 * (L[:, 0].max() - L[:, 0].min())
    R = rules["eyeball_to_aperture_width"] * half_w
    tgt = rules["lid_clearance_target_mm"] / 1000.0
    dmin = rules["apex_depth_min_mm"] / 1000.0

    def min_clear(delta):
        c = o - (R + delta) * n
        return float((np.linalg.norm(lid_vertices - c, axis=1) - R).min())
    lo, hi = dmin, 0.012
    if min_clear(lo) >= tgt:
        delta = lo
    else:
        need(min_clear(hi) >= tgt, "no sphere depth gives the lid clearance")
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if min_clear(mid) >= tgt:
                hi = mid
            else:
                lo = mid
        delta = hi
    c = o - (R + delta) * n
    rim = np.linalg.norm(loop_xyz - c, axis=1) - R
    return dict(centre=c, radius=R, apex_depth_behind_opening_plane=delta, half_aperture_width=half_w,
                rim_distance_to_sphere=dict(min=float(rim.min()), mean=float(rim.mean()), max=float(rim.max())),
                min_lid_clearance=min_clear(delta))


# ---------------------------------------------------------------- icosphere

def icosphere(subdiv):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6),
         (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    v = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(subdiv):
        cache = {}
        nf = []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in cache:
                m = (v[i] + v[j]) / 2
                v.append(m / np.linalg.norm(m))
                cache[k] = len(v) - 1
            return cache[k]
        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(v), np.array(f, np.int64)


def fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


# ---------------------------------------------------------------- band region

def _dist_to_polyline(pts, poly, closed=False):
    a = poly
    b = np.roll(poly, -1, axis=0) if closed else poly[1:]
    a = a if closed else poly[:-1]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-30)
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
    c = a[None] + t[..., None] * ab[None]
    d = np.sqrt(((pts[:, None, :] - c) ** 2).sum(-1))
    return d.min(1), d.argmin(1), t[np.arange(len(pts)), d.argmin(1)]


def build_band_region(band_xy, loop_upper_xy, snap_m):
    """Cut path Gamma (the band boundary away from the opening) and the closed MOVING-LID region Q = Gamma + the loop's upper chain."""
    d, _, _ = _dist_to_polyline(band_xy, loop_upper_xy)
    bottom = d <= snap_m
    need(bottom.any() and not bottom.all(), "band polygon does not touch the opening loop")
    n = len(bottom)
    # the band's bottom edge = the LONGEST cyclic run of vertices on the opening loop; every other vertex belongs to the cut path Gamma
    best, best_len = None, 0
    for i0 in range(n):
        if bottom[i0] and not bottom[i0 - 1]:
            L = 0
            while bottom[(i0 + L) % n] and L < n:
                L += 1
            if L > best_len:
                best, best_len = i0, L
    keep = np.ones(n, bool)
    for L in range(best_len):
        keep[(best + L) % n] = False
    start = (best + best_len) % n
    run = [(start + i) % n for i in range(n - best_len)]
    others = []
    g = band_xy[run]

    def foot(p):
        dd, k, t = _dist_to_polyline(p[None], loop_upper_xy)
        k, t = int(k[0]), float(t[0])
        return loop_upper_xy[k] * (1 - t) + loop_upper_xy[k + 1] * t, k + t
    f0, s0 = foot(g[0])
    f1, s1 = foot(g[-1])
    gamma = np.vstack([f0[None], g, f1[None]])
    # closed region: Gamma then the chain from f1 back to f0
    lo_s, hi_s = sorted((s0, s1))
    chain = [loop_upper_xy[k] for k in range(int(math.floor(lo_s)) + 1, int(math.floor(hi_s)) + 1)]
    chain = np.array(chain) if chain else np.zeros((0, 2))
    if s1 > s0:
        back = chain[::-1]
    else:
        back = chain
    Q = np.vstack([gamma, back]) if len(back) else gamma
    # cut path: extend both ends a little beyond the loop so they cross the hole boundary edges
    def ext(p, q, L):
        v = p - q
        return p + v / max(np.linalg.norm(v), 1e-30) * L
    cut = gamma.copy()      # both ends are the feet on the opening loop: exactly ON a hole-boundary edge (the cutter inserts a vertex there)
    return dict(gamma=gamma, cut_path=cut, region=Q, snapped=int((~keep).sum()), kept=int(keep.sum()))


# ---------------------------------------------------------------- pose

def _smooth_on_grid(xg, y, sigma_m, pin_ends_m=None):
    """Gaussian smoothing of a function sampled at (non-uniform) xg.  The ends are handled by ODD reflection (f(x0 - d) = 2 f(x0) - f(x0 + d)), so
    the smoothed function passes exactly through both end values and has no kink there."""
    from scipy.ndimage import gaussian_filter1d
    step = 0.25e-3
    xu = np.arange(xg[0], xg[-1] + step, step)
    yu = np.interp(xu, xg, y)
    pad = int(round(4 * sigma_m / step))
    left = 2 * yu[0] - yu[1:pad + 1][::-1]
    right = 2 * yu[-1] - yu[-pad - 1:-1][::-1]
    ext = np.concatenate([left, yu, right])
    sm = gaussian_filter1d(ext, sigma_m / step, mode="nearest")[len(left):len(left) + len(yu)]
    return np.interp(xg, xu, sm)


def _smooth_pinned(y, step_frac, sigma_frac):
    """Gaussian smoothing over a uniform parameter grid with ODD reflection at both ends (end values kept exactly, no kink)."""
    from scipy.ndimage import gaussian_filter1d
    sig = max(sigma_frac / step_frac, 1e-6)
    pad = int(round(4 * sig)) + 1
    left = 2 * y[0] - y[1:pad + 1][::-1]
    right = 2 * y[-1] - y[-pad - 1:-1][::-1]
    ext = np.concatenate([left, y, right])
    return gaussian_filter1d(ext, sig, mode="nearest")[len(left):len(left) + len(y)]


def _cyl(p, c, E):
    r = (np.asarray(p, float) - c) @ E.T
    return np.stack([r[:, 0], np.hypot(r[:, 1], r[:, 2]), np.arctan2(r[:, 1], r[:, 2])], 1)


def _chain(p, c, E):
    """A margin chain canthus to canthus (ordered along the eye axis): nodes, normalised 3-D arc length s of every node, total length."""
    xyz = np.asarray(p, float)                       # already ordered canthus -> canthus along the outline (build.author_side)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
    return xyz, s / s[-1], float(s[-1])


def column_functions(E, c, upper_xyz, lower_xyz, R, rules=RULES):
    """Closing of the two lid margins by NORMALISED ARC LENGTH s along each margin (0 at one canthus, 1 at the other).

    The point of the upper margin at s corresponds to the point of the lower margin at the same s.  The closed seam is the lerp of the two
    corresponding points (the upper lid performs 1 - lower_lid_fraction of the way), flattened towards the canthus chord, smoothed along s and kept
    outside the eyeball offset sphere.  Because the correspondence is by arc length, a notch wall of the painted upper margin (many vertices at
    nearly one x) unfolds along the seam instead of collapsing to a point.  All functions live on a uniform grid of s; each lid moves by a SMOOTH
    part (the smoothed exact motion) plus the margin-conforming remainder (exact - smooth), which the vertex weights m fade across the lid."""
    cl = rules["lid_clearance_target_mm"] / 1000.0
    nu, su, Lu = _chain(upper_xyz, c, E)
    nl, sl, Ll = _chain(lower_xyz, c, E)
    cu, cl_ = _cyl(nu, c, E), _cyl(nl, c, E)
    n = int(max(400, round(max(Lu, Ll) / (rules["closure_grid_mm"] / 1000.0))))
    sg = np.linspace(0.0, 1.0, n + 1)
    step = 1.0 / n
    U = np.stack([np.interp(sg, su, cu[:, k]) for k in range(3)], 1)
    Lw = np.stack([np.interp(sg, sl, cl_[:, k]) for k in range(3)], 1)
    f = rules["lower_lid_fraction"]
    sig_s = rules["seam_smoothing_mm"] / 1000.0 / (0.5 * (Lu + Ll))
    sig_r = rules["seam_radial_smoothing_mm"] / 1000.0 / (0.5 * (Lu + Ll))
    mid = U + (1 - f) * (Lw - U)                                   # lerp of the corresponding margin points
    line = mid[0, 2] + (mid[-1, 2] - mid[0, 2]) * sg
    phi_flat = line + rules["seam_arch_fraction"] * (mid[:, 2] - line)
    x_seam = _smooth_pinned(mid[:, 0], step, sig_s)
    phi_seam = _smooth_pinned(phi_flat, step, sig_s)
    rho_seam = _smooth_pinned(mid[:, 1], step, sig_r)
    rho_seam = np.maximum(rho_seam, np.sqrt(np.maximum((R + cl) ** 2 - x_seam ** 2, 0.0)))   # on / outside the sphere offset
    seam = np.stack([x_seam, rho_seam, phi_seam], 1)
    out = dict(sg=sg, seam=seam, nodes_u=nu, s_u=su, cyl_u=cu, nodes_l=nl, s_l=sl, cyl_l=cl_, x_u=U[:, 0], rho_u=U[:, 1], phi_u=U[:, 2], x_l=Lw[:, 0], rho_l=Lw[:, 1], phi_l=Lw[:, 2],
               rho_seam=rho_seam, phi_seam=phi_seam, x_seam=x_seam, lengths=(Lu, Ll))
    for name, M in (("u", U), ("l", Lw)):
        d = seam - M
        sm = np.stack([_smooth_pinned(d[:, k], step, sig_s) for k in range(3)], 1)
        out["d_" + name] = d
        out["d_s_" + name] = sm
        out["theta_" + name] = d[:, 2]                             # exact rotation of the margin about the eye axis (for reports)
        out["theta_s_" + name] = sm[:, 2]
        out["drho_" + name] = d[:, 1]
        out["dx_" + name] = d[:, 0]
    return out


def margin_parameter(pts, nodes_xyz, s_nodes, rel_width=None, rules=RULES):
    """Arc-length parameter s of every point with respect to a margin chain.  A point ON the chain gets its exact s (kernel width 0); a point at
    distance d from it gets the average of the projection parameters of all segments weighted by exp(-((d_i - d_min) / (rel_width * d_min))^2), which
    is continuous across the medial axis of a concave notch (a nearest-point parameter jumps there and would shear neighbouring triangles)."""
    rel_width = rules["margin_kernel_width"] if rel_width is None else rel_width
    pts = np.asarray(pts, float)
    a, b = nodes_xyz[:-1], nodes_xyz[1:]
    d = b - a
    L2 = np.maximum((d * d).sum(1), 1e-30)
    out = np.empty(len(pts))
    for i0 in range(0, len(pts), 2000):
        p = pts[i0:i0 + 2000]
        w = np.clip(((p[:, None, :] - a[None]) * d[None]).sum(2) / L2[None], 0.0, 1.0)
        dist = np.linalg.norm(p[:, None, :] - (a[None] + w[..., None] * d[None]), axis=2)
        sp = s_nodes[:-1][None] + w * (s_nodes[1:] - s_nodes[:-1])[None]
        dmin = dist.min(1)
        h = rel_width * dmin + 1e-9
        wg = np.exp(-(((dist - dmin[:, None]) / h[:, None]) ** 2))
        out[i0:i0 + 2000] = (wg * sp).sum(1) / wg.sum(1)
    return out


def margin_displacements(cols, pts, upper, c, E, rules=RULES):
    """Exact and smooth cylindrical displacement (x, rho, phi about the axis through c along a) of vertices ON a margin chain: exact = seam(s) -
    margin(s) at the vertex's arc-length parameter s (so the vertex lands exactly on the closed seam), smooth = the smoothed table at s."""
    pts = np.asarray(pts, float)
    d_exact = np.zeros((len(pts), 3))
    d_smooth = np.zeros((len(pts), 3))
    for sel, k in ((upper, "u"), (~np.asarray(upper, bool), "l")):
        if not np.any(sel):
            continue
        s = margin_parameter(pts[sel], cols["nodes_" + k], cols["s_" + k], rules=rules)
        for j in range(3):
            d_exact[sel, j] = np.interp(s, cols["sg"], cols["seam"][:, j]) - np.interp(s, cols["s_" + k], cols["cyl_" + k][:, j])
            d_smooth[sel, j] = np.interp(s, cols["sg"], cols["d_s_" + k][:, j])
    tiny = np.linalg.norm(d_exact, axis=1) < 1e-9                    # a vertex that does not move (the canthi) is left bit-exact
    d_exact[tiny] = 0.0
    d_smooth[tiny] = 0.0
    return d_exact, d_smooth


def cotan_weights(P, tris):
    """Symmetric sparse matrix of non-negative cotangent edge weights of a triangle mesh (negative cotangents clamped to zero)."""
    import scipy.sparse as sp
    P = np.asarray(P, float)
    tris = np.asarray(tris, np.int64)
    rows, cols_, vals = [], [], []
    for i in range(3):
        a, b, c = tris[:, i], tris[:, (i + 1) % 3], tris[:, (i + 2) % 3]
        u, v = P[a] - P[c], P[b] - P[c]
        cr = np.linalg.norm(np.cross(u, v), axis=1)
        cot = (u * v).sum(1) / np.maximum(cr, 1e-30)                  # cotangent of the angle at c, opposite the edge a-b
        w = 0.5 * np.clip(cot, 0.0, 50.0)
        rows += [a, b]
        cols_ += [b, a]
        vals += [w, w]
    n = len(P)
    W = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols_))), shape=(n, n)).tocsr()
    return W


def harmonic_extension(P, tris, free, d_fixed, stiff_mask=None, stiffness=1.0):
    """Displacement field on the vertices `free` (bool mask) that is harmonic on the mesh (cotangent weights) with the values `d_fixed` (n,3) at every
    other vertex.  Edges whose two vertices are both in `stiff_mask` are `stiffness` times stiffer (the band moves nearly as one piece).  Returns (n,3)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    W = cotan_weights(P, tris)
    if stiff_mask is not None and stiffness != 1.0:
        sm = sp.diags(np.where(stiff_mask, stiffness - 1.0, 0.0)) @ W @ sp.diags(np.where(stiff_mask, 1.0, 0.0))
        W = W + sm
    n = len(P)
    fi = np.flatnonzero(free)
    oi = np.flatnonzero(~np.asarray(free))
    deg = np.asarray(W.sum(1)).ravel()
    L = sp.diags(deg) - W
    Lff = L[fi][:, fi].tocsc() + sp.identity(len(fi), format="csc") * 1e-12 * max(float(deg.mean()), 1.0)
    rhs = W[fi][:, oi] @ d_fixed[oi]
    out = np.array(d_fixed, float)
    out[fi] = spsolve(Lff, rhs).reshape(len(fi), -1)
    return out


def pose_displaced(P, E, c, R, d_cyl, t, rules=RULES):
    """Positions at blink fraction t of vertices with cylindrical displacement d_cyl (x, rho, phi) about the axis through c along a: the vertex adds
    t * d_cyl to its cylindrical coordinates, and keeps at least the lid clearance from the eyeball (a vertex that started outside the sphere
    offset never ends inside it).  Vertices with an all-zero displacement are returned untouched (bit-exact)."""
    cl = rules["lid_clearance_target_mm"] / 1000.0
    Pn = np.array(P, float)
    d_cyl = np.asarray(d_cyl, float)
    mv = np.flatnonzero((d_cyl != 0).any(1))
    if t <= 0 or not len(mv):
        return Pn
    rel = (Pn[mv] - c) @ E.T
    x, rho, phi = rel[:, 0], np.hypot(rel[:, 1], rel[:, 2]), np.arctan2(rel[:, 1], rel[:, 2])
    o_x, o_rho, o_phi = x + t * d_cyl[mv, 0], rho + t * d_cyl[mv, 1], phi + t * d_cyl[mv, 2]
    floor0 = np.sqrt(np.maximum((R + cl) ** 2 - x ** 2, 0.0))
    floor = np.sqrt(np.maximum((R + cl) ** 2 - o_x ** 2, 0.0))
    lim = (o_rho < floor) & (rho >= floor0 - 1e-12)
    o_rho[lim] = floor[lim]
    q = np.stack([o_x, o_rho * np.sin(o_phi), o_rho * np.cos(o_phi)], 1)
    Pn[mv] = c + q @ E
    return Pn


# ---------------------------------------------------------------- weights

def vertex_weights(xy, region, upper_chain, lower_chain, eyebrow_polys, gamma_xy, rules=RULES, m_per_unit=1.0):
    """Lid weights (w_u, w_l) of exterior vertices from their chart xy (metres).

    w_u = 1 inside the moving-lid region Q (the black band + its margin sliver), ramping to 0 over `transition_ring` in the skin and forced to 0
    inside the eyebrow keep-out (eyebrow polygon dilated by eyebrow_clear); w_l = 1 on the lower lid margin ramping to 0 over `lower_ring`.
    A vertex belongs to the upper lid when it is inside Q or nearer the upper chain than the lower chain."""
    n = len(xy)
    dQ, _, _ = _dist_to_polyline(xy, region, closed=True)
    inQ = TP.point_in_polygon(xy, region) | (dQ <= rules["band_snap_mm"] / 1000.0 * m_per_unit)   # vertices ON the cut path, and within one opening-loop spacing of it, belong to the region
    dQ = np.where(inQ, 0.0, dQ)
    du, _, _ = _dist_to_polyline(xy, upper_chain)
    dl, _, _ = _dist_to_polyline(xy, lower_chain)
    x = xy[:, 0]
    y_up = np.interp(x, upper_chain[np.argsort(upper_chain[:, 0]), 0], upper_chain[np.argsort(upper_chain[:, 0]), 1])
    y_lo = np.interp(x, lower_chain[np.argsort(lower_chain[:, 0]), 0], lower_chain[np.argsort(lower_chain[:, 0]), 1])
    upper_role = xy[:, 1] > 0.5 * (y_up + y_lo)          # above the centre line between the margins: upper lid; below: lower lid (a painted wing hanging below the lower margin moves with the lower lid)
    T = rules["transition_ring_mm"] / 1000.0 * m_per_unit
    Tl = rules["lower_ring_mm"] / 1000.0 * m_per_unit
    clear = rules["eyebrow_clear_mm"] / 1000.0 * m_per_unit
    de = np.full(n, 1e9)
    for poly in eyebrow_polys:
        d, _, _ = _dist_to_polyline(xy, poly, closed=True)
        din = TP.point_in_polygon(xy, poly)
        de = np.minimum(de, np.where(din, 0.0, d))
    de_eff = np.maximum(de - clear, 0.0)
    ramp = 1.0 - smoothstep(dQ / T)
    frac = np.where(dQ + de_eff > 0, de_eff / np.maximum(dQ + de_eff, 1e-30), 1.0)
    w_u = np.where(inQ, 1.0, ramp * smoothstep(frac))
    w_u = np.where(de_eff <= 0, 0.0, w_u)
    w_u = np.where(inQ & (de > 0), 1.0, w_u) * upper_role
    ramp_l = 1.0 - smoothstep(dl / Tl)
    w_l = np.where(upper_role, 0.0, np.where(inQ, 1.0, ramp_l))
    # margin conformity: the margin-conforming correction fades across the FULL thickness of the lid at that column (vertically, in the chart), so
    # compressing / stretching it can never exceed the thickness: t = distance above the margin / (distance above the margin + distance below the
    # band's top boundary Gamma); m = 1 on the margin, 0 on the top boundary and beyond
    gamma = gamma_xy
    h_dn = np.maximum(xy[:, 1] - y_up, 0.0)
    h_up = np.full(len(xy), np.inf)
    for k in range(len(gamma) - 1):
        a, b = gamma[k], gamma[k + 1]
        if abs(b[0] - a[0]) < 1e-12:
            continue
        lo_x, hi_x = min(a[0], b[0]), max(a[0], b[0])
        sel = (x >= lo_x) & (x <= hi_x)
        if not sel.any():
            continue
        yy = a[1] + (b[1] - a[1]) * (x[sel] - a[0]) / (b[0] - a[0])
        h = yy - xy[sel, 1]
        cand = np.where(h > 0, h, np.inf)
        h_up[sel] = np.minimum(h_up[sel], cand)
    t_band = np.where(np.isfinite(h_up), h_dn / np.maximum(h_dn + h_up, 1e-12), 1.0)
    m_u = np.where(inQ & upper_role, 1.0 - smoothstep(t_band), 0.0)
    m_l = np.where(upper_role, 0.0, np.where(inQ, 1.0 - smoothstep(np.minimum(np.maximum(y_lo - xy[:, 1], 0.0) / Tl, 1.0)), 1.0 - smoothstep(dl / Tl)))
    return dict(w_u=w_u, w_l=w_l, m_u=m_u, m_l=m_l, in_band_region=inQ, d_band=dQ, d_eyebrow=de, upper_role=upper_role)


# ---------------------------------------------------------------- socket

def smooth_ring_directions(d, E, rules, sigma=4.0):
    """Directions (unit, world) of the shell ring: the loop vertices' directions seen from the eyeball centre, smoothed along the loop so the ring is
    a simple star-shaped curve around the front pole (the raw directions can fold where the lid rim has a steep notch)."""
    from scipy.ndimage import gaussian_filter1d
    q = d @ E.T
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    theta = np.arccos(np.clip(q[:, 2], -1, 1))
    psi = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
    sgn = 1.0 if (psi[-1] - psi[0]) >= 0 else -1.0
    inc = np.diff(np.concatenate([psi, [psi[0] + sgn * 2 * np.pi]])) * sgn
    inc = gaussian_filter1d(np.maximum(inc, 1e-4), sigma, mode="wrap")
    inc *= 2 * np.pi / inc.sum()
    psi_s = psi[0] + sgn * np.concatenate([[0.0], np.cumsum(inc)[:-1]])
    th_s = np.minimum(gaussian_filter1d(theta, sigma, mode="wrap") + np.radians(rules["socket_extra_angle_deg"]), np.radians(110.0))
    loc = np.stack([np.sin(th_s) * np.cos(psi_s), np.sin(th_s) * np.sin(psi_s), np.cos(th_s)], 1)
    return loc @ E


def build_collar(loop_xyz, loop_normals, o, E, c, R, rules=RULES):
    """Rings of the collar from the opening loop (ring 0, exact copies) to the shell sphere (last ring).  Each loop vertex follows a cubic Hermite
    curve that starts TANGENT to the exterior surface (continuing into the opening) and arrives TANGENT to the shell sphere, staying outside it."""
    Rs = R + rules["socket_gap_mm"] / 1000.0
    nr = rules["collar_rings"]
    Vk = np.asarray(loop_xyz, float)
    dirs_in = Vk - c
    S = c + Rs * smooth_ring_directions(dirs_in, E, rules)
    # start tangent: PERPENDICULAR to the loop, in the exterior tangent plane, pointing into the opening (the exterior surface continued into the hole)
    Tk = np.roll(Vk, -1, axis=0) - np.roll(Vk, 1, axis=0)
    Tk /= np.maximum(np.linalg.norm(Tk, axis=1, keepdims=True), 1e-30)
    t0 = np.cross(loop_normals, Tk)
    t0 /= np.maximum(np.linalg.norm(t0, axis=1, keepdims=True), 1e-30)
    flip = ((o - Vk) * t0).sum(1) < 0
    t0[flip] *= -1.0
    n = E[2]
    radial = (S - c) / Rs
    back = -n[None, :] - ((-n[None, :] * radial).sum(1, keepdims=True)) * radial
    back /= np.maximum(np.linalg.norm(back, axis=1, keepdims=True), 1e-30)
    L = np.linalg.norm(S - Vk, axis=1, keepdims=True)
    rings = []
    for r in range(nr + 1):
        s = r / nr
        h00, h10, h01, h11 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s, -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
        p = h00 * Vk + h10 * (rules["collar_start_tangent"] * L) * t0 + h01 * S + h11 * (rules["collar_end_tangent"] * L) * back
        rel = p - c
        dd = np.linalg.norm(rel, axis=1, keepdims=True)
        floor = Rs + 1e-4 * (r < nr)
        p = np.where(dd < floor, c + rel / np.maximum(dd, 1e-30) * floor, p)
        rings.append(p)
    rings[0] = Vk.copy()
    rings[-1] = S.copy()
    return np.array(rings), S, Rs


def collar_triangles(nrings, nloop, base, forward):
    """Quads between consecutive rings as triangles; ring r vertex k has index base + r*nloop + k.  `forward`: True when the collar triangles
    traverse each opening edge k -> k+1 (the exterior triangles traverse it k+1 -> k)."""
    tris = []
    for r in range(nrings - 1):
        for k in range(nloop):
            k2 = (k + 1) % nloop
            a, b = base + r * nloop + k, base + r * nloop + k2
            c, d = base + (r + 1) * nloop + k2, base + (r + 1) * nloop + k
            if forward:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, c, b), (a, d, c)]
    return np.array(tris, np.int64)


def build_back_shell(S_ring, c, E, Rs, spacing_m):
    """Back cap of the shell sphere bounded by the ring `S_ring` (stereographic projection from the front pole).  Returns (positions, triangles,
    ring_index): positions[:nring] are the ring vertices (positions[i] = S_ring[ring_index[i]]); triangle normals face the sphere centre."""
    d = (S_ring - c) @ E.T / Rs
    X = d[:, 0] / (1 - d[:, 2])
    Y = d[:, 1] / (1 - d[:, 2])
    ring2 = np.stack([X, Y], 1)
    area = 0.5 * np.sum(ring2[:, 0] * np.roll(ring2[:, 1], -1) - np.roll(ring2[:, 0], -1) * ring2[:, 1])
    order = np.arange(len(S_ring))[::-1] if area < 0 else np.arange(len(S_ring))
    ring_ccw = ring2[order]
    npts = int(4 * math.pi * Rs ** 2 / (0.866 * spacing_m ** 2))
    f = fibonacci_sphere(npts)
    f = f[f[:, 2] < d[:, 2].min() - 1e-6]
    XY = f[:, :2] / (1 - f[:, 2:3])
    XY = XY[TP.point_in_polygon(XY, ring_ccw)]
    if len(XY):
        XY = XY[TP._dist_to_ring(XY, ring_ccw) > 0.02]
    tri = TP.triangulate_polygon(ring_ccw, XY, min_ring_gap=1e-7)
    pts2 = np.vstack([ring_ccw, XY])
    r2 = (pts2 ** 2).sum(1)
    dirs = np.stack([2 * pts2[:, 0] / (1 + r2), 2 * pts2[:, 1] / (1 + r2), (r2 - 1) / (r2 + 1)], 1)
    pos = c + Rs * (dirs @ E)
    pos[:len(S_ring)] = S_ring[order]
    # refine until every edge is short enough that the chord sag stays below the socket gap (midpoints are put back ON the shell sphere)
    from factory.dcc.relay_eye_shell import split_round

    def to_sphere(newp):
        r = newp - c
        return c + r / np.linalg.norm(r, axis=1, keepdims=True) * Rs
    max_edge = 3.0e-3
    fam = np.arange(len(tri))
    P_, N_, U_ = pos.copy(), np.zeros_like(pos), np.zeros((len(pos), 2))
    for _ in range(8):
        q = P_[tri]
        longest = np.max([np.linalg.norm(q[:, k] - q[:, (k + 1) % 3], axis=1) for k in range(3)], axis=0)
        red = np.flatnonzero(longest > max_edge)
        if not len(red):
            break
        P_, N_, U_, tri, fam = split_round(P_, N_, U_, tri, fam, red, snap_fn=to_sphere)
    pos = P_
    q = pos[tri]
    nrm = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    away = ((c - q.mean(1)) * nrm).sum(1) < 0
    tri = np.where(away[:, None], tri[:, [0, 2, 1]], tri)
    return pos, tri, order


# ---------------------------------------------------------------- eyeball texture

def eye_texture_panel(world, o_t, E_t, opening_xy_t, half_m=0.040, res_m=1.0e-4):
    """The ORIGINAL painted eye seen along the eye's forward axis (source frame), as a texture panel (rows top-down).  Texels inside the opening
    polygon keep the original colours; every other texel takes the nearest colour from inside the polygon (what an eye-look rotation reveals).
    Returns (panel uint8 (n,n,3), inside mask (n,n) in panel row order, chart)."""
    import cv2
    from scipy import ndimage as ndi
    from factory.dcc import relay_eye_boundary as EB
    sc = world["scale"]
    o_s = (world["M"] @ np.append(o_t, 1.0))[:3]
    B_s = E_t @ world["R"].T
    src = world["src"]
    ch = EB.render_chart(src["positions"].astype(float), src["indices"], src["uv"].astype(float), world["src_img"], o_s, B_s, half_m, res_m)
    n = ch["n"]
    pts = (opening_xy_t * sc + half_m) / res_m - 0.5
    img = np.zeros((n, n), np.uint8)
    cv2.fillPoly(img, [np.round(pts * 16).astype(np.int32)], 1, shift=4)
    inside = img.astype(bool) & ch["valid"]
    clean = ndi.binary_erosion(inside, iterations=int(RULES["panel_fill_erosion_px"])) if RULES["panel_fill_erosion_px"] else inside
    _, (ri, ci) = ndi.distance_transform_edt(~(clean if clean.any() else inside), return_indices=True)
    ri_in, ci_in = ndi.distance_transform_edt(~inside, return_indices=True)[1]
    ri, ci = np.where(inside, ri_in, ri), np.where(inside, ci_in, ci)                     # texels inside the opening keep their own colour
    rgb = ch["rgb"][ri, ci]
    panel = np.clip(rgb, 0, 255).astype(np.uint8)[::-1]
    return panel, inside[::-1], ch


# ---------------------------------------------------------------- orthographic raster (evidence, void rays, fidelity)

def view_frame(direction, up_hint):
    """Orthonormal (right, up, toward-viewer) for a view whose viewer sits at +direction looking at -direction."""
    z = np.asarray(direction, float)
    z = z / np.linalg.norm(z)
    x = np.cross(up_hint, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def raster_front(V, tris, half, res, centre_xy=(0.0, 0.0), tri_filter=None):
    """Exact per-pixel front-most triangle of an orthographic view.  V: (nv,3) in VIEW coordinates (x right, y up, z toward the viewer).
    Returns fid (n,n) (-1 empty; row 0 = top), z (n,n), bary (n,n,3)."""
    import cv2
    n = int(round(2 * half / res))
    fid = np.full((n, n), -1, np.int64)
    zb = np.full((n, n), -1e9)
    bary = np.zeros((n, n, 3))
    q = V[tris]
    cx, cy = centre_xy
    lo = np.minimum.reduce([q[:, 0, :2], q[:, 1, :2], q[:, 2, :2]])
    hi = np.maximum.reduce([q[:, 0, :2], q[:, 1, :2], q[:, 2, :2]])
    sel = np.flatnonzero((hi[:, 0] > cx - half) & (lo[:, 0] < cx + half) & (hi[:, 1] > cy - half) & (lo[:, 1] < cy + half))
    if tri_filter is not None:
        sel = sel[tri_filter[sel]]
    for t in sel:
        a, b, c = q[t]
        d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(d) < 1e-30:
            continue
        xs = np.array([a[0], b[0], c[0]])
        ys = np.array([a[1], b[1], c[1]])
        i0 = max(int(np.floor((xs.min() - (cx - half)) / res - 0.5)), 0)
        i1 = min(int(np.ceil((xs.max() - (cx - half)) / res - 0.5)) + 1, n)
        j0 = max(int(np.floor(((cy + half) - ys.max()) / res - 0.5)), 0)
        j1 = min(int(np.ceil(((cy + half) - ys.min()) / res - 0.5)) + 1, n)
        if i1 <= i0 or j1 <= j0:
            continue
        ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1))
        ii, jj = ii.ravel(), jj.ravel()
        X = cx - half + (ii + 0.5) * res
        Y = cy + half - (jj + 0.5) * res
        w1 = ((X - a[0]) * (c[1] - a[1]) - (Y - a[1]) * (c[0] - a[0])) / d
        w2 = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) / d
        w0 = 1 - w1 - w2
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        z = w0 * a[2] + w1 * b[2] + w2 * c[2]
        upd = inside & (z > zb[jj, ii])
        zb[jj[upd], ii[upd]] = z[upd]
        fid[jj[upd], ii[upd]] = t
        bary[jj[upd], ii[upd]] = np.stack([w0[upd], w1[upd], w2[upd]], 1)
    return fid, zb, bary


def foot_sigma(xy, chain_xy, chain_sigma):
    """Margin parameter (normalised 3-D arc length) of the nearest point of an (x-sorted) chain polyline for every vertex xy."""
    a = chain_xy[:-1]
    b = chain_xy[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-30)
    out = np.zeros(len(xy))
    for i0 in range(0, len(xy), 2000):
        p = xy[i0:i0 + 2000]
        t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(-1) / L2[None], 0, 1)
        c = a[None] + t[..., None] * ab[None]
        d = ((p[:, None, :] - c) ** 2).sum(-1)
        k = d.argmin(1)
        tt = t[np.arange(len(p)), k]
        out[i0:i0 + 2000] = chain_sigma[k] * (1 - tt) + chain_sigma[k + 1] * tt
    return out


# ---------------------------------------------------------------- rim colour (closed eye must not show painted eyeball colour)

def _acceptable_rim(rgb, upper):
    rgb = np.asarray(rgb, float)
    if upper:
        return rgb.max(1) <= 85.0                                   # the black eyeliner band
    warm = (rgb[:, 0] - rgb[:, 2] >= 18.0) & (rgb.min(1) <= 200.0)
    return warm | (rgb.max(1) < 85.0)                                  # warm skin or a dark outline: never iris blue, sclera white or neutral grey


def rim_recolour(S, recs, atlas, rules=RULES):
    """Closing the eye lays the margin strip of the lid on top of the other lid: any painted EYEBALL colour (iris blue, sclera white) that the original paints on the lid skin right
    at the aperture edge then shows as a sliver on the closed eye.  Patch vertices within rim_zone_mm of a margin whose colour is not the lid's own (black band for the upper
    lid, skin / dark outline for the lower lid) take the colour of the nearest acceptable point further into the lid (the patch uv is linear in the eye-frame xy).
    Only the uv of those vertices changes.  Returns {side: count}."""
    H, W = atlas.shape[:2]

    def sample(uv):
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
        y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
        return atlas[y, x].astype(float)
    done = {}
    for side in SIDES:
        r = recs[side]
        near = (S.owner == 1) & (S.side == r["side_index"]) & (np.linalg.norm(S.P - r["o"], axis=1) < 0.05)
        idx = np.flatnonzero(near)
        xy = ((S.P[idx] - r["o"]) @ r["E"].T)[:, :2]
        A_ = np.c_[xy * 1e3, np.ones(len(xy))]
        cu = np.linalg.lstsq(A_, S.UV[idx, 0], rcond=None)[0]
        cv = np.linalg.lstsq(A_, S.UV[idx, 1], rcond=None)[0]
        du = _dist_to_polyline(xy, r["upper_chain_xy"])[0]
        dl = _dist_to_polyline(xy, r["lower_chain_xy"])[0]
        zone = rules["rim_zone_mm"] / 1000.0
        step = rules["rim_search_step_mm"]
        nmax = int(round(rules["rim_search_max_mm"] / step))
        count = 0
        for upper in (True, False):
            sel = (S.w_u[idx] > 0) & (du <= zone) if upper else (dl <= zone) & ~(S.w_u[idx] > 0)       # lower: also the painted tail beyond the canthus (no lid weight there)
            ids = idx[sel]
            if not len(ids):
                continue
            uv0 = S.UV[ids].copy()
            ok = _acceptable_rim(sample(uv0), upper)
            sign = 1.0 if upper else -1.0                            # +y (towards the brow) for the upper lid, -y for the lower lid
            todo = np.flatnonzero(~ok)
            new = uv0.copy()
            for k in range(1, nmax + 1):
                if not len(todo):
                    break
                cand = uv0[todo] + np.array([cu[1], cv[1]]) * (sign * k * step)
                good = _acceptable_rim(sample(cand), upper)
                new[todo[good]] = cand[good]
                todo = todo[~good]
            changed = np.flatnonzero((new != uv0).any(1))
            S.UV[ids[changed]] = new[changed]
            count += int(len(changed))
        done[side] = count
    return done


# ---------------------------------------------------------------- authored aperture (smooth, rounded canthi)

def _circle_radius(xy):
    """Least-squares circle through 2-D points; returns the radius (inf for collinear points)."""
    xy = np.asarray(xy, float)
    if len(xy) < 4:
        return float("inf")
    A_ = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(A_, (xy ** 2).sum(1), rcond=None)[0]
    r2 = sol[2] + sol[0] ** 2 + sol[1] ** 2
    return float(np.sqrt(r2)) if r2 > 0 else float("inf")


def canthus_radii(loop_xy, window):
    """Radius of curvature (m) of the closed aperture polyline at its two ends (min / max chart x), from the vertices within `window` of each tip."""
    out = []
    for tip in (loop_xy[np.argmin(loop_xy[:, 0])], loop_xy[np.argmax(loop_xy[:, 0])]):
        near = loop_xy[np.hypot(loop_xy[:, 0] - tip[0], loop_xy[:, 1] - tip[1]) <= window]
        out.append(_circle_radius(near))
    return out


def smooth_aperture(P, UV, loop, o, E, tris, patch_mask, rules=None):
    """Author a SMOOTH aperture with rounded canthi from the angular opening loop: Taubin (lambda | mu) smoothing of the closed loop, iterated until the radius of curvature at
    BOTH canthi reaches 10 % of the aperture height (derived from the loop itself), no vertex moved by more than max_move_m.  The exterior within ring_m of the loop follows
    the displacement by the harmonic extension on the mesh (zero beyond the ring); the patch uv follows the chart.  Mutates P and UV; returns
    dict(delta (n,3) per vertex, chart_delta_fn, iterations, canthus_radius_before_m, canthus_radius_after_m, target_m)."""
    R_ = RULES if rules is None else rules
    ring_m = R_["aperture_ring_mm"] / 1000.0
    max_move_m = R_["aperture_max_move_mm"] / 1000.0
    max_iter = int(R_["aperture_max_iterations"])
    win = R_["canthus_window_mm"] / 1000.0
    tip_ex = R_["aperture_tip_exclusion_mm"] / 1000.0
    tip_rp = R_["aperture_tip_ramp_mm"] / 1000.0
    tip_fl = R_["aperture_tip_flow_radius_mm"] / 1000.0
    loop = np.asarray(loop, np.int64)
    n_l = len(loop)
    L0 = P[loop].copy()
    xy0 = ((L0 - o) @ E.T)[:, :2]
    height = float(np.ptp(xy0[:, 1]))
    target = R_["aperture_round_fraction"] * height
    before = canthus_radii(xy0, win)
    Lp = L0.copy()
    lam, mu = R_["aperture_taubin_lambda"], R_["aperture_taubin_mu"]
    # stage 1: Taubin (shrink-free) smoothing of the whole outline, weighted to 0 within 1.5 mm of a canthus tip (the tip region is only touched by stage 2): removes the sawtooth
    # of the vertex-level painting contour and the notch / tongue of the opening
    xy_c = ((L0 - o) @ E.T)[:, :2]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([L0, L0[:1]]), axis=0), axis=1))])[:-1]
    total = float(arc[-1] + np.linalg.norm(L0[0] - L0[-1]))
    tips = (int(np.argmin(xy_c[:, 0])), int(np.argmax(xy_c[:, 0])))
    d_tip = np.full(n_l, np.inf)
    for tip in tips:
        d_arc = np.abs(arc - arc[tip])
        d_tip = np.minimum(d_tip, np.minimum(d_arc, total - d_arc))
    w1 = np.clip((d_tip - tip_ex) / tip_rp, 0.0, 1.0)
    # stage -1: the painted aperture carries a tall horn above the outer canthus and a dip beside it that are artefacts of the painted outline, not of the eye.  Each margin is
    # smoothed as a GRAPH y(x) over the eye axis (Nadaraya-Watson Gaussian in x, sigma per margin) with a smooth taper to zero within aperture_graph_tip_mm of the canthus tips: the
    # almond is kept, the tips stay put, narrow protrusions are flattened.
    gs_u, gs_l, g_tip = R_["aperture_graph_sigma_upper_mm"], R_["aperture_graph_sigma_lower_mm"], R_["aperture_graph_tip_mm"]
    if gs_u > 0 or gs_l > 0:
        mm = xy_c * 1e3
        ia, ib = tips
        arc1 = [(ia + k) % n_l for k in range((ib - ia) % n_l + 1)]
        arc2 = [(ia - k) % n_l for k in range((ia - ib) % n_l + 1)]
        up_a, lo_a = (arc1, arc2) if mm[arc1, 1].mean() > mm[arc2, 1].mean() else (arc2, arc1)
        dy = np.zeros(n_l)
        for arc_i, sg in ((up_a, gs_u), (lo_a, gs_l)):
            if sg <= 0:
                continue
            xs_, ys_ = mm[arc_i, 0], mm[arc_i, 1]
            wt = _smoothstep(np.minimum(xs_ - xs_.min(), xs_.max() - xs_), 0.0, g_tip)
            Kg = np.exp(-0.5 * ((xs_[:, None] - xs_[None, :]) / sg) ** 2)
            ysm = (Kg * ys_[None, :]).sum(1) / Kg.sum(1)
            dy[arc_i] = wt * (ysm - ys_) / 1e3
        Lp = Lp + dy[:, None] * E[1][None, :]
    # stage 0: Gaussian low-pass of the outline along its arc length (the painted contour of the eye is lumpy at a scale of millimetres; a clean aperture is a smooth arc),
    # weight 0 at the canthus tips so their shape is left to stage 2
    sig = R_["aperture_lowpass_sigma_mm"] / 1000.0
    if sig > 0:
        w0 = np.clip(d_tip / (R_["aperture_lowpass_tip_mm"] / 1000.0), 0.0, 1.0)
        ds = np.abs(arc[:, None] - arc[None, :])
        ds = np.minimum(ds, total - ds)
        K = np.exp(-0.5 * (ds / sig) ** 2)
        K /= K.sum(1, keepdims=True)
        for _ in range(int(R_["aperture_lowpass_passes"])):
            Lp = Lp + w0[:, None] * (K @ Lp - Lp)
    for _ in range(int(R_["aperture_taubin_iterations"])):
        for k_ in (lam, mu):
            Lp = Lp + k_ * w1[:, None] * (0.5 * (np.roll(Lp, 1, 0) + np.roll(Lp, -1, 0)) - Lp)
    # stage 2: curvature flow with a weight that is 1 at each canthus tip and falls to 0 at 3 mm along the outline: a sharp tip needs the shrinking flow to round
    xy_c = ((L0 - o) @ E.T)[:, :2]
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(np.vstack([L0, L0[:1]]), axis=0), axis=1))])[:-1]
    total = float(arc[-1] + np.linalg.norm(L0[0] - L0[-1]))
    w_tip = np.zeros(n_l)
    for tip in (int(np.argmin(xy_c[:, 0])), int(np.argmax(xy_c[:, 0]))):
        d_arc = np.abs(arc - arc[tip])
        d_arc = np.minimum(d_arc, total - d_arc)
        w_tip = np.maximum(w_tip, 1.0 - np.clip(d_arc / tip_fl, 0.0, 1.0))
    it = 0
    for it in range(1, max_iter + 1):
        rr = canthus_radii(((Lp - o) @ E.T)[:, :2], win)
        if min(rr) >= target:
            break
        Lp = Lp + R_["aperture_tip_flow_rate"] * w_tip[:, None] * (0.5 * (np.roll(Lp, 1, 0) + np.roll(Lp, -1, 0)) - Lp)
        d = Lp - L0
        nd = np.linalg.norm(d, axis=1)
        if nd.max() > max_move_m:
            Lp = L0 + d * np.minimum(1.0, max_move_m / np.maximum(nd, 1e-30))[:, None]
    after = canthus_radii(((Lp - o) @ E.T)[:, :2], win)
    delta_loop = Lp - L0
    xy_all = ((P - o) @ E.T)[:, :2]
    # distance of every patch vertex to the (original) loop polyline in the chart
    dist = _dist_to_polyline(xy_all, np.vstack([xy0, xy0[:1]]))[0]
    is_loop = np.zeros(len(P), bool)
    is_loop[loop] = True
    free = patch_mask & (dist <= ring_m) & ~is_loop
    fixed = np.zeros((len(P), 3))
    fixed[loop] = delta_loop
    field = harmonic_extension(P, tris, free, fixed)
    delta = np.zeros((len(P), 3))
    delta[free | is_loop] = field[free | is_loop]
    # patch uv is linear in the chart xy: fit it on the patch vertices around the eye and move the uv with the surface
    near = np.flatnonzero(patch_mask & (np.linalg.norm(P - o, axis=1) < 0.05))
    A_ = np.c_[xy_all[near] * 1e3, np.ones(len(near))]
    cu = np.linalg.lstsq(A_, UV[near, 0], rcond=None)[0]
    cv = np.linalg.lstsq(A_, UV[near, 1], rcond=None)[0]
    dxy = ((delta) @ E.T)[:, :2] * 1e3
    mv = np.flatnonzero(np.linalg.norm(delta, axis=1) > 0)
    UV[mv, 0] += dxy[mv, 0] * cu[0] + dxy[mv, 1] * cu[1]
    UV[mv, 1] += dxy[mv, 0] * cv[0] + dxy[mv, 1] * cv[1]
    P += delta

    tri_xy0 = xy_all[tris]                           # chart positions BEFORE the move (xy_all was computed before P += delta)
    tri_cen0 = tri_xy0.mean(1)

    def chart_delta(pts_xy):
        """Chart displacement of arbitrary chart points: exact barycentric interpolation of the vertex displacement in the (pre-move) triangle containing the point (0 outside the mesh)."""
        from scipy.spatial import cKDTree
        tree = cKDTree(tri_cen0)
        out = np.zeros((len(pts_xy), 2))
        _, cand = tree.query(pts_xy, k=min(16, len(tris)))
        for i, p in enumerate(pts_xy):
            for ti in cand[i]:
                a_, b_, c_ = tri_xy0[ti]
                d_ = (b_[0] - a_[0]) * (c_[1] - a_[1]) - (b_[1] - a_[1]) * (c_[0] - a_[0])
                if abs(d_) < 1e-18:
                    continue
                w1 = ((p[0] - a_[0]) * (c_[1] - a_[1]) - (p[1] - a_[1]) * (c_[0] - a_[0])) / d_
                w2 = ((b_[0] - a_[0]) * (p[1] - a_[1]) - (b_[1] - a_[1]) * (p[0] - a_[0])) / d_
                if min(w1, w2, 1 - w1 - w2) >= -1e-7:
                    v = tris[ti]
                    out[i] = (1 - w1 - w2) * dxy[v[0]] + w1 * dxy[v[1]] + w2 * dxy[v[2]]
                    out[i] /= 1e3
                    break
            else:                                                  # a point just outside the mesh (inside the opening): the displacement of the nearest vertex
                j = int(np.argmin(np.linalg.norm(xy_all - p, axis=1)))
                out[i] = dxy[j] / 1e3
        return out
    return dict(delta=delta, chart_delta=chart_delta, iterations=it, canthus_radius_before_m=before, canthus_radius_after_m=after, target_m=target,
                max_loop_move_m=float(np.linalg.norm(delta_loop, axis=1).max()), tip_move_m=float(np.linalg.norm(delta_loop[w_tip > 0], axis=1).max()), loop_vertices=int(n_l))


def band_edge_recolour(S, recs, atlas, run_sides, zone_m=2.4e-3, step_mm=0.25, max_mm=4.0):
    """The eyeliner band becomes a clean lid material (skin + a thin liner at the margin).  The painted soft black / brown edge that the original puts just OUTSIDE the band
    boundary would remain as a dark outline above the new skin lid: patch vertices within zone_m of the band boundary whose painted colour is not the lid's skin colour take the
    colour of the nearest skin texel further up the chart (uv is linear in the chart xy).  The skin colour = median painted colour 1-3 mm outside the boundary (non-dark).
    Returns ({side: count}, {side: skin_rgb})."""
    from factory.dcc import relay_eye_topology as TPL
    H, W = atlas.shape[:2]

    def sample(uv):
        x = np.clip((uv[:, 0] * W).astype(int), 0, W - 1)
        y = np.clip((uv[:, 1] * H).astype(int), 0, H - 1)
        return atlas[y, x].astype(float)
    done, skins = {}, {}
    for side in run_sides:
        r = recs[side]
        near = (S.owner == 1) & (S.side == r["side_index"]) & (np.linalg.norm(S.P - r["o"], axis=1) < 0.05)
        idx = np.flatnonzero(near)
        xy = ((S.P[idx] - r["o"]) @ r["E"].T)[:, :2]
        A_ = np.c_[xy * 1e3, np.ones(len(xy))]
        cu = np.linalg.lstsq(A_, S.UV[idx, 0], rcond=None)[0]
        cv = np.linalg.lstsq(A_, S.UV[idx, 1], rcond=None)[0]
        gam = r["band"]["gamma"]
        dg = _dist_to_polyline(xy, gam)[0]
        inQ = TPL.point_in_polygon(xy, r["band"]["region"])
        out_ring = idx[(~inQ) & (dg >= 1.0e-3) & (dg <= 3.0e-3) & (xy[:, 1] > 0)]
        col_out = sample(S.UV[out_ring])
        col_out = col_out[col_out.max(1) >= 120.0]
        skin = np.median(col_out, axis=0) if len(col_out) else np.array([196.0, 150.0, 130.0])
        skins[side] = skin
        sel = idx[dg <= zone_m]
        uv0 = S.UV[sel].copy()
        bad = np.abs(sample(uv0) - skin[None, :]).max(1) > 38.0
        new = uv0.copy()
        todo = np.flatnonzero(bad)
        for k in range(1, int(max_mm / step_mm) + 1):
            if not len(todo):
                break
            cand = uv0[todo] + np.array([cu[1], cv[1]]) * (k * step_mm)
            good = np.abs(sample(cand) - skin[None, :]).max(1) <= 38.0
            new[todo[good]] = cand[good]
            todo = todo[~good]
        ch = np.flatnonzero((new != uv0).any(1))
        S.UV[sel[ch]] = new[ch]
        done[side] = int(len(ch))
    return done, skins


# ---------------------------------------------------------------- clean lid paint (the painted eye outline is replaced around the authored aperture)

def _smoothstep(x, a, b):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _densify(chain, step):
    out = [chain[0]]
    for a_, b_ in zip(chain[:-1], chain[1:]):
        n = max(int(np.ceil(np.linalg.norm(b_ - a_) / step)), 1)
        for k in range(1, n + 1):
            out.append(a_ + (b_ - a_) * (k / n))
    return np.array(out)


def lid_profile(d, width_mm, ramp_mm):
    """Weight of SKIN (0 = liner pigment, 1 = skin) at distance d (mm) from the margin: pigment up to width_mm, then a smooth ramp of ramp_mm."""
    return _smoothstep(d, width_mm, width_mm + ramp_mm)


def paint_clean_lid(S, recs, atlas, run_sides, rules=None):
    """The atlas of the patch carries the painted eye outline: a lumpy black band, a soft brown outline, grey anti-aliasing.  Around the AUTHORED aperture the atlas is repainted in
    its own chart (the patch uv is linear in the eye-frame xy): a thin even liner hugging the margin (width tapering from liner_upper_mm at the middle of the upper margin to
    liner_lower_mm at the canthi and on the lower margin), a smooth ramp to the lid skin, flat skin out to lid_zone_mm and a feather of lid_feather_mm back to the painted original.
    The skin colour is the median painted colour in a ring skin_sample_from_mm .. skin_sample_to_mm beyond the feather (dark painted brows excluded).  Only atlas texels change; no
    vertex, no uv.  Returns (new_atlas uint8, {side: info})."""
    from scipy.spatial import cKDTree
    R_ = RULES if rules is None else rules
    H, W = atlas.shape[:2]
    out = atlas.astype(float).copy()
    info = {}
    zone, feather = R_["lid_zone_mm"], R_["lid_feather_mm"]
    liner = np.asarray(R_["liner_rgb"], float)
    for side in run_sides:
        r = recs[side]
        near = (S.owner == 1) & (S.side == r["side_index"]) & (np.linalg.norm(S.P - r["o"], axis=1) < 0.05)
        idx = np.flatnonzero(near)
        xy = ((S.P[idx] - r["o"]) @ r["E"].T)[:, :2] * 1e3
        A_ = np.c_[xy, np.ones(len(xy))]
        cu = np.linalg.lstsq(A_, S.UV[idx, 0], rcond=None)[0]
        cv = np.linalg.lstsq(A_, S.UV[idx, 1], rcond=None)[0]
        M = np.array([[cu[0], cu[1]], [cv[0], cv[1]]])
        Minv = np.linalg.inv(M)
        up_c = np.asarray(r["upper_chain_xy"], float) * 1e3
        lo_c = np.asarray(r["lower_chain_xy"], float) * 1e3
        reach = zone + feather + R_["skin_sample_to_mm"] + R_["lid_window_margin_mm"]
        allc = np.vstack([up_c, lo_c])
        corners = np.array([[allc[:, 0].min() - reach, allc[:, 1].min() - reach], [allc[:, 0].max() + reach, allc[:, 1].min() - reach],
                            [allc[:, 0].min() - reach, allc[:, 1].max() + reach], [allc[:, 0].max() + reach, allc[:, 1].max() + reach]])
        uvc = corners @ M.T + np.array([cu[2], cv[2]])
        x0, x1 = int(np.floor(uvc[:, 0].min() * W)), int(np.ceil(uvc[:, 0].max() * W))
        y0, y1 = int(np.floor(uvc[:, 1].min() * H)), int(np.ceil(uvc[:, 1].max() * H))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        uvp = np.stack([(gx + 0.5) / W, (gy + 0.5) / H], -1).reshape(-1, 2)
        pxy = (uvp - np.array([cu[2], cv[2]])) @ Minv.T
        step = R_["lid_densify_mm"]
        dense_up, dense_lo = _densify(up_c, step), _densify(lo_c, step)
        # liner width / ramp per margin point: the upper margin tapers from the full width at its middle to the lower width at the canthi (arc position t, sin profile)
        tu = np.linspace(0.0, 1.0, len(dense_up))
        # use true arc length for t
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense_up, axis=0), axis=1))]
        tu = seg / seg[-1]
        shape = np.sin(np.pi * tu) ** R_["liner_taper_power"]
        w_up = R_["liner_lower_mm"] + (R_["liner_upper_mm"] - R_["liner_lower_mm"]) * shape
        r_up = R_["liner_lower_ramp_mm"] + (R_["liner_upper_ramp_mm"] - R_["liner_lower_ramp_mm"]) * shape
        w_lo = np.full(len(dense_lo), R_["liner_lower_mm"])
        r_lo = np.full(len(dense_lo), R_["liner_lower_ramp_mm"])
        pts = np.vstack([dense_up, dense_lo])
        wid = np.concatenate([w_up, w_lo])
        ramp = np.concatenate([r_up, r_lo])
        d, k = cKDTree(pts).query(pxy)
        orig = out[y0:y1, x0:x1].reshape(-1, 3)
        # skin colour: median painted colour in the ring beyond the feather
        ring = (d >= zone + feather + R_["skin_sample_from_mm"]) & (d <= zone + feather + R_["skin_sample_to_mm"]) & (orig.max(1) >= R_["skin_sample_min_channel"])
        skin = np.median(orig[ring], axis=0) if ring.sum() >= R_["skin_min_ring_pixels"] else np.asarray(R_["skin_fallback_rgb"], float)
        s_skin = _smoothstep(d, wid[k], wid[k] + ramp[k])
        clean = liner[None, :] * (1 - s_skin[:, None]) + skin[None, :] * s_skin[:, None]
        wz = 1.0 - _smoothstep(d, zone, zone + feather)
        new = orig * (1 - wz[:, None]) + clean * wz[:, None]
        out[y0:y1, x0:x1] = new.reshape(y1 - y0, x1 - x0, 3)
        info[side] = dict(skin_rgb=[float(x) for x in skin], liner_rgb=[float(x) for x in liner], skin_ring_pixels=int(ring.sum()), skin_from_fallback=bool(ring.sum() < R_["skin_min_ring_pixels"]),
                          window_px=[x0, y0, x1, y1], repainted_pixels=int((wz > 0).sum()), px_per_mm=float(1.0 / (abs(Minv[0, 0]) / W)) if False else float(W * np.hypot(cu[0], cv[0])),
                          uv_map=dict(cu=[float(x) for x in cu], cv=[float(x) for x in cv]))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), info


def paint_source_lid(S, recs, atlas, run_sides, rules=None):
    """SOURCE-MATCHED lid paint (v12).  The Meshy source paints a THICK, ANGLED black band above the eye (and a soft dark outline round the outer corner); it has no black ring
    round the lower lid.  Around the AUTHORED aperture the atlas is repainted in its own chart (the patch uv is linear in the eye-frame xy):

      * the painted dark band (dark texels above the aperture's middle line, connected to the aperture, within band_reach_mm) is KEPT, with its soft edge (band_keep_mm, then a fade of
        band_fade_mm to the clean lid skin);
      * every other painted outline of the lid (the lower-lid outline, the ragged fringe) is replaced by flat lid skin out to lid_zone_mm, with a feather of lid_feather_mm back
        to the painted original;
      * texels inside the aperture within margin_inner_mm of the margin take the lid colour of the nearest margin (the band's own colour above, lid skin below) so that no painted
        eyeball colour sits on a closing lid margin.

    The skin colour is the median painted colour in a ring skin_sample_from_mm .. skin_sample_to_mm beyond the feather (dark painted brows excluded).  Only atlas texels change;
    no vertex, no uv.  Returns (new_atlas uint8, {side: info})."""
    import cv2
    from scipy import ndimage as ndi
    R_ = RULES if rules is None else rules
    H, W = atlas.shape[:2]
    out = atlas.astype(float).copy()
    info = {}
    zone, feather = R_["lid_zone_mm"], R_["lid_feather_mm"]
    for side in run_sides:
        r = recs[side]
        near = (S.owner == 1) & (S.side == r["side_index"]) & (np.linalg.norm(S.P - r["o"], axis=1) < 0.05)
        idx = np.flatnonzero(near)
        xy = ((S.P[idx] - r["o"]) @ r["E"].T)[:, :2] * 1e3
        A_ = np.c_[xy, np.ones(len(xy))]
        cu = np.linalg.lstsq(A_, S.UV[idx, 0], rcond=None)[0]
        cv = np.linalg.lstsq(A_, S.UV[idx, 1], rcond=None)[0]
        M = np.array([[cu[0], cu[1]], [cv[0], cv[1]]])
        Minv = np.linalg.inv(M)
        up_c = np.asarray(r["upper_chain_xy"], float) * 1e3
        lo_c = np.asarray(r["lower_chain_xy"], float) * 1e3
        reach = zone + feather + R_["skin_sample_to_mm"] + R_["lid_window_margin_mm"]
        allc = np.vstack([up_c, lo_c])
        corners = np.array([[allc[:, 0].min() - reach, allc[:, 1].min() - reach], [allc[:, 0].max() + reach, allc[:, 1].min() - reach],
                            [allc[:, 0].min() - reach, allc[:, 1].max() + reach], [allc[:, 0].max() + reach, allc[:, 1].max() + reach]])
        uvc = corners @ M.T + np.array([cu[2], cv[2]])
        x0, x1 = int(np.floor(uvc[:, 0].min() * W)), int(np.ceil(uvc[:, 0].max() * W))
        y0, y1 = int(np.floor(uvc[:, 1].min() * H)), int(np.ceil(uvc[:, 1].max() * H))
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        h, w = y1 - y0, x1 - x0
        gx, gy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        uvp = np.stack([(gx + 0.5) / W, (gy + 0.5) / H], -1).reshape(-1, 2)
        pxy = ((uvp - np.array([cu[2], cv[2]])) @ Minv.T).reshape(h, w, 2)
        sx, sy = 1.0 / (W * abs(cu[0])), 1.0 / (H * abs(cv[1]))            # mm per texel along x / y
        # aperture raster (sub-pixel polygon fill) and distances
        poly = np.vstack([up_c, lo_c[::-1]])
        pix = (poly @ M.T + np.array([cu[2], cv[2]])) * np.array([W, H]) - np.array([x0 + 0.5, y0 + 0.5])
        ap = np.zeros((h, w), np.uint8)
        cv2.fillPoly(ap, [np.round(pix * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        ap = ap.astype(bool)
        d_out = ndi.distance_transform_edt(~ap, sampling=(sy, sx))
        d_in = ndi.distance_transform_edt(ap, sampling=(sy, sx))
        orig = out[y0:y1, x0:x1]
        # middle line of the aperture per x (the upper band lies above it, the lower lid below)
        def _interp(chain):
            o_ = np.argsort(chain[:, 0])
            return chain[o_, 0], chain[o_, 1]
        ux, uy = _interp(up_c)
        lx, ly = _interp(lo_c)
        ymid = 0.5 * (np.interp(pxy[..., 0], ux, uy) + np.interp(pxy[..., 0], lx, ly))
        above = pxy[..., 1] > ymid
        # the painted dark band: dark texels above the middle line, within reach, connected to the aperture
        dark = (orig.max(-1) < R_["band_dark_max"]) & above & (d_out <= R_["band_reach_mm"]) & ~ap
        lab, n = ndi.label(dark)
        keep_ids = np.unique(lab[(d_out <= R_["band_touch_mm"]) & dark])
        keep_ids = keep_ids[keep_ids > 0]
        D = np.isin(lab, keep_ids) if len(keep_ids) else np.zeros_like(dark)
        d_D = ndi.distance_transform_edt(~D, sampling=(sy, sx)) if D.any() else np.full((h, w), 1e9)
        region = ap | D
        d_z = ndi.distance_transform_edt(~region, sampling=(sy, sx))
        # clean lid skin: median painted colour in the ring beyond the feather
        ring = (d_z >= zone + feather + R_["skin_sample_from_mm"]) & (d_z <= zone + feather + R_["skin_sample_to_mm"]) & (orig.max(-1) >= R_["skin_sample_min_channel"]) & ~ap
        skin = np.median(orig[ring], axis=0) if ring.sum() >= R_["skin_min_ring_pixels"] else np.asarray(R_["skin_fallback_rgb"], float)
        # the band's own colour at its lower edge: median of the kept dark texels within band_rim_sample_mm of the aperture
        rimsel = D & (d_out <= R_["band_rim_sample_mm"])
        band_rgb = np.median(orig[rimsel], axis=0) if rimsel.sum() >= R_["skin_min_ring_pixels"] else np.asarray(R_["liner_rgb"], float)
        wk = 1.0 - _smoothstep(d_D, R_["band_keep_mm"], R_["band_keep_mm"] + R_["band_fade_mm"])
        wk = wk * _smoothstep(pxy[..., 1] - ymid, -R_["band_midline_fade_mm"], 0.0)          # nothing of the painted outline is kept below the middle line of the aperture (no ring round the lower lid)
        wz = 1.0 - _smoothstep(d_z, zone, zone + feather)
        flat = skin[None, None, :]
        new = orig * (1 - wz[..., None]) + (orig * wk[..., None] + flat * (1 - wk[..., None])) * wz[..., None]
        # margin texels inside the aperture: the band colour above the middle line, lid skin below
        edge = ap & (d_in <= R_["margin_inner_mm"])
        lidc = np.where(above[..., None], band_rgb[None, None, :], flat)
        new = np.where(edge[..., None], lidc, new)
        out[y0:y1, x0:x1] = new
        info[side] = dict(skin_rgb=[float(x) for x in skin], band_rgb=[float(x) for x in band_rgb], skin_ring_pixels=int(ring.sum()), kept_band_pixels=int(D.sum()),
                          kept_band_area_mm2=float(D.sum() * sx * sy), band_components_kept=int(len(keep_ids)), window_px=[x0, y0, x1, y1], repainted_pixels=int((wz > 0).sum()),
                          px_per_mm=float(W * np.hypot(cu[0], cv[0])), uv_map=dict(cu=[float(x) for x in cu], cv=[float(x) for x in cv]))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), info
