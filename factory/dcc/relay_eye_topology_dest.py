"""Analyses on the REPAIRED destination mesh: shell-aware correspondence, iris/pupil ellipses, hidden-arch margins.

Imports `relay_eye_topology` (repair) and the earlier lanes; changes none of them.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from factory.dcc import relay_eye_boundary as E
from factory.dcc import relay_eye_topology as TP


# ------------------------------------------------------ repaired destination

def repaired_world(world, merged):
    """A `world` whose destination (`tgt`) is the repaired working mesh (arrays only; same frame and scale)."""
    nb = merged["n_prefix"]
    uv = merged["uv_budget"].copy()
    uv[nb:] = merged["uv_patch"][nb:]
    if merged.get("cap_vertex_start") is not None:
        uv[merged["cap_vertex_start"]:] = merged["uv_budget"][merged["cap_vertex_start"]:]       # cap vertices carry a budget skin UV
    tgt = dict(world["tgt"])
    tgt.update(positions=merged["positions"], normals=merged["normals"], uv=uv,
               indices=np.vstack([merged["budget_tris"], merged["patch_tris"], merged.get("cap_tris", np.zeros((0, 3), np.int64))]).astype(np.int64))
    w2 = dict(world)
    w2["tgt"] = tgt
    return w2


def dest_eye(eye, w2):
    """An `Eye` over the repaired arrays (same side, frames, chart geometry)."""
    e2 = TP.Eye.__new__(TP.Eye)
    e2.__dict__.update(eye.__dict__)
    e2.world = w2
    e2.P = w2["tgt"]["positions"].astype(np.float64)
    e2.F = w2["tgt"]["indices"].astype(np.int64)
    e2.Ps = (e2.M @ np.vstack([e2.P.T, np.ones(len(e2.P))]))[:3].T
    e2.L = (e2.Ps - e2.fr["center_s"]) @ e2.fr["B_s"].T
    return e2


def dest_charts(eye2, zm):
    """Budget-frame charts of the repaired mesh: FULL (every triangle) and FACIAL-SHELL ONLY (the layer test)."""
    w, fr = eye2.world, eye2.fr
    scale = w["scale"]
    P, F, uv = w["tgt"]["positions"].astype(float), w["tgt"]["indices"], w["tgt"]["uv"].astype(float)
    half, res = eye2.half / scale, eye2.res / scale
    full = E.render_chart(P, F, uv, w["tgt_img"], fr["center_t"], fr["B_t"], half, res)
    cen = eye2.L[F].mean(1)
    zr = TP.ref_z(zm, eye2, cen[:, 0], cen[:, 1])
    off = (cen[:, 2] - zr) * 1000.0
    lo, hi = TP.RULES["facial_window_mm"]
    sel = np.flatnonzero((off >= lo) & (off <= hi))
    fac = E.render_chart(P, F[sel], uv, w["tgt_img"], fr["center_t"], fr["B_t"], half, res)
    fac["fid"] = np.where(fac["fid"] >= 0, sel[np.clip(fac["fid"], 0, len(sel) - 1)], -1)
    return full, fac


def correspondence_tiebreak(world, frames, src_rec, chart, tie_mm=0.05, neighbours=48):
    """`relay_eye_boundary.budget_correspondence` with ONE added rule: among destination triangles equally near the original
    sample (within `tie_mm`, e.g. the triangles sharing a vertex the sample sits on) take the one whose normals agree best.
    The residual, normal and layer TOLERANCES are untouched; only which equally-near triangle represents the point is chosen."""
    from scipy.spatial import cKDTree
    tgt = world["tgt"]
    P, F = tgt["positions"].astype(float), tgt["indices"]
    tree = cKDTree(P[F].mean(1))
    Minv = np.linalg.inv(world["M"])
    p_t = (Minv @ np.vstack([src_rec["pos"].T, np.ones(len(src_rec["pos"]))]))[:3].T
    _, cand = tree.query(p_t, k=neighbours)
    scale = world["scale"]
    tol_t = tie_mm / 1000.0 / scale
    n_src_t = src_rec["normal"] @ world["R"]
    Nv = tgt["normals"].astype(float)
    best = []
    for i in range(len(p_t)):
        tri = F[cand[i]]
        pt, w = E._closest_on_triangles(np.broadcast_to(p_t[i], (len(tri), 3)), P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]])
        d = np.linalg.norm(pt - p_t[i], axis=1)
        near = np.flatnonzero(d <= d.min() + tol_t)
        nf = np.cross(P[tri[near, 1]] - P[tri[near, 0]], P[tri[near, 2]] - P[tri[near, 0]])
        nf /= np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-30)
        nv = np.einsum("mk,mkj->mj", w[near], Nv[tri[near]])
        nv /= np.linalg.norm(nv, axis=1, keepdims=True)
        cs, cf = nv @ n_src_t[i], nf @ n_src_t[i]
        score = np.minimum(cs - 0.8191520442889918, cf - 0.5)
        j = int(near[np.argmax(score)])
        best.append((int(cand[i][j]), w[j], pt[j], float(d[j]), float((nv[np.argmax(score)] @ n_src_t[i])), float(cf[np.argmax(score)]), nf[np.argmax(score)]))
    tri_i = np.array([b[0] for b in best])
    w = np.array([b[1] for b in best])
    pt = np.array([b[2] for b in best])
    Lb = (pt - frames["center_t"]) @ frames["B_t"].T
    ci, cj = E.local_to_px(Lb[:, 0], Lb[:, 1], chart["half"], chart["res"])
    ii = np.clip(np.round(ci).astype(int), 0, chart["n"] - 1)
    jj = np.clip(np.round(cj).astype(int), 0, chart["n"] - 1)
    gap = np.zeros(len(pt))
    front_tri = np.full(len(pt), -1, np.int64)
    Lall = (P - frames["center_t"]) @ frames["B_t"].T          # budget-frame local positions of every destination vertex
    for k in range(len(pt)):
        cands = {int(tri_i[k])}
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                f = int(chart["fid"][min(max(jj[k] + dj, 0), chart["n"] - 1), min(max(ii[k] + di, 0), chart["n"] - 1)])
                if f >= 0:
                    cands.add(f)
        best_z, best_t = -np.inf, -1
        for f in cands:
            q = Lall[F[f]]
            ww = E._bary(q[None, :, :2], Lb[k:k + 1, :2])[0]
            # exact containment (barycentric of the UNCLAMPED point); skip triangles that do not cover the sample's xy
            a, b, c = q[0, :2], q[1, :2], q[2, :2]
            d_ = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if abs(d_) < 1e-30:
                continue
            w1 = ((Lb[k, 0] - a[0]) * (c[1] - a[1]) - (Lb[k, 1] - a[1]) * (c[0] - a[0])) / d_
            w2 = ((b[0] - a[0]) * (Lb[k, 1] - a[1]) - (b[1] - a[1]) * (Lb[k, 0] - a[0])) / d_
            if min(w1, w2, 1 - w1 - w2) < -1e-6:
                continue
            z = (1 - w1 - w2) * q[0, 2] + w1 * q[1, 2] + w2 * q[2, 2]
            if z > best_z:
                best_z, best_t = z, f
        if best_t >= 0:
            gap[k] = max((best_z - Lb[k, 2]) * scale * 1000.0, 0.0)
            front_tri[k] = best_t
    uvs = np.einsum("mk,mkj->mj", w, tgt["uv"].astype(float)[F[tri_i]])
    return dict(tri=tri_i, bary=w, pos=pt, uv=uvs, layer_ok=gap <= 0.4, residual_mm=np.array([b[3] for b in best]) * scale * 1000.0,
                normal_cos=np.array([b[4] for b in best]), normal_cos_face=np.array([b[5] for b in best]), layer_gap_mm=gap,
                face_normal=np.array([b[6] for b in best]), front_tri=front_tri)


def remap_semantics(r, w2, frames, fac_chart, full_chart):
    """Original -> repaired correspondence for EVERY sample (polygons, curves, control points).

    Layer test is by SHELL IDENTITY: the front surface compared against is the facial shell's.  What other shell lies in
    front of a sample in the full chart is reported (`other_shell_in_front_mm`) and never mistaken for a defect."""
    def remap(item):
        cr = correspondence_tiebreak(w2, frames, item["src"], fac_chart)
        Lb = (cr["pos"] - frames["center_t"]) @ frames["B_t"].T
        ci, cj = E.local_to_px(Lb[:, 0], Lb[:, 1], full_chart["half"], full_chart["res"])
        ii = np.clip(np.round(ci).astype(int), 0, full_chart["n"] - 1)
        jj = np.clip(np.round(cj).astype(int), 0, full_chart["n"] - 1)
        front_full = (full_chart["z"][jj, ii] - Lb[:, 2]) * w2["scale"] * 1000.0
        cr["other_shell_in_front_mm"] = np.maximum(front_full - np.maximum(cr["layer_gap_mm"], 0), 0.0)
        out = dict(item)
        out["bud"] = cr
        return out
    r2 = dict(r)
    r2["mapped"] = {k: [remap(i) for i in v] for k, v in r["mapped"].items()}
    r2["curves_mapped"] = {k: remap(v) for k, v in r["curves_mapped"].items()}
    r2["controls_mapped"] = {k: remap(v) for k, v in r["controls_mapped"].items()}
    a2 = dict(r["a"])
    a2["budget_chart"] = full_chart
    r2["a"] = a2
    return r2


# ------------------------------------------------------- iris / pupil ellipses

def _boundary_between(a, b, avoid, res_mm, avoid_mm=1.0, band=2):
    """Pixels of mask a that touch mask b, away from `avoid` (lid band / hidden-arch zone)."""
    touch = a & ndi.binary_dilation(b, iterations=band)
    far = ndi.distance_transform_edt(~avoid) * res_mm >= avoid_mm
    jj, ii = np.nonzero(touch & far)
    return np.stack([ii, jj], 1)


RADIUS_RANGE_MM = dict(iris=(4.0, 9.5), pupil=(1.0, 4.5))   # predeclared physical priors (eye width 33 mm)
AXIS_RATIO_MIN = dict(iris=0.60, pupil=0.85)   # predeclared physical priors: the iris is an ellipse of a near-frontal eyeball, the pupil near-round


def _fit_constrained(P, loss, rmin, a_range_px, f_scale=1.5):
    """Geometric ellipse fit with the axis ratio kept in [AXIS_RATIO_MIN, 1] (theta, centre, a, ratio free)."""
    from scipy.optimize import least_squares
    c0 = P.mean(0)
    w_, v_ = np.linalg.eigh(np.cov((P - c0).T))
    a0 = 2 * math.sqrt(max(w_[1], 1e-6))
    th0 = math.atan2(v_[1, 1], v_[0, 1])

    def resid(q):
        cx, cy, a, ratio, th = q
        b = a * ratio
        c, s_ = math.cos(th), math.sin(th)
        x, y = P[:, 0] - cx, P[:, 1] - cy
        u, v = c * x + s_ * y, -s_ * x + c * y
        return (np.sqrt((u / a) ** 2 + (v / b) ** 2) - 1.0) * math.sqrt(a * b)

    best = None
    for r0 in (0.98, min(0.9, 0.5 * (rmin + 1.0))):
        sol = least_squares(resid, [c0[0], c0[1], float(np.clip(a0, *a_range_px)), max(r0, rmin), th0], loss=loss, f_scale=f_scale,
                            bounds=([-1e4, -1e4, a_range_px[0], rmin, -10], [1e4, 1e4, a_range_px[1], 1.0, 10]))
        if best is None or sol.cost < best.cost:
            best = sol
    cx, cy, a, ratio, th = best.x
    return dict(cx=float(cx), cy=float(cy), a=float(a), b=float(a * ratio), angle=float(math.degrees(th)), points=int(len(P)))


def ellipse_cv(pts_px, part="iris", res_mm=0.1):
    """Generator estimator: direct least-squares ellipse (cv2.fitEllipse) with 2-sigma trimming; where the direct fit leaves the
    physical prior (axis ratio < 0.8, i.e. a sliver fitted to a short arc) it is replaced by the constrained LINEAR-loss fit."""
    if len(pts_px) < 8:
        return None
    P = pts_px.astype(np.float32)
    for _ in range(3):
        (cx, cy), (w_, h_), ang = cv2.fitEllipse(P)
        a, b = max(w_, h_) / 2, min(w_, h_) / 2
        th = math.radians(ang if w_ >= h_ else ang + 90.0)
        c, s_ = math.cos(th), math.sin(th)
        x, y = P[:, 0] - cx, P[:, 1] - cy
        rho = np.sqrt(((c * x + s_ * y) / a) ** 2 + ((-s_ * x + c * y) / b) ** 2)
        keep = np.abs(rho - 1.0) < 2.0 * max(np.std(rho), 1e-3)
        if keep.all() or keep.sum() < 8:
            break
        P = P[keep]
    lo_, hi_ = RADIUS_RANGE_MM[part]
    if b / a >= AXIS_RATIO_MIN[part] and lo_ <= 0.5 * (a + b) * res_mm <= hi_:
        return dict(cx=float(cx), cy=float(cy), a=float(a), b=float(b), angle=float(math.degrees(th)), points=int(len(P)),
                    method="cv2.fitEllipse (direct least squares, 2-sigma trimmed)")
    e = _fit_constrained(P.astype(float), "linear", AXIS_RATIO_MIN[part], (lo_ / res_mm, hi_ / res_mm))
    e["method"] = "direct fit left the axis-ratio / radius priors -> constrained linear-loss geometric fit"
    return e


def ellipse_geometric(pts_px, part="iris", res_mm=0.1):
    """INDEPENDENT estimator: robust geometric fit (soft-L1 on the normalised ellipse distance) inside the same axis-ratio prior."""
    if len(pts_px) < 8:
        return None
    lo_, hi_ = RADIUS_RANGE_MM[part]
    e = _fit_constrained(pts_px.astype(float), "soft_l1", AXIS_RATIO_MIN[part], (lo_ / res_mm, hi_ / res_mm))
    e["method"] = "scipy least_squares soft_l1, normalised ellipse distance, axis-ratio and radius priors"
    return e


def ellipse_summary(e, chart, aperture_mask, res_mm):
    if e is None:
        return None
    half, res = chart["half"], chart["res"]
    n = chart["n"]
    mask = np.zeros((n, n), np.uint8)
    cv2.ellipse(mask, ((e["cx"], e["cy"]), (2 * e["a"], 2 * e["b"]), e["angle"]), 1, -1)
    mask = mask.astype(bool)
    a_mm, b_mm = e["a"] * res_mm, e["b"] * res_mm
    return dict(centre_local_mm=[(-half + (e["cx"] + 0.5) * res) * 1000.0, (-half + (e["cy"] + 0.5) * res) * 1000.0],
                semi_axes_mm=[a_mm, b_mm], mean_radius_mm=0.5 * (a_mm + b_mm), axis_ratio=float(b_mm / a_mm), angle_deg=e["angle"],
                points=e["points"], occluded_fraction=float((mask & ~aperture_mask).sum() / max(mask.sum(), 1)), method=e["method"])


def iris_pupil_estimates(chart, gen_masks, ver_masks, aperture_poly):
    """Iris and pupil ellipses by two independent estimators: (generator masks, cv2 direct LS) vs (verifier masks, robust geometric)."""
    res_mm = chart["res"] * 1000.0
    out = {}
    for tag, m, est in (("generator", gen_masks, ellipse_cv), ("verifier", ver_masks, ellipse_geometric)):
        lid = m["upper_lid"]
        iris_pts = _boundary_between(m["iris"], m["sclera"], lid | m["pupil"], res_mm, 1.0)
        pupil_pts = _boundary_between(m["pupil"], m["iris"], lid, res_mm, 1.0)
        out[tag] = dict(iris=ellipse_summary(est(iris_pts, "iris", res_mm), chart, aperture_poly, res_mm),
                        pupil=ellipse_summary(est(pupil_pts, "pupil", res_mm), chart, aperture_poly, res_mm),
                        iris_points=int(len(iris_pts)), pupil_points=int(len(pupil_pts)))
    return out


# ----------------------------------------------------------- hidden arch margin

def arch_margins(curves, ver_masks, chart, anchor_exempt_mm=0.8):
    """Per-sample margins of the hidden arch to the connected occlusion region (verifier lid black U occluded pupil) and to
    visible sclera/iris paint.  Positive = inside the occlusion / clear of the paint."""
    res_mm = chart["res"] * 1000.0
    occ = ndi.binary_closing(ver_masks["upper_lid"] | ver_masks["pupil"], structure=np.ones((3, 3)))
    lbl, _ = ndi.label(occ)
    lab_ids = np.unique(lbl[ver_masks["upper_lid"] & occ])
    occ = np.isin(lbl, lab_ids[lab_ids > 0])
    margin_occ = np.where(occ, ndi.distance_transform_edt(occ), -ndi.distance_transform_edt(~occ)) * res_mm
    paint = (ver_masks["sclera"] | ver_masks["iris"]) & ~ver_masks["pupil"]
    paint_d = ndi.distance_transform_edt(~paint) * res_mm
    up = curves["upper"]
    out = []
    for xa, xb in curves["bridged_spans_x"]:
        for k in np.flatnonzero((up[:, 0] >= xa) & (up[:, 0] <= xb)):
            i = int(np.clip(round((up[k, 0] + chart["half"]) / chart["res"] - 0.5), 0, chart["n"] - 1))
            j = int(np.clip(round((up[k, 1] + chart["half"]) / chart["res"] - 0.5), 0, chart["n"] - 1))
            out.append(dict(index=int(k), x_mm=float(up[k, 0] * 1000), margin_to_occlusion_boundary_mm=float(margin_occ[j, i]),
                            clearance_to_visible_paint_mm=float(paint_d[j, i]), in_paint=bool(paint[j, i]),
                            anchor_exempt=bool(min(abs(up[k, 0] - xa), abs(xb - up[k, 0])) * 1000.0 < anchor_exempt_mm)))
    return out


# ------------------------------------------------ declared bridging rule (v2)

from factory.dcc import relay_eye_semantics as _S   # noqa: E402


def arch_upper_declared(gen, chart, min_width_m, window_mm=_S.ARCH_WINDOW_MM, skip_mm=0.6, tol_mm=0.35):
    """`relay_eye_semantics.arch_upper` with the DECLARED rule applied exactly: a hidden-edge span at least `min_width_m` wide is
    BRIDGED by a C2 quintic arch; a narrower span is painted detail and is MEASURED (its edge is followed, never bridged)."""
    up = gen["upper"]
    x, y, used, br = up["x"], up["y"], up["used"], up["bridged"]
    painted, _, _ = _S.painted_mask(chart, gen)
    half, res = chart["half"], chart["res"]
    near_paint = ndi.binary_dilation(painted, iterations=max(int(round(tol_mm / (res * 1000))), 1))
    yb = y.copy()
    runs = _S.bridge_runs(x, br)
    info = []
    w, sk = window_mm / 1000.0, skip_mm / 1000.0
    arch_mask = np.zeros(len(x), bool)
    unbridged = []

    def violates(xa, xb, fun):
        xs = np.linspace(xa + 0.0008, xb - 0.0008, 60)
        P = np.stack([xs, fun(xs)], 1)
        i = np.clip(np.round((P[:, 0] + half) / res - 0.5).astype(int), 0, chart["n"] - 1)
        j = np.clip(np.round((P[:, 1] + half) / res - 0.5).astype(int), 0, chart["n"] - 1)
        return int(near_paint[j, i].sum())

    for i0, i1 in runs:
        xa_end, xb_end = x[i0] - sk, x[i1] + sk
        width = float(xb_end - xa_end)
        sel = (x >= xa_end) & (x <= xb_end)
        if width < min_width_m:
            yb[sel] = y[sel]
            unbridged.append((i0, i1))
            info.append(dict(span=(i0, i1), mode="measured-edge", width_mm=width * 1000.0, reason="narrower than the declared minimum bridge width"))
            continue
        L = np.flatnonzero(used & (x <= xa_end) & (x >= xa_end - w))
        R = np.flatnonzero(used & (x >= xb_end) & (x <= xb_end + w))
        arch_mask |= sel
        if len(L) < 6 or len(R) < 6:
            yb[sel] = np.interp(x[sel], x[used & ~sel], y[used & ~sel])
            info.append(dict(span=(i0, i1), mode="linear-fallback", width_mm=width * 1000.0))
            continue
        ya, da0, dda0 = _S._anchor(x, y, L, -1, w)
        yb_, db0, ddb0 = _S._anchor(x, y, R, +1, w)
        da0, db0 = float(np.clip(da0, -0.4, 0.4)), float(np.clip(db0, -0.4, 0.4))
        dda0, ddb0 = float(np.clip(dda0, -120.0, 120.0)), float(np.clip(ddb0, -120.0, 120.0))
        xa, xb = float(x[L][-1]), float(x[R][0])
        sel = (x >= xa) & (x <= xb)
        arch_mask |= sel
        chosen = None
        for sc in (1.0, 0.6, 0.35, 0.15):
            def fun(xs, sc=sc):
                return _S.quintic_hermite(xa, xb, ya, da0 * sc, dda0 * sc, yb_, db0 * sc, ddb0 * sc, xs)
            if violates(xa, xb, fun) == 0:
                chosen = (sc, fun, 0)
                break
        if chosen is None:
            def fun(xs):
                return _S.quintic_hermite(xa, xb, ya, da0 * 0.15, dda0 * 0.15, yb_, db0 * 0.15, ddb0 * 0.15, xs)
            chosen = (0.15, fun, violates(xa, xb, fun))
        yb[sel] = chosen[1](x[sel])
        info.append(dict(span=(i0, i1), mode="C2-quintic", width_mm=width * 1000.0, x_m=(xa, xb), tangent=(da0 * chosen[0], db0 * chosen[0]),
                         curvature_per_m=(dda0 * chosen[0], ddb0 * chosen[0]), flank_scale=chosen[0], painted_pixels_within_tol=chosen[2]))
    keep_br = br.copy()
    for i0, i1 in unbridged:
        keep_br[i0:i1 + 1] = False
    return dict(x=x, y=y, y_arch=yb, runs=runs, info=info, bridged=keep_br | arch_mask, arch_mask=arch_mask, declared_min_width_m=min_width_m)


def aperture_curves_declared(gen, chart, min_width_m, n=E.DENSE_SAMPLES):
    (xl, yl), (xh, yh) = gen["apex_low"], gen["apex_high"]
    ar = arch_upper_declared(gen, chart, min_width_m)
    fit = E.fit_boundary(ar["x"], ar["y_arch"], xl, yl, xh, yh, bridge=False)
    upper = E.sample_curve(fit, xl, yl, xh, yh, n)
    lower = E.sample_curve(gen["lower"], xl, yl, xh, yh, n)
    spans = [(float(ar["x"][i0]), float(ar["x"][i1])) for i0, i1 in _S.bridge_runs(ar["x"], ar["arch_mask"])]
    bridged_idx = np.zeros(n, bool)
    for a, b in spans:
        bridged_idx |= (upper[:, 0] >= a) & (upper[:, 0] <= b)
    return dict(upper=upper, lower=lower, bridged_spans_x=spans, bridged_idx=bridged_idx, arch=ar, upper_fit=fit)


def analyze_semantics_declared(world, side, min_width_m):
    """`relay_eye_semantics.analyze_semantics` with the declared bridging rule (everything downstream is recomputed from it)."""
    a = E.analyze_eye(world, side)
    chart, bchart, frames = a["chart"], a["budget_chart"], a["frames"]
    gen, ver, vb = a["gen"], a["ver"], a["vb"]
    cur = aperture_curves_declared(gen, chart, min_width_m)
    sg = _S.semantic_generator(chart, gen, cur)
    sv = _S.semantic_verifier(chart, ver, vb)
    ctl = _S.control_points(gen)
    lid_top = _S.lid_upper_boundary(sg["masks"]["upper_lid"], chart)
    polys = {k: _S.mask_polygons(m, chart) for k, m in sg["masks"].items()}
    mapped = {}
    for k, pl in polys.items():
        mapped[k] = []
        for p in pl:
            sr, cr = _S.map_points(world, frames, chart, bchart, p)
            mapped[k].append(dict(local=p, src=sr, bud=cr))
    curves_m = {}
    for name, xy in (("aperture", cur["upper"]), ("lid_upper_boundary", lid_top), ("lower_lid", cur["lower"])):
        sr, cr = _S.map_points(world, frames, chart, bchart, xy)
        curves_m[name] = dict(local=xy, src=sr, bud=cr)
    cn = np.array([gen["apex_low"], gen["apex_high"]])
    sr, cr = _S.map_points(world, frames, chart, bchart, cn)
    curves_m["canthi"] = dict(local=cn, src=sr, bud=cr)
    cp_m = {k: dict(zip(("src", "bud"), _S.map_points(world, frames, chart, bchart, v))) | dict(local=v) for k, v in ctl.items()}
    return dict(a=a, side=side, curves=cur, sem_gen=sg, sem_ver=sv, controls=ctl, controls_mapped=cp_m, lid_top=lid_top, polys=polys, mapped=mapped,
                curves_mapped=curves_m)
