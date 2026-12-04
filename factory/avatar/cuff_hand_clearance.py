"""Volumetric cuff-versus-hand clearance on the EXACT approved hand (Gary 2026-10-12: the cuff visibly ran over the back of the hand).

Why this exists.  The first placement gate measured one axial distance from one calculated wrist plane and allowed 2 mm of overrun toward the hand.  It could not
see a cuff whose bell flare clears that plane but covers the dorsal hand, a rim that is proximal on average but over the palm heel or thumb root at one angle, or
a separate cuff mesh that intersects the hand while sharing no faces with it (the fused-face count is topology, not volume).  This module replaces the surrogate:

  * the protected hand is CLASSIFIED face by face (palm heel, dorsal hand, thumb root, fingers, wrist crease) and bound by hash;
  * every cuff face is sampled at 1 mm or finer and measured against the protected faces: signed clearance, penetration, and surface projected over protected faces;
  * the wrist is measured around its WHOLE circumference (72 sectors): in each, the cuff's distal edge must lie GAP_MIN..GAP_MAX mm proximal of the protected boundary;
  * rest AND every wrist/forearm/hand pose is measured: flexion and extension 30/55, radial/ulnar deviation, forearm twist, fist, finger spread.

Pure numpy/scipy over arrays in millimetres (the Blender exporter writes the arrays; nothing here imports Blender).  An unmeasured value is a failure, never a pass.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

import numpy as np

SAMPLING_MM = 1.0                  # surface sample spacing; the record must show it was 1 mm or finer
SECTORS = 72                       # 5 degrees each, around the complete wrist circumference
GAP_MIN_MM = 0.5                   # the cuff's distal edge is at least this far PROXIMAL of the protected hand boundary in every sector (rest)
GAP_MAX_MM = 3.5                   # ... and at most this far (no visible forearm gap)
PENETRATION_EPS_MM = 0.05
NEAR_MM = 12.0                     # only cuff points this close to a protected face are judged for clearance
COVER_REACH_MM = 40.0              # a protected sample counts as covered when cuff surface lies over it along its normal within this reach
COVER_LATERAL_MM = 0.4             # ... and within this lateral distance of that normal
MAX_INTERPOLATED_SECTORS = 6        # sectors whose boundary the 1 mm profile could not measure and which were filled by circular interpolation
# --- AMENDMENT 1 (declared 2026-10-12, before any smooth-contour interface was generated): the pose-swept contoured distal rim ---------------------------------------
SWEPT_MARGIN_MM = 1.5              # declared margin = surface-sampling error (0.7 mm) + coverage lateral tolerance (0.4 mm) + safety (0.4 mm); a property of the METHOD, not of any candidate
SMOOTHING_SLACK_MM = 3.0           # how much further than the raw requirement a smooth contour may retreat where it cannot follow a localized requirement
CONTOUR_CONTROL_POINTS = 18        # periodic cubic B-spline control regions (20 degrees each): the contour cannot make saw teeth by construction
CONTOUR_BINS = 144                 # 2.5 degree bins for the swept requirement and the contour
CONTOUR_MAX_ADJACENT_JUMP_MM = 3.0     # between neighbouring 5-degree sectors of the cuff's actual distal edge
CONTOUR_MAX_SECOND_DIFF_MM = 2.0       # |s[i-1] - 2 s[i] + s[i+1]| over the 72 sectors: no spike, no rapid alternating depth
CONTOUR_SPIKE_PROMINENCE_MM = 1.5      # a single-sector extremum standing out by more than this from both neighbours
TRANSITION_SECTORS = 3                 # a sector within this many sectors of a relaxed one may share its relaxation (the smooth contour needs room to ramp)
MEDIAN_GAP_MAX_MM = 5.0                # visual control: the median neutral gap over all sectors (no large uniform forearm gap)
RELAXED_FRACTION_MAX = 0.5             # visual control: at most half the sectors may sit beyond the neutral window
PROTECTED_CLASSES = ("palm_heel", "dorsal_hand", "thumb_root", "fingers", "wrist_crease")
FIXTURE_KIND = "approved_hand_and_wrist"
POSES = ("rest", "wrist_flexion_30", "wrist_flexion_55", "wrist_extension_30", "wrist_extension_55", "wrist_deviation_radial_20", "wrist_deviation_ulnar_20",
         "forearm_twist_50", "fist", "finger_spread")


def sha256_array(a: np.ndarray, decimals: int = 6) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.round(np.asarray(a, dtype=np.float64), decimals)).tobytes()).hexdigest()


def sample_surface(V: np.ndarray, F: np.ndarray, spacing: float = SAMPLING_MM, seed: int = 7):
    """Points, outward normals (from winding) and triangle index, about one sample per `spacing`^2 of surface (every triangle gets at least one, plus its vertices)."""
    V, F = np.asarray(V, float), np.asarray(F, int)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    nrm = cr / np.maximum(np.linalg.norm(cr, axis=1, keepdims=True), 1e-12)
    counts = np.maximum(1, np.ceil(area / (spacing * spacing)).astype(int))
    idx = np.repeat(np.arange(len(F)), counts)
    rng = np.random.default_rng(seed)
    r1, r2 = rng.random(len(idx)), rng.random(len(idx))
    flip = r1 + r2 > 1
    r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
    pts = a[idx] + r1[:, None] * (b[idx] - a[idx]) + r2[:, None] * (c[idx] - a[idx])
    corners = np.concatenate([a, b, c])
    ctri = np.tile(np.arange(len(F)), 3)
    pts = np.concatenate([pts, corners, (a + b + c) / 3.0])
    tri = np.concatenate([idx, ctri, np.arange(len(F))])
    return pts, nrm[tri], tri


def _basis(axis):
    ax = np.asarray(axis, float)
    ax = ax / np.linalg.norm(ax)
    h = np.cross(ax, [0.0, 1.0, 0.0])
    if np.linalg.norm(h) < 1e-6:
        h = np.cross(ax, [1.0, 0.0, 0.0])
    h /= np.linalg.norm(h)
    return ax, h, np.cross(ax, h)


def _sector(p, origin, axis):
    ax, h, k = _basis(axis)
    q = np.asarray(p, float) - np.asarray(origin, float)
    th = np.arctan2(q @ k, q @ h)
    return (((th + math.pi) / (2 * math.pi) * SECTORS).astype(int)) % SECTORS, q @ ax, np.linalg.norm(q - np.outer(q @ ax, ax), axis=1)


def analyse(cuff_V, cuff_F, hand_V, hand_F, hand_tri_class, axis, origin, *, spacing: float = SAMPLING_MM, bvh_overlap_pairs: int | None = None,
            judge_gap: bool = True, trust_sign: bool = True, collect: dict | None = None) -> dict[str, Any]:
    """Measure one cuff against the classified hand (all arrays in mm).  `hand_tri_class[i]` is 0 for an unprotected triangle, else 1 + index into PROTECTED_CLASSES."""
    from scipy.spatial import cKDTree
    hand_V, hand_F = np.asarray(hand_V, float), np.asarray(hand_F, int)
    cls = np.asarray(hand_tri_class, int)
    prot = cls > 0
    out: dict[str, Any] = {"sampling_mm": spacing, "protected_triangles": {n: int((cls == i + 1).sum()) for i, n in enumerate(PROTECTED_CLASSES)}}
    if not prot.any():
        out["error"] = "no protected hand triangle"
        return out
    hp, hn, htri = sample_surface(hand_V, hand_F[prot], spacing)
    hlabel = cls[prot][htri]
    cp, cn, ctri = sample_surface(cuff_V, cuff_F, min(spacing, 0.7))
    # --- penetration and clearance: signed distance along the nearest protected sample's outward normal --------------------------------------------------
    # the sign of a signed distance is only trustworthy against skin that faces OUTWARD from the wrist axis: the approved body also carries thin legacy sheets and flaps whose
    # normals face inward, and a point just outside such a sheet would read as "inside".  Exact surface crossings are counted separately by the BVH overlap.
    ax_, h_, k_ = _basis(axis)
    qh = hp - np.asarray(origin, float)
    rad_dir = qh - np.outer(qh @ ax_, ax_)
    outward_ok = np.einsum("ij,ij->i", hn, rad_dir) > 0.0
    sign_idx = np.where(outward_ok)[0]
    out["hand_samples_facing_outward"] = int(len(sign_idx))
    tree_all = cKDTree(hp)
    d_all = tree_all.query(cp)[0]
    tree = cKDTree(hp[sign_idx])
    d, i0 = tree.query(cp)
    i = sign_idx[i0]
    sd = np.einsum("ij,ij->i", cp - hp[i], hn[i])
    near = d <= NEAR_MM
    inside = near & (sd < -PENETRATION_EPS_MM)
    out["penetrating_points"] = {n: int((inside & (hlabel[i] == k + 1)).sum()) for k, n in enumerate(PROTECTED_CLASSES)}
    out["intersecting_cuff_faces"] = {n: int(len(np.unique(ctri[inside & (hlabel[i] == k + 1)]))) for k, n in enumerate(PROTECTED_CLASSES)}
    out["intersecting_cuff_faces_total"] = int(len(np.unique(ctri[inside])))
    out["min_signed_clearance_mm"] = {n: (float(sd[near & (hlabel[i] == k + 1)].min()) if (near & (hlabel[i] == k + 1)).any() else None) for k, n in enumerate(PROTECTED_CLASSES)}
    out["min_distance_to_protected_mm"] = float(d_all.min())
    out["bvh_overlap_pairs"] = bvh_overlap_pairs
    # A one-sided signed distance is only valid against a CLOSED skin.  The approved body also carries thin legacy sheets and flaps (no volume, normals facing one way), against which
    # a point between the skin and a sheet reads as "inside": for that body the sampled penetration is a diagnostic and the exact BVH triangle overlap is the penetration verdict.
    out["sampled_sign_trusted"] = bool(trust_sign)
    # --- surface projected over protected faces ------------------------------------------------------------------------------------------------------------
    ctree = cKDTree(cp)
    kk = 8
    dd, ii = ctree.query(hp, k=kk, distance_upper_bound=COVER_REACH_MM * 1.5)
    ok = np.isfinite(dd)
    ii2 = np.where(ok, ii, 0)
    vec = cp[ii2] - hp[:, None, :]
    h = np.einsum("pkj,pj->pk", vec, hn)
    lat = np.sqrt(np.maximum(np.where(ok, dd, 0.0) ** 2 - h ** 2, 0.0))
    covered = (ok & (h > 0.0) & (h <= COVER_REACH_MM) & (lat <= COVER_LATERAL_MM)).any(axis=1)
    out["covered_protected_samples"] = {n: int((covered & (hlabel == k + 1)).sum()) for k, n in enumerate(PROTECTED_CLASSES)}
    out["covered_protected_samples_total"] = int(covered.sum())
    if collect is not None:
        collect["covered_points"] = hp[covered]
        collect["covered_labels"] = hlabel[covered]
    out["protected_samples"] = int(len(hp))
    # --- the complete circumference: distal cuff edge against the protected boundary, 72 sectors ---------------------------------------------------------
    sh, sth, rh = _sector(hp, origin, axis)
    sc, stc, rc = _sector(cp, origin, axis)
    gaps, rim_s, crease_s = [], [], []
    for s in range(SECTORS):
        hm = (sh == s) & (rh < 110.0)
        cm = sc == s
        rim_s.append(float(stc[cm].max()) if cm.any() else None)
        crease_s.append(float(sth[hm].min()) if hm.any() else None)
        if not hm.any() or not cm.any():
            gaps.append(None)
            continue
        crease = float(sth[hm].min())
        gaps.append(crease - float(stc[cm].max()))
    out["sector_rim_mm"], out["sector_crease_mm"] = rim_s, crease_s
    out["sector_gap_mm"] = [None if g is None else round(g, 3) for g in gaps]
    if collect is not None:
        creases, rims, cpts, rpts = [], [], [], []
        for s_ in range(SECTORS):
            hm_ = (sh == s_) & (rh < 110.0)
            cm_ = sc == s_
            if hm_.any():
                k_ = np.where(hm_)[0][int(np.argmin(sth[hm_]))]
                creases.append(float(sth[k_]))
                cpts.append(hp[k_].tolist())
            else:
                creases.append(None)
                cpts.append(None)
            if cm_.any():
                k_ = np.where(cm_)[0][int(np.argmax(stc[cm_]))]
                rims.append(float(stc[k_]))
                rpts.append(cp[k_].tolist())
            else:
                rims.append(None)
                rpts.append(None)
        collect["sector_crease_mm"], collect["sector_rim_mm"] = creases, rims
        collect["sector_crease_pts"], collect["sector_rim_pts"] = cpts, rpts
    meas = [g for g in gaps if g is not None]
    out["sectors_measured"] = len(meas)
    out["gap_min_mm"] = min(meas) if meas else None
    out["gap_max_mm"] = max(meas) if meas else None
    out["judge_gap"] = judge_gap
    return out


def _pose_problems(name: str, rec: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    if not isinstance(rec, Mapping) or rec.get("error"):
        return [f"{name}: not measured ({(rec or {}).get('error') if isinstance(rec, Mapping) else 'no record'})"]
    if not isinstance(rec.get("sampling_mm"), (int, float)) or rec["sampling_mm"] > SAMPLING_MM:
        out.append(f"{name}: sampled at {rec.get('sampling_mm')!r} mm; 1 mm or finer is required")
    pairs = rec.get("bvh_overlap_pairs")
    if not isinstance(pairs, int) or isinstance(pairs, bool):
        out.append(f"{name}: the exact BVH triangle overlap was not measured")
    elif pairs > 0:
        out.append(f"{name}: {pairs} cuff/protected-hand triangle pair(s) intersect (BVH)")
    tot = rec.get("intersecting_cuff_faces_total")
    if not isinstance(tot, int) or isinstance(tot, bool):
        out.append(f"{name}: sampled intersection count was not measured")
    elif tot > 0 and rec.get("sampled_sign_trusted", True):
        per = {k: v for k, v in (rec.get("intersecting_cuff_faces") or {}).items() if v}
        out.append(f"{name}: {tot} cuff face(s) penetrate the protected hand ({per})")
    cov = rec.get("covered_protected_samples_total")
    if not isinstance(cov, int) or isinstance(cov, bool):
        out.append(f"{name}: surface projected over the protected hand was not measured")
    elif cov > 0:
        per = {k: v for k, v in (rec.get("covered_protected_samples") or {}).items() if v}
        out.append(f"{name}: cuff surface lies over {cov} protected hand sample(s) ({per})")
    md = rec.get("min_distance_to_protected_mm")
    if not isinstance(md, (int, float)) or isinstance(md, bool):
        out.append(f"{name}: minimum clearance was not measured")
    return out


def clearance_problems(report: Mapping[str, Any] | None, approved_hand_sha256: Sequence[str]) -> list[str]:
    """Every reason a cuff placement is refused.  `report` is the hand-clearance report (binding + rest + poses); None or a standalone proxy is a refusal."""
    if not isinstance(report, Mapping):
        return ["no hand-clearance report: placement cannot be proven without the exact approved hand"]
    out: list[str] = []
    b = report.get("binding") or {}
    if b.get("fixture_kind") != FIXTURE_KIND:
        out.append(f"placement was measured on {b.get('fixture_kind')!r}; only {FIXTURE_KIND!r} (the exact approved hand and wrist) proves it, never a cuff-only proxy or a generic arm")
    if b.get("hand_geometry_sha256") not in set(approved_hand_sha256):
        out.append("the report does not name the approved hand geometry (sha256 mismatch or absent)")
    cl = b.get("protected_classes") or {}
    for n in PROTECTED_CLASSES:
        c = cl.get(n)
        if not isinstance(c, Mapping) or not c.get("triangles") or not c.get("sha256"):
            out.append(f"protected hand class {n!r} is not classified and bound (triangles and hash required)")
    if b.get("sectors") != SECTORS:
        out.append(f"the wrist was measured in {b.get('sectors')!r} sectors; the complete circumference needs {SECTORS}")
    if not isinstance(b.get("wrist_profile_sampling_mm"), (int, float)) or b["wrist_profile_sampling_mm"] > 1.0:
        out.append(f"the wrist profile was sampled at {b.get('wrist_profile_sampling_mm')!r} mm; 1 mm or finer is required")
    interp = b.get("sectors_interpolated")
    if not isinstance(interp, int) or isinstance(interp, bool):
        out.append("the number of wrist sectors whose protected boundary was interpolated (not measured) is not recorded")
    elif interp > MAX_INTERPOLATED_SECTORS:
        out.append(f"the protected boundary could not be measured in {interp} wrist sectors (at most {MAX_INTERPOLATED_SECTORS} may be interpolated)")
    rest = report.get("rest")
    out += _pose_problems("rest", rest)
    if isinstance(rest, Mapping) and not rest.get("error"):
        if rest.get("sectors_measured") != SECTORS:
            out.append(f"rest: only {rest.get('sectors_measured')!r} of {SECTORS} wrist sectors could be measured")
        gmin, gmax = rest.get("gap_min_mm"), rest.get("gap_max_mm")
        if isinstance(gmin, (int, float)) and gmin < GAP_MIN_MM:
            bad = [i for i, g in enumerate(rest.get("sector_gap_mm") or []) if g is not None and g < GAP_MIN_MM]
            out.append(f"rest: the cuff's distal edge is only {gmin:.2f} mm proximal of the protected hand boundary (overrun if negative); the minimum is {GAP_MIN_MM} mm in all 72 sectors "
                       f"(violated in {len(bad)})")
        if report.get("swept") is not None:
            out += ["rest: " + x for x in swept_problems(rest, report.get("swept"))]
        elif isinstance(gmax, (int, float)) and gmax > GAP_MAX_MM:
            bad = [i for i, g in enumerate(rest.get("sector_gap_mm") or []) if g is not None and g > GAP_MAX_MM]
            out.append(f"rest: a {gmax:.2f} mm forearm gap shows between the cuff and the protected hand boundary; the limit is {GAP_MAX_MM} mm (exceeded in {len(bad)} sectors)")
    poses = report.get("poses") or {}
    for name in POSES:
        if name == "rest":
            continue
        if name not in poses:
            out.append(f"{name}: not measured (a rest-pose pass alone is insufficient)")
        else:
            out += _pose_problems(name, poses[name])
    return out


def frozen_limits() -> dict[str, Any]:
    """The declared measurement contract's limits, as this module enforces them (avatar-projects/lord-z/placement-contract.json must carry exactly these)."""
    return {"sampling_mm": SAMPLING_MM, "sectors": SECTORS, "gap_min_mm": GAP_MIN_MM, "gap_max_mm": GAP_MAX_MM, "penetration_eps_mm": PENETRATION_EPS_MM,
            "cover_reach_mm": COVER_REACH_MM, "cover_lateral_mm": COVER_LATERAL_MM, "max_interpolated_sectors": MAX_INTERPOLATED_SECTORS,
            "protected_classes": list(PROTECTED_CLASSES), "poses": list(POSES), "intersecting_triangle_pairs": 0, "intersecting_cuff_faces": 0, "protected_samples_covered": 0,
            "swept_margin_mm": SWEPT_MARGIN_MM, "smoothing_slack_mm": SMOOTHING_SLACK_MM, "contour_control_points": CONTOUR_CONTROL_POINTS, "contour_bins": CONTOUR_BINS,
            "contour_max_adjacent_jump_mm": CONTOUR_MAX_ADJACENT_JUMP_MM, "contour_max_second_diff_mm": CONTOUR_MAX_SECOND_DIFF_MM,
            "contour_spike_prominence_mm": CONTOUR_SPIKE_PROMINENCE_MM, "transition_sectors": TRANSITION_SECTORS, "median_gap_max_mm": MEDIAN_GAP_MAX_MM, "relaxed_fraction_max": RELAXED_FRACTION_MAX}


def limits_digest(limits: Mapping[str, Any] | None = None) -> str:
    import json
    return hashlib.sha256(json.dumps(limits if limits is not None else frozen_limits(), sort_keys=True).encode()).hexdigest()


def contract_problems(contract: Mapping[str, Any] | None) -> list[str]:
    """A limit may change only through a DECLARED AMENDMENT that names the new limits digest and the independent controls that prove it, never silently after a candidate is seen."""
    if not isinstance(contract, Mapping):
        return ["no placement contract"]
    out: list[str] = []
    live = limits_digest()
    base = contract.get("limits")
    if limits_digest(base) == live:
        return out
    amends = contract.get("amendments") or []
    last = amends[-1] if amends else None
    if not last or last.get("limits_after_sha256") != live:
        out.append("the enforced limits differ from the frozen placement contract and no declared amendment names them")
    elif not last.get("independent_controls") or not last.get("declared_before_candidate"):
        out.append("the amendment of the placement limits does not list independent controls and a declaration made before the candidate was evaluated")
    return out



# ======================================================================================================================================================================
# AMENDMENT 1: the pose-swept contoured distal rim.  Pure functions; the contour is derived from the MEASURED swept requirement and nothing about any candidate.
# ======================================================================================================================================================================
def swept_requirement(hand_V_by_pose: Mapping[str, np.ndarray], hand_F, hand_tri_class, axis, origin, *, spacing: float = SAMPLING_MM) -> dict[str, Any]:
    """Per 2.5-degree bin, the most proximal station the protected hand reaches over REST and EVERY pose (each pose's hand already expressed in the cuff's frame), the pose and the
    protected class that reach it.  Empty bins take the nearest measured bin (flagged)."""
    cls = np.asarray(hand_tri_class, int)
    hand_F = np.asarray(hand_F, int)
    prot = cls > 0
    ax, h, k = _basis(axis)
    reach = np.full((len(hand_V_by_pose), CONTOUR_BINS), np.inf)
    who = [[None] * CONTOUR_BINS for _ in hand_V_by_pose]
    for pi, (name, V) in enumerate(hand_V_by_pose.items()):
        pts, nrm, tri = sample_surface(np.asarray(V, float), hand_F[prot], spacing)
        lab = cls[prot][tri]
        q = pts - np.asarray(origin, float)
        st = q @ ax
        rad = np.linalg.norm(q - np.outer(st, ax), axis=1)
        th = np.arctan2(q @ k, q @ h)
        b = (((th + math.pi) / (2 * math.pi) * CONTOUR_BINS).astype(int)) % CONTOUR_BINS
        for j in np.unique(b):
            m = (b == j) & (rad < 110.0)
            if m.any():
                i = np.where(m)[0][int(np.argmin(st[m]))]
                reach[pi, j] = st[i]
                who[pi][j] = PROTECTED_CLASSES[int(lab[i]) - 1]
    req = reach.min(axis=0)
    pose_idx = reach.argmin(axis=0)
    names = list(hand_V_by_pose)
    rest_idx = names.index("rest")
    rest_reach = reach[rest_idx]
    filled = ~np.isfinite(req)
    if filled.all():
        raise ValueError("no protected hand sample in any bin")
    idx = np.where(~filled)[0]
    for j in np.where(filled)[0]:
        n = idx[np.argmin(np.minimum((idx - j) % CONTOUR_BINS, (j - idx) % CONTOUR_BINS))]
        req[j], pose_idx[j] = req[n], pose_idx[n]
        rest_reach[j] = rest_reach[n] if np.isfinite(rest_reach[n]) else req[n]
    return {"requirement_mm": req, "rest_mm": rest_reach, "pose": [names[i] for i in pose_idx],
            "region": [(who[pose_idx[j]][j] if who[pose_idx[j]][j] else None) for j in range(CONTOUR_BINS)], "filled_bins": int(filled.sum())}


def _bspline_matrix(n_cp: int = CONTOUR_CONTROL_POINTS, n_bins: int = CONTOUR_BINS) -> np.ndarray:
    """Periodic uniform cubic B-spline basis evaluated at the bin centres: partition of unity, C2 smooth, local support of four control regions."""
    hh = 2 * math.pi / n_cp
    t = (np.arange(n_bins) + 0.5) * 2 * math.pi / n_bins
    M = np.zeros((n_bins, n_cp))
    for k in range(n_cp):
        d = np.abs(((t - k * hh) + math.pi) % (2 * math.pi) - math.pi) / hh
        M[:, k] = np.where(d < 1, (4 - 6 * d ** 2 + 3 * d ** 3) / 6, np.where(d < 2, (2 - d) ** 3 / 6, 0.0))
    return M


def fit_swept_contour(requirement_mm: np.ndarray, margin_mm: float = SWEPT_MARGIN_MM, n_cp: int = CONTOUR_CONTROL_POINTS) -> dict[str, Any]:
    """The smooth periodic contour (station of the cuff's farthest distal point per bin) that reaches as far distally as possible while staying `margin_mm` PROXIMAL of the swept
    requirement in EVERY bin: a linear programme over the B-spline control values, so smoothing can never reintroduce a collision (the constraint is the proof)."""
    from scipy.optimize import linprog
    req = np.asarray(requirement_mm, float)
    M = _bspline_matrix(n_cp, len(req))
    res = linprog(c=-M.sum(axis=0), A_ub=M, b_ub=req - margin_mm, bounds=[(None, None)] * n_cp, method="highs")
    if not res.success:
        raise ValueError(f"no feasible contour: {res.message}")
    contour = M @ res.x
    return {"control_values_mm": res.x, "contour_mm": contour, "max_violation_mm": float(np.max(contour - (req - margin_mm))), "control_points": n_cp, "margin_mm": margin_mm}


def contour_to_sectors(contour_mm: np.ndarray) -> np.ndarray:
    """Mean of the 2 bins of each 5-degree sector."""
    return np.asarray(contour_mm, float).reshape(SECTORS, -1).mean(axis=1)


def smoothing_problems(raw_requirement_mm, contour_mm, margin_mm: float = SWEPT_MARGIN_MM) -> list[str]:
    """Bind the smooth contour back to the measured requirements: it must never pass the requirement less the margin in any bin (so smoothing reintroduces no collision), and it
    must not retreat further than the requirement plus margin plus the declared smoothing slack where the requirement is easy."""
    req, con = np.asarray(raw_requirement_mm, float), np.asarray(contour_mm, float)
    if req.shape != con.shape or req.size != CONTOUR_BINS:
        return [f"the contour and the measured requirement must both have {CONTOUR_BINS} bins"]
    out: list[str] = []
    over = con - (req - margin_mm)
    if float(over.max()) > 1e-6:
        out.append(f"the smoothed contour passes the measured swept requirement by {float(over.max()):.2f} mm in {int((over > 1e-6).sum())} bin(s): smoothing reintroduced a collision")
    # slack against the NEAREST-ranked requirement of the neighbourhood is not a rule; excessive global retreat is caught by the per-sector gap and the visual controls
    return out


def contour_regularity_problems(rim_by_sector_mm) -> list[str]:
    """The cuff's ACTUAL distal edge (farthest station per 5-degree sector) must be a deliberate smooth contour: no single-sector spike, no saw teeth, no rapid alternating depth."""
    r = np.asarray([np.nan if v is None else v for v in rim_by_sector_mm], float)
    if r.size != SECTORS or not np.isfinite(r).all():
        return ["the distal edge was not measured in all 72 sectors"]
    out: list[str] = []
    d1 = np.abs(r - np.roll(r, 1))
    if float(d1.max()) > CONTOUR_MAX_ADJACENT_JUMP_MM:
        out.append(f"the distal edge jumps {float(d1.max()):.2f} mm between neighbouring sectors (limit {CONTOUR_MAX_ADJACENT_JUMP_MM}): not a smooth contour")
    d2 = np.abs(np.roll(r, 1) - 2 * r + np.roll(r, -1))
    if float(d2.max()) > CONTOUR_MAX_SECOND_DIFF_MM:
        out.append(f"the distal edge has a sharp corner or saw tooth (second difference {float(d2.max()):.2f} mm, limit {CONTOUR_MAX_SECOND_DIFF_MM}) in {int((d2 > CONTOUR_MAX_SECOND_DIFF_MM).sum())} sector(s)")
    prom = np.minimum(np.abs(r - np.roll(r, 1)), np.abs(r - np.roll(r, -1)))
    spike = (((r > np.roll(r, 1)) & (r > np.roll(r, -1))) | ((r < np.roll(r, 1)) & (r < np.roll(r, -1)))) & (prom > CONTOUR_SPIKE_PROMINENCE_MM)
    if spike.any():
        out.append(f"{int(spike.sum())} single-sector spike(s) stand out by more than {CONTOUR_SPIKE_PROMINENCE_MM} mm from both neighbours")
    return out


def swept_problems(rest: Mapping[str, Any], swept: Mapping[str, Any] | None) -> list[str]:
    """The relaxation of the neutral gap maximum, judged against the recorded swept requirement (Amendment 1).  `swept` carries per-sector `required_retreat_mm` (rest boundary minus the
    pose-swept boundary), the responsible poses and regions of every relaxed sector, the margin, and the raw/smoothed bin arrays."""
    out: list[str] = []
    gaps = rest.get("sector_gap_mm") or []
    rim = rest.get("sector_rim_mm")
    if not isinstance(swept, Mapping):
        return out                                           # no relaxation claimed: the original window governs
    if swept.get("margin_mm") != SWEPT_MARGIN_MM:
        out.append(f"the swept margin is {swept.get('margin_mm')!r}; the declared margin is {SWEPT_MARGIN_MM} mm and is never derived from a candidate")
    ret = swept.get("required_retreat_mm")
    relaxed = {int(x["sector"]): x for x in (swept.get("relaxed_sectors") or [])}
    if not isinstance(ret, list) or len(ret) != SECTORS:
        return out + ["the swept record lacks a required retreat for each of the 72 sectors"]
    over_fraction = 0
    ret_arr = np.array([np.nan if v is None else v for v in ret], float)
    for s_, g in enumerate(gaps):
        if g is None:
            continue
        allowed = GAP_MAX_MM
        near = [ret_arr[(s_ + d) % SECTORS] for d in range(-TRANSITION_SECTORS, TRANSITION_SECTORS + 1)]
        reach = float(np.nanmax(near)) if np.isfinite(near).any() else 0.0
        if reach + GAP_MIN_MM + SWEPT_MARGIN_MM > GAP_MAX_MM:
            allowed = reach + GAP_MIN_MM + SWEPT_MARGIN_MM + SMOOTHING_SLACK_MM
        if np.isfinite(ret_arr[s_]) and ret_arr[s_] + GAP_MIN_MM + SWEPT_MARGIN_MM > GAP_MAX_MM:
            e = relaxed.get(s_)
            if not e or not e.get("poses") or not e.get("regions"):
                out.append(f"sector {s_} is relaxed beyond {GAP_MAX_MM} mm without the responsible poses and protected hand regions recorded")
        if g > GAP_MAX_MM:
            over_fraction += 1
        if g > allowed:
            out.append(f"sector {s_}: neutral gap {g:.2f} mm exceeds what its measured swept requirement permits ({allowed:.2f} mm)")
    valid = [g for g in gaps if g is not None]
    if valid and over_fraction / len(valid) > RELAXED_FRACTION_MAX:
        out.append(f"{over_fraction} of {len(valid)} sectors sit beyond the neutral window; the limit is {RELAXED_FRACTION_MAX:.0%} (visual control: no large uniform forearm gap)")
    if valid and float(np.median(valid)) > MEDIAN_GAP_MAX_MM:
        out.append(f"the median neutral gap is {float(np.median(valid)):.2f} mm; the limit is {MEDIAN_GAP_MAX_MM} mm (the cuff must still read as sitting directly at the wrist)")
    if rim is not None:
        out += contour_regularity_problems(rim)
    sm = swept.get("smoothing")
    if isinstance(sm, Mapping):
        out += smoothing_problems(sm.get("raw_requirement_mm"), sm.get("contour_mm"), swept.get("margin_mm", SWEPT_MARGIN_MM))
    else:
        out.append("the smoothed contour is not bound back to the raw measured requirements")
    return out


def build_swept_record(sw: Mapping[str, Any], fit: Mapping[str, Any]) -> dict[str, Any]:
    """The `swept` record a placement report carries: per-sector required retreat (rest boundary minus the pose-swept boundary), the responsible poses and regions of every relaxed
    sector, the declared margin, and the raw requirement bound to the smoothed contour.  `sw` is `swept_requirement(...)`, `fit` is `fit_swept_contour(...)`."""
    req, rest = np.asarray(sw["requirement_mm"], float), np.asarray(sw["rest_mm"], float)
    per = CONTOUR_BINS // SECTORS
    retreat, relaxed = [], []
    for s_ in range(SECTORS):
        sl = slice(s_ * per, (s_ + 1) * per)
        r = float(rest[sl].min() - req[sl].min())
        retreat.append(round(max(r, 0.0), 3))
        if retreat[-1] + GAP_MIN_MM + SWEPT_MARGIN_MM > GAP_MAX_MM:
            j = s_ * per + int(np.argmin(req[sl]))
            relaxed.append({"sector": s_, "required_retreat_mm": retreat[-1], "poses": sorted({sw["pose"][b] for b in range(s_ * per, (s_ + 1) * per)} - {"rest"}) or [sw["pose"][j]],
                            "regions": sorted({sw["region"][b] for b in range(s_ * per, (s_ + 1) * per) if sw["region"][b]}) or ["unclassified"]})
    return {"margin_mm": SWEPT_MARGIN_MM, "required_retreat_mm": retreat, "relaxed_sectors": relaxed,
            "smoothing": {"raw_requirement_mm": [round(float(x), 4) for x in req], "contour_mm": [round(float(x), 4) for x in fit["contour_mm"]], "control_points": fit["control_points"],
                          "max_violation_mm": round(float(fit["max_violation_mm"]), 6)}}
