"""C2 preparation, OFFLINE (numpy + PIL only; no Blender, no Unity, nothing written to the avatar).

Builds matched reference views for the Lord Z left forearm:
  A  the current z4m arm, clay (rest geometry only: no normal map, no texture)
  B  the CC0 MakeHuman body with the 'male, maximum muscle' macro target: a finished SKIN-COVERED exterior, uniformly scaled so its elbow-to-wrist span equals Lord Z's
  C  the same reference, additionally scaled ACROSS the forearm axis by one number so its mean girth matches Lord Z's (a proportion-matched REFERENCE, not a target)
from four directions perpendicular to the forearm axis (front, outer, back, inner), and measures section relief of A and B.

These are software renders made here.  They are reference views, never captures of a result and never a native render record."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
BUILDS = Path("C:/Projects/vrchat-avatar-factory/builds")
DIAG = BUILDS / "_avatar/lord-z-ship-z4m/arm-regression-v4-vs-z4m"
MH = BUILDS / "_avatar/lord-z-ship-z4m/forearm-reference-r3/makehuman-cc0"
SMK = BUILDS / "_avatar/lord-z-ship-z4m/forearm-reference-r3/smk-open"
SMK_ELBOW_MM = (8.8, 22.8, 83.3)                    # the scan's hanging RIGHT arm, read by eye from four renders of the scan (print-scale millimetres); about +/- 5 % of the span
SMK_WRIST_MM = (5.2, 10.0, 67.2)                    # first estimate; refined below to the narrowest section just above the hand
CANDIDATE_SHA = "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8"
ELBOW = np.array([0.4099, 0.0247, 1.129])          # setup.json rest_joints_m.z4m LeftLowerArm (metres, avatar frame: Z up, forward -Y, left +X)
WRIST = np.array([0.5153, -0.003, 1.0024])         # setup.json rest_joints_m.z4m LeftHand
PX_PER_MM = 3.0
VIEWS = ("front", "outer", "back", "inner")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(v):
    return v / np.linalg.norm(v)


# ------------------------------------------------------------------------------------------------ inputs
def load_z4m():
    z = np.load(DIAG / "arr_z4m.npz", allow_pickle=True)
    names = [str(n) for n in z["names"]]
    rest, tri, w = z["rest"].astype(float), z["tri"].astype(int), z["W"].astype(float)
    arm = [i for i, n in enumerate(names) if n.startswith("Left") and any(k in n for k in ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
    keep = w[:, arm].sum(1) > 0.5
    pts = {n: (rest * w[:, [names.index(n)]]).sum(0) / w[:, names.index(n)].sum() for n in ("LeftIndexProximal", "LeftLittleProximal", "LeftThumbProximal")}
    return rest, tri, keep, pts


def load_makehuman():
    verts, faces, groups, g = [], [], {}, None
    for line in (MH / "base.obj").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            g = line.split()[1]
        elif line.startswith("f "):
            idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
            groups.setdefault(g, []).append(idx)
    v = np.array(verts)
    with gzip.open(MH / "universal-male-young-maxmuscle-averageweight.target.gz", "rt") as fh:
        for line in fh:
            p = line.split()
            if len(p) == 4 and not line.startswith("#"):
                v[int(p[0])] += [float(p[1]), float(p[2]), float(p[3])]
    tris = []
    for f in groups["body"]:
        tris += [[f[0], f[i], f[i + 1]] for i in range(1, len(f) - 1)]
    joint = {k: v[np.unique(np.array(groups[k]).ravel())].mean(0) for k in groups if k.startswith("joint-")}
    return v, np.array(tris), joint


def load_smk():
    """SMK Open KAS11 (plaster cast of the Doryphoros), binary STL; mirrored across X so its hanging right arm reads as a LEFT arm"""
    b = (SMK / "smk-doryphoros.stl").read_bytes()
    n = int.from_bytes(b[80:84], "little")
    rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    v = rec["v"].reshape(-1, 3).astype(float) / 1000.0
    tri = np.arange(len(v)).reshape(-1, 3)[:, ::-1].copy()            # mirrored: winding reversed
    v[:, 0] *= -1.0
    mir = np.array([-1.0, 1.0, 1.0])
    return v, tri, np.array(SMK_ELBOW_MM) / 1000.0 * mir, np.array(SMK_WRIST_MM) / 1000.0 * mir


def limb_cut(verts, tri, elbow, a, span, s, radius_frac=0.36):
    """the cut at span fraction s, this limb only (points within radius_frac x span of the axis), as offsets from the axis point"""
    q = section(verts, tri, elbow, a, span, s)
    return q[np.linalg.norm(q, axis=1) < radius_frac * span]


def wide_dir(q, toward):
    """unit direction of the widest extent of a cut, signed to point toward `toward`"""
    q = q - (q.max(0) + q.min(0)) / 2
    w, v = np.linalg.eigh(np.cov(q.T))
    d = v[:, -1]
    return d if d @ toward > 0 else -d


def frame_from_dir(elbow, wrist, k):
    a = unit(wrist - elbow)
    k = unit(k - (k @ a) * a)
    return np.stack([a, k, np.cross(a, k)], 1)


def frame(elbow, wrist, knuckle_from, knuckle_to):
    """right-handed forearm frame: a = elbow->wrist, k = knuckle line made perpendicular to a, n = a x k"""
    a = unit(wrist - elbow)
    k = knuckle_to - knuckle_from
    k = unit(k - (k @ a) * a)
    return np.stack([a, k, np.cross(a, k)], 1)          # columns


# ------------------------------------------------------------------------------------------------ sections
def section(verts, tri, elbow, a, span, s, sectors=72):
    """radius by angle of the cut at span fraction s: mesh edges crossing the plane, binned by angle about the axis (max radius per sector)"""
    d = (verts - elbow) @ a - s * span
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    d0, d1 = d[e[:, 0]], d[e[:, 1]]
    cross = (d0 * d1) < 0
    e, d0, d1 = e[cross], d0[cross], d1[cross]
    t = d0 / (d0 - d1)
    p = verts[e[:, 0]] + (verts[e[:, 1]] - verts[e[:, 0]]) * t[:, None]
    c = elbow + a * s * span
    q = p - c
    q = q[np.linalg.norm(q, axis=1) < 0.75 * span]      # this limb only
    return q


def section_stats(q, basis_u, basis_v, sectors=72):
    x, y = q @ basis_u, q @ basis_v
    cx, cy = (x.max() + x.min()) / 2, (y.max() + y.min()) / 2
    x, y = x - cx, y - cy
    ang, r = np.arctan2(y, x), np.hypot(x, y)
    if len(r) < 8:
        return None
    order = np.argsort(ang)                               # the cut is a polygon through the crossing points: read its radius at evenly spaced angles
    rad = np.interp(-np.pi + (np.arange(sectors) + 0.5) * 2 * np.pi / sectors, ang[order], r[order], period=2 * np.pi)
    f = np.fft.rfft(rad) / sectors
    amp = 2 * np.abs(f)
    mean = float(rad.mean())
    return {"mean_radius_mm": round(mean * 1000, 1), "width_mm": round(float(x.max() - x.min()) * 1000, 1), "depth_mm": round(float(y.max() - y.min()) * 1000, 1),
            "oval_h2_pct": round(float(amp[2] / mean * 100), 2),
            "broad_relief_h3_5_pct": round(float(np.sqrt((amp[3:6] ** 2).sum()) / mean * 100), 2),
            "fine_relief_h6_14_pct": round(float(np.sqrt((amp[6:15] ** 2).sum()) / mean * 100), 2),
            "phase_h": {str(h): round(float(np.degrees(np.angle(f[h])) / h), 1) for h in (3, 4, 5, 6, 7, 8)},
            "amp_h_pct": {str(h): round(float(amp[h] / mean * 100), 2) for h in (3, 4, 5, 6, 7, 8)}}


# ------------------------------------------------------------------------------------------------ rendering
def render(verts, tri, right, up, toward, centre, w_mm, h_mm, colour=(196, 170, 150)):
    """orthographic z-buffer render; `toward` points from the camera into the scene"""
    w, h = int(w_mm * PX_PER_MM), int(h_mm * PX_PER_MM)
    p = (verts - centre) * 1000.0
    x = p @ right * PX_PER_MM + w / 2
    y = -(p @ up) * PX_PER_MM + h / 2
    z = p @ toward
    fn = np.cross(verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]])
    vn = np.zeros_like(verts)
    for i in range(3):
        np.add.at(vn, tri[:, i], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    zbuf = np.full((h, w), np.inf)
    img = np.full((h, w, 3), 34, dtype=float)
    light = unit(-0.45 * right + 0.55 * up - 0.70 * toward)
    fill = unit(0.6 * right + 0.1 * up - 0.79 * toward)
    for t in tri:
        xs, ys = x[t], y[t]
        x0, x1 = int(max(np.floor(xs.min()), 0)), int(min(np.ceil(xs.max()), w - 1))
        y0, y1 = int(max(np.floor(ys.min()), 0)), int(min(np.ceil(ys.max()), h - 1))
        if x1 < x0 or y1 < y0:
            continue
        den = (ys[1] - ys[2]) * (xs[0] - xs[2]) + (xs[2] - xs[1]) * (ys[0] - ys[2])
        if abs(den) < 1e-9:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((ys[1] - ys[2]) * (gx - xs[2]) + (xs[2] - xs[1]) * (gy - ys[2])) / den
        l1 = ((ys[2] - ys[0]) * (gx - xs[2]) + (xs[0] - xs[2]) * (gy - ys[2])) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        if not inside.any():
            continue
        zz = l0 * z[t[0]] + l1 * z[t[1]] + l2 * z[t[2]]
        sub = zbuf[y0:y1 + 1, x0:x1 + 1]
        win = inside & (zz < sub)
        if not win.any():
            continue
        n = l0[..., None] * vn[t[0]] + l1[..., None] * vn[t[1]] + l2[..., None] * vn[t[2]]
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-12)
        facing = np.where((n @ toward) > 0, -1.0, 1.0)                     # two-sided
        lam = np.clip((n @ light) * facing, 0, 1) * 0.78 + np.clip((n @ fill) * facing, 0, 1) * 0.17 + 0.16
        shade = np.clip(lam, 0, 1.08)[..., None] * np.array(colour, dtype=float)
        sub[win] = zz[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = shade[win]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def label(im, text, sub=None):
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 34 if sub is None else 52], fill=(0, 0, 0))
    d.text((8, 6), text, fill=(255, 255, 255))
    if sub:
        d.text((8, 26), sub, fill=(200, 200, 200))
    return im


def main():
    rep = {"schema": "lead-c2-reference-prep/1", "candidate_sha256": CANDIDATE_SHA, "renderer": "software z-buffer in c2_reference_prep.py (orthographic, two lights, clay); NOT Blender, NOT a native render record",
           "inputs": {"arr_z4m.npz": sha(DIAG / "arr_z4m.npz"), "base.obj": sha(MH / "base.obj"),
                      "universal-male-young-maxmuscle-averageweight.target.gz": sha(MH / "universal-male-young-maxmuscle-averageweight.target.gz"), "LICENSE.ASSETS.md": sha(MH / "LICENSE.ASSETS.md")}}
    rest, tri, keep, pts = load_z4m()
    span = float(np.linalg.norm(WRIST - ELBOW))
    fz = frame(ELBOW, WRIST, pts["LeftIndexProximal"], pts["LeftLittleProximal"])
    a = fz[:, 0]
    # ---- join the arrays to the package's own measurements (they must describe the same surface)
    fwd = np.array([0.0, -1.0, 0.0])
    front_dir = unit(-fwd - ((-fwd) @ a) * a)            # camera looks along +Y made perpendicular to the forearm axis: the view nearest the avatar's front
    side_dir = np.cross(a, front_dir)
    checks = []
    measure = json.loads(Path("avatar-projects/lord-z/reference-package/evidence/forearm-left/measure.json").read_text(encoding="utf-8"))["Left"]
    z_sections = {}
    for row in measure["sections"]:
        s = row["s"]
        q = section(rest, tri, ELBOW, a, span, s)
        st = section_stats(q, side_dir, front_dir) if len(q) else None
        if st:
            z_sections[str(s)] = st
            girth_ratio = st["mean_radius_mm"] * 2 * np.pi / row["girth_mm"]
            checks.append({"s": s, "package_girth_mm": row["girth_mm"], "circle_of_mean_radius_mm": round(st["mean_radius_mm"] * 2 * np.pi, 1), "ratio": round(float(girth_ratio), 3)})
    rep["span_mm"] = round(span * 1000, 1)
    rep["join_to_package_measurements"] = {"what": "the same cuts recomputed from arr_z4m.npz; a circle through the mean radius must be close to the package's recorded girth (it is shorter than an outline with relief)",
                                           "rows": checks, "ok": bool(checks) and all(0.85 <= c["ratio"] <= 1.05 for c in checks if 0.0 <= c["s"] <= 1.0)}
    rep["z4m_sections"] = z_sections

    # ---- the CC0 reference, aligned: elbow on elbow, wrist on wrist, knuckle line on knuckle line
    mv, mt, mj = load_makehuman()
    fm = frame(mj["joint-l-elbow"], mj["joint-l-hand"], mj["joint-l-finger-2-1"], mj["joint-l-finger-5-1"])
    own_span = float(np.linalg.norm(mj["joint-l-hand"] - mj["joint-l-elbow"]))
    scale = span / own_span
    rot = fz @ fm.T
    ref = (mv - mj["joint-l-elbow"]) @ rot.T * scale + ELBOW
    rep["reference_alignment"] = {"own_span_model_units": round(own_span, 4), "uniform_scale": round(scale, 5), "rotation_det": round(float(np.linalg.det(rot)), 6),
                                  "wrist_residual_mm": round(float(np.linalg.norm((mj["joint-l-hand"] - mj["joint-l-elbow"]) @ rot.T * scale + ELBOW - WRIST)) * 1000, 3),
                                  "thumb_side_agrees": bool(((mj["joint-l-finger-1-1"] - mj["joint-l-hand"]) @ rot.T) @ (pts["LeftThumbProximal"] - WRIST) > 0)}
    sref = (ref - ELBOW) @ a / span
    dist = np.linalg.norm((ref - ELBOW) - np.outer((ref - ELBOW) @ a, a), axis=1)
    mkeep = (sref > -0.75) & (sref < 2.4) & (dist < 0.62 * span)
    r_sections = {}
    for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.93, 1.0):
        q = section(ref, mt, ELBOW, a, span, s)
        st = section_stats(q, side_dir, front_dir) if len(q) else None
        if st:
            r_sections[str(s)] = st
    rep["reference_sections_at_matched_span"] = r_sections
    common = [k for k in r_sections if k in z_sections and 0.1 <= float(k) <= 0.8]
    k_radial = float(np.mean([z_sections[k]["mean_radius_mm"] / r_sections[k]["mean_radius_mm"] for k in common]))
    rep["proportion"] = {"stations": common, "lord_z_mean_radius_over_reference_mean_radius": {k: round(z_sections[k]["mean_radius_mm"] / r_sections[k]["mean_radius_mm"], 2) for k in common},
                         "single_radial_factor_used_for_view_C": round(k_radial, 3),
                         "lord_z_width_over_span": {k: round(z_sections[k]["width_mm"] / (span * 1000), 3) for k in ("0.0", "0.5", "1.0") if k in z_sections},
                         "reference_width_over_span": {k: round(r_sections[k]["width_mm"] / (span * 1000), 3) for k in ("0.5", "1.0") if k in r_sections},
                         "meaning": "a human forearm fitted to Lord Z's elbow-to-wrist span is this many times thinner; any human reference must be stretched across the axis (or equivalently shortened along it) by about this factor to fit. The span is protected, so this is a proportion conflict to disclose, not to resolve by changing length."}
    along = np.outer((ref - ELBOW) @ a, a)
    ref_c = ELBOW + along + ((ref - ELBOW) - along) * k_radial

    # ---- the public-domain sculpture scan: elbow on elbow, wrist on wrist, the wide axis of its wrist (thumb side signed) on Lord Z's
    sv, stri, s_elbow, s_wrist = load_smk()
    # the arm alone: weld the triangle soup, crop a generous cylinder about the eye-read axis, keep the connected piece that holds the mid-forearm (the torso and hip pieces fall away)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    uniq, inv = np.unique(np.round(sv * 1e6).astype(np.int64), axis=0, return_inverse=True)
    sv, stri = uniq / 1e6, inv.reshape(-1)[stri]
    a0, sp0 = unit(s_wrist - s_elbow), float(np.linalg.norm(s_wrist - s_elbow))
    t0 = (sv - s_elbow) @ a0 / sp0
    d0 = np.linalg.norm((sv - s_elbow) - np.outer((sv - s_elbow) @ a0, a0), axis=1)
    inside = (t0 > -0.40) & (t0 < 1.75) & (d0 < 0.30 * sp0)
    stri = stri[inside[stri].all(1)]
    e = np.concatenate([stri[:, [0, 1]], stri[:, [1, 2]]])
    ncomp, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(sv), len(sv))), directed=False)
    mid = s_elbow + a0 * sp0 * 0.5
    used = np.unique(stri)
    seed = used[np.argmin(np.linalg.norm(sv[used] - mid, axis=1))]
    stri = stri[lab[stri[:, 0]] == lab[seed]]
    for _ in range(2):                                   # wrist = narrowest section just above the hand, along the current axis
        sa, sspan = unit(s_wrist - s_elbow), float(np.linalg.norm(s_wrist - s_elbow))
        cand = np.arange(0.84, 1.10, 0.01)
        rad, cen = [], []
        for t_ in cand:
            q = limb_cut(sv, stri, s_elbow, sa, sspan, t_)
            rad.append(np.linalg.norm(q - (q.max(0) + q.min(0)) / 2, axis=1).mean() if len(q) > 8 else np.inf)
            cen.append((q.max(0) + q.min(0)) / 2 if len(q) > 8 else np.zeros(3))
        i = int(np.argmin(rad))
        s_wrist = s_elbow + sa * sspan * cand[i] + cen[i]
    q0 = limb_cut(sv, stri, s_elbow, sa, sspan, 0.0)
    s_elbow = s_elbow + (q0.max(0) + q0.min(0)) / 2      # elbow level as read by eye, centred in its own section
    sa, sspan = unit(s_wrist - s_elbow), float(np.linalg.norm(s_wrist - s_elbow))
    k_scan = wide_dir(limb_cut(sv, stri, s_elbow, sa, sspan, 0.95), np.array([0.0, -1.0, 0.0]))        # the statue faces -Y; a relaxed hanging arm carries the thumb forward
    k_z = wide_dir(limb_cut(rest, tri, ELBOW, a, span, 0.93), pts["LeftThumbProximal"] - WRIST)
    fz2, fs = frame_from_dir(ELBOW, WRIST, k_z), frame_from_dir(s_elbow, s_wrist, k_scan)
    rot_s, scale_s = fz2 @ fs.T, span / sspan
    scan = (sv - s_elbow) @ rot_s.T * scale_s + ELBOW
    sd = np.linalg.norm((scan - ELBOW) - np.outer((scan - ELBOW) @ a, a), axis=1)
    ss = (scan - ELBOW) @ a / span
    stri_arm = stri
    scan_sections = {}
    for s_ in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.93, 1.0):
        q = limb_cut(scan, stri, ELBOW, a, span, s_)
        st = section_stats(q, side_dir, front_dir) if len(q) else None
        if st:
            scan_sections[str(s_)] = st
    common_s = [k for k in scan_sections if k in z_sections and 0.1 <= float(k) <= 0.8]
    k_scan_radial = float(np.mean([z_sections[k]["mean_radius_mm"] / scan_sections[k]["mean_radius_mm"] for k in common_s]))
    along_s = np.outer((scan - ELBOW) @ a, a)
    scan_e = ELBOW + along_s + ((scan - ELBOW) - along_s) * k_scan_radial
    rep["inputs"]["smk-doryphoros.stl"] = sha(SMK / "smk-doryphoros.stl")
    rep["inputs"]["KAS11.record.json"] = sha(SMK / "KAS11.record.json")
    rep["scan_reference"] = {"what": "SMK Open (Statens Museum for Kunst) KAS11, plaster cast of the Doryphoros, 3D scan; public domain per the record of the museum; its hanging right arm, mirrored for a left arm",
                             "landmarks_print_scale_mm": {"elbow_read_by_eye": list(SMK_ELBOW_MM), "wrist_read_by_eye": list(SMK_WRIST_MM), "elbow_used_mirrored": [round(float(x) * 1000, 2) for x in s_elbow],
                                                          "wrist_used_mirrored": [round(float(x) * 1000, 2) for x in s_wrist]},
                             "landmark_uncertainty": "the elbow level is read by eye from renders (about +/- 5 % of the span); the wrist is the narrowest section above the hand; a sculpture has no joints",
                             "own_span_print_scale_mm": round(sspan * 1000, 2), "uniform_scale_to_lord_z_span": round(scale_s, 3), "rotation_det": round(float(np.linalg.det(rot_s)), 6),
                             "sections_at_matched_span": scan_sections,
                             "lord_z_mean_radius_over_scan_mean_radius": {k: round(z_sections[k]["mean_radius_mm"] / scan_sections[k]["mean_radius_mm"], 2) for k in common_s},
                             "single_radial_factor_used_for_view_E": round(k_scan_radial, 3), "triangles_in_arm_crop": int(len(stri_arm)),
                             "triangles_between_elbow_and_wrist": int(((ss[stri_arm] > 0) & (ss[stri_arm] < 1)).all(1).sum())}

    tri_pts = sv[stri].astype("<f4")                     # the arm crop alone, in the scan's own print-scale metres, mirrored: a small file a package can bind
    nrm = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)).astype("<f4")
    rec = np.zeros(len(tri_pts), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = nrm, tri_pts
    crop = OUT / "smk_kas11_arm_crop_mirrored.stl"
    crop.write_bytes(b"SMK Open KAS11 Doryphoros cast, hanging arm crop, mirrored, metres at print scale".ljust(80, b" ") + len(rec).to_bytes(4, "little") + rec.tobytes())
    rep["scan_reference"]["arm_crop"] = {"file": crop.name, "sha256": sha(crop), "triangles": int(len(rec)), "units": "metres at the scan's print scale (the statue is 0.13 m tall in the file), X mirrored"}

    # ---- rest rotation of the reference by the package's own method (wide axis at the elbow against the wide axis at the wrist)
    def wide_axis(verts_, tri_, s):
        q = limb_cut(verts_, tri_, ELBOW, a, span, s)
        xy = np.stack([q @ side_dir, q @ front_dir], 1)
        xy -= (xy.max(0) + xy.min(0)) / 2
        best = max(range(0, 180, 2), key=lambda d_: np.ptp(xy @ np.array([np.cos(np.radians(d_)), np.sin(np.radians(d_))])))
        return best
    def turn(verts_, tri_):
        d_ = (wide_axis(verts_, tri_, 0.93) - wide_axis(verts_, tri_, 0.0)) % 180
        return int(min(d_, 180 - d_))
    rep["rest_rotation_wide_axis_elbow_to_wrist_deg"] = {"lord_z_from_arrays": turn(rest, tri), "package_value": measure["rest_rotation"]["surface_only_elbow_wide_to_wrist_wide_deg"],
                                                         "makehuman_reference": turn(ref, mt), "scan_reference": turn(scan, stri_arm),
                                                         "note": "unsigned, 2 degree search step, read from the widest extent of the cut at the elbow and at 0.93 of the span; coarse (a wide axis means little where a cut is nearly round). "
                                                                 "The wrist end of each reference was turned onto the candidate, so any difference sits at its elbow end"}

    # ---- renders
    centre = ELBOW + a * span * 0.72
    h_mm, w_mm = span * 1000 * 2.75, 230.0
    dirs = {"front": front_dir, "outer": -side_dir if (side_dir @ np.array([1.0, 0, 0])) > 0 else side_dir}
    dirs["back"], dirs["inner"] = -dirs["front"], -dirs["outer"]
    up = -a
    meshes = {"A": (rest, tri[keep[tri].all(1)], (150, 132, 176), "A  CURRENT z4m LEFT ARM - rest geometry only (clay)", "no normal map, no texture; unchanged candidate"),
              "B": (ref, mt[mkeep[mt].all(1)], (198, 172, 150), "B  CC0 SKIN-COVERED REFERENCE - span matched, true human proportion", "MakeHuman max-muscle; NOT Lord Z, NOT a target"),
              "C": (ref_c, mt[mkeep[mt].all(1)], (198, 172, 150), "C  SAME REFERENCE x%.2f ACROSS THE AXIS (girth matched)" % k_radial, "proportion-matched REFERENCE; NOT a target, nothing applied"),
              "D": (scan, stri_arm, (205, 196, 180), "D  SCULPTURE SCAN (SMK KAS11, public domain) - span matched", "true proportion; mirrored right arm; NOT Lord Z, NOT a target"),
              "E": (scan_e, stri_arm, (205, 196, 180), "E  SAME SCAN x%.2f ACROSS THE AXIS (girth matched)" % k_scan_radial, "proportion-matched REFERENCE; NOT a target, nothing applied")}
    files = {}
    for view in VIEWS:
        toward = dirs[view]
        right = np.cross(up, toward)                     # screen right for a camera looking along `toward` with `up` up
        right = -right
        panels = []
        for key, (v_, t_, col, text, sub) in meshes.items():
            im = render(v_, t_, right, up, toward, centre, w_mm, h_mm, col)
            d = ImageDraw.Draw(im)
            for s_, name in ((0.0, "elbow joint"), (1.0, "wrist joint")):
                yy = int(h_mm * PX_PER_MM / 2 - ((ELBOW + a * span * s_ - centre) @ up) * 1000 * PX_PER_MM)
                d.line([0, yy, 26, yy], fill=(255, 220, 0), width=2)
                d.text((30, yy - 6), name, fill=(255, 220, 0))
            label(im, text, sub)
            if key != "C":
                panels.append(im)
            single = OUT / ("offline_%s_%s.png" % (key, view))
            im.save(single)
            files[single.name] = sha(single)
        sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * 2, panels[0].height + 30), (0, 0, 0))
        xoff = 0
        for p in panels:
            sheet.paste(p, (xoff, 30))
            xoff += p.width + 8
        ImageDraw.Draw(sheet).text((8, 8), "VIEW %s (perpendicular to the left forearm axis; elbow up) - offline software render, reference preparation only" % view.upper(), fill=(255, 255, 255))
        sp = OUT / ("offline_SHEET_%s.png" % view)
        sheet.save(sp)
        files[sp.name] = sha(sp)
    rep["views"] = {"definition": "four directions perpendicular to the elbow-to-wrist axis at 90 degree steps; 'front' is the one nearest the avatar's front (-Y), 'outer' the one nearest +X (the left side); elbow at the top",
                    "files": files}
    (OUT / "c2_reference_prep.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: rep[k] for k in ("span_mm", "reference_alignment", "proportion", "scan_reference", "rest_rotation_wide_axis_elbow_to_wrist_deg")}, indent=1))
    return 0 if rep["join_to_package_measurements"]["ok"] and rep["reference_alignment"]["thumb_side_agrees"] else 1


if __name__ == "__main__":
    sys.exit(main())
