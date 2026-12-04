"""C2 reference gathering, round 2, OFFLINE (numpy, scipy, PIL; no Blender, no Unity, nothing written to the avatar).

Examines a second public-domain sculpture scan (SMK Open KAS224, cast of the Lansdowne Herakles: a muscular arm hanging straight and FREE of the body) as a 3D reference
surface for the Lord Z left forearm, beside the first one (KAS11) and the unchanged arm, from the same four cameras.  Also crops the one inner-side drawing found in the
Richer plates already on disk (Pl. 104 fig. 3).  Reuses the functions of round 1 (lead-c2-preparation/c2_reference_prep.py) unchanged.

Usage: python -B c2_reference_prep_r2.py <KAS224 stl>      (the smaller or the dense file of the same object)
Software renders made here are reference views: never captures of a result, never a native render record."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

OUT = Path(__file__).resolve().parent
R1 = OUT.parent / "lead-c2-preparation"
spec = importlib.util.spec_from_file_location("prep", R1 / "c2_reference_prep.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
R3 = P.BUILDS / "_avatar/lord-z-ship-z4m/forearm-reference-r3"
ELBOW_MM, WRIST_MM = (9.9, 2.0, 81.0), (7.5, -7.3, 62.5)      # KAS224 hanging RIGHT arm, read by eye from four renders (print-scale mm); about +/- 5 % of the span
VIEWS = P.VIEWS


def load_stl(path):
    b = Path(path).read_bytes()
    n = int.from_bytes(b[80:84], "little")
    assert len(b) == 84 + 50 * n, "incomplete STL (%d bytes for %d triangles)" % (len(b), n)
    rec = np.frombuffer(b, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    v = rec["v"].reshape(-1, 3).astype(float) / 1000.0
    tri = np.arange(len(v)).reshape(-1, 3)[:, ::-1].copy()        # mirrored below: winding reversed
    v[:, 0] *= -1.0
    return v, tri, n


def arm_only(v, tri, elbow, wrist):
    a0, sp0 = P.unit(wrist - elbow), float(np.linalg.norm(wrist - elbow))
    t0 = (v - elbow) @ a0 / sp0
    d0 = np.linalg.norm((v - elbow) - np.outer((v - elbow) @ a0, a0), axis=1)
    inside = (t0 > -0.45) & (t0 < 1.45) & (d0 < 0.30 * sp0)
    tri = tri[inside[tri].all(1)]
    used, inv = np.unique(tri, return_inverse=True)
    pts = v[used]
    uniq, inv2 = np.unique(np.round(pts * 1e7).astype(np.int64), axis=0, return_inverse=True)
    v2, tri2 = uniq / 1e7, inv2.reshape(-1)[inv.reshape(-1, 3)]
    e = np.concatenate([tri2[:, [0, 1]], tri2[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v2), len(v2))), directed=False)
    seed = int(np.argmin(np.linalg.norm(v2 - (elbow + a0 * sp0 * 0.5), axis=1)))
    arm = lab[tri2[:, 0]] == lab[seed]
    t2 = (v2 - elbow) @ a0 / sp0
    mid = ((t2[tri2] > 0.0) & (t2[tri2] < 1.0)).all(1)
    return v2, tri2[arm], {"triangles_in_cylinder_between_elbow_and_wrist": int(mid.sum()), "of_which_not_part_of_the_arm": int((mid & ~arm).sum())}


def main():
    stl = Path(sys.argv[1])
    prep1 = json.loads((R1 / "c2_reference_prep.json").read_text(encoding="utf-8"))
    rest, tri, keep, pts = P.load_z4m()
    ELBOW, WRIST = P.ELBOW, P.WRIST
    span = float(np.linalg.norm(WRIST - ELBOW))
    a = P.unit(WRIST - ELBOW)
    fwd = np.array([0.0, -1.0, 0.0])
    front_dir = P.unit(-fwd - ((-fwd) @ a) * a)
    side_dir = np.cross(a, front_dir)
    mir = np.array([-1.0, 1.0, 1.0])
    sv, stri, n_total = load_stl(stl)
    s_elbow, s_wrist = np.array(ELBOW_MM) / 1000.0 * mir, np.array(WRIST_MM) / 1000.0 * mir
    sv, stri, free = arm_only(sv, stri, s_elbow, s_wrist)
    for _ in range(2):                                           # wrist = narrowest section just above the hand
        sa, sspan = P.unit(s_wrist - s_elbow), float(np.linalg.norm(s_wrist - s_elbow))
        cand = np.arange(0.84, 1.10, 0.01)
        rad, cen = [], []
        for t_ in cand:
            q = P.limb_cut(sv, stri, s_elbow, sa, sspan, t_)
            rad.append(np.linalg.norm(q - (q.max(0) + q.min(0)) / 2, axis=1).mean() if len(q) > 8 else np.inf)
            cen.append((q.max(0) + q.min(0)) / 2 if len(q) > 8 else np.zeros(3))
        i = int(np.argmin(rad))
        s_wrist = s_elbow + sa * sspan * cand[i] + cen[i]
    q0 = P.limb_cut(sv, stri, s_elbow, sa, sspan, 0.0)
    s_elbow = s_elbow + (q0.max(0) + q0.min(0)) / 2
    sa, sspan = P.unit(s_wrist - s_elbow), float(np.linalg.norm(s_wrist - s_elbow))
    # the hand of this statue shows its back to the front: the thumb side of the wrist points toward the body.  The body is at +X in the file, -X after mirroring.
    k_scan = P.wide_dir(P.limb_cut(sv, stri, s_elbow, sa, sspan, 0.95), np.array([-1.0, 0.0, 0.0]))
    k_z = P.wide_dir(P.limb_cut(rest, tri, ELBOW, a, span, 0.93), pts["LeftThumbProximal"] - WRIST)
    fz2, fs = P.frame_from_dir(ELBOW, WRIST, k_z), P.frame_from_dir(s_elbow, s_wrist, k_scan)
    rot, scale = fz2 @ fs.T, span / sspan
    scan = (sv - s_elbow) @ rot.T * scale + ELBOW
    ss = (scan - ELBOW) @ a / span
    z_sections = prep1["z4m_sections"]
    sections = {}
    for s_ in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.93, 1.0):
        q = P.limb_cut(scan, stri, ELBOW, a, span, s_)
        st = P.section_stats(q, side_dir, front_dir) if len(q) else None
        if st:
            sections[str(s_)] = st
    common = [k for k in sections if k in z_sections and 0.1 <= float(k) <= 0.8]
    ratio = {k: round(z_sections[k]["mean_radius_mm"] / sections[k]["mean_radius_mm"], 2) for k in common}
    k_radial = float(np.mean(list(ratio.values())))
    along = np.outer((scan - ELBOW) @ a, a)
    scan_g = ELBOW + along + ((scan - ELBOW) - along) * k_radial

    def wide_axis(verts_, tri_, s):
        q = P.limb_cut(verts_, tri_, ELBOW, a, span, s)
        xy = np.stack([q @ side_dir, q @ front_dir], 1)
        xy -= (xy.max(0) + xy.min(0)) / 2
        return max(range(0, 180, 2), key=lambda d_: np.ptp(xy @ np.array([np.cos(np.radians(d_)), np.sin(np.radians(d_))])))

    def turn(verts_, tri_):
        d_ = (wide_axis(verts_, tri_, 0.93) - wide_axis(verts_, tri_, 0.0)) % 180
        return int(min(d_, 180 - d_))

    between = int(((ss[stri] > 0) & (ss[stri] < 1)).all(1).sum())
    edge = np.linalg.norm(scan[stri[:, 0]] - scan[stri[:, 1]], axis=1)
    rep = {"schema": "lead-c2-reference-prep/2", "candidate_sha256": P.CANDIDATE_SHA, "renderer": "software z-buffer of c2_reference_prep.py (round 1), reused; NOT Blender, NOT a native render record",
           "inputs": {stl.name: P.sha(stl), "KAS224.record.json": P.sha(R3 / "smk-open/KAS224.record.json"), "round_1_report": P.sha(R1 / "c2_reference_prep.json"), "arr_z4m.npz": P.sha(P.DIAG / "arr_z4m.npz")},
           "scan": {"what": "SMK Open (Statens Museum for Kunst) KAS224, plaster cast of the Lansdowne Herakles, 3D scan; public domain per the museum's record; its hanging right arm, mirrored for a left arm",
                    "file_triangles_whole_statue": n_total, "triangles_in_arm_crop": int(len(stri)), "triangles_between_elbow_and_wrist": between,
                    "median_edge_mm_at_lord_z_scale": round(float(np.median(edge)) * 1000, 2),
                    "landmarks_print_scale_mm": {"elbow_read_by_eye": list(ELBOW_MM), "wrist_read_by_eye": list(WRIST_MM), "elbow_used_mirrored": [round(float(x) * 1000, 2) for x in s_elbow],
                                                 "wrist_used_mirrored": [round(float(x) * 1000, 2) for x in s_wrist]},
                    "landmark_uncertainty": "the elbow level is read by eye (about +/- 5 % of the span); the wrist is the narrowest section above the hand; a sculpture has no joints",
                    "uniform_scale_to_lord_z_span": round(scale, 3), "rotation_det": round(float(np.linalg.det(rot)), 6), "sections_at_matched_span": sections,
                    "lord_z_mean_radius_over_scan_mean_radius": ratio, "single_radial_factor_used_for_girth_view": round(k_radial, 3),
                    "free_of_the_body": {**free, "meaning": "inside a cylinder of 0.30 x span about the eye-read axis, between elbow and wrist: how many triangles belong to anything other than the arm (torso, hip, strut, drapery). 0 = the forearm is free all round"}},
           "rest_rotation_wide_axis_elbow_to_wrist_deg": {"lord_z_from_arrays": turn(rest, tri), "package_value": 65.9, "kas224": turn(scan, stri), "kas11_round_1": prep1["rest_rotation_wide_axis_elbow_to_wrist_deg"]["scan_reference"],
                                                         "note": "unsigned, 2 degree step, coarse (see round 1)"},
           "round_1_kas11": {"triangles_between_elbow_and_wrist": prep1["scan_reference"]["triangles_between_elbow_and_wrist"], "lord_z_mean_radius_over_scan_mean_radius": prep1["scan_reference"]["lord_z_mean_radius_over_scan_mean_radius"]}}
    # the arm crop alone, in the file's own print-scale metres, mirrored
    tp = sv[stri].astype("<f4")
    nrm = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
    nrm = (nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-20)).astype("<f4")
    rec = np.zeros(len(tp), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = nrm, tp
    crop = OUT / "smk_kas224_arm_crop_mirrored.stl"
    crop.write_bytes(b"SMK Open KAS224 Lansdowne Herakles cast, hanging arm crop, mirrored, metres at print scale".ljust(80, b" ")[:80] + len(rec).to_bytes(4, "little") + rec.tobytes())
    rep["scan"]["arm_crop"] = {"file": crop.name, "sha256": P.sha(crop), "triangles": int(len(rec))}

    # ---- renders: A current | D KAS11 (round 1 image) | F KAS224 span matched | G KAS224 girth matched
    centre = ELBOW + a * span * 0.72
    h_mm, w_mm = span * 1000 * 2.75, 230.0
    dirs = {"front": front_dir, "outer": -side_dir if (side_dir @ np.array([1.0, 0, 0])) > 0 else side_dir}
    dirs["back"], dirs["inner"] = -dirs["front"], -dirs["outer"]
    up = -a
    P.PX_PER_MM = 3.0
    files = {}
    for view in VIEWS:
        toward = dirs[view]
        right = -np.cross(up, toward)
        panels = [Image.open(R1 / ("offline_A_%s.png" % view)).convert("RGB"), Image.open(R1 / ("offline_D_%s.png" % view)).convert("RGB")]
        for key, verts_, text, sub in (("F", scan, "F  SCULPTURE SCAN (SMK KAS224 Herakles, public domain) - span matched", "true proportion; mirrored right arm; NOT Lord Z, NOT a target"),
                                       ("G", scan_g, "G  SAME SCAN x%.2f ACROSS THE AXIS (girth matched)" % k_radial, "proportion-matched REFERENCE; NOT a target, nothing applied")):
            im = P.render(verts_, stri, right, up, toward, centre, w_mm, h_mm, (205, 196, 180))
            d = ImageDraw.Draw(im)
            for s_, name in ((0.0, "elbow joint"), (1.0, "wrist joint")):
                yy = int(h_mm * P.PX_PER_MM / 2 - ((ELBOW + a * span * s_ - centre) @ up) * 1000 * P.PX_PER_MM)
                d.line([0, yy, 26, yy], fill=(255, 220, 0), width=2)
                d.text((30, yy - 6), name, fill=(255, 220, 0))
            P.label(im, text, sub)
            single = OUT / ("offline_%s_%s.png" % (key, view))
            im.save(single)
            files[single.name] = P.sha(single)
            panels.append(im)
        sheet = Image.new("RGB", (sum(p.width for p in panels) + 8 * 3, panels[0].height + 30), (0, 0, 0))
        x = 0
        for p in panels:
            sheet.paste(p, (x, 30))
            x += p.width + 8
        ImageDraw.Draw(sheet).text((8, 8), "VIEW %s (perpendicular to the left forearm axis; elbow up) - offline software render, reference gathering round 2" % view.upper(), fill=(255, 255, 255))
        sp = OUT / ("offline_R2_SHEET_%s.png" % view)
        sheet.save(sp)
        files[sp.name] = P.sha(sp)
    # close-ups of the two sides in question, at twice the scale, forearm only
    P.PX_PER_MM = 6.5
    for view in ("inner", "outer"):
        toward = dirs[view]
        right = -np.cross(up, toward)
        fore = stri[((ss[stri] > -0.2) & (ss[stri] < 1.2)).all(1)]
        im = P.render(scan, fore, right, up, toward, ELBOW + a * span * 0.5, 110.0, span * 1000 * 1.45, (205, 196, 180))
        P.label(im, "KAS224 %s CLOSE-UP, span matched (reference; NOT a target)" % view.upper())
        cp = OUT / ("offline_F_%s_closeup.png" % view)
        im.save(cp)
        files[cp.name] = P.sha(cp)
    rep["views"] = {"definition": prep1["views"]["definition"], "files": files}

    # ---- the one inner-side drawing found in the plates already on disk: Richer Pl. 104 fig. 3 (flexed arm, 'Plan interne')
    plate = R3 / "richer-1890-ia/hires/t_0139.jpg"
    if plate.is_file():
        h = Image.open(plate)
        s = h.width / 1400.0
        fig = h.crop((int(800 * s), int(412 * s), int(1072 * s), int(640 * s)))
        fp = OUT / "richer1890_pl104_fig3_inner_flexed.png"
        fig.save(fp)
        rep["richer_pl104_fig3"] = {"file": fp.name, "sha256": P.sha(fp), "plate_scan_sha256": P.sha(plate), "size": list(fig.size),
                                    "caption_on_the_plate": "Fig. 3. - Flexion a angle aigu (Plan interne).", "not_mirrored": True}
    (OUT / "c2_reference_prep_r2.json").write_text(json.dumps(rep, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: rep[k] for k in ("scan", "rest_rotation_wide_axis_elbow_to_wrist_deg", "round_1_kas11")}, indent=1)[:3500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
