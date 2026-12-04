"""Measure the sculpt's own shoulder / elbow / wrist, both arms, both surfaces.

    python -m tools.af.arm_landmarks --out <dir>

Inputs (read only): the certified B12 skin export (candidate body + cuffs +
bone rests) and the approved Meshy source mesh, registered by the matched-view
translation (validated here, residual reported). NO weights and NO bones are
used to MEASURE a landmark; bones seed the search tube and are the ruler the
result is compared with. Method and rules: `factory/limbs/landmarks.py`,
`landmark_cues.py`.

Coordinate: `s` = arc length in mm from the UpperArm bone head along the
polyline UpperArm -> LowerArm -> Hand heads (the rig's own arm), so a bone
joint and a surface station are the same kind of number.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from factory.limbs import landmarks as lm
from factory.limbs import landmark_cues as cues

SKIN = Path("builds/_work/lord-z-replay-r1/b10-skin")
TRANSLATION_M = (0.0001037, 0.1243257, 0.9508962)      # source + t = candidate frame
TUBE_B = 95.0         # mm, tube around the surface's own centreline (stage B)
TUBE = 90.0            # mm, isolation tube radius around the bone polyline
STEP = 3.0             # mm, station spacing along the surface centreline
CUFF_GUARD = 12.0      # mm: stations within this of the cuff rim are not elbow evidence


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_inputs(skin_dir: Path):
    z = np.load(skin_dir / "b49d6ae0-skin.npz")
    meta = json.loads((skin_dir / "b49d6ae0-skin.json").read_text())
    bones = meta["bones"]
    if isinstance(bones, str):
        import ast
        bones = ast.literal_eval(bones)
    return z, bones


def bone_head(z, bones, name):
    return np.asarray(z["bone_rest_world"][bones.index(name)])[:3, 3] * 1000.0


def registration_residual(cand_v, src_v, side_sign):
    """Nearest-surface residual of candidate arm/torso vertices against the
    registered source (vertex-to-vertex on a ~1 mm-spaced source: an upper
    bound). Returns percentiles and the mean residual VECTOR (translation
    error) in mm."""
    from scipy.spatial import cKDTree
    tree = cKDTree(src_v)
    out = {}
    for label, m in (("arm", (side_sign * cand_v[:, 0] > 300) & (side_sign * cand_v[:, 0] < 440)
                      & (cand_v[:, 2] > 1000) & (cand_v[:, 2] < 1200)),
                     ("torso", (np.abs(cand_v[:, 0]) < 150) & (cand_v[:, 2] > 1100) & (cand_v[:, 2] < 1400))):
        if not m.any():
            out[label] = None
            continue
        d, i = tree.query(cand_v[m])
        out[label] = {"n": int(m.sum()),
                      "median_mm": float(np.median(d)), "p90_mm": float(np.percentile(d, 90)),
                      "p99_mm": float(np.percentile(d, 99)), "max_mm": float(d.max()),
                      "mean_vector_mm": (src_v[i] - cand_v[m]).mean(axis=0).tolist()}
    return out


def crop(V, F, polyline, radius):
    d = lm.polyline_coordinate(V, polyline)[1]
    near = d < radius
    remap = -np.ones(len(V), dtype=np.int64)
    remap[near] = np.arange(near.sum())
    keep = near[F].all(axis=1)
    return V[near], remap[F[keep]]


def measure(V, F, polyline, extra_mesh=None, label="", sign=1.0):
    """Stations for ONE arm on ONE surface: the free tube (stage A), the
    shoulder gap, then the arm cut at the axilla plane (stage B).
    `extra_mesh` = (V, F) of a garment shell (candidate cuff) for the
    OUTER-ENVELOPE profile."""
    total = float(np.linalg.norm(np.diff(polyline, axis=0), axis=1).sum())
    Vc, Fc = crop(V, F, polyline, 230.0)
    isoA = lm.isolate_arm(Vc, Fc, polyline, TUBE, 0.4, proximal_cut_s=-30, distal_end_s=total + 45)
    stA = lm.census_along_arm(Vc, Fc, isoA.mask, polyline, 60.0, total + 40.0, step=STEP)
    good = [s for s in stA if s.valid]

    def axis_from(lo, hi):
        w = [s for s in good if lo <= s.s_ref <= hi]
        C = np.array([s.centre for s in w])
        c = C.mean(axis=0)
        d = np.linalg.svd(C - c)[2][0]
        d = d if d @ (C[-1] - C[0]) > 0 else -d
        return w[0].centre, d
    c0, ax = axis_from(70, 110)
    res = {"label": label, "seed": {
        "how": isoA.seed_how, "tube_radius_mm": TUBE, "vertices_stageA": isoA.vertex_count,
        "free_tube_axis_start": c0.tolist(), "free_tube_axis_dir": ax.tolist()}}
    # ---- axilla: front-silhouette gap (primary) and the ring sweep (second cue)
    Vs = Vc.copy()
    Vs[:, 0] *= sign
    gap = lm.silhouette_gap_apex(Vs, (300.0, 1000.0), slab_centre=float(c0[1]), slab_half=70.0,
                                 cell=3.0, x_range=(100.0, 520.0), z_range=(900.0, 1420.0))
    near = (np.abs(Vs[:, 0] - gap[0][0]) < 5) & (np.abs(Vc[:, 2] - gap[0][1]) < 5) if gap[0] else None
    y_med = float(np.median(Vc[near, 1])) if near is not None and near.any() else float(c0[1])
    apex = np.array([sign * gap[0][0], y_med, gap[0][1]]) if gap[0] else None
    ring = lm.find_axilla(Vc, Fc, c0, ax)
    res["axilla"] = {
        "silhouette_gap": {"apex": apex.tolist() if apex is not None else None, "ok": bool(gap[2]),
                           "reason": gap[3], "cells": gap[1],
                           "apex_s": float(lm.polyline_overshoot(apex, polyline)[0]) if apex is not None else None,
                           "method": "front (x,z) silhouette of the y-slab; empty cells connected to a point "
                                     "below the arm; highest cell = apex"},
        "ring_sweep": {"status": ring.status, "reason": ring.reason,
                       "apex": ring.apex.tolist() if ring.apex is not None else None,
                       "apex_s": float(lm.polyline_overshoot(ring.apex, polyline)[0]) if ring.apex is not None else None,
                       "note": "underside hull-concavity sweep perpendicular to the free-tube axis; on this "
                               "mesh it is triggered by a garment band lip and is NOT the axilla (see report)"}}
    plane_pt = apex if apex is not None else c0
    k_apex = float((c0 - plane_pt) @ ax)
    seedB = np.array([c0 - ax * max(k_apex, 0.0)] + [c0] + [s.centre for s in good[::8]] + [good[-1].centre])
    isoB = lm.isolate_arm(Vc, Fc, seedB, TUBE_B, 0.5, cut_plane=(plane_pt, ax))
    res["seed"]["vertices_armB"] = isoB.vertex_count
    res["seed"]["armB_how"] = ("tube of radius %g mm around the stage-A surface centreline extended along the axis to the axilla "
                               "plane, cut by the plane through the axilla apex perpendicular to the free-tube axis; "
                               "grown by mesh edges from the vertex nearest its midpoint" % TUBE_B)
    ks = np.arange(0.0, max(k_apex - 6.0, 0.0), STEP)[::-1]
    pts0 = [c0 - ax * k for k in ks] + [s.centre for s in stA]
    t0 = [ax for _ in ks] + [s.tangent for s in stA]
    stB = lm.census_from_points(Vc, Fc, polyline, np.array(pts0), np.array(t0), mask=isoB.mask, step=STEP)
    arm_faces = lm.submesh_faces(Fc, isoB.mask)
    out = {"skin": stB}
    if extra_mesh is not None:
        cv, cf = extra_mesh
        Vj = np.vstack([Vc, cv])
        Fj = np.vstack([arm_faces, cf + len(Vc)])
        out["outer"] = lm.outer_envelope_stations(Vj, Fj, stB)
    return res, out, Vc, Fc, isoB.mask, (c0, ax)


# --------------------------------------------------------------------------
# cue analysis on a station set
# --------------------------------------------------------------------------

def arrays(stations):
    s = np.array([x.s_ref for x in stations])
    per = np.array([x.perimeter for x in stations])
    ok = np.array([x.valid for x in stations])
    return s, per, ok


def detect_rim(stations, hint_s, window=25.0):
    """Cuff/bracer proximal rim on a surface that has the garment IN the mesh:
    the station of the steepest girth rise within +-window of the hint. Returns
    (s, rise_mm_per_mm, note)."""
    s, per, ok = arrays(stations)
    m = ok & (np.abs(s - hint_s) <= window)
    idx = np.flatnonzero(m)
    if idx.size < 4:
        return None, None, "too few valid stations near the hint"
    g = np.gradient(per[idx], s[idx])
    j = int(np.argmax(g))
    return float(s[idx][j]), float(g[j]), ""


def u_to_s(stations, plane, u):
    """Map a bend-plane chord coordinate u to the common ruler by the station centres."""
    uc = np.array([(x.centre - plane.origin) @ plane.chord for x in stations])
    sc = np.array([x.s_ref for x in stations])
    o = np.argsort(uc)
    return float(np.interp(u, uc[o], sc[o]))


def elbow_cues(vis, rim_s, polyline, *, s_min=70.0, wrist_s=None, label=""):
    """All elbow cues for one arm on one visible-outline station set."""
    s, per, ok = arrays(vis)
    out = {"rim_s": rim_s, "guard_mm": CUFF_GUARD}
    excl = s >= rim_s - CUFF_GUARD
    eligible = ok & (s >= s_min)
    # (a) girth waist, with and without the garment band excluded
    a_all = cues.waist_minimum(s[eligible], per[eligible], ok[eligible], name="a.girth-waist[unrestricted]")
    a_ex = cues.waist_minimum(s[eligible], per[eligible], ok[eligible],
                              name="a.girth-waist[cuff-band-excluded]", exclude=excl[eligible])
    out["a_all"], out["a_excl"] = a_all, a_ex
    # bare-arm stations for the geometric cues
    bare = [x for x in vis if x.valid and s_min <= x.s_ref <= rim_s - CUFF_GUARD]
    out["bare_stations"] = len(bare)
    C = np.array([x.centre for x in bare])
    plane = lm.bend_plane(C)
    out["bend_plane"] = {"status": plane.status, "reason": plane.reason, "bend_deg": plane.bend_deg,
                         "max_deviation_mm": plane.max_deviation, "planarity": plane.planarity,
                         "normal": plane.normal.tolist() if plane.normal is not None else None,
                         "chord": plane.chord.tolist() if plane.chord is not None else None}
    cl = []
    belly = None
    if bare:
        pb = np.array([x.perimeter for x in bare])
        belly = float(np.array([x.s_ref for x in bare])[int(np.argmax(pb))])
    out["upper_arm_belly_s"] = belly
    if plane.status == "MEASURED":
        u, vmax, vmin = lm.silhouette_curves([x.ring for x in bare], plane, bin_mm=3.0)
        us = np.array([u_to_s(bare, plane, uu) for uu in u])
        # centreline in the same plane
        uc = np.array([(x.centre - plane.origin) @ plane.chord for x in bare])
        vc = np.array([(x.centre - plane.origin) @ plane.in_plane for x in bare])
        sc = np.array([x.s_ref for x in bare])
        wins = {"bare": (us.min(), us.max())}
        if belly is not None:
            wins["distal-of-belly"] = (belly + 10.0, us.max())
        for wn, (lo, hi) in wins.items():
            m = (us >= lo) & (us <= hi)
            mc = (sc >= lo) & (sc <= hi)
            ms = 30.0 if wn == "bare" else 20.0
            gd = 10.0 if wn == "bare" else 8.0
            for nm, vv in (("side+", vmax), ("side-", vmin)):
                cl.append(cues.corner_two_line(us[m], vv[m], name=f"b.silhouette-corner[{nm}][{wn}]",
                                               guard=gd, min_side=ms))
            cl.append(cues.corner_two_line(sc[mc], vc[mc], name=f"e.centreline-corner[{wn}]",
                                           guard=gd, min_side=ms))
        # sensitivity: every window / guard choice a reader could defend, all reported
        sweep = {}
        for lo_off in (0.0, 10.0, 20.0, 30.0):
            for hi_end in (rim_s - CUFF_GUARD, rim_s - 30.0, rim_s - 45.0):
                for ms in (15.0, 20.0, 25.0):
                    lo = (belly if belly is not None else us.min()) + lo_off
                    m = (us >= lo) & (us <= hi_end)
                    mc = (sc >= lo) & (sc <= hi_end)
                    if m.sum() < 8 or mc.sum() < 8:
                        continue
                    for nm, x_, y_ in (("centreline", sc[mc], vc[mc]), ("silhouette+", us[m], vmax[m]),
                                       ("silhouette-", us[m], vmin[m])):
                        c = cues.corner_two_line(x_, y_, name="sweep", guard=8.0, min_side=ms)
                        sweep.setdefault(nm, []).append(c.value if c.status == cues.MEASURED else None)
        summ = {}
        for nm, vals in sweep.items():
            got = [v for v in vals if v is not None]
            summ[nm] = {"trials": len(vals), "measured": len(got),
                        "min": min(got) if got else None, "median": float(np.median(got)) if got else None,
                        "max": max(got) if got else None}
        out["corner_sweep"] = summ
        for nm, vv in (("side+", vmax), ("side-", vmin)):
            cl.append(cues.curvature_extremum(us, vv, name=f"d.curvature-crest[{nm}]", sign=+1))
            cl.append(cues.curvature_extremum(us, vv, name=f"d.curvature-trough[{nm}]", sign=-1))
        br = lm.breadth_along(bare, plane.normal)
        cl.append(cues.breadth_peak(np.array([x.s_ref for x in bare]), br, np.isfinite(br),
                                    name="c.breadth-peak[surface-hinge]"))
    else:
        for nm in ("b.silhouette-corner", "c.breadth-peak", "d.curvature", "e.centreline-corner"):
            cl.append(cues.undefined(nm, "no measurable bend plane: " + plane.reason))
    # (c') the same breadth along the RIG's bind hinge, for comparison (a comparison, not a measurement input)
    U, L, H = polyline
    hinge = np.cross(L - U, H - L)
    if np.linalg.norm(hinge) > 1e-6:
        br = lm.breadth_along(bare, hinge / np.linalg.norm(hinge))
        cl.append(cues.breadth_peak(np.array([x.s_ref for x in bare]), br, np.isfinite(br),
                                    name="c.breadth-peak[rig-bind-hinge]"))
    out["cues"] = cl
    return out


def shoulder_cues(skin, polyline, apex=None, axis_dir=None):
    """Deltoid apex (two cues from the arm's own rings) and the glenohumeral REGION.

    cue s1: peak of the ring's EQUIVALENT RADIUS (area based) proximal of s = 60;
    cue s2: peak of the ring's REACH (largest distance of any ring point from the
            ring centroid: an extreme, not an area). Both come from the same
            plane-cut rings but respond to different shape features (a spike or
            notch moves reach and barely moves area).
    A peak may run to the proximal edge of the valid rings (the axilla cut); that
    is reported (`edge_truncated`), never hidden.
    """
    s = np.array([x.s_ref for x in skin])
    ok = np.array([x.valid for x in skin])
    rad = np.array([x.eq_radius for x in skin])
    reach = np.array([float(np.linalg.norm(x.ring - x.centre, axis=1).max()) if x.valid else np.nan
                      for x in skin])
    sel = ok & (s <= 60.0)
    cA = cues.breadth_peak(s[sel], rad[sel], np.isfinite(rad[sel]), name="s1.deltoid-radius-peak",
                           smooth_mm=10.0, min_prominence_mm=1.5, allow_edge=True)
    cB = cues.breadth_peak(s[sel], reach[sel], np.isfinite(reach[sel]), name="s2.deltoid-reach-peak",
                           smooth_mm=10.0, min_prominence_mm=3.0, allow_edge=True)
    out = {"deltoid": [cA, cB], "deltoid_compare": cues.compare_cues([cA, cB], 20.0)}
    region = None
    if cA.status == cues.MEASURED:
        j = int(np.argmin(np.abs(s - cA.value) + np.where(ok, 0.0, 1e9)))
        r_sec = float(skin[j].eq_radius)
        region = {"centre": skin[j].centre.tolist(), "s": float(skin[j].s_ref),
                  "radius_mm": 0.4 * r_sec, "section_radius_mm": r_sec,
                  "basis": "centroid of the arm's own ring at the deltoid radius peak; the humeral head is "
                           "ASSUMED within 0.4 x the section radius of it (an anatomical assumption, not a "
                           "surface feature). The DELTOID-MASS centre, not a joint: see axilla_plane_distance_mm",
                  "axilla_plane_distance_mm": (float((skin[j].centre - np.asarray(apex)) @ axis_dir)
                                               if apex is not None else None),
                  "rig_upper_arm_head_to_region_centre_mm": float(np.linalg.norm(skin[j].centre - polyline[0]))}
    out["gh_region"] = region
    return out


def wrist_cues(vis, rim_s, polyline_s_wrist, cuff_distal_s=None, *, label=""):
    s, per, ok = arrays(vis)
    sel = ok & (s >= rim_s)
    c1 = cues.waist_minimum(s[sel], per[sel], ok[sel], name="w1.girth-waist(distal of cuff rim)",
                            smooth_mm=8.0, min_prominence_rel=0.02, allow_edge=True)
    # the steepest girth DROP after the cuff = the cuff's distal rim (a garment edge, not anatomy)
    cd = None
    m = ok & (s >= polyline_s_wrist - 40) & (s <= polyline_s_wrist + 25)
    if m.sum() > 4:
        g = np.gradient(per[m], s[m])
        k = int(np.argmin(g))
        cd = float(s[m][k])
    return {"girth_waist": c1, "steepest_drop_s": cd}


# --------------------------------------------------------------------------
# the whole measurement, both arms, both surfaces
# --------------------------------------------------------------------------

ELECTED_WRIST_LOWERARM_MM = {"Left": 136.27, "Right": 134.02}   # 07-assembly-checkpoint.md, LowerArm frame
GATE_ELBOW_WINDOW = (0.50, 0.60)                                 # factory/motion/gates.py elbow_fraction


def _jsonable(o):
    if isinstance(o, cues.Cue):
        return o.to_json()
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def run_all(skin_dir: Path, source_npz: Path):
    z, bones = load_inputs(skin_dir)
    t_mm = np.array(TRANSLATION_M) * 1000.0
    s0 = np.load(source_npz)
    Vs, Fs, _ = lm.weld_by_position(s0["Mesh_0__co"].astype(np.float64) * 1000.0,
                                    s0["Mesh_0__tris"], tol=1e-3)
    Vs = Vs + t_mm
    Vb, Fb, _ = lm.weld_by_position(z["Beeruz_Body__co"].astype(np.float64) * 1000.0,
                                    z["Beeruz_Body__tris"], tol=1e-3)
    report = {"schema": "af-arm-landmarks/1",
              "inputs": {"skin_npz": str(skin_dir / "b49d6ae0-skin.npz"),
                         "skin_npz_sha256": sha256(skin_dir / "b49d6ae0-skin.npz"),
                         "source_npz": str(source_npz), "source_npz_sha256": sha256(source_npz),
                         "translation_source_to_candidate_m": list(TRANSLATION_M),
                         "source_welded": {"vertices_in": int(len(s0["Mesh_0__co"])), "vertices_out": int(len(Vs))}},
              "method": {"ruler": "s = arc length (mm) from the UpperArm bone head along UpperArm->LowerArm->Hand heads",
                         "cuff_guard_mm": CUFF_GUARD, "station_step_mm": STEP,
                         "tube_mm": {"free_tube": TUBE, "arm": TUBE_B}},
              "registration": {"Left": registration_residual(Vb, Vs, +1.0),
                               "Right": registration_residual(Vb, Vs, -1.0)},
              "sides": {}}
    stash = {}
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        pl = np.array([bone_head(z, bones, side + n) for n in ("UpperArm", "LowerArm", "Hand")])
        seg = np.linalg.norm(np.diff(pl, axis=0), axis=1)
        rig = {"upper_bone_mm": float(seg[0]), "forearm_bone_mm": float(seg[1]),
               "elbow_s": float(seg[0]), "wrist_s": float(seg.sum()),
               "heads": {"UpperArm": pl[0].tolist(), "LowerArm": pl[1].tolist(), "Hand": pl[2].tolist()},
               "elected_wrist_s(recorded, LowerArm frame)": float(seg[0] + ELECTED_WRIST_LOWERARM_MM[side])}
        cv = z[side + "ForearmCuff__co"].astype(np.float64) * 1000.0
        cf = z[side + "ForearmCuff__tris"]
        cv, cf, _ = lm.weld_by_position(cv, cf, tol=1e-3)
        so = lm.polyline_overshoot(cv, pl)
        cuff = {"proximal_rim_s": float(so.min()), "distal_rim_s": float(so.max()),
                "note": "candidate LeftForearmCuff/RightForearmCuff mesh, projected on the ruler"}
        side_out = {"rig": rig, "cuff": cuff, "surfaces": {}}
        for which in ("source", "candidate"):
            if which == "source":
                res, st, Vc, Fc, mask, (c0, ax) = measure(Vs, Fs, pl, label=f"source {side}", sign=sign)
                rim, g, note = detect_rim(st["skin"], cuff["proximal_rim_s"])
                vis = st["skin"]
            else:
                res, st, Vc, Fc, mask, (c0, ax) = measure(Vb, Fb, pl, extra_mesh=(cv, cf),
                                                           label=f"candidate {side}", sign=sign)
                rim, g, note = cuff["proximal_rim_s"], None, "cuff mesh proximal rim"
                vis = st["outer"]
            entry = {"seed": res["seed"], "axilla": res["axilla"], "rim_s": rim, "rim_note": note,
                     "rim_rise": g}
            entry["elbow"] = elbow_cues(vis, rim, pl)
            entry["wrist"] = wrist_cues(vis, rim, rig["wrist_s"])
            sh = shoulder_cues(st["skin"], pl, np.array(res["axilla"]["silhouette_gap"]["apex"]), ax)
            entry["shoulder"] = sh
            s_, per_, ok_ = arrays(st["skin"])
            entry["profile_skin"] = {"s": s_.tolist(), "perimeter": per_.tolist(), "valid": ok_.tolist(),
                                     "centre": [np.round(x.centre, 3).tolist() for x in st["skin"]]}
            if "outer" in st:
                s2, p2, o2 = arrays(st["outer"])
                entry["profile_outer"] = {"s": s2.tolist(), "perimeter": p2.tolist(), "valid": o2.tolist()}
            side_out["surfaces"][which] = entry
            stash[(side, which)] = (st, vis, Vc, Fc, mask, c0, ax, pl)
        side_out["comparison"] = compare_rig_sculpt(side_out)
        report["sides"][side] = side_out
    return report, stash


# --------------------------------------------------------------------------
# rig-versus-sculpt table and the diagrams
# --------------------------------------------------------------------------

def compare_rig_sculpt(side_out):
    """Rig stations against the sculpt's measured stations, all on the one ruler (mm)."""
    rig, cuff = side_out["rig"], side_out["cuff"]
    src = side_out["surfaces"]["source"]
    can = side_out["surfaces"]["candidate"]
    d = src["shoulder"]["deltoid"][0]
    w = src["wrist"]["girth_waist"]
    c = {"rig": {"upper_bone_mm": rig["upper_bone_mm"], "forearm_bone_mm": rig["forearm_bone_mm"],
                 "shoulder_s": 0.0, "elbow_s": rig["elbow_s"], "wrist_s": rig["wrist_s"]},
         "cuff": {"proximal_rim_s": cuff["proximal_rim_s"], "distal_rim_s": cuff["distal_rim_s"],
                  "source_detected_proximal_rim_s": src["rim_s"], "length_mm": cuff["distal_rim_s"] - cuff["proximal_rim_s"],
                  "bone_elbow_minus_proximal_rim_mm": rig["elbow_s"] - cuff["proximal_rim_s"],
                  "covers_forearm_bone_segment": bool(cuff["proximal_rim_s"] <= rig["elbow_s"] + 10.0
                                                       and cuff["distal_rim_s"] >= rig["wrist_s"] - 5.0)},
         "wrist": {"source_waist_s": w.value, "candidate_waist_s": can["wrist"]["girth_waist"].value,
                   "bone_wrist_minus_source_waist_mm": (rig["wrist_s"] - w.value) if w.value is not None else None,
                   "elected_wrist_s(recorded)": rig["elected_wrist_s(recorded, LowerArm frame)"]},
         "shoulder": {"deltoid_peak_s": d.value if d.status == cues.MEASURED else None,
                      "axilla_apex_s(front-silhouette gap)": src["axilla"]["silhouette_gap"]["apex_s"],
                      "gh_region_centre_to_rig_shoulder_joint_mm":
                          (src["shoulder"]["gh_region"] or {}).get("rig_upper_arm_head_to_region_centre_mm")}}
    weak = {}
    for which, e in (("source", src), ("candidate", can)):
        cs = e["elbow"].get("corner_sweep", {}).get("centreline")
        weak[which] = cs
    c["weak_corner_cluster(centreline sweep)"] = weak
    if d.status == cues.MEASURED and w.value is not None:
        span = w.value - d.value
        c["proportion_prior"] = {
            "status": "ANATOMICAL PRIOR, NOT A MEASUREMENT",
            "span": {"from_deltoid_peak_s": d.value, "to_source_wrist_waist_s": w.value, "length_mm": span},
            "gate_window": list(GATE_ELBOW_WINDOW),
            "gate_window_stations_s": [d.value + GATE_ELBOW_WINDOW[0] * span, d.value + GATE_ELBOW_WINDOW[1] * span],
            "bone_elbow_fraction": (rig["elbow_s"] - d.value) / span,
            "cuff_proximal_rim_fraction": (cuff["proximal_rim_s"] - d.value) / span,
            "sculpt_upper_over_forearm_if_elbow_at_rim": (cuff["proximal_rim_s"] - d.value) / (w.value - cuff["proximal_rim_s"])}
    return c


def landmark_rows(side_out):
    """Flat table rows: (surface, landmark, cue, status, value, spread, note) for the report."""
    rows = []
    for which, e in side_out["surfaces"].items():
        el = e["elbow"]
        for c in [el["a_all"], el["a_excl"]] + el["cues"]:
            rows.append((which, "elbow", c.name, c.status, c.value, c.spread, c.reason))
        for c in e["shoulder"]["deltoid"]:
            rows.append((which, "deltoid", c.name, c.status, c.value, c.spread, c.reason))
        wc = e["wrist"]["girth_waist"]
        rows.append((which, "wrist", wc.name, wc.status, wc.value, wc.spread, wc.reason))
        rows.append((which, "wrist", "w2.steepest-girth-drop(cuff distal edge)", "MEASURED",
                     e["wrist"]["steepest_drop_s"], None, "garment edge, not anatomy"))
    return rows


def draw_arm_figure(side, side_out, stash, out_png):
    """Side view in the rig's bend plane + an s-aligned girth strip with landmark bars."""
    from PIL import Image, ImageDraw, ImageFont
    st, vis, Vc, Fc, mask, c0, ax, pl = stash[(side, "source")]
    stc, visc, Vcc, Fcc, maskc, _c0, _ax, _pl = stash[(side, "candidate")]
    src = side_out["surfaces"]["source"]
    can = side_out["surfaces"]["candidate"]
    rig = side_out["rig"]
    U, L, H = pl
    e_u = (H - U) / np.linalg.norm(H - U)
    perp = (L - U) - e_u * ((L - U) @ e_u)
    e_v = perp / np.linalg.norm(perp)          # toward the bone elbow's side of the chord
    def proj(P):
        P = np.asarray(P, float)
        return np.stack([(P - U) @ e_u, (P - U) @ e_v], axis=-1)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
        font_s = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = font_s = ImageFont.load_default()
    W, Ht = 1700, 1500
    im = Image.new("RGB", (W, Ht), (250, 250, 250))
    dr = ImageDraw.Draw(im)
    allp = np.vstack([proj(Vc[mask]), proj(np.array(src["axilla"]["silhouette_gap"]["apex"]))[None, :]])
    umin, umax = allp[:, 0].min(), allp[:, 0].max()
    vmin_, vmax_ = allp[:, 1].min(), allp[:, 1].max()
    scale = min((W - 120) / (umax - umin), 440.0 / (vmax_ - vmin_))
    ox = 60 - umin * scale
    oy = 50 + vmax_ * scale
    def px(p2):
        return (ox + p2[0] * scale, oy - p2[1] * scale)
    # silhouette: source arm vertices (light), candidate cuff (orange)
    ps = proj(Vc[mask])
    for p in ps[::2]:
        x, y = px(p)
        dr.rectangle((x, y, x + 1, y + 1), fill=(150, 150, 170))
    cv = stash[(side, "candidate")]
    # cuff outline from the s-coordinates: draw candidate arm vertices in the cuff zone
    pc = Vcc[maskc]
    sc = lm.polyline_overshoot(pc, pl)
    for p, s_ in zip(proj(pc)[::2], sc[::2]):
        if side_out["cuff"]["proximal_rim_s"] <= s_ <= side_out["cuff"]["distal_rim_s"]:
            x, y = px(p)
            dr.rectangle((x, y, x + 1, y + 1), fill=(230, 140, 40))
    # bones
    pts = [px(proj(q)) for q in (U, L, H)]
    dr.line(pts, fill=(200, 30, 30), width=3)
    for q, name in zip(pts, ("shoulder joint", "elbow joint", "hand joint")):
        dr.ellipse((q[0] - 8, q[1] - 8, q[0] + 8, q[1] + 8), outline=(200, 30, 30), width=3)
        dr.text((q[0] + 10, q[1] + 6), "bone " + name, fill=(200, 30, 30), font=font_s)
    # landmark points on the surface centreline (source stations)
    def centre_at(s):
        j = int(np.argmin([abs(x.s_ref - s) for x in st["skin"]]))
        return st["skin"][j].centre
    ap = np.array(src["axilla"]["silhouette_gap"]["apex"])
    a2 = px(proj(ap))
    dr.ellipse((a2[0] - 7, a2[1] - 7, a2[0] + 7, a2[1] + 7), fill=(30, 120, 220))
    dr.text((a2[0] + 9, a2[1] - 18), "axilla apex (silhouette gap)", fill=(30, 120, 220), font=font_s)
    gh = src["shoulder"]["gh_region"]
    if gh:
        g2 = px(proj(np.array(gh["centre"])))
        r = gh["radius_mm"] * scale
        dr.ellipse((g2[0] - r, g2[1] - r, g2[0] + r, g2[1] + r), outline=(30, 150, 60), width=3)
        dr.text((g2[0] - 90, g2[1] - r - 20), "deltoid-mass centre (NOT a joint)", fill=(30, 150, 60), font=font_s)
    # ---- s-aligned strip -------------------------------------------------
    s0, s1 = -110.0, 400.0
    x0, x1 = 120, W - 60
    def sx(s):
        return x0 + (s - s0) / (s1 - s0) * (x1 - x0)
    top, bot = 560, 800                        # girth plot box
    dr.rectangle((x0, top, x1, bot), outline=(120, 120, 120))
    sp_, pp_, ok_ = arrays(st["skin"])
    lo_p, hi_p = 240.0, 460.0
    def py(v):
        return bot - (v - lo_p) / (hi_p - lo_p) * (bot - top)
    poly = [(sx(a), py(b)) for a, b, k in zip(sp_, pp_, ok_) if k and lo_p <= b <= hi_p]
    dr.line(poly, fill=(60, 60, 200), width=2)
    sc_, pc_, okc_ = arrays(visc)
    polyc = [(sx(a), py(b)) for a, b, k in zip(sc_, pc_, okc_) if k and lo_p <= b <= hi_p]
    dr.line(polyc, fill=(230, 120, 30), width=1)
    dr.text((x0 + 4, top + 4), "girth (ring perimeter, mm): blue = Meshy source, orange = candidate visible outline", fill=(40, 40, 40), font=font_s)
    for v in (250, 300, 350, 400, 450):
        dr.text((x0 - 40, py(v) - 7), str(v), fill=(90, 90, 90), font=font_s)
        dr.line((x0, py(v), x1, py(v)), fill=(225, 225, 225))
    for s in range(-100, 401, 50):
        dr.text((sx(s) - 10, bot + 4), str(s), fill=(90, 90, 90), font=font_s)
    dr.text((x1 - 260, bot + 22), "s (mm) from the UpperArm bone head along the bones", fill=(60, 60, 60), font=font_s)
    # cuff extents and bone joints
    cp, cd = side_out["cuff"]["proximal_rim_s"], side_out["cuff"]["distal_rim_s"]
    dr.rectangle((sx(cp), top, sx(cd), bot), fill=None, outline=(230, 140, 40), width=2)
    dr.text((sx(cp) + 4, top + 22), "cuff: %.0f - %.0f" % (cp, cd), fill=(230, 140, 40), font=font_s)
    for s, name in ((0.0, "bone shoulder"), (rig["elbow_s"], "bone elbow %.0f" % rig["elbow_s"]),
                    (rig["wrist_s"], "bone wrist %.0f" % rig["wrist_s"])):
        dr.line((sx(s), top - 20, sx(s), bot), fill=(200, 30, 30), width=2)
        dr.text((sx(s) + 3, top - 22), name, fill=(200, 30, 30), font=font_s)
    # landmark rows
    y = bot + 60
    palette = {"source": (40, 40, 200), "candidate": (230, 120, 30)}
    for which, e in (("source", src), ("candidate", can)):
        el = e["elbow"]
        items = [el["a_all"]] + [c for c in el["cues"] if c.name.startswith(("e.", "b.", "c.")) or "waist" in c.name]
        items += e["shoulder"]["deltoid"] + [e["wrist"]["girth_waist"]]
        for c in items:
            label = f"{which[:3]} {c.name}"
            if c.status == cues.MEASURED and c.value is not None:
                if c.spread:
                    dr.line((sx(c.spread[0]), y, sx(c.spread[1]), y), fill=palette[which], width=5)
                dr.ellipse((sx(c.value) - 5, y - 5, sx(c.value) + 5, y + 5), fill=palette[which])
                txt = f"{label}  {c.value:.0f}"
                tx = sx(c.value) + 10 if c.value < 250 else sx(c.value) - 10 - 7.2 * len(txt)
                dr.text((max(x0, tx), y - 8), txt, fill=(30, 30, 30), font=font_s)
            else:
                dr.text((x0 + 4, y - 8), f"{label}  UNDEFINED", fill=(150, 150, 150), font=font_s)
            y += 19
    cmp_ = side_out["comparison"]
    pr = cmp_.get("proportion_prior")
    if pr:
        a, b = pr["gate_window_stations_s"]
        dr.line((sx(a), y, sx(b), y), fill=(120, 120, 120), width=5)
        dr.text((max(x0, sx(a)), y + 4), "PRIOR (not a measurement): gate window 0.50-0.60 of deltoid-peak -> wrist waist  %.0f-%.0f" % (a, b),
                fill=(90, 90, 90), font=font_s)
        y += 26
    for which in ("source", "candidate"):
        wk = cmp_["weak_corner_cluster(centreline sweep)"].get(which)
        if wk and wk.get("measured"):
            dr.line((sx(wk["min"]), y, sx(wk["max"]), y), fill=palette[which], width=5)
            dr.ellipse((sx(wk["median"]) - 5, y - 5, sx(wk["median"]) + 5, y + 5), fill=palette[which])
            dr.text((sx(wk["max"]) + 10, y - 8), "%s centreline-corner sweep %d/%d measured, %.0f-%.0f (median %.0f)" % (
                which[:3], wk["measured"], wk["trials"], wk["min"], wk["max"], wk["median"]), fill=(30, 30, 30), font=font_s)
            y += 19
    dr.text((20, 12), f"{side} arm - rig vs sculpt   (bend-plane side view: rig bones in red; grey = Meshy source arm, orange = candidate cuff)",
            fill=(20, 20, 20), font=font)
    dr.text((20, 34), "rows below: each cue with its own spread; UNDEFINED = the cue refused (no number)", fill=(60, 60, 60), font=font_s)
    im.crop((0, 0, W, min(Ht, y + 30))).save(out_png)


def write_fixture(report, fixture_dir: Path, skin_dir: Path, source_npz: Path):
    """A small committed EXCERPT of the measured profiles (for the regression test)
    plus provenance.json (source paths + sha256, excerpt sha256)."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    ex = {"schema": "af-arm-landmark-profiles-excerpt/1",
          "coordinate": "s = mm along UpperArm->LowerArm->Hand bone heads from the UpperArm head",
          "sides": {}}
    for side, so in report["sides"].items():
        d = {"rig": {k: so["rig"][k] for k in ("upper_bone_mm", "forearm_bone_mm", "elbow_s", "wrist_s")},
             "cuff": {k: so["cuff"][k] for k in ("proximal_rim_s", "distal_rim_s")}, "surfaces": {}}
        for which, e in so["surfaces"].items():
            prof = e["profile_outer"] if which == "candidate" else e["profile_skin"]
            keep = [i for i in range(len(prof["s"])) if i % 2 == 0]
            d["surfaces"][which] = {
                "rim_s": e["rim_s"],
                "s": [round(prof["s"][i], 3) for i in keep],
                "perimeter": [None if (prof["perimeter"][i] != prof["perimeter"][i]) else round(prof["perimeter"][i], 3)
                              for i in keep],
                "valid": [bool(prof["valid"][i]) for i in keep]}
            if which == "source":
                d["surfaces"][which]["centre"] = [e["profile_skin"]["centre"][i] for i in keep]
        ex["sides"][side] = d
    body = json.dumps(ex, indent=0, separators=(",", ":"))
    (fixture_dir / "arm-profiles-excerpt.json").write_text(body)
    prov = {"schema": "af-fixture-provenance/1",
            "why": "A small committed EXCERPT of the measured arm girth profiles and source station centres "
                   "(every 2nd 3 mm station) so the landmark cues can be regression-tested on the REAL mesh "
                   "without the build tree. Values are the output of tools.af.arm_landmarks on the two sources "
                   "below; the excerpt is not the mesh.",
            "extracted": "2026-09-29, lane K1",
            "produced_by": "python -m tools.af.arm_landmarks --out <dir> --fixture-dir tests/fixtures/limbs/landmarks",
            "files": {"arm-profiles-excerpt.json": {
                "source": [str(skin_dir / "b49d6ae0-skin.npz"), str(source_npz)],
                "source_sha256": [sha256(skin_dir / "b49d6ae0-skin.npz"), sha256(source_npz)],
                "kept": "per side: rig upper/forearm bone lengths, cuff rim stations, and per surface (Meshy source "
                        "skin, candidate visible outline) every 2nd station's s, ring perimeter, validity; "
                        "source station centres",
                "excerpt_sha256": hashlib.sha256(body.encode()).hexdigest()}}}
    (fixture_dir / "provenance.json").write_text(json.dumps(prov, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output directory (NOT under builds/)")
    ap.add_argument("--skin-dir", default=str(SKIN))
    ap.add_argument("--fixture-dir", default=None, help="also write the small test-fixture excerpt here")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if "builds" in [p.lower() for p in out.resolve().parts]:
        raise SystemExit("refusing to write under builds/")
    out.mkdir(parents=True, exist_ok=True)
    skin = Path(args.skin_dir)
    report, stash = run_all(skin, skin / "meshy-source-mesh0.npz")
    (out / "arm_landmarks.json").write_text(json.dumps(_jsonable(report), indent=1))
    for side in ("Left", "Right"):
        draw_arm_figure(side, report["sides"][side], stash, str(out / f"arm_{side.lower()}.png"))
    if args.fixture_dir:
        write_fixture(report, Path(args.fixture_dir), skin, skin / "meshy-source-mesh0.npz")
    print(json.dumps({"written": str(out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
