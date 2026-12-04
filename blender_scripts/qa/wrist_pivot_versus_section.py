# -*- coding: utf-8 -*-
"""WRIST PIVOT versus SECTION -- read-only (Gary's ruling, 2026-09-24).

"The measured wrist section is an input, not the answer. Refuse if no stable
functional pivot can be derived."

Four inputs, as ruled: the digest-bound wrist section; the Hand bone head; the
local lower-arm and hand MEDIAL AXES; and the surface deformation zone under
controlled flexion.

The medial axes are the load-bearing part, because they are the only estimate
here that does not already assume the answer. A "functional pivot" obtained by
posing the current rig and asking where it rotated would return the Hand bone
head by construction -- it is the rig's own premise, measured back. The two
surface medial axes are derived from the accepted surface alone, by the same
fitted-ring-centre estimator the digits use, and where they stop being
collinear is a surface fact about the joint.

Writes nothing.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
sys.path.insert(0, str(REPO))
import bpy

from blender_scripts.authoring.lord_z import hand_medial as hm

BLEND = REPO / "builds/_work/lord-z-phase2/lord-z-rigbind-20260922T085004Z/candidate.blend"
FLEX_DEG = (10.0, 20.0, 40.0, 55.0)          # controlled flexion; 55 is the declared wrist pose


def world(o):
    me = o.data
    c = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    M = np.array(o.matrix_world)
    return c @ M[:3, :3].T + M[:3, 3]


def evaluated(o):
    dg = bpy.context.evaluated_depsgraph_get(); ev = o.evaluated_get(dg); me = ev.to_mesh()
    c = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", c); c = c.reshape(-1, 3)
    m = np.array(ev.matrix_world); p = c @ m[:3, :3].T + m[:3, 3]
    ev.to_mesh_clear()
    return p


def pose(rig, name, axis, deg):
    import math
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"; b.rotation_euler = (0, 0, 0); b.location = (0, 0, 0); b.scale = (1, 1, 1)
    if name:
        pb = rig.pose.bones.get(name)
        if pb:
            e = [0.0, 0.0, 0.0]; e[{"X": 0, "Y": 1, "Z": 2}[axis]] = math.radians(deg)
            pb.rotation_euler = e
    bpy.context.view_layer.update()


def medial_axis_of(points, a, b, radius):
    """A straight medial axis for a limb segment, by fitted ring centres."""
    ax = hm._unit(np.asarray(b) - np.asarray(a))
    s = (points - np.asarray(a)) @ ax
    lo, hi = float(np.percentile(s, 5)), float(np.percentile(s, 95))
    centres, levels = [], []
    for u in np.linspace(lo, hi, 14):
        sel = np.abs(s - u) <= radius * 0.5
        if int(sel.sum()) < 8:
            continue
        B = points[sel]
        c = hm._ring_centre(B, B.mean(axis=0), ax)
        if c is not None:
            centres.append(c); levels.append(u)
    if len(centres) < 5:
        return None
    C = np.array(centres)
    mean = C.mean(axis=0)
    _u, _s, vt = np.linalg.svd(C - mean, full_matrices=False)
    d = vt[0]
    if d @ ax < 0:
        d = -d
    resid = np.linalg.norm((C - mean) - np.outer((C - mean) @ d, d), axis=1)
    return {"point": mean, "dir": d, "samples": len(C),
            "rms_mm": round(float(np.sqrt((resid ** 2).mean())) * 1000, 3),
            "span_mm": [round(min(levels) * 1000, 1), round(max(levels) * 1000, 1)]}


def closest_between(p1, d1, p2, d2):
    """The midpoint of the shortest segment between two skew lines."""
    w0 = p1 - p2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w0, d2 @ w0
    den = a * c - b * b
    if abs(den) < 1e-12:
        return None, None
    sc = (b * e - c * d) / den
    tc = (a * e - b * d) / den
    q1 = p1 + sc * d1; q2 = p2 + tc * d2
    return (q1 + q2) / 2.0, float(np.linalg.norm(q1 - q2))


def main():
    bpy.ops.wm.open_mainfile(filepath=str(BLEND), load_ui=False)
    rig = bpy.data.objects["Beeruz_Armature"]; cand = bpy.data.objects["af_candidate"]
    contract = json.loads((REPO / "contracts/components/lord-z/pre-authoring-geometry.json").read_text(encoding="utf-8"))
    A = np.array(rig.matrix_world)
    pose(rig, None, "X", 0.0)
    rest = evaluated(cand)
    me = cand.data
    ev = np.empty(len(me.edges) * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    out = {}
    for side, sgn, flexdir in (("Left", 1.0, 1.0), ("Right", -1.0, -1.0)):
        itf = contract["interfaces"]["wrist-%s" % side.lower()]
        rec = itf["reconciled_into_candidate_frame"]
        sec_c = np.array(rec["centroid_m"], dtype=np.float64)
        sec_n = hm._unit(np.array(rec["normal"], dtype=np.float64))
        hand = rig.data.bones[side + "Hand"]; fore = rig.data.bones[side + "LowerArm"]
        hh = np.array(hand.head_local) @ A[:3, :3].T + A[:3, 3]
        ht = np.array(hand.tail_local) @ A[:3, :3].T + A[:3, 3]
        fh = np.array(fore.head_local) @ A[:3, :3].T + A[:3, 3]
        limb = hm._unit(hh - fh)
        # ---- surface medial axes, independent of the bones' placement -----
        t = (rest - fh) @ limb
        L = float(np.linalg.norm(hh - fh))
        fore_pts = rest[(t > 0.30 * L) & (t < 0.85 * L) & (sgn * rest[:, 0] > 0.30)]
        hand_pts = rest[(t > L + 0.020) & (t < L + 0.075) & (sgn * rest[:, 0] > 0.45)]
        r_fore = float(np.median(np.linalg.norm(fore_pts - (fh + np.outer((fore_pts - fh) @ limb, limb)), axis=1))) if len(fore_pts) else 0.0
        r_hand = float(np.median(np.linalg.norm(hand_pts - (fh + np.outer((hand_pts - fh) @ limb, limb)), axis=1))) if len(hand_pts) else 0.0
        ax_f = medial_axis_of(fore_pts, fh, hh, r_fore) if len(fore_pts) > 40 else None
        ax_h = medial_axis_of(hand_pts, hh, ht, r_hand) if len(hand_pts) > 40 else None
        entry = {"section": {"centroid_m": sec_c.tolist(), "normal": sec_n.tolist(),
                             "station_t": itf["station"]["t"], "perimeter_mm": itf["loop"]["perimeter_mm"],
                             "digest": itf["loop"]["digest"]},
                 "bone_pivot": {"hand_head_m": hh.tolist(), "source": "%sHand.head_local" % side},
                 "forearm_axis": None if not ax_f else {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ax_f.items()},
                 "hand_axis": None if not ax_h else {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in ax_h.items()},
                 "forearm_vertices": int(len(fore_pts)), "hand_vertices": int(len(hand_pts))}
        # ---- section vs bone pivot: signed axial and transverse offsets ----
        delta = hh - sec_c
        axial = float(delta @ limb)
        transverse = float(np.linalg.norm(delta - axial * limb))
        entry["section_to_bone_pivot"] = {
            "axial_mm_positive_is_distal": round(axial * 1000, 3),
            "transverse_mm": round(transverse * 1000, 3),
            "total_mm": round(float(np.linalg.norm(delta)) * 1000, 3),
            "section_plane_vs_limb_axis_deg": round(float(np.degrees(np.arccos(abs(np.clip(sec_n @ limb, -1, 1))))), 2)}
        # ---- the surface-derived functional estimate ----------------------
        if ax_f and ax_h:
            q, gap = closest_between(np.array(ax_f["point"]), np.array(ax_f["dir"]),
                                     np.array(ax_h["point"]), np.array(ax_h["dir"]))
            ang = float(np.degrees(np.arccos(np.clip(abs(np.array(ax_f["dir"]) @ np.array(ax_h["dir"])), -1, 1))))
            entry["surface_axis_intersection"] = {
                "point_m": None if q is None else q.tolist(),
                "skew_gap_mm": None if gap is None else round(gap * 1000, 3),
                "axis_angle_deg": round(ang, 2),
                "to_bone_pivot_mm": None if q is None else round(float(np.linalg.norm(q - hh)) * 1000, 2),
                "to_section_centroid_mm": None if q is None else round(float(np.linalg.norm(q - sec_c)) * 1000, 2),
                "usable": bool(q is not None and ang > 5.0),
                "why_unusable": None if (q is not None and ang > 5.0) else
                    "the two medial axes are near-collinear (%0.2f deg); their intersection is not localised" % ang}
        # ---- the deformation zone under controlled flexion ----------------
        zone = []
        e0 = np.linalg.norm(rest[ev[:, 0]] - rest[ev[:, 1]], axis=1)
        for deg in FLEX_DEG:
            pose(rig, side + "Hand", "Z", flexdir * deg)
            p = evaluated(cand)
            e1 = np.linalg.norm(p[ev[:, 0]] - p[ev[:, 1]], axis=1)
            good = e0 > 1e-6
            strain = np.zeros(len(e0)); strain[good] = (e1[good] - e0[good]) / e0[good]
            hit = np.abs(strain) > 0.05
            if not hit.any():
                zone.append({"deg": deg, "edges_over_5pct": 0}); continue
            mid = (rest[ev[hit][:, 0]] + rest[ev[hit][:, 1]]) / 2.0
            s = (mid - fh) @ limb
            zone.append({"deg": deg, "edges_over_5pct": int(hit.sum()),
                         "strained_band_t": [round(float(s.min() / L), 4), round(float(s.max() / L), 4)],
                         "centroid_axial_mm_from_hand_head": round(float(((mid.mean(axis=0) - hh) @ limb)) * 1000, 2),
                         "worst_compression": round(float(strain.min()), 4),
                         "worst_stretch": round(float(strain.max()), 4)})
        pose(rig, None, "X", 0.0)
        entry["deformation_zone"] = zone
        out[side] = entry
    print("AF_WR_BEGIN")
    print(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("AF_WR_END")


main()
