"""Elbow deformation zone measured on the RECORDED Unity-solved geometry (PoseDump armref dump), not on a Blender hinge.

    python -m tools.phase.unity_elbow_zone --dump builds/_avatar/<avatar>/armref-dump --out <json>

`blender_scripts/qa/elbow_bend_proof.py` rotates the LowerArm about a hinge it constructs from the REST bones inside
Blender and measures where the skin leaves the rigid UpperArm (onset) and reaches the rigid forearm (done).  That is a
model of the bend, not the bend Gary rejected: the rejected bend is Unity's Humanoid retarget on the imported rig with
the arm-reference configuration applied.  This tool computes the SAME quantities (per-station rigid-upper / rigid-fore
fractions at 1 mm and 5 mm, onset/done, zone length, edge stretch p1/p99 in the zone) from the dump's own vertex
positions and bone transforms per pose, so the two can be compared number for number.  It adds two anatomical
landmarks that depend on neither a chord fraction nor a narrowest-radius proxy:

  outer apex   the posed vertex of the bend-plane strip, on the outside, farthest from the shoulder->wrist chord;
               reported as its chord distance, its projection onto the fold direction from the LowerArm head, and
               the RAW rest projections of that vertex on the upper-arm and forearm axes
  inner crease the posed vertex closest to the LowerArm head on the fold side, reported the same way

These are deformation observations on the posed skin.  They do NOT locate the anatomical elbow: the first cut of
this tool reported the apex "at the bone" because `arm_station` clamps a vertex with a negative forearm projection
to the bone station (Codex review 2026-11-04).  Joint alignment stays UNRESOLVED until source/candidate anatomy
and bone locations are identified independently.  Read-only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from factory.limbs import elbowmove as EM

FLEX_POSES = ("elbow60", "elbow90", "elbow120")
STEP = 0.005
CAP = 0.09


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], float)


def zone(bins):
    onset = next((c for c, n, fu, ff in bins if n >= 3 and fu < 0.5), None)
    done = None
    if onset is not None:
        tail = [(c, n, ff) for c, n, fu, ff in bins if c >= onset and n >= 3]
        for k, (c, n, ff) in enumerate(tail):
            if all(x[2] >= 0.5 for x in tail[k:]):
                done = c
                break
    return onset, done


def rigid(rest_pose, pose, bone):
    """World rigid motion of `bone` from the rest pose to `pose`: R, t such that P' = R (P - p_rest) + p_pose."""
    R = quat_to_mat(pose["rot"][bone]) @ quat_to_mat(rest_pose["rot"][bone]).T
    return R, np.asarray(rest_pose["bones"][bone], float), np.asarray(pose["bones"][bone], float)


def measure(dump: Path) -> dict:
    meta = json.loads((dump / "meta.json").read_text(encoding="utf-8"))
    bi = next(i for i, r in enumerate(meta["renderers"]) if r["name"] == "Lord_Z_Base_Body")
    nv = meta["renderers"][bi]["vertices"]
    tris = np.fromfile(dump / ("tris_%d_0.bin" % bi), dtype=np.int32).reshape(-1, 3)
    E = np.unique(np.sort(np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), axis=1), axis=0)
    poses = {p["name"]: p for p in meta["poses"]}
    rest = poses["rest"]
    V0 = np.fromfile(dump / "pose_rest.bin", dtype=np.float32).reshape(-1, 3)[:nv].astype(float)
    out = {"dump": str(dump), "renderer": meta["renderers"][bi]["name"], "vertices": int(nv), "step_mm": STEP * 1000, "cap_mm": CAP * 1000, "sides": {}}
    for side in ("Left", "Right"):
        up, lo, ha = side + "UpperArm", side + "LowerArm", side + "Hand"
        U0, L0, H0 = (np.asarray(rest["bones"][n], float) for n in (up, lo, ha))
        lu, lf = float(np.linalg.norm(L0 - U0)), float(np.linalg.norm(H0 - L0))
        s_rest, d_rest = EM.arm_station(V0, U0, L0, H0)
        mask = (d_rest <= CAP) & (s_rest >= 0.0) & (s_rest <= lu + lf)
        u0, f0 = (L0 - U0) / lu, (H0 - L0) / lf
        srec = {"upper_mm": round(lu * 1000, 1), "lower_mm": round(lf * 1000, 1), "bone_station_mm": round(lu * 1000, 1),
                "bone_chord_fraction": round(lu / (lu + lf), 3), "bind_bend_deg": round(float(np.degrees(np.arccos(np.clip(u0 @ f0, -1, 1)))), 2),
                "arm_vertices": int(mask.sum()), "flex": {}}
        for pname in FLEX_POSES:
            if pname not in poses or not (dump / ("pose_%s.bin" % pname)).exists():
                continue
            P = np.fromfile(dump / ("pose_%s.bin" % pname), dtype=np.float32).reshape(-1, 3)[:nv].astype(float)
            pz = poses[pname]
            Ru, u_rest, u_pose = rigid(rest, pz, up)
            Rf, l_rest, l_pose = rigid(rest, pz, lo)
            P_up = (V0 - u_rest) @ Ru.T + u_pose
            P_fo = (V0 - l_rest) @ Rf.T + l_pose
            dev_up = np.linalg.norm(P - P_up, axis=1)
            dev_fo = np.linalg.norm(P - P_fo, axis=1)
            Up, Lp, Hp = (np.asarray(pz["bones"][n], float) for n in (up, lo, ha))
            u1, f1 = (Lp - Up) / np.linalg.norm(Lp - Up), (Hp - Lp) / np.linalg.norm(Hp - Lp)
            rec = {"unity_bend_deg": round(float(np.degrees(np.arccos(np.clip(u1 @ f1, -1, 1)))), 2),
                   "rigid_fit_residual_mm": {"upper_bone_pred_vs_pose": round(float(np.linalg.norm(((L0 - u_rest) @ Ru.T + u_pose) - Lp)) * 1000, 2),
                                             "fore_bone_pred_vs_pose": round(float(np.linalg.norm(((H0 - l_rest) @ Rf.T + l_pose) - Hp)) * 1000, 2)}}
            edges = np.arange(0.0, lu + lf + STEP, STEP)
            sb = s_rest[mask]
            onset1 = done1 = None
            for tol, tag in ((0.001, "1mm"), (0.005, "5mm")):
                bu, bf = dev_up[mask] <= tol, dev_fo[mask] <= tol
                bins = []
                for x0, x1 in zip(edges[:-1], edges[1:]):
                    m = (sb >= x0) & (sb < x1)
                    bins.append((0.5 * (x0 + x1), int(m.sum()), float(bu[m].mean()) if m.any() else np.nan, float(bf[m].mean()) if m.any() else np.nan))
                on, dn = zone(bins)
                rec["onset_station_mm@" + tag] = None if on is None else round(on * 1000, 1)
                rec["done_station_mm@" + tag] = None if dn is None else round(dn * 1000, 1)
                if tag == "5mm":
                    rec["zone_length_mm@5mm"] = None if (on is None or dn is None) else round((dn - on) * 1000, 1)
                else:
                    onset1, done1 = on, dn
            inz = mask & (s_rest >= (onset1 or 0) - STEP) & (s_rest <= (done1 or 1e9) + STEP)
            em = inz[E[:, 0]] & inz[E[:, 1]]
            l0 = np.linalg.norm(V0[E[em, 0]] - V0[E[em, 1]], axis=1)
            l1 = np.linalg.norm(P[E[em, 0]] - P[E[em, 1]], axis=1)
            ok = l0 > 1e-6
            r = l1[ok] / l0[ok]
            rec["edge_stretch_ratio_p1_p99"] = [round(float(np.percentile(r, 1)), 3), round(float(np.percentile(r, 99)), 3)] if len(r) else None
            rec["zone_edges"] = int(ok.sum())
            # anatomical landmarks in the bend plane: inside = the forearm's turn, perpendicular to the upper arm
            inside = f1 - (f1 @ u1) * u1
            inside = inside / max(np.linalg.norm(inside), 1e-9)
            normal = np.cross(u1, f1)
            normal = normal / max(np.linalg.norm(normal), 1e-9)
            zone_mask = mask & (s_rest >= max((onset1 or 0) - 0.05, 0)) & (s_rest <= (done1 or lu + lf) + 0.05)
            rel = P[zone_mask] - Lp
            proj_in = rel @ inside
            s_zone = s_rest[zone_mask]
            # outer apex: in the bend-plane strip (|offset along the hinge normal| < 25 mm), the OUTSIDE vertex farthest from the
            # shoulder->wrist chord of the posed bones -- the corner the eye reads as the elbow.  A tube's apex drifts proximal.
            chord = Hp - Up
            chord = chord / max(np.linalg.norm(chord), 1e-9)
            off_chord = (P[zone_mask] - Up) - np.outer((P[zone_mask] - Up) @ chord, chord)
            dist_chord = np.linalg.norm(off_chord, axis=1)
            strip = (np.abs(rel @ normal) < 0.025) & (proj_in < 0)
            outer_i = int(np.where(strip)[0][np.argmax(dist_chord[strip])]) if strip.any() else int(np.argmin(proj_in))
            inner_cand = np.where(proj_in > 0)[0]
            inner_i = int(inner_cand[np.argmin(np.linalg.norm(rel[inner_cand], axis=1))]) if len(inner_cand) else None
            # Codex review 2026-11-04 (docs/reviews/CODEX-LORD-Z-09842D4C-REVIEW.md): two interpretation errors in the first cut of these fields.
            # (1) `outward_mm` is the apex's projection onto -inside FROM THE LOWERARM HEAD, not its distance from the chord; the chord distance
            #     (`from_chord_mm`) INCREASES with flexion, as any folded arm's does.  Neither proves volume loss.  Both are reported by their real names.
            # (2) the apex's "station" came from arm_station, which CLAMPS a vertex that lies past the elbow with a negative forearm projection to the
            #     bone station -- every apex landed on that branch (raw forearm projections -8 .. -16 mm), so "apex at the bone" was an artefact.  The
            #     raw upper-arm and forearm projections of the rest position are reported instead; where the anatomical elbow sits is UNRESOLVED here.
            zone_idx = np.where(zone_mask)[0]
            def raw_proj(k):
                vi = zone_idx[k]
                return (round(float((V0[vi] - U0) @ u0) * 1000, 1), round(float((V0[vi] - L0) @ f0) * 1000, 1))
            su_a, sf_a = raw_proj(outer_i)
            rec["outer_apex_vertex"] = int(zone_idx[outer_i])
            rec["outer_apex_inward_projection_from_bone_mm"] = round(float(proj_in[outer_i]) * 1000, 1)
            rec["outer_apex_from_chord_mm"] = round(float(dist_chord[outer_i]) * 1000, 1)
            rec["outer_apex_rest_projection_mm"] = {"on_upper_axis_from_shoulder": su_a, "on_forearm_axis_from_elbow": sf_a, "clamped_station": round(float(s_zone[outer_i]) * 1000, 1),
                                                     "note": "clamped_station equals the bone station whenever the forearm projection is negative (arm_station clips it to 0); not an anatomy landmark"}
            if inner_i is not None:
                su_c, sf_c = raw_proj(inner_i)
                rec["inner_crease_vertex"] = int(zone_idx[inner_i])
                rec["inner_crease_distance_to_bone_mm"] = round(float(np.linalg.norm(rel[inner_i])) * 1000, 1)
                rec["inner_crease_rest_projection_mm"] = {"on_upper_axis_from_shoulder": su_c, "on_forearm_axis_from_elbow": sf_c, "clamped_station": round(float(s_zone[inner_i]) * 1000, 1)}
            rec["joint_alignment"] = "UNRESOLVED: the posed-skin extrema above are deformation observations, not an independent location of the anatomical elbow"
            srec["flex"][pname] = rec
        out["sides"][side] = srec
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rec = measure(Path(a.dump))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for side, s in rec["sides"].items():
        print("== %s: bone %.1f mm (upper %.1f + lower %.1f, fraction %.3f, bind %.1f deg)" % (side, s["bone_station_mm"], s["upper_mm"], s["lower_mm"], s["bone_chord_fraction"], s["bind_bend_deg"]))
        for p, r in s["flex"].items():
            print("  %-9s unity %6.1f deg | onset %s / done %s mm @1mm | zone %s mm @5mm | stretch p1/p99 %s | apex: from chord %s mm, inward proj %s mm, rest proj %s | crease %s mm from bone, rest proj %s | fit resid %s" % (
                p, r["unity_bend_deg"], r["onset_station_mm@1mm"], r["done_station_mm@1mm"], r["zone_length_mm@5mm"], r["edge_stretch_ratio_p1_p99"], r["outer_apex_from_chord_mm"], r["outer_apex_inward_projection_from_bone_mm"],
                r["outer_apex_rest_projection_mm"], r.get("inner_crease_distance_to_bone_mm"), r.get("inner_crease_rest_projection_mm"), r["rigid_fit_residual_mm"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
