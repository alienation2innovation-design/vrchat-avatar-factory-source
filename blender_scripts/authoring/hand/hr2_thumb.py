"""Thumb landmarks and DEMONSTRATED opposition, both hands (READ ONLY).

Stage args: --blend <path> --regions <regions.json> --out <json>
            [--avatar lord-z]

Nothing here reads the 30 degree gate. For each hand it reports

  landmarks   thumb chain joint positions (bones) against the MESH: the
              centroid of the thumb-region cross-section at each joint
              (independent regions), the bone axis and the mesh axis out
              of the palm plane, and Left/Right agreement measured in each
              hand's own palm frame (F along the fingers, S across, N palm
              normal; S is reflected for the Right so a mirror is zero);
  motion      the thumb driven toward each of Index..Little (that finger
              in its pinch pose), thumb curl swept 0..1.4 of the pinch
              table, and per finger: the best bone-tip distance, the best
              MESH pad-to-pad distance, the curl at which it happens, and
              whether the thumb and finger surfaces cross (fixed
              triangles, independent owners);
  hinges      where each digit's tip goes for a half curl, in the palm
              frame -- a fingertip that leaves the F-N plane sideways is a
              hinge/roll defect, not a weight one.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.hand import hr2_metrics as hm  # noqa: E402
from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402
from blender_scripts.authoring.hand.hr_thumb_probe import records  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import hand as hand_mod, pinchboards  # noqa: E402

GRADES = [round(x, 2) for x in np.linspace(0.0, 1.4, 15)]
FINGERS = ("Index", "Middle", "Ring", "Little")


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def frame_of(armature, side):
    f = hand_mod.palm_frame(records(armature, side))
    return {k: np.array(f[k], dtype=float) for k in ("F", "S", "N")}, f


def slice_centroid(pts, p, u, half=4.0):
    """centroid of points within +-half mm of the plane through p normal u,
    and within 40 mm of the axis (thumb-only guard)."""
    rel = pts - p
    along = rel @ u
    sel = np.abs(along) <= half
    perp = rel - np.outer(along, u)
    sel &= np.linalg.norm(perp, axis=1) < 40.0
    if sel.sum() < 4:
        return None, int(sel.sum())
    return pts[sel].mean(axis=0), int(sel.sum())


def landmarks(fx, regions, armature, side, world_pts_mm, frames):
    verts = [int(v) for v, lab in regions["labels"].items()
             if lab == f"FINGER:{side}:Thumb"]
    pts = world_pts_mm[verts]
    chain = []
    out = {"thumb_region_vertices": len(verts), "joints": {}}
    F = frames[side][0]
    names = [f"{side}Thumb{j}" for j in ("Proximal", "Intermediate", "Distal")]
    heads = [np.array(armature.data.bones[n].head_local) * 1000 for n in names]
    tails = [np.array(armature.data.bones[n].tail_local) * 1000 for n in names]
    points = heads + [tails[-1]]
    labels = ["CMC/MCP_head", "IP1", "IP2", "tip"]
    N = frames[side][0]["N"]
    for k, (p, lab) in enumerate(zip(points, labels)):
        if k < 3:
            u = unit(points[k + 1] - points[k])
            u2 = unit(points[k] - points[k - 1]) if k else u
            u = unit(u + u2)
        else:
            u = unit(points[3] - points[2])
        c, n = slice_centroid(pts, p, u)
        rec = {"bone_mm": [round(float(x), 2) for x in p],
               "slice_vertices": n}
        if c is not None:
            off = c - p
            off_perp = off - (off @ u) * u
            rec["mesh_section_centroid_mm"] = [round(float(x), 2) for x in c]
            rec["bone_offset_from_section_centre_mm"] = round(
                float(np.linalg.norm(off_perp)), 2)
            rec["offset_in_palm_frame_FSN_mm"] = [
                round(float(off_perp @ frames[side][0][k2]), 2)
                for k2 in ("F", "S", "N")]
        out["joints"][lab] = rec
    # axes out of the palm plane
    bone_axis = unit(points[3] - points[0])
    out["bone_axis_out_of_palm_deg"] = round(math.degrees(math.asin(
        max(-1, min(1, float(bone_axis @ N))))), 2)
    cs = [out["joints"][l].get("mesh_section_centroid_mm") for l in labels]
    if all(c is not None for c in cs):
        mesh_axis = unit(np.array(cs[3]) - np.array(cs[0]))
        out["mesh_axis_out_of_palm_deg"] = round(math.degrees(math.asin(
            max(-1, min(1, float(mesh_axis @ N))))), 2)
        out["mesh_axis_vs_bone_axis_deg"] = round(math.degrees(math.acos(
            max(-1, min(1, float(mesh_axis @ bone_axis))))), 2)
    # proximal bone (the gate's O1 bone) direction out of the palm
    prox = unit(tails[0] - heads[0])
    out["proximal_bone_out_of_palm_deg"] = round(math.degrees(math.asin(
        max(-1, min(1, float(prox @ N))))), 2)
    out["chain_lengths_mm"] = [round(float(np.linalg.norm(t - h)), 2)
                               for h, t in zip(heads, tails)]
    return out


def palm_coords(p, frames_side, origin):
    d = np.asarray(p) - origin
    return np.array([d @ frames_side[k] for k in ("F", "S", "N")])


def top_vertices(regions, side, digit, k=25):
    rows = [(regions["t_owner"][v], int(v)) for v, lab in
            regions["labels"].items() if lab == f"FINGER:{side}:{digit}"]
    rows.sort(reverse=True)
    return [v for _t, v in rows[:k]]


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    ap.add_argument("--bend", default="elected",
                    choices=("elected", "anatomical"))
    a = ap.parse_args(argv)
    regions = json.load(open(a.regions, encoding="utf-8"))
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    fx = hm.Fixed(skin, mesh, regions)
    hm.make_ekind_lookup(fx)
    bone_names = [b.name for b in armature.data.bones]
    arrays = hm.lbs_arrays(skin, fx.need, bone_names)
    frames = {}
    for side in anatomy.sides:
        fr, raw = frame_of(armature, side)
        frames[side] = (fr, raw)
    rest_mm = fx.rest * 1000.0
    res = {"bend_mode": a.bend, "blend": a.blend, "weights_sha256": weights_digest(mesh),
           "regions_sha256": regions["content_sha256"], "sides": {}}
    thumb_table, pinch_finger_table = pinchboards.probe_curl_table("pinch")
    for side in anatomy.sides:
        fr = frames[side][0]
        origin = np.array(frames[side][1]["knuckle_centroid"]) * 1000.0 \
            if "knuckle_centroid" in frames[side][1] else np.zeros(3)
        side_res = {"landmarks": landmarks(fx, regions, armature, side,
                                           rest_mm, frames)}
        digits = anatomy.digits_on(side)
        thumb = next(d for d in digits if hs.is_opposable(anatomy, d))
        hs._clear(armature)
        fbend = {}
        for d in FINGERS:
            hs._clear(armature)
            if a.bend == "anatomical":
                from blender_scripts.authoring.hand import hr2_bends
                fbend[d] = hr2_bends.anatomical_bend(anatomy, armature,
                                                     side, d)
            else:
                fbend[d] = hs.measure_bend(anatomy, armature, side, d)
        hs._clear(armature)
        # ---- hinges: tip displacement for a half curl -----------------
        hinges = {}
        for d in FINGERS + (thumb,):
            hs._clear(armature)
            b = (fbend[d] if d in fbend else hs.measure_bend(
                anatomy, armature, side, d))
            tip = hs._tip_bone(anatomy, side, d)
            rest_tip = np.array(hs._tip_world(armature, tip)) * 1000.0
            hs._pose_digit(anatomy, armature, side, d, 0.5, b)
            bpy.context.view_layer.update()
            posed_tip = np.array(hs._tip_world(armature, tip)) * 1000.0
            disp = posed_tip - rest_tip
            comp = [float(disp @ (np.array(armature.matrix_world.to_3x3())
                                   @ fr[k])) for k in ("F", "S", "N")]
            L = float(np.linalg.norm(disp))
            hinges[d] = {"tip_displacement_mm": round(L, 2),
                         "F_S_N_mm": [round(c, 2) for c in comp],
                         "lateral_S_fraction": round(abs(comp[1]) / L, 3)
                         if L else None}
            hs._clear(armature)
        side_res["half_curl_tip_motion_in_palm_frame"] = hinges
        # ---- demonstrated opposition to each finger --------------------
        # The thumb hinge is the CONTRACT-DECLARED opposition axis (one
        # hinge, the same for every target); measured once, as the official
        # pinch sweep does, with everything at rest.
        hs._clear(armature)
        tb = hs.measure_bend_toward(anatomy, armature, side, thumb,
                                    hs._tip_bone(anatomy, side, "Index"))
        hs._clear(armature)
        motion = {}
        thumb_pad = top_vertices(regions, side, "Thumb")
        prox_bone = armature.pose.bones[anatomy.bone(
            side, thumb, anatomy.joints(thumb)[0])]
        W3 = np.array(armature.matrix_world.to_3x3())
        for target in FINGERS:
            tip_bone = hs._tip_bone(anatomy, side, target)
            fpad_idx = top_vertices(regions, side, target)
            best = None
            rows = []

            def measure_now():
                bpy.context.view_layer.update()
                tt = np.array(hs._tip_world(
                    armature, hs._tip_bone(anatomy, side, thumb))) * 1000
                ft = np.array(hs._tip_world(armature, tip_bone)) * 1000
                pts = hm.pose_points(fx, arrays, armature, mesh, bone_names)
                tpad = pts[thumb_pad] * 1000.0
                fpad = pts[fpad_idx] * 1000.0
                dmat = np.linalg.norm(tpad[:, None, :] - fpad[None, :, :],
                                      axis=2)
                return pts, float(np.linalg.norm(tt - ft)), float(dmat.min())

            for g in GRADES:
                hs._clear(armature)
                hs._pose_digit_table(anatomy, armature, side, target,
                                     pinch_finger_table, fbend[target])
                hs._pose_digit_table(
                    anatomy, armature, side, thumb,
                    {j: v * g for j, v in thumb_table.items()}, tb)
                pts, bone_gap, pad_gap = measure_now()
                row = {"g": g, "bone_tip_gap_mm": round(bone_gap, 2),
                       "mesh_pad_gap_mm": round(pad_gap, 2)}
                rows.append(row)
                if best is None or pad_gap < best["mesh_pad_gap_mm"]:
                    best = dict(row)
                    plist = [tuple(p) for p in pts.tolist()]
                    r = hm.crossings(fx, pts, plist, fx.bvh_polys,
                                     fx.owner_I, fx.frac_I, keep=80)
                    pair = [e for e in r["self_intersection_examples"]
                            if "Thumb" in e["between"]
                            and target in e["between"]]
                    best["thumb_finger_crossings_seen"] = len(pair)
                    best["thumb_finger_worst_overlap_mm"] = max(
                        [e["overlap_mm"] for e in pair], default=0.0)
            # ---- reach envelope: ThumbProximal free in 2 DOF ------------
            env = None
            for ax in range(-40, 41, 10):
                for az in range(-40, 41, 10):
                    hs._clear(armature)
                    hs._pose_digit_table(anatomy, armature, side, target,
                                         pinch_finger_table, fbend[target])
                    hs._pose_digit_table(
                        anatomy, armature, side, thumb,
                        {j: v * 0.7 for j, v in thumb_table.items()}, tb)
                    e0 = prox_bone.rotation_quaternion.to_euler()                         if prox_bone.rotation_mode == "QUATERNION" else None
                    q = prox_bone.rotation_quaternion.copy()                         if prox_bone.rotation_mode == "QUATERNION" else None
                    from mathutils import Euler
                    extra = Euler((math.radians(ax), 0.0,
                                   math.radians(az)), "XYZ").to_quaternion()
                    if q is not None:
                        prox_bone.rotation_quaternion = q @ extra
                    else:
                        prox_bone.rotation_euler = (
                            math.radians(ax), 0.0, math.radians(az))
                    _p, bg, pg = measure_now()
                    if env is None or pg < env["mesh_pad_gap_mm"]:
                        env = {"mesh_pad_gap_mm": round(pg, 2),
                               "bone_tip_gap_mm": round(bg, 2),
                               "prox_extra_deg_X_Z": [ax, az]}
            best["reach_envelope_2dof"] = env
            hs._clear(armature)
            motion[target] = {"best": best, "curve": rows}
        side_res["opposition_to"] = motion
        res["sides"][side] = side_res
    # ---- mirror agreement ------------------------------------------------
    m = {}
    if "Left" in res["sides"] and "Right" in res["sides"]:
        L, R = res["sides"]["Left"], res["sides"]["Right"]
        for target in FINGERS:
            lb = L["opposition_to"][target]["best"]
            rb = R["opposition_to"][target]["best"]
            m[target] = {"left_best_g": lb["g"], "right_best_g": rb["g"],
                         "left_pad_gap_mm": lb["mesh_pad_gap_mm"],
                         "right_pad_gap_mm": rb["mesh_pad_gap_mm"],
                         "delta_mm": round(abs(lb["mesh_pad_gap_mm"]
                                               - rb["mesh_pad_gap_mm"]), 2)}
        m["proximal_bone_out_of_palm_deg"] = [
            L["landmarks"]["proximal_bone_out_of_palm_deg"],
            R["landmarks"]["proximal_bone_out_of_palm_deg"]]
        # positions in each palm frame (S reflected for Right)
        for lab in ("CMC/MCP_head", "IP1", "IP2", "tip"):
            pl = np.array(L["landmarks"]["joints"][lab]["bone_mm"])
            pr = np.array(R["landmarks"]["joints"][lab]["bone_mm"])
            cl = palm_coords(pl, frames["Left"][0],
                             np.array(frames["Left"][1]["wrist"]) * 1000)
            cr = palm_coords(pr, frames["Right"][0],
                             np.array(frames["Right"][1]["wrist"]) * 1000)
            cr[1] = -cr[1]
            m[f"joint_{lab}_palmframe_gap_mm"] = round(float(
                np.linalg.norm(cl - cr)), 2)
            m[f"joint_{lab}_palmframe_FSN_left_right"] = [
                [round(float(x), 1) for x in cl],
                [round(float(x), 1) for x in cr]]
    res["mirror"] = m
    res["gate_opposition_facts"] = hs._rest_opposition_facts(anatomy, armature)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    brief = {s: {t: v["best"] for t, v in r["opposition_to"].items()}
             for s, r in res["sides"].items()}
    print("<<<HR2THUMB>>>" + json.dumps(brief) + "<<<END>>>")


if __name__ == "__main__":
    main()
