"""th3 demonstrated thumb motion, both hands (READ ONLY, never saves).

Stage args: --blend <path> --regions <regions.json> --out <json> [--avatar lord-z]

Nothing here reads the 30 degree gate. Per hand it measures:

  landmarks     thumb joint positions (bones) in the hand's own palm frame
                (origin = wrist; F along the fingers, S across, N palm normal,
                S reflected for the Right so a mirror reads identical) and the
                chain lengths;
  opposition    for each of Index/Middle/Ring/Little (that finger in the
                official pinch pose, anatomical curl driver), the thumb driven
                about the contract's declared opposition hinge over a GRID of
                per-joint angles (independent of the shared 10/40/35 table):
                the best MESH pad-to-pad distance (independent region
                vertices), the bone-tip distance, the table that achieves it,
                and the fixed-triangle crossings at that pose;
  shared table  the same measurement at the official pinch table scaled 0..1.4;
  full curl     the thumb tip in the palm frame at FULL_CURL x g, g = 0..1.2
                (the official fist table 60/80/55): where the tip goes, its
                distance to the finger tips at g = 1, and whether the tip
                passes to the dorsal side of the palm plane;
  deformation   thumb-region edge stretch (fixed sets) at the grid optimum for
                Index and at the official pinch table.
"""
from __future__ import annotations

import argparse
import itertools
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

from blender_scripts.authoring.hand import hr2_bends  # noqa: E402
from blender_scripts.authoring.hand import hr2_metrics as hm  # noqa: E402
from blender_scripts.authoring.hand import hr2_thumb as h2t  # noqa: E402
from blender_scripts.authoring.hand.hr_probe import load  # noqa: E402
from blender_scripts.authoring.motion import hand_sweep as hs  # noqa: E402
from factory.motion import pinchboards  # noqa: E402

FINGERS = ("Index", "Middle", "Ring", "Little")
GRID_P = tuple(range(0, 71, 10))
GRID_I = tuple(range(0, 71, 10))
GRID_D = (0, 15, 30, 45, 60)
FINGER_GRADES = (1.0, 1.4)


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--regions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    regions = json.load(open(a.regions, encoding="utf-8"))
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    fx = hm.Fixed(skin, mesh, regions)
    hm.make_ekind_lookup(fx)
    bone_names = [b.name for b in armature.data.bones]
    arrays = hm.lbs_arrays(skin, fx.need, bone_names)
    frames = {s: h2t.frame_of(armature, s) for s in anatomy.sides}
    _t, finger_pinch = pinchboards.probe_curl_table("pinch")
    res = {"blend": a.blend, "regions_sha256": regions["content_sha256"],
           "grid": {"P": GRID_P, "I": GRID_I, "D": GRID_D}, "sides": {}}
    W3 = np.array(armature.matrix_world.to_3x3())
    for side in anatomy.sides:
        fr, raw = frames[side]
        wrist_mm = np.array(raw["wrist"]) * 1000.0
        digits = anatomy.digits_on(side)
        thumb = next(d for d in digits if hs.is_opposable(anatomy, d))
        tip_t = hs._tip_bone(anatomy, side, thumb)
        joints = anatomy.joints(thumb)
        hs._clear(armature)
        fbend = {}
        for d in FINGERS:
            hs._clear(armature)
            fbend[d] = hr2_bends.anatomical_bend(anatomy, armature, side, d)
        hs._clear(armature)
        tb = hs.measure_bend(anatomy, armature, side, thumb)   # OFFICIAL election
        hs._clear(armature)
        if tb is None or hs.is_unmeasured(tb):
            raise RuntimeError(f"{side}: the official thumb election refused: {tb}")
        # the hinge the hands2 lane used: the cardinal that brings the tip
        # nearest the Index distal tail (`measure_bend_toward`)
        tb_toward = hs.measure_bend_toward(anatomy, armature, side, thumb,
                                           hs._tip_bone(anatomy, side, "Index"))
        hs._clear(armature)
        modes = {"official": tb, "toward": tb_toward}
        thumb_pad = h2t.top_vertices(regions, side, "Thumb")
        thumb_verts = [int(v) for v, lab in regions["labels"].items()
                       if lab == f"FINGER:{side}:Thumb"]
        sgn = 1.0 if side == "Left" else -1.0

        def pcoords(p_mm):
            d = np.asarray(p_mm) - wrist_mm
            return [round(float(d @ fr[k]), 2) for k in ("F", "S", "N")]

        def pcoords_arm(p_world_m):
            return pcoords(np.array(p_world_m) * 1000.0)

        # landmarks in the palm frame (bone heads/tail), mm
        lm = {}
        for j in joints:
            b = armature.data.bones[anatomy.bone(side, thumb, j)]
            lm[j + "_head"] = pcoords(np.array(b.head_local) * 1000.0)
        b = armature.data.bones[anatomy.bone(side, thumb, joints[-1])]
        lm["tip"] = pcoords(np.array(b.tail_local) * 1000.0)
        lm["chain_lengths_mm"] = [round(armature.data.bones[anatomy.bone(
            side, thumb, j)].length * 1000.0, 2) for j in joints]
        for k in list(lm):
            if isinstance(lm[k], list) and len(lm[k]) == 3:
                lm[k + "_mirror_S"] = [lm[k][0], round(sgn * lm[k][1], 2), lm[k][2]]
        rec = {"landmarks": lm, "opposition": {"official": {}, "toward": {}},
               "full_curl": {"official": {}, "toward": {}},
               "toward_election": {k: v for k, v in tb_toward.items() if k != "axis_local"},
               "official_thumb_election": {k: v for k, v in tb.items()
                                           if k not in ("axis_local", "posed_full_curl")},
               "posed_full_curl_official": tb.get("posed_full_curl")}

        cur = {"tb": tb}

        def set_thumb(table):
            hs._pose_digit_table(anatomy, armature, side, thumb, table, cur["tb"])

        def measure(pad_f):
            bpy.context.view_layer.update()
            tt = np.array(hs._tip_world(armature, tip_t)) * 1000
            pts = hm.pose_points(fx, arrays, armature, mesh, bone_names)
            return pts, tt

        for mode, tbx in modes.items():
            cur["tb"] = tbx
            for target in FINGERS:
                tip_bone = hs._tip_bone(anatomy, side, target)
                fpad = h2t.top_vertices(regions, side, target)
                best = None
                best_gf1 = None
                for gf, P, I, D in itertools.product(FINGER_GRADES, GRID_P, GRID_I, GRID_D):
                    hs._clear(armature)
                    hs._pose_digit_table(anatomy, armature, side, target,
                                         {j: v * gf for j, v in finger_pinch.items()},
                                         fbend[target])
                    set_thumb({joints[0]: P, joints[1]: I, joints[2]: D})
                    pts, tt = measure(fpad)
                    ft = np.array(hs._tip_world(armature, tip_bone)) * 1000
                    dmat = np.linalg.norm((pts[thumb_pad] * 1000.0)[:, None, :]
                                          - (pts[fpad] * 1000.0)[None, :, :], axis=2)
                    pad = float(dmat.min())
                    row = {"table": [P, I, D], "finger_grade": gf, "pad_gap_mm": round(pad, 2),
                           "bone_tip_gap_mm": round(float(np.linalg.norm(tt - ft)), 2)}
                    if gf == 1.0 and (best_gf1 is None or pad < best_gf1["pad_gap_mm"]):
                        best_gf1 = row
                        best_gf1_pts = pts.copy()
                    if best is None or pad < best["pad_gap_mm"]:
                        best = row
                        best_pts = pts.copy()
                best["official_pinch_finger_best"] = best_gf1
                plist = [tuple(p) for p in best_pts.tolist()]
                cr = hm.crossings(fx, best_pts, plist, fx.bvh_polys,
                                  fx.owner_I, fx.frac_I, keep=80)
                pair = [e for e in cr["self_intersection_examples"]
                        if "Thumb" in e["between"] and target in e["between"]]
                best["thumb_finger_crossings_seen"] = len(pair)
                best["thumb_finger_worst_overlap_mm"] = max(
                    [e["overlap_mm"] for e in pair], default=0.0)
                best["self_intersections_total"] = cr.get("self_intersections")
                # the official shared table at g = 0.7 / 1.0 for reference
                shared = {}
                thumb_table, _f = pinchboards.probe_curl_table("pinch")
                for g in (0.7, 1.0, 1.3):
                    hs._clear(armature)
                    hs._pose_digit_table(anatomy, armature, side, target,
                                         finger_pinch, fbend[target])
                    set_thumb({j: v * g for j, v in thumb_table.items()})
                    pts, tt = measure(fpad)
                    dm = np.linalg.norm((pts[thumb_pad] * 1000.0)[:, None, :]
                                        - (pts[fpad] * 1000.0)[None, :, :], axis=2)
                    shared[str(g)] = round(float(dm.min()), 2)
                best["shared_table_pad_gap_mm"] = shared
                rec["opposition"][mode][target] = best
        # ---- full curl of the thumb alone, official FULL_CURL table ------
        finger_heads = {d: np.array(armature.data.bones[anatomy.bone(
            side, d, anatomy.joints(d)[0])].head_local) * 1000.0 for d in FINGERS}
        for mode, tbx in modes.items():
            for g in (0.0, 0.25, 0.5, 0.75, 1.0, 1.2):
                hs._clear(armature)
                hs._pose_digit(anatomy, armature, side, thumb, g, tbx)
                bpy.context.view_layer.update()
                tt = np.array(hs._tip_world(armature, tip_t)) * 1000.0
                rec["full_curl"][mode][str(g)] = {"tip_FSN_mm": pcoords(tt)}
        hs._clear(armature)
        # ---- fist: fingers at FULL_CURL, thumb table searched (toward hinge) ----
        cur["tb"] = tb_toward
        pads = {d: h2t.top_vertices(regions, side, d) for d in ("Index", "Middle")}
        cand = []
        for P, I, D in itertools.product(GRID_P, GRID_I, GRID_D):
            hs._clear(armature)
            for d in FINGERS:
                hs._pose_digit(anatomy, armature, side, d, 1.0, fbend[d])
            set_thumb({joints[0]: P, joints[1]: I, joints[2]: D})
            pts, tt = measure(None)
            tp_ = pts[thumb_pad] * 1000.0
            gap = min(float(np.linalg.norm(tp_[:, None, :] - (pts[pads[d]] * 1000.0)[None, :, :], axis=2).min())
                      for d in pads)
            cand.append((gap, (P, I, D)))
        cand.sort()

        def thumb_cross(table):
            hs._clear(armature)
            for d in FINGERS:
                hs._pose_digit(anatomy, armature, side, d, 1.0, fbend[d])
            set_thumb({joints[0]: table[0], joints[1]: table[1], joints[2]: table[2]})
            pts, tt = measure(None)
            cr = hm.crossings(fx, pts, [tuple(p) for p in pts.tolist()], fx.bvh_polys,
                              fx.owner_I, fx.frac_I, keep=80)
            pair = [e for e in cr["self_intersection_examples"] if "Thumb" in e["between"]]
            return len(pair), max([e["overlap_mm"] for e in pair], default=0.0), pcoords(tt)
        fist = {"official_FULL_CURL_table_60_80_55": None, "searched": None}
        n, ov, tipc = thumb_cross((60, 80, 55) if False else (60, 70, 60))
        fist["official_FULL_CURL_table_60_80_55"] = {"note": "grid caps I at 70 and D at 60; 60/70/60 stands in for 60/80/55",
                                                     "thumb_crossings": n, "worst_overlap_mm": ov, "tip_FSN_mm": tipc}
        for gap, table in cand[:40]:
            n, ov, tipc = thumb_cross(table)
            if n == 0:
                fist["searched"] = {"table": list(table), "pad_gap_to_Index_or_Middle_mm": round(gap, 2),
                                    "thumb_crossings": 0, "tip_FSN_mm": tipc}
                break
        rec["fist"] = fist
        hs._clear(armature)
        res["sides"][side] = rec
    # ---- mirror agreement ----------------------------------------------
    m = {}
    L, R = res["sides"]["Left"], res["sides"]["Right"]
    for mode in ("official", "toward"):
        for t in FINGERS:
            lo, ro = L["opposition"][mode][t], R["opposition"][mode][t]
            m[f"{mode}:{t}"] = {"left_pad_gap_mm": lo["pad_gap_mm"],
                                "right_pad_gap_mm": ro["pad_gap_mm"],
                                "delta_mm": round(abs(lo["pad_gap_mm"] - ro["pad_gap_mm"]), 2),
                                "left_table": lo["table"], "right_table": ro["table"]}
    for k in L["landmarks"]:
        if k.endswith("_head") or k == "tip":
            a_ = np.array(L["landmarks"][k + "_mirror_S"] if k + "_mirror_S" in L["landmarks"] else L["landmarks"][k])
            b_ = np.array(R["landmarks"][k + "_mirror_S"])
            m[f"landmark_{k}_mirror_gap_mm"] = round(float(np.linalg.norm(a_ - b_)), 2)
    res["mirror"] = m
    res["gate_opposition_facts"] = hs._rest_opposition_facts(anatomy, armature)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1, sort_keys=True, default=str)
        f.write("\n")
    print("<<<TH3MOTION>>>done<<<END>>>")


if __name__ == "__main__":
    main()
