# -*- coding: utf-8 -*-
"""LANE A part 2 -- the six quantities, de-slanted and stated honestly.

TWO CORRECTIONS TO MY EARLIER NUMBERS, both from the same cause.

The arms sit at -46.3 and +45.4 degrees to horizontal. My first
measurement scanned along image ROWS and columns, so every raw length
was inflated by 1/cos(theta) = 1.45. The RATIO wrap/thickness survived
that, because both terms were inflated identically -- but nothing else
did, and the sequence itself was wrong: a row scan through a slanted arm
crosses bands at an angle and cannot see that each arm carries TWO
garment bands.

And the "purple wrist" I reported as 3 px was measured on a row that
clips the hand. Colour cannot separate wrist from hand here -- both are
purple -- so the wrist and the hand root are taken from the WIDTH
profile, where they are real features, and are labelled as such.

Everything here is measured along the arm's own axis. Where a landmark
is not observable in a single front view, it is reported UNMEASURED or
ESTIMATED with the method named. Never a guess presented as a fact.
"""
import json
from pathlib import Path

import numpy as np

SCR = Path(r"C:\Users\developer\AppData\Local\Temp\claude"
           r"\C--Projects-vrchat-avatar-factory"
           r"\2801771a-5866-4f35-80f3-7c1f3d762592\scratchpad")

CUFF = ("dark", "gold", "green")


def runmed(v, w=7):
    out = []
    for i in range(len(v)):
        lo, hi = max(0, i - w // 2), min(len(v), i + w // 2 + 1)
        out.append(float(np.median(v[lo:hi])))
    return np.array(out)


def main():
    doc = json.loads((SCR / "target-landmarks.json").read_text(
        encoding="utf-8"))
    out = {"convention": (
        "every axial length is along the arm's own axis; every diameter is "
        "the perpendicular width. Both are de-slanted by cos(theta) from the "
        "raster measurement, theta being the arm's angle to horizontal."),
        "arms": {}}

    for label, arm in doc["arms"].items():
        if "UNMEASURED" in arm:
            out["arms"][label] = {"UNMEASURED": arm["UNMEASURED"]}
            continue
        prof = arm["width_profile"]
        scale = float(arm["axial_scale_px_per_x"])      # 1/cos(theta)
        # order the profile DISTAL -> PROXIMAL by |x - extremity|
        ext = float(arm["traced_from_extremity_x"])
        prof = sorted(prof, key=lambda r: abs(r["x"] - ext))
        axial = np.array([abs(r["x"] - ext) * scale for r in prof])
        # raster width is a vertical chord: true diameter = width*cos(theta)
        diam = np.array([r["width_px"] / scale for r in prof])
        cls = [r["class"] for r in prof]
        smooth = runmed(diam, 7)

        # --- bands, in axial coordinates from the extremity ----------
        bands = []
        cur = None
        for i in range(len(cls)):
            k = "cuff" if cls[i] in CUFF else cls[i]
            if cur and cur["class"] == k:
                cur["i1"] = i
            else:
                if cur and (cur["i1"] - cur["i0"] + 1) >= 4:
                    bands.append(cur)
                cur = {"class": k, "i0": i, "i1": i}
        if cur and (cur["i1"] - cur["i0"] + 1) >= 4:
            bands.append(cur)

        # --- the distal purple region: wrist then hand ---------------
        distal_purple = [i for i, c in enumerate(cls) if c == "purple"]
        # contiguous run starting at the extremity
        run = []
        for i in range(len(cls)):
            if cls[i] == "purple":
                run.append(i)
            elif run:
                break
        # THE FINGERTIP IS NOT THE WRIST.
        #
        # Taking the minimum of the whole distal purple run returned
        # 9.68 px at axial 1.45 -- the tip of a finger -- and every
        # ratio built on it was nonsense (cuff/diameter 7.42). The hand
        # narrows at BOTH ends. The wrist is the narrowing between the
        # PALM MAXIMUM and the pale band, so it is searched there and
        # nowhere else.
        # THE PALE BAND, not any pale pixel. The fingertip antialiases
        # to "pale" and sits at index 0, so min() over raw pale pixels
        # returned the fingertip and emptied every landmark window.
        pale_bands = [b for b in bands if b["class"] == "pale"]
        pale_distal = min(b["i0"] for b in pale_bands) if pale_bands else None
        wrist_i = hand_root_i = palm_i = None
        if run and pale_distal is not None:
            window = [i for i in run if i < pale_distal]
            if window:
                palm_i = max(window, key=lambda i: smooth[i])
                between = [i for i in window if i >= palm_i]
                if between:
                    wrist_i = min(between, key=lambda i: smooth[i])
                    # hand root: walking distally from the wrist, where
                    # the profile has risen 10% above the wrist minimum
                    ref = smooth[wrist_i]
                    hand_root_i = wrist_i
                    for j in range(wrist_i, palm_i - 1, -1):
                        if smooth[j] >= ref * 1.10:
                            hand_root_i = j
                            break

        for b in bands:
            b["axial_from_extremity_mm_px"] = [round(float(axial[b["i0"]]), 2),
                                               round(float(axial[b["i1"]]), 2)]
            b["axial_length_px"] = round(
                float(abs(axial[b["i1"]] - axial[b["i0"]])) + 1, 2)
            seg = diam[b["i0"]:b["i1"] + 1]
            b["diameter_mean_px"] = round(float(np.mean(seg)), 2)
            b["diameter_max_px"] = round(float(np.max(seg)), 2)
            del b["i0"], b["i1"]

        # the FOREARM cuff is the cuff band nearest the hand
        cuffs = [b for b in bands if b["class"] == "cuff"]
        pales = [b for b in bands if b["class"] == "pale"]
        forearm_cuff = cuffs[0] if cuffs else None
        upper_band = cuffs[1] if len(cuffs) > 1 else None
        wrap = pales[0] if pales else None

        # local limb diameter: at the wrist
        wrist_d = (float(smooth[wrist_i]) if wrist_i is not None else None)
        wrist_axial = (float(axial[wrist_i]) if wrist_i is not None else None)

        res = {
            "arm_angle_deg": arm["arm_angle_deg_from_horizontal"],
            "deslant_factor": round(scale, 4),
            "bands_distal_to_proximal": bands,
            "wrist": {"axial_px_from_extremity": None if wrist_axial is None
                      else round(wrist_axial, 2),
                      "diameter_px": None if wrist_d is None
                      else round(wrist_d, 2),
                      "how": "narrowest point of the distal purple run, on a "
                             "w=7 running median of the de-slanted diameter"},
            "hand_root": {
                "axial_px_from_extremity": (
                    None if hand_root_i is None
                    else round(float(axial[hand_root_i]), 2)),
                "diameter_px": (None if hand_root_i is None
                                else round(float(smooth[hand_root_i]), 2)),
                "how": ("walking distally from the wrist minimum until the "
                        "de-slanted diameter has risen 10% above it"),
            },
            "palm_maximum": {
                "axial_px_from_extremity": (
                    None if palm_i is None
                    else round(float(axial[palm_i]), 2)),
                "diameter_px": (None if palm_i is None
                                else round(float(smooth[palm_i]), 2)),
            },
            "elbow": {
                "UNMEASURED": (
                    "not observable in a single front view of a near-straight "
                    "arm. There is no shading or silhouette feature that "
                    "locates it, and the upper-arm band is a garment, not a "
                    "joint. Quantity (b) therefore cannot be measured from "
                    "this image."),
            },
        }
        if forearm_cuff and wrist_d:
            res["QUANTITIES"] = {
                "a_cuff_axial_over_limb_diameter": round(
                    forearm_cuff["axial_length_px"] / wrist_d, 4),
                "c_cuff_to_hand_gap_over_limb_diameter": None,
                "d_wrap_axial_over_limb_diameter": (
                    None if not wrap else
                    round(wrap["axial_length_px"] / wrist_d, 4)),
                "e_purple_wrist_over_limb_diameter": None,
                "f_cuff_max_width_over_adjacent_forearm_width": None,
                "_limb_diameter_px_used": round(wrist_d, 2),
                "_limb_diameter_is": "the de-slanted diameter at the wrist",
            }
            # gap = from cuff distal edge to hand root
            cuff_distal = forearm_cuff["axial_from_extremity_mm_px"][0]
            root_axial = (None if hand_root_i is None
                          else float(axial[hand_root_i]))
            if root_axial is not None:
                gap = abs(cuff_distal - root_axial)
                res["QUANTITIES"]["c_cuff_to_hand_gap_over_limb_diameter"] = \
                    round(gap / wrist_d, 4)
                res["QUANTITIES"]["_gap_px"] = round(gap, 2)
                if wrap:
                    purple = gap - wrap["axial_length_px"]
                    res["QUANTITIES"][
                        "e_purple_wrist_over_limb_diameter"] = round(
                            purple / wrist_d, 4)
                    res["QUANTITIES"]["_purple_wrist_px"] = round(purple, 2)
            # f: cuff max width vs forearm 10px proximal of its proximal edge
            prox_edge = forearm_cuff["axial_from_extremity_mm_px"][1]
            near = [diam[i] for i in range(len(axial))
                    if prox_edge + 4 <= axial[i] <= prox_edge + 20]
            if near:
                res["QUANTITIES"][
                    "f_cuff_max_width_over_adjacent_forearm_width"] = round(
                        forearm_cuff["diameter_max_px"] / float(
                            np.mean(near)), 4)
                res["QUANTITIES"]["_adjacent_forearm_diameter_px"] = round(
                    float(np.mean(near)), 2)
        out["arms"][label] = res

    (SCR / "target-quantities.json").write_text(
        json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print("AF_TQ_BEGIN")
    print(json.dumps(out, indent=1, default=float))
    print("AF_TQ_END")


if __name__ == "__main__":
    main()
