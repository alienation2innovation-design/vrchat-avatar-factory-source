"""Where a replacement hand attaches beneath a separate cuff: the elected
anatomical wrist, the socket and the rim, from MEASURED source cues.

Gary, 2026-09-28 (replay-r1-assembly c3/c4): integrate the approved hand
"using corroborated anatomical landmarks, separately for each side. Do not
equate a garment's circumference with the skin wrist, or assume the cuff
edge or one local girth minimum alone establishes the joint", and build
"only the connection the measured assembly requires". The hand-5 landmark
contract adds: a cuff boundary may be recorded but a cuff-sourced wrist
landmark may never claim anatomical provenance.

So the WRIST is elected by `joints.agree` from two independent MEASURED
cues on the source, never from the cuff border:

  * the source's arm-centreline WAIST at the wrist (the family's own a3
    landmark, `factory/qa/armlandmarks`), and
  * the smallest ALL-SKIN section distal of the garment (stage c1's
    sampling of the source surface),

within `joints.anatomical_uncertainty(e, r, L)` where e is the extent of
the source's wrist valley (from the garment's border until the section
regains the border's radius), r the section radius at the minimum and L
the forearm length -- all measured on the source, none on a candidate.
The rig's declared Hand head is reported beside them as a DECLARED
position and its disagreement recorded; it never elects (it is not a
measurement of this source).

The SOCKET (where the body is cut) and the RIM (where the hand part is
planed) are placed INSIDE the cuff, a stated inset proximal of the cuff's
NEAREST distal border, so the join and its collar are hidden: the cuff is
used here only as the thing that hides the join, never as the wrist.
Insets are project data.
"""
from __future__ import annotations

import numpy as np

from . import joints as J


class WristStationError(ValueError):
    pass


def wrist_stations(garment_report: dict, a3_centre_source_mm, registration_offset_mm,
                   *, socket_inset_mm: float, rim_inset_mm: float) -> dict:
    """Stations along the forearm frame (mm from the forearm bone head).

    `garment_report` is stage c1's `af-limb-garment-component/1` report
    (frame, borders, source_wrist_cue with its valley); `a3_centre_source_mm`
    the a3 `wrist_waist.centre_mm` in SOURCE coordinates;
    `registration_offset_mm` maps the source into the subject (candidate =
    source + offset). Raises when a cue is missing or the cues disagree."""
    fr = garment_report["frame"]
    origin = np.asarray(fr["origin_m"], dtype=np.float64) * 1000.0
    axis = np.asarray(fr["axis"], dtype=np.float64)
    L = float(fr["forearm_length_mm"])
    cue = garment_report.get("source_wrist_cue")
    if not cue:
        raise WristStationError("c1 measured no all-skin section minimum distal of the garment")
    valley = cue.get("valley") or {}
    extent = valley.get("extent_mm")
    if not extent:
        raise WristStationError("the source wrist valley has no measured extent")
    a3_cand = np.asarray(a3_centre_source_mm, dtype=np.float64) + np.asarray(registration_offset_mm, dtype=np.float64)
    a3_st = float((a3_cand - origin) @ axis)
    cues = [J.JointCue("ARM_CENTRELINE_WAIST", a3_st, "a3 armlandmarks wrist_waist (source centreline probe)"),
            J.JointCue("SKIN_SECTION_MINIMUM", float(cue["station_mm"]),
                       "c1 smallest all-skin section distal of the garment (source surface)")]
    u = J.anatomical_uncertainty(float(extent), float(cue["mean_radius_mm"]), L)
    ag = J.agree(cues, u)
    distal = garment_report["borders_summary_mm"]["distal"]
    b1_min = float(distal[0])
    out = {"cues": [c.to_json() for c in cues], "uncertainty_mm": round(u, 3),
           "uncertainty_inputs_mm": {"valley_extent": extent, "section_radius": cue["mean_radius_mm"],
                                     "forearm_length": L},
           "agreement": ag.to_json(),
           "declared_rig_hand_head_mm": round(L, 3),
           "cuff_distal_border_mm": {"min": b1_min, "median": float(distal[1]), "max": float(distal[2]),
                                     "role": "hides the join only; never a wrist cue"}}
    if ag.status != J.AGREE:
        raise WristStationError("wrist cues do not agree: %s" % ag.note)
    W = float(ag.elected_along)
    S = b1_min - float(socket_inset_mm)
    R = b1_min - float(rim_inset_mm)
    if not S < R < b1_min:
        raise WristStationError("socket %.2f and rim %.2f must lie inside the cuff, proximal of %.2f" % (S, R, b1_min))
    if W <= R:
        raise WristStationError("the elected wrist %.2f is not distal of the rim %.2f" % (W, R))
    out.update({"wrist_mm": round(W, 3), "socket_mm": round(S, 3), "rim_mm": round(R, 3),
                "rig_hand_head_minus_wrist_mm": round(L - W, 3),
                "socket_station_from_hand_head_m": round((S - L) / 1000.0, 6),
                "wrist_at_mm": round(W - S, 3), "rim_at_mm": round(R - S, 3),
                "insets_mm": {"socket": socket_inset_mm, "rim": rim_inset_mm}})
    return out
