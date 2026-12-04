"""Sign convention for the bone-elbow versus visible-elbow distance.

STATION runs along the chord from the SHOULDER to the WRIST, so a larger
station is more DISTAL. `offset_from_bone_elbow_mm` is `visible - bone`.
The reported `bone_minus_visible_mm = bone - visible` is therefore

    positive  -> the BONE is DISTAL of the visible landmark
    negative  -> the BONE is PROXIMAL of the visible landmark

The first version of `elbow_landmark_measure.py` labelled the positive case
"bone elbow is PROXIMAL" -- exactly reversed -- and the arm-v4 note that
followed ("bone proximal of the crease by 16-27 mm") was correct only because
the numbers were read from `offset_from_bone_elbow_mm`, not from that label.
"""

BONE_DISTAL = "bone_distal_of_visible"
BONE_PROXIMAL = "bone_proximal_of_visible"
COINCIDENT = "coincident"


def bone_minus_visible_mm(bone_station_mm: float, visible_station_mm: float) -> float:
    return bone_station_mm - visible_station_mm


def bone_side_of_visible(bone_minus_visible: float, tolerance_mm: float = 0.5) -> str:
    if abs(bone_minus_visible) <= tolerance_mm:
        return COINCIDENT
    return BONE_DISTAL if bone_minus_visible > 0 else BONE_PROXIMAL


SIGN_NOTE = ("positive = the bone elbow is DISTAL of the visible landmark by that many mm; "
             "negative = PROXIMAL (station runs shoulder -> wrist)")
