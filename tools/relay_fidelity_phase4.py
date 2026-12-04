"""PHASE 4 DECLARATIONS (Codex ruling on eef38ef9, Option A), as DATA.  Host only: numpy.  This module measures nothing and derives no limit.

It holds, in one hashed place and BEFORE the Phase 4 derivation or the fresh held-out FW5 is built or measured:
  * the shallower POSITIVE dent controls (nearby to the declared dent negatives, so the new local residual keys cannot reject ordinary carrier approximation noise);
  * the new NEGATIVE controls (N32 displaced patch beyond the channel sampling distance, N33 eye-side swap, N34 texture-noise patch);
  * the rule that turns a dent's CONSTRUCTION (radius, depth) into the residual keys it is declared to violate (analytic, from the mechanism; never from a result);
  * the REPLACEMENT map of every key that was open after Phase 3: the replacement keys a DIAGNOSTIC disposition would name, fixed in advance;
  * the classification rules the derivation applies to each null key.
The fresh held-out carrier FW5 and the retirement of FW4 are declared in tools.relay_fidelity_featureweighted."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from factory.qa import face_local_residual as LR

TOOL_NAME = "tools.relay_fidelity_phase4"
TOOL_VERSION = "1"
DEFECT_NORM = 0.0015                       # == face_fidelity.UNMASKED_DEFECT_NORM, the existing declared depth pixel threshold
LENGTH_SCALE_M = 0.228895988               # the frozen cameras' common length scale (derived-cameras-proposal.json)
TAU_MM = DEFECT_NORM * LENGTH_SCALE_M * LR.UNIT_MM        # 0.3433 mm
DECLARE_MAX_FACTOR = 2.0                   # a dent declares resid_inward_max_mm when its depth is at least this many pixel thresholds
DECLARE_COMPONENT_FACTOR = 4.0             # ... resid_inward_component_mm2 when the area above the pixel threshold is at least this many minimum components
DECLARE_MEAN_FACTOR = 1.0                  # ... resid_local_mean_<S>mm_max_mm when the best S x S window mean of the ideal profile is at least this many pixel thresholds
DECLARE_FLIP_FACTOR = 4.0                  # a flipped patch declares resid_flip_normal_component_mm2 when its area is at least this many minimum flip components
GRID_MM = 0.25                             # integration grid of the analytic profile


def canon(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ideal_dent(radius_mm: float, depth_mm: float, grid_mm: float = GRID_MM) -> np.ndarray:
    """The frontal depth profile (mm, positive = inward) of the cos^2 dent the control builder displaces (d_dent), on a grid of grid_mm."""
    n = int(math.ceil(2 * radius_mm / grid_mm)) + 1
    ax = (np.arange(n) - (n - 1) / 2.0) * grid_mm
    r = np.hypot(*np.meshgrid(ax, ax))
    return np.where(r < radius_mm, depth_mm * np.cos(np.pi * r / (2 * radius_mm)) ** 2, 0.0)


def best_window_mean(z: np.ndarray, side_mm: float, grid_mm: float = GRID_MM) -> float:
    """Largest mean of z over a side_mm x side_mm window (windows may extend past z, where the profile is 0)."""
    w = max(1, int(round(side_mm / grid_mm)))
    p = np.pad(z, w)
    s = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    s[1:, 1:] = p.cumsum(0).cumsum(1)
    sums = s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]
    return float(sums.max() / (w * w))


def dent_residual_keys(radius_mm: float, depth_mm: float) -> list:
    """The residual keys a dent is DECLARED to violate, from its ideal profile alone (a mechanism, not a measurement).  A key that the ideal dent would not clearly exceed is not declared."""
    z = ideal_dent(radius_mm, depth_mm)
    keys = []
    if depth_mm * math.pi / (2.0 * radius_mm) > LR.RESID_SLOPE:        # the flank of the ideal profile is steeper than a smooth dent may be: the measurement excludes cliffs, so no residual key is declared
        return keys
    if depth_mm >= DECLARE_MAX_FACTOR * TAU_MM:
        keys.append("resid_inward_max_mm")
    if float((z > TAU_MM).sum()) * GRID_MM ** 2 >= DECLARE_COMPONENT_FACTOR * LR.MIN_COMPONENT_MM2:
        keys.append("resid_inward_component_mm2")
    for s in LR.SCALES_MM:
        if best_window_mean(z, s) >= DECLARE_MEAN_FACTOR * TAU_MM:
            keys.append(f"resid_local_mean_{int(s)}mm_max_mm")
    return keys


def flip_residual_keys(radius_mm: float) -> list:
    return ["resid_flip_normal_component_mm2"] if math.pi * radius_mm ** 2 >= DECLARE_FLIP_FACTOR * LR.MIN_FLIP_COMPONENT_MM2 else []


# ---- the shallower POSITIVE controls: the same declared places as the dent negatives, a fraction of their depth, all below the pixel threshold (0.343 mm)
SHALLOW_POSITIVES = (
    {"id": "S1_dent_cheek_6mm_0p25mm", "where": "cheek", "radius_mm": 6.0, "depth_mm": 0.25, "near": "N22_dent_small_outside_mask (6 mm / 1.0 mm)"},
    {"id": "S2_dent_forehead_8mm_0p25mm", "where": "forehead", "radius_mm": 8.0, "depth_mm": 0.25, "near": "N27_dent_forehead_8mm_2mm"},
    {"id": "S3_dent_mouth_corner_6mm_0p2mm", "where": "mouth_corner", "radius_mm": 6.0, "depth_mm": 0.2, "near": "N29_dent_mouth_corner_6mm_2mm"},
    {"id": "S4_dent_jaw_12mm_0p2mm", "where": "jaw", "radius_mm": 12.0, "depth_mm": 0.2, "near": "N28_dent_jaw_12mm_4mm"},
)

# ---- the new NEGATIVE controls (built from the same FW1 base as N22-N31)
N32 = {"id": "N32_dent_cheek_displaced_10mm_30mm", "where": "cheek", "radius_mm": 10.0, "depth_mm": 30.0,
       "channel_violates": ["ch.miss_fraction"],
       "description": "LOCAL (Phase 4, declared before measuring): the cheek patch displaced 30 mm inward (radius 10 mm, cos^2 profile): the centre lies beyond the channel sampling distance (20 mm) of the source, so carrier samples have NO matching source point (a missing-sample defect)"}
N33 = {"id": "N33_eye_sides_swapped", "violates": ["eye_side_margin", "eye_own_err_mean"],
       "description": "LOCAL (Phase 4, declared before measuring): the baked colours of the left and right eye-ring atlas cells are exchanged through the x-mirror about the eye midpoint (each eye wears the other eye's texture); geometry untouched.  A real left/right asymmetry: each eye's own-side error rises and the margin against the opposite side falls"}
N34 = {"id": "N34_texture_noise_cheek_patch", "radius_mm": 10.0, "sigma": 8.0 / 255.0, "detail": "gain",
       "description": "LOCAL (Phase 4, declared before measuring): Gaussian noise (sigma 8/255 per channel, seeded) added to the baked base colour only in the atlas cells of the cheek triangles within 10 mm of the cheek point: RAISES local detail, the direction no blur can produce (the detail_ratio_tile_max keys had no declaring negative)"}
FLIP_RADIUS_MM = 10.0                      # N31 (unchanged, Phase 3)

# ---- what each previously-OPEN key may be replaced by, fixed BEFORE any Phase 4 number exists.  "DIAGNOSTIC" is allowed only when the derivation PROVES (per declaring negative) that at least one
#      replacement key, which has a numeric frozen limit, flags that negative.  A key that fails the proof stays OPEN and the class cannot be frozen.
DIAGNOSTIC_REPLACEMENTS = {
    "normal_p99_deg": {"covers": "a localized or global normal mismatch (view p99)", "replaced_by": ["ch.normal_angle_p95_deg", "ch.normal_angle_p99_deg", "resid_flip_normal_component_mm2"],
                       "also_named": ["rim orientation gates and exterior geometry apply only where an open aperture exists (N/A on closed-lid carriers); they are NOT claimed as replacements here"]},
    "unmasked_depth_dev_max_norm": {"covers": "a localized depth excursion anywhere in the silhouette", "replaced_by": ["resid_inward_max_mm", "resid_inward_component_mm2", "depth_p95_norm", "unmasked_depth_dev_p99_norm"]},
    "unmasked_depth_defect_area_fraction": {"covers": "area of depth deviation", "replaced_by": ["resid_inward_component_mm2", "resid_local_mean_12mm_max_mm", "depth_p95_norm", "unmasked_depth_dev_p99_norm"]},
    "depth_tile_mean_x1": {"covers": "worst small-tile mean depth error", "replaced_by": ["resid_local_mean_6mm_max_mm", "resid_inward_max_mm"]},
    "depth_tile_mean_x2": {"covers": "worst mid-tile mean depth error", "replaced_by": ["resid_local_mean_8mm_max_mm", "resid_local_mean_12mm_max_mm"]},
    "depth_largest_component_fraction": {"covers": "largest connected depth defect", "replaced_by": ["resid_inward_component_mm2"]},
    "depth_defect_area_fraction": {"covers": "total depth defect area", "replaced_by": ["resid_inward_component_mm2", "resid_local_mean_12mm_max_mm"]},
    "normal_tile_mean_x1": {"covers": "worst small-tile mean normal error", "replaced_by": ["resid_flip_normal_component_mm2", "ch.normal_angle_p95_deg"]},
    "normal_tile_mean_x2": {"covers": "worst mid-tile mean normal error", "replaced_by": ["resid_flip_normal_component_mm2", "ch.normal_angle_p95_deg"]},
    "normal_tile_mean_x4": {"covers": "worst large-tile mean normal error", "replaced_by": ["resid_flip_normal_component_mm2", "ch.normal_angle_p95_deg", "ch.normal_angle_p99_deg"]},
    "normal_largest_component_fraction": {"covers": "largest connected normal defect", "replaced_by": ["resid_flip_normal_component_mm2", "ch.normal_angle_p95_deg"]},
    "normal_defect_area_fraction": {"covers": "total normal defect area", "replaced_by": ["resid_flip_normal_component_mm2", "ch.normal_angle_p95_deg"]},
    "albedo_tile_mean_x1": {"covers": "worst small-tile mean albedo error", "replaced_by": ["albedo_err_p95", "albedo_bad_fraction", "ch.albedo_err_p95", "ch.albedo_bad_fraction"]},
    "albedo_tile_mean_x2": {"covers": "worst mid-tile mean albedo error", "replaced_by": ["albedo_err_p95", "albedo_bad_fraction", "ch.albedo_err_p95", "ch.albedo_bad_fraction"]},
    "albedo_err_mean": {"covers": "mean albedo error", "replaced_by": ["albedo_err_p95", "albedo_bad_fraction", "ch.albedo_err_p95", "ch.albedo_bad_fraction"]},
    "ch.albedo_err_mean": {"covers": "channel mean albedo error", "replaced_by": ["ch.albedo_err_p95", "ch.albedo_bad_fraction", "albedo_err_p95", "albedo_bad_fraction"]},
    "ch.position_distance_p95_m": {"covers": "carrier surface displacement", "replaced_by": ["depth_p95_norm", "unmasked_depth_dev_p99_norm", "resid_inward_max_mm", "resid_inward_component_mm2"]},
}
# keys that are REQUIRED (a real separable control is declared for each; no replacement is allowed)
REQUIRED_KEYS = {
    "eye_side_margin": "N33_eye_sides_swapped",
    "albedo_detail_ratio_tile_max_x1": "N34_texture_noise_cheek_patch", "albedo_detail_ratio_tile_max_x2": "N34_texture_noise_cheek_patch", "albedo_detail_ratio_tile_max_x4": "N34_texture_noise_cheek_patch",
}
# keys judged STRUCTURALLY (a fixed requirement instead of a calibrated number)
STRUCTURAL_KEYS = {"ch.miss_fraction": {"rule": "ZERO missing samples: every carrier surface sample must have a source point within the channel sampling distance", "control": "N32_dent_cheek_displaced_10mm_30mm"}}

CLASSIFICATION_RULES = (
    "Every key that has a null limit after the derivation is classified exactly once, and none is deleted or passed silently:",
    "REQUIRED - the key has declaring negatives and the derivation separated it (a numeric frozen limit), or it is listed in REQUIRED_KEYS and separated by its named control;",
    "STRUCTURAL - the key is in STRUCTURAL_KEYS: the requirement is an exact fail-closed rule (zero missing samples), proven by its named negative failing and by every positive passing;",
    "DIAGNOSTIC - the key is in DIAGNOSTIC_REPLACEMENTS, EVERY replacement has a numeric frozen limit, and the coverage proof holds: each negative that declares the key violated is flagged by at least one replacement key (recorded per negative);",
    "NOT_APPLICABLE - a source fact with a re-derivable test (only uv_displacement_p95 and texture_pixel_mismatch_fraction for this class; unchanged);",
    "OPEN - anything else.  Any OPEN key, any uncovered declared violation, or any failed positive means the class is NOT frozen.")


def declaration() -> dict:
    d = {"schema": "relay-phase4-declaration/1", "tool": f"{TOOL_NAME}/{TOOL_VERSION}", "ruling": "Codex on eef38ef9, Option A: two predeclared mechanism-specific measurements; close the open-key inventory by mechanism; one derivation and exactly one fresh held-out measurement; no threshold change after the held-out is seen",
         "local_residual": LR.declaration(), "local_residual_sha256": canon(LR.declaration()),
         "pixel_threshold_mm": round(TAU_MM, 6), "declare_factors": {"max": DECLARE_MAX_FACTOR, "component": DECLARE_COMPONENT_FACTOR, "mean": DECLARE_MEAN_FACTOR, "flip": DECLARE_FLIP_FACTOR},
         "shallow_positives": list(SHALLOW_POSITIVES), "negatives_added": [N32, N33, N34],
         "dent_negatives_residual_keys": {nid: dent_residual_keys(r, d_) for nid, r, d_ in (("N22_dent_small_outside_mask", 6.0, 1.0), ("N26_dent_cheek_low_10mm_3mm", 10.0, 3.0), ("N27_dent_forehead_8mm_2mm", 8.0, 2.0),
                                                                                               ("N28_dent_jaw_12mm_4mm", 12.0, 4.0), ("N29_dent_mouth_corner_6mm_2mm", 6.0, 2.0), ("N30_dent_cheek_16mm_5mm", 16.0, 5.0),
                                                                                               (N32["id"], N32["radius_mm"], N32["depth_mm"]))},
         "shallow_positive_residual_keys_if_they_were_negatives": {p["id"]: dent_residual_keys(p["radius_mm"], p["depth_mm"]) for p in SHALLOW_POSITIVES},
         "n31_flip_keys": flip_residual_keys(FLIP_RADIUS_MM), "diagnostic_replacements": DIAGNOSTIC_REPLACEMENTS, "required_keys": REQUIRED_KEYS, "structural_keys": STRUCTURAL_KEYS,
         "classification_rules": list(CLASSIFICATION_RULES),
         "protocol": ["declare and commit (this file) before any Phase 4 derivation or build", "supplement the cached derivation controls with the new keys; build the added controls from the cached FW1 base",
                      "ONE derivation (FW1, FW2 and the shallow positives against every declared negative), hashed before FW5 is built", "build and measure FW5 exactly once against the frozen limits",
                      "no threshold, scale, area rule or replacement list changes after FW5 is seen; a failure is a recorded failure"]}
    d["declaration_sha256"] = canon({k: v for k, v in d.items() if k != "declaration_sha256"})
    return d
