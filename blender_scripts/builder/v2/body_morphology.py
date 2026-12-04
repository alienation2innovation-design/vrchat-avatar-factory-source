"""LB-1B1 deterministic body-proportion morphology engine (pure math).

The BODY sibling of `face_morphology`: canonical `lb1-r9-body`
+ body-morphology version + a validated 18-field vector = a
deterministic DERIVED body. Canonical bytes never change; the neutral
vector (all zeros) reproduces the canonical body BYTE-identically
(hard-gated, not approximated).

THE FROZEN 26-FIELD CONTRACT (approved; do not rename/merge/add):
  LB-1B1 structural (18, GATE-LB-BODY-STRUCTURE approved):
  torso frame   shoulder_width, ribcage_width, ribcage_depth,
                waist_width, waist_depth, hip_width, hip_depth,
                torso_length
  chest         breast_volume, chest_projection
  neck          neck_length, neck_thickness
  limb lengths  upperarm_length, forearm_length, thigh_length,
                shin_length
  extremities   hand_scale, foot_scale
  LB-1C mass/definition (8, body-morphology-1.1.0):
  masses        pec_mass, deltoid_mass, glute_mass, upperarm_mass,
                forearm_mass, thigh_mass, calf_mass
  definition    abdomen_definition
  BYTE-COMPAT: any vector using only the 18 structural fields
  reproduces body-morphology-1.0.0 geometry byte-identically
  (test-pinned). MUSCULARITY is a META macro over the LB-1C fields
  (resolve_muscularity) — never a vector field.

FIELD MODEL (fixed composition contract, the proven face-engine
architecture):
  p' = round6( mirror( v + sum_i w_i(v) * D_i(v) ) )
  1. envelope validation — out-of-range is a BodyMorphologyError,
     NEVER a silent clamp;
  2. every field computes FROM REST geometry and sums linearly
     (superposition — order-free by construction; math.fsum per
     component); ROIs are explicit weight maps built once from rest;
  3. exact symmetry reconstruction: +x and centerline verts are
     authored, every -x vert is the exact partner mirror, centerline
     x is forced to exactly 0.0;
  4. one final round6 (sign-symmetric, so symmetry survives).

HEAD-RIGID CONTRACT (the mirror of the face engine's neck guard):
the head component AND the 54-vert neck-interface ring receive, for
EVERY vector, exactly one shared rigid translation (0, 0, dz) where
dz is the sum of the four vertical fields' envelope meters
(torso_length + neck_length + thigh_length + shin_length — the legs
lift the whole grounded body). No other field touches them. The LB-2 feline-head weld therefore consumes the
derived interface as the canonical interface plus a pure z offset —
`derived_neck_interface()` serializes exactly that, and the safety
battery proves the rigidity per vector.

GROUNDING: no field ever moves the feet down and there is no hidden
re-grounding or uniform scaling anywhere. Length fields keep the feet
planted and translate everything PROXIMAL of the absorption band
upward; foot_scale scales about a ground-plane point so the sole
stays at z = 0 exactly.

STATURE is NOT a field: `resolve_stature()` decomposes a target
standing height into the four vertical fields (torso_length,
neck_length, thigh_length, shin_length) using canonical proportions
and an auditable leg_bias, and ERRORS when the target is outside the
frozen envelopes — it never closes the gap with hidden scaling
(overall_scale stays a separate world-fitting utility outside this
engine; muscularity stays a future LB-1C macro).

PRODUCTION ENVELOPES are DISCOVERED, not guessed: candidate ladders
ran through `body_envelopes.discover()` (geometry battery + skeleton
refit + weight regeneration + beyond-envelope probes at 1.5x/2x);
the frozen values below carry margin under the first measured cliff
per field (the discovered-cliff table lives in the LB-1B1 review
pack and in the spec rows' comments).
"""

from __future__ import annotations

import math

from builder.v2 import base_data, body_audit, face_audit, skeleton_fit

BODY_MORPHOLOGY_VERSION = "body-morphology-1.1.0"

# ---------------------------------------------------------------------------
# Declarative parameter spec table (the frozen 18-field vocabulary).
#
# envelope_m: (negative bound, positive bound) in meters of the named
# physical quantity. envelope_frac: dimensionless fraction (breast
# mound-height multiple / uniform scale delta). param -1 maps to the
# negative bound, +1 to the positive bound, 0 to exactly zero
# displacement.
# ---------------------------------------------------------------------------

PARAM_SPECS = {
    # ---- torso frame ---------------------------------------------------
    "shoulder_width": {
        "primitive": "translate_x_bilateral",
        # DISCOVERED asymmetric envelope: narrowing cliffs at -6 mm
        # total (the arms_overhead pose jumps 2.63 -> 3.03 past the
        # frozen 2.8 stretch ceiling when the narrowed shoulder
        # joint crosses a weights armpit-crease mask boundary);
        # widening is clean through 2x. Production bound -4 mm keeps
        # the measured cliff at exactly 1.5x.
        "envelope_m": (-0.004, 0.044),
        "units": "total shoulder-frame width change (m); per-side "
                 "shift is half",
        "measured_cliff": "neg 1.5x (overhead armpit-crease weight "
                          "boundary); pos none through 2.0x",
        "anchor": "shoulder girdle ROI (|x|/z smoothstep from the "
                  "measured clavicle span) + whole arm components "
                  "rigid at w=1 (arm attachment coherent)",
        "descriptors_up": ("shoulder_surface_width_m",),
    },
    "ribcage_width": {
        "primitive": "scale_x_centerline",
        "envelope_m": (-0.040, 0.048),
        "units": "total thoracic-cage width change (m)",
        "anchor": "torso ribcage z-band (waist->upperchest), axilla "
                  "taper at the arm boundary rings",
        "descriptors_up": ("ribcage_width_m", "chest_width_m"),
    },
    "ribcage_depth": {
        "primitive": "scale_y_about",
        "envelope_m": (-0.030, 0.040),
        "units": "total thoracic-cage depth change (m)",
        "anchor": "same ribcage band, scaled about the band's rest "
                  "mid-depth",
        "descriptors_up": ("ribcage_depth_m", "chest_depth_m"),
    },
    "waist_width": {
        "envelope_m": (-0.048, 0.040),
        "primitive": "scale_x_centerline",
        "units": "total waist width change (m)",
        "anchor": "torso waist z-band over the reinforced r9 "
                  "waist/abdomen rings",
        "descriptors_up": ("waist_width_m",),
    },
    "waist_depth": {
        "primitive": "scale_y_about",
        "envelope_m": (-0.034, 0.034),
        "units": "total waist depth change (m)",
        "anchor": "waist band, about its rest mid-depth",
        "descriptors_up": ("waist_depth_m",),
    },
    "hip_width": {
        "primitive": "scale_x_centerline",
        "envelope_m": (-0.052, 0.044),
        "units": "total hip/pelvis width change (m)",
        "anchor": "hip z-band across torso + upper legs (continuous "
                  "over the leg boundary rings); scale-about-"
                  "centerline keeps crotch displacement "
                  "proportionally small",
        "descriptors_up": ("hip_width_m",),
    },
    "hip_depth": {
        "primitive": "scale_y_about",
        "envelope_m": (-0.038, 0.038),
        "units": "total hip/pelvis depth change (m)",
        "anchor": "hip band, about its rest mid-depth (glute + pubis "
                  "compress toward center, shape preserved)",
        "descriptors_up": ("hip_depth_m",),
    },
    "torso_length": {
        "primitive": "translate_z_ramp",
        "envelope_m": (-0.036, 0.044),
        "units": "trunk lengthening (m); + = longer torso",
        "anchor": "piecewise stations: pelvis/legs fixed, absorption "
                  "across the reinforced r9 waist/abdomen band, "
                  "chest + shoulder girdle + arms + neck + head "
                  "translate rigidly up",
        "descriptors_up": ("torso_length_m", "standing_height_m"),
    },
    # ---- chest structure -----------------------------------------------
    "breast_volume": {
        "primitive": "mound_height_y",
        "envelope_frac": (-1.0, 0.6),
        "units": "signed multiple of the measured rest mound height "
                 "h(v); -1 maps the chest surface exactly onto the "
                 "fitted chest wall (mound resorbed AND cleavage "
                 "valley lifted - a continuous wall, not a dented "
                 "flatten); + = fuller mound",
        "anchor": "rest chest-wall reconstruction (per-meridian "
                  "cubic-Hermite z-bridge, wall-field smoothed) + "
                  "signed mound-height map over the measured mound "
                  "disc; weight is intrinsically ~0 wherever h ~ 0",
        "measured_cliff": "neg 1.5x (face flips past full resorb); "
                          "pos none through 2.0x",
        "descriptors_up": (),
    },
    "chest_projection": {
        "primitive": "translate_y_forward",
        "envelope_m": (-0.008, 0.012),
        "units": "forward (character -y) anterior thoracic-wall "
                 "carriage (m); moves wall and any remaining mound "
                 "TOGETHER (independent of breast_volume by "
                 "construction)",
        "anchor": "front upper-torso plate (clavicle band -> upper "
                  "abdomen), axilla taper, |x| taper",
        "descriptors_up": (),
    },
    # ---- neck ----------------------------------------------------------
    "neck_length": {
        "primitive": "translate_z_ramp",
        "envelope_m": (-0.008, 0.012),
        "units": "neck lengthening (m); head + interface ring "
                 "translate rigidly (dz), absorption on the neck "
                 "column, clavicle/shoulder pinned",
        "anchor": "ring-distance ramp on the neck column above the "
                  "trapezius line",
        "measured_cliff": "neg 2.0x (face flips); pos none "
                          "through 2.0x",
        "descriptors_up": ("neck_length_m", "standing_height_m"),
    },
    "neck_thickness": {
        "primitive": "scale_radial_neck",
        "envelope_m": (-0.009, 0.009),
        "units": "neck-column radius change (m); zero AT the "
                 "interface ring (ring geometry changes only by the "
                 "rigid dz)",
        "anchor": "neck column band below the interface ring, "
                  "radial about the ring axis",
        "measured_cliff": "pos 1.5x (face flips at the ring "
                          "approach); neg none through 2.0x",
        "descriptors_up": ("neck_width_m", "neck_depth_m"),
    },
    # ---- limb lengths (protected-joint segment-lengthen primitive) -----
    "upperarm_length": {
        "primitive": "translate_axis_ramp",
        "envelope_m": (-0.018, 0.026),
        "units": "humerus lengthening along the measured A-pose "
                 "shoulder->elbow axis (m); shoulder attach "
                 "protected, mid-humerus belly absorbs, elbow "
                 "complex + forearm + hand translate rigidly",
        "anchor": "arm component, station t along shoulder->elbow",
        "descriptors_up": ("upperarm_length_m",),
    },
    "forearm_length": {
        "primitive": "translate_axis_ramp",
        "envelope_m": (-0.020, 0.028),
        "units": "forearm lengthening along elbow->wrist (m); elbow "
                 "protected, mid-forearm absorbs, wrist + hand "
                 "translate rigidly",
        "anchor": "arm component, station t along elbow->wrist",
        "descriptors_up": ("forearm_length_m",),
    },
    "thigh_length": {
        "primitive": "translate_z_ramp",
        "envelope_m": (-0.028, 0.040),
        "units": "vertical thigh lengthening (m); feet stay planted, "
                 "knee complex fixed, reinforced mid-thigh belly "
                 "absorbs, hip/pelvis and everything above translate "
                 "rigidly up",
        "anchor": "leg component z-stations across the r9 thigh "
                  "rings; r6 knee band untouched",
        "descriptors_up": ("thigh_length_m", "standing_height_m"),
    },
    "shin_length": {
        "primitive": "translate_z_ramp",
        "envelope_m": (-0.028, 0.040),
        "units": "vertical shin lengthening (m); foot/ankle fixed, "
                 "reinforced mid-shin belly absorbs, knee and "
                 "everything above translate rigidly up",
        "anchor": "leg component z-stations across the r9 shin "
                  "rings; ankle complex untouched",
        "descriptors_up": ("shin_length_m", "standing_height_m"),
    },
    # ---- LB-1C mass / definition (body-morphology-1.1.0) ---------------
    # Soft-tissue fields layered on the structural frame: muscle
    # masses are rest-normal or radial-axis offsets in meters; every
    # 18-field-only vector stays BYTE-identical to 1.0.0 (test-pinned).
    "pec_mass": {
        "primitive": "normal_offset",
        "normal_sign": 1.0,
        "envelope_m": (-0.008, 0.012),
        "units": "pectoral-plate offset along rest normals (m); "
                 "+ = muscular plate, - = hollow chest",
        "anchor": "front chest plate (pec z-band, sternal-gap taper "
                  "keeps the midline furrow, axilla taper); layers "
                  "on whatever wall breast_volume produced",
        "descriptors_up": (),
    },
    "deltoid_mass": {
        "primitive": "normal_offset",
        "normal_sign": 1.0,
        # DISCOVERED asymmetric envelope: hollowing past -6 mm trips
        # the overhead pose (2.64 -> 3.05 past the frozen 2.8
        # stretch ceiling — the deflated cap shortens rest edges
        # right on the most rotation-critical joint). -4 mm keeps
        # the measured cliff at exactly 1.5x; +9 mm is clean.
        "envelope_m": (-0.004, 0.009),
        "units": "shoulder-cap offset along rest normals (m)",
        "measured_cliff": "neg 1.5x (overhead stretch); pos none "
                          "through 2.0x",
        "anchor": "deltoid.L/R landmark region (torso + upper-arm "
                  "verts across the boundary ring, radial "
                  "plateau+feather)",
        "descriptors_up": (),
    },
    "glute_mass": {
        "primitive": "normal_offset",
        "normal_sign": 1.0,
        "envelope_m": (-0.010, 0.012),
        "units": "glute offset along rest normals (m)",
        "anchor": "glute.L/R landmark region, back-facing only, "
                  "sacrum midline taper; crotch untouched",
        "descriptors_up": (),
    },
    "upperarm_mass": {
        "primitive": "radial_axis_offset",
        "envelope_m": (-0.005, 0.008),
        "units": "radial belly offset about the shoulder->elbow "
                 "axis (m)",
        "anchor": "arm component, station band over the measured "
                  "biceps/triceps belly; shoulder attach + elbow "
                  "complex protected",
        "descriptors_up": (),
    },
    "forearm_mass": {
        "primitive": "radial_axis_offset",
        "envelope_m": (-0.005, 0.008),
        "units": "radial belly offset about the elbow->wrist axis "
                 "(m)",
        "anchor": "arm component, mid-forearm band; elbow + wrist "
                  "protected",
        "descriptors_up": (),
    },
    "thigh_mass": {
        "primitive": "radial_axis_offset",
        "envelope_m": (-0.008, 0.012),
        "units": "radial belly offset about the hip->knee axis (m); "
                 "inner-facing share reduced (crotch clearance)",
        "anchor": "leg component over the r9 thigh rings; r6 knee "
                  "approach untouched",
        "descriptors_up": (),
    },
    "calf_mass": {
        "primitive": "radial_axis_offset",
        "envelope_m": (-0.007, 0.010),
        "units": "radial belly offset about the knee->ankle axis "
                 "(m)",
        "anchor": "leg component over the r9 shin rings; knee + "
                  "ankle protected",
        "descriptors_up": (),
    },
    "abdomen_definition": {
        "primitive": "normal_offset",
        "normal_sign": -1.0,
        "envelope_m": (-0.010, 0.008),
        "units": "abdominal-wall definition (m); + = lean/tight "
                 "with the linea-alba groove engaged, - = soft "
                 "round belly (the groove share then reads as the "
                 "natural midline lag)",
        "anchor": "front abdominal wall below the ribcage (the r9 "
                  "waist/abdomen rings) + the abdomen_midline "
                  "groove path at extra weight; smooth only — "
                  "crisp definition stays a material-layer job",
        "descriptors_up": (),
    },
    # ---- extremities ---------------------------------------------------
    "hand_scale": {
        "primitive": "scale_uniform_about",
        "envelope_frac": (-0.12, 0.14),
        "units": "uniform hand scale delta about the wrist frame "
                 "(fraction); fingers/fist geometry scale as a unit",
        "anchor": "arm-component verts beyond the wrist plane along "
                  "the forearm axis, feathered at the wrist",
        "descriptors_up": ("hand_length_m", "hand_width_m"),
    },
    "foot_scale": {
        "primitive": "scale_uniform_about",
        "envelope_frac": (-0.12, 0.14),
        "units": "uniform foot scale delta about the grounded "
                 "ankle-frame point (fraction); the sole stays at "
                 "z = 0 exactly",
        "anchor": "leg-component verts below the ankle band, "
                  "feathered at the ankle",
        "descriptors_up": ("foot_length_m", "foot_width_m"),
    },
}
PARAM_ORDER = tuple(sorted(PARAM_SPECS))
assert len(PARAM_ORDER) == 26
# The LB-1B1 structural subset (byte-compat contract: any vector
# using only these fields reproduces body-morphology-1.0.0 output
# BYTE-identically; test-pinned against frozen 1.0.0 hashes).
STRUCTURAL_FIELDS = tuple(sorted(
    ("shoulder_width", "ribcage_width", "ribcage_depth",
     "waist_width", "waist_depth", "hip_width", "hip_depth",
     "torso_length", "breast_volume", "chest_projection",
     "neck_length", "neck_thickness", "upperarm_length",
     "forearm_length", "thigh_length", "shin_length",
     "hand_scale", "foot_scale")))
MASS_FIELDS = tuple(sorted(
    ("pec_mass", "deltoid_mass", "glute_mass", "upperarm_mass",
     "forearm_mass", "thigh_mass", "calf_mass",
     "abdomen_definition")))
assert set(STRUCTURAL_FIELDS) | set(MASS_FIELDS) == set(PARAM_ORDER)

# ---------------------------------------------------------------------------
# Frozen ROI constants (rest-measured on canonical lb1-r9-body; the
# z anchors quoted in comments come from the frozen v1 landmark
# centroids: pelvis 0.822, waist 1.023, chest 1.134, upperchest
# 1.244, neck_base 1.395, shoulder 1.267; interface ring z
# 1.373..1.438; arm boundary ring z 1.20..1.26; leg boundary ring z
# 0.69..0.72; r9 waist/abdomen rings z 0.99..1.10; r9 thigh belly
# z 0.54..0.68; knee 0.464; ankle 0.099).
# ---------------------------------------------------------------------------

# Torso frame z-bands: plateau + ASYMMETRIC feathers. The feathers
# are deliberately long and the adjacent bands' feathers overlap —
# measured on the first render pass, ±50 mm changes with short
# 45 mm feathers carved visible shelves at the hip/thigh junction
# and an abdomen flare in the waist->hip gap. The descriptor
# stations (hip 0.822 / waist 1.023 / ribcage 1.079) stay at w = 1.
# hip band (torso + upper legs, z-continuous across the leg rings;
# the long lower feather lets the upper thigh follow the pelvis)
HIP_PLATEAU = (0.755, 0.895)
HIP_FEATHER_LO = 0.125
HIP_FEATHER_HI = 0.060
# waist band (over the r9 waist/abdomen reinforcement)
WAIST_PLATEAU = (0.955, 1.065)
WAIST_FEATHER_LO = 0.058
WAIST_FEATHER_HI = 0.062
# ribcage band (waist -> upperchest thoracic cage)
RIB_PLATEAU = (1.070, 1.215)
RIB_FEATHER_LO = 0.058
RIB_FEATHER_HI = 0.050
# torso scale fields taper to zero approaching the arm boundary
# rings (the axilla feather boundary); the chest fields use a longer
# taper (measured: the short taper left a lateral pocket beside the
# resorbed mound)
ARM_RING_TAPER_M = 0.055
CHEST_ARM_TAPER_M = 0.080
# shoulder girdle ROI (translate): |x| rise and z rise
SHOULDER_X0 = 0.050
SHOULDER_X_BAND = 0.085
SHOULDER_Z0 = 1.165
SHOULDER_Z_BAND = 0.050
# torso_length absorption band (the r9 waist/abdomen ring zone)
TORSO_LEN_BAND = (0.925, 1.080)
# thigh_length absorption band (the r9 thigh-ring belly zone,
# strictly above the protected r6 knee approach)
THIGH_LEN_BAND = (0.530, 0.660)
# shin_length absorption band (the r9 shin-ring belly zone,
# strictly between the ankle complex and the r6 knee zone)
SHIN_LEN_BAND = (0.180, 0.380)
# arm segment absorption stations (fraction t along the segment axis)
UPPERARM_LEN_BAND = (0.360, 0.740)
FOREARM_LEN_BAND = (0.300, 0.680)
# neck column: radial cut about the ring axis + z floor
NECK_RADIAL_CUT_M = 0.078
NECK_RADIAL_BAND_M = 0.020
NECK_Z_FLOOR = 1.290
NECK_Z_RISE = 0.040
# neck_length ramp: distance-to-ring falloff + clavicle pin
NECK_LEN_RING_D0 = 0.002
NECK_LEN_RING_BAND = 0.070
NECK_CLAVICLE_PIN_M = 0.045
# neck_thickness: zero at the ring, rises with ring distance
NECK_THICK_RING_D0 = 0.004
NECK_THICK_RING_BAND = 0.030
# chest wall / mound (rest-measured: apex ~(0.089, -0.156, 1.184))
CHEST_BAND_Z = (1.000, 1.320)
MOUND_DISC_R = 0.062
MOUND_DISC_TAPER = 0.018
MOUND_X_MAX = 0.155
MOUND_X_TAPER = 0.030
WALL_FRONT_Y_CUT = -0.055
# chest_projection plate
CHESTPROJ_PLATEAU_Z = (1.070, 1.270)
CHESTPROJ_FEATHER_Z = 0.050
CHESTPROJ_X_FULL = 0.095
CHESTPROJ_X_BAND = 0.065
CHESTPROJ_Y_CUT = -0.050
CHESTPROJ_Y_BAND = 0.030
# hand/foot frames: the feathers sit strictly DISTAL of the wrist /
# ankle landmark rings (measured: wrist ring spans -40..+35 mm along
# the forearm axis; ankle ring spans z 0.085..0.115), so the joint
# rings never scale and the joints stay put
HAND_D0 = 0.036           # signed distance past the wrist plane
HAND_BAND = 0.030
FOOT_Z0 = 0.055           # decay start below the ankle ring
FOOT_BAND = 0.028
# mound WALL-field smoothing (see smoothed_wall): removes the
# lateral strip jitter of the meridian instrument without dulling
# the real mound shape (smoothing h itself measurably left a 15+ mm
# phantom swell after a full resorb)
WALL_SMOOTH_PASSES = 2
WALL_SMOOTH_LAMBDA = 0.5

# safety-battery windows
PROTECTED_RING_STRETCH = {
    # v1 landmark ring -> max |edge ratio - 1| under ANY vector
    "knee.L": 0.015, "knee.R": 0.015,
    "elbow.L": 0.015, "elbow.R": 0.015,
    "wrist.L": 0.05, "wrist.R": 0.05,
    "ankle.L": 0.05, "ankle.R": 0.05,
}
MIN_EDGE_KEEP_FRACTION = 0.55
CROTCH_GAP_KEEP_FRACTION = 0.60
CROTCH_BAND_Z = (0.700, 0.780)
# posed-deformation probes in the battery (riskiest pose per region)
POSE_PROBES = ("hand_fist.L", "arms_overhead_both", "deep_crouch",
               "knee_bend_strong.L", "toe_bend.L")

# ---- LB-1C mass/definition ROI constants (rest-measured) -----------
# pec plate: z band + sternal-gap and lateral tapers
PEC_PLATEAU_Z = (1.095, 1.225)
PEC_FEATHER_Z = 0.040
PEC_Y_CUT = -0.050
PEC_Y_BAND = 0.030
PEC_X_FULL = 0.125
PEC_X_BAND = 0.035
PEC_STERNAL_GAP = 0.010
PEC_STERNAL_BAND = 0.020
# deltoid cap: radial plateau+feather from the deltoid landmark set
DELTOID_PLATEAU = 0.035
DELTOID_FEATHER = 0.040
# glute: radial from the glute landmark set, back-facing only
GLUTE_PLATEAU = 0.055
GLUTE_FEATHER = 0.050
GLUTE_Y_CUT = 0.045          # back-facing floor (y is + behind)
GLUTE_Y_BAND = 0.025
GLUTE_MID_GAP = 0.012        # sacrum midline taper
GLUTE_MID_BAND = 0.025
# limb-mass station bands (fraction t along the segment axis).
# Arm bands are set from the MEASURED protected-region extents: the
# shoulder landmark region ends t 0.253 and the elbow region spans
# t 0.829..1.27 on the shoulder->elbow axis; on the elbow->wrist
# axis the elbow region ends t 0.153 and the wrist region begins
# t 0.846 — the mass influence stays strictly between them, so the
# joint landmark regions are BYTE-still under every mass vector.
UPPERARM_MASS_BAND = (0.40, 0.64)
UPPERARM_MASS_FEATHER = 0.12
FOREARM_MASS_BAND = (0.30, 0.60)
FOREARM_MASS_FEATHER = 0.13
THIGH_MASS_BAND = (0.30, 0.66)
THIGH_MASS_FEATHER = 0.12    # zero by t 0.78 — r6 approach protected
CALF_MASS_BAND = (0.22, 0.52)
CALF_MASS_FEATHER = 0.12
THIGH_INNER_REDUCE = 0.65    # inner-facing radial share removed
# abdomen definition: front wall band + linea-alba groove
ABDOMEN_PLATEAU_Z = (0.900, 1.050)
ABDOMEN_FEATHER_Z = (0.045, 0.040)
ABDOMEN_Y_CUT = -0.050
ABDOMEN_Y_BAND = 0.030
ABDOMEN_X_FULL = 0.075
ABDOMEN_X_BAND = 0.040
GROOVE_GAIN = 0.8
GROOVE_RADIUS = 0.004
GROOVE_BAND = 0.018
GROOVE_Z_MAX = 1.080         # the midline path continues up the
                             # sternum; the groove stays abdominal

# The muscularity META macro (NOT a vector field): an auditable
# fixed profile over the LB-1C fields; resolve_muscularity() turns a
# single level into an explicit low-level vector.
MUSCULARITY_PROFILE = {
    "pec_mass": 1.0, "deltoid_mass": 0.95, "glute_mass": 0.7,
    "upperarm_mass": 0.9, "forearm_mass": 0.8, "thigh_mass": 0.9,
    "calf_mass": 0.85, "abdomen_definition": 1.0,
}


class BodyMorphologyError(RuntimeError):
    """Envelope violation or STOP condition; never a silent clamp."""


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _round6(x: float) -> float:
    return round(x, 6)


def _envelope_bounds(name: str):
    spec = PARAM_SPECS[name]
    if "envelope_m" in spec:
        return spec["envelope_m"], "m"
    return spec["envelope_frac"], "frac"


def envelope_value(name: str, p: float) -> float:
    """Map param p in [-1, +1] onto the physical envelope."""
    (lo, hi), _ = _envelope_bounds(name)
    if p >= 0.0:
        return p * hi
    return -p * lo


def validate_params(params: dict) -> dict:
    """Full validated vector (every spec param present, floats). Any
    unknown name, non-finite value, or out-of-envelope value raises
    BodyMorphologyError listing EVERY violation — no clamping, ever."""
    errors = []
    for name in sorted(set(params) - set(PARAM_SPECS)):
        errors.append(f"unknown parameter {name!r}")
    full = {}
    for name in PARAM_ORDER:
        raw = params.get(name, 0.0)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            errors.append(f"{name}: not a number ({raw!r})")
            continue
        val = float(raw)
        if not math.isfinite(val):
            errors.append(f"{name}: not finite ({raw!r})")
        elif not (-1.0 <= val <= 1.0):
            (lo, hi), unit = _envelope_bounds(name)
            scale = 1000.0 if unit == "m" else 1.0
            u = "mm" if unit == "m" else "x"
            errors.append(
                f"{name}: {val} outside [-1, 1] (envelope "
                f"{lo * scale:+.2f} {u} .. {hi * scale:+.2f} {u})")
        else:
            full[name] = val
    if errors:
        raise BodyMorphologyError("; ".join(errors))
    return full


# ---------------------------------------------------------------------------
# Chest-wall reconstruction: deterministic per-meridian z-bridge.
#
# The "chest wall" under the mound is defined PER LATERAL MERIDIAN:
# for a disc vertex at (|x|, z), the wall y is the linear z-interp
# between the measured chest surface BELOW the disc and ABOVE the
# disc within the same |x| strip — the surface each meridian would
# follow if the mound were not there. This preserves the lateral
# (cylindrical) chest profile exactly, unlike a global fit or a
# harmonic membrane (both measured: the quadratic bowed the wall
# ~25 mm too far back laterally, and the harmonic fill averaged the
# flank/upper boundaries into a wall 40+ mm behind the real
# below-chest line — either would have produced the forbidden
# sunken/concave chest).
# ---------------------------------------------------------------------------

MERIDIAN_STRIP_M = 0.013
MERIDIAN_MIN_DZ = 0.004
MERIDIAN_K = 3
MERIDIAN_SLOPE_CLAMP = 1.2


def _cluster(verts, cands, k):
    pts = cands[:k]
    y = math.fsum(verts[u][1] for u in pts) / len(pts)
    z = math.fsum(verts[u][2] for u in pts) / len(pts)
    return y, z


def smoothed_wall(verts, adj, partner, disc, fill,
                  passes=None, lam=None) -> dict:
    """Laplacian-smooth the WALL field over the disc graph (fixed
    count, fsum, sorted order). The wall is smooth in reality: the
    vert-to-vert jitter is meridian-strip noise (front/side sheets
    share lateral |x| strips) and unsmoothed it measurably folded
    faces under a full resorb. Neighbors OUTSIDE the disc use their
    actual y — they sit ON the wall (h = 0) by definition — so the
    real mound shape in h is untouched."""
    passes = WALL_SMOOTH_PASSES if passes is None else passes
    lam = WALL_SMOOTH_LAMBDA if lam is None else lam
    def nb_val(wall, u):
        if u in wall:
            return wall[u]
        if partner[u] in wall:
            return wall[partner[u]]      # exact mirror (y is even)
        return verts[u][1]
    wall = dict(fill)
    for _ in range(passes):
        new_wall = {}
        for v in sorted(wall):
            nb = sorted(adj[v])
            acc = math.fsum(nb_val(wall, u) for u in nb)
            new_wall[v] = ((1.0 - lam) * wall[v]
                           + lam * acc / len(nb))
        wall = new_wall
    return wall


def _side_sample(verts, cands, k):
    """(y, z, slope dy/dz) from the k nearest + next-k samples on one
    side; slope 0 when the second cluster is unavailable; slope
    clamped (measured-surface noise guard)."""
    y1, z1 = _cluster(verts, cands, k)
    if len(cands) >= 2 * k:
        y2, z2 = _cluster(verts, cands[k:2 * k], k)
        if abs(z1 - z2) > 1e-6:
            m = (y1 - y2) / (z1 - z2)
            m = max(-MERIDIAN_SLOPE_CLAMP,
                    min(MERIDIAN_SLOPE_CLAMP, m))
            return y1, z1, m
    return y1, z1, 0.0


def meridian_wall_y(verts, band_free, disc,
                    select_verts=None) -> dict:
    """{v: wall_y} for every v in `disc`: the cubic-Hermite z-bridge
    of the measured surface below and above the mound within the same
    |x| strip — the surface each meridian would follow if the mound
    were not there (slopes from the surface itself, so the convex
    chest arc is respected; a straight chord measurably carved an
    ~10 mm shelf at the disc edge). Deterministic: fixed k clusters,
    fsum means, sorted tie-breaks, clamped slopes.

    select_verts: coordinates used for strip/neighbor SELECTION only
    (values always come from `verts`). chest_metrics selects on REST
    coordinates so the instrument keeps comparing the same meridians
    after width/length morphs (measured: an x-scale drifted morphed
    disc verts into lateral flank strips and inflated the residual
    reading by ~40 mm of phantom proudness)."""
    sel = verts if select_verts is None else select_verts
    free = sorted(band_free)
    out = {}
    for v in sorted(disc):
        x_v = abs(sel[v][0])
        z_v = sel[v][2]
        for widen in (1.0, 2.0, 4.0):
            strip = [u for u in free
                     if abs(abs(sel[u][0]) - x_v)
                     < MERIDIAN_STRIP_M * widen]
            below = sorted((u for u in strip
                            if sel[u][2] < z_v - MERIDIAN_MIN_DZ),
                           key=lambda u: (z_v - sel[u][2], u))
            above = sorted((u for u in strip
                            if sel[u][2] > z_v + MERIDIAN_MIN_DZ),
                           key=lambda u: (sel[u][2] - z_v, u))
            if below and above:
                break
        if not below or not above:
            raise BodyMorphologyError(
                f"meridian wall bridge failed at vert {v}")
        y0, z0, m0 = _side_sample(verts, below, MERIDIAN_K)
        y1, z1, m1 = _side_sample(verts, above, MERIDIAN_K)
        span = z1 - z0
        t = (verts[v][2] - z0) / span
        t2 = t * t
        t3 = t2 * t
        out[v] = ((2 * t3 - 3 * t2 + 1) * y0
                  + (t3 - 2 * t2 + t) * span * m0
                  + (-2 * t3 + 3 * t2) * y1
                  + (t3 - t2) * span * m1)
    return out


# ---------------------------------------------------------------------------
# Morph context: everything the fields need, derived once from REST.
# ---------------------------------------------------------------------------


def _min_dist_to_points(p, points) -> float:
    return min(math.dist(p, q) for q in points)


def _vertex_normals_rest(verts, faces, needed: set) -> dict:
    """Area-weighted rest vertex normals for `needed` (deterministic:
    faces in fixed index order; fsum-free accumulation matches the
    face engine's proven primitive). Used only on smooth skin."""
    acc = {v: [0.0, 0.0, 0.0] for v in needed}
    for f in faces:
        if not (set(f) & needed):
            continue
        _, n = face_audit.mesh_checks.face_area_normal(verts, f)
        for v in f:
            if v in needed:
                a = acc[v]
                a[0] += n[0]
                a[1] += n[1]
                a[2] += n[2]
    out = {}
    for v, a in acc.items():
        ln = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) or 1.0
        out[v] = (a[0] / ln, a[1] / ln, a[2] / ln)
    return out


def build_context(base: dict, landmarks_v1: dict, body_doc: dict,
                  sym: dict) -> dict:
    """Rest-derived morph context. Pure function of the canonical
    inputs (deterministic). STOP on a tampered/mismatched base."""
    mesh_hash = base_data.canonical_mesh_hash(base)
    pinned = body_doc["inputs"]["canonical_mesh_hash"]
    if mesh_hash != pinned:
        raise BodyMorphologyError(
            "base mesh hash does not match the body-landmark pin: "
            f"{mesh_hash[:12]} != {pinned[:12]}")

    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    partner = sym["partner"]
    v1 = landmarks_v1["sets"]
    bdoc_sets = body_doc["sets"]

    regions = body_audit.body_regions(base, landmarks_v1)
    torso = set(regions["components"]["torso"])
    arm_l = set(regions["components"]["arm.L"])
    arm_r = set(regions["components"]["arm.R"])
    leg_l = set(regions["components"]["leg.L"])
    leg_r = set(regions["components"]["leg.R"])
    arm_ring_l = set(regions["rings"]["arm.L"])
    arm_ring_r = set(regions["rings"]["arm.R"])
    leg_ring_l = set(regions["rings"]["leg.L"])
    leg_ring_r = set(regions["rings"]["leg.R"])
    arms = arm_l | arm_r | arm_ring_l | arm_ring_r
    legs = leg_l | leg_r | leg_ring_l | leg_ring_r
    ring = set(regions["neck_interface"]["ring"])
    head = set(regions["head_verts"])
    head_rigid = head | ring          # the HEAD-RIGID contract set
    n = len(verts)

    authored = [v for v in range(n) if verts[v][0] > 0.0
                or partner[v] == v]
    mirrored = [v for v in range(n) if verts[v][0] < 0.0]
    authored_set = set(authored)

    def cen(name):
        return face_audit.centroid_fsum(verts, v1[name])

    shoulder_c = cen("shoulder.L")
    elbow_c = cen("elbow.L")
    wrist_c = cen("wrist.L")
    ankle_c = cen("ankle.L")
    ring_pts = sorted(verts[v] for v in ring)
    ring_cy = math.fsum(p[1] for p in ring_pts) / len(ring_pts)
    arm_ring_pts_l = sorted(verts[v] for v in arm_ring_l)
    clavicle_pts = sorted(verts[v] for v in v1["clavicle.L"])

    # ---- segment axes (left side; mirror covers right) ---------------
    def unit(a, b):
        d = tuple(b[k] - a[k] for k in range(3))
        ln = math.sqrt(sum(c * c for c in d))
        return tuple(c / ln for c in d), ln

    u_ua, len_ua = unit(shoulder_c, elbow_c)
    u_fa, len_fa = unit(elbow_c, wrist_c)

    # ---- band weight helpers ------------------------------------------
    def zband_w(z, plateau, feather_lo, feather_hi):
        lo, hi = plateau
        if z <= lo - feather_lo or z >= hi + feather_hi:
            return 0.0
        if z < lo:
            return _smoothstep((z - (lo - feather_lo)) / feather_lo)
        if z > hi:
            return 1.0 - _smoothstep((z - hi) / feather_hi)
        return 1.0

    def arm_ring_taper(v, taper=ARM_RING_TAPER_M):
        # authored verts are +x or centerline; centerline is far
        # from both arm rings
        d = _min_dist_to_points(verts[v], arm_ring_pts_l)
        return _smoothstep(d / taper)

    roi: dict[str, dict] = {}
    # membership shorthand: torso-only scale/translate fields must
    # never catch the hanging forearms/hands (wrist z ~ hip z)
    torso_authored = [v for v in authored if v in torso
                      and v not in head_rigid]

    # ---- hip / waist / ribcage scale bands ----------------------------
    hip_roi = {}
    for v in authored:
        if v in head_rigid or v in arms:
            continue
        w = zband_w(verts[v][2], HIP_PLATEAU,
                    HIP_FEATHER_LO, HIP_FEATHER_HI)
        if w > 0.0:
            hip_roi[v] = w
    roi["hip_width"] = hip_roi
    roi["hip_depth"] = hip_roi

    waist_roi = {}
    for v in torso_authored:
        w = zband_w(verts[v][2], WAIST_PLATEAU,
                    WAIST_FEATHER_LO, WAIST_FEATHER_HI)
        if w > 0.0:
            waist_roi[v] = w
    roi["waist_width"] = waist_roi
    roi["waist_depth"] = waist_roi

    rib_roi = {}
    for v in torso_authored:
        w = zband_w(verts[v][2], RIB_PLATEAU,
                    RIB_FEATHER_LO, RIB_FEATHER_HI)
        if w <= 0.0:
            continue
        w *= arm_ring_taper(v)
        if w > 0.0:
            rib_roi[v] = w
    roi["ribcage_width"] = rib_roi
    roi["ribcage_depth"] = rib_roi

    # rest scale denominators = the frozen body-audit descriptor
    # stations themselves, so a field's envelope commands EXACTLY
    # that descriptor's change (a plateau-core extent under-delivered
    # the measured station by ~17%); depth scale centers are the
    # band's rest mid-depth at the same stations
    rest_measure = body_audit.measure(base, landmarks_v1, regions)
    tm = rest_measure["torso"]
    rest_hip_w = tm["hip_width_m"]
    rest_hip_d = tm["hip_depth_m"]
    rest_waist_w = tm["waist_width_m"]
    rest_waist_d = tm["waist_depth_m"]
    rest_rib_w = tm["ribcage_width_m"]
    rest_rib_d = tm["ribcage_depth_m"]

    def band_mid_y(roi_w):
        core = [v for v, w in roi_w.items() if w >= 0.9]
        ys = [verts[v][1] for v in core]
        return (max(ys) + min(ys)) / 2.0

    hip_cy = band_mid_y(hip_roi)
    waist_cy = band_mid_y(waist_roi)
    rib_cy = band_mid_y(rib_roi)

    # ---- shoulder girdle (translate) ----------------------------------
    sh_roi = {}
    for v in authored:
        if v in arms:
            sh_roi[v] = 1.0
            continue
        if v not in torso or v in head_rigid:
            continue
        x, _, z = verts[v]
        w = (_smoothstep((abs(x) - SHOULDER_X0) / SHOULDER_X_BAND)
             * _smoothstep((z - SHOULDER_Z0) / SHOULDER_Z_BAND))
        if w > 0.0:
            sh_roi[v] = w
    roi["shoulder_width"] = sh_roi

    # ---- torso_length --------------------------------------------------
    lo, hi = TORSO_LEN_BAND
    tl_roi = {}
    for v in authored:
        if v in legs:
            continue          # legs + leg rings stay planted
        if v in arms or v in head_rigid:
            tl_roi[v] = 1.0
            continue
        z = verts[v][2]
        if z <= lo:
            continue
        w = _smoothstep((z - lo) / (hi - lo))
        if w > 0.0:
            tl_roi[v] = w
    roi["torso_length"] = tl_roi

    # ---- thigh_length / shin_length -----------------------------------
    def leg_len_roi(band):
        lo_b, hi_b = band
        out = {}
        for v in authored:
            if v in leg_l or v in leg_r:
                z = verts[v][2]
                if z <= lo_b:
                    continue
                w = _smoothstep((z - lo_b) / (hi_b - lo_b))
                if w > 0.0:
                    out[v] = w
            else:
                out[v] = 1.0      # torso, rings, arms, head: rigid up
        return out

    roi["thigh_length"] = leg_len_roi(THIGH_LEN_BAND)
    roi["shin_length"] = leg_len_roi(SHIN_LEN_BAND)

    # ---- arm segment lengths ------------------------------------------
    def arm_len_roi(origin, u, seg_len, band):
        lo_t, hi_t = band
        out = {}
        for v in authored:
            if v not in arm_l:
                continue
            p = verts[v]
            t = math.fsum((p[k] - origin[k]) * u[k]
                          for k in range(3)) / seg_len
            if t <= lo_t:
                continue
            out[v] = _smoothstep((t - lo_t) / (hi_t - lo_t))
        return {v: w for v, w in out.items() if w > 0.0}

    roi["upperarm_length"] = arm_len_roi(shoulder_c, u_ua, len_ua,
                                         UPPERARM_LEN_BAND)
    roi["forearm_length"] = arm_len_roi(elbow_c, u_fa, len_fa,
                                        FOREARM_LEN_BAND)

    # ---- neck fields ---------------------------------------------------
    nl_roi = {}
    for v in authored:
        if v in head_rigid:
            nl_roi[v] = 1.0
            continue
        if v not in torso:
            continue
        x, y, z = verts[v]
        if z <= NECK_Z_FLOOR:
            continue
        w = _smoothstep((z - NECK_Z_FLOOR) / NECK_Z_RISE)
        r_xy = math.hypot(x, y - ring_cy)
        w *= 1.0 - _smoothstep((r_xy - NECK_RADIAL_CUT_M)
                               / NECK_RADIAL_BAND_M)
        if w <= 0.0:
            continue
        d = _min_dist_to_points(verts[v], ring_pts)
        w *= 1.0 - _smoothstep((d - NECK_LEN_RING_D0)
                               / NECK_LEN_RING_BAND)
        w *= _smoothstep(_min_dist_to_points(verts[v], clavicle_pts)
                         / NECK_CLAVICLE_PIN_M)
        if w > 0.0:
            nl_roi[v] = w
    roi["neck_length"] = nl_roi

    nt_roi = {}
    for v in authored:
        if v in head_rigid or v not in torso:
            continue
        x, y, z = verts[v]
        if z <= NECK_Z_FLOOR:
            continue
        w = _smoothstep((z - NECK_Z_FLOOR) / NECK_Z_RISE)
        r_xy = math.hypot(x, y - ring_cy)
        w *= 1.0 - _smoothstep((r_xy - NECK_RADIAL_CUT_M)
                               / NECK_RADIAL_BAND_M)
        if w <= 0.0:
            continue
        d = _min_dist_to_points(verts[v], ring_pts)
        w *= _smoothstep((d - NECK_THICK_RING_D0)
                         / NECK_THICK_RING_BAND)
        if w > 0.0:
            nt_roi[v] = w
    roi["neck_thickness"] = nt_roi
    neck_r = [math.hypot(p[0], p[1] - ring_cy) for p in ring_pts]
    rest_neck_radius = math.fsum(neck_r) / len(neck_r)

    # ---- chest wall + mound (breast_volume) ---------------------------
    z_lo, z_hi = CHEST_BAND_Z
    chest_band = [v for v in torso_authored
                  if z_lo <= verts[v][2] <= z_hi
                  and verts[v][1] < WALL_FRONT_Y_CUT
                  and abs(verts[v][0]) <= MOUND_X_MAX + 0.02]
    # deterministic mound apex: most-forward front-chest vert
    apex_v = min(
        (v for v in chest_band
         if 0.03 <= verts[v][0] <= 0.15
         and 1.10 <= verts[v][2] <= 1.24),
        key=lambda v: (verts[v][1], v))
    apex = verts[apex_v]

    def disc_r(v):
        p = verts[v]
        return math.hypot(abs(p[0]) - apex[0], p[2] - apex[2])

    disc_a = [v for v in chest_band
              if disc_r(v) < MOUND_DISC_R + MOUND_DISC_TAPER
              and abs(verts[v][0]) < MOUND_X_MAX + MOUND_X_TAPER]
    band_free = [v for v in chest_band if v not in set(disc_a)]
    adj = face_audit.vertex_adjacency(faces)
    wall_fill = meridian_wall_y(verts, band_free, disc_a)
    wall_s = smoothed_wall(verts, adj, partner, disc_a, wall_fill)
    mound_h = {}
    mound_w = {}
    for v in disc_a:
        h = wall_s[v] - verts[v][1]
        if h == 0.0:
            continue
        r = disc_r(v)
        w = 1.0 if r <= MOUND_DISC_R else 1.0 - _smoothstep(
            (r - MOUND_DISC_R) / MOUND_DISC_TAPER)
        w *= 1.0 - _smoothstep((abs(verts[v][0]) - MOUND_X_MAX)
                               / MOUND_X_TAPER)
        w *= arm_ring_taper(v, CHEST_ARM_TAPER_M)
        if w > 0.0:
            mound_h[v] = h
            mound_w[v] = w
    roi["breast_volume"] = mound_w

    # ---- chest_projection ---------------------------------------------
    cp_roi = {}
    for v in torso_authored:
        x, y, z = verts[v]
        w = zband_w(z, CHESTPROJ_PLATEAU_Z,
                    CHESTPROJ_FEATHER_Z, CHESTPROJ_FEATHER_Z)
        if w <= 0.0:
            continue
        w *= 1.0 - _smoothstep((y - CHESTPROJ_Y_CUT)
                               / CHESTPROJ_Y_BAND)
        w *= 1.0 - _smoothstep((abs(x) - CHESTPROJ_X_FULL)
                               / CHESTPROJ_X_BAND)
        w *= arm_ring_taper(v, CHEST_ARM_TAPER_M)
        if w > 0.0:
            cp_roi[v] = w
    roi["chest_projection"] = cp_roi

    # ---- LB-1C mass / definition ROIs ---------------------------------
    # pec plate (normal offset; sternal furrow + axilla preserved)
    pec_roi = {}
    for v in torso_authored:
        x, y, z = verts[v]
        w = zband_w(z, PEC_PLATEAU_Z, PEC_FEATHER_Z, PEC_FEATHER_Z)
        if w <= 0.0:
            continue
        w *= 1.0 - _smoothstep((y - PEC_Y_CUT) / PEC_Y_BAND)
        w *= 1.0 - _smoothstep((abs(x) - PEC_X_FULL) / PEC_X_BAND)
        w *= _smoothstep((abs(x) - PEC_STERNAL_GAP)
                         / PEC_STERNAL_BAND)
        w *= arm_ring_taper(v, CHEST_ARM_TAPER_M)
        if w > 0.0:
            pec_roi[v] = w
    roi["pec_mass"] = pec_roi

    # deltoid cap (crosses the arm boundary ring by design)
    deltoid_pts = [verts[i] for i in bdoc_sets["deltoid.L"]]
    deltoid_roi = {}
    for v in authored:
        if v in head_rigid or v in legs:
            continue
        d = _min_dist_to_points(verts[v], deltoid_pts)
        if d >= DELTOID_PLATEAU + DELTOID_FEATHER:
            continue
        w = (1.0 if d <= DELTOID_PLATEAU
             else 1.0 - _smoothstep((d - DELTOID_PLATEAU)
                                    / DELTOID_FEATHER))
        if w > 0.0:
            deltoid_roi[v] = w
    roi["deltoid_mass"] = deltoid_roi

    # glutes (back-facing, sacrum midline taper, crotch untouched)
    glute_pts = [verts[i] for i in bdoc_sets["glute.L"]]
    glute_roi = {}
    for v in authored:
        if v in head_rigid or v in arms:
            continue
        x, y, z = verts[v]
        d = _min_dist_to_points(verts[v], glute_pts)
        if d >= GLUTE_PLATEAU + GLUTE_FEATHER:
            continue
        w = (1.0 if d <= GLUTE_PLATEAU
             else 1.0 - _smoothstep((d - GLUTE_PLATEAU)
                                    / GLUTE_FEATHER))
        w *= _smoothstep((y - GLUTE_Y_CUT) / GLUTE_Y_BAND)
        w *= _smoothstep((abs(x) - GLUTE_MID_GAP) / GLUTE_MID_BAND)
        if w > 0.0:
            glute_roi[v] = w
    roi["glute_mass"] = glute_roi

    # limb masses: radial offsets about the measured segment axes,
    # station-banded so every joint complex stays untouched
    hip_c = cen("hip.L")
    knee_c = cen("knee.L")
    ankle_full_c = cen("ankle.L")
    u_thigh, len_thigh = unit(hip_c, knee_c)
    u_calf, len_calf = unit(knee_c, ankle_full_c)

    def limb_mass_roi(members, origin, u, seg_len, band, feather):
        lo_t, hi_t = band
        out = {}
        for v in authored:
            if v not in members:
                continue
            p = verts[v]
            t = math.fsum((p[k] - origin[k]) * u[k]
                          for k in range(3)) / seg_len
            if t <= lo_t - feather or t >= hi_t + feather:
                continue
            if t < lo_t:
                w = _smoothstep((t - (lo_t - feather)) / feather)
            elif t > hi_t:
                w = 1.0 - _smoothstep((t - hi_t) / feather)
            else:
                w = 1.0
            if w > 0.0:
                out[v] = w
        return out

    roi["upperarm_mass"] = limb_mass_roi(
        arm_l, shoulder_c, u_ua, len_ua,
        UPPERARM_MASS_BAND, UPPERARM_MASS_FEATHER)
    roi["forearm_mass"] = limb_mass_roi(
        arm_l, elbow_c, u_fa, len_fa,
        FOREARM_MASS_BAND, FOREARM_MASS_FEATHER)
    roi["thigh_mass"] = limb_mass_roi(
        leg_l, hip_c, u_thigh, len_thigh,
        THIGH_MASS_BAND, THIGH_MASS_FEATHER)
    roi["calf_mass"] = limb_mass_roi(
        leg_l, knee_c, u_calf, len_calf,
        CALF_MASS_BAND, CALF_MASS_FEATHER)

    # abdomen definition: front wall + linea-alba groove share
    groove_pts = [verts[i] for i in bdoc_sets["abdomen_midline"]
                  if verts[i][2] <= GROOVE_Z_MAX]
    abdomen_roi = {}
    for v in torso_authored:
        x, y, z = verts[v]
        w = zband_w(z, ABDOMEN_PLATEAU_Z,
                    ABDOMEN_FEATHER_Z[0], ABDOMEN_FEATHER_Z[1])
        if w <= 0.0:
            continue
        w *= 1.0 - _smoothstep((y - ABDOMEN_Y_CUT) / ABDOMEN_Y_BAND)
        w *= 1.0 - _smoothstep((abs(x) - ABDOMEN_X_FULL)
                               / ABDOMEN_X_BAND)
        if w <= 0.0:
            continue
        g = 1.0 - _smoothstep(
            (_min_dist_to_points(verts[v], groove_pts)
             - GROOVE_RADIUS) / GROOVE_BAND)
        abdomen_roi[v] = w * (1.0 + GROOVE_GAIN * g)
    roi["abdomen_definition"] = abdomen_roi

    # cached rest normals for every normal-offset ROI vertex
    normal_needed = (set(pec_roi) | set(deltoid_roi)
                     | set(glute_roi) | set(abdomen_roi))
    mass_normals = _vertex_normals_rest(verts, faces, normal_needed)

    # ---- hands / feet --------------------------------------------------
    hand_roi = {}
    for v in authored:
        if v not in arm_l:
            continue
        p = verts[v]
        d = math.fsum((p[k] - wrist_c[k]) * u_fa[k] for k in range(3))
        if d <= HAND_D0:
            continue
        w = _smoothstep((d - HAND_D0) / HAND_BAND)
        if w > 0.0:
            hand_roi[v] = w
    roi["hand_scale"] = hand_roi

    foot_c = (ankle_c[0], ankle_c[1], 0.0)
    foot_roi = {}
    for v in authored:
        if v not in leg_l:
            continue
        z = verts[v][2]
        if z >= FOOT_Z0 + FOOT_BAND:
            continue
        w = 1.0 - _smoothstep((z - FOOT_Z0) / FOOT_BAND) \
            if z > FOOT_Z0 else 1.0
        if w > 0.0:
            foot_roi[v] = w
    roi["foot_scale"] = foot_roi

    return {
        "verts": verts,
        "faces": faces,
        "partner": partner,
        "authored": authored,
        "authored_set": authored_set,
        "mirrored": mirrored,
        "regions": regions,
        "rest_measure": rest_measure,
        "torso": torso,
        "arms": arms,
        "legs": legs,
        "head_rigid": sorted(head_rigid),
        "head_rigid_set": head_rigid,
        "ring": sorted(ring),
        "ring_pts": ring_pts,
        "ring_cy": ring_cy,
        "roi": roi,
        "rest": {
            "hip_width": rest_hip_w, "hip_cy": hip_cy,
            "hip_depth": rest_hip_d,
            "waist_width": rest_waist_w, "waist_cy": waist_cy,
            "waist_depth": rest_waist_d,
            "ribcage_width": rest_rib_w, "rib_cy": rib_cy,
            "ribcage_depth": rest_rib_d,
            "neck_radius": rest_neck_radius,
        },
        "axes": {
            "u_upperarm": u_ua, "len_upperarm": len_ua,
            "u_forearm": u_fa, "len_forearm": len_fa,
        },
        "mass_normals": mass_normals,
        "mass_axes": {
            "upperarm_mass": (shoulder_c, u_ua, 0.0),
            "forearm_mass": (elbow_c, u_fa, 0.0),
            "thigh_mass": (hip_c, u_thigh, THIGH_INNER_REDUCE),
            "calf_mass": (knee_c, u_calf, 0.0),
        },
        "frames": {
            "wrist_c": wrist_c, "foot_c": foot_c,
            "shoulder_c": shoulder_c, "elbow_c": elbow_c,
        },
        "mound_disc": sorted(disc_a),
        "band_free": band_free,
        "adj": adj,
        "mound_h": mound_h,
        "apex_v": apex_v,
        "apex": apex,
        "chest_band": chest_band,
    }


# ---------------------------------------------------------------------------
# Composition (the fixed contract).
# ---------------------------------------------------------------------------


def _raw_field_values(ctx: dict, full_params: dict) -> dict:
    """Physical field magnitudes (meters / scale deltas / fractions)."""
    rest = ctx["rest"]
    raw = {}
    for name in PARAM_ORDER:
        env = envelope_value(name, full_params[name])
        if name == "shoulder_width":
            raw[name] = env / 2.0                    # per-side shift
        elif name == "ribcage_width":
            raw[name] = env / rest["ribcage_width"]  # sx - 1
        elif name == "ribcage_depth":
            raw[name] = env / rest["ribcage_depth"]
        elif name == "waist_width":
            raw[name] = env / rest["waist_width"]
        elif name == "waist_depth":
            raw[name] = env / rest["waist_depth"]
        elif name == "hip_width":
            raw[name] = env / rest["hip_width"]
        elif name == "hip_depth":
            raw[name] = env / rest["hip_depth"]
        elif name == "neck_thickness":
            raw[name] = env / rest["neck_radius"]
        else:
            raw[name] = env    # meters / fractions apply directly
    return raw


_SCALE_CENTER_KEY = {
    "ribcage_depth": "rib_cy",
    "waist_depth": "waist_cy",
    "hip_depth": "hip_cy",
}


def _compose(ctx: dict, raw: dict) -> list:
    """Run the composition pipeline for RAW field magnitudes. Tests
    may call this directly to probe BEYOND the envelope (the
    guard-test instrument — never a production path)."""
    verts = ctx["verts"]
    out = [list(v) for v in verts]
    active = [nm for nm in PARAM_ORDER if raw.get(nm, 0.0) != 0.0]
    if not active:
        pass
    rest = ctx["rest"]
    u_ua = ctx["axes"]["u_upperarm"]
    u_fa = ctx["axes"]["u_forearm"]
    wrist_c = ctx["frames"]["wrist_c"]
    foot_c = ctx["frames"]["foot_c"]
    mound_h = ctx["mound_h"]
    ring_cy = ctx["ring_cy"]

    for v in ctx["authored"]:
        px, py, pz = verts[v]
        dx, dy, dz = [], [], []
        for name in active:
            w = ctx["roi"][name].get(v, 0.0)
            if w == 0.0:
                continue
            mag = raw[name]
            prim = PARAM_SPECS[name]["primitive"]
            if prim == "scale_x_centerline":
                dx.append(w * mag * px)
            elif prim == "scale_y_about":
                c = rest[_SCALE_CENTER_KEY[name]]
                dy.append(w * mag * (py - c))
            elif prim == "translate_x_bilateral":
                dx.append(w * mag)
            elif prim == "translate_y_forward":
                dy.append(-w * mag)
            elif prim == "translate_z_ramp":
                dz.append(w * mag)
            elif prim == "translate_axis_ramp":
                u = u_ua if name == "upperarm_length" else u_fa
                dx.append(w * mag * u[0])
                dy.append(w * mag * u[1])
                dz.append(w * mag * u[2])
            elif prim == "scale_radial_neck":
                dx.append(w * mag * px)
                dy.append(w * mag * (py - ring_cy))
            elif prim == "scale_uniform_about":
                c = wrist_c if name == "hand_scale" else foot_c
                dx.append(w * mag * (px - c[0]))
                dy.append(w * mag * (py - c[1]))
                dz.append(w * mag * (pz - c[2]))
            elif prim == "mound_height_y":
                dy.append(-mag * mound_h[v] * w)
            elif prim == "normal_offset":
                n = ctx["mass_normals"][v]
                s = PARAM_SPECS[name]["normal_sign"]
                dx.append(w * mag * s * n[0])
                dy.append(w * mag * s * n[1])
                dz.append(w * mag * s * n[2])
            elif prim == "radial_axis_offset":
                origin, u, inner_reduce = ctx["mass_axes"][name]
                rx = px - origin[0]
                ry = py - origin[1]
                rz = pz - origin[2]
                along = rx * u[0] + ry * u[1] + rz * u[2]
                rx -= along * u[0]
                ry -= along * u[1]
                rz -= along * u[2]
                ln = math.sqrt(rx * rx + ry * ry + rz * rz)
                if ln > 1e-9:
                    rx /= ln
                    ry /= ln
                    rz /= ln
                    wr = w
                    if inner_reduce > 0.0 and rx < 0.0:
                        # authored side is +x: -x radial = inner
                        wr *= 1.0 - inner_reduce * min(1.0, -rx)
                    dx.append(wr * mag * rx)
                    dy.append(wr * mag * ry)
                    dz.append(wr * mag * rz)
        qx = px + (math.fsum(dx) if dx else 0.0)
        qy = py + (math.fsum(dy) if dy else 0.0)
        qz = pz + (math.fsum(dz) if dz else 0.0)
        out[v] = [qx, qy, qz]

    partner = ctx["partner"]
    for v in ctx["mirrored"]:
        p = partner[v]
        out[v] = [-out[p][0], out[p][1], out[p][2]]
    for v in range(len(out)):
        q = out[v]
        out[v] = [_round6(q[0]), _round6(q[1]), _round6(q[2])]
        if partner[v] == v:
            out[v][0] = 0.0
    return out


def head_rigid_dz(full_params: dict) -> float:
    """The exact rigid z offset the head + interface ring receive:
    the sum of the four vertical fields' envelope meters (the legs
    lift the whole grounded body, the trunk/neck lift the head)."""
    return _round6(math.fsum(
        envelope_value(f, full_params.get(f, 0.0))
        for f in ("torso_length", "neck_length",
                  "thigh_length", "shin_length")))


def morph(base: dict, landmarks_v1: dict, body_doc: dict, sym: dict,
          params: dict, ctx: dict | None = None) -> tuple[dict, dict]:
    """The production entry point: validated params -> (morphed body,
    report). The body dict shares faces/uv with `base` (topology and
    UVs byte-identical by construction); only `verts` is new."""
    full = validate_params(params)
    if ctx is None:
        ctx = build_context(base, landmarks_v1, body_doc, sym)
    raw = _raw_field_values(ctx, full)
    new_verts = _compose(ctx, raw)
    body = dict(base)
    body["verts"] = new_verts
    rest = ctx["verts"]
    moved = [v for v in range(len(rest))
             if tuple(new_verts[v]) != rest[v]]
    max_disp = max((math.dist(new_verts[v], rest[v]) for v in moved),
                   default=0.0)
    report = {
        "version": BODY_MORPHOLOGY_VERSION,
        "params": {nm: full[nm] for nm in PARAM_ORDER},
        "field_magnitudes": {nm: _round6(raw[nm])
                             for nm in PARAM_ORDER},
        "moved_verts": len(moved),
        "max_displacement_m": _round6(max_disp),
        "head_rigid_dz_m": head_rigid_dz(full),
        "neutral": all(full[nm] == 0.0 for nm in PARAM_ORDER),
    }
    return body, report


# ---------------------------------------------------------------------------
# Derived neck interface (the LB-2 weld contract on derived bodies).
# ---------------------------------------------------------------------------


def derived_neck_interface(body_doc: dict, body: dict,
                           ctx: dict) -> dict:
    """The exact derived interface spec: the canonical frozen frame
    plus the measured rigid z offset (proven rigid by the battery)."""
    frame = body_doc["derived_frames"]["neck_interface"]
    ring = frame["ring_ordered"]
    verts = body["verts"]
    rest = ctx["verts"]
    dz = _round6(verts[ring[0]][2] - rest[ring[0]][2])
    out = {
        "derived_from": frame["version"],
        "morphology_version": BODY_MORPHOLOGY_VERSION,
        "rigid_offset": [0.0, 0.0, dz],
        "centroid": [frame["centroid"][0], frame["centroid"][1],
                     _round6(frame["centroid"][2] + dz)],
        "normal": list(frame["normal"]),
        "ring_indices": list(frame["ring_indices"]),
        "ring_ordered": list(ring),
        "positions": [[p[0], p[1], _round6(p[2] + dz)]
                      for p in frame["positions"]],
        "z_min": _round6(frame["z_min"] + dz),
        "z_max": _round6(frame["z_max"] + dz),
        "width_m": frame["width_m"],
        "depth_m": frame["depth_m"],
        "ellipse_a_m": frame["ellipse_a_m"],
        "ellipse_b_m": frame["ellipse_b_m"],
        "mean_radius_m": frame["mean_radius_m"],
    }
    return out


# ---------------------------------------------------------------------------
# Chest metrics (quantitative masculine-chest instrumentation).
# ---------------------------------------------------------------------------


def chest_metrics(ctx: dict, body: dict) -> dict:
    """Measured on the MORPHED chest with a fresh harmonic wall fill
    over the same rest-defined disc (the same instrument)."""
    verts = [tuple(v) for v in body["verts"]]
    disc = ctx["mound_disc"]
    fill = meridian_wall_y(verts, ctx["band_free"], disc,
                           select_verts=ctx["verts"])
    fill = smoothed_wall(verts, ctx["adj"], ctx["partner"], disc,
                         fill)
    h = {v: fill[v] - verts[v][1] for v in disc}
    proj = max(h.values(), default=0.0)
    w = ctx["roi"]["breast_volume"]
    core = [h[v] for v in disc if w.get(v, 0.0) >= 0.5]
    # membership on REST coordinates (a beyond-envelope width probe
    # can scale every sternum vert out of a morphed-|x| window)
    sternum = [v for v in disc if abs(ctx["verts"][v][0]) < 0.022]
    valley = min((h[v] for v in sternum), default=0.0)
    rms = math.sqrt(math.fsum(hv * hv for hv in h.values())
                    / max(1, len(h)))
    return {
        "breast_projection_m": _round6(proj),
        "breast_projection_core_m": _round6(max(core, default=0.0)),
        "cleavage_valley_m": _round6(valley),
        "mound_rms_m": _round6(rms),
        "apex_rest": [_round6(c) for c in ctx["apex"]],
        "apex_y_now": _round6(verts[ctx["apex_v"]][1]),
        "sternum_y_mean": _round6(
            math.fsum(verts[v][1] for v in sternum) / len(sternum)),
    }


# ---------------------------------------------------------------------------
# Stature META resolver (NOT a field; no hidden uniform scaling).
# ---------------------------------------------------------------------------

STATURE_FIELDS = ("torso_length", "neck_length", "thigh_length",
                  "shin_length")
# canonical vertical segment lengths (rest-measured; frozen for the
# proportional allocation): thigh 0.3586, shin 0.3665, torso 0.5733,
# neck 0.0152 + head/interface ride rigidly.
CANONICAL_SEGMENTS = {
    "torso_length": 0.5733,
    "neck_length": 0.0595,   # neck-column share: neck_base->ring top
    "thigh_length": 0.3586,
    "shin_length": 0.3665,
}
CANONICAL_HEIGHT_M = 1.639285


def stature_reach() -> tuple[float, float]:
    """(min, max) reachable standing height with all four vertical
    fields at their envelope bounds."""
    lo = CANONICAL_HEIGHT_M + math.fsum(
        PARAM_SPECS[f]["envelope_m"][0] for f in STATURE_FIELDS)
    hi = CANONICAL_HEIGHT_M + math.fsum(
        PARAM_SPECS[f]["envelope_m"][1] for f in STATURE_FIELDS)
    return (_round6(lo), _round6(hi))


def resolve_stature(target_height_m: float,
                    leg_bias: float | None = None) -> dict:
    """Decompose a target standing height into the four vertical
    low-level fields. NO hidden full-body scaling: transverse
    dimensions, head, hands, feet are untouched by construction.

    leg_bias in [0, 1]: fraction of the height delta carried by the
    legs (thigh+shin, split by canonical proportion); the remainder
    goes to torso+neck (split by canonical proportion). Default: the
    canonical proportional split. Auditable — recorded in the result.

    Raises BodyMorphologyError when the target is UNREACHABLE within
    the frozen envelopes (reporting the reachable range); never
    silently clamps, never leans on overall_scale."""
    if not math.isfinite(target_height_m) or target_height_m <= 0.0:
        raise BodyMorphologyError(
            f"invalid stature target {target_height_m!r}")
    delta = target_height_m - CANONICAL_HEIGHT_M
    legs_rest = (CANONICAL_SEGMENTS["thigh_length"]
                 + CANONICAL_SEGMENTS["shin_length"])
    trunk_rest = (CANONICAL_SEGMENTS["torso_length"]
                  + CANONICAL_SEGMENTS["neck_length"])
    if leg_bias is None:
        leg_bias = legs_rest / (legs_rest + trunk_rest)
    if not (0.0 <= leg_bias <= 1.0):
        raise BodyMorphologyError(
            f"leg_bias {leg_bias!r} outside [0, 1]")
    weight = {
        "thigh_length": leg_bias
        * CANONICAL_SEGMENTS["thigh_length"] / legs_rest,
        "shin_length": leg_bias
        * CANONICAL_SEGMENTS["shin_length"] / legs_rest,
        "torso_length": (1.0 - leg_bias)
        * CANONICAL_SEGMENTS["torso_length"] / trunk_rest,
        "neck_length": (1.0 - leg_bias)
        * CANONICAL_SEGMENTS["neck_length"] / trunk_rest,
    }
    # explicit saturation redistribution (auditable, deterministic;
    # NOT a silent clamp): a field that would exceed its envelope is
    # pinned AT the bound and the remaining delta re-distributes over
    # the remaining fields by the same proportional weights; the
    # target ERRORS only when all four fields saturate short of it.
    alloc = {}
    saturated = []
    remaining = delta
    active = dict(weight)
    for _ in range(len(STATURE_FIELDS)):
        total_w = math.fsum(active.values())
        if total_w <= 0.0:
            break
        over = []
        for f, wgt in sorted(active.items()):
            d = remaining * wgt / total_w
            lo, hi = PARAM_SPECS[f]["envelope_m"]
            bound = hi if d >= 0.0 else lo
            if abs(d) > abs(bound):
                over.append(f)
        if not over:
            for f, wgt in active.items():
                alloc[f] = remaining * wgt / total_w
            remaining = 0.0
            break
        for f in over:
            lo, hi = PARAM_SPECS[f]["envelope_m"]
            alloc[f] = hi if delta >= 0.0 else lo
            saturated.append(f)
            remaining -= alloc[f]
            del active[f]
    if active and remaining != 0.0 and not alloc:
        pass
    shortfall = delta - math.fsum(alloc.get(f, 0.0)
                                  for f in STATURE_FIELDS)
    if abs(shortfall) > 1e-6:
        lo_r, hi_r = stature_reach()
        raise BodyMorphologyError(
            "UNREACHABLE stature target "
            f"{target_height_m:.4f} m at leg_bias {leg_bias:.4f}: "
            f"all four vertical fields saturate "
            f"{shortfall * 1000:+.3f} mm short — reachable range "
            f"(envelope-bound) {lo_r:.4f}..{hi_r:.4f} m; the gap is "
            "NOT closed with overall_scale (world-fitting stays "
            "outside identity morphology)")
    params = {}
    for f in STATURE_FIELDS:
        d = alloc.get(f, 0.0)
        lo, hi = PARAM_SPECS[f]["envelope_m"]
        params[f] = _round6(d / hi if d >= 0.0 else -d / lo)
    return {
        "target_height_m": target_height_m,
        "leg_bias": _round6(leg_bias),
        "allocation_m": {f: _round6(alloc.get(f, 0.0))
                         for f in STATURE_FIELDS},
        "saturated_fields": sorted(saturated),
        "params": params,
        "predicted_height_m": _round6(
            CANONICAL_HEIGHT_M
            + math.fsum(alloc.get(f, 0.0) for f in STATURE_FIELDS)),
    }


# ---------------------------------------------------------------------------
# Muscularity META macro (NOT a field; explicit resolution only).
# ---------------------------------------------------------------------------


def resolve_muscularity(level: float) -> dict:
    """Resolve one muscularity level in [-1, 1] into an EXPLICIT
    LB-1C low-level vector via the auditable fixed profile. The
    result is an ordinary params dict — validation, envelopes and
    the battery treat it like any hand-authored vector; muscularity
    itself never appears in the vector."""
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise BodyMorphologyError(
            f"muscularity level not a number ({level!r})")
    level = float(level)
    if not math.isfinite(level) or not (-1.0 <= level <= 1.0):
        raise BodyMorphologyError(
            f"muscularity level {level!r} outside [-1, 1]")
    return {
        "level": _round6(level),
        "profile": dict(MUSCULARITY_PROFILE),
        "params": {f: _round6(level * w)
                   for f, w in sorted(MUSCULARITY_PROFILE.items())},
    }


# ---------------------------------------------------------------------------
# Safety battery (per morph vector).
# ---------------------------------------------------------------------------


def safety_battery(base: dict, body: dict, landmarks_v1: dict,
                   body_doc: dict, sym: dict, ctx: dict,
                   with_weights: bool = True,
                   with_measure: bool = True) -> dict:
    """The full per-vector gate set (pure math). Returns
    {checks, ok, measurements, descriptors, chest, fit_hash}."""
    from builder.v2 import weights3

    rest = ctx["verts"]
    verts = [tuple(v) for v in body["verts"]]
    faces = ctx["faces"]
    partner = ctx["partner"]
    v1 = landmarks_v1["sets"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    # 1. canonical mesh battery (counts, frozen topology hash, welds,
    # winding, volume, exact symmetry, centerline, feet grounded)
    body_checks = base_data.validate_base_body(body, sym)
    bad = [c["name"] for c in body_checks if not c["ok"]]
    check("canonical_body_battery", not bad, [], bad)

    # 2. topology + UV byte identity for every morph
    check("topology_bytes_identical",
          base_data.canonical_json_bytes(body["faces"])
          == base_data.canonical_json_bytes(base["faces"]),
          "byte-identical faces", "compared")
    check("uv_bytes_identical",
          base_data.canonical_json_bytes(body["uv"])
          == base_data.canonical_json_bytes(base["uv"]),
          "byte-identical uv", "compared")

    # 3. HEAD-RIGID contract: head + interface receive exactly one
    # shared (0, 0, dz)
    hr = ctx["head_rigid"]
    dz0 = _round6(verts[hr[0]][2] - rest[hr[0]][2])
    rigid_bad = 0
    for v in hr:
        if (verts[v][0] != rest[v][0] or verts[v][1] != rest[v][1]
                or _round6(verts[v][2] - rest[v][2]) != dz0):
            rigid_bad += 1
    check("head_and_interface_rigid_dz", rigid_bad == 0, 0, rigid_bad)

    # 4. face flips vs rest + min-edge floor over touched faces
    moved = {v for v in range(len(verts)) if verts[v] != rest[v]}
    touched = [f for f in faces if set(f) & moved]
    flips = 0
    min_edge_rest = None
    min_edge_now = None
    for f in touched:
        _, n0 = face_audit.mesh_checks.face_area_normal(rest, f)
        _, n1 = face_audit.mesh_checks.face_area_normal(verts, f)
        if n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2] < 0.0:
            flips += 1
        k = len(f)
        for c in range(k):
            a, b = f[c], f[(c + 1) % k]
            if a < b:
                r0 = math.dist(rest[a], rest[b])
                r1 = math.dist(verts[a], verts[b])
                min_edge_rest = (r0 if min_edge_rest is None
                                 else min(min_edge_rest, r0))
                min_edge_now = (r1 if min_edge_now is None
                                else min(min_edge_now, r1))
    check("no_face_flips_vs_rest", flips == 0, 0, flips)
    if min_edge_rest is not None:
        check("min_edge_keeps_fraction",
              min_edge_now >= MIN_EDGE_KEEP_FRACTION * min_edge_rest,
              f">= {MIN_EDGE_KEEP_FRACTION} x {min_edge_rest:.6f}",
              _round6(min_edge_now))

    # 5. protected joint-ring pitch invariance (knee/elbow strict;
    # wrist/ankle windowed for the extremity feathers)
    stretch_bad = []
    for name, tol in PROTECTED_RING_STRETCH.items():
        idx = v1[name]
        m = len(idx)
        worst = 0.0
        for i in range(m):
            a, b = idx[i], idx[(i + 1) % m]
            r0 = math.dist(rest[a], rest[b])
            if r0 <= 1e-9:
                continue
            worst = max(worst,
                        abs(math.dist(verts[a], verts[b]) / r0 - 1.0))
        if worst > tol:
            stretch_bad.append((name, _round6(worst)))
    check("protected_ring_pitch_invariance", not stretch_bad, [],
          stretch_bad)

    # 6. crotch integrity: the inter-thigh gap never collapses
    lo_z, hi_z = CROTCH_BAND_Z
    def crotch_gap(vs):
        xs = [vs[v][0] for v in range(len(vs))
              if isinstance(vs[v], (tuple, list))
              and vs[v][0] > 0.004
              and lo_z <= vs[v][2] <= hi_z
              and abs(vs[v][1]) < 0.045]
        return 2.0 * min(xs) if xs else 0.0
    gap0 = crotch_gap(rest)
    gap1 = crotch_gap(verts)
    check("crotch_gap_preserved",
          gap1 >= CROTCH_GAP_KEEP_FRACTION * gap0,
          f">= {_round6(CROTCH_GAP_KEEP_FRACTION * gap0)}",
          _round6(gap1))

    # 7. derived neck interface: pure rigid offset of the frozen frame
    frame = body_doc["derived_frames"]["neck_interface"]
    d_if = derived_neck_interface(body_doc, body, ctx)
    if_bad = 0
    for i, v in enumerate(frame["ring_ordered"]):
        p = verts[v]
        q = d_if["positions"][i]
        if p[0] != q[0] or p[1] != q[1] or _round6(p[2]) != q[2]:
            if_bad += 1
    check("neck_interface_pure_rigid_offset", if_bad == 0, 0, if_bad)

    # 8. skeleton refit: the frozen 54-core contract refits green
    fit1 = skeleton_fit.fit_skeleton(body, landmarks_v1)
    fit_checks = skeleton_fit.validate_fit(body, fit1)
    fit_bad = [c["name"] for c in fit_checks if not c["ok"]]
    check("skelfit_refit_battery_green", not fit_bad, [], fit_bad)

    # 9. weights regenerate deterministically + full contract battery
    weights_ok = None
    pose_stretch = None
    if with_weights:
        overrides = weights3.load_overrides()
        gen = weights3.generate(body, landmarks_v1, sym, overrides)
        w_checks = weights3.validate_weights(body, sym,
                                             gen["weights_doc"],
                                             landmarks_v1)
        w_bad = [c["name"] for c in w_checks if not c["ok"]]
        check("weights_battery_green", not w_bad, [], w_bad)
        weights_ok = not w_bad

        # 10. posed-deformation probes (pure-math reference skinning
        # against the FROZEN deform_checks FAIL thresholds — the
        # riskiest poses per region, so a morph that would fail the
        # Blender 77-pose matrix is caught here first; measured: the
        # pure-math and Blender stretch agree to ~0.01)
        from builder.v2 import deform_checks, poses
        edges = deform_checks.edge_list(faces)
        pose_matrix = {p["name"]: p for p in poses.expand_poses()}
        stretch_fail = deform_checks.THRESHOLDS[
            "max_edge_stretch"]["fail"]
        pose_stretch = {}
        pose_bad = []
        for pose_name in POSE_PROBES:
            mats = deform_checks.pose_bone_matrices(
                gen["layout"], pose_matrix[pose_name]["rotations"])
            posed = deform_checks.skin_vertices(
                verts, gen["weights_doc"]["weights"], mats)
            worst_s = 0.0
            for a, b in edges:
                # baseline = the MORPHED rest (the body being
                # skinned), exactly like the 77-pose matrix
                r0 = math.dist(verts[a], verts[b])
                if r0 > 1e-9:
                    worst_s = max(worst_s,
                                  math.dist(posed[a], posed[b]) / r0)
            pose_stretch[pose_name] = _round6(worst_s)
            if worst_s > stretch_fail:
                pose_bad.append((pose_name, _round6(worst_s)))
        check("posed_stretch_under_frozen_ceiling", not pose_bad,
              f"<= {stretch_fail}", pose_bad)

    measurements = None
    descriptors = None
    if with_measure:
        m = body_audit.measure(body, landmarks_v1)
        measurements = m
        descriptors = body_audit.body_descriptors(m)["normalized"]

    chest = chest_metrics(ctx, body)

    return {"checks": checks,
            "ok": all(c["ok"] for c in checks),
            "measurements": measurements,
            "descriptors": descriptors,
            "chest": chest,
            "fit_hash": skeleton_fit.fit_hash(fit1),
            "weights_ok": weights_ok,
            "pose_stretch": pose_stretch,
            "derived_interface": d_if}


# ---------------------------------------------------------------------------
# The deterministic interaction matrix + generalized QA vectors.
# ---------------------------------------------------------------------------

# Core risk-group vectors (the approved matrix; frozen literal).
GROUP_VECTORS = {
    "grp_v_taper": {"shoulder_width": 1.0, "waist_width": -1.0},
    "grp_narrow_pelvis": {"hip_width": -1.0, "waist_width": -1.0},
    "grp_barrel": {"ribcage_width": 1.0, "ribcage_depth": 1.0,
                   "waist_width": -1.0},
    "grp_long_torso": {"torso_length": 1.0},
    "grp_short_torso": {"torso_length": -1.0},
    "grp_long_arms": {"upperarm_length": 1.0, "forearm_length": 1.0},
    "grp_long_legs": {"thigh_length": 1.0, "shin_length": 1.0},
    "grp_long_thigh_shin": {"thigh_length": 1.0, "shin_length": 1.0,
                            "torso_length": -1.0},
    "grp_big_hands_feet": {"hand_scale": 1.0, "foot_scale": 1.0},
    "grp_small_hands_feet": {"hand_scale": -1.0, "foot_scale": -1.0},
    "grp_long_thick_neck": {"neck_length": 1.0, "neck_thickness": 1.0},
    "grp_chest_resorb_wide_cage": {"breast_volume": -1.0,
                                   "ribcage_width": 1.0},
    "grp_chest_resorb_proj": {"breast_volume": -1.0,
                              "chest_projection": 1.0},
    "grp_chest_resorb_shoulders": {"breast_volume": -1.0,
                                   "shoulder_width": 1.0},
    "grp_chest_resorb_waist": {"breast_volume": -1.0,
                               "waist_width": -1.0},
    "grp_masculine_compound": {
        "breast_volume": -1.0, "shoulder_width": 1.0,
        "ribcage_width": 0.8, "ribcage_depth": 0.5,
        "chest_projection": 0.5, "waist_width": -0.8,
        "hip_width": -1.0, "hip_depth": -0.5},
    "grp_feminine_compound": {
        "breast_volume": 0.6, "shoulder_width": -0.5,
        "waist_width": -0.6, "hip_width": 0.7, "hip_depth": 0.4},
    "grp_androgynous_compound": {
        "breast_volume": -0.6, "shoulder_width": 0.25,
        "waist_width": -0.35, "hip_width": -0.4},
    "grp_stature_max": {"torso_length": 1.0, "neck_length": 1.0,
                        "thigh_length": 1.0, "shin_length": 1.0},
    "grp_stature_min": {"torso_length": -1.0, "neck_length": -1.0,
                        "thigh_length": -1.0, "shin_length": -1.0},
    # ---- LB-1C groups ---------------------------------------------------
    "grp_mass_pos": {f: 1.0 for f in (
        "pec_mass", "deltoid_mass", "glute_mass", "upperarm_mass",
        "forearm_mass", "thigh_mass", "calf_mass",
        "abdomen_definition")},
    "grp_mass_neg": {f: -1.0 for f in (
        "pec_mass", "deltoid_mass", "glute_mass", "upperarm_mass",
        "forearm_mass", "thigh_mass", "calf_mass",
        "abdomen_definition")},
    "grp_pec_on_resorbed_chest": {"breast_volume": -1.0,
                                  "pec_mass": 1.0,
                                  "chest_projection": 0.5},
    "grp_thigh_mass_narrow_hips": {"hip_width": -1.0,
                                   "thigh_mass": 1.0,
                                   "glute_mass": 1.0},
    "grp_limb_mass_long_limbs": {
        "upperarm_length": 1.0, "forearm_length": 1.0,
        "thigh_length": 1.0, "shin_length": 1.0,
        "upperarm_mass": 1.0, "forearm_mass": 1.0,
        "thigh_mass": 1.0, "calf_mass": 1.0},
    "grp_lean_definition_narrow_waist": {
        "waist_width": -1.0, "waist_depth": -1.0,
        "abdomen_definition": 1.0},
    "grp_soft_round": {"abdomen_definition": -1.0,
                       "waist_width": 1.0, "glute_mass": 1.0,
                       "thigh_mass": 1.0},
    "grp_muscularity_max": dict(
        resolve_muscularity(1.0)["params"]),
    "grp_muscularity_min": dict(
        resolve_muscularity(-1.0)["params"]),
}

# The full 26-field stress vector: every field at its risk-signed
# bound (chest resorbed, frame masculine-extreme, all lengths long,
# extremities large, every mass at full outward throw with the
# abdomen soft — the crowding direction for the waist/hip bands).
STRESS_VECTOR = {
    "shoulder_width": 1.0, "ribcage_width": 1.0, "ribcage_depth": 1.0,
    "waist_width": -1.0, "waist_depth": -1.0,
    "hip_width": -1.0, "hip_depth": -1.0,
    "torso_length": 1.0, "breast_volume": -1.0,
    "chest_projection": 1.0, "neck_length": 1.0,
    "neck_thickness": 1.0, "upperarm_length": 1.0,
    "forearm_length": 1.0, "thigh_length": 1.0, "shin_length": 1.0,
    "hand_scale": 1.0, "foot_scale": 1.0,
    "pec_mass": 1.0, "deltoid_mass": 1.0, "glute_mass": 1.0,
    "upperarm_mass": 1.0, "forearm_mass": 1.0, "thigh_mass": 1.0,
    "calf_mass": 1.0, "abdomen_definition": -1.0,
}
# The LB-1B1 structural stress vector, kept verbatim (byte-compat
# regression vector against the frozen 1.0.0 hashes).
STRESS_VECTOR_18 = {k: v for k, v in STRESS_VECTOR.items()
                    if k in STRUCTURAL_FIELDS}

# Generalized engineering QA vectors — curated PRESENTATION QA, not
# commercial presets and not biological classifiers. They prove one
# canonical topology yields structurally distinct believable bodies.
QA_VECTORS = {
    "qa_source": {},
    "qa_masculine_frame": {
        "breast_volume": -1.0, "chest_projection": 0.5,
        "shoulder_width": 0.85, "ribcage_width": 0.7,
        "ribcage_depth": 0.45, "waist_width": -0.55,
        "waist_depth": -0.2, "hip_width": -0.9, "hip_depth": -0.45,
        "neck_thickness": 0.45, "torso_length": 0.15,
        "thigh_length": 0.45, "shin_length": 0.45,
        "upperarm_length": 0.3, "forearm_length": 0.3,
        "hand_scale": 0.35, "foot_scale": 0.35,
    },
    "qa_feminine_frame": {
        "breast_volume": 0.35, "shoulder_width": -0.3,
        "waist_width": -0.45, "hip_width": 0.5, "hip_depth": 0.25,
        "neck_thickness": -0.25, "hand_scale": -0.2,
        "foot_scale": -0.2,
    },
    "qa_androgynous_frame": {
        "breast_volume": -0.65, "shoulder_width": 0.3,
        "waist_width": -0.3, "hip_width": -0.45,
        "chest_projection": 0.2, "neck_thickness": 0.1,
    },
    "qa_tall_long_limbed": {
        "torso_length": 0.55, "neck_length": 0.6,
        "thigh_length": 1.0, "shin_length": 1.0,
        "upperarm_length": 0.8, "forearm_length": 0.8,
        "hand_scale": 0.25, "foot_scale": 0.25,
    },
    "qa_short_compact": {
        "torso_length": -0.8, "neck_length": -0.6,
        "thigh_length": -0.9, "shin_length": -0.9,
        "upperarm_length": -0.7, "forearm_length": -0.7,
        "ribcage_width": 0.4, "waist_width": 0.4, "hip_width": 0.3,
    },
    "qa_broad_frame": {
        "shoulder_width": 1.0, "ribcage_width": 1.0,
        "ribcage_depth": 0.7, "waist_width": 0.7, "waist_depth": 0.5,
        "hip_width": 0.6, "hip_depth": 0.4, "neck_thickness": 0.6,
    },
    "qa_narrow_frame": {
        "shoulder_width": -1.0, "ribcage_width": -0.9,
        "ribcage_depth": -0.6, "waist_width": -0.8,
        "waist_depth": -0.5, "hip_width": -0.7, "hip_depth": -0.4,
        "neck_thickness": -0.5,
    },
    # ---- LB-1C presentation QA (masses on the approved frames) --------
    "qa_masculine_athletic": {
        "breast_volume": -1.0, "chest_projection": 0.5,
        "shoulder_width": 0.85, "ribcage_width": 0.7,
        "ribcage_depth": 0.45, "waist_width": -0.55,
        "waist_depth": -0.2, "hip_width": -0.9, "hip_depth": -0.45,
        "neck_thickness": 0.45, "torso_length": 0.15,
        "thigh_length": 0.45, "shin_length": 0.45,
        "upperarm_length": 0.3, "forearm_length": 0.3,
        "hand_scale": 0.35, "foot_scale": 0.35,
        "pec_mass": 0.6, "deltoid_mass": 0.6, "glute_mass": 0.35,
        "upperarm_mass": 0.5, "forearm_mass": 0.45,
        "thigh_mass": 0.5, "calf_mass": 0.5,
        "abdomen_definition": 0.7,
    },
    "qa_soft_round": {
        "breast_volume": 0.35, "shoulder_width": -0.3,
        "waist_width": 0.5, "waist_depth": 0.4, "hip_width": 0.6,
        "hip_depth": 0.35, "glute_mass": 0.7, "thigh_mass": 0.6,
        "upperarm_mass": 0.4, "calf_mass": 0.35,
        "abdomen_definition": -0.9,
    },
}


def write_derived_base_dir(out_dir, body, landmarks_v1, sym,
                           weights_result, report) -> None:
    """Materialize a DERIVED body as a production_base-shaped
    document dir (base_body / landmarks / symmetry_map / weights /
    weight_overrides + the morph report) so the frozen Blender QA
    harnesses (qa_deform --base) run the identical gate set on it.
    Never writes into canonical data."""
    import json as _json
    from pathlib import Path as _Path
    from builder.v2 import weights3

    out = _Path(out_dir)
    if (out.resolve() == base_data.PRODUCTION_BASE_DIR.resolve()
            or base_data.PRODUCTION_BASE_DIR.resolve()
            in out.resolve().parents):
        raise BodyMorphologyError(
            "refusing to write a derived body into canonical data")
    out.mkdir(parents=True, exist_ok=True)
    base_data.write_data_file(out / "base_body.json", body)
    base_data.write_data_file(out / "landmarks.json", landmarks_v1)
    base_data.write_data_file(out / "symmetry_map.json", sym)
    base_data.write_data_file(out / "weights.json",
                              weights_result["weights_doc"])
    base_data.write_data_file(out / "weight_provenance.json",
                              weights_result["provenance_doc"])
    overrides = weights3.load_overrides()
    base_data.write_data_file(out / "weight_overrides.json", overrides)
    (out / "morph-report.json").write_text(
        _json.dumps(report, indent=1, sort_keys=True),
        encoding="utf-8")


def sweep_vectors() -> dict:
    out = {"neutral": {}}
    for name in PARAM_ORDER:
        out[f"{name}_neg"] = {name: -1.0}
        out[f"{name}_pos"] = {name: 1.0}
    for gname, vec in GROUP_VECTORS.items():
        out[gname] = dict(vec)
    out["stress"] = dict(STRESS_VECTOR)
    for qname, vec in QA_VECTORS.items():
        out[qname] = dict(vec)
    return out


def run_sweep(base: dict, landmarks_v1: dict, body_doc: dict,
              sym: dict, ctx: dict | None = None,
              vectors: dict | None = None,
              with_bodies: bool = False,
              with_weights: bool = True) -> dict:
    """Battery over the sweep matrix (or a provided subset)."""
    if ctx is None:
        ctx = build_context(base, landmarks_v1, body_doc, sym)
    if vectors is None:
        vectors = sweep_vectors()
    results = {}
    for name, params in vectors.items():
        body, report = morph(base, landmarks_v1, body_doc, sym,
                             params, ctx=ctx)
        battery = safety_battery(base, body, landmarks_v1, body_doc,
                                 sym, ctx, with_weights=with_weights)
        entry = {
            "params": report["params"],
            "report": report,
            "ok": battery["ok"],
            "failed": [c["name"] for c in battery["checks"]
                       if not c["ok"]],
            "checks": battery["checks"],
            "measurements": battery["measurements"],
            "descriptors": battery["descriptors"],
            "chest": battery["chest"],
            "pose_stretch": battery["pose_stretch"],
        }
        if name == "neutral":
            entry["byte_identical_to_canonical"] = (
                base_data.canonical_json_bytes(body)
                == base_data.canonical_json_bytes(base))
        if with_bodies:
            entry["body"] = body
        results[name] = entry
    return results
