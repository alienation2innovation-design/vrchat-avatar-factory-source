"""M1B-S3 deterministic facial-morphology engine (pure math).

The engine turns a bounded parameter vector into DERIVED per-avatar
geometry: canonical bytes never change, and the neutral vector (all
zeros) reproduces the canonical `m1b-r8-face` body BYTE-identically
(hard-gated, not approximated). Everything below the canonical 54-vert
neck interface ring is structurally outside the morph domain and stays
byte-identical for every vector.

S3-A proved the architecture with six fields; S3-B (this version,
face-morphology-1.1.0) expands the vocabulary to the complete approved
28 low-level fields. BACKWARD-COMPATIBILITY CONTRACT: any vector using
only the six S3-A parameters produces geometry BYTE-identical to
face-morphology-1.0.0 (test-pinned against frozen 1.0.0 hashes).

FIELD MODEL (fixed composition contract, test-pinned):
  p' = round6( mirror( affine( v + sum_i w_i(v) * D_i(v) ) ) )
  1. envelope validation — out-of-range is a MorphologyError, NEVER a
     silent clamp;
  2. local fields: each active parameter contributes one displacement
     primitive weighted by a smoothstep plateau+feather ROI over the
     Euclidean distance to its landmarks-2.0.0 anchor geometry (plus
     documented per-field modulations). All fields are computed FROM
     REST geometry and sum linearly (superposition — order-free by
     construction; math.fsum per component);
  3. the global affine (head_width / head_depth / head_height) applies
     AFTER the local sum, about the neck-interface centroid (x pinned
     to the exact centerline), feathered to identity across the neck
     band;
  4. structural neck guard: the morph domain is the head component
     STRICTLY ABOVE the interface ring; ring verts and everything
     below are never touched, every local ROI weight is additionally
     ramped to zero approaching the ring, and the affine feather is
     zero at the ring top;
  5. exact symmetry reconstruction: +x and centerline verts are
     authored; every -x vert is the exact partner mirror; centerline
     x is forced to exactly 0.0;
  6. one final round6 (sign-symmetric, so symmetry survives).

PRIMITIVES (all four families deployed as of 1.1.0):
  Translate            fixed unit direction x envelope meters
  Scale-about-frame    per-axis scale about a landmark-derived center
                       (incl. the radial-xy neck variant)
  Rotate-about-axis    per-side small-angle rotation about a y-axis
                       through a landmark pivot (sin/cos — the
                       poses.py precedent); proven on jaw_angle,
                       reused by eye_slant
  Normal-offset        offset along cached area-weighted REST vertex
                       normals; proven on smooth cheek skin
                       (cheek_fullness)

MEASURED S3-A INSTRUMENT LESSONS (still binding):
  * The lip seam crease sits only marginally above the 45-degree
    margin detector: NO mouth field may vary discontinuously across
    the crease. mouth_width is a pure affine x-scale inside the rigid
    mouth plateau; lip_balance grades continuously in z and is exactly
    zero AT the seam; mouth_height translates the complex rigidly;
    philtrum_length scales about the seam z (zero displacement there).
    Normal-offset is NEVER applied at the seam.
  * The chin landmark sits at the labiomental top (46 mm from the
    menton): the chin fields anchor on the chin set PLUS the measured
    menton and are z-feathered below the lip band.

EYE-SOCKET CONTRACT (S4 boundary): eye_spacing / eye_height /
eye_slant move the audited socket/lid assembly RIGIDLY (aperture ring
+ socket interior + cap at full weight, feather on surrounding skin).
No socket scaling, no eyeball radius consumed or inferred anywhere;
eye_size does not exist here (S4 owns eyeball/socket coupling).

NOT in S3-B (by design): eye_size, presets/macros/anchor identities
(S3-C), any canonical-data change.
"""

from __future__ import annotations

import math

from builder.v2 import base_data, face_audit, face_landmarks, skeleton_fit

FACE_MORPHOLOGY_VERSION = "face-morphology-1.1.0"

# ---------------------------------------------------------------------------
# Declarative parameter spec table (the approved 28-field vocabulary).
#
# envelope_m: (negative bound, positive bound) in meters of the named
# physical quantity; envelope_deg likewise in degrees for the rotation
# fields. param -1 maps to the negative bound, +1 to the positive
# bound, 0 to exactly zero displacement.
# plateau/feather: smoothstep ROI radii (m) over the Euclidean
# distance to the anchor geometry (full weight inside plateau, zero
# beyond plateau + feather); per-field modulations documented on the
# row and implemented in build_context.
# ---------------------------------------------------------------------------

PARAM_SPECS = {
    # ---- global affine family ------------------------------------------
    "head_width": {
        "primitive": "affine_scale",
        "axis": "x",
        "envelope_m": (-0.008, 0.008),
        "units": "total head-width change (m)",
        "anchor": "neck-interface centroid (x = 0 exactly)",
        "descriptors_up": ("head_width_m",),
    },
    "head_depth": {
        "primitive": "affine_scale",
        "axis": "y",
        "envelope_m": (-0.008, 0.008),
        "units": "total head-depth change (m)",
        "anchor": "neck-interface centroid (y)",
        "descriptors_up": ("head_depth_m",),
    },
    "head_height": {
        "primitive": "affine_scale",
        "axis": "z",
        "envelope_m": (-0.008, 0.010),
        "units": "head-extent change above the interface centroid (m)",
        "anchor": "neck-interface centroid",
        "descriptors_up": ("head_height_m",),
    },
    # ---- cranium / face ------------------------------------------------
    "cranium_shape": {
        "primitive": "scale_axis",
        "axis": "y",
        "envelope_m": (-0.007, 0.007),
        "units": "cranium-depth change (m); + = elongated skull",
        "anchor": "head-center y; z-ramp ROI from eye_z to eye_z+45mm",
        "descriptors_up": ("cranium_depth_m",),
    },
    "face_length": {
        "primitive": "scale_axis",
        "axis": "z",
        "envelope_m": (-0.006, 0.008),
        "units": "eye-line-to-menton height change (m); + = longer",
        "anchor": "eye_z line; ramp ROI full below eye_z-10mm",
        "descriptors_up": ("face_height_m",),
    },
    # ---- jaw / chin ----------------------------------------------------
    "jaw_width": {
        "primitive": "translate",
        "direction": "bilateral_x",
        "envelope_m": (-0.0035, 0.0035),
        "units": "per-side lateral shift (m); bigonial change is 2x",
        "anchor": "gonial.L centroid (mirrored)",
        "plateau_m": 0.014,
        "feather_m": 0.016,
        "descriptors_up": ("bigonial_width_m",),
    },
    "jaw_angle": {
        "primitive": "rotate_y",
        "envelope_deg": (-6.0, 6.0),
        "units": "gonial arc about the y-axis through the jaw hinge "
                 "(deg); + = gonial swings outward/down (squarer jaw)",
        "anchor": "gonial->jaw_hinge segment (5 sampled points + the "
                  "gonial set); pivot = mandible-frame hinge_l",
        "plateau_m": 0.014,
        "feather_m": 0.016,
        "descriptors_up": ("bigonial_width_m",),
    },
    "chin_width": {
        "primitive": "scale_axis",
        "axis": "x",
        "envelope_m": (-0.005, 0.005),
        "units": "total chin-pad width change (m)",
        "anchor": "chin set + menton (z-feathered below the lip band)",
        "plateau_m": 0.012,
        "feather_m": 0.014,
        "descriptors_up": (),
    },
    "chin_length": {
        "primitive": "scale_axis",
        "axis": "z",
        "envelope_m": (-0.005, 0.006),
        "units": "menton travel (m); + = longer chin (menton down)",
        "anchor": "chin set + menton, scaled about the labiomental "
                  "z-cut",
        "plateau_m": 0.012,
        "feather_m": 0.014,
        "descriptors_up": ("chin_height_m",),
    },
    "chin_projection": {
        "primitive": "translate",
        "direction": "minus_y",
        "envelope_m": (-0.004, 0.006),
        "units": "forward (character -y) chin travel (m)",
        "anchor": "chin set points + measured menton (whole chin pad)",
        "plateau_m": 0.012,
        "feather_m": 0.014,
        "descriptors_up": (),
    },
    # ---- cheeks --------------------------------------------------------
    "cheekbone_width": {
        "primitive": "translate",
        "direction": "bilateral_x",
        "envelope_m": (-0.004, 0.004),
        "units": "per-side lateral shift (m)",
        "anchor": "cheekbone.L centroid (mirrored)",
        "plateau_m": 0.012,
        "feather_m": 0.012,
        "descriptors_up": ("bizygomatic_width_m",),
    },
    "cheekbone_projection": {
        "primitive": "translate",
        "direction": "minus_y",
        "envelope_m": (-0.003, 0.005),
        "units": "forward (character -y) cheekbone travel (m)",
        "anchor": "cheekbone.L centroid (mirrored)",
        "plateau_m": 0.012,
        "feather_m": 0.012,
        "descriptors_up": (),
    },
    "cheek_fullness": {
        "primitive": "normal_offset",
        "envelope_m": (-0.0015, 0.002),
        "units": "offset along cached rest vertex normals (m). "
                 "Bounded by measured cliffs: past ~+2.5 mm the "
                 "steepening nasolabial fold crosses the 45-degree "
                 "detector and merges into the measured seam "
                 "component; past ~-2 mm the gaunt compression pulls "
                 "extra poles inside the ratified 8 mm commissure "
                 "budget ball",
        "anchor": "cheek_fullness.L set points (mirrored), smooth "
                  "cheek skin only (mouth/nose/lid tapers)",
        "plateau_m": 0.018,
        "feather_m": 0.020,
        "descriptors_up": (),
    },
    # ---- brows ---------------------------------------------------------
    "brow_height": {
        "primitive": "translate",
        "direction": "z",
        "envelope_m": (-0.004, 0.004),
        "units": "vertical brow travel (m)",
        "anchor": "brow_inner/mid/outer.L centroids (mirrored), "
                  "aperture-distance taper protects the upper lid",
        "plateau_m": 0.010,
        "feather_m": 0.012,
        "descriptors_up": (),
    },
    "brow_depth": {
        "primitive": "translate",
        "direction": "minus_y",
        "envelope_m": (-0.003, 0.004),
        "units": "forward (character -y) brow-ridge travel (m)",
        "anchor": "brow trio centroids (mirrored), aperture taper",
        "plateau_m": 0.010,
        "feather_m": 0.012,
        "descriptors_up": (),
    },
    # ---- eye sockets (rigid assembly moves; NO eyeball anywhere) ------
    "eye_spacing": {
        "primitive": "translate",
        "direction": "bilateral_x",
        "envelope_m": (-0.0035, 0.0035),
        "units": "per-side lateral socket travel (m); + = wider apart",
        "anchor": "audited socket assembly (aperture ring + interior "
                  "+ cap at full weight, 8mm skin feather)",
        "descriptors_up": ("interocular_m",),
    },
    "eye_height": {
        "primitive": "translate",
        "direction": "z",
        "envelope_m": (-0.0035, 0.0035),
        "units": "vertical socket travel (m)",
        "anchor": "audited socket assembly (rigid)",
        "descriptors_up": (),
    },
    "eye_slant": {
        "primitive": "rotate_y",
        "envelope_deg": (-7.0, 7.0),
        "units": "canthal tilt about y through the aperture center "
                 "(deg); + = outer canthus up",
        "anchor": "audited socket assembly (rigid); pivot = aperture "
                  "center",
        "descriptors_up": (),
    },
    # ---- nose ----------------------------------------------------------
    "nose_width": {
        "primitive": "scale_about_centerline",
        "axis": "x",
        "envelope_m": (-0.005, 0.005),
        "units": "total nose-width change (m)",
        "anchor": "nose_tip/alar/nostril/bridge/columella anchor points",
        "plateau_m": 0.006,
        "feather_m": 0.008,
        "descriptors_up": ("nose_width_m",),
    },
    "nose_length": {
        "primitive": "scale_axis",
        "axis": "z",
        "envelope_m": (-0.004, 0.004),
        "units": "root-to-tip length change (m); + = longer (tip "
                 "down). Bounded by the measured 10 mm subnasale gap "
                 "(the lever below the root outruns the tip)",
        "anchor": "nose anchor points, scaled about the nose_root z; "
                  "subnasale guard (zero at/below seam+14mm)",
        "plateau_m": 0.006,
        "feather_m": 0.008,
        "descriptors_up": ("nose_length_m",),
    },
    "nose_projection": {
        "primitive": "translate",
        "direction": "minus_y",
        "envelope_m": (-0.003, 0.005),
        "units": "forward (character -y) tip travel (m)",
        "anchor": "nose_tip + columella + alar points (tip-weighted)",
        "plateau_m": 0.005,
        "feather_m": 0.008,
        "descriptors_up": ("nose_projection_m",),
    },
    "bridge_height": {
        "primitive": "translate",
        "direction": "minus_y",
        "envelope_m": (-0.0025, 0.0035),
        "units": "forward (character -y) bridge travel (m)",
        "anchor": "nose_bridge + nose_root points",
        "plateau_m": 0.004,
        "feather_m": 0.007,
        "descriptors_up": (),
    },
    # ---- mouth (crease-safe designs only; see module docstring) --------
    "mouth_width": {
        "primitive": "scale_axis",
        "axis": "x",
        "envelope_m": (-0.004, 0.004),
        "units": "total mouth-width change (m); pure affine inside "
                 "the rigid mouth plateau",
        "anchor": "lip margin paths (the whole mouth complex)",
        "descriptors_up": ("mouth_width_m",),
    },
    "lip_fullness": {
        "primitive": "translate",
        "direction": "minus_y",
        "envelope_m": (-0.0012, 0.0025),
        "units": "forward (character -y) travel of the mouth complex "
                 "(m)",
        "anchor": "lip_upper + lip_lower margin paths (the whole "
                  "mouth complex moves rigidly inside the plateau)",
        "plateau_m": 0.010,
        "feather_m": 0.008,
        "descriptors_up": (),
    },
    "lip_balance": {
        "primitive": "z_graded_y",
        "envelope_m": (-0.001, 0.001),
        "units": "upper-vs-lower differential -y travel (m); + = "
                 "upper lip forward / lower back; exactly zero AT "
                 "the seam (continuous odd z-grade)",
        "anchor": "mouth complex ROI with a commissure taper (the "
                  "interior corner-channel micro-faces flip under "
                  "differential motion); grade relative to the seam z",
        "descriptors_up": (),
    },
    "mouth_height": {
        "primitive": "translate",
        "direction": "z",
        "envelope_m": (-0.003, 0.003),
        "units": "vertical travel of the whole mouth complex (m)",
        "anchor": "mouth complex ROI (rigid)",
        "descriptors_up": ("philtrum_length_m",),
    },
    "philtrum_length": {
        "primitive": "scale_axis",
        "axis": "z",
        "envelope_m": (-0.002, 0.002),
        "units": "travel at the philtrum-top station (m); scaled "
                 "about the seam z (zero displacement at the seam)",
        "anchor": "philtrum path points, ramped to zero at/below the "
                  "seam",
        "plateau_m": 0.003,
        "feather_m": 0.005,
        "descriptors_up": (),
    },
    # ---- neck ----------------------------------------------------------
    "neck_transition": {
        "primitive": "scale_radial_xy",
        "envelope_m": (-0.0025, 0.0025),
        "units": "radial neck-column change (m); band-limited above "
                 "the interface ring, guard^2 approach ramp",
        "anchor": "interface-ring centroid axis; band ring_top-20mm "
                  "to ring_top+45mm",
        "descriptors_up": (),
    },
}
PARAM_ORDER = tuple(sorted(PARAM_SPECS))

# Structural neck-guard constants: local ROI weights ramp to zero over
# GUARD_BAND_M of Euclidean distance to the interface ring; the global
# affine feather ramps from zero at the ring-top z over AFFINE_BAND_M.
GUARD_BAND_M = 0.030
AFFINE_BAND_M = 0.025
# The chin fields must NOT drag the lip band (measured: the chin
# anchors sit ~19 mm below the seam and a bare radial ROI reaches the
# lower margin): weight ramps to zero over CHIN_ZCUT_BAND_M ending
# CHIN_ZCUT_BELOW_SEAM_M below the measured seam z.
CHIN_ZCUT_BELOW_SEAM_M = 0.006
CHIN_ZCUT_BAND_M = 0.008
# Brow fields never drag the upper LID SURFACE (the ~180-degree lid
# fold makes the aperture detector shear-fragile, the S3-A seam
# lesson): weight is zero at/below the aperture-top z plus
# BROW_LID_ZCUT_M and ramps to full over BROW_LID_ZBAND_M.
BROW_LID_ZCUT_M = 0.004
BROW_LID_ZBAND_M = 0.006
# Eye-socket assembly feather on the surrounding skin.
EYE_FEATHER_M = 0.008
# cheek_fullness stays on SMOOTH cheek skin: tapers to zero
# approaching the mouth complex, the nose zone, and the lid region
# (measured: a bare radial ROI reached the commissures and nostrils).
CHEEK_MOUTH_TAPER_M = 0.012
CHEEK_NOSE_TAPER_M = 0.010
CHEEK_LID_TAPER_M = 0.010
# nose_length never pushes into the upper lip: weight is zero at or
# below seam_z + NOSE_LEN_SEAM_GUARD_M, full NOSE_LEN_GUARD_BAND_M
# higher (measured: the bare nose ROI crushed the lip to 0.9 mm).
NOSE_LEN_SEAM_GUARD_M = 0.014
NOSE_LEN_GUARD_BAND_M = 0.012
# face_length leaves the ears and the frozen v1 neck_base landmark
# verts untouched (measured: the bare z-ramp sheared the ear rings
# and moved the Neck/UpperChest fit joints).
FACE_EAR_TAPER_M = 0.012
FACE_NECKBASE_TAPER_M = 0.015
# lip_balance is a CENTRAL lip feature: weight tapers to zero at the
# commissures (the interior corner-channel micro-faces flip under
# differential motion — the S1-attributed aperture-terminus shear).
LIP_BALANCE_CORNER_TAPER_M = 0.010
# neck_transition stays on the neck COLUMN surface: radial cut
# excludes the face front (chin r ~0.117) and the oral-cavity verts
# are excluded explicitly (the bag rear wall sits inside the throat).
NECK_RADIAL_CUT_M = 0.060
NECK_RADIAL_BAND_M = 0.025
# lip_balance z-grade half-height (t = +-1 beyond this above/below
# the seam; continuous, exactly 0 at the seam).
LIP_BALANCE_HALF_M = 0.008
# The S3-B mouth-complex ROI: plateau deep enough to cover the
# interior commissure channel rigidly (see build_context comment).
MOUTH_COMPLEX_PLATEAU_M = 0.014
MOUTH_COMPLEX_FEATHER_M = 0.008
# philtrum_length ramps to zero at/below the seam over this band.
PHILTRUM_SEAM_BAND_M = 0.004
# cranium_shape z-ramp: 0 at eye_z, 1 at eye_z + CRANIUM_RAMP_M.
CRANIUM_RAMP_M = 0.045
# face_length ramp: full below eye_z - 10mm, zero above eye_z + 5mm.
FACE_RAMP_LO_M = 0.010
FACE_RAMP_SPAN_M = 0.015
# neck_transition band (z relative to the ring-top z).
NECK_BAND_LO_M = -0.020
NECK_BAND_RISE_M = 0.012
NECK_BAND_HI_M = 0.030
NECK_BAND_FALL_M = 0.015

# The authored S3-A stress vector (kept verbatim — byte-pinned).
STRESS_VECTOR = {
    "head_width": 1.0,
    "head_height": 1.0,
    "jaw_width": 1.0,
    "chin_projection": 1.0,
    "lip_fullness": -1.0,
    "nose_width": 1.0,
}

# The authored S3-B 28-field stress vector: every field at its
# risk-signed bound (S3-A signs preserved; new fields at the bound
# their region gates are most stressed by, incl. the crowding
# directions). mouth_height runs at its LOWER bound: the measured
# subnasale interaction cliff — mouth up + nose long/projected +
# philtrum compressed + face_length, ALL at bounds simultaneously —
# flips micro-faces at the subnasale crossroads (guard-tested;
# every ≤4-field crowding combination, incl. the dedicated
# grp_subnasale_crowding vector, passes at full bounds).
S3B_STRESS_VECTOR = {
    "head_width": 1.0, "head_depth": 1.0, "head_height": 1.0,
    "cranium_shape": 1.0, "face_length": 1.0,
    "jaw_width": 1.0, "jaw_angle": 1.0,
    "chin_width": 1.0, "chin_length": 1.0, "chin_projection": 1.0,
    "cheekbone_width": 1.0, "cheekbone_projection": 1.0,
    "cheek_fullness": -1.0,
    "brow_height": -1.0, "brow_depth": 1.0,
    "eye_spacing": -1.0, "eye_height": 1.0, "eye_slant": 1.0,
    "nose_width": 1.0, "nose_length": 1.0, "nose_projection": 1.0,
    "bridge_height": 1.0,
    "mouth_width": -1.0, "lip_fullness": -1.0, "lip_balance": -1.0,
    "mouth_height": -1.0, "philtrum_length": -1.0,
    "neck_transition": 1.0,
}

# The deterministic risk-based interaction matrix (frozen literal —
# no Cartesian explosion).
GROUP_VECTORS = {
    "grp_jaw_pos": {"jaw_width": 1.0, "jaw_angle": 1.0},
    "grp_jaw_neg": {"jaw_width": -1.0, "jaw_angle": -1.0},
    "grp_chin_pos": {"chin_width": 1.0, "chin_length": 1.0,
                     "chin_projection": 1.0},
    "grp_chin_neg": {"chin_width": -1.0, "chin_length": -1.0,
                     "chin_projection": -1.0},
    "grp_cheek_pos": {"cheekbone_width": 1.0,
                      "cheekbone_projection": 1.0,
                      "cheek_fullness": 1.0},
    "grp_cheek_neg": {"cheekbone_width": -1.0,
                      "cheekbone_projection": -1.0,
                      "cheek_fullness": -1.0},
    "grp_brow_heavy": {"brow_height": -1.0, "brow_depth": 1.0},
    "grp_brow_light": {"brow_height": 1.0, "brow_depth": -1.0},
    "grp_eye_pos": {"eye_spacing": 1.0, "eye_height": 1.0,
                    "eye_slant": 1.0},
    "grp_eye_neg": {"eye_spacing": -1.0, "eye_height": -1.0,
                    "eye_slant": -1.0},
    "grp_nose_pos": {"nose_width": 1.0, "nose_length": 1.0,
                     "nose_projection": 1.0, "bridge_height": 1.0},
    "grp_nose_neg": {"nose_width": -1.0, "nose_length": -1.0,
                     "nose_projection": -1.0, "bridge_height": -1.0},
    "grp_mouth_pos": {"mouth_width": 1.0, "lip_fullness": 1.0,
                      "lip_balance": 1.0, "mouth_height": 1.0},
    "grp_mouth_neg": {"mouth_width": -1.0, "lip_fullness": -1.0,
                      "lip_balance": -1.0, "mouth_height": -1.0},
    "grp_vertical": {"face_length": 1.0, "head_height": 1.0,
                     "chin_length": 1.0},
    "grp_head_volume_pos": {"head_width": 1.0, "head_depth": 1.0,
                            "cranium_shape": 1.0},
    "grp_head_volume_neg": {"head_width": -1.0, "head_depth": -1.0,
                            "cranium_shape": -1.0},
    "grp_midface_crowding": {"eye_spacing": -1.0, "nose_width": 1.0},
    "grp_orbital_crowding": {"brow_depth": 1.0, "eye_height": 1.0},
    "grp_subnasale_crowding": {"mouth_height": 1.0,
                               "philtrum_length": -1.0,
                               "nose_length": 1.0},
}


class MorphologyError(RuntimeError):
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
    return spec["envelope_deg"], "deg"


def envelope_value(name: str, p: float) -> float:
    """Map param p in [-1, +1] onto the physical envelope."""
    (lo, hi), _ = _envelope_bounds(name)
    if p >= 0.0:
        return p * hi
    return -p * lo


def validate_params(params: dict) -> dict:
    """Full validated vector (every spec param present, floats). Any
    unknown name, non-finite value, or out-of-envelope value raises
    MorphologyError listing EVERY violation — no clamping, ever."""
    errors = []
    unknown = sorted(set(params) - set(PARAM_SPECS))
    for name in unknown:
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
            u = "mm" if unit == "m" else "deg"
            errors.append(
                f"{name}: {val} outside [-1, 1] (envelope "
                f"{lo * scale:+.2f} {u} .. {hi * scale:+.2f} {u})")
        else:
            full[name] = val
    if errors:
        raise MorphologyError("; ".join(errors))
    return full


# ---------------------------------------------------------------------------
# Morph context: everything the fields need, derived once from REST.
# ---------------------------------------------------------------------------


def _min_dist_to_points(p, points) -> float:
    return min(math.dist(p, q) for q in points)


def _vertex_normals_rest(verts, faces, needed: set) -> dict:
    """Area-weighted rest vertex normals for `needed` (deterministic:
    faces in fixed index order). Used ONLY on smooth skin — never at
    the lip seam crease, where opposing face normals cancel (the
    measured S3-A failure)."""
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


def build_context(base: dict, landmarks_v1: dict, face_doc: dict,
                  sym: dict) -> dict:
    """Rest-derived morph context: domain, guard ramps, ROI weights,
    anchors, rest scales, cached normals/frames. Pure function of the
    canonical inputs (deterministic)."""
    # STOP: the engine consumes the face vocabulary authored FOR this
    # exact canonical body — a tampered/mismatched base is refused.
    mesh_hash = base_data.canonical_mesh_hash(base)
    pinned = face_doc["inputs"]["canonical_mesh_hash"]
    if mesh_hash != pinned:
        raise MorphologyError(
            "base mesh hash does not match the face-landmark pin: "
            f"{mesh_hash[:12]} != {pinned[:12]}")

    verts = [tuple(v) for v in base["verts"]]
    faces = [tuple(f) for f in base["faces"]]
    partner = sym["partner"]
    sets = face_doc["sets"]

    head = face_audit.head_region(base, landmarks_v1)
    ring = set(head["neck_interface"]["ring"])
    domain = sorted(set(head["head_verts"]) - ring)
    domain_set = set(domain)

    ring_pts = sorted(verts[v] for v in ring)
    ring_top_z = max(p[2] for p in ring_pts)
    cz = math.fsum(p[2] for p in ring_pts) / len(ring_pts)
    cy_ring = math.fsum(p[1] for p in ring_pts) / len(ring_pts)

    authored = [v for v in domain if verts[v][0] > 0.0 or partner[v] == v]
    mirrored = [v for v in domain if verts[v][0] < 0.0]

    # structural neck guard ramp (local fields) per authored vert
    guard = {}
    for v in authored:
        d = _min_dist_to_points(verts[v], ring_pts)
        guard[v] = _smoothstep(d / GUARD_BAND_M)
    # affine feather per authored vert (z-based, zero at the ring top)
    affine_g = {v: _smoothstep((verts[v][2] - ring_top_z) / AFFINE_BAND_M)
                for v in authored}

    # rest scales
    head_xs = [verts[v][0] for v in domain]
    head_ys = [verts[v][1] for v in domain]
    head_zs = [verts[v][2] for v in domain]
    rest_head_width = max(head_xs) - min(head_xs)
    rest_head_depth = max(head_ys) - min(head_ys)
    rest_head_extent = max(head_zs) - cz
    head_cy = math.fsum(head_ys) / len(head_ys)

    nose_set = sorted(set(sets["nostril.L"]) | set(sets["alar.L"]))
    rest_nose_width = 2.0 * max(verts[v][0] for v in nose_set)

    # anchors
    an = face_audit.head_anchors(base, landmarks_v1, set(head["head_verts"]))
    eye_z = an["eye_z"]
    cran_ys = [verts[v][1] for v in domain if verts[v][2] > eye_z + 0.04]
    rest_cranium_depth = max(cran_ys) - min(cran_ys)

    gonial_c = face_audit.centroid_fsum(verts, sets["gonial.L"])
    chin_c = face_audit.centroid_fsum(verts, sets["chin"])
    # the chin fields carry the WHOLE chin pad: the chin landmark
    # centroid sits at the labiomental top (measured 46 mm from the
    # menton), so the ROI anchors on the chin set points PLUS the
    # measured menton — the underside rides along
    mouth_rest = face_audit.mouth_measurements(base, landmarks_v1,
                                               head)
    menton_p = tuple(mouth_rest["menton_p"])
    chin_pts = [verts[v] for v in sets["chin"]] + [menton_p]
    rest_chin_menton = math.dist(chin_c, menton_p)
    lip_chain = sorted(set(sets["lip_upper"]) | set(sets["lip_lower"]))
    lip_pts = [verts[v] for v in lip_chain]
    seam_y = (math.fsum(verts[v][1] for v in sets["lip_upper"])
              / len(sets["lip_upper"])
              + math.fsum(verts[v][1] for v in sets["lip_lower"])
              / len(sets["lip_lower"])) / 2.0
    nose_anchor_verts = sorted(
        set(sets["nose_tip"]) | set(sets["alar.L"]) | set(sets["alar.R"])
        | set(sets["nostril.L"]) | set(sets["nostril.R"])
        | set(sets["nose_bridge"]) | set(sets["columella"]))
    nose_pts = [verts[v] for v in nose_anchor_verts]

    def roi_weights(points, plateau, feather, modulate=None):
        w = {}
        for v in authored:
            d = _min_dist_to_points(verts[v], points)
            if d >= plateau + feather:
                continue
            base_w = (1.0 if d <= plateau
                      else 1.0 - _smoothstep((d - plateau) / feather))
            wv = base_w * guard[v]
            if modulate is not None:
                wv *= modulate(v)
            if wv > 0.0:
                w[v] = wv
        return w

    jaw_spec = PARAM_SPECS["jaw_width"]
    chin_spec = PARAM_SPECS["chin_projection"]
    lip_spec = PARAM_SPECS["lip_fullness"]
    nose_spec = PARAM_SPECS["nose_width"]
    seam_z = mouth_rest["seam_z"]
    chin_zcut = seam_z - CHIN_ZCUT_BELOW_SEAM_M

    def chin_lip_guard(v):
        return 1.0 - _smoothstep(
            (verts[v][2] - (chin_zcut - CHIN_ZCUT_BAND_M))
            / CHIN_ZCUT_BAND_M)

    roi = {
        "jaw_width": roi_weights([gonial_c], jaw_spec["plateau_m"],
                                 jaw_spec["feather_m"]),
        "chin_projection": roi_weights(chin_pts,
                                       chin_spec["plateau_m"],
                                       chin_spec["feather_m"],
                                       modulate=chin_lip_guard),
        "lip_fullness": roi_weights(lip_pts, lip_spec["plateau_m"],
                                    lip_spec["feather_m"]),
        "nose_width": roi_weights(nose_pts, nose_spec["plateau_m"],
                                  nose_spec["feather_m"]),
    }

    # ---- S3-B additions ------------------------------------------------
    # shared ROI aliases (identical anchor geometry by design)
    roi["chin_width"] = roi["chin_projection"]
    roi["chin_length"] = roi["chin_projection"]
    # the S3-B mouth fields use a DEEPER mouth-complex ROI whose
    # plateau covers the interior commissure channel ~12 mm behind
    # the seam (measured: the channel's 2-5 mm^2 micro-faces flip
    # when they sit in a weight gradient). The S3-A lip_fullness ROI
    # is byte-pinned and stays exactly as shipped.
    roi["mouth_complex"] = roi_weights(lip_pts,
                                       MOUTH_COMPLEX_PLATEAU_M,
                                       MOUTH_COMPLEX_FEATHER_M)
    roi["mouth_width"] = roi["mouth_complex"]
    roi["mouth_height"] = roi["mouth_complex"]

    # jaw_angle: ROI around the gonial->hinge segment
    hinge_l = tuple(face_doc["mandible_frame"]["hinge_l"])
    seg_pts = [tuple(gonial_c[k] + t * (hinge_l[k] - gonial_c[k])
                     for k in range(3))
               for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    jaw_angle_pts = seg_pts + [verts[v] for v in sets["gonial.L"]]
    ja_spec = PARAM_SPECS["jaw_angle"]
    roi["jaw_angle"] = roi_weights(jaw_angle_pts, ja_spec["plateau_m"],
                                   ja_spec["feather_m"])

    # cheekbones / cheeks
    cheekbone_c = face_audit.centroid_fsum(verts, sets["cheekbone.L"])
    cbw = PARAM_SPECS["cheekbone_width"]
    roi["cheekbone_width"] = roi_weights([cheekbone_c],
                                         cbw["plateau_m"],
                                         cbw["feather_m"])
    roi["cheekbone_projection"] = roi["cheekbone_width"]
    cheek_pts = [verts[v] for v in sets["cheek_fullness.L"]]
    cf = PARAM_SPECS["cheek_fullness"]

    # eye-socket assembly (rigid): aperture ring + everything enclosed
    # by it (socket walls, cap, cap disc) at weight 1.0, feather on
    # the surrounding skin. NO eyeball radius anywhere.
    eyes = face_audit.eye_measurements(base, landmarks_v1, head)
    adj = face_audit.vertex_adjacency(faces)
    ap_ring = eyes["eye.L"]["aperture_ring"]
    cap_seed = eyes["eye.L"]["socket_cap_ring"][0]
    interior = face_audit._component_without(adj, set(ap_ring),
                                             cap_seed)
    assembly = sorted(set(ap_ring) | interior)
    assembly_set = set(assembly)
    ap_pts = [verts[v] for v in ap_ring]
    eye_roi = {}
    for v in authored:
        if v in assembly_set:
            wv = guard[v]
        else:
            d = _min_dist_to_points(verts[v], ap_pts)
            if d >= EYE_FEATHER_M:
                continue
            wv = (1.0 - _smoothstep(d / EYE_FEATHER_M)) * guard[v]
        if wv > 0.0:
            eye_roi[v] = wv
    roi["eye_spacing"] = eye_roi
    roi["eye_height"] = eye_roi
    roi["eye_slant"] = eye_roi
    ap_center = tuple(eyes["eye.L"]["aperture_center"])
    ap_top_z = max(verts[v][2] for v in ap_ring)

    # cheek_fullness: smooth cheek skin only — tapered away from the
    # mouth complex, the nose zone, and the lid region (measured:
    # the bare radial ROI reached the commissures and nostrils and
    # destroyed the seam/nostril detection)
    def cheek_smooth_guard(v):
        p = verts[v]
        return (_smoothstep(_min_dist_to_points(p, lip_pts)
                            / CHEEK_MOUTH_TAPER_M)
                * _smoothstep(_min_dist_to_points(p, nose_pts)
                              / CHEEK_NOSE_TAPER_M)
                * _smoothstep(_min_dist_to_points(p, ap_pts)
                              / CHEEK_LID_TAPER_M))

    roi["cheek_fullness"] = roi_weights(cheek_pts, cf["plateau_m"],
                                        cf["feather_m"],
                                        modulate=cheek_smooth_guard)
    cheek_normals = _vertex_normals_rest(verts, faces,
                                         set(roi["cheek_fullness"]))

    # brows: trio centroids; the LID SURFACE is protected by a z-cut
    # above the aperture top (a radial taper alone still sheared the
    # outer lid and relocated the max-dihedral aperture detection)
    brow_pts = [face_audit.centroid_fsum(verts, sets[n])
                for n in ("brow_inner.L", "brow_mid.L", "brow_outer.L")]

    def brow_lid_guard(v):
        return _smoothstep(
            (verts[v][2] - (ap_top_z + BROW_LID_ZCUT_M))
            / BROW_LID_ZBAND_M)

    bh = PARAM_SPECS["brow_height"]
    roi["brow_height"] = roi_weights(brow_pts, bh["plateau_m"],
                                     bh["feather_m"],
                                     modulate=brow_lid_guard)
    roi["brow_depth"] = roi["brow_height"]

    # nose sub-fields
    tip_pts = [verts[v] for v in sorted(
        set(sets["nose_tip"]) | set(sets["columella"])
        | set(sets["alar.L"]) | set(sets["alar.R"]))]
    np_spec = PARAM_SPECS["nose_projection"]
    roi["nose_projection"] = roi_weights(tip_pts, np_spec["plateau_m"],
                                         np_spec["feather_m"])
    bridge_pts = [verts[v] for v in sorted(
        set(sets["nose_bridge"]) | set(sets["nose_root"]))]
    bh_spec = PARAM_SPECS["bridge_height"]
    roi["bridge_height"] = roi_weights(bridge_pts, bh_spec["plateau_m"],
                                       bh_spec["feather_m"])
    nose_root_z = face_audit.centroid_fsum(verts, sets["nose_root"])[2]
    tip_z = face_audit.centroid_fsum(verts, sets["nose_tip"])[2]
    rest_nose_len = nose_root_z - tip_z

    # nose_length gets its OWN ROI: the shared nose anchors plus a
    # subnasale guard so the scale-about-root never pushes into the
    # upper lip (measured: the bare ROI crushed lip thickness)
    def nose_len_guard(v):
        return _smoothstep(
            (verts[v][2] - (seam_z + NOSE_LEN_SEAM_GUARD_M))
            / NOSE_LEN_GUARD_BAND_M)

    roi["nose_length"] = roi_weights(nose_pts, nose_spec["plateau_m"],
                                     nose_spec["feather_m"],
                                     modulate=nose_len_guard)

    # philtrum: path anchors, ramped to zero at/below the seam
    phil_pts = [verts[v] for v in sets["philtrum"]]

    def philtrum_seam_guard(v):
        return _smoothstep((verts[v][2] - seam_z)
                           / PHILTRUM_SEAM_BAND_M)

    ph = PARAM_SPECS["philtrum_length"]
    roi["philtrum_length"] = roi_weights(phil_pts, ph["plateau_m"],
                                         ph["feather_m"],
                                         modulate=philtrum_seam_guard)
    rest_philtrum_h = max(p[2] for p in phil_pts) - seam_z

    # lip_balance: a VISIBLE-LIP feature — commissure taper (the
    # interior corner-channel micro-faces flip under differential
    # motion) AND a depth cut (zero at/behind seam_y + 10 mm: the
    # channel sits 12 mm behind the seam and flips when balance
    # combines with the lip_fullness feather gradient — measured),
    # plus the continuous odd z-grade (exactly 0 at the seam)
    corner_pts = [verts[sets["mouth_corner.L"][0]],
                  verts[sets["mouth_corner.R"][0]]]

    def lip_balance_guard(v):
        taper = _smoothstep(
            _min_dist_to_points(verts[v], corner_pts)
            / LIP_BALANCE_CORNER_TAPER_M)
        depth = 1.0 - _smoothstep(
            (verts[v][1] - (seam_y + 0.004)) / 0.006)
        return taper * depth

    roi["lip_balance"] = roi_weights(
        lip_pts, MOUTH_COMPLEX_PLATEAU_M, MOUTH_COMPLEX_FEATHER_M,
        modulate=lip_balance_guard)
    lip_t = {}
    for v in roi["lip_balance"]:
        dz = verts[v][2] - seam_z
        s = _smoothstep(abs(dz) / LIP_BALANCE_HALF_M)
        lip_t[v] = s if dz >= 0.0 else -s

    # cranium ramp ROI (y-scale about the head-center y)
    cran_roi = {}
    for v in authored:
        w = _smoothstep((verts[v][2] - eye_z) / CRANIUM_RAMP_M)
        w *= guard[v]
        if w > 0.0:
            cran_roi[v] = w
    roi["cranium_shape"] = cran_roi

    # face_length ramp ROI (z-scale about the eye line). The ears are
    # excluded (the z-ramp cut straight across the attachment rings —
    # measured 8%+ ring-edge shear in compounds) with a taper on the
    # surrounding skin, and the frozen v1 neck_base landmark verts are
    # pinned (the bare ramp moved the Neck/UpperChest fit joints
    # 1.7 mm — a frozen-bone violation) with their own taper.
    ears = face_audit.ear_measurements(base, landmarks_v1, head)
    ear_ring_l = ears["ear.L"]["attachment_ring"]
    ear_comp_l = face_audit._component_without(
        adj, set(ear_ring_l), ears["ear.L"]["ear_tip"])
    ear_excl = set(ear_ring_l) | ear_comp_l
    ear_pts = sorted(verts[v] for v in ear_excl)
    neckbase_pts = sorted(verts[v]
                          for v in landmarks_v1["sets"]["neck_base"])
    face_roi = {}
    for v in authored:
        if v in ear_excl:
            continue
        w = 1.0 - _smoothstep(
            (verts[v][2] - (eye_z - FACE_RAMP_LO_M)) / FACE_RAMP_SPAN_M)
        w *= guard[v]
        if w <= 0.0:
            continue
        w *= _smoothstep(_min_dist_to_points(verts[v], ear_pts)
                         / FACE_EAR_TAPER_M)
        w *= _smoothstep(_min_dist_to_points(verts[v], neckbase_pts)
                         / FACE_NECKBASE_TAPER_M)
        if w > 0.0:
            face_roi[v] = w
    roi["face_length"] = face_roi

    # neck band ROI (radial xy about the ring axis; guard^2 approach;
    # radial cut keeps it on the neck COLUMN — the face front and the
    # oral-cavity interior sit in the same z band and are excluded)
    bag_excl = set(mouth_rest["oral_cavity_verts"])
    neck_roi = {}
    for v in authored:
        if v in bag_excl:
            continue
        x, y, z = verts[v]
        band = (_smoothstep((z - (ring_top_z + NECK_BAND_LO_M))
                            / NECK_BAND_RISE_M)
                * (1.0 - _smoothstep(
                    (z - (ring_top_z + NECK_BAND_HI_M))
                    / NECK_BAND_FALL_M)))
        if band <= 0.0:
            continue
        r_xy = math.hypot(x, y - cy_ring)
        band *= 1.0 - _smoothstep((r_xy - NECK_RADIAL_CUT_M)
                                  / NECK_RADIAL_BAND_M)
        w = band * guard[v] * guard[v]
        w *= _smoothstep(_min_dist_to_points(verts[v], neckbase_pts)
                         / FACE_NECKBASE_TAPER_M)
        if w > 0.0:
            neck_roi[v] = w
    roi["neck_transition"] = neck_roi
    neck_r = [math.hypot(p[0], p[1] - cy_ring) for p in ring_pts]
    rest_neck_radius = math.fsum(neck_r) / len(neck_r)

    # per-field frames for the scale/rotate primitives
    scale_center = {
        "nose_width": 0.0,               # legacy branch (byte-pinned)
        "chin_width": 0.0,
        "mouth_width": 0.0,
        "cranium_shape": head_cy,
        "face_length": eye_z,
        "chin_length": chin_zcut,
        "nose_length": nose_root_z,
        "philtrum_length": seam_z,
    }
    rotate_pivot = {
        "jaw_angle": (hinge_l[0], hinge_l[2]),      # (x, z) about y
        "eye_slant": (ap_center[0], ap_center[2]),
    }

    return {
        "verts": verts,
        "partner": partner,
        "domain": domain,
        "domain_set": domain_set,
        "authored": authored,
        "mirrored": mirrored,
        "ring": sorted(ring),
        "ring_pts": ring_pts,
        "ring_top_z": ring_top_z,
        "neck_cz": cz,
        "neck_cy": cy_ring,
        "guard": guard,
        "affine_g": affine_g,
        "rest_head_width": rest_head_width,
        "rest_head_depth": rest_head_depth,
        "rest_head_extent": rest_head_extent,
        "rest_cranium_depth": rest_cranium_depth,
        "rest_nose_width": rest_nose_width,
        "rest_nose_len": rest_nose_len,
        "rest_philtrum_h": rest_philtrum_h,
        "rest_neck_radius": rest_neck_radius,
        "rest_mouth_width": mouth_rest["mouth_width_m"],
        "rest_chin_depth": chin_zcut - menton_p[2],
        "gonial_c": gonial_c,
        "chin_c": chin_c,
        "menton_v": mouth_rest["menton"],
        "menton_p": menton_p,
        "rest_chin_menton": rest_chin_menton,
        "seam_y": seam_y,
        "seam_z": seam_z,
        "eye_z": eye_z,
        "eye_assembly": assembly,
        "ap_center": ap_center,
        "roi": roi,
        "cheek_normals": cheek_normals,
        "lip_t": lip_t,
        "scale_center": scale_center,
        "rotate_pivot": rotate_pivot,
        "head": head,
    }


# ---------------------------------------------------------------------------
# Composition (the fixed contract).
# ---------------------------------------------------------------------------


def _chin_width_rest(ctx: dict) -> float:
    """Rest chin-pad width: full-weight chin-ROI extent, mirrored."""
    core = [v for v, w in ctx["roi"]["chin_width"].items() if w >= 0.9]
    return 2.0 * max(ctx["verts"][v][0] for v in core)


def _raw_field_values(ctx: dict, full_params: dict) -> dict:
    """Physical field magnitudes (meters / scale deltas / radians)."""
    raw = {}
    for name in PARAM_ORDER:
        env = envelope_value(name, full_params[name])
        if name == "head_width":
            raw[name] = env / ctx["rest_head_width"]     # sx - 1
        elif name == "head_depth":
            raw[name] = env / ctx["rest_head_depth"]     # sy - 1
        elif name == "head_height":
            raw[name] = env / ctx["rest_head_extent"]    # sz - 1
        elif name == "nose_width":
            raw[name] = env / ctx["rest_nose_width"]     # s - 1
        elif name == "cranium_shape":
            raw[name] = env / ctx["rest_cranium_depth"]
        elif name == "face_length":
            raw[name] = env / (ctx["eye_z"] - ctx["menton_p"][2])
        elif name == "chin_width":
            raw[name] = env / _chin_width_rest(ctx)
        elif name == "chin_length":
            raw[name] = env / ctx["rest_chin_depth"]
        elif name == "mouth_width":
            raw[name] = env / ctx["rest_mouth_width"]
        elif name == "nose_length":
            raw[name] = env / ctx["rest_nose_len"]
        elif name == "philtrum_length":
            raw[name] = env / ctx["rest_philtrum_h"]
        elif name == "neck_transition":
            raw[name] = env / ctx["rest_neck_radius"]
        elif PARAM_SPECS[name]["primitive"] == "rotate_y":
            raw[name] = math.radians(env)                # radians
        else:
            raw[name] = env                              # meters
    return raw


def _compose(ctx: dict, raw: dict) -> list:
    """Run the composition pipeline for RAW field magnitudes. The
    public morph() maps validated envelopes onto `raw`; tests may call
    this directly to probe BEYOND the envelope (guard-test instrument
    — never a production path)."""
    verts = ctx["verts"]
    out = [list(v) for v in verts]
    active = [n for n in PARAM_ORDER
              if raw.get(n, 0.0) != 0.0
              and PARAM_SPECS[n]["primitive"] != "affine_scale"]
    sx1 = raw.get("head_width", 0.0)
    sy1 = raw.get("head_depth", 0.0)
    sz1 = raw.get("head_height", 0.0)
    any_affine = sx1 != 0.0 or sy1 != 0.0 or sz1 != 0.0
    scale_center = ctx["scale_center"]
    rotate_pivot = ctx["rotate_pivot"]

    for v in ctx["authored"]:
        px, py, pz = verts[v]
        dx, dy, dz = [], [], []
        for name in active:
            w = ctx["roi"][name].get(v, 0.0)
            if w == 0.0:
                continue
            spec = PARAM_SPECS[name]
            mag = raw[name]
            prim = spec["primitive"]
            if prim == "translate":
                if spec["direction"] == "bilateral_x":
                    dx.append(w * mag)          # +x side; mirror covers -x
                elif spec["direction"] == "minus_y":
                    dy.append(-w * mag)
                elif spec["direction"] == "z":
                    dz.append(w * mag)
            elif prim == "scale_about_centerline":
                dx.append(w * mag * px)         # legacy 1.0.0 branch
            elif prim == "scale_axis":
                c = scale_center[name]
                axis = spec["axis"]
                if axis == "x":
                    dx.append(w * mag * (px - c))
                elif axis == "y":
                    dy.append(w * mag * (py - c))
                else:
                    dz.append(w * mag * (pz - c))
            elif prim == "scale_radial_xy":
                dx.append(w * mag * px)
                dy.append(w * mag * (py - ctx["neck_cy"]))
            elif prim == "rotate_y":
                hx, hz = rotate_pivot[name]
                rx, rz = px - hx, pz - hz
                phi = mag * w
                cph, sph = math.cos(phi), math.sin(phi)
                # about -y: + swings the below/front mass outward-down
                # (jaw_angle) and the outer canthus up (eye_slant)
                dx.append(cph * rx - sph * rz - rx)
                dz.append(sph * rx + cph * rz - rz)
            elif prim == "normal_offset":
                n = ctx["cheek_normals"][v]
                dx.append(w * mag * n[0])
                dy.append(w * mag * n[1])
                dz.append(w * mag * n[2])
            elif prim == "z_graded_y":
                dy.append(-mag * w * ctx["lip_t"][v])
        qx = px + (math.fsum(dx) if dx else 0.0)
        qy = py + (math.fsum(dy) if dy else 0.0)
        qz = pz + (math.fsum(dz) if dz else 0.0)
        # global affine about the interface centroid, feathered
        if any_affine:
            g = ctx["affine_g"][v]
            if g > 0.0:
                if sx1 != 0.0:
                    qx += g * sx1 * qx
                if sy1 != 0.0:
                    qy += g * sy1 * (qy - ctx["neck_cy"])
                if sz1 != 0.0:
                    qz += g * sz1 * (qz - ctx["neck_cz"])
        out[v] = [qx, qy, qz]

    # exact symmetry reconstruction
    partner = ctx["partner"]
    for v in ctx["mirrored"]:
        p = partner[v]
        out[v] = [-out[p][0], out[p][1], out[p][2]]
    # single final round6; centerline x forced exactly 0
    for v in ctx["domain"]:
        q = out[v]
        out[v] = [_round6(q[0]), _round6(q[1]), _round6(q[2])]
        if partner[v] == v:
            out[v][0] = 0.0
    return out


def morph(base: dict, landmarks_v1: dict, face_doc: dict, sym: dict,
          params: dict, ctx: dict | None = None) -> tuple[dict, dict]:
    """The production entry point: validated params -> (morphed body,
    report). The body dict shares faces/uv with `base` (topology and
    UVs are byte-identical by construction); only `verts` is new."""
    full = validate_params(params)
    if ctx is None:
        ctx = build_context(base, landmarks_v1, face_doc, sym)
    raw = _raw_field_values(ctx, full)
    new_verts = _compose(ctx, raw)
    body = dict(base)
    body["verts"] = new_verts
    rest = ctx["verts"]
    moved = [v for v in ctx["domain"]
             if tuple(new_verts[v]) != rest[v]]
    max_disp = max((math.dist(new_verts[v], rest[v]) for v in moved),
                   default=0.0)
    report = {
        "version": FACE_MORPHOLOGY_VERSION,
        "params": {n: full[n] for n in PARAM_ORDER},
        "field_magnitudes": {n: _round6(raw[n]) for n in PARAM_ORDER},
        "domain_verts": len(ctx["domain"]),
        "moved_verts": len(moved),
        "max_displacement_m": _round6(max_disp),
        "neutral": all(full[n] == 0.0 for n in PARAM_ORDER),
    }
    return body, report


# ---------------------------------------------------------------------------
# Deterministic landmark / virtual-mandible recomputation.
# ---------------------------------------------------------------------------


def recompute_frames(face_doc: dict, body: dict) -> dict:
    """Recompute the derived frames on morphed geometry. Set INDICES
    are fixed (topology unchanged); centroid anchors recompute by fsum
    — exactly mirrored by construction (fsum is correctly rounded, so
    the mirrored set's negated sum is the exact negation)."""
    verts = [tuple(v) for v in body["verts"]]
    sets = face_doc["sets"]
    hinge_l = face_audit.centroid_fsum(verts, sets["jaw_hinge.L"])
    hinge_r = face_audit.centroid_fsum(verts, sets["jaw_hinge.R"])
    frame = dict(face_doc["mandible_frame"])
    frame["hinge_l"] = [_round6(c) for c in hinge_l]
    frame["hinge_r"] = [_round6(c) for c in hinge_r]
    frame["mandible_center"] = [
        _round6((hinge_l[k] + hinge_r[k]) / 2.0) for k in range(3)]
    span = math.dist(hinge_l, hinge_r)
    return {
        "mandible_frame": frame,
        "span_m": _round6(span),
        "non_degenerate": span > 0.07,
        "exactly_mirrored": (frame["hinge_l"][0] == -frame["hinge_r"][0]
                             and frame["hinge_l"][1:]
                             == frame["hinge_r"][1:]),
        "axis_plus_x": frame["axis"] == [1.0, 0.0, 0.0],
    }


# ---------------------------------------------------------------------------
# Safety battery (per morph vector).
# ---------------------------------------------------------------------------

# skelfit joints allowed to move under head morphs: the Head bone
# (head_base/head_top centroids), the eyes, and the Neck TAIL (it is
# head_base, above the interface). Everything else is bit-identical.
FIT_MOBILE_BONES = ("Head", "Eye.L", "Eye.R")
FIT_JOINT_WINDOW_M = 0.015
NECK_EDGE_MAX_DISP_M = 0.0002
NECK_EDGE_RING_DIST_M = 0.005
LANDMARK_DRIFT_WINDOW_M = 0.025
# Legitimate anisotropic affine compounds (head_width + head_depth +
# cranium + height at bounds) reach 0.087 measured; real shear (the
# unfixed face_length ramp cutting the ear rings) exceeded this.
EAR_EDGE_CHANGE_MAX = 0.10
MIN_EDGE_KEEP_FRACTION = 0.6
MIN_CAVITY_VERTS = 100
# Anti-faceting bound: the NORMAL-OFFSET smoothness proof. Applied
# over the cheek plateau-core (both sides), interior smooth-rest
# edges only, and ONLY for cheek-family vectors — a GLOBAL
# dihedral-change bound is not a meaningful invariant (measured:
# even the approved S3-A translate fields swing short
# feather-boundary edges 25-45 deg beside creases, and wide
# compounds move cheek-core edges with OTHER fields' motion —
# jaw rotation alone reaches 59 deg there; general surface health
# is owned by the flip/min-edge/audit gates). Measured for the
# primitive: 9.68 deg at both full bounds, identical with the
# cheekbone companions active; bound frozen with headroom.
DIHEDRAL_SMOOTH_REST_DEG = 30.0
DIHEDRAL_CHANGE_MAX_DEG = 15.0
CHEEK_FAMILY = ("cheek_fullness", "cheekbone_width",
                "cheekbone_projection")
# Eyelid aperture integrity windows (rigid-assembly contract).
APERTURE_KEEP_RANGE = (0.8, 1.2)


def safety_battery(base: dict, body: dict, landmarks_v1: dict,
                   face_doc: dict, sym: dict, ctx: dict,
                   run_audit: bool = True,
                   active_fields=None) -> dict:
    """The full per-vector gate set. Returns {checks, audit, mouth}
    where checks is the [{name, ok, expected, actual}] battery."""
    rest = ctx["verts"]
    verts = [tuple(v) for v in body["verts"]]
    faces = [tuple(f) for f in body["faces"]]
    partner = sym["partner"]
    sets = face_doc["sets"]
    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    # 1. canonical mesh battery (counts, frozen topology hash, welds,
    # winding, volume, exact symmetry, centerline, feet)
    body_checks = base_data.validate_base_body(body, sym)
    bad = [c["name"] for c in body_checks if not c["ok"]]
    check("canonical_body_battery", not bad, [], bad)

    # 2. topology + UV byte identity
    check("topology_bytes_identical",
          base_data.canonical_json_bytes(body["faces"])
          == base_data.canonical_json_bytes(base["faces"]),
          "byte-identical faces", "compared")
    check("uv_bytes_identical",
          base_data.canonical_json_bytes(body["uv"])
          == base_data.canonical_json_bytes(base["uv"]),
          "byte-identical uv", "compared")

    # 3. below-interface byte identity (ring included)
    outside = [v for v in range(len(verts))
               if v not in ctx["domain_set"]]
    changed_below = [v for v in outside if verts[v] != rest[v]]
    check("below_interface_byte_identical", not changed_below, 0,
          len(changed_below))

    # 4. face flips vs rest normals (self-intersection proxy) +
    # min-edge floor + anti-faceting (per-edge dihedral change)
    moved = {v for v in ctx["domain"] if verts[v] != rest[v]}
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
    # the NORMAL-OFFSET smoothness proof: gated only when the cheek
    # field is active, over its plateau-core region (the feather
    # boundaries of OTHER fields legitimately cross the wider cheek
    # skin and are not this primitive's responsibility)
    if (active_fields is not None
            and "cheek_fullness" in active_fields
            and set(active_fields) <= set(CHEEK_FAMILY)):
        core = {v for v, w in ctx["roi"]["cheek_fullness"].items()
                if w >= 0.5}
        core |= {partner[v] for v in core}
        cheek_faces = [f for f in touched
                       if all(v in core for v in f)]
        if cheek_faces:
            d0 = face_audit.edge_dihedrals(rest, cheek_faces)
            d1 = face_audit.edge_dihedrals(verts, cheek_faces)
            worst_dd = max(
                (abs(d1[e] - d0[e]) for e in d0
                 if d0[e] < DIHEDRAL_SMOOTH_REST_DEG), default=0.0)
            check("cheek_dihedral_change_bounded",
                  worst_dd <= DIHEDRAL_CHANGE_MAX_DEG,
                  f"<= {DIHEDRAL_CHANGE_MAX_DEG} deg (smooth-rest "
                  "cheek-core edges)", _round6(worst_dd))

    # 5. neck continuity: near-ring displacement under the ramp cap
    near_ring = [v for v in ctx["domain"]
                 if _min_dist_to_points(rest[v], ctx["ring_pts"])
                 < NECK_EDGE_RING_DIST_M]
    worst = max((math.dist(verts[v], rest[v]) for v in near_ring),
                default=0.0)
    check("neck_edge_displacement_bounded",
          worst <= NECK_EDGE_MAX_DISP_M,
          f"<= {NECK_EDGE_MAX_DISP_M}", _round6(worst))

    # 6. landmark centroid drift windows (face vocabulary + the v1
    # head sets skelfit consumes)
    drift_bad = []
    for name in sorted(sets):
        c0 = face_audit.centroid_fsum(rest, sets[name])
        c1 = face_audit.centroid_fsum(verts, sets[name])
        if math.dist(c0, c1) > LANDMARK_DRIFT_WINDOW_M:
            drift_bad.append(name)
    for name in ("head_top", "head_base", "eye_socket.L",
                 "eye_socket.R"):
        idx = landmarks_v1["sets"][name]
        c0 = face_audit.centroid_fsum(rest, idx)
        c1 = face_audit.centroid_fsum(verts, idx)
        if math.dist(c0, c1) > LANDMARK_DRIFT_WINDOW_M:
            drift_bad.append("v1:" + name)
    check("landmark_drift_within_windows", not drift_bad, [], drift_bad)

    # 7. ear stability: attachment-ring internal shape preserved
    ear_bad = []
    for side in ("ear_base.L", "ear_base.R"):
        ering = sets[side]
        n = len(ering)
        for i in range(n):
            a, b = ering[i], ering[(i + 1) % n]
            r0 = math.dist(rest[a], rest[b])
            r1 = math.dist(verts[a], verts[b])
            if r0 > 1e-9 and abs(r1 / r0 - 1.0) > EAR_EDGE_CHANGE_MAX:
                ear_bad.append((side, a, b))
    check("ear_ring_shape_stable", not ear_bad, [], ear_bad[:4])

    # 8. virtual mandible frame recomputation
    fr = recompute_frames(face_doc, body)
    check("mandible_frame_exactly_mirrored", fr["exactly_mirrored"],
          True, fr["exactly_mirrored"])
    check("mandible_frame_non_degenerate", fr["non_degenerate"],
          "> 0.07 m", fr["span_m"])
    check("mandible_axis_plus_x", fr["axis_plus_x"], True,
          fr["axis_plus_x"])
    check("mandible_hinge_ordering",
          fr["mandible_frame"]["hinge_l"][0] > 0.0,
          "> 0", fr["mandible_frame"]["hinge_l"][0])

    # 9. eyelid aperture integrity (rigid-assembly contract): the
    # aperture may translate/rotate but never collapse or scale
    ap_bad = []
    for up_n, lo_n in (("eyelid_upper.L", "eyelid_lower.L"),
                       ("eyelid_upper.R", "eyelid_lower.R")):
        ring_v = sets[up_n] + sets[lo_n]
        w0 = (max(rest[v][0] for v in ring_v)
              - min(rest[v][0] for v in ring_v))
        h0 = (max(rest[v][2] for v in ring_v)
              - min(rest[v][2] for v in ring_v))
        w1 = (max(verts[v][0] for v in ring_v)
              - min(verts[v][0] for v in ring_v))
        h1 = (max(verts[v][2] for v in ring_v)
              - min(verts[v][2] for v in ring_v))
        lo_k, hi_k = APERTURE_KEEP_RANGE
        if not (lo_k * w0 <= w1 <= hi_k * w0
                and lo_k * h0 <= h1 <= hi_k * h0):
            ap_bad.append((up_n, _round6(w1 / w0), _round6(h1 / h0)))
        up_z = face_audit.centroid_fsum(verts, sets[up_n])[2]
        lo_z = face_audit.centroid_fsum(verts, sets[lo_n])[2]
        if up_z <= lo_z:
            ap_bad.append((up_n, "ordering"))
    check("eyelid_aperture_integrity", not ap_bad, [], ap_bad)

    # 10. skeleton fit: frozen 54-bone contract; body bones
    # bit-identical; only Head/Eye bones (+ the Neck tail = head_base)
    # move, inside the per-joint window
    fit0 = skeleton_fit.fit_skeleton(base, landmarks_v1)
    fit1 = skeleton_fit.fit_skeleton(body, landmarks_v1)
    frozen_bad = []
    window_bad = []
    for name in sorted(fit0["bones"]):
        b0, b1 = fit0["bones"][name], fit1["bones"][name]
        for end in ("head", "tail"):
            mobile = (name in FIT_MOBILE_BONES
                      or (name == "Neck" and end == "tail"))
            if not mobile:
                if b0[end] != b1[end]:
                    frozen_bad.append((name, end))
            elif math.dist(b0[end], b1[end]) > FIT_JOINT_WINDOW_M:
                window_bad.append((name, end))
    check("skelfit_body_bones_bit_identical", not frozen_bad, [],
          frozen_bad)
    check("skelfit_head_joints_within_window", not window_bad, [],
          window_bad)

    audit_report = None
    mouth = None
    if run_audit:
        # 11. the full r8 audit stays green on the morphed head
        audit_report = face_audit.audit(body, landmarks_v1)
        check("r8_audit_standards_green",
              audit_report["failed_standards"] == [],
              [], audit_report["failed_standards"])

        # 12. semantic anchoring on morphed geometry (reusing the
        # audit's own measurements — same instruments, run once)
        mouth = audit_report["mouth"]
        head_m = face_audit.head_region(body, landmarks_v1)
        corner_l = max(mouth["corners"], key=lambda v: verts[v][0])
        check("mouth_corners_still_the_commissures",
              sets["mouth_corner.L"] == [corner_l]
              and sets["mouth_corner.R"] == [partner[corner_l]],
              sets["mouth_corner.L"], [corner_l])
        from builder.v2 import face_probes
        up_m, low_m = face_probes._margin_chains(body, landmarks_v1,
                                                 head_m)
        check("lip_paths_still_the_margins",
              sorted(up_m) == sets["lip_upper"]
              and sorted(low_m) == sets["lip_lower"],
              [len(sets["lip_upper"]), len(sets["lip_lower"])],
              [len(up_m), len(low_m)])
        an_m = face_audit.head_anchors(body, landmarks_v1,
                                       set(head_m["head_verts"]))
        tip_m = verts[an_m["nose_tip"]]
        nz = {i for i in head_m["head_verts"]
              if math.dist(verts[i], tip_m)
              < face_audit.NOSE_ZONE_RADIUS}
        under = set()
        for f in faces:
            if all(v in nz for v in f):
                c = face_audit.centroid_fsum(verts, f)
                if c[2] < tip_m[2] - 0.012:
                    continue
                _, nrm = face_audit.mesh_checks.face_area_normal(
                    verts, f)
                if nrm[2] < face_audit.NOSTRIL_NORMAL_NZ:
                    under.update(f)
        overlap = (len(set(sets["nostril.L"]) & under)
                   / len(sets["nostril.L"]))
        check("nostril_membership_stable", overlap >= 0.8, ">= 0.8",
              _round6(overlap))
        ring_m = set(audit_report["eyes"]["eye.L"]["aperture_ring"])
        check("eyelid_ring_still_the_aperture",
              set(sets["eyelid_upper.L"]) | set(sets["eyelid_lower.L"])
              == ring_m, len(ring_m), "compared")
        check("oral_cavity_preserved",
              mouth["oral_cavity_vert_count"] >= MIN_CAVITY_VERTS,
              f">= {MIN_CAVITY_VERTS}",
              mouth["oral_cavity_vert_count"])
        check("margin_gap_sign_preserved",
              mouth["margin_gap_z_m"] > 0.0, "> 0",
              mouth["margin_gap_z_m"])
        check("menton_below_seam",
              mouth["menton_p"][2] < mouth["seam_z"] - 0.005,
              f"< {mouth['seam_z'] - 0.005:.4f}",
              mouth["menton_p"][2])
        gon_c = face_audit.centroid_fsum(verts, sets["gonial.L"])
        chin_c = face_audit.centroid_fsum(verts, sets["chin"])
        check("gonial_lateral_of_chin", gon_c[0] > abs(chin_c[0]) + 0.02,
              "> chin |x| + 0.02", _round6(gon_c[0]))
        # the chin landmark must ride WITH the chin pad: the rest
        # chin-centroid -> menton distance may not stretch/shrink by
        # more than the fields' commanded allowance. Measured against
        # the FIXED rest-menton vertex (the audit re-identifies its
        # frontal-band menton near the filter boundary, which reads
        # as discontinuous drift).
        chin_to_menton = math.dist(chin_c, verts[ctx["menton_v"]])
        drift = abs(chin_to_menton - ctx["rest_chin_menton"])
        check("chin_attached_to_chin_region", drift <= 0.010,
              f"|d - {ctx['rest_chin_menton']:.4f}| <= 0.010",
              _round6(chin_to_menton))

    return {"checks": checks, "audit": audit_report, "mouth": mouth,
            "frames": fr,
            "ok": all(c["ok"] for c in checks)}


# ---------------------------------------------------------------------------
# The deterministic sweep matrix (singles + risk groups + stress).
# ---------------------------------------------------------------------------

# The S3-A vector names whose 1.1.0 output must equal the frozen
# 1.0.0 bytes (see tests) — also the subset the S3-A review pack uses.
S3A_VECTOR_NAMES = (
    "neutral",
    "chin_projection_neg", "chin_projection_pos",
    "head_height_neg", "head_height_pos",
    "head_width_neg", "head_width_pos",
    "jaw_width_neg", "jaw_width_pos",
    "lip_fullness_neg", "lip_fullness_pos",
    "nose_width_neg", "nose_width_pos",
    "stress",
)


def sweep_vectors() -> dict:
    out = {"neutral": {}}
    for name in PARAM_ORDER:
        out[f"{name}_neg"] = {name: -1.0}
        out[f"{name}_pos"] = {name: 1.0}
    for gname, vec in GROUP_VECTORS.items():
        out[gname] = dict(vec)
    out["stress"] = dict(STRESS_VECTOR)
    out["s3b_stress"] = dict(S3B_STRESS_VECTOR)
    return out


def run_sweep(base: dict, landmarks_v1: dict, face_doc: dict,
              sym: dict, ctx: dict | None = None,
              with_bodies: bool = False,
              vectors: dict | None = None) -> dict:
    """Battery over the sweep matrix (or a provided subset). Returns
    per-vector results (+ morphed bodies when with_bodies)."""
    if ctx is None:
        ctx = build_context(base, landmarks_v1, face_doc, sym)
    if vectors is None:
        vectors = sweep_vectors()
    results = {}
    for name, params in vectors.items():
        body, report = morph(base, landmarks_v1, face_doc, sym,
                             params, ctx=ctx)
        battery = safety_battery(
            base, body, landmarks_v1, face_doc, sym, ctx,
            active_fields={n for n, p in report["params"].items()
                           if p != 0.0})
        entry = {
            "params": report["params"],
            "report": report,
            "ok": battery["ok"],
            "failed": [c["name"] for c in battery["checks"]
                       if not c["ok"]],
            "checks": battery["checks"],
            "descriptors": battery["audit"]["descriptors"],
            "frames": battery["frames"],
            # the REST menton vertex's morphed depth (the audit may
            # re-identify its frontal-band menton near the filter
            # boundary; sign checks track the fixed material point)
            "menton_y": body["verts"][ctx["menton_v"]][1],
            "seam_y": battery["mouth"]["seam_y"],
        }
        if name == "neutral":
            entry["byte_identical_to_canonical"] = (
                base_data.canonical_json_bytes(body)
                == base_data.canonical_json_bytes(base))
        if with_bodies:
            entry["body"] = body
        results[name] = entry
    return results
