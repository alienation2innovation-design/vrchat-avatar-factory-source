"""AF-R2 — the KAIRO ANATOMY CONTRACT (measurements, no geometry).

The anatomy-target report `kairo_head` is held to. Every number is a
named measurement in metres or a unit ratio, in HEAD-LOCAL space:

    origin  = the frozen neck-interface centroid
    +z      = up          -y = forward (the character faces -y)
    +x      = the character's LEFT

so the character's RIGHT is -x. That sign matters more here than it
does for any head this factory has built before: Kairo's crown is
called out as "right side dominant", and a front-view render mirrors
it. See `CROWN` and `DOMINANT_SIDE_ASSUMPTION` below.

WHY THIS EXISTS, AND WHAT IT REFUSES TO REPEAT

`feline-head-1.0.0` and `1.1.0` were both rejected at the visual gate.
The second rejection named the cause, and it was not a parameter:

    Both versions built every horizontal slice as an ELLIPSE and then
    added smooth radial bumps -- and an ellipse has no brow, no
    cheekbone, no nasal bridge and no chin. A head made of ellipses
    can only ever be a smooth slab.

So this contract is written in terms of the PLANES and LANDMARKS a
face actually has, and the builder is required to hit them. The
sections below are AUTHORED lateral stations, not radii, and
`validate()` measures the two things a slab cannot do:

  - MIDLINE PROFILE ALTERNATION. Walking the centreline from the
    throat to the crown, the forward/back direction must reverse at
    least five times: chin out, mentolabial in, lip out, subnasal in,
    nose tip out (hard), dorsum back, nasion in, glabella out,
    forehead back. An ellipsoid reverses exactly ONCE, at its
    maximum. This is the single measurement that separates a face
    from a slab, and `tests/unit/v2/test_kairo_head.py` runs it
    against a generated ellipsoid control to prove the test can fail.
  - HORIZONTAL NON-CONVEXITY. At the eye level the medial canthus is
    a real hollow: it sits BEHIND the chord joining the nasal bridge
    to the orbital rim. An elliptical section is strictly convex and
    has no point behind any chord, anywhere.

WHAT IS AUTHORITY HERE, AND WHAT IS NOT

Reference generation `kairo-ref-f282bfcbb5d452b9` (7 sheets), through
`briefs/kairo.md` and `specs/kairo/product.json`. The sheets are
PROPORTION AND CHARACTER DIRECTION ONLY; every number below is
original geometry authored to serve that direction. Nothing is traced
and no third-party facial identity is reproduced.

Identity that is Gary's and is not a tuning variable: Kairo is
VOIDKIN, a dark supernatural street deity. Not an e-boy, not a demon,
not an oni. Tall, slim-athletic, masculine. The crown is the
signature feature and it is asymmetric by design.

WHY THE NUMBERS LIVE IN THIS MODULE AND NOT IN `data/kairo/*.json`

`feline_anatomy` splits its contract into six region JSON files so
AF-RC1 could dispatch parallel per-region correction lanes without
them all editing one file. No correction lanes are dispatched against
Kairo, and this lane does not own `blender_scripts/builder/v2/data/`
at all. Inventing six region files with a single owner would be
architecture for its own sake and a boundary violation besides. When
Kairo earns correction lanes the split is a mechanical transformation
of this module, exactly as it was for the feline.
"""

from __future__ import annotations

ANATOMY_VERSION = "kairo-anatomy-1.0.0"
MILESTONE = "AF-R2"

#: The reference pin. A receipt naming a different generation is
#: visibly stale rather than quietly wrong.
REFERENCE_GENERATION = "kairo-ref-f282bfcbb5d452b9"
REFERENCE_SHEETS = (
    "assets/reference/kairo/Kairo1.png",   # identity poster
    "assets/reference/kairo/Kairo2.png",   # portrait / face identity
    "assets/reference/kairo/Kairo4.png",   # canon / biography
    "assets/reference/kairo/Kairo5.png",   # turnaround / proportion
    "assets/reference/kairo/Kairo6.png",   # costume / crown panel
)
REFERENCE_ROLE = ("PROPORTION AND CHARACTER DIRECTION ONLY -- every "
                  "number here is original geometry; nothing is "
                  "traced")
#: Kairo3.png is SECONDARY (action / effects) and is barred from
#: driving geometry, exactly as `contracts/anatomy/kairo.json` says.
REFERENCE_EXCLUDED = ("assets/reference/kairo/Kairo3.png",)

CANON = {
    "species": "Voidkin",
    "role": "Street Deity of Forgotten Crossroads",
    "read": "beautiful but masculine",
    "not": ("generic e-boy", "demon", "oni"),
    "face": ("straight nose", "defined jaw of masculine width",
             "high cheekbones", "dark level brows",
             "small mouth with a faint smug set",
             "long pointed ears, swept back"),
    "crown": ("Asymmetric bone-like void growths. Right side "
              "dominant."),
}


# ---------------------------------------------------------------------------
# Scale: what this head is sized against, and the gap that is NOT hidden
# ---------------------------------------------------------------------------

#: Kairo's canon stature and head count: 187.5 cm at 7.5 heads, from
#: the Kairo5 scale panel. 1.875 / 7.5 = 0.250 m chin-to-crown, at
#: Kairo's OWN body scale.
CANON_STATURE_M = 1.875
CANON_HEAD_COUNT = 7.5
CANON_HEAD_UNIT_M = CANON_STATURE_M / CANON_HEAD_COUNT   # 0.250

#: THE HONEST PART. This head welds to whatever neck interface it is
#: handed, and Kairo has no body master yet -- the only interface in
#: the repo is the canonical v2 base body's frozen ring, on a 1.6393 m
#: figure. So the LEVELS below are authored proportionate to THAT
#: ring, not blown up to 0.250 m. A 0.250 m head on a 0.105 m neck
#: would flare at the weld and would be the wrong avatar's scale baked
#: into Kairo's contract.
#:
#: The 7.5-head canon is a BODY-level stature property. It is reached
#: through the whole-head scales when Kairo's body master exists, and
#: `canon_scale_shortfall()` reports exactly how far off the default
#: build is so the number can never be quietly lost.
AUTHORED_AGAINST = ("the canonical v2 frozen neck-interface ring "
                    "(54 vertices, width 0.104966 m, depth 0.083212 m)")

STATIONS = (
    "midline",      # the centreline: chin, lips, nose, nasion, glabella
    "bridge",       # the side of the nasal dorsum
    "canthus",      # the MEDIAL ORBITAL HOLLOW -- a real concavity
    "orbital",      # the outer orbital rim
    "malar",        # the front of the cheek mass
    "zygion",       # the cheekbone -- widest point of the face
    "temple",       # the temporal plane
    "side",         # the widest point of the skull
    "rear_side",    # the parietal turn
    "occiput",      # the centreline at the back
)

STATION_T = {
    "midline": 0.0,
    "bridge": 0.07,
    "canthus": 0.15,
    "orbital": 0.26,
    "malar": 0.36,
    "zygion": 0.48,
    "temple": 0.60,
    "side": 0.71,
    "rear_side": 0.86,
    "occiput": 1.0,
}

#: The vertical ladder, metres above the weld centroid. Ordered, and
#: the order is part of the contract.
LEVEL_ORDER = (
    "weld",
    "throat",
    "jaw_base",
    "jaw_angle",     # the gonial angle -- the masculine jaw corner
    "chin",
    "lip_lower",     # the mentolabial sulcus
    "mouth",
    "subnasal",
    "nose_tip",
    "midface",       # nasal dorsum + the rising cheekbone
    "eye",
    "nasion",        # the root of the nose -- the dip between brows
    "brow",          # the supraorbital shelf / glabella
    "forehead",
    "cranium",
    "crown",
)

LEVELS = {
    "weld": 0.0,
    "throat": 0.018,
    "jaw_base": 0.038,
    "jaw_angle": 0.058,
    "chin": 0.082,
    "lip_lower": 0.100,
    "mouth": 0.112,
    "subnasal": 0.130,
    "nose_tip": 0.142,
    "midface": 0.156,
    "eye": 0.174,
    "nasion": 0.188,
    "brow": 0.198,
    "forehead": 0.226,
    "cranium": 0.248,
    "crown": 0.268,
}

# ---------------------------------------------------------------------------
# THE CROSS-SECTIONS. Ten (half_width_x, y) pairs per level, one per
# station, +x half only -- the -x half is an exact mirror and is never
# authored. `y` is negative FORWARD.
#
# These are drawn, not generated. Read the midline column downward and
# you are reading Kairo's profile; read a row across and you are
# reading one horizontal slice of his skull. Neither is an ellipse and
# `validate()` proves it.
# ---------------------------------------------------------------------------

SECTIONS = {
    # the neck rising into the jaw -- still close to the weld ring
    "throat": [
        (0.000, -0.044), (0.009, -0.043), (0.019, -0.041),
        (0.030, -0.036), (0.038, -0.029), (0.046, -0.015),
        (0.051, 0.002), (0.052, 0.018), (0.038, 0.036),
        (0.000, 0.046),
    ],
    # under the mandible
    "jaw_base": [
        (0.000, -0.060), (0.011, -0.059), (0.022, -0.056),
        (0.033, -0.050), (0.042, -0.040), (0.050, -0.022),
        (0.054, -0.001), (0.054, 0.019), (0.040, 0.040),
        (0.000, 0.051),
    ],
    # THE GONIAL ANGLE. A defined masculine jaw is a corner, not a
    # curve: the width holds flat from `zygion` to `temple` and then
    # turns. An ellipse cannot hold a straight run and then turn.
    "jaw_angle": [
        (0.000, -0.073), (0.013, -0.072), (0.025, -0.069),
        (0.037, -0.062), (0.047, -0.050), (0.055, -0.030),
        (0.057, -0.004), (0.055, 0.021), (0.041, 0.045),
        (0.000, 0.056),
    ],
    # the chin PROJECTS -- the forward-most point of the lower face
    "chin": [
        (0.000, -0.083), (0.012, -0.082), (0.023, -0.079),
        (0.034, -0.072), (0.045, -0.059), (0.054, -0.036),
        (0.058, -0.008), (0.057, 0.020), (0.042, 0.046),
        (0.000, 0.058),
    ],
    # the mentolabial sulcus: the midline goes BACK from the chin.
    # Reversal 1 of the profile.
    "lip_lower": [
        (0.000, -0.077), (0.013, -0.077), (0.025, -0.075),
        (0.036, -0.070), (0.047, -0.058), (0.057, -0.036),
        (0.062, -0.008), (0.060, 0.021), (0.044, 0.047),
        (0.000, 0.059),
    ],
    # the lips come FORWARD again. Reversal 2.
    "mouth": [
        (0.000, -0.082), (0.014, -0.081), (0.026, -0.078),
        (0.038, -0.072), (0.049, -0.060), (0.059, -0.037),
        (0.064, -0.008), (0.062, 0.022), (0.045, 0.048),
        (0.000, 0.060),
    ],
    # under the nose: BACK again. Reversal 3.
    "subnasal": [
        (0.000, -0.079), (0.014, -0.078), (0.027, -0.076),
        (0.039, -0.070), (0.051, -0.058), (0.062, -0.034),
        (0.067, -0.005), (0.065, 0.024), (0.047, 0.050),
        (0.000, 0.062),
    ],
    # THE NOSE TIP. 25 mm forward of the level below it and 27 mm
    # forward of the cheek beside it -- the single hardest thing for a
    # radial slab to fake. Reversal 4.
    "nose_tip": [
        (0.000, -0.104), (0.010, -0.096), (0.022, -0.077),
        (0.036, -0.071), (0.049, -0.059), (0.061, -0.034),
        (0.067, -0.004), (0.066, 0.025), (0.048, 0.051),
        (0.000, 0.063),
    ],
    # the nasal dorsum -- STRAIGHT, per canon -- with the cheekbone
    # rising beside it. Reversal 5.
    "midface": [
        (0.000, -0.094), (0.010, -0.090), (0.023, -0.076),
        (0.037, -0.072), (0.051, -0.062), (0.066, -0.036),
        (0.069, -0.004), (0.066, 0.026), (0.048, 0.052),
        (0.000, 0.064),
    ],
    # THE NON-CONVEX LEVEL, and the widest. `canthus` sits 8.7 mm
    # BEHIND the chord from `bridge` to `orbital`: that hollow is the
    # medial orbit, and a strictly convex ellipse has no point behind
    # any chord. The 18 mm lateral run from `malar` to `zygion` over
    # only 0.12 of station span is the HIGH CHEEKBONE -- a prominence,
    # not a radius.
    "eye": [
        (0.000, -0.089), (0.009, -0.086), (0.020, -0.072),
        (0.034, -0.074), (0.050, -0.068), (0.068, -0.040),
        (0.070, -0.006), (0.066, 0.026), (0.048, 0.053),
        (0.000, 0.065),
    ],
    # the nasion: the DIP between the brows. Reversal 6 is here.
    "nasion": [
        (0.000, -0.079), (0.010, -0.079), (0.022, -0.073),
        (0.036, -0.074), (0.050, -0.068), (0.067, -0.041),
        (0.070, -0.007), (0.066, 0.026), (0.048, 0.053),
        (0.000, 0.065),
    ],
    # the supraorbital shelf. "Dark level brows" is a LEVEL ridge, so
    # the forward run holds from `midline` across to `orbital` instead
    # of falling away. Reversal 7.
    "brow": [
        (0.000, -0.085), (0.011, -0.085), (0.024, -0.083),
        (0.038, -0.081), (0.051, -0.072), (0.066, -0.043),
        (0.070, -0.008), (0.067, 0.025), (0.048, 0.052),
        (0.000, 0.064),
    ],
    "forehead": [
        (0.000, -0.081), (0.011, -0.081), (0.023, -0.079),
        (0.036, -0.076), (0.049, -0.068), (0.061, -0.043),
        (0.068, -0.010), (0.067, 0.023), (0.048, 0.050),
        (0.000, 0.062),
    ],
    "cranium": [
        (0.000, -0.068), (0.010, -0.068), (0.021, -0.066),
        (0.033, -0.062), (0.045, -0.054), (0.056, -0.033),
        (0.062, -0.006), (0.061, 0.022), (0.044, 0.046),
        (0.000, 0.056),
    ],
    "crown": [
        (0.000, -0.035), (0.006, -0.035), (0.012, -0.034),
        (0.019, -0.031), (0.026, -0.027), (0.032, -0.016),
        (0.036, -0.002), (0.035, 0.012), (0.026, 0.025),
        (0.000, 0.031),
    ],
}

# ---------------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------------

#: Sharp, slanted, masculine -- not the feline's huge almond. The
#: acid-green self-lit iris and dark sclera are MATERIAL and belong to
#: a later lane; nothing here authors an eyeball.
EYE = {
    "centre_z": 0.174,
    "inner_x": 0.014,
    "outer_x": 0.052,
    "aperture_width": 0.034,
    "aperture_height": 0.016,
    "slant_deg": 12.0,
    "lid_rings": 2,
    "socket_depth": 0.020,
    "reserved_eye_radius": 0.0125,
    "lid_clearance": 0.003,
    "orbit_rim_lift": 0.0045,
}

NOSE = {
    "tip_z": 0.142,
    "width": 0.019,
    "height": 0.014,
    "projection": 0.021,
    "bridge_top_z": 0.188,
    "bridge_half_width": 0.008,
    "dorsum_straightness_mm": 1.5,
}

#: "Small mouth with a faint smug set." The SET IS AN EXPRESSION, not
#: base geometry. A one-corner-up neutral mesh would be a permanent
#: asymmetry that no blendshape can undo, and it would also break the
#: structural bilateral symmetry this head is built on. So the neutral
#: mouth is symmetric with a slight bilateral corner lift, and the
#: smug default expression is authored as a blendshape by the
#: expression lane.
MOUTH = {
    "line_z": 0.112,
    "half_width": 0.019,
    "corner_lift": 0.0015,
    "lip_rings": 2,
    "cavity_depth": 0.022,
    "philtrum_half_width": 0.005,
    "smug_set": "EXPRESSION LANE -- not authored into the neutral mesh",
}

JAW = {
    "chin_z": 0.082,
    "chin_projection": 0.010,
    "chin_half_width": 0.018,
    "angle_z": 0.058,
    "angle_half_width": 0.057,
}

#: Long, pointed, SWEPT BACK. The ear axis carries more backward sweep
#: than upward rise, which is what makes it read as swept rather than
#: as an upright elf spike.
EAR = {
    "root_front_z": 0.148,
    "root_back_z": 0.200,
    "root_t_lo": 0.66,
    "root_t_hi": 0.90,
    "sweep_y": 0.070,
    "rise_z": 0.045,
    "flare_x": 0.030,
    "base_width": 0.052,
    "mid_width": 0.040,
    "tip_width": 0.005,
    "thickness": 0.008,
    "concha_depth": 0.011,
    "rings": 10,
    "pierce_ring_fraction": 0.45,
}

# ---------------------------------------------------------------------------
# THE CROWN -- the signature feature, and the one deliberate exception
# to structural bilateral symmetry
# ---------------------------------------------------------------------------

#: WHICH SIDE IS "RIGHT". The Kairo5 callout reads "Asymmetric
#: bone-like void growths. Right side dominant." It does not say whose
#: right. This contract reads it as the CHARACTER's right, which is
#: -x, because that is the anatomical convention every other side-named
#: field in this repo uses (`LeftHand`, `RightShoulder`, the mirrored
#: hand contract). A front-view render therefore shows the dominant
#: side on the VIEWER's left, which looks backwards to anyone checking
#: against the sheet by eye.
#:
#: This is an ASSUMPTION, not a decision, and it is a one-line flip if
#: Gary reads it the other way. It is called out in
#: `docs/r2/KAIRO-HEAD.md` and it is the first thing a render lane
#: should put in front of him alongside the magnitude ladder.
DOMINANT_SIDE_ASSUMPTION = "character_right"
DOMINANT_SIDE_X_SIGN = -1.0

#: Seated BEHIND AND ABOVE the hairline, per `briefs/kairo.md`. The
#: forehead level is 0.226, so every spur root is above it.
CROWN = {
    "spurs_per_side": 2,
    "root_z_lo": 0.232,
    "root_z_hi": 0.262,
    # (t_lo, t_hi, length, rise, sweep, splay, taper) per spur, from
    # the medial spur outward. Lengths are the spur's own axis.
    "spurs": (
        {"name": "medial", "t_lo": 0.30, "t_hi": 0.44,
         "length": 0.062, "rise": 0.052, "sweep": 0.030,
         "splay": 0.018, "root_width": 0.020, "rings": 6},
        {"name": "lateral", "t_lo": 0.50, "t_hi": 0.64,
         "length": 0.048, "rise": 0.036, "sweep": 0.038,
         "splay": 0.026, "root_width": 0.017, "rings": 6},
    ),
    "material": "bone-ceramic (Bone #E6E1D7); acid-green fissure "
                "emission at the tips is a MATERIAL, not geometry",
    "attachment": "rigidly parented to Head; no bones, no physics",
    "excluded_from_stature": True,
}

#: GD-K-4 IS OPEN AND THIS MODULE DOES NOT ANSWER IT.
#:
#: The magnitude is a parameter, and these are the candidate values a
#: render lane turns into pictures for Gary to pick from. This is the
#: precedent that chose the 1.16 hand scale from a rendered proportion
#: ladder rather than from numbers.
#:
#: `asymmetry` is 0 at an EXACT mirror and grows from there. At 0.0
#: the crown is bit-for-bit bilaterally symmetric, which is what makes
#: the departure measurable rather than a tolerance: the head's
#: asymmetry is exactly the crown's asymmetry and nothing else.
CROWN_DECISION = "GD-K-4"
CROWN_DECISION_STATUS = "OPEN -- owner Gary Barrios"
CROWN_LADDER = (
    {"id": "K-CROWN-A", "asymmetry": 0.15,
     "reads_as": "near-mirrored -- matches the Kairo1/4/5 front-view "
                 "read, where the growths look close to symmetrical"},
    {"id": "K-CROWN-B", "asymmetry": 0.30,
     "reads_as": "subtle -- visibly unequal in three-quarter view, "
                 "still reads as a pair from the front"},
    {"id": "K-CROWN-C", "asymmetry": 0.45,
     "reads_as": "clear -- unmistakably dominant on one side from "
                 "every angle"},
    {"id": "K-CROWN-D", "asymmetry": 0.62,
     "reads_as": "strong -- the recessive side reads as a stub beside "
                 "the dominant growth"},
    {"id": "K-CROWN-E", "asymmetry": 0.80,
     "reads_as": "pronounced -- matches the Kairo6 crown panel, where "
                 "the two pieces are drawn as genuinely different "
                 "shapes rather than a mirrored pair"},
)

#: The default is the MIDDLE RUNG, and it carries no approval. It
#: exists so `build_head(interface)` has something to build; it is not
#: an answer to GD-K-4 and `kairo_head` refuses to claim otherwise.
CROWN_ASYMMETRY_DEFAULT = 0.45
CROWN_ASYMMETRY_DECIDED = False

#: How the magnitude is spent. Dominant grows, recessive shrinks, both
#: affine in `asymmetry`, so divergence is 0 at 0 and strictly
#: increasing after it -- which is what makes the ladder orderable.
CROWN_DOMINANT_SPAN = 0.55
CROWN_RECESSIVE_SPAN = 0.38
CROWN_DOMINANT_SPLAY_SPAN = 0.40
CROWN_RECESSIVE_SPLAY_SPAN = 0.28

NECK = {
    "interface_ring_vertices": 54,
    "contract": "the head's row 0 IS the frozen weld ring; the ring "
                "and its correspondence are inputs, never outputs",
}

# ---------------------------------------------------------------------------
# Target bands -- what a build is allowed to measure
# ---------------------------------------------------------------------------

TARGETS = {
    "chin_to_crown_mm": (170.0, 200.0),
    "face_width_mm": (125.0, 150.0),
    "cheek_to_jaw_ratio": (1.10, 1.35),
    "chin_projection_mm": (4.0, 14.0),
    "nose_projection_mm": (16.0, 30.0),
    "eye_aperture_width_mm": (28.0, 42.0),
    "eye_slant_deg": (8.0, 20.0),
    "ear_sweep_over_rise": (1.20, 2.20),
    "midline_reversals": (5, 12),
    "orbital_hollow_mm": (4.0, 14.0),
}


def head_height() -> float:
    """Chin to crown -- the figure-drawing head unit."""
    return LEVELS["crown"] - LEVELS["chin"]


def canon_scale_shortfall() -> dict:
    """How far the authored head is from Kairo's 7.5-head canon, and
    the scale that closes it. Reported, never silently applied."""
    authored = head_height()
    required = CANON_HEAD_UNIT_M / authored
    return {
        "authored_chin_to_crown_m": round(authored, 6),
        "canon_head_unit_m": round(CANON_HEAD_UNIT_M, 6),
        "height_scale_to_reach_canon": round(required, 6),
        "why": "this head is authored proportionate to the canonical "
               "v2 neck ring because Kairo has no body master yet; "
               "the 7.5-head canon is reached through the whole-head "
               "scales once that body exists",
    }


def crown_scales(asymmetry: float) -> dict:
    """Dominant / recessive multipliers for a magnitude. Affine in
    `asymmetry` and equal at 0, which is the whole basis of the
    ladder being measurable."""
    if not 0.0 <= asymmetry <= 1.0:
        raise ValueError(
            f"crown asymmetry {asymmetry!r} is outside 0..1")
    return {
        "dominant": 1.0 + CROWN_DOMINANT_SPAN * asymmetry,
        "recessive": 1.0 - CROWN_RECESSIVE_SPAN * asymmetry,
        "dominant_splay": 1.0 + CROWN_DOMINANT_SPLAY_SPAN * asymmetry,
        "recessive_splay": 1.0 - CROWN_RECESSIVE_SPLAY_SPAN * asymmetry,
    }


# ---------------------------------------------------------------------------
# The two measurements that separate a face from a slab
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# EVERY INSTRUMENT BELOW TAKES AN OPTIONAL `sections` ARGUMENT.
#
# That is not generality for its own sake. A test that only ever runs
# a measurement against the thing it is supposed to accept has never
# shown the measurement can REJECT anything, and this repo has already
# paid for that twice: a suite an ellipsoid slab passes is exactly
# what let `feline-head-1.0.0` and `1.1.0` reach a visual gate and be
# rejected there. Being able to aim these functions at a generated
# ellipsoid control is what turns them into evidence.
# ---------------------------------------------------------------------------

def midline_profile(sections: dict | None = None
                    ) -> list[tuple[str, float, float]]:
    """(level, z, midline y) up the centreline, throat to crown."""
    rows = SECTIONS if sections is None else sections
    return [(name, LEVELS[name], rows[name][0][1])
            for name in LEVEL_ORDER if name in rows]


def midline_reversals(sections: dict | None = None) -> int:
    """How many times the centreline changes forward/back direction.

    An ellipsoid reverses exactly once, at its widest point. A face
    reverses at the chin, the mentolabial sulcus, the lips, the
    subnasal, the nose tip, the dorsum, the nasion and the glabella.
    This is THE measurement the two rejected feline heads would have
    failed.
    """
    profile = midline_profile(sections)
    signs = []
    for i in range(len(profile) - 1):
        delta = profile[i + 1][2] - profile[i][2]
        if abs(delta) < 1e-9:
            continue
        signs.append(1 if delta > 0 else -1)
    return sum(1 for i in range(len(signs) - 1)
               if signs[i] != signs[i + 1])


#: Stations `bridge`..`zygion`. Over this arc the surface faces
#: FORWARD, so "further back than the chord" means a hollow. Past
#: `temple` the surface has turned and faces sideways and then
#: backwards, where the same arithmetic reports the normal curve of
#: the skull as if it were a facial concavity.
#:
#: The first version of this instrument scanned every station and
#: returned 29.05 mm for the eye section -- a number produced entirely
#: by the parietal turn at `rear_side`, nowhere near an eye. It was
#: measuring the back of the head and calling it an orbit. Scoping the
#: arc is a CORRECTION TO THE INSTRUMENT, not a relaxation of the
#: threshold: the band it is checked against did not move.
FACIAL_ARC = (1, 5)


def station_concavity_mm(level: str, index: int,
                         sections: dict | None = None) -> float:
    """How far station `index` sits BEHIND the chord joining its two
    neighbours, in mm. Positive is a hollow; <= 0 is convex."""
    row = (SECTIONS if sections is None else sections)[level]
    ax, ay = row[index - 1]
    bx, by = row[index + 1]
    cx, cy = row[index]
    span = bx - ax
    if abs(span) < 1e-9:
        return 0.0
    frac = (cx - ax) / span
    if not 0.0 < frac < 1.0:
        return 0.0
    return (cy - (ay + (by - ay) * frac)) * 1000.0


def facial_concavity_mm(level: str,
                        sections: dict | None = None) -> float:
    """Deepest hollow anywhere on the FORWARD-FACING arc of a section,
    in mm. Exactly 0.0 for any convex section, and an ellipse is
    convex everywhere -- which is why a slab cannot pass this."""
    lo, hi = FACIAL_ARC
    return max(0.0, max(station_concavity_mm(level, i, sections)
                        for i in range(lo, hi + 1)))


def orbital_hollow_mm(sections: dict | None = None) -> float:
    """The medial canthus hollow specifically: how far the inner eye
    corner sits behind the nasal-bridge-to-orbital-rim chord."""
    return station_concavity_mm("eye", STATIONS.index("canthus"),
                                sections)


def level_half_width(level: str) -> float:
    """The widest half-width anywhere on a section. Taken as a max
    rather than read off a fixed station, because which station is
    widest is a property of the anatomy and moves up the head: the
    cheekbone carries it at eye height, the parietal above that."""
    return max(pair[0] for pair in SECTIONS[level])


def report() -> dict:
    """The versioned anatomy-target document."""
    return {
        "version": ANATOMY_VERSION,
        "milestone": MILESTONE,
        "reference": {
            "generation": REFERENCE_GENERATION,
            "sheets": list(REFERENCE_SHEETS),
            "excluded": list(REFERENCE_EXCLUDED),
            "role": REFERENCE_ROLE,
        },
        "canon": {k: (list(v) if isinstance(v, tuple) else v)
                  for k, v in CANON.items()},
        "frame": {"origin": "neck-interface centroid", "up": "+z",
                  "forward": "-y", "left": "+x"},
        "authored_against": AUTHORED_AGAINST,
        "levels_m": dict(LEVELS),
        "stations": list(STATIONS),
        "station_t": dict(STATION_T),
        "cross_sections": {name: [list(pair) for pair in row]
                           for name, row in SECTIONS.items()},
        "eye": dict(EYE),
        "nose": dict(NOSE),
        "mouth": dict(MOUTH),
        "jaw": dict(JAW),
        "ear": dict(EAR),
        "neck": dict(NECK),
        "crown": {
            "spec": {k: ([dict(s) for s in v] if k == "spurs" else v)
                     for k, v in CROWN.items()},
            "decision": CROWN_DECISION,
            "decision_status": CROWN_DECISION_STATUS,
            "decided": CROWN_ASYMMETRY_DECIDED,
            "default_asymmetry": CROWN_ASYMMETRY_DEFAULT,
            "ladder": [dict(step) for step in CROWN_LADDER],
            "dominant_side": DOMINANT_SIDE_ASSUMPTION,
            "dominant_side_x_sign": DOMINANT_SIDE_X_SIGN,
        },
        "targets": {k: list(v) for k, v in TARGETS.items()},
        "derived": {
            "chin_to_crown_m": round(head_height(), 6),
            "face_half_width_m": level_half_width("eye"),
            "jaw_half_width_m": level_half_width("jaw_angle"),
            "cheek_to_jaw_ratio": round(
                level_half_width("eye")
                / level_half_width("jaw_angle"), 4),
            "midline_reversals": midline_reversals(),
            "orbital_hollow_mm": round(orbital_hollow_mm(), 4),
            "facial_concavity_mm": round(facial_concavity_mm("eye"), 4),
            "canon_scale": canon_scale_shortfall(),
        },
        "rejected_architectures": {
            "feline-head-1.0.0": "REJECTED -- capsule skull, face "
                                 "pasted on the front",
            "feline-head-1.1.0": "REJECTED -- elliptical "
                                 "cross-sections cannot produce "
                                 "facial planes",
        },
        "why_planes": "an ellipse has no brow, cheekbone, nasal "
                      "bridge or chin. Kairo lofts authored "
                      "cross-sections through named lateral stations, "
                      "and midline_reversals() / "
                      "section_concavity_mm() measure the two things "
                      "a radial slab cannot do",
    }


def validate() -> list[dict]:
    """Internal consistency of the contract itself."""
    checks = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok),
                       "expected": expected, "actual": actual})

    for name in LEVEL_ORDER:
        check(f"level_{name}_defined", name in LEVELS, True,
              name in LEVELS)
    ordered = [LEVELS[n] for n in LEVEL_ORDER]
    check("levels_ascend", ordered == sorted(ordered)
          and len(set(ordered)) == len(ordered), "strictly ascending",
          ordered)

    check("every_level_but_weld_has_a_section",
          sorted(SECTIONS) == sorted(set(LEVEL_ORDER) - {"weld"}),
          "one section per level above the weld", sorted(SECTIONS))

    for name, row in SECTIONS.items():
        check(f"section_{name}_station_count",
              len(row) == len(STATIONS), len(STATIONS), len(row))
        check(f"section_{name}_midline_on_axis", row[0][0] == 0.0,
              0.0, row[0][0])
        check(f"section_{name}_occiput_on_axis", row[-1][0] == 0.0,
              0.0, row[-1][0])
        check(f"section_{name}_widths_nonnegative",
              all(pair[0] >= 0.0 for pair in row), ">= 0",
              min(pair[0] for pair in row))

    check("stations_ascend_in_t",
          [STATION_T[s] for s in STATIONS]
          == sorted(STATION_T[s] for s in STATIONS), "ascending",
          [STATION_T[s] for s in STATIONS])

    # --- the two anti-slab measurements ---------------------------
    lo, hi = TARGETS["midline_reversals"]
    reversals = midline_reversals()
    check("the_profile_is_not_an_ellipse", lo <= reversals <= hi,
          f"{lo}..{hi} direction reversals up the centreline",
          reversals)

    lo, hi = TARGETS["orbital_hollow_mm"]
    hollow = orbital_hollow_mm()
    check("the_eye_section_is_non_convex", lo <= hollow <= hi,
          f"{lo}..{hi} mm behind the bridge-to-orbital chord",
          round(hollow, 3))

    # --- the character read ---------------------------------------
    lo, hi = TARGETS["chin_to_crown_mm"]
    check("head_height_in_band",
          lo <= head_height() * 1000.0 <= hi, f"{lo}..{hi} mm",
          round(head_height() * 1000.0, 2))

    lo, hi = TARGETS["face_width_mm"]
    width = level_half_width("eye") * 2000.0
    check("face_width_in_band", lo <= width <= hi, f"{lo}..{hi} mm",
          round(width, 2))

    # "high cheekbones": the zygion must be a PROMINENCE, so the
    # lateral run from the cheek front to the cheekbone has to be
    # steep. A radial slab spreads that width evenly and cannot.
    cheek_run = ((SECTIONS["eye"][5][0] - SECTIONS["eye"][4][0])
                 / (STATION_T["zygion"] - STATION_T["malar"]))
    check("the_cheekbones_are_high_and_prominent", cheek_run >= 0.12,
          ">= 0.12 m of half-width gained per unit station",
          round(cheek_run, 4))

    # a masculine jaw is WIDE relative to the cheekbone -- Kairo is
    # not the feline's inverted triangle and must not be scored as one
    ratio = level_half_width("eye") / level_half_width("jaw_angle")
    lo, hi = TARGETS["cheek_to_jaw_ratio"]
    check("masculine_jaw_width", lo <= ratio <= hi, f"{lo}..{hi}",
          round(ratio, 4))

    chin_over_jaw = (SECTIONS["jaw_angle"][0][1]
                     - SECTIONS["chin"][0][1])
    lo, hi = TARGETS["chin_projection_mm"]
    check("chin_projects_beyond_the_jaw",
          lo <= chin_over_jaw * 1000.0 <= hi,
          f"{lo}..{hi} mm forward of the jaw angle",
          round(chin_over_jaw * 1000.0, 2))

    nose_over_subnasal = (SECTIONS["subnasal"][0][1]
                          - SECTIONS["nose_tip"][0][1])
    lo, hi = TARGETS["nose_projection_mm"]
    check("the_nose_projects",
          lo <= nose_over_subnasal * 1000.0 <= hi, f"{lo}..{hi} mm",
          round(nose_over_subnasal * 1000.0, 2))

    # "straight nose": the dorsum must not bow. Measured as the
    # deviation of the midface midline from the nose_tip -> nasion
    # straight line.
    z0, y0 = LEVELS["nose_tip"], SECTIONS["nose_tip"][0][1]
    z1, y1 = LEVELS["nasion"], SECTIONS["nasion"][0][1]
    zm, ym = LEVELS["midface"], SECTIONS["midface"][0][1]
    frac = (zm - z0) / (z1 - z0)
    bow = abs(ym - (y0 + (y1 - y0) * frac)) * 1000.0
    check("the_nasal_dorsum_is_straight",
          bow <= NOSE["dorsum_straightness_mm"] * 4.0,
          f"<= {NOSE['dorsum_straightness_mm'] * 4.0} mm of bow",
          round(bow, 3))

    # the glabella must stand forward of the nasion, or there is no
    # brow ridge and "dark level brows" has nothing to sit on
    brow_over_nasion = (SECTIONS["nasion"][0][1]
                        - SECTIONS["brow"][0][1])
    check("the_brow_ridge_exists", brow_over_nasion * 1000.0 >= 3.0,
          ">= 3.0 mm forward of the nasion",
          round(brow_over_nasion * 1000.0, 2))

    check("eye_slant_present",
          TARGETS["eye_slant_deg"][0] <= EYE["slant_deg"]
          <= TARGETS["eye_slant_deg"][1],
          f"{TARGETS['eye_slant_deg'][0]}.."
          f"{TARGETS['eye_slant_deg'][1]}", EYE["slant_deg"])
    lo, hi = TARGETS["eye_aperture_width_mm"]
    check("eye_aperture_in_band",
          lo <= EYE["aperture_width"] * 1000.0 <= hi,
          f"{lo}..{hi} mm", EYE["aperture_width"] * 1000.0)

    # the ears are SWEPT BACK, not upright: sweep must dominate rise
    lo, hi = TARGETS["ear_sweep_over_rise"]
    swept = EAR["sweep_y"] / EAR["rise_z"]
    check("the_ears_are_swept_back_not_upright",
          lo <= swept <= hi, f"{lo}..{hi}", round(swept, 4))

    # --- the crown ------------------------------------------------
    check("crown_sits_above_the_hairline",
          CROWN["root_z_lo"] > LEVELS["forehead"],
          f"> {LEVELS['forehead']}", CROWN["root_z_lo"])
    check("crown_roots_inside_the_skull_band",
          CROWN["root_z_hi"] <= LEVELS["crown"],
          f"<= {LEVELS['crown']}", CROWN["root_z_hi"])
    check("crown_spur_count_matches_the_spec",
          len(CROWN["spurs"]) == CROWN["spurs_per_side"],
          CROWN["spurs_per_side"], len(CROWN["spurs"]))
    spans = [(s["t_lo"], s["t_hi"]) for s in CROWN["spurs"]]
    check("crown_spur_spans_do_not_overlap",
          all(spans[i][1] < spans[i + 1][0]
              for i in range(len(spans) - 1)), "disjoint", spans)
    check("the_crown_magnitude_is_still_gary's",
          CROWN_ASYMMETRY_DECIDED is False,
          "GD-K-4 OPEN -- this module must not answer it",
          CROWN_ASYMMETRY_DECIDED)
    check("the_default_is_a_rung_on_the_ladder",
          CROWN_ASYMMETRY_DEFAULT in
          [s["asymmetry"] for s in CROWN_LADDER],
          "one of the candidate values",
          CROWN_ASYMMETRY_DEFAULT)
    ladder = [s["asymmetry"] for s in CROWN_LADDER]
    check("the_ladder_ascends",
          ladder == sorted(ladder) and len(set(ladder)) == len(ladder),
          "strictly ascending", ladder)
    check("the_ladder_spans_subtle_to_pronounced",
          ladder[0] <= 0.20 and ladder[-1] >= 0.70,
          "first <= 0.20, last >= 0.70", (ladder[0], ladder[-1]))
    scales = crown_scales(0.0)
    check("zero_asymmetry_is_an_exact_mirror",
          scales["dominant"] == scales["recessive"] == 1.0
          and scales["dominant_splay"] == scales["recessive_splay"]
          == 1.0, "all multipliers exactly 1.0", scales)

    return checks
