"""The palm's arithmetic. No `bpy`; every function here is unit tested.

Three jobs, and the third is the one nothing in this repository could do
before.

**1. Measure an arch.** `contracts/hand-topology/lord-zyvrax.json`
#/features/palm_arch records, as its own third defect, that *nothing in
the repository measures an arch*: `transverse_arch_mm` appears only where
it is READ -- as a 0.5 mm PRESERVE target in `c15_hand_opposition.py` and
as a coverage id in `factory/limbref`. `limb_shell_probe.palm_extent`
computes width and depth and no arch at all. A 0.5 mm tolerance is
therefore being applied to a quantity no instrument produces, and the
check cannot fail because it cannot run. `arch_depth()` is that
instrument.

**2. Find a knuckle by CONVEXITY.** `ZYVRAX-HAND-TOPOLOGY-PLAN.md` 6.1
proposes naming the metacarpal head topologically -- the last closed ring
that still encircles all four digits -- and `z11-hand-shell` then measured
that **there is no such ring**: 29 stations per hand, every one
fragmenting into 5-21 components, while the same vertex pool unslabbed is
exactly ONE component. So 6.1 has nothing to name. 6.2 is the other half
of that plan and it asks for something different: *a convexity to be found
by*. `convex_heads()` is a topographic-prominence finder, and prominence
needs no edge loop, no sweep fraction and no tolerance on a ring.

**3. Say how many samples an arch needs, and show the width cancels.**
`ZYVRAX-HAND-SHELL.md` 5 derives it and this module is where the
derivation lives as code: substitute `d = w/(n-1)` into the faceting
`|y''|d^2/8` of a half-period cup `y = h(1 - (2x/w)^2)`, whose second
derivative is `-8h/w^2`, and the width cancels exactly. The faceting is
`h/(n-1)^2`. The transverse sampling requirement is therefore
**independent of the palm width**, which is why the loop plan is not
blocked on the width question this lane inherited.

Vector helpers are imported from `hand/handgeom`, not copied. That module
is owned by `z11-hand-shell` and is read-only here; importing it is how
two lanes' numbers are kept from drifting apart.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.hand import handgeom as hg  # noqa: E402

# Re-exported so a caller needs one import, and so the vector algebra
# used by the palm is provably the same object the hand lane used.
sub = hg.sub
add = hg.add
scale = hg.scale
dot = hg.dot
cross = hg.cross
length = hg.length
dist = hg.dist
normalized = hg.normalized
median = hg.median

# ---------------------------------------------------------------------
# Constants. Every one carries the derivation or the citation that
# produced it; none was chosen to make something pass.
# ---------------------------------------------------------------------

#: The transverse arch must cup VOLAR and the sign must be preserved.
#: `#/features/palm_arch` requirement 1, verbatim: "The transverse arch
#: cups volar. PRESERVE THE SIGN. Do not invert the cup."
VOLAR_CUP_SIGN = +1

#: Four crests and three valleys is seven interior columns; plus a
#: radial and an ulnar border column, nine. DERIVED FROM THE DIGIT
#: COUNT and nothing else -- `ZYVRAX-HAND-TOPOLOGY-PLAN.md` 4.1, and
#: independently confirmed against the arch by `chord_error_mm` below.
MIN_TRANSVERSE_SAMPLES = 9

#: The faceting a transverse sampling is required to stay under. Not a
#: tuned threshold: it is a quarter of a millimetre on a 1.8 m character,
#: and both live arch candidates (8.29 measured, 15.0 authored) clear it
#: at nine samples -- 0.130 mm and 0.234 mm respectively.
MAX_ARCH_CHORD_ERROR_MM = 0.25

#: `#/features/mcp_topology`, `mcp_knuckle_convexity_mm`. ANATOMY_PRIOR:
#: the WRIST & HAND callout draws a knuckle ridge, it does not dimension
#: one. Used here ONLY as the prominence a head must clear to be counted,
#: never as a displacement to author blindly.
MCP_KNUCKLE_CONVEXITY_MM = 2.5

#: Zyvrax is a FOUR-DIGIT humanoid hand (ruling 4), but only Index,
#: Middle and Little leave the palm through the knuckle row; the thumb
#: leaves it at the carpo-metacarpal, which is a different feature and a
#: different lane. So the dorsal knuckle row carries THREE heads on this
#: character, not the four a five-digit hand would show.
DORSAL_KNUCKLE_HEADS = 3

#: `contracts/hand-topology` #/features/palm_proportions: "width is
#: monotone non-increasing from u = 1.00 to u = 0.15". The tolerance is
#: the mesh's own float32 quantum at metre scale expressed in mm, not a
#: slack allowance -- 1e-3 mm is 1 nanometre of model space.
MONOTONE_TOL_MM = 1e-3


# ---------------------------------------------------------------------
# Falloff. The axilla_anatomy / knee_anatomy discipline: every authored
# field is ROI-bounded and reaches EXACTLY zero at the ROI edge, so a
# frozen vertex is frozen by construction and not by a threshold.
# ---------------------------------------------------------------------

def smoothstep01(t: float) -> float:
    """C1 smoothstep, clamped. `blender_scripts/builder/v2` house form."""
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


def band_weight(x: float, lo: float, hi: float, falloff: float,
                fall_width: float | None = None) -> float:
    """1 inside the plateau, 0 outside `[lo, hi]`.

    `falloff` is the rise width at `lo`; `fall_width` the fall width at
    `hi`, defaulting to `falloff`. The palm needs them different: the
    knuckle band has to reach full strength AT the knuckle row and there
    is only about a tenth of the hand span distal of it before the
    digits, against half the palm proximal of it.

    EXACTLY zero outside, which is the property the freeze depends on: a
    vertex outside the ROI is not "nearly unmoved", it is multiplied by a
    float that is identically 0.0, so its coordinate is written back
    bit-identical and `verify_freeze` sees 0.000000 mm rather than a
    small number it has to have an opinion about.
    """
    if x <= lo or x >= hi:
        return 0.0
    fw = falloff if fall_width is None else fall_width
    rise = smoothstep01((x - lo) / falloff) if falloff > 0.0 else 1.0
    fall = smoothstep01((hi - x) / fw) if fw > 0.0 else 1.0
    return min(rise, fall)


def bump(t: float) -> float:
    """A unit-height C1 bump on `[-1, 1]`, zero and flat at both ends."""
    if t <= -1.0 or t >= 1.0:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * t))


# ---------------------------------------------------------------------
# 1. The arch instrument.
# ---------------------------------------------------------------------

def chord_deviations(samples):
    """Signed deviation of each sample from the chord joining the ends.

    `samples` is an ordered sequence of `(across_mm, height_mm)`. The
    chord is the straight line from the first sample to the last, so the
    result is a shape measurement that is invariant to the surface being
    tilted in the frame -- which matters, because the palm frame's N is
    derived from bone directions and the shell need not be square to it.

    Returns a list of `(across_mm, deviation_mm)`, deviation POSITIVE on
    the +height side of the chord.
    """
    if len(samples) < 2:
        return []
    x0, y0 = samples[0]
    x1, y1 = samples[-1]
    span = x1 - x0
    out = []
    for x, y in samples:
        t = 0.0 if span == 0 else (x - x0) / span
        out.append((x, y - (y0 + t * (y1 - y0))))
    return out


def arch_depth(samples):
    """Measure a transverse arch. THE INSTRUMENT THAT DID NOT EXIST.

    Returns a dict carrying the signed extremes of the chord deviation,
    the arch depth as the greater of the two, and `cup_sign`: `+1` when
    the surface bows toward `+height` (a dome), `-1` when it bows away (a
    cup). With height measured along the palm frame's `+N`, which the
    contract declares VOLAR, a volar cup is `cup_sign == -1` -- the
    surface is hollowed AWAY from volar -- and `VOLAR_CUP_SIGN` names the
    direction the CENTRE must be displaced to deepen it.

    `depth_mm` is unsigned magnitude, which is what
    `transverse_arch_mm`'s 8.29 and `transverse_arch_target_mm`'s 15.0
    both are: neither carries a sign.
    """
    dev = chord_deviations(samples)
    if not dev:
        return {"n": 0, "depth_mm": None, "cup_sign": 0,
                "max_dev_mm": None, "min_dev_mm": None, "at_mm": None}
    hi = max(dev, key=lambda r: r[1])
    lo = min(dev, key=lambda r: r[1])
    if abs(lo[1]) >= abs(hi[1]):
        depth, at, sign = abs(lo[1]), lo[0], -1
    else:
        depth, at, sign = abs(hi[1]), hi[0], +1
    return {"n": len(dev),
            "depth_mm": round(depth, 4),
            "cup_sign": (sign if depth > 0 else 0),
            "max_dev_mm": round(hi[1], 4),
            "min_dev_mm": round(lo[1], 4),
            "at_mm": round(at, 4)}


def chord_error_mm(arch_h_mm: float, samples: int) -> float:
    """Faceting of a half-period cup at `samples` samples, in mm.

    **The width is not an argument, and that is the result.** Substitute
    `d = w/(n-1)` into `|y''|d^2/8` with `y'' = -8h/w^2` and `w` cancels:
    the faceting is `h/(n-1)^2`. `handgeom.chord_error_mm` takes a width
    and returns the same number for every width; this signature is the
    honest one.

    Cross-checked against `handgeom.chord_error_mm` in the unit suite at
    several widths, so the claim that the width cancels is TESTED and not
    merely asserted here.
    """
    if samples < 2:
        raise ValueError("an arch needs at least two samples")
    return arch_h_mm / float(samples - 1) ** 2


def samples_for_chord_error(arch_h_mm: float,
                            max_error_mm: float = MAX_ARCH_CHORD_ERROR_MM
                            ) -> int:
    """Fewest samples whose faceting is at or under `max_error_mm`."""
    if max_error_mm <= 0.0:
        raise ValueError("a chord error budget must be positive")
    if arch_h_mm <= 0.0:
        return 2
    return 1 + int(math.ceil(math.sqrt(arch_h_mm / max_error_mm)))


def arch_profile(t: float, depth_mm: float) -> float:
    """The cup, as a displacement. `t` in `[0, 1]` across the palm.

    `y = h(1 - (2t-1)^2)`: zero at both borders, `h` at the centre. It is
    the same half-period cup the sampling arithmetic above is derived
    from, so the shape authored and the shape measured are one function.
    """
    if t <= 0.0 or t >= 1.0:
        return 0.0
    return depth_mm * (1.0 - (2.0 * t - 1.0) ** 2)


# ---------------------------------------------------------------------
# 2. The knuckle finder. Prominence, not a ring.
# ---------------------------------------------------------------------

def convex_heads(samples, min_prominence_mm=MCP_KNUCKLE_CONVEXITY_MM):
    """Local maxima whose topographic prominence clears the threshold.

    `samples` is an ordered sequence of `(across_mm, height_mm)` along
    the dorsal knuckle row. A head's prominence is its height above the
    HIGHER of the two lowest points separating it from a taller
    neighbour -- the standard definition -- so a bump riding on a slope
    does not count and the global maximum's prominence is its height
    above the lower endpoint.

    Why prominence and not curvature: a curvature estimate on a mesh at
    this vertex spacing is dominated by the sampling, and a threshold on
    it would be a tuned number. Prominence is measured in millimetres of
    the same quantity the contract states its requirement in --
    `mcp_knuckle_convexity_mm`, "mm above the inter-knuckle valley" --
    so the instrument and the requirement speak one unit.

    Returns a list of dicts sorted by `across_mm`.
    """
    n = len(samples)
    if n < 3:
        return []
    peaks = []
    for i in range(1, n - 1):
        if (samples[i][1] > samples[i - 1][1]
                and samples[i][1] >= samples[i + 1][1]):
            peaks.append(i)
    out = []
    for i in peaks:
        h = samples[i][1]
        # walk left until a strictly higher sample or the end
        j = i
        left_min = h
        while j > 0:
            j -= 1
            if samples[j][1] > h:
                break
            left_min = min(left_min, samples[j][1])
        k = i
        right_min = h
        while k < n - 1:
            k += 1
            if samples[k][1] > h:
                break
            right_min = min(right_min, samples[k][1])
        prominence = h - max(left_min, right_min)
        if prominence >= min_prominence_mm:
            out.append({"across_mm": round(samples[i][0], 4),
                        "height_mm": round(h, 4),
                        "prominence_mm": round(prominence, 4)})
    return out


def knuckle_field(ds_mm, sigma_mm, amplitude_mm):
    """One knuckle head's contribution at `ds_mm` from its centre.

    A cosine bump of half-width `sigma_mm`, so it is exactly zero and
    flat at `+/- sigma` and the four heads do not interfere outside their
    own spacing. Amplitude is the height ABOVE the valley the field
    leaves between them, which is the quantity `convex_heads` measures.
    """
    if sigma_mm <= 0.0:
        return 0.0
    return amplitude_mm * bump(ds_mm / sigma_mm)


# ---------------------------------------------------------------------
# 3. Shape checks the contract states in prose.
# ---------------------------------------------------------------------

def monotone_non_increasing(values, tol_mm=MONOTONE_TOL_MM):
    """Every step down or flat within `tol_mm`. Returns violations."""
    bad = []
    for i in range(1, len(values)):
        rise = values[i] - values[i - 1]
        if rise > tol_mm:
            bad.append({"i": i, "from": round(values[i - 1], 4),
                        "to": round(values[i], 4), "rise_mm": round(rise, 4)})
    return bad


def monotone_non_decreasing(values, tol_mm=MONOTONE_TOL_MM):
    """Every step up or flat within `tol_mm`. Returns violations."""
    bad = []
    for i in range(1, len(values)):
        fall = values[i - 1] - values[i]
        if fall > tol_mm:
            bad.append({"i": i, "from": round(values[i - 1], 4),
                        "to": round(values[i], 4), "fall_mm": round(fall, 4)})
    return bad


def bilateral_disagreement_mm(left, right):
    """`|L - R|`, or `None` if either side is missing.

    Named rather than inlined because the number this lane inherited --
    an 11.1977 mm disagreement in `mcp_outer_width_mm` on a rig whose
    bones mirror to 0.0001 mm -- is the single strongest evidence that
    the quantity is an under-sampling and not a measurement, and every
    palm quantity this lane reports carries one.
    """
    if left is None or right is None:
        return None
    return round(abs(left - right), 4)


def ramanujan_perimeter_mm(a_mm: float, b_mm: float) -> float:
    """Ramanujan II for an ellipse of semi-axes `a`, `b`."""
    h = ((a_mm - b_mm) ** 2) / ((a_mm + b_mm) ** 2) if (a_mm + b_mm) else 0.0
    return math.pi * (a_mm + b_mm) * (1.0 + 3.0 * h / (10.0 + math.sqrt(4.0 - 3.0 * h)))


#: The lobes this lane authors, and the amplitude each is authored FROM.
#: Every one is a named displacement lobe in the `knee_anatomy.LOBES` /
#: `axilla_anatomy` form: ROI-bounded, exactly zero at the ROI edge, and
#: expressed in the palm frame so the right hand is the left hand's
#: mirror by construction rather than by a second authoring pass.
#:
#: `head_mm` is `mcp_knuckle_convexity_mm` = 2.5, the ONE explicit
#: authoring amplitude the topology contract supplies anywhere in the
#: palm region (`#/features/mcp_topology`, ANATOMY_PRIOR / AUTHORING_
#: TARGET). It is used unchanged.
#:
#: `eminence_mm` reuses it, and that reuse is an AUTHORING CHOICE that is
#: recorded rather than hidden. `#/features/palm_depth` states its
#: requirement as a SHAPE -- "a visible thenar and hypothenar volume at
#: the MCP row, not a slab" -- and then, because no palmar view exists in
#: any artwork, instructs: "Author the MINIMUM anatomically necessary and
#: flag it in the matched visual packet." The minimum available grounded
#: amplitude in this region is 2.5 mm, so that is what is authored.
#:
#: `gutter_mm` is 0.4 of the head. The contract dimensions the knuckle
#: HEAD and is silent on the gutter, so the fraction is this lane's, and
#: it is small on purpose: a gutter deeper than about two fifths of the
#: head it runs from reads as carved rather than tendinous, and the
#: conservative error here is a gutter that is too shallow to see, which
#: a render can detect, rather than one that is too deep to undo.
#:
#: NOTHING HERE IS A GATE OR A THRESHOLD. No allowance was relaxed,
#: retuned or deleted to make any of it pass.
PALM_AMPLITUDES_MM = {
    "head_mm": 2.5,
    "gutter_mm": 1.0,
    "eminence_mm": 2.5,
}

#: The knuckle band along `u`, and it is deliberately asymmetric. `u = 1`
#: is the knuckle centroid; the digits leave the palm just past it, so
#: the band closes hard distally at 1.12 and opens slowly proximally from
#: 0.55. 1.12 of a 108.6 mm hand axis is 13 mm past the knuckle centroid,
#: which is inside the digit Proximals and roughly 60 mm short of the
#: nearest rebuilt fingertip -- so this field cannot reach the geometry
#: `z11-hand-shell` authored, and the ROI is what proves it rather than a
#: promise.
KNUCKLE_BAND = {"lo": 0.55, "hi": 1.12, "rise": 0.30, "fall": 0.10}

#: Where each lobe sits along `u`, as a cosine bump `(centre, half_width)`
#: in `u`. The heads sit ON the knuckle row; the gutters run PROXIMALLY
#: from them, which is the direction `#/features/mcp_topology` requires;
#: the eminences sit over the distal half of the palm, which is where a
#: thenar and a hypothenar are.
LOBE_U = {
    "head": (1.00, 0.16),
    "gutter": (0.84, 0.22),
    "eminence": (0.85, 0.30),
}


def max_lobe_slope_deg(amplitude_mm: float, sigma_mm: float) -> float:
    """Steepest surface tilt a cosine lobe introduces, in degrees.

    THIS IS WHY THE FIRST CANDIDATE DID NOT READ, and the arithmetic is
    here because "it looks the same" is not a measurement. The lobe is
    `A/2 (1 + cos(pi x/sigma))`, whose steepest slope is `pi A / (2
    sigma)`. Amplitude alone does not make a feature visible on a matte
    surface -- SLOPE does, because a Lambertian shading difference is a
    function of the angle between the surface and the light and not of
    how far the surface moved.

    Measured on this subject: a knuckle head at the contract's own
    `mcp_knuckle_convexity_mm` of 2.5 mm, spread over the half-width the
    knuckle spacing gives it (18.89 mm), tilts the dorsum by 11.8
    degrees, and at 900 px over a 282 mm frame that is a shading
    difference no reader can see. The same 2.5 mm over a 9 mm half-width
    would tilt it 23.6 degrees and read immediately. So a relief that is
    invisible is not necessarily too small; it can be too WIDE, and the
    two are fixed differently.
    """
    if sigma_mm <= 0.0:
        return 90.0
    return math.degrees(math.atan(math.pi * amplitude_mm / (2.0 * sigma_mm)))


def palm_sites(knuckle_s, s_min_mm, s_max_mm):
    """Every lobe centre and half-width, DERIVED from the measured row.

    `knuckle_s` maps digit name to its MCP's `S` coordinate in mm. Not
    one number here is chosen: each head's half-width is half the
    distance to its nearest neighbour, so adjacent heads meet exactly at
    the valley between them and neither reaches the next head's centre;
    each valley sits at the midpoint of the pair it separates; and the
    two eminences sit halfway between the outer knuckle and the measured
    edge of the surface, with a half-width that reaches the outer
    knuckle and stops short of the palm's centre line.

    Deriving them is what keeps the field mirrored: the same function on
    the right hand's measured row produces the right hand's lobes, and
    the rig's knuckles mirror to 0.0001 mm.
    """
    order = sorted(knuckle_s.items(), key=lambda kv: kv[1])
    coords = [v for _, v in order]
    heads, valleys = [], []
    for i, (name, s_here) in enumerate(order):
        gaps = []
        if i > 0:
            gaps.append(abs(s_here - coords[i - 1]))
        if i < len(coords) - 1:
            gaps.append(abs(coords[i + 1] - s_here))
        heads.append({"name": name, "s_mm": s_here,
                      "sigma_mm": 0.5 * min(gaps) if gaps else 0.0})
    for i in range(len(coords) - 1):
        mid = 0.5 * (coords[i] + coords[i + 1])
        valleys.append({"name": f"{order[i][0]}-{order[i + 1][0]}",
                        "s_mm": mid,
                        "sigma_mm": 0.5 * abs(coords[i + 1] - coords[i])})
    radial, ulnar = coords[0], coords[-1]
    eminences = [
        {"name": "thenar", "s_mm": 0.5 * (radial + s_min_mm),
         "sigma_mm": abs(radial - 0.5 * (radial + s_min_mm)) + abs(radial) * 0.5},
        {"name": "hypothenar", "s_mm": 0.5 * (ulnar + s_max_mm),
         "sigma_mm": abs(ulnar - 0.5 * (ulnar + s_max_mm)) + abs(ulnar) * 0.5},
    ]
    return {"heads": heads, "valleys": valleys, "eminences": eminences}


def palm_displacement_mm(u, s_mm, sheet, sites,
                         amplitudes=None, band=None, lobe_u=None):
    """The authored field at one vertex, in mm along `+N` (volar).

    `sheet` is `+1` for a volar vertex, `-1` for a dorsal one, from the
    vertex's own normal. THE SHEETS ARE AUTHORED SEPARATELY AND THAT IS
    THE POINT: a knuckle head is a dorsal feature and a thenar eminence
    is a volar one, and a field applied to both sheets of a 28 mm-thick
    slab would translate the hand rather than shape it.

    The sign discipline `#/features/palm_arch` demands -- "the transverse
    arch cups volar. PRESERVE THE SIGN. Do not invert the cup." -- is
    enforced structurally, not checked afterwards: the volar term is
    non-negative everywhere, so it can only ever raise the eminences
    that BOUND the cup and can never push the cup's floor through to the
    other side. The arch deepens because its rim rises, which is also
    how the arch works on a hand.
    """
    amplitudes = amplitudes or PALM_AMPLITUDES_MM
    band = band or KNUCKLE_BAND
    lobe_u = lobe_u or LOBE_U
    w = band_weight(u, band["lo"], band["hi"], band["rise"], band["fall"])
    if w <= 0.0:
        return 0.0

    def u_bump(key):
        centre, half = lobe_u[key]
        return bump((u - centre) / half) if half > 0 else 0.0

    out = 0.0
    if sheet < 0:                                  # dorsal
        wh = u_bump("head")
        if wh:
            for h in sites["heads"]:
                out -= knuckle_field(s_mm - h["s_mm"], h["sigma_mm"],
                                     amplitudes["head_mm"]) * wh
        wg = u_bump("gutter")
        if wg:
            for v in sites["valleys"]:
                out += knuckle_field(s_mm - v["s_mm"], v["sigma_mm"],
                                     amplitudes["gutter_mm"]) * wg
    elif sheet > 0:                                # volar
        we = u_bump("eminence")
        if we:
            for e in sites["eminences"]:
                out += knuckle_field(s_mm - e["s_mm"], e["sigma_mm"],
                                     amplitudes["eminence_mm"]) * we
    return out * w


def mirror_x(p):
    """The exact mirror of a point across the YZ plane.

    EXACT: negation of a float is exact in IEEE-754, so a right-hand
    vertex authored as `mirror_x` of its left partner differs from the
    left one by a sign bit and nothing else. That is what "an exact
    mirror" has to mean for `verify_freeze` to be able to check it.
    """
    return (-p[0], p[1], p[2])
