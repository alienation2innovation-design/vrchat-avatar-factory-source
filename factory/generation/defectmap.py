"""AF-NEURAL wave N3 lane C — give the damage an anatomical address,
then draw it.

    .glb  ->  world frame  ->  silhouette profiles
          ->  five NAMED ZONES derived from the mesh's own extremes
          ->  detached components addressed by zone
          ->  overlay PNGs a person can argue with

WHY THIS MODULE EXISTS
    N2 partitioned the head into `crown / upper_head / mid_head /
    lower_head / neck_cut`, plus an `ear_band` tag. Those bands are an
    honest STATED PARTITION OF A BOUNDING BOX and they say so on every
    record. They are also too coarse to address the defects Gary named
    on the boards: "the ears are shredded" and "the muzzle is broken"
    both land in the same band as half the head.

    This module replaces them WHERE THE EVIDENCE SUPPORTS IT with

        ear_root_L   ear_root_R   muzzle   jaw   neck_cut

    and returns UNKNOWN where it does not. The old bands are not
    deleted: `meshclean.region_of` still computes them, `defect_map`
    reports both side by side, and the N3 acceptance threshold on the
    ear band is evaluated against the ORIGINAL `ear_band` definition,
    because that is the definition the threshold was derived from.
    Replacing a measure and a threshold in the same step would make the
    change unauditable.

WHAT "DERIVED FROM THE MESH'S OWN EXTREMES" MEANS HERE, EXACTLY
    Every zone boundary below is a number this mesh produced:

      the height of its own maximum anterior protrusion,
      the depth of that protrusion below its own cranial envelope,
      the vertical extent of its own laterally-extreme shelf,
      the presence or absence of its own flat bottom cap.

    No coordinate is hard-coded, no landmark detector is invoked --
    this project has none for a neural head -- and no zone is inferred
    from another mesh. FIVE dimensionless constants are stated at the
    top of section 2, each with the reason for its value, plus two
    borrowed unchanged from the importer's own cap test. A zone whose
    evidence is missing is `located: false` with a reason string; it is
    never guessed, never defaulted, and never silently merged into a
    neighbour.

    WHAT THE ZONE NAMES DO AND DO NOT CLAIM. `muzzle` is the anterior
    protrusion, `ear_root_L/R` the base of a lateral flare, `neck_cut`
    a flat bottom termination. On a cat head those features ARE the
    muzzle, the ear roots and the neck cut. The instrument measures
    silhouette geometry and cannot certify the anatomy: a cranium
    sitting above a narrow neck flares exactly like an ear root, and
    the derivation string on every located zone says so.

    The anchors are derived from the LARGEST vertex-connectivity
    component alone, and then applied to every face. That ordering is
    not incidental: if a detached fragment were allowed to move a zone
    boundary, the zone would be partly defined by the very debris it
    exists to locate.

THE ZONES ARE NOT A PARTITION
    They are named regions. `muzzle` and `jaw` are disjoint by
    construction and `ear_root_L`/`ear_root_R` are disjoint by sign,
    but `neck_cut` may overlap `jaw`, and a large part of any head
    belongs to no zone at all. Every report therefore carries an
    `unzoned` count. A reader who adds the zone areas up and expects
    the total surface area has misread the model, so the record says
    so in the file.

WHAT THIS MODULE DOES NOT DO
    It does not weld, remesh, decimate, smooth, fill a hole, project or
    retopologise, and it moves no vertex of any candidate. The only
    geometry it creates is annotation: small marker solids placed at
    measured fragment centroids so that a sub-pixel speck is still
    visible in a 512-pixel render. Those markers live in their own
    render column, are never written into a candidate, and are labelled
    as annotation in the overlay legend.

    It produces no similarity score, no ranking, no champion pick and
    no blended aggregate. The strongest verdict it can emit is
    ELIGIBLE_FOR_VISUAL_REVIEW on criteria 1-5, which means only that
    Gary's time is not being wasted. Gary is the visual gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT),
           str(REPO_ROOT / "blender_scripts" / "authoring")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import afgen_candidate_render as acr  # noqa: E402

from factory.generation import meshclean as mc  # noqa: E402

DEFECTMAP_VERSION = "afgen-defectmap-0.1.0"

APPROVES = mc.APPROVES

ZONE_NAMES = ("ear_root_L", "ear_root_R", "muzzle", "jaw", "neck_cut")

#: The N2 bounding-box bands, quoted here by name so that the report
#: can carry both vocabularies and a reader can check the swap.
LEGACY_BAND_NAMES = tuple(name for name, _lo, _hi in mc.REGION_BANDS) + (
    "ear_band", "anterior")


class DefectMapError(RuntimeError):
    """Refused rather than guessed."""


# =====================================================================
# 1. Silhouette profiles -- the only evidence the zones are built from
# =====================================================================

#: Slices along the up axis. 48 over a 461 mm head is ~9.6 mm per
#: slice, comfortably finer than any zone boundary below and coarse
#: enough that a single stray vertex cannot define a slice extreme.
DEFAULT_SLICES = 48

#: A slice with fewer points than this is UNPOPULATED and contributes
#: nothing. Two points do not establish an extreme.
MIN_SLICE_POINTS = 3


def silhouette_profiles(world_points: np.ndarray, *,
                        slices: int = DEFAULT_SLICES,
                        min_points: int = MIN_SLICE_POINTS) -> dict:
    """Per-slice extremes of a point set, in the head world frame.

    Returns four profiles against the up axis:

      `y_front`   the most ANTERIOR coordinate in the slice (front is
                  -y, so this is a minimum)
      `y_back`    the most posterior
      `half_left` the greatest +x reach  (+X is CHARACTER LEFT, so in a
                  frontal view this appears on the VIEWER'S RIGHT)
      `half_right` the greatest -x reach, sign flipped

    The two half-widths are SIGNED reaches from the midplane x = 0, not
    magnitudes. A NEGATIVE value means the slice does not cross the
    midplane on that side at all -- every point in it sits on the other
    side -- which is a real measurement of a lopsided slice and is
    reported rather than clamped to zero. Real candidates do produce
    it: N2-E's lowest three slices are entirely on the character-left
    side of the midplane.

    An unpopulated slice is `nan` in every profile and `False` in
    `populated`. A nan is not a zero; nothing downstream may treat it
    as one.
    """
    points = np.asarray(world_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise DefectMapError(
            f"expected an (N, 3) point array, got {points.shape}")
    if len(points) < min_points:
        raise DefectMapError(
            f"a profile needs at least {min_points} points, "
            f"got {len(points)}")
    slices = int(slices)
    if slices < 4:
        raise DefectMapError(
            f"a profile needs at least 4 slices, got {slices}")

    low = points.min(axis=0)
    high = points.max(axis=0)
    height = float(high[2] - low[2])
    if height <= 0:
        raise DefectMapError(
            "the point set has zero height along the up axis, so no "
            "profile against it exists")

    edges = np.linspace(low[2], high[2], slices + 1)
    slot = np.clip(np.digitize(points[:, 2], edges[1:-1]), 0, slices - 1)

    empty = np.full(slices, np.nan)
    profile = {
        "z_centre": 0.5 * (edges[:-1] + edges[1:]),
        "count": np.zeros(slices, dtype=np.int64),
        "populated": np.zeros(slices, dtype=bool),
        "y_front": empty.copy(),
        "y_back": empty.copy(),
        "half_left": empty.copy(),
        "half_right": empty.copy(),
    }
    for index in range(slices):
        band = points[slot == index]
        profile["count"][index] = len(band)
        if len(band) < min_points:
            continue
        profile["populated"][index] = True
        profile["y_front"][index] = band[:, 1].min()
        profile["y_back"][index] = band[:, 1].max()
        profile["half_left"][index] = band[:, 0].max()
        profile["half_right"][index] = -band[:, 0].min()

    profile["edges"] = edges
    profile["bounds"] = [low.tolist(), high.tolist()]
    profile["height"] = height
    profile["slices"] = slices
    profile["axes"] = {
        "up": "+z",
        "front": "-y",
        "lateral": "x, with +X = CHARACTER LEFT",
        "warning": "a coordinate is meaningless without its view. In a "
                   "FRONTAL render the character's left (+X) appears "
                   "on the VIEWER'S RIGHT.",
    }
    return profile


# =====================================================================
# 2. Zone derivation
# =====================================================================
#
# Five dimensionless constants, each with the reason for its value,
# plus two borrowed unchanged from the importer's own cap test. They
# are the whole of the judgement in this section; everything else is a
# measurement of the mesh in front of it.

#: A snout must protrude at least this share of the head's own height
#: beyond its cranial envelope before `muzzle` and `jaw` are located at
#: all. Below it there is no measurable snout and both zones return
#: UNKNOWN. 5% of a 461 mm head is 23 mm: smaller than any muzzle, and
#: larger than the wobble of a marching-cubes surface.
MIN_PROTRUSION_SHARE = 0.05

#: The muzzle's rear boundary, as a share of the measured protrusion
#: depth. A HALF is chosen because it is the one value that is not a
#: preference: it splits the protrusion the mesh actually shows,
#: rather than asserting where a snout ends. Everything anterior of it
#: is muzzle; the underside behind it, below the anterior extreme, is
#: jaw.
SNOUT_PLANE_SHARE = 0.5

#: The laterally-extreme SHELF is every point within this share of the
#: side's own maximum half-width. 0.85 keeps the outer 15% of the
#: flare. Measured per side against that side's own maximum, so an
#: asymmetric head does not lose one ear to the other's width.
EAR_LATERAL_SHARE = 0.85

#: The ear ROOT is the lower half of that shelf. Half, again, because
#: it splits what was measured instead of asserting where a root ends.
EAR_ROOT_SHELF_SHARE = 0.5

#: Cap detection, for `neck_cut`. Both values are the importer's own
#: (`acr.CAP_DEPTH_FRACTION`, `acr.CAP_MIN_SHARE`), borrowed rather
#: than re-chosen so that "is there a flat termination" has ONE answer
#: in this repository instead of two that can drift apart.
CAP_DEPTH_FRACTION = acr.CAP_DEPTH_FRACTION
CAP_MIN_SHARE = acr.CAP_MIN_SHARE

#: The cap slab's cross-section must be at least this share of the
#: cross-section IMMEDIATELY ABOVE IT to be a CUT rather than a taper.
#:
#: The comparison is deliberately LOCAL. Against the widest band of the
#: whole head a real sawn-off neck fails, because a neck is genuinely
#: narrower than a skull -- that is anatomy, not a taper. Against the
#: material just above it, a cut keeps its width (ratio near 1) and a
#: chin or a nose does not (ratio near 0). 0.7 sits in the middle of a
#: gap that wide.
CAP_SPREAD_RATIO = 0.7


#: The one-line form of each rule, for an overlay legend. The full
#: derivation -- with this mesh's own numbers in it -- is the
#: `derivation` string on the zone record; this is the short name of
#: the rule that produced it, so a reader looking at a picture can see
#: WHY a region is coloured without reading a paragraph.
ZONE_RULES = {
    "muzzle": "anterior of the HALF-PROTRUSION plane, over the snout's "
              "own slice run",
    "jaw": "under the anterior extreme, behind that plane, in front of "
           "mid-depth",
    "ear_root_L": "lower half of the CHARACTER-LEFT lateral shelf, "
                  "which is everything within 0.85 of that side's own "
                  "max half-width",
    "ear_root_R": "lower half of the CHARACTER-RIGHT lateral shelf, "
                  "which is everything within 0.85 of that side's own "
                  "max half-width",
    "neck_cut": "flat bottom cap: broad enough to be a CUT, not a taper",
}


def _profile_to_json(profile: dict) -> dict:
    """Profiles as JSON, with an unpopulated slice as `null`.

    `nan` is what numpy carries for "this slice has no extreme", and it
    is the right value in memory. It is NOT valid strict JSON, and a
    reader whose parser does accept it gets a float that compares false
    with itself. `null` says the same thing in a form every consumer
    reads the same way -- and it is emphatically not `0.0`, which would
    claim the slice was measured and found to be at the midplane.
    """
    out = {}
    for key, value in profile.items():
        if not isinstance(value, np.ndarray):
            out[key] = value
            continue
        listed = value.tolist()
        if value.dtype.kind == "f":
            listed = [None if v != v else v for v in listed]
        out[key] = listed
    return out


def _unknown(name: str, reason: str, evidence: dict | None = None) -> dict:
    return {
        "zone": name,
        "located": False,
        "box": None,
        "rule": ZONE_RULES[name] if name in ZONE_RULES else None,
        "unknown_reason": reason,
        "evidence": evidence or {},
        "derivation": None,
        "note": "UNKNOWN means the evidence for this zone is absent on "
                "this mesh. It is not zero, not a default, and not "
                "merged into a neighbouring zone.",
    }


def _located(name: str, box: dict, derivation: str,
             evidence: dict) -> dict:
    return {
        "zone": name,
        "located": True,
        "box": box,
        "rule": ZONE_RULES[name],
        "unknown_reason": None,
        "evidence": evidence,
        "derivation": derivation,
        "note": None,
    }


def _run_containing(populated: np.ndarray, mask: np.ndarray,
                    seed: int) -> tuple:
    """The contiguous run of qualifying slices containing `seed`.

    An unpopulated slice ends the run: a gap in the mesh is not
    evidence that the run continues through it.
    """
    low = seed
    while low - 1 >= 0 and populated[low - 1] and mask[low - 1]:
        low -= 1
    high = seed
    while high + 1 < len(mask) and populated[high + 1] and mask[high + 1]:
        high += 1
    return low, high


def _spread(points: np.ndarray) -> float:
    """RMS radius of a slab about its own centre, in the xy plane."""
    centre = points[:, :2].mean(axis=0)
    return float(np.sqrt(
        ((points[:, :2] - centre) ** 2).sum(axis=1).mean()))


def _cap_evidence(points: np.ndarray, height: float) -> dict:
    """Is the bottom of this point set a flat CUT or a taper?

    The reference is the material IMMEDIATELY ABOVE the cap, not the
    widest band of the whole head. A sawn-off neck is genuinely
    narrower than the skull it came off; comparing it with the skull
    would call every real neck cut a taper.
    """
    low = float(points[:, 2].min())
    depth = CAP_DEPTH_FRACTION * height
    slab = points[points[:, 2] <= low + depth]
    reference = points[(points[:, 2] > low + depth)
                       & (points[:, 2] <= low + 3.0 * depth)]
    share = len(slab) / len(points)
    evidence = {
        "vertex_share": float(share),
        "cap_min_share": CAP_MIN_SHARE,
        "slab_depth": float(depth),
        "slab_top_z": float(low + depth),
        "reference_band_z": [float(low + depth), float(low + 3 * depth)],
        "reference_band_is":
            "the material immediately above the cap. A neck cut keeps "
            "its width across that boundary; a chin or a nose does not.",
    }
    if len(slab) < MIN_SLICE_POINTS or len(reference) < MIN_SLICE_POINTS:
        evidence.update({"spread": None, "reference_spread": None,
                         "spread_ratio": None, "is_flat_cut": False})
        return evidence
    spread = _spread(slab)
    reference_spread = _spread(reference)
    ratio = (spread / reference_spread) if reference_spread > 0 else None
    evidence.update({
        "spread": spread,
        "reference_spread": reference_spread,
        "spread_ratio": ratio,
        "is_flat_cut": bool(share >= CAP_MIN_SHARE and ratio is not None
                            and ratio >= CAP_SPREAD_RATIO),
    })
    return evidence


def derive_zones(world_verts: np.ndarray, *,
                 labels: np.ndarray | None = None,
                 faces: np.ndarray | None = None,
                 slices: int = DEFAULT_SLICES) -> dict:
    """Five named zones, each measured from this mesh or UNKNOWN.

    `world_verts` must already be in the head world frame. `labels`
    are vertex-connectivity labels; the anchors are derived from the
    LARGEST component only, so no detached fragment can move a boundary
    of the zone that is supposed to find it.
    """
    world_verts = np.asarray(world_verts, dtype=np.float64)
    if labels is None:
        if faces is None:
            raise DefectMapError(
                "derive_zones needs either component labels or faces "
                "to derive them from")
        labels = mc.component_labels(world_verts, faces)
    labels = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(labels)
    bulk_label = int(np.argmax(counts))
    bulk = world_verts[labels == bulk_label]

    profile = silhouette_profiles(bulk, slices=slices)
    populated = profile["populated"]
    if not populated.any():
        raise DefectMapError(
            "no slice of the largest component is populated; there is "
            "nothing to derive a zone from")
    z_centre = profile["z_centre"]
    height = profile["height"]
    low = np.asarray(profile["bounds"][0], dtype=np.float64)
    high = np.asarray(profile["bounds"][1], dtype=np.float64)
    mid_y = 0.5 * (low[1] + high[1])

    zones: dict = {}

    # -- muzzle and jaw -------------------------------------------
    y_front = profile["y_front"]
    live = np.where(populated)[0]
    apex_index = int(live[np.nanargmin(y_front[live])])
    apex_y = float(y_front[apex_index])
    apex_z = float(z_centre[apex_index])
    upper = live[live >= live[0] + 0.75 * (live[-1] - live[0])]
    cranial_front = float(np.median(y_front[upper]))
    protrusion = cranial_front - apex_y
    snout_evidence = {
        "apex_y": apex_y,
        "apex_z": apex_z,
        "apex_slice": apex_index,
        "cranial_front": cranial_front,
        "cranial_front_is": "the MEDIAN anterior extreme over the top "
                            "quarter of populated slices -- the "
                            "cranium's own frontal envelope, measured, "
                            "not assumed",
        "protrusion": float(protrusion),
        "protrusion_share_of_height": float(protrusion / height),
        "min_protrusion_share": MIN_PROTRUSION_SHARE,
        "mid_y": float(mid_y),
    }

    if protrusion < MIN_PROTRUSION_SHARE * height:
        reason = (
            f"the anterior extreme sits only {protrusion:.6g} in front "
            f"of the cranial envelope, which is "
            f"{protrusion / height:.4f} of the head's height and below "
            f"the {MIN_PROTRUSION_SHARE:.2f} needed to call it a "
            f"snout. This mesh shows no measurable muzzle, so neither "
            f"`muzzle` nor `jaw` can be located on it.")
        zones["muzzle"] = _unknown("muzzle", reason, snout_evidence)
        zones["jaw"] = _unknown("jaw", reason, snout_evidence)
    else:
        snout_plane = apex_y + SNOUT_PLANE_SHARE * protrusion
        in_snout = np.zeros(len(y_front), dtype=bool)
        in_snout[live] = y_front[live] <= snout_plane
        run_lo, run_hi = _run_containing(populated, in_snout, apex_index)
        z_snout_lo = float(profile["edges"][run_lo])
        z_snout_hi = float(profile["edges"][run_hi + 1])
        snout_evidence.update({
            "snout_plane_y": float(snout_plane),
            "snout_plane_share": SNOUT_PLANE_SHARE,
            "snout_run_slices": [int(run_lo), int(run_hi)],
            "snout_z_range": [z_snout_lo, z_snout_hi],
        })
        zones["muzzle"] = _located(
            "muzzle",
            {"x_min": None, "x_max": None,
             "y_min": None, "y_max": float(snout_plane),
             "z_min": z_snout_lo, "z_max": z_snout_hi},
            derivation=(
                f"the mesh's own anterior extreme is at y={apex_y:.6g}, "
                f"z={apex_z:.6g}. Its cranial envelope -- the median "
                f"anterior extreme over the top quarter of populated "
                f"slices -- is y={cranial_front:.6g}. The snout "
                f"therefore protrudes {protrusion:.6g} "
                f"({protrusion / height:.1%} of the head's height). "
                f"MUZZLE is everything anterior of the HALF-protrusion "
                f"plane y={snout_plane:.6g}, over the contiguous run of "
                f"slices around the apex that reaches that plane, "
                f"z in [{z_snout_lo:.6g}, {z_snout_hi:.6g}]."),
            evidence=dict(snout_evidence))

        if apex_z <= float(profile["edges"][0]) + CAP_DEPTH_FRACTION * height:
            zones["jaw"] = _unknown(
                "jaw",
                "the anterior extreme sits at the mesh's own floor, so "
                "there is no region below the muzzle for a jaw to "
                "occupy. Reported UNKNOWN rather than as an empty "
                "zone, which would read as 'measured, and clean'.",
                dict(snout_evidence))
        else:
            zones["jaw"] = _located(
                "jaw",
                {"x_min": None, "x_max": None,
                 "y_min": float(snout_plane), "y_max": float(mid_y),
                 "z_min": float(profile["edges"][0]),
                 "z_max": apex_z},
                derivation=(
                    f"JAW is the underside behind the muzzle: below the "
                    f"anterior extreme (z <= {apex_z:.6g}), behind the "
                    f"half-protrusion plane (y > {snout_plane:.6g}) and "
                    f"in front of the head's own mid-depth plane "
                    f"(y <= {mid_y:.6g}). It is disjoint from `muzzle` "
                    f"by construction: the same plane that closes one "
                    f"opens the other."),
                evidence=dict(snout_evidence))

    # -- ear roots -------------------------------------------------
    for name, key, sign in (("ear_root_L", "half_left", +1.0),
                            ("ear_root_R", "half_right", -1.0)):
        half = profile[key]
        if not np.isfinite(half[live]).any():
            zones[name] = _unknown(
                name, "no populated slice carries a lateral extreme on "
                      "this side.")
            continue
        max_half = float(np.nanmax(half[live]))
        threshold = EAR_LATERAL_SHARE * max_half
        shelf = np.zeros(len(half), dtype=bool)
        shelf[live] = half[live] >= threshold
        shelf_slices = np.where(shelf)[0]
        evidence = {
            "max_half_width": max_half,
            "lateral_share": EAR_LATERAL_SHARE,
            "shelf_threshold": float(threshold),
            "min_protrusion_share": MIN_PROTRUSION_SHARE,
        }
        if not len(shelf_slices):
            zones[name] = _unknown(
                name, "no slice reaches the lateral shelf threshold, "
                      "which cannot happen for a non-degenerate mesh "
                      "and is reported rather than worked around.",
                evidence)
            continue

        # The envelope the flare sits ON, measured BELOW the shelf --
        # not a global median. On every candidate this project has
        # produced, the flare occupies more than half the slices, so a
        # median lands inside the flare and reports a protrusion of
        # almost nothing. What makes a flare a flare is the STEP up
        # from the narrower material underneath it.
        below = live[live < shelf_slices.min()]
        if not len(below):
            zones[name] = _unknown(
                name,
                "the lateral shelf reaches the bottom of this mesh: "
                "this side is at its full width all the way down, so "
                "there is no step for a flare to sit on and no root to "
                "take from it.",
                evidence)
            continue
        envelope = float(np.median(half[below]))
        lateral_protrusion = max_half - envelope
        evidence.update({
            "envelope_half_width": envelope,
            "envelope_half_width_is":
                "the MEDIAN half-width over the populated slices BELOW "
                "the shelf -- the material the flare sits on. Measured "
                "below the shelf and not over the whole head, because "
                "on these candidates the flare occupies most of the "
                "profile and a global median would sit inside it.",
            "envelope_slices": [int(below.min()), int(below.max())],
            "lateral_protrusion": float(lateral_protrusion),
            "lateral_protrusion_share_of_height":
                float(lateral_protrusion / height),
        })
        if lateral_protrusion < MIN_PROTRUSION_SHARE * height:
            zones[name] = _unknown(
                name,
                f"this side's widest slice reaches only "
                f"{lateral_protrusion:.6g} beyond the material below "
                f"its shelf, which is "
                f"{lateral_protrusion / height:.4f} of the head's "
                f"height and below the {MIN_PROTRUSION_SHARE:.2f} a "
                f"lateral protrusion needs. The silhouette on this "
                f"side is a straight flank, not a flare, so there is "
                f"no root to take from it.",
                evidence)
            continue
        shelf_lo = float(profile["edges"][shelf_slices.min()])
        shelf_hi = float(profile["edges"][shelf_slices.max() + 1])
        shelf_height = shelf_hi - shelf_lo
        evidence.update({
            "shelf_z_range": [shelf_lo, shelf_hi],
            "shelf_height": float(shelf_height),
            "shelf_height_share_of_head": float(shelf_height / height),
            "shelf_slices": [int(shelf_slices.min()),
                             int(shelf_slices.max())],
        })
        root_top = shelf_lo + EAR_ROOT_SHELF_SHARE * shelf_height
        evidence["root_z_range"] = [shelf_lo, float(root_top)]
        evidence["root_shelf_share"] = EAR_ROOT_SHELF_SHARE
        box = {"y_min": None, "y_max": None,
               "z_min": shelf_lo, "z_max": float(root_top)}
        if sign > 0:
            box["x_min"] = float(threshold)
            box["x_max"] = None
        else:
            box["x_min"] = None
            box["x_max"] = float(-threshold)
        side = "CHARACTER LEFT (+X)" if sign > 0 else "CHARACTER RIGHT (-X)"
        zones[name] = _located(
            name, box,
            derivation=(
                f"on the {side} side the mesh's own maximum half-width "
                f"is {max_half:.6g}. Its laterally-extreme SHELF -- "
                f"every slice within {EAR_LATERAL_SHARE:.2f} of that "
                f"maximum -- spans z in [{shelf_lo:.6g}, "
                f"{shelf_hi:.6g}], {shelf_height / height:.1%} of the "
                f"height. The shelf STEPS UP from the material below "
                f"it, whose median half-width is {envelope:.6g}: a "
                f"lateral protrusion of {lateral_protrusion:.6g}, "
                f"{lateral_protrusion / height:.1%} of the head's "
                f"height, so this side flares rather than running "
                f"straight. The ROOT is the lower half of the shelf, "
                f"z in [{shelf_lo:.6g}, {root_top:.6g}]. In a FRONTAL "
                f"view this side appears on the "
                f"{'VIEWER-RIGHT' if sign > 0 else 'VIEWER-LEFT'}. "
                f"LIMIT: this locates a lateral FLARE by silhouette. "
                f"It does not certify that the flare is an ear -- this "
                f"project has no landmark detector for a neural head, "
                f"and a cranium sitting above a narrow neck would "
                f"measure the same way. The name must be read with "
                f"that limit."),
            evidence=evidence)

    # -- neck cut --------------------------------------------------
    cap = _cap_evidence(bulk, height)
    cap["cap_min_share"] = CAP_MIN_SHARE
    cap["cap_depth_fraction"] = CAP_DEPTH_FRACTION
    cap["cap_spread_ratio"] = CAP_SPREAD_RATIO
    if cap["is_flat_cut"]:
        zones["neck_cut"] = _located(
            "neck_cut",
            {"x_min": None, "x_max": None, "y_min": None, "y_max": None,
             "z_min": float(low[2]), "z_max": float(cap["slab_top_z"])},
            derivation=(
                f"the lowest {CAP_DEPTH_FRACTION:.1%} of the head's "
                f"height carries {cap['vertex_share']:.4f} of its "
                f"vertices at a cross-sectional spread "
                f"{cap['spread_ratio']:.4f} of the widest band's. A "
                f"flat termination that broad is a CUT, not the taper "
                f"of a chin, so the slab is named `neck_cut`."),
            evidence=cap)
    else:
        zones["neck_cut"] = _unknown(
            "neck_cut",
            f"the bottom of this mesh is not a flat cut: the lowest "
            f"{CAP_DEPTH_FRACTION:.1%} slab holds "
            f"{cap['vertex_share']:.5f} of the vertices (needs "
            f"{CAP_MIN_SHARE}) at a spread ratio "
            f"{cap['spread_ratio']} (needs {CAP_SPREAD_RATIO}). It "
            f"terminates in a taper, not a neck plane, so there is no "
            f"neck cut to locate.",
            cap)

    profile_json = _profile_to_json(profile)
    return {
        "defectmap_version": DEFECTMAP_VERSION,
        "bulk_component_vertices": int(len(bulk)),
        "bulk_bounds": [low.tolist(), high.tolist()],
        "head_height": height,
        "anchors_derived_from":
            "the LARGEST vertex-connectivity component ONLY. A "
            "detached fragment must not be able to move the boundary "
            "of the zone that exists to find it.",
        "zones_are_not_a_partition":
            "these are named regions, not a cover. `muzzle` and `jaw` "
            "are disjoint by construction and the two ear roots are "
            "disjoint by sign, but `neck_cut` may overlap `jaw`, and "
            "most of a head belongs to no zone at all. Zone areas do "
            "not sum to the surface area; see `unzoned`.",
        "profiles": profile_json,
        "zones": zones,
    }


# =====================================================================
# 3. Applying the zones
# =====================================================================


def zone_mask(points: np.ndarray, box: dict) -> np.ndarray:
    """Boolean mask of the points inside one zone box.

    A `None` bound is UNBOUNDED on that side, not zero.
    """
    points = np.asarray(points, dtype=np.float64)
    mask = np.ones(len(points), dtype=bool)
    for axis, (lo_key, hi_key) in enumerate(
            (("x_min", "x_max"), ("y_min", "y_max"),
             ("z_min", "z_max"))):
        lo, hi = box.get(lo_key), box.get(hi_key)
        if lo is not None:
            mask &= points[:, axis] >= float(lo)
        if hi is not None:
            mask &= points[:, axis] <= float(hi)
    return mask


def zone_masks(points: np.ndarray, zones: dict) -> dict:
    """One mask per LOCATED zone. Unlocated zones are absent."""
    return {name: zone_mask(points, record["box"])
            for name, record in zones.items() if record["located"]}


def box_intersects(bounds, box: dict) -> bool:
    """Does an axis-aligned bounding box overlap a zone box?

    The companion to `zone_mask`, and the reason it exists is a real
    miss. N2-E carries the bilateral pair of ear-root fragments the
    Lead named by hand; both CENTROIDS fall outside the ear-root boxes
    while both BOUNDING BOXES cross them, so a centroid-only rule
    reports two clean ear roots on a mesh whose ear roots are visibly
    not. (The measured margins are in `zone_evidence.md`; they are not
    quoted here, because a number baked into a docstring is a number
    that goes stale the first time the population changes.)

    Both relations are therefore published, and the acceptance criteria
    are judged on this one, which is the stricter of the two.
    """
    low, high = (np.asarray(b, dtype=np.float64) for b in bounds)
    for axis, (lo_key, hi_key) in enumerate(
            (("x_min", "x_max"), ("y_min", "y_max"),
             ("z_min", "z_max"))):
        lo, hi = box.get(lo_key), box.get(hi_key)
        if lo is not None and high[axis] < float(lo):
            return False
        if hi is not None and low[axis] > float(hi):
            return False
    return True


# =====================================================================
# 4. The defect map
# =====================================================================


def _component_world(world_verts: np.ndarray, faces: np.ndarray,
                     labels: np.ndarray) -> list:
    """Every vertex-connectivity component, in WORLD coordinates.

    `meshclean.component_report` is called on the world-frame vertices
    so that the areas, extents and centroids it returns are already in
    the frame the zones are expressed in. Its ordering contract
    (index 0 is the largest by area) is preserved.
    """
    return mc.component_report(world_verts, faces, labels=labels)


def defect_map(glb_path, *, stated_front: str | None = None,
               stated_up: str | None = None,
               wall_fraction: float = mc.DEFAULT_WALL_FRACTION,
               area_fraction: float = mc.DEFAULT_CULL_AREA_FRACTION,
               ambiguity_extent_fraction: float =
               mc.DEFAULT_AMBIGUITY_EXTENT_FRACTION,
               slices: int = DEFAULT_SLICES,
               chunk: int = mc.WALL_CHUNK,
               measure_thickness: bool = True,
               label: str | None = None) -> dict:
    """Measure one candidate and address its damage by zone.

    Returns the record AND the arrays the overlay renderer needs, so
    that a caller renders exactly what was measured rather than
    re-deriving it and hoping the two agree.
    """
    from factory.rc1.contracts import file_digest

    glb_path = Path(glb_path)
    loaded = acr.load_candidate(glb_path)
    verts, faces = loaded["verts"], loaded["faces"]
    labels = loaded["component_labels"]

    # ONE neighbour search for the whole record. The gate and the
    # per-zone thin shares are then reading the same measurement by
    # construction, so they cannot drift apart between two passes.
    thin = None
    if measure_thickness:
        extent = float((verts.max(axis=0) - verts.min(axis=0)).max())
        thin = mc.thin_sheet_report(verts, faces,
                                    max_thickness=wall_fraction * extent,
                                    chunk=chunk)
    gate = mc.solidity_gate(verts=verts, faces=faces, labels=labels,
                            wall_fraction=wall_fraction,
                            measure_thickness=measure_thickness,
                            chunk=chunk, stated_front=stated_front,
                            stated_up=stated_up, thin_report=thin)
    gate["source"] = str(glb_path)
    gate["source_sha256"] = file_digest(glb_path)
    gate["source_bytes"] = glb_path.stat().st_size
    gate["generator_string"] = loaded["generator"]
    gate["axis_convention"] = loaded["axis_convention"]

    frame = mc.place_in_head_frame(verts, faces, labels=labels,
                                   stated_front=stated_front,
                                   stated_up=stated_up)
    record: dict = {
        "defectmap_version": DEFECTMAP_VERSION,
        "label": label or glb_path.stem,
        "source": str(glb_path),
        "source_sha256": gate["source_sha256"],
        "solidity_gate": gate,
        "approves": APPROVES,
    }

    if frame["world"] is None:
        record["head_frame"] = {
            "resolved": False, "refused": frame["refused"],
            "stated_front": stated_front, "stated_up": stated_up}
        record["zones"] = {
            name: _unknown(
                name,
                f"no head frame resolved ({frame['refused']}), so there "
                f"is no anatomical frame in which to state a zone. "
                f"Every zone on this mesh is UNKNOWN.")
            for name in ZONE_NAMES}
        record["zone_report"] = None
        record["legacy_bands"] = None
        record["detached_components"] = None
        record["thresholds"] = evaluate_thresholds(record)
        return {"record": record, "world": None, "verts": verts,
                "faces": faces, "labels": labels}

    world = frame["world"]
    placement = frame["placement"]
    record["head_frame"] = {
        "resolved": True,
        "refused": None,
        "stated_front": stated_front,
        "stated_up": stated_up,
        "confidence": placement.get("normalization_confidence"),
        "scale": placement.get("scale"),
        "scale_basis": placement.get("scale_basis"),
        "world_bounds": placement.get("world_bounds"),
        "source_axes": placement.get("source_axes"),
        "operator_statement_note":
            "stated_front/stated_up are OPERATOR STATEMENTS, not "
            "measurements. They downgrade the frame to ESTIMATED.",
    }

    derived = derive_zones(world, labels=labels, slices=slices)
    zones = derived["zones"]
    record["zone_derivation"] = {
        key: value for key, value in derived.items()
        if key not in ("zones",)}
    record["zones"] = zones

    a, b, c = world[faces[:, 0]], world[faces[:, 1]], world[faces[:, 2]]
    centroids = (a + b + c) / 3.0
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    total_area = float(areas.sum())

    thin_mask = thin["_thin"] if thin is not None else None

    components = _component_world(world, faces, labels)
    largest = components[0]
    mesh_extent = float((world.max(axis=0) - world.min(axis=0)).max())
    area_threshold = area_fraction * largest["surface_area"]
    extent_limit = ambiguity_extent_fraction * mesh_extent

    detached = []
    for entry in components[1:]:
        longest = float(max(entry["extents"]))
        if entry["surface_area"] >= area_threshold:
            decision = "KEPT: at or above the cull's area threshold"
        elif longest > extent_limit:
            decision = ("KEPT and flagged AMBIGUOUS: small in area but "
                        "large in extent, which is what a torn ear "
                        "looks like. The rule is NOT widened.")
        else:
            decision = "REMOVED by the cull rule"
        centroid = np.asarray(entry["centroid"], dtype=np.float64)
        member = [name for name in ZONE_NAMES
                  if zones[name]["located"]
                  and bool(zone_mask(centroid[None, :],
                                     zones[name]["box"])[0])]
        touched = [name for name in ZONE_NAMES
                   if zones[name]["located"]
                   and box_intersects(entry["bounds"],
                                      zones[name]["box"])]
        detached.append({
            "component_id": entry["component_id"],
            "area_rank": entry["area_rank"],
            "faces": entry["faces"],
            "vertices": entry["vertices"],
            "surface_area": entry["surface_area"],
            "area_fraction_of_largest":
                entry["surface_area"] / largest["surface_area"],
            "area_fraction_of_surface":
                entry["surface_area"] / total_area if total_area else None,
            "longest_extent": longest,
            "extent_fraction_of_mesh": longest / mesh_extent,
            "centroid": entry["centroid"],
            "bounds": entry["bounds"],
            "is_closed": entry["is_closed"],
            "cull_decision": decision,
            "ambiguous": bool(decision.startswith("KEPT and flagged")),
            "zones": member,
            "zones_touched": touched,
            "zone_assignment_rule":
                "`zones` lists the zones whose box contains the "
                "component's own CENTROID. `zones_touched` lists the "
                "zones its BOUNDING BOX crosses, which is the stricter "
                "relation and the one the acceptance criteria are "
                "judged on. A component may belong to several zones or "
                "to none; two empty lists mean the instrument located "
                "the fragment but cannot give it an anatomical "
                "address, which is reported, not rounded to the "
                "nearest zone.",
        })

    record["detached_components"] = {
        "definition": mc.CONNECTIVITY_DEFINITIONS["VERTEX_CONNECTIVITY"],
        "count": len(detached),
        "cull_area_threshold": float(area_threshold),
        "cull_extent_limit": float(extent_limit),
        "total_area": float(sum(d["surface_area"] for d in detached)),
        "total_area_fraction_of_surface": (
            float(sum(d["surface_area"] for d in detached) / total_area)
            if total_area else None),
        "components": detached,
        "unaddressed": [d["area_rank"] for d in detached
                        if not d["zones"] and not d["zones_touched"]],
        "unaddressed_is":
            "components that neither sit in nor cross any named zone. "
            "The instrument located them and cannot give them an "
            "anatomical address; that is reported rather than rounded "
            "to the nearest zone.",
        "loose_area_fraction_of_surface": (
            float(sum(d["surface_area"] for d in detached
                      if d["cull_decision"].startswith("REMOVED"))
                  / total_area) if total_area else None),
        "loose_area_fraction_is":
            "the share of surface area the cull rule would REMOVE. It "
            "is the `loose %` column of the wave's published table, "
            "and it is a LOWER BOUND on the true loose share because "
            "the attached figure beside it is an upper bound.",
        "ambiguous_kept": [d["area_rank"] for d in detached
                           if d["ambiguous"]],
    }

    masks = zone_masks(centroids, zones)
    zone_report: dict = {}
    for name in ZONE_NAMES:
        entry = zones[name]
        if not entry["located"]:
            zone_report[name] = {
                "located": False,
                "unknown_reason": entry["unknown_reason"],
                "face_count": None, "area": None, "area_fraction": None,
                "thin_share": None,
                "detached_component_count": None,
                "detached_touching_count": None,
                "detached_area": None, "detached_area_fraction": None,
                "largest_detached_extent": None,
            }
            continue
        mask = masks[name]
        zone_area = float(areas[mask].sum())
        members = [d for d in detached if name in d["zones"]]
        touching = [d for d in detached if name in d["zones_touched"]]
        thin_share = None
        if thin_mask is not None and zone_area > 0:
            thin_share = float(areas[mask & thin_mask].sum() / zone_area)
        zone_report[name] = {
            "located": True,
            "unknown_reason": None,
            "box": entry["box"],
            "face_count": int(mask.sum()),
            "area": zone_area,
            "area_fraction": (zone_area / total_area
                              if total_area else None),
            "thin_share": thin_share,
            "thin_share_is": (
                "the share of THIS ZONE's area whose wall is under "
                f"{wall_fraction:.4g} of the mesh's longest extent. "
                "THIN IS NOT TORN -- an ear pinna is legitimately thin "
                "-- so this is an UPPER BOUND on damaged area."
                if thin_mask is not None else
                "UNKNOWN: no thickness was measured on this run."),
            "detached_component_count": len(members),
            "detached_component_count_is":
                "components whose CENTROID lies in this zone.",
            "detached_touching_count": len(touching),
            "detached_touching_count_is":
                "components whose BOUNDING BOX crosses this zone. This "
                "is the stricter relation and the one the acceptance "
                "criteria are judged on; the two counts differ exactly "
                "where a fragment straddles a boundary.",
            "detached_ranks": [d["area_rank"] for d in members],
            "detached_touching_ranks": [d["area_rank"]
                                        for d in touching],
            "detached_area": float(sum(d["surface_area"]
                                       for d in members)),
            "detached_area_fraction": (
                float(sum(d["surface_area"] for d in members)
                      / zone_area) if zone_area > 0 else None),
            "touching_area": float(sum(d["surface_area"]
                                       for d in touching)),
            "largest_detached_extent": (
                max(d["longest_extent"] for d in touching)
                if touching else None),
            "largest_detached_bounds": (
                max(touching, key=lambda d: d["longest_extent"])[
                    "bounds"] if touching else None),
        }

    zoned_any = np.zeros(len(faces), dtype=bool)
    for mask in masks.values():
        zoned_any |= mask
    record["zone_report"] = {
        "units": "the head world frame; areas in m^2",
        "total_area": total_area,
        "zones": zone_report,
        "unzoned": {
            "face_count": int((~zoned_any).sum()),
            "area": float(areas[~zoned_any].sum()),
            "area_fraction": (float(areas[~zoned_any].sum() / total_area)
                              if total_area else None),
            "note": "faces in no named zone. The zones are not a "
                    "partition and this is the proof of it.",
        },
    }

    legacy = mc.region_of(centroids, world)
    legacy_report = {}
    for name, mask in legacy.items():
        band_area = float(areas[mask].sum())
        entry = {"face_count": int(mask.sum()), "area": band_area}
        if thin_mask is not None:
            entry["thin_share"] = (
                float(areas[mask & thin_mask].sum() / band_area)
                if band_area > 0 else None)
        else:
            entry["thin_share"] = None
        legacy_report[name] = entry
    record["legacy_bands"] = {
        "definition": "the N2 bounding-box bands, UNCHANGED. Published "
                      "beside the new zones so the swap is auditable "
                      "rather than a replacement nobody can check.",
        "bands_are": "a STATED partition of the bounding box, NOT "
                     "measured anatomy",
        "bands": legacy_report,
    }

    record["thresholds"] = evaluate_thresholds(record)
    return {"record": record, "world": world, "verts": verts,
            "faces": faces, "labels": labels, "centroids": centroids,
            "areas": areas, "thin_mask": thin_mask,
            "components": components, "zone_masks": masks}


# =====================================================================
# 5. The EXPERIMENTAL N3 thresholds -- evaluated, never moved
# =====================================================================

#: Verbatim from `docs/afgen/WAVE-N3-DESIGN.md`. These are EXPERIMENTAL
#: N3 ACCEPTANCE THRESHOLDS, not factory doctrine. They are recorded
#: here as data so that a report carries the record it was judged
#: against, and so that a later wave can argue with the values instead
#: of guessing what they were.
#:
#: A threshold moved to let a candidate through is not a threshold. If
#: the evidence says one of these is poorly chosen, the evidence is
#: reported and the number stays.
N3_THRESHOLDS = (
    {"id": 1, "criterion": "solidity",
     "statement": "2V/A >= 10 mm",
     "measure": "solidity_gate.mean_wall_from_volume_mm",
     "limit": 10.0, "direction": "at_least", "units": "mm"},
    {"id": 2, "criterion": "thin fraction",
     "statement": "thin_area_fraction <= 0.20",
     "measure": "solidity_gate.thin_area_fraction",
     "limit": 0.20, "direction": "at_most", "units": "fraction"},
    {"id": 3, "criterion": "ear roots",
     "statement": "no detached component at ear_root_L or ear_root_R",
     "measure": "zone_report.ear_root_L/R.detached_touching_count",
     "limit": 0, "direction": "at_most", "units": "components"},
    {"id": 4, "criterion": "muzzle / jaw",
     "statement": "no detached component at muzzle or jaw",
     "measure": "zone_report.muzzle/jaw.detached_touching_count",
     "limit": 0, "direction": "at_most", "units": "components"},
    {"id": 5, "criterion": "ear band",
     "statement": "ear-band thin share <= 0.40",
     "measure": "legacy_bands.ear_band.thin_share",
     "limit": 0.40, "direction": "at_most", "units": "fraction"},
)

#: Criteria 6, 7 and 8 of the design contract are NOT evaluated here.
#: Framing belongs to the review-board lane, reproducibility to the
#: mesher-sweep lane, and the seed-replicate question cannot be
#: answered by measuring one mesh. Naming them keeps their absence a
#: decision instead of an oversight.
NOT_EVALUATED_HERE = {
    "6_framing": "review-fit camera coverage — owned by the "
                 "afgen-n3-review-board lane",
    "7_reproducibility": "deterministic regeneration — owned by the "
                         "afgen-n3-mesher-sweep lane, and asymmetric "
                         "between N3-M0 and N3-S0 by design",
    "8_not_a_fluke": "seed replicates — a property of a POPULATION of "
                     "runs, not of one mesh, so no single-mesh "
                     "measurement can answer it",
}


def _judge(value, limit, direction) -> tuple:
    if value is None:
        return None, "UNKNOWN: the measure is unavailable on this mesh"
    if direction == "at_least":
        return bool(value >= limit), None
    return bool(value <= limit), None


def evaluate_thresholds(record: dict) -> dict:
    """Evaluate criteria 1-5. Reports; does not gate and does not move.

    Every criterion returns one of `MET`, `NOT_MET` or `UNKNOWN`, and
    UNKNOWN is never counted as met. The verdict names the criteria it
    covers, because a bare ELIGIBLE over five of eight criteria would
    read as a clearance nobody granted.
    """
    gate = record.get("solidity_gate") or {}
    zone_report = (record.get("zone_report") or {}).get("zones") or {}
    legacy = ((record.get("legacy_bands") or {}).get("bands") or {})

    results = []
    for spec in N3_THRESHOLDS:
        if spec["id"] == 1:
            value = gate.get("mean_wall_from_volume_mm")
            detail = {"mean_wall_from_volume_mm": value,
                      "median_thickness_mm":
                          gate.get("median_thickness_mm"),
                      "agreement": gate.get("agreement", {}).get(
                          "verdict")}
        elif spec["id"] == 2:
            value = gate.get("thin_area_fraction")
            detail = {"thin_area_fraction": value,
                      "wall_fraction": gate.get("wall_fraction")}
        elif spec["id"] in (3, 4):
            names = (("ear_root_L", "ear_root_R") if spec["id"] == 3
                     else ("muzzle", "jaw"))
            counts, centroid_counts = {}, {}
            unknown = []
            for name in names:
                entry = zone_report.get(name) or {}
                if not entry.get("located"):
                    unknown.append(name)
                    counts[name] = centroid_counts[name] = None
                else:
                    counts[name] = entry.get("detached_touching_count")
                    centroid_counts[name] = entry[
                        "detached_component_count"]
            live = [c for c in counts.values() if c is not None]
            value = max(live) if live else None
            detail = {
                "per_zone": counts,
                "per_zone_by_centroid": centroid_counts,
                "unlocated": unknown,
                "judged_on":
                    "BOUNDING-BOX INTERSECTION, the stricter of the "
                    "two relations. A fragment whose centroid falls "
                    "just outside a zone but whose body crosses it is "
                    "AT that zone. `per_zone_by_centroid` is published "
                    "beside it so the two can be compared: they differ "
                    "exactly where a fragment straddles a boundary, "
                    "and N2-E's bilateral ear-root pair is the case "
                    "that would otherwise read as two clean ear roots.",
            }
            if unknown and live:
                detail["partial"] = (
                    f"{', '.join(unknown)} could not be located on this "
                    f"mesh, so this criterion is judged on the located "
                    f"zone(s) ALONE and cannot clear the unlocated "
                    f"one. It is reported as UNKNOWN.")
                value = None
        else:
            entry = legacy.get("ear_band") or {}
            value = entry.get("thin_share")
            detail = {"ear_band_thin_share": value,
                      "definition": "the ORIGINAL N2 `ear_band` tag, "
                                    "which is the definition this "
                                    "threshold was derived from. It is "
                                    "deliberately NOT re-based on the "
                                    "new ear_root zones: changing the "
                                    "measure and the threshold in one "
                                    "step would make the change "
                                    "unauditable."}
        met, why = _judge(value, spec["limit"], spec["direction"])
        results.append({
            **spec,
            "value": value,
            "status": "UNKNOWN" if met is None else
                      ("MET" if met else "NOT_MET"),
            "unknown_reason": why,
            "detail": detail,
        })

    met_count = sum(1 for r in results if r["status"] == "MET")
    unknown = [r["id"] for r in results if r["status"] == "UNKNOWN"]
    failed = [r["id"] for r in results if r["status"] == "NOT_MET"]
    if failed:
        verdict = "NOT_ELIGIBLE"
    elif unknown:
        verdict = "UNKNOWN"
    else:
        verdict = "ELIGIBLE_FOR_VISUAL_REVIEW_ON_CRITERIA_1_TO_5"
    return {
        "record_is": "EXPERIMENTAL N3 ACCEPTANCE THRESHOLDS, not "
                     "factory doctrine. Quoted verbatim from "
                     "docs/afgen/WAVE-N3-DESIGN.md and NOT modified by "
                     "this lane. A threshold moved to let a candidate "
                     "through is not a threshold.",
        "criteria": results,
        "met": met_count,
        "not_met": failed,
        "unknown": unknown,
        "verdict": verdict,
        "verdict_means":
            "criteria 1-5 ONLY. It approves nothing, promotes nothing "
            "and clears no character; it means at most that Gary's "
            "time is not being wasted. Gary is the visual gate.",
        "not_evaluated_here": dict(NOT_EVALUATED_HERE),
        "no_aggregate":
            "there is no blended solidity score and no PASS. Each "
            "criterion stands on its own measure.",
    }


# =====================================================================
# 6. Overlays -- numbers without a picture are how a wave loses Gary
# =====================================================================
#
# Rasterisation is done ENTIRELY by
# `afgen_candidate_render.render_columns`: plain verts and faces, the
# accepted pose cameras, Blender Workbench, `film_transparent=True` and
# RGBA out. No renderer is written here and that module is not edited.
# Everything below is alpha compositing of images that renderer
# produced, which is why every layer lines up to the pixel: they all
# come out of the SAME camera in the SAME call.
#
# `rc1g_challenger_render.build_boards` is deliberately NOT used: it
# carries a live unconditional `out.parent / out.parent.parent` join
# defect and is hard-wired to the procedural head.

#: Green is avoided throughout, exactly as the render module records:
#: the eyes, tiara gems, necklace pendant and smoke in the reference
#: are all saturated green, so a green marker over a green eye is
#: unreadable precisely where a reader needs to look.
ZONE_COLOURS = {
    "muzzle": (236, 96, 200),
    "jaw": (245, 148, 62),
    "ear_root_L": (86, 202, 236),
    "ear_root_R": (118, 142, 246),
    "neck_cut": (236, 222, 128),
}
FRAGMENT_COLOUR = (255, 74, 74)
MARKER_COLOUR = (255, 196, 60)
BACKDROP = (14, 14, 18)
INK = (232, 232, 232)
DIM = (150, 150, 150)

#: A zone tint is a wash, not a paint: the shaded mesh underneath must
#: stay readable or the overlay hides the thing it is annotating.
ZONE_TINT_ALPHA = 0.42

#: Marker solids are this share of the mesh's longest world extent.
#: The smallest real fragment measured on a neural candidate is under
#: one pixel at this render size; without a marker it is invisible, and
#: an invisible defect is one nobody argues with.
MARKER_SIZE_SHARE = 0.03

OVERLAY_VIEWS = {"front": "sheet_front", "profile": "sheet_profile"}


def marker_solids(centres: np.ndarray, size: float) -> tuple:
    """Octahedral markers at measured centroids. ANNOTATION ONLY.

    These are not part of any candidate. They are never written into a
    `.glb`, they are rendered in their own column, and the overlay
    legend names them as annotation. No candidate vertex is moved,
    added or removed by their existence.
    """
    centres = np.asarray(centres, dtype=np.float64).reshape(-1, 3)
    if not len(centres):
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    unit = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                     [0, -1, 0], [0, 0, 1], [0, 0, -1]],
                    dtype=np.float64) * float(size)
    tris = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                     [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]],
                    dtype=np.int64)
    verts = (centres[:, None, :] + unit[None, :, :]).reshape(-1, 3)
    faces = np.concatenate(
        [tris + 6 * index for index in range(len(centres))], axis=0)
    return verts, faces


def overlay_columns(outcome: dict) -> list:
    """The render columns one overlay needs, in painting order."""
    world = outcome["world"]
    faces = outcome["faces"]
    record = outcome["record"]
    if world is None:
        raise DefectMapError(
            "cannot build overlay columns without a head frame: "
            f"{record['head_frame'].get('refused')}")
    masks = outcome["zone_masks"]

    columns = [{"key": "mesh", "verts": world, "faces": faces,
                "layer": "MESH"}]
    for name in ZONE_NAMES:
        mask = masks.get(name)
        if mask is None or not mask.any():
            continue
        columns.append({"key": f"zone_{name}", "verts": world,
                        "faces": faces[mask], "layer": "ZONE",
                        "zone": name})

    labels = outcome["labels"]
    components = outcome["components"]
    detached_ids = [entry["component_id"] for entry in components[1:]]
    if detached_ids:
        face_label = labels[faces[:, 0]]
        mask = np.isin(face_label, detached_ids)
        if mask.any():
            columns.append({"key": "fragments", "verts": world,
                            "faces": faces[mask], "layer": "FRAGMENT"})
        extent = float((world.max(axis=0) - world.min(axis=0)).max())
        centres = np.array([entry["centroid"]
                            for entry in components[1:]],
                           dtype=np.float64)
        mverts, mfaces = marker_solids(
            centres, MARKER_SIZE_SHARE * extent)
        columns.append({"key": "markers", "verts": mverts,
                        "faces": mfaces, "layer": "MARKER"})
    return columns


def _composite(base: np.ndarray, layer: np.ndarray,
               colour: tuple, alpha: float) -> np.ndarray:
    """Paint `colour` where `layer`'s ALPHA channel says the render
    covered a pixel.

    ALPHA, never luma. The Workbench background is a vertical GRADIENT
    (0.377 luma at the top, 0.427 at the bottom), so luma thresholding
    cannot separate a dark mesh from a dark backdrop. `film_transparent`
    is on and the alpha channel is exact.
    """
    from factory.rc1 import pngio

    mask = pngio.alpha_channel(layer)
    if mask is None:
        raise DefectMapError(
            "a render came back without an alpha channel, so its "
            "silhouette cannot be read exactly. Refusing to guess one "
            "from luma: the Workbench backdrop is a gradient.")
    hit = mask > 0
    if not hit.any():
        return base
    tint = np.asarray(colour, dtype=np.float64)
    base = base.astype(np.float64)
    base[hit] = (1.0 - alpha) * base[hit] + alpha * tint
    return np.clip(base, 0, 255)


def compose_overlay(render_dir: Path, meta: dict, view: str,
                    columns: list, record: dict, *,
                    out_path: Path) -> dict:
    """One overlay PNG: shaded mesh, zone washes, fragments, markers,
    and a legend that names the rule behind every colour."""
    from factory.rc1 import pngio

    render_dir = Path(render_dir)
    renders = meta["renders"]
    mesh_png = render_dir / renders["mesh"][view]["path"]
    mesh_image = pngio.read_png(mesh_png)
    height, width = mesh_image.shape[:2]

    mesh_alpha = pngio.alpha_channel(mesh_image)
    if mesh_alpha is None:
        raise DefectMapError(f"{mesh_png} carries no alpha channel")
    canvas = np.zeros((height, width, 3), dtype=np.float64)
    canvas[:, :] = BACKDROP
    shaded = mesh_image[:, :, :3].astype(np.float64)
    hit = mesh_alpha > 0
    canvas[hit] = 0.35 * np.asarray(BACKDROP, dtype=np.float64) + \
        0.65 * shaded[hit]

    legend = []
    for column in columns:
        if column["layer"] == "ZONE":
            name = column["zone"]
            layer = pngio.read_png(
                render_dir / renders[column["key"]][view]["path"])
            canvas = _composite(canvas, layer, ZONE_COLOURS[name],
                                ZONE_TINT_ALPHA)
            legend.append((ZONE_COLOURS[name],
                           _legend_rule(name, record)))
    for column in columns:
        if column["layer"] == "FRAGMENT":
            layer = pngio.read_png(
                render_dir / renders[column["key"]][view]["path"])
            canvas = _composite(canvas, layer, FRAGMENT_COLOUR, 0.95)
            detached = record["detached_components"]
            legend.append((FRAGMENT_COLOUR, (
                f"DETACHED x{detached['count']} - rule: shares NO "
                f"vertex with the largest component (VERTEX "
                f"CONNECTIVITY). {len(detached['unaddressed'])} of them "
                f"fall in no named zone and are reported unaddressed, "
                f"not rounded to the nearest one.")))
        elif column["layer"] == "MARKER":
            layer = pngio.read_png(
                render_dir / renders[column["key"]][view]["path"])
            canvas = _composite(canvas, layer, MARKER_COLOUR, 0.9)
            legend.append((MARKER_COLOUR, (
                f"MARKER - annotation only: a solid "
                f"{MARKER_SIZE_SHARE:.0%} of the mesh extent at each "
                f"fragment centroid, so a sub-pixel speck is still "
                f"visible. It is NOT candidate geometry and no vertex "
                f"was moved to place it.")))

    for name in ZONE_NAMES:
        entry = record["zones"][name]
        if not entry["located"]:
            legend.append((DIM, f"{name} UNKNOWN - "
                                f"{entry['unknown_reason']}"))

    gate = record["solidity_gate"]
    header = [
        f"AFGEN N3 DEFECT MAP   {record['label']}   {view.upper()}",
        f"{record['source_sha256']}",
        f"2V/A {_mm(gate.get('mean_wall_from_volume_mm'))}   "
        f"median wall {_mm(gate.get('median_thickness_mm'))}   "
        f"thin {_frac(gate.get('thin_area_fraction'))} (UPPER BOUND)   "
        f"detached {record['detached_components']['count']}   "
        f"criteria 1-5: {record['thresholds']['verdict']}",
        f"zone boundaries are derived from THIS mesh's own measured "
        f"extremes. +X = CHARACTER LEFT, so in this "
        f"{'FRONTAL view the character-left side is on the VIEWER RIGHT'
           if view == 'sheet_front' else
           'view read the side from the camera, not from the image'}.",
        "MEASURES ONLY. Approves nothing, promotes nothing, clears no "
        "character. Gary is the visual gate.",
    ]
    out = _frame_with_text(canvas, header, legend)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pngio.write_png(out_path, out.astype(np.uint8))
    return {"path": str(out_path), "view": view,
            "resolution": [int(out.shape[1]), int(out.shape[0])],
            "legend": [text for _colour, text in legend]}


def _mm(value) -> str:
    return "UNKNOWN" if value is None else f"{value:.3f}mm"


def _frac(value) -> str:
    return "UNKNOWN" if value is None else f"{value:.4f}"


#: The overlay canvas is wider than the render on purpose. A legend
#: that names the rule behind a colour is useless if the sentence runs
#: off the right edge, and Wave G's lesson was that evidence nobody can
#: read is evidence nobody argues with.
OVERLAY_WIDTH = 1024

#: Title at scale 2, prose at scale 1. 6*scale pixels per glyph.
TITLE_SCALE = 2
BODY_SCALE = 1


def _wrap(text: str, columns: int) -> list:
    """Greedy wrap to a character budget. Never truncates."""
    words = " ".join(str(text).split()).split(" ")
    lines, current = [], ""
    for word in words:
        while len(word) > columns:
            if current:
                lines.append(current)
                current = ""
            lines.append(word[:columns])
            word = word[columns:]
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= columns:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _frame_with_text(canvas: np.ndarray, header: list,
                     legend: list) -> np.ndarray:
    """Header above the picture, legend below it, drawn with the render
    module's own glyph routine so the type matches every other board in
    this project.

    Every line is WRAPPED to the canvas, never clipped. A legend that
    ends in a half-word is a legend a reader has to guess at.
    """
    pad = acr.PAD
    height, width = canvas.shape[:2]
    out_width = max(OVERLAY_WIDTH, width + 2 * pad)
    columns_title = (out_width - 2 * pad) // (6 * TITLE_SCALE)
    columns_body = (out_width - 2 * pad) // (6 * BODY_SCALE)

    title = _wrap(header[0], columns_title)
    body = [line for entry in header[1:]
            for line in _wrap(entry, columns_body)]
    legend_lines = [(colour, line) for colour, text in legend
                    for line in _wrap(text, columns_body)]

    title_h = 7 * TITLE_SCALE + 6
    body_h = 7 * BODY_SCALE + 5
    top = pad + title_h * len(title) + body_h * len(body) + pad
    bottom = pad + body_h * len(legend_lines) + pad

    out = np.zeros((top + height + bottom, out_width, 3),
                   dtype=np.float64)
    out[:, :] = BACKDROP
    left = (out_width - width) // 2
    out[top:top + height, left:left + width] = canvas

    y = pad
    for line in title:
        acr._draw_text(out, pad, y, acr.drawable_text(line), INK,
                       scale=TITLE_SCALE)
        y += title_h
    for line in body:
        acr._draw_text(out, pad, y, acr.drawable_text(line), DIM,
                       scale=BODY_SCALE)
        y += body_h
    y = top + height + pad
    for colour, line in legend_lines:
        acr._draw_text(out, pad, y, acr.drawable_text(line), colour,
                       scale=BODY_SCALE)
        y += body_h
    return out


def render_overlays(outcome: dict, out_dir, *,
                    views: dict | None = None,
                    root: Path | None = None) -> dict:
    """Render and compose every overlay for one measured candidate."""
    record = outcome["record"]
    label = record["label"]
    out_dir = Path(out_dir)
    views = dict(views or OVERLAY_VIEWS)
    columns = overlay_columns(outcome)
    work = out_dir / "_render" / label
    meta = acr.render_columns(
        [{"key": column["key"], "verts": column["verts"],
          "faces": column["faces"]} for column in columns],
        list(views.values()), work, root=root)
    produced = {}
    for short, view in views.items():
        produced[short] = compose_overlay(
            work / "renders", meta, view, columns, record,
            out_path=out_dir / f"{label}_{short}.png")
    # The .npz hand-off files are pure intermediates -- a 1.09 M-face
    # column is ~20 MB of them per mesh -- and they are regenerable
    # from the same tracked code and the same input hash. The render
    # job, the render metadata and the per-column PNGs stay.
    for npz in (work / "renders").glob("*.npz"):
        npz.unlink()
    return {
        "label": label,
        "blender": meta.get("blender"),
        "engine": meta.get("engine"),
        "columns": [{"key": column["key"], "layer": column["layer"],
                     "faces": int(len(column["faces"]))}
                    for column in columns],
        "overlays": produced,
        "rasteriser":
            "afgen_candidate_render.render_columns -- Blender "
            "Workbench, film_transparent=True, RGBA. Every layer comes "
            "from the SAME camera in the SAME call, which is why they "
            "line up to the pixel. No renderer is written in this "
            "module and that one is not edited.",
    }


# =====================================================================
# 7. The population report
# =====================================================================
#
# `docs/afgen/WAVE-N3-DESIGN.md` publishes four numbers for each of the
# seven meshes this project has produced, and the whole wave rests on
# them. This lane re-measures them with the SAME primitives and
# publishes the comparison, because "we replaced the instrument and all
# the numbers still agree" is a claim that has to be checkable.
#
# The table is quoted here as DATA, not paraphrased. A number retyped
# into prose stops being auditable the first time somebody edits the
# prose.

PUBLISHED_N2_TABLE = {
    "N2-A": {"mean_wall_mm": 2.681, "thin_pct": 99.00,
             "ear_band_thin_pct": None, "loose_pct": 0.0745},
    "N2-B": {"mean_wall_mm": 2.715, "thin_pct": 98.87,
             "ear_band_thin_pct": 99.07, "loose_pct": 0.1990},
    "N2-C": {"mean_wall_mm": 3.197, "thin_pct": 89.85,
             "ear_band_thin_pct": 81.96, "loose_pct": 0.1643},
    "N2-D": {"mean_wall_mm": 3.197, "thin_pct": 89.85,
             "ear_band_thin_pct": 81.96, "loose_pct": 0.1643},
    "N2-E": {"mean_wall_mm": 2.951, "thin_pct": 92.61,
             "ear_band_thin_pct": 89.50, "loose_pct": 0.0115},
    "N1-A": {"mean_wall_mm": 2.704, "thin_pct": 99.05,
             "ear_band_thin_pct": None, "loose_pct": 0.00},
    "N1-B": {"mean_wall_mm": 38.496, "thin_pct": 15.92,
             "ear_band_thin_pct": None, "loose_pct": 0.14},
}

#: How close a re-measurement must land to be called UNCHANGED: it must
#: round to the published figure AT THE PRECISION IT WAS PUBLISHED AT.
#:
#: This is exact rather than a tolerance, and it is the only comparison
#: that is fair to the table. The published `loose %` for N1-B is
#: `0.14` -- two decimal places, two significant figures. The
#: re-measurement is 0.1425, which rounds to 0.14 and is therefore the
#: same number; a flat 0.5% relative tolerance calls it MOVED and
#: reports a regression that is nothing but the original rounding.
BASELINE_COMPARED_AT = ("the precision the figure was published at: a "
                        "re-measurement is UNCHANGED when it rounds to "
                        "the published value at the published number "
                        "of decimal places")


def _published_decimals(value: float) -> int:
    """Decimal places in a published figure, from how it was written."""
    text = repr(float(value))
    if "e" in text or "E" in text:      # pragma: no cover - not in table
        return 12
    return len(text.split(".")[1].rstrip("0")) if "." in text else 0


def _baseline_check(label: str, measured: dict) -> dict:
    """Did re-measuring move a number the wave rests on?"""
    published = PUBLISHED_N2_TABLE.get(label)
    if published is None:
        return {"published": None,
                "verdict": "NO_PUBLISHED_ROW",
                "note": f"{label} does not appear in the published "
                        f"table, so there is nothing to compare."}
    rows, moved = {}, []
    for key, value in (
            ("mean_wall_mm", measured.get("mean_wall_from_volume_mm")),
            ("thin_pct", None if measured.get("thin_area_fraction")
             is None else measured["thin_area_fraction"] * 100.0),
            ("ear_band_thin_pct",
             None if measured.get("ear_band_thin_share") is None
             else measured["ear_band_thin_share"] * 100.0),
            ("loose_pct", None if measured.get("loose_area_fraction")
             is None else measured["loose_area_fraction"] * 100.0)):
        expected = published[key]
        row = {"published": expected, "measured": value}
        if expected is None:
            row["verdict"] = "NOT_PUBLISHED"
        elif value is None:
            row["verdict"] = "NOT_MEASURED"
        else:
            decimals = _published_decimals(expected)
            rounded = round(value, decimals)
            delta = value - expected
            row["delta"] = delta
            row["relative_delta"] = (delta / expected
                                     if expected else None)
            row["published_decimals"] = decimals
            row["measured_rounded_to_published_precision"] = rounded
            within = rounded == expected
            row["verdict"] = "UNCHANGED" if within else "MOVED"
            if not within:
                moved.append(key)
        rows[key] = row
    return {
        "published": published,
        "rows": rows,
        "moved": moved,
        "verdict": "UNCHANGED" if not moved else "MOVED",
        "compared_at": BASELINE_COMPARED_AT,
        "why_this_matters":
            "every N1 and N2 figure this wave rests on was taken with "
            "these primitives. A silent change to one of them would "
            "invalidate the comparison the wave is built on, so the "
            "re-measurement is published beside the original rather "
            "than replacing it.",
    }


def population_row(record: dict) -> dict:
    """One compact row: the free measures, the new zones, the old
    bands, and the criteria -- all beside each other."""
    gate = record["solidity_gate"]
    detached = record.get("detached_components") or {}
    zone_report = ((record.get("zone_report") or {}).get("zones")
                   or {})
    legacy = ((record.get("legacy_bands") or {}).get("bands") or {})
    ear_band = (legacy.get("ear_band") or {}).get("thin_share")

    measured = {
        "label": record["label"],
        "source": record["source"],
        "source_sha256": record["source_sha256"],
        "vertices": gate["vertices"],
        "faces": gate["faces"],
        "mean_wall_from_volume_mm": gate.get("mean_wall_from_volume_mm"),
        "mean_wall_from_volume_source_units":
            gate.get("mean_wall_from_volume"),
        "median_thickness_mm": gate.get("median_thickness_mm"),
        "agreement": (gate.get("agreement") or {}).get("verdict"),
        "agreement_ratio": (gate.get("agreement") or {}).get("ratio"),
        "thin_area_fraction": gate.get("thin_area_fraction"),
        "is_watertight": gate.get("is_watertight"),
        "boundary_edges": gate.get("boundary_edges"),
        "non_manifold_edges": gate.get("non_manifold_edges"),
        "degenerate_faces": gate.get("degenerate_faces"),
        "vertex_components":
            gate["connectivity"]["VERTEX_CONNECTIVITY"]["count"],
        "manifold_edge_shells":
            gate["connectivity"]["MANIFOLD_EDGE_ADJACENCY"]["count"],
        "detached_components": detached.get("count"),
        "loose_area_fraction":
            detached.get("loose_area_fraction_of_surface"),
        "ear_band_thin_share": ear_band,
    }
    measured["zones"] = {
        name: {
            "located": entry["located"],
            "detached": entry["detached_component_count"],
            "detached_touching": entry["detached_touching_count"],
            "thin_share": entry["thin_share"],
            "area_fraction": entry["area_fraction"],
            "unknown_reason": entry["unknown_reason"],
        } for name, entry in zone_report.items()
    } or {name: {"located": False, "detached": None,
                 "detached_touching": None, "thin_share": None,
                 "area_fraction": None,
                 "unknown_reason": record["zones"][name][
                     "unknown_reason"]}
          for name in ZONE_NAMES}
    measured["legacy_bands"] = {
        name: {"thin_share": entry.get("thin_share"),
               "area": entry.get("area")}
        for name, entry in legacy.items()}
    measured["criteria"] = {
        str(criterion["id"]): {"status": criterion["status"],
                               "value": criterion["value"]}
        for criterion in record["thresholds"]["criteria"]}
    measured["verdict"] = record["thresholds"]["verdict"]
    measured["baseline_check"] = _baseline_check(record["label"],
                                                 measured)
    return measured


def solidity_report(records: dict) -> dict:
    """The whole population, with the new zones beside the old bands."""
    rows = [population_row(record)
            for _label, record in sorted(records.items())]
    moved = [row["label"] for row in rows
             if row["baseline_check"]["verdict"] == "MOVED"]
    return {
        "defectmap_version": DEFECTMAP_VERSION,
        "meshclean_version": mc.MESHCLEAN_VERSION,
        "solidity_gate_version": mc.SOLIDITY_GATE_VERSION,
        "approves": APPROVES,
        # The original threshold record, kept intact in the output
        # exactly as the brief requires, so a reader can argue with the
        # values without having to go and find the design document.
        "thresholds_record": {
            "record_is": "EXPERIMENTAL N3 ACCEPTANCE THRESHOLDS, not "
                         "factory doctrine, quoted verbatim from "
                         "docs/afgen/WAVE-N3-DESIGN.md and NOT "
                         "modified by this lane.",
            "criteria": [dict(spec) for spec in N3_THRESHOLDS],
            "not_evaluated_here": dict(NOT_EVALUATED_HERE),
        },
        "population": rows,
        "baseline": {
            "published_table": PUBLISHED_N2_TABLE,
            "published_in": "docs/afgen/WAVE-N3-DESIGN.md",
            "meshes_whose_numbers_moved": moved,
            "verdict": "UNCHANGED" if not moved else "MOVED",
        },
        "columns_are": {
            "mean_wall_from_volume_mm":
                "2V/A in the head world frame. FREE -- no neighbour "
                "search. Valid only for a closed, coherently wound "
                "surface; read `is_watertight` beside it.",
            "median_thickness_mm":
                "the independent per-face wall measurement. Needs a "
                "neighbour search and needs no closure, which is why "
                "the two are reported together.",
            "thin_area_fraction":
                "area share whose wall is under 1% of the mesh's "
                "longest extent. UPPER BOUND on damage: thin is not "
                "torn, and an ear pinna is legitimately thin.",
            "loose_area_fraction":
                "area share the cull rule would remove. LOWER BOUND on "
                "the true loose share.",
            "zones": "the NEW named zones, each located from this "
                     "mesh's own extremes or UNKNOWN.",
            "legacy_bands": "the OLD N2 bounding-box bands, unchanged, "
                            "so the swap is auditable.",
            "mm_carry_an_assumption":
                "every mm figure is source units times the frame's "
                "scale, and for a head-only candidate that scale is "
                "the procedural head datum -- a STATED ASSUMPTION, not "
                "a measurement of the candidate. Area FRACTIONS carry "
                "no such assumption.",
        },
        "no_aggregate":
            "there is no blended score, no ranking and no champion "
            "pick in this table. Each column stands on its own "
            "measure, and the verdict covers criteria 1-5 only.",
    }


def overlay_index(records: dict, overlays: dict) -> str:
    """`INDEX.md`: what each picture shows and what it does not."""
    lines = [
        "# AFGEN N3 lane C — defect overlays",
        "",
        "One picture per mesh per view. Each shows the candidate's own",
        "shaded silhouette, the named zones as colour washes, every",
        "detached component in red, and an amber ANNOTATION marker at",
        "each fragment centroid so a sub-pixel speck is still visible.",
        "",
        "Rasterised by `afgen_candidate_render.render_columns` "
        "(Blender Workbench,",
        "`film_transparent=True`, RGBA). Every layer of one overlay "
        "comes out of the",
        "SAME camera in the SAME call, which is why they line up to "
        "the pixel. No",
        "renderer is written in this lane and that module is not "
        "edited.",
        "",
        "**+X is CHARACTER LEFT.** In a FRONTAL view the character's "
        "left side appears",
        "on the VIEWER'S RIGHT. A coordinate is meaningless without "
        "its view.",
        "",
        "These are MEASUREMENTS. They approve nothing, promote "
        "nothing and clear no",
        "character. **Gary is the visual gate.**",
        "",
        "| overlay | 2V/A | thin (upper bound) | detached | zones "
        "located | criteria 1-5 |",
        "|---|---|---|---|---|---|",
    ]
    for label in sorted(records):
        record = records[label]
        gate = record["solidity_gate"]
        located = [name for name in ZONE_NAMES
                   if record["zones"][name]["located"]]
        detached = (record.get("detached_components") or {}).get("count")
        for view in sorted(overlays.get(label, {})
                           .get("overlays", {})):
            lines.append(
                f"| `{label}_{view}.png` | "
                f"{_mm(gate.get('mean_wall_from_volume_mm'))} | "
                f"{_frac(gate.get('thin_area_fraction'))} | "
                f"{detached if detached is not None else 'UNKNOWN'} | "
                f"{len(located)}/5 | "
                f"{record['thresholds']['verdict']} |")
    lines += ["", "## Zones that could not be located", ""]
    for label in sorted(records):
        record = records[label]
        missing = [(name, record["zones"][name]["unknown_reason"])
                   for name in ZONE_NAMES
                   if not record["zones"][name]["located"]]
        if not missing:
            lines.append(f"- **{label}** — all five zones located.")
            continue
        lines.append(f"- **{label}**")
        for name, reason in missing:
            lines.append(f"  - `{name}` — {' '.join(reason.split())}")
    lines += [
        "",
        "An UNKNOWN zone is drawn nowhere and reported as absent. It "
        "is never guessed,",
        "never defaulted to zero, and never merged into a "
        "neighbouring zone.",
        "",
    ]
    return "\n".join(lines)


# =====================================================================
# 8. CLI
# =====================================================================


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="AFGEN N3 lane C: address a candidate's damage by "
                    "named anatomical zone and draw it. Approves "
                    "nothing.")
    parser.add_argument("glb", nargs="+")
    parser.add_argument("--label", action="append", default=None)
    parser.add_argument("--out-dir", required=True)
    # `--stated-front=-Y` -- the `=` form. A bare `-Y` is read by
    # argparse as a flag, and `none` means "state nothing", which is
    # what a mesh that measures its own frame needs.
    parser.add_argument("--stated-front", action="append", default=None)
    parser.add_argument("--stated-up", action="append", default=None)
    parser.add_argument("--slices", type=int, default=DEFAULT_SLICES)
    parser.add_argument("--wall-fraction", type=float,
                        default=mc.DEFAULT_WALL_FRACTION)
    parser.add_argument("--chunk", type=int, default=mc.WALL_CHUNK)
    parser.add_argument("--no-thickness", action="store_true")
    parser.add_argument("--no-overlays", action="store_true")
    args = parser.parse_args(argv)

    labels = args.label or [Path(p).stem for p in args.glb]
    if len(labels) != len(args.glb):
        parser.error("--label must be given once per input .glb")

    def _axes(values, flag):
        if values is None:
            return [None] * len(args.glb)
        if len(values) != len(args.glb):
            parser.error(f"{flag} must be given once per input .glb")
        return [None if v.lower() == "none" else v for v in values]

    fronts = _axes(args.stated_front, "--stated-front")
    ups = _axes(args.stated_up, "--stated-up")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records, overlays = {}, {}
    for label, glb, front, up in zip(labels, args.glb, fronts, ups):
        outcome = defect_map(glb, stated_front=front, stated_up=up,
                             wall_fraction=args.wall_fraction,
                             slices=args.slices, chunk=args.chunk,
                             measure_thickness=not args.no_thickness,
                             label=label)
        records[label] = outcome["record"]
        if not args.no_overlays and outcome["world"] is not None:
            overlays[label] = render_overlays(
                outcome, out_dir / "overlays")
    payload = {
        "defectmap_version": DEFECTMAP_VERSION,
        "approves": APPROVES,
        "meshes": records,
        "overlays": overlays,
    }
    (out_dir / "defect_map.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float),
        encoding="utf-8")
    (out_dir / "solidity_report.json").write_text(
        json.dumps(solidity_report(records), indent=2, sort_keys=True,
                   default=float),
        encoding="utf-8")
    if overlays:
        index = out_dir / "overlays" / "INDEX.md"
        index.parent.mkdir(parents=True, exist_ok=True)
        index.write_text(overlay_index(records, overlays),
                         encoding="utf-8")
    return 0


def _legend_rule(name: str, record: dict) -> str:
    """One legend line: the zone, the RULE that drew it, its numbers."""
    zone = ((record.get("zone_report") or {}).get("zones") or {}).get(
        name) or {}
    count = zone.get("detached_component_count")
    thin = zone.get("thin_share")
    share = zone.get("area_fraction")
    return (f"{name.upper()} - rule: {ZONE_RULES[name]}. "
            f"{count if count is not None else '?'} detached component"
            f"{'' if count == 1 else 's'}, "
            f"{_frac(share)} of surface area, thin share {_frac(thin)} "
            f"(UPPER BOUND: thin is not torn).")


if __name__ == "__main__":   # pragma: no cover - CLI
    raise SystemExit(main())
