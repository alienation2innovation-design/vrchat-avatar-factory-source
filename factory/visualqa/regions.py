"""Region -> reference map: which picture governs which piece of the arm.

The brief asks for twelve regions — shoulder, deltoid, bicep, tricep,
elbow, forearm, wrist, palm, thumb, Index, Middle, Little. Two of them
are not `LimbRegion` members and one `LimbRegion` member is missing from
them, so this module RESOLVES the human list onto the canonical set
rather than adding regions the rest of the repository does not have.

    bicep   -> upper_arm, ANTERIOR
    tricep  -> upper_arm, POSTERIOR
    axilla  -> added back; it is one of the four declared REFERENCE GAPS
               and a gap that is not in the region map cannot be flagged
               in the packet

**The aspect is not decoration.** The limb authority contract's own
grant notes forbid pooling the two masses: "the back owns the POSTERIOR
mass at a station (the triceps belly); the ANTERIOR mass at the same
station is granted to sheet_front_arm_r and the two must not be pooled —
they are different muscles, and docs/r10 section 5.3 requires a groove
between them". A region map that collapsed bicep and tricep into one
`upper_arm` row would licence exactly that pooling, silently.

WHERE EACH HALF COMES FROM

The DRAWN half is derived live from `factory.limbref.authority`, which
reads the committed `contracts/reference/zyvrax-limb-authority.json`.
Nothing here transcribes a grant.

The RENDERED half comes from `cameraplan`, i.e. from Z2-R's committed
camera plan. It is DERIVED evidence by construction — a generated view
of the approved original — and under `_gate_eligible` a DERIVED value
cannot drive a gate. It is in the packet because a human can look at it,
not because it grounds anything.
"""

from __future__ import annotations

from factory.limbref.authority import authority_of, regions_with_no_primary_view
from factory.visualqa import cameraplan
from factory.visualqa.contracts import (
    Aspect,
    Authority,
    BRIEF_REGION_ORDER,
    BriefRegion,
    GroundingState,
    LimbRegion,
    LimbViewId,
    VisualQAError,
    digest,
)

REGION_MAP_VERSION = "af-visualqa-region-map-0.1.0"

__all__ = [
    "REGION_MAP_VERSION", "RESOLUTION", "ASPECT_OWNING_SHEET_VIEWS",
    "ASPECT_OWNING_RENDER_SUFFIXES", "canonical_of", "aspect_of",
    "sheet_views_for", "rendered_views_for", "grounding_of", "row",
    "region_map", "region_map_digest",
]


#: brief name -> (canonical region, aspect, why this resolution)
RESOLUTION: dict = {
    BriefRegion.SHOULDER: (
        LimbRegion.SHOULDER, Aspect.WHOLE,
        "a canonical region; the girdle, not the cap"),
    BriefRegion.DELTOID: (
        LimbRegion.DELTOID, Aspect.WHOLE,
        "a canonical region. The concept sheet is PRIMARY here per "
        "Gary's ruling, and the approved master cannot state cap depth "
        "at all: it has no armature, therefore no joint separation, "
        "therefore MASTER_DELTOID_CAP_DEPTH = UNRESOLVED"),
    BriefRegion.AXILLA: (
        LimbRegion.AXILLA, Aspect.WHOLE,
        "NOT in the brief's twelve. Added because it is a declared "
        "REFERENCE GAP that must appear in the packet"),
    BriefRegion.BICEP: (
        LimbRegion.UPPER_ARM, Aspect.ANTERIOR,
        "there is no `bicep` LimbRegion. The anterior mass of the upper "
        "arm at a station, which the front and profile views own"),
    BriefRegion.TRICEP: (
        LimbRegion.UPPER_ARM, Aspect.POSTERIOR,
        "there is no `tricep` LimbRegion. The posterior mass at the "
        "same station, which the BACK views own and which must never be "
        "pooled with the anterior mass"),
    BriefRegion.ELBOW: (
        LimbRegion.ELBOW, Aspect.WHOLE,
        "a canonical region. The supracondylar minimum lives here and "
        "the approved master does not have one: its deepest narrowing "
        "over 450 mm of arm is 4.6 percent, at the shoulder end, "
        "against the 33.7 percent the spec's own table requires just "
        "above the elbow"),
    BriefRegion.FOREARM: (
        LimbRegion.FOREARM, Aspect.WHOLE, "a canonical region"),
    BriefRegion.WRIST: (
        LimbRegion.WRIST, Aspect.WHOLE,
        "a canonical region and a declared REFERENCE GAP: the cuff is "
        "welded into the single shell at 1 micron, so the 0.10 m "
        "maximum in the master's profile is the CUFF and the "
        "anatomical wrist beneath it may not exist as a surface"),
    BriefRegion.PALM: (
        LimbRegion.PALM, Aspect.WHOLE,
        "a canonical region, and the one entry on the no-reference list "
        "that an artefact already in this repository could close: "
        "hand_palmar_l exists because Z2-R pointed a camera at it"),
    BriefRegion.THUMB: (
        LimbRegion.THUMB, Aspect.WHOLE,
        "a canonical region and a declared REFERENCE GAP. The banner is "
        "thumb-opposition INTENT only and may not define geometry"),
    BriefRegion.INDEX: (
        LimbRegion.INDEX, Aspect.WHOLE,
        "a canonical region and part of the individual-finger-geometry "
        "REFERENCE GAP"),
    BriefRegion.MIDDLE: (
        LimbRegion.MIDDLE, Aspect.WHOLE,
        "a canonical region and part of the individual-finger-geometry "
        "REFERENCE GAP"),
    BriefRegion.LITTLE: (
        LimbRegion.LITTLE, Aspect.WHOLE,
        "a canonical region and part of the individual-finger-geometry "
        "REFERENCE GAP"),
}

#: Which drawn views own which face of the upper arm. Front owns the
#: anterior mass, back owns the posterior mass, and the profile owns
#: DEPTH — it shows both contours in one view, which is not the same as
#: pooling them into one radius.
ASPECT_OWNING_SHEET_VIEWS: dict = {
    Aspect.ANTERIOR: frozenset({
        LimbViewId.SHEET_FRONT_ARM_R, LimbViewId.SHEET_FRONT_ARM_L,
        LimbViewId.SHEET_PROFILE_ARM_L}),
    Aspect.POSTERIOR: frozenset({
        LimbViewId.SHEET_BACK_ARM_R, LimbViewId.SHEET_BACK_ARM_L,
        LimbViewId.SHEET_PROFILE_ARM_L}),
    Aspect.LATERAL: frozenset({
        LimbViewId.SHEET_FRONT_ARM_R, LimbViewId.SHEET_FRONT_ARM_L,
        LimbViewId.SHEET_BACK_ARM_R, LimbViewId.SHEET_BACK_ARM_L}),
}

#: The same split on the RENDERED side, by view-id suffix. `_lateral_`
#: views are in both lists because an outside-in camera sees both
#: contours; the plan separately marks their alpha body-contaminated.
ASPECT_OWNING_RENDER_SUFFIXES: dict = {
    Aspect.ANTERIOR: ("anterior", "lateral", "palmar"),
    Aspect.POSTERIOR: ("posterior", "lateral", "dorsal"),
    Aspect.LATERAL: ("lateral", "coronal"),
}


def _brief(region) -> BriefRegion:
    if isinstance(region, BriefRegion):
        return region
    try:
        return BriefRegion(str(region))
    except ValueError as exc:
        raise VisualQAError(
            f"{region!r} is not one of the packet's regions: "
            f"{', '.join(r.value for r in BRIEF_REGION_ORDER)}") from exc


def canonical_of(region) -> LimbRegion:
    return RESOLUTION[_brief(region)][0]


def aspect_of(region) -> Aspect:
    return RESOLUTION[_brief(region)][1]


def sheet_views_for(region) -> tuple[tuple[str, str], ...]:
    """Every drawn view granting this region, with its authority.

    `RESTRICTED_DIAGNOSTIC` grants are included and labelled rather than
    filtered out: the packet's job is to show a human what exists and
    what it is worth, and a view silently dropped is a view nobody can
    argue with. `sheet_closeup_shoulder` is the case that matters — its
    panel is captioned HEAD & SHOULDER CLOSE-UP and contains no shoulder
    anatomy at all, only a collar, a necklace, a pendant and a robe.
    """
    brief = _brief(region)
    canonical, aspect, _ = RESOLUTION[brief]
    allowed = ASPECT_OWNING_SHEET_VIEWS.get(aspect)
    out = []
    for view in LimbViewId:
        if allowed is not None and view not in allowed:
            continue
        out.append((view.value, authority_of(view, canonical).value))
    return tuple(out)


def rendered_views_for(region) -> tuple[str, ...]:
    """Z2-R views showing this region, filtered by aspect."""
    brief = _brief(region)
    canonical, aspect, _ = RESOLUTION[brief]
    views = cameraplan.views_for_region(canonical.value)
    suffixes = ASPECT_OWNING_RENDER_SUFFIXES.get(aspect)
    if suffixes is None:
        return views
    return tuple(v for v in views if any(s in v for s in suffixes))


def grounding_of(region) -> GroundingState:
    """Did anybody have a picture of this before it was modelled?

    Derived from the live authority contract, never asserted: a region
    is GROUNDED when some drawn view grants it PRIMARY, DERIVED_ONLY
    when only a generated view of the approved original shows it, and a
    REFERENCE_GAP otherwise. `regions_with_no_primary_view()` is the
    limbref contract's own answer and this cross-checks against it.
    """
    brief = _brief(region)
    canonical = RESOLUTION[brief][0]
    has_primary = any(a == Authority.PRIMARY.value
                      for _, a in sheet_views_for(brief))
    gapped = canonical in regions_with_no_primary_view()
    if has_primary and gapped:
        raise VisualQAError(
            f"{brief.value}: the authority contract says {canonical.value} "
            "has no primary view, but a PRIMARY grant was found for it. "
            "One of the two is stale and this package will not pick.")
    if has_primary:
        return GroundingState.GROUNDED
    # A DIAGNOSTIC_ONLY view does not make a region DERIVED_ONLY.
    # `axilla_apose_l` is the live case: it is a real rendered picture
    # of the axilla and nothing may cite it, because the master's 44 deg
    # abduction shows more axilla than any artwork — it is the shape of
    # an axilla at an abduction nobody designed. Counting it would move
    # `axilla` off REFERENCE_GAP on the strength of evidence its own
    # author forbade citing.
    citable = [v for v in rendered_views_for(brief)
               if v not in cameraplan.DIAGNOSTIC_ONLY_VIEWS]
    if citable:
        return GroundingState.DERIVED_ONLY
    return GroundingState.REFERENCE_GAP


def row(region) -> dict:
    brief = _brief(region)
    canonical, aspect, why = RESOLUTION[brief]
    rendered = rendered_views_for(brief)
    return {
        "region": brief.value,
        "canonical_region": canonical.value,
        "aspect": aspect.value,
        "resolution_why": why,
        "in_the_briefs_twelve": brief is not BriefRegion.AXILLA,
        "sheet_views": [{"view": v, "authority": a}
                        for v, a in sheet_views_for(brief)],
        "rendered_views": [
            {"view": v,
             "authority": Authority.SUPPORTING.value,
             "evidence_class": "DERIVED",
             "alpha_is_body_contaminated":
                 v in cameraplan.BODY_CONTAMINATED_ALPHA,
             "diagnostic_only": v in cameraplan.DIAGNOSTIC_ONLY_VIEWS}
            for v in rendered],
        "grounding": grounding_of(brief).value,
    }


def region_map() -> dict:
    return {
        "schema": "af-visualqa-region-map/1",
        "version": REGION_MAP_VERSION,
        "what": ("which picture governs which piece of the arm, resolved "
                 "from the brief's twelve human names onto the canonical "
                 "LimbRegion set"),
        "rows": [row(r) for r in BRIEF_REGION_ORDER],
    }


def region_map_digest() -> str:
    return digest(region_map())
