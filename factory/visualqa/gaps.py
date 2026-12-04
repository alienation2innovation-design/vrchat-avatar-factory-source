"""The four declared REFERENCE GAPS, and the rule that they cannot vanish.

Gary's ruling in `docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md` is that six
regions with no primary view do NOT block authoring, provided they are

    1. recorded as REFERENCE GAP / UNMEASURED, never quietly waived or
       relabelled
    2. derived to the minimum anatomically necessary only
    3. **flagged in the matched visual packet** as reference-gap regions

Condition 3 is this package's job, and this module is the part of it
that cannot be optimised away. `assert_declared(packet)` is called by
`packet.build()` on its own output: a packet that lost a gap raises
rather than shipping, because a gap that quietly disappears from a
picture packet is indistinguishable to the human reading it from a
region somebody had a reference for.

WHY FOUR AND NOT SIX

The brief names four gaps — `axilla_shape`, `anatomical_wrist_radius`,
`thumb_trajectory` and individual finger geometry — while the authority
contract names six REGIONS with no primary view. Those are not the same
list and neither is wrong: the fourth gap, individual finger geometry,
covers three regions (index, middle, little). Four gaps, six regions,
and `regions_covered()` proves the arithmetic instead of asserting it.
"""

from __future__ import annotations

from factory.limbref.authority import regions_with_no_primary_view
from factory.visualqa import regions as regionmap
from factory.visualqa.contracts import (
    BriefRegion,
    GroundingState,
    PacketError,
    digest,
)

GAPS_VERSION = "af-visualqa-gaps-0.1.0"

__all__ = ["GAPS_VERSION", "DECLARED_GAPS", "gap_ids", "regions_covered",
           "gap_for_region", "gapped_regions", "gaps_block",
           "assert_declared", "assert_no_silent_upgrade"]


#: The four the brief requires in the packet, each pinned to the regions
#: it covers, with the MEASURED reason it is a gap rather than a
#: preference. Every `why` here is quoted from evidence that already
#: exists in the repository — none of it is this lane's opinion.
DECLARED_GAPS: tuple[dict, ...] = (
    {
        "id": "axilla_shape",
        "regions": (BriefRegion.AXILLA,),
        "why": (
            "No artwork shows it. The one rendered view, axilla_apose_l, "
            "is DIAGNOSTIC ONLY: the approved master's arm sits at "
            "44.433 deg (L) / 44.192 deg (R) of abduction, which shows "
            "more axilla than any artwork, so it is the shape of an "
            "axilla at an abduction nobody designed. Nothing may cite "
            "it."),
        "what_gary_is_being_shown": (
            "an axilla nobody drew, at three shoulder heights, so he can "
            "say which one reads as an armpit rather than a crease"),
        "may_not_be_closed_by": (
            "posing the approved original. It records armatures: 0 and "
            "the limb authority contract refuses it — there is nothing "
            "to pose, and posing it would invent authority."),
    },
    {
        "id": "anatomical_wrist_radius",
        "regions": (BriefRegion.WRIST,),
        "why": (
            "The cuff is welded into the single shell at 1 micron. The "
            "0.10 m maximum in the master's arm profile is the CUFF — "
            "welded jewellery, not the wrist — and the anatomical wrist "
            "beneath it may not exist as a surface at all. Unlike the "
            "sheet there is no relief to subtract."),
        "what_gary_is_being_shown": (
            "the wrist the new candidate was given, beside a master that "
            "may not have one, so the invention is visible as an "
            "invention"),
        "may_not_be_closed_by": (
            "measuring the master's profile at the cuff station and "
            "calling the result a wrist radius"),
    },
    {
        "id": "thumb_trajectory",
        "regions": (BriefRegion.THUMB,),
        "why": (
            "The art-direction banner is the only image showing the "
            "thumb opposing anything, and Gary's ruling makes it "
            "SUPPORTING DESIGN INTENT ONLY: it establishes that the "
            "thumb opposes and does not define exact thumb geometry. "
            "hand_lateral_l does not settle opposition either — the "
            "master is unrigged and nothing may pose it."),
        "what_gary_is_being_shown": (
            "where the thumb travels, as pictures, on a digit for which "
            "no generation has ever scored thumb_opposition PASS"),
        "may_not_be_closed_by": (
            "deriving geometry from the banner, which has stylised "
            "perspective, no scale datum and no landmark shared with the "
            "turnaround sheet"),
    },
    {
        "id": "individual_finger_geometry",
        "regions": (BriefRegion.INDEX, BriefRegion.MIDDLE,
                    BriefRegion.LITTLE),
        "why": (
            "No primary view. Digit lengths and segment ratios sit below "
            "the sheet's resolution, and the master's own inter-digit "
            "gaps are of the order of 2-4 mm: five distinct surfaces are "
            "found in one plane at a 2 mm link, three at 4 mm and two at "
            "8 mm. Any downstream instrument with a weld tolerance above "
            "about 4 mm reads this hand as fused."),
        "what_gary_is_being_shown": (
            "three fingers that were sized from the rig rather than from "
            "a drawing, at the measured lengths 49.5331 / 67.1665 / "
            "57.2321 mm — NOT the stale 42.7 / 57.9 / 49.34"),
        "may_not_be_closed_by": (
            "a digit count taken from a cross-section: a plane "
            "perpendicular to the hand's long axis does not cut every "
            "digit at once, and canon is permanently 1 opposable thumb "
            "+ 3 fingers = 4 digits regardless"),
    },
)


def gap_ids() -> tuple[str, ...]:
    return tuple(g["id"] for g in DECLARED_GAPS)


def regions_covered() -> tuple[str, ...]:
    out: list[str] = []
    for gap in DECLARED_GAPS:
        for region in gap["regions"]:
            if region.value not in out:
                out.append(region.value)
    return tuple(out)


def gap_for_region(region) -> dict | None:
    brief = BriefRegion(str(region)) if not isinstance(region, BriefRegion) \
        else region
    for gap in DECLARED_GAPS:
        if brief in gap["regions"]:
            return gap
    return None


def gapped_regions() -> tuple[str, ...]:
    """Regions the packet must flag, from BOTH sources, unioned.

    The brief's four gaps and the authority contract's six no-primary-
    view regions are different lists over the same subject. Taking the
    union rather than either one is the conservative reading: a region
    that either source calls ungrounded is flagged.
    """
    contract = {r.value for r in regions_with_no_primary_view()}
    declared = set(regions_covered())
    return tuple(sorted(contract | declared))


def gaps_block() -> dict:
    """The block that goes into the packet, with its own arithmetic."""
    contract = sorted(r.value for r in regions_with_no_primary_view())
    return {
        "schema": "af-visualqa-reference-gaps/1",
        "version": GAPS_VERSION,
        "ruling": ("docs/r14/ZYVRAX-AUTHORITY-HIERARCHY.md — regions with "
                   "no authoritative primary view are reported UNMEASURED "
                   "/ REFERENCE GAP, derived to the minimum anatomically "
                   "necessary only, and FLAGGED IN THE MATCHED VISUAL "
                   "PACKET so Gary judges them as such"),
        "declared_gaps": [
            {"id": g["id"],
             "regions": [r.value for r in g["regions"]],
             "why": g["why"],
             "what_gary_is_being_shown": g["what_gary_is_being_shown"],
             "may_not_be_closed_by": g["may_not_be_closed_by"]}
            for g in DECLARED_GAPS
        ],
        "gap_count": len(DECLARED_GAPS),
        "regions_covered_by_declared_gaps": list(regions_covered()),
        "regions_with_no_primary_view_per_contract": contract,
        "flagged_regions": list(gapped_regions()),
        "arithmetic": (
            f"{len(DECLARED_GAPS)} declared gaps cover "
            f"{len(regions_covered())} regions; the authority contract "
            f"independently names {len(contract)} regions with no primary "
            f"view; the union this packet flags is "
            f"{len(gapped_regions())}"),
        "absolute_prohibition": (
            "a region may not be silently upgraded to grounded, and a gap "
            "may not be filled by midpointing, by a posed original, or by "
            "relabelling an ANATOMY_PRIOR as a REFERENCE_PIXEL"),
    }


def assert_declared(packet: dict) -> dict:
    """Every declared gap appears in the packet, by id and by region."""
    block = packet.get("reference_gaps")
    if not isinstance(block, dict):
        raise PacketError(
            "the packet carries no reference_gaps block. Gary's ruling "
            "makes flagging the gaps a CONDITION of authoring without a "
            "reference; a packet without it is not the packet he ruled "
            "for.")
    present = {g.get("id") for g in block.get("declared_gaps", [])}
    missing = [gid for gid in gap_ids() if gid not in present]
    if missing:
        raise PacketError(
            f"the packet dropped declared reference gaps: {missing}. "
            "A gap that disappears from a picture packet is "
            "indistinguishable, to the human reading it, from a region "
            "somebody had a reference for.")
    flagged = set(block.get("flagged_regions", []))
    unflagged = [r for r in gapped_regions() if r not in flagged]
    if unflagged:
        raise PacketError(
            f"regions are ungrounded but not flagged: {unflagged}")
    return {"declared": len(present), "flagged": len(flagged)}


def assert_no_silent_upgrade() -> dict:
    """No declared-gap region reports itself GROUNDED.

    This is criterion 7 of the reference-grounding gate, restated where
    it can actually fire: the failure it guards against is not somebody
    editing a contract, it is a region quietly acquiring a PRIMARY grant
    from a generated view and nobody noticing that the picture came from
    the model rather than from the artwork.
    """
    upgraded = []
    for region in regions_covered():
        state = regionmap.grounding_of(region)
        if state is GroundingState.GROUNDED:
            upgraded.append(region)
    if upgraded:
        raise PacketError(
            f"declared REFERENCE GAP regions report GROUNDED: {upgraded}. "
            "Either a generated view has been given PRIMARY authority, "
            "or a gap was relabelled. Neither is allowed.")
    return {
        "checked": list(regions_covered()),
        "states": {r: regionmap.grounding_of(r).value
                   for r in regions_covered()},
        "verdict": "NO_SILENT_UPGRADE",
    }


def gaps_digest() -> str:
    return digest(gaps_block())
