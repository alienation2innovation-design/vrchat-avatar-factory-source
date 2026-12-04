"""Which rejected artefact belongs in THIS cell's middle column.

THE PROBLEM, WHICH IS NOT A BOOKKEEPING ONE

There is no single "the rejected build". `factory/visualqa/data/legs.json`
records three, rejected for three different defects in three different
regions:

    low_shoulder     the CURRENT promoted master; its shoulder is the
                     defect this campaign exists to remove
    collapsed_hand   the build Gary WORE, whose digits interpenetrate at
                     the pinch pose while 18 gates read PASS and 0 FAIL
    tube_arm         the arm redesign that still read as one mass

`legs.rejected_for_region()` already routes correctly and already refuses
rather than guessing. What it cannot do is answer a question asked at a
different granularity, and that is the granularity Gary's matrix is
asked at: his cells are (view, pose), not (region, pose). A whole-body
front view does not show "the deltoid" — it shows the shoulder girdle
AND the upper arm AND the elbow AND the forearm at once.

MEASURED, NOT ASSUMED: THE BODY HALF DOES NOT ROUTE AND THE HAND HALF DOES

Run the eight body regions through the registry and they come back as
`low_shoulder` (shoulder, deltoid, axilla), `tube_arm` (bicep, tricep,
elbow, forearm) and one refusal (`wrist`: no rejected artefact records a
defect there at all). Two artefacts and a hole. Run the five hand
regions and every one of them comes back `collapsed_hand`.

So twenty of Gary's thirty cells cannot name a rejected leg and ten can,
and that is a fact about the recorded rejections rather than a choice
made here. `route()` returns AMBIGUOUS_REJECTED_ROUTE for the twenty
instead of picking one, because picking one is precisely the failure the
brief names: a hand defect ending up beside a shoulder candidate.

HOW THE TWENTY GET UNBLOCKED, WHICH IS BY ASKING A NARROWER QUESTION

Pass a `region`. `route(Subject.BODY, region=BriefRegion.DELTOID)` is
unambiguous and routes to `low_shoulder`, so a Lead who wants the
shoulder question answered composes the packet focused on the shoulder
and gets thirty unrefused cells. The refusal is not a wall; it is the
compositor declining to choose Gary's question for him.

A NOTE ON `wrist`

`wrist` is one of the brief's twelve regions, is a declared REFERENCE
GAP (`anatomical_wrist_radius`), has no primary view, AND has no
recorded rejection. Focusing a body cell on it returns
NO_REJECTED_ARTEFACT, which is a different refusal from the ambiguous
one and is reported as such: one says "more than one answer", the other
says "no answer was ever recorded".
"""

from __future__ import annotations

from factory.packet.contracts import (
    BriefRegion,
    Leg,
    PacketDriverError,
    Refusal,
    REFUSAL_WHY,
    Subject,
    SUBJECT_REGIONS,
    digest,
)
from factory.visualqa import legs as vlegs
from factory.visualqa.contracts import VisualQAError

ROUTING_VERSION = "af-packet-routing-0.1.0"

__all__ = [
    "ROUTING_VERSION", "regions_of", "route", "route_audit",
    "focus_options",
]


def _subject(value) -> Subject:
    if isinstance(value, Subject):
        return value
    try:
        return Subject(str(value))
    except ValueError:
        raise PacketDriverError(
            f"{value!r} is not a subject; the matrix has "
            f"{[s.value for s in Subject]}") from None


def _region(value) -> BriefRegion:
    if isinstance(value, BriefRegion):
        return value
    try:
        return BriefRegion(str(value))
    except ValueError:
        raise PacketDriverError(
            f"{value!r} is not one of the brief's regions") from None


def regions_of(subject) -> tuple:
    """Every region a picture of this subject actually contains."""
    return SUBJECT_REGIONS[_subject(subject)]


def focus_options(subject) -> list:
    """The regions a cell of this subject may legitimately be narrowed to,
    each with the rejected artefact it would route to.

    Includes the ones that would still refuse, with the refusal, because
    a menu that silently omits its unusable entries is how somebody
    concludes `wrist` was never asked about.
    """
    out = []
    for region in regions_of(subject):
        try:
            record = vlegs.rejected_for_region(region.value)
        except VisualQAError as exc:
            out.append({"region": region.value, "routes_to": None,
                        "refusal": Refusal.NO_REJECTED_ARTEFACT.value,
                        "why": str(exc)})
        else:
            out.append({"region": region.value,
                        "routes_to": record["id"],
                        "rejected_for": record["rejected_for"],
                        "refusal": None})
    return out


def route(subject, *, region=None) -> dict:
    """The rejected artefact for this cell, or the refusal that replaces it.

    `region` narrows the cell to one of the brief's regions. It must be a
    region the subject's picture actually contains — routing a hand cell
    through `deltoid` would put an arm defect beside a finger candidate,
    which is the same mistake as not routing at all, so it raises rather
    than refusing softly.
    """
    subj = _subject(subject)
    available = regions_of(subj)

    if region is None:
        wanted = list(available)
        focus = None
    else:
        focus = _region(region)
        if focus not in available:
            raise PacketDriverError(
                f"a {subj.value} cell does not contain {focus.value!r}; "
                f"it contains {[r.value for r in available]}. Routing it "
                "through a region it does not show would put one "
                "region's defect beside another region's candidate.")
        wanted = [focus]

    routed, unrecorded = {}, []
    for reg in wanted:
        try:
            record = vlegs.rejected_for_region(reg.value)
        except VisualQAError as exc:
            unrecorded.append({"region": reg.value, "why": str(exc)})
        else:
            routed.setdefault(record["id"], {"record": record,
                                             "regions": []})
            routed[record["id"]]["regions"].append(reg.value)

    base = {
        "subject": subj.value,
        "region_focus": None if focus is None else focus.value,
        "regions_considered": [r.value for r in wanted],
        "regions_with_no_recorded_rejection": unrecorded,
        "candidates": sorted(routed),
    }

    if not routed:
        return dict(base, granted=False, leg_id=None,
                    refusal=Refusal.NO_REJECTED_ARTEFACT.value,
                    why=REFUSAL_WHY[Refusal.NO_REJECTED_ARTEFACT],
                    unblocked_by=(
                        "recording a rejection for this region in "
                        "factory/visualqa/data/legs.json, which is owned "
                        "by z-visual-qa and not by this lane"))

    if len(routed) > 1:
        return dict(
            base, granted=False, leg_id=None,
            refusal=Refusal.AMBIGUOUS_REJECTED_ROUTE.value,
            why=REFUSAL_WHY[Refusal.AMBIGUOUS_REJECTED_ROUTE],
            would_have_been={
                leg_id: {
                    "regions": entry["regions"],
                    "rejected_for": entry["record"]["rejected_for"],
                } for leg_id, entry in sorted(routed.items())},
            unblocked_by=(
                "narrowing the cell to one region: "
                f"{[r.value for r in available]}"))

    leg_id, entry = next(iter(routed.items()))
    record = entry["record"]
    return dict(
        base,
        granted=True,
        leg_id=leg_id,
        leg=Leg.REJECTED.value,
        covers_regions=entry["regions"],
        path=record["path"],
        artefact_sha256=record["sha256"],
        rejected_for=record["rejected_for"],
        rejected_by=record["rejected_by"],
        do_not_conclude=record.get("do_not_conclude"),
        rigged=bool(record["rigged"]),
        supplies_poses=list(record["supplies_poses"]),
        refusal=None,
        why=(f"every region this cell shows that has a recorded "
             f"rejection routes to {leg_id!r}"),
        partial=bool(unrecorded),
        partial_why=(
            None if not unrecorded else
            f"{[u['region'] for u in unrecorded]} appear in this cell and "
            "no rejected artefact records a defect there, so the panel "
            "shows a defect for the rest of the cell and not for those"),
    )


def route_audit() -> dict:
    """The whole routing picture, as evidence rather than as a claim.

    Also re-derives the fact `board_render.lock_verdict` rests on: the
    seven views the render plan actually uses are backed by THREE
    different rejected artefacts, so the plan's `camera_locked_to:
    "rejected"` names an artefact that does not exist.
    """
    from factory.visualqa import plan as vplan
    from factory.visualqa.contracts import BRIEF_REGION_ORDER

    per_view: dict = {}
    for region in BRIEF_REGION_ORDER:
        view = vplan.primary_view_for(region)["primary_view"]
        if view is None:
            continue
        try:
            leg_id = vlegs.rejected_for_region(region.value)["id"]
        except VisualQAError:
            leg_id = None
        per_view.setdefault(view, set()).add(leg_id)

    distinct = sorted({leg for legset in per_view.values() for leg in legset
                       if leg is not None})

    body = {
        "schema": "af-packet-route-audit/1",
        "version": ROUTING_VERSION,
        "legs_digest": vlegs.legs_digest(),
        "by_subject": {
            subj.value: {
                "regions": [r.value for r in regions_of(subj)],
                "options": focus_options(subj),
                "unfocused": route(subj),
            } for subj in Subject
        },
        "primary_views_to_rejected_artefact": {
            view: sorted(x for x in legset if x is not None)
            for view, legset in sorted(per_view.items())},
        "distinct_rejected_artefacts_across_primary_views": distinct,
        "why_the_plan_label_is_underspecified": (
            f"`factory.visualqa.plan` marks the NEW leg WORLD_LOCKED to "
            f"`{Leg.REJECTED.value}` in every row, and there is no "
            f"`{Leg.REJECTED.value}` singular: the seven views the plan "
            f"uses are backed by {len(distinct)} different artefacts "
            f"{distinct}. Locking an arm camera built on one of them "
            "onto a candidate aims it at where THAT artefact's arm was."),
        "approves": "nothing. This is a routing audit.",
    }
    body["route_digest"] = digest(
        {k: v for k, v in body.items() if k != "route_digest"})
    return body
