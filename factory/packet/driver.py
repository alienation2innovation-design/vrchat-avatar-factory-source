"""The 90-panel compositor: thirty cells, three legs each, and the refusals.

WHAT A CELL IS

One (subject, view, pose) of Gary's matrix — `body/front/arms_down`,
`hand/palm/fist` — carrying four panels: ORIGINAL, REJECTED, NEW and the
drawn AUTHORITY. Thirty cells, ninety leg panels. The decomposition is
`factory.motion.deformharness.matrix()` and is not re-derived here.

WHY THE ROWS COME OUT IN `factory.visualqa.boards`' SHAPE

Because that module already composes a row into a deterministic PNG with
a labelled, colour-coded header per panel, a 5x7 bitmap font so a board
says what it is without a sidecar, and nearest-neighbour resampling by
integer index arithmetic so a recomposed board is byte-identical. It is
owned by `z-visual-qa` and is CONSUMED here, never edited. Writing a
second compositor would have produced a second set of pixels that could
not be compared with the first, which is the whole disease.

The one place its shape and this matrix's shape disagree: `boards.
board_id()` is `f"{region}__{pose}"`, and a cell here is keyed by
(subject, view, pose) rather than by region. So `row["region"]` carries
`"<subject>-<view>"` — `body-front`, `hand-back_of_hand` — which keeps
board ids unique across all thirty cells and keeps every filename legal
on Windows. `cell_id` carries the honest key beside it. Nothing is
renamed inside `visualqa`.

THE FIVE REFUSALS, ALL BUILT IN

1.  ORIGINAL, EVERY ROW, POSE_CONFOUNDED. The approved master records
    `armatures: 0` and the limb authority contract refuses to pose it.
    It appears in all thirty cells in its own `as_authored` pose,
    carrying 44.433 deg (L) / 44.192 deg (R) of abduction and 15.397 /
    14.582 deg of elbow flexion. Thirty of ninety panels, never
    certifiable, never dropped. Shown and labelled beats absent.

2.  THE REST FRAME IS NOT A PASS. `tpose`, `abduction_90` and
    `open_hand` ARE this rig's rest frame — the anatomy contract
    declares `rest_pose.space == "t_pose"` — so a deformation ratio
    taken on them is 1.000 BY CONSTRUCTION. Those cells still render and
    are still worth looking at; what they may not do is be presented as
    a deformation result, and every one of them carries
    `rest_frame_note` saying so.

3.  THE REJECTED COLUMN ROUTES BY REGION OR REFUSES. See `routing.py`.
    Unfocused body cells come back AMBIGUOUS_REJECTED_ROUTE because the
    body spans two rejected artefacts; hand cells route uniquely to
    `collapsed_hand`.

4.  A ROW THAT CANNOT BE FRAMED HONESTLY SAYS SO. Four of Gary's six
    views have no grounded camera recipe — Z2-R built thirteen LIMB
    cameras and no whole-body one — so those rows are camera-confounded
    and carry gross silhouette and structure only. No near-miss camera
    is substituted.

5.  THREE OF THE TEN POSES CANNOT BE STRUCK AT ALL. `arms_down`,
    `pinch` and `opposition` drive an axis no contract declares, so they
    are BLOCKED_CONTRACT for every rigged leg. Rendering the rest frame
    under those captions is the exact failure `poseproof` exists to
    prevent, and these cells are IMPOSSIBLE rather than filled.

WHAT COMES OUT OF ALL FIVE

Six of the thirty cells support a comparison a human could certify
anatomy from, and all six are hand cells. That is not a target this
module was aiming at; it is what the committed inputs say, and it is the
single most useful number in the packet because it tells the Lead where
the remaining work is.

NOTHING HERE RENDERS, PROMOTES OR APPROVES. `z11-hand-shell` holds the
capacity-1 Blender lease. Gary is the visual gate.
"""

from __future__ import annotations

import datetime as _dt

from factory.motion import deformharness as dh
from factory.packet import cameras, routing
from factory.packet.contracts import (
    Authority,
    BriefRegion,
    CameraMode,
    Comparability,
    Leg,
    LEG_ORDER,
    PacketDriverError,
    PanelKind,
    PanelState,
    PoseId,
    Refusal,
    REFUSAL_WHY,
    SHEET_VIEW_CAVEAT,
    SHEET_VIEW_FOR,
    Subject,
    SUBJECT_REGIONS,
    Z2R_VIEW_FOR,
    canonical_json,
    digest,
    pose_has_visualqa_vocabulary,
    as_visualqa_pose,
)
from factory.visualqa import cameraplan, gaps, legs as vlegs, regions
from factory.limbref.authority import authority_of

DRIVER_VERSION = "af-packet-driver-0.1.0"

#: Where Z2-R left the approved original's thirteen matched renders.
#: Relative to the MAIN repo root; `builds/` is gitignored and does not
#: come with a worktree, so the board composes a labelled SOURCE ABSENT
#: placeholder off the main repo rather than failing.
Z2R_RENDER_RELATIVE = "builds/_review/z2r-reference/renders"

#: The approved original's measured pose, quoted from the committed leg
#: registry at call time rather than transcribed into this module.
ORIGINAL_LEG_ID = "approved_master"
NEW_LEG_ID = "z3_candidates"

__all__ = [
    "DRIVER_VERSION", "cell_id", "board_region", "cells",
    "original_panel", "rejected_panel", "new_panel", "authority_panel",
    "pairs_for", "row_for", "rows", "packet", "census", "validate",
]


# ---------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------

def cell_id(subject: str, view: str, pose: str) -> str:
    """The honest key of a cell. Matches `deformharness.Cell.as_dict()['id']`."""
    return f"{subject}:{view}:{pose}"


def board_region(subject: str, view: str) -> str:
    """What `boards.board_id()` gets as its `region`.

    A hyphen and not a colon: `board_id` becomes a FILENAME, and a colon
    is not legal in one on Windows. A board that cannot be written is
    worse than a board whose key reads slightly oddly.
    """
    return f"{subject}-{view}"


def cells() -> list:
    """Gary's thirty cells, from the harness, in the harness's order."""
    return dh.matrix()


# ---------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------

def _renderable(state: str) -> bool:
    return state in (dh.STRIKEABLE, dh.REST_EQUIVALENT)


def _supplies(leg_id: str, pose: str) -> dict:
    """Does the leg registry say this leg supplies this pose?

    The typed answer keeps an unrecorded subject distinct from a real
    capability refusal.
    """
    answer = vlegs.can_supply(leg_id, as_visualqa_pose(pose))
    return {"answerable": answer.answerable,
            "supplies": answer.supplies,
            "why": answer.why}


def original_panel(subject: str, view: str, pose: str) -> dict:
    """The approved original. In every cell, in its own pose, labelled."""
    record = vlegs.by_id(ORIGINAL_LEG_ID)
    measured = record["pose_measured"]
    reach = dh.reachability(pose, leg=Leg.ORIGINAL.value)
    z2r_view = Z2R_VIEW_FOR[view]

    if z2r_view is not None:
        frame = cameraplan.frame(z2r_view)
        state = PanelState.RENDERED.value
        source = f"{Z2R_RENDER_RELATIVE}/{z2r_view}.png"
        frame_sha = frame["frame_sha256"]
        why_not = None
    else:
        state = PanelState.PENDING_RENDER.value
        source = None
        frame_sha = None
        why_not = (
            "Z2-R rendered the approved original through thirteen "
            "LIMB cameras and no whole-body one, so there is no existing "
            "frame for this view and no grounded recipe to make one. "
            "Rendering it does NOT need an armature — the original can "
            "be photographed, it just cannot be posed.")

    return {
        "leg": Leg.ORIGINAL.value,
        "leg_id": ORIGINAL_LEG_ID,
        "kind": PanelKind.MATCHED.value,
        "state": state,
        "pose": PoseId.AS_AUTHORED.value,
        "pose_mismatch": True,
        "pose_mismatch_detail": {
            "row_pose": pose,
            "panel_pose": PoseId.AS_AUTHORED.value,
            "abduction_from_vertical_deg":
                measured["abduction_from_vertical_deg"],
            "elbow_flexion_deg":
                measured["elbow_flexion_between_axis_segments_deg"],
            "bilateral_asymmetry_deg": measured["bilateral_asymmetry_deg"],
            "measured_by": measured["measured_by"],
        },
        "refusal": Refusal.IMPOSSIBLE_NO_ARMATURE.value,
        "why": reach["why"],
        "rigged": False,
        "camera_mode": (CameraMode.SUBJECT_RESOLVED.value
                        if z2r_view else None),
        "is_camera_anchor": False,
        "source": source,
        "frame_sha256": frame_sha,
        "artefact_sha256": record["sha256"],
        "why_not": why_not,
        "not_authority_for": list(record["not_authority_for"]),
        "shown_because": (
            "dropping the approved character out of every board Gary is "
            "asked to judge is the same failure as switching reference "
            "authority off at the neck with a mask file. Shown and "
            "labelled beats absent."),
    }


def rejected_panel(subject: str, view: str, pose: str,
                   route: dict) -> dict:
    """The routed rejected artefact, or the refusal that stands in for it."""
    if not route["granted"]:
        return {
            "leg": Leg.REJECTED.value,
            "leg_id": None,
            "kind": PanelKind.MATCHED.value,
            "state": PanelState.IMPOSSIBLE.value,
            "pose": pose,
            "pose_mismatch": False,
            "refusal": route["refusal"],
            "why": route["why"],
            "rigged": None,
            "camera_mode": None,
            "is_camera_anchor": False,
            "source": None,
            "frame_sha256": None,
            "why_not": route["why"],
            "unblocked_by": route.get("unblocked_by"),
            "would_have_been": route.get("would_have_been"),
        }

    leg_id = route["leg_id"]
    reach = dh.reachability(pose, leg=Leg.REJECTED.value)
    supplies = _supplies(leg_id, pose)
    strikeable = _renderable(reach["state"])
    registry_blocks = supplies["answerable"] and not supplies["supplies"]
    ok = strikeable and not registry_blocks

    return {
        "leg": Leg.REJECTED.value,
        "leg_id": leg_id,
        "kind": PanelKind.MATCHED.value,
        "state": (PanelState.PENDING_RENDER.value if ok
                  else PanelState.IMPOSSIBLE.value),
        "pose": pose,
        "pose_mismatch": False,
        "refusal": None if ok else reach["state"],
        "why": reach["why"],
        "rigged": route["rigged"],
        "camera_mode": (CameraMode.SUBJECT_RESOLVED.value if ok else None),
        "is_camera_anchor": bool(ok),
        "source": route["path"],
        "artefact_sha256": route["artefact_sha256"],
        "frame_sha256": None,
        "rejected_for": route["rejected_for"],
        "rejected_by": route["rejected_by"],
        "do_not_conclude": route.get("do_not_conclude"),
        "covers_regions": route["covers_regions"],
        "route_is_partial": route.get("partial"),
        "route_partial_why": route.get("partial_why"),
        "registry_supplies_check": supplies,
        "why_not": None if ok else (
            reach["why"] if not strikeable else supplies["why"]),
        "unblocked_by": reach.get("unblocked_by"),
    }


def new_panel(subject: str, view: str, pose: str, route: dict,
              lock: dict) -> dict:
    """The candidate. Never pre-labelled better, and never pre-locked."""
    record = vlegs.by_id(NEW_LEG_ID)
    reach = dh.reachability(pose, leg=Leg.NEW.value)
    supplies = _supplies(NEW_LEG_ID, pose)
    strikeable = _renderable(reach["state"])
    registry_blocks = supplies["answerable"] and not supplies["supplies"]
    ok = strikeable and not registry_blocks

    return {
        "leg": Leg.NEW.value,
        "leg_id": NEW_LEG_ID,
        "kind": PanelKind.MATCHED.value,
        "state": (PanelState.PENDING_RENDER.value if ok
                  else PanelState.IMPOSSIBLE.value),
        "pose": pose,
        "pose_mismatch": False,
        "refusal": None if ok else reach["state"],
        "why": reach["why"],
        "rigged": True,
        "camera_mode": None,
        "camera_mode_requested": (CameraMode.WORLD_LOCKED.value
                                  if ok else None),
        "camera_mode_granted": None,
        "camera_lock": lock if ok else None,
        "camera_locked_to": (route.get("leg_id") if ok else None),
        "is_camera_anchor": False,
        "source": None,
        "resolve_at": record["resolve_at"],
        "namespace": record["namespace"],
        "namespace_is_forbidden_to_this_lane":
            record["namespace_is_forbidden_to_this_lane"],
        "artefact_sha256": None,
        "frame_sha256": None,
        "registry_supplies_check": supplies,
        "why_not": None if ok else (
            reach["why"] if not strikeable else supplies["why"]),
        "unblocked_by": reach.get("unblocked_by"),
        "not_pinned_because": record["resolve_why"],
    }


def _authority_grade(sheet_view, region_focus, subject) -> dict:
    """The grant this sheet view actually holds, read live from the
    committed authority contract. Never inferred from the view's name."""
    focus = ([region_focus] if region_focus is not None
             else list(SUBJECT_REGIONS[subject]))
    grades = {}
    for brief in focus:
        canonical = regions.canonical_of(brief)
        grades[brief.value] = authority_of(sheet_view, canonical).value
    order = [Authority.PRIMARY.value, Authority.SUPPORTING.value,
             Authority.RESTRICTED_DIAGNOSTIC.value]
    best = next((g for g in order if g in set(grades.values())), None)
    return {"per_region": grades, "best": best}


def authority_panel(subject: str, view: str, region_focus) -> dict:
    """The drawn sheet, cropped to the view that governs this caption.

    A packet that omits the governing authority is not a QA packet — but
    a packet that shows a RESTRICTED_DIAGNOSTIC crop without saying so
    is worse, because relabelling a restricted grant upward is criterion
    7 of the reference-grounding gate. Both are handled: the crop is
    always shown and the grant is always stated.
    """
    sheet = vlegs.authority_panel()
    sheet_view = SHEET_VIEW_FOR[view]
    grade = _authority_grade(sheet_view, region_focus,
                             Subject(subject))
    restricted = grade["best"] == Authority.RESTRICTED_DIAGNOSTIC.value
    return {
        "leg": None,
        "leg_id": sheet["id"],
        "kind": PanelKind.AUTHORITY.value,
        "state": PanelState.RENDERED.value,
        "pose": None,
        "pose_mismatch": False,
        "refusal": (Refusal.AUTHORITY_RESTRICTED.value if restricted
                    else None),
        "source": sheet["source_lock_id"],
        "artefact_sha256": sheet["sha256"],
        "sheet_views": [sheet_view.value],
        "authority": grade["best"],
        "authority_per_region": grade["per_region"],
        "authority_ruling": sheet["authority_ruling"],
        "caveat": SHEET_VIEW_CAVEAT.get(view),
        "why": (REFUSAL_WHY[Refusal.AUTHORITY_RESTRICTED] if restricted
                else "the drawn view that governs this caption"),
        "is_camera_anchor": False,
        "camera_mode": None,
        "camera_why": sheet["camera_why"],
        "frame_sha256": None,
    }


# ---------------------------------------------------------------------
# pairs
# ---------------------------------------------------------------------

def pairs_for(panels: list, *, pose: str, view: str,
              recipe: dict, lock: dict) -> list:
    """Comparability PER PAIR, because a row is not one comparison.

    ORIGINAL-vs-NEW and REJECTED-vs-NEW sit in the same row and are not
    the same claim. Collapsing the row to a single verdict would either
    overstate the first or throw away the second.
    """
    live = [p for p in panels
            if p["state"] != PanelState.IMPOSSIBLE.value]
    rest_frame = dh.reachability(pose)["state"] == dh.REST_EQUIVALENT
    out = []
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            out.append(_pair(a, b, pose=pose, view=view, recipe=recipe,
                             lock=lock, rest_frame=rest_frame))
    return out


def _pair(a: dict, b: dict, *, pose: str, view: str, recipe: dict,
          lock: dict, rest_frame: bool) -> dict:
    ids = sorted([a["leg_id"] or "?", b["leg_id"] or "?"])
    kinds = {a["kind"], b["kind"]}

    if PanelKind.AUTHORITY.value in kinds:
        drawn = a if a["kind"] == PanelKind.AUTHORITY.value else b
        return {
            "between": ids,
            "intended_comparability": Comparability.NOT_COMPARABLE.value,
            "certifiable": False,
            "why": (
                "drawn artwork against a render. There is no camera to "
                "match and no pixel distance between them means "
                "anything. The artwork is in the packet because it "
                "GOVERNS, not because it can be differenced."),
            "authority": drawn["authority"],
            "authority_refusal": drawn["refusal"],
        }

    if a["pose"] != b["pose"] or a["pose_mismatch"] or b["pose_mismatch"]:
        return {
            "between": ids,
            "poses": {a["leg_id"]: a["pose"], b["leg_id"]: b["pose"]},
            "intended_comparability": Comparability.POSE_CONFOUNDED.value,
            "certifiable": False,
            "why": (
                "the approved original is unrigged and cannot be posed: "
                "its arm is flexed 15.397 deg (L) / 14.582 deg (R) at "
                "the elbow at 44.433 / 44.192 deg of abduction, and that "
                "is the only pose it has. Gary's ruling: never certify "
                "or reject anatomy from a pose-confounded comparison. "
                "On the shipped master hang-versus-rest alone is 50.370 "
                "mm of bideltoid, in the direction of the defect being "
                "chased."),
            "normalisation_options": [
                "(A) normalise for the known flexion where "
                "mathematically or visually defensible",
                "(B) compare local regions insensitive to pose",
                "(C) label the comparison POSE-CONFOUNDED and never "
                "certify or reject anatomy from it",
            ],
        }

    if not recipe["grounded"]:
        return {
            "between": ids,
            "intended_comparability": Comparability.NOT_COMPARABLE.value,
            "certifiable": False,
            "refusal": Refusal.UNGROUNDED_CAMERA_RECIPE.value,
            "why": recipe["why"],
            "board_render_row_verdict": "CAMERA_CONFOUNDED",
            "may_conclude": (
                "gross silhouette and structure. Not a millimetre "
                "comparison — the two panels share render settings and "
                "not a camera."),
            "unblocked_by": recipe["unblocked_by"],
        }

    out = {
        "between": ids,
        "intended_comparability": Comparability.MATCHED_COMPARABLE.value,
        "certifiable": True,
        "why": (
            f"both legs are rigged, both declare {pose!r}, the view has "
            "a grounded Z2-R recipe, and the rejected column routes to "
            "exactly one artefact"),
        "conditional_on": [
            {
                "condition": "the world-lock is measured and granted",
                "state": lock["state"],
                "bound_mm": lock.get("bound_mm"),
                "bound_why": lock.get("bound_why"),
                "discharged_by": lock.get("discharged_by"),
            },
            {
                "condition": ("both panels rendered in the SAME Blender "
                              "session under the same render settings"),
                "state": "UNMET_UNTIL_RENDER",
            },
            {
                "condition": ("legs.assert_unmoved() — the candidate's "
                              "bytes are the bytes the plan described"),
                "state": "UNMET_UNTIL_RENDER",
            },
        ],
        "still_not_a_verdict": (
            "MATCHED_COMPARABLE says a human MAY judge these two against "
            "each other. It says nothing about which is better. Gary is "
            "the visual gate."),
    }
    if rest_frame:
        out["rest_frame_note"] = (
            f"{pose!r} IS this rig's rest frame — the anatomy contract "
            "declares `rest_pose.space == \"t_pose\"` — so a DEFORMATION "
            "ratio taken on this pair is 1.000 by construction and not "
            "by quality. The pair is comparable as a PICTURE. It is not "
            "evidence that the skin deforms.")
    return out


# ---------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------

def _grounding_label(subject: Subject, region_focus) -> str:
    focus = ([region_focus] if region_focus is not None
             else list(SUBJECT_REGIONS[subject]))
    states = sorted({regions.grounding_of(r).value for r in focus})
    return states[0] if len(states) == 1 else "MIXED:" + ",".join(states)


def _reference_gap(subject: Subject, region_focus):
    focus = ([region_focus] if region_focus is not None
             else list(SUBJECT_REGIONS[subject]))
    found = [(r, gaps.gap_for_region(r)) for r in focus]
    found = [(r, g) for r, g in found if g is not None]
    if not found:
        return None
    if len(found) == 1:
        region, gap = found[0]
        return {"id": gap["id"], "regions": [region.value],
                "why": gap["why"],
                "what_gary_is_being_shown": gap["what_gary_is_being_shown"]}
    return {
        "id": "+".join(sorted({g["id"] for _, g in found})),
        "regions": sorted(r.value for r, _ in found),
        "why": ("this cell shows more than one region with no "
                "authoritative primary view; each is a separately "
                "declared gap"),
        "what_gary_is_being_shown": [
            {"gap": g["id"], "region": r.value,
             "what_gary_is_being_shown": g["what_gary_is_being_shown"]}
            for r, g in found],
    }


def row_for(cell, *, region_focus=None) -> dict:
    """One cell, as a row `factory.visualqa.boards.compose()` can draw."""
    subject = Subject(cell.subject)
    focus = None
    if region_focus is not None:
        focus = (region_focus if isinstance(region_focus, BriefRegion)
                 else BriefRegion(str(region_focus)))
        if focus not in SUBJECT_REGIONS[subject]:
            focus = None            # not this subject's question

    route = routing.route(subject, region=focus)
    recipe = cameras.recipe_for_view(cell.view)
    reach = dh.reachability(cell.pose)

    original = original_panel(cell.subject, cell.view, cell.pose)
    rejected = rejected_panel(cell.subject, cell.view, cell.pose, route)
    lock = cameras.lock_grant(
        pose_a=cell.pose, pose_b=cell.pose,
        rigged_a=bool(route.get("rigged")), rigged_b=True,
        rejected_route=route, view=cell.view)
    new = new_panel(cell.subject, cell.view, cell.pose, route, lock)
    drawn = authority_panel(cell.subject, cell.view, focus)

    panels = [original, rejected, new, drawn]
    pairs = pairs_for(panels, pose=cell.pose, view=cell.view,
                      recipe=recipe, lock=lock)

    row = {
        # the keys `boards.compose()` reads
        "region": board_region(cell.subject, cell.view),
        "pose": cell.pose,
        "view": cell.view,
        "camera_anchor": (rejected["leg_id"] if rejected["is_camera_anchor"]
                          else None),
        "grounding": _grounding_label(subject, focus),
        "reference_gap": _reference_gap(subject, focus),
        "panels": panels,
        "pairs": pairs,
        # this package's own keys; `boards.compose()` ignores them
        "cell_id": cell_id(cell.subject, cell.view, cell.pose),
        "subject": cell.subject,
        "caption": cell.caption,
        "region_focus": None if focus is None else focus.value,
        "regions_shown": [r.value for r in SUBJECT_REGIONS[subject]],
        "reachability": reach,
        "camera_recipe": recipe,
        "camera_lock": lock,
        "rejected_route": route,
        "substitution": dh.substitution_for(cell.pose),
        "deformation": _deformation_block(cell.pose, reach),
    }
    row["pose_digest"] = _pose_digest(cell.pose)
    return row


def _pose_digest(pose: str):
    from factory.motion import poseproof
    return poseproof.pose_digest(poseproof.resolve_pose(pose))


def _deformation_block(pose: str, reach: dict) -> dict:
    """What the skin would have to DO in this cell, and whether asking is
    even meaningful here."""
    if reach["state"] == dh.REST_EQUIVALENT:
        return {
            "askable": False,
            "why": (
                f"{pose!r} IS the rest frame on this rig, so its "
                "deformation ratio is 1.000 BY CONSTRUCTION and not by "
                "quality. `deform_checks`' thresholds are all CEILINGS "
                "ON BADNESS, so an arm with no weights at all scores a "
                "perfect card on every one of them, in every pose, "
                "forever. Scoring this cell would certify a rig that "
                "deforms nothing."),
            "expectations": [],
        }
    if reach["state"] == dh.BLOCKED_CONTRACT:
        return {
            "askable": False,
            "why": reach["why"],
            "unblocked_by": reach.get("unblocked_by"),
            "expectations": [],
        }
    return {
        "askable": True,
        "why": ("the pose applies real channels and the frame differs "
                "from rest, so a signed change in the skin is meaningful"),
        "expectations": [e.as_dict() for e in dh.expectations_for(pose)],
        "scored_by": "factory.motion.deformharness.score_pose",
        "at": "render time, under the lease; nothing is scored here",
    }


def rows(*, region_focus=None) -> list:
    return [row_for(cell, region_focus=region_focus) for cell in cells()]


# ---------------------------------------------------------------------
# the packet
# ---------------------------------------------------------------------

def census(row_list: list) -> dict:
    """The counts that tell a Lead where the remaining work is."""
    panels = [p for row in row_list for p in row["panels"]
              if p["kind"] == PanelKind.MATCHED.value]
    states: dict = {}
    refusals: dict = {}
    for panel in panels:
        states[panel["state"]] = states.get(panel["state"], 0) + 1
        if panel.get("refusal"):
            refusals[panel["refusal"]] = refusals.get(panel["refusal"], 0) + 1

    comparabilities: dict = {}
    for row in row_list:
        for pair in row["pairs"]:
            key = pair["intended_comparability"]
            comparabilities[key] = comparabilities.get(key, 0) + 1

    certifiable_cells = [
        row["cell_id"] for row in row_list
        if any(p["certifiable"] for p in row["pairs"])]

    return {
        "cells": len(row_list),
        "legs": len(LEG_ORDER),
        "leg_panels": len(panels),
        "authority_panels": sum(
            1 for row in row_list for p in row["panels"]
            if p["kind"] == PanelKind.AUTHORITY.value),
        "panel_states": dict(sorted(states.items())),
        "panel_refusals": dict(sorted(refusals.items())),
        "pair_comparability": dict(sorted(comparabilities.items())),
        "cells_with_a_certifiable_pair": certifiable_cells,
        "certifiable_cell_count": len(certifiable_cells),
        "rest_frame_cells": [
            row["cell_id"] for row in row_list
            if row["reachability"]["state"] == dh.REST_EQUIVALENT],
        "blocked_contract_cells": [
            row["cell_id"] for row in row_list
            if row["reachability"]["state"] == dh.BLOCKED_CONTRACT],
        "ungrounded_camera_cells": [
            row["cell_id"] for row in row_list
            if not row["camera_recipe"]["grounded"]],
        "ambiguous_route_cells": [
            row["cell_id"] for row in row_list
            if row["rejected_route"]["refusal"] ==
            Refusal.AMBIGUOUS_REJECTED_ROUTE.value],
    }


def packet(*, region_focus=None, now=None) -> dict:
    """The whole 90-panel job, composed, labelled and validated.

    Renders nothing. Validates its own output before returning it, so a
    packet that would mislead the human reading it raises instead of
    being written.
    """
    row_list = rows(region_focus=region_focus)
    stamp = (now or _dt.datetime.now(_dt.UTC)).strftime(
        "%Y-%m-%dT%H:%M:%SZ")

    body = {
        "schema": "af-packet-driver/1",
        "version": DRIVER_VERSION,
        "built_utc": stamp,
        "what_this_is": (
            "Gary's sixteen tokens decomposed into thirty (view, pose) "
            "cells and composed as ninety panels — ORIGINAL, REJECTED "
            "and NEW per cell — with every refusal built in and every "
            "camera and route stated. The geometry is injected at render "
            "time; nothing here opens Blender."),
        "what_this_is_not": (
            "a decision, a render, or a promotion. Nothing here "
            "approves, accepts, promotes or asks for a headset test. "
            "Gary is the visual gate."),
        "review_matrix": dh.decompose_review_tokens(),
        "harness_counts": dh.cell_count(),
        "region_focus": (None if region_focus is None
                         else str(getattr(region_focus, "value",
                                          region_focus))),
        "legs_digest": vlegs.legs_digest(),
        "camera_plan_digest": cameraplan.plan()["plan_digest"],
        "cameras": cameras.camera_document(),
        "routing": routing.route_audit(),
        "reference_gaps": gaps.gaps_block(),
        "opposition_conflict": dh.opposition_conflict(),
        "bideltoid": _bideltoid_block(),
        "unquotable": _unquotable_block(),
        "rows": row_list,
        "census": census(row_list),
        "renders_nothing": (
            "z11-hand-shell holds the capacity-1 Blender lease and is "
            "the canonical writer for this wave. The final packet is "
            "rendered by z14-review-packet under that lease, not here."),
    }
    body["packet_digest"] = digest(
        {k: v for k, v in body.items() if k != "packet_digest"})
    body["validation"] = validate(body)
    return body


def _bideltoid_block() -> dict:
    """Both numbers, labelled, neither picked, no midpoint — and the
    provenance, because the row they are measured on samples shoulder
    slope 186 mm above the joint."""
    sheet = vlegs.authority_panel()["design_targets"]
    return {
        "primary_target_mm": sheet["bideltoid_mm_primary_target"],
        "lower_acceptable_boundary_mm":
            sheet["bideltoid_mm_lower_acceptable_boundary"],
        "carry": "BOTH, labelled",
        "pick": "NEITHER — that is Gary's",
        "midpointing": "FORBIDDEN",
        "do_not_midpoint_why": sheet["do_not_midpoint"],
        "provenance_caveat": (
            "Ruling 6: never present a station number as though the "
            "geometry should have chased it. The row this is measured on "
            "samples shoulder slope 186 mm ABOVE the joint, on a garment "
            "crest rather than on the deltoid, so the number is "
            "PROVENANCE and not a target the mesh may be deformed to "
            "satisfy. Final authority is canonical references plus "
            "anatomical continuity plus deformation quality."),
    }


def _unquotable_block() -> dict:
    return {
        "names": ["MASTER_DELTOID_CAP_DEPTH"],
        "why": (
            "UNRESOLVED. The approved master has no armature, therefore "
            "no joint separation, therefore no cap depth to state. It "
            "appears in no panel, no caption and no number in this "
            "packet."),
    }


# ---------------------------------------------------------------------
# validation — the packet refuses to be a decision
# ---------------------------------------------------------------------

#: Reused from `factory.visualqa.packet`, not re-typed. Matched EXACTLY
#: on the final path segment: a substring rule reported the packet's own
#: subject `approved_master` as a decision, which is how that set came
#: to be exact in the first place.
def _forbidden_keys() -> frozenset:
    from factory.visualqa import packet as vpacket
    return vpacket.FORBIDDEN_KEYS


def _walk_keys(node, path="") -> list:
    found = []
    if isinstance(node, dict):
        for key, value in node.items():
            found.append(f"{path}/{key}")
            found.extend(_walk_keys(value, f"{path}/{key}"))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(_walk_keys(value, f"{path}/{index}"))
    return found


def validate(body: dict) -> dict:
    """Every refusal, all at once — never first-only."""
    problems: list = []
    row_list = body.get("rows", [])

    if len(row_list) != len(cells()):
        problems.append(
            f"the packet carries {len(row_list)} cells and the review "
            f"matrix has {len(cells())}")

    ids = [row["cell_id"] for row in row_list]
    if len(set(ids)) != len(ids):
        problems.append("two cells share an id")
    board_ids = [f"{row['region']}__{row['pose']}" for row in row_list]
    if len(set(board_ids)) != len(board_ids):
        problems.append(
            "two cells would compose to the same board filename")

    for row in row_list:
        by_id = {p.get("leg_id"): p for p in row["panels"]}
        original = by_id.get(ORIGINAL_LEG_ID)
        if original is None:
            problems.append(
                f"{row['cell_id']}: the approved original is missing from "
                "the row. Dropping it is the failure this packet exists "
                "to prevent.")
        elif not original["pose_mismatch"]:
            problems.append(
                f"{row['cell_id']}: the original is not marked "
                "pose-mismatched, and it can only ever be in "
                "`as_authored`")

        for pair in row["pairs"]:
            if pair["intended_comparability"] != \
                    Comparability.MATCHED_COMPARABLE.value:
                continue
            poses = set()
            for leg_id in pair["between"]:
                panel = by_id.get(leg_id)
                if panel is None:
                    problems.append(
                        f"{row['cell_id']}: pair names {leg_id!r}, which "
                        "is not a panel of its row")
                    continue
                if panel.get("pose_mismatch"):
                    problems.append(
                        f"{row['cell_id']}: {leg_id} is "
                        "MATCHED_COMPARABLE while its panel is in "
                        f"pose {panel['pose']}, not {row['pose']}")
                poses.add(panel.get("pose"))
            # `str()` before sorting: the drawn AUTHORITY panel carries
            # `pose: None`, and a corrupt packet that claimed it was
            # MATCHED_COMPARABLE would otherwise crash the validator on
            # `None < str` instead of reporting the problem. A validator
            # that raises the wrong exception is a validator whose output
            # nobody trusts.
            if len(poses) > 1:
                problems.append(
                    f"{row['cell_id']}: a MATCHED_COMPARABLE pair spans "
                    f"poses {sorted(str(p) for p in poses)}")
            if not row["camera_recipe"]["grounded"]:
                problems.append(
                    f"{row['cell_id']}: a MATCHED_COMPARABLE pair on a "
                    "view with no grounded camera recipe")
            if not row["rejected_route"]["granted"]:
                problems.append(
                    f"{row['cell_id']}: a MATCHED_COMPARABLE pair while "
                    "the rejected column is "
                    f"{row['rejected_route']['refusal']}")
            if pair.get("certifiable") and \
                    row["camera_lock"].get("granted"):
                problems.append(
                    f"{row['cell_id']}: the world-lock is reported "
                    "GRANTED host-side. A lock is granted by measurement "
                    "at render time and never by this module.")

    try:
        gaps.assert_declared({"reference_gaps": body["reference_gaps"]})
    except Exception as exc:                       # PacketError
        problems.append(str(exc))
    try:
        gaps.assert_no_silent_upgrade()
    except Exception as exc:
        problems.append(str(exc))

    forbidden = _forbidden_keys()
    offenders = sorted({
        key.rsplit("/", 1)[-1] for key in _walk_keys(body)
        if key.rsplit("/", 1)[-1].lower() in forbidden})
    if offenders:
        problems.append(
            f"the packet carries keys that read as a decision: "
            f"{offenders}. This package produces evidence and never a "
            "verdict; Gary is the visual gate.")

    # SCANNED WITH THE DECLARATION REMOVED. `unquotable` is the block
    # that NAMES what may not be quoted, so scanning the whole document
    # makes the declaration its own offence -- which it did, on the first
    # run of this validator. `board_render.board_index` carries the same
    # list for the same reason. What is forbidden is a VALUE attributed
    # to the name, anywhere else in the packet.
    scanned = {k: v for k, v in body.items() if k != "unquotable"}
    text = canonical_json(scanned)
    for name in body["unquotable"]["names"]:
        if name in text:
            problems.append(
                f"{name} is UNRESOLVED and is quoted outside the block "
                "that declares it unquotable")
    forbidden_midpoint = (
        body["bideltoid"]["primary_target_mm"]
        + body["bideltoid"]["lower_acceptable_boundary_mm"]) / 2.0
    if repr(forbidden_midpoint) in text or f"{forbidden_midpoint}" in text:
        problems.append(
            f"the packet contains {forbidden_midpoint}, the midpoint of "
            "the two bideltoid numbers. Gary's ruling forbids "
            "midpointing them: one is a design target and the other a "
            "lower acceptable boundary, which are two different kinds of "
            "number and not two authorities to average.")

    if problems:
        raise PacketDriverError(
            f"{len(problems)} packet problem(s):\n  - "
            + "\n  - ".join(problems))
    return {
        "problems": 0,
        "cells": len(row_list),
        "verdict": "PACKET_HONEST",
        "what_that_means": (
            "every refusal this module knows how to make has been made, "
            "and no field in the packet reads as a decision. It is NOT a "
            "statement that the avatar is right."),
    }
