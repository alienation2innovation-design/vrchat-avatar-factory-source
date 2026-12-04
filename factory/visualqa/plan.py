"""The render plan: every panel, every camera, every honest verdict.

This is the runnable half of the recipe. It names, for every region and
every pose, exactly which artefact is rendered through exactly which
camera, and what a human may conclude from putting the results side by
side. It renders nothing — Z3 holds the capacity-1 Blender lease — and
`state` says so panel by panel rather than pretending.

THE CAMERA ANCHOR, WHICH IS THE WHOLE DESIGN

Z2-R's 13 cameras are subject-attached: their `up` IS the approved
master's own fitted arm axis. Reusing one on a T-posed candidate aims it
44-48 degrees off. So this plan does not reuse them as matrices. It
reuses them as a RECIPE — resolution, orthographic scale, mm/px,
stand-off, clip slab — and resolves placement once per pose from a
declared ANCHOR leg, then locks that camera for every other leg in the
row.

    ORIGINAL    SUBJECT_RESOLVED, and it is the anchor of exactly one
                pose: `as_authored`, the only pose it has. It is unrigged
                and may not be posed.
    REJECTED    the anchor for every ruling pose. It is what is shipping
                now, so it is the frame the proposal is judged in.
    NEW         WORLD_LOCKED onto the rejected leg's camera. Identical
                camera, identical scale, identical pose, identical
                lighting, identical framing — which is the brief.

And the failure mode is kept visible instead of engineered away: if the
new shoulder moves the arm far enough that one camera cannot frame both,
`transfer_verdict()` fails and the row is reported FRAMING_INVALID. That
is not an obstacle. A candidate whose arm has moved 48 degrees from the
thing it replaces is a fact Gary wants on the board.

INTENDED, NOT MEASURED

Every comparability in a PLAN is `intended_comparability`. No pixels
exist yet, so a plan cannot state a result. `packet.py` re-derives the
same field as `comparability` once panels are on disk, and downgrades
where evidence disagrees. A plan that called itself a result would be
the same false green this repository keeps paying for, one layer up.
"""

from __future__ import annotations

from factory.visualqa import cameraplan, gaps, legs, regions
from factory.visualqa.contracts import (
    Aspect,
    BRIEF_REGION_ORDER,
    BriefRegion,
    CameraMode,
    Comparability,
    Leg,
    PanelKind,
    PanelState,
    PoseId,
    RULING_POSES,
    VisualQAError,
    canonical_json,
    digest,
)

PLAN_VERSION = "af-visualqa-plan-0.1.0"

__all__ = [
    "PLAN_VERSION", "VIEW_PREFERENCE", "primary_view_for", "panels_for",
    "pairs_for", "row_for", "build", "plan_digest", "render_jobs",
]


#: Which rendered view best shows a region, most-preferred first. The
#: rule, applied in `primary_view_for`: take the first view in this
#: order that the region actually has, skipping any whose alpha is
#: body-contaminated or which is marked diagnostic-only. A skipped view
#: is still listed on the row as a secondary — dropped views are how a
#: packet quietly stops showing something.
VIEW_PREFERENCE: dict = {
    Aspect.ANTERIOR: ("arm_anterior_l", "arm_anterior_r", "hand_palmar_l",
                      "arm_lateral_l"),
    Aspect.POSTERIOR: ("arm_posterior_l", "arm_posterior_r",
                       "forearm_dorsal_l", "hand_dorsal_l",
                       "arm_lateral_l"),
    Aspect.WHOLE: ("shoulder_coronal_l", "hand_palmar_l", "hand_dorsal_l",
                   "hand_lateral_l", "forearm_dorsal_l", "arm_anterior_l",
                   "arm_posterior_l", "axilla_apose_l", "arm_lateral_l",
                   "forearm_lateral_l"),
    Aspect.LATERAL: ("shoulder_coronal_l", "arm_lateral_l"),
}


def _usable(view_id: str) -> bool:
    return (view_id not in cameraplan.BODY_CONTAMINATED_ALPHA
            and view_id not in cameraplan.DIAGNOSTIC_ONLY_VIEWS)


def primary_view_for(region) -> dict:
    """The view a region's board is built from, and why.

    Returns the choice AND the rejected alternatives with reasons, so a
    reader can see the view that was not chosen rather than inferring
    that it does not exist.
    """
    brief = BriefRegion(str(region)) if not isinstance(region, BriefRegion) \
        else region
    available = list(regions.rendered_views_for(brief))
    aspect = regions.aspect_of(brief)
    order = [v for v in VIEW_PREFERENCE.get(aspect, ()) if v in available]
    order += [v for v in available if v not in order]

    chosen = next((v for v in order if _usable(v)), None)
    skipped = []
    for view in order:
        if view == chosen:
            continue
        why = []
        if view in cameraplan.BODY_CONTAMINATED_ALPHA:
            why.append("alpha is the limb UNIONED WITH THE BODY; usable "
                       "as a picture, never as a silhouette")
        if view in cameraplan.DIAGNOSTIC_ONLY_VIEWS:
            why.append("DIAGNOSTIC ONLY — the shape of an axilla at an "
                       "abduction nobody designed; nothing may cite it")
        skipped.append({"view": view,
                        "why": "; ".join(why) or "a lower-preference view"})

    return {
        "region": brief.value,
        "aspect": aspect.value,
        "primary_view": chosen,
        "secondary_views": skipped,
        "no_primary_view_why": None if chosen else (
            "every rendered view of this region is body-contaminated or "
            "diagnostic-only, or there is no rendered view at all. The "
            "region still appears in the packet — as a flagged gap with "
            "no picture, which is the honest panel."),
    }


def _anchor_for(pose: PoseId) -> Leg:
    return Leg.ORIGINAL if pose is PoseId.AS_AUTHORED else Leg.REJECTED


def panels_for(region, pose: PoseId, view_id: str | None) -> list[dict]:
    """One panel per leg that can supply this (region, pose)."""
    brief = BriefRegion(str(region)) if not isinstance(region, BriefRegion) \
        else region
    anchor = _anchor_for(pose)
    recipe = None
    if view_id is not None:
        frame = cameraplan.frame(view_id)
        recipe = {k: frame[k] for k in cameraplan.RECIPE_FIELDS}

    out: list[dict] = []

    # THE ORIGINAL IS IN EVERY ROW, IN ITS OWN POSE.
    #
    # It can never be posed to match a candidate — armatures: 0, and the
    # authority contract refuses it — so the tidy answer would be to
    # mark it IMPOSSIBLE in every ruling-pose row and drop it. That
    # answer is what this lane exists to prevent: it is the same shape
    # as switching reference authority off at the neck with a mask file.
    # Gary would then never see the approved character beside the
    # proposal in any board he is actually asked to judge.
    #
    # So it appears, RENDERED, in its own `as_authored` pose, carrying
    # an explicit pose mismatch. Gary's ruling option (C): label the
    # comparison POSE-CONFOUNDED and never certify or reject anatomy
    # from it. Shown and labelled beats absent.
    original = legs.by_id("approved_master")
    has_frame = view_id is not None
    pose_mismatch = pose is not PoseId.AS_AUTHORED
    out.append({
        "leg": Leg.ORIGINAL.value,
        "leg_id": original["id"],
        "kind": PanelKind.MATCHED.value,
        "state": (PanelState.RENDERED.value if has_frame
                  else PanelState.IMPOSSIBLE.value),
        "pose": PoseId.AS_AUTHORED.value,
        "pose_mismatch": pose_mismatch,
        "pose_mismatch_detail": None if not pose_mismatch else {
            "row_pose": pose.value,
            "panel_pose": PoseId.AS_AUTHORED.value,
            "abduction_from_vertical_deg":
                original["pose_measured"]["abduction_from_vertical_deg"],
            "elbow_flexion_deg": original["pose_measured"][
                "elbow_flexion_between_axis_segments_deg"],
            "why_it_cannot_be_fixed": (
                "armatures: 0. The limb authority contract refuses to "
                "pose the approved original — there is nothing to pose, "
                "and posing it would invent authority."),
        },
        "camera_mode": (CameraMode.SUBJECT_RESOLVED.value if has_frame
                        else None),
        "is_camera_anchor": anchor is Leg.ORIGINAL and has_frame,
        "source": ("builds/_review/z2r-reference/renders/"
                   f"{view_id}.png" if has_frame else None),
        "frame_sha256": (cameraplan.frame(view_id)["frame_sha256"]
                         if has_frame else None),
        "why_not": None if has_frame else (
            "no usable rendered view of this region exists"),
    })

    try:
        rejected = legs.rejected_for_region(brief.value)
    except VisualQAError as exc:
        rejected = None
        rejected_refusal = str(exc)
    else:
        rejected_refusal = None

    if rejected is None:
        out.append({
            "leg": Leg.REJECTED.value, "leg_id": None,
            "kind": PanelKind.MATCHED.value,
            "state": PanelState.IMPOSSIBLE.value,
            "pose": pose.value, "pose_mismatch": False,
            "camera_mode": None, "is_camera_anchor": False,
            "source": None, "frame_sha256": None,
            "why_not": rejected_refusal,
        })
    else:
        supplies = bool(legs.can_supply(rejected["id"], pose))
        out.append({
            "leg": Leg.REJECTED.value,
            "leg_id": rejected["id"],
            "kind": PanelKind.MATCHED.value,
            "state": (PanelState.PENDING_RENDER.value if supplies
                      else PanelState.IMPOSSIBLE.value),
            "pose": pose.value,
            "pose_mismatch": False,
            "camera_mode": (CameraMode.SUBJECT_RESOLVED.value if supplies
                            else None),
            "is_camera_anchor": anchor is Leg.REJECTED and supplies,
            "source": rejected["path"],
            "artefact_sha256": rejected["sha256"],
            "rejected_for": rejected["rejected_for"],
            "rejected_by": rejected["rejected_by"],
            "frame_sha256": None,
            "why_not": None if supplies else (
                "a rigged artefact may not be posed to imitate the "
                "approved original's unposable rest state"),
        })

    new = legs.by_id("z3_candidates")
    supplies = bool(legs.can_supply(new["id"], pose))
    out.append({
        "leg": Leg.NEW.value,
        "leg_id": new["id"],
        "kind": PanelKind.MATCHED.value,
        "state": (PanelState.PENDING_RENDER.value if supplies
                  else PanelState.IMPOSSIBLE.value),
        "pose": pose.value,
        "pose_mismatch": False,
        "camera_mode": (CameraMode.WORLD_LOCKED.value if supplies else None),
        "camera_locked_to": (Leg.REJECTED.value if supplies else None),
        "is_camera_anchor": False,
        "source": None,
        "resolve_at": new["resolve_at"],
        "namespace": new["namespace"],
        "frame_sha256": None,
        "why_not": None if supplies else (
            "a rigged artefact may not be posed to imitate the "
            "approved original's unposable rest state"),
    })

    sheet = legs.authority_panel()
    sheet_views = [v for v, a in regions.sheet_views_for(brief)
                   if a == "PRIMARY"]
    out.append({
        "leg": None,
        "leg_id": sheet["id"],
        "kind": PanelKind.AUTHORITY.value,
        "state": (PanelState.RENDERED.value if sheet_views
                  else PanelState.IMPOSSIBLE.value),
        "pose": None,
        "pose_mismatch": False,
        "camera_mode": None,
        "is_camera_anchor": False,
        "source": sheet["source_lock_id"],
        "artefact_sha256": sheet["sha256"],
        "sheet_views": sheet_views,
        "authority": sheet["authority"] if sheet_views else None,
        "why_not": None if sheet_views else (
            "no drawn view grants this region PRIMARY authority. This is "
            "a REFERENCE GAP and the packet flags it as one."),
    })

    if recipe is not None:
        for panel in out:
            if panel["kind"] == PanelKind.MATCHED.value and \
                    panel["state"] != PanelState.IMPOSSIBLE.value:
                panel["camera_recipe"] = recipe
    return out


def pairs_for(panels: list[dict], pose: PoseId,
              view_id: str | None) -> list[dict]:
    """Comparability, PER PAIR, because a row is not one comparison.

    ORIGINAL-vs-NEW and REJECTED-vs-NEW sit in the same row and are not
    the same claim: one is pose-confounded by construction and the other
    is the matched comparison the brief asked for. Collapsing the row to
    a single verdict would either overstate the first or throw away the
    second.
    """
    live = [p for p in panels if p["state"] != PanelState.IMPOSSIBLE.value]
    out = []
    diagnostic = view_id in cameraplan.DIAGNOSTIC_ONLY_VIEWS
    for i, a in enumerate(live):
        for b in live[i + 1:]:
            out.append(_pair(a, b, pose, diagnostic))
    return out


def _pair(a: dict, b: dict, pose: PoseId, diagnostic: bool) -> dict:
    ids = sorted([a["leg_id"] or "?", b["leg_id"] or "?"])
    kinds = {a["kind"], b["kind"]}

    if PanelKind.AUTHORITY.value in kinds:
        return {
            "between": ids,
            "intended_comparability": Comparability.NOT_COMPARABLE.value,
            "why": ("drawn artwork against a render. There is no camera "
                    "to match, and no pixel distance between them means "
                    "anything. The artwork is in the packet because it "
                    "GOVERNS, not because it can be differenced."),
            "certifiable": False,
        }

    if diagnostic:
        return {
            "between": ids,
            "intended_comparability": Comparability.NOT_COMPARABLE.value,
            "why": ("this view is DIAGNOSTIC ONLY. Nothing may cite it, "
                    "so no pair drawn on it may be certified."),
            "certifiable": False,
        }

    # Keyed off the PANELS' poses, never the row's. The original's panel
    # carries `as_authored` in every row, so this fires wherever it is
    # paired with a posed candidate — which is the point of putting it
    # in the row at all.
    if a["pose"] != b["pose"] or a["pose_mismatch"] or b["pose_mismatch"]:
        off_l = cameraplan.angle_between_deg(
            cameraplan.arm_axis("L"), (1.0, 0.0, 0.0))
        return {
            "between": ids,
            "poses": {a["leg_id"]: a["pose"], b["leg_id"]: b["pose"]},
            "intended_comparability": Comparability.POSE_CONFOUNDED.value,
            "why": (
                "the approved original is unrigged and its arm is flexed "
                "15.397 deg (L) / 14.582 deg (R) at the elbow, at "
                "44.433 / 44.192 deg of abduction. Gary's ruling: do not "
                "compare its raw arm silhouette against a straight "
                "T-posed candidate and call the difference anatomical "
                "drift."),
            "also": Comparability.FRAMING_INVALID.value,
            "also_why": (
                f"and the cameras cannot be shared either: the original's "
                f"own fitted arm axis is {off_l:.4f} deg off a T-pose "
                f"axis, so a WORLD_LOCKED transfer of its camera aims at "
                f"where its arm was."),
            "certifiable": False,
            "normalisation_options": [
                "(A) normalise for the known flexion where mathematically "
                "or visually defensible",
                "(B) compare local regions or sections insensitive to "
                "pose",
                "(C) label the comparison POSE-CONFOUNDED and never "
                "certify or reject anatomy from it",
            ],
        }

    return {
        "between": ids,
        "intended_comparability": Comparability.MATCHED_COMPARABLE.value,
        "why": (
            f"both legs are rigged, both are posed to {pose.value}, and "
            "the NEW leg is WORLD_LOCKED onto the REJECTED leg's "
            "resolved camera — identical camera, scale, pose, lighting "
            "and framing."),
        "certifiable": True,
        "conditional_on": [
            "transfer_verdict(new_arm_axis) passes at 2.0 deg against the "
            "anchor's axis — if the new shoulder moved the arm further "
            "than that, one camera cannot frame both and the row becomes "
            "FRAMING_INVALID rather than being re-tolerated",
            "both panels rendered in the SAME Blender session under the "
            "same render settings",
            "legs.assert_unmoved() — the candidate's bytes are the bytes "
            "the plan described",
        ],
    }


def row_for(region, pose: PoseId) -> dict:
    choice = primary_view_for(region)
    view_id = choice["primary_view"]
    panels = panels_for(region, pose, view_id)
    brief = BriefRegion(str(region)) if not isinstance(region, BriefRegion) \
        else region
    gap = gaps.gap_for_region(brief)
    return {
        "region": brief.value,
        "canonical_region": regions.canonical_of(brief).value,
        "aspect": regions.aspect_of(brief).value,
        "pose": pose.value,
        "view": view_id,
        "view_choice": choice,
        "camera_anchor": _anchor_for(pose).value,
        "grounding": regions.grounding_of(brief).value,
        "reference_gap": None if gap is None else {
            "id": gap["id"],
            "why": gap["why"],
            "what_gary_is_being_shown": gap["what_gary_is_being_shown"],
        },
        "panels": panels,
        "pairs": pairs_for(panels, pose, view_id),
    }


def build(*, poses=None, region_order=None) -> dict:
    """The whole plan. Deterministic; the same inputs give the same digest."""
    poses = tuple(PoseId(p) for p in poses) if poses \
        else (PoseId.AS_AUTHORED,) + RULING_POSES
    order = tuple(BriefRegion(r) for r in region_order) if region_order \
        else BRIEF_REGION_ORDER

    rows = [row_for(region, pose) for region in order for pose in poses]

    certifiable = sum(1 for r in rows for p in r["pairs"] if p["certifiable"])
    confounded = sum(
        1 for r in rows for p in r["pairs"]
        if p["intended_comparability"] == Comparability.POSE_CONFOUNDED.value)

    body = {
        "schema": "af-visualqa-render-plan/1",
        "version": PLAN_VERSION,
        "what": ("every panel of the matched visual packet: which "
                 "artefact, through which camera, in which pose, and "
                 "what a human may conclude from putting them side by "
                 "side"),
        "renders_nothing": (
            "Z3 holds the capacity-1 Blender lease and is the only "
            "canonical geometry author for this wave. Every REJECTED and "
            "NEW panel is PENDING_RENDER by design, not by omission."),
        "camera_source": {
            "committed_plan_digest": cameraplan.plan()["plan_digest"],
            "subject_attachment": cameraplan.assert_subject_attached()[
                "verdict"],
            "consequence": (
                "the Z2-R matrices are reused as a RECIPE and re-resolved "
                "per pose from an anchor leg; they are never transferred "
                "WORLD_LOCKED across a pose change"),
        },
        "region_map_digest": regions.region_map_digest(),
        "legs_digest": legs.legs_digest(),
        "reference_gaps": gaps.gaps_block(),
        "poses": [p.value for p in poses],
        "regions": [r.value for r in order],
        "counts": {
            "rows": len(rows),
            "panels": sum(len(r["panels"]) for r in rows),
            "pairs": sum(len(r["pairs"]) for r in rows),
            "certifiable_pairs": certifiable,
            "pose_confounded_pairs": confounded,
        },
        "rows": rows,
    }
    body["plan_digest"] = digest(
        {k: v for k, v in body.items() if k != "plan_digest"})
    return body


def plan_digest() -> str:
    return build()["plan_digest"]


def render_jobs(plan_body: dict | None = None) -> dict:
    """The plan reduced to what a Blender runner needs, once the lease
    is free. One job per (leg artefact, pose), with the camera recipes
    it must resolve and lock.

    Emitted separately from the plan because a renderer should not have
    to parse comparability prose to know what to open, and because the
    job list is the thing that gets diffed when somebody asks "did the
    render do what the plan said".
    """
    body = plan_body or build()
    jobs: dict = {}
    for row in body["rows"]:
        if row["view"] is None:
            continue
        for panel in row["panels"]:
            if panel["state"] != PanelState.PENDING_RENDER.value:
                continue
            key = f"{panel['leg_id']}::{row['pose']}"
            job = jobs.setdefault(key, {
                "leg": panel["leg"],
                "leg_id": panel["leg_id"],
                "pose": row["pose"],
                "artefact": panel.get("source"),
                "artefact_sha256": panel.get("artefact_sha256"),
                "resolve_at": panel.get("resolve_at"),
                "camera_mode": panel["camera_mode"],
                "camera_locked_to": panel.get("camera_locked_to"),
                "views": {},
            })
            job["views"].setdefault(row["view"], panel.get("camera_recipe"))

    ordered = {k: jobs[k] for k in sorted(jobs)}
    return {
        "schema": "af-visualqa-render-jobs/1",
        "version": PLAN_VERSION,
        "plan_digest": body["plan_digest"],
        "render_settings": cameraplan.plan()["render_settings"],
        "blender": cameraplan.plan()["blender"],
        "lease": ("Z3 holds it. Do not open Blender to satisfy this file; "
                  "run it when the lease is released."),
        "job_count": len(ordered),
        "jobs": ordered,
    }


def as_json(body: dict) -> str:
    return canonical_json(body)
