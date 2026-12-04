"""The cameras, RE-DERIVED — not inherited from the lane that died.

`docs/r14/z14-packet-driver.md` carries two claims from `z6-shoulder-board`
and marks them UNVERIFIED:

    (1) the world-lock fails for SIX OF SEVEN views
    (2) z6 was making the lock MEASUREMENT-granted rather than
        LABEL-granted when it died

Both are re-derived here from committed files, and both hold. The
denominator in (1) was never written down anywhere, which is most of why
it needed re-deriving: "seven" is not seven of the thirteen Z2-R
cameras. It is the seven that are actually USED — the distinct primary
views `factory.visualqa.plan.primary_view_for` selects across the
brief's thirteen regions, which is the same seven
`board_render.VIEW_RECIPE` binds and says so: "Only the seven views the
20 jobs actually name are bound here."

`world_lock_audit()` computes that set twice, from the two independent
sources, and refuses if they disagree.

WHAT SIX OF SEVEN ACTUALLY MEANS, WHICH IS SHARPER THAN THE CLAIM

Six of the seven carry an `up` vector that IS the approved original's own
fitted anatomy — five the arm axis [-0.671293, 0.198672, 0.71407], one
the hand long axis. The seventh, `shoulder_coronal_l`, has `up` = world
+Z and `forward` = world +Y exactly.

So the seventh is NOT exempt; it fails somewhere else. Its `target_m` is
still a recon landmark — a shoulder point at [0.242772, -0.02267,
0.354675] — so its ORIENTATION is world-attached and its PLACEMENT is
subject-attached. Six views cannot transfer because they would be aimed
wrong; the seventh cannot transfer because it would be centred wrong.
Zero of seven transfer unconditionally, and the useful distinction is
that a rotation error is unfixable by translation while a translation
error is measurable in millimetres — which is exactly what
`board_render.lock_verdict` measures.

AND THE COST IS THE ORIGINAL'S OWN RECORDED NUMBER

`transfer_cost()` does not guess a candidate's arm axis; it has no
default for one, because a default would be an assumption about a rig
this lane never opened. What it does is compute the cost for the poses
whose world axis is fixed BY DEFINITION:

    arms_down     an arm along vertical. The angle to the original's
                  axis is 44.433 deg (L) / 44.192 deg (R) -- which is
                  the original's own recorded abduction from vertical,
                  arrived at from the direction cosines rather than
                  read off the field. The two agreeing is the check.
    tpose         an arm along the world side axis, 47.833 / 48.007 deg.

Against a 2.0 deg tolerance that is a factor of twenty. `forward_raise`
and `elbow_90` are NOT derivable host-side and are reported as such
rather than estimated.

ON (2): THE LOCK IS BOTH-GRANTED, AND SAYING "MEASUREMENT" ALONE IS A
TRAP THIS PACKAGE DECLINES

z6's `lock_verdict` docstring says "GRANTED BY MEASUREMENT, NEVER BY
LABEL", and its reason is verifiable and correct: the plan labels the
NEW leg `world_locked` to `rejected` in every row, but there is no such
thing as `rejected` singular. `route_audit()` in `routing.py` shows the
seven primary views are backed by THREE different rejected artefacts, so
the label names an artefact that does not exist.

But measurement alone cannot be the grant either, and this is where this
package parts company with the direction z6 was travelling: a lock
measured at render time is measured AFTER the pixels that depend on it
have been budgeted, and a row whose grant can only be known then is a
row that cannot be planned. So the grant here is CONJUNCTIVE and
ordered: the LABEL is a precondition checked host-side now (same pose,
both rigged, one named rejected artefact, a grounded recipe), and the
MEASUREMENT is a condition recorded now and discharged at render time by
`board_render.lock_verdict` against a one-pixel bound. A panel carries
`lock_state: LOCK_UNMEASURED` until then, and never a grant it has not
earned.
"""

from __future__ import annotations

from factory.packet.contracts import (
    PacketDriverError,
    Refusal,
    REFUSAL_WHY,
    Z2R_VIEW_FOR,
    digest,
)
from factory.visualqa import cameraplan

CAMERAS_VERSION = "af-packet-cameras-0.1.0"

#: The tolerance `cameraplan.transfer_verdict` applies, restated here
#: ONLY so this module's report can quote what it compared against. It
#: is not a second copy of the threshold: every verdict below is taken
#: from `cameraplan`, never recomputed with a local number.
TRANSFER_TOLERANCE_DEG = 2.0

#: World axes, as directions, not as opinions. `+Z` is vertical in this
#: plan and that is CHECKED rather than assumed: the angle between the
#: original's fitted arm axis and `+Z` comes out at its own recorded
#: `abduction_from_vertical_deg`, and `assert_vertical_is_z()` fails if
#: it ever stops doing so.
WORLD_UP = (0.0, 0.0, 1.0)
WORLD_SIDE = (1.0, 0.0, 0.0)

#: Which of Gary's ten poses puts the arm along a world axis that is
#: fixed by the pose's own definition, and which one.
#:
#: `abduction_90` is bound to the same frame as `tpose` and not to a
#: separate one: `board_render.POSE_BINDING` binds both to `tpose`, and
#: `deformharness` reports `abduction_90` REST_EQUIVALENT, because this
#: rig rests in a T-pose. Ninety degrees of abduction from the
#: anatomical position IS a T-pose.
POSE_WORLD_AXIS: dict = {
    "arms_down": ("WORLD_UP", WORLD_UP,
                  "an adducted arm lies along the vertical"),
    "tpose": ("WORLD_SIDE", WORLD_SIDE,
              "a T-posed arm lies along the world side axis"),
    "abduction_90": ("WORLD_SIDE", WORLD_SIDE,
                     "90 deg of abduction from the anatomical position "
                     "IS a T-pose, and this rig rests in one"),
}

__all__ = [
    "CAMERAS_VERSION", "TRANSFER_TOLERANCE_DEG", "POSE_WORLD_AXIS",
    "assert_vertical_is_z", "primary_view_set", "bound_view_set",
    "world_lock_audit", "transfer_cost", "transfer_costs",
    "recipe_for_view", "lock_grant", "camera_document",
]


def _board_render():
    """`blender_scripts` imported INSIDE the function, never at module
    level — `factory` must stay importable without it on the path.
    `factory.avatar.limbadapters` and `deformharness.row_comparability`
    both do exactly this, for the same reason."""
    from blender_scripts.authoring.motion import board_render
    return board_render


# ---------------------------------------------------------------------
# the frame this whole module reasons in
# ---------------------------------------------------------------------

def assert_vertical_is_z(tolerance_deg: float = 0.001) -> dict:
    """Prove +Z is vertical in the Z2-R plan, from the plan's own numbers.

    The rest of this module computes an arms-down transfer cost as the
    angle to `WORLD_UP`. If +Z were not vertical that number would be
    meaningless, so it is checked against the one field that already
    states the answer: each arm's recorded
    `abduction_from_vertical_deg`. Deriving it from the direction
    cosines and getting the recorded value back is the check.
    """
    doc = cameraplan.plan()
    checked = []
    for side in ("L", "R"):
        arm = doc["recon"]["arms"][side]
        derived = cameraplan.angle_between_deg(
            arm["axis_direction"], WORLD_UP)
        recorded = float(arm["abduction_from_vertical_deg"])
        if abs(derived - recorded) > tolerance_deg:
            raise PacketDriverError(
                f"the arm[{side}] axis is {derived:.4f} deg from +Z but "
                f"the plan records {recorded:.4f} deg of abduction from "
                "VERTICAL. Either +Z is not vertical in this plan or the "
                "recon is inconsistent, and every transfer cost this "
                "module computes would be measured against the wrong "
                "axis.")
        checked.append({
            "side": side,
            "derived_from_direction_cosines_deg": round(derived, 4),
            "recorded_abduction_from_vertical_deg": recorded,
            "agreement_deg": round(abs(derived - recorded), 6),
        })
    return {
        "verdict": "VERTICAL_IS_PLUS_Z",
        "tolerance_deg": tolerance_deg,
        "detail": checked,
        "why_it_matters": (
            "an arms-down camera is aimed along the vertical, so a cost "
            "measured against the wrong axis would be a plausible number "
            "that means nothing"),
    }


# ---------------------------------------------------------------------
# the seven views, computed twice
# ---------------------------------------------------------------------

def primary_view_set() -> tuple[str, ...]:
    """The distinct Z2-R views that serve as a PRIMARY view for one of
    the brief's thirteen regions. Derived live, never transcribed."""
    from factory.visualqa import plan as vplan
    from factory.visualqa.contracts import BRIEF_REGION_ORDER

    seen = []
    for region in BRIEF_REGION_ORDER:
        view = vplan.primary_view_for(region)["primary_view"]
        if view is not None and view not in seen:
            seen.append(view)
    return tuple(sorted(seen))


def bound_view_set() -> tuple[str, ...]:
    """The views `board_render.VIEW_RECIPE` binds a construction rule for."""
    return tuple(sorted(_board_render().VIEW_RECIPE))


def world_lock_audit() -> dict:
    """Re-derive the six-of-seven finding. Returns the working, not a verdict.

    Refuses if the two independent derivations of "the seven" disagree,
    because a claim whose denominator moved is not the claim that was
    made.
    """
    board_render = _board_render()
    from_plan = primary_view_set()
    from_recipe = bound_view_set()
    if from_plan != from_recipe:
        raise PacketDriverError(
            f"the seven views the render plan selects {from_plan} are "
            f"not the seven `board_render.VIEW_RECIPE` binds "
            f"{from_recipe}. z6's denominator has moved, so its "
            "'six of seven' cannot be re-derived against it.")

    doc = cameraplan.plan()
    subject_up, world_up_views = [], []
    for view_id in from_plan:
        frame = cameraplan.frame(view_id)
        rule = board_render.VIEW_RECIPE[view_id]
        record = {
            "view": view_id,
            "up_rule": rule["up"],
            "up": list(frame["up"]),
            "target_m": list(frame["target_m"]),
            "target_rule": rule["target"],
        }
        if rule["up"] == "WORLD_Z":
            record["orientation"] = "WORLD_ATTACHED"
            record["placement"] = "SUBJECT_ATTACHED"
            record["why"] = (
                "up is world +Z and forward is world +Y exactly, so this "
                "camera's ORIENTATION transfers. Its target is still a "
                "recon landmark, so its PLACEMENT does not: a world-lock "
                "here is a translation error, which is measurable in "
                "millimetres and is what `board_render.lock_verdict` "
                "measures against a one-pixel bound.")
            world_up_views.append(view_id)
        else:
            anatomy = board_render.anatomy_direction(rule["up"],
                                                     doc["recon"])
            off = cameraplan.angle_between_deg(frame["up"], anatomy)
            record["orientation"] = "SUBJECT_ATTACHED"
            record["placement"] = "SUBJECT_ATTACHED"
            record["up_equals"] = rule["up"]
            record["up_off_anatomy_deg"] = round(off, 9)
            record["why"] = (
                f"up IS the approved original's own {rule['up']}, to "
                f"{off:.2e} deg. A world-lock of this matrix onto a "
                "differently posed subject aims at where the original's "
                "arm was.")
            subject_up.append(view_id)

    return {
        "schema": "af-packet-world-lock-audit/1",
        "version": CAMERAS_VERSION,
        "z6_claim": "the world-lock fails for SIX OF SEVEN views",
        "z6_claim_state": "RE-DERIVED",
        "the_seven": list(from_plan),
        "the_seven_derived_twice": {
            "from_render_plan_primary_views": list(from_plan),
            "from_board_render_view_recipe": list(from_recipe),
            "agree": True,
        },
        "subject_attached_orientation": subject_up,
        "world_attached_orientation": world_up_views,
        "counts": {
            "views": len(from_plan),
            "orientation_does_not_transfer": len(subject_up),
            "orientation_transfers": len(world_up_views),
        },
        "verdict": (
            f"{len(subject_up)} of {len(from_plan)} views carry an `up` "
            "that IS the approved original's own fitted anatomy, so a "
            "WORLD_LOCKED transfer of those matrices is mis-aimed by "
            "tens of degrees. z6's count is confirmed and its "
            "denominator is now named."),
        "the_correction_z6_did_not_state": (
            f"the seventh view, {world_up_views}, is not exempt. Its "
            "orientation is world-fixed and its TARGET is still a recon "
            "landmark, so a world-lock there is mis-CENTRED rather than "
            "mis-aimed. Zero of seven transfer unconditionally."),
        "approves": "nothing. This is a camera audit.",
    }


# ---------------------------------------------------------------------
# what a transfer costs, per pose
# ---------------------------------------------------------------------

def transfer_cost(pose_id: str, *, side: str = "L") -> dict:
    """How far a Z2-R camera would miss, for a pose with a fixed axis.

    Returns a refusal record rather than a number for the poses whose
    world axis needs the rig. `forward_raise` and `elbow_90` are those:
    nothing host-side knows where a forward-raised arm points on a rig
    this lane has never opened, and an estimate would be a plausible
    number with no measurement behind it.
    """
    entry = POSE_WORLD_AXIS.get(str(pose_id))
    reference = cameraplan.arm_axis(side)
    if entry is None:
        return {
            "pose": pose_id, "side": side,
            "state": "NOT_DERIVABLE_HOST_SIDE",
            "reference_axis": list(reference),
            "why": (
                f"{pose_id!r} does not put the arm along a world axis "
                "fixed by its own definition, so its arm axis is a "
                "render-time measurement on a rig this lane has never "
                "opened. `cameraplan.transfer_verdict` deliberately has "
                "no default for a candidate axis, and neither does this."),
            "measured_by": ("the Blender-side probe at render time, then "
                            "`cameraplan.transfer_verdict`"),
        }

    axis_name, axis, why = entry
    verdict = cameraplan.transfer_verdict(
        axis, side=side, tolerance_deg=TRANSFER_TOLERANCE_DEG)
    elevation_only = abs(
        90.0 - cameraplan.angle_between_deg(reference, WORLD_UP)) \
        if axis_name == "WORLD_SIDE" else None
    out = {
        "pose": pose_id, "side": side,
        "state": "DERIVED",
        "pose_axis_name": axis_name,
        "pose_axis": list(axis),
        "pose_axis_why": why,
        "reference_axis": list(reference),
        "off_axis_deg": verdict["off_axis_deg"],
        "tolerance_deg": verdict["tolerance_deg"],
        "world_locked_transfer_valid": verdict["world_locked_transfer_valid"],
        "verdict": verdict["verdict"],
        "measured_by": "factory.visualqa.cameraplan.transfer_verdict",
    }
    if elevation_only is not None:
        out["elevation_only_deg"] = round(elevation_only, 4)
        out["elevation_only_why"] = (
            "the full angle is larger than the elevation difference "
            "because the original's arm is also swung forward: its axis "
            "carries a +Y component, so the arm is not in the coronal "
            "plane. Both are reported; the full 3D angle is the one "
            "that decides the transfer.")
    return out


def transfer_costs(poses=None) -> dict:
    """Every pose's transfer cost, both sides, with the totals."""
    from factory.motion.deformharness import BODY_POSES, HAND_POSES

    ordered = tuple(poses) if poses else tuple(BODY_POSES) + tuple(HAND_POSES)
    rows = {p: {s: transfer_cost(p, side=s) for s in ("L", "R")}
            for p in ordered}
    derived = [p for p in ordered
               if rows[p]["L"]["state"] == "DERIVED"]
    failing = [p for p in derived
               if not rows[p]["L"]["world_locked_transfer_valid"]]
    return {
        "schema": "af-packet-transfer-costs/1",
        "version": CAMERAS_VERSION,
        "tolerance_deg": TRANSFER_TOLERANCE_DEG,
        "vertical_check": assert_vertical_is_z(),
        "poses": rows,
        "derivable": derived,
        "not_derivable": [p for p in ordered if p not in derived],
        "failing_transfer": failing,
        "verdict": (
            f"every pose whose axis is derivable host-side "
            f"({sorted(derived)}) misses the {TRANSFER_TOLERANCE_DEG} deg "
            "tolerance, by a factor of about twenty. Not one of Gary's "
            "poses sits at the 44 deg the approved original was measured "
            "at, which is the only place a Z2-R camera is aimed correctly."
            if failing == derived else
            f"{sorted(failing)} miss the tolerance; "
            f"{sorted(set(derived) - set(failing))} do not."),
    }


# ---------------------------------------------------------------------
# the recipe a view may inherit, or the refusal
# ---------------------------------------------------------------------

def recipe_for_view(view: str) -> dict:
    """The camera recipe for one of Gary's six views, or why there isn't one.

    A grounded recipe is one `board_render.verify_recipe()` can check
    against a committed Z2-R frame. Four of Gary's six views have no
    Z2-R frame at all — Z2-R built thirteen LIMB cameras and no
    whole-body one — so this returns a refusal rather than pointing them
    at the nearest limb camera and calling it a recipe.
    """
    if view not in Z2R_VIEW_FOR:
        raise PacketDriverError(
            f"{view!r} is not one of Gary's six views "
            f"{sorted(Z2R_VIEW_FOR)}")
    view_id = Z2R_VIEW_FOR[view]
    settings = cameraplan.plan()["render_settings"]

    if view_id is None:
        return {
            "view": view,
            "z2r_view": None,
            "grounded": False,
            "refusal": Refusal.UNGROUNDED_CAMERA_RECIPE.value,
            "why": REFUSAL_WHY[Refusal.UNGROUNDED_CAMERA_RECIPE],
            "what_still_transfers": {
                "render_settings": dict(settings),
                "blender": cameraplan.plan()["blender"],
                "why": (
                    "identical engine, samples, exposure, view transform, "
                    "colour depth, film transparency and world for every "
                    "column. That is the whole of 'do not beautify': no "
                    "lighting, material or camera change that flatters "
                    "one column. It is exactly what a body view CAN "
                    "inherit, and it is not a camera."),
            },
            "what_does_not": list(cameraplan.RECIPE_FIELDS),
            "unblocked_by": (
                "a whole-body reference frame rendered under the Z2-R "
                "recipe, which needs the Blender lease and is not this "
                "lane's to author"),
        }

    frame = cameraplan.frame(view_id)
    board_render = _board_render()
    rule = board_render.VIEW_RECIPE[view_id]
    return {
        "view": view,
        "z2r_view": view_id,
        "grounded": True,
        "recipe": {k: frame[k] for k in cameraplan.RECIPE_FIELDS},
        "construction": {
            "up": rule["up"],
            "forward_nominal": rule["forward_nominal"],
            "forward_kind": rule["forward_kind"],
            "forward_sign": rule.get("forward_sign", 1.0),
            "target": rule["target"],
        },
        "render_settings": dict(settings),
        "blender": cameraplan.plan()["blender"],
        "diagnostic_only": view_id in cameraplan.DIAGNOSTIC_ONLY_VIEWS,
        "alpha_is_body_contaminated":
            view_id in cameraplan.BODY_CONTAMINATED_ALPHA,
        "camera_is_not_inherited": (
            "the RECIPE is inherited and the PLACEMENT is re-derived per "
            "subject. The Z2-R matrix itself is never transferred: its "
            "`up` is the approved original's own anatomy."),
        "lock_bound_mm": board_render.lock_bound_mm(view_id),
        "lock_bound_why": "one pixel at this view's own mm_per_px",
    }


def lock_grant(*, pose_a: str, pose_b: str, rigged_a: bool,
               rigged_b: bool, rejected_route: dict,
               view: str) -> dict:
    """May these two legs share one camera? Answered in the right order.

    LABEL FIRST, host-side, now: same pose, both rigged, exactly one
    named rejected artefact, and a grounded recipe. A row that fails any
    of those cannot be locked no matter what a render-time measurement
    says, and knowing that now is what lets a Lead plan.

    MEASUREMENT SECOND, at render time: `board_render.lock_verdict`
    against a one-pixel bound. Recorded here as an unmet condition, never
    as a grant.
    """
    recipe = recipe_for_view(view)
    blockers = []
    if pose_a != pose_b:
        blockers.append(
            f"the two panels declare different poses ({pose_a!r} vs "
            f"{pose_b!r}); a difference between them measures the pose "
            "as well as the shape")
    if not (rigged_a and rigged_b):
        blockers.append(
            "one of the two legs has no armature, so it cannot be posed "
            "into the other's frame at all")
    if not rejected_route.get("granted"):
        blockers.append(
            f"the rejected column is {rejected_route.get('refusal')}: "
            f"{rejected_route.get('why')}")
    if not recipe["grounded"]:
        blockers.append(
            f"the view has no grounded camera recipe "
            f"({recipe['refusal']})")

    if blockers:
        return {
            "view": view,
            "state": "LOCK_REFUSED_BY_LABEL",
            "granted": False,
            "blockers": blockers,
            "measurement_needed": False,
            "why": ("the label preconditions fail, so no render-time "
                    "measurement can grant this lock"),
        }
    return {
        "view": view,
        "state": Refusal.LOCK_UNMEASURED.value,
        "granted": False,
        "blockers": [],
        "measurement_needed": True,
        "bound_mm": recipe["lock_bound_mm"],
        "bound_why": recipe["lock_bound_why"],
        "discharged_by": ("blender_scripts.authoring.motion.board_render."
                          "lock_verdict, at render time, under the lease"),
        "why": REFUSAL_WHY[Refusal.LOCK_UNMEASURED],
        "and_the_label_is_not_enough_because": (
            "the render plan marks the NEW leg `world_locked` to "
            "`rejected` in every row, and there is no `rejected` "
            "singular: three artefacts were rejected and they back "
            "disjoint view sets. A label naming an artefact that does "
            "not exist is why this grant is conjunctive."),
    }


def camera_document() -> dict:
    """Everything this module can state, as one artefact."""
    body = {
        "schema": "af-packet-cameras/1",
        "version": CAMERAS_VERSION,
        "committed_plan_digest": cameraplan.plan()["plan_digest"],
        "subject_attachment": cameraplan.assert_subject_attached(),
        "vertical_check": assert_vertical_is_z(),
        "world_lock_audit": world_lock_audit(),
        "transfer_costs": transfer_costs(),
        "recipes": {v: recipe_for_view(v) for v in Z2R_VIEW_FOR},
        "renders_nothing": (
            "z11-hand-shell holds the capacity-1 Blender lease and is the "
            "canonical writer. This module opens nothing."),
        "approves": "nothing. Gary is the visual gate.",
    }
    body["cameras_digest"] = digest(
        {k: v for k, v in body.items() if k != "cameras_digest"})
    return body
