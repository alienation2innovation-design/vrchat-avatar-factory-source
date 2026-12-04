"""A whole-body camera recipe for Gary's front, 3/4, side and back —
grounded, and falsifiable.

THE PROBLEM, RESTATED SO THE SOLUTION IS OBVIOUSLY NOT A DODGE

`board_render.verify_recipe()` checks every limb-camera rule against a
committed Z2-R FRAME, and Z2-R built thirteen limb cameras and no
whole-body one. So the obvious reading of "grounded" — *there is a
committed frame this rule reproduces* — is unavailable for a body view
by construction, and `factory.packet.cameras.recipe_for_view` correctly
refuses `UNGROUNDED_CAMERA_RECIPE` rather than aiming a body caption at
an arm camera.

That refusal is right about the frame and wrong as a general claim. A
camera is a DIRECTION, a SIZE, a STANDOFF and a CLIP SLAB. Ask where
each of those four can come from and three of them turn out to have
committed sources that are not the Z2-R frame table:

    direction   the world frame and side convention the render recipe
                contract DECLARES, cross-checked against the recon
                landmarks and against the one Z2-R frame whose
                orientation is world-fixed
    size        `subject.bounds_m` — the approved original's own
                whole-body bounding box, the only committed whole-body
                measurement in this repository — times a margin read
                out of the contract's own multipliers
    standoff    the single value every slab-less Z2-R frame shares
    clip        the single pair every slab-less Z2-R frame shares

Every one of those is a committed number, and every rule below is
checked against it by `verify_body_recipe()`, which RAISES. The
negative controls are in the suite and they are the point: the arm
views' own `ortho_scale` FAILS body containment, the plan's only
portrait resolution FAILS body containment, and a flipped anterior or
lateral sign is caught by the recon rather than by a comment.

WHAT IS STILL NOT GROUNDED, AND IS SAID SO OUT LOUD

1.  **The value of `ortho_scale` for a POSED CANDIDATE.** The rule is
    grounded; the number it produces is grounded only for the subject
    whose bounds are committed, and that subject is the approved
    original, in its own A-pose, with `armatures: 0`. It will never be
    posed. `tpose_headroom_probe()` rigidly swings the original's own
    committed arm span into the world side axis and converts the
    question into a budget: the frame keeps about 192 mm of spare width
    PER SIDE with the arm flat, so an arm up to that much longer than
    the original's 640 mm span still fits, and a longer one clips
    fingertips in exactly the T-pose and abduction-90 cells — two of
    Gary's five body poses. The budget is not a candidate measurement.
    The scale must still be re-measured on the actual posed subjects,
    once, as a max over the panels of a row, or the row is not a matched
    camera. That is a render-time measurement and it is recorded here as
    an unmet condition, exactly the way `cameras.lock_grant` records the
    world-lock.

2.  **The 3/4 column's YAW, as artwork authority.** The camera below is
    the exact bisector of two grounded world directions and has zero
    free parameters, so a 3/4 view can be RENDERED on a grounded
    camera. It can never be CERTIFIED against the drawn three-quarter,
    and that is not a scheduling problem that a later lane fixes. The
    only committed statement of the sheet's 3/4 yaw is `+80.000 deg
    AT_BOUND` against a free anchor optimum of `-24.35 deg`: two numbers
    that disagree by 104.35 deg AND in sign, in a view granted authority
    over no region at all. RENDERED and CERTIFIED are different things
    and this module keeps them apart in the data, not only in prose.

WHAT THIS MODULE DOES NOT DO

It opens no Blender, authors no geometry, promotes nothing, records no
visual approval and suggests no headset test. Gary is the visual gate.
It does not edit `factory/packet/` or `factory/visualqa/`, which belong
to other lanes; the wiring that would let the packet consume this recipe
is a complete proposed replacement in this lane's output namespace.
"""

from __future__ import annotations

import math
import re

from factory.bodycam import sources
from factory.visualqa import cameraplan

RECIPE_VERSION = "af-bodycam-recipe-0.1.0"


class BodyCamError(Exception):
    """A body camera rule could not be grounded against a committed
    number, or was grounded and does not hold."""


#: Vertical. Not an opinion: `assert_vertical_is_z()` derives the angle
#: between each fitted arm axis and this vector from the direction
#: cosines and gets that arm's own recorded
#: `abduction_from_vertical_deg` back.
WORLD_UP: tuple = (0.0, 0.0, 1.0)

#: Gary's four body views, in his own order.
BODY_VIEW_ORDER: tuple = ("front", "three_quarter", "side", "back")

#: The ONE Z2-R frame whose orientation is world-fixed, and therefore
#: the only camera in the plan whose ORIENTATION half a body view may
#: inherit. Its PLACEMENT half may not: its `target_m` is a recon
#: landmark. Naming which half is reused is a requirement of this lane's
#: brief and the split is enforced below, not just described.
ORIENTATION_DONOR = "shoulder_coronal_l"

#: The signed anterior/posterior evidence in the plan: four frames whose
#: view NAME states which face of the arm they photograph, and whose
#: stored `forward` therefore fixes the sign of the world Y axis
#: relative to the character's front.
ANTERIOR_FRAMES: tuple = ("arm_anterior_l", "arm_anterior_r")
POSTERIOR_FRAMES: tuple = ("arm_posterior_l", "arm_posterior_r")

#: `ortho_scale` prose of the form "1.15 x the recon span <name>".
_MULTIPLIER_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)?)\s*x\s+the recon span\b", re.IGNORECASE)
#: prose of the form "identical to <other view>"
_IDENTICAL_RE = re.compile(r"^\s*identical to\s+(\S+)", re.IGNORECASE)
#: prose of the form "0.60 m" — a bare declared metre figure
_BARE_METRE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*m\b", re.IGNORECASE)

#: Directions are compared to this. The plan stores six decimals, so an
#: equality asserted tighter than a half-ulp would be asserting the
#: file's formatting. `board_render.RECIPE_TOL_DEG` is 0.02 for the same
#: reason; the rules here reduce to EXACT world axes rather than to
#: fitted anatomy, so they can be held far tighter.
DIRECTION_TOL_DEG = 1e-9

__all__ = [
    "RECIPE_VERSION", "BodyCamError", "WORLD_UP", "BODY_VIEW_ORDER",
    "ORIENTATION_DONOR", "DIRECTION_TOL_DEG",
    "assert_vertical_is_z", "assert_orientation_donor",
    "assert_anterior_is_minus_y", "assert_left_is_plus_x",
    "signed_angle_deg", "forward_for", "body_forwards",
    "assert_forward_set_is_consistent",
    "margin_precedents", "body_margin",
    "assert_ortho_scale_provenance",
    "committed_standoff", "committed_clip",
    "admissible_resolutions", "body_resolution",
    "projected_extents", "frame_extents_m", "containment",
    "ortho_scale_for_bounds", "mm_per_px",
    "tpose_headroom_probe", "recipe_for_body_view", "verify_body_recipe",
]


# ---------------------------------------------------------------------
# vector arithmetic, spelled out
# ---------------------------------------------------------------------

def _unsign_zero(x: float) -> float:
    """-0.0 -> 0.0.

    Cosmetic nowhere and load-bearing here: `back`'s forward is the
    componentwise negation of `front`'s, so two of its three components
    come out as negative zero. `-0.0 == 0.0` is True in Python but
    `[-0.0, -1.0, -0.0] == [0.0, -1.0, 0.0]` in a JSON file is a
    different string, and this package's directions end up in a digested
    document that other lanes compare.
    """
    return 0.0 if x == 0.0 else float(x)


def _norm(v) -> tuple:
    n = math.sqrt(sum(float(c) * float(c) for c in v))
    if n == 0.0:
        raise BodyCamError("a zero-length direction is not an axis")
    return tuple(_unsign_zero(float(c) / n) for c in v)


def _dot(a, b) -> float:
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _cross(a, b) -> tuple:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def signed_angle_deg(u, v) -> float:
    """Angle between two DIRECTIONS, 0..180, sign-sensitive.

    NOT `cameraplan.angle_between_deg`, and the difference is
    load-bearing here. That function takes `abs(dot)` because a FITTED
    AXIS has no inherent sign — comparing an axis with its own negation
    should give 0. A CAMERA FORWARD is the opposite case: a camera
    pointed the other way along the same line photographs the other side
    of the subject, which is precisely how `front` and `back` differ.
    Using the unsigned angle here would report `front` and `back` as the
    same camera. `board_render.verify_recipe` makes the same distinction
    for the palmar/dorsal pair and says so.
    """
    a, b = _norm(u), _norm(v)
    cross = _cross(a, b)
    return math.degrees(math.atan2(
        math.sqrt(sum(c * c for c in cross)), _dot(a, b)))


# ---------------------------------------------------------------------
# 1. the frame — grounded, and checked against the recon
# ---------------------------------------------------------------------

def assert_vertical_is_z(tolerance_deg: float = 0.001) -> dict:
    """+Z is vertical, derived from the plan's own direction cosines.

    Delegated to `factory.packet.cameras`, which already derives this,
    rather than recomputed with a local copy of the arithmetic. A second
    derivation of the same fact is a second thing to keep in step, and
    the failure mode this repository keeps hitting is two copies of one
    number drifting apart. `factory/packet/` is READ-ONLY to this lane
    and is read, not replaced.
    """
    from factory.packet import cameras as packet_cameras
    record = packet_cameras.assert_vertical_is_z(
        tolerance_deg=tolerance_deg)
    record["derived_by"] = "factory.packet.cameras.assert_vertical_is_z"
    record["consumed_not_recopied"] = (
        "the same fact derived twice is two facts to keep in step")
    return record


def assert_orientation_donor() -> dict:
    """`shoulder_coronal_l` carries world +Z up and world +Y forward
    EXACTLY, so its ORIENTATION — and only its orientation — transfers.

    Byte equality, not a tolerance. The brief requires any recipe that
    reuses a Z2-R frame to say WHICH HALF it reuses and why that half is
    safe, so the split is asserted here rather than described: `up` and
    `forward` are exact world axes and are taken; `target_m` is a recon
    landmark and is refused.
    """
    frame = cameraplan.frame(ORIENTATION_DONOR)
    up = [float(c) for c in frame["up"]]
    forward = [float(c) for c in frame["forward"]]
    if up != [0.0, 0.0, 1.0]:
        raise BodyCamError(
            f"{ORIENTATION_DONOR}.up is {up}, not world +Z exactly. The "
            "one Z2-R frame whose orientation was world-fixed is no "
            "longer world-fixed, so a body view has nothing left to "
            "inherit an orientation from.")
    if forward != [0.0, 1.0, 0.0]:
        raise BodyCamError(
            f"{ORIENTATION_DONOR}.forward is {forward}, not world +Y "
            "exactly.")
    target = [float(c) for c in frame["target_m"]]
    if target == [0.0, 0.0, 0.0]:
        raise BodyCamError(
            f"{ORIENTATION_DONOR}.target_m is the world origin. It is "
            "documented everywhere in this package as a RECON LANDMARK, "
            "and the whole orientation/placement split depends on it "
            "being one.")
    return {
        "donor": ORIENTATION_DONOR,
        "orientation_inherited": {"up": up, "forward": forward},
        "orientation_is": "WORLD_ATTACHED, byte-exact world axes",
        "placement_refused": {"target_m": target},
        "placement_is": "SUBJECT_ATTACHED, a recon shoulder landmark",
        "which_half": (
            "the ORIENTATION half is reused and it is safe because it "
            "is not a measurement of the original at all — it is two "
            "world axes that happen to be written into a frame. The "
            "PLACEMENT half is refused: a body view is centred on the "
            "SUBJECT'S OWN bounds, re-derived per subject, never on the "
            "original's shoulder."),
        "ortho_scale_also_refused": {
            "value_m": frame["ortho_scale_m"],
            "why": (
                "and this is the correction the render recipe contract "
                "does not make about itself. Its own recon job states "
                "'EVERY ortho_scale in VIEWS is a multiple of one of "
                "these recon spans, so nothing is framed on a number "
                "this recipe guessed'. That is false for exactly the "
                "two WORLD-ALIGNED views, which carry a bare declared "
                "metre figure instead — and the world-aligned view is "
                "the only one a body camera has anything to inherit "
                "from. See `assert_ortho_scale_provenance`."),
        },
    }


def assert_anterior_is_minus_y() -> dict:
    """The character faces world -Y, so a camera photographing its FRONT
    looks along world +Y.

    Two independent committed sources, and the check is that they agree:

    * the render recipe contract DECLARES `subject.frame` as "BLENDER
      world space, Z up, -Y forward, metres";
    * the plan CONTAINS four frames whose view names state which face of
      the arm they photograph, and every `arm_anterior_*` forward has a
      positive +Y component while every `arm_posterior_*` forward has a
      negative one.

    The second is the falsifiable half: a declaration is a sentence, but
    a sign in a stored direction can be wrong and can be caught.
    """
    subject = sources.subject_block()
    declared = str(subject.get("frame", ""))
    if "-Y" not in declared or "forward" not in declared.lower():
        raise BodyCamError(
            "the render recipe contract's `subject.frame` no longer "
            f"declares a forward axis: {declared!r}. The character's "
            "facing is then undeclared and `front` and `back` cannot be "
            "told apart by anything committed.")

    checked = []
    for view_id in ANTERIOR_FRAMES:
        y = float(cameraplan.frame(view_id)["forward"][1])
        if y <= 0.0:
            raise BodyCamError(
                f"{view_id}.forward has y={y}, but its own view id says "
                "it photographs the arm's ANTERIOR face. Either the "
                "character does not face -Y or the plan's naming is "
                "wrong; either way `front` cannot be constructed.")
        checked.append({"view": view_id, "forward_y": y, "face": "anterior"})
    for view_id in POSTERIOR_FRAMES:
        y = float(cameraplan.frame(view_id)["forward"][1])
        if y >= 0.0:
            raise BodyCamError(
                f"{view_id}.forward has y={y}, but its own view id says "
                "it photographs the arm's POSTERIOR face.")
        checked.append({"view": view_id, "forward_y": y, "face": "posterior"})

    return {
        "verdict": "CHARACTER_FACES_MINUS_Y",
        "declared_by": {
            "source": sources.RENDER_RECIPE_RELATIVE,
            "field": "subject.frame",
            "text": declared,
        },
        "falsified_against": checked,
        "consequence": {
            "front_camera_forward": [0.0, 1.0, 0.0],
            "back_camera_forward": [0.0, -1.0, 0.0],
            "why": (
                "a camera sits at `target - forward * stand_off` and "
                "looks along +forward, so a forward of world +Y puts "
                "the camera on the -Y side, which is the side the "
                "character faces. That is the same construction "
                "`board_render.camera_matrix` uses and it is why "
                "`arm_anterior_l` — an ANTERIOR view — carries a +Y "
                "forward."),
        },
    }


def assert_left_is_plus_x() -> dict:
    """+X is the CHARACTER'S LEFT, declared and then falsified against
    the recon's own left/right landmarks."""
    subject = sources.subject_block()
    declared = str(subject.get("convention", ""))
    if "+X" not in declared or "LEFT" not in declared.upper():
        raise BodyCamError(
            "the render recipe contract's `subject.convention` no "
            f"longer declares which world axis is the character's left: "
            f"{declared!r}. `side` is then a coin flip, and a coin flip "
            "is not a grounded camera.")

    recon = cameraplan.plan()["recon"]
    checked = []
    left_x = float(recon["hands"]["L"]["centroid_m"][0])
    right_x = float(recon["hands"]["R"]["centroid_m"][0])
    if not (left_x > 0.0 > right_x):
        raise BodyCamError(
            f"the recon puts the L hand at x={left_x} and the R hand at "
            f"x={right_x}. The contract declares +X is the character's "
            "LEFT and the recon does not agree, so nothing committed "
            "says which way a `side` camera should look.")
    checked.append({"landmark": "recon.hands[*].centroid_m",
                    "L_x": left_x, "R_x": right_x})

    l_target = float(cameraplan.frame("arm_anterior_l")["target_m"][0])
    r_target = float(cameraplan.frame("arm_anterior_r")["target_m"][0])
    if not (l_target > 0.0 > r_target):
        raise BodyCamError(
            f"arm_anterior_l is centred at x={l_target} and "
            f"arm_anterior_r at x={r_target}; the two arm frames "
            "contradict the declared side convention.")
    checked.append({"landmark": "frames[arm_anterior_*].target_m",
                    "L_x": l_target, "R_x": r_target})

    return {
        "verdict": "PLUS_X_IS_THE_CHARACTERS_LEFT",
        "declared_by": {
            "source": sources.RENDER_RECIPE_RELATIVE,
            "field": "subject.convention",
            "text": declared,
        },
        "falsified_against": checked,
        "consequence": {
            "side_camera_forward": [-1.0, 0.0, 0.0],
            "side_shown": "the character's LEFT",
            "why": (
                "the camera sits at `target - forward * stand_off`, so a "
                "forward of world -X puts it at +X, which the contract "
                "and the recon agree is the character's left. The left "
                "is chosen rather than the right because every Z2-R "
                "primary view and every sheet profile view in this "
                "campaign is a LEFT view, so a left `side` keeps the "
                "body column on the same side as the limb evidence it "
                "will be read beside."),
        },
    }


# ---------------------------------------------------------------------
# 2. the four directions — derived, never transcribed
# ---------------------------------------------------------------------

def body_forwards() -> dict:
    """Gary's four body views, as camera forward directions.

    `front` and `back` come from the anterior check, `side` from the
    lateral check, and `three_quarter` is the EXACT BISECTOR of `front`
    and `side` — a construction with no free parameter at all, which is
    what lets a 3/4 camera be grounded even though the drawn 3/4 view is
    worth nothing as authority.
    """
    front = tuple(assert_anterior_is_minus_y()
                  ["consequence"]["front_camera_forward"])
    back = tuple(_unsign_zero(-c) for c in front)
    side = tuple(assert_left_is_plus_x()
                 ["consequence"]["side_camera_forward"])
    three_quarter = _norm(tuple(front[i] + side[i] for i in range(3)))
    return {"front": front, "three_quarter": three_quarter,
            "side": side, "back": back}


def forward_for(view: str) -> tuple:
    forwards = body_forwards()
    if view not in forwards:
        raise BodyCamError(
            f"{view!r} is not one of Gary's four body views "
            f"{list(BODY_VIEW_ORDER)}")
    return forwards[view]


def assert_forward_set_is_consistent() -> dict:
    """The four directions form the frame they claim to.

    Every one of these can fail, and each failure means a different
    thing. They are asserted rather than assumed because a body board
    that quietly renders `front` and `back` from the same side is
    indistinguishable from a correct one until Gary opens it.
    """
    f = body_forwards()
    checked = []

    for view, direction in f.items():
        length = math.sqrt(sum(c * c for c in direction))
        if abs(length - 1.0) > 1e-12:
            raise BodyCamError(
                f"{view}: forward {direction} has length {length!r}")
        if abs(_dot(direction, WORLD_UP)) > 1e-12:
            raise BodyCamError(
                f"{view}: forward {direction} is not orthogonal to world "
                "+Z, so an up of world +Z would not be a rigid frame and "
                "Blender would silently re-orthogonalise it somewhere "
                "nothing here could see.")
        checked.append({"view": view, "forward": list(direction),
                        "unit_error": abs(length - 1.0),
                        "up_component": _dot(direction, WORLD_UP)})

    expected = {
        ("front", "back"): 180.0,
        ("front", "side"): 90.0,
        ("side", "back"): 90.0,
        ("front", "three_quarter"): 45.0,
        ("side", "three_quarter"): 45.0,
        ("back", "three_quarter"): 135.0,
    }
    angles = []
    for (a, b), want in expected.items():
        got = signed_angle_deg(f[a], f[b])
        if abs(got - want) > DIRECTION_TOL_DEG:
            raise BodyCamError(
                f"the angle from {a} to {b} is {got:.12f} deg, not "
                f"{want} deg. These four directions are not the frame "
                "this recipe claims, and two of Gary's views would be "
                "the same picture or the wrong picture.")
        angles.append({"between": [a, b], "expected_deg": want,
                       "measured_deg": got, "error_deg": abs(got - want)})

    return {
        "verdict": "FORWARD_SET_CONSISTENT",
        "tolerance_deg": DIRECTION_TOL_DEG,
        "directions": checked,
        "angles": angles,
        "three_quarter_construction": (
            "normalise(front + side). ZERO free parameters: it is the "
            "bisector of two directions that are themselves grounded, so "
            "there is no yaw for this lane to choose and none to get "
            "wrong. Its 45.000 deg to each is a consequence, not a "
            "setting, and the assertion above would fail if it stopped "
            "being one."),
    }


# ---------------------------------------------------------------------
# 3. the size — the contract's own multipliers, and its own bounds
# ---------------------------------------------------------------------

def assert_ortho_scale_provenance() -> dict:
    """Test the render recipe contract's universal claim about itself.

    It states, in `recon_job.steps`:

        "EVERY `ortho_scale` in VIEWS is a multiple of one of these
         recon spans, so nothing is framed on a number this recipe
         guessed."

    RETURNS the exceptions rather than raising on them. The exceptions
    are the finding: the claim holds for every SUBJECT-ATTACHED view and
    fails for exactly the two WORLD-ALIGNED ones, which carry a bare
    declared metre figure. That is not a defect to route around — it is
    the precedent that says a world-aligned Z2-R view was framed on a
    declared number, and it is why a body scale derived from
    `subject.bounds_m` is BETTER grounded than the one view a body
    camera would otherwise copy.

    Where the prose IS a multiplier, the arithmetic is checked: the
    stored `ortho_scale_m` divided by the stated multiple must give the
    recon span, and each of those spans must be a round centimetre —
    which is what a fitted span reported to two decimals looks like, and
    is a real check because a mis-stated multiplier would not produce
    one.
    """
    declared = sources.declared_ortho_scales()
    multiples, identical, bare, unparsed = {}, {}, {}, {}
    for view_id, record in sorted(declared.items()):
        prose = str(record["ortho_scale_prose"] or "")
        m = _MULTIPLIER_RE.match(prose)
        if m:
            multiples[view_id] = float(m.group(1))
            continue
        i = _IDENTICAL_RE.match(prose)
        if i:
            identical[view_id] = i.group(1)
            continue
        b = _BARE_METRE_RE.match(prose)
        if b:
            bare[view_id] = float(b.group(1))
            continue
        unparsed[view_id] = prose

    derived_spans = {}
    for view_id, multiple in multiples.items():
        stored = float(cameraplan.frame(view_id)["ortho_scale_m"])
        span = stored / multiple
        rounded = round(span, 2)
        if abs(span - rounded) > 1e-9:
            raise BodyCamError(
                f"{view_id}: ortho_scale {stored} divided by the stated "
                f"multiple {multiple} gives {span!r}, which is not a "
                "recon span reported to the centimetre. The contract's "
                "prose and its stored number disagree, so no multiplier "
                "read out of that prose may be reused.")
        derived_spans[view_id] = {"multiple": multiple,
                                  "ortho_scale_m": stored,
                                  "implied_recon_span_m": rounded}

    return {
        "claim": ("EVERY ortho_scale in VIEWS is a multiple of one of "
                  "these recon spans, so nothing is framed on a number "
                  "this recipe guessed"),
        "claim_source": (f"{sources.RENDER_RECIPE_RELATIVE}: "
                         "recon_job.steps[-1]"),
        "claim_holds": not bare and not unparsed,
        "multiplier_views": derived_spans,
        "inherit_views": identical,
        "bare_declared_metre_views": bare,
        "unparsed": unparsed,
        "finding": (
            "the claim is FALSE for exactly "
            f"{sorted(bare)} — the two views whose cameras are "
            "WORLD-ALIGNED rather than aimed along a fitted arm axis. "
            "Every subject-attached view is a checked multiple of a "
            "recon span; the two world-aligned ones are declared metre "
            "figures with no derivation. A whole-body camera is "
            "world-aligned by definition, so this is the precedent it "
            "inherits — and this recipe improves on it, because "
            "`subject.bounds_m` gives a body scale a committed span the "
            "declared 0.60 m never had."
            if bare else
            "the claim holds across every view in the contract."),
    }


def margin_precedents() -> dict:
    """The framing margins the contract itself uses, read from its prose.

    Not typed here. Three exist — 1.15 on the full arm, 1.25 on the
    forearm, 1.30 on the hand — and they disagree, so the margin is the
    ONE genuinely free parameter in this recipe. It is recorded as a
    choice with its reasoning rather than presented as a derivation.
    """
    provenance = assert_ortho_scale_provenance()
    values = {v: r["multiple"]
              for v, r in provenance["multiplier_views"].items()}
    if not values:
        raise BodyCamError(
            "the render recipe contract states no framing multiplier at "
            "all, so a body margin would be this lane's invention.")
    return {
        "by_view": values,
        "distinct": sorted(set(values.values())),
        "source": (f"{sources.RENDER_RECIPE_RELATIVE}: "
                   "views[*].ortho_scale prose"),
    }


def body_margin() -> float:
    """The framing margin a body view uses: the SMALLEST committed
    precedent.

    AN AUTHORING CHOICE, and the reasoning is recorded because the brief
    requires it. The three precedents disagree and nothing committed
    picks between them for a subject the contract never framed. The
    smallest is taken deliberately: a margin is the slack a containment
    gate has to eat before it fires, so the smallest precedent is the
    one that makes `containment()` bite hardest. A larger margin would
    be safer against clipping only by making the clip harder to detect,
    which is tuning the instrument.
    """
    return min(margin_precedents()["distinct"])


def projected_extents(bounds: dict, forward) -> dict:
    """How wide, tall and deep an axis-aligned box looks to this camera.

    The extent of a box's projection onto a unit direction `d` is
    `sum_i |d_i| * size_i` — exact for an axis-aligned box, no sampling
    and no bounding-sphere slack.
    """
    forward = _norm(forward)
    right = _cross(WORLD_UP, tuple(-c for c in forward))
    right = _norm(right)
    size = [float(c) for c in bounds["size"]]
    return {
        "forward": list(forward),
        "right": list(right),
        "horizontal_m": sum(abs(right[i]) * size[i] for i in range(3)),
        "vertical_m": sum(abs(WORLD_UP[i]) * size[i] for i in range(3)),
        "depth_m": sum(abs(forward[i]) * size[i] for i in range(3)),
    }


def frame_extents_m(ortho_scale_m: float, resolution) -> dict:
    """What an orthographic frame actually covers, in metres.

    `bpy.types.Camera.ortho_scale` sizes the LARGER pixel dimension, not
    the width. `board_render.ortho_scale_governs` exists so a test can
    assert that rather than assume it, and the render recipe contract
    calls getting it backwards a trap by name. Both dimensions are
    returned here so a containment check can never be written against
    the wrong one.
    """
    x, y = int(resolution[0]), int(resolution[1])
    larger = max(x, y)
    return {
        "resolution": [x, y],
        "governs": "y" if y >= x else "x",
        "width_m": ortho_scale_m * x / larger,
        "height_m": ortho_scale_m * y / larger,
    }


def mm_per_px(ortho_scale_m: float, resolution) -> float:
    x, y = int(resolution[0]), int(resolution[1])
    return ortho_scale_m / max(x, y) * 1000.0


def containment(bounds: dict, forward, *, ortho_scale_m: float,
                resolution) -> dict:
    """Does this frame CONTAIN the subject? The gate, and it can fail.

    This is what replaces `verify_recipe()`'s "reproduce the committed
    frame" for a view that has no committed frame. It is a weaker check
    in one sense — it does not prove the camera is the one Z2-R would
    have built — and a stronger one in another: an ungrounded scale that
    clips the subject fails it, and the arm views' own `ortho_scale`
    fails it on every body view, by a factor this function reports.
    """
    projected = projected_extents(bounds, forward)
    frame = frame_extents_m(ortho_scale_m, resolution)
    width_ratio = projected["horizontal_m"] / frame["width_m"]
    height_ratio = projected["vertical_m"] / frame["height_m"]
    fits = width_ratio <= 1.0 and height_ratio <= 1.0
    return {
        "fits": fits,
        "ortho_scale_m": ortho_scale_m,
        "frame": frame,
        "projected": projected,
        "width_fill": width_ratio,
        "height_fill": height_ratio,
        "governing_axis": "vertical" if height_ratio >= width_ratio
                          else "horizontal",
        "spare_width_mm": (frame["width_m"]
                           - projected["horizontal_m"]) * 1000.0,
        "spare_height_mm": (frame["height_m"]
                            - projected["vertical_m"]) * 1000.0,
        "clipped_by": None if fits else {
            "width_over_by_mm": max(
                0.0, (projected["horizontal_m"]
                      - frame["width_m"])) * 1000.0,
            "height_over_by_mm": max(
                0.0, (projected["vertical_m"]
                      - frame["height_m"])) * 1000.0,
            "factor": max(width_ratio, height_ratio),
        },
    }


def ortho_scale_for_bounds(bounds: dict, forward, *, resolution,
                           margin: float | None = None) -> float:
    """The smallest ortho scale that contains this box at this margin."""
    if margin is None:
        margin = body_margin()
    projected = projected_extents(bounds, forward)
    x, y = int(resolution[0]), int(resolution[1])
    larger = max(x, y)
    # width_m  = ortho * x / larger  >= horizontal * margin
    # height_m = ortho * y / larger  >= vertical   * margin
    need_w = projected["horizontal_m"] * margin * larger / x
    need_h = projected["vertical_m"] * margin * larger / y
    return max(need_w, need_h)


# ---------------------------------------------------------------------
# 4. standoff, clip and resolution — derived from the committed set
# ---------------------------------------------------------------------

def _slabless_frames() -> list:
    return [cameraplan.frame(v) for v in cameraplan.view_ids()
            if cameraplan.frame(v)["clip_slab_m"] is None]


def committed_standoff() -> float:
    """The standoff every slab-less Z2-R frame shares.

    Derived, not typed. A slab is a depth BUDGET for a near/far pair of
    hands; a body view has no such pair, so it inherits from the frames
    that declare none. If those frames ever stop agreeing, this raises
    rather than picking one.
    """
    values = {float(f["stand_off_m"]) for f in _slabless_frames()}
    if len(values) != 1:
        raise BodyCamError(
            f"the slab-less Z2-R frames declare {sorted(values)} as "
            "their standoff. There is no single committed value for a "
            "body view to inherit, and choosing one would be this lane "
            "inventing a camera distance.")
    return values.pop()


def committed_clip() -> tuple:
    values = {(float(f["clip_start_m"]), float(f["clip_end_m"]))
              for f in _slabless_frames()}
    if len(values) != 1:
        raise BodyCamError(
            f"the slab-less Z2-R frames declare {sorted(values)} as "
            "their clip planes.")
    return values.pop()


def _committed_resolutions() -> list:
    seen = []
    for view_id in cameraplan.view_ids():
        res = [int(c) for c in cameraplan.frame(view_id)["resolution"]]
        if res not in seen:
            seen.append(res)
    return sorted(seen, key=lambda r: (max(r), r[0]))


def admissible_resolutions(bounds: dict) -> dict:
    """Which committed resolutions can frame a WHOLE BODY at all.

    A resolution is admissible when a single `ortho_scale` exists that
    contains every one of the four body views' projections. It is a
    real filter and it rejects one: the plan's ONLY portrait resolution,
    the 1024x2560 the arm views use, is 2.5:1 while a body's front
    projection is about 0.73:1 — so an ortho scale tall enough for the
    body leaves a frame far too narrow for it, and the arms are cut off.

    That matters more than it sounds. "Portrait resolution, portrait
    subject" is exactly the assumption a body view invites, and it is
    the one committed resolution that cannot do the job.
    """
    forwards = body_forwards()
    rows = []
    for res in _committed_resolutions():
        x, y = res
        needed = {}
        worst_aspect = 0.0
        for view, forward in forwards.items():
            projected = projected_extents(bounds, forward)
            aspect = projected["horizontal_m"] / projected["vertical_m"]
            worst_aspect = max(worst_aspect, aspect)
            needed[view] = ortho_scale_for_bounds(
                bounds, forward, resolution=res)
        frame_aspect = x / y
        ok = frame_aspect >= worst_aspect
        rows.append({
            "resolution": res,
            "frame_aspect": frame_aspect,
            "worst_subject_aspect": worst_aspect,
            "admissible": ok,
            "why_not": None if ok else (
                f"the frame is {frame_aspect:.4f} wide per unit tall and "
                f"the subject is {worst_aspect:.4f}. An ortho scale tall "
                "enough for the body gives a frame "
                f"{worst_aspect / frame_aspect:.3f}x too narrow for it, "
                "so the arms are cut off in every body view."),
            "ortho_scale_m": needed,
        })
    admissible = [r for r in rows if r["admissible"]]
    if not admissible:
        raise BodyCamError(
            "no committed resolution can frame a whole body. Choosing a "
            "new one would be this lane inventing a render setting.")
    return {"rows": rows, "admissible": admissible,
            "rejected": [r for r in rows if not r["admissible"]]}


def body_resolution(bounds: dict | None = None) -> list:
    """The admissible committed resolution with the most pixels on the
    governing axis. Derived by the rule above, never picked."""
    if bounds is None:
        bounds = sources.subject_bounds()
    rows = admissible_resolutions(bounds)["admissible"]
    return max(rows, key=lambda r: max(r["resolution"]))["resolution"]


# ---------------------------------------------------------------------
# 5. the probe that says the A-pose scale is not safe for a T-pose
# ---------------------------------------------------------------------

def tpose_headroom_probe() -> dict:
    """How much spare width a body frame has once the arm goes flat.

    AN ESTIMATE, AND LABELLED ONE. It rigidly swings the approved
    original's OWN committed arm span from its measured 44.433 deg
    abduction into the world side axis and asks what that does to the
    frame's spare width. It assumes the hand translates with the distal
    anchor and nothing else moves, which is not what a skin does.

    It is a HEADROOM PROBE, not a measurement of any subject that will
    be rendered: the approved original records `armatures: 0` and will
    never be posed at all. Its value is that it is computed entirely
    from committed numbers, and it converts "is an A-pose bounding box
    safe for a T-pose?" from an opinion into a budget in millimetres.
    """
    bounds = sources.subject_bounds()
    provenance = assert_ortho_scale_provenance()
    arm_span_m = provenance["multiplier_views"]["arm_anterior_l"][
        "implied_recon_span_m"]
    shoulder = [float(c) for c in
                cameraplan.frame(ORIENTATION_DONOR)["target_m"]]
    axis = cameraplan.arm_axis("L")
    if axis[2] <= 0.0:
        raise BodyCamError(
            "the L arm axis does not point proximally (+Z), so "
            "`shoulder - span * axis` is not the distal anchor and this "
            "probe would swing the arm the wrong way.")
    distal_now = [shoulder[i] - arm_span_m * axis[i] for i in range(3)]
    distal_tpose_x = shoulder[0] + arm_span_m
    shift_m = distal_tpose_x - distal_now[0]

    resolution = body_resolution(bounds)
    margin = body_margin()
    front = forward_for("front")
    ortho = ortho_scale_for_bounds(bounds, front, resolution=resolution,
                                   margin=margin)
    frame = frame_extents_m(ortho, resolution)
    apose_width = projected_extents(bounds, front)["horizontal_m"]
    tpose_width = apose_width + 2.0 * shift_m
    return {
        "state": "ESTIMATE_NOT_MEASUREMENT",
        "what_it_assumes": (
            "the hand translates rigidly with the distal anchor and no "
            "other vertex moves. A skin does not do that; a deltoid cap "
            "and an axilla both change shape under abduction."),
        "on_which_subject": (
            "the APPROVED ORIGINAL, which records armatures: 0 and will "
            "never be posed. This is a headroom question about the "
            "FRAME, not a prediction about a candidate."),
        "arm_span_m": arm_span_m,
        "arm_span_from": ("ortho_scale 0.736 / the contract's stated "
                          "1.15 multiple, cross-checked as a round "
                          "centimetre"),
        "shoulder_anchor_m": shoulder,
        "distal_anchor_now_m": distal_now,
        "distal_anchor_tpose_x_m": distal_tpose_x,
        "outward_shift_per_side_mm": shift_m * 1000.0,
        "front_width_apose_m": apose_width,
        "front_width_tpose_estimate_m": tpose_width,
        "frame_width_m": frame["width_m"],
        "frame_height_m": frame["height_m"],
        "spare_width_apose_mm": (frame["width_m"] - apose_width) * 1000.0,
        "spare_width_tpose_mm": (frame["width_m"] - tpose_width) * 1000.0,
        "spare_width_tpose_per_side_mm": (
            (frame["width_m"] - tpose_width) / 2.0 * 1000.0),
        "tpose_width_fill": tpose_width / frame["width_m"],
        "vertical_still_governs": tpose_width <= frame["height_m"],
        "arm_growth_budget_per_side_mm": (
            (frame["width_m"] - tpose_width) / 2.0 * 1000.0),
        "arm_growth_budget_fraction_of_original_span": (
            (frame["width_m"] - tpose_width) / 2.0 / arm_span_m),
        "finding": (
            "the frame stays governed by the subject's HEIGHT even with "
            "the arm flat — the square frame is 1.15 x the body's "
            f"HEIGHT, so it is {frame['width_m'] * 1000.0:.0f} mm wide "
            f"against a body only {apose_width * 1000.0:.0f} mm across, "
            "and there is real room. Flattening the arm takes the width "
            f"fill from {apose_width / frame['width_m'] * 100.0:.1f} to "
            f"{tpose_width / frame['width_m'] * 100.0:.1f} per cent and "
            "leaves "
            f"{(frame['width_m'] - tpose_width) / 2.0 * 1000.0:.1f} mm "
            "of spare frame PER SIDE. That is the budget, and it is the "
            "useful number: a candidate arm may be up to "
            f"{(frame['width_m'] - tpose_width) / 2.0 * 1000.0:.1f} mm "
            f"longer per side than the original's {arm_span_m * 1000.0:.0f}"
            " mm span before a T-posed front view starts clipping "
            "fingertips. NONE OF THAT IS A MEASUREMENT OF A CANDIDATE. "
            "The budget is computed on the approved original, which has "
            "no armature and will never be posed, so the scale RULE is "
            "grounded and its VALUE still has to be re-measured — once, "
            "as a max over every panel in a row — on the subjects "
            "actually being rendered. A frame sized from one leg and "
            "reused on another is not a matched camera."),
    }


# ---------------------------------------------------------------------
# 6. the recipe, and the check that can falsify it
# ---------------------------------------------------------------------

def recipe_for_body_view(view: str, *, bounds: dict | None = None) -> dict:
    """The grounded whole-body recipe for one of Gary's four body views.

    Shaped like `factory.packet.cameras.recipe_for_view`'s grounded
    branch so the packet can consume it without a second vocabulary —
    plus the fields that say what is still unmeasured, which the limb
    branch has no need of.
    """
    if view not in BODY_VIEW_ORDER:
        raise BodyCamError(
            f"{view!r} is not one of Gary's four body views "
            f"{list(BODY_VIEW_ORDER)}")
    if bounds is None:
        bounds = sources.subject_bounds()
    forward = forward_for(view)
    resolution = body_resolution(bounds)
    margin = body_margin()
    ortho = ortho_scale_for_bounds(bounds, forward, resolution=resolution,
                                   margin=margin)
    stand_off = committed_standoff()
    clip_start, clip_end = committed_clip()
    projected = projected_extents(bounds, forward)
    settings = cameraplan.plan()["render_settings"]

    near = stand_off - projected["depth_m"] / 2.0
    far = stand_off + projected["depth_m"] / 2.0
    if not (clip_start < near and far < clip_end):
        raise BodyCamError(
            f"{view}: at a {stand_off} m standoff the subject spans "
            f"{near:.4f}..{far:.4f} m from the camera, outside the "
            f"committed clip planes {clip_start}..{clip_end}. The body "
            "would be sliced by the clip, which is a silent failure in a "
            "render and a loud one here.")

    restriction = None
    if view == "three_quarter":
        restriction = sources.three_quarter_restriction()

    return {
        "view": view,
        "z2r_view": None,
        "grounded": True,
        "grounded_how": "BODY_RECIPE_GROUNDED_ON_COMMITTED_BOUNDS",
        "grounded_not_by": (
            "a committed Z2-R frame. There is none for a body view and "
            "this recipe does not pretend otherwise; it is grounded "
            "against `subject.bounds_m`, the contract's own framing "
            "multipliers, the plan's world-aligned frame and the plan's "
            "shared standoff and clip, and every one of those is "
            "checked by `verify_body_recipe`."),
        "recipe": {
            "resolution": list(resolution),
            "ortho_scale_m": ortho,
            "ortho_scale_governs": frame_extents_m(
                ortho, resolution)["governs"],
            "mm_per_px": mm_per_px(ortho, resolution),
            "stand_off_m": stand_off,
            "clip_slab_m": None,
        },
        "construction": {
            "up": "WORLD_Z",
            "forward_nominal": list(forward),
            "forward_kind": "WORLD",
            "forward_sign": 1.0,
            "target": "SUBJECT_BOUNDS_CENTRE",
            "target_why": (
                "re-derived per subject from its own evaluated bounds. "
                "The approved original's body centre sits within a "
                "tenth of a millimetre of the world origin in x and z, "
                "and a rigged candidate stands on the floor with its "
                "clavicle at z 1.319 — the same numbers "
                "`board_render` cites for why a Z2-R matrix reused "
                "literally points off the model."),
        },
        "render_settings": dict(settings),
        "blender": cameraplan.plan()["blender"],
        "diagnostic_only": False,
        "alpha_is_body_contaminated": False,
        "camera_is_not_inherited": (
            "the RECIPE is grounded and the PLACEMENT is re-derived per "
            "subject. No Z2-R matrix is transferred: the only Z2-R frame "
            "with a world-fixed orientation is centred on a recon "
            "shoulder landmark, so its placement is refused."),
        "lock_bound_mm": mm_per_px(ortho, resolution),
        "lock_bound_why": "one pixel at this view's own mm_per_px",
        "framing": containment(bounds, forward, ortho_scale_m=ortho,
                               resolution=resolution),
        "framing_measured_on": {
            "subject": "the APPROVED ORIGINAL, in its own A-pose",
            "source": bounds["source"], "field": bounds["field"],
            "pose": bounds["pose"],
        },
        "unmeasured_conditions": [
            {
                "condition": ("`ortho_scale_m` re-measured as a max over "
                              "every panel in the row, on the posed "
                              "subjects actually rendered"),
                "state": "SCALE_UNMEASURED",
                "why": tpose_headroom_probe()["finding"],
                "discharged_by": ("a bounds probe under the Blender "
                                  "lease, before the row is composed"),
            },
            {
                "condition": "the world-lock is measured and granted",
                "state": "LOCK_UNMEASURED",
                "bound_mm": mm_per_px(ortho, resolution),
                "discharged_by": ("blender_scripts.authoring.motion."
                                  "board_render.lock_verdict"),
            },
        ],
        "authority_restriction": restriction,
        "may_be_certified_against_artwork": view != "three_quarter",
        "why_not_certifiable_against_artwork": None if view != "three_quarter"
        else (
            "the drawn three-quarter is granted authority over NO region, "
            "and the committed reason is a camera fit that hit its own "
            f"prior's bound: yaw {restriction['fitted_yaw_deg']:+.3f} deg "
            "AT_BOUND against a free anchor optimum of "
            f"{restriction['free_anchor_optimum_deg']:+.2f} deg — "
            f"{restriction['disagreement_deg']:.2f} deg apart and "
            "opposite in sign. Nothing committed says what yaw that "
            "artwork was drawn at, so this camera's 45.000 deg bisector "
            "cannot be matched to it and no residual between them would "
            "mean anything. The column can be RENDERED. It can never be "
            "CERTIFIED against the sheet."),
    }


def verify_body_recipe(bounds: dict | None = None) -> dict:
    """Run every grounding check and RETURN the equalities.

    The counterpart of `board_render.verify_recipe()` for the views that
    have no committed frame. Raises on any failure — a recipe that
    cannot fail is the thing this lane's brief calls worse than no
    recipe, because the packet would show Gary four views while claiming
    an authority it does not have.
    """
    if bounds is None:
        bounds = sources.subject_bounds()
    checks = {
        "vertical_is_z": assert_vertical_is_z(),
        "orientation_donor": assert_orientation_donor(),
        "anterior": assert_anterior_is_minus_y(),
        "lateral": assert_left_is_plus_x(),
        "forward_set": assert_forward_set_is_consistent(),
        "ortho_scale_provenance": assert_ortho_scale_provenance(),
    }
    views = {v: recipe_for_body_view(v, bounds=bounds)
             for v in BODY_VIEW_ORDER}
    for view, record in views.items():
        if not record["framing"]["fits"]:
            raise BodyCamError(
                f"{view}: the derived ortho scale does not contain the "
                "subject it was derived from, which is arithmetically "
                "impossible and means the containment rule and the "
                "scale rule have drifted apart.")
    scales = {round(r["recipe"]["ortho_scale_m"], 12)
              for r in views.values()}
    return {
        "schema": "af-bodycam-verify/1",
        "version": RECIPE_VERSION,
        "verdict": "BODY_RECIPE_GROUNDED",
        "source_digests": sources.source_digests(),
        "committed_plan_digest": cameraplan.plan()["plan_digest"],
        "bounds": bounds,
        "margin": {"value": body_margin(),
                   "precedents": margin_precedents(),
                   "is": "AN AUTHORING CHOICE, see `body_margin`"},
        "resolution": {
            "chosen": body_resolution(bounds),
            "admissibility": admissible_resolutions(bounds),
        },
        "standoff_m": committed_standoff(),
        "clip_m": list(committed_clip()),
        "checks": checks,
        "views": views,
        "one_scale_for_all_four_views": len(scales) == 1,
        "one_scale_why": (
            "every body view is governed by the subject's HEIGHT, which "
            "does not change with the azimuth, so the four views share "
            "one ortho scale and are therefore mutually comparable in "
            "scale. A `side` view framed on the body's much smaller "
            "depth would be a different magnification wearing the same "
            "caption."),
        "tpose_headroom": tpose_headroom_probe(),
        "renders_nothing": (
            "this module opens no Blender, reads no .blend and imports "
            "no bpy. It states a recipe and checks it."),
        "approves": "nothing. Gary is the visual gate.",
    }
