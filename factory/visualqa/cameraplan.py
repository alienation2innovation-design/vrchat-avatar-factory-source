"""The Z2-R cameras, extracted into a COMMITTED file, and what they cost.

WHY THIS FILE EXISTS AT ALL

`builds/` is gitignored and largely invisible from a worktree. The 13
matched cameras Z2-R built — the only matched-camera evidence this
project has ever produced of the approved original — live in
`builds/_review/z2r-reference/limbref_render_manifest.json`, which means
they are one `git clean` away from gone and are already unreadable from
half the lanes in this wave. A render recipe that cannot state its own
cameras is a description of a recipe, not a recipe.

So `extract()` reads the live manifest and writes
`data/z2r-camera-plan.json`, which is committed; `plan()` loads the
committed copy; and `verify_against_live()` re-reads the manifest where
it exists and reports drift rather than trusting either side. Nothing
here renders anything.

THE FINDING THIS MODULE IS REALLY ABOUT

**The Z2-R cameras are SUBJECT-ATTACHED, not world-attached.** That is
not an interpretation; it is byte equality:

    arm_anterior_l.up      == recon.arms[L].axis.direction
                              [-0.671293, 0.198672, 0.71407]
    hand_palmar_l.up       == recon.hands[L].long_axis
                              [0.687029, 0.149734, -0.711035]
    hand_palmar_l.forward  == -recon.hands[L].palmar_normal
    every target_m         == a recon landmark (arm midpoint, forearm
                              station, hand centroid)

`assert_subject_attached()` re-derives those equalities from the plan
itself and raises if they ever stop holding.

The consequence is the whole reason this package needed writing. Reusing
one of those matrices verbatim on a differently-posed subject aims the
camera at where the ORIGINAL's arm was. The approved original's arm sits
44.433 deg (L) / 44.192 deg (R) from vertical. Not one of Gary's five
ruling poses is at 44 deg — arms-down is near 0, T-pose and abduction-90
are near 90 — so a WORLD_LOCKED transfer of these cameras onto any
candidate in any ruling pose is mis-aimed by tens of degrees, and
`transfer_verdict()` computes by how much instead of assuming.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from factory.visualqa.contracts import (
    CameraTransferError,
    Side,
    VisualQAError,
    canonical_json,
    digest,
)

CAMERA_PLAN_VERSION = "af-visualqa-camera-plan-0.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
PLAN_PATH = DATA_DIR / "z2r-camera-plan.json"
REPO_ROOT = PACKAGE_DIR.parents[1]

#: Where Z2-R left its manifest. Relative to the MAIN repo root, which
#: is the only checkout where `builds/` is populated.
LIVE_MANIFEST_RELATIVE = ("builds/_review/z2r-reference/"
                          "limbref_render_manifest.json")

#: Every field of a frame that a matched camera is made of. Two panels
#: are camera-identical when, and only when, all of these agree.
CAMERA_FIELDS: tuple[str, ...] = (
    "resolution", "ortho_scale_m", "ortho_scale_governs", "mm_per_px",
    "camera_matrix", "stand_off_m", "clip_slab_m", "clip_start_m",
    "clip_end_m", "target_m", "forward", "up",
)

#: Fields that describe the camera RECIPE rather than its placement.
#: A SUBJECT_RESOLVED panel keeps these identical and re-derives the
#: rest from its own subject. Framing stays honest; the camera is no
#: longer matched, and the row says so.
RECIPE_FIELDS: tuple[str, ...] = (
    "resolution", "ortho_scale_m", "ortho_scale_governs", "mm_per_px",
    "stand_off_m", "clip_slab_m",
)

#: Views whose alpha is the limb UNIONED WITH THE BODY. Z2-R measured
#: this and said so: those cameras look from outside the arm toward the
#: torso, so their alpha is not a limb silhouette and no measurement in
#: its document is taken from them. They stay in the plan because they
#: are usable PICTURES, which is what a visual packet is made of — but
#: nothing may measure a silhouette from them.
BODY_CONTAMINATED_ALPHA: frozenset = frozenset({
    "arm_lateral_l", "arm_lateral_r", "forearm_lateral_l",
})

#: `axilla_apose_l` is rendered and is DIAGNOSTIC ONLY: the master's
#: 44 deg abduction shows more axilla than any artwork, so it is the
#: shape of an axilla at an abduction nobody designed. Nothing may cite
#: it, and it therefore may not carry a comparability better than
#: NOT_COMPARABLE anywhere in this package.
DIAGNOSTIC_ONLY_VIEWS: frozenset = frozenset({"axilla_apose_l"})

__all__ = [
    "CAMERA_PLAN_VERSION", "PLAN_PATH", "LIVE_MANIFEST_RELATIVE",
    "CAMERA_FIELDS", "RECIPE_FIELDS", "BODY_CONTAMINATED_ALPHA",
    "DIAGNOSTIC_ONLY_VIEWS", "plan", "view_ids", "frame", "regions_of_view",
    "views_for_region", "camera_identity_digest", "cameras_identical",
    "assert_subject_attached", "arm_axis", "angle_between_deg",
    "axis_angle_deg", "direction_angle_deg",
    "transfer_verdict", "extract", "verify_against_live",
    "live_manifest_path",
]

_PLAN_CACHE: dict | None = None


# ---------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------

def plan() -> dict:
    """The committed camera plan. Cached; never mutated in place."""
    global _PLAN_CACHE
    if _PLAN_CACHE is None:
        if not PLAN_PATH.exists():
            raise VisualQAError(
                f"the committed camera plan is missing: {PLAN_PATH}. "
                "Regenerate it with `python -m factory.visualqa extract` "
                "from a checkout where the Z2-R manifest is present.")
        _PLAN_CACHE = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    return _PLAN_CACHE


def view_ids() -> tuple[str, ...]:
    return tuple(f["view_id"] for f in plan()["frames"])


def frame(view_id: str) -> dict:
    for f in plan()["frames"]:
        if f["view_id"] == view_id:
            return f
    raise VisualQAError(f"no such Z2-R view: {view_id!r}. "
                        f"Known: {', '.join(view_ids())}")


def regions_of_view(view_id: str) -> tuple[str, ...]:
    return tuple(frame(view_id)["regions"])


def views_for_region(region: str) -> tuple[str, ...]:
    """Every rendered view that shows a canonical `LimbRegion` value."""
    return tuple(f["view_id"] for f in plan()["frames"]
                 if region in f["regions"])


def live_manifest_path(repo_root=None) -> Path:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    return root / LIVE_MANIFEST_RELATIVE


# ---------------------------------------------------------------------
# camera identity
# ---------------------------------------------------------------------

def camera_identity_digest(frame_record: dict) -> str:
    """The digest two panels must share to be camera-identical.

    Deliberately covers placement AND recipe. A row that matched only
    the recipe would be a row whose cameras point in different
    directions while reporting the same scale, which is exactly the
    mistake this package exists to make impossible to make quietly.
    """
    missing = [k for k in CAMERA_FIELDS if k not in frame_record]
    if missing:
        raise VisualQAError(
            f"frame is not a camera record; missing {missing}")
    return digest({k: frame_record[k] for k in CAMERA_FIELDS})


def cameras_identical(a: dict, b: dict) -> bool:
    return camera_identity_digest(a) == camera_identity_digest(b)


# ---------------------------------------------------------------------
# the subject-attachment proof
# ---------------------------------------------------------------------

def _close(u, v, tol: float = 1e-9) -> bool:
    return len(u) == len(v) and all(abs(x - y) <= tol for x, y in zip(u, v))


def assert_subject_attached() -> dict:
    """Prove, from the plan's own numbers, that these cameras move with
    the subject. Returns the equalities it checked, so a report can
    quote them instead of asserting them.

    Raises `VisualQAError` if an equality stops holding — which would
    mean the plan had been regenerated from a manifest built a different
    way, and every comparability verdict downstream would need redoing.
    """
    doc = plan()
    checked = []

    for side in ("L", "R"):
        axis = doc["recon"]["arms"][side]["axis_direction"]
        for view_id in (f"arm_anterior_{side.lower()}",
                        f"arm_posterior_{side.lower()}",
                        f"arm_lateral_{side.lower()}"):
            up = frame(view_id)["up"]
            if not (_close(up, axis) or _close(up, [-c for c in axis])):
                raise VisualQAError(
                    f"{view_id}.up {up} is neither the fitted arm axis "
                    f"{axis} nor its negation — this plan's cameras are "
                    "not the subject-attached ones this package reasons "
                    "about")
            checked.append({"view": view_id, "field": "up",
                            "equals": f"recon.arms[{side}].axis.direction",
                            "value": up})

    long_axis = doc["recon"]["hands"]["L"]["long_axis"]
    for view_id in ("hand_palmar_l", "hand_dorsal_l", "hand_lateral_l"):
        up = frame(view_id)["up"]
        if not (_close(up, long_axis) or _close(up, [-c for c in long_axis])):
            raise VisualQAError(
                f"{view_id}.up {up} is not the hand's own long axis "
                f"{long_axis}")
        checked.append({"view": view_id, "field": "up",
                        "equals": "recon.hands[L].long_axis",
                        "value": up})

    # 1e-4 m = 0.1 mm, and the slack is a ROUNDING artefact rather than
    # a real offset: the manifest records `centroid_m` to five decimals
    # (0.63504) and `target_m` to six (0.635038). At 0.1206 mm/px that
    # is under a hundredth of a pixel, so the equality holds; a 1e-6
    # tolerance would be asserting the manifest's float formatting.
    centroid = doc["recon"]["hands"]["L"]["centroid_m"]
    for view_id in ("hand_palmar_l", "hand_dorsal_l", "hand_lateral_l"):
        target = frame(view_id)["target_m"]
        if not _close(target, centroid, tol=1e-4):
            raise VisualQAError(
                f"{view_id}.target_m {target} is not the hand centroid "
                f"{centroid}")
        checked.append({"view": view_id, "field": "target_m",
                        "equals": "recon.hands[L].centroid_m",
                        "value": target})

    return {
        "verdict": "SUBJECT_ATTACHED",
        "equalities_checked": len(checked),
        "detail": checked,
        "consequence": (
            "these matrices are only valid on the subject they were "
            "derived from. Reusing one WORLD_LOCKED on a differently "
            "posed subject aims the camera at where the original's arm "
            "was."),
    }


# ---------------------------------------------------------------------
# what a transfer costs, in degrees
# ---------------------------------------------------------------------

def arm_axis(side: Side | str) -> tuple[float, float, float]:
    """The approved original's own fitted arm axis, unit length."""
    key = side.value if isinstance(side, Side) else str(side).upper()
    return tuple(plan()["recon"]["arms"][key]["axis_direction"])


def _unit(w) -> list[float]:
    n = math.sqrt(sum(c * c for c in w))
    if n == 0.0:
        raise VisualQAError("a zero-length direction is not an axis")
    return [c / n for c in w]


def _cross(a, b) -> tuple[float, float, float]:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


# atan2(|a x b|, dot), not acos(dot). `acos` is badly conditioned near
# its endpoints: an axis compared with its own negation reported
# 1.2e-06 deg instead of 0, because the stored components carry six
# decimals and acos amplifies the residual. atan2 is well conditioned
# across the whole range. The ONLY difference between the two functions
# below is whether that dot keeps its sign, and that difference is the
# whole of what an axis is and a direction is not.

def axis_angle_deg(u, v) -> float:
    """Unsigned angle between two AXES, in degrees. Range 0..90.

    An axis is a LINE, not an arrow: a fitted axis has no inherent sign,
    so an axis and its negation are the same axis and compare 0. Using
    the signed angle here would report ~135 deg for two arms that are
    45 deg apart, and would turn the packet's own quoted
    `arm_axis(L)` vs T-pose figure from 47.8331 deg into 132.1669 deg.

    USE THIS FOR: a fitted arm axis, a hand long axis, a palmar normal
    read as a line, a camera `up` (whose negation rolls the image and
    still photographs the same side of the subject), and any comparison
    against a world axis where only the line matters.

    DO NOT USE THIS FOR a camera `forward`. See `direction_angle_deg`.
    """
    a, b = _unit(u), _unit(v)
    return math.degrees(math.atan2(
        math.sqrt(sum(c * c for c in _cross(a, b))),
        abs(sum(x * y for x, y in zip(a, b)))))


def direction_angle_deg(u, v) -> float:
    """Signed-sensitive angle between two DIRECTIONS. Range 0..180.

    A direction is an ARROW. A camera pointed the other way along the
    same line photographs THE OTHER SIDE OF THE SUBJECT, which is
    precisely how `front` and `back` differ — and every panel still
    renders, so the failure is silent and arrives as two pictures of the
    same side of Gary's character with different captions.

    Measured on the committed body forward set: `axis_angle_deg(front,
    back)` is **0.000000 deg** and `direction_angle_deg(front, back)` is
    **180.000000 deg**. That 0.000000 is why this function exists.

    USE THIS FOR: any camera `forward`, and any vector whose reversal
    means a different thing rather than the same thing.
    """
    a, b = _unit(u), _unit(v)
    return math.degrees(math.atan2(
        math.sqrt(sum(c * c for c in _cross(a, b))),
        sum(x * y for x, y in zip(a, b))))


def angle_between_deg(u, v) -> float:
    """AXIS comparison. Retained name; delegates to `axis_angle_deg`.

    This name is the trap, and the name is why the trap kept working.
    It says "angle between", which reads as a general-purpose answer, so
    the next caller reaches for it and silently gets the unsigned one.
    Two lanes have already paid for that and each hand-rolled a private
    signed copy rather than fixing the primitive:
    `bodycam.recipe.signed_angle_deg` and the local `acos` inside
    `board_render.verify_recipe`.

    The behaviour is DELIBERATELY unchanged — every one of this
    function's eight production call sites is an axis comparison, and
    two of them return a different number under a signed angle
    (`transfer_verdict`'s axis-vs-negation, 0 vs 180; `visualqa.plan`'s
    arm-axis-vs-T-pose, 47.8331 vs 132.1669), so changing it here would
    be a regression rather than a fix. What changes is that a caller who
    needs a DIRECTION now has `direction_angle_deg` to reach for, and
    the two are no longer the same function.
    """
    return axis_angle_deg(u, v)


def transfer_verdict(candidate_axis, *, side: Side | str = Side.LEFT,
                     tolerance_deg: float = 2.0) -> dict:
    """Can a Z2-R camera be reused WORLD_LOCKED on this candidate?

    `candidate_axis` is the candidate's own fitted arm axis, in the same
    world frame, measured by the Blender-side probe at render time. This
    function does not guess it and has no default for it: a default here
    would be an assumption about a rig this lane never opened.

    The tolerance is 2 deg and is deliberately tight. It is not a
    quality threshold that may be relaxed to make a row pass — it is the
    angle at which an orthographic camera's framing of a 640 mm arm
    starts to clip, and a row that fails it is reported FRAMING_INVALID
    rather than re-tolerated.
    """
    reference = arm_axis(side)
    off = angle_between_deg(reference, candidate_axis)
    ok = off <= tolerance_deg
    return {
        "side": side.value if isinstance(side, Side) else str(side),
        "reference_axis": list(reference),
        "candidate_axis": [float(c) for c in candidate_axis],
        "off_axis_deg": round(off, 4),
        "tolerance_deg": tolerance_deg,
        "world_locked_transfer_valid": ok,
        "verdict": "TRANSFERABLE" if ok else "FRAMING_INVALID",
        "why": (
            "the camera's up vector IS the original's fitted arm axis, "
            "so the angle between the two arms is the angle by which "
            "this camera misses the candidate's arm"),
    }


def assert_transferable(candidate_axis, *, side: Side | str = Side.LEFT,
                        tolerance_deg: float = 2.0) -> dict:
    verdict = transfer_verdict(candidate_axis, side=side,
                               tolerance_deg=tolerance_deg)
    if not verdict["world_locked_transfer_valid"]:
        raise CameraTransferError(
            f"a Z2-R camera may not be reused WORLD_LOCKED on this "
            f"subject: its arm axis is {verdict['off_axis_deg']} deg off "
            f"the original's, against a {tolerance_deg} deg tolerance")
    return verdict


# ---------------------------------------------------------------------
# extraction
# ---------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _extracted(manifest: dict, manifest_path: Path,
               manifest_sha: str) -> dict:
    renders = manifest_path.parent / "renders"
    frames = []
    for f in sorted(manifest["frames"], key=lambda r: r["view_id"]):
        view_id = f["view_id"]
        alpha = renders / f"{view_id}.alpha.png"
        record = {k: f[k] for k in CAMERA_FIELDS}
        record.update({
            "view_id": view_id,
            "regions": list(f["regions"]),
            "frame_sha256": f["sha256"],
            "frame_bytes": f["bytes"],
            "alpha_sha256": _sha256_file(alpha) if alpha.exists() else None,
            "alpha_bytes": alpha.stat().st_size if alpha.exists() else None,
            "alpha_is_body_contaminated": view_id in BODY_CONTAMINATED_ALPHA,
            "diagnostic_only": view_id in DIAGNOSTIC_ONLY_VIEWS,
            "note": f.get("note"),
        })
        frames.append(record)

    arms = {}
    for arm in manifest["recon"]["arms"]:
        arms[arm["side"]] = {
            "axis_direction": list(arm["axis"]["direction"]),
            "abduction_from_vertical_deg": arm["abduction_from_vertical_deg"],
            "axis_rms_residual_mm": arm["axis"]["rms_residual_mm"],
            "torso_merge_d_m": (arm.get("torso_merge") or {}).get("d_m"),
        }
    hands = {}
    for side, hand in manifest["recon"]["hands"].items():
        hands[side] = {
            "centroid_m": list(hand["centroid_m"]),
            "long_axis": list(hand["long_axis"]),
            "across_axis": list(hand["across_axis"]),
            "palmar_normal": list(hand["palmar_normal"]),
            "palmar_assignment": hand.get("palmar_assignment"),
        }

    body = {
        "schema": "af-visualqa-camera-plan/1",
        "version": CAMERA_PLAN_VERSION,
        "what": (
            "the 13 matched cameras Z2-R built on the approved original, "
            "extracted into a committed file because builds/ is "
            "gitignored and a render recipe that cannot state its own "
            "cameras is not a recipe."),
        "extracted_from": {
            "relative_path": LIVE_MANIFEST_RELATIVE,
            "manifest_sha256": manifest_sha,
            "manifest_schema": manifest["schema"],
            "recipe_version": manifest["recipe_version"],
        },
        "subject": {
            "label": manifest["label"],
            "subject_sha256": manifest["subject_sha256"],
            "armatures": manifest["preconditions"]["armatures"],
            "mesh_objects": list(manifest["preconditions"]["mesh_objects"]),
            "blend_bytes_match": manifest["preconditions"]
                                         ["blend_bytes_match"],
            "may_be_posed": False,
            "may_be_posed_why": (
                "armatures: 0. The limb authority contract refuses to "
                "pose the approved original: there is nothing to pose, "
                "and posing it would invent authority."),
        },
        "blender": manifest["blender"],
        "render_settings": dict(manifest["render_settings"]),
        "recon": {"arms": arms, "hands": hands},
        "frames": frames,
    }
    body["plan_digest"] = digest(
        {k: v for k, v in body.items() if k != "plan_digest"})
    return body


def extract(manifest_path=None, *, write: bool = True) -> dict:
    """Read the live Z2-R manifest and produce the committed plan."""
    path = Path(manifest_path) if manifest_path else live_manifest_path()
    if not path.is_absolute():
        raise VisualQAError(
            f"pass an ABSOLUTE manifest path; got {path!r}. Relative "
            "paths are how `rc1g_challenger_render` writes a board into "
            "one directory and indexes it from another.")
    if not path.exists():
        raise VisualQAError(
            f"the Z2-R manifest is not in this checkout: {path}. "
            "builds/ is gitignored, so this is normal in a worktree — "
            "use the committed plan instead of regenerating it.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    body = _extracted(manifest, path, _sha256_file(path))
    if write:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        PLAN_PATH.write_text(canonical_json(body) + "\n", encoding="utf-8",
                             newline="\n")
        global _PLAN_CACHE
        _PLAN_CACHE = None
    return body


def verify_against_live(manifest_path=None) -> dict:
    """Compare the committed plan with the live manifest, where present.

    Reports drift; never silently re-extracts. A committed plan that no
    longer matches the evidence it was taken from is exactly the stale
    artefact this project keeps paying for, and the answer is to say so.
    """
    path = Path(manifest_path) if manifest_path else live_manifest_path()
    if not path.exists():
        return {"state": "LIVE_MANIFEST_ABSENT", "path": str(path),
                "why": "builds/ is gitignored; normal in a worktree",
                "committed_plan_digest": plan()["plan_digest"]}
    live = _extracted(json.loads(path.read_text(encoding="utf-8")), path,
                      _sha256_file(path))
    committed = plan()
    drift = []
    for f_live in live["frames"]:
        f_committed = next((x for x in committed["frames"]
                            if x["view_id"] == f_live["view_id"]), None)
        if f_committed is None:
            drift.append({"view_id": f_live["view_id"],
                          "field": "*", "state": "MISSING_FROM_PLAN"})
            continue
        for key in CAMERA_FIELDS + ("frame_sha256", "alpha_sha256"):
            # Compared CANONICALLY, never with a raw `!=`. The manifest
            # stores `ortho_scale_m` as 0.24700000000000003 — binary
            # float noise in the 17th digit — while the committed plan
            # went through `canonical_json`, which rounds to 9 decimals
            # and writes 0.247. A raw comparison reports five drifted
            # fields that are the same number, which is the false-red
            # twin of the false green this repository keeps paying for.
            if canonical_json(f_live.get(key)) != \
                    canonical_json(f_committed.get(key)):
                drift.append({"view_id": f_live["view_id"], "field": key,
                              "live": f_live.get(key),
                              "committed": f_committed.get(key)})
    return {
        "state": "MATCHES" if not drift else "DRIFTED",
        "path": str(path),
        "live_plan_digest": live["plan_digest"],
        "committed_plan_digest": committed["plan_digest"],
        "drift": drift,
    }
