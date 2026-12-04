"""Z6 — the render driver for the corrected shoulder board.

    blender --background --python board_render.py -- --job probe  ...
    blender --background --python board_render.py -- --job render ...

WHAT THIS IS. Lane `z6-shoulder-board` holds the capacity-1 Blender
lease, released by `z5-basis-repair`, and executes the plan that already
exists: `builds/_agents/z-visual-qa/packet/render-jobs.json`, 20 jobs,
`plan_digest 48d2c65b…`. This module is the DRIVER. It owns nothing the
plan owns: it does not choose legs, poses, views, resolutions or render
settings, and it does not compose the packet. It opens what the plan
names, anchors the plan's camera recipes on the subject it opened, and
writes pixels with a sha256 beside each one.

WHAT IT MAY NOT DO, and does not.

*   `factory/visualqa/` is PERMANENTLY owned by `z-visual-qa`. This
    module IMPORTS it and never edits it. Where the harness and the
    subject disagree, the disagreement is REPORTED, not patched.
*   It authors no geometry. Poses are struck in memory through Z3's own
    `shoulder_candidates._apply_pose` and cleared; nothing is ever
    saved. A second pose operator would make this board incomparable
    with Z3's, which is the whole reason for reusing it.
*   It records no visual approval, promotes nothing, writes no
    `CURRENT-PC-MASTER.json`, and suggests no headset test. Gary is the
    visual gate.

THE FOUR TRAPS IT IS BUILT AROUND.

1.  `blender --background --python X` EXITS 0 WHEN X RAISES. Every entry
    point leaves through `os._exit` with an explicit status, and every
    run is additionally guarded by `tools/af/runner.py --expect-output`.
2.  `rc1g_challenger_render.build_boards` joins `out.parent.parent`
    against `out.parent`. Nothing here is ever a relative path; every
    path this module hands anywhere is absolute.
3.  A `.blend`'s sha256 is provenance, NOT identity — Z4 got three
    hashes from three identical runs. Where this module needs identity
    it compares GEOMETRY: evaluated world positions through the
    depsgraph.
4.  `builds/` is gitignored, so an unindexed render does not exist.
    Every frame is hashed into the board index as it is written.

THE CAMERAS, and why they are re-anchored rather than reused.

The 13 Z2-R cameras are SUBJECT-ATTACHED. `arm_anterior_l`'s `up` is
byte-for-byte the approved original's own fitted arm axis, and every
`target_m` is a recon landmark. Worse for a naive transfer: the approved
original's world frame is not the rigged builds' world frame at all —
its arm sits at z 0.126 m where a rigged Zyvrax carries its clavicle at
z 1.319 m. So a Z2-R matrix reused literally on any rigged leg does not
point at that leg's arm; it points off the model.

What transfers is the RECIPE, and this module recovers it from the
committed plan rather than restating it:

    up       a named direction of the subject's own anatomy
    forward  a nominal world direction, orthogonalised against `up`
    loc      target - forward * stand_off
    clip     stand_off -/+ slab/2 when a slab is declared

Every equality in `VIEW_RECIPE` below is CHECKED against the committed
Z2-R frames by `verify_recipe()`, and the unit suite runs it. If Z2-R's
numbers and this table ever disagree, the table is the stale side.

`shoulder_coronal_l` — the view the shoulder question is actually asked
in — is the one whose ORIENTATION is world-fixed: `up` is world +Z and
`forward` is world +Y, exactly, on the original. Only its target is
subject-attached. That is why a shoulder row can be matched between two
legs that share a rig space even though an arm row cannot.

WORLD-LOCK IS PROVED, NOT ASSUMED. The plan marks the NEW leg
`world_locked` to `rejected`. This module honours that by computing the
camera set ONCE, on the REJECTED leg, and re-using the identical matrix
on the NEW leg — and it then measures the two legs' anchors and reports
the millimetres between them. A world-lock whose two subjects sit in
different places is a mislabelled subject-resolved row, and the number
is what tells them apart.
"""
from __future__ import annotations

import argparse
import hashlib
from array import array
import json
import math
import os
import sys
import traceback
from pathlib import Path

# BEFORE THE FIRST PACKAGE IMPORT. Blender puts the SCRIPT's directory on
# sys.path, not the repository's, so neither `blender_scripts.*` nor
# `factory.*` is importable until this happens. `arm_sweep` and
# `shoulder_candidates` both record the same thing.
REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

try:                                              # pragma: no cover
    import bpy
    from mathutils import Matrix, Vector
except ImportError:                               # host-side import
    bpy = None
    Matrix = Vector = None

from factory.visualqa import cameraplan, contracts, gaps, legs  # noqa: E402
from factory.visualqa.contracts import VisualQAError  # noqa: E402

SCHEMA = "af-z6-board/1"
MODULE_VERSION = "z6-board-render-0.1.0"
AVATAR_ID = "lord-zyvrax"

#: The committed plan this driver executes. Absolute, always, and read
#: from the MAIN repository: `builds/` is gitignored and does not come
#: with a worktree.
PLAN_RELATIVE = "builds/_agents/z-visual-qa/packet/render-jobs.json"

#: The plan_digest this driver was written against. A driver that cannot
#: say which plan it ran is not reproducible, and a plan that changed
#: under a finished render is the stale-artefact failure this project
#: has already paid for.
PLAN_DIGEST_EXPECTED = (
    "48d2c65bf52bcbe7a85aad1260658e363d0503144da6d53a9d686bd90386117d")


class BoardRenderError(Exception):
    pass


# ---------------------------------------------------------------------
# 1. THE CAMERA RECIPE, recovered from the committed Z2-R plan
# ---------------------------------------------------------------------

#: How each view's frame is CONSTRUCTED, as opposed to what its numbers
#: were on the approved original.
#:
#: `up`      WORLD_Z          the world +Z axis, on every subject
#:           ARM_AXIS         the subject's own shoulder-to-wrist line
#:           HAND_LONG_AXIS   the subject's own wrist-to-knuckle line
#: `forward` a world direction, or a named anatomical direction, always
#:           orthogonalised against `up` and normalised
#: `target`  which landmark of the subject the frame is centred on
#:
#: Only the seven views the 20 jobs actually name are bound here. The
#: other six Z2-R views are real and are simply not in this plan; a
#: recipe for a view nobody renders would be an untested one.
VIEW_RECIPE = {
    "arm_anterior_l": {
        "up": "ARM_AXIS_L", "forward_nominal": (0.0, 1.0, 0.0),
        "forward_kind": "WORLD", "target": "ARM_CENTROID_L"},
    "arm_posterior_l": {
        "up": "ARM_AXIS_L", "forward_nominal": (0.0, -1.0, 0.0),
        "forward_kind": "WORLD", "target": "ARM_CENTROID_L"},
    "forearm_dorsal_l": {
        "up": "ARM_AXIS_L", "forward_nominal": (0.0, -1.0, 0.0),
        "forward_kind": "WORLD", "target": "FOREARM_CENTROID_L"},
    "shoulder_coronal_l": {
        "up": "WORLD_Z", "forward_nominal": (0.0, 1.0, 0.0),
        "forward_kind": "WORLD", "target": "SHOULDER_JOINT_L"},
    "hand_palmar_l": {
        "up": "HAND_LONG_AXIS_L", "forward_nominal": "HAND_PALMAR_NORMAL_L",
        "forward_kind": "ANATOMICAL", "forward_sign": -1.0,
        "target": "HAND_CENTROID_L"},
    "hand_dorsal_l": {
        "up": "HAND_LONG_AXIS_L", "forward_nominal": "HAND_PALMAR_NORMAL_L",
        "forward_kind": "ANATOMICAL", "forward_sign": +1.0,
        "target": "HAND_CENTROID_L"},
    "hand_lateral_l": {
        "up": "HAND_LONG_AXIS_L", "forward_nominal": "HAND_ACROSS_AXIS_L",
        "forward_kind": "ANATOMICAL", "forward_sign": +1.0,
        "target": "HAND_CENTROID_L"},
}

#: Which recon field of the APPROVED ORIGINAL each rule reduces to. This
#: is what `verify_recipe()` checks the rule against, so the table above
#: is grounded in Z2-R's measured numbers rather than in this lane's
#: opinion about anatomy.
RECIPE_GROUNDING = {
    "ARM_AXIS_L": ("recon", "arms", "L", "axis_direction"),
    "HAND_LONG_AXIS_L": ("recon", "hands", "L", "long_axis"),
    "HAND_ACROSS_AXIS_L": ("recon", "hands", "L", "across_axis"),
    "HAND_PALMAR_NORMAL_L": ("recon", "hands", "L", "palmar_normal"),
    "WORLD_Z": None,
}

#: 0.1 mm at the coarsest mm_per_px in the plan is a third of a pixel;
#: the committed plan stores directions to six decimals, so an equality
#: asserted tighter than this is asserting float formatting. Z2-R's own
#: `assert_subject_attached` uses 1e-4 m for the same reason.
RECIPE_TOL_DEG = 0.02


def _norm(v):
    n = math.sqrt(sum(c * c for c in v))
    if n == 0.0:
        raise BoardRenderError("a zero-length direction is not an axis")
    return tuple(c / n for c in v)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def orthogonalise(nominal, up):
    """`nominal` with its `up` component removed, normalised.

    This is the whole camera-construction rule, and it is not a
    convenience: an orthographic camera whose forward is not orthogonal
    to its up is not a rigid frame, and Blender would silently
    re-orthogonalise it somewhere this module could not see.
    """
    u = _norm(up)
    residual = tuple(nominal[i] - _dot(nominal, u) * u[i] for i in range(3))
    return _norm(residual)


def camera_matrix(target, up, forward, stand_off):
    """The 4x4 world matrix of the camera that frames `target`.

    Blender's camera looks down its own -Z, so `Z_cam = -forward` and
    `X_cam = up x Z_cam`. Returned as a list of four rows, the shape the
    Z2-R plan already stores, so the two are directly comparable.
    """
    z_cam = tuple(-c for c in _norm(forward))
    y_cam = _norm(up)
    x_cam = _cross(y_cam, z_cam)
    loc = tuple(target[i] - _norm(forward)[i] * stand_off for i in range(3))
    return [[x_cam[0], y_cam[0], z_cam[0], loc[0]],
            [x_cam[1], y_cam[1], z_cam[1], loc[1]],
            [x_cam[2], y_cam[2], z_cam[2], loc[2]],
            [0.0, 0.0, 0.0, 1.0]]


def clip_planes(stand_off, slab):
    """(clip_start, clip_end) for a standoff and an optional slab.

    A slab is a DEPTH BUDGET centred on the target: it is what keeps the
    far hand out of a near-hand frame. With no slab the plan's own
    0.01 / 100.0 m defaults apply.
    """
    if slab is None:
        return (0.01, 100.0)
    return (stand_off - slab / 2.0, stand_off + slab / 2.0)


def anatomy_direction(name, recon):
    """A named anatomical direction, read out of a recon block."""
    path = RECIPE_GROUNDING.get(name)
    if path is None:
        if name == "WORLD_Z":
            return (0.0, 0.0, 1.0)
        raise BoardRenderError(f"no grounding for direction {name!r}")
    node = {"recon": recon}
    for key in path:
        node = node[key]
    return tuple(float(c) for c in node)


def verify_recipe(plan_body=None):
    """Check every rule in `VIEW_RECIPE` against the committed Z2-R
    frames, and RETURN the equalities so a report can quote them.

    This is the load-bearing check in the module. The recipe is how a
    camera gets re-anchored onto a leg Z2-R never saw; if the recipe is
    not the one Z2-R actually used, every re-anchored frame is a
    different camera wearing Z2-R's resolution.
    """
    doc = plan_body or cameraplan.plan()
    recon = doc["recon"]
    checked = []
    for view_id, rule in sorted(VIEW_RECIPE.items()):
        frame = cameraplan.frame(view_id)
        up_expected = anatomy_direction(rule["up"], recon)
        up_off = cameraplan.angle_between_deg(frame["up"], up_expected)
        if up_off > RECIPE_TOL_DEG:
            raise BoardRenderError(
                f"{view_id}.up is {up_off:.4f} deg off {rule['up']}; the "
                "recipe in this module is not the one Z2-R used")

        if rule["forward_kind"] == "WORLD":
            nominal = rule["forward_nominal"]
        else:
            base = anatomy_direction(rule["forward_nominal"], recon)
            nominal = tuple(rule.get("forward_sign", 1.0) * c for c in base)
        forward_expected = orthogonalise(nominal, frame["up"])
        # Signed, not axis-wise: a camera pointed the other way along the
        # same line photographs the other side of the subject, so an
        # unsigned comparison here would accept a palmar recipe that
        # renders the dorsum.
        cos = max(-1.0, min(1.0, _dot(_norm(frame["forward"]),
                                      forward_expected)))
        fwd_off = math.degrees(math.acos(cos))
        if fwd_off > RECIPE_TOL_DEG:
            raise BoardRenderError(
                f"{view_id}.forward is {fwd_off:.4f} deg off "
                f"orthogonalise({rule['forward_nominal']}, up)")

        rebuilt = camera_matrix(frame["target_m"], frame["up"],
                                frame["forward"], frame["stand_off_m"])
        worst = max(abs(rebuilt[r][c] - frame["camera_matrix"][r][c])
                    for r in range(4) for c in range(4))
        # DERIVED FROM THE PLAN'S OWN PRECISION, not chosen to pass. The
        # plan stores `forward` to six decimals — half an ulp is 5e-7 per
        # component — and the camera's location is `target - forward *
        # stand_off`, so at a 5 m standoff that rounding reaches
        # 2.5e-6 m in the translation column. A rebuild cannot be more
        # precise than the numbers it rebuilds from, and a tolerance
        # tighter than this would be asserting the file's formatting.
        # Measured worst across the seven views: 2.156e-06 at 5.0 m.
        matrix_tol = 5e-7 * (1.0 + frame["stand_off_m"])
        if worst > matrix_tol:
            raise BoardRenderError(
                f"{view_id}: rebuilding the matrix from target/up/forward "
                f"misses Z2-R's own matrix by {worst:.3e}, against a "
                f"{matrix_tol:.3e} bound derived from the plan's own "
                "six-decimal storage")

        start, end = clip_planes(frame["stand_off_m"], frame["clip_slab_m"])
        if (abs(start - frame["clip_start_m"]) > 1e-9
                or abs(end - frame["clip_end_m"]) > 1e-9):
            raise BoardRenderError(
                f"{view_id}: clip rule gives {start}/{end}, plan records "
                f"{frame['clip_start_m']}/{frame['clip_end_m']}")

        checked.append({
            "view": view_id,
            "up_rule": rule["up"], "up_off_deg": round(up_off, 6),
            "forward_rule": rule["forward_nominal"],
            "forward_sign": rule.get("forward_sign", 1.0),
            "forward_off_deg": round(fwd_off, 6),
            "matrix_rebuild_max_abs_err": worst,
            "matrix_rebuild_bound": matrix_tol,
            "clip": [start, end],
        })
    return {"verdict": "RECIPE_RECOVERED", "views": len(checked),
            "tolerance_deg": RECIPE_TOL_DEG, "detail": checked}


def ortho_scale_governs(resolution):
    """Which pixel dimension Blender's `ortho_scale` actually sizes.

    Blender applies `ortho_scale` to the LARGER of the two resolution
    axes. The AFGEN N4 lane found this the expensive way. Every view in
    this plan is portrait or square, so `ortho_scale_m` maps to y and
    `mm_per_px = ortho_scale_m / resolution[1] * 1000` — which this
    function exists to let a test assert rather than assume.
    """
    x, y = int(resolution[0]), int(resolution[1])
    return "y" if y >= x else "x"


def mm_per_px(ortho_scale_m, resolution):
    governs = ortho_scale_governs(resolution)
    px = resolution[1] if governs == "y" else resolution[0]
    return ortho_scale_m / px * 1000.0


# ---------------------------------------------------------------------
# 2. THE POSES — bound to Z3's operator, not re-implemented
# ---------------------------------------------------------------------

#: The plan names five poses. Z3 already implemented that ruling and
#: MEASURED that one of them is degenerate on this rig, so this module
#: binds to Z3's table rather than writing a second pose operator.
#:
#: `abduction_90` binds to Z3's `tpose` and that is not a substitution
#: this lane chose. Z3's survey measured `LeftUpperArm` elevation at
#: REST as exactly 0.000 deg: THIS RIG RESTS IN THE T-POSE, so "90
#: degrees of abduction" and "the T-pose" are the same joint transform —
#: the identity. The plan asks for both, so both are rendered, and
#: `--job probe` proves the equality bitwise on evaluated positions
#: rather than asserting it in prose.
POSE_BINDING = {
    "arms_down": "arms_down",
    "t_pose": "tpose",
    "abduction_90": "tpose",
    "forward_raise": "forward_raise",
    "elbow_90": "elbow_90",
}

POSE_BINDING_NOTE = {
    "abduction_90": (
        "BINDS TO THE SAME JOINT TRANSFORM AS t_pose. Z3 measured "
        "LeftUpperArm elevation at rest as exactly 0.000 deg on this rig, "
        "so 90-degree abduction IS the rest pose. The two jobs are "
        "rendered separately and their frames compared; an identical "
        "sha256 is the evidence, and a row that differs would mean the "
        "measurement had gone stale."),
    "t_pose": (
        "the rig's own rest. `contracts/anatomy/lord-zyvrax.json` "
        "declares rest_pose.space == 't_pose', so this frame is "
        "legitimately undeformed."),
}


#: MEASURED OFF THE SUBJECT, not assumed. This rig names its digit
#: joints `Proximal` / `Intermediate` / `Distal`, not `1` / `2` / `3` —
#: an earlier lane in this repository lost a run to `KeyError:
#: 'Ring1.R'` because it had loaded a different rig than it thought.
#: There is no `Ring` here and there is not meant to be: the digit canon
#: is 1 opposable thumb + 3 fingers = 4 digits, permanently.
DIGIT_STEMS = ("Thumb", "Index", "Middle", "Little")
DIGIT_JOINTS = ("Proximal", "Intermediate", "Distal")

#: In preference order. `Middle` is the hand's own long axis; the others
#: are fallbacks so a rig missing one digit still yields a frame rather
#: than an exception in the middle of a render.
KNUCKLE_STEMS = ("MiddleProximal", "IndexProximal", "LittleProximal")


def bound_pose(pose_id):
    if pose_id not in POSE_BINDING:
        raise BoardRenderError(
            f"unknown pose {pose_id!r}; the plan names "
            f"{sorted(POSE_BINDING)}")
    return POSE_BINDING[pose_id]


def degenerate_pose_pairs():
    """Pairs of plan poses that are the SAME joint transform here."""
    seen = {}
    pairs = []
    for pose_id, bound in sorted(POSE_BINDING.items()):
        if bound in seen:
            pairs.append((seen[bound], pose_id, bound))
        else:
            seen[bound] = pose_id
    return pairs


# ---------------------------------------------------------------------
# 3. THE CANDIDATE COLUMNS Gary was previously offered
# ---------------------------------------------------------------------

#: Z3's seven columns, carried here as DATA because the decision sheet
#: has to name every column Gary was offered — including the ones this
#: board no longer needs to render. Silently dropping a column he was
#: previously shown would be worse than showing it and saying why.
#:
#: `rise_mm` and `clavicle_angle_deg` are Z3's own table, quoted, not
#: re-derived. `status` is this lane's, and its reason is measured:
#: `c5-guarded` and `c6-guarded-cap` differ from `c2-crest` and
#: `c3-contract-cap` ONLY by a run-time fade of the clavicle's hip
#: reach, and Z4 removed that defect from the rig — out-of-envelope
#: clavicle weight 2,112 -> 0, criterion 10 FAIL/44 -> PASS/0. On the
#: corrected rig the UNGUARDED column reaches freeze PASS with zero
#: turned normals, so the guard has nothing left to fade.
CANDIDATE_COLUMNS = (
    {"id": "n0-null", "rise_mm": 0.0, "clavicle_angle_deg": 0.000,
     "what": "nothing — the shipped master, rendered identically",
     "status": "CARRIED",
     "why": "the control. Without it no column has a baseline."},
    {"id": "c1-minimum", "rise_mm": 12.0, "clavicle_angle_deg": 5.435,
     "what": "coronal clavicle rotation about its own root",
     "status": "CARRIED",
     "why": "the smallest elevation that is visible at all."},
    {"id": "c2-crest", "rise_mm": 24.0, "clavicle_angle_deg": 10.913,
     "what": "the same, sized from the reference residual",
     "status": "CARRIED",
     "why": "sized by measurement rather than by taste."},
    {"id": "c3-contract-cap", "rise_mm": 34.7, "clavicle_angle_deg": 15.885,
     "what": "the same, at the region contract's own ceiling",
     "status": "CARRIED",
     "why": "the most elevation this mechanism is permitted to apply."},
    {"id": "c4-swing", "rise_mm": 24.0, "clavicle_angle_deg": 10.913,
     "what": "c2 with the counter-translation REMOVED",
     "status": "CARRIED_AS_CONTROL",
     "why": ("what the rigid reading of the ruling actually looks like. "
             "Z3 measured its cost: the arms come to rest 10.669 deg "
             "above horizontal, so the rest pose stops being a T-pose. "
             "That is a different rig, not a corrected shoulder.")},
    {"id": "c5-guarded", "rise_mm": 24.0, "clavicle_angle_deg": 10.913,
     "what": "c2 with the clavicle's hip reach faded at run time",
     "status": "REDUNDANT",
     "redundant_with": "c2-crest",
     "why": ("its ONLY difference from c2-crest was a run-time fade of "
             "the clavicle's hip reach. Z4 removed that defect from the "
             "rig itself (out-of-envelope clavicle weight 2,112 -> 0), "
             "so on the corrected rig the unguarded column already "
             "reaches freeze PASS with 0 turned normals and the fade "
             "has nothing left to fade.")},
    {"id": "c6-guarded-cap", "rise_mm": 34.7, "clavicle_angle_deg": 15.885,
     "what": "c3 with the clavicle's hip reach faded at run time",
     "status": "REDUNDANT",
     "redundant_with": "c3-contract-cap",
     "why": ("same reason as c5-guarded, against c3-contract-cap.")},
)

#: Gary's ruling: carry BOTH, labelled, and pick NEITHER. Midpointing
#: them is forbidden — 534.2 is a design target and 523.5 is a lower
#: acceptable boundary, which are two different kinds of number and not
#: two authorities to average.
BIDELTOID_PRIMARY_MM = 534.2
BIDELTOID_LOWER_BOUNDARY_MM = 523.5

#: Quoted nowhere in this packet, deliberately. It is UNRESOLVED.
UNQUOTABLE = ("MASTER_DELTOID_CAP_DEPTH",)


def candidate_columns(status=None):
    if status is None:
        return CANDIDATE_COLUMNS
    return tuple(c for c in CANDIDATE_COLUMNS if c["status"] == status)


def redundant_columns():
    return candidate_columns("REDUNDANT")


def forbidden_midpoint_mm():
    """The number this packet may never contain, computed so a test can
    grep for it rather than trusting that nobody typed it."""
    return (BIDELTOID_PRIMARY_MM + BIDELTOID_LOWER_BOUNDARY_MM) / 2.0


# ---------------------------------------------------------------------
# 4. THE JOB LIST
# ---------------------------------------------------------------------

def main_repo_root(start=None):
    """Where `builds/` actually is.

    `builds/` is gitignored, so it never comes with a worktree: a lane
    that reads `<its own worktree>/builds/...` reads nothing and
    concludes the artefact is missing. `broker finish` has already been
    caught by the same asymmetry from the other side.

    Resolved from the checkout itself rather than from a subprocess,
    because this also runs inside `blender --background`: a linked
    worktree's `.git` is a FILE holding `gitdir: <main>/.git/worktrees/
    <name>`, and the main checkout is that path with the last three
    components removed. A normal checkout has a `.git` DIRECTORY and is
    already the answer.
    """
    root = Path(start) if start else REPO_ROOT
    marker = root / ".git"
    if marker.is_dir():
        return root
    if marker.is_file():
        text = marker.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            gitdir = Path(text.split(":", 1)[1].strip())
            if not gitdir.is_absolute():
                gitdir = (root / gitdir).resolve()
            if gitdir.parent.name == "worktrees":
                return gitdir.parent.parent.parent.resolve()
    raise BoardRenderError(
        f"cannot locate the main checkout from {root}; builds/ is "
        "gitignored and is only ever in the main repository")


def load_plan(repo_root=None):
    """The committed 20-job plan, read from the MAIN repository."""
    root = Path(repo_root) if repo_root else main_repo_root()
    path = (root / PLAN_RELATIVE).resolve()
    if not path.is_file():
        raise BoardRenderError(
            f"the committed render plan is not at {path}. builds/ is "
            "gitignored, so it is only ever in the main repository.")
    body = json.loads(path.read_text(encoding="utf-8"))
    if body.get("plan_digest") != PLAN_DIGEST_EXPECTED:
        raise BoardRenderError(
            f"plan_digest is {body.get('plan_digest')!r}, this driver was "
            f"written against {PLAN_DIGEST_EXPECTED!r}. A plan that moved "
            "under a finished render is a stale artefact satisfying a "
            "newer generation.")
    return body


def frame_name(leg_id, candidate_id, pose, view):
    """The one filename shape every frame in this lane uses.

    `candidate_id` is the resolved artefact for a leg whose path was
    null in the plan, and `-` for a leg the plan pinned. A frame whose
    name cannot say which artefact produced it is unindexable.
    """
    return f"z6_{leg_id}_{candidate_id or '-'}_{pose}_{view}.png"


def job_frames(job_id, job, resolved_new=None):
    """Every frame one plan job must produce, in a fixed order."""
    leg_id = job["leg_id"]
    if job.get("resolve_at") == "RENDER_TIME":
        if not resolved_new:
            raise BoardRenderError(
                f"job {job_id!r} resolves at render time and no resolved "
                "NEW leg was supplied")
        candidates = [c["candidate_id"] for c in resolved_new["candidates"]]
    else:
        candidates = [None]
    out = []
    for candidate_id in candidates:
        for view in sorted(job["views"]):
            out.append({
                "job": job_id, "leg": job["leg"], "leg_id": leg_id,
                "candidate_id": candidate_id, "pose": job["pose"],
                "view": view,
                "file": frame_name(leg_id, candidate_id, job["pose"], view),
            })
    return out


def expected_frames(plan_body, resolved_new=None):
    out = []
    for job_id in sorted(plan_body["jobs"]):
        out.extend(job_frames(job_id, plan_body["jobs"][job_id],
                              resolved_new))
    return out


# ---------------------------------------------------------------------
# 5. WHAT A ROW OF THE BOARD MAY BE CONCLUDED FROM
# ---------------------------------------------------------------------

#: The approved original records `armatures: 0` and the limb authority
#: contract refuses to pose it. It therefore appears in every row in its
#: own `as_authored` pose, carrying Z2-R's measured 44.433 / 44.192 deg
#: of abduction and 15.397 / 14.582 deg of elbow flexion — and any row
#: containing it is POSE_CONFOUNDED, permanently. Shown and labelled
#: beats absent: dropping it would repeat the exact failure this
#: campaign exists to fix.
ORIGINAL_POSE_MEASURED = {
    "pose": "as_authored",
    "abduction_from_vertical_deg": {"L": 44.433, "R": 44.1915},
    "elbow_flexion_between_axis_segments_deg": {"L": 15.397, "R": 14.582},
    "bilateral_asymmetry_deg": 0.242,
}


def row_verdict(*, panels, camera_mode, anchor_gap_mm=None,
                off_axis_deg=None, tolerance_deg=2.0):
    """What a human may conclude from a row, and why.

    Never a quality judgement — this says whether the row is a fair
    comparison, not whether the shoulder is right. Gary judges the
    shoulder.
    """
    reasons = []
    if any(p.get("pose") == "as_authored" for p in panels):
        reasons.append(
            "the approved original cannot be posed (armatures: 0), so it "
            "appears in its own as_authored pose beside posed legs")
        return {"verdict": "POSE_CONFOUNDED", "reasons": reasons,
                "may_conclude": (
                    "nothing about anatomy. Never certify or reject "
                    "anatomy from a POSE_CONFOUNDED comparison.")}
    if off_axis_deg is not None and off_axis_deg > tolerance_deg:
        reasons.append(
            f"the legs' arm axes are {off_axis_deg:.4f} deg apart against "
            f"a {tolerance_deg} deg tolerance, so one camera cannot frame "
            "both")
        return {"verdict": "FRAMING_INVALID", "reasons": reasons,
                "may_conclude": "nothing; the frames are not the same view"}
    if camera_mode == contracts.CameraMode.SUBJECT_RESOLVED.value:
        reasons.append(
            "each leg was framed from its own anatomy, so the panels "
            "share a recipe and not a camera")
        return {"verdict": "CAMERA_CONFOUNDED", "reasons": reasons,
                "may_conclude": (
                    "gross silhouette and structure. Not a millimetre "
                    "comparison — the cameras are not the same camera.")}
    if anchor_gap_mm is not None and anchor_gap_mm > 0.001:
        reasons.append(
            f"the row is labelled world_locked but its two legs' anchors "
            f"are {anchor_gap_mm:.6f} mm apart")
        return {"verdict": "CAMERA_CONFOUNDED", "reasons": reasons,
                "may_conclude": "gross silhouette and structure only"}
    reasons.append(
        "both legs share a rig space, a pose and a literal camera matrix")
    return {"verdict": "CERTIFIABLE", "reasons": reasons,
            "may_conclude": (
                "a like-for-like visual comparison of the region the view "
                "names. Gary is still the only visual gate.")}


# ---------------------------------------------------------------------
# 6. THE BOARD INDEX
# ---------------------------------------------------------------------

BOARD_INDEX_REQUIRED = (
    "schema", "module_version", "plan_digest", "legs_digest",
    "resolved_new", "recipe", "poses", "rows", "frames", "frame_count",
    "render_settings", "blender", "candidate_columns", "bideltoid",
    "approves", "unquotable", "reference_gaps", "no_silent_upgrade",
)


def board_index(*, plan_body, resolved_new, rows, frames, recipe,
                extra=None):
    """The index that makes a render EXIST.

    `builds/` is gitignored. A frame that is not in this file is not in
    the packet, whatever is on the disk.
    """
    body = {
        "schema": SCHEMA,
        "module_version": MODULE_VERSION,
        "plan_digest": plan_body["plan_digest"],
        "legs_digest": legs.legs_digest(),
        "resolved_new": resolved_new,
        "recipe": recipe,
        "poses": {
            "binding": dict(POSE_BINDING),
            "notes": dict(POSE_BINDING_NOTE),
            "degenerate_pairs": [list(p) for p in degenerate_pose_pairs()],
        },
        "rows": rows,
        "frames": frames,
        "frame_count": len(frames),
        "render_settings": plan_body["render_settings"],
        "blender": plan_body["blender"],
        "candidate_columns": [dict(c) for c in CANDIDATE_COLUMNS],
        "bideltoid": {
            "primary_target_mm": BIDELTOID_PRIMARY_MM,
            "lower_acceptable_boundary_mm": BIDELTOID_LOWER_BOUNDARY_MM,
            "carry": "BOTH, labelled",
            "pick": "NEITHER — that is Gary's",
            "midpointing": "FORBIDDEN",
        },
        "unquotable": list(UNQUOTABLE),
        # THE FOUR DECLARED REFERENCE GAPS TRAVEL WITH THE PACKET, and
        # they are a REQUIRED key rather than an optional extra. Z3
        # asked for exactly this: `axilla_shape` and the three distal
        # gaps are carried forward untouched and MUST be flagged in the
        # packet Gary judges, or a region with no authoritative primary
        # view reads as though it had one.
        "reference_gaps": gaps.gaps_block(),
        "no_silent_upgrade": gaps.assert_no_silent_upgrade(),
        "approves": (
            "nothing. These are pictures. Gary is the visual gate, no "
            "visual approval is recorded here, nothing is promoted and "
            "no headset test is suggested."),
    }
    if extra:
        body.update(extra)
    missing = [k for k in BOARD_INDEX_REQUIRED if k not in body]
    if missing:
        raise BoardRenderError(f"board index is missing {missing}")
    return body


def sha256_of_file(path):
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def digest(body):
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False).encode("utf-8")).hexdigest()


def write_json(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(body, indent=2, sort_keys=True, ensure_ascii=False)
        + "\n", encoding="utf-8", newline="\n")
    return str(path)


# ---------------------------------------------------------------------
# 7. BLENDER SIDE
# ---------------------------------------------------------------------

def _sc():                                        # pragma: no cover
    """Z3's module, imported rather than re-implemented."""
    from blender_scripts.authoring.motion import shoulder_candidates as sc
    return sc


def _rc():                                        # pragma: no cover
    from blender_scripts.authoring.motion import region_contract as rc
    return rc


def _open_verified(path, expect_sha):             # pragma: no cover
    src = Path(path).resolve()
    if not src.is_file():
        raise BoardRenderError(f"artefact not found: {src}")
    got = sha256_of_file(src)
    if expect_sha and got != expect_sha:
        raise BoardRenderError(
            f"sha256 mismatch on {src}: plan pins {expect_sha}, disk has "
            f"{got}. A stale artefact satisfying a newer generation is "
            "the failure this project has already paid for.")
    bpy.ops.wm.open_mainfile(filepath=str(src))
    return {"path": str(src), "sha256": got, "bytes": src.stat().st_size}


def _armature():                                  # pragma: no cover
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(arms) != 1:
        raise BoardRenderError(
            f"{len(arms)} armatures; this driver needs exactly one")
    return arms[0]


def _bone_world(armature, name, end="head"):      # pragma: no cover
    pb = armature.pose.bones.get(name)
    if pb is None:
        raise BoardRenderError(
            f"no pose bone {name!r}; known arm bones: "
            f"{sorted(b.name for b in armature.pose.bones)[:12]}...")
    return armature.matrix_world @ (pb.head if end == "head" else pb.tail)


def _weighted_centroid(bone_names, minimum=0.5):  # pragma: no cover
    """World centroid of the evaluated vertices this bone set drives.

    Evaluated, not rest: the whole point of a per-pose anchor is that it
    follows the subject into the pose. Weight is summed over the set
    because a vertex split 0.4/0.4 across UpperArm and LowerArm is an
    arm vertex, and a per-bone threshold would drop it.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    total = Vector((0.0, 0.0, 0.0))
    count = 0
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        groups = {g.index: g.name for g in ob.vertex_groups}
        wanted = {i for i, n in groups.items() if n in bone_names}
        if not wanted:
            continue
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ob.matrix_world
        for i, v in enumerate(ob.data.vertices):
            w = sum(g.weight for g in v.groups if g.group in wanted)
            if w >= minimum:
                total += mw @ me.vertices[i].co
                count += 1
        ev.to_mesh_clear()
    if count == 0:
        raise BoardRenderError(
            f"no vertex reaches weight {minimum} on {sorted(bone_names)}")
    return total / count, count


def _hand_frame(armature, side="Left"):           # pragma: no cover
    """The hand's own orthonormal frame, from its own bones.

    `long` runs wrist to knuckles, `across` runs index to little, and
    `palmar` is their cross product with its sign FIXED by the medial
    rule Z2-R recorded: a rest hand in an A-pose carries its palm
    medially. The sign is fixed rather than fitted because a cross
    product's sign depends on which way `across` was taken, and a
    palmar camera that renders the dorsum is a silent defect.
    """
    wrist = _bone_world(armature, side + "Hand")
    knuckle = None
    for stem in KNUCKLE_STEMS:
        if (side + stem) in armature.pose.bones:
            knuckle = _bone_world(armature, side + stem)
            break
    if knuckle is None:
        raise BoardRenderError(
            f"no knuckle bone found for {side} hand; looked for "
            f"{[side + s for s in KNUCKLE_STEMS]}")
    long_axis = _norm(tuple(knuckle - wrist))

    index = _bone_world(armature, side + "IndexProximal")
    little = _bone_world(armature, side + "LittleProximal")
    across = _norm(tuple(little - index))
    across = orthogonalise(across, long_axis)

    palmar = _norm(_cross(long_axis, across))
    medial = (-1.0, 0.0, 0.0) if side == "Left" else (1.0, 0.0, 0.0)
    if _dot(palmar, medial) < 0.0:
        across = tuple(-c for c in across)
        palmar = _norm(_cross(long_axis, across))
    return {"long": long_axis, "across": across, "palmar": palmar}


def _anchors(armature, side="Left"):              # pragma: no cover
    """Every landmark `VIEW_RECIPE` can name, on THIS subject in THIS
    pose. Computed once per (leg, pose) and reported, so a world-lock is
    a measured claim rather than a label."""
    upper = _bone_world(armature, side + "UpperArm")
    hand = _bone_world(armature, side + "Hand")
    lower = _bone_world(armature, side + "LowerArm")
    arm_centroid, arm_n = _weighted_centroid(
        {side + "UpperArm", side + "LowerArm"})
    fore_centroid, fore_n = _weighted_centroid({side + "LowerArm"})
    digits = {side + "Hand"}
    for stem in DIGIT_STEMS:
        for joint in DIGIT_JOINTS:
            digits.add(f"{side}{stem}{joint}")
    hand_centroid, hand_n = _weighted_centroid(digits)
    hf = _hand_frame(armature, side)
    return {
        "ARM_AXIS_L": list(_norm(tuple(hand - upper))),
        "HAND_LONG_AXIS_L": list(hf["long"]),
        "HAND_ACROSS_AXIS_L": list(hf["across"]),
        "HAND_PALMAR_NORMAL_L": list(hf["palmar"]),
        "WORLD_Z": [0.0, 0.0, 1.0],
        "ARM_CENTROID_L": list(arm_centroid),
        "FOREARM_CENTROID_L": list(fore_centroid),
        "HAND_CENTROID_L": list(hand_centroid),
        "SHOULDER_JOINT_L": list(upper),
        "_counts": {"arm": arm_n, "forearm": fore_n, "hand": hand_n},
        "_landmarks": {"upper_arm_head": list(upper),
                       "lower_arm_head": list(lower),
                       "hand_head": list(hand)},
    }


def _camera_for(view_id, anchors):                # pragma: no cover
    """Build this view's camera on THIS subject's anchors."""
    rule = VIEW_RECIPE[view_id]
    up = anchors[rule["up"]]
    if rule["forward_kind"] == "WORLD":
        nominal = rule["forward_nominal"]
    else:
        base = anchors[rule["forward_nominal"]]
        nominal = tuple(rule.get("forward_sign", 1.0) * c for c in base)
    forward = orthogonalise(nominal, up)
    target = anchors[rule["target"]]
    frame = cameraplan.frame(view_id)
    start, end = clip_planes(frame["stand_off_m"], frame["clip_slab_m"])
    return {
        "view_id": view_id,
        "target_m": [float(c) for c in target],
        "up": [float(c) for c in _norm(up)],
        "forward": [float(c) for c in forward],
        "stand_off_m": frame["stand_off_m"],
        "ortho_scale_m": frame["ortho_scale_m"],
        "resolution": list(frame["resolution"]),
        "clip_start_m": start, "clip_end_m": end,
        "clip_slab_m": frame["clip_slab_m"],
        "mm_per_px": round(mm_per_px(frame["ortho_scale_m"],
                                     frame["resolution"]), 6),
        "camera_matrix": camera_matrix(target, up, forward,
                                       frame["stand_off_m"]),
    }


def lock_bound_mm(view_id):
    """How far two legs' anchors may sit apart and still share a camera.

    ONE PIXEL of that view's own scale. Derived, not chosen: an
    orthographic camera displaced by less than a pixel produces a frame
    that cannot differ from the locked one by a pixel, which is exactly
    what "the same camera" has to mean for a comparison. It is not a
    quality threshold and may not be relaxed — a pair that fails it is
    reported CAMERA_CONFOUNDED, not re-tolerated.
    """
    frame = cameraplan.frame(view_id)
    return mm_per_px(frame["ortho_scale_m"], frame["resolution"])


def lock_verdict(view_id, anchors_a, anchors_b):
    """May these two subjects share one camera for this view?

    GRANTED BY MEASUREMENT, NEVER BY LABEL. The plan marks the NEW leg
    `world_locked` to `rejected` for all seven of its views, but the
    three rejected legs supply cameras for DISJOINT view sets and only
    one of them shares a rig space with the NEW leg. Locking an arm
    camera built on `tube_arm` onto the corrected rig would aim it at
    where tube_arm's arm was — the same failure the Z2-R cameras have
    against the approved original, one level down.
    """
    rule = VIEW_RECIPE[view_id]
    target = rule["target"]
    gap = 1000.0 * math.dist(anchors_a[target], anchors_b[target])
    up_off = cameraplan.angle_between_deg(anchors_a[rule["up"]],
                                          anchors_b[rule["up"]])
    bound = lock_bound_mm(view_id)
    granted = gap <= bound and up_off <= 0.01
    return {
        "view": view_id, "landmark": target,
        "anchor_gap_mm": round(gap, 9),
        "bound_mm": round(bound, 9),
        "bound_why": "one pixel at this view's own mm_per_px",
        "up_off_deg": round(up_off, 9),
        "granted": granted,
        "verdict": "WORLD_LOCK_GRANTED" if granted
                   else "WORLD_LOCK_REFUSED",
        "why": ("the two subjects' own anchors for this view sit inside "
                "one pixel of each other, so one camera frames both"
                if granted else
                f"the two subjects' anchors are {gap:.3f} mm apart "
                f"against a {bound:.3f} mm bound — one camera cannot "
                "frame both, so this panel is framed from its own "
                "anatomy and the row is camera-confounded"),
    }


def _setup_world():                               # pragma: no cover
    """The plan's render settings, applied identically to every column.

    No lighting, material or camera change that flatters one column over
    another. `film_transparent` plus a uniform white world at strength
    1.0 is the plan's own specification and is not this lane's taste.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 128
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 0
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    world = bpy.data.worlds.get("Z6_UNIFORM_WHITE")
    if world is None:
        world = bpy.data.worlds.new("Z6_UNIFORM_WHITE")
    world.use_nodes = True
    nodes = world.node_tree.nodes
    nodes.clear()
    bg = nodes.new("ShaderNodeBackground")
    bg.inputs[0].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs[1].default_value = 1.0
    out = nodes.new("ShaderNodeOutputWorld")
    world.node_tree.links.new(bg.outputs[0], out.inputs[0])
    scene.world = world

    cam_data = bpy.data.cameras.new("Z6_CAM")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("Z6_CAM", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def _render(cam, recipe, out_path):               # pragma: no cover
    scene = bpy.context.scene
    cam.data.ortho_scale = recipe["ortho_scale_m"]
    cam.data.clip_start = recipe["clip_start_m"]
    cam.data.clip_end = recipe["clip_end_m"]
    cam.matrix_world = Matrix(recipe["camera_matrix"])
    scene.render.resolution_x = int(recipe["resolution"][0])
    scene.render.resolution_y = int(recipe["resolution"][1])
    scene.render.resolution_percentage = 100
    out = Path(out_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out)
    bpy.ops.render.render(write_still=True)
    if not out.is_file():
        raise BoardRenderError(f"render wrote nothing to {out}")
    return {"path": str(out), "sha256": sha256_of_file(out),
            "bytes": out.stat().st_size}


def _evaluated_digest():                          # pragma: no cover
    """A geometry identity: every evaluated world position, hashed.

    A `.blend`'s sha256 is provenance, not identity — Z4 got three
    hashes from three identical runs of one job on identical inputs.
    This is the number that says two subjects ARE the same shape.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    sha = hashlib.sha256()
    count = 0
    for ob in sorted((o for o in bpy.data.objects if o.type == "MESH"),
                     key=lambda o: o.name):
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ob.matrix_world
        sha.update(ob.name.encode("utf-8"))
        for v in me.vertices:
            w = mw @ v.co
            sha.update(f"{w.x!r},{w.y!r},{w.z!r};".encode("ascii"))
            count += 1
        ev.to_mesh_clear()
    return {"evaluated_digest": sha.hexdigest(), "vertices": count}


# ---------------------------------------------------------------------
# 8. ENTRY POINTS
# ---------------------------------------------------------------------

def _job_probe(args):                             # pragma: no cover
    """Measure, before spending an hour of Cycles on a wrong premise.

    Three questions, none of which a render can answer:
      * is the NEW leg's rest shape the REJECTED leg's rest shape? If it
        is, the two share a world frame and a world-lock is real.
      * is `abduction_90` the same joint transform as `t_pose`?
      * how far off the approved original's arm axis is each leg?
    """
    plan_body = load_plan(args.repo_root)
    resolved = legs.resolve_new(args.new_dir)
    subjects = json.loads(Path(args.subjects).read_text(encoding="utf-8"))

    out = {"schema": SCHEMA, "job": "probe",
           "module_version": MODULE_VERSION,
           "plan_digest": plan_body["plan_digest"],
           "recipe": verify_recipe(),
           "resolved_new": resolved,
           "subjects": {}}

    for label, entry in sorted(subjects.items()):
        opened = _open_verified(entry["path"], entry.get("sha256"))
        rc = _rc()
        sc = _sc()
        record = {"opened": opened,
                  "identity": rc._identity_record(AVATAR_ID),
                  "rest": {}, "poses": {}}
        armature = _armature()
        record["bones"] = sorted(b.name for b in armature.pose.bones)
        record["bone_count"] = len(record["bones"])
        record["rest"] = _evaluated_digest()
        flexion = sc._flexion_axes(armature)
        for pose_id in sorted(POSE_BINDING):
            previous = sc._apply_pose(armature, bound_pose(pose_id), flexion)
            anchors = _anchors(armature)
            geometry = _evaluated_digest()
            record["poses"][pose_id] = {
                "bound_to": bound_pose(pose_id),
                "anchors": anchors,
                "geometry": geometry,
                "transfer_from_original": cameraplan.transfer_verdict(
                    anchors["ARM_AXIS_L"]),
            }
            sc._clear_pose(armature, previous)
        out["subjects"][label] = record

    labels = sorted(out["subjects"])
    comparisons = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            ra, rb = out["subjects"][a], out["subjects"][b]
            per_pose = {}
            for pose_id in sorted(POSE_BINDING):
                pa = ra["poses"][pose_id]["anchors"]
                pb = rb["poses"][pose_id]["anchors"]
                gaps = {}
                for key in ("ARM_CENTROID_L", "FOREARM_CENTROID_L",
                            "HAND_CENTROID_L", "SHOULDER_JOINT_L"):
                    gaps[key] = round(1000.0 * math.dist(pa[key], pb[key]), 9)
                per_pose[pose_id] = {
                    "anchor_gap_mm": gaps,
                    "worst_anchor_gap_mm": max(gaps.values()),
                    "arm_axis_off_deg": round(cameraplan.angle_between_deg(
                        pa["ARM_AXIS_L"], pb["ARM_AXIS_L"]), 6),
                    "geometry_identical": (
                        ra["poses"][pose_id]["geometry"]["evaluated_digest"]
                        == rb["poses"][pose_id]["geometry"]
                        ["evaluated_digest"]),
                }
            comparisons.append({
                "a": a, "b": b,
                "rest_geometry_identical": (
                    ra["rest"]["evaluated_digest"]
                    == rb["rest"]["evaluated_digest"]),
                "per_pose": per_pose})
    out["comparisons"] = comparisons

    degenerate = []
    for a, b, bound in degenerate_pose_pairs():
        rows = []
        for label in labels:
            ga = out["subjects"][label]["poses"][a]["geometry"]
            gb = out["subjects"][label]["poses"][b]["geometry"]
            rows.append({"subject": label, "bound_to": bound,
                         "identical": (ga["evaluated_digest"]
                                       == gb["evaluated_digest"])})
        degenerate.append({"poses": [a, b], "bound_to": bound,
                           "subjects": rows,
                           "all_identical": all(r["identical"]
                                                for r in rows)})
    out["degenerate_pose_proof"] = degenerate
    write_json(args.out, out)
    return 0


def _job_render(args):                            # pragma: no cover
    plan_body = load_plan(args.repo_root)
    resolved = legs.resolve_new(args.new_dir)
    legs.assert_unmoved(resolved)
    recipe = verify_recipe()
    subjects = json.loads(Path(args.subjects).read_text(encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None

    out_dir = Path(args.frames_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # ONE camera set per (rig space, pose), computed on the leg the plan
    # names as the lock anchor and re-used verbatim by the leg locked to
    # it. Computed here, before any render, so the whole board's cameras
    # come from one pass and cannot drift between columns.
    frames = {}
    cameras = {}
    anchors_by = {}

    # A leg that borrows another leg's camera must be opened AFTER the
    # leg it borrows from — otherwise the lock has nothing to lock to.
    # Ordered explicitly rather than left to alphabetical luck.
    ordered_subjects = sorted(
        subjects.items(),
        key=lambda kv: (kv[1].get("camera_from") is not None, kv[0]))
    for label, entry in ordered_subjects:
        jobs = [(jid, j) for jid, j in sorted(plan_body["jobs"].items())
                if j["leg_id"] == entry["leg_id"]]
        if only:
            jobs = [(jid, j) for jid, j in jobs if jid in only]
        if not jobs:
            continue
        opened = _open_verified(entry["path"], entry.get("sha256"))
        sc = _sc()
        armature = _armature()
        flexion = sc._flexion_axes(armature)
        cam = _setup_world()
        for job_id, job in jobs:
            pose = job["pose"]
            previous = sc._apply_pose(armature, bound_pose(pose), flexion)
            anchors = _anchors(armature)
            anchors_by[(label, pose)] = anchors
            lock = entry.get("camera_from")
            for view in sorted(job["views"]):
                decisions = []
                cam_recipe = None
                forced = entry.get("camera_lock_mode") == "forced"
                if lock and forced:
                    # A DELIBERATE LOCK, AND THE SEPARATION IS THE
                    # SIGNAL. For an elevation comparison the camera has
                    # to be fixed in the BODY frame: if every column
                    # re-anchors on its own raised joint, the elevation
                    # recentres itself and becomes invisible — which is
                    # the one thing the board exists to show. Legal only
                    # between subjects that share a rig space, and the
                    # separation is measured and recorded rather than
                    # tolerated.
                    key = (lock, pose, view)
                    if key not in cameras:
                        raise BoardRenderError(
                            f"{label} forces a lock to {lock} for "
                            f"{view}/{pose} and that camera does not "
                            "exist; render the anchor first")
                    measured = lock_verdict(
                        view, anchors_by[(lock, pose)], anchors)
                    measured["anchor_leg"] = lock
                    measured["verdict"] = "WORLD_LOCK_FORCED"
                    measured["granted"] = True
                    measured["why"] = (
                        "forced: these subjects share a rig space and the "
                        "camera is deliberately held in the body frame, "
                        f"so the {measured['anchor_gap_mm']:.3f} mm "
                        "separation of the anchor landmark is what the "
                        "frame is showing rather than something to "
                        "correct for")
                    decisions.append(measured)
                    cam_recipe = dict(cameras[key], locked_from=lock,
                                      lock_forced=True)
                elif lock:
                    # EVERY leg already framed in this view and pose is
                    # CONSIDERED, and each one is granted or refused BY
                    # MEASUREMENT. The plan says `world_locked` to
                    # "rejected" — a leg CLASS, not a leg — and the
                    # three rejected legs supply disjoint view sets in
                    # three different world frames. Scanning them all
                    # and recording every refusal is what turns "we
                    # could not lock" into "we measured why not".
                    for (other, other_pose, other_view), recipe in \
                            sorted(cameras.items()):
                        if other_pose != pose or other_view != view:
                            continue
                        decision = lock_verdict(
                            view, anchors_by[(other, pose)], anchors)
                        decision["anchor_leg"] = other
                        decisions.append(decision)
                        if decision["granted"] and cam_recipe is None:
                            cam_recipe = dict(recipe, locked_from=other)
                    if not decisions:
                        decisions.append({
                            "view": view, "granted": False,
                            "anchor_leg": None,
                            "verdict": "NO_ANCHOR_IN_THIS_VIEW",
                            "why": ("the plan locks this panel to the "
                                    "rejected class, and no rejected "
                                    f"leg is rendered in {view} at "
                                    f"{pose} — they supply disjoint "
                                    "view sets")})
                if not lock:
                    decision = None
                elif len(decisions) == 1:
                    decision = decisions[0]
                else:
                    decision = {
                        "view": view, "considered": decisions,
                        "granted": cam_recipe is not None,
                        "verdict": ("WORLD_LOCK_GRANTED" if cam_recipe
                                    else "WORLD_LOCK_REFUSED")}
                if cam_recipe is None:
                    cam_recipe = _camera_for(view, anchors)
                    cameras[(label, pose, view)] = cam_recipe
                name = frame_name(entry["leg_id"], entry.get("candidate_id"),
                                  pose, view)
                written = _render(cam, cam_recipe, out_dir / name)
                frames[name] = {
                    "job": job_id, "leg": job["leg"],
                    "leg_id": entry["leg_id"],
                    "candidate_id": entry.get("candidate_id"),
                    "pose": pose, "bound_pose": bound_pose(pose),
                    "view": view,
                    "camera_mode": (
                        contracts.CameraMode.WORLD_LOCKED.value
                        if cam_recipe.get("locked_from")
                        else contracts.CameraMode.SUBJECT_RESOLVED.value),
                    "camera_locked_to": cam_recipe.get("locked_from"),
                    "plan_camera_locked_to": lock,
                    "lock_decision": decision,
                    "resolution": cam_recipe["resolution"],
                    "mm_per_px": cam_recipe["mm_per_px"],
                    "ortho_scale_m": cam_recipe["ortho_scale_m"],
                    "camera": cam_recipe,
                    "subject_sha256": opened["sha256"],
                    "subject_path": opened["path"],
                    "sha256": written["sha256"],
                    "bytes": written["bytes"],
                    "path": written["path"],
                }
            sc._clear_pose(armature, previous)

    expected = expected_frames(plan_body, resolved)
    if only:
        expected = [f for f in expected if f["job"] in only]
    missing = [f["file"] for f in expected if f["file"] not in frames]
    record = {"schema": SCHEMA, "job": "render",
              "module_version": MODULE_VERSION,
              "plan_digest": plan_body["plan_digest"],
              "recipe": recipe, "resolved_new": resolved,
              "frames": frames, "frame_count": len(frames),
              "expected_frame_count": len(expected),
              "missing_frames": missing,
              "approves": ("nothing. Gary is the visual gate.")}
    write_json(args.out, record)
    return 1 if missing else 0


def _evaluated_points():                          # pragma: no cover
    """Every evaluated world position, in a fixed order, plus the
    vertex group that dominates each one.

    The order is (object name, vertex index) sorted by object name, so
    two subjects with the same topology line up without a match step —
    and a topology change shows up as a length mismatch rather than as
    a silently misaligned diff.
    """
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    # A FLAT array('d'), not a list of tuples. Nine subjects at five
    # poses is 1.3 million points; as Python tuples that is ~190 MB of
    # object overhead inside a Blender process, and as a typed array it
    # is 32 MB. The comparison is the same one either way.
    points, owners = array("d"), []
    for ob in sorted((o for o in bpy.data.objects if o.type == "MESH"),
                     key=lambda o: o.name):
        groups = {g.index: g.name for g in ob.vertex_groups}
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        mw = ob.matrix_world
        for i, v in enumerate(me.vertices):
            w = mw @ v.co
            points.extend((w.x, w.y, w.z))
            src = ob.data.vertices[i] if i < len(ob.data.vertices) else None
            best = ("", 0.0)
            if src is not None:
                for g in src.groups:
                    if g.weight > best[1]:
                        best = (groups.get(g.group, ""), g.weight)
            owners.append((ob.name, best[0], round(best[1], 6)))
        ev.to_mesh_clear()
    return points, owners


def _job_delta(args):                             # pragma: no cover
    """How far apart two subjects' RENDERED shapes actually are.

    A `.blend`'s sha256 is provenance, not identity. This is identity:
    evaluated world positions, per pose, with the moved set attributed
    to the vertex group that dominates it. It answers the one question
    a picture of two similar rigs cannot — whether the corrected rig
    differs from the shipping one, where, and by how much.
    """
    subjects = json.loads(Path(args.subjects).read_text(encoding="utf-8"))
    pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    wanted = sorted({label for pair in pairs for label in pair})

    captured = {}
    for label in wanted:
        entry = subjects[label]
        opened = _open_verified(entry["path"], entry.get("sha256"))
        sc = _sc()
        armature = _armature()
        flexion = sc._flexion_axes(armature)
        poses = {}
        owners = None
        for pose_id in sorted(POSE_BINDING):
            previous = sc._apply_pose(armature, bound_pose(pose_id), flexion)
            points, owners = _evaluated_points()
            poses[pose_id] = points
            if pose_id == "t_pose":
                # MEASURED HERE rather than quoted from Z3's table. A
                # candidate's "rise" is a claim about where the joint
                # ended up, and this lane can check it with its own
                # instrument instead of trusting a number.
                landmarks = {}
                for bone in ("LeftShoulder", "RightShoulder",
                             "LeftUpperArm", "RightUpperArm"):
                    if bone in armature.pose.bones:
                        landmarks[bone] = {
                            "head_mm": [round(1000.0 * c, 6) for c in
                                        _bone_world(armature, bone, "head")],
                            "tail_mm": [round(1000.0 * c, 6) for c in
                                        _bone_world(armature, bone, "tail")]}
            sc._clear_pose(armature, previous)
        captured[label] = {"opened": opened, "poses": poses,
                           "owners": owners, "rig_landmarks_t_pose":
                           landmarks}

    out = {"schema": SCHEMA, "job": "delta",
           "module_version": MODULE_VERSION, "pairs": []}
    for a, b in pairs:
        pa, pb = captured[a], captured[b]
        rise = {}
        for bone, la in pa["rig_landmarks_t_pose"].items():
            lb = pb["rig_landmarks_t_pose"].get(bone)
            if lb is None:
                continue
            rise[bone] = {
                "head_delta_mm": [round(y - x, 6) for x, y
                                  in zip(la["head_mm"], lb["head_mm"])],
                "tail_delta_mm": [round(y - x, 6) for x, y
                                  in zip(la["tail_mm"], lb["tail_mm"])],
                "head_z_rise_mm": round(lb["head_mm"][2]
                                        - la["head_mm"][2], 6),
                "tail_z_rise_mm": round(lb["tail_mm"][2]
                                        - la["tail_mm"][2], 6),
            }
        record = {"a": a, "b": b,
                  "a_sha256": pa["opened"]["sha256"],
                  "b_sha256": pb["opened"]["sha256"],
                  "rig_landmarks_a": pa["rig_landmarks_t_pose"],
                  "rig_landmarks_b": pb["rig_landmarks_t_pose"],
                  "joint_rise_b_minus_a": rise,
                  "per_pose": {}}
        for pose_id in sorted(POSE_BINDING):
            va, vb = pa["poses"][pose_id], pb["poses"][pose_id]
            if len(va) != len(vb):
                record["per_pose"][pose_id] = {
                    "comparable": False,
                    "why": f"vertex counts differ: {len(va)} vs {len(vb)}"}
                continue
            moved = []
            worst = 0.0
            identical = True
            for index in range(len(va) // 3):
                j = index * 3
                if identical and (va[j] != vb[j] or va[j + 1] != vb[j + 1]
                                  or va[j + 2] != vb[j + 2]):
                    identical = False
                d = 1000.0 * math.dist(va[j:j + 3], vb[j:j + 3])
                if d > worst:
                    worst = d
                if d > 0.01:
                    moved.append((index, d))
            owners = pa["owners"]
            by_group = {}
            z_low, z_high = None, None
            for index, d in moved:
                group = owners[index][1] or "(none)"
                slot = by_group.setdefault(
                    group, {"count": 0, "worst_mm": 0.0})
                slot["count"] += 1
                slot["worst_mm"] = max(slot["worst_mm"], round(d, 6))
                z = 1000.0 * va[index * 3 + 2]
                z_low = z if z_low is None else min(z_low, z)
                z_high = z if z_high is None else max(z_high, z)
            record["per_pose"][pose_id] = {
                "comparable": True,
                "vertices": len(va) // 3,
                "moved_over_0p01mm": len(moved),
                "worst_mm": round(worst, 6),
                "bitwise_identical": identical,
                "moved_z_range_mm": (None if z_low is None
                                     else [round(z_low, 3),
                                           round(z_high, 3)]),
                "moved_by_dominant_group": dict(
                    sorted(by_group.items(),
                           key=lambda kv: -kv[1]["count"])),
            }
        out["pairs"].append(record)
    write_json(args.out, out)
    return 0


def _bind_frames(plan_body, rendered, frames_index):
    """Turn the plan's PENDING_RENDER panels into RENDERED ones.

    The plan is `z-visual-qa`'s and stays untouched on disk; this binds
    a COPY in memory. A panel keeps its own leg, pose and comparability
    verdict — the only thing that changes is that the pixels now exist
    and the panel can say their sha256.
    """
    from factory.visualqa import plan as planmod

    body = planmod.build()
    bound, unbound = 0, []
    for row in body["rows"]:
        for index, panel in enumerate(row["panels"]):
            if panel["state"] != contracts.PanelState.PENDING_RENDER.value:
                continue
            key = (panel["leg_id"], panel["pose"], row["view"])
            hit = frames_index.get(key)
            if hit is None:
                unbound.append({"leg_id": panel["leg_id"],
                                "pose": panel["pose"], "view": row["view"]})
                continue
            row["panels"][index] = dict(
                panel,
                state=contracts.PanelState.RENDERED.value,
                source=hit["path"],
                frame_sha256=hit["sha256"],
                candidate_id=hit.get("candidate_id"),
                bound_by=MODULE_VERSION)
            bound += 1
    return body, bound, unbound


def _pixel_delta(a_path, b_path):
    """How different two frames actually are, in pixels.

    A world-locked pair whose frames differ in zero pixels is two
    columns showing one thing, and a board that offers it as a choice is
    misleading. This is the number that says which it is.
    """
    from factory.rc1 import pngio
    import numpy as np

    a = pngio.read_png(Path(a_path))
    b = pngio.read_png(Path(b_path))
    if a.shape != b.shape:
        return {"comparable": False,
                "why": f"shapes differ: {a.shape} vs {b.shape}"}
    diff = np.abs(a.astype("int32") - b.astype("int32"))
    per_px = diff.max(axis=2) if diff.ndim == 3 else diff
    changed = int((per_px > 0).sum())
    total = int(per_px.size)
    return {
        "comparable": True,
        "shape": list(a.shape),
        "pixels_changed": changed,
        "pixels_total": total,
        "pixels_changed_pct": round(100.0 * changed / total, 6),
        "max_channel_delta": int(diff.max()),
        "identical": changed == 0,
    }


def _job_compose(args):                           # pragma: no cover
    """Host side. No Blender, no bpy — the lease is already released.

    Composes the harness's own boards from the frames the render wrote,
    measures every world-locked pair in pixels, and writes the index
    that makes the render EXIST.
    """
    plan_body = load_plan(args.repo_root)
    render = json.loads(Path(args.render_record).read_text(encoding="utf-8"))
    probe = json.loads(Path(args.probe_record).read_text(encoding="utf-8"))

    if render["plan_digest"] != plan_body["plan_digest"]:
        raise BoardRenderError(
            "the render was made against a different plan than the one "
            "being composed")

    frames_index = {}
    for name, frame in render["frames"].items():
        frames_index[(frame["leg_id"], frame["pose"], frame["view"])] = frame

    from factory.visualqa import boards

    bound_plan, bound, unbound = _bind_frames(plan_body, render,
                                              frames_index)
    board_dir = Path(args.boards_dir).resolve()
    composed = boards.compose_all(bound_plan, board_dir,
                                  repo_root=main_repo_root())

    # Every pair the plan calls world_locked, measured in pixels.
    locked = []
    for name, frame in sorted(render["frames"].items()):
        lock = frame.get("camera_locked_to")
        if not lock:
            continue
        anchor = frames_index.get(
            (render["frames"][name]["leg_id"], frame["pose"],
             frame["view"]))
        partner = None
        for other in render["frames"].values():
            if (other["pose"] == frame["pose"]
                    and other["view"] == frame["view"]
                    and other["leg_id"] != frame["leg_id"]
                    and not other.get("camera_locked_to")):
                partner = other
                break
        if partner is None:
            continue
        gaps = None
        for comparison in probe.get("comparisons", []):
            pair = {comparison["a"], comparison["b"]}
            if {frame["leg_id"], partner["leg_id"]} <= pair:
                gaps = comparison["per_pose"][frame["pose"]]
                break
        locked.append({
            "pose": frame["pose"], "view": frame["view"],
            "locked_leg": frame["leg_id"], "anchor_leg": partner["leg_id"],
            "locked_frame": name, "anchor_frame": partner["path"],
            "camera_identical": (frame["camera"]["camera_matrix"]
                                 == partner["camera"]["camera_matrix"]),
            "anchor_measurement": gaps,
            "pixels": _pixel_delta(frame["path"], partner["path"]),
        })
        del anchor

    rows = []
    for row in bound_plan["rows"]:
        panels = row["panels"]
        # THE MEASURED MODE, NOT THE DECLARED ONE. The plan declares
        # every NEW panel `world_locked`; the render granted exactly one
        # of those locks and refused the rest with a number. A row that
        # reports the declared mode would carry a comparability verdict
        # the pixels do not support.
        matrices, gap, off_axis = [], None, None
        for panel in panels:
            hit = frames_index.get((panel.get("leg_id"), panel.get("pose"),
                                    row["view"]))
            if not hit:
                continue
            matrices.append(json.dumps(hit["camera"]["camera_matrix"]))
            decision = hit.get("lock_decision") or {}
            for entry in [decision] + list(decision.get("considered") or []):
                if entry.get("anchor_gap_mm") is not None:
                    gap = (entry["anchor_gap_mm"] if gap is None
                           else min(gap, entry["anchor_gap_mm"]))
        # The most direct test there is: did these panels come out of the
        # SAME camera matrix? Not what mode a panel is labelled with —
        # the anchor panel that DEFINES a shared camera is itself
        # subject-resolved, so counting labels would report a genuinely
        # matched pair as confounded.
        mode = (contracts.CameraMode.WORLD_LOCKED.value
                if len(matrices) > 1 and len(set(matrices)) == 1
                else contracts.CameraMode.SUBJECT_RESOLVED.value)
        verdict = row_verdict(panels=panels, camera_mode=mode,
                              anchor_gap_mm=gap, off_axis_deg=off_axis)
        rows.append({
            "board_id": boards.board_id(row),
            "region": row["region"], "pose": row["pose"],
            "view": row["view"],
            "resolution": (cameraplan.frame(row["view"])["resolution"]
                           if row["view"] else None),
            "mm_per_px": (cameraplan.frame(row["view"])["mm_per_px"]
                          if row["view"] else None),
            "legs": [{"leg": p.get("leg"), "leg_id": p.get("leg_id"),
                      "kind": p["kind"], "pose": p.get("pose"),
                      "state": p["state"],
                      "camera_mode": p.get("camera_mode"),
                      "camera_locked_to": p.get("camera_locked_to"),
                      "frame_sha256": p.get("frame_sha256")}
                     for p in panels],
            "camera_anchor": row["camera_anchor"],
            "grounding": row["grounding"],
            "reference_gap": (row["reference_gap"] or {}).get("id"),
            "certifiable": verdict["verdict"] == "CERTIFIABLE",
            "verdict": verdict["verdict"],
            "verdict_reasons": verdict["reasons"],
            "may_conclude": verdict["may_conclude"],
        })

    index = board_index(
        plan_body=plan_body,
        resolved_new=render["resolved_new"],
        rows=rows, frames=render["frames"], recipe=render["recipe"],
        extra={
            "harness_board_index": {
                "path": str(board_dir / "board-index.json"),
                "index_digest": composed["index_digest"],
                "board_count": composed["board_count"],
                "schema": composed["schema"],
                "owned_by": ("factory.visualqa.boards, lane z-visual-qa. "
                             "Written by the harness and left byte-for-"
                             "byte as the harness wrote it."),
            },
            "panels_bound": bound,
            "panels_unbound": unbound,
            "world_locked_pairs": locked,
            "degenerate_pose_proof": probe.get("degenerate_pose_proof"),
            "probe": {
                "comparisons": probe.get("comparisons"),
                "transfer_from_original": {
                    label: {pose: rec["transfer_from_original"]
                            for pose, rec in subject["poses"].items()}
                    for label, subject in probe["subjects"].items()},
            },
            "original_pose_measured": ORIGINAL_POSE_MEASURED,
        })
    index["board_index_digest"] = digest(index)
    write_json(args.out, index)
    return 0 if not unbound else 0


#: The supplementary elevation sheet's column order: Z3's own table
#: order, so a reader who has seen Z3's contact sheets is looking at the
#: same columns in the same places.
ELEVATION_COLUMNS = tuple(c["id"] for c in CANDIDATE_COLUMNS)
ELEVATION_TILE_PX = 512


def _job_elevsheet(args):                         # pragma: no cover
    """One contact sheet for the elevation question. Host side.

    Forty loose frames are not a board. This is the artefact Gary
    actually reads for "which elevation": columns are Z3's seven, rows
    are the five poses, every cell was rendered with the SAME camera
    matrix, and the header says each column's measured rise rather than
    its claimed one.
    """
    import numpy as np
    from factory.rc1 import pngio
    from factory.visualqa import boards

    render = json.loads(Path(args.render_record).read_text(encoding="utf-8"))
    delta = json.loads(Path(args.probe_record).read_text(encoding="utf-8"))

    rise = {}
    for pair in delta["pairs"]:
        if pair["a"] != "n0-null":
            continue
        joint = pair["joint_rise_b_minus_a"].get("LeftUpperArm", {})
        rise[pair["b"]] = joint.get("head_z_rise_mm")
    rise.setdefault("n0-null", 0.0)

    cells = {}
    for frame in render["frames"].values():
        if frame["view"] != "shoulder_coronal_l":
            continue
        cells[(frame.get("candidate_id"), frame["pose"])] = frame

    columns = [c for c in ELEVATION_COLUMNS
               if any(k[0] == c for k in cells)]
    poses = [p for p in ("arms_down", "t_pose", "abduction_90",
                         "forward_raise", "elbow_90")
             if any(k[1] == p for k in cells)]
    if not columns or not poses:
        raise BoardRenderError("no shoulder_coronal_l cells to compose")

    tile = ELEVATION_TILE_PX
    gutter, header, label_w = 8, 96, 260
    width = label_w + len(columns) * (tile + gutter) + gutter
    height = header + len(poses) * (tile + gutter) + gutter
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:, :] = (18, 18, 22)

    boards.draw_text(canvas, "Z6 SUPPLEMENTARY / SHOULDER CORONAL L / "
                             "PRE-Z4 RIG / ONE CAMERA PER ROW", 16, 12,
                     scale=3)
    used = {}
    for ci, column in enumerate(columns):
        x = label_w + ci * (tile + gutter)
        measured = rise.get(column)
        head = column.upper()
        boards.draw_text(canvas, head, 46, x + 4, scale=3)
        sub = ("rise 0.000 mm" if not measured
               else f"rise {measured:.3f} mm")
        boards.draw_text(canvas, sub, 76, x + 4, scale=2)
    for ri, pose in enumerate(poses):
        y = header + ri * (tile + gutter)
        boards.draw_text(canvas, pose.upper(), y + tile // 2 - 10, 12,
                         scale=3)
        if pose == "abduction_90":
            boards.draw_text(canvas, "= T_POSE (identity)",
                             y + tile // 2 + 22, 12, scale=2)
        for ci, column in enumerate(columns):
            x = label_w + ci * (tile + gutter)
            frame = cells.get((column, pose))
            if frame is None:
                boards.draw_text(canvas, "ABSENT", y + tile // 2, x + 8,
                                 scale=3)
                continue
            image = boards._to_rgb(pngio.read_png(Path(frame["path"])))
            scaled, _ = boards._nearest_resize(image, tile)
            take = min(tile, scaled.shape[1])
            canvas[y:y + tile, x:x + take] = scaled[:tile, :take]
            used[f"{column}::{pose}"] = {"file": Path(frame["path"]).name,
                                         "sha256": frame["sha256"]}

    out = Path(args.out).resolve()
    sheet = out.parent / "z6-elevation-sheet.png"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    pngio.write_png(sheet, canvas)
    body = {
        "schema": SCHEMA, "job": "elevsheet",
        "module_version": MODULE_VERSION,
        "sheet": {"path": str(sheet), "sha256": sha256_of_file(sheet),
                  "bytes": sheet.stat().st_size,
                  "resolution": [width, height]},
        "columns": columns, "poses": poses,
        "measured_rise_mm": rise,
        "cells": used, "cell_count": len(used),
        "camera": "one shoulder_coronal_l matrix per pose, forced world "
                  "lock to the null column so an elevation shows as "
                  "movement in frame instead of recentring itself",
        "rig": "PRE-Z4. These are Z3's candidate files, which carry the "
               "clavicle's hip reach. The hem at the hips is stale on "
               "every elevated column; the shoulder is not.",
        "approves": "nothing. Gary is the visual gate.",
    }
    write_json(out, body)
    return 0


JOBS = {"probe": _job_probe, "render": _job_render,
        "compose": _job_compose, "delta": _job_delta,
        "elevsheet": _job_elevsheet}


def main(argv=None):                              # pragma: no cover
    argv = argv if argv is not None else sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = argv[1:]
    parser = argparse.ArgumentParser(prog="board_render")
    parser.add_argument("--job", required=True, choices=sorted(JOBS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--subjects", default=None,
                        help="absolute path to the subject table JSON")
    parser.add_argument("--new-dir", default=None,
                        help="absolute directory the NEW leg resolves in")
    parser.add_argument("--frames-dir", default=None)
    parser.add_argument("--boards-dir", default=None)
    parser.add_argument("--render-record", default=None)
    parser.add_argument("--probe-record", default=None)
    parser.add_argument("--pairs", default=None,
                        help="comma-separated a:b subject pairs")
    parser.add_argument("--repo-root", default=None)
    parser.add_argument("--only", default=None,
                        help="comma-separated job ids, for a timing probe")
    args = parser.parse_args(argv)
    required = {"probe": ("subjects", "new_dir"),
                "render": ("subjects", "new_dir", "frames_dir"),
                "compose": ("boards_dir", "render_record", "probe_record"),
                "delta": ("subjects", "pairs"),
                "elevsheet": ("render_record", "probe_record")}
    missing = [name for name in required[args.job]
               if getattr(args, name) is None]
    if missing:
        parser.error(f"--job {args.job} needs {missing}")
    try:
        status = JOBS[args.job](args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        sys.stdout.flush()
        os._exit(3)
    sys.stderr.flush()
    sys.stdout.flush()
    os._exit(int(status))


if __name__ == "__main__":                        # pragma: no cover
    main()
