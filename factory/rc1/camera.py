"""AF-RC1 CAMERA CALIBRATION — matching a render to a reference view.

A silhouette comparison is only meaningful if the two silhouettes were
seen from the same place. Everything the comparator produces is
downstream of this module being right, and a camera that is 5 degrees
off will report a shape error that is really a pose error — the
failure mode the mission names as a stop condition.

EACH VIEW IS CALIBRATED ALONE

The Lord Beeruz references are AI-generated concept art. There is no
guarantee that its front, side and three-quarter views were drawn
through one physically consistent camera, and forcing a single rig
onto them would spread one view's inconsistency across all of them.
So `calibrate_view` fits ONE view at a time and records its own
residual and uncertainty; `cross_view_consistency` REPORTS the
disagreement between independently fitted views as evidence rather
than resolving it away. Irreconcilable views are a legitimate finding
that maps to `StopReason.REFERENCE_CONFLICT`.

INSUFFICIENT EVIDENCE IS AN ERROR, NOT A GUESS

Too few correspondences, degenerate ones, or a fit that does not
converge return `Confidence.UNKNOWN` with no camera. A plausible
looking but fabricated pose is far worse than no pose: it would look
exactly like a real calibration in every report downstream.

DETERMINISM

The optimiser is cyclic coordinate descent with a golden-section line
search, a fixed sweep count and a fixed bracket schedule. No
randomness, no convergence-dependent iteration count, no dependence on
dictionary order. The same evidence always produces a bit-identical
camera, which is what makes `camera_digest` a usable freeze.

numpy only — SciPy is not installed and a gate may not depend on an
unpinned optimiser.

A GAUGE FREEDOM WORTH KNOWING ABOUT

Under an orthographic projection the subject's `target` and the frame
`centre` are not independently identifiable: sliding the target along
the image plane and sliding the centre the other way produce exactly
the same picture. A fit will therefore recover rotation and
`subject_scale` to machine precision while landing on a
target/centre PAIR that differs from the one that generated the
evidence. That is not an error, and tests must compare REPROJECTIONS
rather than raw centre parameters. `camera_digest` freezes the
particular pair that was fitted, which is what makes a frozen camera
reproducible even though the parameterisation is redundant.
"""

from __future__ import annotations

import math

import numpy as np

from factory.rc1.contracts import (
    Confidence,
    RC1Error,
    ThresholdState,
    ViewRole,
    algorithm,
    digest,
)

CAMERA_VERSION = "rc1-camera-0.1.0"


class CameraError(RC1Error):
    """A camera could not be calibrated from the evidence given."""


# ---------------------------------------------------------------------
# Thresholds — EXPERIMENTAL
# ---------------------------------------------------------------------

#: Fewest correspondences that can constrain the fit. Orthographic has
#: seven free parameters (yaw, pitch, roll, scale, cx, cy, and the
#: subject's own position along the view axis is unobservable), and
#: each correspondence supplies two equations, so four is the bare
#: algebraic minimum and six gives the fit something to average over.
MIN_CORRESPONDENCES = 6

EXPERIMENTAL_PARAMETERS = {
    "min_correspondences": {
        "value": MIN_CORRESPONDENCES,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the observed residual as a function of correspondence "
            "count on the synthetic recovery corpus; the minimum "
            "should sit where residual stops falling steeply",
    },
    "max_acceptable_residual_norm": {
        "value": 0.02,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the residual distribution of known-good recoveries "
            "versus deliberately mismatched views; the threshold must "
            "separate them",
    },
    "degenerate_spread_norm": {
        "value": 0.05,
        "state": ThresholdState.EXPERIMENTAL.value,
        "evidence_needed":
            "the smallest landmark spread that still recovers a known "
            "camera within tolerance",
    },
}


# ---------------------------------------------------------------------
# The camera model
# ---------------------------------------------------------------------

#: Free parameters, in the fixed order the optimiser sweeps them.
#: Order is part of the determinism contract: changing it changes the
#: optimiser's path and therefore the digest.
PARAMETER_ORDER = ("yaw_deg", "pitch_deg", "roll_deg",
                   "subject_scale", "centre_u", "centre_v")

#: Initial search bracket per parameter, halved each sweep.
#: `subject_scale`'s entry is MULTIPLICATIVE (a factor of 1 + span
#: either way); every other entry is additive in its own unit.
_BRACKET = {
    "yaw_deg": 90.0, "pitch_deg": 60.0, "roll_deg": 45.0,
    "subject_scale": 4.0, "centre_u": 0.5, "centre_v": 0.5,
}

_SWEEPS = 24
_GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0
_LINE_STEPS = 32


def basis(yaw_deg: float, pitch_deg: float, roll_deg: float):
    """Orthonormal (right, up, forward) for a yaw/pitch/roll view.

    yaw rotates about world +z (up); pitch tilts the view above the
    horizon; roll spins about the view axis. `forward` points FROM the
    camera TOWARD the subject, so a point's depth is `dot(d, forward)`.
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)
    forward = np.array([
        -math.sin(yaw) * math.cos(pitch),
        math.cos(yaw) * math.cos(pitch),
        -math.sin(pitch),
    ])
    norm = np.linalg.norm(forward)
    if norm < 1e-12:
        raise CameraError("degenerate view direction")
    forward = forward / norm
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(forward, world_up))) > 0.9999:
        world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    if roll:
        cos_r, sin_r = math.cos(roll), math.sin(roll)
        right, up = (cos_r * right + sin_r * up,
                     -sin_r * right + cos_r * up)
    return right, up, forward


def camera(view_role, *, yaw_deg: float, pitch_deg: float,
           roll_deg: float = 0.0, subject_scale: float,
           centre_u: float = 0.5, centre_v: float = 0.5,
           target=(0.0, 0.0, 0.0), projection: str = "orthographic",
           lens_mm: float | None = None,
           crop: tuple | None = None, **extra) -> dict:
    """Build a camera record.

    `subject_scale` is in NORMALISED image units per world metre — the
    fraction of the frame one metre covers — so a camera stays valid
    when the same view is rendered at a different resolution. That
    matters because the fast loop renders small and the heavy gate
    renders large, and a camera that only worked at one size would
    silently mis-measure at the other.

    `centre_u`/`centre_v` are the subject's position in the frame, also
    normalised, with v measured DOWNWARD like image rows.
    """
    if projection not in ("orthographic", "perspective"):
        raise CameraError(
            f"unknown projection {projection!r}; use 'orthographic' "
            f"or 'perspective'")
    if projection == "perspective" and not lens_mm:
        raise CameraError(
            "a perspective camera needs a lens; orthographic is the "
            "honest default for flat concept art, and perspective "
            "must be justified by evidence of foreshortening")
    if not subject_scale or not math.isfinite(subject_scale) \
            or subject_scale <= 0.0:
        raise CameraError(
            f"subject_scale must be a positive finite number, got "
            f"{subject_scale!r}")
    record = {
        "schema_version": CAMERA_VERSION,
        "view_role": ViewRole(view_role).value,
        "projection": projection,
        "yaw_deg": float(yaw_deg),
        "pitch_deg": float(pitch_deg),
        "roll_deg": float(roll_deg),
        "subject_scale": float(subject_scale),
        "centre_u": float(centre_u),
        "centre_v": float(centre_v),
        "target": [float(c) for c in target],
        "lens_mm": float(lens_mm) if lens_mm else None,
        "crop": list(crop) if crop else None,
    }
    record.update(extra)
    return record


def project(cam: dict, points) -> np.ndarray:
    """World points to NORMALISED image coordinates (u right, v down).

    Multiply by the raster size to get pixels. Orthographic ignores
    depth by definition; perspective divides by it and refuses points
    behind the camera rather than folding them back into frame.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3:
        raise CameraError(
            f"expected (N, 3) world points, got {array.shape}")
    right, up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                               cam["roll_deg"])
    delta = array - np.asarray(cam["target"], dtype=np.float64)
    x = delta @ right
    y = delta @ up
    if cam["projection"] == "perspective":
        depth = delta @ forward
        distance = cam.get("distance_m")
        if not distance:
            raise CameraError(
                "a perspective camera needs distance_m to project")
        denominator = distance + depth
        if np.any(denominator <= 1e-6):
            raise CameraError(
                "a point sits at or behind the perspective camera; "
                "the view is not physically realisable")
        x = x * distance / denominator
        y = y * distance / denominator
    scale = cam["subject_scale"]
    return np.stack([cam["centre_u"] + scale * x,
                     cam["centre_v"] - scale * y], axis=1)


# ---------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------


def correspondence(name: str, world, image) -> dict:
    """One landmark seen in both spaces. `image` is normalised."""
    return {"name": name,
            "world": [float(c) for c in world],
            "image": [float(c) for c in image]}


def _check_evidence(evidence) -> tuple:
    if not evidence:
        raise CameraError("no correspondences supplied")
    names = [e["name"] for e in evidence]
    if len(set(names)) != len(names):
        raise CameraError(
            "duplicate correspondence names; each landmark must "
            "appear once")
    order = sorted(range(len(evidence)), key=lambda i: names[i])
    world = np.array([evidence[i]["world"] for i in order],
                     dtype=np.float64)
    image = np.array([evidence[i]["image"] for i in order],
                     dtype=np.float64)
    if len(world) < MIN_CORRESPONDENCES:
        raise CameraError(
            f"{len(world)} correspondences is below the minimum "
            f"{MIN_CORRESPONDENCES}; AF-RC1 does not fit a camera to "
            f"evidence that cannot constrain it")
    spread = float(np.ptp(image, axis=0).max())
    if spread < EXPERIMENTAL_PARAMETERS[
            "degenerate_spread_norm"]["value"]:
        raise CameraError(
            f"the landmarks span only {spread:.4f} of the frame; they "
            f"are effectively coincident and cannot fix a camera")
    # collinear world points leave the roll and one rotation free
    centred = world - world.mean(axis=0)
    singular = np.linalg.svd(centred, compute_uv=False)
    if singular[1] < 1e-6 * max(singular[0], 1e-12):
        raise CameraError(
            "the world landmarks are collinear; a camera fitted to "
            "them would be underdetermined in rotation")
    return world, image, [names[i] for i in order]


# ---------------------------------------------------------------------
# The optimiser — deterministic by construction
# ---------------------------------------------------------------------


def _residual(params: dict, cam_template: dict, world, image) -> float:
    trial = dict(cam_template)
    trial.update(params)
    if trial["subject_scale"] <= 1e-9:
        return float("inf")
    try:
        projected = project(trial, world)
    except CameraError:
        return float("inf")
    return float(np.sqrt(((projected - image) ** 2).sum(axis=1).mean()))


def _line_search(params: dict, key: str, low: float, high: float,
                 cam_template, world, image) -> float:
    """Golden-section search on one parameter, fixed step count.

    A fixed number of steps rather than a convergence test: a
    tolerance-driven loop would run a different number of iterations
    on different inputs and the result would stop being reproducible
    at the last bit.
    """
    a, b = low, high
    c = b - _GOLDEN * (b - a)
    d = a + _GOLDEN * (b - a)
    fc = _residual({**params, key: c}, cam_template, world, image)
    fd = _residual({**params, key: d}, cam_template, world, image)
    for _ in range(_LINE_STEPS):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = _residual({**params, key: c}, cam_template, world,
                           image)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = _residual({**params, key: d}, cam_template, world,
                           image)
    return (a + b) / 2.0


#: Deterministic multi-start grid over yaw, in degrees, relative to
#: the seed. Yaw is the only parameter that wraps, and it is the one a
#: caller is most likely to seed badly.
_YAW_STARTS = (0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0)


def _descend(params: dict, template, world, image) -> dict:
    """One cyclic coordinate-descent run from a given start."""
    params = dict(params)
    bracket = dict(_BRACKET)
    for _sweep in range(_SWEEPS):
        for key in PARAMETER_ORDER:
            span = bracket[key]
            if key == "subject_scale":
                # scale is MULTIPLICATIVE. An additive bracket cannot
                # reach 1.7 from a seed of 0.4 no matter how many
                # sweeps run, and the fit would converge confidently
                # to a wrong camera.
                low = max(params[key] / (1.0 + span), 1e-6)
                high = params[key] * (1.0 + span)
            else:
                low, high = params[key] - span, params[key] + span
            params[key] = _line_search(params, key, low, high,
                                       template, world, image)
            bracket[key] = span * 0.5
    return params


def calibrate_view(view_role, evidence, *, seed_camera: dict | None = None,
                   target=None, projection: str = "orthographic"
                   ) -> dict:
    """Fit ONE view's camera to landmark correspondences.

    Returns a camera record carrying its residual, a per-parameter
    uncertainty and a confidence. Raises `CameraError` when the
    evidence cannot constrain a camera — never returns a guess.
    """
    world, image, names = _check_evidence(evidence)
    if target is None:
        target = world.mean(axis=0)

    template = camera(view_role, yaw_deg=0.0, pitch_deg=0.0,
                      subject_scale=1.0, target=target,
                      projection=projection,
                      lens_mm=(seed_camera or {}).get("lens_mm"))
    if projection == "perspective":
        template["distance_m"] = (seed_camera or {}).get(
            "distance_m", 1.0)

    extent = float(np.ptp(world, axis=0).max()) or 1.0
    base = {
        "yaw_deg": float((seed_camera or {}).get("yaw_deg", 0.0)),
        "pitch_deg": float((seed_camera or {}).get("pitch_deg", 0.0)),
        "roll_deg": float((seed_camera or {}).get("roll_deg", 0.0)),
        "subject_scale": float((seed_camera or {}).get(
            "subject_scale", float(np.ptp(image, axis=0).max())
            / extent)),
        "centre_u": float((seed_camera or {}).get(
            "centre_u", float(image[:, 0].mean()))),
        "centre_v": float((seed_camera or {}).get(
            "centre_v", float(image[:, 1].mean()))),
    }

    # Coordinate descent is a LOCAL optimiser: with the yaw bracket
    # halving every sweep it cannot walk more than ~90 degrees, so a
    # badly wrong seed would converge confidently to the wrong pose and
    # report it as a real camera. A fixed grid of starting yaws makes
    # the search global over the one parameter that wraps, while
    # staying fully deterministic — the grid is constant, the best
    # start is chosen by residual, and ties break on the start index.
    # The seeded start runs first and, when it already lands a clean
    # fit, the grid is skipped: the common case (a sane seed, or the
    # default seed derived from the evidence itself) stays one descent,
    # and the eight-start sweep is only paid when it is needed.
    params = _descend(base, template, world, image)
    residual = _residual(params, template, world, image)
    good_enough = EXPERIMENTAL_PARAMETERS[
        "max_acceptable_residual_norm"]["value"] * 0.01
    if residual > good_enough:
        for start_yaw in _YAW_STARTS:
            if start_yaw == 0.0:
                continue                     # already run, as `base`
            trial = dict(base)
            trial["yaw_deg"] = base["yaw_deg"] + start_yaw
            trial = _descend(trial, template, world, image)
            score = _residual(trial, template, world, image)
            if score < residual:
                params, residual = trial, score
    if not math.isfinite(residual):
        raise CameraError(
            "the fit did not converge to a realisable camera")

    fitted = dict(template)
    fitted.update(params)
    projected = project(fitted, world)
    per_landmark = np.sqrt(((projected - image) ** 2).sum(axis=1))

    fitted.update({
        "algorithm": algorithm("calibrate_view", "1.0.0", {
            "sweeps": _SWEEPS,
            "line_steps": _LINE_STEPS,
            "parameter_order": list(PARAMETER_ORDER),
            "projection": projection,
        }),
        "correspondences": len(world),
        "landmark_names": names,
        "residual": {
            "rms_norm": residual,
            "max_norm": float(per_landmark.max()),
            "per_landmark": {name: float(value) for name, value
                             in zip(names, per_landmark)},
            "worst": names[int(np.argmax(per_landmark))],
        },
        "uncertainty": _uncertainty(params, template, world, image,
                                    residual),
        "confidence": Confidence.MEASURED.value,
        "independently_calibrated": True,
        "note": "fitted to this view alone; no multi-view consistency "
                "was imposed",
    })
    limit = EXPERIMENTAL_PARAMETERS[
        "max_acceptable_residual_norm"]["value"]
    if residual > limit:
        fitted["confidence"] = Confidence.ESTIMATED.value
        fitted["note"] = (
            f"residual {residual:.4f} exceeds the EXPERIMENTAL limit "
            f"{limit}; the evidence and the camera model may not "
            f"describe this view")
    fitted["digest"] = camera_digest(fitted)
    return fitted


def _uncertainty(params, template, world, image, residual) -> dict:
    """How far each parameter can move before the residual doubles.

    A curvature probe, not a covariance: it says "yaw is pinned to a
    degree, roll is barely constrained at all", which is what a report
    needs in order not to over-trust a loose axis.
    """
    out = {}
    doubled = max(residual * 2.0, 1e-9)
    for key in PARAMETER_ORDER:
        step = _BRACKET[key] / 64.0
        moved = None
        for multiple in range(1, 65):
            trial = dict(params)
            trial[key] = params[key] + step * multiple
            if _residual(trial, template, world, image) > doubled:
                moved = step * multiple
                break
        out[key] = moved if moved is not None else None
    return out


# ---------------------------------------------------------------------
# Freezing and consuming
# ---------------------------------------------------------------------


def camera_digest(cam: dict) -> str:
    return digest({k: v for k, v in cam.items() if k != "digest"})


def render_params(cam: dict) -> dict:
    """What a Blender driver needs to reproduce this view.

    Matches the shape the project's existing drivers already use
    (`qa_lb2r2_baseline.py`): a direction to orbit along, a distance, a
    lens, and the target to look at.
    """
    _right, _up, forward = basis(cam["yaw_deg"], cam["pitch_deg"],
                                 cam["roll_deg"])
    # the camera sits opposite the direction it looks
    direction = (-forward).tolist()
    return {
        "camera_digest": cam.get("digest") or camera_digest(cam),
        "view_role": cam["view_role"],
        "direction": direction,
        "target": list(cam["target"]),
        "projection": cam["projection"],
        "lens_mm": cam.get("lens_mm"),
        "distance_m": cam.get("distance_m"),
        "orthographic_scale": (None if cam["projection"] == "perspective"
                               else 1.0 / cam["subject_scale"]),
        "roll_deg": cam["roll_deg"],
        "framing": {"centre_u": cam["centre_u"],
                    "centre_v": cam["centre_v"],
                    "crop": cam.get("crop")},
    }


def cross_view_consistency(cameras: dict) -> dict:
    """Report — never resolve — disagreement between fitted views.

    If the same subject is drawn at different scales in different
    views, that is a property of the reference art, not an error to be
    averaged away. A caller decides whether the spread is tolerable;
    an intolerable one is `StopReason.REFERENCE_CONFLICT`.
    """
    usable = {name: cam for name, cam in sorted(cameras.items())
              if cam.get("confidence") in (Confidence.MEASURED.value,
                                           Confidence.ESTIMATED.value)}
    if len(usable) < 2:
        return {"comparable_views": len(usable),
                "note": "fewer than two calibrated views; there is "
                        "nothing to compare"}
    scales = np.array([cam["subject_scale"] for cam in usable.values()])
    pitches = np.array([cam["pitch_deg"] for cam in usable.values()])
    rolls = np.array([cam["roll_deg"] for cam in usable.values()])
    spread = float(np.ptp(scales) / max(float(scales.mean()), 1e-12))
    return {
        "algorithm": algorithm("cross_view_consistency", "1.0.0", {}),
        "views": sorted(usable),
        "subject_scale_relative_spread": spread,
        "pitch_spread_deg": float(np.ptp(pitches)),
        "roll_spread_deg": float(np.ptp(rolls)),
        "residuals": {name: cam["residual"]["rms_norm"]
                      for name, cam in usable.items()},
        "resolution": "REPORTED, NOT RESOLVED. Reference art may be "
                      "internally perspective-inconsistent; forcing "
                      "one rig onto it would spread a single view's "
                      "error across all of them. An intolerable "
                      "spread is StopReason.REFERENCE_CONFLICT.",
    }
