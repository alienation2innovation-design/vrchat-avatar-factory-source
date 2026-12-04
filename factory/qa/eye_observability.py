"""Observability gate for iris / pupil centres, frozen-parameter handling, and PROVISIONAL eyeball-pivot constraints.

A short visible arc of an occluded painted iris or pupil does not determine an ellipse centre: a centre / radius trade-off
leaves a nearly free direction.  This module judges, from PREDECLARED frozen thresholds (see
`contracts/eye/relay-eye-topology-frozen-v2.json`, with an independent basis per number), whether a centre is observable, and returns
a status instead of an authoritative number:

    MEASURED    every observability and stability criterion passes (the centre is emitted)
    UNMEASURED  fitted, but coverage / conditioning / residual / bootstrap / estimator stability fails (NO centre is emitted)
    REFUSED     the fit failed, had too few points, was non-finite, or fell outside the plausible semi-axis range

Priors never constrain the fits; the plausible range is a validity check only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

STATUSES = ("MEASURED", "UNMEASURED", "REFUSED")


class FrozenParametersChanged(RuntimeError):
    pass


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_frozen(path):
    """(parameters dict, sha256).  The run records the hash and re-verifies it at the end (`verify_unchanged`)."""
    return json.loads(Path(path).read_text("utf-8")), sha256_file(path)


def verify_unchanged(path, sha_at_start, rules_applied, live_rules):
    """Refuse when the frozen file or the live parameter values differ from what the run started with."""
    now = sha256_file(path)
    if now != sha_at_start:
        raise FrozenParametersChanged("frozen parameters file changed during the run: %s -> %s" % (sha_at_start, now))
    for k, v in rules_applied.items():
        live = live_rules[k]
        if (list(live) if isinstance(live, tuple) else live) != (list(v) if isinstance(v, (list, tuple)) else v):
            raise FrozenParametersChanged("live rule %r = %r differs from the frozen %r" % (k, live, v))


# ---------------------------------------------------------------- the gate

def judge_fit(m, params, part):
    """Status of ONE fit's own observability.  `m`: dict with points, coverage, max_gap_deg, centre_sigma_mm, radius_sigma_mm,
    rms_residual_mm, singular_ratio, bootstrap_centre_std_mm, semi_axes_mm, finite."""
    if m is None:
        return "REFUSED", ["no fit"]
    lo, hi = params["plausible_semi_axis_mm"][part]
    reasons = []
    if m["points"] < params["min_points"]:
        return "REFUSED", ["only %d boundary points (< %d)" % (m["points"], params["min_points"])]
    if not m["finite"]:
        return "REFUSED", ["non-finite fit"]
    if not (lo <= m["semi_axes_mm"][1] and m["semi_axes_mm"][0] <= hi):
        return "REFUSED", ["semi-axes %.1f x %.1f mm outside the plausible range [%.1f, %.1f] mm" % (m["semi_axes_mm"][0], m["semi_axes_mm"][1], lo, hi)]
    if m["coverage_fraction"] < params["min_angular_coverage_fraction"]:
        reasons.append("visible arc covers %.0f %% of the perimeter (< %.0f %%)" % (100 * m["coverage_fraction"], 100 * params["min_angular_coverage_fraction"]))
    if m["max_gap_deg"] > params["max_angular_gap_deg"]:
        reasons.append("largest angular gap %.0f deg (> %.0f)" % (m["max_gap_deg"], params["max_angular_gap_deg"]))
    if m["centre_sigma_mm"] > params["max_centre_sigma_mm"]:
        reasons.append("centre sigma %.2f mm (> %.2f)" % (m["centre_sigma_mm"], params["max_centre_sigma_mm"]))
    if m["radius_sigma_mm"] > params["max_radius_sigma_mm"]:
        reasons.append("radius sigma %.2f mm (> %.2f)" % (m["radius_sigma_mm"], params["max_radius_sigma_mm"]))
    if m["singular_ratio"] < params["min_jacobian_singular_ratio"]:
        reasons.append("ill-conditioned fit (singular ratio %.1e < %.0e)" % (m["singular_ratio"], params["min_jacobian_singular_ratio"]))
    if m["rms_residual_mm"] > params["max_rms_residual_mm"]:
        reasons.append("rms residual %.2f mm (> %.2f)" % (m["rms_residual_mm"], params["max_rms_residual_mm"]))
    if m["bootstrap_centre_std_mm"] > params["max_bootstrap_centre_std_mm"]:
        reasons.append("bootstrap centre spread %.2f mm (> %.2f)" % (m["bootstrap_centre_std_mm"], params["max_bootstrap_centre_std_mm"]))
    return ("UNMEASURED" if reasons else "MEASURED"), reasons


def judge_centre(gen, ver, direct, params, part):
    """Combine two independent fits (generator points, verifier points) and an independent direct estimator.

    gen / ver: per-fit metrics (see judge_fit) incl. centre_local_mm and mean_radius_mm; direct: centre of the cv2 direct fit on the
    generator points.  Returns dict(status, reasons, centre_local_mm|None, ...)."""
    sg, rg = judge_fit(gen, params, part)
    sv, rv = judge_fit(ver, params, part)
    out = dict(part=part, generator_fit=dict(status=sg, reasons=rg, **_pub(gen)), verifier_fit=dict(status=sv, reasons=rv, **_pub(ver)))
    reasons = ["generator fit: " + r for r in rg] + ["verifier fit: " + r for r in rv]
    status = "MEASURED"
    if "REFUSED" in (sg, sv):
        status = "REFUSED"
    elif "UNMEASURED" in (sg, sv):
        status = "UNMEASURED"
    diffs = {}
    if gen is not None and ver is not None and gen["finite"] and ver["finite"]:
        d = math.hypot(gen["centre_local_mm"][0] - ver["centre_local_mm"][0], gen["centre_local_mm"][1] - ver["centre_local_mm"][1])
        diffs["generator_vs_verifier_mm"] = d
        frac = d / max(0.5 * (gen["mean_radius_mm"] + ver["mean_radius_mm"]), 1e-9)
        diffs["generator_vs_verifier_fraction_of_radius"] = frac
        key = "max_estimator_centre_difference_%s_fraction_of_radius" % part
        if d > params["max_estimator_centre_difference_mm"]:
            reasons.append("estimators disagree on the centre by %.2f mm (> %.2f)" % (d, params["max_estimator_centre_difference_mm"]))
        if frac > params[key]:
            reasons.append("estimators disagree by %.1f %% of the radius (> %.0f %%)" % (100 * frac, 100 * params[key]))
    if direct is not None and gen is not None and gen["finite"]:
        dd = math.hypot(gen["centre_local_mm"][0] - direct[0], gen["centre_local_mm"][1] - direct[1])
        diffs["geometric_vs_direct_mm"] = dd
        if dd > params["max_estimator_centre_difference_mm"]:
            reasons.append("direct and geometric fits of the same arc differ by %.2f mm (> %.2f)" % (dd, params["max_estimator_centre_difference_mm"]))
    if status == "MEASURED" and any(r.startswith(("estimators", "direct")) for r in reasons):
        status = "UNMEASURED"
    out.update(status=status, reasons=reasons, estimator_differences=diffs)
    if status == "MEASURED":
        out["centre_local_mm"] = gen["centre_local_mm"]
        out["mean_radius_mm"] = gen["mean_radius_mm"]
        out["semi_axes_mm"] = gen["semi_axes_mm"]
        out["axis_ratio"] = gen["semi_axes_mm"][1] / gen["semi_axes_mm"][0]
        out["occluded_fraction"] = gen["occluded_fraction"]
    else:
        out["centre_local_mm"] = None            # NO number is emitted for an unobservable centre
    return out


def _pub(m):
    if m is None:
        return {}
    return {k: m[k] for k in ("points", "coverage_fraction", "max_gap_deg", "centre_sigma_mm", "radius_sigma_mm", "singular_ratio", "rms_residual_mm",
                              "bootstrap_centre_std_mm", "semi_axes_mm", "occluded_fraction") if k in m}


def check_centres_required(results):
    """REQUIRED-gate view: a MEASURED centre is valid by construction; UNMEASURED / REFUSED never fail the run (they block pivot authoring)."""
    problems = []
    for part, r in results.items():
        if r["status"] == "MEASURED" and r.get("centre_local_mm") is None:
            problems.append("%s centre is MEASURED but no centre was emitted" % part)
        if r["status"] != "MEASURED" and r.get("centre_local_mm") is not None:
            problems.append("%s centre is %s but a number was emitted" % (part, r["status"]))
    return problems


def blocks_pivot_authoring(results_by_eye):
    """Eyeball-pivot AUTHORING is blocked unless every centre of both eyes is MEASURED (mapping is never blocked)."""
    blockers = []
    for side, res in results_by_eye.items():
        for part, r in res.items():
            if r["status"] != "MEASURED":
                blockers.append("%s %s centre %s: %s" % (side, part, r["status"], "; ".join(r["reasons"][:2])))
    return blockers


# ------------------------------------------------------- provisional pivot

def provisional_constraints(side, aperture_centroid, aperture_normal, bilateral_residual_mm, iris_result, pupil_result):
    """PROVISIONAL constraints for a future eyeball pivot.  Never an authoritative pivot."""
    return dict(
        status="PROVISIONAL", authoritative=False, side=side,
        aperture_centroid_destination_m=None if aperture_centroid is None else [float(x) for x in aperture_centroid],
        aperture_mean_normal=None if aperture_normal is None else [float(x) for x in aperture_normal],
        bilateral_placement_residual_mm=None if bilateral_residual_mm is None else float(bilateral_residual_mm),
        visible_arc_iris_centre_local_mm=iris_result["centre_local_mm"] if iris_result["status"] == "MEASURED" else None,
        visible_arc_iris_status=iris_result["status"],
        visible_arc_pupil_centre_local_mm=pupil_result["centre_local_mm"] if pupil_result["status"] == "MEASURED" else None,
        visible_arc_pupil_status=pupil_result["status"],
        pivot_status="UNMEASURED",
        note="eyeball pivot to be validated against aperture geometry, bilateral placement, clean textured source views and the authored sphere / socket; "
             "never inferred solely from an occluded painted arc")
