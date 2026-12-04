"""Anatomical landmark + profile evaluation for the v2 body/skeleton.

Pure math, no bpy. This module is the single source of truth for the
vertical landmark heights and the per-figure cross-section profiles.
Both the 54-bone skeleton layout (skeleton2) and the cage vertex
placement (cage) consume the same landmark dict, so bones and mesh can
never drift apart.

Conventions (M0-compatible): meters, feet on the ground plane z=0,
character facing -Y, +X is the character's left (.L side). Proportion
multipliers reshape the figure; the final mesh is uniformly rescaled by
body_mesh so the subdivided crown lands exactly on body.height_m.
"""

from __future__ import annotations

# Overall thickness preset. Applied to limb radii and torso depths —
# widths carry their own explicit multipliers.
BUILD_THICKNESS = {"slim": 0.92, "average": 1.0, "broad": 1.12}

# Per-figure cross-section profiles: half-extents as fractions of the
# normalized scale s. (w = half-width along X, d = half-depth along Y,
# r = radius.) These tables are the owned "profile data" the visual
# checkpoint loop tunes; topology never depends on them.
FIGURE_PROFILES = {
    "feminine": {
        "shoulder_w": 0.108,
        "chest_w": 0.094, "chest_d": 0.072,
        "waist_w": 0.064, "waist_d": 0.054,
        "hip_w": 0.100, "hip_d": 0.064,
        "thigh_r": 0.048, "knee_r": 0.033, "calf_r": 0.036, "ankle_r": 0.021,
        "deltoid_r": 0.028, "upperarm_r": 0.024, "elbow_r": 0.021,
        "forearm_r": 0.021, "wrist_r": 0.015,
        "neck_r": 0.026,
        "head_w": 0.070, "head_d": 0.078,
    },
    "masculine": {
        "shoulder_w": 0.128,
        "chest_w": 0.106, "chest_d": 0.070,
        "waist_w": 0.080, "waist_d": 0.060,
        "hip_w": 0.090, "hip_d": 0.060,
        "thigh_r": 0.051, "knee_r": 0.035, "calf_r": 0.038, "ankle_r": 0.023,
        "deltoid_r": 0.033, "upperarm_r": 0.029, "elbow_r": 0.024,
        "forearm_r": 0.024, "wrist_r": 0.018,
        "neck_r": 0.031,
        "head_w": 0.072, "head_d": 0.080,
    },
    "androgynous": {
        "shoulder_w": 0.118,
        "chest_w": 0.100, "chest_d": 0.071,
        "waist_w": 0.072, "waist_d": 0.057,
        "hip_w": 0.095, "hip_d": 0.062,
        "thigh_r": 0.0495, "knee_r": 0.034, "calf_r": 0.037, "ankle_r": 0.022,
        "deltoid_r": 0.0305, "upperarm_r": 0.0265, "elbow_r": 0.0225,
        "forearm_r": 0.0225, "wrist_r": 0.0165,
        "neck_r": 0.0285,
        "head_w": 0.071, "head_d": 0.079,
    },
}

# Vertical proportion fractions (of s). raw_total == 1.0 at neutral
# multipliers, so s == height_m for leg_length == head_scale == 1.
_F_ANKLE = 0.04
_F_HALF_LEG = 0.245  # ankle->knee and knee->crotch, each, x leg_length
_F_CROTCH_HIP = 0.05
_F_HIP_WAIST = 0.07
_F_WAIST_CHEST = 0.09
_F_CHEST_UPPER = 0.05
_F_UPPER_NECKBASE = 0.04
_F_NECK = 0.035
_F_HEAD = 0.135  # x head_scale


def landmarks(body: dict) -> dict:
    """Deterministic landmark dict from spec body params."""
    height = body["height_m"]
    leg = body["leg_length"]
    arm = body["arm_length"]
    head_scale = body["head_scale"]
    build = BUILD_THICKNESS[body["build"]]
    profile = FIGURE_PROFILES[body["figure"]]

    raw_total = (
        _F_ANKLE
        + 2.0 * _F_HALF_LEG * leg
        + _F_CROTCH_HIP
        + _F_HIP_WAIST
        + _F_WAIST_CHEST
        + _F_CHEST_UPPER
        + _F_UPPER_NECKBASE
        + _F_NECK
        + _F_HEAD * head_scale
    )
    s = height / raw_total

    z_ankle = s * _F_ANKLE
    z_knee = z_ankle + s * _F_HALF_LEG * leg
    z_crotch = z_knee + s * _F_HALF_LEG * leg
    z_hip = z_crotch + s * _F_CROTCH_HIP
    z_waist = z_hip + s * _F_HIP_WAIST
    z_chest = z_waist + s * _F_WAIST_CHEST
    z_upperchest = z_chest + s * _F_CHEST_UPPER
    z_neckbase = z_upperchest + s * _F_UPPER_NECKBASE
    z_head = z_neckbase + s * _F_NECK
    z_top = z_head + s * _F_HEAD * head_scale

    shoulder_w = s * profile["shoulder_w"] * body["shoulder_width"]
    chest_w = s * profile["chest_w"] * body["chest"]
    chest_d = s * profile["chest_d"] * body["chest"] * build
    waist_w = s * profile["waist_w"] * body["waist"]
    waist_d = s * profile["waist_d"] * body["waist"] * build
    hip_w = s * profile["hip_w"] * body["hip_width"]
    hip_d = s * profile["hip_d"] * body["hip_width"] * build

    radii = {
        name: s * profile[name] * build
        for name in (
            "thigh_r", "knee_r", "calf_r", "ankle_r",
            "deltoid_r", "upperarm_r", "elbow_r", "forearm_r", "wrist_r",
            "neck_r",
        )
    }

    head_w = s * profile["head_w"] * head_scale
    head_d = s * profile["head_d"] * head_scale

    # Legs: centered so the outer thigh edge lands near the hip width.
    leg_cx = hip_w * 0.58

    # Arms (T-pose along +/-X): shoulder joint just inside the shoulder
    # half-width; segment lengths scale with arm_length.
    shoulder_joint_x = shoulder_w * 0.88
    upper_arm_len = s * 0.145 * arm
    forearm_len = s * 0.130 * arm
    hand_len = s * 0.075 * arm
    z_shoulder = z_upperchest + 0.5 * (z_neckbase - z_upperchest) + s * 0.005

    return {
        "s": s,
        "build": build,
        "z": {
            "sole": 0.0,
            "ankle": z_ankle,
            "knee": z_knee,
            "crotch": z_crotch,
            "hip": z_hip,
            "waist": z_waist,
            "chest": z_chest,
            "upperchest": z_upperchest,
            "neckbase": z_neckbase,
            "head": z_head,
            "top": z_top,
            "shoulder": z_shoulder,
        },
        "shoulder_w": shoulder_w,
        "chest_w": chest_w, "chest_d": chest_d,
        "waist_w": waist_w, "waist_d": waist_d,
        "hip_w": hip_w, "hip_d": hip_d,
        "head_w": head_w, "head_d": head_d,
        "leg_cx": leg_cx,
        "shoulder_joint_x": shoulder_joint_x,
        "upper_arm_len": upper_arm_len,
        "forearm_len": forearm_len,
        "hand_len": hand_len,
        **radii,
    }


def superellipse(u: float, v: float, w: float, d: float) -> tuple[float, float]:
    """Map the unit square [-1,1]^2 to a rounded-rectangle cross section.

    Corners land at ~0.84 of the extents, so a 4-vertex cage loop
    subdivides into a convincingly round section while a 10-vertex
    torso loop keeps gentle side flattening.
    """
    x = u * w * (1.0 - 0.3 * v * v) ** 0.5
    y = v * d * (1.0 - 0.3 * u * u) ** 0.5
    return x, y
