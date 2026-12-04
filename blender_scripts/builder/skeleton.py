"""vrchat-humanoid-basic: the canonical M0 skeleton and body layout.

Pure math, no bpy — this module is the single source of truth for bone
names, parenting, proportions, and part-to-bone mapping. The host-side
tests import it too, so the expected values can never drift from what
the builder actually produces.

All positions are computed in armature/world space (meters), feet on
the ground plane z=0, character facing -Y. The proportion fractions
are normalized so the top of the head lands at exactly body.height_m —
proportion multipliers reshape the figure, never its total height.
"""

from __future__ import annotations

import math

# The fixed VRChat-minimum humanoid bone set (parents before children).
BONE_NAMES = [
    "Hips",
    "Spine",
    "Chest",
    "Neck",
    "Head",
    "Shoulder.L",
    "UpperArm.L",
    "LowerArm.L",
    "Hand.L",
    "Shoulder.R",
    "UpperArm.R",
    "LowerArm.R",
    "Hand.R",
    "UpperLeg.L",
    "LowerLeg.L",
    "Foot.L",
    "UpperLeg.R",
    "LowerLeg.R",
    "Foot.R",
]

BONE_PARENTS = {
    "Hips": None,
    "Spine": "Hips",
    "Chest": "Spine",
    "Neck": "Chest",
    "Head": "Neck",
    "Shoulder.L": "Chest",
    "UpperArm.L": "Shoulder.L",
    "LowerArm.L": "UpperArm.L",
    "Hand.L": "LowerArm.L",
    "Shoulder.R": "Chest",
    "UpperArm.R": "Shoulder.R",
    "LowerArm.R": "UpperArm.R",
    "Hand.R": "LowerArm.R",
    "UpperLeg.L": "Hips",
    "LowerLeg.L": "UpperLeg.L",
    "Foot.L": "LowerLeg.L",
    "UpperLeg.R": "Hips",
    "LowerLeg.R": "UpperLeg.R",
    "Foot.R": "LowerLeg.R",
}

# Which body-part material covers which bones' segment meshes.
PART_BONES = {
    "head": ["Head"],
    "torso": ["Hips", "Spine", "Chest", "Neck"],
    "arms": ["Shoulder.L", "Shoulder.R", "UpperArm.L", "UpperArm.R", "LowerArm.L", "LowerArm.R"],
    "hands": ["Hand.L", "Hand.R"],
    "legs": ["UpperLeg.L", "UpperLeg.R", "LowerLeg.L", "LowerLeg.R"],
    "feet": ["Foot.L", "Foot.R"],
}

WEIGHTING_MODE = "rigid-per-segment"

BUILD_THICKNESS = {"slim": 0.75, "average": 1.0, "broad": 1.3}

# Cross-section half-extents per bone segment, as fractions of the
# global scale; (width, depth). Scaled further by build/head/width
# multipliers in compute_layout.
_HALF_EXTENTS = {
    "Hips": (0.10, 0.06),
    "Spine": (0.09, 0.055),
    "Chest": (0.11, 0.06),
    "Neck": (0.03, 0.03),
    "Head": (0.075, 0.075),
    "Shoulder": (0.025, 0.025),
    "UpperArm": (0.035, 0.035),
    "LowerArm": (0.03, 0.03),
    "Hand": (0.03, 0.02),
    "UpperLeg": (0.05, 0.05),
    "LowerLeg": (0.04, 0.04),
    "Foot": (0.04, 0.03),
}

# Arms hang in a 45-degree A-pose so extreme-but-valid proportions can
# never push hands below the ground plane.
_ARM_DIR = (math.sqrt(0.5), 0.0, -math.sqrt(0.5))


def compute_layout(body: dict) -> dict:
    """Deterministic bone layout + mesh sizing from spec body proportions."""
    height = body["height_m"]
    head_scale = body["head_scale"]
    shoulder_width = body["shoulder_width"]
    hip_width = body["hip_width"]
    arm = body["arm_length"]
    leg = body["leg_length"]
    build_factor = BUILD_THICKNESS[body["build"]]

    raw_total = 0.04 + 0.52 * leg + 0.26 + 0.04 + 0.14 * head_scale
    s = height / raw_total

    z_ankle = s * 0.04
    z_knee = z_ankle + s * 0.26 * leg
    z_hip = z_knee + s * 0.26 * leg
    z_spine = z_hip + s * 0.06
    z_chest = z_spine + s * 0.10
    z_neck = z_chest + s * 0.10
    z_head = z_neck + s * 0.04
    z_top = z_head + s * 0.14 * head_scale

    hip_x = s * 0.07 * hip_width
    shoulder_x = s * 0.16 * shoulder_width

    def arm_point(start, length, side):
        return (
            start[0] + side * _ARM_DIR[0] * length,
            start[1] + _ARM_DIR[1] * length,
            start[2] + _ARM_DIR[2] * length,
        )

    bones: dict[str, dict] = {
        "Hips": {"head": (0.0, 0.0, z_hip), "tail": (0.0, 0.0, z_spine)},
        "Spine": {"head": (0.0, 0.0, z_spine), "tail": (0.0, 0.0, z_chest)},
        "Chest": {"head": (0.0, 0.0, z_chest), "tail": (0.0, 0.0, z_neck)},
        "Neck": {"head": (0.0, 0.0, z_neck), "tail": (0.0, 0.0, z_head)},
        "Head": {"head": (0.0, 0.0, z_head), "tail": (0.0, 0.0, z_top)},
    }
    for side, suffix in ((1.0, ".L"), (-1.0, ".R")):
        sh_head = (side * s * 0.02, 0.0, z_neck)
        sh_tail = (side * shoulder_x, 0.0, z_neck)
        elbow = arm_point(sh_tail, s * 0.24 * arm, side)
        wrist = arm_point(elbow, s * 0.22 * arm, side)
        hand_tip = arm_point(wrist, s * 0.08 * arm, side)
        bones["Shoulder" + suffix] = {"head": sh_head, "tail": sh_tail}
        bones["UpperArm" + suffix] = {"head": sh_tail, "tail": elbow}
        bones["LowerArm" + suffix] = {"head": elbow, "tail": wrist}
        bones["Hand" + suffix] = {"head": wrist, "tail": hand_tip}
        hx = side * hip_x
        bones["UpperLeg" + suffix] = {"head": (hx, 0.0, z_hip), "tail": (hx, 0.0, z_knee)}
        bones["LowerLeg" + suffix] = {"head": (hx, 0.0, z_knee), "tail": (hx, 0.0, z_ankle)}
        bones["Foot" + suffix] = {"head": (hx, 0.0, z_ankle), "tail": (hx, -s * 0.12, s * 0.01)}
    for name, info in bones.items():
        info["parent"] = BONE_PARENTS[name]

    half_extents: dict[str, tuple[float, float]] = {}
    for name in BONE_NAMES:
        base = name.split(".")[0]
        w, d = _HALF_EXTENTS[base]
        if name == "Head":
            factor = head_scale
        else:
            factor = build_factor
            if name == "Chest":
                w *= shoulder_width
            if name == "Hips":
                w *= hip_width
        half_extents[name] = (s * w * factor, s * d * factor)

    return {
        "s": s,
        "bones": bones,
        "half_extents": half_extents,
        "z": {"top": z_top, "head": z_head, "neck": z_neck, "hip": z_hip},
        "head_half_width": half_extents["Head"][0],
        "hips_half_depth": half_extents["Hips"][1],
        "build_factor": build_factor,
    }
