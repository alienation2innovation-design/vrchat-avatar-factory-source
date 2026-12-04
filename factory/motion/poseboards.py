"""Posed-board vocabulary: what to render, and the camera that cannot hide it.

WHY THIS EXISTS. Wave 1 could measure arm poses
(`blender_scripts/authoring/motion/arm_sweep.py::POSES`) but could not
RENDER them: no rendering vocabulary carried those names. `c11_boards`
renders bodies/hands/eyes without an arm-pose table; `lb_rig/rigboards`
has poses from a different wave. The posed-arm comparison Gary asked
for was therefore unproducible.

MATCHED CAMERA IS THE POINT. `c11_boards._body_column` frames each
column to that column's own mesh Z extent. That was safe for Wave 1 only
because Wave 1 changed no height -- luck, not design. Wave 2 lengthens
the arm. A per-column camera would rescale each candidate until the
arms looked the same size, which is exactly the change the board exists
to show. So body and hand windows are CONSTANTS here; every candidate
and every pose shares them.

PURE ON PURPOSE. Pose resolution, framing invariance and sheet layout
are dicts-in / dicts-out so the unit suite proves them without Blender.
The bpy half in `blender_scripts/authoring/motion/posed_boards.py`
consumes this module and reuses `c11_boards` render settings plus
`arm_sweep` / `rigboards` pose application rather than inventing a
third renderer.
"""
from __future__ import annotations

from factory.motion import sweep as sweep_mod

SCHEMA_VERSION = "af-pose-vocabulary/1"

#: Fixed body window. Metres. Wide enough for a T-posed Zyvrax with the
#: lengthened arm (fingertip ~0.77m from midline) and full standing
#: height (crown 1.74138m), with margin. A CONSTANT so no candidate can
#: be silently rescaled to match another.
BODY_ORTHO_SCALE_M = 2.10
BODY_TARGET_Z_M = 0.95

#: Fixed hand window — the same numbers `c11_boards._hand_column` uses,
#: so a 10mm sliver stays visible and a longer finger cannot zoom out.
HAND_ORTHO_SCALE_M = 0.18
HAND_SLAB_M = 0.11

COMPARISON_COLUMNS = ("before", "current_wave", "final_candidate")

BODY_VIEWS = {
    "front": (0.0, 0.0),
    "three_quarter": (35.0, 0.0),
    "profile": (90.0, 0.0),
}

BODY_CAMERA = {
    "type": "ORTHO",
    "ortho_scale_m": BODY_ORTHO_SCALE_M,
    "target_m": [0.0, 0.0, BODY_TARGET_Z_M],
    "fixed": True,
}

HAND_CAMERA = {
    "type": "ORTHO",
    "ortho_scale_m": HAND_ORTHO_SCALE_M,
    "slab_m": HAND_SLAB_M,
    "fixed": True,
    "views": {
        "dorsal": {"yaw_deg": 0.0, "pitch_deg": 85.0},
        "palmar": {"yaw_deg": 0.0, "pitch_deg": -85.0},
        "edge": {"yaw_deg": 0.0, "pitch_deg": 0.0},
    },
}

#: Default digit names for gesture closed-sets in the rendering
#: vocabulary. Anatomy contracts may substitute; this is the board's
#: declared fallback so pinch/grip/fist stay named without hard-coding
#: bone rotations in the pure module.
DEFAULT_DIGITS = ("Thumb", "Index", "Middle", "Little")

#: VRChat gesture closed-sets by digit NAME for rendering. Mirrors
#: `c4_hand_pose_probe.POSES` / `sweep.GESTURE_CLOSED_POSITIONS` so the
#: board and the measuring harness close the same digits.
GESTURE_CLOSED_DIGITS = {
    "neutral": (),
    "open": (),
    "fist": DEFAULT_DIGITS,
    "point": ("Thumb", "Middle", "Little"),
    "peace": ("Thumb", "Little"),
    "gun": ("Middle", "Little"),
    "thumbs_up": ("Index", "Middle", "Little"),
    "rock_n_roll": ("Thumb", "Middle"),
}

#: Opposition probes are NOT VRChat gestures (HAND-SPECIFICATION). They
#: belong in a measuring sweep `hand.opposition` the hand lane owns;
#: the board only declares what to SHOW once that pose can be struck.
OPPOSITION_PROBES = {
    "pinch": {
        "gesture": "pinch",
        "source": "hand.opposition.pinch",
        "closed": ("Index",),
        "opposed_thumb": True,
        "intent": "thumb tip to index tip; capability probe, not a "
                  "VRChat gesture slot",
    },
    "grip": {
        "gesture": "grip",
        "source": "hand.opposition.grip",
        "closed": DEFAULT_DIGITS,
        "opposed_thumb": True,
        "intent": "power grasp with opposed thumb; capability probe, "
                  "not a VRChat gesture slot",
    },
}

#: The rendering vocabulary. Every id is a board row name; `source` is
#: the measuring-harness key when one exists, else an explicit board-
#: only id that the evidence document names as such.
POSE_VOCABULARY = {
    "tpose": {
        "kind": "arm",
        "source": "arm.tpose",
        "label": "T-pose",
        "subject": "body",
    },
    "neutral": {
        "kind": "arm",
        "source": "arm.rest",
        "label": "neutral",
        "subject": "body",
    },
    "forward_reach": {
        "kind": "arm",
        "source": "arm.forward",
        "label": "forward reach",
        "subject": "body",
    },
    "overhead_reach": {
        "kind": "arm",
        "source": "arm.overhead",
        "label": "overhead reach",
        "subject": "body",
    },
    "cross_body_reach": {
        "kind": "arm",
        "source": "arm.cross_body",
        "label": "cross-body reach",
        "subject": "body",
    },
    "lateral_reach": {
        "kind": "arm",
        "source": "arm.lateral",
        "label": "lateral reach",
        "subject": "body",
    },
    "elbow_90": {
        "kind": "arm",
        "source": "arm.elbow_90",
        "label": "elbow 90",
        "subject": "body",
    },
    "wrist_neutral": {
        "kind": "wrist",
        "source": "wrist.neutral",
        "label": "wrist neutral",
        "subject": "body",
        "moves": [],
        "note": "No wrist rotation; arm at rest. Not in arm_sweep.POSES "
                "as a named sweep — declared here so the board can name "
                "it without inventing a measuring key.",
    },
    "palm": {
        "kind": "hand_view",
        "source": "hand.rest",
        "label": "palm",
        "subject": "hand",
        "view": "palmar",
        "camera": dict(HAND_CAMERA),
        "gesture": "open",
    },
    "dorsal": {
        "kind": "hand_view",
        "source": "hand.rest",
        "label": "dorsal",
        "subject": "hand",
        "view": "dorsal",
        "camera": dict(HAND_CAMERA),
        "gesture": "open",
    },
    "open_hand": {
        "kind": "gesture",
        "source": "hand.gestures",
        "label": "open hand",
        "subject": "hand",
        "gesture": "open",
    },
    "fist": {
        "kind": "gesture",
        "source": "hand.gestures",
        "label": "fist",
        "subject": "hand",
        "gesture": "fist",
    },
    "point": {
        "kind": "gesture",
        "source": "hand.gestures",
        "label": "point",
        "subject": "hand",
        "gesture": "point",
    },
    "pinch": {
        "kind": "opposition",
        "source": OPPOSITION_PROBES["pinch"]["source"],
        "label": "pinch",
        "subject": "hand",
        "gesture": "pinch",
        "probe": dict(OPPOSITION_PROBES["pinch"]),
    },
    "grip": {
        "kind": "opposition",
        "source": OPPOSITION_PROBES["grip"]["source"],
        "label": "grip",
        "subject": "hand",
        "gesture": "grip",
        "probe": dict(OPPOSITION_PROBES["grip"]),
    },
    "thumbs_up": {
        "kind": "gesture",
        "source": "hand.gestures",
        "label": "thumbs-up",
        "subject": "hand",
        "gesture": "thumbs_up",
    },
}

BOARD_POSE_ROWS = tuple(POSE_VOCABULARY.keys())


def resolve_pose(name: str) -> dict:
    """Return one vocabulary entry. Unknown names are a hard error —
    a board that silently drops a row is how a required pose goes
    unrendered."""
    try:
        entry = POSE_VOCABULARY[name]
    except KeyError:
        raise KeyError(
            f"unknown posed-board pose {name!r}; known: "
            f"{list(POSE_VOCABULARY)}") from None
    return dict(entry, id=name)


def gesture_closed_digits(gesture: str, digits=DEFAULT_DIGITS) -> list:
    """Which digit NAMES a gesture closes for rendering.

    Prefer the named table (matches c4) when the gesture is there;
    otherwise fall through to `sweep.gesture_closed` by position so a
    five-finger contract still resolves.
    """
    digits = list(digits)
    if gesture in GESTURE_CLOSED_DIGITS:
        named = GESTURE_CLOSED_DIGITS[gesture]
        return [d for d in named if d in digits]
    return list(sweep_mod.gesture_closed(gesture, digits))


def camera_for_body(extent=None) -> dict:
    """The body camera. `extent` is accepted and IGNORED: callers that
    still think in mesh bounds must not be able to change the window.
    """
    del extent  # framing must not depend on candidate size
    return {
        "type": BODY_CAMERA["type"],
        "ortho_scale_m": BODY_CAMERA["ortho_scale_m"],
        "target_m": list(BODY_CAMERA["target_m"]),
        "fixed": True,
    }


def camera_for_hand(view: str = "dorsal") -> dict:
    if view not in HAND_CAMERA["views"]:
        raise KeyError(f"unknown hand view {view!r}")
    angles = HAND_CAMERA["views"][view]
    return {
        "type": HAND_CAMERA["type"],
        "ortho_scale_m": HAND_CAMERA["ortho_scale_m"],
        "slab_m": HAND_CAMERA["slab_m"],
        "fixed": True,
        "view": view,
        "yaw_deg": angles["yaw_deg"],
        "pitch_deg": angles["pitch_deg"],
    }


def framing_invariant(camera_a: dict, camera_b: dict) -> bool:
    """True iff two cameras share the fixed window (scale + target)."""
    keys = ("type", "ortho_scale_m", "fixed")
    if any(camera_a.get(k) != camera_b.get(k) for k in keys):
        return False
    target_a = list(camera_a.get("target_m") or ())
    target_b = list(camera_b.get("target_m") or ())
    if target_a or target_b:
        return target_a == target_b
    return True


def camera_report() -> dict:
    return {
        "body": dict(BODY_CAMERA),
        "hand": dict(HAND_CAMERA),
        "why": (
            "SPAN/TARGET (body) and ortho_scale/slab (hand) are "
            "constants shared by every column and every pose. Framing "
            "each column to its own mesh bounds — which is what "
            "c11_boards._body_column does via Z extent — would rescale "
            "a longer arm back to the size of a shorter one and hide "
            "the exact change this board exists to show."
        ),
    }


def sheet_layout(poses, columns, view: str) -> dict:
    """Contact-sheet geometry: pose rows × candidate columns."""
    poses = list(poses)
    columns = list(columns)
    cells = [{"column": column, "row": row}
             for row in poses for column in columns]
    return {
        "rows": poses,
        "columns": columns,
        "view": view,
        "tile_count": len(cells),
        "cells": cells,
    }


def pose_vocabulary_document() -> dict:
    """The artifact the Lead (and `pose_vocabulary.json`) consume."""
    poses = []
    for pose_id in BOARD_POSE_ROWS:
        entry = resolve_pose(pose_id)
        row = {
            "id": pose_id,
            "label": entry["label"],
            "kind": entry["kind"],
            "source": entry["source"],
            "subject": entry["subject"],
        }
        if "gesture" in entry:
            row["gesture"] = entry["gesture"]
            if entry["kind"] == "gesture":
                row["closed_digits"] = gesture_closed_digits(
                    entry["gesture"])
        if "view" in entry:
            row["view"] = entry["view"]
        if "moves" in entry:
            row["moves"] = list(entry["moves"])
        if "probe" in entry:
            row["probe"] = dict(entry["probe"])
        if "note" in entry:
            row["note"] = entry["note"]
        poses.append(row)
    return {
        "schema_version": SCHEMA_VERSION,
        "purpose": (
            "Deterministic render vocabulary bridging arm_sweep "
            "measuring names to posed contact sheets with a matched "
            "fixed camera."
        ),
        "poses": poses,
        "camera": camera_report(),
        "comparison_columns": list(COMPARISON_COLUMNS),
        "body_views": {name: {"yaw_deg": yaw, "pitch_deg": pitch}
                       for name, (yaw, pitch) in BODY_VIEWS.items()},
        "reuse": {
            "render_settings": "blender_scripts/authoring/lb_correct/c11_boards.py",
            "arm_pose_application":
                "blender_scripts/authoring/motion/arm_sweep.py",
            "bone_overlay":
                "blender_scripts/authoring/lb_rig/rigboards.py",
            "pure_vocabulary": "factory/motion/poseboards.py",
            "bpy_half":
                "blender_scripts/authoring/motion/posed_boards.py",
        },
        "approves": "Nothing. These are pictures and a vocabulary; "
                    "whether a silhouette is right is Gary's judgement.",
    }
