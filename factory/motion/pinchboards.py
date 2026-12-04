"""Pinch / grip / object_hold silhouette boards — the picture half of O5.

WHY THIS EXISTS. HAND-SPECIFICATION names a θ ∈ {30,40,50,60,70}
ablation whose fifth criterion is `silhouette_sheet_recorded`. The
measuring half (`hand.opposition` / zx-pinch-sweep) produces pinch-gap
and band facts; without a board that renders the same probes on a
FIXED camera, that criterion can only ever be asserted, never shown.
`posed_boards` lists pinch/grip as vocabulary rows but still drives
them through gesture curl (closed-digit FULL_CURL) — that is a fist
approximation, not an opposition pose, so a θ change would not be
visible as an opposition change.

MATCHED CAMERA IS THE POINT. Auto-framing a hand to its own bounds
would let a more-opposed thumb fill the same pixels as a less-opposed
one. The hand window is therefore a CONSTANT (the same 0.18 m /
0.11 m slab `c11_boards._hand_column` and `poseboards.HAND_CAMERA`
use). Numbers are duplicated here on purpose: this lane does not own
`factory.motion.poseboards`, and importing a sibling's module would
couple two exclusive path owners.

PURE ON PURPOSE. Vocabulary, curl tables, framing and sheet layout
are dicts-in / dicts-out so the unit suite proves them without
Blender. The bpy half in
`blender_scripts/authoring/motion/pinch_boards.py` consumes this
module and reuses `c11_boards` render settings rather than inventing
a third renderer.

CURL TABLES. Magnitudes match `opposition_sweep` on the sibling
`zx-pinch-sweep` lane (PINCH_* / GRIP_*). Copied, not imported —
that module is not on this branch. Lead unifies the single source on
integrate; a drift test in this suite pins the numbers so a silent
change is a failure.
"""
from __future__ import annotations

SCHEMA_VERSION = "af-pinch-vocabulary/1"
SWEEP_ID = "hand.opposition"

#: Capability probes. Not VRChat gestures (HAND-SPECIFICATION).
OPPOSITION_PROBES = ("pinch", "grip", "object_hold")

#: θ ablation band named by docs/w2/HAND-SPECIFICATION.md and shared
#: with c15_hand_opposition / factory.motion.opposition.
THETA_ABLATION_DEG = (30, 40, 50, 60, 70)

#: Fixed hand window — identical to c11_boards._hand_column /
#: poseboards.HAND_CAMERA so a 10 mm tip gap stays visible and a
#: longer thumb cannot zoom out.
HAND_ORTHO_SCALE_M = 0.18
HAND_SLAB_M = 0.11

HAND_VIEWS = {
    "dorsal": {"yaw_deg": 0.0, "pitch_deg": 85.0},
    "palmar": {"yaw_deg": 0.0, "pitch_deg": -85.0},
    "edge": {"yaw_deg": 0.0, "pitch_deg": 0.0},
}

HAND_CAMERA = {
    "type": "ORTHO",
    "ortho_scale_m": HAND_ORTHO_SCALE_M,
    "slab_m": HAND_SLAB_M,
    "fixed": True,
    "views": {name: dict(angles) for name, angles in HAND_VIEWS.items()},
}

#: Curl magnitudes for the finger / thumb side of each probe.
#: MUST stay byte-identical to opposition_sweep on zx-pinch-sweep.
PINCH_FINGER_CURL = {
    "Proximal": 35.0, "Intermediate": 45.0, "Distal": 30.0,
}
GRIP_FINGER_CURL = {
    "Proximal": 50.0, "Intermediate": 70.0, "Distal": 45.0,
}
THUMB_PINCH_CURL = {
    "Proximal": 10.0, "Intermediate": 40.0, "Distal": 35.0,
}
THUMB_GRIP_CURL = {
    "Proximal": 15.0, "Intermediate": 55.0, "Distal": 40.0,
}

PROBE_CURL_TABLES = {
    "pinch": {
        "thumb": dict(THUMB_PINCH_CURL),
        "finger": dict(PINCH_FINGER_CURL),
    },
    "grip": {
        "thumb": dict(THUMB_GRIP_CURL),
        "finger": dict(GRIP_FINGER_CURL),
    },
    "object_hold": {
        "thumb": dict(THUMB_GRIP_CURL),
        "finger": dict(GRIP_FINGER_CURL),
    },
}

#: What each probe is intended to SHOW on the board (not a score).
PROBE_VOCABULARY = {
    "pinch": {
        "id": "pinch",
        "kind": "opposition",
        "source": "hand.opposition.pinch",
        "label": "pinch",
        "intent": "thumb tip to index tip; O5 capability probe",
        "closed_fingers": ("Index",),
        "opposed_thumb": True,
    },
    "grip": {
        "id": "grip",
        "kind": "opposition",
        "source": "hand.opposition.grip",
        "label": "grip",
        "intent": "power grasp with opposed thumb; capability probe",
        "closed_fingers": ("Index", "Middle", "Little"),
        "opposed_thumb": True,
    },
    "object_hold": {
        "id": "object_hold",
        "kind": "opposition",
        "source": "hand.opposition.object_hold",
        "label": "object hold",
        "intent": "signed enclosure about a held axis; capability probe",
        "closed_fingers": ("Index", "Middle", "Little"),
        "opposed_thumb": True,
    },
}


def resolve_probe(name: str) -> dict:
    """Return one probe vocabulary entry. Unknown names are hard errors."""
    try:
        entry = PROBE_VOCABULARY[name]
    except KeyError:
        raise KeyError(
            f"unknown pinch-board probe {name!r}; known: "
            f"{list(PROBE_VOCABULARY)}") from None
    out = dict(entry)
    out["curl"] = {
        "thumb": dict(PROBE_CURL_TABLES[name]["thumb"]),
        "finger": dict(PROBE_CURL_TABLES[name]["finger"]),
    }
    return out


def probe_curl_table(probe: str) -> tuple[dict, dict]:
    """(thumb_curl, finger_curl) magnitude tables for one probe."""
    try:
        tables = PROBE_CURL_TABLES[probe]
    except KeyError:
        raise KeyError(
            f"no curl table for probe {probe!r}; known: "
            f"{list(PROBE_CURL_TABLES)}") from None
    return dict(tables["thumb"]), dict(tables["finger"])


def camera_for_hand(view: str = "dorsal", extent=None) -> dict:
    """The hand camera. `extent` is accepted and IGNORED."""
    del extent  # framing must not depend on candidate / θ size
    if view not in HAND_VIEWS:
        raise KeyError(f"unknown hand view {view!r}")
    angles = HAND_VIEWS[view]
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
    """True iff two cameras share the fixed hand window."""
    keys = ("type", "ortho_scale_m", "slab_m", "fixed")
    return all(camera_a.get(k) == camera_b.get(k) for k in keys)


def camera_report() -> dict:
    return {
        "hand": dict(HAND_CAMERA),
        "why": (
            "ortho_scale_m and slab_m are constants shared by every "
            "θ column and every probe. Framing each column to its own "
            "mesh bounds would rescale a more-opposed thumb back to "
            "the size of a less-opposed one and hide the exact change "
            "the silhouette sheet exists to show. Numbers match "
            "c11_boards._hand_column / poseboards.HAND_CAMERA by "
            "design, not by import — this lane does not own poseboards."
        ),
    }


def theta_column_tag(theta_deg: float) -> str:
    """Stable column id for one ablation angle."""
    value = float(theta_deg)
    if value == int(value):
        return f"theta_{int(value)}"
    return f"theta_{value:g}"


def ablation_columns(thetas_deg=THETA_ABLATION_DEG) -> tuple:
    """Column tags for the θ ablation silhouette sheet."""
    return tuple(theta_column_tag(t) for t in thetas_deg)


def sheet_layout(rows, columns, view: str) -> dict:
    """Contact-sheet geometry: probe rows × θ (or candidate) columns."""
    rows = list(rows)
    columns = list(columns)
    cells = [{"column": column, "row": row}
             for row in rows for column in columns]
    return {
        "rows": rows,
        "columns": columns,
        "view": view,
        "tile_count": len(cells),
        "cells": cells,
    }


def silhouette_sheet_plan(thetas_deg=THETA_ABLATION_DEG,
                          probes=OPPOSITION_PROBES,
                          views=None) -> dict:
    """The board plan the band experiment's fifth criterion records.

    Returns layout per view. Does NOT invent a pixel score — Gary
    judges the picture; the factory only records that the sheet was
    produced (`silhouette_sheet_recorded`).
    """
    views = list(views) if views is not None else list(HAND_VIEWS)
    columns = list(ablation_columns(thetas_deg))
    probes = list(probes)
    unknown = [p for p in probes if p not in PROBE_VOCABULARY]
    if unknown:
        raise KeyError(f"unknown pinch-board probe(s): {unknown}")
    sheets = {}
    for view in views:
        if view not in HAND_VIEWS:
            raise KeyError(f"unknown hand view {view!r}")
        sheets[view] = sheet_layout(probes, columns, view)
    return {
        "schema_version": SCHEMA_VERSION,
        "sweep": SWEEP_ID,
        "purpose": (
            "Silhouette contact sheets for the HAND-SPECIFICATION "
            "θ-ablation: rows are opposition probes, columns are θ, "
            "camera is fixed so opposition cannot hide in zoom."
        ),
        "thetas_deg": [float(t) for t in thetas_deg],
        "columns": columns,
        "probes": probes,
        "views": views,
        "camera": camera_report(),
        "sheets": sheets,
        "silhouette_metric": "recordedness",
        "silhouette_metric_note": (
            "The band criterion is silhouette_sheet_recorded (bool). "
            "No pixel score is computed; Gary judges the picture."
        ),
        "approves": "Nothing. These are pictures; whether opposition "
                    "looks right is Gary's judgement.",
    }


def pinch_vocabulary_document() -> dict:
    """Artifact consumed as pinch_vocabulary.json."""
    probes = [resolve_probe(name) for name in OPPOSITION_PROBES]
    return {
        "schema_version": SCHEMA_VERSION,
        "sweep": SWEEP_ID,
        "purpose": (
            "Deterministic render vocabulary for hand.opposition "
            "probes on a matched fixed hand camera, including the "
            "θ-ablation silhouette sheet plan."
        ),
        "probes": probes,
        "theta_ablation_deg": list(THETA_ABLATION_DEG),
        "camera": camera_report(),
        "ablation_columns": list(ablation_columns()),
        "silhouette_sheet": silhouette_sheet_plan(),
        "reuse": {
            "render_settings":
                "blender_scripts/authoring/lb_correct/c11_boards.py",
            "curl_tables_synced_with":
                "blender_scripts/authoring/motion/opposition_sweep.py",
            "pure_vocabulary": "factory/motion/pinchboards.py",
            "bpy_half":
                "blender_scripts/authoring/motion/pinch_boards.py",
        },
        "approves": "Nothing. These are pictures and a vocabulary; "
                    "whether a silhouette is right is Gary's judgement.",
    }
