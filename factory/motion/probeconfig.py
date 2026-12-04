"""Validate explicit, bilateral batches for the evaluated hand probe."""
from __future__ import annotations

import copy
import math
import re

BATCH_SCHEMA = "af-posed-hand-batch/1"
SIDES = ("Left", "Right")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
_POSE_ANGLES = ("cmc_deg", "mcp_deg", "ip_deg")
_POSE_AXES = ("cmc_axis_palm", "mcp_axis_palm", "ip_axis_palm")

# Operational bounds, not anatomy thresholds.  129 is the trajectory
# contract's own stable default; a larger evaluated batch must be split
# into another immutable, separately attested run.
MAX_FRACTIONS_PER_CANDIDATE = 129
MAX_CANDIDATES_PER_SIDE = 16


def _number(value, where):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{where} must be a finite number")
    return number


def _axis(value, where):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{where} must have three components")
    axis = [_number(component, where) for component in value]
    if math.sqrt(sum(component * component for component in axis)) <= 0.0:
        raise ValueError(f"{where} must be non-zero")
    return axis


def _pose(value, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be an explicit pose object")
    pose = copy.deepcopy(value)
    for key in _POSE_AXES:
        pose[key] = _axis(pose.get(key), f"{where}.{key}")
    for key in _POSE_ANGLES:
        pose[key] = _number(pose.get(key), f"{where}.{key}")
    return pose


def _finger_table(value):
    if not isinstance(value, dict):
        raise ValueError("finger_table is required")
    table = copy.deepcopy(value)
    table["axis_palm"] = _axis(table.get("axis_palm"),
                               "finger_table.axis_palm")
    for key in ("sign", "Proximal", "Intermediate", "Distal"):
        table[key] = _number(table.get(key), f"finger_table.{key}")
    return table


def _fractions(value, where):
    if not isinstance(value, list) or not value:
        raise ValueError(f"{where}.fractions must be a non-empty list")
    if len(value) > MAX_FRACTIONS_PER_CANDIDATE:
        raise ValueError(
            f"{where}.fractions may contain at most "
            f"{MAX_FRACTIONS_PER_CANDIDATE} samples per attested run")
    fractions = [_number(item, f"{where}.fractions") for item in value]
    if (any(item < 0.0 or item > 1.0 for item in fractions)
            or len(set(fractions)) != len(fractions)
            or fractions != sorted(fractions)):
        raise ValueError(
            f"{where}.fractions must be sorted, unique, and within [0, 1]")
    return fractions


def _batch(document):
    sides = document.get("sides")
    if not isinstance(sides, dict):
        raise ValueError("batch sides are required")
    out = {}
    for side in SIDES:
        if side not in sides:
            raise ValueError(f"batch side {side} is required; never mirror it")
        candidates = (sides[side] or {}).get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"{side}.candidates must be non-empty")
        if len(candidates) > MAX_CANDIDATES_PER_SIDE:
            raise ValueError(
                f"{side}.candidates may contain at most "
                f"{MAX_CANDIDATES_PER_SIDE} candidates per attested run")
        seen = set()
        rows = []
        for index, candidate in enumerate(candidates):
            where = f"{side}.candidates[{index}]"
            if not isinstance(candidate, dict):
                raise ValueError(f"{where} must be an object")
            identity = candidate.get("id")
            if not isinstance(identity, str) or not _ID_RE.fullmatch(identity):
                raise ValueError(f"{where}.id is invalid")
            if identity in seen:
                raise ValueError(f"duplicate candidate id {identity!r} in {side}")
            seen.add(identity)
            rows.append({
                "id": identity,
                "pose": _pose(candidate.get("pose"), f"{where}.pose"),
                "fractions": _fractions(candidate.get("fractions"), where),
            })
        out[side] = rows
    return out


def normalise(document, *, legacy_samples=None):
    """Return one internal shape for the old run and new batch runs.

    Batch mode cannot receive a sample count: every fraction is data.
    Legacy mode exists solely so the already-attested 33-sample receipt
    remains reproducible from its original config and command.
    """
    if not isinstance(document, dict):
        raise ValueError("probe config must be an object")
    table = _finger_table(document.get("finger_table"))
    if document.get("schema") == BATCH_SCHEMA:
        if legacy_samples is not None:
            raise ValueError(
                "legacy_samples cannot be supplied to an explicit batch")
        sides = _batch(document)
        mode = "batch"
    else:
        if document.get("schema") is not None:
            raise ValueError(f"unknown probe config schema {document['schema']!r}")
        if not isinstance(legacy_samples, int) or legacy_samples < 2:
            raise ValueError("legacy_samples must be an integer of at least 2")
        fractions = [i / float(legacy_samples - 1)
                     for i in range(legacy_samples)]
        sides = {}
        for side in SIDES:
            if side not in document:
                raise ValueError(f"legacy side {side} is required")
            sides[side] = [{"id": "legacy",
                            "pose": _pose(document[side], side),
                            "fractions": fractions}]
        mode = "legacy-uniform"
    return {
        "schema": BATCH_SCHEMA,
        "mode": mode,
        "finger_table": table,
        "sides": sides,
        "bilateral_independence": True,
    }
