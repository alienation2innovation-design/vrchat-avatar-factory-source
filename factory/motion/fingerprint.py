"""Two fingerprints, because they answer two different questions.

Confusing them is the failure this module exists to prevent, so they
are named apart and computed apart.

MOTION FINGERPRINT -- `motion_fingerprint(...)`
    A canonical-JSON sha256 over the ARTICULATION-RELEVANT bytes of
    ONE artifact: bone paths in order, quantised rest matrices,
    bindposes, quantised per-vertex weight tuples, digit adjacency,
    and the humanoid slot map. It answers:

        "did articulation change on this lineage?"

    and it governs whether a physical attestation may carry forward.
    A texture swap does not move it; a re-rest does.

BEHAVIOURAL PARITY -- `compare_behaviour(...)`
    Master against derivative, compared by OUTCOMES under the same
    sweep, with tolerances. It answers:

        "does the derivative move like the master?"

    Their fingerprints legitimately DIFFER -- decimation changes
    weights and vertex counts, and it is supposed to. Their behaviour
    must not.

WHY BOTH ARE NEEDED, in one sentence each from the record:

  * Optimisation may change every byte of an asset while preserving
    motion, so a hash comparison between master and derivative would
    fail every correct build.
  * The published Quest `Good` tier had rank Good, no SDK alerts, and
    `min_digit_vertex_fraction` 0.171 against a 0.40 floor -- so a
    derivative can pass every budget check while decimation eats the
    hands. A good Performance Rank is not evidence of articulation.

QUANTISATION, and why it is not cheating. A float32 pipeline does not
round-trip decimals exactly, and an unquantised hash would move on a
re-export that changed nothing. So positions are quantised to microns
and weights to 1e-4, both stated in the fingerprint itself so a
comparison across different quantisation can never be made by
accident.
"""
from __future__ import annotations

import hashlib
import json

#: Positions and matrix translations, to the micron. Finer than any
#: headset resolves and coarser than float32 noise.
POSITION_QUANTUM = 1e-6
#: Rotation/scale matrix entries, dimensionless.
MATRIX_QUANTUM = 1e-6
#: Skin weights. Below this a weight is not driving anything.
WEIGHT_QUANTUM = 1e-4

SCHEMA = "af-motion-fingerprint/1"


def _q(value, quantum) -> float:
    """Quantise so a re-export that changed nothing cannot move the
    hash. `+ 0.0` normalises negative zero, which would otherwise
    serialise differently from zero."""
    if value is None:
        return None
    return round(round(float(value) / quantum) * quantum, 12) + 0.0


def _q_vector(values, quantum):
    return [_q(v, quantum) for v in (values or [])]


def articulation(bone_paths, rest_matrices=None, bindposes=None,
                 weights=None, digit_adjacency=None,
                 humanoid_slots=None, unmapped_slots=None) -> dict:
    """The articulation-relevant description of ONE artifact.

    ORDER IS PART OF THE IDENTITY for bone paths: Unity's humanoid
    retargeter reads a skeleton array, and two rigs with the same
    bones in a different order are not the same rig to it. So
    `bone_paths` is kept in the order given and never sorted.

    Everything else IS sorted, because a vertex list's order is an
    export artefact rather than a property of the body.
    """
    return {
        "schema": SCHEMA,
        "quanta": {"position": POSITION_QUANTUM,
                   "matrix": MATRIX_QUANTUM,
                   "weight": WEIGHT_QUANTUM},
        # NOT sorted. See above.
        "bone_paths": list(bone_paths or []),
        "bone_count": len(list(bone_paths or [])),
        "rest_matrices": {
            name: _q_vector(values, MATRIX_QUANTUM)
            for name, values in sorted((rest_matrices or {}).items())},
        "bindposes": {
            name: _q_vector(values, MATRIX_QUANTUM)
            for name, values in sorted((bindposes or {}).items())},
        "weights": _quantised_weights(weights),
        "digit_adjacency": sorted(
            [sorted(pair) for pair in (digit_adjacency or [])]),
        "humanoid_slots": dict(sorted((humanoid_slots or {}).items())),
        # The INTENTIONALLY empty slots are part of the articulation.
        # A rig that acquired a Ring bone articulates differently even
        # if nothing else moved, and this is what notices.
        "unmapped_slots": sorted(unmapped_slots or []),
    }


def _quantised_weights(weights):
    """Per-vertex (bone, weight) tuples, quantised and sorted.

    A weight below the quantum is DROPPED rather than rounded to
    zero-and-kept: a 1e-7 influence is not driving anything, and
    keeping it would make the fingerprint move on numerical noise.
    """
    if not weights:
        return {}
    out = {}
    for vertex, influences in weights.items():
        rows = []
        for bone, weight in (influences or {}).items():
            quantised = _q(weight, WEIGHT_QUANTUM)
            if quantised and abs(quantised) >= WEIGHT_QUANTUM:
                rows.append([bone, quantised])
        out[str(vertex)] = sorted(rows)
    return dict(sorted(out.items()))


def canonical(data) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def motion_fingerprint(description: dict) -> str:
    """The sha256 that governs attestation carry-forward."""
    return hashlib.sha256(
        canonical(description).encode("utf-8")).hexdigest()


def fingerprint_of(**parts) -> dict:
    """Description and hash together, which is how it is recorded."""
    description = articulation(**parts)
    return {"schema": SCHEMA,
            "motion_fingerprint": motion_fingerprint(description),
            "description": description}


# --------------------------------------------------------------------
# Behavioural parity
# --------------------------------------------------------------------

#: Default tolerances, per measured outcome. Ratio-relative wherever a
#: ratio is meaningful; the absolute ones are absolute because the
#: quantity is (a millimetre of deformation is a millimetre).
DEFAULT_TOLERANCES = {
    "reach_over_eye_height": {"relative": 0.02},
    "wrist_endpoint_mm": {"absolute": 5.0},
    "fingertip_endpoint_mm": {"absolute": 8.0},
    "elbow_bend_deg": {"absolute": 3.0},
    "twist_consumed_fraction": {"absolute": 0.05},
    "worst_edge_stretch": {"relative": 0.25},
    "curl_hysteresis_mm": {"absolute": 3.0},
}

#: Outcomes where the derivative may not be WORSE, but may freely be
#: better. A decimated hand that deforms LESS than the master is not a
#: parity failure.
ONE_SIDED_WORSE_IS_UP = ("worst_edge_stretch", "curl_hysteresis_mm",
                         "wrist_endpoint_mm", "fingertip_endpoint_mm")


def compare_behaviour(master: dict, derivative: dict,
                      tolerances=None, sweeps=None) -> dict:
    """Master against derivative, by MEASURED OUTCOME under the same
    sweep. Not by bytes: their bytes are supposed to differ.

    Fails closed. An outcome the master measured and the derivative
    did not is a parity failure, not a pass -- and it is a specific
    one, because "the derivative never ran that sweep" and "the
    derivative ran it and diverged" want different actions.
    """
    tolerances = {**DEFAULT_TOLERANCES, **(tolerances or {})}
    rows = []
    master_outcomes = master.get("outcomes") or {}
    derivative_outcomes = derivative.get("outcomes") or {}

    wanted = sweeps or sorted(master_outcomes)
    for sweep in wanted:
        left = master_outcomes.get(sweep)
        right = derivative_outcomes.get(sweep)
        if left is None:
            rows.append({"sweep": sweep, "verdict": "UNMEASURED",
                         "why": "the master has no outcome for this "
                                "sweep, so there is nothing to "
                                "compare against"})
            continue
        if right is None:
            rows.append({"sweep": sweep, "verdict": "UNMEASURED",
                         "why": "the derivative never ran this sweep; "
                                "missing evidence is not parity"})
            continue
        for metric, master_value in sorted(left.items()):
            rows.append(_compare_metric(
                sweep, metric, master_value, right.get(metric),
                tolerances.get(metric)))

    diverged = [row for row in rows if row["verdict"] == "DIVERGED"]
    unmeasured = [row for row in rows if row["verdict"] == "UNMEASURED"]
    untoleranced = [row for row in rows
                    if row["verdict"] == "NO_TOLERANCE"]
    return {
        "schema": "af-behavioural-parity/1",
        "master_fingerprint": master.get("motion_fingerprint"),
        "derivative_fingerprint": derivative.get("motion_fingerprint"),
        # SAID OUT LOUD. Differing fingerprints are EXPECTED here and
        # are not themselves a finding; a reader who sees two hashes
        # side by side will otherwise assume they should match.
        "fingerprints_differ": (
            master.get("motion_fingerprint")
            != derivative.get("motion_fingerprint")),
        "fingerprint_note": (
            "A derivative's motion fingerprint SHOULD differ from the "
            "master's -- decimation changes weights and vertex counts "
            "on purpose. Parity is decided by the rows below, which "
            "compare measured outcomes, never by comparing these two "
            "hashes."),
        "rows": rows,
        "diverged": diverged,
        "unmeasured": unmeasured,
        "no_tolerance": untoleranced,
        "parity_holds": not (diverged or unmeasured or untoleranced),
    }


def _compare_metric(sweep, metric, master_value, derivative_value,
                    tolerance):
    row = {"sweep": sweep, "metric": metric,
           "master": master_value, "derivative": derivative_value}
    if derivative_value is None:
        row["verdict"] = "UNMEASURED"
        row["why"] = ("the derivative did not measure this outcome; "
                      "missing evidence is not parity")
        return row
    if tolerance is None:
        # A metric nobody has set a tolerance for cannot be judged,
        # and quietly passing it would make every future metric
        # decorative by default.
        row["verdict"] = "NO_TOLERANCE"
        row["why"] = (f"no tolerance is declared for {metric!r}, so "
                      f"this outcome cannot be judged. Declare one or "
                      f"stop measuring it.")
        return row
    try:
        left = float(master_value)
        right = float(derivative_value)
    except (TypeError, ValueError):
        row["verdict"] = ("PASS" if master_value == derivative_value
                          else "DIVERGED")
        row["why"] = "compared exactly; this outcome is not numeric"
        return row

    if "absolute" in tolerance:
        allowed = float(tolerance["absolute"])
        delta = abs(right - left)
        row["allowed"] = allowed
        row["delta"] = round(delta, 6)
        row["basis"] = "absolute"
    else:
        allowed = float(tolerance["relative"])
        delta = (abs(right - left) / abs(left)) if left else (
            0.0 if right == 0 else float("inf"))
        row["allowed"] = allowed
        row["delta"] = (round(delta, 6) if delta != float("inf")
                        else None)
        row["basis"] = "relative"

    if metric in ONE_SIDED_WORSE_IS_UP and right <= left:
        row["verdict"] = "PASS"
        row["why"] = ("the derivative is no worse than the master on "
                      "this outcome, which is allowed to improve")
        return row
    row["verdict"] = "PASS" if delta <= allowed else "DIVERGED"
    if row["verdict"] == "DIVERGED":
        row["why"] = (f"{metric} moved by {row['delta']} against an "
                      f"allowance of {allowed} ({row['basis']})")
    return row


# --------------------------------------------------------------------
# Attestation carry-forward
# --------------------------------------------------------------------

#: Changes that may carry a physical attestation forward -- but ONLY
#: when the motion fingerprint is byte-identical across the change.
#: The list is documentation; the fingerprint is the discriminator,
#: and it is mechanical rather than editorial.
MAY_CARRY_FORWARD = (
    "textures", "base_colour", "normal_maps", "shader_swap",
    "mipmap_filter", "compression", "max_texture_size",
    "name", "description", "tags", "styles", "thumbnail",
    "release_status",
)

#: Changes that invalidate the attestation for that platform. Present
#: so a human reading the rule sees what it is FOR; the fingerprint
#: catches all of them without being told.
INVALIDATES = (
    "bone_paths", "bone_order", "hierarchy", "rest_matrices",
    "bindposes", "rest_pose", "weights", "digit_topology",
    "decimation_ratio", "humanoid_mapping", "unmapped_slots",
    "view_position", "view_position_space",
)


def may_carry_forward(before: dict, after: dict,
                      viewpoint_before=None,
                      viewpoint_after=None) -> dict:
    """May a physical attestation survive this change?

    THE DISCRIMINATOR IS MECHANICAL. An attestation carries forward
    only when the motion fingerprint is byte-identical across the
    change. Anything else re-attests. Nobody argues about whether a
    change "really" affected motion.

    THE VIEWPOINT IS CHECKED SEPARATELY, because it is not in the
    mesh. VRChat scales a wearer from the viewpoint, so it is a motion
    input that no amount of unchanged geometry can vouch for -- and
    the one that put this avatar under the floor.
    """
    left = before.get("motion_fingerprint") if isinstance(
        before, dict) else before
    right = after.get("motion_fingerprint") if isinstance(
        after, dict) else after
    same = bool(left) and left == right
    reasons = []
    if not left or not right:
        reasons.append(
            "a motion fingerprint is missing on one side, so nothing "
            "can be shown to be unchanged")
    elif not same:
        reasons.append(
            "the motion fingerprint moved, so articulation changed")
    if viewpoint_before is not None or viewpoint_after is not None:
        if viewpoint_before != viewpoint_after:
            reasons.append(
                "the descriptor viewpoint changed. VRChat scales a "
                "wearer from the viewpoint, so it is a motion input "
                "and no unchanged geometry can vouch for it.")
    return {
        "may_carry_forward": not reasons,
        "fingerprint_before": left,
        "fingerprint_after": right,
        "fingerprint_identical": same,
        "reasons": reasons,
        "rule": ("carry-forward is permitted ONLY when the motion "
                 "fingerprint is byte-identical AND the viewpoint is "
                 "unchanged; anything else re-attests"),
    }
