"""Host-only qualification of a complete post-fit replay; execution is not acceptance.

All geometry checks available in the replay must pass on the measured in-memory
candidate. Rendered exposure, sash assembly, bake and visual approval belong to
later stages; they remain reported, never converted into passes here. This does
not waive an inherited failure or authorize another repair cycle.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from tools.phase.evidence_binding import is_hex, sha256_file

KIND = "POSTFIT_FULL_REPLAY_NO_GEOMETRY_FILE"
REQUIRED = (
    "T1_rim_census", "T2_cuff_rings", "T3_tail_rim", "clearance_map",
    "T4_push_cap", "T5_fidelity", "T6_waistband_placement", "T7_fitted_standoff",
    "T8_outer_envelope", "T9_cumulative_displacement", "T10_silhouette_excess",
    "T10b_sample_excess", "T11_profile_slope", "T12_crotch_profile",
    "T14_billow_sheet_profile", "T15_transition_defects", "T16_tail_opening",
)
LATER_STAGE = ("T3_exposure", "T13_sash_overlap", "T17_trim_coverage", "visual_review")
INPUTS = ("prefit", "upstream_source", "upstream_fitted_source", "albedo",
          "body", "meshy_glb", "intent_record", "lobe_seeds")
CODE_FILES = (
    "tools/phase/s6t_run.py", "tools/phase/s6t_make.py", "tools/phase/s6t_checks.py",
    "tools/phase/deformation_integrity.py", "tools/phase/intent_plan.py",
    "tools/phase/s6_hybrid.py", "tools/phase/s6t_envelope.py", "tools/phase/s6t_shape.py",
    "tools/phase/s6_profile.py", "tools/phase/garment_support.py",
    "tools/phase/postfit_replay_acceptance.py",
    "docs/r14/evidence/f4/support-trace/postfit_full_replay.py",
)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _measured_pass(value):
    value = _dict(value)
    return value.get("pass") is True and bool(set(value) - {"pass", "status", "problem"})


def assess(report):
    """Derive qualification from the evidence, ignoring any saved success summary."""
    report = _dict(report)
    problems = []
    if report.get("kind") != KIND or report.get("replay_completed") is not True:
        problems.append("complete post-fit replay not established")
    gates, measurements = _dict(report.get("gates")), _dict(report.get("measurements"))
    unmeasured = report.get("unmeasured")
    if not isinstance(unmeasured, list):
        problems.append("unmeasured inventory missing")
        unmeasured = []
    failed = []
    for gate in REQUIRED:
        measurement = _dict(measurements.get("T4_push" if gate == "T4_push_cap" else gate))
        passed = _measured_pass(measurement)
        if gate == "T2_cuff_rings":
            passed = set(measurement) == {"L", "R"} and all(_measured_pass(v) for v in measurement.values())
        if gates.get(gate) is not True or not passed or gate in unmeasured or measurement.get("status") in ("UNMEASURED", "FAIL"):
            failed.append(gate)
    if failed:
        problems.append("required measurements failed or missing: " + ", ".join(failed))
    unknown = sorted(set(gates) - set(REQUIRED) - set(LATER_STAGE))
    if unknown:
        problems.append("unclassified replay gates: " + ", ".join(unknown))
    if _dict(measurements.get("intent_binding")).get("status") != "BOUND":
        problems.append("measurement intent is not bound")

    candidate = report.get("candidate_in_memory_sha256")
    measured = _dict(report.get("measured_candidate"))
    if not is_hex(candidate) or measured.get("npz_sha256") != candidate or measured.get("piece") != "trousers" or not is_hex(measured.get("derivation_sha256")):
        problems.append("measurements are not bound to the replay candidate and receipt")
    if _dict(_dict(measurements.get("T5_fidelity")).get("candidate")).get("sha256") != candidate:
        problems.append("fidelity measurement is not bound to the replay candidate")
    replay = _dict(report.get("replay"))
    repro = _dict(replay.get("reproduction"))
    diffs = [repro.get(key) for key in ("source_shell_max_abs_diff_m", "fitted_source_max_abs_diff_m")]
    # Same source reproduction tolerance as s6t_run.finish_from_prefit; no new threshold.
    if repro.get("prefit_reproduced_bit_for_bit") is not True or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1e-5 for v in diffs):
        problems.append("upstream reproduction failed or missing")
    for key in ("stage_integrity", "post_fit_steps"):
        rows = replay.get(key)
        if not isinstance(rows, list) or not rows or any(_dict(row).get("integrity_pass") is not True for row in rows):
            problems.append(key + " has failed or missing integrity checks")
    stages = replay.get("stage_integrity")
    if not isinstance(stages, list) or not any(_dict(row).get("stage") == "post-fit" for row in stages):
        problems.append("combined post-fit integrity check missing")
    topology = _dict(report.get("topology"))
    tris, cap = topology.get("triangles"), replay.get("allocation_delivery_tris")
    if (topology.get("finite") is not True or topology.get("within_allocation") is not True
            or topology.get("non_manifold_edges") != 0 or topology.get("degenerate_faces") != 0
            or type(tris) is not int or type(cap) is not int or not 0 < tris <= cap or replay.get("triangles") != tris):
        problems.append("final topology or triangle allocation failed or missing")
    consumed = _dict(report.get("consumed_nothing"))
    counts = consumed.get("local_used_before_after")
    if (consumed.get("geometry_files_written") != [] or not isinstance(counts, list) or len(counts) != 2
            or any(type(n) is not int or n < 0 for n in counts) or counts[0] != counts[1]):
        problems.append("replay did not establish that it consumed nothing")
    inputs = _dict(report.get("inputs"))
    prefit = _dict(inputs.get("prefit"))
    if not is_hex(prefit.get("sha256")) or prefit.get("sha256") != inputs.get("expected_prefit_sha256"):
        problems.append("prefit does not match the expected input")
    return {"qualified_for_attempt": not problems, "problems": problems,
            "failed_required_gates": failed,
            "later_stage_gates": {key: gates.get(key) for key in LATER_STAGE}}


def _file_problems(repo, ref, label):
    ref = _dict(ref)
    if not isinstance(ref.get("path"), str) or not ref["path"] or not is_hex(ref.get("sha256")):
        return [label + ": missing path/sha256"]
    path = Path(ref["path"])
    path = path if path.is_absolute() else Path(repo) / path
    try:
        return [] if sha256_file(path) == ref["sha256"] else [label + ": live bytes differ"]
    except OSError:
        return [label + ": file unavailable"]


def recorded_problems(event, binding, repo):
    """Join a Lead note to its pinned JSON, current disposition, inputs and code."""
    subject = _dict(event.get("subject"))
    problems = _file_problems(repo, subject, "replay evidence")
    if problems:
        return problems
    path = Path(subject["path"])
    path = path if path.is_absolute() else Path(repo) / path
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ["replay evidence is not a JSON report"]
    if not isinstance(report, dict):
        return ["replay evidence is not a JSON object"]
    problems += assess(report)["problems"]
    authority = _dict(report.get("authorization"))
    if any(authority.get(key) != binding.get(key) for key in ("product", "component", "lineage")):
        problems.append("replay belongs to a different product, component or lineage")
    disposition = _dict(authority.get("disposition"))
    if disposition.get("path") != _dict(binding.get("disposition")).get("path"):
        problems.append("replay does not bind the current disposition")
    problems += _file_problems(repo, disposition, "replay disposition")
    inputs, files = _dict(report.get("inputs")), _dict(report.get("input_files"))
    for key in INPUTS:
        ref = _dict(files.get(key))
        expected = _dict(inputs.get("prefit")).get("sha256") if key == "prefit" else inputs.get(key)
        if not is_hex(expected) or ref.get("sha256") != expected:
            problems.append("replay input binding missing or inconsistent: " + key)
        problems += _file_problems(repo, ref, "replay input " + key)
    code = _dict(report.get("code"))
    if not isinstance(code.get("git_head"), str) or not code["git_head"]:
        problems.append("replay code version missing")
    hashes = _dict(code.get("tools_sha256"))
    for name in sorted(set(CODE_FILES) | set(hashes)):
        problems += _file_problems(repo, {"path": name, "sha256": hashes.get(name)}, "replay code " + name)
    return problems
