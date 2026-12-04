"""A completed replay or a Chronicle note cannot qualify red candidate evidence."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tools.phase import repair_bound as RB
from tools.phase import repair_launch_gate as RLG
from tests.unit.pipeline.test_repair_launch_gate import _binding, _note, SCRIPT

REPO = Path(__file__).resolve().parents[3]
REPLAY = REPO / "docs/r14/evidence/f4/support-trace/postfit-full-replay-r4.json"
KEY = "postfit-replay-passed-2026-10-25"


def _event(path):
    return {**_note(1, KEY), "subject": {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}


@pytest.mark.record_not_live
def test_actual_completed_replay_with_red_measurements_cannot_authorize_attempt(tmp_path):
    _binding(tmp_path, preconditions=(("postfit-replay-passed", KEY),))
    report = json.loads(REPLAY.read_text(encoding="utf-8"))
    assert report["replay_completed"] is True
    assert report["gates"]["T5_fidelity"] is False
    store = RB.AttemptStore()
    with pytest.raises(RLG.LaunchRefused, match="postfit-replay-passed"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [_event(REPLAY)], store)
    assert store.read() == []


@pytest.mark.record_not_live
def test_replay_note_without_machine_readable_evidence_cannot_authorize_attempt(tmp_path):
    _binding(tmp_path, preconditions=(("postfit-replay-passed", KEY),))
    with pytest.raises(RLG.LaunchRefused, match="postfit-replay-passed"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [_note(1, KEY)], RB.AttemptStore())


def _passing_report(tmp_path):
    """Synthetic host evidence; no real candidate or approval is manufactured."""
    from tools.phase import postfit_replay_acceptance as PRA
    binding = _binding(tmp_path, preconditions=(("postfit-replay-passed", KEY),))
    candidate = "a" * 64
    report = {
        "kind": PRA.KIND, "replay_completed": True,
        "candidate_in_memory_sha256": candidate,
        "measured_candidate": {"piece": "trousers", "npz_sha256": candidate, "derivation_sha256": "b" * 64},
        "gates": {name: True for name in PRA.REQUIRED},
        "measurements": {name: {"pass": True, "status": "PASS", "samples": 1} for name in PRA.REQUIRED},
        "unmeasured": ["T13_sash_overlap", "T17_trim_coverage"],
        "replay": {"reproduction": {"prefit_reproduced_bit_for_bit": True, "source_shell_max_abs_diff_m": 0.0, "fitted_source_max_abs_diff_m": 0.0},
                   "triangles": 10, "allocation_delivery_tris": 20,
                   "stage_integrity": [{"stage": "post-fit", "integrity_pass": True}],
                   "post_fit_steps": [{"step": "fit_smooth", "integrity_pass": True}]},
        "topology": {"finite": True, "within_allocation": True, "non_manifold_edges": 0, "degenerate_faces": 0, "triangles": 10},
        "consumed_nothing": {"local_used_before_after": [0, 0], "geometry_files_written": []},
        "authorization": {key: binding[key] for key in ("product", "component", "lineage")},
        "input_files": {}, "inputs": {}, "code": {"git_head": "c" * 40, "tools_sha256": {}},
    }
    report["gates"].update({name: False for name in PRA.LATER_STAGE})
    report["measurements"]["T4_push"] = report["measurements"].pop("T4_push_cap")
    report["measurements"]["T2_cuff_rings"] = {side: {"pass": True, "samples": 1} for side in ("L", "R")}
    report["measurements"]["intent_binding"] = {"status": "BOUND"}
    report["measurements"]["T5_fidelity"]["candidate"] = {"sha256": candidate}
    disp = tmp_path / binding["disposition"]["path"]
    report["authorization"]["disposition"] = {"path": binding["disposition"]["path"], "sha256": hashlib.sha256(disp.read_bytes()).hexdigest()}
    for key in PRA.INPUTS:
        path = tmp_path / (key + ".bin")
        path.write_bytes(key.encode())
        ref = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        report["input_files"][key] = ref
        report["inputs"][key] = ref if key == "prefit" else ref["sha256"]
    report["inputs"]["expected_prefit_sha256"] = report["inputs"]["prefit"]["sha256"]
    for name in PRA.CODE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# synthetic host code\n", encoding="utf-8")
        report["code"]["tools_sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return report


def _record_report(tmp_path, report):
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return _event(path)


def test_complete_bound_geometry_can_qualify_without_claiming_later_stage_passes(tmp_path):
    report = _passing_report(tmp_path)
    row = _record_report(tmp_path, report)
    result = RLG.enforce(SCRIPT, tmp_path, lambda: [row], RB.AttemptStore())
    assert result["preconditions_open"] == []
    assert report["gates"]["visual_review"] is False
    assert report["gates"]["T17_trim_coverage"] is False


@pytest.mark.record_not_live
@pytest.mark.parametrize("gate", [
    "T1_rim_census", "T2_cuff_rings", "T3_tail_rim", "clearance_map", "T4_push_cap",
    "T5_fidelity", "T6_waistband_placement", "T7_fitted_standoff", "T8_outer_envelope",
    "T9_cumulative_displacement", "T10_silhouette_excess", "T10b_sample_excess",
    "T11_profile_slope", "T12_crotch_profile", "T14_billow_sheet_profile",
    "T15_transition_defects", "T16_tail_opening",
])
@pytest.mark.parametrize("bad", [False, None, "true"])
def test_each_required_geometry_gate_must_have_literal_true_measurement(tmp_path, gate, bad):
    report = _passing_report(tmp_path)
    report["gates"][gate] = bad
    report["qualified_for_attempt"] = True  # a saved summary must not override the measurements
    row = _record_report(tmp_path, report)
    with pytest.raises(RLG.LaunchRefused, match=gate):
        RLG.enforce(SCRIPT, tmp_path, lambda: [row], RB.AttemptStore())


@pytest.mark.record_not_live
@pytest.mark.parametrize("change, expected", [
    (lambda r: r["measurements"].pop("T15_transition_defects"), "T15_transition_defects"),
    (lambda r: r["measurements"].__setitem__("T15_transition_defects", {"pass": True}), "T15_transition_defects"),
    (lambda r: r["measurements"]["T15_transition_defects"].update(status="UNMEASURED"), "T15_transition_defects"),
    (lambda r: r["unmeasured"].append("T15_transition_defects"), "T15_transition_defects"),
    (lambda r: r["measurements"]["T9_cumulative_displacement"].update({"pass": False}), "T9_cumulative_displacement"),
    (lambda r: r["measured_candidate"].update(npz_sha256="d" * 64), "candidate"),
    (lambda r: r["measurements"]["T5_fidelity"]["candidate"].update(sha256="d" * 64), "candidate"),
    (lambda r: r["replay"].update(post_fit_steps=[]), "integrity"),
    (lambda r: r["replay"].update(stage_integrity=None), "integrity"),
    (lambda r: r["topology"].update(degenerate_faces=1), "topology"),
    (lambda r: r["topology"].update(triangles=21), "allocation"),
    (lambda r: r["consumed_nothing"].update(local_used_before_after=[0, 1]), "consumed"),
    (lambda r: r["inputs"].update(expected_prefit_sha256="d" * 64), "prefit"),
    (lambda r: r["authorization"].update(lineage="another-lineage"), "lineage"),
])
def test_completed_claim_cannot_hide_missing_or_inconsistent_evidence(tmp_path, change, expected):
    report = _passing_report(tmp_path)
    change(report)
    row = _record_report(tmp_path, report)
    with pytest.raises(RLG.LaunchRefused, match=expected):
        RLG.enforce(SCRIPT, tmp_path, lambda: [row], RB.AttemptStore())


@pytest.mark.record_not_live
@pytest.mark.parametrize("target", ["report", "input", "code", "disposition"])
def test_recorded_pass_is_refused_when_bound_live_bytes_change(tmp_path, target):
    report = _passing_report(tmp_path)
    row = _record_report(tmp_path, report)
    path = {"report": Path(row["subject"]["path"]), "input": Path(report["input_files"]["prefit"]["path"]),
            "code": tmp_path / "tools/phase/s6t_make.py", "disposition": tmp_path / "docs/disp.json"}[target]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(RLG.LaunchRefused, match="live bytes differ"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [row], RB.AttemptStore())


@pytest.mark.record_not_live
def test_a_replay_note_from_an_earlier_cycle_is_not_current_authority(tmp_path):
    report = _passing_report(tmp_path)
    row = _record_report(tmp_path, report)
    binding = RLG.load_binding(tmp_path)["bindings"][0]
    binding["baseline_seq"] = 2
    result = RLG.status(binding, tmp_path, lambda: [row], RB.AttemptStore())
    assert result["preconditions_open"] == ["postfit-replay-passed"]


@pytest.mark.record_not_live
def test_later_failed_evidence_is_not_hidden_by_an_older_pass(tmp_path):
    report = _passing_report(tmp_path)
    old = _record_report(tmp_path, report)
    old_path = tmp_path / "old.json"
    old_path.write_bytes((tmp_path / "replay.json").read_bytes())
    old["subject"]["path"] = str(old_path)
    report["gates"]["T15_transition_defects"] = False
    new = _record_report(tmp_path, report)
    new["seq"] = 2
    with pytest.raises(RLG.LaunchRefused, match="T15_transition_defects"):
        RLG.enforce(SCRIPT, tmp_path, lambda: [old, new], RB.AttemptStore())


@pytest.mark.record_not_live
@pytest.mark.parametrize("name", ["r2", "r3", "r4"])
def test_saved_false_green_replays_exit_nonzero_without_running_geometry(name):
    path = REPLAY.with_name("postfit-full-replay-" + name + ".json")
    before = path.read_bytes()
    result = subprocess.run([sys.executable, "-B", str(REPLAY.with_name("postfit_full_replay.py")), "--check-report", str(path)],
                            cwd=REPO, text=True, capture_output=True)
    assert result.returncode == 1, result.stderr
    output = json.loads(result.stdout)
    assert output["qualification"]["qualified_for_attempt"] is False
    assert "T15_transition_defects" in output["qualification"]["failed_required_gates"]
    assert path.read_bytes() == before


def test_saved_qualifying_report_exit_zero_is_geometry_only(tmp_path):
    report = _passing_report(tmp_path)
    row = _record_report(tmp_path, report)
    result = subprocess.run([sys.executable, "-B", str(REPLAY.with_name("postfit_full_replay.py")), "--check-report", row["subject"]["path"]],
                            cwd=REPO, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["qualification"]["later_stage_gates"]["visual_review"] is False
