"""Per-candidate eye applicability (Gary V1 ruling, commit 5ec9ee29).

Eye Look ships DISABLED in V1 candidates while the motion contract
requires all seven eye gates. Three of them (`eye_worst_gaze`,
`eye_convergence`, `lid_follow`) read the descriptor's gaze/lid LIMITS;
they become NOT_APPLICABLE only when the manifest AND the sweep's own
recorded configuration affirmatively agree. The four geometry gates are
never touched.

Every refusal case is a NEGATIVE fixture: a record that would have let the
gates go away by absence, mismatch or edit.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from factory.motion import applicability as app  # noqa: E402
from factory.motion import certificate as cert_mod  # noqa: E402
from factory.motion import contracts as contracts_mod  # noqa: E402
from factory.motion.gates import FAIL, NOT_APPLICABLE, PASS, UNMEASURED  # noqa: E402

LIMIT_GATES = ("eye_worst_gaze", "eye_convergence", "lid_follow")
GEOMETRY = ("eye_rest_divergence", "eye_pivot_on_centre", "eye_recession",
            "eye_symmetry")
GOOD_GEOMETRY = {"max_rest_outward_deg": 2.0, "worst_recession_mm": 0.5,
                 "max_pivot_off_centre_mm": 0.01, "bone_head_mirror_mm": 0.0,
                 "rest_outward_delta_deg": 0.0}
FULL_LIMITS = {"up": 15.0, "down": 12.0, "inner": 15.0, "outer": 16.0}


def _write_manifest(tmp_path, eye_look, name="cand"):
    doc = {"avatar": {"id": name}, "descriptor": {}}
    if eye_look is not ...:
        doc["descriptor"]["eye_look"] = eye_look
    path = tmp_path / "manifests" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    loaded["_path"] = str(path)
    return loaded, path


def _sweep(path, enabled=False, limits=None, extra=None, manifest_path="same"):
    eyes = dict(GOOD_GEOMETRY)
    eyes["eye_look_enabled"] = enabled
    eyes["descriptor_limits"] = limits
    if manifest_path == "same":
        eyes["descriptor_manifest"] = Path(path).as_posix()
    elif manifest_path is not None:
        eyes["descriptor_manifest"] = manifest_path
    eyes.update(extra or {})
    return {"sweep": "eye.rest_and_limits", "report_sha256": "r" * 64,
            "generation": "g", "facts": {"eyes": eyes}}


def _pair():
    return contracts_mod.load_pair(REPO, "lord-z")


def _issue(tmp_path, manifest, sweeps, facts_eyes, applicability=None,
           refusals=()):
    anatomy, motion = _pair()
    return cert_mod.issue(anatomy, motion, {"eyes": dict(facts_eyes)}, "g",
                          sweeps=sweeps, repo_root=REPO,
                          applicability=applicability,
                          applicability_refusals=refusals)


def _eyes_of(sweep):
    return sweep["facts"]["eyes"]


def test_the_contract_still_requires_all_seven_eye_gates():
    _, motion = _pair()
    required = set(motion.gate_set().required)
    assert set(LIMIT_GATES) | set(GEOMETRY) <= required


# --------------------------------------------------- disabled + agreeing

def test_disabled_manifest_and_disabled_sweep_make_the_three_gates_not_applicable(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path)
    decision = app.derive_eye_look(REPO, manifest, [sweep])
    assert decision["status"] == app.APPLICABLE and decision["refusals"] == []
    block = decision["evidence"]
    assert block["gates"] == list(LIMIT_GATES)
    assert block["manifest"]["path"].endswith("cand.json")
    assert len(block["manifest"]["sha256"]) == 64
    assert block["eye_look"] == {"enabled": False}
    assert block["descriptor_limits_measured"] is False
    assert set(block["independent_gates_still_enforced"]) == set(GEOMETRY)
    assert app.verify(block, REPO, [sweep]) == []

    cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), block)
    for gate in LIMIT_GATES:
        assert cert["gates"][gate]["status"] == NOT_APPLICABLE
        assert block["evidence_sha256"][:12] in cert["gates"][gate]["why"]
    assert set(LIMIT_GATES) <= set(cert["not_applicable"])
    assert cert["gate_applicability"]["applied"] is True
    assert cert["gate_applicability"]["evidence"]["manifest"]["sha256"] \
        == block["manifest"]["sha256"]
    for gate in LIMIT_GATES:
        assert gate not in cert["required_unmeasured"]
    for gate in GEOMETRY:
        assert cert["gates"][gate]["status"] == PASS


@pytest.mark.parametrize("gate,fact,bad", [
    ("eye_rest_divergence", "max_rest_outward_deg", 19.78),
    ("eye_recession", "worst_recession_mm", 4.5),
    ("eye_pivot_on_centre", "max_pivot_off_centre_mm", 0.5262),
    ("eye_symmetry", "bone_head_mirror_mm", 0.3),
])
def test_geometry_gates_still_fail_on_their_values_when_the_limits_are_not_applicable(
        tmp_path, gate, fact, bad):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path, extra={fact: bad})
    block = app.derive_eye_look(REPO, manifest, [sweep])["evidence"]
    cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), block)
    assert cert["gates"][gate]["status"] == FAIL
    assert gate in cert["required_failed"]
    assert cert["result"] == cert_mod.REFUSED
    assert cert["gates"]["eye_worst_gaze"]["status"] == NOT_APPLICABLE


# ------------------------------------------------ enabled + complete limits

def test_enabled_with_complete_limits_keeps_the_three_gates_required_and_measured(tmp_path):
    manifest, path = _write_manifest(
        tmp_path, dict({"enabled": True}, limits=FULL_LIMITS))
    sweep = _sweep(path, enabled=True, limits=FULL_LIMITS, extra={
        "worst_outward_deg": 18.0, "inner_gaze_deg": -13.0,
        "min_lid_follow_fraction": 0.95})
    decision = app.derive_eye_look(REPO, manifest, [sweep])
    assert decision["status"] == app.REQUIRED and decision["evidence"] is None
    cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), None)
    for gate in LIMIT_GATES:
        assert cert["gates"][gate]["status"] == PASS
    assert cert["gate_applicability"]["applied"] is False
    _, motion = _pair()
    assert set(LIMIT_GATES) <= set(motion.gate_set().required)


def test_enabled_and_failing_limit_gate_still_fails(tmp_path):
    manifest, path = _write_manifest(
        tmp_path, dict({"enabled": True}, limits=FULL_LIMITS))
    sweep = _sweep(path, enabled=True, limits=FULL_LIMITS, extra={
        "worst_outward_deg": 41.78, "inner_gaze_deg": -13.0,
        "min_lid_follow_fraction": 0.95})
    cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), None)
    assert cert["gates"]["eye_worst_gaze"]["status"] == FAIL


# --------------------------------------------------- never by absence

@pytest.mark.parametrize("eye_look", [
    ..., {}, {"limits": FULL_LIMITS}, {"enabled": "false"}, {"enabled": 0},
    {"enabled": None}, "disabled"])
def test_a_manifest_that_does_not_affirm_enabled_false_is_never_applicable(
        tmp_path, eye_look):
    manifest, path = _write_manifest(tmp_path, eye_look)
    sweep = _sweep(path)
    decision = app.derive_eye_look(REPO, manifest, [sweep])
    assert decision["status"] == app.REQUIRED and decision["evidence"] is None
    cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), None)
    for gate in LIMIT_GATES:
        assert cert["gates"][gate]["status"] == UNMEASURED
        assert gate in cert["required_unmeasured"]


def test_a_missing_manifest_file_is_required(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    path.unlink()
    assert app.derive_eye_look(REPO, manifest, [_sweep(path)])["status"] == app.REQUIRED


@pytest.mark.parametrize("sweeps", [
    [],
    [{"sweep": "eye.rest_and_limits", "facts": {"eyes": dict(GOOD_GEOMETRY)}}],
])
def test_no_sweep_recording_the_config_means_required_not_applicable(tmp_path, sweeps):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    decision = app.derive_eye_look(REPO, manifest, sweeps)
    assert decision["status"] == app.REQUIRED and decision["evidence"] is None


def test_a_sweep_that_never_names_its_manifest_is_required(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    decision = app.derive_eye_look(
        tmp_path, manifest, [_sweep(path, manifest_path=None)])
    assert decision["status"] == app.REQUIRED and decision["evidence"] is None


# ------------------------------------------------------------ mismatch

def test_manifest_disabled_but_sweep_recorded_enabled_is_refused_and_required(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path, enabled=True, limits=FULL_LIMITS, extra={
        "worst_outward_deg": 18.0, "inner_gaze_deg": -13.0,
        "min_lid_follow_fraction": 0.95})
    decision = app.derive_eye_look(REPO, manifest, [sweep])
    assert decision["status"] == app.REQUIRED and decision["evidence"] is None
    assert decision["refusals"] and "mismatch" in decision["refusals"][0]
    cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), None,
                  refusals=decision["refusals"])
    assert cert["result"] == cert_mod.REFUSED
    assert any("mismatch" in line for line in cert["refusals"])
    for gate in LIMIT_GATES:
        assert cert["gates"][gate]["status"] == PASS      # scored, not waived
        assert cert["gate_applicability"]["applied"] is False


def test_the_sweep_read_a_different_manifest_is_a_mismatch(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    other = tmp_path / "manifests" / "lord-z.json"
    decision = app.derive_eye_look(
        tmp_path, manifest, [_sweep(path, manifest_path=other.as_posix())])
    assert decision["status"] == app.REQUIRED
    assert decision["refusals"] and "not" in decision["refusals"][0]


def test_limit_facts_present_although_the_sweep_says_disabled_is_a_mismatch(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path, extra={"worst_outward_deg": 3.0})
    decision = app.derive_eye_look(REPO, manifest, [sweep])
    assert decision["status"] == app.REQUIRED and decision["refusals"]


# ------------------------------------------------------------ tampering

def _tamper_cases(block, tmp_path, path):
    changed = copy.deepcopy(block)
    yield "gate list widened to a geometry gate", dict(
        changed, gates=list(LIMIT_GATES) + ["eye_symmetry"])
    yield "evidence hash edited", dict(changed, evidence_sha256="0" * 64)
    yield "eye_look flipped in the block", dict(
        changed, eye_look={"enabled": True})
    yield "descriptor limits claimed measured", dict(
        changed, descriptor_limits_measured=True)
    yield "manifest sha edited", dict(
        changed, manifest=dict(changed["manifest"], sha256="1" * 64))
    yield "geometry gates no longer listed as enforced", dict(
        changed, independent_gates_still_enforced=[])


def test_a_tampered_evidence_block_is_rejected_and_the_gates_stay_required(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path)
    block = app.derive_eye_look(REPO, manifest, [sweep])["evidence"]
    for label, bad in _tamper_cases(block, tmp_path, path):
        problems = app.verify(bad, REPO, [sweep])
        assert problems, label
        cert = _issue(tmp_path, manifest, [sweep], _eyes_of(sweep), bad)
        assert cert["gate_applicability"]["applied"] is False, label
        assert cert["result"] == cert_mod.REFUSED, label
        assert any("REJECTED" in line for line in cert["refusals"]), label
        for gate in LIMIT_GATES:
            assert cert["gates"][gate]["status"] == UNMEASURED, label


def test_a_block_whose_manifest_was_edited_after_the_fact_is_rejected(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path)
    block = app.derive_eye_look(REPO, manifest, [sweep])["evidence"]
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["descriptor"]["eye_look"] = {"enabled": True, "limits": FULL_LIMITS}
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert any("no longer matches" in p
               for p in app.verify(block, REPO, [sweep]))


def test_a_valid_block_is_rejected_against_a_sweep_that_disagrees(tmp_path):
    manifest, path = _write_manifest(tmp_path, {"enabled": False})
    sweep = _sweep(path)
    block = app.derive_eye_look(REPO, manifest, [sweep])["evidence"]
    enabled_sweep = _sweep(path, enabled=True, limits=FULL_LIMITS)
    assert app.verify(block, REPO, [enabled_sweep])
    assert app.verify(block, REPO, [])


def test_with_not_applicable_refuses_gates_outside_the_allowed_set():
    from factory.motion.gates import ThresholdError
    _, motion = _pair()
    gate_set = motion.gate_set()
    with pytest.raises(ThresholdError):
        gate_set.with_not_applicable(
            [{"gate": "eye_symmetry", "why": "x"}], allowed=LIMIT_GATES)
    # the original is untouched
    assert "eye_worst_gaze" in gate_set.required
    assert gate_set.not_applicable.get("eye_worst_gaze") is None
