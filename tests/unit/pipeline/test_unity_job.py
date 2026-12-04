"""tools/runtime_probe/unity_job.py: a missing completion marker means completion is UNCONFIRMED, never automatically a crash; a crash is named only on evidence; markers are bound to the run."""
import json

import pytest

from tools.runtime_probe import unity_job as U


def _done(d, status, code, **extra):
    (d / "DONE.json").write_text(json.dumps({"status": status, "exit_code": code, "closes_editor": True, **extra}), encoding="utf-8")


def test_a_marker_and_exit_zero_is_completed_and_the_editor_closing_is_intended(tmp_path):
    _done(tmp_path, "COMPLETED", 0)
    r = U.classify(tmp_path, returncode=0)
    assert r["status"] == "COMPLETED" and "on purpose" in r["cause"]


def test_a_failed_marker_or_a_disagreeing_exit_status_is_failed(tmp_path):
    _done(tmp_path, "FAILED", 1)
    assert U.classify(tmp_path)["status"] == "FAILED"
    d2 = tmp_path / "b"; d2.mkdir(); _done(d2, "COMPLETED", 0)
    assert U.classify(d2, returncode=3)["status"] == "FAILED"


LOG_CASES = [
    ("Assets\\X.cs(1,1): error CS1503: Argument 2", "COMPILE_ERROR", None),
    ("executeMethod class 'AFGarment' could not be found.", "COMPLETION_UNCONFIRMED", "METHOD_NOT_FOUND"),
    ("Safe Mode: Only loading a subset of assemblies", "COMPLETION_UNCONFIRMED", "SAFE_MODE"),
    ("Crash!!!\nSymNotFound", "CRASHED", "CONFIRMED_CRASH"),
    ("all quiet", "COMPLETION_UNCONFIRMED", "EXITED_WITHOUT_MARKER"),
]


@pytest.mark.parametrize("text,status,cause", LOG_CASES)
def test_no_marker_is_judged_from_the_log_and_exit_status(tmp_path, text, status, cause):
    log = tmp_path / "u.log"
    log.write_text(text, encoding="utf-8")
    r = U.classify(tmp_path, log_path=log, returncode=0)
    assert r["status"] == status and (cause is None or r["cause"] == cause), r


def test_a_native_crash_exit_code_timeout_and_cancel_are_each_their_own_outcome(tmp_path):
    assert U.classify(tmp_path, returncode=3221225477)["status"] == "CRASHED"
    assert U.classify(tmp_path, timed_out=True)["status"] == "TIMEOUT"
    assert U.classify(tmp_path, cancelled=True)["status"] == "CANCELLED"


def test_nothing_decides_it_means_no_evidence_not_a_crash(tmp_path):
    r = U.classify(tmp_path, returncode=None)
    assert r["status"] == "COMPLETION_UNCONFIRMED" and r["cause"] == "NO_EVIDENCE" and "crash" not in r["cause"].lower()
    assert U.classify(tmp_path, running=True)["cause"] == "STILL_RUNNING"
    assert U.classify(tmp_path, returncode=1)["cause"] == "NO_EVIDENCE"                      # a non-zero exit status alone does not say crash either


def test_a_controller_only_simulation_is_never_humanoid_runtime_evidence(tmp_path):
    _done(tmp_path, "COMPLETED", 0, scope=U.CONTROLLER_ONLY)
    r = U.classify(tmp_path, returncode=0)
    assert r["status"] == "COMPLETED" and r["scope"] == U.CONTROLLER_ONLY                    # the job did complete ...
    with pytest.raises(ValueError, match="CONTROLLER-ONLY"):
        U.require_humanoid_runtime_evidence(r)                                               # ... and is still not evidence about the avatar as the client runs it
    with pytest.raises(ValueError):
        U.require_humanoid_runtime_evidence({"controller_only_simulation": True})
    assert U.require_humanoid_runtime_evidence({"scope": "HUMANOID_EDITOR_POSE"})
