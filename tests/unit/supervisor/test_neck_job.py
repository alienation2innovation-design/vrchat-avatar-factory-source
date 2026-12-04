"""The neck-shoulders Supervisor job (rev 1 order R4): registered with the region dispatcher, one writer, a production run is never completed without a frozen torso."""
import json

import pytest

from factory.supervisor import neck_job, region_job


def test_region_dispatch_registers_the_neck_job_and_still_refuses_unknown_regions():
    assert region_job.implementation("neck-shoulders") == "factory.supervisor.neck_job"
    with pytest.raises(RuntimeError):
        region_job.implementation("head")


def test_steps_end_in_a_manifest_and_every_step_has_a_runner():
    assert neck_job.STEPS[0] == "preflight" and neck_job.STEPS[-1] == "manifest"
    assert set(neck_job.STEPS) == set(neck_job.RUNNERS)


def test_job_state_round_trips_and_a_resumed_job_skips_done_steps(tmp_path, monkeypatch):
    monkeypatch.setattr(neck_job, "JOBS", tmp_path)
    j = neck_job.Job("t1")
    j.state["steps"]["preflight"] = {"status": "DONE", "result": {"x": 1}}
    j.save()
    again = neck_job.Job("t1")
    assert again.done("preflight") and again.result("preflight") == {"x": 1} and not again.done("build")
    assert json.loads((tmp_path / "t1" / "state.json").read_text("utf-8"))["iteration"] == "t1"


def test_diagnostic_and_production_evidence_do_not_share_a_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(neck_job, "JOBS", tmp_path)
    d, p = neck_job.Job("a"), neck_job.Job("b")
    d.state["diagnostic"] = True
    assert neck_job.evidence_dir(d) != neck_job.evidence_dir(p) and "diagnostic" in str(neck_job.evidence_dir(d))
