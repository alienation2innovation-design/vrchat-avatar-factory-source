"""The demonstrated bypass: a writer iteration bound only product, lineage,
target and the parent subject's sha256, so a plan opened for one action
(the Meshy cuff transfer) authorised ANY Lord Z action -- wrist-separate-cuff
included -- on the same d45 subject.

A plan now binds, per action, the WORK the project package derives for it
(factory/avatar/project.py): region, derivation, construction-source path +
sha256, source objects, appearance sources. A job's work is re-derived from
the package at launch, never trusted from the job, and must equal what the
plan bound. Every refusal happens before Blender.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from factory.chronicle import lessons as L

D45 = "d45eec0c6493f864aa63cb0468d119d2f6cb4f42f1e491674f440e811696ef19"


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


from tests.unit.chronicle.conftest import make_lord_z_package as _package  # noqa: E402


@pytest.fixture
def repo(authority_repo):
    _package(authority_repo)
    return authority_repo


def _plan(repo, actions):
    return IT.open_iteration(repo, "lord-z", kind="plan", subject="fixture plan",
                             scope="fixture", source_sha256=D45, actions=list(actions))


def _writer(repo, plan):
    return IT.open_iteration(repo, "lord-z", kind="writer", subject="fixture writer",
                             parent=plan["iteration_id"])


def _job(action, **extra):
    job = {"avatar_id": "lord-z", "action": action, "subject": {"path": "x", "sha256": D45}}
    job.update(extra)
    return job


def _require(repo, job):
    """A job builder stamps the package's canonical work before the job file
    is written; the gate then re-derives it and compares."""
    job = IT.stamp_work(repo, job)
    return IT.require_open(repo, "lord-z", kind="writer", expect=IT.job_expectations(repo, job))


# --- the demonstrated bypass ------------------------------------------

@pytest.mark.record_not_live
def test_plan_authorizes_any_action__separate_cuff_under_a_transfer_plan(repo):
    """The regression Gary asked for: both name the same d45 parent."""
    _writer(repo, _plan(repo, ["meshy-cuff-transfer"]))
    _require(repo, _job("meshy-cuff-transfer"))               # positive control
    with pytest.raises(IT.IterationError, match="does not authorise action 'wrist-separate-cuff'"):
        _require(repo, _job("wrist-separate-cuff"))


def test_a_plan_opened_without_work_authorises_no_action(repo):
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="legacy", scope="legacy",
                             source_sha256=D45)
    _writer(repo, plan)
    with pytest.raises(IT.IterationError, match="binds no work"):
        _require(repo, _job("cuff-source-pilot"))


def test_a_lord_z_job_that_names_no_action_refuses(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    job = _job("cuff-source-pilot")
    del job["action"]
    with pytest.raises(IT.IterationError, match="names no action"):
        IT.job_expectations(repo, job)


def test_a_different_region_refuses(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    with pytest.raises(IT.IterationError, match="does not authorise action 'band-writer'"):
        _require(repo, _job("band-writer"))


def test_a_stale_construction_source_refuses_at_launch(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    (repo / "sources" / "arm-source.blend").write_bytes(b"edited")
    with pytest.raises(IT.IterationError, match="stale or wrong bytes"):
        IT.job_expectations(repo, _job("cuff-source-pilot"))


def test_a_job_claiming_other_objects_refuses(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    job = IT.stamp_work(repo, _job("cuff-source-pilot"))
    job["construction_source"]["objects"] = ["MeshyCuff_Left"]
    with pytest.raises(IT.IterationError, match="objects"):
        IT.job_expectations(repo, job)
    with pytest.raises(IT.IterationError, match="objects"):
        IT.stamp_work(repo, job)                       # never silently overwritten


def test_a_job_claiming_another_source_refuses(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    job = IT.stamp_work(repo, _job("cuff-source-pilot"))
    job["construction_source"]["sha256"] = _sha(b"another source")
    with pytest.raises(IT.IterationError, match="construction source"):
        IT.job_expectations(repo, job)


def test_a_different_derivation_in_the_package_since_the_plan_refuses(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    path = repo / "avatar-projects" / "lord-z" / "PROJECT.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["writers"]["cuff-source-pilot"]["derivation"] = "SOURCE_SURFACE_TRANSFER"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IT.IterationError, match="derivation"):
        _require(repo, _job("cuff-source-pilot"))


def test_a_refused_route_cannot_even_be_planned(authority_repo):
    _package(authority_repo, separate_status="REFUSED")
    with pytest.raises(IT.IterationError, match="REFUSED"):
        _plan(authority_repo, ["wrist-separate-cuff"])


def test_a_read_only_action_needs_its_own_binding(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot"]))
    with pytest.raises(IT.IterationError, match="does not authorise action 'pose-crossing-audit'"):
        _require(repo, _job("pose-crossing-audit"))


def test_one_plan_may_bind_the_pilot_and_its_read_only_audit(repo):
    _writer(repo, _plan(repo, ["cuff-source-pilot", "pose-crossing-audit"]))
    _require(repo, _job("cuff-source-pilot"))
    _require(repo, _job("pose-crossing-audit"))


# --- wired into the launchers, before Blender -------------------------

def test_the_components_launcher_refuses_the_bypass_before_run_stage(monkeypatch, repo):
    from tools.af import lord_z_components as LZ

    def forbidden(*a, **k):
        raise AssertionError("run_stage was reached")

    monkeypatch.setattr(LZ, "_run_stage", forbidden, raising=False)
    _writer(repo, _plan(repo, ["meshy-cuff-transfer"]))
    with pytest.raises(IT.IterationError, match="does not authorise action 'wrist-separate-cuff'"):
        LZ.require_writer_iteration(repo, source_sha256=D45, action="wrist-separate-cuff")


def test_lb_qa_applies_to_a_lord_z_stage_whose_job_names_no_product(tmp_path, repo):
    from tools import lb_qa
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"action": "wrist-separate-cuff"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="REFUSED"):
        lb_qa.require_lord_z_authority("lord_z_arm_extract", ["--job", str(job)], repo_root=repo)
