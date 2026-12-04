"""The source postflight runs at the SHARED launch boundary, on a real child.

`tools/lb_qa.run_stage` is the choke point every Lord Z Blender launch
passes (the components CLI's `_run_stage` and
`factory/components/runner.production_producer` both call it). A child
that exits 0 used to be a successful launch whatever it left behind; the
postflight ran only inside one wrapper (`_whole_character`), so the runner
and every other caller adopted a zero exit code as success.

These tests spawn a REAL Python child (host mode, a probe script in a
private stage dir). Only the capacity-1 lease is stubbed -- its canonical
lock lives outside this tmp repo -- and `transaction_env` with it, because
it refuses without that lease. The child writes exactly what the test's
plan tells it to, AFTER it starts, so the staleness check sees real mtimes.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from tests.unit.chronicle.conftest import make_lord_z_package
from tests.unit.qa import proof_fixture as PF

LINEAGE = "lord-z-full-rebuild-v1"
PILOT = "cuff-source-pilot"

PROBE = r'''
import json, pathlib, sys
args = sys.argv[1:]
job = json.loads(pathlib.Path(args[args.index("--job") + 1]).read_text(encoding="utf-8"))
staging = pathlib.Path(job["staging"])
plan = json.loads((staging.parent / "probe-plan.json").read_text(encoding="utf-8"))
for rel, hexed in plan["files"].items():
    path = staging / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes.fromhex(hexed))
if plan.get("receipt") is not None:
    path = pathlib.Path(job["receipt"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan["receipt"]), encoding="utf-8")
sys.exit(plan.get("exit", 0))
'''


class _Lease:
    held = True

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def repo(authority_repo):
    make_lord_z_package(authority_repo)
    return authority_repo


@pytest.fixture
def lbqa(monkeypatch, tmp_path):
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "WriterLease", _Lease)
    monkeypatch.setattr(lb_qa, "transaction_env", lambda: dict(os.environ))
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    for name in ("probe", "lord_z_component_stage"):
        (stage_dir / f"{name}.py").write_text(PROBE, encoding="utf-8")
    monkeypatch.setattr(lb_qa, "test_stage_dir", stage_dir, raising=False)
    return lb_qa


def _subject(repo):
    data = b"BLEND:subject"
    (repo / "subject.blend").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _authorised_job(repo, action=PILOT, avatar="lord-z", run="r1"):
    sha = _subject(repo)
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="s", scope="pilot",
                             source_sha256=sha, actions=[action])
    IT.open_iteration(repo, "lord-z", kind="writer", subject="w",
                      parent=plan["iteration_id"])
    job = {"schema": "af-lord-z-blender-job/1", "avatar_id": avatar, "action": action,
           "lineage_id": LINEAGE, "repo_root": str(repo),
           "subject": {"path": "subject.blend", "sha256": sha},
           "operation_id": f"lord-z-op-{run}",
           "staging": str(repo / "runs" / run / "staging"),
           "receipt": str(repo / "runs" / run / "evidence" / "receipt.json")}
    return IT.stamp_work(repo, job)


def _plan_child(job, files=None, receipt=None, exit_code=0):
    plan = {"files": {rel: data.hex() for rel, data in (files or {}).items()},
            "receipt": receipt, "exit": exit_code}
    path = Path(job["staging"]).parent / "probe-plan.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan), encoding="utf-8")


def _launch(lbqa, repo, job, stage="probe"):
    path = Path(job["staging"]).parent / "job.json"
    path.write_text(json.dumps(job), encoding="utf-8")
    return lbqa.run_stage(stage, ["--job", str(path)], host=True, quiet=True,
                          repo_root=repo, stage_dir=lbqa.test_stage_dir)


# --- lb_qa.run_stage -------------------------------------------------------------

def test_a_child_that_supplies_valid_proof_passes(repo, lbqa):
    """Positive control: a real child writes candidate + proof + receipt."""
    job = _authorised_job(repo)
    files, receipt = PF.artifacts(job)
    _plan_child(job, files, receipt)
    result = _launch(lbqa, repo, job)
    assert result["stage_returncode"] == 0
    assert result["source_postflight"] == {"verdict": "PASS", "problems": []}
    assert result["ok"] is True


@pytest.mark.record_not_live
def test_a_successful_child_that_supplies_no_receipt_fails_the_launch(repo, lbqa):
    """record_not_live `declared_consumption_is_not_proof`: exit 0 is the
    child's claim; it proves nothing was consumed."""
    job = _authorised_job(repo)
    _plan_child(job)
    result = _launch(lbqa, repo, job)
    assert result["stage_returncode"] == 0 and result["stage_outcome"] == "PASS"
    assert result["source_postflight"]["verdict"] == "FAIL"
    assert any("supplied no receipt" in p for p in result["source_postflight"]["problems"])
    assert result["ok"] is False


def test_a_successful_child_whose_receipt_has_no_proof_fails_the_launch(repo, lbqa):
    job = _authorised_job(repo)
    files, receipt = PF.artifacts(job)
    receipt["source_consumption"].pop("proof")
    _plan_child(job, {"candidate.blend": files["candidate.blend"]}, receipt)
    result = _launch(lbqa, repo, job)
    assert result["stage_returncode"] == 0
    assert result["source_postflight"]["verdict"] == "FAIL"
    assert any("proof" in p for p in result["source_postflight"]["problems"])
    assert result["ok"] is False


def test_a_receipt_left_by_an_earlier_run_fails_the_launch(repo, lbqa):
    """A complete receipt from an earlier operation sits at the path; the
    child writes nothing."""
    job = _authorised_job(repo)
    earlier = dict(job, operation_id="lord-z-op-earlier")
    files, receipt = PF.artifacts(earlier)
    PF.write(job, files, receipt)
    _plan_child(job)
    result = _launch(lbqa, repo, job)
    assert result["source_postflight"]["verdict"] == "FAIL"
    assert any("operation_id" in p for p in result["source_postflight"]["problems"])
    assert result["ok"] is False


def test_a_child_that_passes_nan_fails_the_launch(repo, lbqa):
    job = _authorised_job(repo)

    def poison(proof):
        proof["per_object"]["MeshyCuff_Left"]["samples"]["source_to_candidate_mm"][0] = float("nan")
    files, receipt = PF.artifacts(job, mutate_proof=poison)
    _plan_child(job, files, receipt)
    result = _launch(lbqa, repo, job)
    assert result["source_postflight"]["verdict"] == "FAIL"
    assert result["ok"] is False


def test_a_failing_child_is_not_postflighted(repo, lbqa):
    job = _authorised_job(repo)
    _plan_child(job, exit_code=3)
    result = _launch(lbqa, repo, job)
    assert result["stage_returncode"] == 3
    assert result["source_postflight"]["verdict"] == "NOT_RUN"
    assert result["ok"] is False


def test_a_read_only_child_needs_no_receipt(repo, lbqa):
    """READ_ONLY work consumes no source: the postflight is the no-blend rule."""
    job = _authorised_job(repo, action="fixture-read")
    _plan_child(job, {"notes/measure.json": b"{}"})
    result = _launch(lbqa, repo, job)
    assert result["source_postflight"] == {"verdict": "PASS", "problems": []}
    assert result["ok"] is True


def test_a_read_only_child_that_writes_a_blend_fails(repo, lbqa):
    job = _authorised_job(repo, action="fixture-read")
    _plan_child(job, {"out/candidate.blend": b"BLEND"})
    result = _launch(lbqa, repo, job)
    assert result["source_postflight"]["verdict"] == "FAIL"
    assert result["ok"] is False


def test_a_non_lord_z_stage_is_not_postflighted(repo, lbqa, tmp_path):
    job = {"avatar_id": "kairo", "staging": str(tmp_path / "k" / "staging"),
           "receipt": str(tmp_path / "k" / "receipt.json")}
    _plan_child(job)
    result = _launch(lbqa, repo, job)
    assert result["source_postflight"]["verdict"] == "NOT_APPLICABLE"
    assert result["ok"] is True


# --- tools/af/lord_z_components._whole_character reads the boundary's verdict ----

RECEIPT = ("evidence", "r1", "receipt.json")


def _components(repo, monkeypatch, stage_result):
    """The components CLI with its stage replaced by a fixed boundary result
    (the stand-in writes the receipt, as a stage would); everything before it
    -- the gate, the job builder's stamp -- is real."""
    import sys
    tools_af = str(Path(__file__).resolve().parents[3] / "tools" / "af")
    if tools_af not in sys.path:
        sys.path.insert(0, tools_af)
    import lord_z_components as CLI
    monkeypatch.setattr(CLI, "REPO_ROOT", repo)
    monkeypatch.setattr(CLI.SC, "load_census", lambda p: object())
    monkeypatch.setattr(CLI.C, "load_foundation", lambda root: object())

    def job(census, ev, staging, receipt, *, action, extra, **k):
        return CLI._stamp_work({"avatar_id": "lord-z", "action": action,
                                "lineage_id": LINEAGE, **extra}), ()

    def stage(*a, **k):
        path = repo.joinpath(*RECEIPT)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
        return dict(stage_result)
    monkeypatch.setattr(CLI, "_whole_character_job", job)
    monkeypatch.setattr(CLI, "_run_stage", stage)
    return CLI


def _forearm_launch(repo, CLI, capsys):
    sha = _subject(repo)
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="s", scope="audit",
                             source_sha256=sha, actions=["forearm-connector"])
    IT.open_iteration(repo, "lord-z", kind="writer", subject="w",
                      parent=plan["iteration_id"])
    rc = CLI.main(["forearm-connector", "--subject", str(repo / "subject.blend"),
                   "--census", str(repo / "census.json"), "--evidence-root", str(repo),
                   "--staging", str(repo / "staging" / "r1"),
                   "--receipt", str(repo.joinpath(*RECEIPT))])
    return rc, json.loads(capsys.readouterr().out)


_OK_STAGE = {"ok": True, "returncode": 0, "stage_returncode": 0,
             "transaction_attestation": "PASS"}


def test_the_components_wrapper_fails_closed_without_the_boundary_postflight(
        repo, monkeypatch, capsys):
    CLI = _components(repo, monkeypatch, _OK_STAGE)
    rc, out = _forearm_launch(repo, CLI, capsys)
    assert rc == 1 and out["result"] == "FAILED"
    assert "did not run the source postflight" in out["why"]


def test_the_components_wrapper_adopts_the_boundary_fail(repo, monkeypatch, capsys):
    stage = dict(_OK_STAGE, ok=False, source_postflight={
        "verdict": "FAIL", "problems": [
            "the stage exited 0 and supplied no receipt/consumption proof"]})
    CLI = _components(repo, monkeypatch, stage)
    rc, out = _forearm_launch(repo, CLI, capsys)
    assert rc == 1 and "source consumption not proved" in out["why"]
    assert out["source_consumption_problems"] == stage["source_postflight"]["problems"]


def test_the_components_wrapper_adopts_the_boundary_pass(repo, monkeypatch, capsys):
    """Positive control: the job the wrapper wrote carries the stamped work."""
    stage = dict(_OK_STAGE, source_postflight={"verdict": "PASS", "problems": []})
    CLI = _components(repo, monkeypatch, stage)
    rc, out = _forearm_launch(repo, CLI, capsys)
    assert rc == 0 and out["result"] == "EXTRACTED", out
    written = json.loads((repo / "staging" / "r1" / "job.json").read_text(encoding="utf-8"))
    assert written["derivation"] == "READ_ONLY" and written["acceptance"] is None


# --- runner.production_producer: the same boundary, through the runner ----------

@pytest.fixture
def producer(lbqa, repo, monkeypatch):
    """production_producer calls lb_qa.run_stage('lord_z_component_stage');
    route that REAL run_stage to the host probe instead of Blender."""
    from factory.components import runner
    real = lbqa.run_stage

    def host_run_stage(stage, passthrough, **kw):
        kw.update(host=True, quiet=True, repo_root=repo, stage_dir=lbqa.test_stage_dir)
        return real(stage, passthrough, **kw)
    monkeypatch.setattr(lbqa, "run_stage", host_run_stage)
    return runner.production_producer


def test_the_runner_adopts_nothing_from_a_child_that_supplies_no_proof(repo, producer):
    job = _authorised_job(repo)
    _plan_child(job)
    result = producer(job)
    assert result["stage_returncode"] == 0
    assert result["source_postflight"]["verdict"] == "FAIL"
    assert result["ok"] is False


def test_the_runner_passes_a_child_that_supplies_valid_proof(repo, producer):
    """Positive control."""
    job = _authorised_job(repo)
    files, receipt = PF.artifacts(job)
    _plan_child(job, files, receipt)
    result = producer(job)
    assert result["source_postflight"]["verdict"] == "PASS"
    assert result["ok"] is True
