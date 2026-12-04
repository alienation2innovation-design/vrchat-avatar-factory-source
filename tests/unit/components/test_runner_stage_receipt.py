"""The STAGE receipt and the runner's FINAL receipt are two files.

record_not_live `stage_receipt_is_not_the_final_receipt`. Since the source
postflight moved to the shared launch boundary (`tools/lb_qa.run_stage`), a
Lord Z geometry stage must leave its receipt at `job["receipt"]` -- and the
runner used to put ITS OWN final receipt path there, then write that path
with an exclusive create. A stage that obeyed the postflight broke the
runner; a stage that did not was failed by the postflight. The two records
say different things: the stage's is what the child CLAIMS it consumed (a
pointer to a candidate and a proof), the runner's is what was ADOPTED.

The contract now:

  * `job["receipt"]` is `<staging>/stage-receipt.json`, the stage's;
  * the final receipt stays at `receipt_out`, outside the staging, and binds
    the stage receipt's path and sha256 plus the boundary's
    `source_postflight` verdict and problems;
  * no final receipt is written unless the stage result is ok AND the
    postflight verdict is PASS (NOT_APPLICABLE only for READ_ONLY work).

THE FULL-RUN REGRESSION drives `run_iteration` -> `production_producer` ->
the REAL `lb_qa.run_stage` -> the REAL `attest.spawn_blender` -> a REAL
Python child running the real `blender_scripts/_attest_child.py` bootstrap
and then a probe stage. Three things are substituted, each because the real
one does not exist in a tmp repo:

  * the capacity-1 lease (its canonical lock lives outside the tmp repo).
    The stub marks THIS process as holder in the lease module's own
    bookkeeping, so the real `transaction_env` mints the token and the real
    `parent_record` sees the lease held;
  * the Blender executable: at the one Popen inside `spawn_blender` the
    Blender flags are replaced by the Python interpreter running the same
    bootstrap. The child's pid, token and run id are real, so the real
    `attest.verify_paths` DERIVES the attestation;
  * host mode (`host=True`) is NOT used: it reports attestation UNPROVEN by
    design, and the runner refuses an unattested candidate, so a host-mode
    child can never reach a final receipt.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.chronicle import iteration as IT
from factory.components import runner as R
from factory.components.runner import IterationError, run_iteration
from factory.supervisor import attest
from factory.supervisor import lease as L
from lordz_synthetic import FakeGit, fake_producer, write_contract_tree
from tests.unit.chronicle.conftest import (
    git as _git,
    make_authority_repo,
    make_lord_z_package,
)

WORKTREE = Path(__file__).resolve().parents[3]
BOOTSTRAP = WORKTREE / attest.BOOTSTRAP
STAGE = "lord_z_component_stage"

#: The child. It reads the (stamped) job the launcher wrote, then does what
#: the test's plan says -- AFTER it starts, so the postflight's staleness
#: check sees real mtimes. The proof bytes come from the same builder the
#: sourcegate tests use.
PROBE = r'''
import json, pathlib, sys
args = sys.argv[1:]
job = json.loads(pathlib.Path(args[args.index("--job") + 1]).read_text(encoding="utf-8"))
staging = pathlib.Path(job["staging"])
plan = json.loads((staging.parent / (staging.name + ".probe-plan.json")).read_text(encoding="utf-8"))
from tests.unit.qa import proof_fixture as PF
files, receipt = PF.artifacts(job)
mode = plan["mode"]
if mode == "no_proof":
    receipt["source_consumption"].pop("proof")
    files = {"candidate.blend": files["candidate.blend"]}
if mode == "no_receipt":
    receipt = None
PF.write(job, files, receipt)
if mode == "collision":
    final = pathlib.Path(plan["final_receipt"])
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_text(json.dumps(receipt), encoding="utf-8")
sys.exit(0)
'''


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _Lease:
    """The capacity-1 lease, held in the lease module's own bookkeeping."""

    def __init__(self, repo_root, resource=L.BLENDER, *, holder=None, **_k):
        self.resource = resource
        self.holder = holder or "test"
        self.held = True

    def __enter__(self):
        L._HELD[self.resource] = 1
        L._HOLDER[self.resource] = f"{self.holder}:{uuid.uuid4().hex[:12]}"
        return self

    def __exit__(self, *_a):
        L._HELD.pop(self.resource, None)
        L._HOLDER.pop(self.resource, None)
        return False


@pytest.fixture
def repo(tmp_path):
    root = make_authority_repo(tmp_path / "repo")
    make_lord_z_package(root)
    package = root / "avatar-projects" / "lord-z" / "PROJECT.json"
    doc = json.loads(package.read_text(encoding="utf-8"))
    # the runner's action, registered as a geometry writer so the boundary
    # REQUIRES a stage receipt and a proof
    doc["writers"]["author-component"] = dict(doc["writers"]["cuff-source-pilot"])
    package.write_text(json.dumps(doc), encoding="utf-8")
    write_contract_tree(root)
    pin = root / "contracts" / "components" / "lord-z" / "source-import.json"
    pin.write_text(json.dumps({
        "schema": "af-lord-z-source-import-pin/1",
        "package_path": "builds/_components/lord-z/lord-z-full-rebuild-v1/source/abc",
        "package_digest": "1" * 64,
        "sources": [{"source_id": "meshy-full-body/model.glb", "sha256": "5" * 64}],
    }), encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "runner fixture")
    plan = IT.open_iteration(root, "lord-z", kind="plan", subject="runner",
                             scope="i000 full run", source_sha256=IT.NONE_SOURCE,
                             actions=["author-component"])
    IT.open_iteration(root, "lord-z", kind="writer", subject="w",
                      parent=plan["iteration_id"])
    return root


@pytest.fixture
def launch(repo, tmp_path, monkeypatch):
    """The REAL boundary, pointed at the probe and at the tmp repo."""
    from tools import lb_qa
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    (stage_dir / f"{STAGE}.py").write_text(PROBE, encoding="utf-8")
    monkeypatch.setattr(lb_qa, "WriterLease", _Lease)
    monkeypatch.setattr(lb_qa, "blender_exe", lambda: "blender")

    real_popen = subprocess.Popen

    def python_for_blender(command, **kw):
        # [blender, --background, ..., --python, <bootstrap>, --, --af-stage, ...]
        return real_popen([sys.executable, str(BOOTSTRAP),
                           *command[command.index("--"):]], **kw)
    monkeypatch.setattr(attest, "subprocess", SimpleNamespace(
        Popen=python_for_blender, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))

    real = lb_qa.run_stage

    def run_stage(stage, passthrough, **kw):
        kw.update(quiet=True, repo_root=repo, stage_dir=stage_dir)
        return real(stage, passthrough, **kw)
    monkeypatch.setattr(lb_qa, "run_stage", run_stage)
    return lb_qa


def _paths(repo, run_id):
    staging = (repo / "builds" / "_components" / "lord-z" / "lord-z-full-rebuild-v1"
               / ".incoming" / run_id)
    final = repo / "builds" / "_avatar" / "lord-z" / "runs" / run_id / "iteration-receipt.json"
    return staging, final


def _run(repo, run_id, mode, **kw):
    staging, final = _paths(repo, run_id)
    staging.parent.mkdir(parents=True, exist_ok=True)
    (staging.parent / f"{staging.name}.probe-plan.json").write_text(
        json.dumps({"mode": mode, "final_receipt": str(final)}), encoding="utf-8")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"
    receipt = run_iteration(plan, "i000", source, staging=staging, receipt_out=final,
                            repo_root=repo, **kw)
    return receipt, staging, final


# --- the full run -----------------------------------------------------------------

def test_a_full_i000_run_writes_two_receipts_and_binds_the_stage_one(repo, launch):
    """run_iteration -> production_producer -> lb_qa.run_stage -> a real child."""
    receipt, staging, final = _run(repo, "full", "valid")
    stage_receipt = staging / R.STAGE_RECEIPT_NAME

    assert final.is_file() and stage_receipt.is_file()
    assert final.resolve() != stage_receipt.resolve()
    doc = json.loads(final.read_text(encoding="utf-8"))
    stage_doc = json.loads(stage_receipt.read_text(encoding="utf-8"))
    assert stage_doc["action"] == "author-component"      # the child's own claim
    assert doc["schema"] == R.RECEIPT_SCHEMA               # the runner's adoption
    assert doc["stage_receipt"] == {
        "path": stage_receipt.relative_to(repo).as_posix(),
        "sha256": _sha(stage_receipt)}
    assert doc["source_postflight"] == {"verdict": "PASS", "problems": []}
    assert doc["stage_derivation"] == "SOURCE_SURFACE_RETOPOLOGY"
    assert doc["transaction_attestation"] == "PASS"        # derived, not asserted
    assert doc["candidate_sha256"] == _sha(staging / "candidate.blend")
    assert doc["candidate_sha256"] == stage_doc["candidate"]["sha256"]
    assert doc["producer"]["returncode"] == 0
    # the member walk rehashes the stage receipt too
    assert doc["members"][R.STAGE_RECEIPT_NAME]["sha256"] == _sha(stage_receipt)
    assert R.load_receipt(final, repo_root=repo, require_staging=True).sha256 == _sha(final)
    assert receipt.path == final


# --- negatives --------------------------------------------------------------------

@pytest.mark.record_not_live
def test_stage_receipt_is_not_the_final_receipt__exit_zero_without_a_stage_receipt(
        repo, launch):
    """The child exits 0 and writes a candidate and a proof, but no receipt."""
    with pytest.raises(IterationError, match="source postflight is 'FAIL'") as caught:
        _run(repo, "noreceipt", "no_receipt")
    assert "supplied no receipt" in str(caught.value)
    staging, final = _paths(repo, "noreceipt")
    assert not final.exists()
    assert (staging / "candidate.blend").is_file(), "partial output is preserved"


@pytest.mark.record_not_live
def test_stage_receipt_is_not_the_final_receipt__a_stage_receipt_without_its_proof(
        repo, launch):
    with pytest.raises(IterationError, match="source postflight is 'FAIL'") as caught:
        _run(repo, "noproof", "no_proof")
    assert "proof" in str(caught.value)
    assert not _paths(repo, "noproof")[1].exists()


@pytest.mark.record_not_live
def test_stage_receipt_is_not_the_final_receipt__a_stage_that_writes_the_final_path(
        repo, launch):
    """The OLD collision, reproduced on purpose: a valid stage receipt AND a
    copy at the runner's final path. The job no longer names that path, so a
    stage can only get there by knowing it; the runner refuses to adopt it
    rather than crash on its exclusive create -- and never overwrites it."""
    staging, final = _paths(repo, "collide")
    with pytest.raises(IterationError, match="something other than this runner"):
        _run(repo, "collide", "collision")
    assert json.loads(final.read_text(encoding="utf-8"))["action"] == "author-component", \
        "the foreign file is left as found"
    assert (staging / R.STAGE_RECEIPT_NAME).is_file()


def test_the_job_names_the_stage_receipt_inside_the_staging(repo, tmp_path):
    """By construction: the path the stage is told to write is not receipt_out."""
    seen = {}

    def spy(job):
        seen.update(job)
        return fake_producer(job)
    staging, final = _paths(repo, "spy")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"
    run_iteration(plan, "i000", source, staging=staging, receipt_out=final,
                  repo_root=repo, producer=spy, git=FakeGit())
    assert Path(seen["receipt"]) == staging / R.STAGE_RECEIPT_NAME
    assert Path(seen["receipt"]) != final
    assert seen["operation_id"], "the postflight ties a receipt to its launch by it"


def test_a_final_receipt_inside_the_staging_is_refused_before_the_producer(repo):
    calls = []
    staging, _final = _paths(repo, "inside")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"
    for inside in (staging / R.STAGE_RECEIPT_NAME, staging / "sub" / "final.json"):
        with pytest.raises(IterationError, match="inside the staging"):
            run_iteration(plan, "i000", source, staging=staging, receipt_out=inside,
                          repo_root=repo, producer=calls.append, git=FakeGit())
    assert calls == [] and not staging.exists()


def test_a_pre_existing_final_receipt_is_still_refused(repo, launch):
    staging, final = _paths(repo, "exists")
    final.parent.mkdir(parents=True, exist_ok=True)
    final.write_text("{}", encoding="utf-8")
    with pytest.raises(IterationError, match="already exists; a retry uses a fresh namespace"):
        _run(repo, "exists", "valid")
    assert not staging.exists(), "nothing was launched"


# --- the runner's own reading of the boundary result (no child) -----------------

def _producer_returning(**overrides):
    def producer(job):
        result = fake_producer(job)
        result.update(overrides)
        return result
    return producer


@pytest.mark.record_not_live
def test_stage_receipt_is_not_the_final_receipt__a_result_with_no_postflight(repo):
    """ok + attestation PASS, and no boundary verdict at all: not adopted."""
    staging, final = _paths(repo, "nopf")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"

    def bare(job):
        result = fake_producer(job)
        result.pop("source_postflight", None)
        return result
    with pytest.raises(IterationError, match="source postflight is None"):
        run_iteration(plan, "i000", source, staging=staging, receipt_out=final,
                      repo_root=repo, producer=bare, git=FakeGit())
    assert not final.exists()


@pytest.mark.parametrize("verdict", ["NOT_RUN", "NOT_APPLICABLE", "FAIL"])
def test_a_non_pass_postflight_writes_no_final_receipt(repo, verdict):
    staging, final = _paths(repo, f"v-{verdict}")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"
    producer = _producer_returning(
        source_postflight={"verdict": verdict, "problems": ["p"]},
        derivation="SOURCE_SURFACE_RETOPOLOGY")
    with pytest.raises(IterationError, match="source postflight"):
        run_iteration(plan, "i000", source, staging=staging, receipt_out=final,
                      repo_root=repo, producer=producer, git=FakeGit())
    assert not final.exists()


def test_not_applicable_is_accepted_only_for_read_only_work(repo):
    staging, final = _paths(repo, "ro")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"
    producer = _producer_returning(
        source_postflight={"verdict": "NOT_APPLICABLE", "problems": []},
        derivation="READ_ONLY")
    receipt = run_iteration(plan, "i000", source, staging=staging, receipt_out=final,
                            repo_root=repo, producer=producer, git=FakeGit())
    doc = receipt.document
    assert doc["source_postflight"]["verdict"] == "NOT_APPLICABLE"
    assert doc["stage_derivation"] == "READ_ONLY"


@pytest.mark.record_not_live
def test_stage_receipt_is_not_the_final_receipt__a_pass_claim_with_no_stage_file(repo):
    """A producer that reports postflight PASS for geometry work but left no
    stage receipt: the runner has nothing to bind, so nothing is adopted."""
    staging, final = _paths(repo, "claim")
    plan = repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"
    source = repo / "contracts" / "components" / "lord-z" / "source-import.json"

    def claims(job):
        result = fake_producer(job)
        Path(job["receipt"]).unlink()
        return result
    with pytest.raises(IterationError, match="no stage receipt"):
        run_iteration(plan, "i000", source, staging=staging, receipt_out=final,
                      repo_root=repo, producer=claims, git=FakeGit())
    assert not final.exists()
