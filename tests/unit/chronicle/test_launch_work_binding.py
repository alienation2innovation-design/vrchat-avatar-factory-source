"""The job that reaches Blender must EQUAL the canonical work the plan bound.

Gary 2026-09-25: region, derivation, construction path/hash, objects,
appearance sources and acceptance -- all of it. The Blender stage reads the
construction path and appearance sources FROM THE JOB, so a job that agreed
with the package only on the construction sha256 and objects could hand the
stage a different path, another appearance source or no acceptance at all
and still pass the gate. `iteration.job_expectations` now re-derives the
work from the package and refuses the first field that differs, through ONE
normaliser (`project.canonical_work`); `stamp_work` is the only way a job
builder sets those fields, and it never overwrites.

Each boundary is driven through its production entrypoint with the thing
that would do damage replaced by a tripwire; every negative asserts the
tripwire never fired, and every boundary keeps a positive control.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import project as P
from factory.chronicle import iteration as IT
from tests.unit.chronicle.conftest import make_lord_z_package

LINEAGE = "lord-z-full-rebuild-v1"
PILOT = "cuff-source-pilot"


class Tripwire(Exception):
    pass


def trip(*a, **k):
    raise Tripwire("reached")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def repo(authority_repo):
    make_lord_z_package(authority_repo)
    return authority_repo


def _subject(repo):
    data = b"BLEND:subject"
    (repo / "subject.blend").write_bytes(data)
    return _sha(data)


def _open(repo, sha, actions=(PILOT,)):
    plan = IT.open_iteration(repo, "lord-z", kind="plan", subject="s", scope="pilot",
                             source_sha256=sha, actions=list(actions))
    return IT.open_iteration(repo, "lord-z", kind="writer", subject="w",
                             parent=plan["iteration_id"])


def _bare(sha, action=PILOT, **extra):
    job = {"schema": "af-lord-z-blender-job/1", "avatar_id": "lord-z", "action": action,
           "lineage_id": LINEAGE, "subject": {"path": "subject.blend", "sha256": sha}}
    job.update(extra)
    return job


def _require(repo, job):
    return IT.require_open(repo, "lord-z", kind="writer",
                           expect=IT.job_expectations(repo, job))


# --- stamp_work / job_work ------------------------------------------------------

def test_stamp_work_sets_exactly_the_canonical_work(repo):
    sha = _subject(repo)
    job = IT.stamp_work(repo, _bare(sha))
    work = IT.job_work(repo, "lord-z", PILOT, subject_sha256=sha)
    assert sorted(work) == ["acceptance", "appearance_authority", "construction_source", "derivation", "region"]
    assert work["appearance_authority"] is None
    assert {k: job[k] for k in work} == work
    assert work == P.canonical_work(work)
    assert work["acceptance"]["correspondence"]["min_face_interior_samples"] >= 1
    assert [a["id"] for a in work["construction_source"]["appearance_sources"]] == ["master"]


def test_stamp_work_is_idempotent_and_leaves_the_rest_alone(repo):
    sha = _subject(repo)
    once = IT.stamp_work(repo, _bare(sha, operation_id="op-1"))
    assert IT.stamp_work(repo, once) == once
    assert once["operation_id"] == "op-1"


@pytest.mark.parametrize("field,value", [
    ("region", "upper-arms-elbows"),
    ("derivation", "SOURCE_SURFACE_TRANSFER"),
    ("construction_source", {"id": "arm", "path": "sources/other.blend",
                             "sha256": _sha(b"arm source"),
                             "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
                             "appearance_sources": []}),
    ("acceptance", None),
])
def test_stamp_work_never_overwrites_a_conflicting_field(repo, field, value):
    sha = _subject(repo)
    with pytest.raises(IT.IterationError, match=field):
        IT.stamp_work(repo, _bare(sha, **{field: value}))


def test_stamp_work_refuses_an_unregistered_action(repo):
    with pytest.raises(IT.IterationError, match="default-deny"):
        IT.stamp_work(repo, _bare(_subject(repo), action="never-registered"))


# --- job_expectations: the job must CARRY its work, and it must EQUAL it -------

def test_a_stamped_job_passes_under_a_plan_that_binds_it(repo):
    """Positive control."""
    sha = _subject(repo)
    _open(repo, sha)
    doc = _require(repo, IT.stamp_work(repo, _bare(sha)))
    assert doc["kind"] == "writer"


@pytest.mark.parametrize("field", IT.WORK_FIELDS)
def test_a_job_that_does_not_carry_its_work_refuses(repo, field):
    sha = _subject(repo)
    job = IT.stamp_work(repo, _bare(sha))
    job.pop(field)
    with pytest.raises(IT.IterationError, match=f"does not carry its work: {field}"):
        IT.job_expectations(repo, job)


def _mutated(repo, edit):
    sha = _subject(repo)
    _open(repo, sha)
    job = IT.stamp_work(repo, _bare(sha))
    edit(job)
    return job


@pytest.mark.record_not_live
def test_a_substituted_appearance_path_refuses(repo):
    """record_not_live `declared_consumption_is_not_proof`: the sha still
    matches, the path the stage will open does not."""
    def edit(job):
        job["construction_source"]["appearance_sources"][0]["path"] = "sources/other.blend"
    with pytest.raises(IT.IterationError, match="appearance_sources"):
        IT.job_expectations(repo, _mutated(repo, edit))


def test_a_substituted_appearance_sha_refuses(repo):
    def edit(job):
        job["construction_source"]["appearance_sources"][0]["sha256"] = _sha(b"another source")
    with pytest.raises(IT.IterationError, match="appearance_sources"):
        IT.job_expectations(repo, _mutated(repo, edit))


def test_an_added_appearance_source_refuses(repo):
    def edit(job):
        job["construction_source"]["appearance_sources"].append(
            {"id": "other", "path": "sources/other.blend", "sha256": _sha(b"another source")})
    with pytest.raises(IT.IterationError, match="appearance_sources"):
        IT.job_expectations(repo, _mutated(repo, edit))


def test_a_different_construction_path_with_the_same_sha_refuses(repo):
    def edit(job):
        job["construction_source"]["path"] = "sources/other.blend"
    with pytest.raises(IT.IterationError, match="construction source.*path|path.*construction source"):
        IT.job_expectations(repo, _mutated(repo, edit))


@pytest.mark.parametrize("field,value", [
    ("region", "upper-arms-elbows"),
    ("derivation", "EXACT_SOURCE_EXTRACTION"),
])
def test_a_different_region_or_derivation_in_the_job_refuses(repo, field, value):
    with pytest.raises(IT.IterationError, match=field):
        IT.job_expectations(repo, _mutated(repo, lambda j: j.update({field: value})))


def test_a_loosened_acceptance_in_the_job_refuses(repo):
    def edit(job):
        job["acceptance"]["correspondence"]["candidate_to_source"]["p99_mm"] = 50.0
    with pytest.raises(IT.IterationError, match="acceptance"):
        IT.job_expectations(repo, _mutated(repo, edit))


def test_a_reworded_acceptance_meaning_in_the_job_refuses(repo):
    def edit(job):
        job["acceptance"]["correspondence"]["meaning"] = "one-way distance, rims excluded"
    with pytest.raises(IT.IterationError, match="acceptance"):
        IT.job_expectations(repo, _mutated(repo, edit))


# --- the plan binding: a package edit AFTER the plan opened refuses -------------

def _edit_package(repo, edit):
    path = repo / "avatar-projects" / "lord-z" / "PROJECT.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    edit(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


def test_an_acceptance_edited_in_the_package_since_the_plan_refuses(repo):
    sha = _subject(repo)
    _open(repo, sha)
    _require(repo, IT.stamp_work(repo, _bare(sha)))            # positive control

    def loosen(doc):
        doc["writers"][PILOT]["acceptance"]["correspondence"]["source_to_candidate"]["max_mm"] = 9.0
    _edit_package(repo, loosen)
    with pytest.raises(IT.IterationError, match="acceptance"):
        _require(repo, IT.stamp_work(repo, _bare(sha)))


def test_an_appearance_path_moved_in_the_package_since_the_plan_refuses(repo):
    """Same bytes, moved: the plan bound the path the stage would open."""
    sha = _subject(repo)
    _open(repo, sha)
    moved = repo / "sources" / "moved" / "master.blend"
    moved.parent.mkdir()
    moved.write_bytes((repo / "sources" / "master.blend").read_bytes())

    def move(doc):
        for s in doc["sources"]:
            if s["id"] == "master":
                s["path"] = "sources/moved/master.blend"
    _edit_package(repo, move)
    with pytest.raises(IT.IterationError, match="appearance_sources"):
        _require(repo, IT.stamp_work(repo, _bare(sha)))


# --- tools/lb_qa.py run_stage: refused before the lease and the spawn -----------

def _job_file(repo, job, name="job.json"):
    path = Path(repo) / name
    path.write_text(json.dumps(job), encoding="utf-8")
    return path


@pytest.fixture
def armed(monkeypatch):
    """The lease is taken before any spawn (host or Blender), so tripping it
    -- and the Blender spawn behind it -- proves nothing was launched. The
    gate itself reads git through subprocess, so that is left alone."""
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "WriterLease", trip)
    monkeypatch.setattr(lb_qa.attest, "spawn_blender", trip)
    return lb_qa


def test_lb_qa_refuses_a_substituted_appearance_before_the_lease(repo, armed):
    sha = _subject(repo)
    _open(repo, sha)
    job = IT.stamp_work(repo, _bare(sha))
    job["construction_source"]["appearance_sources"][0]["sha256"] = _sha(b"another source")
    with pytest.raises(SystemExit, match="REFUSED.*appearance_sources"):
        armed.run_stage("lord_z_component_stage", ["--job", str(_job_file(repo, job))],
                        repo_root=repo)
    assert not (repo / "builds" / "_attest").exists()


def test_lb_qa_refuses_a_job_without_acceptance_before_the_lease(repo, armed):
    sha = _subject(repo)
    _open(repo, sha)
    job = IT.stamp_work(repo, _bare(sha))
    job.pop("acceptance")
    with pytest.raises(SystemExit, match="does not carry its work: acceptance"):
        armed.run_stage("lord_z_component_stage", ["--job", str(_job_file(repo, job))],
                        repo_root=repo)


def test_lb_qa_reaches_the_lease_with_the_canonical_work(repo, armed):
    """Positive control."""
    sha = _subject(repo)
    _open(repo, sha)
    job = IT.stamp_work(repo, _bare(sha))
    with pytest.raises(Tripwire):
        armed.run_stage("lord_z_component_stage", ["--job", str(_job_file(repo, job))],
                        repo_root=repo)


# --- factory/components/runner.py production_producer: before the job file ------

def _producer_job(repo, sha, **extra):
    job = _bare(sha, repo_root=str(repo), staging=str(repo / "st" / "i000"),
                receipt=str(repo / "st" / "receipt.json"), operation_id="op-1")
    job.update(extra)
    return job


def test_production_producer_refuses_a_substituted_appearance_before_the_job_file(
        repo, monkeypatch):
    from factory.components import runner
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "run_stage", trip)
    sha = _subject(repo)
    _open(repo, sha)
    job = _producer_job(repo, sha)
    work = IT.job_work(repo, "lord-z", PILOT, subject_sha256=sha)
    work["construction_source"]["appearance_sources"][0]["path"] = "sources/other.blend"
    job["construction_source"] = work["construction_source"]
    with pytest.raises(IT.IterationError, match="construction_source"):
        runner.production_producer(job)
    assert not (repo / "st").exists()


def test_production_producer_stamps_the_work_it_writes(repo, monkeypatch):
    """Positive control: the job file the stage reads carries the work."""
    from factory.components import runner
    from tools import lb_qa
    monkeypatch.setattr(lb_qa, "run_stage", trip)
    sha = _subject(repo)
    _open(repo, sha)
    with pytest.raises(Tripwire):
        runner.production_producer(_producer_job(repo, sha))
    written = json.loads((repo / "st" / "i000.job.json").read_text(encoding="utf-8"))
    assert {k: written[k] for k in IT.WORK_FIELDS} == \
        IT.job_work(repo, "lord-z", PILOT, subject_sha256=sha)
