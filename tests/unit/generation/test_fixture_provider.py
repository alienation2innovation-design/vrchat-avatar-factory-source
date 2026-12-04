"""The fixture provider: proof that the abstraction closes with no GPU."""

from __future__ import annotations

import pytest

from factory.generation import registry
from factory.generation.contracts import (
    Budget,
    GenerationManifest,
    GenerationMode,
    GenerationRefusal,
    RefusalCode,
    Subject,
    file_digest,
)
from factory.generation.job import JobRunner, JobState
from factory.generation.lease import GpuLease
from factory.generation.providers.fixture import FixtureConfig, FixtureProvider

from .helpers import FIXTURE_MESH_SHA256, make_request


def runner_for(provider, tmp_path, **kwargs):
    return JobRunner(provider, out_root=tmp_path / "out",
                     lease=GpuLease("task-fixture", root=tmp_path / "_gpu"),
                     **kwargs)


# ---------------------------------------------------------------------
# The round trip
# ---------------------------------------------------------------------


def test_round_trip_submit_poll_collect(tmp_path, fixture_mesh):
    provider = FixtureProvider()
    runner = runner_for(provider, tmp_path)
    request = make_request()

    job = runner.submit(request)
    assert job.state in (JobState.QUEUED, JobState.RUNNING)
    runner.wait(job, timeout=30)
    assert runner.poll(job).state is JobState.SUCCEEDED, job.error

    result = runner.collect(job)
    assert len(result.candidates) == 1
    candidate = result.candidates[0]

    # The mesh that came out is byte-for-byte the committed fixture.
    assert candidate.mesh_sha256 == FIXTURE_MESH_SHA256
    assert file_digest(fixture_mesh) == FIXTURE_MESH_SHA256
    assert candidate.mesh_path.is_file()
    assert file_digest(candidate.mesh_path) == candidate.mesh_sha256


def test_the_candidate_carries_the_provenance_that_cannot_be_backfilled(
        tmp_path, fixture_mesh):
    request = make_request()
    runner = runner_for(FixtureProvider(), tmp_path)
    job = runner.submit(request)
    runner.wait(job, timeout=30)
    candidate = runner.collect(job).candidates[0]

    assert candidate.seed == request.seed
    assert candidate.generator_params_digest == request.params_digest()
    assert candidate.reference_pack_digest == request.reference_pack.pack_digest
    assert candidate.reference_views_used == request.reference_pack.view_ids
    assert (candidate.excluded_views_proven_absent
            == request.reference_pack.excluded_view_digests)
    assert candidate.exclusion_proven is True
    assert candidate.weights_digests
    assert candidate.licence_key == "afgen-fixture-internal"
    assert candidate.commercial_use_cleared is False
    assert candidate.usable_as_training_data is False


def test_the_fixture_provider_never_claims_determinism(tmp_path,
                                                       fixture_mesh):
    """It IS byte-stable, and it still declares False. `deterministic`
    is a claim about a generator, and a stand-in must not train callers
    to expect one."""
    runner = runner_for(FixtureProvider(), tmp_path)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    candidate = runner.collect(job).candidates[0]
    assert candidate.deterministic is False
    assert candidate.determinism_evidence is None
    assert FixtureProvider().capabilities().deterministic is False


def test_geometry_facts_are_read_from_the_file_not_asserted(tmp_path,
                                                            fixture_mesh):
    runner = runner_for(FixtureProvider(), tmp_path)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    candidate = runner.collect(job).candidates[0]
    # The wave design contract states 684 verts / 1352 faces.
    assert candidate.vert_count == 684
    assert candidate.face_count == 1352
    # 4 components while is_watertight is True: an importer that reads
    # watertight as "one solid" is wrong here, and that is the point.
    assert candidate.component_count == 4
    assert candidate.is_watertight is True


def test_nothing_is_normalized_yet_so_the_bbox_stays_unknown(tmp_path,
                                                             fixture_mesh):
    runner = runner_for(FixtureProvider(), tmp_path)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    candidate = runner.collect(job).candidates[0]
    assert candidate.bbox_m is None
    assert candidate.peak_vram_gb is None


def test_progress_is_reported_while_it_runs(tmp_path, fixture_mesh):
    runner = runner_for(FixtureProvider(FixtureConfig(steps=5)), tmp_path)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    fractions = [p.fraction for p in job.progress]
    assert len(fractions) >= 5
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0


def test_it_takes_the_lease_and_gives_it_back(tmp_path, fixture_mesh):
    lease = GpuLease("task-fixture", root=tmp_path / "_gpu")
    runner = JobRunner(FixtureProvider(), out_root=tmp_path / "out",
                       lease=lease)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    assert job.lease_released is True
    assert not lease.path.exists()


# ---------------------------------------------------------------------
# Budget and capability refusals
# ---------------------------------------------------------------------


def test_a_budget_it_cannot_honour_is_refused_not_truncated(tmp_path,
                                                            fixture_mesh):
    provider = FixtureProvider(FixtureConfig(typical_seconds=60.0,
                                             required_vram_gb=24.0))
    runner = runner_for(provider, tmp_path)
    job = runner.submit(make_request(
        budget=Budget(max_seconds=5.0, max_vram_gb=12.0, max_candidates=1)))
    assert job.state is JobState.REFUSED
    assert job.refusal is not None
    reasons = " | ".join(job.refusal.reasons)
    assert "max_seconds" in reasons and "max_vram_gb" in reasons
    assert len(job.refusal.reasons) == 2, "both breaches, in one pass"


def test_more_candidates_than_it_makes_is_refused(tmp_path, fixture_mesh):
    runner = runner_for(FixtureProvider(), tmp_path)
    job = runner.submit(make_request(
        budget=Budget(max_seconds=30.0, max_vram_gb=12.0, max_candidates=4)))
    assert job.state is JobState.REFUSED
    assert "at most 1 candidate" in " ".join(job.refusal.reasons)


def test_an_unsupported_mode_is_refused(tmp_path, fixture_mesh):
    from .helpers import make_pack
    provider = FixtureProvider()

    # single_image IS supported, given a pack with exactly one view.
    assert provider.validate(make_request(
        mode=GenerationMode.SINGLE_IMAGE,
        reference_pack=make_pack(
            view_ids=("front",),
            view_digests={"front": "a" * 64}))) == []

    runner = runner_for(provider, tmp_path)
    job = runner.submit(make_request(mode=GenerationMode.TEXT))
    assert job.state is JobState.REFUSED
    reasons = " ".join(job.refusal.reasons)
    assert "mode=text is not supported" in reasons
    assert "single_image, multi_view" in reasons


def test_a_missing_fixture_mesh_refuses_rather_than_inventing_one(tmp_path):
    provider = FixtureProvider(FixtureConfig(
        mesh_path=tmp_path / "does-not-exist.glb"))
    runner = runner_for(provider, tmp_path)
    job = runner.submit(make_request())
    assert job.state is JobState.REFUSED
    assert "fixture mesh is missing" in " ".join(job.refusal.reasons)


# ---------------------------------------------------------------------
# The failure paths, exercised rather than assumed
# ---------------------------------------------------------------------


def test_it_can_be_made_to_fail(tmp_path, fixture_mesh):
    runner = runner_for(FixtureProvider(FixtureConfig(fail_with="disk full")),
                        tmp_path)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    assert job.state is JobState.FAILED
    assert "disk full" in (job.error or "")
    assert job.lease_released is True


def test_it_can_be_made_to_refuse(tmp_path, fixture_mesh):
    runner = runner_for(FixtureProvider(FixtureConfig(
        refuse_with=("licence not cleared", "excluded reference detected"),
        refuse_code=RefusalCode.RIGHTS_NOT_CLEARED.value)), tmp_path)
    job = runner.submit(make_request())
    runner.wait(job, timeout=30)
    assert job.state is JobState.REFUSED
    assert job.refusal.code == RefusalCode.RIGHTS_NOT_CLEARED.value
    assert len(job.refusal.reasons) == 2


def test_it_can_be_made_to_hit_the_deadline(tmp_path, fixture_mesh):
    # typical_seconds must fit inside the budget, or the run is refused
    # up front and never reaches the deadline path at all.
    runner = runner_for(FixtureProvider(FixtureConfig(
        block_until_cancelled=True, typical_seconds=0.1)), tmp_path)
    job = runner.submit(make_request(
        budget=Budget(max_seconds=0.3, max_vram_gb=12.0, max_candidates=1)))
    runner.wait(job, timeout=30)
    assert job.state is JobState.FAILED
    assert job.error_type == "GenerationTimeout"
    assert job.lease_released is True


def test_a_candidate_mesh_is_never_overwritten(tmp_path, fixture_mesh):
    provider = FixtureProvider()
    runner = runner_for(provider, tmp_path)
    request = make_request()
    job = runner.submit(request)
    runner.wait(job, timeout=30)
    out_path = runner.collect(job).candidates[0].mesh_path

    from factory.generation.provider import ProviderContext
    ctx = ProviderContext(job_id=job.job_id, out_dir=out_path.parent,
                          deadline=None, clock=lambda: 0.0,
                          is_cancelled=lambda: False,
                          on_progress=lambda f, m: None)
    with pytest.raises(GenerationRefusal) as excinfo:
        provider.generate(request, ctx)
    assert "immutable" in " ".join(excinfo.value.reasons)


# ---------------------------------------------------------------------
# Through the registry, and into a manifest
# ---------------------------------------------------------------------


def test_the_whole_stack_runs_from_a_name(tmp_path, fixture_mesh):
    """Nothing above this line named a model: a string selected it."""
    provider = registry.create("fixture")
    assert isinstance(provider, FixtureProvider)
    runner = runner_for(provider, tmp_path)
    request = make_request()
    job = runner.submit(request)
    runner.wait(job, timeout=30)
    result = runner.collect(job)

    manifest = GenerationManifest(request=request, result=result,
                                  run_environment=provider.run_environment())
    digest = manifest.write(tmp_path / "generation_manifest.json")
    assert len(digest) == 64
    body = (tmp_path / "generation_manifest.json").read_text(encoding="utf-8")
    assert FIXTURE_MESH_SHA256 in body
    assert "approves" in body


def test_describe_reports_the_two_rights_gates_separately():
    described = FixtureProvider().describe()
    assert described["commercial_use_cleared"] is False
    assert described["usable_as_training_data"] is False
    assert described["licence_key"]
    assert described["capabilities"]["deterministic"] is False
