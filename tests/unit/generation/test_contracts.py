"""The frozen generation contract."""

from __future__ import annotations

import pytest

from factory.generation.contracts import (
    Budget,
    CandidateArtifact,
    GenerationError,
    GenerationManifest,
    GenerationMode,
    GenerationRefusal,
    GenerationRequest,
    GenerationResult,
    ReferencePackRef,
    RefusalCode,
    RefusalRecord,
    RunEnvironment,
    Subject,
    canonical_json,
)

from .helpers import (
    EXCLUDED_DIGEST,
    PACK_DIGEST,
    VIEW_FRONT_DIGEST,
    make_candidate,
    make_pack,
    make_request,
    request_mapping,
)


# ---------------------------------------------------------------------
# All errors at once
# ---------------------------------------------------------------------


def test_missing_required_fields_are_all_reported_at_once():
    payload = {"seed": 7}
    errors = GenerationRequest.check_mapping(payload)
    missing = {e.split(":")[0] for e in errors if "required field" in e}
    assert missing == {"request_id", "reference_pack", "mode", "subject",
                       "params", "budget"}, errors


def test_from_mapping_refuses_with_every_reason_not_the_first():
    payload = request_mapping(
        request_id="Not A Valid Id",
        seed=-1,
        mode="sculpt",
        subject="torso",
        params={"fixture": "steps=2"},
    )
    with pytest.raises(GenerationRefusal) as excinfo:
        GenerationRequest.from_mapping(payload)
    reasons = excinfo.value.reasons
    assert excinfo.value.code == RefusalCode.INVALID_REQUEST.value
    joined = " | ".join(reasons)
    for expected in ("request_id", "seed", "mode", "subject", "params"):
        assert expected in joined, joined
    assert len(reasons) >= 5, reasons


@pytest.mark.parametrize("dropped", list(GenerationRequest.REQUIRED_FIELDS))
def test_dropping_any_single_required_field_reports_it_and_does_not_crash(
        dropped):
    """Validation of a partial payload must never raise on its way to
    telling the caller what is wrong."""
    payload = request_mapping()
    del payload[dropped]
    errors = GenerationRequest.check_mapping(payload)
    assert f"{dropped}: required field is missing" in errors, errors
    with pytest.raises(GenerationRefusal):
        GenerationRequest.from_mapping(payload)


def test_a_missing_scalar_still_reports_the_other_scalars_violations():
    payload = request_mapping(seed=-1)
    del payload["request_id"]
    errors = GenerationRequest.check_mapping(payload)
    assert "request_id: required field is missing" in errors
    assert any("seed" in e and "[0, 2**32)" in e for e in errors), errors


def test_unknown_field_is_an_error_not_silently_dropped():
    errors = GenerationRequest.check_mapping(request_mapping(temperature=0.7))
    assert any("temperature: unknown field" == e for e in errors), errors


def test_a_valid_mapping_round_trips():
    request = GenerationRequest.from_mapping(request_mapping())
    assert request.mode is GenerationMode.MULTI_VIEW
    assert request.subject is Subject.HEAD
    assert request.reference_pack.view_ids == ("front", "profile")


def test_mode_and_view_count_must_agree():
    errors = GenerationRequest.check_mapping(request_mapping(
        mode="single_image"))
    assert any("single_image needs exactly one" in e for e in errors), errors


# ---------------------------------------------------------------------
# Provider neutrality at the contract level
# ---------------------------------------------------------------------


def test_generator_settings_must_be_namespaced_under_a_provider():
    errors = GenerationRequest.check_mapping(request_mapping(
        params={"guidance_scale": 7.5}))
    assert any("nested inside their provider's namespace" in e
               for e in errors), errors


def test_params_reach_the_rest_of_the_factory_only_as_a_digest():
    request = make_request(params={"fixture": {"steps": 9, "octanes": 4}})
    serialised = request.to_dict()
    assert "params" not in serialised
    assert serialised["params_digest"] == request.params_digest()
    assert "octanes" not in canonical_json(serialised)


def test_params_for_returns_only_that_providers_namespace():
    request = make_request(params={"fixture": {"steps": 9},
                                   "other": {"steps": 1}})
    assert request.params_for("fixture") == {"steps": 9}
    assert request.params_for("absent") == {}


# ---------------------------------------------------------------------
# Budget is not advice
# ---------------------------------------------------------------------


def test_budget_rejects_nonsense_at_construction():
    with pytest.raises(GenerationRefusal) as excinfo:
        Budget(max_seconds=0, max_vram_gb=-1, max_candidates=0)
    assert len(excinfo.value.reasons) == 3, excinfo.value.reasons


def test_budget_violation_lists_every_breach_at_once():
    budget = Budget(max_seconds=10.0, max_vram_gb=8.0, max_candidates=1)
    breaches = budget.violations(estimated_seconds=60.0,
                                 required_vram_gb=21.0, candidates=4)
    assert len(breaches) == 3, breaches


def test_an_unknown_demand_is_not_a_violation_and_not_a_pass():
    budget = Budget(max_seconds=10.0, max_vram_gb=8.0, max_candidates=1)
    assert budget.violations(required_vram_gb=None) == []


def test_budget_from_mapping_reports_missing_and_unknown_fields():
    errors: list[str] = []
    result = Budget.from_mapping({"max_seconds": 1.0, "vram": 3}, errors=errors)
    assert result is None
    joined = " | ".join(errors)
    assert "budget.vram: unknown field" in joined
    assert "budget.max_vram_gb: required field is missing" in joined
    assert "budget.max_candidates: required field is missing" in joined


# ---------------------------------------------------------------------
# The reference seam and the exclusion proof
# ---------------------------------------------------------------------


def test_an_excluded_image_may_not_also_be_an_input_view():
    with pytest.raises(GenerationRefusal) as excinfo:
        make_pack(excluded_view_digests=(VIEW_FRONT_DIGEST,))
    assert any("may not reach a generator on any code path" in r
               for r in excinfo.value.reasons), excinfo.value.reasons


def test_an_empty_exclusion_list_is_unknown_not_clean():
    pack = make_pack(excluded_view_digests=())
    assert pack.exclusion_proven is False
    candidate = make_candidate(excluded_views_proven_absent=())
    assert candidate.exclusion_proven is False


def test_exact_reproduction_is_refused_by_the_contract():
    with pytest.raises(GenerationRefusal) as excinfo:
        make_pack(exact_reproduction=True)
    assert any("exact reproduction is not authorised" in r
               for r in excinfo.value.reasons)


def test_every_declared_view_must_be_hash_bound():
    with pytest.raises(GenerationRefusal) as excinfo:
        make_pack(view_ids=("front", "profile", "back"))
    assert any("every declared view must be hash-bound" in r
               for r in excinfo.value.reasons), excinfo.value.reasons


def test_pack_adapts_a_foreign_object_without_importing_it():
    """The reference lane hands over its own type; neither module
    imports the other."""

    class SomebodyElsesPack:
        pack_id = "beeruz-n1"
        pack_digest = PACK_DIGEST
        view_ids = ["front", "profile"]
        view_digests = {"front": VIEW_FRONT_DIGEST, "profile": "b" * 64}
        excluded_view_digests = [EXCLUDED_DIGEST]
        rights_mode = "OWNED_ORIGINAL"
        exact_reproduction = False
        reconstruction_authorized = True

    adapted = ReferencePackRef.from_mapping(SomebodyElsesPack())
    assert isinstance(adapted, ReferencePackRef)
    assert adapted.view_ids == ("front", "profile")


# ---------------------------------------------------------------------
# The candidate: nothing that cannot be backfilled has a default
# ---------------------------------------------------------------------

UNBACKFILLABLE = (
    "weights_digests", "seed", "generator_params_digest",
    "reference_pack_digest", "excluded_views_proven_absent", "licence_key",
    "commercial_use_cleared", "usable_as_training_data",
)


@pytest.mark.parametrize("name", UNBACKFILLABLE)
def test_provenance_fields_have_no_default(name):
    import dataclasses
    field = {f.name: f for f in dataclasses.fields(CandidateArtifact)}[name]
    assert field.default is dataclasses.MISSING, (
        f"{name} has a default; a provider could then omit it and nothing "
        f"could reconstruct it afterwards")
    assert field.default_factory is dataclasses.MISSING


def test_deterministic_defaults_to_false():
    assert make_candidate().deterministic is False


def test_deterministic_true_requires_recorded_evidence():
    with pytest.raises(GenerationError) as excinfo:
        make_candidate(deterministic=True)
    assert "determinism_evidence" in str(excinfo.value)
    proven = make_candidate(deterministic=True,
                            determinism_evidence="two runs, identical sha256")
    assert proven.deterministic is True


def test_unknown_measurements_are_none_not_zero():
    candidate = make_candidate()
    assert candidate.bbox_m is None
    assert candidate.peak_vram_gb is None
    assert candidate.is_watertight is None
    assert candidate.component_count is None


def test_a_bad_candidate_is_marked_not_discarded():
    candidate = make_candidate().with_reasons("zero-area faces")
    assert candidate.unusable is True
    assert candidate.unusable_reasons == ("zero-area faces",)
    assert candidate.mesh_sha256 == make_candidate().mesh_sha256


def test_candidate_rejects_a_malformed_digest():
    with pytest.raises(GenerationError):
        make_candidate(mesh_sha256="not-a-hash")


# ---------------------------------------------------------------------
# Refusal is not failure
# ---------------------------------------------------------------------


def test_refusal_is_not_a_subclass_of_error():
    assert not issubclass(GenerationRefusal, GenerationError)
    assert not issubclass(GenerationError, GenerationRefusal)
    try:
        raise GenerationRefusal(["budget"], RefusalCode.BUDGET_UNHONOURABLE)
    except GenerationError:  # pragma: no cover - must not happen
        pytest.fail("an over-broad except GenerationError swallowed a refusal")
    except GenerationRefusal as refusal:
        assert refusal.reasons == ("budget",)


def test_a_refusal_must_carry_a_reason():
    with pytest.raises(ValueError):
        GenerationRefusal([])


# ---------------------------------------------------------------------
# Results and manifests
# ---------------------------------------------------------------------


def test_result_has_no_aggregate_score():
    result = GenerationResult(request_id="r", provider="fixture",
                              candidates=(make_candidate(),))
    keys = set(result.to_dict())
    assert keys == {"request_id", "provider", "candidates", "refusals",
                    "timings"}
    for forbidden in ("score", "similarity", "pass", "rank", "verdict"):
        assert forbidden not in keys


def test_duplicate_candidate_ids_are_refused():
    with pytest.raises(GenerationError):
        GenerationResult(request_id="r", provider="fixture",
                         candidates=(make_candidate(), make_candidate()))


def test_manifest_digest_is_reproducible_and_self_recorded(tmp_path):
    manifest = GenerationManifest(
        request=make_request(),
        result=GenerationResult(
            request_id="beeruz-n1-req", provider="fixture",
            candidates=(make_candidate(),),
            refusals=(RefusalRecord(code="x", reasons=("y",),
                                    at_utc="2026-08-29T00:00:00Z"),)),
        run_environment=RunEnvironment(python_version="3.12.10",
                                       platform="win"),
        generated_utc="2026-08-29T00:00:00Z",
    )
    body = manifest.to_dict()
    assert body["manifest_digest"] == manifest.digest()
    assert manifest.to_dict()["manifest_digest"] == body["manifest_digest"]
    written = manifest.write(tmp_path / "generation_manifest.json")
    assert written == manifest.digest()
    assert (tmp_path / "generation_manifest.json").is_file()


def test_run_environment_unknowns_stay_none():
    env = RunEnvironment(python_version="3.12.10", platform="win")
    body = env.to_dict()
    assert body["device_name"] is None
    assert body["device_memory_gb"] is None
    assert body["driver_version"] is None
