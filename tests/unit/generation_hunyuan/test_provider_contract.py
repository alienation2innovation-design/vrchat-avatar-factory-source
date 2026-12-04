"""The provider's own contract: refusals, digests, and the quartet.

A candidate that cannot say which runtime made it is not evidence, so
the torch / CUDA / driver / GPU quartet is checked as a required shape
rather than as a nice-to-have -- including that an unknown fact stays
None and never becomes a plausible default.
"""

from __future__ import annotations

import pytest

from factory.generation.providers.hunyuan import (
    licence, provider, runtime_env, weights)


# ---------------------------------------------------------------------
# Settings never leak; they travel as a digest
# ---------------------------------------------------------------------

def test_defaults_resolve_without_any_caller_settings():
    resolved = provider.resolve_params(None)
    assert resolved == provider.DEFAULT_PARAMS
    assert resolved is not provider.DEFAULT_PARAMS


def test_settings_arrive_scoped_under_the_provider_name():
    resolved = provider.resolve_params({"hunyuan": {"steps": 7}})
    assert resolved["steps"] == 7
    assert resolved["octree_resolution"] == \
        provider.DEFAULT_PARAMS["octree_resolution"]


def test_another_providers_settings_are_ignored_not_merged():
    resolved = provider.resolve_params(
        {"some-other-provider": {"steps": 999}})
    assert resolved["steps"] == provider.DEFAULT_PARAMS["steps"]


def test_unknown_keys_are_dropped_rather_than_smuggled_through():
    resolved = provider.resolve_params({"hunyuan": {"nonsense": 1}})
    assert "nonsense" not in resolved


def test_params_digest_changes_with_the_params():
    a = provider.params_digest(provider.resolve_params(None))
    b = provider.params_digest(
        provider.resolve_params({"hunyuan": {"steps": 7}}))
    assert a != b
    assert len(a) == 64


def test_params_digest_is_stable_across_calls():
    resolved = provider.resolve_params({"hunyuan": {"steps": 7}})
    assert provider.params_digest(resolved) == \
        provider.params_digest(dict(resolved))


def test_the_surface_extractor_is_not_a_compiled_extension():
    """`mc` is skimage marching cubes. This lane does not build CUDA."""
    assert provider.DEFAULT_PARAMS["mc_algo"] == "mc"


def test_the_default_subfolder_is_a_shape_model_not_a_texture_one():
    assert "paint" not in provider.DEFAULT_SUBFOLDER
    assert "texture" not in provider.DEFAULT_SUBFOLDER


# ---------------------------------------------------------------------
# Weight format is read, not assumed
# ---------------------------------------------------------------------

def test_weight_format_is_read_off_the_lock():
    entry = {"files": {"dit/model.fp16.safetensors": {},
                       "dit/config.yaml": {}}}
    assert provider._weight_format(entry, "dit") is True

    entry = {"files": {"dit/model.fp16.ckpt": {}, "dit/config.yaml": {}}}
    assert provider._weight_format(entry, "dit") is False


def test_an_undecidable_weight_format_defers_rather_than_guesses():
    """Asserting a format the files lack turns a load into a 404."""
    assert provider._weight_format({"files": {"dit/config.yaml": {}}},
                                   "dit") is None
    assert provider._weight_format(None, "dit") is None


def test_weight_format_ignores_another_subfolders_files():
    entry = {"files": {"other/model.safetensors": {},
                       "dit/model.fp16.ckpt": {}}}
    assert provider._weight_format(entry, "dit") is False


# ---------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------

def test_a_budget_below_the_stated_requirement_is_refused(sample_pack):
    reasons = provider.refusals(
        pack=sample_pack["pack"], pack_root=sample_pack["root"],
        env_report={"gate_passed": True,
                    "total_vram_bytes": 12 * 1024 ** 3},
        max_vram_gb=2.0, verify_weights=False)
    assert any("a budget is not advice" in r for r in reasons)


def test_insufficient_vram_is_refused_not_attempted(sample_pack):
    reasons = provider.refusals(
        pack=sample_pack["pack"], pack_root=sample_pack["root"],
        env_report={"gate_passed": True,
                    "total_vram_bytes": 4 * 1024 ** 3},
        verify_weights=False)
    assert any("insufficient VRAM" in r for r in reasons)


def test_a_failed_runtime_gate_is_refused(sample_pack):
    reasons = provider.refusals(
        pack=sample_pack["pack"], pack_root=sample_pack["root"],
        env_report={"gate_passed": False, "reason": "cuda matmul failed"},
        verify_weights=False)
    assert any("cuda matmul failed" in r for r in reasons)


def test_a_mismatched_weight_digest_is_refused(sample_pack, sample_lock):
    """The check that stops garbage geometry being blamed on the seed."""
    (sample_lock["root"] / "weights.safetensors").write_bytes(b"\xff" * 4)

    lock = dict(sample_lock["lock"])
    lock["models"] = {
        provider.MODEL_KEY: dict(
            sample_lock["lock"]["models"]["demo-model"],
            model_key=provider.MODEL_KEY),
        provider.ENCODER_MODEL_KEY: dict(
            sample_lock["lock"]["models"]["demo-model"],
            model_key=provider.ENCODER_MODEL_KEY),
    }
    reasons = provider.refusals(
        pack=sample_pack["pack"], pack_root=sample_pack["root"],
        lock=lock, models_root=sample_lock["models_root"])
    assert any("is not the file that was locked" in r for r in reasons)


def test_a_cache_resident_model_is_verified_where_it_actually_lives(
        tmp_path):
    """Verifying the encoder at the models root would report every file
    missing when nothing is wrong."""
    entry = {"install_subdir": "dinov2-giant", "cache_resident": True,
             "cache_path": str(tmp_path / "hf" / "snapshot")}
    assert provider.model_root_for(entry, tmp_path / "models") == \
        tmp_path / "hf" / "snapshot"

    plain = {"install_subdir": "the-model"}
    assert provider.model_root_for(plain, tmp_path / "models") == \
        tmp_path / "models" / "the-model"


def test_weight_verification_without_a_models_root_does_not_crash(
        sample_pack, sample_lock):
    """A caller that omits the root gets the default, not a TypeError."""
    lock = dict(sample_lock["lock"])
    lock["models"] = {
        provider.MODEL_KEY: dict(
            sample_lock["lock"]["models"]["demo-model"],
            model_key=provider.MODEL_KEY),
    }
    reasons = provider.refusals(
        pack=sample_pack["pack"], pack_root=sample_pack["root"],
        lock=lock, models_root=None)
    assert isinstance(reasons, list)


def test_every_refusal_reason_comes_back_at_once(sample_pack):
    pack = sample_pack["pack"]
    pack["excluded_views_proven_absent"] = []
    del pack["rights"]
    reasons = provider.refusals(
        pack=pack, pack_root=sample_pack["root"],
        env_report={"gate_passed": False, "reason": "no runtime",
                    "total_vram_bytes": 1 * 1024 ** 3},
        verify_weights=False)
    assert len(reasons) >= 4, reasons


# ---------------------------------------------------------------------
# The candidate record
# ---------------------------------------------------------------------

@pytest.fixture
def candidate(sample_pack):
    reply = {
        "ok": True,
        "output_glb": "candidate-7.glb",
        "glb_sha256": "d" * 64,
        "glb_bytes": 4096,
        "mesh": {"vertices": 40000, "faces": 80000},
        "peak_vram_bytes": 5 * 1024 ** 3,
        "conditioning": {"front": {}, "left": {}},
        "stage": "done",
    }
    return provider._candidate_record(
        reply=reply, resolved=provider.resolve_params(None), seed=7,
        pack=sample_pack["pack"], lock=None,
        env_report={
            "torch_version": "2.8.0+cu128", "torch_cuda": "12.8",
            "driver_version": "581.83",
            "gpu_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
            "compute_capability": [12, 0]},
        wall_seconds=12.5, lease_taken=True)


def test_the_candidate_records_the_runtime_quartet(candidate):
    quartet = candidate["run_environment"]
    assert set(quartet) == {"torch_version", "cuda_version",
                            "driver_version", "gpu_name"}
    assert quartet["torch_version"] == "2.8.0+cu128"
    assert quartet["cuda_version"] == "12.8"
    assert quartet["driver_version"] == "581.83"
    assert "5070 Ti" in quartet["gpu_name"]


def test_an_unknown_runtime_fact_stays_none_and_is_never_guessed():
    quartet = runtime_env.environment_quartet({"torch_version": "2.8.0"})
    assert quartet["driver_version"] is None
    assert quartet["gpu_name"] is None
    assert quartet["cuda_version"] is None


def test_the_candidate_is_never_described_as_deterministic(candidate):
    assert candidate["deterministic"] is False
    assert "NOT deterministic" in candidate["deterministic_note"]


def test_the_candidate_carries_the_fields_that_cannot_be_backfilled(
        candidate):
    for field in ("weights_digests", "seed", "generator_params_digest",
                  "reference_pack_digest",
                  "excluded_views_proven_absent", "licence_key",
                  "commercial_use_cleared", "usable_as_training_data"):
        assert field in candidate, field


def test_the_candidate_is_not_usable_as_training_data(candidate):
    assert candidate["usable_as_training_data"] is False
    assert candidate["licence_key"] == licence.LICENCE_KEY


def test_the_candidate_does_not_claim_commercial_clearance(candidate):
    assert candidate["commercial_use_cleared"] is False


def test_the_candidate_carries_no_similarity_number(candidate):
    """N1 is tier 1: the boards are the evidence, not a score."""
    assert candidate["scoring"]["tier"] == "T1_VISUAL"
    assert candidate["scoring"]["numeric_claim"] is None


def test_the_candidate_proves_the_exclusion_held(candidate, sample_pack):
    proven = candidate["excluded_views_proven_absent"]
    assert proven == sample_pack["pack"]["excluded_views_proven_absent"]
    assert proven, "a candidate that proves no exclusion proves nothing"


def test_the_candidate_binds_to_its_reference_pack(candidate):
    assert len(candidate["reference_pack_digest"]) == 64


# ---------------------------------------------------------------------
# The adapter onto the shared lane
# ---------------------------------------------------------------------

def test_the_provider_declares_itself_non_deterministic():
    assert provider.HunyuanProvider.deterministic is False


def test_the_shared_contracts_are_imported_lazily_and_named_when_absent():
    """Absent is reported, never stubbed. Stubbing another lane's file
    is how four independent lanes become one chain."""
    try:
        import factory.generation.contracts  # noqa: F401
    except ImportError:
        with pytest.raises(provider.SharedContractsUnavailable) as excinfo:
            provider._contracts()
        assert "does not stub another lane" in str(excinfo.value)
    else:
        assert provider._contracts() is not None


def test_importing_the_provider_package_does_not_import_torch():
    import sys

    assert "torch" not in sys.modules, (
        "the factory's interpreter must never import torch; the runtime "
        "is reached by subprocess")
