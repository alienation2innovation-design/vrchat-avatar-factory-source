"""The GPU tests. Skipped when the machine cannot serve them.

Never faked and never forced. A skipped test here is a true report about
this machine; a mocked one would be a false report about the model, and
the whole point of this lane is to find out whether the model runs.

Two levels, deliberately:

* the STEP ZERO gate and the artifact assertions, which are cheap and
  run whenever the runtime is present;
* the full pipeline, which costs minutes of GPU time and runs only when
  the weights have been provisioned.

The reduced step count in the pipeline test is a test-runtime choice and
is stated as one. The candidate this lane actually delivers is generated
at the provider's default settings, and its record says which settings
those were.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.generation.providers.hunyuan import (
    provider, reference_input, runtime_env, weights)

NAMESPACE = (Path(provider.__file__).resolve().parents[4] / "builds"
             / "_agents" / "afgen-runtime-hunyuan")


# ---------------------------------------------------------------------
# STEP ZERO
# ---------------------------------------------------------------------

def test_the_probe_reports_a_reason_when_the_runtime_is_absent(
        monkeypatch, tmp_path):
    monkeypatch.setenv("AFGEN_HUNYUAN_RUNTIME", str(tmp_path / "nope"))
    report = runtime_env.probe_environment()
    assert report["gate_passed"] is False
    assert report["reason"]
    assert report["torch_version"] is None, (
        "an unreachable runtime must not report a torch version")


@pytest.mark.gpu
def test_step_zero_gate(gpu_ready):
    """`cuda.is_available()` is not evidence; a real matmul is.

    The sm_120 failure mode is a kernel launch error at first real use,
    so a card that reports availability and then cannot multiply two
    matrices would pass a naive check and fail the model.
    """
    assert gpu_ready["cuda_available"] is True
    assert gpu_ready["matmul_ok"] is True
    assert gpu_ready["matmul_checksum"] is not None
    assert gpu_ready["gpu_name"]
    assert gpu_ready["compute_capability"] == list(
        runtime_env.REQUIRED_CAPABILITY)


@pytest.mark.gpu
def test_the_runtime_reports_the_quartet(gpu_ready):
    quartet = runtime_env.environment_quartet(gpu_ready)
    assert quartet["torch_version"]
    assert quartet["cuda_version"]
    assert quartet["gpu_name"]
    assert quartet["driver_version"], (
        "a candidate that cannot name its driver is not evidence")


@pytest.mark.gpu
def test_the_runtime_is_a_cuda_build_matching_this_card(gpu_ready):
    assert runtime_env.REQUIRED_TORCH_CUDA_TAG in \
        gpu_ready["torch_version"], (
            f"torch {gpu_ready['torch_version']} is not a "
            f"{runtime_env.REQUIRED_TORCH_CUDA_TAG} build")


@pytest.mark.gpu
def test_the_factory_interpreter_still_has_no_torch():
    """The isolation this whole design exists to preserve."""
    import sys

    assert "torch" not in sys.modules
    with pytest.raises(ImportError):
        __import__("torch")


# ---------------------------------------------------------------------
# The artifact
# ---------------------------------------------------------------------

def _delivered_candidates():
    return sorted(NAMESPACE.glob("candidates/*/candidate-*.json"))


def test_a_delivered_candidate_is_a_real_mesh_bound_to_its_record():
    """The acceptance assertion: an actual .glb with real geometry."""
    records = _delivered_candidates()
    if not records:
        pytest.skip("no candidate has been generated in this tree yet")

    import trimesh

    for record_path in records:
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if not record.get("ok"):
            continue
        glb = Path(record["mesh_path"])
        assert glb.exists(), f"{glb} is recorded but absent"
        assert weights.file_sha256(glb) == record["mesh_sha256"], (
            f"{glb} does not hash to the digest its record claims")

        mesh = trimesh.load(glb, force="mesh")
        assert len(mesh.vertices) > 1000, (
            f"{glb} has {len(mesh.vertices)} vertices; a shape model "
            f"that produced fewer produced nothing usable")
        assert len(mesh.faces) > 1000
        assert record["deterministic"] is False
        assert record["usable_as_training_data"] is False
        assert record["commercial_use_cleared"] is False
        assert record["seed"] is not None
        assert record["run_environment"]["gpu_name"]
        break
    else:
        pytest.skip("no successful candidate in this tree yet")


# ---------------------------------------------------------------------
# The full pipeline
# ---------------------------------------------------------------------

@pytest.mark.gpu
def test_end_to_end_reference_pack_to_glb(gpu_ready, tmp_path):
    """reference pack -> a .glb with > 1000 verts, on this machine."""
    lock_path = weights.default_lock_path()
    if not lock_path.exists():
        pytest.skip("weights have not been provisioned (no lock)")
    lock = weights.load_lock(lock_path)
    models_root = runtime_env.weights_root().parent
    if weights.verify_model(
            lock, provider.MODEL_KEY,
            models_root / weights.model_entry(
                lock, provider.MODEL_KEY)["install_subdir"]):
        pytest.skip("weights are not present or do not match the lock")

    pack_dir = NAMESPACE / "reference_pack" / "mv-front-left"
    if (pack_dir / reference_input.PACK_FILENAME).exists():
        pack = reference_input.load_pack(
            pack_dir / reference_input.PACK_FILENAME, root=pack_dir)
    else:
        pack = reference_input.build_fallback_pack(pack_dir)

    record = provider.run_generation(
        pack=pack, pack_root=pack_dir, out_dir=tmp_path, seed=20260829,
        # Reduced for test runtime ONLY. The delivered candidate uses
        # the provider defaults; this proves the path, not the quality.
        params={"hunyuan": {"steps": 20, "octree_resolution": 256}},
        lock=lock, models_root=models_root, env_report=gpu_ready,
        timeout=1800)

    assert record["ok"], (
        f"generation failed at {record['stage_reached']}: "
        f"{record['error']}\n{record.get('traceback')}")
    assert record["mesh"]["vertices"] > 1000
    assert record["mesh_sha256"]
    assert record["run_environment"]["gpu_name"]
    assert record["deterministic"] is False
    assert record["generator_params"]["steps"] == 20
