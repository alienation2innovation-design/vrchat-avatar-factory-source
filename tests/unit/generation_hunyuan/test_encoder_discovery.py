"""Which image encoder shaped the geometry is read, not assumed.

The shape model resolves an encoder BY NAME out of its own config at
load time. That encoder has its own weights, its own revision and its
own licence, and it is as much a part of what produced a mesh as the
DiT is -- so provisioning follows the config rather than a constant, and
an encoder that cannot be identified is recorded as UNKNOWN rather than
defaulted quietly.
"""

from __future__ import annotations

from factory.generation.providers.hunyuan import provider, provision


def _config(tmp_path, text, subfolder="dit"):
    folder = tmp_path / subfolder
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text(text, encoding="utf-8")
    return tmp_path


def test_a_single_named_repo_is_measured(tmp_path):
    root = _config(tmp_path, "params:\n  version: facebook/dinov2-giant\n")
    found = provision.encoder_from_config(root, "dit")
    assert found["repo_id"] == "facebook/dinov2-giant"
    assert found["confidence"] == "MEASURED"


def test_a_quoted_repo_id_is_read(tmp_path):
    root = _config(
        tmp_path, "  pretrained_model_name_or_path: 'openai/clip-vit'\n")
    assert provision.encoder_from_config(root, "dit")["repo_id"] == \
        "openai/clip-vit"


def test_a_missing_config_is_unknown_with_no_value(tmp_path):
    found = provision.encoder_from_config(tmp_path, "dit")
    assert found["repo_id"] is None
    assert found["confidence"] == "UNKNOWN"
    assert "no config" in found["reason"]


def test_a_config_naming_nothing_is_unknown(tmp_path):
    root = _config(tmp_path, "params:\n  layers: 24\n")
    found = provision.encoder_from_config(root, "dit")
    assert found["repo_id"] is None
    assert found["confidence"] == "UNKNOWN"


def test_an_ambiguous_config_refuses_to_pick(tmp_path):
    """Two candidates is not one answer, and guessing would record the
    wrong model against every candidate this machine produces."""
    root = _config(tmp_path, (
        "  version: facebook/dinov2-giant\n"
        "  model_name: openai/clip-vit-large\n"))
    found = provision.encoder_from_config(root, "dit")
    assert found["repo_id"] is None
    assert found["confidence"] == "UNKNOWN"
    assert len(found["candidates"]) == 2


def test_a_file_path_is_not_mistaken_for_a_repo_id(tmp_path):
    root = _config(tmp_path, "  ckpt_path: ./weights/model.fp16.ckpt\n")
    assert provision.encoder_from_config(root, "dit")["repo_id"] is None


def test_the_lock_decides_the_encoder_key_not_the_constant():
    lock = {"models": {
        "hunyuan3d-2mv": {"role": "shape generator"},
        "some-other-encoder": {"role": "image encoder, resolved by name"},
    }}
    assert provider.encoder_key(lock) == "some-other-encoder"


def test_no_encoder_entry_means_bundled_not_missing():
    """The measured case on this checkpoint.

    The encoder is defined inline in the model's config, so there is
    genuinely no second set of weights. Naming one anyway would make
    every run refuse on a model the pipeline never loads -- and would
    put ~4 GB of unused weights into the record.
    """
    assert provider.encoder_key(None) is None
    assert provider.encoder_key({"models": {}}) is None
    assert provider.encoder_key(
        {"models": {"hunyuan3d-2mv": {"role": "shape generator"}}}) is None


def test_a_bundled_encoder_does_not_make_the_provider_refuse(
        sample_pack, sample_lock):
    """A lock with only the shape model must still be runnable."""
    lock = {
        "lock_version": sample_lock["lock"]["lock_version"],
        "models": {
            provider.MODEL_KEY: dict(
                sample_lock["lock"]["models"]["demo-model"],
                model_key=provider.MODEL_KEY,
                role="shape generator (multi-view conditioned DiT)"),
        },
    }
    reasons = provider.refusals(
        pack=sample_pack["pack"], pack_root=sample_pack["root"],
        lock=lock, models_root=sample_lock["models_root"])
    assert reasons == [], reasons


def test_the_candidate_says_the_encoder_is_bundled(sample_pack):
    record = provider._candidate_record(
        reply={"ok": True, "conditioning": {}}, seed=1,
        resolved=provider.resolve_params(None), pack=sample_pack["pack"],
        lock=None, env_report={}, wall_seconds=1.0, lease_taken=False)
    assert "BUNDLED" in record["image_encoder"]
    assert record["encoder_weights_digests"] == {}
