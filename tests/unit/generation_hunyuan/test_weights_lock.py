"""`MODELS.lock.json` -- round-trip, and catching a mutated digest.

The digest check is the whole point of the lock. A silently corrupted
multi-gigabyte weights file does not raise on load; it produces garbage
geometry, which is indistinguishable from a bad seed until someone has
spent a day blaming the model.
"""

from __future__ import annotations

import json

import pytest

from factory.generation.providers.hunyuan import weights


def test_lock_round_trips_byte_identically(sample_lock, tmp_path):
    loaded = weights.load_lock(sample_lock["path"])
    again = tmp_path / "again.json"
    weights.write_lock(again, loaded)
    assert again.read_bytes() == sample_lock["path"].read_bytes()


def test_lock_dump_is_lf_terminated(sample_lock):
    raw = sample_lock["path"].read_bytes()
    assert raw.endswith(b"\n")
    assert b"\r\n" not in raw


def test_clean_weights_verify_with_no_violations(sample_lock):
    assert weights.verify_model(
        sample_lock["lock"], "demo-model", sample_lock["root"]) == []


def test_mutated_file_content_is_detected(sample_lock):
    """Same byte count, different bytes. Size alone cannot catch this."""
    target = sample_lock["root"] / "weights.safetensors"
    original = target.read_bytes()
    target.write_bytes(b"\x00\x01\x02\x04")
    assert len(target.read_bytes()) == len(original)

    bad = weights.verify_model(
        sample_lock["lock"], "demo-model", sample_lock["root"])
    assert len(bad) == 1
    assert "weights.safetensors" in bad[0]
    assert "is not the file that was locked" in bad[0]


def test_truncated_file_is_detected(sample_lock):
    (sample_lock["root"] / "weights.safetensors").write_bytes(b"\x00")
    bad = weights.verify_model(
        sample_lock["lock"], "demo-model", sample_lock["root"])
    assert any("bytes" in reason for reason in bad)


def test_missing_file_is_detected(sample_lock):
    (sample_lock["root"] / "config.json").unlink()
    bad = weights.verify_model(
        sample_lock["lock"], "demo-model", sample_lock["root"])
    assert any("is missing at" in reason for reason in bad)


def test_all_violations_are_reported_at_once(sample_lock):
    (sample_lock["root"] / "config.json").unlink()
    (sample_lock["root"] / "weights.safetensors").write_bytes(b"\x09" * 4)
    bad = weights.verify_model(
        sample_lock["lock"], "demo-model", sample_lock["root"])
    assert len(bad) == 2, bad


def test_mutated_declared_digest_is_detected(sample_lock, tmp_path):
    """A tampered LOCK is as dangerous as a tampered weight file."""
    lock = json.loads(sample_lock["path"].read_text(encoding="utf-8"))
    entry = lock["models"]["demo-model"]["files"]["config.json"]
    entry["sha256"] = "f" * 64
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(lock), encoding="utf-8")

    bad = weights.verify_model(
        weights.load_lock(path), "demo-model", sample_lock["root"])
    assert any("config.json" in reason for reason in bad)


def test_structurally_broken_lock_reports_every_problem(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({
        "lock_version": "wrong-version",
        "models": {
            "m": {
                "model_key": "not-m",
                "files": {"f": {"sha256": "nope", "bytes": -1}},
            },
        },
    }), encoding="utf-8")

    with pytest.raises(weights.LockError) as excinfo:
        weights.load_lock(path)
    joined = " | ".join(excinfo.value.violations)
    assert "lock_version" in joined
    assert "model_key" in joined
    assert "sha256" in joined
    assert "bytes" in joined
    assert "url" in joined
    assert len(excinfo.value.violations) >= 5


def test_absent_lock_is_an_error_not_an_empty_lock(tmp_path):
    with pytest.raises(weights.LockError):
        weights.load_lock(tmp_path / "nope.json")


def test_unknown_model_key_names_what_it_does_know(sample_lock):
    with pytest.raises(weights.LockError) as excinfo:
        weights.model_entry(sample_lock["lock"], "no-such-model")
    assert "demo-model" in str(excinfo.value)


def test_weights_digests_are_the_declared_ones(sample_lock):
    digests = weights.weights_digests(sample_lock["lock"], "demo-model")
    assert set(digests) == {"config.json", "weights.safetensors"}
    assert digests["config.json"] == weights.file_sha256(
        sample_lock["root"] / "config.json")


def test_real_lock_if_present_is_structurally_valid(real_lock_path):
    """The lock this repository actually carries must load."""
    if not real_lock_path.exists():
        pytest.skip("MODELS.lock.json has not been provisioned yet")
    lock = weights.load_lock(real_lock_path)
    assert lock["models"], "a lock with no models records nothing"
    for key, entry in lock["models"].items():
        assert entry["files"], f"model {key} declares no files"
        assert entry["revision"], (
            f"model {key} has no revision; 'we downloaded the model' "
            f"names nothing, because a branch moves")
