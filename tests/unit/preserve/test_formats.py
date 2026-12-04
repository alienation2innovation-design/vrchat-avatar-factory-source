# tests/unit/preserve/test_formats.py
"""An array package is content-addressed over meta AND bytes."""
import json
from pathlib import Path

import numpy as np
import pytest


def test_round_trip_and_digest_is_over_arrays_and_meta(tmp_path: Path):
    from factory.preserve import formats
    arrays = {"V": np.arange(9, dtype=np.float64).reshape(3, 3),
              "F": np.array([[0, 1, 2]], dtype=np.int64)}
    meta = {"kind": "test", "source_sha256": "a" * 64}
    digest = formats.write_package(tmp_path / "pkg", arrays, meta)
    got_arrays, got_meta = formats.read_package(tmp_path / "pkg")
    assert set(got_arrays) == {"V", "F"}
    assert np.array_equal(got_arrays["V"], arrays["V"])
    assert got_arrays["F"].dtype == np.int64
    assert got_meta["kind"] == "test"
    assert got_meta["schema"] == formats.PACKAGE_SCHEMA
    assert got_meta["digest"] == digest
    assert len(digest) == 64


def test_tampered_bytes_are_refused(tmp_path: Path):
    from factory.preserve import formats, refusals
    arrays = {"V": np.zeros((2, 3))}
    formats.write_package(tmp_path / "pkg", arrays, {"kind": "t"})
    np.savez(tmp_path / "pkg.npz", V=np.ones((2, 3)))
    with pytest.raises(refusals.Refused) as info:
        formats.read_package(tmp_path / "pkg")
    assert info.value.code == "SNAPSHOT_MISMATCH"


def test_tampered_meta_is_refused(tmp_path: Path):
    from factory.preserve import formats, refusals
    formats.write_package(tmp_path / "pkg", {"V": np.zeros((1, 3))}, {"kind": "t"})
    side = json.loads((tmp_path / "pkg.json").read_text("utf-8"))
    side["kind"] = "edited"
    (tmp_path / "pkg.json").write_text(json.dumps(side), encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info:
        formats.read_package(tmp_path / "pkg")
    assert info.value.code == "SNAPSHOT_MISMATCH"


def test_sidecar_is_lf_only(tmp_path: Path):
    from factory.preserve import formats
    formats.write_package(tmp_path / "pkg", {"V": np.zeros((1, 3))}, {"kind": "t"})
    assert b"\r" not in (tmp_path / "pkg.json").read_bytes()
