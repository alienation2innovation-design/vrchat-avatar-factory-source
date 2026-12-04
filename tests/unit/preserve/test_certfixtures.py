# tests/unit/preserve/test_certfixtures.py
"""Generic: the manifest binding refuses absent or mis-hashed fixtures."""
import json
from pathlib import Path

import numpy as np
import pytest

from factory.fidelity import sealed


def _manifest(tmp_path: Path, package_digest: str):
    return sealed.seal({"schema": "af-preserve-fixture-manifest/1", "fixture_id": "synthetic-x",
                        "original": {"path": "tests/fixtures/preserve/synthetic/featured_sheet.npz",
                                     "sha256": None, "kind": "package"},
                        "package": {"path": str(tmp_path / "pkg"), "digest": package_digest},
                        "extraction": {"script": "tests/fixtures/preserve/synthetic/gen.py", "commit": "0" * 40,
                                       "job": {}}})


def test_present_and_matching_package_verifies(tmp_path: Path):
    from factory.preserve import certfixtures, formats
    d = formats.write_package(tmp_path / "pkg", {"V": np.zeros((3, 3))}, {"kind": "t"})
    m = _manifest(tmp_path, d)
    rep = certfixtures.verify(m, Path("."))
    assert rep["present"] and rep["package_digest_ok"]
    certfixtures.require_all([m], Path("."))


def test_absent_or_mishashed_refuses(tmp_path: Path):
    from factory.preserve import certfixtures, refusals, formats
    m = _manifest(tmp_path, "f" * 64)
    with pytest.raises(refusals.Refused) as info:
        certfixtures.require_all([m], Path("."))
    assert info.value.code == "CERTIFICATION_FIXTURES_ABSENT"
    assert info.value.evidence["fixtures"] == ["synthetic-x"]
    formats.write_package(tmp_path / "pkg", {"V": np.zeros((3, 3))}, {"kind": "t"})
    with pytest.raises(refusals.Refused) as info2:
        certfixtures.require_all([m], Path("."))                     # present but wrong digest
    assert info2.value.code == "CERTIFICATION_FIXTURES_ABSENT"


def test_a_manifest_file_loads_sealed_and_an_unsealed_one_refuses(tmp_path: Path):
    from factory.preserve import certfixtures, refusals
    m = _manifest(tmp_path, "f" * 64)
    path = tmp_path / "MANIFEST.json"
    path.write_text(json.dumps(m), encoding="utf-8", newline="\n")
    assert certfixtures.load(path)["fixture_id"] == "synthetic-x"
    m["fixture_id"] = "edited"
    path.write_text(json.dumps(m), encoding="utf-8", newline="\n")
    with pytest.raises(refusals.Refused) as info:
        certfixtures.load(path)
    assert info.value.code == "CERTIFICATION_FIXTURES_ABSENT"
