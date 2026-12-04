# tests/unit/preserve/test_source.py
"""freeze_source reads bytes, never a quoted hash, and needs a certificate."""
import hashlib
from pathlib import Path

import pytest

from factory.fidelity import sealed


def _cert(verdict="SUPPORTED", refusals=()):
    # exactly the fields factory/fidelity/certificate.py:121-170 requires
    from factory.fidelity import certificate as C
    doc = {
        "schema": C.CERTIFICATE_SCHEMA, "verdict": verdict,
        "refusals": list(refusals),
        "scope": {"covers": ["vertex coordinates", "polygon index structure"],
                  "excludes": ["object names"]},
        "subject": {"path": "x.glb", "sha256": "0" * 64},
    }
    return sealed.seal(doc)


def test_freeze_source_binds_bytes_and_certificate(tmp_path: Path):
    from factory.preserve import source
    p = tmp_path / "src.glb"
    p.write_bytes(b"glTF-bytes")
    want = hashlib.sha256(b"glTF-bytes").hexdigest()
    frozen = source.freeze_source(p, want, _cert())
    assert frozen.sha256 == want and frozen.bytes == 10
    assert frozen.certificate_digest == _cert()["digest"]
    assert len(frozen.digest) == 64


def test_hash_mismatch_is_refused_before_anything_else(tmp_path: Path):
    from factory.preserve import source, refusals
    p = tmp_path / "src.glb"
    p.write_bytes(b"glTF-bytes")
    with pytest.raises(refusals.Refused) as info:
        source.freeze_source(p, "f" * 64, _cert())
    assert info.value.code == "SOURCE_HASH_MISMATCH"


def test_unsupported_certificate_is_refused(tmp_path: Path):
    from factory.preserve import source, refusals
    p = tmp_path / "src.glb"
    p.write_bytes(b"glTF-bytes")
    want = hashlib.sha256(b"glTF-bytes").hexdigest()
    with pytest.raises(refusals.Refused) as info:
        source.freeze_source(p, want, _cert(verdict="UNMEASURED"))
    assert info.value.code == "IMPORT_NOT_CERTIFIED"
