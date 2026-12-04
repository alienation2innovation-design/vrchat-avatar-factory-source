# factory/preserve/source.py
"""Phase 0: bind the exact generated source by bytes and certified import."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from factory.fidelity import certificate as C
from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused, source_identity
from factory.preserve.refusals import Refused, refuse


@dataclass(frozen=True, slots=True)
class FrozenSource:
    path: str
    sha256: str
    bytes: int
    certificate_digest: str
    digest: str


def freeze_source(source_path, expected_sha256: str, import_certificate: dict
                  ) -> FrozenSource:
    try:
        ident = source_identity(source_path, expected_sha256)
    except Refused:
        raise
    except FidelityRefused as exc:
        refuse("SOURCE_HASH_MISMATCH", str(exc), path=Path(source_path).as_posix(),
               expected=expected_sha256)
    try:
        if not C.supports_adoption(import_certificate):
            refuse("IMPORT_NOT_CERTIFIED", C.why_not(import_certificate, "adopt"),
                   certificate_verdict=import_certificate.get("verdict"))
    except Refused:
        raise
    except FidelityRefused as exc:
        refuse("IMPORT_NOT_CERTIFIED", str(exc))
    cert_digest = import_certificate[sealed.DIGEST_FIELD]
    record = {"schema": "af-preserve-frozen-source/1", "path": ident["path"],
              "sha256": ident["sha256"], "bytes": ident["bytes"],
              "certificate_digest": cert_digest}
    return FrozenSource(ident["path"], ident["sha256"], ident["bytes"],
                        cert_digest, sealed.digest_of(record))
