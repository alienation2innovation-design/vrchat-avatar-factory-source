# factory/preserve/certfixtures.py
"""Local certification fixtures: a sealed manifest binds a content-addressed
array package (and the original it was extracted from) by digest.

`load` reads a sealed `af-preserve-fixture-manifest/1`; `verify` reports
what is present and what rehashes; `require_all` refuses
CERTIFICATION_FIXTURES_ABSENT naming every fixture that is absent or
mis-hashed -- `publish_component` asks it for a canonical publication.
Nothing here skips: an absent store is a typed refusal.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.fidelity import sealed
from factory.fidelity.identity import FidelityRefused
from factory.preserve import formats
from factory.preserve.refusals import Refused, refuse

MANIFEST_SCHEMA = "af-preserve-fixture-manifest/1"
ORIGINAL_KINDS = ("blend", "receipt", "package")


def _check(doc) -> dict:
    if not isinstance(doc, dict) or doc.get("schema") != MANIFEST_SCHEMA:
        refuse("CERTIFICATION_FIXTURES_ABSENT", "not a fixture manifest",
               schema=doc.get("schema") if isinstance(doc, dict) else None)
    try:
        sealed.verify_digest(doc)
    except FidelityRefused as exc:
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"fixture manifest is not sealed: {exc}",
               fixture=doc.get("fixture_id"))
    for key in ("fixture_id", "original", "package", "extraction"):
        if key not in doc:
            refuse("CERTIFICATION_FIXTURES_ABSENT", f"fixture manifest lacks {key!r}", fixture=doc.get("fixture_id"))
    if (doc["original"] or {}).get("kind") not in ORIGINAL_KINDS:
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"fixture original kind {(doc['original'] or {}).get('kind')!r}",
               fixture=doc["fixture_id"])
    return doc


def load(manifest_path: Path) -> dict:
    """A sealed, schema-checked manifest read from disk."""
    path = Path(manifest_path)
    if not path.is_file():
        refuse("CERTIFICATION_FIXTURES_ABSENT", f"fixture manifest {path} is absent", path=str(path))
    return _check(json.loads(path.read_text(encoding="utf-8")))


def _resolve(repo_root: Path, p: str) -> Path:
    p = Path(p)
    return p if p.is_absolute() else Path(repo_root) / p


def verify(manifest: dict, repo_root: Path) -> dict:
    """What is there and what rehashes; never a refusal."""
    doc = _check(manifest)
    pkg = _resolve(repo_root, doc["package"]["path"])
    report = {"fixture_id": doc["fixture_id"], "present": False, "package_digest_ok": False,
              "original_present": False, "original_sha256_ok": None}
    if pkg.with_suffix(".npz").is_file() and pkg.with_suffix(".json").is_file():
        report["present"] = True
        try:
            _arrays, meta = formats.read_package(pkg)
            report["package_digest_ok"] = meta.get("digest") == doc["package"]["digest"]
        except Refused:
            report["package_digest_ok"] = False
    original = doc["original"] or {}
    opath = _resolve(repo_root, original.get("path") or "")
    if original.get("path") and opath.is_file():
        report["original_present"] = True
        if original.get("sha256"):
            report["original_sha256_ok"] = hashlib.sha256(opath.read_bytes()).hexdigest() == original["sha256"]
    return report


def require_all(manifests, repo_root: Path) -> None:
    """Every manifest (a path or a loaded dict) must name a present package
    that rehashes to its digest, else CERTIFICATION_FIXTURES_ABSENT naming
    every fixture that failed."""
    failed, reports = [], []
    for m in manifests:
        doc = load(m) if isinstance(m, (str, Path)) else _check(m)
        rep = verify(doc, repo_root)
        reports.append(rep)
        if not (rep["present"] and rep["package_digest_ok"]) or rep["original_sha256_ok"] is False:
            failed.append(doc["fixture_id"])
    if failed:
        refuse("CERTIFICATION_FIXTURES_ABSENT",
               f"{len(failed)} certification fixture(s) are absent or do not rehash: {failed}; a canonical "
               f"publication is certified against the local store or not at all",
               fixtures=failed, reports=reports)
