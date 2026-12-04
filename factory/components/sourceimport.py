"""The inspected source package and its committed pin.

`contracts/components/lord-z/source-import.json` is a small
CLI-generated pin to the immutable published source package under
`builds/_components/lord-z/lord-z-full-rebuild-v1/source/<digest>/`:
the measurement scene, inventories, coverage report and source boards
the guarded importer produced from the four census snapshots. It is
never hand-typed.

`verify_pin` reopens the pin, requires the package it names to exist,
rehashes every member against the package manifest and the pin, and
requires the four production-source digests to be exactly the census
anchors. Anything else refuses; a source pin that cannot be rehashed
is not a source.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.components import catalog, store
from factory.motion.contracts import ContractError

PIN_SCHEMA = "af-lord-z-source-import-pin/1"
RECEIPT_SCHEMA = "af-lord-z-source-import-receipt/1"

#: The four production sources, by census member id and required digest.
REQUIRED_SOURCES = {
    "meshy-full-body/model.glb":
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037",
    "meshy-hand4a-right/model.glb":
        "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0",
    "p1-ladder-v4-p-8k/left/candidate.blend":
        "7f17bd6a49b5c01be8762153a3f473b3e8c8166f28cc5ca167138a5ee95d27f9",
    "p1-ladder-v4-p-8k/right/candidate.blend":
        "d2b008d50254111be3a74e97e0253407933a1dbc1ba4ab427529b994955296c7",
}


class SourceImportError(ContractError):
    """A source pin or package that cannot be trusted."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pin(path, *, repo_root) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = Path(repo_root) / path
    if not path.is_file():
        raise SourceImportError(f"source pin is absent: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SourceImportError(f"source pin unreadable: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != PIN_SCHEMA:
        raise SourceImportError(f"{path} is not an {PIN_SCHEMA} pin")
    for key in ("package_path", "package_digest", "sources", "receipt_sha256",
                "candidate_id"):
        if key not in doc:
            raise SourceImportError(f"source pin {path} lacks {key}")
    return doc


def verify_pin(path, *, repo_root) -> dict:
    repo_root = Path(repo_root)
    doc = load_pin(path, repo_root=repo_root)
    package = repo_root / Path(*str(doc["package_path"]).split("/"))
    if not package.is_dir():
        raise SourceImportError(
            f"the source package {package} named by the pin is absent; the "
            f"pin cannot be verified in this checkout and is not assumed")
    manifest = store.rehash_package(package)
    if manifest.get("package_digest") != doc["package_digest"]:
        raise SourceImportError("the source package digest differs from the pin")
    if manifest.get("candidate_id") != doc["candidate_id"]:
        raise SourceImportError("the source package candidate id differs from the pin")
    bound = {row["source_id"]: row["sha256"] for row in doc["sources"]}
    for source_id, sha in REQUIRED_SOURCES.items():
        if bound.get(source_id) != sha:
            raise SourceImportError(
                f"the pin binds {source_id} to {bound.get(source_id)!r}, not "
                f"the census anchor {sha}")
    receipt = package / "source-receipt.json"
    if not receipt.is_file() or _sha256_file(receipt) != doc["receipt_sha256"]:
        raise SourceImportError("the source receipt does not rehash to the pin")
    return {"pin_path": str(path), "package_path": str(package),
            "package_digest": doc["package_digest"],
            "candidate_id": doc["candidate_id"],
            "receipt_sha256": doc["receipt_sha256"],
            "sources": dict(bound), "members": len(manifest["members"]),
            "avatar_id": catalog.AVATAR_ID, "lineage_id": catalog.LINEAGE_ID}
