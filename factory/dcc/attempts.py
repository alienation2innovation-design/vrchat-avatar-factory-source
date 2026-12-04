"""Isolated attempts and sealed returns.

AN ATTEMPT IS THE ONLY PLACE AN EXTERNAL APPLICATION MAY WRITE. The
exchange package is immutable and the canonical candidate is off
limits, so every byte a DCC tool produces arrives here, under an
operation it names by digest.

THREE THINGS THIS REFUSES, and each is a failure this repository has
already recorded in another form:

  * A RETURN ATTACHED TO THE WRONG PARENT. The return names its
    exchange by SHA-256, and a digest that does not match the attempt's
    own is refused. A returned sculpt re-parented onto a different
    operation is how a candidate acquires ancestry it never had.

  * A WRITE OUTSIDE THE NAMESPACE. Every returned file is resolved and
    checked to be inside the repository before anything is copied, so
    `../mesh.obj` cannot reach the approved master or a sibling
    attempt.

  * A SEALED RETURN BEING REWRITTEN. `return.json` is written with
    mode `x` and is the seal. A correction is a NEW attempt with a new
    id, never an edit of the old one, because an attempt that can be
    revised is not evidence of what the operator actually did.

Nothing here imports `bpy`, opens a `.blend`, or launches Blender. The
canonical importer is the Blender-side module, and it runs under the
existing capacity-one writer lease.
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from factory.dcc.exchange import (repo_relative, sha256_file,
                                  write_json_exclusive)
from factory.dcc.exchange import verify_exchange
from factory.dcc.model import DccContractError
from factory.dcc.schema import validate

ATTEMPT_SCHEMA = "af-dcc-attempt/1"
ATTEMPT_MANIFEST = "attempt.json"
RETURN_MANIFEST = "return.json"
RETURN_DIRECTORY = "return"

#: An attempt is OPEN until its return is sealed, and SEALED after.
#: There is no third state: a half-sealed attempt is a contradiction,
#: because the manifest is written last and its presence IS the seal.
OPEN = "OPEN"
SEALED = "SEALED"


@dataclass(frozen=True)
class AttemptRecord:
    """One external authoring attempt, as values rather than a path."""

    repo_root: Path
    path: Path
    attempt_id: str
    capability: str
    exchange_path: str
    exchange_sha256: str
    state: str

    @property
    def return_manifest_path(self) -> Path:
        return self.path / RETURN_MANIFEST

    @property
    def return_directory(self) -> Path:
        return self.path / RETURN_DIRECTORY

    @classmethod
    def from_dict(cls, repo_root, root: Path, record: dict
                  ) -> "AttemptRecord":
        return cls(
            repo_root=Path(repo_root).resolve(),
            path=Path(root),
            attempt_id=record["attempt_id"],
            capability=record["capability"],
            exchange_path=record["exchange_path"],
            exchange_sha256=record["exchange_sha256"],
            state=record["state"],
        )


def _inside_namespace(repo_root: Path, candidate) -> Path:
    """Resolve a returned file and refuse anything outside the tree.

    The message names the attempt namespace on purpose: a caller that
    passes `../mesh.obj` is asking the seal to reach somewhere the
    operation never declared.
    """
    root = Path(repo_root).resolve()
    resolved = (root / Path(candidate)).resolve() if not Path(
        candidate).is_absolute() else Path(candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise DccContractError(
            f"a returned file must live inside the attempt namespace "
            f"under {root}: {candidate}") from None
    return resolved


def create_attempt(repo_root, exchange_path, capability, attempt_id
                   ) -> AttemptRecord:
    """Open a fresh attempt against a VERIFIED exchange package.

    The exchange is re-read byte for byte first. An attempt opened
    against a package that has drifted would bind an operator's work to
    bytes that no longer exist.
    """
    root = Path(repo_root).resolve()
    manifest_path = Path(exchange_path).resolve()
    verify_exchange(root, manifest_path)

    attempts_root = manifest_path.parent.parent / "attempts"
    attempt_root = attempts_root / str(attempt_id)
    try:
        attempt_root.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise DccContractError(
            f"attempt {attempt_id!r} already exists at {attempt_root}; a "
            f"retry is a NEW attempt id, because an attempt that can be "
            f"reopened is not evidence of what was done") from None

    record = {
        "schema": ATTEMPT_SCHEMA,
        "attempt_id": str(attempt_id),
        "capability": str(capability),
        "exchange_path": repo_relative(root, manifest_path),
        "exchange_sha256": sha256_file(manifest_path),
        "state": OPEN,
    }
    write_json_exclusive(attempt_root / ATTEMPT_MANIFEST, record)
    return AttemptRecord.from_dict(root, attempt_root, record)


def seal_return(attempt: AttemptRecord, manifest: dict, files: dict) -> Path:
    """Copy the returned files in, bind them by digest, and seal.

    The manifest is written LAST and with mode `x`, so a half-written
    return can never be read as a complete one and a sealed return can
    never be quietly revised.
    """
    if not isinstance(files, dict) or not files:
        raise DccContractError(
            "a return must carry at least one file; an attempt that "
            "produced nothing is a refusal, not an empty success")

    if attempt.return_manifest_path.exists():
        raise DccContractError(
            f"attempt {attempt.attempt_id!r} is already sealed at "
            f"{attempt.return_manifest_path}; a correction is a new "
            f"attempt")

    document = dict(manifest)
    declared = str(document.get("exchange_sha256", ""))
    if declared != attempt.exchange_sha256:
        raise DccContractError(
            f"this return names the wrong exchange: manifest says "
            f"{declared or '(none)'} and attempt "
            f"{attempt.attempt_id!r} was opened against "
            f"{attempt.exchange_sha256}")

    named = str(document.get("attempt_id", ""))
    if named != attempt.attempt_id:
        raise DccContractError(
            f"this return names attempt {named or '(none)'!r} but is "
            f"being sealed into attempt {attempt.attempt_id!r}")

    # resolve and check EVERY source before copying any of them, so a
    # refusal never leaves a partly-populated return directory
    resolved = {}
    for role, source in files.items():
        candidate = _inside_namespace(attempt.repo_root, source)
        if not candidate.is_file():
            raise DccContractError(
                f"returned file for role {role!r} does not exist: "
                f"{candidate}")
        resolved[str(role)] = candidate

    return_dir = attempt.return_directory

    # THE MANIFEST IS VALIDATED BEFORE A SINGLE BYTE IS COPIED. The rows
    # are built from the SOURCES (hashed in place); the copy happens only
    # once the whole document has passed the schema. An earlier version
    # copied first and validated last, so a return refused for a missing
    # review image left its mesh behind in return/ and the corrected seal
    # collided with it.
    artifacts, review_images, plan = [], [], []
    seen_names: set[str] = set()
    for role, source in sorted(resolved.items()):
        if source.name in seen_names:
            raise DccContractError(
                f"two returned files would land on {source.name}; "
                f"a return names each file once")
        seen_names.add(source.name)
        destination = return_dir / source.name
        if destination.exists():
            raise DccContractError(
                f"{destination} already exists; a return directory is "
                f"written once, by the seal, and never over something")
        row = {
            "role": role,
            "path": repo_relative(attempt.repo_root, destination),
            "sha256": sha256_file(source),
            "bytes": source.stat().st_size,
        }
        artifacts.append(row)
        plan.append((source, destination, row["sha256"]))
        if role.endswith(("_board", "_render", "_capture", "_image")):
            review_images.append(row["path"])

    document["artifacts"] = artifacts
    document["review_images"] = review_images
    validate(document, "return")

    return_dir.mkdir(parents=True, exist_ok=True)
    for source, destination, digest in plan:
        # copyfile, never move: the operator keeps their own output
        shutil.copyfile(source, destination)
        if sha256_file(destination) != digest:
            raise DccContractError(
                f"returned file {source} changed while it was being "
                f"sealed")
    return write_json_exclusive(attempt.return_manifest_path, document)


def read_attempt(repo_root, attempt_path) -> AttemptRecord:
    """Load one attempt record from disk."""
    root = Path(attempt_path).resolve()
    record = json.loads(
        (root / ATTEMPT_MANIFEST).read_text(encoding="utf-8"))
    if record.get("schema") != ATTEMPT_SCHEMA:
        raise DccContractError(
            f"{root / ATTEMPT_MANIFEST} is not an {ATTEMPT_SCHEMA} record")
    return AttemptRecord.from_dict(repo_root, root, record)


def verify_return(repo_root, manifest_path) -> dict:
    """Re-read every returned byte. A stored digest is a CLAIM.

    The same discipline the exchange verifier uses: the manifest says
    what the files were, and only the files say what they are.
    """
    root = Path(repo_root).resolve()
    path = Path(manifest_path).resolve()
    document = json.loads(path.read_text(encoding="utf-8"))
    validate(document, "return")

    for row in document["artifacts"]:
        on_disk = root / row["path"]
        if not on_disk.is_file():
            raise DccContractError(
                f"the return declares {row['path']} but it is missing")
        digest = sha256_file(on_disk)
        if digest != row["sha256"]:
            raise DccContractError(
                f"{row['path']} has changed since it was sealed: the "
                f"return claims {row['sha256']} and the bytes are "
                f"{digest}")
        size = on_disk.stat().st_size
        if size != row["bytes"]:
            raise DccContractError(
                f"{row['path']} is {size} bytes and the return claims "
                f"{row['bytes']}")
    return document
