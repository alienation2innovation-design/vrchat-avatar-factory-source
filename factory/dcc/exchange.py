"""Build and verify the immutable exchange package.

ONE DECLARED OPERATION, ONE SEALED DIRECTORY. The canonical Blender
writer exports the files; this module copies them into a fresh package,
binds every one of them by SHA-256 and byte count, and writes the
manifest LAST. Nothing here imports `bpy`, opens a `.blend` or launches
Blender -- the package is a host-side artifact about files that already
exist.

THREE LIES THIS MODULE EXISTS TO MAKE IMPOSSIBLE.

*A half-written package readable as a complete one.* The build happens
in a sibling `<name>.building` directory and arrives by a single
`os.replace`. There is no moment at which the destination exists and is
incomplete, and a `.building` directory left by a crashed run is a
REFUSAL rather than something to resume -- resuming would mix the bytes
of two operations.

*A package whose declared digests stopped describing its bytes.*
`verify_exchange` re-reads every byte. It never trusts the stored digest
or the stored size, and it refuses an UNDECLARED file found inside the
package, because a sealed package that grew a file was written into
after it was sealed.

*A comparison in which the target and the candidate are secretly the
same file.* Handing an external tool a "target" and a "base" that are
byte-identical tells it the work is already done, and every downstream
difference measurement then reports a perfect match it never achieved.
`DISTINCT_SUBJECT_GROUPS` names the roles where that must be refused.

The export does not modify the source candidate. Sources are opened
read-only and copied with `shutil.copyfile`, which leaves the source
mtime alone; each source is hashed before AND after the copy, so a
source that changed underneath the build is a refusal rather than a
package bound to bytes that no longer exist.
"""
from __future__ import annotations

import copy as _copy
import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from factory.dcc.model import Artifact, DccContractError
from factory.dcc.schema import load_and_validate, validate

#: Roles whose subjects must be genuinely different objects. Two roles
#: inside one group may not carry the same bytes. This is the
#: "comparison contamination" refusal: a target that IS the candidate
#: makes every later difference measurement meaningless, and it fails
#: silently rather than loudly, which is why it needs a gate.
DISTINCT_SUBJECT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"target_mesh", "base_mesh", "candidate_mesh", "sculpt_mesh",
               "game_resolution_mesh"}),
    frozenset({"target_board", "candidate_board"}),
)

#: The builder owns these. An operation that supplies them is trying to
#: describe files it did not hash.
BUILDER_OWNED_KEYS = ("artifacts", "review_images")

#: Row keys a caller may supply for one source file.
SOURCE_KEYS = frozenset({"role", "source", "filename", "review"})

#: Roles that default to being part of the visual handoff.
REVIEW_SUFFIXES = ("_board", "_render", "_capture", "_image")

MANIFEST_NAME = "exchange.json"
BUILDING_SUFFIX = ".building"


# --------------------------------------------------------------- values


@dataclass(frozen=True)
class ExchangeRecord:
    """A sealed exchange package, as values rather than a directory."""

    repo_root: Path
    root: Path
    manifest_path: Path
    manifest: dict
    artifacts: tuple[Artifact, ...]
    review_images: tuple[str, ...]

    def artifact(self, role: str) -> Artifact:
        for row in self.artifacts:
            if row.role == role:
                return row
        raise DccContractError(
            f"the exchange declares no artifact with role {role!r}")

    def file(self, role: str) -> Path:
        """The absolute path of one declared role."""
        return self.repo_root / self.artifact(role).path


# ------------------------------------------------------------- plumbing


def sha256_file(path) -> str:
    """The digest of what is on disk right now, read in chunks."""
    return _digest_and_size(Path(path))[0]


def _digest_and_size(path: Path) -> tuple[str, int]:
    running = hashlib.sha256()
    total = 0
    with open(path, "rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            running.update(block)
            total += len(block)
    return running.hexdigest(), total


def write_json_exclusive(path, document) -> Path:
    """Write a JSON file that must not already exist, with LF endings.

    `x` rather than `w`: the manifest is the seal, and a seal that
    overwrote a previous one would let a second run claim a package it
    did not build. `newline="\\n"` because `Path.write_text` emits CRLF
    on Windows, which would change the manifest's own digest between
    platforms.
    """
    target = Path(path)
    text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    with open(target, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return target


def contained(root, candidate, what: str = "path") -> Path:
    """Resolve `candidate` and refuse anything outside the repository.

    A relative path is taken against the repository root. `..` and an
    absolute path are both ways of naming a file the operation never
    declared, and `resolve()` collapses them before the comparison, so
    `builds/../../escaped` cannot pass by looking relative.
    """
    base = Path(root).resolve()
    target = Path(candidate)
    if not target.is_absolute():
        target = base / target
    resolved = Path(os.path.normpath(str(target)))
    try:
        resolved = resolved.resolve()
    except OSError:  # pragma: no cover - unreadable path components
        pass
    if resolved != base and base not in resolved.parents:
        raise DccContractError(
            f"{what} is outside the repository: {resolved} "
            f"(repository root {base})")
    return resolved


def repo_relative(root, path) -> str:
    """The repository-relative, forward-slash form of one path."""
    base = Path(root).resolve()
    return Path(path).resolve().relative_to(base).as_posix()


def _package_filename(row: dict, source: Path) -> str:
    """Where one source lands inside the package, as a posix suffix."""
    raw = row.get("filename")
    name = str(raw) if raw is not None else source.name
    as_path = Path(name)
    if as_path.is_absolute() or ".." in as_path.parts or not as_path.parts:
        raise DccContractError(
            f"artifact filename must be relative to the package and stay "
            f"inside it: {name!r}")
    if as_path.drive or as_path.root:
        raise DccContractError(
            f"artifact filename must be relative to the package and stay "
            f"inside it: {name!r}")
    return as_path.as_posix()


def _is_review(row: dict, role: str) -> bool:
    if "review" in row:
        return bool(row["review"])
    return role.endswith(REVIEW_SUFFIXES)


# ------------------------------------------------------------ pre-flight


def _checked_sources(sources) -> list[dict]:
    """Normalise the source rows and refuse them before any I/O."""
    rows = list(sources or [])
    if not rows:
        raise DccContractError(
            "an exchange needs at least one source artifact; an empty "
            "package would declare a handoff that carries nothing")

    prepared: list[dict] = []
    roles: set[str] = set()
    names: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise DccContractError(
                f"each exchange source must be a mapping, not {type(row)}")
        unknown = set(row) - SOURCE_KEYS
        if unknown:
            raise DccContractError(
                f"unknown key(s) in an exchange source: {sorted(unknown)}")
        role = str(row.get("role", "")).strip()
        if not role:
            raise DccContractError("every exchange source needs a role")
        if role in roles:
            raise DccContractError(
                f"duplicate role in exchange sources: {role!r}; a role "
                f"names one subject, so two files cannot claim it")
        roles.add(role)

        if row.get("source") is None:
            raise DccContractError(
                f"exchange source missing for role {role!r}")
        source = Path(row["source"])
        if not source.exists():
            raise DccContractError(
                f"exchange source does not exist: {source}")
        if not source.is_file():
            raise DccContractError(
                f"exchange source is not a file: {source}")
        if source.stat().st_size == 0:
            raise DccContractError(
                f"exchange source is empty: {source}; a zero-byte export "
                f"is a failed export, not an artifact")

        name = _package_filename(row, source)
        if name in names:
            raise DccContractError(
                f"duplicate path in exchange package: {name!r}; two "
                f"artifacts cannot occupy one file")
        names.add(name)

        prepared.append({"role": role, "source": source, "filename": name,
                         "review": _is_review(row, role)})

    if not any(row["review"] for row in prepared):
        raise DccContractError(
            "an exchange needs at least one review image; a visual "
            "handoff with no picture cannot be reviewed")
    return prepared


def _checked_operation(operation) -> dict:
    """Copy the operation scalars and refuse a caller-declared file set."""
    if not isinstance(operation, dict):
        raise DccContractError(
            f"the operation must be a mapping, not {type(operation)}")
    for key in BUILDER_OWNED_KEYS:
        if key in operation:
            raise DccContractError(
                f"the operation may not declare {key!r}; the builder owns "
                f"it, because only the builder hashed the bytes")
    document = _copy.deepcopy(operation)
    document.setdefault("schema", "af-dcc-exchange/1")

    # Refuse a bad operation BEFORE copying a single byte. The synthetic
    # row satisfies the array minimums so the scalar fields are what the
    # contract actually judges here.
    probe = dict(document)
    probe["artifacts"] = [{"role": "preflight",
                           "path": "builds/_dcc/preflight",
                           "sha256": "0" * 64, "bytes": 1}]
    probe["review_images"] = ["builds/_dcc/preflight"]
    validate(probe, "exchange")
    return document


def _distinct_subjects(artifacts) -> None:
    """Refuse two roles in one group that carry the same bytes."""
    by_role = {row.role: row for row in artifacts}
    for group in DISTINCT_SUBJECT_GROUPS:
        present = sorted(role for role in group if role in by_role)
        for index, first in enumerate(present):
            for second in present[index + 1:]:
                if by_role[first].sha256 == by_role[second].sha256:
                    raise DccContractError(
                        f"roles {first!r} and {second!r} are required to be "
                        f"distinct subjects but carry the same bytes "
                        f"(sha256 {by_role[first].sha256[:12]}...); a "
                        f"comparison against itself always matches")


# ------------------------------------------------------------- the build


def copy_and_hash(repo_root: Path, package: Path, row: dict) -> Artifact:
    """Copy one source into the package and bind it by digest and size.

    The source is hashed BEFORE and AFTER the copy, and the copy is
    hashed too. A source that changed mid-build, or a copy that does not
    reproduce it, is a refusal -- a package whose digests describe bytes
    that no longer exist is worse than no package.
    """
    source = Path(row["source"])
    before, size = _digest_and_size(source)

    destination = package / row["filename"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)

    after, after_size = _digest_and_size(source)
    if (after, after_size) != (before, size):
        raise DccContractError(
            f"exchange source changed while it was being copied: {source}")

    copied, copied_size = _digest_and_size(destination)
    if (copied, copied_size) != (before, size):
        raise DccContractError(
            f"copied bytes differ from the source: {source} -> "
            f"{destination}")

    return Artifact(role=row["role"],
                    path=repo_relative(repo_root, destination),
                    sha256=copied, bytes=copied_size)


def exchange_manifest(operation: dict, artifacts, review_images) -> dict:
    document = dict(operation)
    document["artifacts"] = [
        {"role": row.role, "path": row.path, "sha256": row.sha256,
         "bytes": row.bytes}
        for row in artifacts]
    document["review_images"] = list(review_images)
    return document


def build_exchange(repo_root, operation, sources, destination
                   ) -> ExchangeRecord:
    """Seal one immutable exchange package, atomically, or refuse.

    Nothing is readable at `destination` until the whole package,
    manifest included, is complete: it is assembled in a sibling
    `.building` directory and arrives by one `os.replace`.
    """
    root = Path(repo_root).resolve()
    final = contained(root, destination, "exchange destination")
    if final.exists():
        raise DccContractError(
            f"exchange destination already exists: {final}; an exchange "
            f"package is immutable, so a correction is a new operation")
    temporary = final.with_name(final.name + BUILDING_SUFFIX)
    if temporary.exists():
        raise DccContractError(
            f"unfinished exchange exists: {temporary}; remove it "
            f"deliberately rather than resuming a build whose provenance "
            f"is unknown")

    prepared = _checked_sources(sources)
    scalars = _checked_operation(operation)

    temporary.mkdir(parents=True)
    try:
        artifacts = tuple(copy_and_hash(root, temporary, row)
                          for row in prepared)
        _distinct_subjects(artifacts)
        by_role = {row.role: row for row in artifacts}
        review_images = [by_role[row["role"]].path
                         for row in prepared if row["review"]]
        manifest = exchange_manifest(scalars, artifacts, review_images)
        # Validated against the real bytes' paths before it is written,
        # so a refused manifest never reaches the disk at all.
        validate(_relocated(manifest, root, temporary, final), "exchange")
        write_json_exclusive(temporary / MANIFEST_NAME,
                             _relocated(manifest, root, temporary, final))
        os.replace(temporary, final)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return read_exchange_record(root, final / MANIFEST_NAME)


def _relocated(manifest: dict, root: Path, temporary: Path,
               final: Path) -> dict:
    """Rewrite `.building` paths to the sealed package's own paths.

    The bytes are hashed where they are built; the manifest must
    describe where they will LIVE, because the package is moved into
    place whole and a path naming the temporary directory would be
    dangling the instant it succeeded.
    """
    building = repo_relative(root, temporary)
    sealed = repo_relative(root, final)

    def swap(path: str) -> str:
        if path == building:
            return sealed
        if path.startswith(building + "/"):
            return sealed + path[len(building):]
        return path

    document = dict(manifest)
    document["artifacts"] = [dict(row, path=swap(row["path"]))
                             for row in manifest["artifacts"]]
    document["review_images"] = [swap(image)
                                 for image in manifest["review_images"]]
    return document


# ------------------------------------------------------------ the checks


def read_exchange_record(repo_root, manifest_path) -> ExchangeRecord:
    """Load a sealed manifest into values. Does not re-read the bytes."""
    root = Path(repo_root).resolve()
    path = contained(root, manifest_path, "exchange manifest")
    if not path.is_file():
        raise DccContractError(f"exchange manifest does not exist: {path}")
    document = load_and_validate(path, "exchange")
    artifacts = tuple(
        Artifact(role=row["role"], path=row["path"], sha256=row["sha256"],
                 bytes=row["bytes"])
        for row in document["artifacts"])
    return ExchangeRecord(
        repo_root=root, root=path.parent, manifest_path=path,
        manifest=document, artifacts=artifacts,
        review_images=tuple(document["review_images"]))


def verify_exchange(repo_root, manifest_path) -> dict:
    """Re-read every byte of a package and refuse any divergence.

    The stored digest and the stored size are treated as CLAIMS, never
    as measurements: both are recomputed from the file. The digest is
    checked first, so a file whose content changed reports a digest
    failure rather than the incidental size difference.
    """
    root = Path(repo_root).resolve()
    path = contained(root, manifest_path, "exchange manifest")
    if not path.is_file():
        raise DccContractError(f"exchange manifest does not exist: {path}")
    document = load_and_validate(path, "exchange")

    package = path.parent
    package_rel = repo_relative(root, package)
    declared: set[str] = set()

    for row in document["artifacts"]:
        relative = row["path"]
        if not (relative == package_rel
                or relative.startswith(package_rel + "/")):
            raise DccContractError(
                f"artifact escapes the exchange package: {relative} is not "
                f"inside {package_rel}")
        declared.add(relative)

    for row in document["artifacts"]:
        relative = row["path"]
        on_disk = root / relative
        if not on_disk.is_file():
            raise DccContractError(
                f"declared artifact is missing from the exchange package: "
                f"{relative}")
        found, size = _digest_and_size(on_disk)
        if found != row["sha256"]:
            raise DccContractError(
                f"digest mismatch for {relative}: the manifest declares "
                f"{row['sha256']} and the bytes hash to {found}")
        if size != row["bytes"]:
            raise DccContractError(
                f"byte count mismatch for {relative}: the manifest declares "
                f"{row['bytes']} and the file is {size}")

    for image in document["review_images"]:
        if image not in declared:
            raise DccContractError(
                f"review image is not a declared artifact: {image}; an "
                f"image nothing hashed is not evidence")

    for found_path in sorted(package.rglob("*")):
        if found_path.is_dir():
            continue
        relative = repo_relative(root, found_path)
        if relative == f"{package_rel}/{MANIFEST_NAME}":
            continue
        if relative not in declared:
            raise DccContractError(
                f"undeclared file in exchange package: {relative}; a sealed "
                f"package that grew a file was written into after it was "
                f"sealed")

    return document
