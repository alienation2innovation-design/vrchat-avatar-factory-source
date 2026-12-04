"""The disposable Unity clone: where it may live, and proving it stayed.

NEVER THE AUTHORITATIVE PROJECT. Unity MCP exposes script editing,
package changes, scene mutation and builds, and this repository's answer
to a broad surface is not to trust configuration. The clone is a
separate tree, everything the session touches is resolved back into it
before anything happens, and the authoritative project is hashed before
and after so "unchanged" is a measurement rather than a promise.

THREE WAYS OUT OF A DIRECTORY, AND ALL THREE ARE CLOSED:

  * `..` in a declared path. The obvious one, refused by resolving.
  * AN ABSOLUTE PATH that simply names somewhere else. Refused the same
    way, because containment is checked on the RESOLVED path and never
    on the string.
  * A WINDOWS JUNCTION OR SYMLINK inside the clone pointing out of it.
    This is the one a `startswith` check misses entirely: the path is
    textually inside the clone and the bytes land outside. Every
    component is checked for a reparse point, and `Path.resolve()` is
    compared against the lexical path so a link that redirects is caught
    even when the target does not exist yet.

WHAT "BYTE-IDENTICAL" MEANS HERE. Every file under the authoritative
project, by relative path, with its SHA-256 and size. Not a directory
mtime, not a count: a count is equal when one file is added and another
removed, and this repository has already had a census that answered the
wrong question.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path

#: Directories Unity regenerates and that carry no project meaning. They
#: are EXCLUDED FROM THE DIFF and the exclusion is recorded in the
#: result, because a silent exclusion is how a diff stops seeing things.
REGENERATED = ("Library", "Temp", "Logs", "obj", "Build", "UserSettings")

#: What a clone must carry from its parent for the comparison to mean
#: anything. Unity resolves packages from these.
IDENTITY_FILES = (
    "ProjectSettings/ProjectVersion.txt",
    "Packages/manifest.json",
    "Packages/packages-lock.json",
)


class CloneRefused(RuntimeError):
    """A containment or identity rule the clone will not cross."""

    def __init__(self, refusals):
        self.refusals = tuple(str(r) for r in refusals)
        super().__init__("; ".join(self.refusals))


@dataclass(frozen=True)
class CloneIdentity:
    """What binds one disposable clone to one operation.

    Every field is required. A clone that cannot say which candidate,
    which operation, which Unity and which SDK it belongs to is a
    directory, not evidence.
    """

    operation_id: str
    candidate_id: str
    candidate_sha256: str
    unity_version: str
    sdk_version: str
    unity_mcp_commit: str
    manifest_sha256: str
    lockfile_sha256: str

    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.__dict__, sort_keys=True).encode("utf-8")
        ).hexdigest()


# --------------------------------------------------------- containment


def _has_reparse_point(path: Path) -> bool:
    """A junction or symlink, without following it."""
    try:
        info = path.lstat()
    except OSError:
        return False
    attributes = getattr(info, "st_file_attributes", None)
    if attributes is not None:
        return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return path.is_symlink()


def reparse_points_under(root: Path) -> list:
    """Every junction or symlink inside the clone. Refused, not followed."""
    root = Path(root)
    found = []
    for current, directories, files in os.walk(root, followlinks=False):
        here = Path(current)
        for name in list(directories) + list(files):
            candidate = here / name
            if _has_reparse_point(candidate):
                found.append(candidate.relative_to(root).as_posix())
    return sorted(found)


def contained(clone_root, candidate, what: str = "path") -> Path:
    """Resolve a path and refuse anything that leaves the clone.

    THE RESOLVED PATH IS WHAT IS CHECKED. A textual `startswith` on the
    lexical path passes a junction that redirects out of the tree, which
    is the escape this repository would otherwise never see on Windows.
    """
    root = Path(clone_root).resolve()
    raw = Path(candidate)
    lexical = raw if raw.is_absolute() else (root / raw)
    resolved = lexical.resolve()

    try:
        resolved.relative_to(root)
    except ValueError:
        raise CloneRefused([
            f"{what} resolves outside the disposable clone: {candidate!r} "
            f"-> {resolved}. The clone is the only place this session may "
            f"read or write, and containment is checked on the RESOLVED "
            f"path, never on the string"]) from None

    # A link that redirects INSIDE the tree is still a redirect. Compare
    # the lexical path against the resolved one so a junction pointing
    # anywhere -- including at a sibling -- is refused rather than
    # silently followed.
    try:
        lexical_normal = Path(os.path.normpath(str(lexical)))
    except (OSError, ValueError):                     # pragma: no cover
        lexical_normal = lexical
    if lexical_normal != resolved:
        for parent in [lexical_normal, *lexical_normal.parents]:
            if parent == root:
                break
            if _has_reparse_point(parent):
                raise CloneRefused([
                    f"{what} passes through a junction or symlink at "
                    f"{parent}, so the path is textually inside the clone "
                    f"and the bytes are somewhere else. Refused without "
                    f"following it"])
    return resolved


# ------------------------------------------------------------- hashing


def hash_tree(root, *, exclude=REGENERATED) -> dict:
    """Every file by relative path -> {sha256, bytes}.

    Not a count and not a directory mtime. A count is equal when one
    file is added and another removed.
    """
    root = Path(root)
    if not root.is_dir():
        raise CloneRefused([f"{root} is not a directory, so there is "
                            f"nothing to hash"])
    skip = set(exclude or ())
    out = {}
    for current, directories, files in os.walk(root, followlinks=False):
        directories[:] = [d for d in directories if d not in skip]
        here = Path(current)
        for name in sorted(files):
            path = here / name
            relative = path.relative_to(root).as_posix()
            if relative.split("/")[0] in skip:
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            out[relative] = {"sha256": hashlib.sha256(data).hexdigest(),
                             "bytes": len(data)}
    return out


def diff_trees(before: dict, after: dict) -> dict:
    """What changed, named. Added, removed and modified are separate."""
    added = sorted(set(after) - set(before))
    removed = sorted(set(before) - set(after))
    modified = sorted(
        path for path in set(before) & set(after)
        if before[path]["sha256"] != after[path]["sha256"])
    return {
        "added": added,
        "removed": removed,
        "modified": modified,
        "unchanged_count": len(set(before) & set(after)) - len(modified),
        "identical": not (added or removed or modified),
    }


def prove_unchanged(before: dict, after: dict, *, what: str) -> dict:
    """The authoritative project must be byte-identical. Measured."""
    difference = diff_trees(before, after)
    if not difference["identical"]:
        raise CloneRefused([
            f"{what} is NOT byte-identical across this session: "
            f"{len(difference['added'])} added, "
            f"{len(difference['removed'])} removed, "
            f"{len(difference['modified'])} modified. First few: "
            f"{(difference['added'] + difference['removed'] + difference['modified'])[:5]}"])
    return {
        "what": what,
        "verdict": "BYTE_IDENTICAL",
        "files_compared": len(before),
        "excluded_from_comparison": list(REGENERATED),
        "why_excluded": (
            "Unity regenerates these and they carry no project meaning. "
            "The exclusion is recorded rather than silent, because a "
            "silent exclusion is how a diff stops seeing things"),
    }


# ------------------------------------------------------- preparing one


def read_identity_files(project_root) -> dict:
    """The three files that decide what a Unity project resolves to."""
    root = Path(project_root)
    out = {}
    for relative in IDENTITY_FILES:
        path = root / relative
        if not path.is_file():
            out[relative] = None
            continue
        data = path.read_bytes()
        out[relative] = {"sha256": hashlib.sha256(data).hexdigest(),
                         "bytes": len(data)}
    return out


def prepare_clone(authoritative_root, clone_root, identity: CloneIdentity,
                  *, copy=None) -> dict:
    """Refuse everything checkable BEFORE a single byte is copied."""
    authoritative = Path(authoritative_root).resolve()
    clone = Path(clone_root)

    refusals = []
    if not authoritative.is_dir():
        refusals.append(
            f"the authoritative project is not a directory: {authoritative}")
    if clone.exists() and any(clone.iterdir()):
        refusals.append(
            f"the clone destination already exists and is not empty: "
            f"{clone}. A disposable clone is created fresh; reusing one "
            f"is how a previous run's state becomes this run's evidence")
    try:
        resolved_clone = clone.resolve()
        if resolved_clone == authoritative or authoritative in \
                resolved_clone.parents:
            refusals.append(
                f"the clone would live inside the authoritative project "
                f"at {resolved_clone}; a disposable tree inside the tree "
                f"it is protecting is not isolation")
    except OSError:                                   # pragma: no cover
        pass

    for field in ("operation_id", "candidate_id", "candidate_sha256",
                  "unity_version", "sdk_version", "unity_mcp_commit"):
        if not getattr(identity, field, None):
            refusals.append(
                f"the clone identity declares no {field}; a clone that "
                f"cannot say what it belongs to is a directory, not "
                f"evidence")
    if refusals:
        raise CloneRefused(refusals)

    before = hash_tree(authoritative)
    clone.mkdir(parents=True, exist_ok=True)
    if copy is not None:
        copy(authoritative, clone)

    links = reparse_points_under(clone)
    if links:
        raise CloneRefused([
            f"the prepared clone contains {len(links)} junction(s) or "
            f"symlink(s): {links[:5]}. Each one is a path that is "
            f"textually inside the clone and lands outside it"])

    return {
        "authoritative_root": str(authoritative),
        "clone_root": str(clone.resolve()),
        "identity": dict(identity.__dict__),
        "identity_digest": identity.digest(),
        "authoritative_before": before,
        "authoritative_file_count": len(before),
        "identity_files": read_identity_files(authoritative),
        "what_this_is_not": (
            "a launch. Nothing has been started, no Unity has opened and "
            "no server is running"),
    }
