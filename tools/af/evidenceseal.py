"""A tracked seal over evidence that git does not track.

WHY THIS EXISTS. `builds/` is gitignored. Every lane's `result.json`,
every replay, every refusal matrix and every proof document a wave
produces lives there and NOTHING IN GIT CAN NOTICE IF IT CHANGES. The
integration of a wave therefore rests on artifacts that are, from the
repository's point of view, invisible and unversioned.

That is not a hypothetical. `tests/unit/generation_meshy/
test_artifacts.py` and `tests/unit/generation_vault/test_evidence.py`
both WRITE into a finished lane's output namespace during an ordinary
`pytest` run -- `builds/_agents/afgen-c1-transport/` and
`builds/_agents/afgen-c1-vault/` respectively. A Lead who ran the unit
suite between accepting a lane and integrating it was reading, after
the run, files the run itself had rewritten. There was no mechanism
that could have told anyone.

THE SEAL IS THE MECHANISM. It records, for a named set of evidence
namespaces, every file's size and sha256 at the moment the Lead
accepted them, together with the git SHAs that fix what was accepted:
the worker commit, the merge commit, and the repo HEAD. The seal is
written to a TRACKED path. That is the whole point -- an untracked
seal over untracked evidence proves nothing, because both can be
rewritten by the same accident.

`verify` recomputes and reports three kinds of violation, separately,
because they mean different things:

    MODIFIED  the file is there and its bytes changed. Something wrote
              over accepted evidence.
    MISSING   the file the seal recorded is gone.
    ADDED     a file appeared inside a sealed namespace that the seal
              does not know about. Reported, never ignored: a namespace
              that grew is a namespace something wrote into.

WHAT THIS IS NOT. It is not a signature and it is not tamper-proof
against a determined author -- anyone who can rewrite the evidence can
rewrite the seal. It defends against the failure that actually
happened, which is a test suite silently rewriting production evidence
that nobody was watching, and it makes that failure loud and dated
instead of invisible.

REUSES THE EXISTING DIGEST. Hashing is `hashlib.sha256` over raw file
BYTES, which is what every other artifact digest in this tree already
means for a file. This module deliberately adds no canonical-JSON
implementation: `af-f1-evidence-consolidation` is excluded from F1 for
a measured reason and a sixteenth dialect is exactly what that
exclusion exists to prevent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from factory.gitenv import git_env

SCHEMA_VERSION = "af-evidence-seal/1"

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

#: Read in blocks so a large artifact (a .glb, a render board) does not
#: have to be held in memory to be hashed.
_CHUNK = 1024 * 1024

MODIFIED = "MODIFIED"
MISSING = "MISSING"
ADDED = "ADDED"


class EvidenceSealError(Exception):
    """The seal could not be built or read."""


def sha256_file(path: Path) -> str:
    """sha256 over the raw bytes of one file."""
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(_CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _rel(repo_root: Path, path: Path) -> str:
    """Repo-relative, forward slashes, so a seal made on Windows is
    readable and comparable anywhere.  Lexical (os.path.abspath), never
    `resolve()`: a worktree's `builds/` is a junction onto the canonical
    builds root (tools/builds_root_migrate.py), and resolving through it
    turned every sealed path into one 'not in the subpath of' the repo."""
    import os
    return Path(os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(repo_root)))).as_posix()


def walk_namespace(repo_root: Path, namespace: str) -> list[Path]:
    """Every file under one namespace, sorted, excluding caches.

    `__pycache__` is skipped because it is a build product of reading
    the evidence, not evidence, and it changes whenever the interpreter
    version does.
    """
    import os
    root = Path(os.path.abspath(str(repo_root / namespace)))   # lexical: through a worktree's builds/ junction the names stay repo-relative (see _rel)
    if not root.is_dir():
        return []
    out = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        out.append(path)
    return sorted(out, key=lambda p: _rel(repo_root, p))


def seal_namespace(repo_root: Path, namespace: str) -> dict[str, Any]:
    """Hash every file under one evidence namespace."""
    files = []
    total = 0
    for path in walk_namespace(repo_root, namespace):
        size = path.stat().st_size
        total += size
        files.append({
            "path": _rel(repo_root, path),
            "bytes": size,
            "sha256": sha256_file(path),
        })
    return {
        "namespace": namespace.rstrip("/") + "/",
        "present": (repo_root / namespace).is_dir(),
        "file_count": len(files),
        "total_bytes": total,
        "files": files,
    }


def _git(repo_root: Path, *args: str) -> str:
    """One git fact, or '' when git cannot answer.

    Never raises: a seal is still worth having on a machine where git
    is unavailable, and a blank provenance field that says so is more
    honest than a seal that refused to exist.
    """
    try:
        done = subprocess.run(("git", *args), cwd=str(repo_root),
                              capture_output=True, text=True, timeout=30,
                              env=git_env())
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def seal(repo_root: Path,
         namespaces: Iterable[str],
         *,
         seal_id: str,
         why: str,
         lanes: list[dict[str, Any]] | None = None,
         at_utc: str | None = None) -> dict[str, Any]:
    """Build a seal document over the named evidence namespaces."""
    repo_root = Path(repo_root)
    sealed = [seal_namespace(repo_root, ns) for ns in namespaces]
    return {
        "schema_version": SCHEMA_VERSION,
        "seal_id": seal_id,
        "why": why,
        "sealed_at_utc": at_utc or datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "repo": {
            "head_sha": _git(repo_root, "rev-parse", "HEAD"),
            "branch": _git(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": _git(repo_root, "status", "--porcelain"),
        },
        "lanes": lanes or [],
        "totals": {
            "namespaces": len(sealed),
            "files": sum(n["file_count"] for n in sealed),
            "bytes": sum(n["total_bytes"] for n in sealed),
        },
        "namespaces": sealed,
    }


def verify(repo_root: Path, document: dict[str, Any]) -> list[dict[str, str]]:
    """Recompute a seal and report every disagreement.

    Returns a list of violations. An empty list means every sealed byte
    is exactly as it was. All three kinds are reported together rather
    than stopping at the first, so one run tells the whole story.
    """
    repo_root = Path(repo_root)
    violations: list[dict[str, str]] = []
    for entry in document.get("namespaces", []):
        namespace = entry["namespace"]
        recorded = {f["path"]: f for f in entry.get("files", [])}
        actual = {_rel(repo_root, p): p
                  for p in walk_namespace(repo_root, namespace)}

        for rel, want in sorted(recorded.items()):
            path = repo_root / rel
            if not path.is_file():
                violations.append({
                    "kind": MISSING,
                    "namespace": namespace,
                    "path": rel,
                    "detail": "the seal recorded this file and it is gone",
                })
                continue
            got = sha256_file(path)
            if got != want["sha256"]:
                violations.append({
                    "kind": MODIFIED,
                    "namespace": namespace,
                    "path": rel,
                    "sealed_sha256": want["sha256"],
                    "actual_sha256": got,
                    "sealed_bytes": str(want["bytes"]),
                    "actual_bytes": str(path.stat().st_size),
                    "detail": "accepted evidence was written over",
                })

        for rel in sorted(set(actual) - set(recorded)):
            violations.append({
                "kind": ADDED,
                "namespace": namespace,
                "path": rel,
                "detail": "a file appeared inside a sealed namespace",
            })
    return violations


def load(path: Path) -> dict[str, Any]:
    """Read a seal document, refusing a shape this module cannot check."""
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceSealError(f"{path}: {exc}") from exc
    if not isinstance(document, dict):
        raise EvidenceSealError(f"{path}: a seal must be a JSON object")
    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise EvidenceSealError(
            f"{path}: schema_version is {version!r}, expected "
            f"{SCHEMA_VERSION!r}")
    if not isinstance(document.get("namespaces"), list):
        raise EvidenceSealError(f"{path}: 'namespaces' must be a list")
    return document


def write(document: dict[str, Any], path: Path) -> Path:
    """Write a seal with LF endings on every platform.

    A CRLF seal on Windows and an LF seal elsewhere are different bytes
    for the same facts, and this file is tracked -- so it would show as
    a diff on every machine that touched it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(document, indent=2, sort_keys=False) + "\n")
    return path


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def _cmd_seal(args: argparse.Namespace) -> int:
    lanes = []
    if args.lanes_json:
        lanes = json.loads(Path(args.lanes_json).read_text(encoding="utf-8"))
    document = seal(args.repo_root, args.namespace,
                    seal_id=args.seal_id, why=args.why, lanes=lanes)
    write(document, Path(args.out))
    print(json.dumps({
        "seal_id": document["seal_id"],
        "out": str(args.out),
        "head_sha": document["repo"]["head_sha"],
        "totals": document["totals"],
    }, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    document = load(Path(args.seal))
    violations = verify(args.repo_root, document)
    report = {
        "seal_id": document.get("seal_id"),
        "sealed_at_utc": document.get("sealed_at_utc"),
        "sealed_head_sha": document.get("repo", {}).get("head_sha"),
        "verified_head_sha": _git(Path(args.repo_root), "rev-parse", "HEAD"),
        "files_checked": document.get("totals", {}).get("files"),
        "violation_count": len(violations),
        "verdict": "INTACT" if not violations else "VIOLATED",
        "violations": violations,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        write_path = Path(args.out)
        write_path.parent.mkdir(parents=True, exist_ok=True)
        with open(write_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(report, indent=2) + "\n")
    return 0 if not violations else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="evidenceseal",
        description="Seal and verify evidence that git does not track.")
    parser.add_argument("--repo-root", dest="repo_root", default=str(REPO_ROOT),
                        type=Path)
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("seal", help="record every byte under a namespace")
    s.add_argument("--namespace", action="append", required=True,
                   help="repo-relative evidence namespace; repeatable")
    s.add_argument("--seal-id", dest="seal_id", required=True)
    s.add_argument("--why", required=True)
    s.add_argument("--lanes-json", dest="lanes_json", default=None,
                   help="JSON file of lane provenance records to embed")
    s.add_argument("--out", required=True)
    s.set_defaults(func=_cmd_seal)

    v = sub.add_parser("verify", help="recompute and report every change")
    v.add_argument("--seal", required=True)
    v.add_argument("--out", default=None,
                   help="also write the verification report here")
    v.set_defaults(func=_cmd_verify)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
