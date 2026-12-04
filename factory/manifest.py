"""Build manifest: hashes and provenance.

The manifest is the reproducibility record of a build: the exact spec
hash, the verified Blender pin it ran under, the factory git commit,
and a SHA-256 of every artifact in the build directory. Provenance is
not optional — an unresolvable git state is a hard error.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from factory.blender_locator import BlenderInfo
from factory.gitenv import git_env

REPO_ROOT = Path(__file__).resolve().parent.parent

MANIFEST_NAME = "manifest.json"


class ManifestError(Exception):
    """Provenance for the build could not be recorded."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(repo_root: str | Path = REPO_ROOT) -> dict:
    def _git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=str(repo_root), capture_output=True, timeout=60,
            env=git_env()
        )
        if result.returncode != 0:
            raise ManifestError(
                f"git {' '.join(args)} failed in {repo_root}: "
                f"{result.stderr.decode('utf-8', errors='replace').strip()}"
            )
        return result.stdout.decode("utf-8", errors="replace").strip()

    try:
        commit = _git("rev-parse", "HEAD")
        dirty = _git("status", "--porcelain") != ""
    except OSError as exc:
        raise ManifestError(f"git is not available for provenance: {exc}") from None
    return {"commit": commit, "dirty": dirty}


def write_manifest(
    build_dir: str | Path,
    *,
    status: str,
    avatar_id: str,
    spec_sha256: str,
    blender: BlenderInfo,
    structural_fingerprint: str | None,
    repo_root: str | Path = REPO_ROOT,
) -> dict:
    """Write manifest.json (last artifact of the build) and return it.

    Hashes every file already present in the build directory; the
    manifest itself is excluded from its own file table.
    """
    if status not in ("PASS", "FAILED"):
        raise ManifestError(f"manifest status must be PASS or FAILED, got {status!r}")
    build_path = Path(build_dir)
    files = {
        entry.name: sha256_file(entry)
        for entry in sorted(build_path.iterdir())
        if entry.is_file() and entry.name != MANIFEST_NAME
    }
    manifest = {
        "status": status,
        "avatar_id": avatar_id,
        "spec_sha256": spec_sha256,
        "blender": {
            "exe": str(blender.exe),
            "version": blender.version,
            "build_hash": blender.build_hash,
        },
        "factory_git": git_provenance(repo_root),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "structural_fingerprint": structural_fingerprint,
        "files": files,
    }
    with open(build_path / MANIFEST_NAME, "xb") as handle:
        handle.write(json.dumps(manifest, indent=2).encode("utf-8"))
    return manifest
