"""Checkpoint the project, then copy the source assets in.

WHY THE CHECKPOINT IS NOT OPTIONAL

Assembly rewrites a folder inside a Unity project and reimports an FBX.
Both are recoverable, but only if the previous state was written down
first. The checkpoint is taken before anything is touched and names the
run that will follow it.

WHY THE FROZEN ASSETS ARE ONLY EVER READ

The approved Zyvrax artefacts are the product. This pipeline copies FROM
them and never to them, and the copy is verified by digest so a silent
truncation cannot reach Unity looking like a model.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

#: Where checkpoints go. One directory per run, never overwritten.
CHECKPOINT_DIR = Path("builds") / "_avatar" / "_checkpoints"


class StageError(Exception):
    """A source asset that cannot be staged. The run stops."""


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint(repo_root: Path, manifest: dict) -> dict:
    """Copy aside whatever assembly is about to overwrite.

    Only the factory's own folder is captured: the rest of the project
    is Unity's, and copying a `Library/` is neither useful nor quick.
    """
    repo_root = Path(repo_root).resolve()
    project = repo_root / manifest["unity"]["project"]
    import_root = manifest["unity"].get("import_root")
    stamp = _utc()
    avatar_id = manifest["avatar"]["id"]
    target = repo_root / CHECKPOINT_DIR / f"{avatar_id}-{stamp}"
    target.mkdir(parents=True, exist_ok=True)

    saved = []
    for relative in _owned_paths(manifest):
        source = project / relative
        if not source.exists():
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, destination,
                            dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)
        saved.append(relative)

    record = {
        "schema": "af-avatar-checkpoint/1",
        "avatar_id": avatar_id,
        "taken_utc": stamp,
        "project": str(project),
        "path": str(target),
        "saved": saved,
        "import_root": import_root,
        "note": ("empty `saved` means there was nothing to preserve "
                 "yet -- the first assembly of this avatar"),
    }
    (target / "checkpoint.json").write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record


def _owned_paths(manifest: dict) -> list:
    """Everything under the project that assembly may rewrite."""
    unity = manifest["unity"]
    out = []
    for key in ("import_root", "scene", "prefab"):
        value = unity.get(key)
        if value:
            out.append(value)
    return out


def stage_sources(repo_root: Path, manifest: dict) -> dict:
    """Copy the FBX and its textures into the project.

    Copied rather than referenced: a Unity project that reaches outside
    its own `Assets/` for a model is a project that builds differently
    on the next machine.
    """
    repo_root = Path(repo_root).resolve()
    project = repo_root / manifest["unity"]["project"]
    import_root = manifest["unity"].get("import_root")
    sources = manifest.get("source_assets") or {}
    if not import_root:
        raise StageError("the manifest declares no unity.import_root")
    if not sources.get("fbx"):
        raise StageError("the manifest declares no source_assets.fbx")

    target = project / import_root
    target.mkdir(parents=True, exist_ok=True)

    copied = []
    for kind, relative in _sources(sources):
        source = repo_root / relative
        if not source.is_file():
            raise StageError(f"{kind} is missing: {relative}")
        # The frozen source keeps its own name; the imported copy may
        # be renamed so the Unity project carries the current identity.
        wanted = (sources.get("fbx_as") if kind == "fbx" else None)
        destination = target / (wanted or source.name)
        before = sha256(source)
        # Only rewrite when the bytes differ: an unchanged FBX that is
        # re-copied is an FBX Unity reimports for no reason, and the
        # reimport is the slow part of every run.
        if not destination.is_file() or sha256(destination) != before:
            shutil.copy2(source, destination)
        after = sha256(destination)
        if after != before:
            raise StageError(
                f"{kind} did not copy intact: {relative} "
                f"({before[:12]} -> {after[:12]})")
        copied.append({
            "kind": kind,
            "from": str(relative),
            "asset_path": f"{import_root}/{destination.name}",
            "sha256": after,
            "bytes": destination.stat().st_size,
        })

    return {"schema": "af-avatar-staged/1",
            "import_root": import_root,
            "assets": copied}


def _sources(sources: dict):
    yield "fbx", sources["fbx"]
    for texture in sources.get("textures") or []:
        yield "texture", texture
