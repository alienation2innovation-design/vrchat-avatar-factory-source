"""An approved avatar master, resolved BY HASH — and named by nobody here.

Gary issues VISUAL_PASS on a candidate; this module is the
machine-readable half of that decision, in the same shape as
``champion.py``: a hash, not a path.

WHY THE RECORD IS DATA AND THIS IS ONLY A LOADER
    The record has to name the generator that produced the asset -- that
    is the whole point of provenance. This file may not: the neutrality
    scan forbids any generator's name under ``factory/`` outside a
    provider package, and it is right to, because the stack order is
    expected to change.

    Both are true at once, so they are separated. The RECORD lives in
    ``agents/approved/<avatar>-<version>-master.json``, outside the scan
    root, where it names the provider, the model and the task freely.
    This LOADER reads it, verifies bytes against the recorded digest,
    and refuses anything else. Swapping providers changes a JSON file
    and touches no code -- which is the property the scan exists to
    protect.

WHY A HASH AND NOT A PATH
    ``builds/`` is gitignored in its entirety, so no vaulted asset is in
    version control. A path is not a durable identity: the same path can
    hold different bytes on two machines, or nothing at all. Every
    consumer resolves by SHA-256, so a wrong or moved mesh is a loud
    failure rather than a quiet substitution.

WHY LOSING THE FILE MAY NOT BE SURVIVABLE
    A procedural candidate is reproducible from tracked code. A hosted
    one is not: the model is not ours, hosted generation is not
    deterministic, and vendor asset retention is measured in days. A
    record may therefore say ``reproducible: false``, and when it does,
    :func:`resolve` refuses a missing file by telling the caller to
    restore a backup rather than regenerate -- because regenerating
    would spend money and return a DIFFERENT asset.

WHAT THIS MODULE MAY NEVER DO
    It never writes, never moves and never rewrites a master. An
    approved asset is read-only to the entire factory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

APPROVAL_LOADER_VERSION = "afgen-approved-loader-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Where approval records live. Outside ``factory/`` on purpose.
RECORD_DIR = "agents/approved"

#: Fields a record must carry. A record missing any of them cannot be
#: audited later, which is the only reason it exists.
REQUIRED_FIELDS = (
    "avatar_version", "gate", "approved_by", "approved_utc",
    "glb_sha256", "glb_bytes", "vault_dir", "rights", "approves",
)

__all__ = [
    "APPROVAL_LOADER_VERSION",
    "ApprovedMasterError",
    "record_path",
    "load_record",
    "master_path",
    "file_sha256",
    "resolve",
    "verify",
]


class ApprovedMasterError(RuntimeError):
    """A refusal: the record is unusable, or the bytes are not the
    approved master's."""


def record_path(avatar: str, version: str,
                repo_root: Path | str | None = None) -> Path:
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    return root / RECORD_DIR / f"{avatar}-{version}-master.json"


def load_record(avatar: str, version: str,
                repo_root: Path | str | None = None) -> dict[str, Any]:
    """The approval record, with every structural violation at once."""
    path = record_path(avatar, version, repo_root)
    if not path.is_file():
        raise ApprovedMasterError(
            f"no approval record at {path}. An asset nobody recorded an "
            f"approval for is not approved.")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ApprovedMasterError(f"{path} is not valid JSON: {exc}") from exc

    problems = [f"{field}: required field is missing"
                for field in REQUIRED_FIELDS if field not in record]
    if not isinstance(record.get("rights"), Mapping):
        problems.append("rights: must be an object")
    elif record["rights"].get("commercial_use_cleared") is not False:
        # A visual approval is not a commercial one, ever. Two gates.
        problems.append(
            "rights.commercial_use_cleared: a visual approval never "
            "clears commercial use; these are two separate gates and "
            "this loader will not carry a record that conflates them")
    if problems:
        raise ApprovedMasterError(f"{path}: " + "; ".join(problems))
    return record


def master_path(record: Mapping[str, Any],
                repo_root: Path | str | None = None) -> Path:
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    return root / str(record["vault_dir"]) / str(
        record.get("master_filename", "model.glb"))


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(record: Mapping[str, Any],
           repo_root: Path | str | None = None) -> dict[str, Any]:
    """Hash what is on disk against what was approved. Never raises."""
    path = master_path(record, repo_root)
    if not path.is_file():
        return {"present": False, "matches": False, "path": path.as_posix(),
                "expected": record["glb_sha256"], "got": None}
    got = file_sha256(path)
    return {"present": True, "matches": got == record["glb_sha256"],
            "path": path.as_posix(), "expected": record["glb_sha256"],
            "got": got, "bytes": path.stat().st_size}


def resolve(avatar: str, version: str,
            repo_root: Path | str | None = None) -> Path:
    """The approved master, verified by hash. Refuses anything else."""
    record = load_record(avatar, version, repo_root)
    status = verify(record, repo_root)
    if not status["present"]:
        detail = ""
        if record.get("reproducible") is False:
            detail = (" It is NOT reproducible from tracked code"
                      + (f" -- {record['reproducibility_note']}"
                         if record.get("reproducibility_note") else "")
                      + " -- so restore it from a backup rather than"
                        " regenerating it.")
        raise ApprovedMasterError(
            f"the approved master for {avatar} {version} is not on this "
            f"machine ({status['path']}).{detail}")
    if not status["matches"]:
        raise ApprovedMasterError(
            f"{status['path']} does not hash to the approved master: "
            f"expected {status['expected']}, got {status['got']}. Refusing "
            f"to hand back an asset nobody approved.")
    return Path(status["path"])
