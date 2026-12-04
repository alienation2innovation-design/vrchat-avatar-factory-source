"""Shared plumbing for the Lord Z Blender modules.

WHAT A MODULE MAY TRUST. A job file written by `tools.af.lord_z_components`
names the snapshots the host materialized through the source census
and the full digest each must hash to. `require_snapshots` rehashes
every one INSIDE Blender before any of them is opened: the host held a
deny-write/delete lease across this child's lifetime, and the child
still checks, because a lease is a control and a digest is evidence.

NO MODULE HERE OPENS A PATH IT WAS NOT HANDED. There is no environment
fallback, no "latest" scan, no default source.

JSON is written with LF and sorted keys so a receipt hashes the same
way on every platform.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

JOB_SCHEMA = "af-lord-z-blender-job/1"


class JobError(SystemExit):
    """A job this module refuses. Exits Blender non-zero."""

    def __init__(self, message: str):
        super().__init__(f"lord_z: {message}")


@dataclass(frozen=True, slots=True)
class Snapshot:
    source_id: str
    role: str
    path: Path
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class AuthoringContext:
    avatar_id: str
    lineage_id: str
    component_id: str
    source_records: tuple[Snapshot, ...]
    foundation_sha256: str | None
    input_candidate_sha256: str | None
    output_dir: Path


@dataclass(frozen=True, slots=True)
class DefectPacket:
    """The frozen defect an iteration > i000 corrects: read from the job,
    never from a lane's prose. `None` for i000."""
    defect_id: str
    target_component_id: str
    parent_candidate_sha256: str
    mutable_mask_sha256: str
    next_sequence: int
    path: str


@dataclass(frozen=True, slots=True)
class CorrectionReceipt:
    """What a component module returns to the runner: the candidate it
    wrote and its digest, the members it produced, and what it changed.
    The runner, not the module, writes the iteration receipt."""
    component_id: str
    candidate_path: Path
    candidate_sha256: str
    members: tuple[str, ...]
    changed: Mapping[str, object]
    seconds: float


def defect_from_job(job: dict) -> DefectPacket | None:
    if not job.get("defect_id"):
        return None
    packet = job.get("defect") or {}
    for key in ("target_component_id", "parent_candidate_sha256",
                "mutable_mask_sha256", "next_sequence"):
        if key not in packet:
            raise JobError(f"job names defect {job['defect_id']} but its "
                           f"packet lacks {key!r}")
    return DefectPacket(job["defect_id"], packet["target_component_id"],
                        packet["parent_candidate_sha256"],
                        packet["mutable_mask_sha256"],
                        int(packet["next_sequence"]),
                        str(job.get("defect_path")))


def sha256_file(path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def job_path_from_argv(argv=None) -> Path:
    """`... -- --job <path>`; nothing else is accepted."""
    argv = list(sys.argv if argv is None else argv)
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    if len(argv) != 2 or argv[0] != "--job":
        raise JobError(f"expected `-- --job <path>`, got {argv!r}")
    return Path(argv[1])


def load_job(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise JobError(f"job file is absent: {path}")
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise JobError(f"job file unreadable: {exc}")
    if not isinstance(job, dict) or job.get("schema") != JOB_SCHEMA:
        raise JobError(f"job schema must be {JOB_SCHEMA!r}")
    for key in ("action", "component", "snapshots", "receipt", "staging",
                "avatar_id", "lineage_id"):
        if key not in job:
            raise JobError(f"job lacks {key!r}")
    if job["avatar_id"] != "lord-z" or job["lineage_id"] != "lord-z-full-rebuild-v1":
        raise JobError("job is not for lord-z / lord-z-full-rebuild-v1")
    return job


def require_snapshots(job: dict) -> tuple[Snapshot, ...]:
    """Rehash every snapshot the job names, before any is opened."""
    out = []
    for row in job["snapshots"]:
        path = Path(row["path"])
        if not path.is_absolute() or not path.is_file():
            raise JobError(f"snapshot is not an absolute file path: {path}")
        sha, size = sha256_file(path)
        if sha != row["sha256"] or size != int(row["bytes"]):
            raise JobError(
                f"snapshot {row['source_id']} at {path} hashes {sha} "
                f"({size} bytes); the job binds {row['sha256']} "
                f"({row['bytes']} bytes). Refusing to open it.")
        out.append(Snapshot(row["source_id"], row["role"], path, sha, size))
    return tuple(out)


def context_from_job(job: dict, snapshots) -> AuthoringContext:
    return AuthoringContext(
        avatar_id=job["avatar_id"], lineage_id=job["lineage_id"],
        component_id=job["component"], source_records=tuple(snapshots),
        foundation_sha256=job.get("foundation_sha256"),
        input_candidate_sha256=job.get("input_candidate_sha256"),
        output_dir=Path(job["staging"]))


def write_json_lf(path, doc, *, exclusive: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_BINARY", 0)
    if exclusive:
        flags |= os.O_EXCL
    else:
        flags |= os.O_TRUNC
    fd = os.open(path, flags, 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(text.encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return path


def transaction_owner(what: str) -> str:
    """Every mutation entrypoint calls this itself."""
    return assert_inherited_transaction(what)


def blender_version() -> str:
    try:
        import bpy
        return ".".join(str(v) for v in bpy.app.version)
    except ImportError:
        return "not-in-blender"
