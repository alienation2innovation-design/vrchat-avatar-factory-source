# blender_scripts/authoring/preserve/job.py
"""The preserve stages' job contract. Host-importable (no bpy)."""
from __future__ import annotations

import json
from pathlib import Path

JOB_SCHEMA = "af-preserve-blender-job/1"
ACTIONS = ("probe", "remesh", "assemble", "buffers")


class JobError(SystemExit):
    def __init__(self, why: str):
        super().__init__(f"preserve job refused: {why}")


def load_job(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise JobError(f"job file is absent: {path}")
    try:
        job = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise JobError(f"job file unreadable: {exc}")
    if not isinstance(job, dict) or job.get("schema") != JOB_SCHEMA:
        raise JobError(f"schema must be {JOB_SCHEMA!r}")
    if job.get("action") not in ACTIONS:
        raise JobError(f"action must be one of {ACTIONS}")
    for key in ("repo_root", "source_sha256", "inputs", "outputs"):
        if key not in job:
            raise JobError(f"job lacks {key!r}")
    if not isinstance(job["inputs"], dict) or not isinstance(job["outputs"], dict):
        raise JobError("inputs and outputs must be objects")
    sha = job["source_sha256"]
    if not (isinstance(sha, str) and len(sha) == 64):
        raise JobError("source_sha256 must be a full sha256")
    return job


def job_path_from_argv(argv=None) -> Path:
    import sys
    argv = list(sys.argv if argv is None else argv)
    tail = argv[argv.index("--") + 1:] if "--" in argv else []
    if "--job" not in tail or tail.index("--job") + 1 >= len(tail):
        raise JobError("usage: ... -- --job <job.json>")
    return Path(tail[tail.index("--job") + 1])
