"""Diagnostic candidates can never be promoted (c007 build order W2).

A diagnostic build is permitted on a red host plan (Chronicle contract 2026-10-18: frozen gates govern promotion only).  Its candidate hash is
recorded in an append-only registry; `freeze_component` (the only promotion path) refuses any candidate whose sha256 is in it.  The registry is
read live on every freeze, never cached.  No bpy.
"""
from __future__ import annotations

import json
from pathlib import Path

REGISTRY_REL = "contracts/components/lord-z/diagnostic-candidates.json"
SCHEMA = "af-diagnostic-candidates/1"


class DiagnosticRefused(RuntimeError):
    pass


def registry_path(repo_root) -> Path:
    return Path(repo_root) / REGISTRY_REL


def load(repo_root) -> dict:
    path = registry_path(repo_root)
    if not path.is_file():
        return {"schema": SCHEMA, "candidates": {}}
    try:
        doc = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise DiagnosticRefused(f"diagnostic registry {path} is unreadable: {exc}") from exc
    if doc.get("schema") != SCHEMA or not isinstance(doc.get("candidates"), dict):
        raise DiagnosticRefused(f"diagnostic registry {path} has an unknown shape")
    return doc


def register(repo_root, candidate_sha256: str, *, candidate_path: str, iteration: str, reason: str) -> dict:
    """Append one entry.  An existing entry is never rewritten (re-registering the same hash is a no-op)."""
    if not candidate_sha256 or len(candidate_sha256) != 64:
        raise DiagnosticRefused("a diagnostic entry needs the candidate's sha256")
    doc = load(repo_root)
    if candidate_sha256 not in doc["candidates"]:
        doc["candidates"][candidate_sha256] = {"candidate_path": str(candidate_path).replace("\\", "/"), "iteration": iteration, "label": "DIAGNOSTIC",
                                               "reason": reason, "promotable": False}
        path = registry_path(repo_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", "utf-8")
    return doc["candidates"][candidate_sha256]


def refusal(repo_root, candidate_sha256) -> str | None:
    """The reason a candidate may not be promoted, or None."""
    entry = load(repo_root)["candidates"].get(str(candidate_sha256))
    if entry is None:
        return None
    return (f"candidate {candidate_sha256[:12]} is a DIAGNOSTIC build ({entry.get('iteration')}): {entry.get('reason')}; "
            "a diagnostic candidate can never be promoted")


def require_promotable(repo_root, candidate_sha256) -> None:
    why = refusal(repo_root, candidate_sha256)
    if why:
        raise DiagnosticRefused(why)
