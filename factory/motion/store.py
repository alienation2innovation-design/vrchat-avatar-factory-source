"""Where certificates live, and the rule that they are never mutated.

A CERTIFICATE IS A RECORD OF WHAT WAS TRUE WHEN. A superseded one is
kept exactly as issued, because that is what makes "who shipped the
broken Windows build" answerable next time -- the same reason
`CURRENT-PC-MASTER.json` keeps every superseded master unmodified.

So writing a certificate for a generation that already has one writes
a NEW file named by its own hash, and the `current` pointer moves. The
old file is never touched.

ONE CERTIFICATE PER ARTIFACT, and `master` is an artifact like any
other. A platform derivative gets its own, because it is a different
set of bytes that moves differently: the published Quest tier had rank
`Good`, no SDK alerts, and 17% of the master's vertices left on every
digit.
"""
from __future__ import annotations

import json
from pathlib import Path

CERT_DIR = Path("builds") / "_avatar"
CURRENT = "motion-certificates.json"


class StoreError(Exception):
    """A certificate that cannot be read or would overwrite one."""


def store_dir(repo_root, avatar_id: str) -> Path:
    return Path(repo_root) / CERT_DIR / avatar_id / "motion"


def index_path(repo_root, avatar_id: str) -> Path:
    return store_dir(repo_root, avatar_id) / CURRENT


def certificate_path(repo_root, avatar_id: str, artifact: str,
                     generation: str, sha: str) -> Path:
    safe = str(artifact).replace("/", "-")
    return store_dir(repo_root, avatar_id) / (
        f"{safe}-{generation}-{sha[:12]}.json")


def write(repo_root, certificate: dict) -> dict:
    """Write a certificate and point `current` at it.

    NEVER OVERWRITES. A file already at this path is the same
    certificate by construction -- the filename carries the
    certificate's own hash -- so a collision means identical bytes and
    is left alone rather than rewritten.
    """
    avatar_id = certificate.get("lineage_id") or certificate["avatar_id"]
    artifact = certificate.get("artifact") or "master"
    generation = certificate.get("generation") or "unknown"
    sha = certificate["certificate_sha256"]
    path = certificate_path(repo_root, avatar_id, artifact,
                            generation, sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            json.dumps(certificate, indent=2, sort_keys=True) + "\n",
            encoding="utf-8")

    index = _read_index(repo_root, avatar_id)
    history = index.setdefault("history", [])
    row = {"artifact": artifact, "generation": generation,
           "certificate_sha256": sha,
           "certificate_id": certificate.get("certificate_id"),
           "result": certificate.get("result"),
           "at_utc": certificate.get("at_utc"),
           "path": str(path.relative_to(Path(repo_root)))
                   .replace("\\", "/")}
    if row not in history:
        history.append(row)
    index.setdefault("current", {})[artifact] = row
    index["schema"] = "af-motion-certificate-index/1"
    index["avatar_id"] = avatar_id
    index["note"] = (
        "A superseded certificate is KEPT, exactly as issued. It is "
        "the record of what was true when, which is what makes 'who "
        "shipped the broken build' answerable. `current` is a "
        "pointer; nothing under `history` is ever rewritten.")
    _write_index(repo_root, avatar_id, index)
    return row


def _read_index(repo_root, avatar_id: str) -> dict:
    path = index_path(repo_root, avatar_id)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"{path} is unreadable: {exc}") from exc


def _write_index(repo_root, avatar_id: str, index: dict):
    path = index_path(repo_root, avatar_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def current(repo_root, avatar_id: str, artifact="master",
            generation=None):
    """The certificate current for one artifact, or None.

    A CERTIFICATE FOR ANOTHER GENERATION IS NOT CURRENT. Passing
    `generation` is how a caller says which one it needs, and getting
    None back is the honest answer -- stale evidence never satisfies a
    newer generation.
    """
    index = _read_index(repo_root, avatar_id)
    row = (index.get("current") or {}).get(artifact)
    if row is None:
        return None
    if generation is not None and row.get("generation") != generation:
        return None
    path = Path(repo_root) / row["path"]
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def history(repo_root, avatar_id: str) -> list:
    return list(_read_index(repo_root, avatar_id).get("history") or [])
