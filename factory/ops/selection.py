"""Resolve a Studio selection without changing production/plan-source authority."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def resolve(repo, subject):
    """Validate live bytes and join the selected pointer to an existing manifest.

    A UI selection is evidence scope only, never promotion or a runtime verdict.
    Missing or ambiguous joins fail instead of choosing a newer filename.
    """
    slug = lambda value: isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,80}", value)
    if not isinstance(subject, dict) or set(subject) != {"product", "candidate"} or not slug(subject.get("product")):
        raise ValueError("select a product and supply its candidate identity")
    repo, product, candidate = Path(repo), subject["product"], subject["candidate"]
    if candidate is None:
        if not (repo / "avatar-projects" / product / "PROJECT.json").is_file():
            raise ValueError("selected product has no project entry")
        return {"product": product, "avatar_id": product, "candidate": None}
    if not isinstance(candidate, dict) or set(candidate) != {"tag", "sha256"} or not slug(candidate.get("tag")) or not isinstance(candidate.get("sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", candidate["sha256"]):
        raise ValueError("selected candidate requires a tag and SHA-256")
    tag, sha = candidate["tag"], candidate["sha256"]
    relative = "avatar-projects/%s/ship/SHIP-CANDIDATE-%s.json" % (product, tag)
    pointer = repo / relative
    try:
        record = json.loads(pointer.read_text(encoding="utf-8"))
        if record.get("current_sha256") != sha:
            raise ValueError("selected candidate hash no longer matches its ship pointer")
        source = record.get("current") or record.get("candidate_path")
        if not isinstance(source, str) or not source:
            raise ValueError("selected pointer does not name its candidate file")
        path = Path(source)
        if not path.is_absolute():
            path = repo / path
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != sha:
            raise ValueError("selected candidate bytes no longer match their SHA-256")
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("selected candidate source/pointer is unavailable: %s" % type(exc).__name__) from exc
    matches = []
    for manifest in (repo / "manifests").glob("*.json"):
        try:
            doc = json.loads(manifest.read_text(encoding="utf-8"))
            target = (doc.get("provenance") or {}).get("master_pointer")
            if isinstance(target, str) and target.replace("\\", "/") == relative:
                matches.append(manifest.stem)
        except (OSError, ValueError):
            continue
    if len(matches) != 1:
        raise ValueError("selected candidate requires one unambiguous manifest; found %d" % len(matches))
    return {"product": product, "avatar_id": matches[0], "candidate": dict(candidate), "pointer": str(pointer),
            "reason": record.get("reason"), "lead_disposition": record.get("lead_disposition"),
            "scope": "Selected evidence only; not approval, promotion, or runtime test-menu identity."}
