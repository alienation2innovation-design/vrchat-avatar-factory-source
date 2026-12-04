"""Shared evidence binding: a file that exists and hashes is not a measurement of THIS candidate (record_not_live).

Acceptance evidence is a typed document, `af-evidence/1`:

    {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "...", "run_utc": "...",
     "subject": {"candidate_sha256": "<hex>", "sources": {"<source id>": "<hex>", ...}},
     "covers": {"<check id>": {"verdict": "PASS", "measured": {...non-empty...}, "items": {"<id>": {"verdict": "PASS"}}}}}

`bind` accepts it for ONE check only if it resolves, hashes, has this schema and the MEASUREMENT type (a feasibility
demonstration or any other type is refused whatever the wrapper says), names exactly the candidate (and source manifest) being
certified, covers that check with a PASS and non-empty measurements, and, where items are required, passes every one.
One comprehensive report may cover several checks; file uniqueness is not required.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCHEMA = "af-evidence/1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def is_hex(x):
    return isinstance(x, str) and bool(HEX64.match(x))


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def bind(repo, rel, claimed_sha, check_id, candidate_sha256, sources=None, items=None, label=None):
    label = label or check_id
    pre = "%s: " % label
    if not rel or not isinstance(rel, str):
        return [pre + "evidence names no file"]
    q = Path(rel)
    f = q if q.is_absolute() else Path(repo) / q
    if not f.is_file() or f.stat().st_size == 0:
        return [pre + "evidence %r does not resolve to a file" % rel]
    if not is_hex(claimed_sha):
        return [pre + "evidence names no sha256"]
    if sha256_file(f) != claimed_sha:
        return [pre + "evidence sha256 does not match the file"]
    try:
        doc = json.loads(f.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError):
        return [pre + "evidence is not a typed %s document" % SCHEMA]
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [pre + "evidence is not a typed %s document (schema %r)" % (SCHEMA, doc.get("schema") if isinstance(doc, dict) else None)]
    if doc.get("type") != "MEASUREMENT":
        return [pre + "evidence type %r is not a MEASUREMENT" % doc.get("type")]
    out = []
    subj = doc.get("subject") or {}
    if subj.get("candidate_sha256") != candidate_sha256:
        out.append(pre + "evidence subject is not the candidate being certified")
    if sources is not None and subj.get("sources") != dict(sources):
        out.append(pre + "evidence subject sources are not the registered source manifest")
    cov = (doc.get("covers") or {}).get(check_id)
    if not isinstance(cov, dict):
        out.append(pre + "evidence does not cover this check")
        return out
    if cov.get("verdict") != "PASS":
        out.append(pre + "evidence verdict for this check is %r" % cov.get("verdict"))
    if not isinstance(cov.get("measured"), dict) or not cov["measured"]:
        out.append(pre + "evidence carries no measurements for this check")
    if items:
        got = cov.get("items") or {}
        miss = [i for i in items if not isinstance(got.get(i), dict) or got[i].get("verdict") != "PASS"]
        if miss:
            out.append(pre + "evidence does not pass item(s): " + ", ".join(sorted(miss)))
    return out
