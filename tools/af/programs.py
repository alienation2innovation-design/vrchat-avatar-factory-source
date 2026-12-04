"""The PROGRAMS register reader (contracts/pipeline/programs.json): which PAUSED/ACTIVE programs overlap the work about to be planned.  Printed by the lessons plan brief so a paused program is met BEFORE a new one is invented."""
from __future__ import annotations

import json
import re
from pathlib import Path

REGISTER = Path(__file__).resolve().parents[2] / "contracts" / "pipeline" / "programs.json"
STOP = {"with", "that", "this", "from", "into", "when", "then", "lord", "avatar", "work", "plan", "build", "region", "stage", "the", "and", "for"}


def tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9]{4,}", (text or "").lower()) if t not in STOP}


def overlapping(text: str, register: Path = REGISTER, statuses=("PAUSED", "ACTIVE")) -> list:
    rows = json.loads(Path(register).read_text(encoding="utf-8"))["rows"]
    want = tokens(text)
    hits = []
    for r in rows:
        if r["status"] not in statuses or r.get("kind") in ("research", "rejected"):
            continue
        common = want & tokens(r["id"] + " " + r["scope"])
        if len(common) >= 2 or (common and r.get("kind") == "program"):
            hits.append((len(common), r))
    return [r for _, r in sorted(hits, key=lambda x: -x[0])][:8]


def brief(text: str, register: Path = REGISTER) -> str:
    rows = overlapping(text, register)
    if not rows:
        return "PROGRAMS: no PAUSED/ACTIVE program overlaps this scope (docs/PROGRAMS.md)."
    out = ["PROGRAMS that overlap this scope (docs/PROGRAMS.md): resume or consciously supersede, do not re-invent:"]
    for r in rows:
        out.append(f"  {r['status']:6} {r['id']}: {r['scope'][:110]} | resume when: {r['resume_condition'][:110]}")
    return "\n".join(out)
