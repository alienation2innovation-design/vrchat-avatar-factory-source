"""The Lead review queue for what recording agents / workers propose.

A worker's proposed event is EVIDENCE, never memory: `lessons.retrieve` reads only the Chronicle,
so a proposal that nobody admitted is invisible to every plan and writer. That invisibility is
what lost the Lord Z functional-eye method. Here every proposal is queued automatically when it is
written (`proposal.propose`) and stays UNREVIEWED -- visible in the plan brief, `lessons queue`,
and blocking the close of the iteration it was produced in -- until the Lead resolves it:

    ADMITTED:<chronicle event_id>      the Lead verified it and admitted it (the row must exist now)
    UPDATED_RECIPE:<recipe_id>@<sha12> the method went into a production recipe (it must resolve now)
    REJECTED:<why>                     verified wrong or redundant
    NON_TRANSFERABLE:<why>             true but specific to one candidate/lineage

State is DERIVED (record_not_live): a resolution that cites an event or recipe which no longer
exists reads as UNREVIEWED again. Queue files live under gitignored builds/_work/review-queue/.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

QUEUE = Path("builds") / "_work" / "review-queue"
SCHEMA = "af-review-queue-entry/1"
UNREVIEWED = "UNREVIEWED"
RESOLVED = "RESOLVED"
HEADS = ("ADMITTED", "UPDATED_RECIPE", "REJECTED", "NON_TRANSFERABLE")


class QueueError(Exception):
    pass


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main_repo(path):
    """The primary work tree for any checkout/worktree path, or None outside git."""
    try:
        done = subprocess.run(["git", "-C", str(path), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                              capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    return Path(done.stdout.strip()).parent


def _dir(repo_root, product):
    return Path(repo_root) / QUEUE / str(product)


def entry_id(event: dict) -> str:
    key = json.dumps({k: event.get(k) for k in ("avatar_id", "event_type", "logical_key", "subject", "event_id")},
                     sort_keys=True, default=str)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def enqueue(repo_root, product, event: dict, *, source_dir=None) -> dict:
    """Queue one proposed event. Idempotent on content; never trusts the event."""
    eid = entry_id(event)
    d = _dir(repo_root, product)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{eid}.json"
    if path.is_file():
        return json.loads(path.read_text("utf-8"))
    doc = {"schema": SCHEMA, "entry_id": eid, "product": product, "queued_utc": _utc(),
           "source_dir": str(source_dir) if source_dir else None, "trust": "UNTRUSTED_EVIDENCE",
           "event_type": event.get("event_type"), "headline": str(event.get("headline") or event.get("summary") or "")[:200],
           "event": event, "resolution": None}
    path.write_text(json.dumps(doc, indent=1, default=str), "utf-8")
    return doc


def _resolution_holds(repo_root, product, res) -> bool:
    head, _, tail = str(res.get("disposition") or "").partition(":")
    tail = tail.strip()
    if head not in HEADS or not tail:
        return False
    if head == "ADMITTED":
        from factory.chronicle import lessons as L
        from factory.chronicle.writer import Chronicle
        for m in L.product_scope(repo_root, product)["chronicles"]:
            if m["state"] == L.PRESENT and any(r.get("event_id") == tail for r in Chronicle(repo_root, m["avatar_id"]).read()):
                return True
        return False
    if head == "UPDATED_RECIPE":
        from factory import recipes as R
        rid, _, sha = tail.partition("@")
        try:
            return any(d["recipe_id"] == rid and d["_sha256"].startswith(sha) and len(sha) >= 8 for d in R.load_all(repo_root))
        except R.RecipeError:
            return False
    return len(tail) >= 10  # REJECTED / NON_TRANSFERABLE need a stated reason


def entries(repo_root, product) -> list:
    out = []
    d = _dir(repo_root, product)
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        doc = json.loads(p.read_text("utf-8"))
        res = doc.get("resolution")
        doc["state"] = RESOLVED if res and _resolution_holds(repo_root, product, res) else UNREVIEWED
        out.append(doc)
    return out


def pending(repo_root, product, *, since_utc=None) -> list:
    return [e for e in entries(repo_root, product) if e["state"] == UNREVIEWED
            and (since_utc is None or e["queued_utc"] >= since_utc)]


def resolve(repo_root, product, entry_id_, disposition: str, *, by="lead") -> dict:
    d = _dir(repo_root, product)
    path = d / f"{entry_id_}.json"
    if not path.is_file():
        raise QueueError(f"no queue entry {entry_id_!r} for {product!r}")
    res = {"disposition": disposition, "by": by, "resolved_utc": _utc()}
    if not _resolution_holds(repo_root, product, res):
        raise QueueError(f"disposition {disposition!r} does not hold: use one of {list(HEADS)} with a citation "
                         f"that exists now (ADMITTED:<event_id>, UPDATED_RECIPE:<id>@<sha>, or a stated reason)")
    doc = json.loads(path.read_text("utf-8"))
    doc["resolution"] = res
    path.write_text(json.dumps(doc, indent=1, default=str), "utf-8")
    return doc


def brief(repo_root, product) -> str:
    p = pending(repo_root, product)
    if not p:
        return "\n\nREVIEW QUEUE: nothing awaits the Lead.\n"
    lines = [f"\n\nREVIEW QUEUE: {len(p)} recorded result(s) are UNREVIEWED evidence -- not lessons, not recipes, "
             f"not retrievable. Verify and resolve each (`python -m tools.af.lessons queue --avatar {product}`):"]
    for e in p[:20]:
        lines.append(f"  {e['entry_id']} {e['event_type']} {e['headline']!r} (queued {e['queued_utc']})")
    return "\n".join(lines) + "\n"
