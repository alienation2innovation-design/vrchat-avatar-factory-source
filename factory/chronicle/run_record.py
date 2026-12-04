"""The launcher-boundary precondition (CHRONICLE RESTORE directive, 2026-10-15, section 1.2/1.5): NO WRITER RUN WITHOUT A LIVE RECORDER.

`require_run_started` is called by `run_visible_writer` and by the Supervisor torso job before any window, state file, viewer release or Blender process exists.  It

  1. retrieves from the Chronicle - at run start, in this process - the decision and lesson events whose SCOPE covers the run's region (the "decisions this build operates under"),
  2. refuses when no cited scope covers the region (a build whose region is outside every cited scope stops before Blender opens),
  3. appends a `run_started` event (actor supervisor, status REPORTED: the Supervisor asserts the run began, nothing has verified its outcome) naming those event ids, and
  4. READS THE EVENT BACK from the events file in this same process; if it is not there the launch is refused.

No event, no Blender.  Read-only renders (profile `views`) are not writer launches and are exempt.
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

from factory.chronicle.event import ChronicleError
from factory.chronicle.writer import Chronicle

#: scope phrases that cover EVERY visible region of the character (recorded Gary / Lead scopes)
UNIVERSAL_SCOPES = ("every lord z visible-region writer", "the entire lord z character", "every lord z writer", "every lord z visible region, garment and item")      # the last is lord-z seq 55 (the final target governs appearance)
GOVERNING_TYPES = ("decided", "lesson_retained")


class RunRefused(RuntimeError):
    pass


def _scope_text(e: dict) -> str:
    d = e.get("decision") if isinstance(e.get("decision"), dict) else {}
    parts = [e.get("scope"), d.get("scope"), e.get("applies_to"), (e.get("subject") or {}).get("path") if isinstance(e.get("subject"), dict) else None]
    return " ".join(str(p) for p in parts if p).lower()


def covers(event: dict, region: str) -> bool:
    """True when the event's recorded scope names the region, or is a universal visible-region scope.  Superseded events do not govern."""
    if event.get("event_type") not in GOVERNING_TYPES or event.get("status") == "SUPERSEDED":
        return False
    t = _scope_text(event)
    region = region.lower()
    return region in t or any(u in t for u in UNIVERSAL_SCOPES)


def decisions_for(repo_root, avatar_id: str, region: str) -> list:
    """The decisions this build operates under, straight from the Chronicle (and the aliases of the product): event id, seq, date, actor, type, status, scope, headline."""
    out = []
    for av in {avatar_id, "lord-zyvrax"} if avatar_id == "lord-z" else {avatar_id}:
        c = Chronicle(repo_root, av)
        if not c.path.is_file():
            continue
        for e in c.read():
            if covers(e, region):
                d = e.get("decision") if isinstance(e.get("decision"), dict) else {}
                out.append({"avatar": av, "seq": e.get("seq"), "event_id": e.get("event_id"), "date": str(e.get("timestamp_utc"))[:10], "event_type": e.get("event_type"), "actor": e.get("actor_type"),
                            "status": e.get("status"), "scope": e.get("scope") or d.get("scope"), "headline": str(e.get("headline") or d.get("verdict") or "")[:200]})
    return out


def declared_regions(repo_root, avatar_id):
    """The product's declared visible regions (`r15-<region>` tasks of its direct plan), or None when the plan cannot be read for this product."""
    import json
    p = Path(repo_root) / "contracts" / "pipeline" / f"{avatar_id}-components.json"
    if not p.is_file():
        return None
    return {t["task_id"][4:] for t in json.loads(p.read_text("utf-8")).get("tasks", []) if str(t.get("task_id", "")).startswith("r15-")}


def require_run_started(repo_root, *, avatar_id: str = "lord-z", region: str, stage: str, candidate: str, task_id: str | None = None, run_id: str | None = None,
                        chronicle=None, extra: dict | None = None,
                        authority_resolver=None) -> dict:
    """Append and read back the `run_started` event; return {"event": ..., "decisions": [...], "read_back": True}.  Raises RunRefused (nothing launched) on any failure."""
    c = chronicle or Chronicle(repo_root, avatar_id)
    if avatar_id == "lord-z":
        from factory import source_authority
        resolver = authority_resolver or source_authority.resolve
        try:
            authority = resolver(avatar_id, repo_root=repo_root)
        except Exception as exc:
            raise RunRefused(
                f"RUN REFUSED before any Blender or output: source authority refused ({exc})"
            ) from exc
    else:
        authority = None
    known = declared_regions(repo_root, avatar_id)
    if known is not None and region not in known:
        raise RunRefused(f"RUN REFUSED before any Blender or output: region {region!r} is not a declared visible region of {avatar_id} ({sorted(known)}), so it is outside every cited scope")
    try:
        decisions = decisions_for(repo_root, avatar_id, region)
    except (ChronicleError, OSError) as exc:
        raise RunRefused(f"RUN REFUSED before any Blender or output: the Chronicle cannot be read ({exc})") from exc
    if not decisions:
        raise RunRefused(f"RUN REFUSED before any Blender or output: region {region!r} is outside every cited Chronicle scope (no decision or lesson event covers it)")
    run_id = run_id or f"{stage}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{uuid.uuid4().hex[:8]}"
    try:
        event, _created = c.append("run_started", actor_type="supervisor", status="REPORTED", admitted_by="supervisor", subject={"path": str(candidate)},
                                   logical_key=f"run:{run_id}", run_id=run_id, region=region, stage=stage, task_id=task_id,
                                   decisions_operated_under=[d["event_id"] for d in decisions], decision_count=len(decisions),
                                   source_authority=authority, **(extra or {}))
    except ChronicleError as exc:
        raise RunRefused(f"RUN REFUSED before any Blender or output: the run_started event could not be appended ({exc})") from exc
    back = [e for e in c.read() if e.get("event_id") == event["event_id"]]
    if len(back) != 1 or back[0].get("run_id") != run_id:
        raise RunRefused("RUN REFUSED before any Blender or output: the run_started event was appended but not read back from the Chronicle")
    return {"event": back[0], "decisions": decisions, "read_back": True, "run_id": run_id}


def region_of(launch: dict | None) -> str | None:
    """`r15-torso-back-pelvis` -> `torso-back-pelvis` (the launch request's bound task names the region)."""
    tid = (launch or {}).get("task_id")
    return tid[4:] if isinstance(tid, str) and tid.startswith("r15-") else tid
