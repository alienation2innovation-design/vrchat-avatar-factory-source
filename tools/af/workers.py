"""Agent-level worker budget and live status (host only).  Separate from ``bounded_shell``, which controls OS descendants only.

Every worker launch is BOUND in an append-only JSONL registry (``builds/_work/workers/registry.jsonl``, gitignored): worker id, backend, model, reasoning effort, start time, total TTL
(clamped to 45 min), max turns (or UNSUPPORTED), task, expected deliverable, output namespace, parent mission and the mission-packet hash.  The Lead runs ``check`` at least every 5 minutes:
it appends an OBSERVE row (output bytes) and reports workers to CANCEL AND COLLECT when: the deliverable exists; the parent mission was superseded; 45 minutes elapsed; no progress for
10 minutes (no checkpoint and no output growth); or the Lead marked the deliverable not worth continued work.

HONESTY: repository code cannot forcibly stop an unwrapped Claude Desktop agent.  ``cancel`` RECORDS the cancellation; for a backend that only supports TaskStop the coordinating Lead performs
it (the row says ``enforced_by_code: false``).  Usage figures are recorded when the backend exposes them; otherwise they read UNAVAILABLE, never zero.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from factory.supervisor.lease import builds_root

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_TTL_S = 45 * 60
NO_PROGRESS_S = 10 * 60
CHECK_EVERY_S = 5 * 60
REQUIRED = ("worker_id", "backend", "model", "reasoning_effort", "task", "expected_deliverable", "output_namespace", "parent_mission")
TASKSTOP_BACKENDS = {"claude-desktop-agent", "claude-agent-tool", "agent-tool"}


class WorkerRefused(Exception):
    pass


class CircuitTripped(WorkerRefused):
    pass


def registry_path(repo_root=REPO_ROOT) -> Path:
    return builds_root(repo_root) / "_work" / "workers" / "registry.jsonl"


def _utc(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append(repo_root, row: dict) -> dict:
    p = registry_path(repo_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {**row, "ts": row.get("ts", time.time()), "ts_utc": _utc(row.get("ts"))}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def _rows(repo_root) -> list[dict]:
    p = registry_path(repo_root)
    if not p.is_file():
        return []
    out = []
    for line in p.read_text("utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append({"event": "CORRUPT_ROW", "raw": line[:80]})
    return out


def _tree_bytes(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    total = 0
    if p.is_dir():
        for q in p.rglob("*"):
            try:
                if q.is_file():
                    total += q.stat().st_size
            except OSError:
                pass
    return total


def _bind_paths(repo_root, worktree, fields: dict) -> dict:
    """Bind the output namespace and deliverable to ABSOLUTE paths.  A relative path resolves against the worker's own ``worktree`` (default: the registry repo); a worker
    whose output lives outside the registry repository must name that worktree, which must exist and contain the namespace - otherwise growth would read as zero."""
    base = Path(worktree) if worktree else Path(repo_root)
    if not base.is_absolute() or not base.is_dir():
        raise WorkerRefused(f"worktree {str(base)!r} is not an existing absolute directory")
    base = base.resolve()
    bound = {}
    for k in ("output_namespace", "expected_deliverable"):
        q = Path(str(fields[k]))
        q = (q if q.is_absolute() else base / q).resolve()
        if base != q and base not in q.parents:
            raise WorkerRefused(f"{k} {str(q)!r} is outside the bound worktree {str(base)!r}")
        bound[k] = str(q)
    return bound


def register(repo_root, *, packet: dict | None = None, ttl_s: int = MAX_TTL_S, max_turns=None, pid: int | None = None, now: float | None = None, worktree=None, **fields) -> dict:
    """Bind a launch.  Refuses a missing field, a duplicate live worker id, a STALE mission packet, and an output path that is not inside an existing absolute worktree."""
    missing = [k for k in REQUIRED if not str(fields.get(k) or "").strip()]
    if missing:
        raise WorkerRefused(f"launch record missing {missing}")
    fields = {**fields, **_bind_paths(repo_root, worktree, fields)}
    wid = fields["worker_id"]
    if any(r.get("event") == "LAUNCH" and r["worker_id"] == wid for r in _rows(repo_root)):
        raise WorkerRefused(f"worker id {wid!r} already launched; ids are never reused")
    packet_sha = "NONE"
    if packet is not None:
        from tools.af import mission_packet as MP
        problems = MP.verify(repo_root, packet)
        if problems:
            raise WorkerRefused("mission packet refused: " + "; ".join(problems))
        packet_sha = packet["packet_sha256"]
    return _append(repo_root, {"event": "LAUNCH", **{k: fields[k] for k in REQUIRED}, "ttl_s": min(int(ttl_s), MAX_TTL_S), "max_turns": max_turns if max_turns is not None else "UNSUPPORTED",
                               "packet_sha256": packet_sha, "pid": pid, "continuations": 0, "worktree": str(Path(worktree).resolve()) if worktree else str(Path(repo_root).resolve()),
                               **({"ts": now} if now is not None else {})})


def register_wave_launch(repo_root, wave: dict, item: dict, wave_id: str, manifest: dict | None = None, worktree=None) -> dict:
    """The launch binding for one `af-wave` lane.  Called BEFORE the worker is spawned: a refusal (missing field, reused id, STALE mission packet) means nothing is spawned.
    A wave may name ``mission_packet`` (a path); without one the record says ``packet_sha256: NONE`` rather than pretending a packet was bound."""
    packet = None
    if wave.get("mission_packet"):
        packet = json.loads((Path(repo_root) / wave["mission_packet"]).read_text("utf-8"))
    m = manifest or {}
    ns = m.get("output_namespace") or f"builds/_agents/{item['task_id']}/"
    outs = m.get("required_outputs") or [ns]
    return register(repo_root, packet=packet, worker_id=f"{wave_id}:{item['task_id']}", backend=str(wave.get("launcher") or "unknown"), model=str(wave.get("model") or "default"),
                    reasoning_effort=str(wave.get("effort") or wave.get("reasoning_effort") or "default"), task=str(item.get("label") or item["task_id"]), expected_deliverable=outs[0],
                    output_namespace=ns, parent_mission=str(wave.get("milestone") or wave.get("mission") or wave_id), ttl_s=int(wave.get("ttl_s") or MAX_TTL_S),
                    max_turns=wave.get("max_turns"), worktree=worktree or m.get("worktree") or item.get("worktree"))


def record_pid(repo_root, worker_id: str, pid: int) -> dict:
    return _append(repo_root, {"event": "PID", "worker_id": worker_id, "pid": pid})


def checkpoint(repo_root, worker_id: str, name: str, now: float | None = None) -> dict:
    return _append(repo_root, {"event": "CHECKPOINT", "worker_id": worker_id, "name": name, **({"ts": now} if now is not None else {})})


def usage(repo_root, worker_id: str, *, input_tokens: int | None = None, output_tokens: int | None = None, total_tokens: int | None = None, source: str = "backend") -> dict:
    if input_tokens is None and output_tokens is None and total_tokens is None:
        raise WorkerRefused("no usage figures given; leave usage unrecorded (it will read UNAVAILABLE), never record zero for 'unknown'")
    return _append(repo_root, {"event": "USAGE", "worker_id": worker_id, "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens, "source": source})


def supersede_mission(repo_root, mission: str, reason: str) -> dict:
    return _append(repo_root, {"event": "SUPERSEDE", "mission": mission, "reason": reason})


def mark_obsolete(repo_root, worker_id: str, reason: str) -> dict:
    return _append(repo_root, {"event": "OBSOLETE", "worker_id": worker_id, "reason": reason})


def _mine(rows, wid):
    return [r for r in rows if r.get("worker_id") == wid]


def derive(repo_root, now: float | None = None, *, with_bytes: bool = True) -> list[dict]:
    """One row per worker, derived from the registry replay (records are evidence; live state is derived)."""
    now = time.time() if now is None else now
    rows = _rows(repo_root)
    out = []
    for launch in (r for r in rows if r.get("event") == "LAUNCH"):
        wid = launch["worker_id"]
        mine = _mine(rows, wid)
        cks = [r for r in mine if r["event"] == "CHECKPOINT"]
        obs = [r for r in mine if r["event"] == "OBSERVE"]
        conts = [r for r in mine if r["event"] == "CONTINUE"]
        ended = [r for r in mine if r["event"] in ("CANCEL", "COLLECTED")]
        ns = Path(launch["output_namespace"])
        ns = ns if ns.is_absolute() else Path(repo_root) / ns
        deliverable = Path(launch["expected_deliverable"])
        deliverable = deliverable if deliverable.is_absolute() else Path(repo_root) / deliverable
        out_bytes = (_tree_bytes(ns) if ns.exists() else "UNAVAILABLE") if with_bytes else None      # an absent namespace is UNAVAILABLE, never a silent zero
        growth = ((obs[-1]["output_bytes"] - obs[-2]["output_bytes"]) if all(isinstance(o["output_bytes"], int) for o in obs[-2:]) else "UNAVAILABLE") if len(obs) >= 2 else ("UNAVAILABLE" if not obs else 0)
        progress_times = [launch["ts"]] + [c["ts"] for c in cks] + [o["ts"] for i, o in enumerate(obs) if i and isinstance(o["output_bytes"], int) and isinstance(obs[i - 1]["output_bytes"], int) and o["output_bytes"] > obs[i - 1]["output_bytes"]]
        last_progress = max(progress_times)
        u = [r for r in mine if r["event"] == "USAGE"]
        if u:
            usage_view = {k: sum(x[k] for x in u if x.get(k) is not None) if any(x.get(k) is not None for x in u) else "UNAVAILABLE" for k in ("input_tokens", "output_tokens", "total_tokens")}
        else:
            usage_view = "UNAVAILABLE"
        age = now - launch["ts"]
        reasons = []
        if not ended:
            if deliverable.is_file() and deliverable.stat().st_size > 0 or (deliverable.is_dir() and any(deliverable.iterdir())):
                reasons.append("DELIVERABLE_EXISTS")
            if any(r["event"] == "SUPERSEDE" and r["mission"] == launch["parent_mission"] and r["ts"] >= launch["ts"] for r in rows):
                reasons.append("MISSION_SUPERSEDED")
            if age >= launch["ttl_s"]:
                reasons.append("TTL_EXPIRED")
            if now - last_progress >= NO_PROGRESS_S:
                reasons.append("NO_PROGRESS_10MIN")
            for r in mine:
                if r["event"] == "OBSOLETE":
                    reasons.append("OBSOLETE: " + r["reason"])
        tripped = any(r["event"] == "BREAKER_TRIPPED" for r in mine)
        out.append({"worker_id": wid, "backend": launch["backend"], "model": launch["model"], "reasoning_effort": launch["reasoning_effort"], "task": launch["task"],
                    "parent_mission": launch["parent_mission"], "age_s": round(age, 1), "ttl_remaining_s": round(launch["ttl_s"] - age, 1), "max_turns": launch["max_turns"],
                    "last_checkpoint": cks[-1]["name"] if cks else "NONE", "since_progress_s": round(now - last_progress, 1), "output_bytes": out_bytes, "output_growth_bytes": growth,
                    "usage": usage_view, "continuations": len(conts), "breaker_tripped": tripped, "packet_sha256": launch.get("packet_sha256"),
                    "state": ("CANCELLED" if any(r["event"] == "CANCEL" for r in ended) else "COLLECTED" if ended else "ACTIVE"),
                    "needed": not reasons if not ended else False, "obsolete_reasons": reasons,
                    "action": ("none (ended)" if ended else "CANCEL_AND_COLLECT" if reasons else "keep")
                              + (" - Lead must perform TaskStop (no code-level kill for this backend)" if (not ended and reasons and launch["backend"] in TASKSTOP_BACKENDS) else ""),
                    "deliverable": launch["expected_deliverable"]})
    return out


def check(repo_root, now: float | None = None) -> list[dict]:
    """The Lead's <=5-minute tick: record an OBSERVE row for every active worker, then return the derived rows."""
    now = time.time() if now is None else now
    for r in derive(repo_root, now):
        if r["state"] == "ACTIVE":
            _append(repo_root, {"event": "OBSERVE", "worker_id": r["worker_id"], "output_bytes": r["output_bytes"], "ts": now})
    return derive(repo_root, now)


def continue_worker(repo_root, worker_id: str, reason: str, now: float | None = None) -> dict:
    """ONE focused continuation after a useful checkpoint.  A second continuation that follows a stalled first (no checkpoint since it) trips the breaker."""
    rows = _rows(repo_root)
    mine = _mine(rows, worker_id)
    if not any(r["event"] == "LAUNCH" for r in mine):
        raise WorkerRefused(f"unknown worker {worker_id!r}")
    if any(r["event"] == "BREAKER_TRIPPED" for r in mine):
        raise CircuitTripped(f"{worker_id}: circuit breaker already tripped; route to focused diagnosis, no further continuation")
    if any(r["event"] in ("CANCEL", "COLLECTED") for r in mine):
        raise WorkerRefused(f"{worker_id} has ended")
    conts = [r for r in mine if r["event"] == "CONTINUE"]
    cks = [r for r in mine if r["event"] == "CHECKPOINT"]
    if not conts:
        if not cks:
            raise WorkerRefused(f"{worker_id}: no checkpoint yet - a continuation needs a useful checkpoint")
    else:
        if not [c for c in cks if c["ts"] > conts[-1]["ts"]]:
            _append(repo_root, {"event": "BREAKER_TRIPPED", "worker_id": worker_id, "reason": "second continuation without a checkpoint after the first", **({"ts": now} if now else {})})
            raise CircuitTripped(f"{worker_id}: second stalled continuation - circuit breaker tripped; route to focused diagnosis")
    return _append(repo_root, {"event": "CONTINUE", "worker_id": worker_id, "reason": reason, **({"ts": now} if now is not None else {})})


def cancel(repo_root, worker_id: str, reason: str, performed_by: str = "lead") -> dict:
    rows = derive(repo_root, with_bytes=False)
    w = next((r for r in rows if r["worker_id"] == worker_id), None)
    if w is None:
        raise WorkerRefused(f"unknown worker {worker_id!r}")
    # a CANCEL row is a record, never proof that the agent stopped; the Lead performs TaskStop (or kills the wrapped process) and this row says who
    return _append(repo_root, {"event": "CANCEL", "worker_id": worker_id, "reason": reason, "performed_by": performed_by, "enforced_by_code": False,
                               "method": "TaskStop by the coordinating Lead" if w["backend"] in TASKSTOP_BACKENDS else "Lead stops the recorded process; this row does not"})


def render(rows: list[dict]) -> str:
    if not rows:
        return "no workers registered"
    head = f"{'WORKER':<26}{'BACKEND/MODEL':<30}{'AGE':>7}{'TTL-LEFT':>9} {'CHECKPOINT':<18}{'GROWTH':>9} {'USAGE':<12}STATE / NEEDED"
    lines = [head]
    for r in rows:
        u = r["usage"] if r["usage"] == "UNAVAILABLE" else str(r["usage"].get("total_tokens"))
        need = "needed" if r["needed"] else ("obsolete: " + ", ".join(r["obsolete_reasons"]) if r["obsolete_reasons"] else "ended")
        lines.append(f"{r['worker_id'][:25]:<26}{(r['backend'] + '/' + r['model'])[:29]:<30}{int(r['age_s'] // 60):>5}m{int(r['ttl_remaining_s'] // 60):>7}m {r['last_checkpoint'][:17]:<18}"
                     f"{str(r['output_growth_bytes']):>9} {u:<12}{r['state']} / {need}" + (f"  -> {r['action']}" if r["state"] == "ACTIVE" and not r["needed"] else ""))
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="af-lead workers", description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", default=str(REPO_ROOT))
    ap.add_argument("--live", action="store_true", help="show the live worker table (read-only)")
    ap.add_argument("--check", action="store_true", help="the Lead's <=5-minute tick: record observations, then show the table")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = check(a.repo_root) if a.check else derive(a.repo_root)
    active = [r for r in rows if r["state"] == "ACTIVE"] if a.live or a.check else rows
    print(json.dumps(active, indent=2, sort_keys=True) if a.json else render(active))
    return 3 if any(r["state"] == "ACTIVE" and not r["needed"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
