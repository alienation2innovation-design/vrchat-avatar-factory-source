"""Read-only continuation context for the existing coordinating Lead.

This is a reader, not a scheduler or permission grant. A native session wakeup
can call it after background completion or compaction. It never starts the
historical mission, Editors, workers, a paid call, or a human test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from factory.avatar import active_mission as AM, finish as FIN
from factory.recipes import learning as LN


def _read(path):
    return json.loads(Path(path).read_text("utf-8"))


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _history(repo, product, tag):
    """Only this candidate and its recorded ancestors; never another branch.

    Original attribution and bundle identity stay attached. An ancestor's
    observation is a regression obligation, never the successor's verdict.
    """
    ship = Path(repo) / "avatar-projects" / product / "ship"
    result, seen = [], set()
    current = tag
    while tag:
        if tag in seen or Path(tag).name != tag or "/" in tag or "\\" in tag:
            raise ValueError("invalid or cyclic candidate ancestry")
        seen.add(tag)
        pointer = _read(ship / ("SHIP-CANDIDATE-%s.json" % tag))
        for suffix in ("runtime-observation", "cause-isolation"):
            path = ship / ("%s-%s.json" % (tag, suffix))
            if not path.is_file():
                continue
            doc = _read(path)
            if doc.get("candidate") != "%s-ship-%s" % (product, tag):
                raise ValueError("runtime record candidate mismatch: %s" % path)
            result.append({"path": str(path), "sha256": _sha(path),
                           "candidate": doc["candidate"], "bundle_sha256": doc.get("bundle_sha256"),
                           "status": doc.get("status"), "applies_to_current_candidate": tag == current,
                           "role": "current evidence" if tag == current else "ancestor evidence; recheck, do not inherit verdict"})
        tag = (pointer.get("succeeds") or {}).get("tag")
    return result


def snapshot(repo, product, *, mission=None):
    repo = Path(repo)
    out = {"schema": "af-lead-continuation/1", "product": product,
           "state": "CONTEXT_UNVERIFIED", "next_actions": [], "errors": [],
           "runtime_history": [], "executes_work": False,
           "limits": ["Context and next actions do not grant writer or human-test authority.",
                      "Source-comparison receipts prove attribution and coverage, not visual quality.",
                      "Editor checks do not prove controller tracking or runtime IK.",
                      "Preserve the approved sources, accepted repairs, hand design and quarantined jobs."]}
    try:
        active = mission if mission is not None else AM.derive(repo, product=product)
        out["mission"] = active
        if active.get("status") != "CURRENT" or active.get("product") != product:
            out["errors"] = active.get("problems") or [active.get("reason") or "active authority is not CURRENT"]
            return out
        current = LN.current_candidate(repo, product, mission=active)
        if not current or not current.get("tag"):
            raise ValueError("no unambiguous recorded ship candidate for the active plan")
        pointers = LN._pointers(repo, product)
        if any(p.get("succeeds_tag") == current["tag"] and not p.get("not_retained")
               for p in pointers.values()):
            raise ValueError("candidate succession is forked or cyclic; the Lead must reconcile it")
        ptr = repo / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % current["tag"])
        pointer = _read(ptr)
        path = repo / pointer["current"]
        if pointer.get("current_sha256") != current["sha256"] or _sha(path) != current["sha256"]:
            raise ValueError("current candidate bytes do not match its recorded identity")
        out["candidate"] = {**current, "path": str(path), "record": str(ptr), "record_sha256": _sha(ptr)}
        out["runtime_history"] = _history(repo, product, current["tag"])
        finish = FIN.finish_status(repo, product, current["sha256"], tag=current["tag"])
        out["finish"] = finish
        out["next_actions"] = finish.get("next_actions") or []
        from tools.af import mission as MI
        historical = MI.jread(MI.mdir(repo, product) / "mission.json") or {}
        out["execution"] = {"historical_binding": historical.get("avatar_id"),
                            "binding_matches_current": historical.get("avatar_id") == "%s-ship-%s" % (product, current["tag"]),
                            "mission_processes": MI.status(repo, product),
                            "instruction": "Do not auto-start a stopped or stale mission. Continue in the existing coordinating Lead within current authority."}
        out["state"] = ("LEAD_WORK_AVAILABLE" if out["next_actions"] else
                        "TECHNICAL_REVIEW_BOUNDARY" if finish["state"] == FIN.COMPLETE else "NEEDS_LEAD_RECONCILIATION")
    except Exception as exc:  # Read failure is visible context failure, never a clean/complete queue.
        out.update(state="CONTEXT_UNVERIFIED", next_actions=[])
        out["errors"].append("%s: %s" % (type(exc).__name__, str(exc)[:400]))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("product")
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    args = p.parse_args(argv)
    result = snapshot(args.repo, args.product)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 1 if result["state"] == "CONTEXT_UNVERIFIED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
