"""Time the diagnostic session's command loop on a DISPOSABLE fixture with a history as large as a long session (no Blender, no real session folder, no avatar).

    python -m tools.diag_session_profile [--requests 5600] [--shots 2000] [--candidate 1200] [--out report.json]

The fixture is a temporary session folder: `cmd/` holds <requests> finished requests (request, start marker, result: three files each), `shots/` and an output folder hold
small files, plus a working copy, a subject and an authority file.  The real functions of factory.avatar.diagnostic_envelope are then timed separately:

  queue lookup      unfinished() and next_request(): what the driver's timer runs on EVERY poll, also when idle
  authorization     authorize(phase="execute") for a view, a capture and a mutating step (reference preflight replaced by a stand-in that returns nothing: its cost
                    belongs to the product's reference package, not to the queue)
  boundary scan     snapshot_before() and verify_after(): the protection-tree scan on both sides of every request
  whole request     process_next() with an application call that does nothing: everything the timer callback spends around the application call

`--legacy-scan` also times the boundary enumeration as it was before 2026-11-18 (rglob over the whole folder with a path resolution per file and per excluded folder),
kept here only as the reference for the before / after comparison.  Nothing outside the temporary folder is written except --out."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from factory.avatar import diagnostic_envelope as DE  # noqa: E402

PRODUCT, REGION, CAND = "fixture-avatar", "forearm-left", "c" * 64


def build(root: Path, requests: int, shots: int, candidate: int) -> dict:
    repo, d = root / "repo", root / "session"
    (d / "steps").mkdir(parents=True)
    (d / "candidate").mkdir()
    (d / "shots").mkdir()
    copy = d / "copy.blend"
    copy.write_bytes(b"working copy bytes" * 4096)
    (d / "SUBJECT.json").write_text(json.dumps({"schema": DE.SUBJECT_SCHEMA, "product_id": PRODUCT, "candidate_sha256": CAND, "copy": {"path": str(copy), "sha256": DE._sha(copy)}}), "utf-8")
    session = DE.begin_session(d, 4242, subject={"path": str(copy), "sha256": DE._sha(copy)})
    cd = d / "cmd"
    for i in range(requests):
        stem = cd / ("%d" % (1790000000000 + i))
        stem.with_suffix(".json").write_text(json.dumps({"op": "view", "session": session["session"], "actions": []}), "utf-8")
        stem.with_suffix(".started").write_text("", "utf-8")
        stem.with_suffix(".done").write_text("ok", "utf-8")
    for i in range(shots):
        (d / "shots" / ("s%05d.png" % i)).write_bytes(b"\x89PNG")
    for i in range(candidate):
        (d / "candidate" / ("m%05d.json" % i)).write_text("{}", "utf-8")
    step = d / "steps" / "step.py"
    step.write_text("x = 1\n", "utf-8")
    ap = DE.authority_path(repo, PRODUCT)
    ap.parent.mkdir(parents=True, exist_ok=True)
    ap.write_text(json.dumps({"schema": DE.AUTHORITY_SCHEMA, "product_id": PRODUCT, "holds": [],
                              "authorizations": [{"id": "fixture", "status": "ACTIVE", "regions": [REGION], "operations": ["target_development"], "by": "Owner", "date": "2026-11-18", "quote": "fixture"}]}), "utf-8")
    env = {"schema": DE.ENVELOPE_SCHEMA, "product_id": PRODUCT, "candidate_sha256": CAND, "region": REGION, "operation": "target_development", "recipe_id": "fixture",
           "step_sha256": DE._sha(step), "output_dir": str(d / "candidate"), "outputs": [], "protected": [{"path": str(copy), "sha256": DE._sha(copy)}]}
    return {"repo": repo, "d": d, "session": session, "step": step, "env": env, "files": sum(1 for _ in d.rglob("*"))}


def legacy_tree_state(d, allowed) -> dict:
    """the enumeration as it was before 2026-11-18 (reference only)"""
    d, out = Path(d), {}
    skip = [d / r for r in DE.RESERVED_DIRS] + [Path(a) for a in (allowed or []) if a]
    for p in d.rglob("*"):
        if p.is_file() and p.name not in ("SESSION.json", "READY") and not any(DE._inside(p, s) for s in skip):
            st = p.stat()
            out[str(p)] = (st.st_mtime_ns, st.st_size)
    return out


def timed(fn, n=3):
    ts, res = [], None
    for _ in range(n):
        t = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t)
    return {"median_s": round(statistics.median(ts), 4), "max_s": round(max(ts), 4), "runs": n}, res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=5600)
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--candidate", type=int, default=1200)
    ap.add_argument("--legacy-scan", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    rep = {"schema": "af-diagnostic-session-profile/1", "fixture": {"requests_finished": a.requests, "shots": a.shots, "candidate_files": a.candidate}, "timings": {}}
    with tempfile.TemporaryDirectory(prefix="af-diag-profile-") as tmp:
        w = build(Path(tmp), a.requests, a.shots, a.candidate)
        d, s, repo = w["d"], w["session"], w["repo"]
        rep["fixture"]["entries_in_session_folder"] = w["files"]
        pre = lambda *x, **k: []
        view = {"op": "view", "session": s["session"], "actions": [{"area": 0, "shading": "SOLID"}]}
        shot = {"op": "shot", "session": s["session"], "path": str(d / "shots" / "new_capture.png")}
        mut = {"op": "exec", "file": str(w["step"]), "session": s["session"], "queued_epoch": time.time(), "envelope": w["env"],
               "authority_sha256": DE.authority_state(repo, PRODUCT, REGION, "target_development")[0]}
        T = rep["timings"]
        T["queue_lookup.unfinished (every poll)"], _ = timed(lambda: DE.unfinished(d))
        T["queue_lookup.next_request (every poll)"], _ = timed(lambda: DE.next_request(d, s["session"]))
        for name, c in (("view", view), ("capture", shot), ("mutating", mut)):
            T["authorization.execute.%s" % name], why = timed(lambda c=c: DE.authorize(repo, d, c, s, phase="execute", preflight=pre))
            assert why == [], (name, why)
            T["boundary_scan.before.%s" % name], before = timed(lambda c=c: DE.snapshot_before(d, c))
            T["boundary_scan.after.%s" % name], bad = timed(lambda c=c, before=before: DE.verify_after(d, c, before))
            assert bad == [], (name, bad)
            rep.setdefault("protected_files_seen", {})[name] = len(before["tree"])
        if a.legacy_scan:
            T["boundary_scan.LEGACY enumeration (capture)"], leg = timed(lambda: legacy_tree_state(d, DE._may_write(d, shot)), n=1)
            now = DE._tree_state(d, DE._may_write(d, shot))
            rep["legacy_and_current_enumeration_agree"] = bool(leg == now)
        # the whole callback around an application call that does nothing
        whole = []
        for c in (view, mut):
            code, msg = None, None
            q = dict(c, queued_epoch=time.time())
            p = d / "cmd" / ("%d.json" % int(time.time() * 1000))
            p.write_text(json.dumps(q), "utf-8")
            t = time.perf_counter()
            text = DE.process_next(d, s, repo, lambda cmd: None, preflight=pre)
            whole.append({"kind": c["op"], "seconds": round(time.perf_counter() - t, 4), "result": (text or "")[:60]})
            time.sleep(0.002)
        T["process_next (whole callback, application call does nothing)"] = whole
        t = time.perf_counter()
        idle = DE.process_next(d, s, repo, lambda cmd: None, preflight=pre)
        T["process_next (idle poll, nothing queued)"] = {"seconds": round(time.perf_counter() - t, 4), "result": idle}
    print(json.dumps(rep, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
