"""Run a sequence of diagnostic-session requests and STOP AT THE FIRST ONE THAT DOES NOT SUCCEED (hang review 2026-11-18, finding F2).

    python -m tools.diag_batch run     --session <session dir> --plan <plan.json> [--log <log.jsonl>]
    python -m tools.diag_batch capture --session <session dir> --name <shot name> --pose-step <step> [--pose-args "k=v ..."] --view-step <step> [--view-args "k=v ..."] [--design <npz>]

Every request goes through the session's own `ctl.py` (the same authorization, queue, quarantine and capture checks as a hand-typed command); this tool only decides whether
the NEXT request may run.  It stops, with a non-zero exit status and without running anything further, when

  * a request is refused, fails, times out or is interrupted (ctl.py's own non-zero status, passed through);
  * the session is no longer the one the batch started with: another session id or process, a process that has ended, or a halted session (status 21);
  * a capture is invalid: the window was minimised before it or is not shown normally after it (status 20; the file is named in invalid_captures.txt and is never evidence);
  * the plan cannot be read or names something that does not exist (status 22, before anything runs);
  * a `compute` step (a calculation outside the application, tools/diag_measure.py) fails, exceeds its declared time, or leaves a result that is not a finished
    measurement of the snapshot it names (its own status, or 23 / 24).  The step is complete only after the calculation ended and its result was validated; no later
    request runs before that, so a later pose can never overtake a pending measurement.

It never retries a request, never starts or restarts the application, and prints BATCH COMPLETE only when every step succeeded.  Each step is appended to the log with what
was asked, ctl.py's status and message, and the request files the queue created or quarantined for it, so a stopped batch says exactly which request stopped it.

plan.json = {"schema": "af-diagnostic-batch/1", "label": "...", "steps": [
    {"op": "exec", "step": "steps/p02_pose.py", "args": ["raise_side=40"], "envelope": "candidate/env_p02_pose.json"},
    {"op": "view", "actions": [...]} | {"op": "view", "actions_file": "view.json"},
    {"op": "shot", "path": "shots/new_name.png"},
    {"op": "compute", "kind": "pose" | "hands", "snapshot": "candidate/x.npz", "out": "candidate/x.json", "timeout_s": 600},
    {"op": "selftest", "request": {"test": "pose_snapshot", "vertices": 25000, "garment_vertices": 15000, "out": "selftest/name.npz"}}]}
(paths relative to the session folder; `selftest` exists only in an empty-scene session)"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

PLAN_SCHEMA = "af-diagnostic-batch/1"
INVALID_CAPTURE, SESSION_LOST, PLAN_ERROR, COMPUTE_FAILED, COMPUTE_TIMEOUT = 20, 21, 22, 23, 24
OPS = ("exec", "view", "shot", "compute", "selftest")
CTL_NAMES = {0: "OK", 1: "FAILED", 2: "TIMEOUT", 3: "NO_SESSION", 4: "INTERRUPTED", 5: "REFUSED", 23: "COMPUTE_FAILED", 24: "COMPUTE_TIMEOUT", 30: "BAD_SNAPSHOT", 31: "RESULT_EXISTS",
             32: "COMPUTE_FAILED", 33: "OTHER_SESSION"}


def _jload(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pid_alive(pid) -> bool:
    from factory.avatar import diagnostic_envelope as DE
    return DE.pid_alive(pid)


def window_state(pid) -> str:
    """ok | restored | minimised | no-window: whether the process's main window is shown.  A minimised window is restored WITHOUT activating it (no focus change), as the
    session's earlier shell helper did; only read and ShowWindow(SW_SHOWNOACTIVATE) calls are made."""
    if os.name != "nt":
        return "ok"
    import ctypes
    from ctypes import wintypes
    user = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        p = wintypes.DWORD()
        user.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == int(pid) and user.IsWindowVisible(hwnd) and user.GetWindow(hwnd, 4) == 0 and user.GetWindowTextLengthW(hwnd) > 0:
            found.append(hwnd)
        return True
    user.EnumWindows(each, 0)
    if not found:
        return "no-window"
    h = found[0]
    if not user.IsIconic(h):
        return "ok"
    user.ShowWindow(h, 4)
    time.sleep(0.9)
    return "minimised" if user.IsIconic(h) else "restored"


def ctl_runner(session_dir, argv):
    """one request through the session's own ctl.py; (status, combined output)"""
    r = subprocess.run([sys.executable, "-B", str(Path(session_dir) / "ctl.py")] + [str(a) for a in argv], cwd=str(session_dir), capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()


def _listing(d):
    out = {}
    for name in ("cmd", "cmd_quarantine"):
        p = Path(d) / name
        if p.is_dir():
            with os.scandir(p) as it:
                out[name] = {e.name for e in it}
        else:
            out[name] = set()
    return out


def _new_requests(before, after):
    return {k: sorted(n for n in after[k] - before[k] if n.endswith(".json")) for k in after}


def plan_problems(d, plan) -> list:
    d, out = Path(d), []
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA or not isinstance(plan.get("steps"), list) or not plan["steps"]:
        return ["the plan is not a %s document with a non-empty `steps` list" % PLAN_SCHEMA]
    if not (d / "ctl.py").is_file():
        out.append("the session folder has no ctl.py: %s" % d)
    for i, s in enumerate(plan["steps"]):
        w = "steps[%d]" % i
        if not isinstance(s, dict) or s.get("op") not in OPS:
            out.append("%s: op must be one of %s" % (w, ", ".join(OPS)))
            continue
        if s["op"] == "compute":
            if s.get("kind") not in ("pose", "hands") or not s.get("snapshot") or not s.get("out"):
                out.append("%s: a compute step needs kind (pose | hands), snapshot and out" % w)
            elif (d / s["out"]).exists():
                out.append("%s: the result %s already exists; a result is written once" % (w, s["out"]))
            t_ = s.get("timeout_s")
            if not isinstance(t_, (int, float)) or isinstance(t_, bool) or not 1 <= t_ <= 3600:
                out.append("%s: a compute step declares timeout_s (1-3600): how long its calculation may take" % w)
            continue
        if s["op"] == "selftest":
            r = s.get("request")
            if not isinstance(r, dict) or not r.get("out") or (d / str(r.get("out"))).exists():
                out.append("%s: a selftest needs a request with a new `out` file" % w)
            continue
        if s["op"] == "exec":
            if not s.get("step") or not (d / s["step"]).is_file():
                out.append("%s: step file %r does not exist in the session folder" % (w, s.get("step")))
            if not s.get("envelope") or not (d / s["envelope"]).is_file():
                out.append("%s: envelope %r does not exist (every step file is mutating and needs one)" % (w, s.get("envelope")))
            if not isinstance(s.get("args", []), list) or any(not isinstance(a, str) or "=" not in a for a in s.get("args", [])):
                out.append("%s: args must be a list of k=v strings" % w)
        elif s["op"] == "shot":
            if not s.get("path"):
                out.append("%s: a capture needs a path" % w)
            elif (d / s["path"]).exists():
                out.append("%s: %s already exists; a capture never overwrites and an earlier image is never reused" % (w, s["path"]))
        elif "actions" not in s and not (s.get("actions_file") and (d / s["actions_file"]).is_file()):
            out.append("%s: a view needs actions or an existing actions_file" % w)
    paths = [s.get("path") for s in plan["steps"] if isinstance(s, dict) and s.get("op") == "shot"]
    if len(paths) != len(set(paths)):
        out.append("two captures of the plan name the same file")
    outs = [s.get("out") for s in plan["steps"] if isinstance(s, dict) and s.get("op") == "compute"]
    if len(outs) != len(set(outs)):
        out.append("two compute steps of the plan name the same result")
    return out


def _argv(step):
    if step["op"] == "exec":
        return ["exec", step["step"]] + list(step.get("args", [])) + ["--envelope", step["envelope"]]
    if step["op"] == "shot":
        return ["shot", step["path"]]
    if step["op"] == "selftest":
        return ["selftest", json.dumps(step["request"])]
    return ["view", step["actions_file"] if "actions_file" in step else json.dumps(step["actions"])]


def compute_runner(session_dir, step, session_id):
    """one calculation outside the application; (status, output).  The worker is a separate process with the declared time limit; when it exceeds it, it is stopped and the
    step FAILS (a result it had not finished does not exist: tools/diag_measure.py moves a result into place only when it is complete)."""
    d = Path(session_dir)
    cmd = [sys.executable, "-B", str(REPO / "tools" / "diag_measure.py"), step["kind"], "--snapshot", str(d / step["snapshot"]), "--out", str(d / step["out"]), "--require-session", str(session_id)]
    try:
        r = subprocess.run(cmd, cwd=str(REPO), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=float(step["timeout_s"]))
    except subprocess.TimeoutExpired:
        return COMPUTE_TIMEOUT, "the calculation did not finish within the %s s the plan allows; it was stopped and no result exists" % step["timeout_s"]
    return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()


def run_batch(session_dir, plan, *, runner=ctl_runner, window=window_state, alive=pid_alive, log_path=None, out=print, computer=compute_runner) -> tuple:
    """(exit status, report).  0 only when every step ran and succeeded.  See the module text for when it stops."""
    d = Path(session_dir)
    report = {"schema": "af-diagnostic-batch-report/1", "label": (plan or {}).get("label") if isinstance(plan, dict) else None, "session_dir": str(d), "steps": [], "completed": False, "stopped": None}

    def log(row):
        report["steps"].append(row)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row) + "\n")

    def stop(status, index, category, message, total):
        left = total - index - 1
        report["stopped"] = {"status": status, "at_step": index, "category": category, "message": message, "steps_not_run": max(left, 0)}
        out("BATCH STOPPED at step %d of %d [%s] status %d: %s" % (index + 1, total, category, status, message))
        out("%d later step(s) were NOT run. Nothing was retried and the application was not started or restarted." % max(left, 0))
        return status, report

    bad = plan_problems(d, plan)
    if bad:
        report["stopped"] = {"status": PLAN_ERROR, "at_step": None, "category": "PLAN", "message": "; ".join(bad), "steps_not_run": len((plan or {}).get("steps") or []) if isinstance(plan, dict) else 0}
        out("BATCH NOT STARTED [PLAN] status %d: %s" % (PLAN_ERROR, "; ".join(bad)))
        return PLAN_ERROR, report
    steps = plan["steps"]
    first = _jload(d / "SESSION.json") or {}
    ident = (first.get("session"), first.get("pid"))
    report["session"] = {"session": ident[0], "pid": ident[1]}
    for i, s in enumerate(steps):
        now = _jload(d / "SESSION.json") or {}
        if not ident[0] or not ident[1]:
            return stop(SESSION_LOST, i, "NO_SESSION", "the session folder names no session", len(steps))
        if (now.get("session"), now.get("pid")) != ident:
            return stop(SESSION_LOST, i, "SESSION_REPLACED", "the session is now %s (pid %s); the batch started on %s (pid %s)" % (str(now.get("session"))[:12], now.get("pid"), str(ident[0])[:12], ident[1]), len(steps))
        if now.get("halted"):
            return stop(SESSION_LOST, i, "SESSION_HALTED", str(now["halted"])[:300], len(steps))
        if alive(ident[1]) is not True:
            return stop(SESSION_LOST, i, "SESSION_DEAD", "session process %s is not running" % ident[1], len(steps))
        w1 = window(ident[1]) if s["op"] == "shot" else None
        before = _listing(d)
        t0 = time.time()
        if s["op"] == "compute":
            status, text = computer(d, s, ident[0])
            if status == 0:
                from tools import diag_measure as DM
                bad_result = DM.result_problems(d / s["out"], d / s["snapshot"])
                if bad_result:
                    status, text = COMPUTE_FAILED, "%s | %s" % ("; ".join(bad_result), text[-300:])
            elif (d / s["out"]).exists():
                text = "%s | a result file exists although the calculation did not succeed: it is NOT a measurement" % text
        else:
            status, text = runner(d, _argv(s))
        row = {"index": i, "step": s, "status": status, "status_name": CTL_NAMES.get(status, "status %s" % status), "message": text[-2000:], "seconds": round(time.time() - t0, 3),
               "requests": _new_requests(before, _listing(d)), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0))}
        if s["op"] == "shot":
            w2 = window(ident[1]) if status == 0 else None
            row["window"] = {"before": w1, "after": w2}
        log(row)
        if status != 0:
            return stop(status, i, row["status_name"], "%s | request files: %s" % (text[-600:], json.dumps(row["requests"])), len(steps))
        if s["op"] == "shot" and (w1 == "minimised" or w2 != "ok"):
            try:
                with open(d / "invalid_captures.txt", "a", encoding="utf-8") as fh:
                    fh.write("%s window before=%s after=%s (batch stopped)\n" % (Path(s["path"]).name, w1, w2))
            except OSError:
                pass
            return stop(INVALID_CAPTURE, i, "INVALID_CAPTURE", "%s: window before %s, after %s; the file is not evidence" % (s["path"], w1, w2), len(steps))
    report["completed"] = True
    out("BATCH COMPLETE: %d of %d steps succeeded" % (len(steps), len(steps)))
    return 0, report


def capture_plan(name, pose_step, pose_args, view_step, view_args, design=None) -> dict:
    """pose, view, one new capture: the three requests the session's capture helper sends, as one plan"""
    extra = ["design=%s" % design] if design else []
    return {"schema": PLAN_SCHEMA, "label": "capture %s" % name, "steps": [
        {"op": "exec", "step": "steps/%s.py" % pose_step, "args": extra + [a for a in (pose_args or "").split() if a], "envelope": "candidate/env_%s.json" % pose_step},
        {"op": "exec", "step": "steps/%s.py" % view_step, "args": [a for a in (view_args or "").split() if a] + extra, "envelope": "candidate/env_%s.json" % view_step},
        {"op": "shot", "path": "shots/%s.png" % name}]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--session", required=True)
    r.add_argument("--plan", required=True)
    r.add_argument("--log")
    c = sub.add_parser("capture")
    c.add_argument("--session", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--pose-step", required=True)
    c.add_argument("--pose-args", default="")
    c.add_argument("--view-step", required=True)
    c.add_argument("--view-args", default="")
    c.add_argument("--design")
    c.add_argument("--log")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        plan = _jload(a.plan)
        if plan is None:
            print("BATCH NOT STARTED [PLAN] status %d: the plan %s cannot be read" % (PLAN_ERROR, a.plan))
            return PLAN_ERROR
    else:
        plan = capture_plan(a.name, a.pose_step, a.pose_args, a.view_step, a.view_args, a.design)
    status, _ = run_batch(a.session, plan, log_path=a.log)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
