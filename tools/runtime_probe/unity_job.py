"""Classify how a Unity Editor job ended, from evidence (standard library only).  Avatar-agnostic: nothing here names an avatar.

A job such as AFGarment.Run closes the Editor ON PURPOSE when it finishes and writes OUT_DIR/DONE.json first.  So the Editor disappearing is not a sign of anything; what decides it is what the run left behind AND
whether that evidence belongs to THIS run.

STATUSES
    COMPLETED               a DONE.json that carries this run's identity says COMPLETED, exit_code 0, and the process exit status (when given) agrees
    FAILED                  such a marker says FAILED, or the exit status disagrees with a COMPLETED marker
    COMPILE_ERROR           the scripts did not compile (error CS lines in the log), so the job never ran
    TIMEOUT                 the supervisor stopped the job after its time limit
    CANCELLED               the supervisor stopped the job because it was asked to
    CRASHED                 CONFIRMED only: the log carries a native-crash signature, or the exit status is a known crash code
    COMPLETION_UNCONFIRMED  none of the above is established; `cause` says what the exit status and log do show:
                              STILL_RUNNING, METHOD_NOT_FOUND, SAFE_MODE, EXITED_WITHOUT_MARKER, STALE_OR_FOREIGN_MARKER, NO_EVIDENCE
A missing marker alone is never a crash.  A marker from an earlier run, another project, another avatar, another candidate or another operation never establishes success.

RUN BINDING  `expect` = {run_id, avatar_id, candidate_sha256, operation, project}: every key given must be present in the marker and equal; `started_at` (epoch seconds) rejects a marker older than the run.
`running=True` never reads a marker.  A marker with scope CONTROLLER_ONLY_SIMULATION is evidence about the Animator controller alone: `require_humanoid_runtime_evidence` refuses it.
CLI:  python tools/runtime_probe/unity_job.py OUT_DIR [--log LOG] [--rc N] [--running] [--expect-json JSON]"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

CRASH = re.compile(r"(Crash!!!|Caught fatal signal|Fatal Error|Unhandled exception|stack trace:\s*\n\s*0x|Native Crash|Assertion failed on expression)", re.I)
COMPILE = re.compile(r"error CS\d+")
NOMETHOD = re.compile(r"executeMethod class '[^']+' could not be found|Method '[^']+' could not be found", re.I)
SAFE = re.compile(r"Safe Mode: Only loading a subset of assemblies|entered Safe Mode", re.I)
CRASH_EXIT = {3221225477, 3221225725, 3221226505, 3221225620, -1073741819, -1073740791, -1073740940}      # access violation, stack overflow, fast-fail, heap corruption, ...
CONTROLLER_ONLY = "CONTROLLER_ONLY_SIMULATION"


def _norm_path(p) -> str:
    return os.path.normcase(os.path.normpath(str(p))).replace("\\", "/").rstrip("/")


def _match(marker: dict, expect: dict) -> list:
    bad = []
    for k, v in (expect or {}).items():
        if v is None:
            continue
        got = marker.get(k)
        same = (_norm_path(got) == _norm_path(v)) if k == "project" and got is not None else (got == v)
        if not same:
            bad.append("%s: marker %r, expected %r" % (k, got, v))
    return bad


def read_marker(out_dir, *, expect=None, started_at=None):
    """(marker or None, reasons it was rejected)"""
    f = Path(out_dir) / "DONE.json"
    if not f.is_file():
        return None, ["no DONE.json"]
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except ValueError:
        return None, ["DONE.json is unreadable"]
    if not (isinstance(d, dict) and d.get("status") in ("COMPLETED", "FAILED")):
        return None, ["DONE.json has no recognised status"]
    why = _match(d, expect)
    if started_at is not None and f.stat().st_mtime < started_at - 1.0:
        why.append("marker is older than this run")
    return (None, why) if why else (d, [])


def classify(out_dir=None, *, log_path=None, returncode=None, running=False, expect=None, started_at=None, timed_out=False, cancelled=False) -> dict:
    evidence = []
    text = ""
    if log_path and Path(log_path).is_file():
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")
        evidence.append("log %s (%d bytes)" % (log_path, len(text)))
    if returncode is not None:
        evidence.append("process exit status %s" % returncode)
    if running:                                                          # a live process has not finished: whatever marker is on disk is not its
        return {"status": "COMPLETION_UNCONFIRMED", "cause": "STILL_RUNNING", "evidence": evidence}
    marker, why = (None, ["no output folder"]) if out_dir is None else read_marker(out_dir, expect=expect, started_at=started_at)
    if marker is not None:
        evidence.append("DONE.json status %s exit_code %s scope %s" % (marker["status"], marker.get("exit_code"), marker.get("scope")))
        res = {"scope": marker.get("scope"), "evidence": evidence}
        if marker["status"] == "COMPLETED" and marker.get("exit_code") == 0 and returncode in (None, 0):
            res.update({"status": "COMPLETED", "cause": "job finished and closed the Editor on purpose"})
        else:
            res.update({"status": "FAILED", "cause": "the job reported failure" if marker["status"] == "FAILED" else "exit status disagrees with the completion marker"})
        return res
    evidence += ["marker not accepted: " + w for w in why if w != "no DONE.json"]
    foreign = any(w for w in why if w not in ("no DONE.json", "no output folder"))
    if cancelled:
        return {"status": "CANCELLED", "cause": "the supervisor stopped the job because it was asked to", "evidence": evidence}
    if timed_out:
        return {"status": "TIMEOUT", "cause": "the supervisor stopped the job after its time limit", "evidence": evidence}
    m = CRASH.search(text)
    if m or (returncode is not None and returncode in CRASH_EXIT):
        evidence.append(("log line: " + text[m.start():m.start() + 120].splitlines()[0]) if m else "exit status %s is a native crash code" % returncode)
        return {"status": "CRASHED", "cause": "CONFIRMED_CRASH", "evidence": evidence}
    if NOMETHOD.search(text):
        return {"status": "COMPLETION_UNCONFIRMED", "cause": "METHOD_NOT_FOUND", "evidence": evidence}
    if COMPILE.search(text):
        return {"status": "COMPILE_ERROR", "cause": "the scripts did not compile", "evidence": evidence + [COMPILE.search(text).group(0) + " in the log"]}
    if SAFE.search(text):
        return {"status": "COMPLETION_UNCONFIRMED", "cause": "SAFE_MODE", "evidence": evidence}
    if foreign:
        return {"status": "COMPLETION_UNCONFIRMED", "cause": "STALE_OR_FOREIGN_MARKER", "evidence": evidence}
    if returncode == 0:
        return {"status": "COMPLETION_UNCONFIRMED", "cause": "EXITED_WITHOUT_MARKER", "evidence": evidence}
    return {"status": "COMPLETION_UNCONFIRMED", "cause": "NO_EVIDENCE", "evidence": evidence}


def require_humanoid_runtime_evidence(marker_or_result: dict) -> dict:
    """Refuse a controller-only simulation (a diagnostic clone with no Humanoid avatar) as evidence of Humanoid motion, contact behaviour or anything about the avatar as the client runs it."""
    if (marker_or_result or {}).get("scope") == CONTROLLER_ONLY or (marker_or_result or {}).get("controller_only_simulation"):
        raise ValueError("this is a CONTROLLER-ONLY simulation (no Humanoid avatar): it is evidence about the Animator controller alone, never about Humanoid motion, VRChat contacts or the avatar in the client")
    return marker_or_result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--log"); ap.add_argument("--rc", type=int); ap.add_argument("--running", action="store_true"); ap.add_argument("--expect-json")
    a = ap.parse_args(argv)
    r = classify(a.out, log_path=a.log, returncode=a.rc, running=a.running, expect=json.loads(a.expect_json) if a.expect_json else None)
    print(json.dumps(r, indent=1))
    return 0 if r["status"] == "COMPLETED" else 1


if __name__ == "__main__":
    sys.exit(main())
