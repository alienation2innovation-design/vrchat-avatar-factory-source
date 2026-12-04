"""Explicit focused-regression runner.

    python -m factory.iterate.regress run   --state <iterate-state.json> [--subject NEWER_OUTPUT]
    python -m factory.iterate.regress diagnose --state <iterate-state.json> --file <diagnosis.md>
    python -m factory.iterate.regress status --state <iterate-state.json>

`run` executes the fixture's pytest file and records pass/fail WITH the test and
fixture hashes. Only this command can mark a required regression passed; a
tripped circuit breaker additionally needs a diagnosis record and a changed
regression test hash (see failures.record_regression). Exit 0 passed, 1 failed, 2 usage.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from factory.iterate import failures as F


def run_regression(state_file, *, subject=None, repo_root=None) -> dict:
    st = F.load_state(state_file)
    r = st["regression"]
    if not (r.get("test_path") and Path(r["test_path"]).is_file() and r.get("fixture_dir")):
        raise F.FullRunRefused("no focused regression is registered in this state file")
    env = dict(os.environ)
    if subject:
        env["AF_FIXTURE_SUBJECT"] = str(subject)
    root = repo_root or Path(__file__).resolve().parents[2]
    t = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "pytest", r["test_path"], "-q", "-x", "--no-header", "-p", "no:cacheprovider"],
                          cwd=root, env=env, capture_output=True, text=True)
    dur = time.perf_counter() - t
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-12:]
    ev = {"exit_code": proc.returncode, "seconds": round(dur, 3), "subject": str(subject) if subject else None, "output_tail": tail}
    F.record_regression(state_file, passed=proc.returncode == 0, test_path=r["test_path"], fixture_dir=r["fixture_dir"], evidence=ev)
    return dict(ev, state=F.load_state(state_file))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m factory.iterate.regress")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("run", "diagnose", "status"):
        p = sub.add_parser(n)
        p.add_argument("--state", required=True)
        if n == "run":
            p.add_argument("--subject")
        if n == "diagnose":
            p.add_argument("--file", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "run":
            out = run_regression(a.state, subject=a.subject)
            print(json.dumps({k: v for k, v in out.items() if k != "state"}, indent=2))
            st = out["state"]
            print("REGRESSION", "PASSED" if st["regression"]["passed"] else "NOT PASSED",
                  "| breaker tripped:", st["breaker"]["tripped"])
            return 0 if st["regression"]["passed"] else 1
        if a.cmd == "diagnose":
            st = F.record_diagnosis(a.state, a.file)
            print("diagnosis recorded", st["breaker"]["diagnosis"]["sha256"])
            return 0
        print(json.dumps(F.load_state(a.state), indent=2))
        return 0
    except F.FullRunRefused as exc:
        print(f"REFUSED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
