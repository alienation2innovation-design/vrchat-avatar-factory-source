"""`--fast` test mode: the changed subset first, then everything that is not slow, the slow families last.

    python -m tools.af.fast                      # phase 1 (affected by uncommitted/untracked changes) then phase 2
    python -m tools.af.fast --base HEAD~3        # "changed" = since that ref
    python -m tools.af.fast --include-slow       # add phase 3 (test_current_status, RC1G silhouettes)
    python -m tools.af.fast --plan               # print the plan only

FAST IS NOT THE PROOF. The serial full run (`python -m tools.af.runner ... -- python -m pytest tests/unit`) stays the
certificate; this exists so that the next hard stop costs minutes, not a workday. Every phase goes through
`tools.af.runner.run` with `--known-red-scope subset`: a failure the baseline does not pin is a regression, and
nothing is ever reported "fixed" from a subset.

Affected-test selection is deliberately approximate (the test file changed, is named `test_<module>.py`, or imports the
changed module by dotted path): a miss is caught by phase 2, never relied on.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable

from tools.af import runner
from tools.af.slow_families import SERIAL_ONLY_PATHS, SLOW_PATHS, is_slow

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOTS = ("factory/", "tools/", "blender_scripts/", "builder/")
DEFAULT_WORKERS = 6          # measured: the suite is memory-bound before it is CPU-bound (32 cores, 31 GB)


def git_lines(*args: str, repo: Path = REPO_ROOT) -> list[str]:
    out = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout
    return [l.strip().replace("\\", "/") for l in out.splitlines() if l.strip()]


def changed_files(base: str | None, repo: Path = REPO_ROOT) -> list[str]:
    """Tracked changes since `base` (default: the working tree vs HEAD) plus untracked files."""
    tracked = git_lines("diff", "--name-only", base or "HEAD", repo=repo)
    untracked = git_lines("ls-files", "--others", "--exclude-standard", repo=repo)
    return sorted(set(tracked) | set(untracked))


def _dotted(path: str) -> str | None:
    if not path.endswith(".py"):
        return None
    return path[:-3].replace("/", ".").removesuffix(".__init__")


def affected_tests(changed: Iterable[str], repo: Path = REPO_ROOT) -> list[str]:
    """Test files (posix, relative) a change plausibly affects."""
    tests = sorted(p.relative_to(repo).as_posix() for p in (repo / "tests").rglob("test_*.py"))
    chosen: set[str] = set()
    modules: dict[str, str] = {}
    for rel in changed:
        if rel.startswith("tests/") and Path(rel).name.startswith("test_") and (repo / rel).is_file():
            chosen.add(rel)
        elif rel.startswith(CODE_ROOTS):
            dotted = _dotted(rel)
            if dotted:
                modules[dotted] = Path(rel).stem
    if modules:
        for t in tests:
            name = Path(t).stem
            text = None
            for dotted, leaf in modules.items():
                if name == f"test_{leaf}":
                    chosen.add(t)
                    break
                if text is None:
                    text = (repo / t).read_text(encoding="utf-8", errors="replace")
                pkg = dotted.rsplit(".", 1)[0]
                if dotted in text or re.search(rf"from\s+{re.escape(pkg)}\s+import\s+[^\n]*\b{re.escape(leaf)}\b", text):
                    chosen.add(t)
                    break
    return sorted(chosen)


def plan(base: str | None = None, repo: Path = REPO_ROOT) -> dict:
    changed = changed_files(base, repo)
    affected = affected_tests(changed, repo)
    phase1 = [t for t in affected if not is_slow(t)]
    return {"base": base or "HEAD", "changed": changed, "phase1": phase1,
            "affected_but_slow": [t for t in affected if is_slow(t)], "slow_paths": list(SLOW_PATHS)}


def pytest_command(extra: list[str], workers: int, dist: str = "load") -> list[str]:
    return [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-n", str(workers), "--dist", dist, *extra]


def run_phase(name: str, extra: list[str], *, workers: int, dist: str, out_dir: Path, known_red: str,
              timeout: float | None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"fast-{name}.log"
    started = time.monotonic()
    record = runner.run(pytest_command(extra, workers, dist), log_path=log, cwd=REPO_ROOT, timeout=timeout,
                        label=f"fast-{name}", known_red=known_red, known_red_scope="subset")
    runner.write_record(record, out_dir / f"fast-{name}.record.json")
    diff = record.get("known_red") or {}
    return {"phase": name, "seconds": round(time.monotonic() - started, 1), "outcome": record.get("outcome"),
            "exit_code": record.get("exit_code"), "new_failures": [r["nodeid"] for r in diff.get("new_failures", [])],
            "still_red": len(diff.get("still_red", [])), "log": str(log)}


def run_full(workers: int, out_dir: Path, known_red: str, timeout: float | None, label: str) -> dict:
    """The whole suite as one certificate: everything in parallel except the serial-only files, those after, in
    one process; failures are unioned and diffed against the baseline with scope=full."""
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {}
    for name, extra, n in (("parallel", ["tests/unit", "-m", "not serial_only"], workers),
                           ("serial-only", ["tests/unit", "-m", "serial_only"], 0)):
        log = out_dir / f"{label}-{name}.log"
        dist = ["--dist", "loadfile"] if n else []
        cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfE", "-n", str(n), *dist, *extra]
        parts[name] = runner.run(cmd, log_path=log, cwd=REPO_ROOT, timeout=timeout, label=f"{label}-{name}")
        runner.write_record(parts[name], out_dir / f"{label}-{name}.record.json")
    observed: dict = {}
    for name in parts:
        observed.update(runner.parse_pytest_failures(parts[name]["log_path"]))
    diff = runner.diff_known_red(observed, runner.load_known_red(known_red), scope="full")
    return {"schema": "af-full-gate/1", "label": label, "parts": {k: {"exit_code": v["exit_code"], "log_path": v["log_path"],
            "log_sha256": v.get("log_sha256"), "duration_seconds": v.get("duration_seconds"), "git_sha": v.get("git_sha"),
            "tree_dirty": v.get("tree_dirty")} for k, v in parts.items()},
            "serial_only_files": list(SERIAL_ONLY_PATHS), "known_red": diff, "regression": diff["regression"]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="af-fast")
    p.add_argument("--full", action="store_true", help="the whole suite as one gate (parallel, then the serial-only files)")
    p.add_argument("--label", default="full-gate")
    p.add_argument("--base", default=None, help="'changed' = since this git ref (default: working tree vs HEAD + untracked)")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--include-slow", action="store_true", help="also run phase 3: the slow families")
    p.add_argument("--plan", action="store_true", help="print the plan and exit")
    p.add_argument("--known-red", default="audit/known-red-baseline.json")
    p.add_argument("--out", default=None, help="directory for logs/records (default: a fresh temp dir)")
    p.add_argument("--timeout", type=float, default=None)
    a = p.parse_args(argv)
    if a.full:
        import tempfile
        out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="af-full-"))
        gate = run_full(a.workers, out, str(REPO_ROOT / a.known_red), a.timeout, a.label)
        runner.write_record(gate, out / f"{a.label}.gate.json")
        print(json.dumps({k: gate[k] for k in ("label", "parts", "regression")} | {"verdict": gate["known_red"]["verdict"],
                          "new": [r["nodeid"] for r in gate["known_red"]["new_failures"]],
                          "fixed_since_baseline": len(gate["known_red"]["fixed_since_baseline"])}, indent=2))
        return 1 if gate["regression"] else 0
    pl = plan(a.base)
    if a.plan:
        print(json.dumps(pl, indent=2))
        return 0
    import tempfile
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="af-fast-"))
    known = str(REPO_ROOT / a.known_red)
    slow_deselect = ["-m", "not slow"]
    results = []
    if pl["phase1"]:
        results.append(run_phase("1-affected", [*pl["phase1"], *slow_deselect], workers=a.workers, dist="load",
                                 out_dir=out, known_red=known, timeout=a.timeout))
    if not results or not results[-1]["new_failures"]:
        ignore = [f"--ignore={t}" for t in pl["phase1"]]
        results.append(run_phase("2-rest-not-slow", ["tests/unit", *ignore, *slow_deselect], workers=a.workers,
                                 dist="load", out_dir=out, known_red=known, timeout=a.timeout))
    if a.include_slow and not any(r["new_failures"] for r in results):
        results.append(run_phase("3-slow", ["tests/unit", "-m", "slow"], workers=a.workers, dist="loadfile",
                                 out_dir=out, known_red=known, timeout=a.timeout))
    summary = {"mode": "FAST (subset; NOT the proof -- the serial full run is)", "plan": {k: pl[k] for k in ("base", "phase1")},
               "phases": results, "regression": any(r["new_failures"] for r in results)}
    print(json.dumps(summary, indent=2))
    return 1 if summary["regression"] else 0


if __name__ == "__main__":
    sys.exit(main())
