# tools/af/mutation_shadow.py
"""Mutation tests on a SHADOW copy of the tree. The canonical tree is read only."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

COPY = ("factory", "blender_scripts", "tests", "tools", "contracts", "schema", "pyproject.toml")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(*, repo_root: Path, target: str, old: str, new: str, tests: list, expect: str) -> dict:
    repo_root = Path(repo_root).resolve()
    canonical = repo_root / target
    before = _sha(canonical)
    shadow = Path(tempfile.mkdtemp(prefix="af-mutation-"))
    cwd, env = os.getcwd(), dict(os.environ)
    try:
        for name in COPY:
            src = repo_root / name
            if src.is_dir():
                shutil.copytree(src, shadow / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            elif src.is_file():
                shutil.copy2(src, shadow / name)
        mutated = shadow / target
        text = mutated.read_text(encoding="utf-8")
        if text.count(old) != 1:
            raise RuntimeError(f"mutation text must occur exactly once in {target}; found {text.count(old)}")
        mutated.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
        module = target[:-3].replace("/", ".").replace("\\", ".")
        plugin = shadow / "tests" / "conftest_shadow.py"
        plugin.write_text(
            "import importlib, os\n"
            "def pytest_sessionstart(session):\n"
            f"    m = importlib.import_module({module!r})\n"
            f"    if not os.path.abspath(m.__file__).startswith(os.path.abspath({str(shadow)!r})):\n"
            "        raise SystemExit('the mutated module was not the one imported: ' + m.__file__)\n",
            encoding="utf-8", newline="\n")
        os.chdir(shadow)
        os.environ["PYTHONPATH"] = str(shadow) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                               "-p", "tests.conftest_shadow", *tests], cwd=shadow, capture_output=True, text=True)
        # ONLY pytest's 0 and 1 are verdicts. 2 (interrupted), 3 (internal error),
        # 4 (usage error -- a mistyped or renamed node id) and 5 (nothing collected)
        # mean the named test never ran, and reading any of them as "FAIL" certifies
        # a mutation as caught by a test that does not exist. Found 2026-09-13:
        # Plan 3 Task 12's publish selector named an unparametrised id, pytest
        # exited 4, and the check reported ok=true.
        if proc.returncode not in (0, 1):
            raise RuntimeError(
                f"pytest exited {proc.returncode} in the shadow: the named test(s) did not run, "
                f"so this mutation was never tested. tests={tests}\n"
                + (proc.stdout + proc.stderr)[-2000:])
        observed = "PASS" if proc.returncode == 0 else "FAIL"
        return {"shadow": str(shadow), "returncode": proc.returncode, "observed": observed, "expected": expect,
                "ok": observed == expect and "was not the one imported" not in proc.stdout + proc.stderr,
                "canonical_sha256_before": before, "canonical_sha256_after": _sha(canonical),
                "tail": (proc.stdout + proc.stderr)[-2000:]}
    finally:
        os.chdir(cwd)
        os.environ.clear(); os.environ.update(env)
        shutil.rmtree(shadow, ignore_errors=True)
        if _sha(canonical) != before:
            raise RuntimeError(f"CANONICAL FILE CHANGED during a shadow mutation run: {target}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True); ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True); ap.add_argument("--tests", nargs="+", required=True)
    ap.add_argument("--expect", choices=("PASS", "FAIL"), default="FAIL")
    args = ap.parse_args(argv)
    # a literal backslash-n in --old/--new is a newline (PowerShell cannot pass one)
    result = run(repo_root=Path(__file__).resolve().parents[2], target=args.target,
                 old=args.old.replace("\\n", "\n"), new=args.new.replace("\\n", "\n"),
                 tests=args.tests, expect=args.expect)
    print(json.dumps({k: v for k, v in result.items() if k != "tail"}, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
