"""Record the isolated runtime exactly -- runs INSIDE that runtime.

"Pin everything" is only worth anything if the pins are written down
where a later reader can check them. This emits one record per installed
distribution, plus the resolved wheel hashes pip itself reports, so the
environment that produced a candidate can be rebuilt or contradicted.

Reads a JSON request on stdin, prints one JSON object as its last line.
"""

import json
import os
import subprocess
import sys
import tempfile
import traceback
from importlib.metadata import distributions


def installed():
    out = {}
    for dist in distributions():
        name = dist.metadata["Name"]
        if not name:
            continue
        out[name.lower()] = {
            "name": name,
            "version": dist.version,
        }
    return out


def wheel_hashes(requirements):
    """Ask pip to re-resolve without installing, and keep its hashes.

    `--dry-run --ignore-installed --report` makes pip do the full
    resolution it would do on a clean machine and hand back the archive
    hash for every wheel it would fetch. That is the hash a lockfile
    actually needs; a version string alone does not identify bytes.
    """
    # The report goes to a FILE, not to stdout. `--report -` routes the
    # JSON through pip's rich console, which on a cp1252 Windows console
    # dies trying to encode an emoji in a package description -- a real
    # failure, and one that has nothing to do with the resolution.
    handle, report_path = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    cmd = [sys.executable, "-m", "pip", "install", "--dry-run",
           "--ignore-installed", "--quiet",
           "--index-url", "https://download.pytorch.org/whl/cu128",
           "--extra-index-url", "https://pypi.org/simple",
           "--report", report_path, "-r", requirements]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              errors="replace")
        if proc.returncode != 0:
            return None, (proc.stderr or proc.stdout)[-3000:]
        try:
            with open(report_path, encoding="utf-8") as fh:
                report = json.load(fh)
        except (OSError, ValueError) as exc:
            # A guessed hash is worse than no hash.
            return None, f"pip --report did not produce JSON: {exc}"
    finally:
        try:
            os.unlink(report_path)
        except OSError:
            pass
    resolved = {}
    for item in report.get("install", []):
        meta = item.get("metadata", {})
        info = item.get("download_info", {})
        archive = info.get("archive_info", {})
        resolved[(meta.get("name") or "").lower()] = {
            "name": meta.get("name"),
            "version": meta.get("version"),
            "url": info.get("url"),
            "hashes": archive.get("hashes"),
        }
    return resolved, None


def main() -> None:
    request = json.loads(sys.stdin.read() or "{}")
    out = {"ok": False, "error": None}
    try:
        out["python_version"] = sys.version.split()[0]
        out["executable"] = sys.executable
        out["installed"] = installed()
        out["installed_count"] = len(out["installed"])
        requirements = request.get("requirements")
        if requirements:
            resolved, problem = wheel_hashes(requirements)
            out["resolved"] = resolved
            out["resolution_problem"] = problem
        out["ok"] = True
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-3000:]
    print(json.dumps(out))


if __name__ == "__main__":
    main()
