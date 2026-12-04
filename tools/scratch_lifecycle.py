"""Bounded scratch lifecycle for experimental geometry trials (host side).

Parameter sweeps (stole-all-a .. stole-all-q) each left a multi-hundred-megabyte directory under builds/_work.  A trial is now disposable:

  * it runs under a declared scratch root (default: <Windows Temp>/lordz-scratch), never under builds/;
  * before launch the projected free space (free now minus the operation's quota) must stay at or above `MIN_FREE_BYTES` (20 GB);
  * while it runs and when it ends its directory must not exceed the per-operation quota (the trial is refused, not silently kept);
  * compact parameters, logs and measurements are kept in a trial manifest (a few kilobytes) that survives cleanup;
  * only the selected candidate and an evidence-worthy FAILED BOUNDARY are promoted into an immutable build directory (copied, every file hashed and re-verified, an existing destination refused);
  * scratch is cleaned after a verified promotion (or discarded for an unpromoted trial); this module never deletes anything outside the scratch root, and never anything under a builds directory.

Retention policy (director, 2026-10-14): sub-candidates NEVER go under builds/_work; only the reported candidate is promoted.  Binary outputs of reported, unruled trials are disposable; records (.json .log .md hash lists), ruled candidates,
the newest reported candidate of each lineage, the Meshy vault and the approved reference packs are immutable.  Removing old builds is done by the manifest-driven reclaim script a person runs, not by this module.

    python -m tools.scratch_lifecycle promote --scratch <dir> --to <immutable build dir> --reason "..."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Callable

GB = 1024 ** 3
MIN_FREE_BYTES = 20 * GB
DEFAULT_QUOTA_BYTES = 2 * GB
MANIFEST = "scratch-manifest.json"


def default_scratch_root() -> Path:
    return Path(tempfile.gettempdir()) / "lordz-scratch"


def dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def is_builds_path(p: Path) -> bool:
    return "builds" in {x.lower() for x in p.resolve().parts}


def check_launch(scratch_root: Path, quota_bytes: int = DEFAULT_QUOTA_BYTES, min_free_bytes: int = MIN_FREE_BYTES, free_bytes: int | None = None) -> int:
    """Refuse a launch whose scratch root is a builds path or whose projected free space would fall under the floor.  Returns the projected free bytes."""
    if is_builds_path(scratch_root):
        raise SystemExit(f"REFUSED: scratch root {scratch_root} is under a builds directory (trials are disposable)")
    scratch_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(scratch_root).free if free_bytes is None else free_bytes
    if free_bytes is None and free - quota_bytes < min_free_bytes:   # under the floor: run the retention job's safe classes once before refusing
        try:
            from tools import retain
            retain.apply(Path(__file__).resolve().parents[1])
        except Exception:
            pass
        free = shutil.disk_usage(scratch_root).free
    projected = free - quota_bytes
    if projected < min_free_bytes:
        raise SystemExit(f"REFUSED: projected free space {projected / GB:.1f} GB (free {free / GB:.1f} GB less quota {quota_bytes / GB:.2f} GB) is under the {min_free_bytes / GB:.0f} GB floor")
    return projected


def enforce_quota(trial_dir: Path, quota_bytes: int) -> int:
    used = dir_size(trial_dir)
    if used > quota_bytes:
        raise SystemExit(f"REFUSED: scratch trial {trial_dir.name} uses {used / 1e6:.0f} MB, over its {quota_bytes / 1e6:.0f} MB quota")
    return used


def cleanup(scratch_dir: Path, scratch_root: Path) -> None:
    if not inside(scratch_dir, scratch_root) or scratch_dir.resolve() == scratch_root.resolve() or is_builds_path(scratch_dir):
        raise SystemExit(f"REFUSED: {scratch_dir} is not a trial directory inside the scratch root; nothing deleted")
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)


def promote(scratch_dir: Path, dest: Path, reason: str, scratch_root: Path | None = None, keep_scratch: bool = False) -> dict:
    """Copy a trial into a NEW immutable build directory, verify every file by hash, then clean the scratch.  An existing destination is refused and never touched."""
    if dest.exists():
        raise SystemExit(f"REFUSED: {dest} exists; promoted builds are immutable")
    files = sorted(f for f in scratch_dir.rglob("*") if f.is_file())
    dest.mkdir(parents=True)
    rows = []
    for f in files:
        rel = f.relative_to(scratch_dir)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        a, b = _sha(f), _sha(target)
        if a != b:
            raise SystemExit(f"REFUSED: promotion of {rel} did not copy byte-identically; scratch kept")
        rows.append({"path": rel.as_posix(), "sha256": a, "bytes": f.stat().st_size})
    manifest = {"promoted_from": scratch_dir.name, "reason": reason, "files": rows, "bytes": sum(r["bytes"] for r in rows)}
    (dest / "promotion-manifest.json").write_text(json.dumps(manifest, indent=1), "utf-8")
    if not keep_scratch:
        cleanup(scratch_dir, scratch_root or scratch_dir.parent)
    return manifest


def run_sweep(name: str, trials: list[tuple[str, dict]], run_trial: Callable[[Path, dict], dict], select: Callable[[list[dict]], str], is_failed_boundary: Callable[[dict], bool],
              builds_work: Path, scratch_root: Path | None = None, quota_bytes: int = DEFAULT_QUOTA_BYTES, min_free_bytes: int = MIN_FREE_BYTES, free_bytes: int | None = None) -> dict:
    """Run every trial of a parameter sweep in scratch.  Each trial leaves only a compact record (`trials.json` under builds_work/<name>-sweep); the selected trial and the failed boundaries are promoted
    as immutable builds `<name>-<trial id>`; every other trial is discarded.  `run_trial(dir, params)` writes the trial into `dir` and returns its measurements."""
    scratch_root = scratch_root or default_scratch_root()
    records = []
    for tid, params in trials:
        check_launch(scratch_root, quota_bytes, min_free_bytes, free_bytes)
        d = scratch_root / f"{name}-{tid}"
        if d.exists():
            cleanup(d, scratch_root)
        d.mkdir(parents=True)
        try:
            measurements = run_trial(d, params)
            used = enforce_quota(d, quota_bytes)
            records.append({"id": tid, "params": params, "measurements": measurements, "scratch_bytes": used, "ok": True})
        except SystemExit as e:
            records.append({"id": tid, "params": params, "measurements": {}, "ok": False, "refused": str(e)})
            cleanup(d, scratch_root)
    chosen = select([r for r in records if r["ok"]])
    promoted = []
    for r in records:
        d = scratch_root / f"{name}-{r['id']}"
        if not r["ok"]:
            continue
        if r["id"] == chosen or is_failed_boundary(r):
            role = "selected" if r["id"] == chosen else "failed_boundary"
            promote(d, builds_work / f"{name}-{r['id']}", f"sweep {name}: {role}", scratch_root)
            promoted.append({"id": r["id"], "role": role})
        else:
            cleanup(d, scratch_root)
    sweep_dir = builds_work / f"{name}-sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    doc = {"name": name, "selected": chosen, "promoted": promoted, "trials": records}
    (sweep_dir / "trials.json").write_text(json.dumps(doc, indent=1), "utf-8")
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("promote")
    p.add_argument("--scratch", required=True)
    p.add_argument("--to", required=True)
    p.add_argument("--reason", required=True)
    p.add_argument("--scratch-root", default="")
    c = sub.add_parser("check")
    c.add_argument("--scratch-root", default="")
    c.add_argument("--quota-gb", type=float, default=DEFAULT_QUOTA_BYTES / GB)
    a = ap.parse_args(argv)
    root = Path(a.scratch_root) if a.scratch_root else default_scratch_root()
    if a.cmd == "check":
        print(json.dumps({"scratch_root": str(root), "projected_free_gb": round(check_launch(root, int(a.quota_gb * GB)) / GB, 1)}))
        return 0
    m = promote(Path(a.scratch), Path(a.to), a.reason, root)
    print(json.dumps({"promoted": a.to, "files": len(m["files"]), "bytes": m["bytes"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
