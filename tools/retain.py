"""Build-retention job (director policy 2026-10-14; see CLAUDE.md "Build retention").

    python -m tools.retain check            # report free space and what is reclaimable, change nothing
    python -m tools.retain apply            # remove only the SAFE classes below
    python -m tools.retain ensure_floor     # apply only when free space is under 20 GB (called by scratch_lifecycle.check_launch)

SAFE classes this job may remove itself (none is a record, a ruled candidate or a kept build):
  * `builds/_preview/<product>/<id>.view.blend` whose preview is not CURRENT with a viewer open (working copies, never the record);
  * trial folders under the Windows Temp scratch root (`lordz-scratch`) and pytest temp folders (`pytest-of-*`, `pytest-af-*`) older than a day.
Everything else (binary outputs of reported, unruled trials under builds/_work) needs a manifest-driven script that a PERSON runs
(`tools/disk_reclaim_manifest.py` writes the manifest, `tools/disk_reclaim_*.ps1` deletes); this job only reports their size.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

GB = 1024 ** 3
MIN_FREE_BYTES = 20 * GB
MAX_AGE_S = 24 * 3600


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _old(p: Path, now: float) -> bool:
    try:
        return now - p.stat().st_mtime > MAX_AGE_S
    except OSError:
        return False


def view_copies(repo_root: Path) -> list[Path]:
    """`.view.blend` working copies whose preview is not a CURRENT preview with an open viewer."""
    from factory.avatar import livepreview as lp
    out = []
    root = repo_root / "builds" / "_preview"
    if not root.is_dir():
        return out
    for prod in (d for d in root.iterdir() if d.is_dir()):
        live = {r["preview_id"] for r in lp.previews(repo_root, prod.name) if r.get("last") == "CURRENT" and r.get("viewer_open")}
        out += [f for f in prod.glob("*.view.blend") if f.name[:-len(".view.blend")] not in live]
    return out


def scratch_dirs(now: float, scratch_root: Path | None = None) -> list[Path]:
    tmp = Path(tempfile.gettempdir())
    cands = [d for d in (scratch_root or tmp / "lordz-scratch").glob("*") if d.is_dir()] + [d for d in list(tmp.glob("pytest-of-*")) + list(tmp.glob("pytest-af-*")) if d.is_dir()]   # tests/conftest.py names its base temp "pytest-af-*"; until 2026-11-18 only "pytest-of-*" was matched and 116 trees (1.2 GiB) were never reclaimed
    return [d for d in cands if _old(d, now)]


def plan(repo_root: Path, now: float | None = None) -> list[Path]:
    now = time.time() if now is None else now
    return view_copies(repo_root) + scratch_dirs(now)


def apply(repo_root: Path, now: float | None = None) -> dict:
    removed, freed = [], 0
    for p in plan(repo_root, now):
        n = _size(p)
        try:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
        except OSError:
            continue  # held open by a running process: leave it for the next pass
        removed.append(str(p))
        freed += n
    return {"removed": len(removed), "freed_gb": round(freed / GB, 2), "paths": removed[:20]}


def ensure_floor(repo_root: Path, free_bytes: int | None = None, min_free_bytes: int = MIN_FREE_BYTES) -> dict:
    free = shutil.disk_usage(repo_root).free if free_bytes is None else free_bytes
    if free >= min_free_bytes:
        return {"ran": False, "free_gb": round(free / GB, 2)}
    out = apply(repo_root)
    out.update(ran=True, free_gb_before=round(free / GB, 2), free_gb_after=round(shutil.disk_usage(repo_root).free / GB, 2))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "apply", "ensure_floor"))
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    if a.cmd == "check":
        items = plan(repo)
        print(json.dumps({"free_gb": round(shutil.disk_usage(repo).free / GB, 2), "reclaimable_files_or_dirs": len(items), "reclaimable_gb": round(sum(_size(p) for p in items) / GB, 2)}))
    elif a.cmd == "apply":
        print(json.dumps(apply(repo)))
    else:
        print(json.dumps(ensure_floor(repo)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
