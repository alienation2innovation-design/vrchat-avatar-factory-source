"""Fold a worktree-local `builds/` tree back under the canonical builds root.

Project rule ("Runtime builds checkout ownership"): ONE runtime `builds/`
tree, beneath the canonical checkout.  `factory.supervisor.lease.builds_root`
now sends every launcher there; this tool reconciles the state a worktree
accumulated before that existed.  It never deletes and never overwrites:

  1. every worktree file whose canonical counterpart does not exist is MOVED
     (same volume: a rename, no copy, no extra disk);
  2. a `ledger.jsonl` present on both sides is MERGED by appending the
     worktree rows the canonical ledger lacks (append-only ledgers; raw line
     identity);
  3. a file present on both sides with the same sha256 is a DUPLICATE and
     stays where it is; with a different sha256 it is a CONFLICT and stays
     where it is -- both are listed for a person;
  4. with --junction, whatever is left of the worktree tree is RENAMED to
     `builds-stale-<utc>` and a directory junction `builds -> <canonical>/builds`
     is created in its place, so every absolute path a record wrote under the
     worktree keeps resolving to the canonical bytes.  Refused while any file
     could not be moved because another process holds it.

A manifest (every action, sha256 of every moved file, every conflict and
every locked file) is written so the operation can be rolled back by hand.
Dry run unless --apply.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def longpath(p) -> str:
    """Extended-length form so Unity Library caches deeper than MAX_PATH can be stat'd and moved."""
    s = str(p)
    return s if s.startswith("\\\\?\\") or os.name != "nt" else "\\\\?\\" + s


#: second-level directories handled as ONE unit: a Unity project (Library cache, thousands of files) is moved
#: whole when the canonical root lacks it and left whole (a conflict) when it has it.
UNIT_PARENTS = ("_unity",)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(longpath(p), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(src_root: Path, dst_root: Path) -> dict:
    moves, merges, dups, conflicts, unit_moves = [], [], [], [], []
    for dirpath, dirnames, filenames in os.walk(src_root):
        d = Path(dirpath)
        if d.parent == src_root and d.name in UNIT_PARENTS:
            for sub in list(dirnames):
                if (dst_root / d.name / sub).exists():
                    conflicts.append({"path": str(Path(d.name) / sub), "why": "unit directory exists on both sides (left whole)"})
                else:
                    unit_moves.append(Path(d.name) / sub)
                dirnames.remove(sub)
            continue
        for name in filenames:
            s = d / name
            rel = s.relative_to(src_root)
            t = dst_root / rel
            if not os.path.exists(longpath(t)):
                moves.append(rel)
            elif name == "ledger.jsonl":
                merges.append(rel)
            else:
                try:
                    same = os.stat(longpath(s)).st_size == os.stat(longpath(t)).st_size and sha256(s) == sha256(t)
                except OSError as e:
                    conflicts.append({"path": str(rel), "why": "unreadable: %s" % e})
                    continue
                (dups if same else conflicts).append(str(rel) if same else {"path": str(rel), "why": "different bytes"})
    return {"moves": moves, "merges": merges, "duplicates": dups, "conflicts": conflicts, "unit_moves": unit_moves}


def merge_ledger(src: Path, dst: Path, apply: bool) -> dict:
    have = set(l.rstrip("\n") for l in open(dst, encoding="utf-8") if l.strip())
    new = [l.rstrip("\n") for l in open(src, encoding="utf-8") if l.strip() and l.rstrip("\n") not in have]
    # keep ledger order: rows carry an `at`; sort the appended block by it when parseable
    def at(l):
        try:
            return json.loads(l).get("at", "")
        except Exception:
            return ""
    new.sort(key=at)
    if apply and new:
        with open(dst, "a", encoding="utf-8") as f:
            for l in new:
                f.write(l + "\n")
    return {"src": str(src), "dst": str(dst), "appended": len(new), "already_present": len(have)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--worktree", required=True, help="the worktree whose builds/ is to be folded in")
    ap.add_argument("--canonical", default=None, help="canonical checkout (default: resolved from the worktree's git common dir)")
    ap.add_argument("--manifest", required=True, help="where to write the action manifest (JSON)")
    ap.add_argument("--apply", action="store_true", help="perform the moves/merges (default: dry run)")
    ap.add_argument("--junction", action="store_true", help="after a clean apply, rename the remainder to builds-stale-<utc> and junction builds -> canonical")
    a = ap.parse_args(argv)
    wt = Path(a.worktree).resolve()
    if a.canonical:
        canon = Path(a.canonical).resolve()
    else:
        from factory.supervisor.lease import canonical_root
        canon = canonical_root(wt)
    src_root, dst_root = wt / "builds", canon / "builds"
    if src_root.is_symlink() or not src_root.is_dir() or src_root.resolve() == dst_root.resolve():
        print(json.dumps({"ok": False, "why": "worktree has no separate builds/ tree", "src": str(src_root), "dst": str(dst_root)}, indent=1))
        return 2
    p = plan(src_root, dst_root)
    rec = {"schema": "af-builds-root-migration/1", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "worktree": str(wt), "canonical": str(canon),
           "apply": bool(a.apply), "moved": [], "merged": [], "duplicates_left_in_place": p["duplicates"], "conflicts_left_in_place": p["conflicts"], "locked": [], "junction": None}
    for rel in p["unit_moves"]:
        s, t = src_root / rel, dst_root / rel
        entry = {"from": str(s), "to": str(t), "unit": True}
        if a.apply:
            try:
                t.parent.mkdir(parents=True, exist_ok=True)
                if t.exists():
                    raise FileExistsError(str(t))
                os.rename(s, t)
            except (OSError, PermissionError) as e:
                rec["locked"].append({"path": str(s), "why": str(e)})
                continue
        rec["moved"].append(entry)
    for rel in p["moves"]:
        s, t = src_root / rel, dst_root / rel
        entry = {"from": str(s), "to": str(t), "size": os.stat(longpath(s)).st_size}
        if a.apply:
            try:
                entry["sha256"] = sha256(s)
                t.parent.mkdir(parents=True, exist_ok=True)
                if os.path.exists(longpath(t)):
                    raise FileExistsError(str(t))  # never overwrite, even in a race
                os.replace(longpath(s), longpath(t))
            except (OSError, PermissionError) as e:
                rec["locked"].append({"path": str(s), "why": str(e)})
                continue
        rec["moved"].append(entry)
    for rel in p["merges"]:
        rec["merged"].append(merge_ledger(src_root / rel, dst_root / rel, a.apply))
    if a.apply and a.junction:
        if rec["locked"]:
            rec["junction"] = {"ok": False, "why": "%d file(s) could not be moved; junction refused" % len(rec["locked"])}
        else:
            stale = wt / ("builds-stale-%s" % time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
            try:
                os.rename(src_root, stale)
                done = subprocess.run(["cmd", "/c", "mklink", "/J", str(src_root), str(dst_root)], capture_output=True, text=True)
                rec["junction"] = {"ok": done.returncode == 0, "stale_dir": str(stale), "link": str(src_root), "target": str(dst_root), "out": (done.stdout + done.stderr).strip()}
            except OSError as e:
                rec["junction"] = {"ok": False, "why": str(e)}
    Path(a.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(a.manifest).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in rec.items() if k not in ("schema",)}
    summary["moved_bytes"] = sum(m.get("size", 0) for m in rec["moved"])
    print(json.dumps(summary, indent=1))
    return 0 if not rec["locked"] else 1


if __name__ == "__main__":
    sys.exit(main())
