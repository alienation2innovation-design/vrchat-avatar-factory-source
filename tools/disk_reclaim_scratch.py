"""Narrow disk reclaim: ONLY (A) scratch exports proven to be copies of a git commit and (B) pytest temporary trees older than a day.

    python -B -m tools.disk_reclaim_scratch plan  --out <folder>                     READ-ONLY: validates every entry, writes <folder>/manifest.json
    python -B -m tools.disk_reclaim_scratch apply --manifest <file> --manifest-sha256 <hex> [--yes]
                                                                                    for a PERSON to run after approving that exact manifest

What is deliberately NOT here (independent review, 2026-11-18): Blender autosave files (an ended process does not prove an autosave holds nothing unique) and preview
working copies (their live ownership would have to be re-derived at deletion time).  Nothing in this tool can list them: an entry of any other class is refused.

Every entry is validated when the list is made AND again immediately before deletion:
  * class A: the path is one of the explicitly named exports, and EVERY file in it is byte-identical to the blob of the same path in the named commit (so the whole
    thing can be recreated with `git archive`); one file that is not in the commit, or differs, refuses the entry;
  * class B: a directory directly inside the user's temp folder whose name is a pytest temp name and in which nothing changed in the last 24 hours;
  * both classes, IN USE: after that validation (which can take minutes) and immediately before removal, the running processes are read AFRESH for each entry; an
    entry that any process names on its command line (the entry itself or a file inside it) is skipped, and so is an entry whose activity cannot be read.  What
    remains is the unavoidable instant between that last look and the removal itself;
  * both: the resolved path stays inside the intended directory; the entry and everything inside it is free of links and junctions (a deletion can never leave the
    tree through one); the content fingerprint (every relative path, size and modification time) is unchanged since the list was made.
A changed, missing, active, linked or unknown entry is SKIPPED and reported; nothing is ever forced.  Without --yes, `apply` deletes nothing.  No threshold is lowered."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

SCHEMA = "af-disk-reclaim-scratch/1"
DAY = 24 * 3600
PYTEST_NAME = re.compile(r"^pytest-(af|of)-[A-Za-z0-9_.-]{1,40}$")
CLASS_A, CLASS_B = "A_export_identical_to_a_git_commit", "B_pytest_temp_older_than_a_day"


class Refused(Exception):
    """this entry may not be listed or deleted"""


def is_link(p) -> bool:
    """a symlink, a junction or any other reparse point"""
    try:
        st = os.lstat(p)
    except OSError:
        return True                                                    # what cannot be examined is not known to be safe
    if stat.S_ISLNK(st.st_mode):
        return True
    return bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def walk(root: Path):
    """(relative posix path, size, mtime_ns) of every file under `root`, refusing any link or junction anywhere in the tree"""
    root = Path(root)
    if is_link(root):
        raise Refused("%s is a link or junction" % root)
    if root.is_file():
        st = root.stat(); return [(".", st.st_size, st.st_mtime_ns)]
    out, stack = [], [root]
    while stack:
        d = stack.pop()
        with os.scandir(d) as it:
            for e in it:
                if is_link(e.path):
                    raise Refused("%s is a link or junction: the tree is not deleted" % e.path)
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                else:
                    st = e.stat(follow_symlinks=False)
                    out.append((Path(e.path).relative_to(root).as_posix(), st.st_size, st.st_mtime_ns))
    return sorted(out)


def fingerprint(rows) -> str:
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("utf-8")).hexdigest()


def inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve()); return path.resolve() != parent.resolve()
    except ValueError:
        return False


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def commit_tree(repo, commit: str) -> dict:
    """{path: blob sha1} of every file in the commit (read from git, never from the export)"""
    out = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "-z", commit], capture_output=True)
    if out.returncode != 0:
        raise Refused("commit %s cannot be read from %s" % (commit, repo))
    tree = {}
    for row in out.stdout.split(b"\0"):
        if row:
            meta, name = row.split(b"\t", 1); mode, kind, sha = meta.split()
            if kind == b"blob":
                tree[name.decode("utf-8", "surrogateescape")] = sha.decode()
    return tree


def export_problems(path: Path, tree: dict) -> list:
    """[] only when EVERY file of the export (a folder, or a tar archive) is the commit's blob of the same path"""
    path = Path(path); bad = []
    if path.is_dir():
        for rel, _, _ in walk(path):
            sha = tree.get(rel)
            if sha is None:
                bad.append("not in the commit: %s" % rel)
            elif blob_sha((path / rel).read_bytes()) != sha:
                bad.append("differs from the commit: %s" % rel)
            if len(bad) >= 5:
                break
    else:
        try:
            with tarfile.open(path, "r:*") as tf:
                for m in tf:
                    if m.isdir() or m.type == tarfile.XGLTYPE:        # directories and the archive's global header carry no content
                        continue
                    if not m.isfile():
                        bad.append("not a plain file in the archive: %s" % m.name)
                    else:
                        sha = tree.get(m.name)
                        if sha is None:
                            bad.append("not in the commit: %s" % m.name)
                        elif blob_sha(tf.extractfile(m).read()) != sha:
                            bad.append("differs from the commit: %s" % m.name)
                    if len(bad) >= 5:
                        break
        except (tarfile.TarError, OSError) as exc:
            bad.append("the archive cannot be read: %s" % exc)
    return bad


def command_lines() -> list:
    """every running process as (pid, parent pid, command line); raises when the enumeration cannot be completed (unknown is not inactive)"""
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "$ErrorActionPreference='Stop'; $r = Get-CimInstance Win32_Process -ErrorAction Stop | ForEach-Object { '{0}|{1}|{2}' -f $_.ProcessId, $_.ParentProcessId, $_.CommandLine }; $r; 'ENUMERATION-COMPLETE'"],
                         capture_output=True, text=True)
    lines = [l for l in out.stdout.splitlines()]
    if out.returncode != 0 or out.stderr.strip() or not lines or lines[-1].strip() != "ENUMERATION-COMPLETE":
        raise Refused("the process list could not be read")
    rows = []
    for l in lines[:-1]:
        pid, _, rest = l.partition("|"); ppid, _, cmd = rest.partition("|")
        if pid.strip().isdigit():
            rows.append((int(pid), int(ppid) if ppid.strip().isdigit() else -1, cmd))
    return rows


def _norm(text) -> str:
    return (text or "").replace("/", "\\").lower()


def activity_problem(path: Path, rows, own_pid=None):
    """None when no running process names this entry; otherwise why it counts as active.  `rows`: (pid, parent pid, command line) tuples, or plain command lines.
    A process counts when its command line contains the entry path (so a file INSIDE an export or a temp tree counts too) or, for a uniquely named pytest temp tree,
    its folder name.  The invocation of this tool and the shells that started it are left out (their command lines name the entries they were asked to examine)."""
    table = {r[0]: r[1] for r in rows if isinstance(r, tuple)}
    own, cur = set(), (os.getpid() if own_pid is None else own_pid)
    while cur in table and cur not in own:
        own.add(cur); cur = table[cur]
    full, name = _norm(str(path)), _norm(path.name)
    by_name = bool(PYTEST_NAME.match(path.name))
    for r in rows:
        pid, cmd = (r[0], r[2]) if isinstance(r, tuple) else (None, r)
        if pid is not None and pid in own:
            continue
        c = _norm(cmd)
        if full in c or (by_name and name in c):
            return "a running process names it" + ((" (process %d)" % pid) if pid is not None else "")
    return None


def fresh_activity(path: Path, processes=None):
    """a FRESH look at what is running, for ONE entry: None (inactive) or the reason it may not be removed.  A process list that cannot be read is a reason.
    `processes`: None = enumerate now; a callable = call it now; a list = use it (tests)."""
    try:
        rows = command_lines() if processes is None else (processes() if callable(processes) else processes)
    except Refused as exc:
        return "its activity cannot be established (%s)" % exc
    return activity_problem(Path(path), rows)


def validate(entry: dict, *, temp_root: Path, exports: dict, repo, now: float, trees: dict, processes=None) -> dict:
    """the CONTENT check of one entry (class, containment, links, age, identity with the commit); returns its measured record or raises Refused.  Used identically by
    `plan` and by `apply`.  It can take minutes for a large export, so whether the entry is IN USE is not decided here: `fresh_activity` is called after it."""
    cls, path = entry["class"], Path(entry["path"])
    if cls == CLASS_A:
        key = str(path)
        if key not in exports:
            raise Refused("not one of the named exports")
        commit = exports[key]
        if not path.exists():
            raise Refused("already gone")
        if not inside(path, temp_root):
            raise Refused("resolves outside the temp folder")
        rows = walk(path)
        if commit not in trees:
            trees[commit] = commit_tree(repo, commit)
        bad = export_problems(path, trees[commit])
        if bad:
            raise Refused("not a pure copy of commit %s: %s" % (commit, "; ".join(bad)))
        why = "every file is byte-identical to commit %s (recreate with: git archive %s)" % (commit, commit)
    elif cls == CLASS_B:
        if path.parent.resolve() != Path(temp_root).resolve() or not PYTEST_NAME.match(path.name):
            raise Refused("not a pytest temp folder directly inside the temp folder")
        if not path.is_dir():
            raise Refused("already gone")
        if not inside(path, temp_root):
            raise Refused("resolves outside the temp folder")
        rows = walk(path)
        newest = max([r[2] for r in rows] + [os.lstat(path).st_mtime_ns]) / 1e9
        if now - newest <= DAY:
            raise Refused("changed within the last 24 hours (possibly in use)")
        why = "pytest temporary tree (tests/conftest.py base temp); nothing in it changed for more than 24 hours"
    else:
        raise Refused("unknown class %r: only scratch exports and pytest temp are handled here" % (cls,))
    return {"class": cls, "path": str(path), "resolved": str(path.resolve()), "kind": "file" if path.is_file() else "folder", "bytes": sum(r[1] for r in rows), "files": len(rows),
            "fingerprint": fingerprint(rows), "why_disposable": why}


def plan(*, temp_root: Path, exports: dict, repo, now=None, processes=None) -> dict:
    now = time.time() if now is None else now
    entries, refused, trees = [], [], {}
    cands = [{"class": CLASS_A, "path": p} for p in exports] + [{"class": CLASS_B, "path": str(d)} for d in sorted(Path(temp_root).iterdir()) if PYTEST_NAME.match(d.name)]
    for c in cands:
        try:
            rec = validate(c, temp_root=temp_root, exports=exports, repo=repo, now=now, trees=trees)
            busy = fresh_activity(Path(c["path"]), processes)             # after the (possibly long) validation, for BOTH classes
            if busy:
                raise Refused(busy)
            entries.append(rec)
        except Refused as exc:
            refused.append({"class": c["class"], "path": c["path"], "why_not_listed": str(exc)})
    by = {}
    for e in entries:
        b = by.setdefault(e["class"], {"entries": 0, "files": 0, "bytes": 0}); b["entries"] += 1; b["files"] += e["files"]; b["bytes"] += e["bytes"]
    return {"schema": SCHEMA, "temp_root": str(Path(temp_root).resolve()), "repo": str(repo), "exports": exports, "entries": entries, "considered_and_not_listed": refused,
            "by_class": {k: {"entries": v["entries"], "files": v["files"], "gib": round(v["bytes"] / 2 ** 30, 3)} for k, v in by.items()},
            "total_gib": round(sum(e["bytes"] for e in entries) / 2 ** 30, 3),
            "never_listed_by_this_tool": ["Blender autosave files", "preview working copies", "anything under builds", "candidates, textures, evidence, recovery packages, worktrees, source assets"]}


def remove_tree(path: Path):
    """delete bottom-up without ever following a link; a link met on the way stops the deletion of this entry"""
    if is_link(path):
        raise Refused("%s is a link or junction" % path)
    if path.is_file():
        os.chmod(path, stat.S_IWRITE); os.unlink(path); return
    for e in list(os.scandir(path)):
        remove_tree(Path(e.path))
    os.rmdir(path)


def apply(manifest: dict, *, yes: bool, now=None, processes=None, repo=None) -> dict:
    if manifest.get("schema") != SCHEMA:
        raise Refused("not a manifest of this tool")
    now = time.time() if now is None else now
    temp_root, exports, repo = Path(manifest["temp_root"]), manifest["exports"], repo or manifest["repo"]
    done, skipped, trees = [], [], {}
    for e in manifest["entries"]:
        try:
            cur = validate({"class": e.get("class"), "path": e.get("path")}, temp_root=temp_root, exports=exports, repo=repo, now=now, trees=trees)
            if cur["fingerprint"] != e.get("fingerprint") or cur["resolved"] != e.get("resolved"):
                raise Refused("changed since the list was made")
            # the activity check comes LAST: after the validation above (which can take minutes for a large export) and immediately before the removal, from a fresh
            # look at the running processes, for BOTH classes.  An entry whose activity cannot be established is skipped.
            busy = fresh_activity(Path(e["path"]), processes)
            if busy:
                raise Refused(busy)
            if yes:
                remove_tree(Path(e["path"]))
            done.append({"path": e["path"], "bytes": cur["bytes"]})
        except (Refused, OSError) as exc:
            skipped.append({"path": e.get("path"), "why": str(exc)})
    return {"deleted" if yes else "would_delete": len(done), "skipped": skipped, "gib": round(sum(d["bytes"] for d in done) / 2 ** 30, 3), "free_gib_now": round(shutil.disk_usage(str(temp_root)).free / 2 ** 30, 2)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan", "apply"])
    ap.add_argument("--out"); ap.add_argument("--manifest"); ap.add_argument("--manifest-sha256"); ap.add_argument("--yes", action="store_true")
    ap.add_argument("--export", action="append", default=[], help="<path>=<commit>: a scratch export to validate against that commit (plan only)")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    try:
        if a.cmd == "plan":
            temp_root = Path(tempfile.gettempdir())
            exports = dict(x.rsplit("=", 1) for x in a.export)
            man = plan(temp_root=temp_root, exports=exports, repo=repo)
            free = shutil.disk_usage(str(temp_root)).free / 2 ** 30
            man.update(made=time.strftime("%Y-%m-%d %H:%M:%S"), free_gib_now=round(free, 2), expected_free_after_gib=round(free + man["total_gib"], 2))
            out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
            (out / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
            print(json.dumps({k: man[k] for k in ("by_class", "total_gib", "free_gib_now", "expected_free_after_gib")}, indent=1))
            print("not listed:", json.dumps(man["considered_and_not_listed"], indent=1))
            print("manifest sha256", hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest())
            return 0
        mp = Path(a.manifest)
        got = hashlib.sha256(mp.read_bytes()).hexdigest()
        if got != (a.manifest_sha256 or ""):
            print("REFUSED: %s is not the approved manifest (its sha256 is %s). Nothing deleted." % (mp, got)); return 2
        res = apply(json.loads(mp.read_text(encoding="utf-8")), yes=a.yes)
        print(json.dumps(res, indent=1))
        return 0
    except Refused as exc:
        print("REFUSED: %s. Nothing deleted." % exc); return 2


if __name__ == "__main__":
    sys.exit(main())
