"""Survey every registered git worktree and write ONE reviewable reclaim manifest (READ-ONLY: removes nothing).

    python -m tools.worktree_reclaim_manifest --out <manifest.json> [--base baseline/relay-producer --base main --base m1]

For each worktree `git worktree list` knows: path, branch, HEAD, whether the directory exists, size on disk, newest
file mtime, uncommitted changes (porcelain count, untracked count), commits on its branch that are NOT reachable from
any base branch (unique commits), and whether it holds a `builds/` tree of its own.  Classification:

  MISSING          the directory is gone: `git worktree prune` reclaims the registration only (0 bytes)
  DISPOSABLE       clean tree, no unique commits, no builds/ of its own: `git worktree remove <path>` reclaims its size
  UNIQUE_COMMITS   its HEAD carries commits no base has and they are NOT all held by a named branch (detached HEAD), or the checkout was touched too recently: note it
  BRANCH_PRESERVED a finished worker checkout (2026-11-06): clean, no builds/ of its own, HEAD is the tip of a named local branch (so every commit survives
                   `git worktree remove`, which never deletes a branch), not locked, not in use by a running process, not another owner's, and untouched for
                   at least --min-age-hours.  Only the working files are redundant: `git worktree add <path> <branch>` brings them back.  Listed separately
                   (`branch_preserved_candidates`); the person-run script removes them only with -IncludeBranchPreserved, after re-checking each one.
  LOCKED / IN_USE / FOREIGN_OWNER   git says the worktree is locked (a live agent), a running process names its path, or it lives under another tool's
                   directory (Codex's worktrees): never listed for removal
  DIRTY            uncommitted, untracked OR ignored (non-cache) files: a person decides; listed with the counts, never on the removal list
  HAS_BUILDS       carries a worktree-local builds/ (runtime state that was never folded under the canonical root): fold
                   first with tools/builds_root_migrate.py, never remove blind
  ACTIVE           the canonical checkout or the current Lead checkout: never listed

The manifest separates `removal_candidates` (DISPOSABLE + MISSING, with the exact person-run commands and the bytes each
frees) from everything that needs a decision.  Nothing here moves, archives or deletes; OneDrive archival is a different
step and is not local space recovery.

ARCHIVED BUILDS (2026-11-06).  A HAS_BUILDS worktree keeps its class.  Its builds/ TREE (only that directory, never the checkout) is
additionally listed in `archived_builds_candidates` ONLY when a passing FULL release receipt exists for it
(tools/milestone_archive.py `release-assemble`: complete inventory, every member read back from the archive, cloud round trip) AND
the cheap live joins hold now: the archive file is present, HEAD has not moved, paths and sizes still equal the receipt, no link
inside, no protected artifact in the receipt's inventory, not locked, not in use, not another owner's.  A sampled `restore-check`
record is never such a receipt.  Every HAS_BUILDS row says why it is or is not offered (`builds_release`).  Listing removes nothing:
the person-run `tools/worktree_reclaim.ps1 -IncludeArchivedBuilds` revalidates each tree with full hashes immediately before it
removes that one builds/ directory.  Receipts are read from --receipts (default: the release archive folder).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def git(*args, cwd=None, timeout=120):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=timeout)


def is_link(p) -> bool:
    """symlink OR Windows directory junction (os.walk and os.path.islink both miss junctions on 3.12; a junction onto the canonical
    builds/ would count the whole 200 GB runtime tree as the worktree's own size and mark it HAS_BUILDS)."""
    pp = Path(p)
    return pp.is_symlink() or (hasattr(pp, "is_junction") and pp.is_junction())


def tree_size(root: Path) -> tuple[int, float]:
    total, newest = 0, 0.0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not is_link(os.path.join(dirpath, d))]
        for n in filenames:
            try:
                st = os.stat(os.path.join(dirpath, n))
            except OSError:
                continue
            total += st.st_size
            if st.st_mtime > newest:
                newest = st.st_mtime
    return total, newest


FOREIGN_MARKERS = (r"\.codex" + "\\",)                          # another tool's worktrees: their owner decides


def process_command_lines() -> str:
    """Lower-cased command lines of every running process ("unknown" when unreadable: then every checkout counts as in use)."""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | ForEach-Object { $_.CommandLine }"], capture_output=True, text=True, timeout=90)
        return r.stdout.lower() if r.returncode == 0 and r.stdout.strip() else "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def builds_release_offer(path: Path, block: dict, receipts, cmds: str, *, protected=None, authority=None) -> dict:
    """May this HAS_BUILDS worktree's builds/ tree be OFFERED for release?  {offered, why} or {offered: True, receipt, archive, ...}.

    Offered only on a passing full release receipt (tools.milestone_archive.receipt_problems == []) that still joins against the live tree by the cheap
    checks (receipt_live_problems: archive present, HEAD unchanged, paths and sizes equal, no link), with no protected artifact in its inventory, and a
    worktree that is not locked, not another owner's and not named by a running process.  The newest receipt that passes is used.  Removes nothing."""
    from tools import milestone_archive as MA
    mine = [(p, d) for p, d in receipts if isinstance(d, dict) and MA._same_path((d.get("source") or {}).get("worktree") or "", path)]
    if not mine:
        return {"offered": False, "why": "no release receipt for this builds/ tree (python -m tools.milestone_archive release-assemble --worktree \"%s\")" % path}
    low = str(path).lower()
    if "locked" in block:
        return {"offered": False, "why": "git reports this worktree locked (%s)" % (block.get("locked") or "no reason given")}
    if any(m in low + "\\" for m in FOREIGN_MARKERS):
        return {"offered": False, "why": "another tool's worktree: its owner decides"}
    if cmds == "unknown" or low in cmds or low.replace("\\", "/") in cmds:
        return {"offered": False, "why": "a running process names this path (or the process list was unreadable)"}
    why = []
    for rp, doc in sorted(mine, key=lambda x: str(x[1].get("made_utc") or ""), reverse=True):
        problems = MA.receipt_problems(doc) or MA.receipt_live_problems(doc)
        if not problems:
            prot = (protected or MA.protected_members)(authority or MA.REPO, doc["inventory"]["files"])
            if not prot["ok"]:
                first = prot["found"][0] if prot.get("found") else {"path": "-", "why": "; ".join(prot.get("errors") or ["unknown"])}
                problems = ["protected artifact inside (%d; first: %s -- %s)" % (prot.get("found_count", 0), first["path"], first["why"])]
        if not problems:
            inv = doc["inventory"]
            return {"offered": True, "receipt": rp, "archive": doc["archive"]["path"], "archive_sha256": doc["archive"]["sha256"], "files": inv["count"],
                    "inventory_bytes": inv["bytes"], "record_files": inv.get("record_files"), "receipt_made_utc": doc.get("made_utc")}
        why.append("%s: %s" % (os.path.basename(rp), "; ".join(problems)))
    return {"offered": False, "why": "no valid full release receipt: " + " | ".join(why)}


def survey(repo: Path, bases: list[str], protect: list[Path], *, min_age_hours: float = 24.0, command_lines=None, now=None, receipts=None, protected=None, authority=None) -> dict:
    """`receipts` ([(path, document)], e.g. tools.milestone_archive.load_receipts) turns on the archived-builds listing; without it nothing is offered."""
    out = git("worktree", "list", "--porcelain", cwd=repo).stdout
    rows = []
    cmds = process_command_lines() if command_lines is None else command_lines
    now = time.time() if now is None else now
    for block in out.strip().split("\n\n"):
        d = {}
        for line in block.split("\n"):
            k, _, v = line.partition(" ")
            d[k] = v
        path = Path(d.get("worktree", "")).resolve() if d.get("worktree") else None
        rec = {"path": str(path), "branch": d.get("branch"), "head": d.get("HEAD"), "exists": bool(path and path.is_dir())}
        if path and any(str(path).lower() == str(p.resolve()).lower() for p in protect):
            rec["class"] = "ACTIVE"
            rows.append(rec)
            continue
        if not rec["exists"]:
            rec["class"] = "MISSING"
            rec["command"] = "git worktree prune"
            rows.append(rec)
            continue
        size, newest = tree_size(path)
        rec["bytes"] = size
        rec["newest_mtime"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(newest)) if newest else None
        st = git("status", "--porcelain", "--untracked-files=all", "--ignored", cwd=path).stdout.splitlines()
        rec["dirty_tracked"] = sum(1 for l in st if not l.startswith(("??", "!!")))
        rec["untracked"] = sum(1 for l in st if l.startswith("??"))
        # ignored files are work too (Codex review 2026-11-04): a clean status says nothing about them; build caches are tolerated
        ign = [l for l in st if l.startswith("!!") and not any(c in l for c in ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"))]
        rec["ignored_non_cache"] = len(ign)
        rec["ignored_sample"] = [l[3:] for l in ign[:5]]
        rec["has_builds"] = (path / "builds").exists() and not is_link(path / "builds")
        rec["builds_is_junction"] = (path / "builds").exists() and is_link(path / "builds")
        unique = None
        if d.get("HEAD"):
            not_in = " ".join("^" + b for b in bases if git("rev-parse", "--verify", "-q", b, cwd=repo).returncode == 0)
            cnt = git("rev-list", "--count", d["HEAD"], *[a for a in not_in.split() if a], cwd=repo)
            unique = int(cnt.stdout.strip()) if cnt.returncode == 0 and cnt.stdout.strip().isdigit() else None
        rec["unique_commits"] = unique
        if rec["has_builds"]:
            rec["class"] = "HAS_BUILDS"
            rec["builds_release"] = (builds_release_offer(path, d, receipts, cmds, protected=protected, authority=authority) if receipts is not None
                                     else {"offered": False, "why": "no receipts were given to this survey"})
        elif rec["dirty_tracked"] or rec["untracked"] or rec["ignored_non_cache"]:
            rec["class"] = "DIRTY"
        elif "locked" in d:
            rec["class"] = "LOCKED"
            rec["note"] = "git reports this worktree locked (%s): a live agent may be using it" % (d.get("locked") or "no reason given")
        elif any(m in str(path).lower() + "\\" for m in FOREIGN_MARKERS):
            rec["class"] = "FOREIGN_OWNER"
            rec["note"] = "another tool's worktree: its owner decides"
        elif cmds == "unknown" or str(path).lower() in cmds or str(path).lower().replace("\\", "/") in cmds:
            rec["class"] = "IN_USE"
            rec["note"] = "a running process names this path (or the process list was unreadable)"
        elif unique:
            branch = d.get("branch") or ""
            tip = git("rev-parse", "--verify", "-q", branch, cwd=repo).stdout.strip() if branch.startswith("refs/heads/") else ""
            age_h = (now - newest) / 3600.0 if newest else 0.0
            rec["age_hours"] = round(age_h, 1)
            if tip and tip == d.get("HEAD") and age_h >= min_age_hours:
                rec["class"] = "BRANCH_PRESERVED"
                rec["note"] = "every commit is on %s, which `git worktree remove` keeps; only the working files go" % branch
                rec["recover"] = 'git worktree add "%s" %s' % (path, branch[len("refs/heads/"):])
            else:
                rec["class"] = "UNIQUE_COMMITS"
                rec["note"] = ("detached HEAD: its commits are held by no branch" if not tip or tip != d.get("HEAD") else "touched %.1f h ago (under %.0f h): left alone" % (age_h, min_age_hours))
        else:
            rec["class"] = "DISPOSABLE"
        if rec["class"] in ("DISPOSABLE", "UNIQUE_COMMITS", "BRANCH_PRESERVED"):
            rec["command"] = 'git worktree remove "%s"' % path
        rows.append(rec)
    archived = [{"path": r["path"], "builds": str(Path(r["path"]) / "builds"), "class": r["class"], **{k: v for k, v in r["builds_release"].items() if k != "offered"}}
                for r in rows if (r.get("builds_release") or {}).get("offered")]
    return {"schema": "af-worktree-reclaim-manifest/1", "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repo": str(repo), "bases": bases,
            "worktrees": rows,
            "archived_builds_candidates": archived,
            "inventory_bytes_in_archived_builds_candidates": sum(r.get("inventory_bytes") or 0 for r in archived),
            "archived_builds_note": "ONLY the builds/ directory of each listed worktree, each with a passing full release receipt.  The byte figure is the receipts' file-size sum, "
                                    "not a reclaim measurement.  A person runs tools/worktree_reclaim.ps1 -IncludeArchivedBuilds, which revalidates each tree (full hashes) "
                                    "immediately before removing it; python -m tools.milestone_archive release-status --log <run log> reports what was measured.",
            "removal_candidates": [r for r in rows if r.get("class") in ("DISPOSABLE", "MISSING")],
            "branch_preserved_candidates": [r for r in rows if r.get("class") == "BRANCH_PRESERVED"],
            "needs_decision": [r for r in rows if r.get("class") in ("DIRTY", "HAS_BUILDS", "UNIQUE_COMMITS")],
            "never_listed": [r for r in rows if r.get("class") in ("LOCKED", "IN_USE", "FOREIGN_OWNER")],
            "bytes_if_removal_candidates_removed": sum(r.get("bytes", 0) for r in rows if r.get("class") == "DISPOSABLE"),
            "bytes_if_branch_preserved_removed": sum(r.get("bytes", 0) for r in rows if r.get("class") == "BRANCH_PRESERVED"),
            "bytes_in_needs_decision": sum(r.get("bytes", 0) for r in rows if r.get("class") in ("DIRTY", "HAS_BUILDS", "UNIQUE_COMMITS")),
            "min_age_hours": min_age_hours,
            "boundary": "READ-ONLY survey. Removal is a person-run `git worktree remove`; the lead deletes nothing. OneDrive archival is not local recovery."}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", action="append", default=None, help="base branches (default: main, m1, baseline/relay-producer)")
    ap.add_argument("--protect", action="append", default=None, help="paths never listed (default: the repo root and the cwd)")
    ap.add_argument("--min-age-hours", type=float, default=24.0, help="a checkout touched more recently than this is never BRANCH_PRESERVED")
    ap.add_argument("--receipts", action="append", default=None, help="folder(s) holding builds release receipts (default: tools.milestone_archive.RELEASE_ROOT)")
    a = ap.parse_args(argv)
    repo = Path(a.repo).resolve()
    common = git("rev-parse", "--git-common-dir", cwd=repo).stdout.strip()
    canonical = Path(common).resolve().parent if common else repo
    bases = a.base or ["main", "m1", "baseline/relay-producer"]
    protect = [Path(p) for p in (a.protect or [])] + [canonical, Path.cwd()]
    from tools import milestone_archive as MA
    rec = survey(canonical, bases, protect, min_age_hours=a.min_age_hours, receipts=MA.load_receipts(a.receipts or [MA.RELEASE_ROOT]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    by = {}
    for r in rec["worktrees"]:
        by.setdefault(r.get("class"), [0, 0])
        by[r.get("class")][0] += 1
        by[r.get("class")][1] += r.get("bytes", 0)
    print(json.dumps({"worktrees": len(rec["worktrees"]), "by_class": {k: {"n": v[0], "gb": round(v[1] / 1e9, 2)} for k, v in by.items()},
                      "gb_if_removal_candidates_removed": round(rec["bytes_if_removal_candidates_removed"] / 1e9, 2),
                      "gb_if_branch_preserved_removed": round(rec["bytes_if_branch_preserved_removed"] / 1e9, 2),
                      "archived_builds_candidates": len(rec["archived_builds_candidates"]), "out": a.out}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
