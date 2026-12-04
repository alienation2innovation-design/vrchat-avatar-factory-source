"""P2: stranded-work report.  For every worktree and every local branch: commits NOT in the production branch (by patch, `git cherry`, so a cherry-picked or rebased commit counts as merged), the worktree's dirty file count, the newest
unmerged commit date and subject.  Verdict rules (mechanical, a human can overrule in the register):
  all commits patch-equivalent to production                 -> ABANDON (nothing unique; safe to retire the worktree by a person)
  unique commits, newest older than 30 days                  -> PORT-OR-ABANDON (review: stale)
  unique commits, newest within 30 days                      -> MERGE-CANDIDATE (review before it is forgotten)
  a branch listed in CLAIMED (a program already owns it)     -> CLAIMED:<program>
Read-only; writes nothing but its report.   python -m tools.phase.stranded_work_report [--base m1] [--out docs/handoffs/STRANDED-WORK-2026-10-21]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

CLAIMED = {"worktree-agent-a2c849d5d188edd7a": "handoff-pause-handoff-2026-09-29-arm-mechanics (Unity EditMode port, commit 4fa97d63; resume-r3 R-B)"}


def git(args, cwd=None):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, errors="replace")
    return r.stdout


def worktrees(repo):
    rows, cur = [], {}
    for line in git(["worktree", "list", "--porcelain"], repo).splitlines():
        if not line.strip():
            if cur:
                rows.append(cur)
            cur = {}
        elif " " in line:
            k, v = line.split(" ", 1)
            cur[k] = v
        else:
            cur[line] = True
    if cur:
        rows.append(cur)
    return rows


def unique_commits(repo, base, ref):
    out = git(["cherry", base, ref], repo).splitlines()
    return [l[2:] for l in out if l.startswith("+ ")]


def verdict(uniq_count, newest, claimed, today=None):
    today = today or date.today()
    if claimed:
        return "CLAIMED:" + claimed
    if uniq_count == 0:
        return "ABANDON"
    age = (today - date.fromisoformat(newest)).days if newest else 999
    return "PORT-OR-ABANDON" if age > 30 else "MERGE-CANDIDATE"


def report(repo, base="m1", with_status=True, also=None):
    rows = []
    wt_by_branch = {}
    for w in worktrees(repo):
        b = (w.get("branch") or "").replace("refs/heads/", "")
        wt_by_branch.setdefault(b or w["worktree"], []).append(w)
    refs = git(["for-each-ref", "--format=%(refname:short)", "refs/heads"], repo).split()
    for b in refs:
        if b == base:
            continue
        shas = unique_commits(repo, base, b)
        newest = git(["log", "-1", "--format=%cs", shas[-1]], repo).strip() if shas else ""
        subj = git(["log", "-1", "--format=%s", shas[-1]], repo).strip()[:90] if shas else ""
        dirty = None
        paths = [w["worktree"] for w in wt_by_branch.get(b, [])]
        if with_status and paths:
            dirty = sum(len(git(["status", "--porcelain"], p).splitlines()) for p in paths if Path(p).exists())
        rows.append({"branch": b, "worktrees": paths, "unique_commits": len(shas), "newest_unique": newest, "newest_subject": subj, "dirty_files": dirty, "unique_vs_also": (len(unique_commits(repo, also, b)) if also else None), "verdict": verdict(len(shas), newest, CLAIMED.get(b))})
    for w in worktrees(repo):                                    # detached worktrees have no branch ref
        if not w.get("branch") and w.get("HEAD"):
            shas = unique_commits(repo, base, w["HEAD"])
            newest = git(["log", "-1", "--format=%cs", shas[-1]], repo).strip() if shas else ""
            rows.append({"branch": "(detached) " + w["HEAD"][:8], "worktrees": [w["worktree"]], "unique_commits": len(shas), "newest_unique": newest,
                         "newest_subject": git(["log", "-1", "--format=%s", shas[-1]], repo).strip()[:90] if shas else "", "dirty_files": len(git(["status", "--porcelain"], w["worktree"]).splitlines()) if with_status and Path(w["worktree"]).exists() else None,
                         "verdict": verdict(len(shas), newest, None)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--base", default="m1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--also", default=None, help="second integration branch (e.g. the production branch): commits unique against it are the real strays")
    a = ap.parse_args(argv)
    rows = report(a.repo, a.base, also=a.also)
    summ = {}
    for r in rows:
        k = r["verdict"].split(":")[0]
        summ[k] = summ.get(k, 0) + 1
    if a.out:
        Path(a.out + ".json").write_text(json.dumps({"base": a.base, "summary": summ, "rows": rows}, indent=1), "utf-8", newline="\n")
        md = [f"# Stranded work vs `{a.base}` ({date.today()})", "", f"Summary: {summ}", "", "| branch | worktree(s) | unique commits | newest | dirty | vs also | verdict | newest subject |", "|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (r["verdict"], -r["unique_commits"])):
            md.append(f"| `{r['branch']}` | {len(r['worktrees'])} | {r['unique_commits']} | {r['newest_unique']} | {r['dirty_files']} | {r.get('unique_vs_also')} | {r['verdict']} | {r['newest_subject'].replace('|', '/')} |")
        Path(a.out + ".md").write_text("\n".join(md) + "\n", "utf-8", newline="\n")
    print(summ)
    return rows


if __name__ == "__main__":
    main()
