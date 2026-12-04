"""Engineering work for the finish mission: a missing repair plan or a missing capability becomes a BOUNDED assignment to a headless worker, collected and integrated before the dependent task is retried.

    run(repo, brief, runner=claude_runner) -> {"status": "integrated" | "rejected" | "failed", ...}

brief = {id, product, candidate_sha256, owner_paths [globs the worker may create or change], deliverable (text), acceptance [argv list run in the worker's tree: exit 0 = accepted], context [files worth reading],
         max_turns, timeout}

What makes it engineering and not a prompt:
  * OWNERSHIP.  The worker gets its own git worktree and branch cut from the current HEAD (one writer per file: nothing else touches that tree); after it finishes, every changed path must match `owner_paths`, otherwise the
    assignment is rejected and nothing is merged.
  * IDENTITY.  The brief names the exact candidate; the prompt says so and the result records it.
  * ACCEPTANCE.  The acceptance command runs in the worker's tree against its deliverable BEFORE integration; a worker's own claim of success is not read.
  * INTEGRATION.  An accepted deliverable is committed on its branch and merged (`--no-ff`) into the current branch inside a short lock; the dependent task is retried only after `integrated`.
  * NO REPEAT.  The assignment id is a hash of (product, candidate, deliverable, acceptance, the contents of the context files): the same failing assignment is not launched twice (`failed` is recorded under that id; a revised
    brief or changed context is a new assignment).
Avatar-agnostic: nothing here names a product."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from factory.supervisor.lease import builds_root

REPO = Path(__file__).resolve().parents[2]


def _git(repo, *args, check=True, cwd=None):
    r = subprocess.run(["git", *args], cwd=str(cwd or repo), capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(args), (r.stderr or r.stdout).strip()[-400:]))
    return r


def assignment_id(repo, brief):
    h = hashlib.sha256()
    for k in ("product", "candidate_sha256", "deliverable"):
        h.update(str(brief.get(k)).encode())
    h.update(json.dumps(brief.get("acceptance"), sort_keys=True).encode())
    for c in sorted(brief.get("context") or []):
        p = Path(repo) / c
        h.update(c.encode() + (hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b"-"))
    return "eng-" + h.hexdigest()[:12]


def prompt(brief, tree):
    return "\n".join([
        "You are an ENGINEERING WORKER for the avatar finish mission. You own exactly one assignment in your own git worktree (%s)." % tree,
        "Product: %s. Candidate identity (do not change it, and do not operate on any other candidate): %s." % (brief["product"], brief["candidate_sha256"]),
        "DELIVERABLE: %s" % brief["deliverable"],
        "You may create or change ONLY paths matching: %s. Any other change rejects the whole assignment." % ", ".join(brief["owner_paths"]),
        "ACCEPTANCE (run by the controller after you finish; exit 0 required): %s" % " ".join(brief["acceptance"]),
        "Read first: %s" % (", ".join(brief.get("context") or []) or "(nothing listed; search the repo for existing tools to reuse before writing new code)"),
        "Rules: reuse the existing tools in tools/phase and factory/avatar before writing new ones; no new dependencies; LF line endings; do not weaken validation, thresholds, gates or recorded requirements; do not edit records under contracts/ or builds/;",
        "do not run Blender or Unity (the mission runs them under their leases); run the acceptance command yourself and fix what it reports. Finish with one line: DONE or BLOCKED: <the exact reason>."])


def claude_runner(text, tree, timeout, max_turns, read_dirs=None):
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("the claude CLI is not on PATH")
    cmd = [exe, "-p", text, "--output-format", "json", "--max-turns", str(max_turns), "--allowedTools", "Read,Grep,Glob,Edit,Write,Bash(python:*),Bash(git status:*),Bash(git diff:*),Bash(ls:*)", "--add-dir", str(tree)] + [x for d in (read_dirs or []) for x in ("--add-dir", str(d))]
    r = subprocess.run(cmd, cwd=str(tree), capture_output=True, text=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError("claude -p failed (%s): %s" % (r.returncode, (r.stderr or r.stdout)[-400:]))
    try:
        env = json.loads(r.stdout)
        return env.get("result") if isinstance(env, dict) else r.stdout
    except ValueError:
        return r.stdout


def _lock(repo):
    from tools.af import mission as MS
    return MS.owner_lock(repo, "_engineering")


def run(repo, brief, runner=claude_runner):
    """One assignment at a time per repository: the worktree is cut from HEAD AFTER the previous deliverable was merged, so concurrent assignments never conflict on the same file."""
    from tools.af import mission as MS
    with MS.owner_lock(repo, "_engineering", timeout=float(brief.get("queue_timeout", 7200))):
        return _run(repo, brief, runner)


def _run(repo, brief, runner):
    res = _run_inner(repo, brief, runner)
    tree = builds_root(repo) / "_engineering" / assignment_id(repo, brief)
    if tree.exists():
        _git(repo, "worktree", "remove", "--force", str(tree), check=False)          # never leave a tree behind: its evidence is the ledger row
    return res


def _run_inner(repo, brief, runner):
    repo = Path(repo)
    for k in ("id", "product", "candidate_sha256", "deliverable", "acceptance", "owner_paths"):
        if not brief.get(k):
            raise ValueError("an engineering brief requires %s" % k)
    aid = assignment_id(repo, brief)
    root = builds_root(repo) / "_engineering"
    ledger = root / "assignments.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    prior = [json.loads(x) for x in ledger.read_text(encoding="utf-8").splitlines()] if ledger.is_file() else []
    for r in prior:
        if r.get("assignment") == aid and r.get("status") in ("failed", "rejected", "integrated"):
            return {"status": "repeat_refused", "assignment": aid, "earlier": r["status"], "detail": "an identical assignment already ended %s; revise the brief or its context" % r["status"]}

    def record(status, **kw):
        row = {"assignment": aid, "brief_id": brief["id"], "status": status, "candidate_sha256": brief["candidate_sha256"], "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **kw}
        with open(ledger, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        return row
    tree = root / aid
    branch = "eng/%s" % aid
    if tree.exists():
        _git(repo, "worktree", "remove", "--force", str(tree), check=False)
    # a SPARSE tree: the repository's checkout is gigabytes (a full tree per assignment filled the disk); the worker needs the code, the contracts and the product's plan files, not every record and document
    _git(repo, "worktree", "add", "-q", "--no-checkout", "-b", branch, str(tree), "HEAD")
    _git(tree, "sparse-checkout", "set", "--cone", *sorted(set(list(brief.get("sparse", [])) + ["tools", "factory", "contracts/pipeline", "contracts/components", "schema", "config", "tests", "avatar-projects", "unity"])))
    _git(tree, "checkout", "-q")
    record("started", branch=branch, owner_paths=brief["owner_paths"])
    try:
        reply = runner(prompt(brief, tree), tree, int(brief.get("timeout", 1800)), int(brief.get("max_turns", 40)), *( [brief["read_dirs"]] if brief.get("read_dirs") else [] ))
    except Exception as exc:                                                              # noqa: BLE001
        return record("failed", detail="worker error: %s" % exc)
    changed = [x for x in _git(tree, "status", "--porcelain", "--untracked-files=all").stdout.splitlines() if x.strip()]
    paths = [x[3:].strip().strip('"') for x in changed]
    outside = [p for p in paths if not any(fnmatch.fnmatch(p.replace("\\", "/"), g) for g in brief["owner_paths"])]
    if not paths:
        return record("failed", detail="the worker changed nothing (%s)" % str(reply)[-200:])
    if outside:
        return record("rejected", detail="changes outside the owned paths: %s" % ", ".join(outside[:8]), changed=paths)
    acc = subprocess.run(brief["acceptance"], cwd=str(tree), capture_output=True, text=True, timeout=int(brief.get("acceptance_timeout", 900)))
    if acc.returncode:
        return record("failed", detail="acceptance failed (rc %d): %s" % (acc.returncode, (acc.stdout + acc.stderr)[-500:]), changed=paths)
    _git(tree, "add", "-A")
    _git(tree, "-c", "user.name=finish-mission", "-c", "user.email=finish-mission@local", "commit", "-q", "-m", "engineering %s: %s\n\nCo-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>" % (aid, brief["deliverable"][:100]))
    if True:
        m = _git(repo, "merge", "--no-ff", "--no-edit", branch, check=False)
        if m.returncode:
            _git(repo, "merge", "--abort", check=False)
            return record("failed", detail="integration conflict: %s" % (m.stderr or m.stdout)[-300:], changed=paths)
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "worktree", "remove", "--force", str(tree), check=False)
    return record("integrated", detail="accepted and merged", changed=paths, merged_head=head)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("brief")
    ap.add_argument("--repo", default=str(REPO))
    a = ap.parse_args(argv)
    res = run(a.repo, json.loads(Path(a.brief).read_text(encoding="utf-8")))
    print(json.dumps(res, indent=1))
    return 0 if res["status"] == "integrated" else 1


if __name__ == "__main__":
    sys.exit(main())
