"""Launch gate for the Relay false-green repair workers (approved plan R7/R8).

A worker may start, and may keep working, only while ALL of these hold:

  1. the committed ownership file is well formed: exact repo-relative file paths, no globs, every file has exactly ONE owner in phase 1,
     nothing in the forbidden set (other owners' live files), phase-2 handoffs name real owners;
  2. the worker's task manifest equals that file: plan id, plan receipt digest, base SHA, plan head SHA, ownership digest and the owner's
     exact file set (a different or edited ownership set is a mismatch, not a warning);
  3. the repair PLAN is open, current and untampered according to the one authority every launch gate uses (`iteration.require_open`),
     is the plan the manifest names, and carries the receipt digest the manifest names (missing, closed, stale or mismatched -> refuse);
  4. the worker's checkout descends from the exact base SHA and from the plan head SHA;
  5. everything the worker changed (commits since the plan head, working tree, untracked files) is inside its owned files.

The Lead runs this before dispatching, and the worker runs the same `check` as its first action and before every commit. No file is written
by a check. Pure host logic; no application is launched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from factory.chronicle import iteration as IT
from factory.gitenv import git_env

OWNERSHIP = "contracts/repair/relay-false-green-ownership.json"
SCHEMA = "af-repair-ownership/1"
MANIFEST_SCHEMA = "af-repair-task/1"
_SHA = re.compile(r"^[0-9a-f]{40}$")
_GLOB = re.compile(r"[*?\[\]{}\\]")


class DispatchRefused(Exception):
    """The launch (or a mid-flight check) must not proceed."""


def _git(root, *args):
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, env=git_env(), timeout=60)
    return done.returncode, done.stdout


def ownership_path(repo_root) -> Path:
    return Path(repo_root) / OWNERSHIP


def load_ownership(repo_root) -> dict:
    path = ownership_path(repo_root)
    if not path.is_file():
        raise DispatchRefused(f"ownership file {OWNERSHIP} does not exist in {repo_root}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise DispatchRefused(f"ownership file is not valid JSON ({exc})")


def ownership_sha256(repo_root) -> str:
    """LF-normalised, so a CRLF working copy and a clean checkout agree."""
    data = ownership_path(repo_root).read_bytes().replace(bytes([13, 10]), bytes([10]))
    return hashlib.sha256(data).hexdigest()


def _exact(path) -> bool:
    p = str(path)
    return bool(p) and not p.startswith(("/", "..")) and ".." not in p.split("/") and not _GLOB.search(p) and ":" not in p


def ownership_problems(doc: dict) -> list:
    out = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"ownership schema must be {SCHEMA!r}"]
    for key in ("plan_id", "product", "base_sha", "plan_head_sha"):
        if not doc.get(key):
            out.append(f"ownership names no {key}")
    for key in ("base_sha", "plan_head_sha"):
        if doc.get(key) and not _SHA.match(str(doc[key])):
            out.append(f"{key} must be a full 40-hex SHA")
    owners = doc.get("owners")
    if not isinstance(owners, dict) or not owners:
        return out + ["ownership declares no owners"]
    forbidden = set(doc.get("forbidden") or [])
    seen = {}
    for name, body in owners.items():
        files = (body or {}).get("files")
        if not files or not isinstance(files, list):
            out.append(f"owner {name!r} lists no files")
            continue
        for f in files:
            if not _exact(f):
                out.append(f"owner {name!r}: {f!r} is not an exact repo-relative file path (globs, drive letters, '..' are refused)")
            elif f in forbidden:
                out.append(f"owner {name!r}: {f!r} is forbidden (another owner's live file)")
            elif f in seen:
                out.append(f"{f!r} has two owners in phase 1: {seen[f]!r} and {name!r}")
            else:
                seen[f] = name
    for h in doc.get("lead_after_merge") or []:
        if not _exact(h.get("file")):
            out.append(f"lead_after_merge file {h.get('file')!r} is not an exact path")
        if h.get("file") in forbidden:
            out.append(f"lead_after_merge file {h.get('file')!r} is forbidden")
        for o in h.get("after_merge_of") or []:
            if o not in owners:
                out.append(f"lead_after_merge names unknown owner {o!r}")
        if not h.get("after_merge_of"):
            out.append(f"lead_after_merge {h.get('file')!r} names no after_merge_of owner")
    return out


def build_manifest(repo_root, owner: str, plan_doc: dict, *, start_sha: str | None = None) -> dict:
    """The task manifest a worker is launched with: it carries the plan identity, base SHA, the integration commit the worker
    starts from (`start_sha`, default the authority checkout's HEAD) and exactly the owner's files."""
    if start_sha is None:
        code, text = _git(repo_root, "rev-parse", "HEAD")
        if code != 0:
            raise DispatchRefused(f"cannot resolve HEAD of {repo_root}")
        start_sha = text.strip()
    doc = load_ownership(repo_root)
    problems = ownership_problems(doc)
    if problems:
        raise DispatchRefused("; ".join(problems))
    if owner not in doc["owners"]:
        raise DispatchRefused(f"unknown owner {owner!r}")
    return {"schema": MANIFEST_SCHEMA, "owner": owner, "plan_id": plan_doc["iteration_id"],
            "plan_receipt_digest": plan_doc["receipt_digest"], "plan_head_sha": plan_doc["head_sha"],
            "base_sha": doc["base_sha"], "start_sha": start_sha, "ownership_sha256": ownership_sha256(repo_root),
            "integration_branch": doc.get("integration_branch"), "integration_worktree": doc.get("integration_worktree"),
            "owned_files": sorted(doc["owners"][owner]["files"])}


def _is_ancestor(root, ancestor, descendant) -> bool:
    code, _ = _git(root, "merge-base", "--is-ancestor", ancestor, descendant)
    return code == 0


def changed_paths(worker_repo, since_sha) -> list:
    """Committed changes since `since_sha`, plus the working tree and untracked files."""
    out = set()
    code, text = _git(worker_repo, "diff", "--name-only", f"{since_sha}..HEAD")
    if code != 0:
        raise DispatchRefused(f"cannot diff {since_sha[:8]}..HEAD in {worker_repo}")
    out.update(x for x in text.splitlines() if x)
    code, text = _git(worker_repo, "status", "--porcelain", "--untracked-files=all")
    if code != 0:
        raise DispatchRefused(f"cannot read the status of {worker_repo}")
    for line in text.splitlines():
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        out.add(path.strip().strip('"'))
    return sorted(out)


def diff_scope(worker_repo, since_sha, owned) -> list:
    """Paths the worker changed that it does not own."""
    own = set(owned)
    return [p for p in changed_paths(worker_repo, since_sha) if p not in own]


def verify_manifest(authority_repo, manifest: dict, *, worker_repo, avatar_id: str = "relay") -> dict:
    """Raise DispatchRefused unless the launch (or a mid-flight check) is fully authorised. Returns the live plan document.

    `authority_repo` is the checkout that holds the plan records (the integration worktree); `worker_repo` is the worker's own checkout."""
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise DispatchRefused(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    doc = load_ownership(authority_repo)
    problems = ownership_problems(doc)
    if problems:
        raise DispatchRefused("ownership file refused: " + "; ".join(problems))
    owner = manifest.get("owner")
    if owner not in doc["owners"]:
        raise DispatchRefused(f"manifest owner {owner!r} is not an owner in {OWNERSHIP}")
    mism = []
    if manifest.get("ownership_sha256") != ownership_sha256(authority_repo):
        mism.append("ownership_sha256 (the ownership file changed after the manifest was written)")
    for key in ("plan_id", "base_sha", "plan_head_sha"):
        if manifest.get(key) != doc.get(key):
            mism.append(f"{key}: manifest {manifest.get(key)!r} != ownership {doc.get(key)!r}")
    if sorted(manifest.get("owned_files") or []) != sorted(doc["owners"][owner]["files"]):
        mism.append("owned_files differ from the ownership file's set for this owner")
    if mism:
        raise DispatchRefused("manifest mismatch: " + "; ".join(mism))
    try:
        plan = IT.require_open(authority_repo, avatar_id, kind="plan")
    except IT.IterationError as exc:
        raise DispatchRefused(f"the repair plan is missing, closed, stale or tampered: {exc}")
    if plan["iteration_id"] != manifest["plan_id"]:
        raise DispatchRefused(f"the open plan is {plan['iteration_id']!r}, the manifest names {manifest['plan_id']!r}")
    if plan.get("receipt_digest") != manifest.get("plan_receipt_digest"):
        raise DispatchRefused("the open plan's receipt digest differs from the manifest's (the plan was re-opened or altered)")
    if plan.get("head_sha") != manifest["plan_head_sha"]:
        raise DispatchRefused("the open plan was opened at a different head SHA than the manifest names")
    if not _is_ancestor(worker_repo, manifest["base_sha"], "HEAD"):
        raise DispatchRefused(f"the worker checkout does not descend from the exact base {manifest['base_sha'][:8]}")
    start = str(manifest.get("start_sha") or "")
    if not _SHA.match(start):
        raise DispatchRefused("manifest names no full start_sha (the integration commit the worker was branched from)")
    if not _is_ancestor(worker_repo, manifest["plan_head_sha"], start):
        raise DispatchRefused(f"start_sha {start[:8]} does not descend from the plan head {manifest['plan_head_sha'][:8]}")
    if not _is_ancestor(worker_repo, start, "HEAD"):
        raise DispatchRefused(f"the worker checkout does not descend from its start_sha {start[:8]}")
    stray = diff_scope(worker_repo, start, manifest["owned_files"])
    if stray:
        raise DispatchRefused("the worker changed files it does not own: " + ", ".join(stray[:12]))
    return plan


def verify_lead_handoffs(authority_repo, worker_repo) -> list:
    """Phase 2: Lead edits to a file another worker owned in phase 1 are allowed only after that worker's branch is merged.
    Returns the handoff files that are open to the Lead now; raises if asked about one whose owner is not merged."""
    doc = load_ownership(authority_repo)
    ready = []
    for h in doc.get("lead_after_merge") or []:
        for o in h["after_merge_of"]:
            branch = f"repair/relay-false-green-{o}"
            code, _ = _git(worker_repo, "rev-parse", "--verify", "--quiet", branch)
            if code != 0 or not _is_ancestor(worker_repo, branch, "HEAD"):
                raise DispatchRefused(f"{h['file']} stays with {o!r} until branch {branch} is merged into the integration branch")
        ready.append(h["file"])
    return ready


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="repair_dispatch", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("manifest", help="print the task manifest for one owner (plan must be open)")
    mk.add_argument("--repo", default=".")
    mk.add_argument("--owner", required=True)
    mk.add_argument("--avatar", default="relay")
    mk.add_argument("--start-sha", help="the integration commit the worker's checkout was cut from (default: this checkout's HEAD); used to RE-ISSUE a manifest after an ownership change")
    ck = sub.add_parser("check", help="verify a manifest against the open plan and the worker checkout (no writes)")
    ck.add_argument("--repo", default=".", help="the checkout holding the plan records (integration worktree)")
    ck.add_argument("--manifest", required=True)
    ck.add_argument("--worker-repo", default=".")
    ck.add_argument("--avatar", default="relay")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "manifest":
            plan = IT.require_open(args.repo, args.avatar, kind="plan")
            print(json.dumps(build_manifest(args.repo, args.owner, plan, start_sha=args.start_sha), indent=1))
            return 0
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        plan = verify_manifest(args.repo, manifest, worker_repo=args.worker_repo, avatar_id=args.avatar)
        print(json.dumps({"ok": True, "plan_id": plan["iteration_id"], "owner": manifest["owner"]}))
        return 0
    except (DispatchRefused, IT.IterationError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
