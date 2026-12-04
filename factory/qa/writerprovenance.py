"""What code was actually in the writer, and whether git has seen it.

GARY'S REQUIREMENT: "Phase 2 production must run from a clean worktree
... uncommitted prior-session work must not accompany the production
writer."

A clean worktree is the intent. It is currently unobtainable -- the
committed tree does not import, because `factory/qa/replacementgates.py`
builds `Gate(..., optional=(...))` and the committed
`factory/motion/gates.py` has no such parameter; the kwarg exists only in
an UNCOMMITTED diff. `docs/r14/evidence/phase-2/execution-baseline.json`
has the measurement.

So this module proves the narrower thing, which is also the stronger one:
not "the tree was clean" but "every repository module this process
actually imported is committed, unmodified". It reads `sys.modules` after
the work has run, keeps the files inside the repository, and asks git
about each one. A stage calls `require()` and refuses on any file that is
modified or untracked.

It cannot be satisfied by assertion. There is no `provenance_ok` field a
caller can set, and nothing here reads one.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCHEMA = "af-writer-provenance/1"

#: git status porcelain code -> what it means for a writer's input.
CLEAN = "COMMITTED"
DIRTY_CODES = {
    "??": "UNTRACKED",
    " M": "MODIFIED_UNCOMMITTED",
    "M ": "MODIFIED_STAGED",
    "MM": "MODIFIED_STAGED_AND_AGAIN",
    " D": "DELETED",
    "A ": "ADDED_UNCOMMITTED",
    "AM": "ADDED_THEN_MODIFIED",
}


def _rel(repo_root: Path, path: Path):
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except (ValueError, OSError):
        return None


def imported_repo_modules(repo_root, modules=None) -> list:
    """Every module from inside the repository that is loaded right now.

    Site-packages, the standard library and `bpy` are outside the
    repository and are not this module's business: they are pinned by
    `config/factory.toml` and the Blender pin, not by git.
    """
    root = Path(repo_root)
    out = set()
    for module in list((sys.modules if modules is None else modules).values()):
        filename = getattr(module, "__file__", None)
        if not filename:
            continue
        rel = _rel(root, Path(filename))
        if rel and rel.endswith(".py"):
            out.add(rel)
    return sorted(out)


def git_states(repo_root, paths) -> dict:
    """{path: state}. One git call, not one per file."""
    paths = list(paths)
    if not paths:
        return {}
    done = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--"]
        + paths, cwd=str(repo_root), capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git status failed: {done.stderr.strip()}")
    states = {p: CLEAN for p in paths}
    for line in done.stdout.splitlines():
        if len(line) < 4:
            continue
        code, name = line[:2], line[3:].strip().strip('"')
        name = name.split(" -> ")[-1]
        if name in states:
            states[name] = DIRTY_CODES.get(code, code.strip() or "DIRTY")
    return states


def survey(repo_root, *, modules=None) -> dict:
    """The provenance block a stage writes into its receipt."""
    paths = imported_repo_modules(repo_root, modules)
    states = git_states(repo_root, paths)
    dirty = sorted(p for p, s in states.items() if s != CLEAN)
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_root),
                          capture_output=True, text=True)
    return {
        "schema": SCHEMA,
        "head": done.stdout.strip() if done.returncode == 0 else "",
        "rule": ("every repository module this process imported must be "
                 "committed and unmodified; a clean worktree is the intent "
                 "and this is the measurement"),
        "imported_repo_modules": len(paths),
        "modules": [{"path": p, "git": states[p]} for p in paths],
        "dirty": [{"path": p, "git": states[p]} for p in dirty],
        "clean": not dirty,
    }


def refusals(block) -> list:
    """Every reason this writer was not running committed code, or []."""
    if not isinstance(block, dict) or block.get("schema") != SCHEMA:
        return [f"this is not a writer-provenance block; expected {SCHEMA}"]
    if not block.get("modules"):
        return ["the provenance block names no imported modules; a survey "
                "that saw nothing is not a survey"]
    return [f"{row['path']} is {row['git']}; the production writer carries "
            f"no uncommitted code"
            for row in block.get("dirty") or ()]


def require(repo_root, *, modules=None) -> dict:
    block = survey(repo_root, modules=modules)
    problems = refusals(block)
    if problems:
        raise RuntimeError("; ".join(problems))
    return block
