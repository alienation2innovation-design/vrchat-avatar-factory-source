"""Retention of finished worker checkouts (tools/worktree_reclaim_manifest.py): a real, tiny git repository with worktrees in each state.  Planning removes nothing;
a checkout is offered only when its commits are held by a branch and nothing is using it."""
import os
import subprocess
import time

import pytest

from tools import worktree_reclaim_manifest as W


def _git(*a, cwd):
    r = subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True)
    assert r.returncode == 0, (a, r.stderr)
    return r.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", "-b", "main", cwd=main)
    _git("config", "user.email", "t@example.invalid", cwd=main)
    _git("config", "user.name", "t", cwd=main)
    (main / "a.txt").write_text("a\n", "utf-8")
    _git("add", ".", cwd=main)
    _git("commit", "-q", "-m", "base", cwd=main)

    def wt(name, *, commit=True, detach=False):
        p = tmp_path / name
        _git("worktree", "add", "-q", "-b", "w-" + name, str(p), cwd=main)
        if commit:
            (p / (name + ".txt")).write_text("x\n", "utf-8")
            _git("add", ".", cwd=p)
            _git("commit", "-q", "-m", "work in " + name, cwd=p)
        if detach:
            _git("checkout", "-q", "--detach", cwd=p)
            (p / "more.txt").write_text("y\n", "utf-8")
            _git("add", ".", cwd=p)
            _git("commit", "-q", "-m", "detached work", cwd=p)
        return p
    return main, wt


def _classes(rec, tmp):
    return {os.path.basename(r["path"]): r["class"] for r in rec["worktrees"]}


def test_a_finished_checkout_is_offered_only_when_a_branch_holds_its_commits_and_nothing_uses_it(repo, tmp_path):
    main, wt = repo
    done = wt("done")
    wt("clean", commit=False)
    wt("detached", detach=True)
    dirty = wt("dirty")
    (dirty / "scratch.txt").write_text("uncommitted\n", "utf-8")
    locked = wt("locked")
    _git("worktree", "lock", "--reason", "agent running", str(locked), cwd=main)
    busy = wt("busy")
    builds = wt("withbuilds")
    (builds / "builds").mkdir()
    (builds / "builds" / "out.bin").write_bytes(b"x")
    later = time.time() + 48 * 3600
    rec = W.survey(main, ["main"], [main], min_age_hours=24.0, command_lines="node " + str(busy).lower() + "\\server.js", now=later)
    c = _classes(rec, tmp_path)
    assert c["done"] == "BRANCH_PRESERVED" and c["clean"] == "DISPOSABLE" and c["detached"] == "UNIQUE_COMMITS" and c["dirty"] == "DIRTY"
    assert c["locked"] == "LOCKED" and c["busy"] == "IN_USE" and c["withbuilds"] == "HAS_BUILDS" and c["main"] == "ACTIVE"
    offered = [os.path.basename(r["path"]) for r in rec["branch_preserved_candidates"]]
    assert offered == ["done"] and rec["branch_preserved_candidates"][0]["recover"].endswith("w-done")
    assert {os.path.basename(r["path"]) for r in rec["never_listed"]} == {"locked", "busy"}
    assert all((tmp_path / n).is_dir() for n in ("done", "clean", "detached", "dirty", "locked", "busy", "withbuilds"))       # planning removed nothing
    recent = W.survey(main, ["main"], [main], min_age_hours=24.0, command_lines="", now=time.time())
    assert _classes(recent, tmp_path)["done"] == "UNIQUE_COMMITS"                                                             # touched minutes ago: left alone
    unknown = W.survey(main, ["main"], [main], min_age_hours=0.0, command_lines="unknown", now=later)
    assert _classes(unknown, tmp_path)["done"] == "IN_USE" and unknown["branch_preserved_candidates"] == []                  # an unreadable process list offers nothing


def test_removing_a_branch_preserved_checkout_keeps_every_commit_and_it_can_be_brought_back(repo, tmp_path):
    main, wt = repo
    done = wt("done")
    head = _git("rev-parse", "HEAD", cwd=done)
    _git("worktree", "remove", str(done), cwd=main)                                # what the person-run script does (no --force)
    assert not done.exists() and _git("rev-parse", "w-done", cwd=main) == head    # the branch still holds the work
    _git("worktree", "add", "-q", str(done), "w-done", cwd=main)                   # the recorded recovery command
    assert (done / "done.txt").read_text("utf-8") == "x\n" and _git("rev-parse", "HEAD", cwd=done) == head
