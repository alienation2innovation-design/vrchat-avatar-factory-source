"""Runtime `builds/` state resolves beneath the CANONICAL checkout from any worktree.

Project rule ("Runtime builds checkout ownership"): a production worktree may
author tracked code and evidence, but its launchers must resolve candidate
output, job state, preview ledgers and review queues beneath the canonical
builds root; they must not create a second worktree-local runtime tree that
splits live state.

Negative fixture (record_not_live family): before `builds_root` existed the
relay-producer-integration worktree held 7 GB of its own `builds/` -- the
whole lord-z finish mission, 266 preview-ledger rows and the z4a chain
evidence -- that `preview-status`, `mission status` and `finish-status` run
from the main checkout could not see.
"""
import subprocess

import pytest

from factory.supervisor import lease


def _git(*args, cwd):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True)


@pytest.fixture
def linked_worktree(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _git("init", "-q", cwd=main)
    _git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "root", cwd=main)
    wt = tmp_path / "worktrees" / "lane"
    _git("worktree", "add", "-q", str(wt), cwd=main)
    return main.resolve(), wt.resolve()


def test_a_worktree_resolves_its_builds_tree_beneath_the_canonical_root(linked_worktree):
    main, wt = linked_worktree
    assert lease.builds_root(wt) == main / "builds"
    assert lease.builds_root(main) == main / "builds"


def test_outside_git_the_builds_tree_stays_under_the_given_root(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    assert lease.builds_root(bare) == bare.resolve() / "builds"


def test_preview_ledger_and_mission_state_never_split_by_worktree(linked_worktree):
    from factory.avatar import livepreview
    from tools.af import mission

    main, wt = linked_worktree
    assert livepreview._ledger(wt, "lord-z") == main / "builds" / "_preview" / "lord-z" / "ledger.jsonl"
    assert mission.mdir(wt, "lord-z") == main / "builds" / "_missions" / "lord-z"
    assert livepreview._ledger(wt, "lord-z") == livepreview._ledger(main, "lord-z")
