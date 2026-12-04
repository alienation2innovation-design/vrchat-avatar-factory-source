"""The transaction crosses a process boundary, so the owner must too.

The 73 sanctioned writers do not run in this process. They run inside
`blender --background --python <script>`, and the open-mutate-save cycle
is bounded by that subprocess. Converting the scripts to take their own
lease would have protected the middle of the transaction and left both
ends open -- Blender loads the .blend before the script's first line and
flushes after its last, and a second Blender launched in that window
collides with the first while every in-script lease reports success.
"""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from factory.supervisor import lease as L

REPO = Path(__file__).resolve().parents[3]


def test_a_launcher_that_forgot_the_lease_cannot_stamp_the_token():
    """Worse than no token: it looks like proof."""
    with pytest.raises(L.LeaseError, match="only thing alive"):
        L.transaction_env()


def test_the_token_names_the_holder_not_the_depth(tmp_path):
    with L.WriterLease(tmp_path, holder="lb_rig"):
        token = L.transaction_env()[L.TRANSACTION_ENV]
    assert token.startswith("lb_rig:")
    assert token != "1", "the token carried the reentrancy depth"


def test_two_acquisitions_get_different_tokens(tmp_path):
    with L.WriterLease(tmp_path, holder="lb_rig"):
        first = L.transaction_env()[L.TRANSACTION_ENV]
    with L.WriterLease(tmp_path, holder="lb_rig"):
        second = L.transaction_env()[L.TRANSACTION_ENV]
    assert first != second, \
        "a stale token from an earlier run would pass as this transaction"


def test_a_nested_helper_reports_the_outer_transaction(tmp_path):
    with L.WriterLease(tmp_path, holder="entrypoint"):
        outer = L.transaction_env()[L.TRANSACTION_ENV]
        with L.WriterLease(tmp_path, holder="helper"):
            assert L.transaction_env()[L.TRANSACTION_ENV] == outer


# the in-Blender side --------------------------------------------------

def test_a_script_run_by_hand_fails_closed(monkeypatch):
    """`blender -b --python foo.py` typed at a prompt has no owner, and
    that is exactly the case that has been corrupting files."""
    monkeypatch.delenv(L.TRANSACTION_ENV, raising=False)
    with pytest.raises(L.LeaseError, match="not launched inside a"):
        L.assert_inherited_transaction("c24_arm_elbow_form")


def test_a_script_launched_inside_a_transaction_proceeds(monkeypatch):
    monkeypatch.setenv(L.TRANSACTION_ENV, "lb_rig:abc123")
    assert L.assert_inherited_transaction() == "lb_rig:abc123"


def test_an_empty_token_is_not_an_owner(monkeypatch):
    monkeypatch.setenv(L.TRANSACTION_ENV, "")
    with pytest.raises(L.LeaseError):
        L.assert_inherited_transaction()


# end to end, across a real process -----------------------------------

def test_the_token_actually_reaches_a_child_process(tmp_path):
    probe = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO).replace(chr(92), '/')!r})
        from factory.supervisor.lease import assert_inherited_transaction
        print(assert_inherited_transaction("probe"))
    """)
    with L.WriterLease(tmp_path, holder="lb_rig"):
        env = L.transaction_env()
        done = subprocess.run([sys.executable, "-c", probe], env=env,
                              capture_output=True, text=True, timeout=90)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().startswith("lb_rig:")


def test_a_child_spawned_without_the_env_refuses(tmp_path):
    """The control. Without it the test above proves only that a
    subprocess can print a string."""
    probe = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(REPO).replace(chr(92), '/')!r})
        from factory.supervisor.lease import (assert_inherited_transaction,
                                              LeaseError)
        try:
            assert_inherited_transaction("probe")
        except LeaseError:
            print("REFUSED"); sys.exit(0)
        print("PROCEEDED"); sys.exit(1)
    """)
    clean = {k: v for k, v in os.environ.items()
             if k != L.TRANSACTION_ENV}
    with L.WriterLease(tmp_path, holder="lb_rig"):
        done = subprocess.run([sys.executable, "-c", probe], env=clean,
                              capture_output=True, text=True, timeout=90)
    assert done.stdout.strip() == "REFUSED", done.stdout + done.stderr


# a lease under a worktree excludes nobody -----------------------------

def test_a_worktree_lane_shares_the_canonical_lease(tmp_path):
    """MEASURED FAILING before `canonical_root` existed: lane A held
    the canonical lease and lane B took a second one under
    `.worktrees/...` and proceeded. Two Blender writers at once, in the
    exact multi-lane case capacity-1 exists for.

    A REAL worktree, not a hand-made .git file -- the first version of
    this test faked one, git rejected it, and the test was then only
    checking the fake.
    """
    def git(*args, cwd):
        done = subprocess.run(["git", *args], cwd=str(cwd),
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return done

    canonical = tmp_path / "repo"
    canonical.mkdir()
    git("init", "-q", cwd=canonical)
    git("-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-q", "--allow-empty", "-m", "root", cwd=canonical)
    worktree = tmp_path / "lane-b"
    git("worktree", "add", "-q", "-b", "lane-b", str(worktree),
        cwd=canonical)
    assert (worktree / ".git").is_file(),         "not a linked worktree; the fixture proves nothing"

    assert L.WriterLease(canonical).path == L.WriterLease(worktree).path,         "the worktree got its own lease file and would exclude nobody"


def test_the_real_worktrees_here_resolve_to_one_lease():
    import subprocess as sp
    listing = sp.run(["git", "worktree", "list", "--porcelain"],
                     cwd=REPO, capture_output=True, text=True)
    roots = [ln.split(" ", 1)[1] for ln in listing.stdout.splitlines()
             if ln.startswith("worktree ")]
    if len(roots) < 2:
        pytest.skip("no linked worktrees in this checkout")
    leases = {L.WriterLease(r).path for r in roots[:8]}
    assert len(leases) == 1, \
        f"{len(leases)} distinct lease files across worktrees: {leases}"


def test_a_non_git_directory_still_gets_a_lease(tmp_path):
    """Failing to find a shared root must not become failing to lock."""
    with L.WriterLease(tmp_path) as held:
        assert held.held
