"""Which copy of the guard answered?

FOUND BY THIS LANE, and the reason these tests exist as their own file.

``netguard``'s first refusal — *code running from an agent worktree may
never make a live provider call* — is computed from the resolved
location of the ``netguard`` module that answers:

    def _in_worktree(module_file):
        return "worktrees" in Path(module_file).resolve().parts

The protocol calls that unforgeable because a worker cannot change where
its own code lives. True — but it says nothing about WHOSE code
answered. This machine's ``PYTHONPATH`` lists both the main repo and the
worktree, main repo first. A lane that runs a script by path and
bootstraps its own root with the obvious

    if root not in sys.path: sys.path.insert(0, root)

finds the condition already satisfied, inserts nothing, and imports
``factory`` from the MAIN REPO. The main repo is not in a worktree, so
the refusal does not fire and ``guard_report`` says ``in_worktree:
false`` — a true statement about the wrong file.

Measured on this machine, in this lane, before the fix: one refusal
instead of two. Nothing was ever at risk of a live call here, because
the assistant-session refusal still fired — but that is the third lock,
and the first is the one the protocol calls unforgeable.

So: assert the imported module is this worktree's copy, and assert the
guard's verdict agrees with what the lane knows about itself.
"""

from __future__ import annotations

from pathlib import Path

from factory.generation import netguard
from tools.af import chaos


def test_the_netguard_that_answers_is_this_worktrees_copy():
    """The protocol's rule -- 'check ``factory.__file__`` before you
    trust a test result' -- as an assertion rather than as advice."""
    imported = Path(netguard.__file__).resolve()
    expected = (chaos.REPO_ROOT / "factory" / "generation"
                / "netguard.py").resolve()
    assert imported == expected, (
        f"imported netguard is {imported}, this lane's is {expected}: the "
        f"suite is grading somebody else's code")


def test_the_factory_package_that_answers_is_this_worktrees_copy():
    import factory

    assert Path(factory.__file__).resolve().parent == \
        (chaos.REPO_ROOT / "factory").resolve()


def test_the_guards_verdict_agrees_with_where_this_code_actually_is():
    """The durable claim, in a worktree or in the main repo.

    The lane originally asserted `in_worktree is True` because it WAS in
    a worktree. After integration the same code lives in the main repo,
    so the assertion that survives is AGREEMENT: whatever the guard says
    about this location must match what this module can see for itself.
    A disagreement is the exact defect this file was written to catch --
    a true statement about the wrong file.
    """
    evidence = chaos._egress_evidence("api.example-provider.invalid")
    assert evidence["netguard_is_this_worktrees_copy"] is True
    assert evidence["in_worktree_agrees_with_this_lane"] is True
    assert evidence["in_worktree"] == \
        evidence["chaos_thinks_it_is_in_a_worktree"]


def test_the_worker_lane_refusal_actually_fires_for_a_worker():
    """Not merely 'the call was refused' -- WHICH refusal fired.

    Injected rather than observed, so it means the same thing wherever
    the suite runs. This is the lock the protocol calls unforgeable, and
    the lane measured it being silently defeated by PYTHONPATH import
    order; it now answers from three independent signals.
    """
    worker = (chaos.REPO_ROOT / "worktrees" / "afgen-c1-chaos"
              / "factory" / "generation" / "netguard.py")
    reasons = netguard.egress_refusals("api.example-provider.invalid",
                                       module_file=str(worker))
    joined = " ".join(reasons)
    assert "worker lane" in joined
    assert "assistant session" in joined
    assert "test session" in joined


def test_each_worktree_signal_refuses_on_its_own():
    """The repair, pinned: module, cwd and argv0 fail independently.

    The measured defeat was that ONE of these answered about the wrong
    file and the refusal vanished. Any one of them is now enough.
    """
    worker = r"C:\Projects\vrchat-avatar-factory\worktrees\lane\x.py"
    clean = r"C:\Projects\vrchat-avatar-factory\factory\x.py"
    for kwargs in ({"module_file": worker, "cwd": clean, "argv0": clean},
                   {"module_file": clean, "cwd": worker, "argv0": clean},
                   {"module_file": clean, "cwd": clean, "argv0": worker}):
        reasons = netguard.egress_refusals("api.example-provider.invalid",
                                           env={}, modules={}, **kwargs)
        assert any("worker lane" in r for r in reasons), kwargs
    # and none of them, from an ordinary shell, is not a worker
    assert netguard.egress_refusals(
        "api.example-provider.invalid", env={}, modules={},
        module_file=clean, cwd=clean, argv0=clean) == []


def test_the_evidence_names_the_module_it_measured():
    """A guard report that does not say which file answered cannot be
    audited. This is the workaround this lane applies in its own code;
    the underlying gap belongs to the Lead."""
    evidence = chaos._egress_evidence("127.0.0.1")
    assert evidence["netguard_module_file"].endswith("netguard.py")
    assert evidence["chaos_repo_root"] == str(chaos.REPO_ROOT)
    assert evidence["sys_path_head"]


def test_the_main_repo_copy_reports_not_in_a_worktree():
    """The finding, reproduced without importing the other copy.

    The MODULE signal is purely a function of the path it is handed --
    which is exactly why it could answer truthfully about the wrong
    file. The repair does not change that; it stops that one answer
    being the whole verdict.
    """
    main_repo = r"C:\Projects\vrchat-avatar-factory\factory\generation\netguard.py"
    worktree = (r"C:\Projects\vrchat-avatar-factory\worktrees\lane"
                r"\factory\generation\netguard.py")
    assert netguard.worktree_signals(main_repo, cwd=main_repo,
                                     argv0=main_repo) == ()
    assert "module" in netguard.worktree_signals(worktree, cwd=main_repo,
                                                 argv0=main_repo)


def test_loopback_is_permitted_from_every_copy():
    """Whatever else is true, the mock server this lane runs against
    stays reachable. A guard that broke these tests would be switched
    off within the hour."""
    assert netguard.egress_refusals("127.0.0.1") == []
    assert netguard.guard_report("127.0.0.1")["allowed"] is True
