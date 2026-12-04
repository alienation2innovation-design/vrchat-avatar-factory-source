"""The egress guard: who may reach a paid API, proved by construction.

Every test here injects the machine rather than describing it, because
the situations under test — running inside a worktree, running inside
an assistant session — are the situations this suite itself runs in.
"""

from __future__ import annotations

import socket

import pytest

from factory.generation.netguard import (
    EgressRefused,
    assert_egress_allowed,
    egress_refusals,
    guard_report,
    is_loopback,
)

CLEAN_ENV: dict[str, str] = {}
MAIN_REPO = r"C:\Projects\vrchat-avatar-factory\factory\generation\netguard.py"
WORKTREE = (r"C:\Projects\vrchat-avatar-factory\worktrees\afgen-c1-transport"
            r"\factory\generation\netguard.py")
NO_PYTEST: dict[str, object] = {}
REPO = "C:/Projects/vrchat-avatar-factory"


def refusals(host, **kwargs):
    kwargs.setdefault("module_file", MAIN_REPO)
    kwargs.setdefault("env", CLEAN_ENV)
    kwargs.setdefault("modules", NO_PYTEST)
    # The real cwd/argv0 of THIS suite are a worktree in a lane run and
    # the main repo at integration, which would make these tests report
    # different numbers of refusals in the two places. Inject neutral
    # values so each test perturbs exactly the signal it is about.
    kwargs.setdefault("cwd", REPO)
    kwargs.setdefault("argv0", "")
    return egress_refusals(host, **kwargs)


# -- loopback is always allowed ---------------------------------------


@pytest.mark.parametrize("host", [
    "127.0.0.1", "127.0.0.1:8931", "localhost", "localhost:1234",
    "LOCALHOST", "::1", "[::1]:8080", "127.55.0.9"])
def test_loopback_is_exempt_from_everything(host):
    assert is_loopback(host)
    # even from a worktree, inside pytest, inside a session
    assert egress_refusals(host, module_file=WORKTREE,
                           env={"CLAUDECODE": "1"},
                           modules={"pytest": object()}) == []


@pytest.mark.parametrize("host", [
    "api.example.com", "1.2.3.4", "127.example.com", "notlocalhost",
    "", "   "])
def test_an_unrecognised_host_is_treated_as_remote(host):
    assert not is_loopback(host)


# -- the three refusals ------------------------------------------------


def test_a_worktree_may_never_make_a_live_call():
    problems = refusals("api.example.com", module_file=WORKTREE)
    assert any("worker lane" in p for p in problems)


# -- lane F's measured defeat, and the repair -------------------------
#
# Lane F found the single-signal check being defeated in the field: this
# machine's PYTHONPATH lists the main repo AND each worktree, so the
# idiom `if root not in sys.path: sys.path.insert(0, root)` inserts
# nothing, `import factory` resolves to the MAIN repo, and the guard
# answered a question about the wrong file. Under pytest the worktree
# copy won on cwd, so the tests stayed green while scripts ran
# unguarded. These tests pin the three independent signals.


def test_cwd_alone_refuses_when_the_import_resolved_to_the_main_repo():
    """THE lane F case: module says main repo, process is in a worktree."""
    problems = refusals("api.example.com", module_file=MAIN_REPO,
                        cwd=r"C:\Projects\vrchat-avatar-factory\worktrees\afgen-c1-vault",
                        argv0="")
    assert any("worker lane" in p for p in problems), (
        "a worker whose imports resolved to the main repo must still be "
        "refused - its working directory betrays it")
    assert any("cwd" in p for p in problems)


def test_argv0_alone_refuses():
    problems = refusals("api.example.com", module_file=MAIN_REPO,
                        cwd=r"C:\Projects\vrchat-avatar-factory",
                        argv0=WORKTREE)
    assert any("worker lane" in p for p in problems)
    assert any("argv0" in p for p in problems)


def test_the_main_repo_on_every_signal_is_not_a_worker():
    assert refusals("api.example.com", allowed_hosts=("api.example.com",),
                    module_file=MAIN_REPO,
                    cwd=r"C:\Projects\vrchat-avatar-factory",
                    argv0=r"C:\Projects\vrchat-avatar-factory\af-meshy.cmd") == []


def test_every_signal_is_named_so_a_lost_one_is_visible():
    from factory.generation.netguard import worktree_signals
    assert worktree_signals(WORKTREE, cwd=WORKTREE, argv0=WORKTREE) == \
        ("module", "cwd", "argv0")
    assert worktree_signals(MAIN_REPO, cwd=MAIN_REPO, argv0=MAIN_REPO) == ()


def test_an_unresolvable_path_counts_as_inside_a_worktree():
    """The failure direction must be towards refusing."""
    from factory.generation.netguard import _under_worktrees
    assert _under_worktrees(object()) is True
    assert _under_worktrees(None) is False


def test_a_test_session_may_never_make_a_live_call():
    problems = refusals("api.example.com", modules={"pytest": object()})
    assert any("test session" in p for p in problems)
    problems = refusals("api.example.com",
                        env={"PYTEST_CURRENT_TEST": "x"})
    assert any("test session" in p for p in problems)


@pytest.mark.parametrize("marker", [
    "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT", "CLAUDE_CODE_SSE_PORT",
    "GARY_OS_DEV_SESSION"])
def test_an_assistant_session_may_never_spend_credits(marker):
    problems = refusals("api.example.com", env={marker: "1"})
    assert any("assistant session" in p for p in problems)


def test_an_empty_session_marker_is_an_ordinary_shell():
    assert refusals("api.example.com", env={"CLAUDECODE": ""}) == []


def test_a_host_outside_the_declared_allow_list_is_refused():
    problems = refusals("evil.example.com",
                        allowed_hosts=("api.example.com",))
    assert any("allow-list" in p for p in problems)


def test_the_declared_host_from_an_ordinary_shell_is_allowed():
    assert refusals("api.example.com",
                    allowed_hosts=("api.example.com",)) == []


def test_every_reason_is_reported_at_once():
    problems = refusals("evil.example.com", allowed_hosts=("api.example.com",),
                        module_file=WORKTREE, env={"CLAUDECODE": "1"},
                        modules={"pytest": object()})
    assert len(problems) == 4, problems


def test_an_unaddressed_request_is_refused():
    assert refusals("") != []
    assert refusals(None) != []


def test_assert_raises_with_all_reasons():
    with pytest.raises(EgressRefused) as excinfo:
        assert_egress_allowed("api.example.com", module_file=WORKTREE,
                              env={"CLAUDECODE": "1"})
    assert len(excinfo.value.reasons) >= 2


def test_assert_is_silent_when_allowed():
    assert_egress_allowed("127.0.0.1:9999")


# -- the evidence artifact --------------------------------------------


def test_guard_report_records_this_very_session_as_blocked():
    report = guard_report("api.example.com")
    assert report["allowed"] is False
    assert report["under_pytest"] is True
    assert report["approves"] == "NOTHING."


# -- the second lock: the conftest socket guard ------------------------


def test_the_suite_itself_cannot_open_an_outbound_socket():
    with pytest.raises(Exception) as excinfo:
        socket.create_connection(("example.com", 80), timeout=0.1)
    assert "blocked" in str(excinfo.value).lower()


def test_the_socket_guard_still_permits_loopback():
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    try:
        client = socket.create_connection(server.getsockname(), timeout=2)
        client.close()
    finally:
        server.close()
