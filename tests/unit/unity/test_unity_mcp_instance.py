"""The clone-bound instance selector. One instance or a refusal.

NO CALLER CHOOSES. Every test drives the selector through a SEALED
operation state, and the OS facts -- who owns the listening port, when
that PID was created -- are injected, because a machine with the right
Unity open at the right PID is not a fixture anyone can arrange on
demand. What is proved is that the FACTORY refuses to route anywhere
but the clone's own live Editor.

The status files here are the real upstream shape, copied from the
one pilot 2 left behind in ~/.unity-mcp.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from factory.unity.mcp import facade as F
from factory.unity.mcp import instance as I
from factory.unity.mcp.clone import CloneIdentity
from factory.unity.mcp.policy import PINNED_COMMIT, UnityMcpRefused
from factory.unity.mcp.session import SessionIdentity

PID, CREATED = 40001, "20260919141700.123456+000"


def _identity(**over) -> CloneIdentity:
    values = {"operation_id": "op-pilot-003", "candidate_id": "lord-zyvrax",
              "candidate_sha256": "c" * 64, "unity_version": "2022.3.22f1",
              "sdk_version": "3.10.4", "unity_mcp_commit": PINNED_COMMIT,
              "manifest_sha256": "d" * 64, "lockfile_sha256": "e" * 64}
    values.update(over)
    return CloneIdentity(**values)


def _session(clone: Path, **over) -> SessionIdentity:
    return SessionIdentity(identity=_identity(**over), clone_root=str(clone),
                           started_utc="2026-09-19T14:17:00Z", pid=777)


def _state(tmp_path, *, clone=None, authoritative=None, pid=PID,
           created=CREATED, session=None) -> I.OperationState:
    clone = clone or (tmp_path / "work" / "clone")
    authoritative = authoritative or (tmp_path / "Authoritative")
    clone.mkdir(parents=True, exist_ok=True)
    authoritative.mkdir(parents=True, exist_ok=True)
    session = session or _session(clone)
    return I.seal_operation_state(
        tmp_path / "ev" / f"state-{os.urandom(3).hex()}.json",
        session=session, authoritative_root=authoritative,
        launched_unity_pid=pid, launched_unity_create_time=created)


def _status(directory: Path, project_root: Path, *, name="clone", port=6400,
            mtime=None, forge_hash=None, data_path=None) -> Path:
    """A status file exactly as the upstream Unity writes one."""
    directory.mkdir(parents=True, exist_ok=True)
    data_path = data_path or (project_root.as_posix() + "/Assets")
    digest = forge_hash or hashlib.sha1(data_path.encode()).hexdigest()[:8]
    path = directory / f"unity-mcp-status-{digest}.json"
    path.write_text(json.dumps({
        "unity_port": port, "reloading": False, "reason": "ready", "seq": 1,
        "project_path": data_path, "project_name": name,
        "unity_version": "2022.3.22f1",
        "last_heartbeat": "2026-09-19T18:18:40.9176014Z",
        "project_scoped_tools": False}), encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _os(port_owner: dict, create_times: dict):
    """Injected OS facts: {port: pid}, {pid: creation}."""
    return {"owner_of_port": lambda p: port_owner.get(p),
            "create_time_of": lambda pid: create_times.get(pid)}


# ------------------------------------------------------------ positive

def test_the_clone_s_own_live_editor_is_selected(tmp_path):
    """The control. One live Editor on the clone, ours, alone."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root))
    chosen = I.select_clone_instance(
        state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    assert chosen["instance_id"].startswith("clone@")
    assert chosen["selection"].owning_pid == PID
    assert chosen["routing_only"] is True
    assert "SESSION ROUTING ONLY" in chosen["selection"].what_this_is


def test_the_instance_id_matches_the_upstream_hash_exactly(tmp_path):
    state = _state(tmp_path)
    data_path = Path(state.clone_root).as_posix() + "/Assets"
    expected = "clone@" + hashlib.sha1(data_path.encode()).hexdigest()[:8]
    status = tmp_path / "status"
    _status(status, Path(state.clone_root))
    chosen = I.select_clone_instance(
        state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    assert chosen["instance_id"] == expected


# ----------------------------------------- nothing the caller supplies

def test_the_selector_takes_no_instance_path_pid_or_selector():
    import inspect

    params = inspect.signature(I.select_clone_instance).parameters
    for banned in ("instance", "instance_id", "project_path", "pid",
                   "selector", "port", "name", "hash"):
        assert banned not in params, banned
    assert list(params)[0] == "state"


def test_the_facade_has_no_set_active_instance_method():
    assert not hasattr(F.UnityMcpFacade, "set_active_instance")
    assert "route_to_clone_instance" in F.typed_capabilities()


def test_route_to_clone_instance_takes_no_instance_argument():
    import inspect

    params = list(inspect.signature(
        F.UnityMcpFacade.route_to_clone_instance).parameters)
    assert params == ["self", "token", "operation_state_path"]


# --------------------------------------------------------- refusals

def test_zero_matches_refuses(tmp_path):
    state = _state(tmp_path)
    with pytest.raises(UnityMcpRefused, match="zero matches"):
        I.select_clone_instance(state, status_dir=tmp_path / "empty",
                                **_os({}, {}))


def test_the_authoritative_project_is_never_selectable(tmp_path):
    """Even when it is the ONLY thing advertising, live, and ours."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.authoritative_root), name="lord-zyvrax-avatar")
    with pytest.raises(UnityMcpRefused, match="AUTHORITATIVE"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


def test_a_sealed_state_naming_the_authoritative_as_clone_refuses(tmp_path):
    shared = tmp_path / "Authoritative"
    shared.mkdir(parents=True, exist_ok=True)
    state = _state(tmp_path, clone=shared, authoritative=shared)
    with pytest.raises(UnityMcpRefused, match="operation itself is wrong"):
        I.select_clone_instance(state, status_dir=tmp_path / "status",
                                **_os({}, {}))


def test_a_path_prefix_match_is_not_the_clone(tmp_path):
    """`clone-evil` is not `clone`. Equality, never startswith."""
    state = _state(tmp_path)
    evil = Path(state.clone_root + "-evil")
    evil.mkdir()
    status = tmp_path / "status"
    _status(status, evil, name="clone-evil")
    with pytest.raises(UnityMcpRefused, match="zero matches"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


def test_a_case_trick_on_the_authoritative_root_is_still_authoritative(
        tmp_path):
    """NTFS is case-insensitive. `AUTHORITATIVE` is `Authoritative`."""
    state = _state(tmp_path)
    tricked = Path(str(state.authoritative_root).upper())
    status = tmp_path / "status"
    _status(status, tricked, name="tricked")
    with pytest.raises(UnityMcpRefused, match="AUTHORITATIVE"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


def test_a_case_trick_on_the_clone_root_still_matches_the_clone(tmp_path):
    """The mirror: a differently-cased clone path is the clone."""
    state = _state(tmp_path)
    tricked = Path(str(state.clone_root).upper())
    status = tmp_path / "status"
    _status(status, tricked)
    chosen = I.select_clone_instance(
        state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    assert chosen["selection"].clone_root_real == I._real(state.clone_root)


def test_a_different_pid_on_the_clone_refuses(tmp_path):
    """Right project, wrong process: not ours."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root))
    with pytest.raises(UnityMcpRefused, match="not ours"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: 99999}, {99999: CREATED}))


def test_a_reused_pid_refuses(tmp_path):
    """Same number, different creation time: a different process."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root))
    with pytest.raises(UnityMcpRefused, match="reused PID"):
        I.select_clone_instance(
            state, status_dir=status,
            **_os({6400: PID}, {PID: "20260919999999.000000+000"}))


def test_a_dead_pid_refuses(tmp_path):
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root))
    with pytest.raises(UnityMcpRefused, match="reused PID"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {}))


def test_a_forged_hash_on_our_clone_is_refused_not_reaped(tmp_path):
    """A file on our clone whose name lies about its hash is a forgery,
    and a forgery is refused even when it would otherwise be reaped."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root), port=6400)
    _status(status, Path(state.clone_root), port=6401,
            mtime=1_700_000_000, forge_hash="deadbeef",
            data_path=Path(state.clone_root).as_posix() + "/Assets")
    with pytest.raises(UnityMcpRefused, match="file and its claim disagree"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


def test_a_stale_file_that_is_not_ours_is_left_alone(tmp_path):
    state = _state(tmp_path)
    status = tmp_path / "status"
    other = tmp_path / "SomebodyElse"
    other.mkdir()
    left = _status(status, other, name="other", port=6500,
                   mtime=1_700_000_000)
    _status(status, Path(state.clone_root))
    chosen = I.select_clone_instance(
        state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    assert chosen["stale_left_not_ours"] == [left.name]
    assert left.is_file(), "a stale file that is not ours is not touched"


def test_another_live_instance_refuses_because_of_the_server_fallback(
        tmp_path):
    """The upstream returns 'the most recent regardless of hash'."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    other = tmp_path / "SomebodyElse"
    other.mkdir()
    _status(status, other, name="other", port=6500)
    _status(status, Path(state.clone_root))
    with pytest.raises(UnityMcpRefused, match="most recent status file"):
        I.select_clone_instance(
            state, status_dir=status,
            **_os({6400: PID, 6500: 4242}, {PID: CREATED, 4242: "x"}))


def test_the_clone_s_file_must_be_the_newest(tmp_path):
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root), mtime=1_700_000_000)
    other = tmp_path / "SomebodyElse"
    other.mkdir()
    _status(status, other, name="other", port=6500)     # newer, dead
    with pytest.raises(UnityMcpRefused, match="not the newest"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


def test_ambiguous_clones_refuse(tmp_path):
    """Two live files both claiming the clone: pick neither."""
    state = _state(tmp_path)
    status = tmp_path / "status"
    root = Path(state.clone_root)
    _status(status, root, port=6400)
    # a second file with a different dataPath spelling that resolves to
    # the same real root -- e.g. a trailing slash variant
    _status(status, root, port=6402,
            data_path=root.as_posix() + "//Assets")
    with pytest.raises(UnityMcpRefused, match="instances match the clone"):
        I.select_clone_instance(
            state, status_dir=status,
            **_os({6400: PID, 6402: PID}, {PID: CREATED}))


@pytest.mark.parametrize("bad", [
    '{"unity_port": 6400}',                                 # no path
    '{"project_path": "x", "project_name": "n", "unity_port": "6400"}',
    'not json at all',
    '{"project_path": 5, "project_name": "n", "unity_port": 6400}',
])
def test_forged_or_malformed_metadata_refuses(tmp_path, bad):
    state = _state(tmp_path)
    status = tmp_path / "status"
    status.mkdir()
    (status / "unity-mcp-status-abcdef01.json").write_text(bad,
                                                            encoding="utf-8")
    with pytest.raises(UnityMcpRefused):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


def test_a_file_whose_name_disagrees_with_its_claim_refuses(tmp_path):
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root), forge_hash="00000000")
    with pytest.raises(UnityMcpRefused, match="file and its claim disagree"):
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))


@pytest.mark.skipif(os.name != "nt", reason="junctions are a Windows thing")
def test_a_junction_to_the_authoritative_project_is_refused(tmp_path):
    """Textually the clone; really the authoritative project."""
    state = _state(tmp_path)
    link = Path(state.clone_root) / "Escape"
    made = subprocess.run(["cmd", "/c", "mklink", "/J", str(link),
                           state.authoritative_root],
                          capture_output=True, text=True)
    if made.returncode != 0:                            # pragma: no cover
        pytest.skip(made.stderr.strip())
    status = tmp_path / "status"
    _status(status, link, name="escape")
    with pytest.raises(UnityMcpRefused) as caught:
        I.select_clone_instance(
            state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    text = " ".join(caught.value.refusals)
    assert "junction" in text or "AUTHORITATIVE" in text


# --------------------------------------------- sealed state discipline

def test_the_operation_state_is_sealed_once(tmp_path):
    clone = tmp_path / "clone"
    clone.mkdir()
    path = tmp_path / "ev" / "state.json"
    I.seal_operation_state(path, session=_session(clone),
                           authoritative_root=tmp_path / "A",
                           launched_unity_pid=PID,
                           launched_unity_create_time=CREATED)
    with pytest.raises(FileExistsError):
        I.seal_operation_state(path, session=_session(clone),
                               authoritative_root=tmp_path / "A",
                               launched_unity_pid=PID,
                               launched_unity_create_time=CREATED)


def test_a_state_from_another_session_refuses_routing(tmp_path):
    clone = tmp_path / "clone"
    clone.mkdir()
    mine = _session(clone)
    theirs = _session(clone, operation_id="op-somebody-else")
    path = tmp_path / "ev" / "state.json"
    I.seal_operation_state(path, session=theirs,
                           authoritative_root=tmp_path / "A",
                           launched_unity_pid=PID,
                           launched_unity_create_time=CREATED)
    made = F.UnityMcpFacade(session=mine, transport=lambda **kw: {
        "structuredContent": {"success": True}})
    with pytest.raises(UnityMcpRefused, match="different session token"):
        made.route_to_clone_instance(mine.token, path)


def test_selection_is_recorded_as_routing_never_evidence(tmp_path):
    state = _state(tmp_path)
    status = tmp_path / "status"
    _status(status, Path(state.clone_root))
    chosen = I.select_clone_instance(
        state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    text = chosen["selection"].what_this_is
    assert "not project evidence" in text
    assert "not visual approval" in text


def test_our_own_stale_session_file_is_reaped_and_recorded(tmp_path):
    """THE STALE SESSION CASE, as it actually exists on this machine.

    Pilot 2 left ~/.unity-mcp/unity-mcp-status-1e39399a.json behind:
    the Editor is gone and the file still says `reason: ready`. Its
    path is inside this operation's clone root and its port is dead,
    which is the proof it is ours. It is reaped, and the reap is
    recorded rather than silent.
    """
    state = _state(tmp_path)
    status = tmp_path / "status"
    stale = _status(status, Path(state.clone_root), port=6401,
                    mtime=1_700_000_000,
                    data_path=Path(state.clone_root).as_posix() + "//Assets")
    live = _status(status, Path(state.clone_root), port=6400)
    chosen = I.select_clone_instance(
        state, status_dir=status, **_os({6400: PID}, {PID: CREATED}))
    assert chosen["stale_reaped_ours"] == [stale.name]
    assert not stale.exists()
    assert live.exists()
    assert chosen["instance_id"].startswith("clone@")
