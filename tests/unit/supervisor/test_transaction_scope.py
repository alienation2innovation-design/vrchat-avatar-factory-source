"""One transaction, one owner, and helpers do not steal it.

Gary generalised the protected resource from "a file writer" to an
EXCLUSIVE BLENDER STATE TRANSACTION: any reachable production operation
that mutates Blender scene state, or produces an artifact whose
correctness depends on it -- `bpy.ops.export_scene.fbx` reads the live
scene, so `u0_export.py` is inside the boundary, not beside it.

Two failure modes follow, and both are tested here:

  * a helper that ACQUIRES deadlocks against its own caller, because
    this lease deliberately does not queue;
  * a helper that RELEASES drops the entrypoint's transaction half way
    through -- the exact failure the mechanism exists to prevent,
    caused by the mechanism.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from factory.supervisor import lease as L
from factory.supervisor.lease import LeaseError, WriterLease

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


@pytest.fixture
def repo(tmp_path):
    dag = tmp_path / "agents" / "dag"
    dag.mkdir(parents=True)
    (dag / "af-r14.json").write_text(json.dumps({
        "resource_classes": {"blender": {"capacity": 1}}}),
        encoding="utf-8")
    return tmp_path


@pytest.fixture(autouse=True)
def clean_registry():
    L._HELD.clear()
    yield
    L._HELD.clear()


# ---------------------------------------------------------------------
# 1 - reentrancy: a helper inside its caller's transaction
# ---------------------------------------------------------------------

def test_a_helper_does_not_deadlock_against_its_own_caller(repo):
    with WriterLease(repo, holder="g2_weights") as outer:
        assert outer.held
        with WriterLease(repo, holder="common.save_as") as inner:
            assert inner.held
            assert inner.nested is True
        assert outer.held, "the helper's exit must not end the outer one"


def test_a_nested_handle_releases_nothing(repo):
    outer = WriterLease(repo).acquire()
    inner = WriterLease(repo).acquire()
    inner.release()
    assert L.held_locally() is True, (
        "the helper returning dropped the entrypoint's transaction")
    outer.release()
    assert L.held_locally() is False


def test_depth_is_counted_not_just_flagged(repo):
    outer = WriterLease(repo).acquire()
    mid = WriterLease(repo).acquire()
    inner = WriterLease(repo).acquire()
    assert L._HELD["blender"] == 3
    inner.release()
    mid.release()
    assert L.held_locally() is True
    outer.release()
    assert L.held_locally() is False


def test_the_outer_release_actually_frees_it_for_another_process(repo,
                                                                 tmp_path):
    script = tmp_path / "other.py"
    script.write_text(
        "import sys, json\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from factory.supervisor.lease import WriterLease, LeaseError\n"
        "try:\n"
        "    WriterLease(sys.argv[2]).acquire(); print('{\"got\": true}')\n"
        "except LeaseError:\n"
        "    print('{\"got\": false}')\n", encoding="utf-8")

    def other_process_can_take_it():
        done = subprocess.run([sys.executable, str(script), REPO_ROOT,
                               str(repo)], capture_output=True,
                              text=True, timeout=120)
        return json.loads(done.stdout.strip().splitlines()[-1])["got"]

    outer = WriterLease(repo).acquire()
    inner = WriterLease(repo).acquire()
    inner.release()
    assert other_process_can_take_it() is False, (
        "a nested release freed the lease to another PROCESS -- "
        "reentrancy must never widen exclusivity")
    outer.release()
    assert other_process_can_take_it() is True


# ---------------------------------------------------------------------
# 2 - a helper must assert, not acquire
# ---------------------------------------------------------------------

def test_require_transaction_fails_closed_when_nobody_owns_one():
    with pytest.raises(LeaseError, match="no transaction is open"):
        L.require_transaction()


def test_require_transaction_passes_inside_a_transaction(repo):
    with WriterLease(repo):
        L.require_transaction()


def test_the_error_tells_a_helper_author_what_to_do_instead():
    try:
        L.require_transaction()
    except LeaseError as exc:
        message = str(exc)
    assert "HELPER" in message
    assert "BlendWriter" in message
    assert "ends early" in message or "end early" in message


# ---------------------------------------------------------------------
# 3 - the boundary includes export paths
# ---------------------------------------------------------------------

def test_export_operators_are_inside_the_transaction_boundary():
    """`export_scene.fbx` reads the LIVE scene, so its correctness
    depends on mutable Blender state. u0_export.py produces the FBX that
    becomes the Unity avatar."""
    from factory.supervisor import census
    assert "export_scene." in census.MUTATION_APIS
    writers = census.blend_writers(REPO_ROOT)
    for path in ("blender_scripts/authoring/lb_unity/u0_export.py",
                 "blender_scripts/authoring/lb_quest/q4_export.py",
                 "blender_scripts/authoring/lb_quest/q8_good_export.py"):
        assert writers.get(path) == "direct", (
            f"{path} produces a Blender-derived artefact and must be "
            f"inside the capacity-1 transaction boundary")


def test_open_mainfile_alone_is_not_treated_as_a_mutation():
    """Loading persists nothing. Treating it as a write would flag ~60
    read-only probes and drown the real list."""
    from factory.supervisor import census
    assert not any("open_mainfile" in api
                   for api in census.MUTATION_APIS)
