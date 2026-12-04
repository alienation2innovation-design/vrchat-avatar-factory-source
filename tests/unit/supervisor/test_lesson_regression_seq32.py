"""Lesson seq 32 (event 3373f9e4-2057-567d-b7d7-9689c2007ceb), negative.

Failure mode: the committed dispatcher registered callables that existed
only in UNCOMMITTED work, and the coverage check read the working tree, so
"every registered callable exists" passed while no clean checkout could
import the dispatcher.

`census.delegated_dispatch` lists TRACKED files but reads their DISK bytes.
`census.committed_dispatch` runs the same census over the bytes committed
at a revision. The fixtures below are real git repositories.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

from factory.supervisor import census as C

pytestmark = pytest.mark.record_not_live

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
NESTED = C.DELEGATED_NESTED_DIR

DISPATCHER = '''\
from blender_scripts.authoring.lord_z import t4_manual  # noqa: E402

REGISTRY = {
    ("bead-ruler", "whole-character"): t4_manual.run_bead_ruler,
    ("bead-segment", "whole-character"): t4_manual.run_bead_segment,
}


def main(argv=None):
    assert_inherited_transaction("lord_z_component_stage")
    return dispatch(argv)


def dispatch(key):
    if key not in REGISTRY:
        raise KeyError(key)
    return REGISTRY[key]
'''

T4_COMMITTED = "def run_other(job):\n    return None\n"
T4_WITH_BEADS = (T4_COMMITTED
                 + "\n\ndef run_bead_ruler(job):\n    return None\n"
                 + "\n\ndef run_bead_segment(job):\n    return None\n")


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True,
                   capture_output=True)


def _repo(tmp_path, t4_committed):
    root = tmp_path / "repo"
    (root / NESTED).mkdir(parents=True)
    (root / C.DELEGATED_DISPATCHER).write_text(DISPATCHER, encoding="utf-8")
    (root / NESTED / "t4_manual.py").write_text(t4_committed, encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    _git(root, "config", "core.autocrlf", "false")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "dispatcher")
    return root


def test_uncommitted_callable_does_not_satisfy_the_committed_dispatcher(tmp_path):
    """THE 2026-09-25 SHAPE. The callables are defined on disk but not in
    the commit: the working-tree census is fooled, the commit census is not.
    """
    root = _repo(tmp_path, T4_COMMITTED)
    (root / NESTED / "t4_manual.py").write_text(T4_WITH_BEADS, encoding="utf-8")

    on_disk = C.delegated_dispatch(root)
    assert on_disk["registry_callables_missing"] == [], (
        "this fixture proves nothing unless the working tree really reads "
        "as complete")

    committed = C.committed_dispatch(root)
    assert committed["read_from"] == "commit"
    assert committed["registry_callables_missing"] == [
        NESTED + "t4_manual.py::run_bead_ruler",
        NESTED + "t4_manual.py::run_bead_segment"]


def test_an_untracked_nested_module_is_not_importable_from_the_commit(tmp_path):
    """The dispatcher is committed; the module it imports never was."""
    root = _repo(tmp_path, T4_COMMITTED)
    _git(root, "rm", "-q", "--cached", NESTED + "t4_manual.py")
    _git(root, "commit", "-q", "-m", "untrack")
    (root / NESTED / "t4_manual.py").write_text(T4_WITH_BEADS, encoding="utf-8")
    missing = C.committed_dispatch(root)["registry_callables_missing"]
    assert NESTED + "t4_manual.py::run_bead_ruler" in missing


def test_positive_control_committed_callables_are_found(tmp_path):
    """So the refusal above is not unconditional."""
    root = _repo(tmp_path, T4_WITH_BEADS)
    assert C.committed_dispatch(root)["registry_callables_missing"] == []


def test_an_unresolvable_revision_raises_rather_than_reading_clean(tmp_path):
    root = _repo(tmp_path, T4_WITH_BEADS)
    with pytest.raises(RuntimeError):
        C.committed_dispatch(root, rev="no-such-rev")


# the xfail marker that recorded the LIVE DEFECT at 85942401 is removed deliberately (v5g H5): the dispatcher is now importable from the committed tree (t4_manual.py was committed with the overnight work in f758fae3)
def test_the_live_committed_dispatcher_is_importable():
    report = C.committed_dispatch(REPO_ROOT)
    assert report["registry_callables_missing"] == [], (
        f"commit {report['commit'][:12]} registers "
        f"{report['registry_callables_missing']}")
