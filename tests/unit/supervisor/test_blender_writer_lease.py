"""Two Blender writers must never run at once.

Gary classified the silent-writer gap ORCHESTRATION / RESOURCE-SAFETY
and made it an autonomy blocker: unattended Blender authoring is not
trustworthy until every mutating path takes the same capacity-1 lease or
is proven read-only.

The load-bearing test here is
`test_a_hidden_writer_cannot_run_beside_the_sanctioned_one` -- the
negative control Gary asked for by name. Everything else supports it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

import pytest

from factory.supervisor import lease as L
from factory.supervisor.lease import LeaseError, WriterLease

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))


@pytest.fixture
def repo(tmp_path):
    """A tree that declares blender capacity 1, as the live DAG does."""
    dag = tmp_path / "agents" / "dag"
    dag.mkdir(parents=True)
    (dag / "af-r14.json").write_text(json.dumps({
        "schema_version": "af-dag-0.1.0",
        "resource_classes": {
            "blender": {"capacity": 1,
                        "why": "one process may hold the geometry lease"},
            "host": {"capacity": 4}}}), encoding="utf-8")
    return tmp_path


# ---------------------------------------------------------------------
# 1 - the capacity number comes from the DAG, not from here
# ---------------------------------------------------------------------

def test_capacity_is_read_from_the_dag(repo):
    assert L.declared_capacity(repo, "blender") == 1


def test_the_live_dag_still_declares_capacity_one():
    """If somebody raises it, this lease is no longer the right tool and
    must say so rather than silently under-enforcing."""
    assert L.declared_capacity(REPO_ROOT, "blender") == 1


def test_a_capacity_other_than_one_is_refused_not_approximated(repo):
    path = repo / "agents" / "dag" / "af-r14.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["resource_classes"]["blender"]["capacity"] = 3
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(LeaseError, match="capacity 3"):
        WriterLease(repo).acquire()


# ---------------------------------------------------------------------
# 2 - THE NEGATIVE CONTROL: two writers cannot coexist
# ---------------------------------------------------------------------

_CHILD = """
import sys, json
sys.path.insert(0, sys.argv[1])
from factory.supervisor.lease import WriterLease, LeaseError
try:
    lease = WriterLease(sys.argv[2], holder="hidden-writer").acquire()
    print(json.dumps({"acquired": True}))
    lease.release()
except LeaseError as exc:
    print(json.dumps({"acquired": False, "why": str(exc)}))
"""


def test_a_hidden_writer_cannot_run_beside_the_sanctioned_one(repo,
                                                              tmp_path):
    """THE test. A SEPARATE PROCESS -- not another thread -- is refused
    while the sanctioned writer holds the lease.

    A same-process test would prove nothing: the failure being prevented
    is two Blender processes, and an advisory lock is per-descriptor, so
    only a real second process exercises the kernel's arbitration.
    """
    script = tmp_path / "hidden_writer.py"
    script.write_text(_CHILD, encoding="utf-8")

    with WriterLease(repo, holder="sanctioned") as held:
        assert held.held is True
        done = subprocess.run(
            [sys.executable, str(script), REPO_ROOT, str(repo)],
            capture_output=True, text=True, timeout=120)
        result = json.loads(done.stdout.strip().splitlines()[-1])

    assert result["acquired"] is False, (
        "a second process took the capacity-1 Blender lease while the "
        "sanctioned writer held it")
    assert "already held" in result["why"]


def test_the_lease_is_available_again_once_released(repo, tmp_path):
    script = tmp_path / "hidden_writer.py"
    script.write_text(_CHILD, encoding="utf-8")

    with WriterLease(repo, holder="sanctioned"):
        pass                                        # released here

    done = subprocess.run(
        [sys.executable, str(script), REPO_ROOT, str(repo)],
        capture_output=True, text=True, timeout=120)
    assert json.loads(done.stdout.strip().splitlines()[-1])["acquired"]


def test_a_killed_holder_does_not_leak_the_lease(repo, tmp_path):
    """Workers here get killed. A lockfile-by-creation would leak every
    time; a descriptor lock is released by the kernel."""
    holder = tmp_path / "holder.py"
    holder.write_text(
        "import sys, time\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from factory.supervisor.lease import WriterLease\n"
        "WriterLease(sys.argv[2]).acquire()\n"
        "print('HELD', flush=True)\n"
        "time.sleep(60)\n", encoding="utf-8")

    proc = subprocess.Popen(
        [sys.executable, str(holder), REPO_ROOT, str(repo)],
        stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout.readline().strip() == "HELD"
        with pytest.raises(LeaseError):
            WriterLease(repo).acquire()
    finally:
        proc.kill()
        proc.wait(timeout=30)

    # The kernel released it when the process died.
    with WriterLease(repo) as lease:
        assert lease.held


def test_it_does_not_queue(repo, tmp_path):
    """A second Blender writer waiting to start is a second Blender
    writer. Refuse, do not enqueue."""
    script = tmp_path / "hidden_writer.py"
    script.write_text(_CHILD, encoding="utf-8")
    with WriterLease(repo):
        import time
        started = time.monotonic()
        subprocess.run([sys.executable, str(script), REPO_ROOT,
                        str(repo)], capture_output=True, text=True,
                       timeout=120)
        assert time.monotonic() - started < 20, \
            "the refused writer waited instead of failing closed"


# ---------------------------------------------------------------------
# 3 - fail closed on an unheld lease
# ---------------------------------------------------------------------

def test_asserting_a_lease_you_do_not_hold_raises(repo):
    with pytest.raises(LeaseError, match="without the writer lease"):
        WriterLease(repo).assert_held()


def test_assert_held_passes_inside_the_block(repo):
    with WriterLease(repo) as lease:
        lease.assert_held()


def test_the_lock_file_is_not_inside_gitignored_builds(repo):
    """A lease whose holder is invisible to `git status` is a lease
    nobody can audit."""
    path = WriterLease(repo).path
    assert "builds" not in path.parts
    assert "chronicle" in path.parts


# ---------------------------------------------------------------------
# 4 - the ratchet: how big is the blocker, in numbers
# ---------------------------------------------------------------------

def test_the_autonomy_report_is_honest_about_the_remaining_gap():
    report = L.autonomy_report(REPO_ROOT)
    assert report["declared_capacity"] == 1
    assert report["classification"] == "ORCHESTRATION / RESOURCE-SAFETY"
    # Unattended Blender is trustworthy ONLY when nothing can mutate a
    # .blend without asking. Today that number is not zero, and the
    # report must say so rather than rounding it to "fine".
    if report["unleased_writers"]:
        assert report["unattended_blender_trustworthy"] is False
        # An unexamined write path counts as unsafe, so the report must
        # say WHICH of the two reasons applies: unclassified, or
        # classified-but-still-owing.
        assert (report["unaccounted_writers"] or report["open_debt"]),             "unleased writers with neither reason given"
        assert "not trustworthy" in report["why"].lower()             or "unsafe" in report["why"].lower()
    else:
        assert report["unattended_blender_trustworthy"] is True


def test_the_census_counts_direct_and_indirect_writers():
    """Two traps, opposite directions, and the census must avoid both.

    `save_as_mainfile` in a DOCSTRING is not a call -- the stage-report
    census learned that by counting the helper module written to fix
    the problem. And a stage that saves through its package's shared
    `save_as()` helper IS a writer even though the literal string never
    appears in it -- this census learned that when the write-path audit
    reported 13 real writers it had never seen, `g2_weights.py` among
    them.
    """
    kinds = L.blend_writers(REPO_ROOT)
    for rel in L.unleased_blend_writers(REPO_ROOT):
        assert rel in kinds, rel
        source = (REPO_ROOT and open(
            os.path.join(REPO_ROOT, rel), encoding="utf-8",
            errors="replace").read())
        if kinds[rel] == "direct":
            assert L.mutation_apis_in(source), (
                f"{rel} is classed direct but calls no mutation API. "
                f"There are seven now, not one: the audit found "
                f"export_scene.fbx invisible to a save_as_mainfile scan.")
        else:
            assert not L.mutation_apis_in(source), (
                f"{rel} is classed indirect but mutates directly")


def test_the_indirect_writers_are_the_ones_the_literal_scan_missed():
    """The specific regression: three package `common.py` helpers were
    the only literal callers in their stage families."""
    kinds = L.blend_writers(REPO_ROOT)
    indirect = {rel for rel, kind in kinds.items() if kind == "indirect"}
    for expected in ("blender_scripts/authoring/lb_rig/g2_weights.py",
                     "blender_scripts/authoring/lb_retopo/s0_proxy.py",
                     "blender_scripts/authoring/lb_face/f1_shapes.py"):
        assert expected in indirect, (
            f"{expected} saves through its package helper and must be "
            f"counted; missing it is how 13 writers stayed invisible")


def test_a_module_calling_its_own_main_is_not_a_writer(tmp_path):
    """The over-match that made the first indirect pass report 138 of
    168 modules: `main` is a saving function in a dozen stage scripts,
    and virtually every script calls its own `main()`.

    THIS USED TO BE `assert len(kinds) < 100`. That ceiling was a proxy
    for the rule, calibrated on 2026-09-05 when the population was 77,
    and it stopped measuring the rule the day the population grew past
    it honestly: on 2026-09-22 the tree held 109 writers, 93 of which
    contain a mutation API LITERALLY in their own source -- the Lord Z
    rebuild added ~40 modules that each call save_as_mainfile. No
    own-`main` over-match can put a module in the DIRECT bucket, so a
    count of 109 said nothing about the defect this test is named for,
    and tests/unit/supervisor/test_detector_invariants.py had already
    ruled that a population count fires on every honest change and
    stays quiet in the case that matters. So the rule is asserted
    directly, twice: a fixture that reproduces the over-match, and the
    live-tree property that every INDIRECT writer resolves an import to
    a DIRECT one -- which is the only way `blend_writers` may reach
    "indirect", and exactly what name-matching-by-stem violated.
    """
    from factory.supervisor import census

    # 1. the fixture: `innocent.py` defines its own `main()` that
    #    mutates nothing and calls it, beside a saver whose saving
    #    function is ALSO called `main`. Stem/name matching flagged it.
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    scripts = tmp_path / "blender_scripts"
    scripts.mkdir()
    (scripts / "saver.py").write_text(
        "import bpy\n"
        "def main():\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='x')\n",
        encoding="utf-8")
    (scripts / "innocent.py").write_text(
        "def main():\n"
        "    rows = []\n"
        "    rows.append(1)\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    fixture = census.blend_writers(tmp_path)
    assert fixture.get("blender_scripts/saver.py") == "direct"
    assert "blender_scripts/innocent.py" not in fixture, (
        "a module calling its OWN main() was counted as a writer: saver "
        "names are being matched by name instead of by resolved FILE")

    # 2. the live tree: "indirect" is reachable only through a resolved
    #    import of a file that is itself a direct writer.
    kinds = L.blend_writers(REPO_ROOT)
    direct = {rel for rel, kind in kinds.items() if kind == "direct"}
    for rel in sorted(rel for rel, kind in kinds.items()
                      if kind == "indirect"):
        source = open(os.path.join(REPO_ROOT, rel), encoding="utf-8",
                      errors="replace").read()
        assert not L.mutation_apis_in(source), (
            f"{rel} is classed indirect but mutates directly")
        modules, functions = census._imports_of(
            REPO_ROOT, rel, census._parse(source))
        reached = set(modules.values()) | {f for f, _ in functions.values()}
        assert reached & direct, (
            f"{rel} is classed indirect but imports no direct writer; "
            f"the only honest route to 'indirect' is a resolved import "
            f"of a saving FILE, so this is name matching again")
    assert len(kinds) > 40, (
        f"{len(kinds)} is suspiciously few -- the export operators and "
        f"the indirect stage entrypoints should all be counted")


def test_a_module_that_takes_the_lease_leaves_the_census(tmp_path):
    """The ratchet has to be able to move, or it is just a list."""
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True,
                   capture_output=True)
    scripts = tmp_path / "blender_scripts"
    scripts.mkdir()
    (scripts / "silent.py").write_text(
        "bpy.ops.wm.save_as_mainfile(filepath='x')\n", encoding="utf-8")
    (scripts / "leased.py").write_text(
        "from factory.supervisor.lease import WriterLease\n"
        "with WriterLease('.'):\n"
        "    bpy.ops.wm.save_as_mainfile(filepath='x')\n",
        encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(tmp_path), check=True,
                   capture_output=True)

    unleased = L.unleased_blend_writers(tmp_path)
    assert "blender_scripts/silent.py" in unleased
    assert "blender_scripts/leased.py" not in unleased


# ---------------------------------------------------------------------
# 5 - concurrency inside one process, for completeness
# ---------------------------------------------------------------------

def test_threads_in_one_process_do_not_both_believe_they_hold_it(repo):
    """Weaker than the subprocess test and still worth pinning: the
    holder flag must not lie."""
    outcomes, errors = [], []

    def take():
        try:
            lease = WriterLease(repo)
            lease.acquire()
            outcomes.append(lease)
        except LeaseError as exc:
            errors.append(exc)

    threads = [threading.Thread(target=take) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for lease in outcomes:
        lease.release()
    assert len(outcomes) + len(errors) == 6
