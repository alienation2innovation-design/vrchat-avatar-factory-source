"""THE COLLECTOR, and every reason it must refuse to collect.

A garbage collector is only trustworthy in proportion to what it
declines to touch, so almost everything here asserts a REFUSAL. The one
test that lets it delete exists so the refusals are not vacuous.

The policy under test: six classes, five of them retained, and the
burden of proof on deletion rather than on retention. An artifact
reaches DISPOSABLE only by matching a NAMED rule that positively
establishes it is Factory-owned AND superseded AND unreferenced AND not
current AND not last-known-good AND not required evidence. Everything
else is UNKNOWN, and UNKNOWN survives.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from factory.avatar import gc
from factory.gitenv import git_env


def _write(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, (dict, list)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8", newline="\n")
    else:
        path.write_bytes(data)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(root: Path, *args):
    done = subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=af-test",
         "-c", "user.email=af-test@localhost",
         "-c", "commit.gpgsign=false", *args],
        capture_output=True, timeout=120, env=git_env())
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")


MASTER = b"THE-CURRENT-MASTER"
ROLLBACK = b"THE-ROLLBACK-TARGET"


@pytest.fixture
def repo(tmp_path):
    """An avatar whose generation story is complete: a current master,
    the predecessor it supersedes, evidence that names things, and a
    scattering of material that has to be classified."""
    root = tmp_path / "repo"
    work = root / "builds" / "_work" / "internal-name"
    evidence = root / "builds" / "_avatar" / "av"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], capture_output=True,
                   timeout=60, check=True, env=git_env())

    _write(work / "5.0.0" / "current.blend", MASTER)
    _write(work / "0.9.0" / "rollback.blend", ROLLBACK)
    _write(work / "CURRENT-MASTER.json", {
        "schema": "af-pc-master-pointer/2",
        "current": "builds/_work/internal-name/5.0.0/current.blend",
        "current_sha256": _sha(MASTER),
        "promoted_utc": "2026-09-03T11:05:36Z",
        "supersedes": "builds/_work/internal-name/0.9.0/rollback.blend",
        "supersedes_sha256": _sha(ROLLBACK)})

    # Superseded prior saves. Each has a live sibling; none is named by
    # any evidence.
    _write(work / "5.0.0" / "current.blend1", b"THE-PREVIOUS-SAVE")
    _write(work / "0.9.0" / "rollback.blend1", b"AN-EARLIER-SAVE")
    # An ORPHAN backup: no live sibling, so nothing proves what it is a
    # backup OF.
    _write(work / "0.9.0" / "vanished.blend1", b"BACKUP-OF-NOTHING")

    _write(work / "5.0.0" / "keep-me.png", b"NAMED-BY-EVIDENCE")
    _write(work / "5.0.0" / "mystery.dat", b"NOBODY-KNOWS")
    _write(evidence / "assemble-report.json", {
        "result": "PASS",
        "render": "builds/_work/internal-name/5.0.0/keep-me.png"})

    _write(root / "manifests" / "av.json", {
        "avatar": {"id": "av"},
        "unity": {"project": "builds/_unity/av-avatar"},
        "source_assets": {"fbx": "builds/_work/internal-name/av.fbx"},
        "provenance": {
            "master_pointer":
                "builds/_work/internal-name/CURRENT-MASTER.json"}})
    _write(root / ".gitignore", "builds/\n")
    _write(root / "tracked.py", b"# canonical because git says so\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    return root


def _plan(root, **kw):
    kw.setdefault("include_worktrees", False)
    return gc.plan(root, "av", **kw)


def _cls_of(doc, rel):
    for cls in gc.CLASSES:
        for row in doc["detail"][cls]["paths"]:
            if row["path"] == rel:
                return cls
    return None


# --------------------------------------------------------------------
# the policy, stated as constants so widening it is a visible diff
# --------------------------------------------------------------------

def test_five_of_the_six_classes_are_retained():
    assert len(gc.CLASSES) == 6
    assert set(gc.RETAINED) == set(gc.CLASSES) - {gc.DISPOSABLE}
    assert gc.UNKNOWN in gc.RETAINED


def test_disposable_is_the_only_removable_class():
    assert gc.REMOVABLE == (gc.DISPOSABLE,)


def test_gc_sits_after_the_replacement_is_proven_and_before_the_gate():
    """Build -> verify -> write new -> hash -> mark current -> mark
    prior superseded -> GC. Never delete the working generation before
    its replacement is proven."""
    order = gc.PIPELINE
    assert order.index("mark_current") < order.index(gc.GC_STAGE)
    assert order.index("mark_prior_superseded") < order.index(gc.GC_STAGE)
    assert order.index(gc.GC_STAGE) < order.index(
        "assert_one_current_test_slot")
    assert order.index("assert_one_current_test_slot") < order.index(
        "human_test_ready")
    assert "mark_prior_superseded" in gc.PREREQUISITES
    assert gc.GC_STAGE not in gc.PREREQUISITES


# --------------------------------------------------------------------
# classification
# --------------------------------------------------------------------

def test_git_answers_canonical_rather_than_a_naming_convention(repo):
    assert "tracked.py" in gc.tracked_paths(repo)


def test_the_current_master_is_current_and_there_is_one(repo):
    doc = _plan(repo)
    assert doc["classes"][gc.CURRENT]["files"] == 1
    assert _cls_of(doc, "builds/_work/internal-name/5.0.0/current.blend") \
        == gc.CURRENT
    assert doc["new_generation"] == _sha(MASTER)[:12]


def test_exactly_one_last_known_good_is_kept(repo):
    doc = _plan(repo)
    assert doc["classes"][gc.LAST_KNOWN_GOOD]["files"] == 1
    assert _cls_of(doc,
                   "builds/_work/internal-name/0.9.0/rollback.blend") \
        == gc.LAST_KNOWN_GOOD
    assert doc["old_generation"] == _sha(ROLLBACK)[:12]


def test_anything_named_by_evidence_is_required_evidence(repo):
    doc = _plan(repo)
    assert _cls_of(doc, "builds/_work/internal-name/5.0.0/keep-me.png") \
        == gc.REQUIRED_EVIDENCE


def test_a_superseded_backup_with_a_live_sibling_is_disposable(repo):
    doc = _plan(repo)
    assert _cls_of(doc,
                   "builds/_work/internal-name/5.0.0/current.blend1") \
        == gc.DISPOSABLE


def test_an_orphaned_backup_is_unknown_and_survives(repo):
    """Nothing proves what a backup with no live sibling is a backup
    of, and unproven is retained."""
    doc = _plan(repo)
    assert _cls_of(doc,
                   "builds/_work/internal-name/0.9.0/vanished.blend1") \
        == gc.UNKNOWN


def test_an_unrecognised_file_is_unknown_and_carries_its_hint(repo):
    doc = _plan(repo)
    rows = [row for row in doc["detail"][gc.UNKNOWN]["paths"]
            if row["path"].endswith("mystery.dat")]
    assert rows, doc["detail"][gc.UNKNOWN]["paths"]
    assert _cls_of(doc, "builds/_work/internal-name/5.0.0/mystery.dat") \
        == gc.UNKNOWN


def test_every_file_lands_in_exactly_one_class(repo):
    doc = _plan(repo)
    assert sum(doc["classes"][cls]["files"]
               for cls in gc.CLASSES) == doc["totals"]["files"]


# --------------------------------------------------------------------
# where it will not go
# --------------------------------------------------------------------

def test_the_vrchat_shared_cache_is_a_never_touch_root():
    """It holds unrelated world and avatar content, and clearing it per
    build makes the client measurably worse."""
    refused, why = gc.never_touch(
        Path("C:/Users/x/AppData/LocalLow/VRChat/VRChat/Cache-WindowsPlayer"))
    assert refused
    assert "never-touch" in why


def test_git_history_is_a_never_touch_root():
    assert gc.never_touch(Path("/repo/.git/objects/ab"))[0]


def test_another_repository_is_a_never_touch_root():
    assert gc.never_touch(Path("C:/Projects/garyos/factory"))[0]


def test_the_watched_avatar_directory_is_not_never_touch():
    """The slot itself is Factory-owned and legitimately inspectable;
    only the SHARED cache is off limits."""
    assert not gc.never_touch(
        Path("C:/Users/x/AppData/LocalLow/VRChat/VRChat/Avatars"))[0]


def test_the_walker_does_not_follow_a_link_out_of_the_tree(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"NOT OURS")
    inside = tmp_path / "inside"
    inside.mkdir()
    (inside / "own.bin").write_bytes(b"OURS")
    try:
        (inside / "link").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not permitted on this machine")
    names = [p.name for p in gc.walk(inside, tmp_path)]
    assert "own.bin" in names
    assert "secret.bin" not in names


# --------------------------------------------------------------------
# avatar scope
# --------------------------------------------------------------------

def test_the_work_root_is_found_through_the_pointer_not_the_id(repo):
    """The work tree is `_work/internal-name` and shares no substring
    with the avatar id. A convention-based collector finds nothing, or
    worse, somebody else's tree."""
    doc = _plan(repo)
    assert "builds/_work/internal-name" in doc["roots"]


def test_scope_never_widens_to_the_whole_builds_tree(repo):
    doc = _plan(repo)
    assert "builds" not in doc["roots"]
    for root in doc["roots"]:
        assert root != "builds"


def test_nested_roots_are_not_walked_twice(repo, tmp_path):
    roots = gc.avatar_roots(
        repo, json.loads((repo / "manifests" / "av.json")
                         .read_text(encoding="utf-8")))
    posix = [r.as_posix() for r in roots]
    for outer in posix:
        for inner in posix:
            if outer != inner:
                assert not inner.startswith(outer + "/"), (outer, inner)


# --------------------------------------------------------------------
# never delete before the replacement is proven
# --------------------------------------------------------------------

def test_a_complete_pointer_proves_the_replacement(repo):
    proof = gc.replacement_proven(
        repo, json.loads((repo / "manifests" / "av.json")
                         .read_text(encoding="utf-8")))
    assert proof["proven"], proof["reasons"]
    assert all(proof["stages"].values())


def test_a_master_that_is_not_on_disk_is_not_proven(repo):
    (repo / "builds" / "_work" / "internal-name" / "5.0.0"
     / "current.blend").unlink()
    proof = gc.replacement_proven(
        repo, json.loads((repo / "manifests" / "av.json")
                         .read_text(encoding="utf-8")))
    assert not proof["proven"]
    assert any("not on disk" in r for r in proof["reasons"])


def test_a_master_whose_hash_disagrees_is_not_proven(repo):
    (repo / "builds" / "_work" / "internal-name" / "5.0.0"
     / "current.blend").write_bytes(b"SOMETHING-ELSE")
    proof = gc.replacement_proven(
        repo, json.loads((repo / "manifests" / "av.json")
                         .read_text(encoding="utf-8")))
    assert not proof["proven"]
    assert any("hashes to" in r for r in proof["reasons"])


def test_no_recorded_predecessor_means_no_rollback_and_no_deletion(repo):
    """A destructive update with no rollback target is the thing this
    module exists to prevent."""
    pointer = repo / "builds" / "_work" / "internal-name" / \
        "CURRENT-MASTER.json"
    data = json.loads(pointer.read_text(encoding="utf-8"))
    data.pop("supersedes")
    pointer.write_text(json.dumps(data), encoding="utf-8")
    proof = gc.replacement_proven(
        repo, json.loads((repo / "manifests" / "av.json")
                         .read_text(encoding="utf-8")))
    assert not proof["proven"]
    assert any("rollback target" in r for r in proof["reasons"])


# --------------------------------------------------------------------
# apply, and its refusals
# --------------------------------------------------------------------

def test_plan_is_always_a_dry_run_and_removes_nothing(repo):
    doc = _plan(repo)
    assert doc["dry_run"] is True
    assert (repo / "builds" / "_work" / "internal-name" / "5.0.0"
            / "current.blend1").is_file()


def test_apply_refuses_by_default(repo):
    doc = _plan(repo, detail_limit=None)
    receipt = gc.apply(doc, repo)
    assert receipt["result"] == "GC_REFUSED"
    assert any("dry_run" in r for r in receipt["refusals"])


def test_apply_refuses_without_the_avatars_own_id_as_confirmation(repo):
    doc = _plan(repo, detail_limit=None)
    receipt = gc.apply(doc, repo, dry_run=False, confirm="yes")
    assert receipt["result"] == "GC_REFUSED"
    assert any("confirmation token" in r for r in receipt["refusals"])


def test_apply_refuses_while_the_replacement_is_unproven(repo):
    (repo / "builds" / "_work" / "internal-name" / "5.0.0"
     / "current.blend").write_bytes(b"NOT-THE-PROMOTED-BYTES")
    doc = _plan(repo, detail_limit=None)
    receipt = gc.apply(doc, repo, dry_run=False, confirm="av")
    assert receipt["result"] == "GC_REFUSED"
    assert any("replacement is not proven" in r
               for r in receipt["refusals"])
    assert (repo / "builds" / "_work" / "internal-name" / "5.0.0"
            / "current.blend1").is_file()


def test_apply_refuses_a_truncated_delete_set(repo):
    """A truncated set would remove the first N and report the whole
    reclaim -- a false green with bytes attached."""
    doc = _plan(repo, detail_limit=1)
    receipt = gc.apply(doc, repo, dry_run=False, confirm="av")
    assert receipt["result"] == "GC_REFUSED"
    assert any("truncated" in r for r in receipt["refusals"])


def test_a_proven_collection_removes_only_the_disposable(repo):
    doc = _plan(repo, detail_limit=None)
    survivors = [row["path"]
                 for cls in gc.RETAINED
                 for row in doc["detail"][cls]["paths"]]
    receipt = gc.apply(doc, repo, dry_run=False, confirm="av")
    assert receipt["result"] == "GC_COLLECTED", receipt["refusals"]
    assert receipt["files_removed"]
    for rel in receipt["files_removed"]:
        assert not (repo / rel).exists()
        assert rel.endswith(".blend1")
    for rel in survivors:
        assert (repo / rel).exists(), rel


def test_unknown_material_survives_a_collection(repo):
    doc = _plan(repo, detail_limit=None)
    unknown = [row["path"] for row in doc["detail"][gc.UNKNOWN]["paths"]]
    assert unknown
    gc.apply(doc, repo, dry_run=False, confirm="av")
    for rel in unknown:
        assert (repo / rel).exists(), rel


def test_the_receipt_carries_everything_a_reader_needs(repo):
    doc = _plan(repo, detail_limit=None)
    receipt = gc.apply(doc, repo, dry_run=False, confirm="av")
    for field in ("avatar_id", "new_generation", "old_generation",
                  "files_removed", "worktrees_removed",
                  "bytes_reclaimed", "files_retained", "reason",
                  "hashes", "timestamp"):
        assert field in receipt, field
    assert receipt["bytes_reclaimed"] > 0
    # A hash of every file removed, so "what did it take" is answerable
    # after the fact rather than only before it.
    assert sorted(receipt["hashes"]) == sorted(receipt["files_removed"])


# --------------------------------------------------------------------
# worktrees go through the broker or they do not go
# --------------------------------------------------------------------

def test_the_collector_never_removes_a_worktree_itself():
    """A tree cut behind git's back leaves a corrupt registration, and
    a tree cut outside the broker is invisible to its sweep."""
    source = Path(gc.__file__).read_text(encoding="utf-8")
    assert "worktree\", \"remove" not in source
    assert "rmtree" not in source


def test_a_worktree_plan_only_ever_emits_broker_commands(repo):
    plan = gc.worktree_plan(repo)
    for row in plan["worktrees"]:
        if row.get("command"):
            assert row["command"].startswith(
                "python tools/af/broker.py cleanup ")
        assert row["action"] in ("KEEP", "REMOVE_THROUGH_BROKER")


def test_only_an_integrated_complete_lane_is_proposed_for_removal(
        tmp_path, repo):
    _write(repo / "agents" / "tasks" / "done.json",
           {"task_id": "done", "integration_status": "integrated",
            "status": "complete"})
    _write(repo / "agents" / "tasks" / "busy.json",
           {"task_id": "busy", "integration_status": "pending",
            "status": "assigned"})
    for name in ("done", "busy"):
        _git(repo, "worktree", "add", "-q", "-b", f"agents/{name}",
             str(repo / "worktrees" / name))
    plan = gc.worktree_plan(repo)
    by_task = {row["task"]: row for row in plan["worktrees"]}
    assert by_task["done"]["action"] == "REMOVE_THROUGH_BROKER"
    assert by_task["busy"]["action"] == "KEEP"


def test_a_worktree_outside_the_broker_root_is_never_proposed(repo):
    """Registered under `.worktrees/` or inside `builds/`, it is
    invisible to the broker's sweep, so proposing a broker cleanup for
    it would be proposing a command that cannot work."""
    _write(repo / "agents" / "tasks" / "hidden.json",
           {"task_id": "hidden", "integration_status": "integrated",
            "status": "complete"})
    _git(repo, "worktree", "add", "-q", "-b", "agents/hidden",
         str(repo / ".worktrees" / "hidden"))
    plan = gc.worktree_plan(repo)
    row = [r for r in plan["worktrees"] if r["task"] == "hidden"][0]
    assert row["action"] == "KEEP"
    assert row["broker_visible"] is False
    assert plan["invisible_to_broker"] >= 1


def test_a_worktree_registered_inside_builds_marks_bulk_delete_unsafe(
        repo):
    """12 of them exist on the real machine. Deleting builds/ in bulk
    to reclaim disk would corrupt every one of those registrations."""
    _git(repo, "worktree", "add", "-q", "-b", "agents/inside",
         str(repo / "builds" / "_review" / "inside"))
    plan = gc.worktree_plan(repo)
    assert plan["builds_bulk_delete_is_unsafe"] is True
    assert plan["inside_builds"] >= 1


def test_an_unowned_worktree_is_kept_for_a_person_to_decide(repo):
    _git(repo, "worktree", "add", "-q", "-b", "agents/nobody",
         str(repo / "worktrees" / "nobody"))
    plan = gc.worktree_plan(repo)
    row = [r for r in plan["worktrees"]
           if r["path"].endswith("nobody")][0]
    assert row["action"] == "KEEP"
    assert row["task"] is None


# --------------------------------------------------------------------
# the report the Lead reads
# --------------------------------------------------------------------

def test_the_report_splits_disposable_by_whether_it_can_be_remade(repo):
    """A Unity import cache comes back identical; a `.blend1` is a
    prior save no process will ever reproduce. Both are safe to remove
    and only one is safe to remove without thinking."""
    _write(repo / "builds" / "_unity" / "av-avatar" / "Library"
           / "artifact.dat", b"DERIVED")
    buckets = gc.report_buckets(_plan(repo, detail_limit=None))
    archived = [row["path"] for row in buckets[gc.ARCHIVE]["paths"]]
    deleted = [row["path"] for row in buckets[gc.DELETE]["paths"]]
    assert all(p.endswith(".blend1") for p in archived), archived
    assert "builds/_unity/av-avatar/Library/artifact.dat" in deleted
    assert buckets["truncated"] is False


def test_the_four_report_buckets_are_disjoint_and_sum_to_the_total(repo):
    """KEEP printed as "everything retained" includes UNKNOWN, so
    printing UNKNOWN underneath it showed the same bytes twice and the
    columns did not add up to the total. A report whose columns do not
    sum is a report nobody can act on."""
    doc = _plan(repo, detail_limit=None)
    buckets = gc.report_buckets(doc)
    assert sum(buckets[name]["files"] for name in gc.REPORT_BUCKETS) \
        == doc["totals"]["files"]
    assert sum(buckets[name]["bytes"] for name in gc.REPORT_BUCKETS) \
        == doc["totals"]["bytes"]


def test_the_report_counts_the_agent_directories(repo):
    (repo / "builds" / "_agents" / "some-lane").mkdir(parents=True)
    assert _plan(repo)["agent_dirs"] == 1
    assert "TOTAL AGENT DIRS 1" in "\n".join(gc.human(_plan(repo)))


def test_the_report_says_so_when_its_totals_are_lower_bounds(repo):
    buckets = gc.report_buckets(_plan(repo, detail_limit=1))
    assert buckets["truncated"] is True
    assert "LOWER BOUNDS" in buckets["why_truncated"]


def test_unknown_is_reported_beside_keep_and_never_inside_it(repo):
    """A large UNKNOWN pile is the report's most useful signal: it is
    the list of things nobody has proved anything about. Folding it
    into KEEP would hide it."""
    doc = _plan(repo, detail_limit=None)
    buckets = gc.report_buckets(doc)
    assert buckets[gc.UNKNOWN]["files"] == \
        doc["classes"][gc.UNKNOWN]["files"]
    keep_paths = {row["path"] for row in buckets[gc.KEEP]["paths"]}
    unknown_paths = {row["path"]
                     for row in buckets[gc.UNKNOWN]["paths"]}
    assert not (keep_paths & unknown_paths)


# --------------------------------------------------------------------
# the Unity lease
# --------------------------------------------------------------------

def test_an_unmeasured_unity_lease_is_never_read_as_free(repo):
    lease = gc.unity_lease(repo, "av")
    assert lease["free"] is False
    assert lease["kind"] == "unmeasured"


def test_the_import_cache_is_disposable_only_while_nothing_holds_it(
        repo):
    """Unity is capacity 1, so the derived cache is reclaimable exactly
    when no editor is holding the project."""
    _write(repo / "builds" / "_unity" / "av-avatar" / "Library"
           / "artifact.dat", b"DERIVED")
    doc = _plan(repo)
    assert doc["unity_editor_state"] == "none"
    assert _cls_of(doc, "builds/_unity/av-avatar/Library/artifact.dat") \
        == gc.DISPOSABLE


def test_a_held_project_keeps_its_import_cache(repo):
    """The rule is asked directly, because a running Unity editor
    cannot be conjured in a unit test -- and the branch that must never
    rot is the one where somebody IS working."""
    library = repo / "builds" / "_unity" / "av-avatar" / "Library"
    _write(library / "artifact.dat", b"DERIVED")
    rel = "builds/_unity/av-avatar/Library/artifact.dat"
    ctx = {"unity_library": library.resolve(),
           "unity_project_free": False,
           "unity_editor_state": "user-owned"}
    fired, why = gc._rule_unity_library(rel, repo / rel, ctx)
    assert fired is False
    assert "user-owned" in why

    ctx["unity_project_free"] = True
    ctx["unity_editor_state"] = "none"
    assert gc._rule_unity_library(rel, repo / rel, ctx)[0] is True


def test_a_held_project_classifies_its_cache_as_unknown(repo):
    """And the whole classifier, not just the rule, retains it."""
    library = repo / "builds" / "_unity" / "av-avatar" / "Library"
    _write(library / "artifact.dat", b"DERIVED")
    rel = "builds/_unity/av-avatar/Library/artifact.dat"
    row = gc.classify(rel, repo / rel, {
        "tracked": set(),
        "references": {"paths": set(), "digests": set()},
        "unity_library": library.resolve(),
        "unity_project_free": False,
        "unity_editor_state": "factory-owned"})
    assert row["cls"] == gc.UNKNOWN
