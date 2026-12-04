"""R8: a worker is never dispatched, and may not keep going, unless the repair plan is open/current and the manifest, base SHA and
owned-file set all match. One test per refusal."""
from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from tools.af import repair_dispatch as RD

PLAN_ID = "plan-20261008T000000Z-test0001"
DIGEST = "d" * 64


def _git(root, *a):
    done = subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", "-c", "commit.gpgsign=false", *a],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def _ownership(base, head, **over):
    doc = {"schema": RD.SCHEMA, "plan_id": PLAN_ID, "product": "relay", "base_sha": base, "plan_head_sha": head,
           "forbidden": ["avatar-projects/relay/PROJECT.json"],
           "owners": {"eye": {"files": ["tools/a.py", "tests/test_a.py"]}, "prev": {"files": ["tools/b.py"]},
                      "lead": {"files": ["tools/c.py"]}},
           "lead_after_merge": [{"file": "tools/b.py", "after_merge_of": ["prev"], "reason": "x"}]}
    doc.update(over)
    return doc


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = tmp_path / "integration"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "contracts/repair").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "tools/a.py").write_text("a = 1\n", encoding="utf-8")
    (root / "tools/b.py").write_text("b = 1\n", encoding="utf-8")
    (root / "tools/c.py").write_text("c = 1\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    (root / "tools/note.txt").write_text("plan opened here\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "plan head")
    head = _git(root, "rev-parse", "HEAD")
    own = _ownership(base, head)
    (root / RD.OWNERSHIP).write_text(json.dumps(own, indent=1), encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "ownership")
    start = _git(root, "rev-parse", "HEAD")
    plan = {"iteration_id": PLAN_ID, "receipt_digest": DIGEST, "head_sha": head, "state": "open", "kind": "plan"}
    monkeypatch.setattr(IT, "require_open", lambda repo, avatar, kind="writer", expect=None: copy.deepcopy(plan))
    worker = tmp_path / "worker"
    _git(root, "worktree", "add", "-q", str(worker), "-b", "w-eye", start)
    manifest = RD.build_manifest(root, "eye", plan, start_sha=start)
    return {"root": root, "worker": worker, "manifest": manifest, "plan": plan, "base": base, "head": head, "start": start,
            "mp": monkeypatch, "own": own}


def check(w, manifest=None, worker=None):
    return RD.verify_manifest(w["root"], manifest or w["manifest"], worker_repo=worker or w["worker"])


def test_a_matching_launch_is_authorised(world):
    assert check(world)["iteration_id"] == PLAN_ID


def test_missing_closed_or_stale_plan_refuses(world):
    def boom(*a, **k):
        raise IT.IterationError("no OPEN plan iteration for 'relay'")
    world["mp"].setattr(IT, "require_open", boom)
    with pytest.raises(RD.DispatchRefused, match="missing, closed, stale or tampered"):
        check(world)


def test_a_different_plan_refuses(world):
    world["mp"].setattr(IT, "require_open", lambda *a, **k: {**world["plan"], "iteration_id": "plan-other"})
    with pytest.raises(RD.DispatchRefused, match="the open plan is"):
        check(world)


def test_a_reopened_plan_with_another_receipt_refuses(world):
    world["mp"].setattr(IT, "require_open", lambda *a, **k: {**world["plan"], "receipt_digest": "e" * 64})
    with pytest.raises(RD.DispatchRefused, match="receipt digest"):
        check(world)


def test_a_plan_opened_at_another_head_refuses(world):
    world["mp"].setattr(IT, "require_open", lambda *a, **k: {**world["plan"], "head_sha": "f" * 40})
    with pytest.raises(RD.DispatchRefused, match="different head SHA"):
        check(world)


def test_a_manifest_with_another_base_sha_refuses(world):
    bad = {**world["manifest"], "base_sha": "1" * 40}
    with pytest.raises(RD.DispatchRefused, match="base_sha"):
        check(world, bad)


def test_a_worker_checkout_not_descending_from_the_base_refuses(world, tmp_path):
    other = tmp_path / "unrelated"
    other.mkdir()
    _git(other, "init", "-q", "-b", "main")
    (other / "x.txt").write_text("x\n", encoding="utf-8")
    _git(other, "add", "-A")
    _git(other, "commit", "-q", "-m", "x")
    with pytest.raises(RD.DispatchRefused, match="does not descend"):
        check(world, worker=other)


def test_an_owned_file_set_that_differs_refuses(world):
    bad = {**world["manifest"], "owned_files": sorted(world["manifest"]["owned_files"] + ["tools/c.py"])}
    with pytest.raises(RD.DispatchRefused, match="owned_files differ"):
        check(world, bad)


def test_an_ownership_file_edited_after_the_manifest_refuses(world):
    edited = {**world["own"], "owners": {**world["own"]["owners"], "eye": {"files": ["tools/a.py", "tests/test_a.py", "tools/c2.py"]}}}
    (world["root"] / RD.OWNERSHIP).write_text(json.dumps(edited, indent=1), encoding="utf-8")
    with pytest.raises(RD.DispatchRefused, match="ownership_sha256"):
        check(world)


def test_a_missing_start_sha_refuses(world):
    bad = {k: v for k, v in world["manifest"].items() if k != "start_sha"}
    with pytest.raises(RD.DispatchRefused, match="start_sha"):
        check(world, bad)


def test_a_stray_modified_or_untracked_file_refuses_and_an_owned_change_is_fine(world):
    w = world["worker"]
    (w / "tools/a.py").write_text("a = 2\n", encoding="utf-8")
    check(world)
    (w / "tools/c.py").write_text("c = 2\n", encoding="utf-8")
    with pytest.raises(RD.DispatchRefused, match="does not own: tools/c.py"):
        check(world)
    _git(w, "checkout", "--", "tools/c.py")
    (w / "tools/new.py").write_text("n = 1\n", encoding="utf-8")
    with pytest.raises(RD.DispatchRefused, match="tools/new.py"):
        check(world)


def test_a_committed_stray_change_refuses(world):
    w = world["worker"]
    (w / "tools/b.py").write_text("b = 9\n", encoding="utf-8")
    _git(w, "add", "tools/b.py")
    _git(w, "commit", "-q", "-m", "stray")
    with pytest.raises(RD.DispatchRefused, match="tools/b.py"):
        check(world)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["owners"]["prev"]["files"].append("tools/a.py"), "two owners"),
    (lambda d: d["owners"]["eye"]["files"].append("tools/*.py"), "not an exact"),
    (lambda d: d["owners"]["eye"]["files"].append("../escape.py"), "not an exact"),
    (lambda d: d["owners"]["eye"]["files"].append("avatar-projects/relay/PROJECT.json"), "forbidden"),
    (lambda d: d["lead_after_merge"].append({"file": "tools/x.py", "after_merge_of": ["ghost"]}), "unknown owner"),
    (lambda d: d.pop("plan_id"), "plan_id"),
])
def test_ownership_problems_are_refused(world, mutate, match):
    doc = copy.deepcopy(world["own"])
    mutate(doc)
    assert any(match in p for p in RD.ownership_problems(doc))


def test_lead_handoff_is_closed_until_the_owner_branch_is_merged(world):
    with pytest.raises(RD.DispatchRefused, match="until branch"):
        RD.verify_lead_handoffs(world["root"], world["worker"])
