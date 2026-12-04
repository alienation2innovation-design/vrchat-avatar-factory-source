"""A worktree-only output does not survive cleanup, so cleanup refuses.

WHAT HAPPENED, 2026-09-08. Four W1 lanes -- every one of them on the
Cursor backend -- wrote their `result.json` and `report.md` only inside
their own worktree. `builds/` is gitignored, so neither file travelled
with the completion commit. `broker cleanup`, run after the work was
integrated and verified, removed the worktree. That is what cleanup is
for. The only copy went with it.

Nothing was corrupt, nothing raced, and no command misbehaved. The
record simply stopped existing, and `tools/af/frontier` then read four
DELIVERED lanes as never started, raised ORCHESTRATOR_DEFECT, and
offered to relaunch a lane whose completion commit was already an
ancestor of HEAD.

`finish` knew. It recorded `output_sources: {"...": "worktree"}` for all
four and said nothing about what that meant.

THREE THINGS ARE ASSERTED HERE and each is a negative fixture -- a
sequence of correct commands that WOULD have destroyed a record,
asserted to no longer:

  1. cleanup REFUSES while a required output is worktree-only, and names
     which ones;
  2. `collect` makes it durable by COPYING bytes the lane really wrote,
     hash-verified against what `finish` recorded, and refuses when they
     disagree -- it never invents a receipt for a lane that produced
     none;
  3. cleanup is repeatable and a second run neither re-destroys nor
     un-records anything.

Plus the control that keeps this from being "refuse everything": a lane
with its outputs already in the main namespace cleans exactly as before,
and a lane that never finished can still be cleaned up after a failed
prepare.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tools.af import broker as B

REPO_ROOT = Path(__file__).resolve().parents[3]


# =====================================================================
# a repo with one finished lane, built for real rather than mocked
# =====================================================================

def _git(root: Path, *args: str, cwd: Path | None = None):
    done = subprocess.run(["git", *args], cwd=str(cwd or root),
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done


@pytest.fixture
def lane(tmp_path):
    """A real git repo, a real worktree, a real finished lane.

    Built rather than faked because the thing under test is what
    survives a `git worktree remove`, and a fake worktree survives
    everything.
    """
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(root))
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    (root / ".gitignore").write_text("builds/\n", encoding="utf-8")
    (root / "docs" / "brief.md").write_text("a brief\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    base = _git(root, "rev-parse", "HEAD").stdout.strip()

    task_id = "t-lane"
    manifest = {
        "schema_version": "af-task-0.1.0",
        "task_id": task_id,
        "milestone": "AF-R14",
        "role": "candidate-worker",
        "status": "created",
        "canonical_write": False,
        "base_sha": base,
        "branch": f"agents/{task_id}",
        "worktree_path": f"worktrees/{task_id}",
        "output_namespace": f"builds/_agents/{task_id}/",
        "owned_paths": [f"builds/_agents/{task_id}/",
                        "docs/lane-output.md"],
        "forbidden_paths": ["agents/", "schema/"],
        "required_outputs": [f"builds/_agents/{task_id}/result.json",
                             f"builds/_agents/{task_id}/report.md"],
        "required_tests": [],
        "input_artifact_hashes": {},
        "created_resources": [],
        "completion_commit": None,
        "qa_status": "pending",
        "integration_status": "pending",
        "notes": "a lane",
    }
    tasks = root / "agents" / "tasks"
    tasks.mkdir(parents=True)
    (tasks / f"{task_id}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "manifest")

    B.prepare(task_id, root)
    return {"root": root, "task_id": task_id, "manifest": manifest}


def _work(lane, *, in_worktree=True, in_main=False):
    """The lane does its work and finishes."""
    root, task_id = lane["root"], lane["task_id"]
    wt = root / "worktrees" / task_id
    (wt / "docs").mkdir(parents=True, exist_ok=True)
    (wt / "docs" / "lane-output.md").write_text("the deliverable\n",
                                                encoding="utf-8")
    _git(root, "add", "-A", cwd=wt)
    _git(root, "commit", "-qm", "lane work", cwd=wt)

    payload = json.dumps({
        "schema_version": "af-lane-result/1", "task_id": task_id,
        "wave_id": "t-wave", "milestone": "AF-R14",
        "role": "candidate-worker", "outcome": "DELIVERED",
        "headline": ("A fixture lane that finishes cleanly, so the thing "
                     "under test is durability and not validation."),
        "produced": [{"path": "docs/lane-output.md",
                      "sha256": "0" * 64,
                      "what": "the fixture deliverable"}],
        "tests": [], "assumptions": [], "deliberately_not_done": [],
        "open_for_the_lead": [], "blockers": [],
        "approves": "nothing",
        "rights": "no third-party material was used",
    }, indent=2) + "\n"

    for where, on in (("worktrees/" + task_id, in_worktree), (".", in_main)):
        if not on:
            continue
        ns = root / where / "builds" / "_agents" / task_id
        ns.mkdir(parents=True, exist_ok=True)
        (ns / "result.json").write_text(payload, encoding="utf-8")
        (ns / "report.md").write_text("# report\n", encoding="utf-8")
    return B.finish(task_id, root)


# =====================================================================
# 1 - finish says so, before anything is destroyed
# =====================================================================

def test_finish_names_a_worktree_only_output_as_not_yet_durable(lane):
    completion = _work(lane, in_worktree=True, in_main=False)
    assert completion["outputs_durable"] is False
    assert sorted(completion["outputs_not_yet_durable"]) == sorted(
        lane["manifest"]["required_outputs"])
    assert "gitignored" in completion["durability_why"]


def test_finish_says_durable_when_the_output_is_in_the_main_namespace(lane):
    completion = _work(lane, in_worktree=True, in_main=True)
    assert completion["outputs_durable"] is True
    assert completion["outputs_not_yet_durable"] == []


# =====================================================================
# 2 - cleanup refuses to destroy an uncollected record
# =====================================================================

def test_cleanup_refuses_while_an_output_is_worktree_only(lane):
    """THE NEGATIVE FIXTURE. This exact sequence lost four records."""
    _work(lane, in_worktree=True, in_main=False)
    with pytest.raises(B.BrokerError) as caught:
        B.cleanup(lane["task_id"], lane["root"])
    message = str(caught.value)
    assert "not durable" in message
    assert "worktree-only" in message
    assert "broker collect" in message
    # and the worktree is STILL THERE, which is the whole point
    assert (lane["root"] / "worktrees" / lane["task_id"]).exists()
    assert (lane["root"] / "worktrees" / lane["task_id"] / "builds"
            / "_agents" / lane["task_id"] / "result.json").is_file()


def test_cleanup_proceeds_once_collect_has_made_it_durable(lane):
    """The positive control: refusing everything would fix nothing."""
    _work(lane, in_worktree=True, in_main=False)
    report = B.collect(lane["task_id"], lane["root"])
    assert report["durable"] is True
    assert report["copied"] == 2
    assert {r["state"] for r in report["outputs"]} == {B.COLLECTED}

    result = B.cleanup(lane["task_id"], lane["root"])
    assert any(r["resource"]["type"] == "worktree" for r in result["removed"])
    assert not (lane["root"] / "worktrees" / lane["task_id"]).exists()
    # AND THE RECORD SURVIVED THE THING THAT USED TO DESTROY IT
    survivor = (lane["root"] / "builds" / "_agents" / lane["task_id"]
                / "result.json")
    assert survivor.is_file()
    assert json.loads(survivor.read_text(encoding="utf-8"))["outcome"] == \
        "DELIVERED"


def test_cleanup_is_allowed_when_a_lane_never_finished(lane):
    """A failed prepare must stay cleanable.

    No completion means no outputs to lose. Gating on collection here
    would trap every lane that died before finishing -- and this repo has
    already lost a task id to a `cleaned` state it could not leave.
    """
    result = B.cleanup(lane["task_id"], lane["root"])
    assert not (lane["root"] / "worktrees" / lane["task_id"]).exists()
    assert result["removed"]


# =====================================================================
# 3 - repeated cleanup
# =====================================================================

def test_a_second_cleanup_neither_re_destroys_nor_un_records(lane):
    """Idempotence, asserted on the record and not only on the exit.

    The first cleanup leaves `status: cleaned`. A second must not turn a
    durable record back into a refusal, and must not report removing a
    worktree that is already gone.
    """
    _work(lane, in_worktree=True, in_main=False)
    B.collect(lane["task_id"], lane["root"])
    first = B.cleanup(lane["task_id"], lane["root"])
    assert any(r["resource"]["type"] == "worktree" for r in first["removed"])

    second = B.cleanup(lane["task_id"], lane["root"])
    assert not any(r["resource"]["type"] == "worktree"
                   for r in second["removed"])
    survivor = (lane["root"] / "builds" / "_agents" / lane["task_id"]
                / "result.json")
    assert survivor.is_file(), "the second cleanup ate the record"


def test_collect_is_idempotent_and_reports_already_durable(lane):
    _work(lane, in_worktree=True, in_main=False)
    B.collect(lane["task_id"], lane["root"])
    again = B.collect(lane["task_id"], lane["root"])
    assert again["copied"] == 0
    assert {r["state"] for r in again["outputs"]} == {B.ALREADY}


# =====================================================================
# 4 - collect never invents a receipt
# =====================================================================

def test_collect_reports_absent_rather_than_creating_anything(lane):
    """The rule that matters most. A lost record stays lost.

    This is the state the four W1 lanes are in TODAY: the worktree is
    gone and the bytes with it. `collect` must say ABSENT and write
    nothing -- a Lead writing a lane's receipt is the one failure this
    whole area exists to prevent.
    """
    _work(lane, in_worktree=True, in_main=False)
    B.collect(lane["task_id"], lane["root"])
    B.cleanup(lane["task_id"], lane["root"])
    # now destroy the durable copies too, the way the real loss happened
    for rel in lane["manifest"]["required_outputs"]:
        (lane["root"] / rel).unlink()

    report = B.collect(lane["task_id"], lane["root"])
    assert report["durable"] is False
    assert {r["state"] for r in report["outputs"]} == {B.ABSENT}
    for rel in lane["manifest"]["required_outputs"]:
        assert not (lane["root"] / rel).exists(), (
            "collect created a file it had no source for")


def test_collect_refuses_bytes_that_changed_after_finish(lane):
    """A digest mismatch is a refusal, not a newer truth.

    `finish` hashed what the lane produced. If the worktree copy has
    changed since, copying it forward would make later bytes look
    certified by an earlier finish.
    """
    _work(lane, in_worktree=True, in_main=False)
    wt_result = (lane["root"] / "worktrees" / lane["task_id"] / "builds"
                 / "_agents" / lane["task_id"] / "result.json")
    wt_result.write_text('{"outcome": "DELIVERED", "edited": true}\n',
                         encoding="utf-8")
    with pytest.raises(B.BrokerError) as caught:
        B.collect(lane["task_id"], lane["root"])
    assert "finish recorded" in str(caught.value)


# =====================================================================
# 5 - the four real lanes, as they actually stand
# =====================================================================

@pytest.mark.record_not_live
def test_the_four_w1_lanes_are_absent_and_that_is_recorded_not_repaired():
    """LIVE. The records really are gone and nothing pretends otherwise.

    Their completion commits are ancestors of HEAD and their artifacts
    are merged, so the WORK is delivered -- but `result.json` is not
    recoverable and no command here will manufacture one. The DAG
    accounts for them as `delivered_by: lead` with the Lead's own
    verification written out, which is true, rather than with a
    reconstructed lane receipt, which would not be.
    """
    lost = ("w1-hand-landmark-contract", "w1-garment-item-contract",
            "w1-gate-registry", "w1-adversarial")
    dag = json.loads(
        (REPO_ROOT / "agents" / "dag" / "af-r14.json").read_text("utf-8"))
    nodes = {n["task_id"]: n for n in dag["nodes"]}
    for task_id in lost:
        result = REPO_ROOT / "builds" / "_agents" / task_id / "result.json"
        assert not result.exists(), (
            f"{task_id}'s record is back -- if it was RECOVERED say from "
            f"where; if it was written, that is a fabricated receipt")

        state = json.loads(
            (REPO_ROOT / "builds" / "_agents" / task_id
             / "task.state.json").read_text("utf-8"))
        completion = state["completion"]
        # the digest of the destroyed file survives, and is the only
        # honest thing anyone can still say about its contents
        assert completion["output_hashes"][
            f"builds/_agents/{task_id}/result.json"]
        assert completion["output_sources"][
            f"builds/_agents/{task_id}/result.json"] == "worktree"

        node = nodes[task_id]
        assert node["state"] == "DELIVERED"
        assert node["delivered_by"] == "lead", (
            "a lane whose receipt is gone may not be attributed to the "
            "lane; the Lead is asserting delivery from what it verified")
        assert node.get("lane_record_lost"), task_id
