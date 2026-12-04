"""NO SILENT IDLE — the six properties Gary named, asserted not assumed.

    "READY safe tasks plus available workers implies a NON-EMPTY
     frontier. Idle with safe ready work is an orchestrator defect."

That is the headline, and it is a REGRESSION test rather than a unit
test: the defect it guards against has already happened, repeatedly, in
the form of batch behaviour. The Lead read a rich handoff correctly,
launched a few lanes, waited for all of them, integrated, launched a
few more. Zyvrax, Kairo, Gumbo and shared work were all READY the whole
time and the machine sat idle between waves.

Idle is invisible from outside. A busy orchestrator and an idle one
look identical from a terminal, nobody investigates an orchestrator for
being cautious, and the cost is only ever visible afterwards as elapsed
time nobody can account for. So it is asserted here, and a violation
fails the suite.
"""

from __future__ import annotations

import plan as P
from test_plan import caps, make_plan, task


def _light(task_id: str, **over) -> dict:
    return task(task_id, resource_profile={"class": "LIGHT", "locks": []},
                **over)


def _heavy(task_id: str, avatar: str = "zyvrax", **over) -> dict:
    over.setdefault("avatar", avatar)
    return task(task_id,
                resource_profile={"class": "HEAVY",
                                  "locks": [f"blender:{avatar}"]},
                **over)


# ---- 1. THE HEADLINE -----------------------------------------------------

def test_ready_safe_work_plus_available_workers_means_a_nonempty_frontier():
    """READY_SAFE_TASKS > 0 and AVAILABLE_WORKERS > 0 => frontier non-empty.

    Nine safe ready tasks across three avatars and both backends, and a
    machine with free slots. An empty frontier here is an orchestrator
    defect, not a cautious choice.
    """
    tasks = []
    for avatar in ("zyvrax", "kairo", "gumbo"):
        for i, backend in enumerate(("claude", "cursor", "claude")):
            tasks.append(_light(f"{avatar}-lane-{i}", avatar=avatar,
                                backend=backend))
    doc = make_plan(tasks)

    ready = P.ready(doc)
    capacity = caps(worker_slots=6, live_workers=0)
    assert len(ready) > 0 and capacity["worker_slots"] > 0

    result = P.frontier(doc, capacity)
    assert result["chosen"], (
        "READY safe work plus free workers produced an EMPTY frontier. That "
        "is batch behaviour, and it is the defect this milestone closes.")
    assert len(result["chosen"]) == 6, "the frontier must be MAXIMAL, not 1"
    assert P.no_silent_idle(doc, capacity, result) == []


def test_the_audit_reports_a_defect_when_one_is_injected():
    """The headline assertion must be able to FAIL, or it proves nothing."""
    doc = make_plan([_light("aa-lane"), _light("bb-lane")])
    capacity = caps(worker_slots=4, live_workers=0)
    result = P.frontier(doc, capacity)

    # Forge exactly the defect: a ready task deferred for a worker slot
    # while slots were demonstrably free.
    forged = {"chosen": [], "chosen_tasks": [], "in_flight": [],
              "locks_held": {}, "slots": result["slots"],
              "not_chosen": [{"task_id": "aa-lane",
                              "reason": P.RESOURCE_BLOCKED,
                              "detail": "no free worker slot (0 live of 4)",
                              "priority": "P1", "avatar": "zyvrax"}]}
    violations = P.no_silent_idle(doc, capacity, forged)
    assert violations, "the no-silent-idle audit cannot detect a silent idle"
    assert any(v["task_id"] == "aa-lane" for v in violations)


def test_an_honest_empty_frontier_is_not_a_defect():
    """Idle is only a defect when the work was SAFE. Every task here is
    genuinely unavailable, so an empty frontier is the right answer."""
    doc = make_plan([
        _light("waits-on-gary", human_boundary=True),
        _light("waits-on-dep", depends_on=["done-lane"]),
        _light("done-lane", state="RUNNING"),
        _light("wrong-backend", backend="cursor"),
    ])
    capacity = caps(worker_slots=8, live_workers=0,
                    backends={"claude": True, "cursor": False})
    result = P.frontier(doc, capacity)
    assert result["chosen"] == []
    assert P.no_silent_idle(doc, capacity, result) == []


# ---- 2. every unselected task carries exactly one reason -----------------

def test_every_unselected_task_carries_exactly_one_known_reason():
    doc = make_plan([
        _light("chosen-one", priority="P0"),
        _light("gary-gate", human_boundary=True),
        _light("dependent", depends_on=["gary-gate"]),
        _light("no-backend", backend="cursor"),
        _heavy("heavy-a", "zyvrax"),
        _heavy("heavy-b", "kairo"),
        _light("stalled", state="PARTIAL"),
        _light("finished", state="INTEGRATED"),
        _light("in-flight", state="RUNNING"),
    ])
    capacity = caps(worker_slots=3, heavy_slots=1,
                    backends={"claude": True, "cursor": False})
    result = P.frontier(doc, capacity)

    assert P.reasons_are_complete(doc, result) == []
    seen = [r["task_id"] for r in result["not_chosen"]]
    assert len(seen) == len(set(seen)), "exactly one reason per task"
    for row in result["not_chosen"]:
        assert row["reason"] in P.NOT_CHOSEN_REASONS
        assert row["detail"], f"{row['task_id']} has a reason with no detail"

    reasons = {r["task_id"]: r["reason"] for r in result["not_chosen"]}
    assert reasons["gary-gate"] == P.HUMAN_BOUNDARY
    assert reasons["dependent"] == P.BLOCKED_DEPENDENCY
    assert reasons["no-backend"] == P.BACKEND_UNAVAILABLE
    assert reasons["stalled"] == P.NO_SAFE_WORK
    assert "finished" not in reasons and "in-flight" not in reasons


def test_a_deferred_task_is_never_silently_dropped():
    doc = make_plan([_light(f"lane-{i}") for i in range(6)])
    result = P.frontier(doc, caps(worker_slots=2))
    accounted = set(result["chosen"]) | {r["task_id"]
                                         for r in result["not_chosen"]}
    assert accounted == {t["task_id"] for t in doc["tasks"]}


# ---- 3. overlapping owned_paths are never co-scheduled -------------------

def test_two_tasks_with_overlapping_owned_paths_are_never_co_scheduled():
    doc = make_plan([
        _light("writer-a", owned_paths=["factory/avatar/", "docs/r3/"]),
        _light("writer-b", owned_paths=["factory/avatar/rig.py"]),
    ])
    result = P.frontier(doc, caps(worker_slots=8))
    assert result["chosen"] == ["writer-a"]
    row = result["not_chosen"][0]
    assert row["task_id"] == "writer-b"
    assert row["reason"] == P.RESOURCE_BLOCKED
    assert "overlaps" in row["detail"]


def test_containment_counts_in_both_directions():
    for a_paths, b_paths in (
            (["factory/"], ["factory/avatar/rig.py"]),
            (["factory/avatar/rig.py"], ["factory/"]),
            (["builds/_agents/x/"], ["builds/_agents/x/"]),
    ):
        doc = make_plan([_light("first", owned_paths=a_paths),
                         _light("second", owned_paths=b_paths)])
        result = P.frontier(doc, caps(worker_slots=8))
        assert len(result["chosen"]) == 1, (a_paths, b_paths)


def test_sibling_paths_that_merely_share_a_prefix_string_do_not_clash():
    """`factory/avatar` must not be read as containing `factory/avatars`."""
    doc = make_plan([_light("one", owned_paths=["factory/avatar/"]),
                     _light("two", owned_paths=["factory/avatars/"])])
    result = P.frontier(doc, caps(worker_slots=8))
    assert len(result["chosen"]) == 2


def test_a_running_lane_s_paths_are_held_too():
    doc = make_plan([
        _light("running-writer", state="RUNNING",
               owned_paths=["unity/Assets/"]),
        _light("would-clash", owned_paths=["unity/Assets/Zyvrax/"]),
    ])
    result = P.frontier(doc, caps(worker_slots=8))
    assert result["chosen"] == []
    assert result["not_chosen"][0]["reason"] == P.RESOURCE_BLOCKED


# ---- 4. SAFE HAVEN: the freed slot refills in the SAME cycle -------------

def test_a_deferred_heavy_task_frees_its_slot_for_a_light_one_same_cycle():
    """The belt, asserted rather than assumed.

    Two HEAVY lanes and measured headroom for one. The second HEAVY
    defers -- and the LIGHT lanes behind it must take the freed worker
    slots in THIS cycle, not the next one. A `break` in the frontier
    loop would turn one deferral into three idle workers, and the
    machine would look exactly as busy either way.
    """
    doc = make_plan([
        _heavy("zyvrax-blender", "zyvrax", priority="P0"),
        _heavy("kairo-blender", "kairo", priority="P0"),
        _light("kairo-face-topology", avatar="kairo", priority="P1"),
        _light("gumbo-quest-strategy", avatar="gumbo", priority="P2"),
        _light("licensing-docs", avatar="shared", priority="P3"),
    ])
    capacity = caps(worker_slots=4, live_workers=0, heavy_slots=1)
    result = P.frontier(doc, capacity)

    assert "zyvrax-blender" in result["chosen"]
    deferred = {r["task_id"]: r for r in result["not_chosen"]}
    assert "kairo-blender" in deferred
    assert deferred["kairo-blender"]["reason"] == P.RESOURCE_BLOCKED
    assert "HEAVY" in deferred["kairo-blender"]["detail"]

    # THE REFILL. Three light lanes take the remaining three slots now.
    assert result["chosen"] == ["zyvrax-blender", "kairo-face-topology",
                                "gumbo-quest-strategy", "licensing-docs"]
    assert result["slots"]["free_after"] == 0
    assert P.no_silent_idle(doc, capacity, result) == []


def test_the_deferred_heavy_task_did_not_consume_a_worker_slot():
    doc = make_plan([_heavy("heavy-one", "zyvrax"),
                     _heavy("heavy-two", "kairo"),
                     _light("light-one")])
    result = P.frontier(doc, caps(worker_slots=2, heavy_slots=1))
    assert result["chosen"] == ["heavy-one", "light-one"], (
        "the deferred heavy lane must not have eaten the slot the light "
        "lane needed")


def test_waiting_human_is_per_avatar_never_per_factory():
    """While Gary wears Zyvrax, Kairo and Gumbo keep moving."""
    doc = make_plan([
        _light("zyvrax-headset-test", avatar="zyvrax", human_boundary=True),
        _light("kairo-nix", avatar="kairo"),
        _light("gumbo-materials", avatar="gumbo"),
    ])
    result = P.frontier(doc, caps(worker_slots=4))
    assert result["chosen"] == ["kairo-nix", "gumbo-materials"]
    assert result["not_chosen"][0]["reason"] == P.HUMAN_BOUNDARY


# ---- 5. reconcile never re-readies integrated work -----------------------

def test_reconcile_never_re_readies_integrated_work():
    doc = make_plan([_light("already-merged", state="READY")])
    evidence = {"already-merged": {"integration_status": "integrated",
                                   "completion_commit": "b" * 40,
                                   "merged": True, "broker_status": "cleaned",
                                   "problems": []}}
    out = P.reconcile(doc, evidence=evidence)
    assert out["tasks"][0]["state"] == "INTEGRATED"
    assert P.ready(out) == []
    assert P.frontier(out, caps(worker_slots=8))["chosen"] == []


def test_reconcile_is_idempotent_over_integrated_work():
    doc = make_plan([_light("already-merged", state="INTEGRATED")])
    evidence = {"already-merged": {"integration_status": "integrated",
                                   "completion_commit": "b" * 40,
                                   "merged": True, "broker_status": "cleaned",
                                   "problems": []}}
    once = P.reconcile(doc, evidence=evidence)
    twice = P.reconcile(once, evidence=evidence)
    assert twice["tasks"][0]["state"] == "INTEGRATED"
    assert twice["transitions"] == []


def test_an_integrated_dependency_unblocks_its_dependants():
    doc = make_plan([_light("base-mesh", state="READY"),
                     _light("packaging", depends_on=["base-mesh"])])
    out = P.reconcile(doc, evidence={
        "base-mesh": {"integration_status": "integrated", "merged": True,
                      "completion_commit": "c" * 40, "broker_status": None,
                      "problems": []},
        "packaging": {"integration_status": None, "merged": None,
                      "completion_commit": None, "broker_status": None,
                      "problems": []}})
    states = {t["task_id"]: t["state"] for t in out["tasks"]}
    assert states == {"base-mesh": "INTEGRATED", "packaging": "READY"}


# ---- 6. per-avatar Blender locks -----------------------------------------

def test_two_avatars_blender_locks_are_independent():
    """Separate avatars' Blender writers are DISTINCT locks. They may run
    together when measured headroom allows, and are never globally
    serialised merely for both being Blender work."""
    doc = make_plan([_heavy("zyvrax-writer", "zyvrax"),
                     _heavy("kairo-writer", "kairo"),
                     _heavy("gumbo-writer", "gumbo")])
    result = P.frontier(doc, caps(worker_slots=8, heavy_slots=3))
    assert result["chosen"] == ["zyvrax-writer", "kairo-writer",
                                "gumbo-writer"]
    assert set(result["locks_held"]) == {"blender:zyvrax", "blender:kairo",
                                         "blender:gumbo"}


def test_one_avatar_can_never_hold_two_blender_locks():
    """One `.blend` gets exactly one canonical writer."""
    doc = make_plan([_heavy("zyvrax-writer-a", "zyvrax",
                            owned_paths=["builds/_agents/zw-a/"]),
                     _heavy("zyvrax-writer-b", "zyvrax",
                            owned_paths=["builds/_agents/zw-b/"])])
    result = P.frontier(doc, caps(worker_slots=8, heavy_slots=4))
    assert result["chosen"] == ["zyvrax-writer-a"]
    row = result["not_chosen"][0]
    assert row["reason"] == P.RESOURCE_BLOCKED
    assert "blender:zyvrax" in row["detail"]
    assert "zyvrax-writer-a" in row["detail"]


def test_headroom_still_caps_independent_locks():
    """Distinct locks are permission from the LOCK. Measured headroom is
    a separate, independent gate — never merely because the files differ."""
    doc = make_plan([_heavy("zyvrax-writer", "zyvrax"),
                     _heavy("kairo-writer", "kairo"),
                     _heavy("gumbo-writer", "gumbo")])
    result = P.frontier(doc, caps(worker_slots=8, heavy_slots=1))
    assert result["chosen"] == ["zyvrax-writer"]
    assert len(result["not_chosen"]) == 2
    assert all("HEAVY" in r["detail"] for r in result["not_chosen"])


def test_unity_and_blender_locks_on_one_avatar_are_different_resources():
    """Zyvrax packaging does not wait on the Unity SDK build."""
    doc = make_plan([
        task("zyvrax-unity", avatar="zyvrax", priority="P0",
             resource_profile={"class": "HEAVY", "locks": ["unity:zyvrax"]},
             owned_paths=["unity/Zyvrax/"]),
        task("zyvrax-package", avatar="zyvrax", priority="P0",
             resource_profile={"class": "LIGHT", "locks": []},
             owned_paths=["builds/_agents/z-package/"]),
        task("zyvrax-blender", avatar="zyvrax", priority="P1",
             resource_profile={"class": "HEAVY",
                               "locks": ["blender:zyvrax"]},
             owned_paths=["builds/_agents/z-blender/"]),
    ])
    result = P.frontier(doc, caps(worker_slots=8, heavy_slots=2))
    assert result["chosen"] == ["zyvrax-unity", "zyvrax-package",
                                "zyvrax-blender"]


# =========================================================================
# The scheduler itself: budget, wave synthesis, verification, one cycle.
#
# These live here rather than in a test_schedule.py because this lane does
# not own that path, and because everything below is the plumbing that
# makes the six properties above true of a REAL run rather than of a data
# structure.
# =========================================================================

import json                                              # noqa: E402
from pathlib import Path                                 # noqa: E402

import pytest                                            # noqa: E402

import broker                                            # noqa: E402
import manifest as af                                    # noqa: E402
import schedule as S                                     # noqa: E402
import wave as W                                         # noqa: E402


def _probe(ram_free=20000.0, vram_free=11834, live=0) -> dict:
    return {
        "utc": "2026-09-03T00:00:00Z",
        "cpu": {"logical": 32, "source": "os.cpu_count"},
        "ram": {"total_mb": 31922.8, "free_mb": ram_free, "used_pct": 40.0,
                "source": "GlobalMemoryStatusEx"},
        "vram": {"total_mib": 12227, "free_mib": vram_free, "used_mib": 23,
                 "gpu": "RTX 5070 Ti", "source": "nvidia-smi"},
        "processes": {"blender": 0, "unity": 0, "vrchat": 0,
                      "source": "tasklist"},
        "workers": {"live": live, "pids_alive": live, "tasks": [],
                    "by_status": {}, "source": "broker"},
    }


def _unmeasured_probe() -> dict:
    row = _probe()
    row["vram"] = {"total_mib": None, "free_mib": None, "used_mib": None,
                   "gpu": None, "source": "UNMEASURED", "why": "no driver"}
    return row


# ---- budget: measurement in, policy out ---------------------------------

def test_budget_derives_heavy_slots_from_the_tighter_of_ram_and_vram():
    budgeted = S.budget(_probe(ram_free=20000.0, vram_free=11834))
    assert budgeted["heavy_slots"] == min(20000 // S.HEAVY_RAM_MB,
                                          11834 // S.HEAVY_VRAM_MIB)
    assert "min(ram" in budgeted["why"]["heavy_slots"]


def test_unmeasured_vram_fails_closed_for_heavy_and_open_for_light():
    """A false RESOURCE_BLOCKED on light work would be the very defect the
    VRAM ban exists to prevent. Refusing HEAVY work over an unreadable GPU
    is a different and correct call."""
    budgeted = S.budget(_unmeasured_probe())
    assert budgeted["heavy_slots"] == 0
    assert budgeted["worker_slots"] == S.DEFAULT_MAX_WORKERS

    doc = make_plan([_heavy("blender-lane", "zyvrax"), _light("python-lane")])
    result = P.frontier(doc, budgeted)
    assert result["chosen"] == ["python-lane"]
    assert P.no_silent_idle(doc, budgeted, result) == []


def test_budget_counts_in_flight_heavy_lanes_from_the_plan():
    doc = make_plan([_heavy("running-heavy", "zyvrax", state="RUNNING"),
                     _heavy("next-heavy", "kairo")])
    assert S.budget(_probe(), doc)["live_heavy"] == 1


def test_budget_never_invents_a_live_worker_count():
    row = _probe()
    row["workers"] = {"live": None, "source": "UNMEASURED"}
    assert S.budget(row)["live_workers"] == 0


# ---- wave synthesis ------------------------------------------------------

def _repo_with_plan(tmp_path, tasks, plan_id="sched-test"):
    from test_af_wave import make_repo, write_wave        # noqa: PLC0415
    repo = make_repo(tmp_path)
    write_wave(repo, [], wave_id="template-carrier")
    (repo / "agents" / "plans").mkdir(parents=True, exist_ok=True)
    doc = make_plan(tasks, plan_id=plan_id)
    doc["prompt_template"] = "agents/waves/worker.template.md"
    doc["smoke_prompt_template"] = "agents/waves/smoke.template.md"
    doc["protocol_doc"] = "docs/protocol.md"
    doc["launchers"] = {"claude": str(repo / "stub-launcher.cmd"),
                        "cursor": str(repo / "cursor-agent.cmd")}
    (repo / "agents" / "plans" / (plan_id + ".json")).write_text(
        json.dumps(doc, indent=2), encoding="utf-8")
    return repo, doc


def test_a_synthesized_wave_validates_against_the_real_wave_schema(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("lane-one"),
                                           _light("lane-two")])
    synth = S.synthesize_wave(doc, doc["tasks"], "claude", "20260903t0000z",
                              repo)
    assert Path(synth["path"]).is_file()
    assert synth["wave_id"].startswith(S.SYNTHESIZED_PREFIX)
    assert W.validate_wave(synth["doc"], repo) == []
    assert [lane["task_id"] for lane in synth["doc"]["lanes"]] == \
        ["lane-one", "lane-two"]
    for lane in synth["doc"]["lanes"]:
        assert 1 <= len(lane["label"]) <= 16, "the wave schema caps labels"


def test_a_synthesized_wave_is_loadable_by_the_wave_fabric(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("lane-one")])
    synth = S.synthesize_wave(doc, doc["tasks"], "claude", "run1", repo)
    loaded = W.load_wave(synth["wave_id"], repo)
    assert loaded["wave_id"] == synth["wave_id"]


def test_a_dry_run_synthesis_writes_no_file(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("lane-one")])
    synth = S.synthesize_wave(doc, doc["tasks"], "claude", "run1", repo,
                              dry_run=True)
    assert not Path(synth["path"]).exists() and synth["written"] is False


def test_synthesis_refuses_more_lanes_than_a_wave_may_hold(tmp_path):
    tasks = [_light("lane-%02d" % i) for i in range(13)]
    repo, doc = _repo_with_plan(tmp_path, tasks)
    with pytest.raises(S.ScheduleError, match="at most 12"):
        S.synthesize_wave(doc, doc["tasks"], "claude", "run1", repo)


def test_synthesis_refuses_a_backend_with_no_declared_launcher(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("lane-one")])
    doc["launchers"] = {"claude": str(repo / "stub-launcher.cmd")}
    with pytest.raises(S.ScheduleError, match="no launcher"):
        S.synthesize_wave(doc, doc["tasks"], "cursor", "run1", repo)


def test_synthesis_refuses_an_empty_frontier(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("lane-one")])
    with pytest.raises(S.ScheduleError, match="empty wave"):
        S.synthesize_wave(doc, [], "claude", "run1", repo)


def test_the_cursor_wave_never_carries_claude_only_flags(tmp_path):
    """af-w2 died instantly on `unknown option '--verbose'` because one
    argv shape was emitted for every launcher. A synthesized wave must
    reach `worker_argv` in a shape that keeps the two apart."""
    repo, doc = _repo_with_plan(tmp_path, [_light("lane-one",
                                                  backend="cursor")])
    synth = S.synthesize_wave(doc, doc["tasks"], "cursor", "run1", repo)
    argv = W.worker_argv(synth["doc"], str(repo))
    assert "--verbose" not in argv and "--permission-prompts" not in argv
    assert "--print" in argv and "--workspace" in argv

    claude = S.synthesize_wave(doc, doc["tasks"], "claude", "run2", repo)
    claude_argv = W.worker_argv(claude["doc"], str(repo))
    assert "--permission-prompts" in claude_argv and "none" in claude_argv


# ---- verification of a finished lane ------------------------------------

def _finished_repo(tmp_path, result_doc=None, extra_file=None):
    from test_af_wave import (_conforming_result, _git,   # noqa: PLC0415
                              make_repo, make_task)
    repo = make_repo(tmp_path)
    task_id = "sched-lane"
    make_task(repo, task_id)
    broker.prepare(task_id, repo)
    m = af.load_manifest(broker.find_manifest_path(task_id, repo))
    namespace = repo / m["output_namespace"]
    namespace.mkdir(parents=True, exist_ok=True)
    (namespace / "result.json").write_text(json.dumps(
        result_doc if result_doc is not None
        else _conforming_result(task_id), indent=2), encoding="utf-8")
    worktree = repo / m["worktree_path"]
    owned = worktree / ("factory/" + task_id + ".py")
    owned.parent.mkdir(parents=True, exist_ok=True)
    owned.write_text("x = 1\n", encoding="utf-8")
    if extra_file:
        rogue = worktree / extra_file
        rogue.parent.mkdir(parents=True, exist_ok=True)
        rogue.write_text("trespass\n", encoding="utf-8")
    _git(worktree, "add", "-A")
    _git(worktree, "commit", "-q", "-m", "work")
    return repo, task_id, worktree


def test_a_delivered_in_scope_lane_is_accepted(tmp_path):
    repo, task_id, _ = _finished_repo(tmp_path)
    broker.finish(task_id, repo)
    row = S.verify_task(task_id, repo)
    assert row["verdict"] == S.ACCEPT, row
    assert row["scope_violations"] == [] and row["outcome"] == "DELIVERED"


def test_a_lane_that_wrote_outside_its_owned_paths_is_rejected(tmp_path):
    """The lane's own report says DELIVERED. The DIFF decides."""
    from test_af_wave import _git                         # noqa: PLC0415
    repo, task_id, worktree = _finished_repo(tmp_path,
                                             extra_file="specs/stolen.json")
    commit = _git(worktree, "rev-parse", "HEAD")
    m, path = broker.load_task(task_id, repo)
    m["completion_commit"] = commit
    path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    state = broker.read_state(m, repo)
    state["status"] = "finished"
    state["completion"] = {"commit": commit}
    broker._write_state(state, m, repo)

    row = S.verify_task(task_id, repo)
    assert row["verdict"] == S.REJECT
    assert "specs/stolen.json" in " ".join(row["scope_violations"])


def test_a_lane_still_in_flight_is_held_not_judged(tmp_path):
    repo, task_id, _ = _finished_repo(tmp_path)
    row = S.verify_task(task_id, repo)
    assert row["verdict"] == S.HOLD and "in flight" in " ".join(row["reasons"])


def test_a_lane_whose_required_output_vanished_is_partial(tmp_path):
    repo, task_id, _ = _finished_repo(tmp_path)
    broker.finish(task_id, repo)
    m = af.load_manifest(broker.find_manifest_path(task_id, repo))
    (repo / m["required_outputs"][0]).unlink()
    row = S.verify_task(task_id, repo)
    assert row["verdict"] == S.PARTIAL and row["missing_outputs"]


def test_an_unanswerable_diff_is_never_read_as_a_clean_one(tmp_path):
    repo, task_id, _ = _finished_repo(tmp_path)
    broker.finish(task_id, repo)
    # The BROKER STATE is the authoritative completion record and
    # outranks the manifest field, so the fault is injected there.
    m, path = broker.load_task(task_id, repo)
    state = broker.read_state(m, repo)
    state["completion"]["commit"] = "0" * 40   # a commit that does not exist
    broker._write_state(state, m, repo)
    m["completion_commit"] = "0" * 40
    path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    row = S.verify_task(task_id, repo)
    assert row["verdict"] != S.ACCEPT
    assert "unanswerable" in " ".join(row["reasons"])


def test_collect_folds_verdicts_into_the_plan_and_releases_the_lock(tmp_path):
    doc = make_plan([_heavy("sched-lane", "zyvrax", state="VERIFYING")])
    repo, task_id, _ = _finished_repo(tmp_path)
    broker.finish(task_id, repo)

    out = S.collect(doc, repo)
    assert out["plan"]["tasks"][0]["state"] == "ACCEPTED"
    # the lock is free the moment the task leaves the in-flight states
    assert P.frontier(out["plan"], caps())["locks_held"] == {}


# ---- one cycle, end to end ----------------------------------------------

def test_a_dry_cycle_launches_nothing_and_explains_every_slot(tmp_path):
    tasks = [_light("cycle-one", priority="P0"),
             _light("cycle-two", priority="P1", backend="cursor"),
             _light("cycle-gate", human_boundary=True),
             _light("cycle-dep", depends_on=["cycle-gate"])]
    repo, doc = _repo_with_plan(tmp_path, tasks)

    payload = S.cycle("sched-test", repo, dry_run=True, probe=_probe(),
                      max_workers=4)

    assert payload["dry_run"] is True
    assert payload["launched"] == []
    assert all(not w["written"] for w in payload["waves"])
    assert sorted(payload["frontier"]["chosen"]) == ["cycle-one", "cycle-two"]
    assert payload["audit"]["no_silent_idle"] == []
    assert payload["audit"]["reason_completeness"] == []
    assert payload["problems"] == []

    # one wave per backend, never one wave carrying two launchers
    assert sorted(w["backend"] for w in payload["waves"]) == ["claude",
                                                             "cursor"]
    for row in payload["waves"]:
        assert not Path(row["path"]).exists(), "a dry run wrote a wave file"


def test_a_dry_cycle_writes_no_fleet_file_either(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("cycle-one")])
    S.cycle("sched-test", repo, dry_run=True, probe=_probe())
    assert not (repo / S.FLEET_NAMESPACE / S.FLEET_FILE).exists()


def test_a_cycle_that_does_not_launch_still_records_the_fleet(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("cycle-one")])
    payload = S.cycle("sched-test", repo, probe=_probe(), do_launch=False)
    written = json.loads(
        (repo / S.FLEET_NAMESPACE / S.FLEET_FILE).read_text(encoding="utf-8"))
    assert written["run_id"] == payload["run_id"]
    assert [row["task"] for row in written["fleet"]] == ["cycle-one"]
    assert payload["launched"] == []


def test_the_fleet_row_answers_why_a_slot_is_idle(tmp_path):
    tasks = [_light("fleet-one"), _light("fleet-gate", human_boundary=True),
             _heavy("fleet-heavy", "zyvrax")]
    repo, doc = _repo_with_plan(tmp_path, tasks)
    probe = _unmeasured_probe()
    budgeted = S.budget(probe, doc, max_workers=4)
    result = P.frontier(doc, budgeted)
    rows = {row["task"]: row for row in S.fleet_rows(doc, result, probe)}

    assert set(rows) == {"fleet-one", "fleet-gate", "fleet-heavy"}
    assert rows["fleet-one"]["blocked_reason"] is None
    assert rows["fleet-gate"]["blocked_reason"] == P.HUMAN_BOUNDARY
    assert rows["fleet-heavy"]["blocked_reason"] == P.RESOURCE_BLOCKED
    assert rows["fleet-heavy"]["blocked_detail"]
    for row in rows.values():
        for key in ("backend", "avatar", "task", "priority",
                    "resource_class", "status"):
            assert row[key] is not None, key


def test_fleet_json_is_written_where_the_lead_can_find_it(tmp_path):
    path = S.write_fleet({"utc": "2026-09-03T00:00:00Z", "fleet": []},
                         tmp_path)
    assert path == tmp_path / S.FLEET_NAMESPACE / S.FLEET_FILE
    assert json.loads(path.read_text(encoding="utf-8"))["fleet"] == []


def test_run_stops_at_a_human_boundary_rather_than_spinning(tmp_path):
    repo, doc = _repo_with_plan(tmp_path, [_light("only-gate",
                                                  human_boundary=True)])
    slept = []
    report = S.run("sched-test", repo, dry_run=True, max_cycles=10,
                   sleep=slept.append)
    assert report["cycles"] == 1, "a human boundary is not something to poll"
    assert slept == []
    assert report["stopped_because"] == "human_boundary"


def test_the_cli_refuses_a_plan_that_does_not_validate(tmp_path, capsys):
    repo, doc = _repo_with_plan(tmp_path, [_light("cycle-one")])
    broken = json.loads(
        (repo / "agents" / "plans" / "sched-test.json").read_text("utf-8"))
    broken["tasks"][0]["priority"] = "URGENT"
    (repo / "agents" / "plans" / "sched-test.json").write_text(
        json.dumps(broken, indent=2), encoding="utf-8")
    assert S.main(["--repo-root", str(repo), "plan", "sched-test"]) == 1
    assert "priority" in capsys.readouterr().out
