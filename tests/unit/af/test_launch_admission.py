"""A limit the launcher does not consult is a limit that does not exist.

The frontier's memory arithmetic was correct and `af-wave launch` never
asked it. Codex proved it the only way that counts: a mocked launch
reached `_spawn` with **zero calls** to the memory probe. Every test
before that one exercised the helper, and the helper was fine.

That is the same shape as the two defects one layer up -- a correct
measurement nothing downstream consumed -- and it is the one that costs
a fleet, because this is the boundary where processes actually start.

The tests here drive `wave.launch()` itself, with `_spawn` mocked so
nothing is really started, and assert on what the launcher DID: how many
processes it created and how many times it asked.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.af import wave as W


class _FakeProc:
    def __init__(self, pid):
        self.pid = pid

    def poll(self):
        return None


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    """A launch that plans three lanes and spawns nothing real."""
    spawned, probes = [], []

    def fake_spawn(argv, prompt, out, err, repo_root, wave_id):
        spawned.append(argv)
        return _FakeProc(1000 + len(spawned))

    monkeypatch.setattr(W, "_spawn", fake_spawn)
    monkeypatch.setattr(W, "_image_name", lambda pid: "fake.exe")
    monkeypatch.setattr(W, "_write_record", lambda *a, **k: None)
    monkeypatch.setattr(W, "_write_result", lambda *a, **k: None)
    monkeypatch.setattr(W, "_arm_kill_notice", lambda wave_id: None)
    monkeypatch.setattr(W, "refuse_if_worker", lambda: None)

    # `launch` builds its plan inline from `preflight`, so the seam is
    # there rather than at a plan builder. Three lanes, real shape.
    lanes = [{"task_id": f"lane-{i}", "label": f"L{i}",
              "worktree_abs": str(tmp_path / f"wt{i}"),
              "manifest": {"worktree_path": f"worktrees/lane-{i}",
                           "branch": f"agents/lane-{i}",
                           "base_sha": "0" * 40}}
             for i in range(3)]
    wave = {"wave_id": "w", "milestone": "M", "project_id": "p",
            "stagger_seconds": 0, "lanes": [], "board_refresh_seconds": 1}

    monkeypatch.setattr(W, "load_wave", lambda wid, root=None: wave)
    monkeypatch.setattr(W, "new_run_id", lambda: "RUN")
    monkeypatch.setattr(W, "run_dir", lambda w, r, root=None: tmp_path)
    monkeypatch.setattr(W, "build_prompt",
                        lambda *a, **k: "a prompt")
    monkeypatch.setattr(W, "worker_argv", lambda *a, **k: ["cmd"])

    def probe():
        probes.append(1)
        return probe.value

    probe.value = (0, "no memory")
    monkeypatch.setattr("tools.af.frontier.memory_admits",
                        lambda *a, **k: probe())
    return {"spawned": spawned, "probes": probes, "lanes": lanes,
            "wave": wave, "probe": probe, "tmp": tmp_path}


def _run(monkeypatch, launcher, admits, wait=False):
    """Drive launch() with a preflight that passes and a given budget.

    `wait` is a parameter because the two modes computed `ok` from
    DIFFERENT expressions, and only one of them was tested.
    """
    launcher["probe"].value = (admits, f"synthetic budget {admits}")
    monkeypatch.setattr(
        W, "preflight",
        lambda *a, **k: {"ok": True, "problems": [],
                         "lanes": list(launcher["lanes"])})
    if wait:
        # `_wait` polls real processes and draws a board; neither is what
        # is under test. It marks every worker exited cleanly, which is
        # the BEST case for the bug -- a launch that refused everything
        # must still report failure even when nothing it started failed.
        def fake_wait(wave, root, result, procs, rd, started, board):
            for worker, _proc in procs:
                worker["exit"] = 0
                worker["status"] = "EXITED"
        monkeypatch.setattr(W, "_wait", fake_wait)
    return W.launch("w", repo_root=launcher["tmp"], wait=wait, board=False)


# =====================================================================
# the regression Codex asked for
# =====================================================================

def test_no_worker_is_spawned_under_low_memory(monkeypatch, launcher):
    """THE NEGATIVE FIXTURE: budget zero, and nothing starts."""
    result = _run(monkeypatch, launcher, admits=0)

    assert launcher["spawned"] == [], (
        "a worker was spawned with a memory budget of zero -- this is "
        "the exact path that reached _spawn without asking")
    assert launcher["probes"], "the launcher never asked about memory"
    assert result["ok"] is False
    assert result["refused_for_memory"] == ["lane-0"]


def test_the_positive_control_spawns_every_planned_lane(monkeypatch,
                                                        launcher):
    """Refusing everything would satisfy the test above and fix nothing."""
    result = _run(monkeypatch, launcher, admits=10)

    assert len(launcher["spawned"]) == 3
    assert result["ok"] is True
    assert [row["admitted"] for row in result["admission"]] == [True] * 3


def test_already_started_workers_are_charged_against_the_budget(
        monkeypatch, launcher):
    """A budget of two admits two, not three.

    The probe reads free memory NOW, and a worker spawned two seconds
    ago has not grown into its footprint. Asking the machine alone would
    admit the same headroom repeatedly and oversubscribe inside one wave
    -- which is how a launch that respects a limit still causes the
    thing the limit exists to prevent.
    """
    result = _run(monkeypatch, launcher, admits=2)

    assert len(launcher["spawned"]) == 2, (
        "a static budget of 2 must admit exactly 2, however free the "
        "machine still looks after the first two started")
    assert result["ok"] is False
    assert result["refused_for_memory"] == ["lane-2"]
    charged = [row["already_started"] for row in result["admission"]]
    assert charged == [0, 1, 2]


def test_the_launcher_asks_once_per_lane(monkeypatch, launcher):
    """Asked per spawn, not once for the wave.

    Memory moves while a wave is starting -- the stagger exists because
    of it -- so a single reading taken before the first lane would be
    stale by the third.
    """
    _run(monkeypatch, launcher, admits=10)
    assert len(launcher["probes"]) == 3


def test_an_unanswerable_probe_admits_nothing(monkeypatch, launcher):
    """FAILS CLOSED at the boundary where being wrong costs a fleet."""
    def explode(*a, **k):
        raise RuntimeError("no probe here")

    monkeypatch.setattr("tools.af.frontier.memory_admits", explode)
    monkeypatch.setattr(
        W, "preflight",
        lambda *a, **k: {"ok": True, "problems": [],
                         "lanes": list(launcher["lanes"])})
    with pytest.raises(RuntimeError):
        # the helper re-raises nothing it cannot classify; what matters
        # is that no process was created before the failure
        W.launch("w", repo_root=launcher["tmp"], wait=False, board=False)
    assert launcher["spawned"] == []


def test_admission_is_recorded_not_only_enforced(monkeypatch, launcher):
    """A refusal nobody can read afterwards is hard to trust.

    Each decision carries the lane, how many were already started, and
    the budget line that produced it.
    """
    result = _run(monkeypatch, launcher, admits=1)
    rows = result["admission"]
    assert len(rows) == 2, "one admitted, one refused, then it stops"
    assert rows[0]["admitted"] is True
    assert rows[1]["admitted"] is False
    assert "already started" in rows[1]["why"]
    assert json.dumps(rows), "the record must be serialisable"


# =====================================================================
# the matrix: zero / partial / complete, in BOTH wait modes
# =====================================================================
#
# `wait=True` computed `ok` as `all(w["exit"] == 0 for w in workers)`.
# `all([])` is True, so a launch that admitted ZERO workers reported
# ok:True and overwrote its own memory refusal with a vacuous truth. The
# `--no-wait` branch never had it, because it also requires
# len(workers) == len(plan) -- so the bug lived in exactly the mode
# nobody tested.
#
# Refused is not "no workers failed". It is "the wave did not start".

@pytest.mark.parametrize("wait", [False, True], ids=["no-wait", "wait"])
def test_zero_admission_is_not_ok_in_either_mode(monkeypatch, launcher,
                                                 wait):
    """THE VACUOUS TRUTH, in the mode that had it and the one that did not."""
    result = _run(monkeypatch, launcher, admits=0, wait=wait)

    assert launcher["spawned"] == []
    assert result["ok"] is False, (
        "all([]) is True; a wave that started nothing is not a wave that "
        "succeeded")
    assert result["refused_for_memory"] == ["lane-0"]


@pytest.mark.parametrize("wait", [False, True], ids=["no-wait", "wait"])
def test_partial_admission_is_not_ok_in_either_mode(monkeypatch, launcher,
                                                    wait):
    """Two of three started and every one of them exited cleanly.

    The clean exits are the trap: under `wait=True` the old expression
    saw two zeros and said the wave was fine, while a third lane was
    refused for memory and never ran.
    """
    result = _run(monkeypatch, launcher, admits=2, wait=wait)

    assert len(launcher["spawned"]) == 2
    assert result["ok"] is False
    assert result["refused_for_memory"] == ["lane-2"]


@pytest.mark.parametrize("wait", [False, True], ids=["no-wait", "wait"])
def test_complete_admission_is_ok_in_either_mode(monkeypatch, launcher,
                                                 wait):
    """The positive control. Refusing everything would pass the two above."""
    result = _run(monkeypatch, launcher, admits=10, wait=wait)

    assert len(launcher["spawned"]) == 3
    assert result["ok"] is True
    assert "refused_for_memory" not in result
