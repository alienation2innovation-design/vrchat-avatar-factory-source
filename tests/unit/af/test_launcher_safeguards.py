"""A killed launcher must leave evidence, not just stop.

WHY THIS EXISTS. `wave.launch` does not return when the workers start:
it renders a live board and blocks for the LIFETIME OF THE LANES. On
2026-09-08 the Lead ran it under a 280-second timeout twice, and both
fleets were killed at 4:29 and 4:30 with every lane still RUNNING.

The damage is not corruption -- the lanes stay `prepared` and relaunch
cleanly -- it is AMBIGUITY. A fleet killed by its launcher looks, from
every artifact, exactly like a fleet that never started. That is what
let the same mistake happen twice in one session.
"""
from __future__ import annotations

import inspect

from tools.af import wave as W


def test_the_launcher_says_it_blocks():
    """The warning is repo-backed, not a habit someone has to remember."""
    notice = W.LAUNCH_BLOCKS_NOTICE
    assert "BLOCKS" in notice
    assert "timeout" in notice.lower()
    # It must say what to do instead, or it is only a complaint.
    assert "ackground" in notice


def test_the_notice_is_written_into_every_launch_record():
    """So a run that was killed can be diagnosed from its own record."""
    source = inspect.getsource(W.launch)
    assert '"launcher_notice": LAUNCH_BLOCKS_NOTICE' in source


def test_a_kill_notice_is_armed_before_any_worker_is_spawned():
    """Armed on the non-dry-run path, beside the worker refusal.

    Order matters: arming it after the workers start would leave the
    window that actually got hit.
    """
    source = inspect.getsource(W.launch)
    assert "_arm_kill_notice(wave_id)" in source
    armed = source.index("_arm_kill_notice(wave_id)")
    spawned = source.index("plan.append")
    assert armed < spawned


def test_arming_never_raises_when_signals_are_unavailable():
    """Best-effort by design.

    A launcher that refused to start because it could not install a
    handler would be worse than one that cannot explain its own death.
    Called here on whatever thread pytest provides.
    """
    W._arm_kill_notice("af-r14-test-only")


def test_the_kill_notice_names_the_lane_state_so_nobody_cleans_up():
    """A killed fleet needs a RELAUNCH, not a cleanup.

    `prepare` refuses a lane that already has broker state, and
    `cleanup` then leaves it unpreparable -- so "tidying up" after a
    kill costs more than the kill did.
    """
    source = inspect.getsource(W._arm_kill_notice).lower()
    # Checked as separate tokens: the message is wrapped across source
    # lines, so a contiguous-phrase assertion would be testing the line
    # width rather than the wording.
    assert "prepared" in source
    assert "relaunched" in source
    assert "lane" in source and "failure" in source
