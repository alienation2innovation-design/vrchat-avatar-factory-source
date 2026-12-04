"""THE invariant, against the real ledger, under real processes.

Lane F proved `submit_count <= 1` against `chaos.ReferenceLedger` — its
own stand-in — and reported, correctly, that it had not tested the
shipped ledger. It could not: lanes are isolated and
`factory/generation/ledger.py` did not exist in lane F's worktree.

This is the Lead's re-pointing, and it is the assertion the whole wave
exists to support:

    two processes, one AUTHORIZED slot, released together
    ==> EXACTLY ONE paid POST

The count comes from a shared append-only log written INSIDE the
driver's `submit` — the thing that would actually cost money — not from
either child's report of what it believes it did.

It is deliberately NOT `blender`-marked: nothing here needs Blender, so
skipping it on a machine without one would remove the wave's central
proof for the exact reason it must never be removed.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
CHILD = HERE / "real_ledger_child.py"

sys.path.insert(0, str(REPO_ROOT)) if str(REPO_ROOT) not in sys.path else None

from factory.generation.ledger import CampaignLedger      # noqa: E402
from factory.generation.remote_contract import (          # noqa: E402
    RemoteState,
    SpendAuthorization,
)

sys.path.insert(0, str(HERE))
from real_ledger_child import (                           # noqa: E402
    CAMPAIGN_ID,
    SLOT_ID,
    TOKEN,
    make_slot,
)

ROUNDS = 6


def _prepare_and_authorize(root: Path) -> None:
    """Get the slot to AUTHORIZED before the children are released.

    This is the state the finding is about: both processes find a slot
    that is legitimately ready to be paid for.
    """
    ledger = CampaignLedger(CAMPAIGN_ID, root=root)
    slot = make_slot()
    grant = SpendAuthorization(
        campaign_id=CAMPAIGN_ID, granted_by="race", max_tasks=1,
        granted_utc="2026-08-30T00:00:00Z", confirm_token_supplied=TOKEN)
    with ledger.lock(timeout=30.0, owner="setup"):
        ledger.prepare(slot, ordered_view_ids=["figure_front"])
        ledger.grant_spend(grant, expected_confirm_token=TOKEN,
                           batch_limit=1)
        ledger.authorize(SLOT_ID, authorization=grant,
                         expected_confirm_token=TOKEN, batch_limit=1)
    record = ledger.read(SLOT_ID)
    assert record.state is RemoteState.AUTHORIZED, record.state


def _race_once(workdir: Path) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    root = workdir / "ledger"
    barrier = workdir / "barrier.marker"
    post_log = workdir / "posts.log"
    post_log.write_bytes(b"")
    _prepare_and_authorize(root)

    children = [
        subprocess.Popen(
            [sys.executable, str(CHILD), "--root", str(root),
             "--barrier", str(barrier), "--post-log", str(post_log)],
            cwd=str(REPO_ROOT), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
        for _ in range(2)]

    time.sleep(0.6)                 # let both reach the barrier
    barrier.write_text("go", encoding="utf-8")

    outputs = []
    for child in children:
        try:
            out, err = child.communicate(timeout=120)
        except subprocess.TimeoutExpired:             # pragma: no cover
            child.kill()
            out, err = child.communicate()
        outputs.append({"code": child.returncode,
                        "out": (out or "").strip(),
                        "err": (err or "").strip()[-400:]})

    posts = [line for line in
             post_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    ledger = CampaignLedger(CAMPAIGN_ID, root=root)
    record = ledger.read(SLOT_ID)
    return {
        "posts": len(posts),
        "children": outputs,
        "crashed": sum(1 for o in outputs if o["code"] != 0),
        "final_state": record.state.value,
        "submit_attempts": record.submit_attempts,
    }


@pytest.fixture(scope="module")
def race(tmp_path_factory) -> dict:
    base = tmp_path_factory.mktemp("real_ledger_race")
    rounds = [_race_once(base / f"round-{i}") for i in range(ROUNDS)]
    report = {
        "what": ("two processes released together onto one AUTHORIZED "
                 "slot of the REAL factory.generation.ledger"),
        "subject_under_test": "factory.generation.ledger.CampaignLedger",
        "rounds": rounds,
        "worst_post_count": max(r["posts"] for r in rounds),
        "rounds_that_paid_twice": sum(1 for r in rounds if r["posts"] > 1),
        "rounds_that_paid_nothing": sum(1 for r in rounds if r["posts"] == 0),
        "children_that_crashed": sum(r["crashed"] for r in rounds),
    }
    (base / "real_ledger_race.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def test_two_processes_never_pay_twice(race):
    """ABSOLUTE. This is the assertion the wave exists to support."""
    assert race["rounds_that_paid_twice"] == 0, race["rounds"]
    assert race["worst_post_count"] <= 1, race["rounds"]


def test_the_race_actually_paid_once(race):
    """A run where nobody paid would satisfy the assertion above while
    proving nothing, so the other side is asserted too."""
    assert race["worst_post_count"] == 1, race["rounds"]
    assert race["rounds_that_paid_nothing"] == 0, race["rounds"]


def test_the_loser_is_refused_rather_than_crashing(race):
    """The losing child must be told why, not die on a lock error.

    Lane F measured 8 crashed children in the unlocked arm of its own
    harness. A crash is survivable but it is not the design: the second
    process should be REFUSED, in words, by the spend gate.
    """
    assert race["children_that_crashed"] == 0, race["rounds"]
    for round_ in race["rounds"]:
        outs = [c["out"] for c in round_["children"]]
        assert sum(1 for o in outs if o.startswith("SUBMITTED")) == 1, outs
        assert sum(1 for o in outs
                   if o.startswith(("REFUSED", "LEDGER_REFUSED"))) == 1, outs


def test_the_record_agrees_with_the_transcript(race):
    """The ledger's own count must match what the driver actually did.

    A record claiming 1 while the log holds 2 would be the worst
    outcome of all: a silent overspend with a clean audit trail.
    """
    for round_ in race["rounds"]:
        assert round_["submit_attempts"] == round_["posts"] == 1, round_
        assert round_["final_state"] == RemoteState.SUBMITTED.value, round_
