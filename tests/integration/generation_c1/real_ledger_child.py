"""One child process trying to spend on one slot, against the REAL ledger.

Lane F measured the double-payment against its own ``ReferenceLedger``,
which is a stand-in it wrote to have something to attack. That was the
right call for an isolated lane and it is NOT the claim Gary asked for.
This child drives ``factory.generation.ledger`` itself.

Every child:

  1. opens the same campaign directory;
  2. waits on a barrier file so the overlap is real rather than left to
     process-start jitter;
  3. takes the campaign lock and calls ``submit`` exactly once;
  4. appends one line to a shared POST log **from inside the driver**,
     using ``O_APPEND``, so the count comes from the thing that would
     have cost money and not from the child's opinion of what it did.

Run standalone, never imported by the suite: a race needs real
processes, and a thread pool in one interpreter would share the
in-process lock and prove nothing.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# remove-then-insert: PYTHONPATH on this machine lists the main repo AND
# every worktree, so the usual `if x not in sys.path` idiom is a silent
# no-op that can import somebody else's copy. See lane F's finding.
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.generation.ledger import (            # noqa: E402
    CampaignLedger,
    LedgerError,
)
from factory.generation.remote_contract import (   # noqa: E402
    CandidateSlot,
    RemoteState,
    SpendAuthorization,
    SubmissionPlan,
    SubmissionReceipt,
    SpendRefused,
)

CAMPAIGN_ID = "race-campaign"
SLOT_ID = "race-slot"
TOKEN = "RACE-TOKEN"
SHA = "a" * 64


def make_slot() -> CandidateSlot:
    return CandidateSlot(
        campaign_id=CAMPAIGN_ID, slot_id=SLOT_ID, provider="fixture",
        policy_id="race-policy", policy_version="1.0.0", policy_digest=SHA,
        reference_pack_digest="b" * 64, ordered_view_digests=("c" * 64,),
        subject="full_figure", mode="multi_view", seed=7)


class CountingDriver:
    """A driver whose ``submit`` is the thing that would cost money.

    It appends to the shared log with ``O_APPEND`` before returning, so
    a duplicate payment is recorded even if the child is killed
    immediately afterwards. Under-counting would flatter the result;
    this can only over-count, which is the safe direction for a test
    whose job is to catch a second charge.
    """

    provider_name = "fixture"

    def __init__(self, post_log: Path) -> None:
        self.post_log = post_log

    def submit(self, plan: SubmissionPlan) -> SubmissionReceipt:
        line = f"{os.getpid()} {plan.slot.slot_id}\n".encode()
        handle = os.open(self.post_log, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        try:
            os.write(handle, line)
        finally:
            os.close(handle)
        # A real vendor takes a moment to answer. Without this the
        # window the race needs barely exists.
        time.sleep(0.15)
        return SubmissionReceipt(
            remote_task_id=f"task-{os.getpid()}",
            submitted_utc="2026-08-30T00:00:00Z",
            http_status=200, endpoint_key="multi-image-to-3d")

    def retrieve(self, remote_task_id):               # pragma: no cover
        raise AssertionError("this race never polls")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--barrier", required=True)
    parser.add_argument("--post-log", required=True)
    args = parser.parse_args()

    barrier = Path(args.barrier)
    post_log = Path(args.post_log)
    slot = make_slot()

    ledger = CampaignLedger(CAMPAIGN_ID, root=Path(args.root))
    driver = CountingDriver(post_log)
    plan = SubmissionPlan(slot=slot, endpoint_key="multi-image-to-3d",
                          payload={"ai_model": "x"}, images=(b"\x00",))
    grant = SpendAuthorization(
        campaign_id=CAMPAIGN_ID, granted_by="race", max_tasks=1,
        granted_utc="2026-08-30T00:00:00Z", confirm_token_supplied=TOKEN)

    # Both children arrive here, then are released together.
    deadline = time.monotonic() + 30.0
    while not barrier.is_file() and time.monotonic() < deadline:
        time.sleep(0.01)

    try:
        with ledger.lock(timeout=30.0, owner=f"pid-{os.getpid()}"):
            ledger.submit(slot=slot, plan=plan, driver=driver,
                          authorization=grant,
                          expected_confirm_token=TOKEN,
                          api_key_present=True, batch_limit=1,
                          projected_credits_per_task=30,
                          campaign_credit_ceiling=30)
        print("SUBMITTED")
        return 0
    except SpendRefused as exc:
        print("REFUSED " + " | ".join(exc.reasons))
        return 0
    except LedgerError as exc:
        print(f"LEDGER_REFUSED {type(exc).__name__}: {exc}")
        return 0
    except Exception as exc:                          # noqa: BLE001
        print(f"CRASH {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
