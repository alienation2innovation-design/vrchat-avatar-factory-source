"""The parts that exist because money is at stake.

Fail-closed states, reconciliation, the concurrency window, the lock,
and the durable store's refusal to lose the one fact that matters.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import campaign as CLI
from factory.generation.remote_contract import (
    CandidateSlot, PreflightReport, RemoteState, RemoteTaskSnapshot,
)

FIXTURE_ARGS = ["--provider", "fixture", "--reason", "the committed stand-in"]


@pytest.fixture(autouse=True)
def _pack(cached_pack_builder):
    return cached_pack_builder


@pytest.fixture
def state_root(tmp_path) -> Path:
    return tmp_path / "state"


@pytest.fixture
def out_dir(tmp_path) -> Path:
    return tmp_path / "out"


def base(state_root, out_dir):
    return ["--state-root", str(state_root), "--out-dir", str(out_dir)]


def run(argv, root, monkeypatch=None, driver=None):
    if driver is not None:
        monkeypatch.setattr(CLI, "resolve_driver", lambda *a, **k: driver)
    return CLI.main(["--repo-root", str(root)] + argv)


def slot_record(state_root, slot_id="live1-a") -> dict:
    return json.loads(
        (state_root / "beeruz-meshy-7-live1" / "slots" / f"{slot_id}.json")
        .read_text(encoding="utf-8"))


# ---------------------------------------------------------------------
# SUBMISSION_OUTCOME_UNKNOWN
# ---------------------------------------------------------------------


class Drops(CLI.LocalProviderDriver):
    """A provider that takes the request and never finishes replying —
    the one genuinely dangerous failure."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.recent: tuple = ()
        self.list_raises = False
        self.submits = 0

    def submit(self, plan):
        self.submits += 1
        raise TimeoutError("the connection dropped while reading the reply")

    def list_recent(self, *, limit):
        if self.list_raises:
            raise RuntimeError("this provider cannot list recent tasks")
        return self.recent


def test_a_dropped_submit_fails_closed(repo_root, state_root, out_dir,
                                       monkeypatch, capsys):
    driver = Drops("fixture", state_root / "remote")
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS, "--confirm-spend", "MESHY-LIVE-1"],
               repo_root, monkeypatch, driver)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    record = slot_record(state_root)
    assert record["state"] == RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value
    assert record["submit_attempts"] == 1, "we may have been charged"
    assert record["last_disposition"] == "SUBMISSION_OUTCOME_UNKNOWN"
    assert "DO NOT re-run with --confirm-spend" in out


def test_a_fail_closed_slot_is_never_submitted_again(
        repo_root, state_root, out_dir, monkeypatch, capsys):
    driver = Drops("fixture", state_root / "remote")
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root, monkeypatch, driver)
    capsys.readouterr()
    assert driver.submits == 1

    for _ in range(3):
        run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
             "--confirm-spend", "MESHY-LIVE-1"], repo_root, monkeypatch,
            driver)
        capsys.readouterr()
    assert driver.submits == 1, "SUBMISSION COUNT PER SLOT MUST NEVER EXCEED 1"
    assert slot_record(state_root)["submit_attempts"] == 1


def test_reconciliation_needs_a_positive_match_to_leave(
        repo_root, state_root, out_dir, monkeypatch, capsys):
    """An empty or non-matching listing must NOT be read as 'no task was
    created'. A listing is limited and paginated."""
    driver = Drops("fixture", state_root / "remote")
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root, monkeypatch, driver)
    capsys.readouterr()

    driver.recent = (RemoteTaskSnapshot(remote_task_id="somebody-elses",
                                        state=RemoteState.SUCCEEDED_REMOTE),)
    run(["resume", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS],
        repo_root, monkeypatch, driver)
    out = capsys.readouterr().out
    assert "NOT concluding that no task exists" in out
    assert slot_record(state_root)["state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value


def test_a_provider_that_cannot_list_says_so_and_stops(
        repo_root, state_root, out_dir, monkeypatch, capsys):
    driver = Drops("fixture", state_root / "remote")
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root, monkeypatch, driver)
    capsys.readouterr()
    driver.list_raises = True
    run(["resume", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS],
        repo_root, monkeypatch, driver)
    out = capsys.readouterr().out
    assert "cannot list recent tasks" in out
    assert "A human must check" in out
    assert slot_record(state_root)["state"] == \
        RemoteState.SUBMISSION_OUTCOME_UNKNOWN.value


def test_a_positive_match_reconciles_and_costs_nothing(
        repo_root, state_root, out_dir, monkeypatch, capsys):
    driver = Drops("fixture", state_root / "remote")
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root, monkeypatch, driver)
    capsys.readouterr()
    fingerprint = slot_record(state_root)["request_fingerprint"]
    task_id = f"vendor-{fingerprint[:24]}"
    driver.recent = (RemoteTaskSnapshot(
        remote_task_id=task_id, state=RemoteState.SUCCEEDED_REMOTE),)
    driver.retrieve = lambda tid: RemoteTaskSnapshot(   # noqa: ARG005
        remote_task_id=tid, state=RemoteState.SUCCEEDED_REMOTE,
        raw_status="SUCCEEDED", assets={})
    driver.download_plan = lambda snapshot: ()         # noqa: ARG005

    run(["resume", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS],
        repo_root, monkeypatch, driver)
    capsys.readouterr()
    record = slot_record(state_root)
    assert record["remote_task_id"] == task_id
    assert record["submit_attempts"] == 1
    assert driver.submits == 1
    reconciled = [h for h in record["state_history"] if h.get("reconciled")]
    assert reconciled and reconciled[0]["state"] == "SUBMITTED"


# ---------------------------------------------------------------------
# The durable store
# ---------------------------------------------------------------------


def slot(**kw) -> CandidateSlot:
    return CandidateSlot(**{
        "campaign_id": "c1", "slot_id": "slot-a", "provider": "prov",
        "policy_id": "pol", "policy_version": "1", "policy_digest": "1" * 64,
        "reference_pack_digest": "2" * 64,
        "ordered_view_digests": ("3" * 64,), "subject": "head",
        "mode": "single_image", "seed": 7, **kw})


def store_with_record(tmp_path) -> tuple:
    store = CLI.SlotStore(tmp_path / "s", "c1")
    record = store.write(CLI.new_record(
        slot=slot(), ordered_view_ids=["v"], excluded=[], commit="abc",
        docs_version="d", projected_credits=1, plan_context="p", note=""))
    return store, record


def test_a_rolled_back_revision_is_refused(tmp_path):
    store, record = store_with_record(tmp_path)
    record = store.transition(record, RemoteState.AUTHORIZED)
    with pytest.raises(CLI.LedgerRefused) as excinfo:
        store.write({**record, "revision": 0})
    assert "rolled-back write" in str(excinfo.value)


def test_a_task_id_can_never_be_cleared(tmp_path):
    """Clearing it is the same act as authorising a second payment."""
    store, record = store_with_record(tmp_path)
    record = store.transition(record, RemoteState.AUTHORIZED)
    record = store.transition(record, RemoteState.SUBMITTING,
                              submit_attempts=1)
    record = store.transition(record, RemoteState.SUBMITTED,
                              remote_task_id="t-1")
    with pytest.raises(CLI.LedgerRefused) as excinfo:
        store.write({**record, "revision": 99, "remote_task_id": None})
    assert "second payment" in str(excinfo.value)


def test_the_store_uses_the_frozen_transition_table(tmp_path):
    from factory.generation.remote_contract import IllegalRemoteTransition

    store, record = store_with_record(tmp_path)
    with pytest.raises(IllegalRemoteTransition):
        store.transition(record, RemoteState.SUBMITTING)


def test_leaving_the_unknown_state_needs_the_word_reconciled(tmp_path):
    from factory.generation.remote_contract import IllegalRemoteTransition

    store, record = store_with_record(tmp_path)
    record = store.transition(record, RemoteState.AUTHORIZED)
    record = store.transition(record, RemoteState.SUBMITTING,
                              submit_attempts=1)
    record = store.transition(record,
                              RemoteState.SUBMISSION_OUTCOME_UNKNOWN)
    with pytest.raises(IllegalRemoteTransition) as excinfo:
        store.transition(record, RemoteState.SUBMITTED,
                         remote_task_id="t-2")
    assert "reconciled=True" in str(excinfo.value)
    ok = store.transition(record, RemoteState.SUBMITTED, reconciled=True,
                          remote_task_id="t-2")
    assert ok["state"] == "SUBMITTED"


def test_the_submitted_count_is_read_from_disk(tmp_path):
    store = CLI.SlotStore(tmp_path / "s", "c1")
    assert store.submitted_count() == 0
    for index, attempts in enumerate((1, 0, 1)):
        store.slots_dir.mkdir(parents=True, exist_ok=True)
        (store.slots_dir / f"s{index}.json").write_text(
            json.dumps({"slot_id": f"s{index}", "state": "PREPARED",
                        "submit_attempts": attempts, "revision": 0}),
            encoding="utf-8")
    assert store.submitted_count() == 2


def test_an_atomic_write_leaves_no_partial_file(tmp_path):
    target = tmp_path / "deep" / "record.json"
    CLI._atomic_write_json(target, {"a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}
    assert not list(tmp_path.glob("**/*.tmp*"))


# ---------------------------------------------------------------------
# The concurrency window
# ---------------------------------------------------------------------


def context_over(store) -> CLI.RunContext:
    return CLI.RunContext(
        campaign={}, root=Path("."), state_root=Path("."), store=store,
        driver=None, policy={}, references=None, allow_submit=False,
        dry_run=True, confirm_token=None, granted_by="t", commit="c",
        quiet=True)


def write_in_flight(store, count):
    store.slots_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (store.slots_dir / f"f{index}.json").write_text(
            json.dumps({"slot_id": f"f{index}", "state": "IN_PROGRESS",
                        "submit_attempts": 1, "revision": 1}),
            encoding="utf-8")


def test_an_open_window_does_not_wait(tmp_path):
    store = CLI.SlotStore(tmp_path / "s", "c1")
    assert CLI.await_concurrency_window(context_over(store), 1) == []


def test_a_full_window_refuses_rather_than_exceeding_itself(tmp_path):
    """A limit that is checked once and then ignored is a log line."""
    store = CLI.SlotStore(tmp_path / "s", "c1")
    write_in_flight(store, 1)
    slept = []
    refusals = CLI.await_concurrency_window(
        context_over(store), 1, max_wait_seconds=4, poll_seconds=2,
        sleep=slept.append, refresh=lambda: None)
    assert refusals and "max_concurrent=1" in refusals[0]
    assert "Refusing to exceed it" in refusals[0]
    assert slept == [2, 2]


def test_the_window_counts_every_in_flight_slot_on_disk(tmp_path):
    store = CLI.SlotStore(tmp_path / "s", "c1")
    write_in_flight(store, 3)
    assert store.in_flight_count() == 3
    assert CLI.await_concurrency_window(
        context_over(store), 4, refresh=lambda: None) == []
    assert CLI.await_concurrency_window(
        context_over(store), 3, max_wait_seconds=0, poll_seconds=1,
        sleep=lambda s: None, refresh=lambda: None)


def test_a_window_that_clears_lets_the_run_continue(tmp_path):
    store = CLI.SlotStore(tmp_path / "s", "c1")
    write_in_flight(store, 1)

    def clears():
        for path in store.slots_dir.glob("*.json"):
            path.unlink()

    assert CLI.await_concurrency_window(
        context_over(store), 1, refresh=clears, sleep=lambda s: None) == []


# ---------------------------------------------------------------------
# The lock
# ---------------------------------------------------------------------


def test_a_live_owner_refuses_and_sends_nothing(tmp_path):
    first = CLI.CampaignLock(tmp_path / "campaign.lock")
    first.acquire()
    second = CLI.CampaignLock(tmp_path / "campaign.lock")
    with pytest.raises(CLI.LockRefused) as excinfo:
        second.acquire()
    assert "Nothing was sent" in str(excinfo.value)
    first.release()


def test_a_dead_owner_is_reclaimed_and_the_reclaim_is_recorded(tmp_path):
    """A crashed run must not leave `resume` -- the free, always-safe
    command -- refusing forever."""
    path = tmp_path / "campaign.lock"
    path.write_text(json.dumps({"pid": 2 ** 31 - 1, "acquired_utc": "then"}),
                    encoding="utf-8")
    lock = CLI.CampaignLock(path)
    lock.acquire()
    assert lock.held
    assert "no longer running" in lock.reclaimed["reclaimed_because"]
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["reclaimed_from"]["pid"] == 2 ** 31 - 1
    lock.release()
    assert not path.exists()


def test_break_lock_is_a_recorded_human_decision(tmp_path):
    first = CLI.CampaignLock(tmp_path / "campaign.lock")
    first.acquire()
    second = CLI.CampaignLock(tmp_path / "campaign.lock")
    second.acquire(force=True)
    assert "--break-lock" in second.reclaimed["reclaimed_because"]
    second.release()


def test_a_held_lock_stops_a_run(repo_root, state_root, out_dir, capsys):
    lock = CLI.CampaignLock(
        state_root / "beeruz-meshy-7-live1" / "campaign.lock")
    lock.acquire()
    try:
        code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                    *FIXTURE_ARGS, "--dry-run"], repo_root)
        out = capsys.readouterr().out
        assert code == CLI.EXIT_REFUSED
        assert "held by live pid" in out
    finally:
        lock.release()


def test_the_lock_is_released_when_a_run_raises(repo_root, state_root,
                                                out_dir, monkeypatch,
                                                capsys):
    class Boom(CLI.LocalProviderDriver):
        def preflight(self):
            return PreflightReport(provider="fixture", reachable=True,
                                   authenticated=True)

        def resolve_policy(self, policy_id, overrides):
            return super().resolve_policy(policy_id, overrides)

    def explode(*a, **k):
        raise RuntimeError("boom, halfway through the campaign")

    driver = Boom("fixture", state_root / "remote")
    monkeypatch.setattr(CLI, "build_plan", explode)
    with pytest.raises(RuntimeError):
        run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
             "--dry-run"], repo_root, monkeypatch, driver)
    capsys.readouterr()
    assert not (state_root / "beeruz-meshy-7-live1"
                / "campaign.lock").exists()


# ---------------------------------------------------------------------
# The policy_id disagreement
# ---------------------------------------------------------------------


def test_a_compliant_policy_id_slugs_to_itself():
    slug, note = CLI.policy_slot_id("high-quality-full-figure")
    assert slug == "high-quality-full-figure"
    assert note == ""


def test_the_committed_policy_id_needs_the_workaround():
    slug, note = CLI.policy_slot_id(
        "MESHY_MULTI_IMAGE_HIGH_QUALITY_FULL_FIGURE")
    assert slug == "meshy-multi-image-high-quality-full-figure"
    assert "SHARED_DEFECT" in note
    CandidateSlot(campaign_id="c1", slot_id="slot-a", provider="prov",
                  policy_id=slug, policy_version="1", policy_digest="1" * 64,
                  reference_pack_digest="2" * 64,
                  ordered_view_digests=("3" * 64,), subject="head",
                  mode="single_image", seed=1)


def test_the_verbatim_id_reaches_the_policy_digest(state_root):
    """Two policies whose slugs collide must still fingerprint apart."""
    driver = CLI.LocalProviderDriver("fixture", state_root / "remote")
    first = CLI.resolve_policy(driver, {"policy_id": "A_B"}, {})
    second = CLI.resolve_policy(driver, {"policy_id": "a-b"}, {})
    assert first["slot_policy_id"] == second["slot_policy_id"] == "a-b"
    assert first["policy_digest"] != second["policy_digest"]
    assert first["body"]["policy_id_verbatim"] == "A_B"


def test_a_driver_with_no_policy_catalogue_refuses(state_root):
    class Bare:
        provider_name = "bare"

    with pytest.raises(CLI.DriverRefused) as excinfo:
        CLI.resolve_policy(Bare(), {"policy_id": "x"}, {})
    assert "--provider <name> --reason" in str(excinfo.value)


# ---------------------------------------------------------------------
# Secrets and redaction
# ---------------------------------------------------------------------


def test_no_slot_record_ever_carries_a_url_query_string(
        repo_root, state_root, out_dir, capsys):
    run(["run", "lord-beeruz", *base(state_root, out_dir), *FIXTURE_ARGS,
         "--confirm-spend", "MESHY-LIVE-1"], repo_root)
    capsys.readouterr()
    record = slot_record(state_root)
    for item in record["downloads"]:
        assert "?" not in item["url_host"]
        assert len(item["url_path_sha256"]) == 64
        assert "url" not in item


def test_the_egress_guard_is_asked_before_the_state_moves(
        repo_root, state_root, out_dir, monkeypatch, capsys):
    """A guard that fires once the record says SUBMITTING has poisoned a
    slot to prevent a call it could have refused for free."""
    class Hosted(CLI.LocalProviderDriver):
        api_host = "api.example.invalid"
        allowed_hosts = ("api.example.invalid",)

        def submit(self, plan):                       # pragma: no cover
            raise AssertionError("the guard should have stopped this")

    driver = Hosted("fixture", state_root / "remote")
    code = run(["run", "lord-beeruz", *base(state_root, out_dir),
                *FIXTURE_ARGS, "--confirm-spend", "MESHY-LIVE-1"],
               repo_root, monkeypatch, driver)
    out = capsys.readouterr().out
    assert code == CLI.EXIT_REFUSED
    assert "worktree" in out or "test session" in out or "assistant" in out
    record = slot_record(state_root)
    assert record["state"] == RemoteState.PREPARED.value
    assert record["submit_attempts"] == 0
