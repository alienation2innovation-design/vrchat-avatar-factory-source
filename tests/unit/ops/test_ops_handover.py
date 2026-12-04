"""Coordinator handover (factory/ops/ownership.py: hand_over / recover; tools/af/mission.py: the owner lock, the epoch and the transfer-pending record).

One coordinating Lead; an interface (the terminal, Studio) acts for it.  Moving writable ownership between interfaces must be safe against every interleaving with a launch:

    a request that read ownership BEFORE the handover           refused at the launch step, nothing registered, nothing written
    a request already past the launch step (not yet launched)   the handover is refused and names it
    a launched worker waiting for the queue, or running         the handover is refused
    a launch whose outcome no record establishes                the handover is refused until it is explicitly resolved (never assumed finished)
    a handover interrupted after ANY of its writes              both holders, fresh ownership claims and watchdog restarts are blocked until an explicit recovery

Driven through the real entry points (registry.call("finish-repair") / "job-resume", the bridge's HTTP routes, mission.claim_owner, mission._supervise_peer, mission.start) with only the
Blender process stubbed, as tests/unit/ops/test_ops_recovery.py does.  record_not_live: a declaration read a moment ago is not the holder now."""
import json
import os

import pytest

from factory import storage as ST
from factory.avatar import active_mission as AM, blender_lock as BL, finish as FIN
from factory.ops import jobs as J, operations as OPS, ownership as OWN, registry
from factory.ops import service as SVC
from tests.unit.ops.test_ops_recovery import PRODUCT, age, cat, world  # noqa: F401 - fixture
from tests.unit.ops.test_ops_studio_bridge import bridge, declare  # noqa: F401 - fixture
from tools.af import mission as MI

pytestmark = pytest.mark.record_not_live
STUDIO = "studio-test"


class Crash(BaseException):
    """The process died here: nothing after this point ran (not an Exception, so nothing in the code under test can swallow it)."""


@pytest.fixture(autouse=True)
def _no_host_probe(monkeypatch):
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")                    # the real host may have a Unity Editor open; these fixtures have none


def to_studio(repo, **kw):
    return OWN.hand_over(repo, to_interface="studio", to_session=STUDIO, by="the terminal Lead (fixture)", reason="fixture hand-over", **kw)


def to_terminal(repo, **kw):
    return OWN.hand_over(repo, to_interface="terminal", to_session="term-1", by="the terminal Lead (fixture)", reason="fixture hand-back", **kw)


def as_studio(w, **args):
    with OWN.acting_as("studio", STUDIO):
        return w.call("finish-repair", job=w.job, **args)


def registrations(repo):
    d = OWN.launch_dir(repo, PRODUCT)
    return sorted(p.name for p in d.glob("*.json")) if d.is_dir() else []


def dispatcher_gone(repo):
    """Make every launch registration look like its dispatcher process no longer exists (another creation time for the same pid = another process)."""
    for f in OWN.launch_dir(repo, PRODUCT).glob("*.json"):
        doc = json.loads(f.read_text("utf-8"))
        doc["proc_start"] = "1999-01-01T00:00:00"
        f.write_text(json.dumps(doc), "utf-8")
    for r in ST.reservations(repo)["live"]:                                # ...and so does the phase of its storage reservation that the dead process held
        if r.get("kind") == "lifecycle":
            doc = {k: v for k, v in r.items() if k != "_file"}
            doc["holders"] = [{**h, "pid_started": 1.0} for h in doc.get("holders") or []]
            open(r["_file"], "w", encoding="utf-8").write(json.dumps(doc))


# =========================================================================== the handover itself
def test_a_handover_moves_the_declaration_and_the_epoch_together_and_only_the_named_holder_may_launch(world):
    declare(world.repo)
    old = MI.claim_owner(world.repo, PRODUCT, 60)
    done = to_studio(world.repo)
    assert done["state"] == "TRANSFERRED" and done["to"] == {"interface": "studio", "session": STUDIO} and done["from"]["interface"] == "terminal"
    decl = json.loads((world.repo / "chronicle" / "COORDINATING_CHECKOUT.json").read_text("utf-8"))
    assert decl["interface"] == "studio" and decl["interface_session"] == STUDIO and decl["checkout"] == str(world.repo) and decl["declared_by"] == "the terminal Lead session"
    assert b"\r\n" not in (world.repo / "chronicle" / "COORDINATING_CHECKOUT.json").read_bytes()
    assert json.loads((MI.mdir(world.repo, PRODUCT) / "owner.json").read_text())["epoch"] == old + 1 and MI.transfer_pending(world.repo) is None
    assert json.loads(open(done["receipt"], encoding="utf-8").read())["schema"] == "af-ownership-handover/1"
    assert any(r["event"] == "owner_handover" for r in MI.ledger(world.repo, PRODUCT))
    late = world.call("finish-repair", job=world.job, owner_epoch=old)                                       # the terminal, with the epoch it held before
    assert late["state"] == "REFUSED" and world.launches == [] and not world.receipt.exists() and registrations(world.repo) == []
    plain = world.call("finish-repair", job=world.job)                                                       # the terminal with no epoch at all: the declaration names Studio now
    assert plain["state"] == "REFUSED" and cat(plain) == "POLICY_REFUSED" and "held by the studio" in plain["failure"]["detail"] and world.launches == []
    with OWN.acting_as("studio", "another-studio"):
        other = world.call("finish-repair", job=world.job)
    assert other["state"] == "REFUSED" and "another-studio" in other["failure"]["detail"] and world.launches == []
    epoch = OWN.claim_epoch(world.repo, PRODUCT)                                                             # the new holder claims after the handover
    ok = as_studio(world, owner_epoch=epoch)
    assert ok["state"] == "OK" and ok["stage"] == "AWAITING_VERIFICATION" and len(world.launches) == 1 and registrations(world.repo) == []   # a recorded outcome ends the registration
    again = to_studio(world.repo)
    assert again["state"] == "REFUSED" and "already" in again["why"][0]


def test_a_request_that_passed_every_ownership_read_before_the_handover_is_refused_at_the_launch_step(world, bridge, monkeypatch):  # noqa: F811
    """The worst interleaving for the bridge: its last ownership re-read says yes, the handover completes, and only then does the operation run."""
    (world.repo / "factory" / "ops").mkdir(parents=True)
    monkeypatch.setattr(AM, "derive", lambda repo, product=None, **k: {"status": "CURRENT", "plan": {"id": "plan-fixture"}, "candidate": {"sha256": world.job["candidate_sha256"]}})
    declare(world.repo, interface="studio", interface_session=STUDIO, handed_over_by="the terminal Lead", handed_over_utc="2026-11-06T00:00:00Z")
    c = bridge(world.repo)
    real, moved = registry.call, []

    def call(repo, name, args, **kw):
        if name == "finish-repair" and not kw.get("read_only") and not moved:
            moved.append(to_terminal(world.repo))                        # ownership goes back to the terminal after the bridge's final check and before the operation starts
        return real(repo, name, args, **kw)
    monkeypatch.setattr(SVC.registry, "call", call)
    rec = c.send("POST", "/ops/finish-repair", {"request_id": "rq-race", "args": {"job": world.job}, "wait_s": 60})[1]
    assert moved and moved[0]["state"] == "TRANSFERRED"
    assert rec["envelope"]["state"] == "REFUSED" and world.launches == [] and not world.receipt.exists() and registrations(world.repo) == []
    assert not list(world.repairs.glob("*")) if world.repairs.is_dir() else True                            # nothing was written for the job


def test_the_bridge_never_reuses_an_epoch_from_before_a_hand_back_and_runs_again_after_a_new_hand_over(world, bridge, monkeypatch):  # noqa: F811
    (world.repo / "factory" / "ops").mkdir(parents=True)
    monkeypatch.setattr(AM, "derive", lambda repo, product=None, **k: {"status": "CURRENT", "plan": {"id": "plan-fixture"}, "candidate": {"sha256": world.job["candidate_sha256"]}})
    declare(world.repo)
    c = bridge(world.repo)
    assert to_studio(world.repo)["state"] == "TRANSFERRED"
    wrong = c.send("POST", "/ops/finish-repair", {"request_id": "rq-1", "args": {"job": world.job, "avatar": "no-such-avatar"}, "wait_s": 60})[1]["envelope"]
    assert wrong["state"] == "REFUSED" and cat(wrong) == "MISSING_SOURCE" and world.launches == []          # refused by the operation itself, after the bridge claimed its epoch
    first_epoch = c.bridge.epochs[PRODUCT]
    assert to_terminal(world.repo)["state"] == "TRANSFERRED"
    held = c.send("POST", "/ops/finish-repair", {"request_id": "rq-2", "args": {"job": world.job}, "wait_s": 60})[1]["envelope"]
    assert held["state"] == "REFUSED" and world.launches == [] and held["data"]["ownership"]["may_mutate"] is False and not world.receipt.exists()
    assert to_studio(world.repo)["state"] == "TRANSFERRED"
    back = c.send("POST", "/ops/finish-repair", {"request_id": "rq-3", "args": {"job": world.job}, "wait_s": 60})[1]["envelope"]
    assert back["state"] == "OK", back["failure"]                                                         # a fresh claim after the new hand-over, not the fenced old epoch
    assert len(world.launches) == 1 and c.bridge.epochs[PRODUCT] > first_epoch + 1


# =========================================================================== work in flight blocks the handover
def test_a_request_past_the_launch_step_that_has_not_started_its_writer_blocks_the_handover(world, monkeypatch):
    declare(world.repo)
    seen, real = [], OPS.B.run_repair

    def run_repair(repo, job):
        seen.append(to_studio(world.repo))                               # a handover arrives after the launch step, before the executor has written its receipt
        return real(repo, job)
    monkeypatch.setattr(OPS.B, "run_repair", run_repair, raising=False)
    doc = world.call("finish-repair", job=world.job)
    assert seen[0]["state"] == "REFUSED" and doc["operation_id"] in seen[0]["why"][0] and "has not yet written" in seen[0]["why"][0]
    assert doc["state"] == "OK" and len(world.launches) == 1                                               # the accepted job ran under the holder that accepted it
    assert json.loads((world.repo / "chronicle" / "COORDINATING_CHECKOUT.json").read_text("utf-8")).get("interface") in (None, "terminal")
    assert to_studio(world.repo)["state"] == "TRANSFERRED"                                                 # with its outcome recorded, ownership can move


def test_a_launched_worker_waiting_for_the_queue_or_running_blocks_the_handover(world, monkeypatch):
    declare(world.repo)
    waiting, running = [], []
    monkeypatch.setattr(BL, "wait_then_register", lambda label, cmd, repo_root=None, **kw: (waiting.append(to_studio(world.repo)), ([], 0.0))[1])
    world.during = lambda: running.append(to_studio(world.repo))
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "OK" and len(world.launches) == 1
    assert waiting[0]["state"] == "REFUSED" and doc["operation_id"] in waiting[0]["why"][0]              # launched, still waiting for the capacity-one queue
    assert running[0]["state"] == "REFUSED" and doc["operation_id"] in running[0]["why"][0]              # the writer is running
    assert MI.transfer_pending(world.repo) is None and to_studio(world.repo)["state"] == "TRANSFERRED"


def test_a_launch_of_uncertain_outcome_blocks_the_handover_until_it_is_explicitly_resolved(world):
    declare(world.repo)
    world.behave = "never-start"
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)                        # the dispatcher was killed before its writer started
    op_id = J.repair_identity(json.loads(world.receipt.read_text())["job"])
    assert registrations(world.repo) == [op_id + ".json"]
    alive = to_studio(world.repo)                                         # this very process is "the dispatcher": still alive, so the launch is in flight
    assert alive["state"] == "REFUSED" and op_id in alive["why"][0]
    dispatcher_gone(world.repo)
    age(world.repairs)
    gone = to_studio(world.repo)
    assert gone["state"] == "REFUSED" and op_id in gone["why"][0] and "UNCERTAIN" in gone["why"][0] and MI.transfer_pending(world.repo) is None
    res = OWN.resolve_launch(world.repo, PRODUCT, op_id, by="the terminal Lead (fixture)", reason="the dispatcher is gone, no writer ran, no output exists")
    assert res["state"] == "RESOLVED" and any(r["event"] == "launch_resolved" for r in MI.ledger(world.repo, PRODUCT))
    assert to_studio(world.repo)["state"] == "TRANSFERRED" and len(world.launches) == 1                    # the one attempted start that was killed; resolving launched nothing


def test_a_writer_that_finished_unrecorded_blocks_the_handover_until_its_result_is_adopted(world):
    declare(world.repo)
    world.die_before_recording = True
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)
    world.die_before_recording = False
    dispatcher_gone(world.repo)
    age(world.repairs)
    op_id = J.repair_identity(json.loads(world.receipt.read_text())["job"])
    blocked = to_studio(world.repo)
    assert blocked["state"] == "REFUSED" and op_id in blocked["why"][0] and "job-resume" in blocked["why"][0]
    refused = OWN.resolve_launch(world.repo, PRODUCT, op_id, by="x", reason="y")                           # a finished writer is adopted, never waved through
    assert refused["state"] == "REFUSED"
    assert world.call("job-resume", operation_id=op_id)["stage"] == "AWAITING_VERIFICATION"
    assert to_studio(world.repo)["state"] == "TRANSFERRED" and len(world.launches) == 1


def test_a_second_dispatcher_of_the_same_operation_waits_for_the_first_instead_of_starting(world):
    declare(world.repo)
    op_id = J.operation_id("finish-repair", {"job": world.job}, world.job["candidate_sha256"])
    d = OWN.launch_dir(world.repo, PRODUCT)
    d.mkdir(parents=True)
    other = MI.ident(os.getppid())                                        # another live process holds this operation's launch registration
    (d / (op_id + ".json")).write_text(json.dumps({"schema": "af-launch-registration/1", "operation_id": op_id, "product": PRODUCT, **other}), "utf-8")
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "PENDING" and cat(doc) == "LEASE_HELD" and str(other["pid"]) in doc["failure"]["detail"] and world.launches == [] and not world.receipt.exists()


def test_other_live_work_blocks_the_handover(world, monkeypatch):
    declare(world.repo)
    hold = ST.reserve(world.repo, "fixture job", 0.001, bud={"schema": "af-storage-budget/1", "volume": "C:/", "floor_gb": 1.0, "critical_gb": 0.5, "external": []}, measured={"free_bytes": 500 * 2 ** 30, "items": {}})
    blocked = to_studio(world.repo)
    assert blocked["state"] == "REFUSED" and "storage reservation" in blocked["why"][0] and "fixture job" in blocked["why"][0]
    hold.release()
    monkeypatch.setattr(MI, "host_locks", lambda repo: {"unity": "a Unity Editor is running"})
    assert "Unity Editor" in to_studio(world.repo)["why"][0]
    monkeypatch.setattr(MI, "host_locks", lambda repo: {})
    req = J.builds(world.repo) / "_studio" / "requests"
    req.mkdir(parents=True)
    (req / "rq-accepted.request.json").write_text(json.dumps({"schema": "af-studio-prepared-request/1", "state": "ACCEPTED", "request": {"request_id": "rq-accepted", "operation_id": "op-unknown"}}), "utf-8")
    accepted = to_studio(world.repo)
    assert accepted["state"] == "REFUSED" and "rq-accepted" in accepted["why"][0] and "accepted" in accepted["why"][0]
    (req / "rq-accepted.request.json").write_text(json.dumps({"schema": "af-studio-prepared-request/1", "state": "DONE", "request": {"request_id": "rq-accepted"}}), "utf-8")
    assert to_studio(world.repo)["state"] == "TRANSFERRED"


# =========================================================================== an interrupted transfer blocks everybody until explicit recovery
@pytest.mark.parametrize("step", ["pending", "epochs", "declaration", "receipt"])
@pytest.mark.parametrize("direction", ["forward", "back"])
def test_a_handover_interrupted_after_any_write_blocks_both_holders_fresh_claims_and_restarts_until_recovered(world, monkeypatch, step, direction):
    declare(world.repo)
    before = MI.claim_owner(world.repo, PRODUCT, 0)

    def fault(at):
        if at == step:
            raise Crash(at)
    with pytest.raises(Crash):
        to_studio(world.repo, _fault=fault)
    pending = MI.transfer_pending(world.repo)
    assert pending and pending["to"]["interface"] == "studio" and pending["from"]["interface"] == "terminal"
    # neither holder may launch
    term = world.call("finish-repair", job=world.job)
    stud = as_studio(world)
    for doc in (term, stud):
        assert doc["state"] == "REFUSED" and "transfer" in doc["failure"]["detail"] and "recover" in doc["failure"]["detail"]
    assert world.launches == [] and not world.receipt.exists() and registrations(world.repo) == []
    # neither is reported as the holder
    for kw in ({"interface": "terminal", "session": "term-1"}, {"interface": "studio", "session": STUDIO}):
        own = OWN.lead_ownership(world.repo, PRODUCT, plan=False, **kw)
        assert own["may_mutate"] is False and any("transfer" in w for w in own["why"])
    # no fresh ownership claim, no fenced action, no restart of a driver or watchdog, no mission start
    assert MI.claim_owner(world.repo, PRODUCT, 0) is None and OWN.claim_epoch(world.repo, PRODUCT, 0) is None
    with pytest.raises(MI.Fenced):
        with MI.fence(world.repo, PRODUCT, before):
            pass
    with pytest.raises(MI.Fenced):
        with MI.fence(world.repo, PRODUCT, None):
            pass
    spawned = []
    monkeypatch.setattr(MI, "_spawn", lambda role, repo, avatar_id: spawned.append(role) or 4242)
    for peer in ("owner", "watchdog"):
        MI._supervise_peer(world.repo, PRODUCT, "any-avatar", peer, {**MI.DEFAULTS, "stale_seconds": 0, "restart_backoff_seconds": 0})
    with pytest.raises(MI.Fenced):
        MI.start(world.repo, PRODUCT, "any-avatar")
    assert spawned == []
    # a second handover does not paper over the first
    assert to_terminal(world.repo)["state"] == "REFUSED" and to_studio(world.repo)["state"] == "REFUSED"
    # explicit recovery, either way, leaves exactly one holder and fences every earlier epoch
    rec = OWN.recover(world.repo, direction, by="the terminal Lead (fixture)", reason="fixture recovery")
    assert rec["state"] == "RECOVERED" and MI.transfer_pending(world.repo) is None
    assert json.loads((MI.mdir(world.repo, PRODUCT) / "owner.json").read_text())["epoch"] > before
    stale = world.call("finish-repair", job=world.job, owner_epoch=before)
    assert stale["state"] == "REFUSED" and world.launches == []
    decl = json.loads((world.repo / "chronicle" / "COORDINATING_CHECKOUT.json").read_text("utf-8"))
    if direction == "forward":
        assert decl["interface"] == "studio" and decl["interface_session"] == STUDIO
        assert world.call("finish-repair", job=world.job)["state"] == "REFUSED" and world.launches == []
        assert as_studio(world, owner_epoch=OWN.claim_epoch(world.repo, PRODUCT))["state"] == "OK"
    else:
        assert decl.get("interface") in (None, "terminal")
        assert as_studio(world)["state"] == "REFUSED" and world.launches == []
        assert world.call("finish-repair", job=world.job)["state"] == "OK"
    assert len(world.launches) == 1


def test_recovery_needs_an_interrupted_transfer_and_an_unreadable_record_blocks_too(world):
    declare(world.repo)
    assert OWN.recover(world.repo, "forward", by="x", reason="y")["state"] == "REFUSED"
    MI.transfer_path(world.repo).parent.mkdir(parents=True, exist_ok=True)
    MI.transfer_path(world.repo).write_text("{not json", "utf-8")
    assert world.call("finish-repair", job=world.job)["state"] == "REFUSED" and MI.claim_owner(world.repo, PRODUCT, 0) is None and world.launches == []
    blind = OWN.recover(world.repo, "forward", by="x", reason="y")
    assert blind["state"] == "REFUSED" and "cannot be read" in blind["why"][0]                            # nothing is guessed about who was meant to hold it
    named = OWN.recover(world.repo, "back", by="x", reason="y", interface="terminal", session="term-1")   # the person names the holder explicitly
    assert named["state"] == "RECOVERED" and world.call("finish-repair", job=world.job)["state"] == "OK"


def test_adopting_a_finished_result_is_under_the_same_authority_check(world):
    declare(world.repo)
    world.die_before_recording = True
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)
    age(world.repairs)
    op_id = J.repair_identity(json.loads(world.receipt.read_text())["job"])
    decl = world.repo / "chronicle" / "COORDINATING_CHECKOUT.json"
    decl.write_text(json.dumps({**json.loads(decl.read_text("utf-8")), "interface": "studio", "interface_session": STUDIO}), "utf-8")     # ownership is Studio's (written directly: a handover would refuse here)
    doc = world.call("job-resume", operation_id=op_id)                    # the terminal may no longer complete the record
    assert doc["state"] == "REFUSED" and json.loads(world.receipt.read_text())["state"] == "PREPARED" and world.attempts() == []
    with OWN.acting_as("studio", STUDIO):
        assert world.call("job-resume", operation_id=op_id)["stage"] == "AWAITING_VERIFICATION"


def test_the_handover_command_is_terminal_only_and_reports_what_blocks(world, capsys):
    from tools.af import ops as CLI
    assert "handover" not in registry.operations()                         # never offered to the MCP server or the Studio bridge
    declare(world.repo)
    assert CLI.main(["handover", "--repo", str(world.repo), "--status", "--json"]) == 0
    seen = json.loads(capsys.readouterr().out)
    assert seen["holder"]["interface"] == "terminal" and seen["transfer_pending"] is None and seen["would_block_a_handover"] == []
    assert CLI.main(["handover", "--repo", str(world.repo), "--to", "studio", "--json"]) == 1            # no session, nobody named: refused, nothing written
    assert json.loads(capsys.readouterr().out)["state"] == "REFUSED" and MI.transfer_pending(world.repo) is None
    assert CLI.main(["handover", "--repo", str(world.repo), "--to", "studio", "--session", STUDIO, "--by", "fixture", "--reason", "fixture", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "TRANSFERRED"
    assert CLI.main(["handover", "--repo", str(world.repo), "--recover", "back", "--by", "fixture", "--reason", "fixture", "--json"]) == 1   # nothing is pending
    capsys.readouterr()


# =========================================================================== a COMPLETED handover: the old interface's mission cannot take authority back by itself
def test_after_a_completed_handover_the_old_terminal_mission_cannot_claim_restart_launch_or_collect(world, monkeypatch):
    """The owner record after a handover belongs to nobody, which used to read as 'stale' to the terminal's watchdog: it restarted a driver, the driver claimed a fresh
    epoch and launched while Studio held ownership.  Every one of those steps is now refused for an interface that is not the declared holder."""
    declare(world.repo)
    old = MI.claim_owner(world.repo, PRODUCT, 0)                          # the terminal's driver holds the epoch
    MI._beat(world.repo, PRODUCT, "watchdog")
    assert to_studio(world.repo)["state"] == "TRANSFERRED"
    spawned = []
    monkeypatch.setattr(MI, "_spawn", lambda role, repo, avatar_id: spawned.append(role) or 4242)
    cfg = {**MI.DEFAULTS, "stale_seconds": 0, "restart_backoff_seconds": 0}
    assert MI.claim_owner(world.repo, PRODUCT, 0) is None                 # no fresh epoch for the terminal, however stale the owner record looks
    for peer in ("owner", "watchdog"):
        MI._supervise_peer(world.repo, PRODUCT, "any-avatar", peer, cfg)  # the old watchdog / driver restart nothing
    assert MI.run_driver(world.repo, PRODUCT, "any-avatar")["state"] == "ALREADY_OWNED"      # a driver started anyway claims nothing and returns
    stood = MI.run_watchdog(world.repo, PRODUCT, "any-avatar")
    assert stood["state"] == "STOOD_DOWN" and "held by the studio" in stood["why"] and any(r["event"] == "watchdog_stood_down" for r in MI.ledger(world.repo, PRODUCT))
    with pytest.raises(MI.Fenced):
        MI.start(world.repo, PRODUCT, "any-avatar")
    for epoch in (old, None):                                             # launching, collecting and beating all run inside the fence
        with pytest.raises(MI.Fenced):
            with MI.fence(world.repo, PRODUCT, epoch):
                pass
    with pytest.raises(PermissionError, match="held by the studio"):
        FIN.run_repair(world.repo, world.job)                             # the executor itself (af-avatar finish-repair, a mission handler) refuses the old interface
    with pytest.raises(PermissionError):
        FIN.record_repair_result(world.repo, {"event": "closure"})
    assert spawned == [] and world.launches == [] and not world.receipt.exists()
    # the holder is unaffected
    epoch = OWN.claim_epoch(world.repo, PRODUCT, 0, interface="studio", session=STUDIO)
    assert epoch == old + 2 and OWN.claim_epoch(world.repo, PRODUCT, 0, interface="studio", session="another-studio") is None
    assert as_studio(world, owner_epoch=epoch)["state"] == "OK" and len(world.launches) == 1
    # and after an explicit hand-back the terminal claims again, the Studio session no longer does
    assert to_terminal(world.repo)["state"] == "TRANSFERRED"
    assert MI.claim_owner(world.repo, PRODUCT, 0) is not None and OWN.claim_epoch(world.repo, PRODUCT, 0, interface="studio", session=STUDIO) is None


# =========================================================================== an accepted Studio request that never reached the launch step
def test_an_accepted_request_with_no_launch_registration_is_resolved_explicitly_and_never_resubmitted(world, capsys):
    from tools.af import ops as CLI
    declare(world.repo)
    req = J.builds(world.repo) / "_studio" / "requests"
    req.mkdir(parents=True)
    op_id = J.operation_id("finish-repair", {"job": world.job}, world.job["candidate_sha256"])
    acc = req / "rq-lost.request.json"
    acc.write_text(json.dumps({"schema": "af-studio-prepared-request/1", "descriptor_sha256": "d" * 64, "state": "ACCEPTED", "request": {"request_id": "rq-lost", "operation_id": op_id, "state": "RUNNING"}}), "utf-8")
    before = acc.read_bytes()
    blocked = to_studio(world.repo)
    assert blocked["state"] == "REFUSED" and "rq-lost" in blocked["why"][0] and "--resolve-request rq-lost" in blocked["why"][0]
    assert OWN.resolve_request(world.repo, "rq-lost", by="", reason="")["state"] == "REFUSED"
    assert OWN.resolve_request(world.repo, "rq-none", by="lead", reason="r")["state"] == "REFUSED"
    assert CLI.main(["handover", "--repo", str(world.repo), "--resolve-request", "rq-lost", "--by", "the terminal Lead (fixture)", "--reason", "the bridge stopped after accepting; no executor record exists", "--json"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["state"] == "RESOLVED" and acc.read_bytes() == before                                       # the acceptance record is not edited
    assert OWN.request_resolution(world.repo, "rq-lost")["disposition"] == "NOT_LAUNCHED_ABANDONED"
    assert world.launches == [] and not world.receipt.exists() and registrations(world.repo) == []       # resolving launched nothing and inferred nothing
    assert OWN.resolve_request(world.repo, "rq-lost", by="lead", reason="again")["already"] is True
    assert to_studio(world.repo)["state"] == "TRANSFERRED"
    acc.write_text(json.dumps({"schema": "af-studio-prepared-request/1", "state": "ACCEPTED", "request": {"request_id": "rq-lost", "operation_id": op_id, "state": "RUNNING", "changed": True}}), "utf-8")
    assert OWN.request_resolution(world.repo, "rq-lost") is None                                           # a record that changed afterwards is not covered by the old resolution


def test_a_request_whose_operation_has_executor_records_is_never_waved_through(world):
    declare(world.repo)
    world.die_before_recording = True
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)                        # the writer finished; nothing recorded the result
    op_id = J.repair_identity(json.loads(world.receipt.read_text())["job"])
    req = J.builds(world.repo) / "_studio" / "requests"
    req.mkdir(parents=True)
    (req / "rq-ran.request.json").write_text(json.dumps({"schema": "af-studio-prepared-request/1", "state": "ACCEPTED", "request": {"request_id": "rq-ran", "operation_id": op_id}}), "utf-8")
    got = OWN.resolve_request(world.repo, "rq-ran", by="lead", reason="looks finished")
    assert got["state"] == "REFUSED" and "launch registration" in got["why"][0]                             # its launch is what gets reconciled
    for f in OWN.launch_dir(world.repo, PRODUCT).glob("*.json"):
        f.unlink()                                                        # even with the registration gone, the receipt speaks
    got = OWN.resolve_request(world.repo, "rq-ran", by="lead", reason="looks finished")
    assert got["state"] == "REFUSED" and "executor receipt" in got["why"][0] and "job-resume" in got["why"][0]
    assert json.loads(world.receipt.read_text())["state"] == "PREPARED" and world.attempts() == []         # no completion was inferred


# =========================================================================== the executor entered DIRECTLY (af-avatar finish-repair, a mission handler): both orders against a handover
def test_direct_executor_first_its_launch_step_blocks_a_handover_until_the_outcome_is_recorded(world, monkeypatch):
    """Codex review of update 3, order 1.  finish.run_repair used to check the holder and then go on; a handover completing in between still launched under the old
    holder.  Now the executor takes the launch step itself: from that moment a handover is refused, at the very point where the old check had already passed."""
    declare(world.repo)
    seen, real = [], FIN.DI.inventory

    def inventory(*a, **k):
        if not seen:
            seen.append(to_studio(world.repo))                            # the old race window: right after the authority check, before anything is launched
        return real(*a, **k)
    monkeypatch.setattr(FIN.DI, "inventory", inventory)
    res = FIN.run_repair(world.repo, world.job)                           # what the af-avatar CLI and tools/phase/lord_z_mission_handlers.py call
    assert seen[0]["state"] == "REFUSED" and "has not yet written" in seen[0]["why"][0]
    assert res["state"] == "AWAITING_VERIFICATION" and len(world.launches) == 1
    assert json.loads((world.repo / "chronicle" / "COORDINATING_CHECKOUT.json").read_text("utf-8")).get("interface") in (None, "terminal")
    assert registrations(world.repo) == [] and to_studio(world.repo)["state"] == "TRANSFERRED"      # the recorded outcome ended the registration; now ownership can move


def test_handover_first_the_direct_executor_refuses_at_its_launch_step_and_starts_nothing(world, monkeypatch):
    """Order 2.  The handover completes immediately before the executor's launch step: the step refuses, nothing is registered, launched or written."""
    declare(world.repo)
    real, moved = OWN.register_launch, []

    def register(*a, **k):
        if not moved:
            moved.append(to_studio(world.repo))                           # the handover wins the race for the owner lock
        return real(*a, **k)
    monkeypatch.setattr(OWN, "register_launch", register)
    with pytest.raises(PermissionError, match="held by the studio"):
        FIN.run_repair(world.repo, world.job)
    assert moved[0]["state"] == "TRANSFERRED" and world.launches == [] and not world.receipt.exists() and registrations(world.repo) == []


def test_the_mission_handler_reaches_the_same_executor_entry():
    """The mission's repair handler does not have its own way into the writer: it calls finish.run_repair, the entry the two tests above exercise."""
    import inspect
    from tools.phase import lord_z_mission_handlers as H
    src = inspect.getsource(H)
    assert "FIN.run_repair(" in src and "_run_repair_registered" not in src and "run_writer(" not in src.split("FIN.run_repair(")[0].rsplit("def ", 1)[-1]


def test_recording_a_result_and_a_handover_cannot_interleave(world, monkeypatch):
    """Recording a closure runs inside the owner lock after the authority check.  A handover that arrives while the record is being written finds the lock held and
    changes nothing; one that completed before is a refusal to record."""
    declare(world.repo)
    seen, real = [], FIN.DI.RC.validate_event
    event = {"event": "closure", "product": PRODUCT, "lineage": world.job["lineage"], "component": "collar", "defect_id": world.job["defect_id"], "candidate_sha256": world.job["candidate_sha256"]}

    def validate(ev, repo=None):
        seen.append(to_studio(world.repo, lock_timeout=0.3))              # arrives while the record is being validated and written
        return real(ev, repo)
    monkeypatch.setattr(FIN.DI.RC, "validate_event", validate)
    with pytest.raises(Exception) as exc:                                 # this fixture event is not a complete closure: the validator's own refusal, reached INSIDE the lock
        FIN.record_repair_result(world.repo, event)
    assert not isinstance(exc.value, PermissionError)
    assert seen[0]["state"] == "REFUSED" and "owner lock" in seen[0]["why"][0] and MI.transfer_pending(world.repo) is None
    assert to_studio(world.repo)["state"] == "TRANSFERRED"
    with pytest.raises(PermissionError, match="held by the studio"):
        FIN.record_repair_result(world.repo, event)                       # the other order: after the handover the terminal records nothing
    assert len(seen) == 1                                                 # ...and never reached the validator
