"""Recovery behaviour of the operations layer (factory/ops), driven by CONTROLLED failures at the REAL launcher boundaries with only the application stubbed.

Repairs run through the production chain -- finish.run_repair -> finish_methods.run_writer -> blender_lock.run_registered, its preservation preflight/postflight and its queue registry -- and the
Blender process is a fake Popen (as tests/unit/phase/test_preservation_gate.py does); part snapshots are the synthetic ones of tests/unit/phase/test_component_digest.py, cached where the gate
caches them.  Captures run through unity_run.run_project_job -> run_job with a real child process standing in for the Editor (as tests/unit/pipeline/test_unity_evidence_binding.py does).
No test starts Blender, Unity or a worker, and no operations ledger or index exists: every lookup below reads the executors' own records.

    interruptions   (a) dead after PREPARED, before the writer   (b) writer finished, result never recorded   (c) Editor finished, manifest never finalised / never read
                    (d) a duplicate while the first is running   (e) a duplicate after completion
    A  transport lost after submission      B  capability unavailable on one transport      C  held Blender / Unity
    D  worker lost, owner replaced          E  failed or regressing repair                  F  stale / missing / contradictory evidence
    G  resource shortage                    H  missing source / ambiguous / unsupported     I  visual interaction unavailable"""
import json
import os
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.avatar import blender_lock as BL, bridge, finish as FIN
from factory.ops import jobs as J, operations as OPS, registry
from factory.ops import transport as T
from tests.fixtures.finish_mission import toy
from tests.unit.phase.test_component_digest import BODY, GARM, TROUSER_JOB, membership, snapshot
from tests.unit.pipeline import test_component_checklist as CK
from tests.unit.pipeline.test_finish_execution import digest, setup_job
from tests.unit.pipeline.test_finish_loop import A as SHA_A, B as SHA_B
from tools.phase import component_digest as CD, component_membership as CM, finish_methods as FM, plan_gate, ship_finish_chain as SFC, writer_gate
from tools.runtime_probe import unity_run as UR

PRODUCT, LABEL = "another-avatar", "finish:another-avatar:collar-gap"
FAKE_BLENDER = "verified-blender.exe"
REPAIRED, REGRESSED = b"repaired candidate", b"regressed candidate"


def cat(doc):
    return (doc["failure"] or {}).get("category")


def _cache_snapshot(repo, snap, data):
    """Put a synthetic part snapshot where the preservation gate caches the snapshot of the blend with these bytes."""
    sha = digest_bytes(data)
    snap["blend"] = {"sha256": sha}
    d = repo / "builds" / "_avatar" / "_component-snapshots"
    d.mkdir(parents=True, exist_ok=True)
    CD.save(snap, d / sha)
    return sha


def digest_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def age(*paths, seconds=1000.0):
    """Make records look `seconds` old: the reconciliation waits for a just-prepared or just-finished job before it concludes anything."""
    t = time.time() - seconds
    for p in paths:
        for f in ([p] if Path(p).is_file() else [x for x in Path(p).rglob("*") if x.is_file()]):
            os.utime(f, (t, t))


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A tmp repo with ONE prepared, scoped repair job on a part-gated product.  Only the Blender process is fake: `launches` is every time one would have started."""
    monkeypatch.setenv("AF_BLENDER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(plan_gate, "check", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "grant", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "classify", lambda script, repo_root=None: {"class": "non_visible"})
    monkeypatch.setattr(FM, "locate_blender", lambda config: SimpleNamespace(exe=Path(FAKE_BLENDER)), raising=False)
    monkeypatch.setattr(BL, "wait_then_register", lambda label, cmd, repo_root=None, **kw: ([], 0.0))          # the host's blender.exe probe: no other Blender on this fixture host
    monkeypatch.setattr(OPS.B, "capacity", lambda repo, product: {"ok": True, "why": "fixture"}, raising=False)
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {}, raising=False)
    monkeypatch.setattr("factory.storage.ram_admission", lambda *a, **k: {"ok": True, "why": "fixture", "numbers": {}})
    monkeypatch.setattr(OPS.B, "storage_measure", lambda repo: {"free_bytes": 500 * 2 ** 30, "items": {}}, raising=False)      # a roomy fixture disk: never the developer's real one
    job = setup_job(tmp_path)
    repairs = tmp_path / "builds" / "_missions" / PRODUCT / "repairs" / "collar-gap"
    job["spec"].update(out_blend=str(repairs / "attempt-1.blend"), report=str(repairs / "attempt-1.report.json"), mutable_scope=TROUSER_JOB)
    (tmp_path / "avatar-projects" / PRODUCT).mkdir(parents=True, exist_ok=True)        # setup_job already put the collar's reference package there
    (tmp_path / "avatar-projects" / PRODUCT / "coverage.json").write_text(json.dumps({"require_build": False, "obligations": [], "components": {"parts": [{"id": c} for c in ("torso", "hand_left", "trousers", "cuffs")]}}), "utf-8")
    base = snapshot()
    CM.add_pin(tmp_path, PRODUCT, membership(base))
    _cache_snapshot(tmp_path, base, b"candidate")
    good = snapshot()
    good["objects"][GARM]["verts"][0, 0] += 0.001
    good["objects"][GARM]["keys"]["Basis"][0, 0] += 0.001
    _cache_snapshot(tmp_path, good, REPAIRED)
    bad = snapshot()
    bad["objects"][BODY]["weights"][8] = [0, 0, 0, 1]
    _cache_snapshot(tmp_path, bad, REGRESSED)
    w = SimpleNamespace(repo=tmp_path, job=job, launches=[], behave="ok", during=None, die_before_recording=False, repairs=repairs,
                        receipt=repairs / "attempt-1.report.execution.json", out=repairs / "attempt-1.blend", report=repairs / "attempt-1.report.json")
    real_popen = BL.subprocess.Popen

    class FakeBlender:
        returncode = 0
        pid = os.getpid()                                                 # a live pid, so the queue registry lists this job while it "runs"

        def __init__(self, spec):
            self.spec = spec

        def communicate(self):
            if w.during:
                w.during()
            if w.behave in ("ok", "regress", "die-mid"):
                Path(self.spec["out_blend"]).write_bytes(REGRESSED if w.behave == "regress" else REPAIRED)
            if w.behave == "die-mid":
                raise KeyboardInterrupt("the worker and its writer were killed")        # not an Exception: nothing above records anything, as a killed process would not
            Path(self.spec["report"]).write_text(json.dumps({"invariants": {"ok": True}}))
            return "", ""

    def popen(cmd, *a, **kw):
        if not (isinstance(cmd, (list, tuple)) and str(cmd[0]) == FAKE_BLENDER):
            return real_popen(cmd, *a, **kw)                              # tasklist and friends stay real
        w.launches.append(cmd)
        if w.behave == "never-start":
            raise KeyboardInterrupt("the worker was killed before the writer started")
        return FakeBlender(json.loads(Path(cmd[-1]).read_text()))
    monkeypatch.setattr(BL.subprocess, "Popen", popen)
    real_run = BL.run_registered

    def run_registered(cmd, label, **kw):
        r = real_run(cmd, label, **kw)
        if w.die_before_recording:
            raise KeyboardInterrupt("the worker was killed after the writer and its postflight finished, before run_repair recorded the result")
        return r
    monkeypatch.setattr(BL, "run_registered", run_registered)
    w.call = lambda op, **args: registry.call(tmp_path, op, args)
    w.attempts = lambda: [a["outcome"] for d in FIN.DI.inventory(tmp_path, PRODUCT, "repair-1", job["candidate_sha256"])["defects"] for a in d["attempts"]]
    return w


# =========================================================================== identity lives in the executor's records; (e) a duplicate after completion
def test_the_operation_identity_is_bound_into_the_repair_receipt_and_a_duplicate_returns_the_recorded_outcome(world):
    first = world.call("finish-repair", job=world.job, request_id="rq-1")
    assert first["state"] == "OK" and first["stage"] == "AWAITING_VERIFICATION" and first["candidate"]["sha256"] == world.job["candidate_sha256"]
    assert first["preservation"]["ok"] is True and first["preservation"]["record"].endswith("attempt-1.blend.preservation.json")          # the gate's own postflight record
    bound = json.loads(world.receipt.read_text())["job"]
    assert bound["operation_id"] == first["operation_id"] and bound["request_id"] == "rq-1" and first["operation_id"].startswith("op-")
    assert J.strip_identity(bound) == world.job                                                                                           # the job is otherwise exactly what was asked
    again = world.call("finish-repair", job=world.job)                                                                                    # (e) no key at all: the content is the identity
    other = world.call("finish-repair", job=world.job, request_id="rq-2")                                                                 # another caller's key: still the same operation
    assert again == first and other == first and len(world.launches) == 1 and world.attempts() == ["unverified"]
    for ident in (first["operation_id"], "rq-1"):                                                                                         # found again by either id, by scanning the receipts
        seen = world.call("job-status", operation_id=ident)
        assert seen["operation_id"] == first["operation_id"] and seen["stage"] == "AWAITING_VERIFICATION" and seen["data"]["receipt"].endswith("attempt-1.report.execution.json")
    assert not (world.repo / "builds" / "_ops").exists()                                                                                  # no operations ledger, no index
    changed = json.loads(json.dumps(world.job))
    changed["spec"].update(out_blend=str(world.repairs / "attempt-2.blend"), report=str(world.repairs / "attempt-2.report.json"), hypothesis_rev="2")
    reused = world.call("finish-repair", job=changed, request_id="rq-1")                                                                  # the same key for a different job
    assert cat(reused) == "POLICY_REFUSED" and "rq-1" in reused["failure"]["detail"] and len(world.launches) == 1
    squat = dict(world.job, hypothesis_rev="3")                                                                                           # a different job on the same report path
    assert cat(world.call("finish-repair", job=squat)) == "POLICY_REFUSED" and len(world.launches) == 1


def test_a_receipt_written_by_another_dispatcher_has_the_same_derivable_identity(world):
    FIN.run_repair(world.repo, world.job)                                                                                                 # af-avatar finish-repair / the mission: no id in the job
    assert "operation_id" not in json.loads(world.receipt.read_text())["job"] and len(world.launches) == 1
    doc = world.call("finish-repair", job=world.job, request_id="rq-late")
    assert doc["state"] == "OK" and doc["stage"] == "AWAITING_VERIFICATION" and len(world.launches) == 1
    assert world.call("job-status", operation_id=doc["operation_id"])["stage"] == "AWAITING_VERIFICATION"
    assert world.call("job-status", operation_id="rq-late")["data"] == {"job_state": "NOT_RECORDED"}                                      # that key was never recorded: it finds nothing, and says so


def test_a_job_without_a_declared_scope_is_refused_before_anything_and_the_gates_words_are_returned(world):
    bare = json.loads(json.dumps(world.job))
    del bare["spec"]["mutable_scope"]
    doc = world.call("finish-repair", job=bare)
    assert doc["state"] == "REFUSED" and cat(doc) == "POLICY_REFUSED" and "mutable_scope" in doc["failure"]["detail"] and world.launches == [] and not world.receipt.exists()
    world.job["method"] = "projection_to_source"                                                       # not allowed for the item class: finish.run_repair's own refusal
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "REFUSED" and cat(doc) == "POLICY_REFUSED" and doc["failure"]["detail"] == "method is not allowed for the declared item class and defect" and world.launches == []


# =========================================================================== (a) dead after PREPARED, before the writer started
def test_a_dispatch_that_died_after_prepared_and_before_the_writer_is_reported_with_what_is_missing_and_never_relaunched(world):
    world.behave = "never-start"
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job, request_id="rq-a")
    assert json.loads(world.receipt.read_text())["state"] == "PREPARED" and len(world.launches) == 1 and not world.out.exists()
    world.behave = "ok"
    fresh = world.call("finish-repair", job=world.job, request_id="rq-a")                              # at once: its dispatcher may still be on its way to the queue
    assert fresh["state"] == "PENDING" and fresh["stage"] == "STARTING" and len(world.launches) == 1
    age(world.repairs)
    for op, args in (("finish-repair", {"job": world.job, "request_id": "rq-a"}), ("job-resume", {"operation_id": "rq-a"}), ("job-status", {"operation_id": "rq-a"})):
        doc = world.call(op, **args)
        assert doc["state"] == "FAILED" and cat(doc) == "WORKER_LOST" and doc["stage"] == "INTERRUPTED" and "NOT relaunched" in doc["summary"]
        assert "the declared output" in doc["failure"]["detail"] and "the writer's report" in doc["failure"]["detail"] and doc["candidate"]["sha256"] == world.job["candidate_sha256"]
    assert len(world.launches) == 1 and world.attempts() == [] and json.loads(world.receipt.read_text())["state"] == "PREPARED"            # nothing ran, no attempt recorded, the record is untouched
    nxt = json.loads(json.dumps(world.job))                                                            # another attempt is a NEW prepared job: new report and output paths
    nxt["spec"].update(out_blend=str(world.repairs / "attempt-2.blend"), report=str(world.repairs / "attempt-2.report.json"))
    done = world.call("finish-repair", job=nxt)
    assert done["state"] == "OK" and done["operation_id"] != doc["operation_id"] and len(world.launches) == 2


def test_a_writer_killed_mid_run_leaves_exactly_what_it_wrote_and_what_it_did_not(world):
    world.behave = "die-mid"
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)
    age(world.repairs)
    doc = world.call("job-status", operation_id=J.repair_identity(world.job))
    assert doc["stage"] == "INTERRUPTED" and cat(doc) == "WORKER_LOST" and "the writer's report" in doc["failure"]["detail"] and "the declared output" not in doc["failure"]["detail"]
    assert {e["kind"] for e in doc["evidence"]} == {"receipt", "writer-spec", "unverified-output"} and len(world.launches) == 1


# =========================================================================== (b) the writer finished; the caller died before run_repair recorded the result
def test_a_writer_that_finished_before_its_result_was_recorded_is_adopted_from_its_artifacts_and_not_launched_again(world):
    world.die_before_recording = True
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job, request_id="rq-b")
    world.die_before_recording = False
    assert json.loads(world.receipt.read_text())["state"] == "PREPARED" and world.out.is_file() and world.report.is_file() and Path(str(world.out) + ".preservation.json").is_file()
    assert world.attempts() == [] and len(world.launches) == 1
    soon = world.call("finish-repair", job=world.job, request_id="rq-b")                               # its dispatcher could be alive and recording this very moment
    assert soon["state"] == "PENDING" and soon["stage"] == "FINISHING" and world.attempts() == []
    age(world.repairs)
    seen = world.call("job-status", operation_id="rq-b")                                              # a read: it says what resume will do and changes nothing
    assert seen["state"] == "PENDING" and seen["stage"] == "COMPLETED_UNRECORDED" and seen["next_permitted"][0]["operation"] == "job-resume" and json.loads(world.receipt.read_text())["state"] == "PREPARED"
    doc = world.call("finish-repair", job=world.job, request_id="rq-b")                                # the duplicate adopts the completed outcome
    assert doc["state"] == "OK" and doc["stage"] == "AWAITING_VERIFICATION" and doc["summary"].startswith("adopted from the artifacts of an interrupted dispatch (no writer was started)")
    assert doc["data"]["reconciled"]["from"] == "COMPLETED_UNRECORDED" and doc["data"]["reconciled"]["exit_zero_proven_by"].endswith("attempt-1.blend.preservation.json")
    receipt = json.loads(world.receipt.read_text())
    assert receipt["state"] == "AWAITING_VERIFICATION" and receipt["output_sha256"] == digest(world.out) and receipt["job"]["request_id"] == "rq-b" and receipt["reconciled"]["exit_status_observed"] is False
    assert world.attempts() == ["unverified"] and len(world.launches) == 1                              # recorded exactly as run_repair would have, once; no second writer
    assert FIN.finish_status(world.repo, PRODUCT, world.job["candidate_sha256"])["next_actions"][0]["action"] == "VERIFY_REPAIR"
    again = world.call("job-resume", operation_id="rq-b")
    assert again["state"] == "OK" and "reconciled" not in again["data"] and world.attempts() == ["unverified"] and len(world.launches) == 1


def test_an_unrecorded_result_that_lacks_a_piece_is_not_adopted_and_the_missing_piece_is_named(world):
    world.die_before_recording = True
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)
    world.die_before_recording = False
    Path(str(world.out) + ".preservation.json").rename(world.repairs / "moved-away.json")              # the gate's record of what changed is gone
    age(world.repairs)
    doc = world.call("job-resume", operation_id=J.repair_identity(world.job))
    assert doc["state"] == "FAILED" and doc["stage"] == "INTERRUPTED" and "the preservation record" in doc["failure"]["detail"] and "postflight did not finish" in doc["failure"]["detail"]
    assert world.attempts() == [] and len(world.launches) == 1 and json.loads(world.receipt.read_text())["state"] == "PREPARED"


def test_an_unrecorded_result_the_gate_rejected_is_adopted_as_a_failed_attempt(world):
    world.behave = "regress"                                                                           # the postflight refuses it (hand weights changed under a trousers scope)...
    real = FM.run_writer
    FM.run_writer = lambda *a, **k: (real(*a, **k), (_ for _ in ()).throw(KeyboardInterrupt("killed after the gate refused, before the failure was recorded")))[0]
    try:
        with pytest.raises(KeyboardInterrupt):
            world.call("finish-repair", job=world.job)
    finally:
        FM.run_writer = real
    assert json.loads(world.receipt.read_text())["state"] == "PREPARED" and json.loads(Path(str(world.out) + ".preservation.json").read_text())["ok"] is False
    age(world.repairs)
    assert world.call("job-status", operation_id=J.repair_identity(world.job))["stage"] == "REJECTED_UNRECORDED"
    doc = world.call("job-resume", operation_id=J.repair_identity(world.job))
    assert doc["state"] == "FAILED" and cat(doc) == "REGRESSION_REJECTED" and doc["candidate"]["sha256"] == world.job["candidate_sha256"] and "retained as the last verified candidate" in doc["summary"]
    assert "hand_left: weights changed outside the authorized scope" in doc["failure"]["detail"] and world.attempts() == ["failed"] and len(world.launches) == 1


# =========================================================================== (d) a duplicate while the first is still running
def test_a_duplicate_arriving_while_the_writer_runs_is_pending_and_starts_no_second_writer(world):
    seen = []
    world.during = lambda: seen.append((world.call("finish-repair", job=world.job, request_id="rq-dup"), world.call("job-status", operation_id=J.repair_identity(world.job)),
                                        world.call("job-cancel", operation_id=J.repair_identity(world.job)), [h["label"] for h in BL.holders(world.repo)]))
    first = world.call("finish-repair", job=world.job)
    dup, status, cancel, holders = seen[0]
    assert holders == [LABEL] and dup["state"] == "PENDING" and dup["stage"] == "RUNNING" and LABEL in dup["summary"] and status["stage"] == "RUNNING"
    assert cancel["state"] == "REFUSED" and cat(cancel) == "UNSUPPORTED" and "nothing was terminated" in cancel["summary"] and "never terminated mid-save" in cancel["failure"]["detail"]
    assert first["state"] == "OK" and len(world.launches) == 1 and world.attempts() == ["unverified"]
    assert world.call("finish-repair", job=world.job, request_id="rq-dup") == first                     # and after it ended, the duplicate gets the recorded outcome


# =========================================================================== A  transport lost after submission
def _lossy(repo, lose, reach_status=True):
    """A transport whose connection drops on the first `finish-repair`.  lose='after' = the server ran it, the reply was lost; 'before' = the request never arrived."""
    sent = []

    def send(op, args):
        sent.append(op)
        if op == "finish-repair" and sent.count(op) == 1:
            if lose == "after":
                registry.call(repo, op, args)
            raise T.TransportError("connection reset", sent=True)
        if op == "job-status" and not reach_status:
            raise T.TransportError("unreachable", sent=True)
        return registry.call(repo, op, args)
    return send, sent


def test_A_a_disconnect_after_submission_reconciles_to_the_recorded_job_before_any_retry(world):
    send, sent = _lossy(world.repo, "after")
    doc = T.call_with_recovery("finish-repair", {"job": world.job}, [("mcp", send)])
    assert sent == ["finish-repair", "job-status"] and len(world.launches) == 1                          # reconciled through the receipt (the request id is in it); the mutation was never sent again
    assert doc["operation"] == "job-status" and doc["state"] == "OK" and doc["stage"] == "AWAITING_VERIFICATION"


def test_A_an_unknown_outcome_is_reported_as_such_and_never_launches_a_second_writer(world):
    send, sent = _lossy(world.repo, "after", reach_status=False)
    doc = T.call_with_recovery("finish-repair", {"job": world.job}, [("mcp", send)], request_id="rq-lost")
    assert doc["state"] == "UNKNOWN" and cat(doc) == "TRANSPORT_UNKNOWN_OUTCOME" and "NOT sent again" in doc["failure"]["detail"]
    assert sent.count("finish-repair") == 1 and len(world.launches) == 1 and doc["next_permitted"][0]["operation"] == "job-status"
    assert world.call("job-status", operation_id="rq-lost")["stage"] == "AWAITING_VERIFICATION"          # later, the same id reconciles to the one job that ran


def test_A_a_request_that_never_arrived_is_sent_once_more_only_after_the_records_say_nothing_was_accepted(world):
    send, sent = _lossy(world.repo, "before")
    doc = T.call_with_recovery("finish-repair", {"job": world.job}, [("mcp", send)])
    assert sent == ["finish-repair", "job-status", "finish-repair"] and len(world.launches) == 1 and doc["state"] == "OK"


# =========================================================================== B  capability unavailable on one transport
def test_B_a_read_only_surface_falls_back_to_the_same_registered_operation_and_a_refusal_is_not_retried(world):
    from tools.mcp import factory_ops_server as S
    server = S.Server(world.repo, read_only=True)
    used = []

    def mcp(op, args):
        used.append(("mcp", op))
        return server.call_tool(op, args)["structuredContent"]

    def cli(op, args):
        used.append(("cli", op))
        return registry.call(world.repo, op, args)
    doc = T.call_with_recovery("finish-repair", {"job": world.job}, [("mcp", mcp), ("cli", cli)], request_id="rq-b")
    assert used == [("mcp", "finish-repair"), ("cli", "finish-repair")] and doc["state"] == "OK" and doc["data"]["request_id"] == "rq-b" and len(world.launches) == 1
    used.clear()
    bare = json.loads(json.dumps(world.job))
    del bare["spec"]["mutable_scope"]
    full = S.Server(world.repo)
    doc = T.call_with_recovery("finish-repair", {"job": bare}, [("mcp", lambda op, a: used.append(("mcp", op)) or full.call_tool(op, a)["structuredContent"]), ("cli", cli)])
    assert cat(doc) == "POLICY_REFUSED" and used == [("mcp", "finish-repair")] and len(world.launches) == 1          # the refusal is final on every transport
    unreachable = lambda op, a: (_ for _ in ()).throw(T.TransportError("server not running", sent=False))
    assert T.call_with_recovery("job-status", {"operation_id": "rq-b"}, [("mcp", unreachable), ("cli", cli)])["stage"] == "AWAITING_VERIFICATION"
    assert cat(T.call_with_recovery("job-status", {"operation_id": "rq-b"}, [("mcp", unreachable)])) == "CAPABILITY_UNAVAILABLE"


# =========================================================================== C  held lease
def test_C_a_held_blender_is_pending_names_what_it_waits_for_and_accepts_nothing(world, monkeypatch):
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {"blender": "blender_lock: finish:lord-z:other-defect"})
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "PENDING" and cat(doc) == "LEASE_HELD" and doc["failure"]["detail"] == "waiting for: blender_lock: finish:lord-z:other-defect"
    assert world.launches == [] and not world.receipt.exists() and "nothing was terminated" in doc["summary"] and "Nothing was accepted" in doc["summary"]
    assert world.call("job-cancel", operation_id=doc["operation_id"])["data"] == {"job_state": "NOT_RECORDED"}          # so there is nothing to cancel either
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {})
    assert world.call("finish-repair", job=world.job)["state"] == "OK" and len(world.launches) == 1          # the same request, once the holder ended


def test_C_a_prepared_job_behind_another_holder_is_queued_not_interrupted(world, monkeypatch):
    world.behave = "never-start"
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job)
    age(world.repairs)
    monkeypatch.setattr(OPS.B, "blender_holders", lambda repo: [{"label": "component-snapshot", "blender_pid": 77}])
    doc = world.call("job-status", operation_id=J.repair_identity(world.job))
    assert doc["state"] == "PENDING" and doc["stage"] == "QUEUED" and cat(doc) == "LEASE_HELD" and "component-snapshot (pid 77)" in doc["failure"]["detail"] and len(world.launches) == 1


# =========================================================================== D  owner replaced
def test_D_a_replaced_owner_can_neither_dispatch_nor_adopt_and_the_current_owner_can(world):
    from tools.af import mission as MI
    old = MI.claim_owner(world.repo, PRODUCT, 60)
    new = MI.claim_owner(world.repo, PRODUCT, 60)                                                       # reassignment: the epoch is bumped, which revokes the old owner
    assert new == old + 1
    doc = world.call("finish-repair", job=world.job, owner_epoch=old)
    assert doc["state"] == "REFUSED" and cat(doc) == "WORKER_LOST" and "superseded" in doc["failure"]["detail"] and world.launches == [] and not world.receipt.exists()
    world.die_before_recording = True
    with pytest.raises(KeyboardInterrupt):
        world.call("finish-repair", job=world.job, owner_epoch=new)
    world.die_before_recording = False
    age(world.repairs)
    stale = world.call("job-resume", operation_id=J.repair_identity(world.job), owner_epoch=old)        # the replaced owner may not complete the record either
    assert cat(stale) == "WORKER_LOST" and world.attempts() == [] and json.loads(world.receipt.read_text())["state"] == "PREPARED"
    assert world.call("job-resume", operation_id=J.repair_identity(world.job), owner_epoch=new)["stage"] == "AWAITING_VERIFICATION" and world.attempts() == ["unverified"] and len(world.launches) == 1


# =========================================================================== E  failed or regressing repair
def test_E_a_regressing_output_is_rejected_by_the_real_gate_the_last_verified_candidate_is_retained_and_the_reason_is_recorded(world):
    world.behave = "regress"
    doc = world.call("finish-repair", job=world.job)
    parent = world.job["candidate_sha256"]
    assert doc["state"] == "FAILED" and cat(doc) == "REGRESSION_REJECTED" and doc["candidate"]["sha256"] == parent                  # the candidate named is the retained input, never the output
    assert "REJECTED" in doc["summary"] and "retained as the last verified candidate" in doc["summary"] and "no older appearance is substituted" in doc["summary"]
    assert "hand_left: weights changed outside the authorized scope" in doc["failure"]["detail"] and "Retained: %s" % parent[:12] in doc["failure"]["detail"]
    assert doc["preservation"]["ok"] is False and doc["data"]["output_rejected"]["sha256"] == digest_bytes(REGRESSED) != parent and doc["data"]["evidence_not_carried"] is not None
    receipt = json.loads(world.receipt.read_text())
    assert receipt["state"] == "REPAIR_FAILED" and "outside the authorized scope" in receipt["problems"][0]                          # the reason is in the executor's own record
    status = FIN.finish_status(world.repo, PRODUCT, parent)
    assert status["state"] == FIN.NOT_COMPLETE and status["next_actions"][0]["action"] == "REASSESS_REPAIR"                          # the defect stays open on the retained candidate
    assert world.call("finish-repair", job=world.job) == doc and len(world.launches) == 1 and world.attempts() == ["failed"]         # asking again re-reads the rejection; nothing reruns


@pytest.fixture
def parts(tmp_path):
    """A product with declared parts, a pinned parent (bytes b'a') whose checks are measured, and a place for a successor (bytes b'b')."""
    CK._world(tmp_path)
    for oid in ("hand_gestures|deformation", "trousers|deformation", "toggle:cuffs|toggle"):
        CK._measure(tmp_path, oid)
    parent, succ = tmp_path / "parent.blend", tmp_path / "successor.blend"
    parent.write_bytes(b"a")
    succ.write_bytes(b"b")
    verify = lambda **kw: registry.call(tmp_path, "preservation-verify", {"product": "p", "parent": str(parent), "successor": str(succ), **kw})
    return SimpleNamespace(repo=tmp_path, parent=parent, succ=succ, verify=verify)


def _successor(p, hand_weights=False):
    b = CK._garment_only_successor(p.repo)
    if hand_weights:
        b["objects"][BODY]["weights"][8] = [0, 0, 0, 1]
        CK._snap(p.repo, b, SHA_B)
    return b


def test_E_verifying_against_the_exact_parent_rejects_an_out_of_scope_successor_and_lists_the_evidence_that_does_not_carry(parts):
    _successor(parts, hand_weights=True)
    doc = parts.verify(scope={"mutable_scope": TROUSER_JOB})
    assert doc["state"] == "REFUSED" and cat(doc) == "REGRESSION_REJECTED" and doc["candidate"]["sha256"] == SHA_A and doc["preservation"]["ok"] is False
    assert any("hand_left: weights changed outside the authorized scope" in x for x in doc["preservation"]["problems"])
    assert ["hand_left", "weights", 1] in doc["data"]["changed"] and "retained as the last verified candidate" in doc["summary"]
    lost = {x["id"]: x["why"] for x in doc["data"]["evidence_not_carried"]}
    assert lost["hand_gestures|deformation"] == "hand_left changed (weights)" and "toggle:cuffs|toggle" not in lost                 # only what depends on the changed data is invalidated
    assert len(CK.CV.rows(parts.repo, "p")) == 3                                                                                    # a read: no coverage row, no proof


def test_E_an_in_scope_successor_is_preserved_and_a_later_failing_measurement_of_it_is_a_regression(parts):
    _successor(parts)
    ok = parts.verify(scope={"mutable_scope": TROUSER_JOB})
    assert ok["state"] == "OK" and ok["stage"] == "PRESERVED" and ok["preservation"] == {"ok": True, "record": None, "problems": []} and ok["data"]["changed"] == [["trousers", "positions", 1]]
    assert "not verification of the repair" in ok["summary"] and ok["candidate"]["sha256"] == SHA_A
    CK._measure(parts.repo, "trousers|deformation", cand=SHA_B, verdict="FAIL")
    bad = parts.verify(scope={"mutable_scope": TROUSER_JOB})
    assert bad["state"] == "REFUSED" and cat(bad) == "REGRESSION_REJECTED" and "regressing" in bad["summary"] and bad["data"]["regressions"][0]["id"] == "trousers|deformation"


def test_E_a_check_that_fails_on_the_parent_too_is_an_unrepaired_defect_not_a_regression(parts):
    """Found on the real z4c -> z4d pair: the finger checks fail on both candidates and the changed rows are exactly the declared ones.  Still failing is not getting worse."""
    _successor(parts)
    CK._measure(parts.repo, "hand_gestures|deformation", cand=SHA_A, verdict="FAIL", tag="-later")
    CK._measure(parts.repo, "hand_gestures|deformation", cand=SHA_B, verdict="FAIL")
    doc = parts.verify(scope={"mutable_scope": TROUSER_JOB})
    assert doc["state"] == "OK" and doc["data"]["regressions"] == [] and [u["id"] for u in doc["data"]["still_failing"]] == ["hand_gestures|deformation"]
    assert "not a regression, and not repaired" in doc["summary"] and "not verification of the repair" in doc["summary"]


# =========================================================================== F  stale / missing / contradictory evidence
def test_F_a_stale_receipt_and_a_missing_artifact_are_unknown_and_name_what_to_regenerate(world):
    first = world.call("finish-repair", job=world.job)
    world.out.write_bytes(b"some other bytes written later")
    stale = world.call("job-status", operation_id=first["operation_id"])
    assert stale["state"] == "UNKNOWN" and cat(stale) == "STALE_EVIDENCE" and stale["next_permitted"][0]["operation"] == "preservation-verify" and "stays the candidate" in stale["summary"]
    world.out.rename(world.repairs / "elsewhere.blend")
    gone = world.call("job-status", operation_id=first["operation_id"])
    assert gone["state"] == "UNKNOWN" and cat(gone) == "MISSING_ARTIFACT" and "no older result stands in for it" in gone["summary"]
    again = world.call("finish-repair", job=world.job)                                                    # the old AWAITING_VERIFICATION is not handed back, and nothing reruns
    assert {**again, "operation": "job-status"} == gone and len(world.launches) == 1


def test_F_a_preservation_record_for_other_bytes_is_never_used_and_missing_snapshots_are_named(parts):
    none = parts.verify(scope={"mutable_scope": TROUSER_JOB})                                                    # the successor has no snapshot and no record
    assert none["state"] == "UNKNOWN" and cat(none) == "MISSING_ARTIFACT" and none["preservation"]["ok"] is None
    assert [n["operation"] for n in none["next_permitted"]] == ["tools/phase/component_snapshot.py"] and SHA_B[:12] in none["next_permitted"][0]["why"]
    rec = {"schema": "af-component-preservation/1", "ok": True, "problems": [], "mutable_scope": TROUSER_JOB, "input": {"sha256": SHA_A}, "output": {"sha256": "c" * 64}}
    Path(str(parts.succ) + ".preservation.json").write_text(json.dumps(rec), "utf-8")
    old_pass = parts.verify(scope={"mutable_scope": TROUSER_JOB})
    assert old_pass["state"] == "UNKNOWN" and cat(old_pass) == "STALE_EVIDENCE" and "no earlier PASS is used" in old_pass["summary"] and "stale record" in old_pass["failure"]["detail"]
    assert cat(parts.verify()) == "MISSING_SOURCE"                                                               # and its scope is not borrowed either


def test_F_a_record_bound_to_these_bytes_is_used_when_no_snapshot_exists_and_a_contradiction_is_unknown(parts):
    rec = {"schema": "af-component-preservation/1", "ok": True, "problems": [], "changed": [["trousers", "positions", 1]], "mutable_scope": TROUSER_JOB, "input": {"sha256": SHA_A}, "output": {"sha256": SHA_B}}
    Path(str(parts.succ) + ".preservation.json").write_text(json.dumps(rec), "utf-8")
    doc = parts.verify()
    assert doc["state"] == "OK" and "not recomputed" in doc["data"]["source"] and doc["preservation"]["record"].endswith("successor.blend.preservation.json")
    _successor(parts, hand_weights=True)                                                                          # now the snapshots exist, and they contradict the record
    doc = parts.verify()
    assert doc["state"] == "UNKNOWN" and cat(doc) == "STALE_EVIDENCE" and "contradictory" in doc["summary"] and "Regenerate" in doc["failure"]["detail"]


# =========================================================================== G  resource shortage
def test_G_a_shortage_is_found_by_the_existing_capacity_preflight_before_the_writer_and_nothing_is_deleted(world, monkeypatch):
    monkeypatch.setattr(OPS.B, "capacity", lambda repo, product: SFC.capacity_preflight({}, free_gb=18.0, avail_ram_gb=32.0))
    before = sorted(str(p) for p in world.repo.rglob("*"))
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "REFUSED" and cat(doc) == "RESOURCE_SHORTAGE" and doc["failure"]["detail"].startswith("disk 18.0 GB free < floor 20")
    assert world.launches == [] and sorted(str(p) for p in world.repo.rglob("*")) == before and "nothing was deleted" in doc["summary"]
    monkeypatch.setattr(OPS.B, "capacity", lambda repo, product: SFC.capacity_preflight({}, free_gb=200.0, avail_ram_gb=32.0))
    assert world.call("finish-repair", job=world.job)["state"] == "OK"


# =========================================================================== H  missing source / ambiguous anatomy / unsupported
def test_H_a_wrong_candidate_never_launches(world):
    Path(world.job["spec"]["blend"]).write_bytes(b"not the candidate the job names")
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "REFUSED" and cat(doc) == "WRONG_CANDIDATE" and "input candidate bytes do not match the repair job" in doc["failure"]["detail"] and world.launches == []
    Path(world.job["spec"]["blend"]).write_bytes(b"candidate")
    t = toy.make(world.repo, "toy", [("d-cuff", "cuffs", "gap_mm")])
    doc = world.call("finish-repair", job=world.job, avatar=t["avatar_id"])                                       # the check af-avatar finish-repair makes
    assert cat(doc) == "WRONG_CANDIDATE" and "does not name the selected avatar's current candidate" in doc["failure"]["detail"] and world.launches == []
    Path(world.job["spec"]["blend"]).rename(world.repo / "input-moved.blend")
    assert cat(world.call("finish-repair", job=world.job)) == "MISSING_ARTIFACT" and world.launches == [] and not world.receipt.exists()


def test_H_one_operation_stopping_leaves_the_others_working(world, parts, monkeypatch):
    policy = world.repo / "contracts/pipeline/repair-methods.json"
    policy.write_text(json.dumps({"rigid_yoke": {"allowed": {"*": ["yoke_rebuild"]}, "forbidden": []}, "implemented": {}}))
    doc = world.call("finish-repair", job=world.job)
    assert doc["state"] == "REFUSED" and cat(doc) == "UNSUPPORTED" and doc["failure"]["detail"].startswith("IMPLEMENT_REPAIR") and world.launches == []
    nobody = world.call("context", avatar="nobody-here")
    assert nobody["state"] == "UNKNOWN" and cat(nobody) == "MISSING_SOURCE" and "no avatar project or manifest is named 'nobody-here'" in nobody["failure"]["detail"]
    _successor(parts)
    monkeypatch.setattr(CD, "compare", lambda *a, **k: (_ for _ in ()).throw(CD.AmbiguousMapping("two vertices of Body share a position and their weights")))
    vague = parts.verify(scope={"mutable_scope": TROUSER_JOB})
    assert vague["state"] == "UNKNOWN" and cat(vague) == "AMBIGUOUS_ANATOMY" and "nothing is guessed" in vague["summary"]
    assert cat(world.call("inspect", avatar="nobody-here", region="wrist")) == "MISSING_SOURCE"
    assert cat(world.call("no-such-operation")) == "UNSUPPORTED"
    assert world.call("job-status", operation_id="op-unknown")["data"] == {"job_state": "NOT_RECORDED"}       # and the rest still answer


# =========================================================================== captures: the real Unity runner with a child process standing in for the Editor
FAKE_EDITOR = textwrap.dedent('''
    import json, os, sys, time
    a = sys.argv[1:]
    log = a[a.index("-logFile") + 1]
    if "-executeMethod" not in a:
        open(log, "w").write("ok\\nExiting batchmode successfully now!\\n"); sys.exit(0)
    open(log, "w").write("job\\n" + "\\n".join(a) + "\\n")
    open(os.environ["FAKE_COUNT"], "a").write("launched\\n")
    mode = os.environ.get("FAKE_MODE", "write")
    val = lambda flag: a[a.index(flag) + 1] if flag in a else ""
    cap = val("-afCaptureOut")
    if mode == "hold":
        open(os.environ["FAKE_STARTED"], "w").write("x")
        t = time.time()
        while not os.path.exists(os.environ["FAKE_RELEASE"]) and time.time() - t < 20: time.sleep(0.05)
    os.makedirs(os.path.join(cap, "wrist", "rest"), exist_ok=True)
    open(os.path.join(cap, "wrist", "rest", "Left_v0.png"), "wb").write(b"png")
    if mode == "partial": sys.exit(1)                                   # the Editor died mid-capture: an image, no listing, no completion marker
    open(os.path.join(cap, "capture.json"), "w").write("{}")
    done = {"status": "COMPLETED", "exit_code": 0, "closes_editor": True, "run_id": val("-afRunId"), "avatar_id": val("-afAvatarId"), "candidate_sha256": val("-afCandidate"), "operation": val("-afOperation")}
    open(os.path.join(cap, "DONE.json"), "w").write(json.dumps(done))
''')


@pytest.fixture
def ship(tmp_path, monkeypatch):
    """A fixture ship candidate with a declared Unity capture path.  unity_run.run_project_job and run_job are the production code; the Editor is a child Python process."""
    monkeypatch.setattr(OPS.B, "capacity", lambda repo, product: {"ok": True, "why": "fixture"}, raising=False)
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {}, raising=False)              # the Unity.exe process probe; the Unity writer lease below stays real
    monkeypatch.setattr("factory.storage.ram_admission", lambda *a, **k: {"ok": True, "why": "fixture", "numbers": {}})
    monkeypatch.setattr(bridge, "find_editor", lambda repo: {"path": "Unity.exe"})
    monkeypatch.setenv("AF_CANONICAL_ROOT", str(tmp_path / "canon"))
    fake = tmp_path / "fake_unity.py"
    fake.write_text(FAKE_EDITOR, encoding="utf-8")
    count = tmp_path / "launches.txt"
    count.write_text("")
    monkeypatch.setenv("FAKE_COUNT", str(count))
    monkeypatch.setenv("FAKE_MODE", "write")
    monkeypatch.setenv("FAKE_STARTED", str(tmp_path / "started"))
    monkeypatch.setenv("FAKE_RELEASE", str(tmp_path / "release"))
    monkeypatch.setattr(UR, "run_locked", lambda editor_cmd, project, method, log, extra=(), *, observe, lease_factory, **kw:
                        UR.run_job([sys.executable, str(fake)], project, method, log, extra, lease=lease_factory(), poll=0.1, **kw))
    t = toy.make(tmp_path, "toy", [("d-cuff", "cuffs", "gap_mm")])
    proj = tmp_path / "avatar-projects" / "toy"
    fbx = tmp_path / "toy.fbx"
    fbx.write_bytes(b"exported model")
    s = SimpleNamespace(repo=tmp_path, avatar=t["avatar_id"], sha=t["sha"], fbx=fbx, proj=proj, captures=tmp_path / "builds" / "_avatar" / "toy-ship-t1" / "captures",
                        launches=lambda: len(count.read_text().splitlines()))

    def declare():
        (proj / "coverage.json").write_text(json.dumps({"require_build": False, "obligations": [], "components": {"parts": [{"id": "cuffs"}], "unity": {"asset_root": "Assets/Toy"}}}), "utf-8")
        (proj / "ship" / "chain.json").write_text(json.dumps({"prefab_stem": "Toy_Ship"}), "utf-8")
        (proj / "ship" / "export-t1.json").write_text(json.dumps({"export": {"path": str(fbx), "sha256": digest(fbx)}, "source_sha256": t["sha"]}), "utf-8")
        unity = tmp_path / "canon" / "builds" / "_unity" / "toy-ship-t1"
        (unity / "Assets" / "Toy" / "Prefabs").mkdir(parents=True)
        (unity / "Assets" / "Toy" / "Prefabs" / "Toy_Ship_t1_rt.prefab").write_text("prefab")
        (unity / "Assets" / "A.cs").write_text("class A {}", encoding="utf-8")
    s.declare = declare
    s.call = lambda op, **args: registry.call(tmp_path, op, args)
    return s


def _manifests(ship):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(ship.captures.glob("run-manifest-*.json"))]


def test_a_capture_runs_once_its_identity_is_in_the_runners_manifest_and_a_duplicate_adopts_it(ship):
    ship.declare()
    doc = ship.call("inspect", avatar=ship.avatar, region="wrist", request_id="rq-cap")
    assert doc["state"] == "OK" and doc["stage"] == "CAPTURED" and ship.launches() == 1 and doc["data"]["binding"] == "RUN_MANIFEST" and doc["data"]["runner_status"] == "COMPLETED"
    kinds = [e["kind"] for e in doc["evidence"]]
    assert kinds == ["export-record", "capture-run", "capture", "run-manifest", "capture:wrist/wrist/rest/Left_v0.png"] and all(e["sha256"] for e in doc["evidence"])
    assert "still required and still unmet" in doc["summary"] and doc["candidate"]["sha256"] == ship.sha                      # a capture is evidence for inspection, never the live inspection
    man = _manifests(ship)
    assert len(man) == 1 and man[0]["status"] == "COMPLETED" and man[0]["identity"]["operation_id"] == doc["operation_id"] and man[0]["identity"]["request_id"] == "rq-cap"
    assert man[0]["identity"]["operation"] == "ops-inspect-wrist/" + doc["operation_id"] and man[0]["candidate_sha256_before"] == digest(ship.fbx)
    again = ship.call("inspect", avatar=ship.avatar, region="wrist")                                                           # (e) the duplicate after completion
    assert again["state"] == "OK" and again["evidence"] == doc["evidence"] and "already exists and is adopted" in again["summary"] and ship.launches() == 1
    for ident in (doc["operation_id"], "rq-cap"):                                                                              # found again by either id, in the manifest
        seen = ship.call("job-status", operation_id=ident)
        assert seen["state"] == "OK" and seen["data"]["job_operation"] == "inspect" and seen["data"]["run_id"] == man[0]["run_id"]
    stop = ship.call("job-cancel", operation_id=doc["operation_id"])
    assert stop["state"] == "REFUSED" and cat(stop) == "UNSUPPORTED" and "exposes no cancel signal" in stop["failure"]["detail"]
    assert not (ship.repo / "builds" / "_ops").exists()


def test_c_an_editor_that_finished_before_the_runner_finalised_its_manifest_is_adopted_from_its_marker_and_outputs(ship, monkeypatch):
    ship.declare()
    real = UR._write_manifest
    monkeypatch.setattr(UR, "_write_manifest", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt("the runner was killed after the Editor exited 0, before its manifest")))
    with pytest.raises(KeyboardInterrupt):
        ship.call("inspect", avatar=ship.avatar, region="wrist")
    monkeypatch.setattr(UR, "_write_manifest", real)
    assert _manifests(ship) == [] and (ship.captures / ("ops-wrist-%s" % ship.sha[:12]) / "DONE.json").is_file() and ship.launches() == 1
    doc = ship.call("inspect", avatar=ship.avatar, region="wrist")
    assert doc["state"] == "OK" and doc["data"]["binding"] == "COMPLETION_MARKER" and "ended before it finalised its manifest" in doc["summary"] and ship.launches() == 1
    assert [e["kind"] for e in doc["evidence"]] == ["export-record", "capture-run", "capture", "capture:wrist/wrist/rest/Left_v0.png"]
    seen = ship.call("job-status", operation_id=doc["operation_id"])                                                           # no manifest: found through the Editor's own marker
    assert seen["state"] == "OK" and seen["data"]["binding"] == "COMPLETION_MARKER" and ship.call("job-resume", operation_id=doc["operation_id"])["state"] == "OK" and ship.launches() == 1


def test_c_a_caller_that_died_before_reading_the_runners_result_finds_the_completed_run_recorded(ship, monkeypatch):
    ship.declare()
    real = OPS.B.unity_runner
    monkeypatch.setattr(OPS.B, "unity_runner", lambda *a, **k: (real(*a, **k), (_ for _ in ()).throw(KeyboardInterrupt("the caller was killed before it read the result")))[0], raising=False)
    with pytest.raises(KeyboardInterrupt):
        ship.call("inspect", avatar=ship.avatar, region="wrist", request_id="rq-c2")
    monkeypatch.setattr(OPS.B, "unity_runner", real, raising=False)
    assert len(_manifests(ship)) == 1 and ship.launches() == 1
    doc = ship.call("inspect", avatar=ship.avatar, region="wrist", request_id="rq-c2")
    assert doc["state"] == "OK" and doc["data"]["binding"] == "RUN_MANIFEST" and ship.launches() == 1 and ship.call("job-status", operation_id="rq-c2")["state"] == "OK"


def test_c_an_editor_that_died_mid_capture_is_reported_with_what_is_missing_and_a_retry_writes_a_fresh_directory(ship, monkeypatch):
    ship.declare()
    monkeypatch.setenv("FAKE_MODE", "partial")
    doc = ship.call("inspect", avatar=ship.avatar, region="wrist")
    first = ship.captures / ("ops-wrist-%s" % ship.sha[:12])
    assert doc["state"] == "FAILED" and cat(doc) == "VISUAL_UNAVAILABLE" and doc["evidence"] == [] and "the Editor's completion marker" in doc["failure"]["detail"] and "the capture listing" in doc["failure"]["detail"]
    kept = sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file())
    lost = ship.call("job-status", operation_id=doc["operation_id"])                                                          # found through the runner's manifest, which names the outputs it expected
    assert lost["state"] == "FAILED" and lost["stage"] == "INCOMPLETE" and cat(lost) == "WORKER_LOST" and "the Editor's completion marker" in lost["failure"]["detail"] and ship.launches() == 1
    monkeypatch.setenv("FAKE_MODE", "write")
    again = ship.call("inspect", avatar=ship.avatar, region="wrist")
    assert again["state"] == "OK" and again["data"]["directory"].endswith("-r2") and ship.launches() == 2
    assert again["data"]["interrupted"][0]["missing"][0].startswith("the Editor's completion marker") and sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file()) == kept


def test_d_a_duplicate_capture_request_while_the_editor_runs_is_pending_and_starts_no_second_editor(ship, monkeypatch):
    ship.declare()
    monkeypatch.setenv("FAKE_MODE", "hold")
    box = {}
    worker = threading.Thread(target=lambda: box.update(first=ship.call("inspect", avatar=ship.avatar, region="wrist")))
    worker.start()
    try:
        t = time.time()
        while not (ship.repo / "started").exists() and time.time() - t < 30:
            time.sleep(0.05)
        assert (ship.repo / "started").exists()
        dup = ship.call("inspect", avatar=ship.avatar, region="wrist")
        assert dup["state"] == "PENDING" and cat(dup) == "LEASE_HELD" and "Unity writer lease" in dup["failure"]["detail"] and "nothing was closed" in dup["summary"] and ship.launches() == 1
    finally:
        (ship.repo / "release").write_text("go")
        worker.join(60)
    assert box["first"]["state"] == "OK" and ship.launches() == 1
    assert ship.call("inspect", avatar=ship.avatar, region="wrist")["evidence"] == box["first"]["evidence"] and ship.launches() == 1


# =========================================================================== I  visual interaction unavailable; C / G for captures
def test_I_without_a_sanctioned_capture_path_inspection_is_visual_unavailable_and_the_live_requirement_is_reported_unmet(ship):
    doc = ship.call("inspect", avatar=ship.avatar, region="wrist")
    assert doc["state"] == "REFUSED" and cat(doc) == "VISUAL_UNAVAILABLE" and "declares no Unity capture path" in doc["failure"]["detail"]
    assert "still required and still unmet" in doc["summary"] and doc["evidence"] == [] and ship.launches() == 0 and doc["candidate"]["sha256"] == ship.sha
    assert cat(ship.call("inspect", avatar=ship.avatar, region="elbow")) == "UNSUPPORTED"
    look = ship.call("preview-open", avatar=ship.avatar, lineage="toy/line")
    assert look["state"] == "REFUSED" and cat(look) == "VISUAL_UNAVAILABLE" and "no export record" in look["failure"]["detail"]


def test_I_a_capture_of_another_model_a_busy_unity_and_a_shortage_never_start_the_editor(ship, monkeypatch):
    ship.declare()
    export = ship.proj / "ship" / "export-t1.json"
    export.write_text(json.dumps({"export": {"path": str(ship.fbx), "sha256": digest(ship.fbx)}, "source_sha256": "e" * 64}), "utf-8")
    assert cat(ship.call("inspect", avatar=ship.avatar, region="wrist")) == "WRONG_CANDIDATE"
    export.write_text(json.dumps({"export": {"path": str(ship.fbx), "sha256": "d" * 64}, "source_sha256": ship.sha}), "utf-8")
    assert cat(ship.call("inspect", avatar=ship.avatar, region="wrist")) == "STALE_EVIDENCE"
    export.write_text(json.dumps({"export": {"path": str(ship.fbx), "sha256": digest(ship.fbx)}, "source_sha256": ship.sha}), "utf-8")
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {"unity": "a Unity Editor is running"})
    busy = ship.call("inspect", avatar=ship.avatar, region="fingers")
    assert busy["state"] == "PENDING" and cat(busy) == "LEASE_HELD" and "nothing was closed" in busy["summary"]
    monkeypatch.setattr(OPS.B, "host_locks", lambda repo: {})
    monkeypatch.setattr(OPS.B, "capacity", lambda repo, product: SFC.capacity_preflight({}, free_gb=21.0, avail_ram_gb=32.0))
    assert cat(ship.call("inspect", avatar=ship.avatar, region="fingers")) == "RESOURCE_SHORTAGE" and ship.launches() == 0


def test_I_opening_the_preview_is_best_effort_and_reports_queued_failed_and_open_without_touching_a_gate(ship, monkeypatch):
    ship.declare()
    asked = []

    def publish(product, lineage, tag, *, region=None, repo=None):
        asked.append((product, lineage, tag, region))
        return publish.result if not isinstance(publish.result, Exception) else (_ for _ in ()).throw(publish.result)
    monkeypatch.setattr(OPS.B, "publish_preview", publish, raising=False)
    publish.result = {"preview_id": "pv-1", "state": "CURRENT"}
    doc = ship.call("preview-open", avatar=ship.avatar, region="cuffs")
    assert doc["state"] == "OK" and asked == [("toy", "toy/line", "t1", "cuffs")] and "not approval" in doc["summary"]
    publish.result = {"preview_id": "pv-2", "state": "PREPARING", "queued": True, "message": "application lease busy; preview queued, no competing writer opened"}
    assert (ship.call("preview-open", avatar=ship.avatar)["state"], cat(ship.call("preview-open", avatar=ship.avatar))) == ("PENDING", "LEASE_HELD")
    publish.result = {"preview_id": "pv-3", "state": "AVAILABLE", "opened": False, "message": "the Unity viewer was NOT opened: COMPILE_ERRORS"}
    assert cat(ship.call("preview-open", avatar=ship.avatar)) == "VISUAL_UNAVAILABLE"
    publish.result = RuntimeError("no runtime prefab for the preview")
    doc = ship.call("preview-open", avatar=ship.avatar)
    assert doc["state"] == "REFUSED" and cat(doc) == "VISUAL_UNAVAILABLE" and "Win+PrtScn" in doc["summary"] and "still unmet" in doc["summary"]
    assert FIN.finish_status(ship.repo, "toy", ship.sha)["state"] == FIN.NOT_COMPLETE                                           # no gate moved
