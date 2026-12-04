"""Audit 2026-11-12, the diagnostic-launch gap, and Codex's review of 2def58c9 (LAUNCH-R1..R4).

`diagnostic_envelope.launch_session` is the entry point that starts the visible diagnostic session's application.  A limit the launcher does not consult is a limit that
does not exist, so these tests drive `launch_session` itself and assert on what it DID: how many times the launcher (`spawn`) was called.

    R1  the existing exclusive Blender lease is taken before the spawn and kept until the session's process ends; a lease held elsewhere, and a second concurrent launch,
        refuse; only the process the handshake verified is registered
    R2  product, candidate id, bytes and lineage are joined by the product's own ship pointer; another avatar's candidate and an invented id refuse
    R3  READY existing proves nothing: the handshake must be this launch's, name a live Blender process and the opened candidate; a failure is not retried and kills nothing
    R4  an answer of the wrong shape, and a malformed hold or lifting record, refuse; empty lists, a dead old session and a complete lift are positive controls
    R5  (Codex's re-check of ecffe269) the last process-list sample before the spawn is validated: occupied, unknown, malformed or failed refuses with no launcher call
    R6  the lease is kept while the launcher handle is alive or its state is unknown, until its exit is CONFIRMED, and while an application that appears late lives
    R6b a session the handshake VERIFIED but whose registration failed is still waited on: the lease goes only when that process is definitely not alive

Disposable fixtures and a FAKE launcher only.  No application is started: creating a process or signalling one fails the test (`no_processes`).  The gates are the real
ones where a toy file can drive them (authority / holds, the ship-pointer binding, the OS lease, the declared capacity, the storage floor arithmetic, the memory launch
check, the Blender lock registry); host readings (free disk, free memory, running processes, process liveness) are injected."""
import contextlib
import hashlib
import json
import os
import subprocess
import threading
from pathlib import Path

import pytest

from factory import storage as ST
from factory.avatar import blender_lock as BL
from factory.avatar import diagnostic_envelope as DE
from factory.recipes import learning as L
from factory.supervisor import lease
from tools.af import memory_guard as MG

PRODUCT, OTHER, REGION, OPERATION = "avatar-a", "avatar-b", "forearm-left", "target_development"
CANDIDATE_ID = "avatar-a-ship-t2"
REAL_REPO = Path(__file__).resolve().parents[3]
APP_PID = 777


@pytest.fixture(autouse=True)
def no_processes(monkeypatch):
    """no test in this file may create a process or signal one: not the application, not a probe, not a cleanup"""
    def refuse(*a, **k):
        raise AssertionError("a process was created or signalled: %r" % (a[:1],))
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "kill", refuse)
    monkeypatch.setattr(lease, "canonical_root", lambda p: Path(p).resolve())                                              # the toy checkout is its own shared root (no git)


def put(p, doc):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc), "utf-8")


@contextlib.contextmanager
def held_elsewhere(repo):
    """the canonical Blender lease held through ANOTHER handle: a real OS lock, as another writer process would hold it"""
    path = lease.WriterLease(repo).path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT)
    lease._acquire_fd(fd)
    try:
        yield
    finally:
        lease._release_fd(fd)
        os.close(fd)


def lease_is_free(repo) -> bool:
    try:
        with held_elsewhere(repo):
            return True
    except OSError:
        return False


class Proc:
    """a FAKE launcher handle.  `on_terminate`: "exit" (the request makes it exit), "ignore" (asynchronous: the request returns, it keeps running), "raise" (the request
    fails).  `poll_raises`: its state cannot be read."""

    def __init__(self, running=True, on_terminate="exit", poll_raises=False):
        self.pid, self.running, self.terminated, self.on_terminate, self.poll_raises = 555, running, 0, on_terminate, poll_raises

    def poll(self):
        if self.poll_raises:
            raise OSError("the handle's state cannot be read")
        return None if self.running else 0

    def terminate(self):
        self.terminated += 1
        if self.on_terminate == "raise":
            raise PermissionError("access denied")
        if self.on_terminate == "exit":
            self.running = False


class World:
    """a made-up checkout: avatar-a with a recorded two-step succession, a session folder holding a byte copy of its newest candidate and a driver, an authority file, a
    declared Blender capacity of one, and a fake launcher that behaves like the session driver"""

    def __init__(self, tmp_path, monkeypatch, name="w"):
        self.repo = tmp_path / name / "repo"
        self.d = tmp_path / name / "session"
        self.d.mkdir(parents=True)
        put(self.repo / lease.DAG_PATH, {"resource_classes": {"blender": {"capacity": 1}}})
        self.parent_sha = self.candidate_file("t1", b"the predecessor bytes")
        self.pointer("t1", self.parent_sha)
        self.sha = self.candidate_file("t2", b"the recorded candidate bytes")
        self.pointer("t2", self.sha, succeeds={"tag": "t1", "current_sha256": self.parent_sha})
        self.candidate = self.repo / "builds" / "source" / "t2.blend"
        self.copy = self.d / "copy_DIAGNOSTIC.blend"
        self.copy.write_bytes(self.candidate.read_bytes())
        self.driver = self.d / "session_driver.py"
        self.driver.write_text("# the session driver (never run here)\n", "utf-8")
        self.authority()
        monkeypatch.setenv("AF_BLENDER_LOCK_DIR", str(tmp_path / name / "locks"))
        self.spawned, self.registered, self.unregistered, self.procs, self.seen_during = [], [], [], [], []
        self.mode, self.proc_running = "ok", False                                                                         # what the fake application does; whether the launcher handle stays alive
        self.on_terminate, self.poll_raises, self.ticks, self.script = "exit", False, 0, None                              # launcher-handle behaviour; the fake clock; a per-tick script
        self.free_gb, self.mem_gb = 100.0, 32.0
        self.pids, self.app_pids, self.live = [], [APP_PID], set()                                                         # Blender pids now; the pids the fake application brings; live pids
        self.register_result = "ok"
        monkeypatch.setattr(MG, "host_memory", lambda: {"total_gb": 64.0, "available_gb": self.mem_gb, "committed_gb": 1.0, "commit_limit_gb": 64.0})
        self.probes = {
            "blender_pids": lambda: list(self.pids),                                                                       # host reading, injected
            "holders": lambda: BL.holders(self.repo, alive=lambda pid: True),                                              # the real registry (temporary lock folder)
            "declared_capacity": lambda: lease.require_declared_capacity(self.repo, lease.BLENDER, require_graph=True),   # the real accessor, strict
            "storage": lambda need: ST.assess(self.free_gb, float(need), ST.budget(self.repo), {}),                       # the real floor arithmetic on an injected free figure
            "memory": lambda: MG.launch_check(MG.Limits()),                                                                # the real launch check on an injected host reading
            "candidate": lambda product, cid, sha: DE.candidate_binding(self.repo, product, cid, sha),                    # the real product binding
            "alive": lambda pid: pid in self.live,                                                                         # host reading, injected
            "lease": lambda holder, digest: lease.WriterLease(self.repo, lease.BLENDER, holder=holder, mission_authority_digest=digest),   # the real OS lease
        }

    # ---- records ----
    def candidate_file(self, tag, data, product=PRODUCT):
        f = self.repo / "builds" / "source" / ("%s.blend" % tag if product == PRODUCT else "%s-%s.blend" % (product, tag))
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    def pointer(self, tag, sha, product=PRODUCT, current=None, **extra):
        name = "%s.blend" % tag if product == PRODUCT else "%s-%s.blend" % (product, tag)
        put(self.repo / "avatar-projects" / product / "ship" / ("SHIP-CANDIDATE-%s.json" % tag),
            dict({"schema": "af-pc-master-pointer/2", "current": current or str(self.repo / "builds" / "source" / name), "current_sha256": sha}, **extra))

    def authority(self, holds=(), status="ACTIVE", regions=(REGION,), raw=None, product=PRODUCT):
        put(DE.authority_path(self.repo, product), raw if raw is not None else {
            "schema": DE.AUTHORITY_SCHEMA, "product_id": product,
            "authorizations": [{"id": "round-3", "status": status, "regions": list(regions), "operations": [OPERATION], "by": "Owner", "date": "2026-11-12", "quote": "one separate target round"}],
            "holds": list(holds)})

    def request(self, **over):
        req = {"schema": DE.LAUNCH_SCHEMA, "product_id": PRODUCT, "candidate_id": CANDIDATE_ID, "candidate_sha256": self.sha, "copy": str(self.copy), "driver": str(self.driver),
               "executable": "C:/not/a/real/application.exe", "regions": [REGION], "operation": OPERATION}
        req.update(over)
        return {k: v for k, v in req.items() if v is not None}

    # ---- the fake launcher: records the call and plays the application + driver according to `mode` ----
    def spawn(self, args):
        self.spawned.append(list(args))
        self.seen_during.append({"lease_held_by_this_process": lease.held_locally(), "lease_free_for_others": lease_is_free(self.repo)})
        launch_id, m = args[-1], self.mode
        opened = {"path": str(self.copy), "sha256": DE._sha(self.copy)}
        if m != "nothing":
            self.pids = list(self.app_pids)
            self.live = set(self.app_pids)
        if m in ("ok", "wrong-launch", "dead", "not-blender", "halted"):
            sess = DE.begin_session(self.d, APP_PID, subject=opened)
            if m == "halted":
                DE.halt(self.d, sess, "started broken")
            DE.announce_ready(self.d, sess, "0" * 32 if m == "wrong-launch" else launch_id, "fake")
            if m == "dead":
                self.live.discard(APP_PID)
            if m == "not-blender":
                self.pids = [p for p in self.pids if p != APP_PID]
        elif m == "other-candidate":
            other = self.d / "other.blend"
            other.write_bytes(b"something else")
            sess = DE.begin_session(self.d, APP_PID, subject={"path": str(other), "sha256": DE._sha(other)})
            DE.announce_ready(self.d, sess, launch_id, "fake")
        elif m == "other-path":
            twin = self.d / "twin.blend"
            twin.write_bytes(self.copy.read_bytes())
            sess = DE.begin_session(self.d, APP_PID, subject={"path": str(twin), "sha256": self.sha})
            DE.announce_ready(self.d, sess, launch_id, "fake")
        elif m == "opened-nothing":                                                                                       # the application started on its factory scene: no file opened
            sess = DE.begin_session(self.d, APP_PID, subject=None)
            DE.announce_ready(self.d, sess, launch_id, "fake")
        elif m == "empty-ready":
            (self.d / "READY").write_text("", "utf-8")
        elif m == "malformed-ready":
            (self.d / "READY").write_text("{ not json", "utf-8")
        elif m == "old-format-ready":
            DE.begin_session(self.d, APP_PID, subject=opened)
            put(self.d / "READY", {"file": str(self.copy), "version": "fake"})                                             # what the driver wrote before the handshake existed
        elif m == "ready-without-session":
            put(self.d / "READY", {"schema": DE.READY_SCHEMA, "launch_id": launch_id, "session": "s", "pid": APP_PID, "opened": opened})
        elif m == "ready-other-session":
            sess = DE.begin_session(self.d, APP_PID, subject=opened)
            put(self.d / "READY", {"schema": DE.READY_SCHEMA, "launch_id": launch_id, "session": "another", "pid": APP_PID, "opened": opened})
        proc = Proc(self.proc_running, self.on_terminate, self.poll_raises)
        self.procs.append(proc)
        return proc

    def register(self, pid, label, args):
        if self.register_result != "ok":
            return self.register_result
        self.registered.append((pid, label))
        return BL.register(pid, label, args, self.repo)                                                                    # the real registry

    def unregister(self, holder):
        self.unregistered.append(holder)
        BL.unregister(Path(holder))

    def tick(self, _s=None):
        """the fake clock (it replaces sleep).  With a `script`, the test decides what happens at each tick after the outcome was recorded.  Otherwise: once the launch has
        recorded its outcome (launch.json), the application ends and a launcher handle that is still running on a SUCCESSFUL start exits by itself."""
        self.ticks += 1
        assert self.ticks < 5000, "the launch never let go: the fake world did not end what it started"
        if not (self.d / "launch.json").exists():
            return
        self.after = getattr(self, "after", 0) + 1                                                                         # samples taken after the outcome was recorded
        if self.script is not None:
            return self.script(self)
        self.seen_during.append({"while_session_lives": lease_is_free(self.repo)})
        self.live.clear()
        self.pids = []
        if json.loads((self.d / "launch.json").read_text("utf-8")).get("state") == "STARTED":
            for pr in self.procs:
                pr.running = False

    def launch(self, req=None, **kw):
        kw.setdefault("probes", self.probes)
        kw.setdefault("wait_ready_s", 0.05)
        return DE.launch_session(self.repo, self.d, self.request() if req is None else req, self.spawn, register=self.register, unregister=self.unregister,
                                 poll=0.01, hold_poll=0.01, sleep=self.tick, **kw)

    def tree(self):
        return {str(p.relative_to(self.d)): p.read_bytes() for p in sorted(self.d.rglob("*")) if p.is_file() and p.name != "LAUNCH-REFUSED.json"}


@pytest.fixture()
def w(tmp_path, monkeypatch):
    return World(tmp_path, monkeypatch)


def refused(w, word, req=None, **kw):
    """the launch is refused for a reason containing `word`, the launcher was NEVER called, the session folder is as it was (plus the refusal record), and no lease is left held"""
    before = w.tree()
    code, rec = w.launch(req, **kw)
    assert code == DE.REFUSED and rec["state"] == "REFUSED", rec
    assert any(word in r for r in rec["refusals"]), rec["refusals"]
    assert w.spawned == [] and w.registered == []                                                                          # the launcher was not invoked
    assert w.tree() == before
    assert not (w.d / "launch.json").exists()
    assert json.loads((w.d / "LAUNCH-REFUSED.json").read_text("utf-8"))["refusals"] == rec["refusals"]
    assert not lease.held_locally()
    return rec


def started(w, req=None, **kw):
    """the positive control: admitted, launched exactly once, handshake verified, session ended, lease released"""
    code, rec = w.launch(req, **kw)
    assert code == DE.OK and rec["state"] == "ENDED", rec
    assert len(w.spawned) == 1 and not lease.held_locally() and lease_is_free(w.repo)
    return rec


def failed(w, word, **kw):
    """the launcher ran ONCE, the handshake was not verified, nothing was retried, registered or killed, and the lease was released at the end"""
    code, rec = w.launch(**kw)
    assert code == DE.FAILED and rec["state"] == "HANDSHAKE_FAILED", rec
    assert any(word in p for p in rec["problems"]), rec["problems"]
    assert len(w.spawned) == 1 and w.registered == [] and BL.holders(w.repo, alive=lambda pid: True) == []
    assert rec["blender_pid"] is None and rec["holder"] is None
    assert json.loads((w.d / "launch.json").read_text("utf-8"))["state"] == "HANDSHAKE_FAILED"
    assert not lease.held_locally() and lease_is_free(w.repo)
    return rec


# ---- the valid control ---------------------------------------------------------------------------------------------------------------------------------
def test_control_a_valid_toy_launch_proceeds_exactly_once_and_ends_with_the_lease_released(w):
    assert DE.launch_problems(w.repo, w.d, w.request(), probes=w.probes) == []
    rec = started(w)
    args = w.spawned[0]
    assert args[:-1] == ["C:/not/a/real/application.exe", "--factory-startup", "--window-geometry", "30", "40", "1860", "1000", str(w.copy), "--python", str(w.driver), "--", str(w.d)]
    assert args[-1] == rec["launch_id"] and len(rec["launch_id"]) == 32
    sub = json.loads((w.d / "SUBJECT.json").read_text("utf-8"))
    assert sub["product_id"] == PRODUCT and sub["candidate_id"] == CANDIDATE_ID and sub["candidate_sha256"] == w.sha and sub["copy"] == {"path": str(w.copy), "sha256": w.sha}
    assert w.registered == [(APP_PID, "DIAGNOSTIC session avatar-a avatar-a-ship-t2")] and rec["blender_pid"] == APP_PID and w.unregistered == [rec["holder"]]
    assert rec["ready"]["launch_id"] == rec["launch_id"] and rec["ready"]["pid"] == APP_PID
    assert json.loads((w.d / "launch.json").read_text("utf-8"))["state"] == "ENDED" and not (w.d / "LAUNCH-REFUSED.json").exists()


def test_control_admission_to_launch_authorizes_no_mutating_step(w):
    """the session that was admitted still refuses a step file without an envelope: launch admission is not step authorization"""
    started(w)
    session = DE.begin_session(w.d, 4242, subject={"path": str(w.copy), "sha256": w.sha})
    step = w.d / "step.py"
    step.write_text("x = 1\n", "utf-8")
    why = DE.authorize(w.repo, w.d, {"op": "exec", "file": str(step), "session": session["session"]}, session, phase="queue")
    assert why and "WITHOUT AN ENVELOPE" in why[0]


# ---- R1: the exclusive lease -----------------------------------------------------------------------------------------------------------------------------
def test_r1_the_lease_is_held_by_this_launch_when_the_launcher_runs_and_until_the_session_ends(w):
    started(w)
    assert w.seen_during[0] == {"lease_held_by_this_process": True, "lease_free_for_others": False}                       # taken BEFORE the spawn
    assert {"while_session_lives": False} in w.seen_during                                                                 # still held while the session's process lives
    assert lease_is_free(w.repo)                                                                                           # released when it ended


def test_r1_a_lease_already_held_by_another_writer_refuses_although_no_holder_and_no_process_is_visible(w):
    with held_elsewhere(w.repo):
        with pytest.raises(lease.LeaseError):
            lease.WriterLease(w.repo).acquire()                                                                            # the existing writers' own refusal ...
        refused(w, "LEASE: the exclusive Blender lease could not be taken")                                                # ... is now this launch's too (it launched once before)
    started(w)                                                                                                             # control: once the other writer is done, the same request proceeds


def test_r1_work_in_this_process_that_already_holds_the_lease_does_not_lend_it_to_a_launch(w):
    with lease.WriterLease(w.repo):
        code, rec = w.launch()
        assert code == DE.REFUSED and any("this process already holds the Blender lease" in r for r in rec["refusals"]) and w.spawned == []
        assert lease.held_locally() and not lease_is_free(w.repo)                                                          # the refused launch did not drop the other work's lease
    started(w)


def test_r1_two_concurrent_launches_admit_exactly_one(tmp_path, monkeypatch):
    """two sessions (two folders, one checkout) pass every observation together and meet in their last check; one launcher runs"""
    a = World(tmp_path, monkeypatch, "a")
    b = World(tmp_path, monkeypatch, "b")
    b.repo, b.probes = a.repo, dict(a.probes)                                                                              # one checkout: one lease, one registry, one process list
    b.sha, b.candidate = a.sha, a.candidate
    b.copy.write_bytes(a.candidate.read_bytes())
    barrier, real_memory = threading.Barrier(2, timeout=10), a.probes["memory"]
    first = {"n": 0}

    def memory():
        first["n"] += 1
        if first["n"] <= 2:
            barrier.wait()                                                                                                 # both have seen: no holder, no process, no session
        return real_memory()
    probes = dict(a.probes, memory=memory)
    out = {}

    def run(x, key):
        x.pids, x.live = a.pids, a.live
        out[key] = DE.launch_session(a.repo, x.d, x.request(), x.spawn, probes=probes, register=x.register, unregister=x.unregister, wait_ready_s=0.05, poll=0.01, hold_poll=0.01,
                                     sleep=x.tick)
    ts = [threading.Thread(target=run, args=(a, "a")), threading.Thread(target=run, args=(b, "b"))]
    a.mode = b.mode = "nothing"                                                                                            # the fake application does nothing: only the admission is under test
    [t.start() for t in ts]
    [t.join(20) for t in ts]
    assert len(a.spawned) + len(b.spawned) == 1                                                                            # it was 2
    assert sorted(v[0] for v in out.values()) == [DE.FAILED, DE.REFUSED]                                                   # one was admitted (its fake application never reported), one refused
    loser = next(v[1] for v in out.values() if v[0] == DE.REFUSED)
    assert any("LEASE" in r for r in loser["refusals"])
    assert not lease.held_locally() and lease_is_free(a.repo)


def test_r1_control_two_launches_one_after_the_other_both_proceed(w):
    started(w)
    code, rec = w.launch()
    assert code == DE.OK and len(w.spawned) == 2


@pytest.mark.parametrize("graph, word", [("missing", "LEASE: the check could not be evaluated (LeaseError"), ("undeclared", "LEASE: the check could not be evaluated (LeaseError"),
                                         ("two", "declared Blender capacity is 2")])
def test_r1_a_capacity_nothing_declares_is_not_capacity_one(w, graph, word):
    if graph == "missing":
        (w.repo / lease.DAG_PATH).unlink()
        assert lease.require_declared_capacity(w.repo) == 1                                                                # the generic lease outside a mission is unchanged ...
    elif graph == "undeclared":
        put(w.repo / lease.DAG_PATH, {"resource_classes": {}})
    else:
        put(w.repo / lease.DAG_PATH, {"resource_classes": {"blender": {"capacity": 2}}})
    refused(w, word)                                                                                                       # ... a diagnostic launch demands the declaration


def test_r1_only_the_process_the_handshake_verified_is_registered_not_the_first_blender_seen(w):
    w.app_pids = [999, APP_PID]                                                                                            # an unrelated Blender (999) is listed first
    rec = started(w)
    assert w.registered == [(APP_PID, "DIAGNOSTIC session avatar-a avatar-a-ship-t2")] and rec["blender_pid"] == APP_PID


def test_r1_a_registered_holder_and_a_running_application_still_refuse(w):
    BL.register(31337, "another writer", ["blender", "x.blend"], w.repo)
    refused(w, "LEASE: Blender is held by another writer (pid 31337)")
    BL.unregister(BL.lock_dir(w.repo) / "31337.json")
    w.pids = [4040]
    refused(w, "another Blender is running (pid 4040)")


# ---- R2: product, candidate id, bytes and lineage --------------------------------------------------------------------------------------------------------
def test_r2_another_avatars_candidate_does_not_pass_under_this_avatars_authorization(w):
    """only avatar-b records the bytes (its own pointer, its own hold); avatar-a is authorized but records no such candidate"""
    sha_b = w.candidate_file("u1", b"avatar b's candidate", product=OTHER)
    w.pointer("u1", sha_b, product=OTHER)
    w.authority(product=OTHER, holds=[{"id": "b-paused", "regions": ["*"], "by": "Owner", "date": "2026-11-12", "reason": "paused"}])
    put(w.repo / "builds" / "source" / "CURRENT-MASTER.json", {"current": "builds/source/avatar-b-u1.blend", "current_sha256": sha_b})   # a product-blind pointer names it too
    w.copy.write_bytes(b"avatar b's candidate")
    refused(w, "records no ship pointer", w.request(candidate_sha256=sha_b, candidate_id="avatar-a-ship-u1"))
    refused(w, "the candidate id must be avatar-a-ship-<tag>", w.request(candidate_sha256=sha_b, candidate_id="avatar-b-ship-u1"))
    refused(w, "the ship pointer of avatar-a-ship-t2 records sha256", w.request(candidate_sha256=sha_b))                 # a real id of A with B's bytes


@pytest.mark.parametrize("cid", ["invented-candidate", "avatar-a-ship-", "avatar-a-ship-zz9", "avatar-a-ship-../t2", "avatar-a-asm-v5i-ship-t2"])
def test_r2_an_invented_candidate_id_refuses_and_is_never_written_as_the_subject(w, cid):
    refused(w, "CANDIDATE IDENTITY", w.request(candidate_id=cid))
    assert not (w.d / "SUBJECT.json").exists()


def test_r2_a_hash_found_only_through_a_product_blind_pointer_binds_nothing(w):
    (w.repo / "avatar-projects" / PRODUCT / "ship" / "SHIP-CANDIDATE-t2.json").unlink()
    put(w.repo / "builds" / "source" / "CURRENT-MASTER.json", {"current": "builds/source/t2.blend", "current_sha256": w.sha})
    refused(w, "records no ship pointer")


@pytest.mark.parametrize("case, word", [("rejected", "is a rejected successor"), ("orphan", "the lineage cannot be joined"), ("parent-changed", "no longer has the sha256"),
                                        ("file-changed", "does not have the recorded bytes"), ("file-missing", "does not have the recorded bytes"), ("no-file", "names no file"),
                                        ("bad-disposition", "disposition cannot be read")])
def test_r2_the_recorded_lineage_and_bytes_must_hold(w, case, word):
    succ = {"tag": "t1", "current_sha256": w.parent_sha}
    if case == "rejected":
        w.pointer("t2", w.sha, succeeds=succ, lead_disposition={"state": L.NOT_RETAINED})
    elif case == "orphan":
        w.pointer("t2", w.sha, succeeds={"tag": "t0"})
    elif case == "parent-changed":
        w.pointer("t1", "f" * 64)
    elif case == "file-changed":
        w.candidate.write_bytes(b"replaced after it was recorded")
    elif case == "file-missing":
        w.candidate.unlink()
    elif case == "no-file":
        put(w.repo / "avatar-projects" / PRODUCT / "ship" / "SHIP-CANDIDATE-t2.json", {"current_sha256": w.sha, "succeeds": succ})
    else:
        w.pointer("t2", w.sha, succeeds=succ, lead_disposition="RETAINED")
    refused(w, word)


def test_r2_control_a_first_candidate_with_no_predecessor_and_a_retained_one_are_bound(w):
    w.copy.write_bytes(b"the predecessor bytes")
    started(w, w.request(candidate_id="avatar-a-ship-t1", candidate_sha256=w.parent_sha))                                  # t1 has no `succeeds`
    w.pointer("t2", w.sha, succeeds={"tag": "t1", "current_sha256": w.parent_sha}, lead_disposition={"state": "RETAINED"})
    assert DE.candidate_binding(w.repo, PRODUCT, CANDIDATE_ID, w.sha)["ok"] is True


def test_r2_working_copy_checks(w):
    w.copy.write_bytes(b"edited after it was copied")
    refused(w, "CANDIDATE IDENTITY: the working copy")
    inside = w.d / "candidate.blend"
    inside.write_bytes(w.candidate.read_bytes())
    w.pointer("t2", w.sha, current=str(inside), succeeds={"tag": "t1", "current_sha256": w.parent_sha})
    refused(w, "IS the recorded candidate file", w.request(copy=str(inside)))


# ---- R3: the startup handshake ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode, word", [
    ("nothing", "has not reported READY"),
    ("empty-ready", "READY cannot be read"),
    ("malformed-ready", "READY cannot be read"),
    ("old-format-ready", "READY cannot be read"),
    ("wrong-launch", "not this launch"),
    ("ready-without-session", "SESSION.json cannot be read"),
    ("ready-other-session", "do not name the same session and process"),
    ("other-candidate", "did not open the candidate's bytes"),
    ("other-path", "not the working copy"),
    ("dead", "is not known to be alive"),
    ("not-blender", "is not a running Blender process"),
    ("halted", "already halted or tainted"),
])
def test_r3_ready_existing_is_not_a_verified_start(w, mode, word):
    w.mode = mode
    rec = failed(w, word)
    assert rec["recovery"]["own_launcher_stop_requested"] is False and w.procs[0].terminated == 0                         # the launcher handle had exited: nothing to stop
    assert rec["recovery"]["own_launcher_state_at_failure"] == "exited" and rec["recovery"]["own_launcher_exit_confirmed"] is True and rec["recovery"]["state"] == "RELEASED"


def test_r3_a_ready_left_by_an_earlier_session_is_removed_before_the_launch_and_cannot_stand_in(w):
    old = DE.begin_session(w.d, 1, subject={"path": str(w.copy), "sha256": w.sha})                                        # pid 1 is not alive in this world
    DE.announce_ready(w.d, old, "e" * 32, "old")
    w.mode = "nothing"
    failed(w, "has not reported READY")
    assert not (w.d / "READY").exists() and not (w.d / "SESSION.json").exists()


def test_r3_unknown_liveness_or_an_unreadable_process_list_is_not_a_verified_start(w):
    why, pid = DE.handshake_problems(w.d, w.request(), "x", alive=lambda p: True, pids_before=[], pids_now=[APP_PID])
    assert why == ["the driver has not reported READY"] and pid is None
    sess = DE.begin_session(w.d, APP_PID, subject={"path": str(w.copy), "sha256": w.sha})
    DE.announce_ready(w.d, sess, "x", "fake")
    ok = dict(alive=lambda p: True, pids_before=[], pids_now=[APP_PID])
    assert DE.handshake_problems(w.d, w.request(), "x", **ok) == ([], APP_PID)                                             # control
    for bad, word in [(dict(ok, alive=lambda p: None), "not known to be alive"), (dict(ok, alive=lambda p: "yes"), "not known to be alive"),
                      (dict(ok, alive=lambda p: 1 / 0), "not known to be alive"), (dict(ok, pids_now=None), "process list could not be read"),
                      (dict(ok, pids_now=OSError("x")), "process list could not be read"), (dict(ok, pids_before=[APP_PID]), "already running before this launch")]:
        why, _ = DE.handshake_problems(w.d, w.request(), "x", **bad)
        assert any(word in x for x in why), (bad, why)


def test_r3_a_failed_start_stops_only_its_own_launcher_handle_and_holds_the_lease_while_unverified_processes_live(w):
    w.mode, w.proc_running, w.app_pids = "malformed-ready", True, [888]                                                    # an application appeared but never verified
    rec = failed(w, "READY cannot be read")
    assert w.procs[0].terminated == 1 and rec["recovery"]["own_launcher_stop_requested"] is True                          # the handle this launch created, once
    assert rec["recovery"]["own_launcher_exit_confirmed"] is True                                                          # ... and its exit was read from the handle, not assumed
    assert rec["recovery"]["unverified_blender_processes_seen"] == [888]                                                   # reported, not killed (os.kill and process creation fail this test)
    assert {"while_session_lives": False} in w.seen_during and rec["recovery"]["released_utc"]                             # the lease was kept until that process was gone


def test_r3_control_a_launcher_that_exits_while_the_application_lives_is_not_a_failure(w):
    w.proc_running = False                                                                                                 # the Store launcher returns immediately; the application is another process
    started(w)
    assert w.procs[0].terminated == 0


def test_r3_control_a_launcher_handle_that_stays_alive_is_not_stopped_on_success(w):
    w.proc_running = True
    started(w)
    assert w.procs[0].terminated == 0


@pytest.mark.parametrize("result", [None, "", False])
def test_r3_a_verified_process_that_cannot_be_registered_is_a_failure(w, result):
    w.register_result = result
    failed(w, "could not be registered")


def test_r3_a_launcher_that_raises_is_a_failure_and_is_not_retried(w):
    calls = []

    def boom(args):
        calls.append(args)
        raise OSError("the executable is blocked")
    code, rec = DE.launch_session(w.repo, w.d, w.request(), boom, probes=w.probes, register=w.register, wait_ready_s=0.05, poll=0.01, hold_poll=0.01, sleep=w.tick)
    assert code == DE.FAILED and rec["state"] == "SPAWN_FAILED" and len(calls) == 1 and lease_is_free(w.repo) and not lease.held_locally()


# ---- R5: the last process-list sample before the spawn -------------------------------------------------------------------------------------------------------
def _third_sample(w, answer):
    """the process list answers [] to both admissions and `answer` to the last look before the spawn"""
    calls = []

    def pids():
        calls.append(1)
        if len(calls) == 3:
            if isinstance(answer, Exception):
                raise answer
            return answer
        return list(w.pids)
    return dict(w.probes, blender_pids=pids), calls


@pytest.mark.parametrize("answer, word", [
    ([909], "another Blender is running (pid 909)"), ([909, 910], "another Blender is running (pid 909, 910)"),
    (None, "LEASE: the check answered None"), ("blender.exe", "LEASE: the check answered"), ("", "LEASE: the check answered"), ({"pids": []}, "LEASE: the check answered"),
    ([True], "LEASE: the check answered"), (["909"], "LEASE: the check answered"), ([0], "LEASE: the check answered"), ((909,), "LEASE: the check answered"), (0, "LEASE: the check answered"),
    (OSError("tasklist exited 1"), "LEASE: the check could not be evaluated"), (RuntimeError("no reading"), "LEASE: the check could not be evaluated"),
], ids=["occupied", "occupied-two", "none", "text", "empty-text", "object", "boolean-entry", "text-entry", "zero-entry", "tuple", "zero", "os-error", "runtime-error"])
def test_r5_the_last_process_sample_before_the_spawn_must_be_a_readable_empty_list(w, answer, word):
    probes, calls = _third_sample(w, answer)
    refused(w, word, probes=probes)                                                                                        # zero launcher calls, folder untouched, structured refusal
    assert len(calls) == 3 and lease_is_free(w.repo)                                                                       # it was the THIRD sample that refused; the lease taken for it was given back


def test_r5_control_a_valid_empty_last_sample_launches_once(w):
    probes, calls = _third_sample(w, [])
    started(w, probes=probes)
    assert len(calls) > 3


def test_r5_a_malformed_sample_after_the_spawn_never_raises_and_never_releases_the_lease_early(w):
    """the handshake's own samples: text, None and an error while the application is alive.  The start is verified only on a readable list, and nothing propagates."""
    answers = iter(["blender.exe", None, OSError("x")])
    calls = []

    def pids():
        calls.append(1)
        if w.spawned and len(calls) <= 6:
            got = next(answers, None)
            if isinstance(got, Exception):
                raise got
            return got
        return list(w.pids)
    w.mode = "ok"
    code, rec = w.launch(probes=dict(w.probes, blender_pids=pids), wait_ready_s=5.0)
    assert code == DE.OK and rec["state"] == "ENDED" and len(w.spawned) == 1 and lease_is_free(w.repo)                     # it kept polling, then verified on a readable list


# ---- R6: ownership until the launcher handle is confirmed exited -----------------------------------------------------------------------------------------------
def _held_for(w, ticks, then):
    """a tick script: for `ticks` ticks after the outcome was recorded, prove the lease is still held; then run `then` (what finally ends the launcher / application)"""
    seen = {"n": 0, "held": [], "states": []}

    def script(world):
        seen["n"] += 1
        seen["held"].append(not lease_is_free(world.repo))
        seen["states"].append(json.loads((world.d / "launch.json").read_text("utf-8")).get("recovery", {}).get("state"))
        if seen["n"] == ticks:
            then(world)
    w.script = script
    return seen


def _end_launcher(world):
    for pr in world.procs:
        pr.running, pr.poll_raises = False, False


@pytest.mark.parametrize("on_terminate, poll_raises, requested, error", [
    ("raise", False, True, "PermissionError"),            # the stop request fails
    ("ignore", False, True, None),                        # asynchronous: the request returns, the launcher keeps running
    ("exit", True, True, None),                           # its state cannot be read (poll raises): unknown is not exited
    ("ignore", True, True, None),
], ids=["terminate-fails", "terminate-is-only-a-request", "state-unknown", "state-unknown-and-ignored"])
def test_r6_the_lease_is_kept_while_the_launcher_handle_is_alive_or_unknown_and_no_application_is_visible_yet(w, on_terminate, poll_raises, requested, error):
    w.mode, w.proc_running, w.on_terminate, w.poll_raises = "nothing", True, on_terminate, poll_raises                    # no Blender process appeared: the launcher is still starting it
    seen = _held_for(w, 40, _end_launcher)
    rec = failed(w, "has not reported READY")                                                                              # `failed` asserts one launcher call, nothing registered, lease free AT THE END
    assert seen["n"] >= 40 and all(seen["held"][:40]) and set(seen["states"][:40]) == {"HOLDING_LEASE"}                    # 40 samples with the launcher alive: still owned (it released at once)
    r = rec["recovery"]
    assert w.procs[0].terminated == 1 and r["own_launcher_stop_requested"] is requested                                    # ONE request, never repeated
    assert (r["own_launcher_stop_request_error"] or "").startswith(error) if error else r["own_launcher_stop_request_error"] is None
    assert r["own_launcher_exit_confirmed"] is True and r["state"] == "RELEASED"                                           # written only after poll() answered


def test_r6_a_delayed_exit_is_waited_for_and_the_record_says_holding_until_it_is_confirmed(w):
    w.mode, w.proc_running, w.on_terminate = "nothing", True, "ignore"
    seen = _held_for(w, 7, _end_launcher)                                                                                  # the launcher exits on its own a few samples later
    rec = failed(w, "has not reported READY")
    assert all(seen["held"][:7]) and rec["recovery"]["own_launcher_exit_confirmed"] is True


def test_r6_an_application_that_appears_late_keeps_the_lease_and_is_reported_not_killed(w):
    """the launcher exits at once and no Blender is visible when the handshake times out; the application appears afterwards"""
    w.mode = "nothing"
    plan = {"n": 0, "held": []}

    def script(world):
        plan["n"] += 1
        plan["held"].append(not lease_is_free(world.repo))
        if plan["n"] == 2:
            world.pids, world.live = [4141], {4141}                                                                        # appears on the second quiet-looking sample
        if plan["n"] == 30:
            world.pids, world.live = [], set()                                                                             # a person closed it
    w.script = script
    rec = failed(w, "has not reported READY")
    assert plan["n"] >= 30 and all(plan["held"][:30])                                                                      # owned for as long as it lived (os.kill / process creation fail this test)
    assert rec["recovery"]["unverified_blender_processes_seen"] == [4141] and w.procs[0].terminated == 0


def test_r6_a_quiet_moment_is_not_enough_several_consecutive_quiet_samples_are_required(w):
    w.mode = "nothing"
    plan = {"n": 0}

    def script(world):
        plan["n"] += 1
        world.pids = [4141] if plan["n"] in (2, 5, 8) else []                                                              # it keeps reappearing inside the settle window
    w.script = script
    failed(w, "has not reported READY")
    assert plan["n"] >= 8 + 2                                                                                              # the count restarted each time; it ended only after three quiet samples in a row


def test_r6_after_a_verified_session_ends_the_lease_is_kept_until_its_launcher_handle_has_exited_too(w):
    w.proc_running = True                                                                                                  # e.g. the application IS the launcher handle, or a wrapper that outlives it
    plan = {"n": 0, "held": []}

    def script(world):
        plan["n"] += 1
        plan["held"].append(not lease_is_free(world.repo))
        if plan["n"] == 1:
            world.live.clear()
            world.pids = []                                                                                                # the session's process is gone ...
        if plan["n"] == 25:
            _end_launcher(world)                                                                                           # ... its launcher only later
    w.script = script
    started(w)
    assert plan["n"] >= 25 and all(plan["held"][:25]) and w.procs[0].terminated == 0                                       # never stopped on a successful start


def test_r6_unknown_liveness_of_the_session_keeps_the_lease(w):
    answers = {"n": 0}
    real = w.probes["alive"]

    def alive(pid):
        if (w.d / "launch.json").exists():
            answers["n"] += 1
            if answers["n"] <= 20:
                return None if answers["n"] % 2 else "unknown"                                                             # not a definite 'not alive'
        return real(pid)
    plan = {"n": 0, "held": []}

    def script(world):
        plan["n"] += 1
        plan["held"].append(not lease_is_free(world.repo))
        world.live.clear()
        world.pids = []
    w.script = script
    started(w, probes=dict(w.probes, alive=alive))
    assert answers["n"] > 20 and all(plan["held"][:15])


def test_r6_control_a_launcher_that_definitely_stopped_releases_after_the_settle_samples_without_a_retry(w):
    w.mode, w.proc_running, w.on_terminate = "malformed-ready", True, "exit"                                               # the request makes it exit; no application is left
    w.app_pids = []
    rec = failed(w, "READY cannot be read")
    r = rec["recovery"]
    assert w.procs[0].terminated == 1 and r["own_launcher_stop_requested"] is True and r["own_launcher_stop_request_error"] is None and r["own_launcher_exit_confirmed"] is True
    assert w.after == 2                                                                                                    # released promptly: the three settle samples (two waits between them), not a long hold


# ---- R6b (Codex's re-check of d7b5f429): a verified session whose registration failed ------------------------------------------------------------------------
def _registration(how):
    if how == "raises":
        def boom(pid, label, args):
            raise OSError("the lock folder is not writable")
        return boom
    return lambda pid, label, args: how                                                                                    # False / None / ""


def _r6b(w, liveness, release_at):
    """a valid handshake, then registration fails.  The process list goes EMPTY at once (the quiet samples the reviewed code released on); after the outcome is recorded the
    verified session's liveness answers `liveness` until tick `release_at`, when it definitely ends.  Returns (probes, state)."""
    state = {"n": 0, "held": [], "asked": []}
    real = w.probes["alive"]

    def alive(pid):
        if (w.d / "launch.json").exists() and state["n"] < release_at:
            state["asked"].append(pid)
            if isinstance(liveness, Exception):
                raise liveness
            return liveness
        return real(pid)                                                                                                   # during the handshake, and after it has ended: the plain reading

    def script(world):
        state["n"] += 1
        state["held"].append(not lease_is_free(world.repo))
        world.pids = []                                                                                                    # no Blender process is listed any more
        if state["n"] >= release_at:
            world.live.clear()                                                                                             # ... and now it has definitely ended
    w.script = script
    return dict(w.probes, alive=alive), state


@pytest.mark.parametrize("how", [False, None, "", "raises"], ids=["returns-false", "returns-none", "returns-empty", "raises"])
@pytest.mark.parametrize("liveness", [True, None, "unknown", OSError("no answer")], ids=["alive", "unknown-none", "unknown-text", "liveness-raises"])
def test_r6b_a_verified_session_whose_registration_failed_keeps_the_lease_until_it_definitely_ends(w, how, liveness):
    probes, state = _r6b(w, liveness, release_at=30)
    code, rec = DE.launch_session(w.repo, w.d, w.request(), w.spawn, probes=probes, register=_registration(how), unregister=w.unregister, wait_ready_s=0.05, poll=0.01,
                                  hold_poll=0.01, sleep=w.tick)
    assert code == DE.FAILED and rec["state"] == "HANDSHAKE_FAILED" and any("could not be registered" in x for x in rec["problems"])
    assert len(w.spawned) == 1 and w.procs[0].terminated == 0 and BL.holders(w.repo, alive=lambda pid: True) == []         # no retry; the exited launcher handle got no request; nothing registered
    assert state["n"] >= 30 and all(state["held"][:29])                                                                    # 29 empty process-list samples with the session not definitely over: still owned (it released after 3)
    assert set(state["asked"]) == {APP_PID}                                                                                # the liveness asked about is the VERIFIED session's
    assert rec["recovery"]["verified_session_pid"] == APP_PID and rec["recovery"]["state"] == "RELEASED" and rec["blender_pid"] is None
    assert not lease.held_locally() and lease_is_free(w.repo)                                                              # released once it definitely ended


def test_r6b_control_a_verified_session_that_definitely_exited_releases_after_the_settle_samples(w):
    probes, state = _r6b(w, True, release_at=1)                                                                            # it ends at the first sample: a definite 'not alive'
    code, rec = DE.launch_session(w.repo, w.d, w.request(), w.spawn, probes=probes, register=_registration(False), wait_ready_s=0.05, poll=0.01, hold_poll=0.01, sleep=w.tick)
    assert code == DE.FAILED and rec["recovery"]["verified_session_pid"] == APP_PID and len(w.spawned) == 1
    assert state["n"] <= 4 and lease_is_free(w.repo)                                                                       # prompt: the settle samples only, no long hold


def test_r6b_control_successful_registration_is_unchanged(w):
    rec = started(w)
    assert rec["blender_pid"] == APP_PID and w.registered == [(APP_PID, "DIAGNOSTIC session avatar-a avatar-a-ship-t2")] and "recovery" not in rec


@pytest.mark.parametrize("mode", ["wrong-launch", "other-candidate", "ready-other-session", "dead", "halted"])
def test_r6b_control_a_pid_named_by_an_unverified_handshake_is_never_trusted_or_waited_on(w, mode):
    """READY names pid 777 but the handshake is NOT valid: that pid is not remembered, and its liveness is never what the release waits on"""
    w.mode = mode
    asked = []
    real = w.probes["alive"]

    def alive(pid):
        if (w.d / "launch.json").exists():
            asked.append(pid)
            return True                                                                                                    # if the release waited on this pid it would never let go (the tick guard would fail)
        return real(pid)
    code, rec = w.launch(probes=dict(w.probes, alive=alive))
    assert code == DE.FAILED and rec["recovery"]["verified_session_pid"] is None and asked == []                          # released by the launcher-exit and process-list rules alone
    assert len(w.spawned) == 1 and lease_is_free(w.repo)


def test_r6_the_launcher_state_reads_only_an_answer_from_poll(w):
    class NoPoll:
        pid = 1
    assert DE._launcher_state(Proc(True)) == "running" and DE._launcher_state(Proc(False)) == "exited"
    assert DE._launcher_state(Proc(True, poll_raises=True)) == "unknown" and DE._launcher_state(NoPoll()) == "unknown" and DE._launcher_state(None) == "unknown"


# ---- R4: unknown answers and malformed hold / lift records -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, answer, word", [
    ("holders", None, "LEASE: the check answered None"), ("holders", {"pid": 1}, "LEASE: the check answered"), ("holders", ["pid 1"], "LEASE: the check answered"),
    ("blender_pids", None, "LEASE: the check answered None"), ("blender_pids", "none", "LEASE: the check answered"), ("blender_pids", [True], "LEASE: the check answered"),
    ("declared_capacity", None, "LEASE: the check answered None"), ("declared_capacity", True, "LEASE: the check answered True"), ("declared_capacity", "1", "LEASE: the check answered"),
    ("storage", None, "CAPACITY (disk): the check answered None"), ("storage", {"ok": "yes"}, "CAPACITY (disk): the check answered"), ("storage", {"ok": False}, "CAPACITY (disk): the check answered"),
    ("memory", None, "CAPACITY (memory): the check answered None"), ("memory", {"ok": 1}, "CAPACITY (memory): the check answered"), ("memory", True, "CAPACITY (memory): the check answered"),
    ("candidate", None, "CANDIDATE IDENTITY: the check answered None"), ("candidate", ("path", "how"), "CANDIDATE IDENTITY: the check answered"),
    ("candidate", {"ok": True, "why": []}, "CANDIDATE IDENTITY: the check answered"),
])
def test_r4_an_answer_of_the_wrong_shape_is_unknown_and_refuses(w, name, answer, word):
    refused(w, word, probes=dict(w.probes, **{name: (lambda *a: answer)}))


@pytest.mark.parametrize("name", ["holders", "blender_pids", "declared_capacity", "storage", "memory", "candidate"])
def test_r4_a_check_that_raises_refuses(w, name):
    def boom(*a):
        raise RuntimeError("no reading")
    refused(w, "the check could not be evaluated", probes=dict(w.probes, **{name: boom}))


@pytest.mark.parametrize("answer", [None, "dead", 0, 1])
def test_r4_unknown_liveness_of_an_earlier_session_refuses(w, answer):
    put(w.d / "SESSION.json", {"session": "abcd1234", "pid": 4242})
    refused(w, "LEASE: the check answered", probes=dict(w.probes, alive=lambda pid: answer))


@pytest.mark.parametrize("doc", ["{ not json", "[]", json.dumps({"session": "x"}), json.dumps({"session": "x", "pid": "4242"}), json.dumps({"session": "x", "pid": True})])
def test_r4_an_unreadable_earlier_session_record_refuses(w, doc):
    put(w.d / "SESSION.json", doc)
    refused(w, "SESSION.json cannot be read as a session record")


def test_r4_a_live_earlier_session_refuses_and_its_records_are_untouched(w):
    put(w.d / "SESSION.json", {"session": "abcd1234", "pid": 4242})
    put(w.d / "READY", "{}")
    w.live = {4242}
    refused(w, "session abcd1234 (pid 4242) is still running")


def test_r4_control_empty_lists_a_dead_earlier_session_and_no_earlier_session_are_admitted(w):
    assert w.probes["holders"]() == [] and w.probes["blender_pids"]() == []
    put(w.d / "SESSION.json", {"session": "old", "pid": 4242})                                                             # definitely not alive (False)
    started(w)


HOLD = {"id": "paused", "regions": [REGION], "by": "Owner", "date": "2026-11-12", "reason": "do not resume"}
LIFT = {"by": "Owner", "date": "2026-11-13", "quote": "resume"}


@pytest.mark.parametrize("hold, word", [
    (HOLD, "HOLD paused"),
    (dict(HOLD, regions=["*"]), "HOLD paused"),
    ("not an object", "unreadable hold is in force"),
    ({k: v for k, v in HOLD.items() if k != "regions"}, "in force for every region"),
    (dict(HOLD, regions=[]), "in force for every region"),
    (dict(HOLD, regions="forearm-left"), "in force for every region"),
    (dict(HOLD, regions=["upper-arm-left", 7]), "in force for every region"),
    (dict(HOLD, lifted="false"), "lifting record is incomplete"),
    (dict(HOLD, lifted=True), "lifting record is incomplete"),
    (dict(HOLD, lifted={"by": "Toy owner"}), "lifting record is incomplete"),
    (dict(HOLD, lifted={"by": "Owner", "date": "2026-11-13", "quote": "  "}), "lifting record is incomplete"),
    (dict(HOLD, lifted={}), "lifting record is incomplete"),
    (dict(HOLD, lifted=[LIFT]), "lifting record is incomplete"),
    (dict(HOLD, lifted=False), "lifting record is incomplete"),
], ids=["valid-hold", "all-regions", "not-a-record", "no-regions", "empty-regions", "regions-not-a-list", "regions-malformed", "lifted-text-false", "lifted-true", "lifted-by-only",
        "lifted-blank-quote", "lifted-empty", "lifted-list", "lifted-false"])
def test_r4_a_hold_is_in_force_unless_completely_lifted_and_a_malformed_one_refuses(w, hold, word):
    w.authority(holds=[hold])
    refused(w, word)
    step_request = {"op": "exec", "file": str(w.driver)}
    assert DE.authority_state(w.repo, PRODUCT, REGION, OPERATION)[1], step_request                                         # the same reading refuses a mutating step (the Q5 path)


@pytest.mark.parametrize("holds", [[], [dict(HOLD, lifted=LIFT)], [dict(HOLD, regions=["shoulder-left"])], [dict(HOLD, lifted=None, regions=["shoulder-left"])],
                                   [dict(HOLD, regions=["*"], lifted=LIFT), dict(HOLD, id="other", regions=["upper-arm-left"])]],
                         ids=["no-holds", "completely-lifted", "another-region", "another-region-unlifted", "lifted-plus-another-region"])
def test_r4_control_no_hold_a_complete_lift_and_a_hold_on_another_region_are_admitted(w, holds):
    w.authority(holds=holds)
    assert DE.authority_state(w.repo, PRODUCT, REGION, OPERATION)[1] == []
    started(w)


def test_r4_the_live_lord_z_holds_read_as_in_force(w):
    """the live authority file (read only).  Gary's 2026-11-15 statement lifted the two original holds with a COMPLETE record, only as far as one left-forearm diagnostic target;
    the replacement holds have `lifted: null` and stay in force for the right forearm under the stricter reading"""
    if not DE.authority_path(REAL_REPO, "lord-z").is_file():
        pytest.skip("no lord-z authority record in this checkout")
    doc = json.loads(DE.authority_path(REAL_REPO, "lord-z").read_text("utf-8"))
    for h in doc["holds"]:
        if h["id"] in ("avatar-production-paused-during-pipeline-repair", "forearm-authoring-paused-after-crash"):
            assert DE.hold_state(h)[0] is False and all(h["lifted"][k].strip() for k in DE.LIFT_FIELDS) and h["lifted"]["by"] == "Gary"
    assert DE.authority_state(REAL_REPO, "lord-z", "forearm-left", OPERATION)[1] == []
    why = DE.authority_state(REAL_REPO, "lord-z", "forearm-right", OPERATION)[1]
    assert any("HOLD forearm-right-authoring-paused" in r for r in why) and any("HOLD avatar-production-paused-outside-the-2026-11-15-diagnostic-target" in r for r in why)
    assert not any("incomplete" in r or "every region" in r for r in why)


# ---- authority, capacity and the request (kept from the first round) ---------------------------------------------------------------------------------------
def test_a_lifted_hold_no_longer_refuses_and_a_hold_that_arrives_later_does(w):
    w.authority(holds=[dict(HOLD, regions=["*"])])
    refused(w, "HOLD paused")
    w.authority(holds=[dict(HOLD, regions=["*"], lifted=LIFT)])
    started(w)
    w.authority(holds=[HOLD])
    code, rec = w.launch()
    assert code == DE.REFUSED and len(w.spawned) == 1


@pytest.mark.parametrize("case, word", [("missing", "no diagnostic authority is recorded"), ("malformed", "unreadable authority is not an authorization"),
                                        ("inactive", "no ACTIVE authorization"), ("other-region", "no ACTIVE authorization"), ("other-product", "unreadable authority")])
def test_current_authority_is_required_for_every_region_the_session_is_for(w, case, word):
    if case == "missing":
        DE.authority_path(w.repo, PRODUCT).unlink()
    elif case == "malformed":
        w.authority(raw="{ not json")
    elif case == "inactive":
        w.authority(status="EXPIRED")
    elif case == "other-region":
        w.authority(regions=("upper-arm-left",))
    else:
        w.authority(raw=json.dumps({"schema": DE.AUTHORITY_SCHEMA, "product_id": OTHER, "authorizations": [], "holds": []}))
    refused(w, word)


def test_one_uncovered_region_among_several_refuses(w):
    rec = refused(w, "AUTHORITY (forearm-right)", w.request(regions=[REGION, "forearm-right"]))
    assert not any("AUTHORITY (%s)" % REGION in r for r in rec["refusals"])


def test_the_lord_z_record_still_refuses_a_diagnostic_launch_for_the_right_forearm(w):
    """Gary's 2026-11-15 authorization names one target for the LEFT forearm; the right forearm keeps its hold and has no authorization"""
    if not DE.authority_path(REAL_REPO, "lord-z").is_file():
        pytest.skip("no lord-z authority record in this checkout")
    req = w.request(product_id="lord-z", regions=["forearm-right"])
    code, rec = DE.launch_session(REAL_REPO, w.d, req, w.spawn, probes=dict(w.probes, candidate=lambda *a: {"ok": True, "why": [], "path": str(w.candidate)}), register=w.register,
                                  wait_ready_s=0.05, poll=0.01, hold_poll=0.01, sleep=w.tick)
    assert code == DE.REFUSED and w.spawned == [] and any("HOLD forearm-right-authoring-paused" in r for r in rec["refusals"]) and any("no ACTIVE authorization" in r for r in rec["refusals"])
    for region in ("torso", "whole-avatar"):                                                                              # nothing else of the avatar gained a diagnostic authorization
        assert any("no ACTIVE authorization" in x for x in DE.authority_state(REAL_REPO, "lord-z", region, OPERATION)[1])


def test_a_request_that_started_in_an_earlier_session_without_a_result_refuses(w):
    put(w.d / "cmd" / "1.json", "{}")
    put(w.d / "cmd" / "1.started", "then")
    refused(w, "STARTED in an earlier session")


@pytest.mark.parametrize("free_gb", [14.86, 20.5, 4.0], ids=["measured-14.86", "floor-plus-less-than-need", "critical"])
def test_disk_below_the_existing_floor_plus_need_refuses(w, free_gb):
    w.free_gb = free_gb
    rec = refused(w, "CAPACITY (disk): disk %.1f GB free" % free_gb)
    assert "floor 20" in " ".join(rec["refusals"])


def test_control_disk_at_the_floor_plus_need_is_admitted_and_a_request_cannot_lower_the_need(w):
    w.free_gb = 21.0
    started(w)
    w.free_gb = 20.5
    code, rec = w.launch(w.request(need_gb=0.0))
    assert code == DE.REFUSED and any("need_gb" in r for r in rec["refusals"]) and len(w.spawned) == 1
    w.free_gb = 24.0
    code, rec = w.launch(w.request(need_gb=5.0))
    assert code == DE.REFUSED and any("CAPACITY (disk)" in r for r in rec["refusals"]) and len(w.spawned) == 1


def test_memory_below_the_launch_floor_refuses(w):
    w.mem_gb = 9.0
    refused(w, "CAPACITY (memory): available 9.00 GB is below the launch floor 10.00 GB")


@pytest.mark.parametrize("over, word", [
    ({"schema": "something-else/1"}, "must be an af-diagnostic-launch/1 object"),
    ({"regions": None}, "regions the session is for"),
    ({"regions": ["*"]}, "regions the session is for"),
    ({"regions": []}, "regions the session is for"),
    ({"operation": "apply_to_avatar"}, "an operation (target_development)"),
    ({"candidate_sha256": "abc"}, "candidate_sha256"),
    ({"product_id": None}, "product_id"),
    ({"executable": None}, "executable"),
], ids=["schema", "no-regions", "wildcard-region", "empty-regions", "operation", "candidate-hash", "no-product", "no-executable"])
def test_a_request_that_does_not_say_what_the_session_is_for_refuses(w, over, word):
    refused(w, word, w.request(**over))


@pytest.mark.parametrize("key, where", [("copy", "outside"), ("driver", "outside"), ("driver", "cmd"), ("copy", "missing"), ("driver", "folder")])
def test_the_working_copy_and_the_driver_must_be_files_inside_the_session_folder(w, tmp_path, key, where):
    if where == "outside":
        target = tmp_path / ("outside_" + key)
        target.write_bytes(w.candidate.read_bytes())
    elif where == "cmd":
        target = w.d / "cmd" / "driver.py"
        put(target, "# planted")
    elif where == "missing":
        target = w.d / "nothing.blend"
    else:
        target = w.d
    refused(w, "LAUNCH REQUEST: %s must be an existing file inside the session folder" % key, w.request(**{key: str(target)}))


def test_a_request_that_is_not_an_object_refuses(w):
    code, rec = w.launch(req=["launch"])
    assert code == DE.REFUSED and w.spawned == []


def test_the_default_probes_are_the_existing_gates(w, monkeypatch):
    """with no probes passed, the launch asks the existing gates themselves; each is replaced by a recorder here so nothing on the host is read"""
    asked = []
    monkeypatch.setattr(DE, "_probe_blender_pids", lambda: asked.append("processes") or [])
    monkeypatch.setattr(BL, "holders", lambda repo, *a, **k: asked.append(("blender_lock.holders", Path(repo))) or [])
    monkeypatch.setattr(lease, "require_declared_capacity", lambda repo, res, **k: asked.append(("lease.require_declared_capacity", res, k)) or 1)
    monkeypatch.setattr(ST, "preflight", lambda repo, need, **k: asked.append(("storage.preflight", need)) or {"ok": False, "why": "disk 14.9 GB free < floor 20 + estimated run peak 1.0 GB"})
    monkeypatch.setattr(MG, "launch_check", lambda limits: asked.append(("memory_guard.launch_check", limits.launch_floor_gb)) or {"ok": True, "reason": None})
    monkeypatch.setattr(DE, "candidate_binding", lambda repo, product, cid, sha: asked.append(("candidate_binding", product, cid, sha)) or {"ok": True, "why": [], "path": str(w.candidate)})
    code, rec = DE.launch_session(w.repo, w.d, w.request(), w.spawn, register=w.register, wait_ready_s=0.05, poll=0.01, hold_poll=0.01, sleep=w.tick)
    assert code == DE.REFUSED and w.spawned == [] and rec["refusals"] == ["CAPACITY (disk): disk 14.9 GB free < floor 20 + estimated run peak 1.0 GB"]
    assert asked == [("candidate_binding", PRODUCT, CANDIDATE_ID, w.sha), ("lease.require_declared_capacity", lease.BLENDER, {"require_graph": True}), ("blender_lock.holders", w.repo),
                     "processes", ("storage.preflight", DE.LAUNCH_NEED_GB), ("memory_guard.launch_check", MG.DEFAULT_LAUNCH_FLOOR_GB)]
    assert DE.default_probes(w.repo)["lease"]("h", "d").path == lease.WriterLease(w.repo).path                             # and the lease it takes is the existing shared one


def test_every_refusal_is_reported_together(w):
    w.authority(holds=[dict(HOLD, regions=["*"])])
    w.free_gb, w.mem_gb, w.pids = 14.86, 2.0, [4040]
    rec = refused(w, "HOLD paused")
    text = " | ".join(rec["refusals"])
    assert "CAPACITY (disk)" in text and "CAPACITY (memory)" in text and "another Blender is running" in text


# ---- an empty-scene launch: the same admission, no file opened (the bounded application test that precedes loading a candidate) -----------------------------------------
def test_an_empty_scene_launch_passes_the_same_admission_and_opens_no_file(w):
    w.mode = "opened-nothing"
    rec = started(w, w.request(scene="empty"))
    args = w.spawned[0]
    assert str(w.copy) not in args                                                                                        # the working copy is NOT on the command line
    assert args[:-1] == ["C:/not/a/real/application.exe", "--factory-startup", "--window-geometry", "30", "40", "1860", "1000", "--python", str(w.driver), "--", str(w.d)]
    sub = json.loads((w.d / "SUBJECT.json").read_text("utf-8"))
    assert sub["scene"] == "empty" and "no mutating step is authorized" in sub["note"]
    assert rec["ready"]["opened"] is None


def test_an_empty_scene_session_authorizes_no_mutating_step_even_with_an_envelope(w):
    w.mode = "opened-nothing"
    started(w, w.request(scene="empty"))
    session = DE.begin_session(w.d, 4242, subject=None)
    step = w.d / "step.py"
    step.write_text("x = 1\n", "utf-8")
    env = {"schema": DE.ENVELOPE_SCHEMA, "product_id": PRODUCT, "candidate_sha256": w.sha, "region": REGION, "operation": OPERATION, "step_sha256": DE._sha(step), "output_dir": str(w.d / "out")}
    why = DE.authorize(w.repo, w.d, {"op": "exec", "file": str(step), "session": session["session"], "envelope": env}, session, phase="queue", preflight=lambda *a, **k: [])
    assert any("did not record opening the working copy" in x for x in why), why


def test_an_empty_scene_launch_that_opened_a_file_fails_its_handshake(w):
    w.mode = "ok"                                                                                                         # the application opened the working copy although nothing was to be opened
    code, rec = w.launch(w.request(scene="empty"))
    assert code == DE.FAILED and any("must open no file" in x for x in rec["problems"]) and len(w.spawned) == 1 and w.registered == []


def test_control_a_normal_launch_that_opened_nothing_still_fails_its_handshake(w):
    w.mode = "opened-nothing"
    failed(w, "did not open the candidate's bytes")


def test_an_empty_scene_launch_is_refused_by_the_same_holds_and_an_unknown_scene_is_refused(w):
    refused(w, "scene must be one of", w.request(scene="blank"))
    w.authority(holds=[{"id": "paused", "regions": [REGION], "by": "Owner", "date": "2026-11-12", "reason": "paused", "lifted": None}])
    refused(w, "HOLD paused", w.request(scene="empty"))
