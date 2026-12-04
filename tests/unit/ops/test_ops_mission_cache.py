"""Audit 2026-11-12 O6: the bridge's status-read cache of the active-mission derivation (factory/ops/service.py `_derive_cached`).

A status read used to reuse a derivation for PLAN_TTL_S (180 s) whatever happened to the plan, target, candidate, lessons or authority meanwhile, and showed the old CURRENT /
may_mutate as if it were current.  Now a cached record is reused only while the signature of its inputs is unchanged; the answer says whether it was reused (`plan.cache`); and
a derivation whose inputs could not be examined grants nothing in a status read.  A mutation never reads the cache.

Temporary fixtures only: a toy checkout whose mission inputs are small files, and a counting stand-in for `active_mission.derive` that READS those files (so a stale answer is
distinguishable from a fresh one).  The bridge's own response paths are exercised (Bridge.ownership / operations, GET /ownership, GET /ops, the mutation path); no production
work, no application and no real derivation is started.  record_not_live: every case here is a cached record that WOULD have been shown as live."""
import http.client
import json
import threading
import time

import pytest

from factory.avatar import active_mission as AM
from factory.ops import ownership as OWN, registry, service

pytestmark = pytest.mark.record_not_live

SESSION = "studio-cache-test"
HEADERS = {"X-AF-Ops-Bridge": "1", "Content-Type": "application/json"}


class Toy:
    """A toy coordinating checkout: just the files the mission-input signature covers, for two products."""

    def __init__(self, repo, monkeypatch):
        self.repo, self.calls, self.delay, self.during, self.override = repo, [], 0.0, None, None
        (repo / "factory" / "ops").mkdir(parents=True)
        (repo / "chronicle").mkdir()
        (repo / "chronicle" / "COORDINATING_CHECKOUT.json").write_text(json.dumps({"checkout": str(repo), "reason": "fixture", "declared": "2026-11-13", "declared_by": "the terminal Lead",
                                                                                   "interface": "studio", "interface_session": SESSION, "handed_over_utc": "2026-11-13T00:00:00Z"}), "utf-8")
        for product in ("toy-a", "toy-b"):
            self.write(self.plan(product), {"iteration_id": "plan-1", "target": "t1"})
            self.write(self.project(product), {"product_id": product, "motif": "t1"})
            self.write(self.contract(product), {"target": "t1"})
            self.events(product).parent.mkdir(parents=True)
            self.events(product).write_text("lesson-1\n", "utf-8")
            self.candidate(product).parent.mkdir(parents=True)
            self.candidate(product).write_bytes(b"candidate-1")
        monkeypatch.setattr(AM, "derive", self.derive)
        monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")

    def plan(self, product, name="plan-1", leaf="open.json"):
        return self.repo / "builds" / "_work" / "iterations" / product / name / leaf

    def project(self, product):
        return self.repo / "avatar-projects" / product / "PROJECT.json"

    def contract(self, product):
        return self.repo / "contracts" / "reference" / ("%s-final-target.json" % product)

    def events(self, product):
        return self.repo / "chronicle" / product / "events.jsonl"

    def candidate(self, product):
        return self.repo / "builds" / "_avatar" / product / "candidate.blend"

    @staticmethod
    def write(path, doc):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(doc), "utf-8")

    def derive(self, repo, product=None, **kw):
        """Stands for active_mission.derive: joins the toy inputs NOW.  CURRENT only while the plan is open, its target is the contract's and the project's, and the candidate is intact."""
        self.calls.append(product)
        if self.delay:
            time.sleep(self.delay)
        if self.during:
            self.during()
        plan, problems = json.loads(self.plan(product).read_text("utf-8")), []
        target = json.loads(self.contract(product).read_text("utf-8"))["target"]
        if self.plan(product, leaf="close.json").exists():
            return {"status": "NO_ACTIVE_MISSION", "problems": [], "product": product}
        if plan["target"] != target:
            problems.append("STALE PLAN: bound to %s, live target %s" % (plan["target"], target))
        if json.loads(self.project(product).read_text("utf-8"))["motif"] != target:
            problems.append("the rank-1 target is not the project's current motif authority")
        lessons = self.events(product).read_text("utf-8").count("\n")
        if lessons != 1:
            problems.append("the plan's lesson set is stale (a lesson was admitted after it opened)")
        body = self.candidate(product).read_bytes()
        if body != b"candidate-1":
            problems.append("the candidate has no recorded path that re-hashes to it")
        if self.override:
            problems.append(self.override)
        return {"status": "MISMATCH" if problems else "CURRENT", "problems": problems, "product": product, "plan": {"id": product + ":" + plan["iteration_id"]},
                "candidate": {"path": str(self.candidate(product)), "sha256": body.decode()}, "reference_contract": {"path": self.contract(product).relative_to(self.repo).as_posix(), "sha256": target}}


@pytest.fixture
def toy(tmp_path, monkeypatch):
    return Toy(tmp_path, monkeypatch)


@pytest.fixture
def bridge(toy):
    return service.Bridge(toy.repo, session=SESSION, read_only=False)


def read(bridge, product="toy-a"):
    return bridge.ownership(product, plan=True)


def test_unchanged_inputs_reuse_one_derivation_and_say_it_is_a_reused_one(toy, bridge):
    first = read(bridge)
    assert first["may_mutate"] is True and first["plan"]["status"] == "CURRENT" and first["plan"]["cache"]["source"] == "DERIVED_NOW" and first["plan"]["cache"]["verified"] is True
    for _ in range(5):
        again = read(bridge)
        assert again["plan"]["cache"]["source"] == "CACHED" and again["plan"]["cache"]["inputs"] == "UNCHANGED" and again["plan"]["cache"]["derived_utc"] == first["plan"]["cache"]["derived_utc"]
        assert again["may_mutate"] is True and "state-changing call derives the mission afresh" in again["plan"]["cache"]["note"]
    assert toy.calls == ["toy-a"]                                                                  # the expensive derivation ran once: a poll costs stat calls only


def _target(t):
    t.write(t.contract("toy-a"), {"target": "t2-a-new-rank-1-target"})


def _candidate(t):
    t.candidate("toy-a").write_bytes(b"candidate-2-other-bytes")


def _plan_closed(t):
    t.write(t.plan("toy-a", leaf="close.json"), {"closed": True})


def _plan_edited(t):
    t.write(t.plan("toy-a"), {"iteration_id": "plan-1", "target": "t0-an-older-target"})


def _second_plan(t):
    t.write(t.plan("toy-a", name="plan-2"), {"iteration_id": "plan-2", "target": "t1"})          # the stand-in ignores it: what matters is that a NEW receipt invalidates


def _lesson(t):
    with open(t.events("toy-a"), "a", encoding="utf-8") as fh:
        fh.write("lesson-2\n")


def _authority(t):
    t.write(t.project("toy-a"), {"product_id": "toy-a", "motif": "another-motif-authority"})


@pytest.mark.parametrize("change, status, word", [(_target, "MISMATCH", "STALE PLAN"), (_candidate, "MISMATCH", "re-hashes"), (_plan_closed, "NO_ACTIVE_MISSION", "NO_ACTIVE_MISSION"),
                                                  (_plan_edited, "MISMATCH", "STALE PLAN"), (_lesson, "MISMATCH", "lesson set is stale"), (_authority, "MISMATCH", "motif authority")],
                         ids=["target", "candidate", "plan-closed", "plan-edited", "lessons", "authority"])
def test_a_change_inside_the_ttl_is_reflected_by_the_next_status_read(toy, bridge, change, status, word):
    assert read(bridge)["may_mutate"] is True and read(bridge)["plan"]["cache"]["source"] == "CACHED"
    change(toy)                                                                                    # well inside PLAN_TTL_S (180 s): the old code kept answering CURRENT / may_mutate
    after = read(bridge)
    assert after["may_mutate"] is False and after["plan"]["status"] == status and after["plan"]["cache"]["source"] == "DERIVED_NOW", after
    assert any(word in w for w in after["why"]), after["why"]
    rows = bridge.operations("toy-a")                                                              # the operations listing is the same ownership read: nothing mutating is offered as enabled
    assert rows["ownership"]["may_mutate"] is False and not [r for r in rows["operations"] if r["enabled"] and registry.operations()[r["operation"]].mutating]
    assert toy.calls == ["toy-a", "toy-a"]                                                         # one re-derivation; the listing reused it


def test_a_new_plan_receipt_invalidates_even_when_the_answer_turns_out_the_same(toy, bridge):
    read(bridge)
    _second_plan(toy)
    after = read(bridge)
    assert after["plan"]["cache"]["source"] == "DERIVED_NOW" and toy.calls == ["toy-a", "toy-a"]


def test_the_http_status_routes_reflect_the_change_too(toy):
    server, b = service.serve(toy.repo, 0, session=SESSION, read_only=False)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
        c.request("GET", path, None, HEADERS)
        r = c.getresponse()
        return r.status, json.loads(r.read().decode("utf-8"))
    try:
        assert get("/ownership?product=toy-a")[1]["may_mutate"] is True
        listed = get("/ops?product=toy-a")[1]
        assert listed["ownership"]["plan"]["cache"]["source"] == "CACHED" and any(o["enabled"] and o["operation"] == "finish-repair" for o in listed["operations"])
        _target(toy)
        status, own = get("/ownership?product=toy-a")
        assert status == 200 and own["may_mutate"] is False and own["plan"]["status"] == "MISMATCH" and own["plan"]["cache"]["source"] == "DERIVED_NOW"
        listed = get("/ops?product=toy-a")[1]
        assert listed["ownership"]["may_mutate"] is False and not any(o["enabled"] and o["operation"] == "finish-repair" for o in listed["operations"])
        assert "not CURRENT" in next(o for o in listed["operations"] if o["operation"] == "finish-repair")["why_disabled"]
    finally:
        server.shutdown()
        server.server_close()


def test_switching_products_never_shows_one_products_mission_for_another(toy, bridge):
    a, b = read(bridge, "toy-a"), read(bridge, "toy-b")
    assert a["plan"]["id"] == "toy-a:plan-1" and b["plan"]["id"] == "toy-b:plan-1"
    for _ in range(3):                                                                             # switching back and forth with nothing changed derives nothing again
        assert read(bridge, "toy-a")["plan"]["id"] == "toy-a:plan-1" and read(bridge, "toy-b")["plan"]["id"] == "toy-b:plan-1"
    assert toy.calls == ["toy-a", "toy-b"]
    toy.candidate("toy-b").write_bytes(b"candidate-2-other-bytes")                                  # only toy-b's candidate moves
    b2, a2 = read(bridge, "toy-b"), read(bridge, "toy-a")
    assert b2["may_mutate"] is False and b2["plan"]["candidate_sha256"] == "candidate-2-other-bytes"
    assert a2["may_mutate"] is True and a2["plan"]["id"] == "toy-a:plan-1" and a2["plan"]["candidate_sha256"] == "candidate-1" and a2["plan"]["cache"]["source"] == "CACHED"
    assert toy.calls == ["toy-a", "toy-b", "toy-b"]                                                # a file only toy-b's record names does not disturb toy-a's
    _lesson(toy)                                                                                   # a shared-signature input of toy-a: each product is re-derived once, each for itself
    assert read(bridge, "toy-b")["plan"]["id"] == "toy-b:plan-1" and read(bridge, "toy-a")["plan"]["status"] == "MISMATCH"
    assert sorted(toy.calls[3:]) == ["toy-a", "toy-b"]


def _together(bridge, n=8):
    out, gate = [], threading.Barrier(n)

    def one():
        gate.wait(10)
        out.append(read(bridge))
    threads = [threading.Thread(target=one) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert len(out) == n and not any(t.is_alive() for t in threads)
    return out


def test_concurrent_status_reads_share_one_derivation_before_and_after_a_change(toy, bridge):
    toy.delay = 0.3
    got = _together(bridge)
    assert toy.calls == ["toy-a"] and all(o["may_mutate"] is True for o in got)                    # single flight
    assert sorted(o["plan"]["cache"]["source"] for o in got) == ["CACHED"] * 7 + ["DERIVED_NOW"]
    _target(toy)
    got = _together(bridge)
    assert toy.calls == ["toy-a", "toy-a"]                                                         # the change costs ONE re-derivation, not one per reader
    assert all(o["may_mutate"] is False and o["plan"]["status"] == "MISMATCH" for o in got)        # and no reader was handed the old CURRENT while it ran


def test_an_expired_record_is_derived_again_with_unchanged_inputs(toy, bridge, monkeypatch):
    read(bridge)
    assert read(bridge)["plan"]["cache"]["source"] == "CACHED"
    real = time.time
    monkeypatch.setattr(service.time, "time", lambda: real() + service.PLAN_TTL_S + 1.0)
    late = read(bridge)
    assert late["plan"]["cache"]["source"] == "DERIVED_NOW" and late["may_mutate"] is True and toy.calls == ["toy-a", "toy-a"]
    monkeypatch.setattr(service.time, "time", lambda: real() - 3600.0)                             # a clock that went backwards never makes an old record young
    assert read(bridge)["plan"]["cache"]["source"] == "DERIVED_NOW" and len(toy.calls) == 3


def test_an_input_that_cannot_be_examined_grants_nothing_and_is_never_cached(toy, bridge, monkeypatch):
    assert read(bridge)["may_mutate"] is True                                                       # a verified CURRENT record is cached...
    real, locked = service._stat, str(toy.project("toy-a"))

    def stat(path):
        if str(path) == locked:
            raise PermissionError(13, "Access is denied", locked)
        return real(path)
    monkeypatch.setattr(service, "_stat", stat)
    for n in (2, 3):                                                                               # ...and is NOT served while an input cannot be examined
        own = read(bridge)
        assert own["may_mutate"] is False and own["plan"]["cache"]["verified"] is False and own["plan"]["cache"]["inputs"] == "UNVERIFIED", own
        assert own["plan"]["cache"]["source"] == "DERIVED_NOW" and "PermissionError" in own["plan"]["cache"]["why"]
        assert any("could not be verified" in w and "grants nothing" in w for w in own["why"])
        assert len(toy.calls) == n and bridge._plans == {}                                         # derived each time, stored never
    assert not [r for r in bridge.operations("toy-a")["operations"] if r["enabled"] and registry.operations()[r["operation"]].mutating]
    monkeypatch.setattr(service, "_stat", real)
    ok = read(bridge)
    assert ok["may_mutate"] is True and ok["plan"]["cache"]["verified"] is True and read(bridge)["plan"]["cache"]["source"] == "CACHED"


def test_a_derivation_that_fails_or_whose_inputs_move_under_it_is_not_cached(toy, bridge):
    toy.during = lambda: _lesson(toy) if len(toy.calls) == 1 else None                              # an input changes WHILE the first derivation runs
    own = read(bridge)
    assert own["may_mutate"] is False and own["plan"]["cache"]["verified"] is False and "changed while it was being derived" in own["plan"]["cache"]["why"] and bridge._plans == {}
    toy.during = None
    toy.events("toy-a").write_text("lesson-1\n", "utf-8")
    assert read(bridge)["may_mutate"] is True and len(toy.calls) == 2
    toy.project("toy-a").write_text("{ this is not JSON", "utf-8")                                 # an unreadable project package: the derivation raises
    bad = read(bridge)
    assert bad["may_mutate"] is False and any("could not be derived" in w for w in bad["why"]) and bridge._plans == {} and len(toy.calls) == 3
    assert read(bridge)["may_mutate"] is False and len(toy.calls) == 4                             # a failure is not remembered as an answer either


def test_control_a_mutation_derives_afresh_and_cannot_use_cached_permission(toy, bridge, monkeypatch):
    launched, refused = [], []

    def call(repo, name, args, read_only=False):
        (refused if read_only else launched).append(name)
        return {"operation": name, "state": "REFUSED" if read_only else "OK", "data": None}
    monkeypatch.setattr(registry, "call", call)
    monkeypatch.setattr(OWN, "claim_epoch", lambda repo, product, **k: 7)
    assert read(bridge)["may_mutate"] is True and len(toy.calls) == 1
    ok = bridge._call_mutation("finish-repair", {"product": "toy-a", "job": {}})                    # positive control: with live authority the call is dispatched, after fresh derivations
    assert ok["state"] == "OK" and launched == ["finish-repair"] and refused == [] and len(toy.calls) == 3
    toy.override = "authority was withdrawn without touching any file the signature covers"        # the residual a stat signature cannot see
    shown = read(bridge)
    assert shown["plan"]["cache"]["source"] == "CACHED" and shown["may_mutate"] is True and len(toy.calls) == 3    # the status read is labelled a reused derivation...
    doc = bridge._call_mutation("finish-repair", {"product": "toy-a", "job": {}})
    assert launched == ["finish-repair"] and refused == ["finish-repair"]                          # ...and the mutation is refused all the same: it derived afresh
    assert doc["state"] == "REFUSED" and doc["data"]["ownership"]["may_mutate"] is False and "cache" not in doc["data"]["ownership"]["plan"]
    assert any("authority was withdrawn" in w for w in doc["data"]["ownership"]["why"]) and len(toy.calls) == 4
    monkeypatch.setattr(bridge, "_derive_cached", lambda *a, **k: pytest.fail("a mutation read the status cache"))
    bridge._call_mutation("finish-repair", {"product": "toy-a", "job": {}})
    assert launched == ["finish-repair"] and len(refused) == 2
