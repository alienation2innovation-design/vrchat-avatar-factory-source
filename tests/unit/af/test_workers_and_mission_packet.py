"""Agent-level worker budget + live status, and the compact mission packet.  Host only; no external service."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from tools.af import lead
from tools.af import mission_packet as MP
from tools.af import workers as W

T0 = 1_000_000.0
STATE = {}


# ----------------------------------------------------------------------------- mission packet
@pytest.fixture()
def repo(tmp_path, monkeypatch):
    for pid, lineage, bad in (("relay", "relay-v1", "a" * 64), ("lord-z", "lord-z-v1", "b" * 64)):
        d = tmp_path / "avatar-projects" / pid
        d.mkdir(parents=True)
        (d / "PROJECT.json").write_text(json.dumps({"product_id": pid, "lineage_id": lineage, "current_next_work": f"{pid} next"}))
        (d / "candidate-rulings.json").write_text(json.dumps({"lineage": lineage, "rulings": [{"sha256": bad, "ruling": "REJECTED", "label": f"{pid} bad"}]}))
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "model.glb").write_bytes(b"glb-bytes")
    (tmp_path / "src" / "dep.json").write_text("{}")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "i"], cwd=tmp_path, check=True)
    STATE.clear()
    STATE.update({"lessons": "L1", "recipes": "R1"})
    state = STATE
    monkeypatch.setattr(MP, "_lessons", lambda root, product: {"product": product, "digest": f"{state['lessons']}-{product}", "count": 1, "headlines": [{"headline": f"lesson of {product}"}]})
    monkeypatch.setattr(MP, "_recipes", lambda root, regions, text: {"digest": state["recipes"], "recipes": [{"recipe_id": "functional-eyes", "version": "1", "sha256": "r" * 64}]})
    return tmp_path


def _emit(repo, **over):
    kw = dict(product="relay", mission="relay-eyes", task="right eye packet", expected_deliverable="builds/_work/out/packet.json", acceptance_command="pytest -q tests/unit/qa/x.py",
              sources=[{"path": "src/model.glb", "role": "meshy"}], writable_scope=["builds/_work/out/"], frozen_scope=["factory/"], dependencies=[{"path": "src/dep.json"}],
              regions=["eyes"], visual_checkpoint="Gary judges the matched view")
    kw.update(over)
    return MP.emit(repo, **kw)


def test_packet_is_deterministic_compact_and_bound(repo):
    a, b = _emit(repo), _emit(repo)
    assert a == b and a["packet_sha256"] == b["packet_sha256"]
    assert len(json.dumps(a)) < MP.MAX_PACKET_BYTES
    assert a["product"] == "relay" and a["lineage"] == "relay-v1" and a["budget"]["usage"] == "UNAVAILABLE" and a["budget"]["ttl_s"] == 2700
    assert a["sources"][0]["sha256"] == MP.file_sha(repo / "src/model.glb")
    assert MP.verify(repo, a) == []


def test_another_avatars_verdicts_and_lessons_cannot_enter_the_packet(repo):
    text = json.dumps(_emit(repo))
    assert "a" * 64 in text                                   # relay's own rejected candidate
    assert "b" * 64 not in text and "lord-z" not in text and "lesson of lord-z" not in text and "lord-z next" not in text


def test_a_foreign_lineage_rulings_file_is_refused(repo):
    (repo / "avatar-projects" / "relay" / "candidate-rulings.json").write_text(json.dumps({"lineage": "lord-z-v1", "rulings": [{"sha256": "c" * 64, "ruling": "REJECTED"}]}))
    with pytest.raises(MP.PacketRefused, match="lineage"):
        _emit(repo)


def test_stale_declared_source_hash_is_refused_at_emit(repo):
    with pytest.raises(MP.PacketRefused, match="stale"):
        _emit(repo, sources=[{"path": "src/model.glb", "sha256": "0" * 64}])


@pytest.mark.parametrize("what", ["source", "dependency", "rulings", "project", "lessons", "recipes", "head"])
def test_packet_goes_stale_when_any_live_input_changes(repo, what):
    pkt = _emit(repo)
    assert MP.verify(repo, pkt) == []
    if what == "source":
        (repo / "src/model.glb").write_bytes(b"changed")
    elif what == "dependency":
        (repo / "src/dep.json").write_text('{"x":1}')
    elif what == "rulings":
        (repo / "avatar-projects/relay/candidate-rulings.json").write_text(json.dumps({"lineage": "relay-v1", "rulings": []}))
    elif what == "project":
        (repo / "avatar-projects/relay/PROJECT.json").write_text(json.dumps({"product_id": "relay", "lineage_id": "relay-v1", "current_next_work": "moved on"}))
    elif what == "lessons":
        STATE["lessons"] = "L2"
    elif what == "recipes":
        STATE["recipes"] = "R2"
    else:
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "n"], cwd=repo, check=True)
    probs = MP.verify(repo, pkt)
    assert probs and any("STALE" in p for p in probs), probs


def test_tampered_or_context_dump_packets_are_refused(repo):
    pkt = _emit(repo)
    pkt["mission"] = "something else"
    assert any("tampered" in p for p in MP.verify(repo, pkt))
    pkt2 = _emit(repo)
    pkt2["chat_history"] = "x" * 10
    assert any("forbidden" in p for p in MP.verify(repo, pkt2))
    with pytest.raises(MP.PacketRefused, match="compact"):
        _emit(repo, writable_scope=[f"builds/{i:05d}/" + "x" * 40 for i in range(600)])
    with pytest.raises(MP.PacketRefused, match="no avatar project"):
        _emit(repo, product="nobody")


# ----------------------------------------------------------------------------- worker registry
def _reg(repo, wid="w1", **over):
    kw = dict(worker_id=wid, backend="claude-agent-tool", model="sonnet", reasoning_effort="medium", task="t", expected_deliverable=f"builds/_work/{wid}/result.json",
              output_namespace=f"builds/_work/{wid}", parent_mission="m1", now=T0)
    kw.update(over)
    return W.register(repo, **kw)


def test_launch_binds_every_required_field_and_clamps_ttl(repo):
    r = _reg(repo, ttl_s=99999)
    assert r["ttl_s"] == 2700 and r["max_turns"] == "UNSUPPORTED" and r["packet_sha256"] == "NONE"
    with pytest.raises(W.WorkerRefused, match="missing"):
        W.register(repo, worker_id="w2", backend="x")
    with pytest.raises(W.WorkerRefused, match="already launched"):
        _reg(repo)


def test_launch_binds_the_packet_hash_and_refuses_a_stale_packet(repo):
    pkt = _emit(repo)
    r = _reg(repo, "w3", packet=pkt)
    assert r["packet_sha256"] == pkt["packet_sha256"]
    (repo / "src/model.glb").write_bytes(b"changed")
    with pytest.raises(W.WorkerRefused, match="STALE"):
        _reg(repo, "w4", packet=pkt)
    assert not [x for x in W.derive(repo, T0) if x["worker_id"] == "w4"]


def test_obsolete_reasons_deliverable_ttl_progress_supersession_and_marker(repo):
    _reg(repo, "d")
    (repo / "builds/_work/d").mkdir(parents=True)
    (repo / "builds/_work/d/result.json").write_text("{}")
    _reg(repo, "t", ttl_s=100)
    _reg(repo, "p")
    _reg(repo, "s", parent_mission="m2")
    _reg(repo, "o")
    _reg(repo, "ok")
    W.checkpoint(repo, "ok", "c1", now=T0 + 590)
    W.supersede_mission(repo, "m2", "moved on")
    W.mark_obsolete(repo, "o", "cannot justify further work")
    rows = {r["worker_id"]: r for r in W.derive(repo, T0 + 650)}
    assert "DELIVERABLE_EXISTS" in rows["d"]["obsolete_reasons"]
    assert "TTL_EXPIRED" in rows["t"]["obsolete_reasons"]
    assert "NO_PROGRESS_10MIN" in rows["p"]["obsolete_reasons"]
    assert "MISSION_SUPERSEDED" in rows["s"]["obsolete_reasons"]
    assert any(x.startswith("OBSOLETE") for x in rows["o"]["obsolete_reasons"])
    assert rows["ok"]["needed"] is True and rows["ok"]["obsolete_reasons"] == [] and rows["ok"]["action"] == "keep"
    assert "CANCEL_AND_COLLECT" in rows["p"]["action"] and "TaskStop" in rows["p"]["action"]


def test_output_growth_counts_as_progress_and_is_a_delta(repo):
    _reg(repo, "g")
    ns = repo / "builds/_work/g"
    ns.mkdir(parents=True)
    (ns / "log").write_bytes(b"x" * 10)
    W.check(repo, T0 + 100)
    (ns / "log").write_bytes(b"x" * 50)
    W.check(repo, T0 + 400)
    row = W.derive(repo, T0 + 700)[0]
    assert row["output_growth_bytes"] == 40 and row["since_progress_s"] < 600 and "NO_PROGRESS_10MIN" not in row["obsolete_reasons"]
    row2 = W.derive(repo, T0 + 400 + 700)[0]
    assert "NO_PROGRESS_10MIN" in row2["obsolete_reasons"]


def test_usage_is_unavailable_never_zero(repo):
    _reg(repo, "u")
    assert W.derive(repo, T0)[0]["usage"] == "UNAVAILABLE"
    with pytest.raises(W.WorkerRefused):
        W.usage(repo, "u")
    W.usage(repo, "u", input_tokens=10, output_tokens=5)
    u = W.derive(repo, T0)[0]["usage"]
    assert u["input_tokens"] == 10 and u["output_tokens"] == 5 and u["total_tokens"] == "UNAVAILABLE"


def test_one_continuation_after_a_checkpoint_and_a_second_stalled_one_trips_the_breaker(repo):
    _reg(repo, "c")
    with pytest.raises(W.WorkerRefused, match="checkpoint"):
        W.continue_worker(repo, "c", "r", now=T0 + 1)
    W.checkpoint(repo, "c", "ck1", now=T0 + 2)
    W.continue_worker(repo, "c", "focused", now=T0 + 3)
    with pytest.raises(W.CircuitTripped):
        W.continue_worker(repo, "c", "again", now=T0 + 4)
    assert W.derive(repo, T0 + 5)[0]["breaker_tripped"] is True
    with pytest.raises(W.CircuitTripped):
        W.continue_worker(repo, "c", "once more", now=T0 + 6)
    _reg(repo, "c2")
    W.checkpoint(repo, "c2", "a", now=T0 + 2)
    W.continue_worker(repo, "c2", "f1", now=T0 + 3)
    W.checkpoint(repo, "c2", "b", now=T0 + 4)
    W.continue_worker(repo, "c2", "f2", now=T0 + 5)                     # progress between continuations: allowed


def test_cancel_is_recorded_honestly_as_a_lead_action_not_a_code_kill(repo):
    _reg(repo, "x")
    row = W.cancel(repo, "x", "deliverable exists")
    assert row["enforced_by_code"] is False and "TaskStop" in row["method"]
    assert W.derive(repo, T0 + 1)[0]["state"] == "CANCELLED"


def test_live_view_and_af_lead_workers_entry(repo, capsys):
    _reg(repo, "v", now=None)
    assert lead.main(["workers", "--repo-root", str(repo), "--live"]) in (0, 3)
    out = capsys.readouterr().out
    assert "v" in out and "UNAVAILABLE" in out and "claude-agent-tool/sonnet" in out


# ----------------------------------------------------------------------------- the real launch path (af-wave) binds the budget BEFORE spawning
from tests.unit.af.test_af_wave import WINDOWS_ONLY, not_a_worker, prepared  # noqa: E402,F401
from tools.af import wave as WV  # noqa: E402


@WINDOWS_ONLY
def test_wave_launch_binds_each_worker_before_spawn_and_records_the_pid(prepared, not_a_worker):  # noqa: F811
    repo, wave, ids = prepared
    result = WV.launch("test-wave", repo, board=False, wait=True)
    rows = W._rows(repo)
    launches = [r for r in rows if r["event"] == "LAUNCH"]
    assert len(launches) == 2 and {r["worker_id"].split(":")[-1] for r in launches} == set(ids)
    assert all(r["ttl_s"] <= 2700 and r["packet_sha256"] == "NONE" and r["task"] and r["expected_deliverable"] and r["output_namespace"] for r in launches)
    pids = {r["worker_id"]: r["pid"] for r in rows if r["event"] == "PID"}
    assert set(pids) == {r["worker_id"] for r in launches} and all(isinstance(p, int) and p > 0 for p in pids.values())
    assert [w["pid"] for w in result["workers"]] == [pids[l["worker_id"]] for l in launches]
    assert launches[0]["ts"] < min(r["ts"] for r in rows if r["event"] == "PID")


@WINDOWS_ONLY
def test_wave_launch_with_a_stale_mission_packet_spawns_nothing(prepared, not_a_worker, monkeypatch):  # noqa: F811
    repo, wave, ids = prepared
    pkt_path = repo / "pkt.json"
    pkt_path.write_text(json.dumps({"schema": "af-mission-packet/1", "product": "nobody", "packet_sha256": "x", "recipes": {"regions": [], "text": ""}, "sources": [], "dependencies": [],
                                    "binding": {}}))
    wave = dict(wave, mission_packet="pkt.json")
    monkeypatch.setattr(WV, "load_wave", lambda *_a, **_k: wave)
    result = WV.launch("test-wave", repo, board=False, wait=True)
    assert result["ok"] is False and result["workers"] == [] and result["refused_launch_binding"]


def test_a_worker_whose_output_lives_in_another_worktree_reports_real_growth_not_zero(repo, tmp_path):
    other = tmp_path / "other-worktree"
    (other / "out").mkdir(parents=True)
    r = W.register(repo, worker_id="x1", backend="claude-agent-tool", model="m", reasoning_effort="low", task="t", expected_deliverable="out/result.json", output_namespace="out",
                   parent_mission="m1", now=T0, worktree=other)
    assert r["output_namespace"] == str((other / "out").resolve()) and r["worktree"] == str(other.resolve())     # bound ABSOLUTE, not re-resolved against the registry repo
    (other / "out" / "log").write_bytes(b"x" * 10)
    W.check(repo, T0 + 100)
    (other / "out" / "log").write_bytes(b"x" * 70)
    W.check(repo, T0 + 400)
    row = W.derive(repo, T0 + 450)[0]
    assert row["output_bytes"] == 70 and row["output_growth_bytes"] == 60 and "NO_PROGRESS_10MIN" not in row["obsolete_reasons"]


def test_unresolvable_or_escaping_output_paths_are_refused_and_an_absent_namespace_is_unavailable_not_zero(repo, tmp_path):
    base = dict(backend="b", model="m", reasoning_effort="low", task="t", parent_mission="m1", now=T0)
    with pytest.raises(W.WorkerRefused, match="existing absolute directory"):
        W.register(repo, worker_id="e1", expected_deliverable="o/r", output_namespace="o", worktree=tmp_path / "missing", **base)
    with pytest.raises(W.WorkerRefused, match="outside the bound worktree"):
        W.register(repo, worker_id="e2", expected_deliverable="../r", output_namespace="o", worktree=tmp_path, **base)
    W.register(repo, worker_id="e3", expected_deliverable="o/r", output_namespace="o", **base)
    row = W.derive(repo, T0 + 10)[0]
    assert row["output_bytes"] == "UNAVAILABLE" and row["output_growth_bytes"] == "UNAVAILABLE"
