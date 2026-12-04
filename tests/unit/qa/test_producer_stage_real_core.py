"""The stage wrapper (relay_baseline_assemble) driven with the REAL pure-numpy producer core on the synthetic world: the seam between Worker A's `produce` and Worker B's records.
Synthetic control only: nothing here is Relay evidence, and the registry is untouched."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.qa import face_producer_record as REC
from factory.qa import face_records as FR
from tests.unit.qa import face_fixtures as FF
from tests.unit.qa import test_face_records_live as T
from tests.unit.qa.test_face_records_live import repo  # noqa: F401  (fixture)

BASE = "builds/_work/relay-v1/synthetic-control"


def _args(repo, w, out="real", **over):
    job = repo / BASE / "job.json"
    job.parent.mkdir(parents=True, exist_ok=True)
    job.write_text(json.dumps({"product": "relay", "plan_id": T.PLAN, "writer_id": T.WRITER}), encoding="utf-8")
    rel = lambda p: Path(p).resolve().relative_to(Path(repo).resolve()).as_posix()
    d = f"{BASE}/{out}"
    ns = dict(job=rel(job), source=rel(w["source"]), interface=rel(w["interface"]), left_packet=rel(w["left"]), right_packet=rel(w["right"]), out_dir=d,
              control_set_hash=w["control"], af_operation_record=f"{d}/op.json", af_operation_invocation=f"{d}/inv.json", synthetic_control=True, repo_root=None)
    ns.update(over)
    return SimpleNamespace(**ns)


def test_the_wrapper_runs_the_real_core_and_writes_receipt_record_and_candidate(repo):
    from blender_scripts.authoring import relay_baseline_assemble as W
    w = FF.build_world(repo)
    out = W.run(_args(repo, w), repo_root=repo, operation_id="op-real")
    assert out["synthetic_control"] is True and out["result_kind"] == "COMPLETE_ASSEMBLY_REVIEW_REQUIRED"
    assert REC.receipt_extension_problems(repo, repo / out["receipt"]["path"]) == []
    cand = repo / BASE / "real" / "candidate.glb"
    assert cand.is_file() and out["candidate_sha256"] == REC.file_sha(cand)


def test_a_synthetic_result_is_never_accepted_as_relay_evidence_by_the_live_resolver(repo):
    from blender_scripts.authoring import relay_baseline_assemble as W
    w = FF.build_world(repo)
    out = W.run(_args(repo, w), repo_root=repo, operation_id="op-real")
    _doc, _sha, problems = FR.producer_receipt_problems(repo, "relay", repo / out["receipt"]["path"])
    assert any("synthetic control is never Relay evidence" in p for p in problems)


def test_the_real_core_refuses_the_interface_as_the_source_through_the_stage(repo):
    from blender_scripts.authoring import relay_baseline_assemble as W
    w = FF.build_world(repo)
    with pytest.raises(Exception, match="(?i)interface|source"):
        W.run(_args(repo, w, source=_args(repo, w).interface), repo_root=repo, operation_id="op-real")
