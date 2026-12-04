"""R9: a REGION_ONLY / focused eye-author packet must be refused by EVERY production consumer (Lead, A1 -- written before any guard exists).

One test node per consumer row of the approved inventory. Behavioural tests call the real consumer with a marked artifact that lives OUTSIDE builds/_dev
(a copy), so the path/marker guards that exist today cannot see it; wiring tests assert the consumer's source reaches `factory.qa.packet_guard` and are
replaced by behavioural tests as each guard lands. Exit 0 from a focused run means only that the diagnostic operation completed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.unit.chronicle.region_glb import NODES_9F03D8ED, REGION_MARKER, make_glb

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def marked(tmp_path):
    """A REGION_ONLY packet GLB copied somewhere ordinary (not under builds/_dev, no FAST_LOOP.json beside it)."""
    p = tmp_path / "copied" / "relay-eye-author.glb"
    p.parent.mkdir()
    sha = make_glb(p, NODES_9F03D8ED, marker=REGION_MARKER)
    return {"path": p, "sha": sha}


def PG():
    from factory.qa import packet_guard
    return packet_guard


# ------------------------------------------------------------------ the guard module itself

def test_packet_guard_reads_the_glb_marker_and_the_sidecar(tmp_path, marked):
    pg = PG()
    assert pg.read_marker(marked["path"])["packet_kind"] == "REGION_ONLY"
    plain = tmp_path / "plain.glb"
    make_glb(plain, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"])
    assert pg.read_marker(plain) is None
    side = tmp_path / "sidecar"
    side.mkdir()
    (side / "relay-eye-author.glb").write_bytes(plain.read_bytes())
    (side / "region-packet.json").write_text(json.dumps(REGION_MARKER), encoding="utf-8")
    assert pg.read_marker(side / "relay-eye-author.glb")["packet_kind"] == "REGION_ONLY"


def test_exit_zero_is_not_readiness_for_a_focused_or_region_result():
    pg = PG()
    assert pg.result_is_readiness({"returncode": 0, "result_kind": "FOCUSED_DIAGNOSTIC_PASS"}) is False
    assert pg.result_is_readiness({"returncode": 0, "packet_kind": "REGION_ONLY"}) is False
    assert pg.result_is_readiness({"returncode": 0, "status": "PASS", "result_kind": "FOCUSED_DIAGNOSTIC_PASS"}) is False
    assert pg.result_is_readiness({"returncode": 0, "status": "PASS", "result_kind": "PASS"}) is True


# ------------------------------------------------------------------ certification / generic guard (factory/iterate/guard.py)

def test_certification_guard_refuses_a_copied_region_glb(marked):
    from factory.iterate import guard as G
    with pytest.raises(Exception) as ei:
        G.assert_certifiable(str(marked["path"]), what="certification input")
    assert "REGION_ONLY" in str(ei.value)


def test_certification_guard_refuses_a_focused_receipt():
    from factory.iterate import guard as G
    with pytest.raises(Exception) as ei:
        G.assert_certifiable({"status": "PASS", "result_kind": "FOCUSED_DIAGNOSTIC_PASS"}, what="receipt")
    assert "FOCUSED_DIAGNOSTIC" in str(ei.value) or "REGION_ONLY" in str(ei.value)


def test_certification_guard_refuses_a_region_sidecar(tmp_path):
    from factory.iterate import guard as G
    d = tmp_path / "x"
    d.mkdir()
    (d / "region-packet.json").write_text(json.dumps(REGION_MARKER), encoding="utf-8")
    with pytest.raises(Exception) as ei:
        G.assert_certifiable(str(d / "region-packet.json"), what="receipt")
    assert "REGION_ONLY" in str(ei.value)


def test_manifest_guard_refuses_a_region_glb_in_source_assets(marked):
    from factory.iterate import guard as G
    with pytest.raises(Exception) as ei:
        G.assert_manifest_certifiable({"source_assets": {"blend": str(marked["path"])}})
    assert "REGION_ONLY" in str(ei.value)


# ------------------------------------------------------------------ build / rig / export / assembly (tools/lb_qa.py)

@pytest.mark.parametrize("stage", ["relay_rig_measure", "relay_rig", "relay_export", "relay_scene_assembly"])
def test_downstream_stage_gate_refuses_a_copied_region_glb(stage, marked):
    from tools import lb_qa
    job = {"product": "relay", "construction_source": {"path": str(marked["path"]), "sha256": marked["sha"]}}
    with pytest.raises(SystemExit, match="REGION_ONLY"):
        lb_qa.require_product_authority(stage, [], REPO, "relay", job=job)


# ------------------------------------------------------------------ promotion / designation / current-candidate (factory/avatar/livepreview.py)

def test_designation_refuses_a_sha_nothing_knows(tmp_path):
    from factory.avatar import livepreview as lp
    with pytest.raises(lp.PreviewRefused):
        lp.designate_production(tmp_path, "relay", "a" * 64, by="gary", reason="no record of this sha anywhere")


def test_designation_refuses_a_registered_region_packet_sha(tmp_path, marked):
    from factory.avatar import livepreview as lp
    src = tmp_path / "src.glb"
    ssha = make_glb(src, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"])
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=marked["path"],
                        candidate_sha256=marked["sha"], source_path=src, source_sha256=ssha, stage="relay_eye_author",
                        operation_id="op1", app_project_path=str(tmp_path))
    lp.publish(tmp_path, ident, launcher=lambda c: None, busy=lambda r, a: True)
    with pytest.raises(lp.PreviewRefused):
        lp.designate_production(tmp_path, "relay", marked["sha"], by="gary", reason="designate the region packet")


def test_a_region_glb_cannot_be_published_as_review_or_production(tmp_path, marked):
    from factory.avatar import livepreview as lp
    src = tmp_path / "src.glb"
    ssha = make_glb(src, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"])
    for kind in ("REVIEW_ONLY", "PRODUCTION"):
        ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind=kind, candidate_path=marked["path"],
                            candidate_sha256=marked["sha"], source_path=src, source_sha256=ssha, stage="relay_eye_author",
                            operation_id="op-" + kind, app_project_path=str(tmp_path))
        with pytest.raises(lp.PreviewRefused):
            lp.publish(tmp_path, ident, launcher=lambda c: None, busy=lambda r, a: True)


def test_chain_refusal_has_no_empty_lineage_hole_for_a_region_glb(tmp_path, marked):
    from factory.avatar import livepreview as lp
    ident = {"product": "relay", "lineage": "lineage-without-receipts", "candidate_sha256": marked["sha"],
             "candidate_path": str(marked["path"])}
    why = lp._chain_refusal(tmp_path, ident)
    assert why and "REGION_ONLY" in why


# ------------------------------------------------------------------ R4: identical rejected bytes stay rejected under any new record

def _rulings(repo, entries):
    d = repo / "avatar-projects" / "relay"
    d.mkdir(parents=True, exist_ok=True)
    (d / "candidate-rulings.json").write_text(json.dumps({"rulings": entries}), encoding="utf-8")


def test_identical_rejected_bytes_are_ineligible_at_a_new_path_under_a_new_record(tmp_path):
    pg = PG()
    a, b = tmp_path / "a.glb", tmp_path / "elsewhere" / "renamed.glb"
    b.parent.mkdir()
    sha = make_glb(a, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"], generator="same bytes")
    b.write_bytes(a.read_bytes())
    _rulings(tmp_path, [{"sha256": sha, "label": "9f03d8ed", "ruling": "REJECTED", "basis": "visual"}])
    for p in (a, b):
        out = pg.candidate_eligibility(tmp_path, "relay", p)
        assert out["eligible"] is False and any("REJECTED" in r for r in out["reasons"])


def test_an_explicit_re_review_changes_the_outcome_and_a_new_record_alone_does_not(tmp_path):
    pg = PG()
    a = tmp_path / "a.glb"
    sha = make_glb(a, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"], generator="g")
    _rulings(tmp_path, [{"sha256": sha, "ruling": "REJECTED", "basis": "visual"}])
    assert pg.candidate_eligibility(tmp_path, "relay", a)["eligible"] is False
    _rulings(tmp_path, [{"sha256": sha, "ruling": "REJECTED", "basis": "visual"},
                        {"sha256": sha, "ruling": "NOT_IN_CHAIN", "basis": "a second note, not a re-review"}])
    assert pg.candidate_eligibility(tmp_path, "relay", a)["eligible"] is False
    _rulings(tmp_path, [{"sha256": sha, "ruling": "REJECTED", "basis": "visual"},
                        {"sha256": sha, "ruling": "RE_REVIEWED", "by": "gary", "reason": "supported re-review of these exact bytes"}])
    assert pg.candidate_eligibility(tmp_path, "relay", a)["eligible"] is True


def test_a_hash_with_no_ruling_and_no_marker_is_judged_only_by_live_state(tmp_path):
    pg = PG()
    a = tmp_path / "a.glb"
    make_glb(a, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"], generator="fresh")
    out = pg.candidate_eligibility(tmp_path, "relay", a)
    assert out["eligible"] is True and out["reasons"] == []


# ------------------------------------------------------------------ certification / attest / release / generation / upload library functions (guarded at LIBRARY level)

def _manifest(marked):
    return {"avatar": {"id": "relay", "blend_source": str(marked["path"])}, "source_assets": {"blend": str(marked["path"])}}


def _register_region_preview(tmp_path, marked):
    from factory.avatar import livepreview as lp
    src = tmp_path / "src.glb"
    ssha = make_glb(src, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"])
    ident = lp.identity(product="relay", lineage="relay-v1", app="BLENDER", kind="DIAGNOSTIC", candidate_path=marked["path"],
                        candidate_sha256=marked["sha"], source_path=src, source_sha256=ssha, stage="relay_eye_author",
                        operation_id="op1", app_project_path=str(tmp_path))
    lp.publish(tmp_path, ident, launcher=lambda c: None, busy=lambda r, a: True)


@pytest.mark.parametrize("name,call", [
    ("certify_motion", lambda C, repo, m: C.certify_motion(repo, m, write=False)),
    ("attest", lambda C, repo, m: C.attest(repo, m, "pc", True)),
    ("certify_release", lambda C, repo, m: C.certify_release(repo, m)),
    ("open_generation", lambda C, repo, m: C.open_generation(repo, m)),
    ("record_upload", lambda C, repo, m: C.record_upload(repo, m, "pc", {})),
])
def test_certify_library_functions_refuse_a_region_packet_first(name, call, tmp_path, marked):
    from factory.avatar import certify as C
    with pytest.raises(PG().RegionOnlyRefused):
        call(C, tmp_path, _manifest(marked))


def test_certify_motion_refuses_a_region_glb_passed_as_the_candidate(tmp_path, marked):
    from factory.avatar import certify as C
    with pytest.raises(PG().RegionOnlyRefused):
        C.certify_motion(tmp_path, {"avatar": {"id": "relay"}}, candidate=str(marked["path"]), write=False)


def test_publish_evaluation_refuses_a_region_packet_in_its_evidence(marked):
    from factory.avatar import publish as PUB
    with pytest.raises(PG().RegionOnlyRefused):
        PUB.evaluate({}, {}, {"candidate_path": str(marked["path"])})


def test_human_test_gate_and_result_refuse_a_region_packet(tmp_path, marked):
    from factory.avatar import humantest as H
    with pytest.raises(PG().RegionOnlyRefused):
        H.certify(tmp_path, _manifest(marked), "pc", "LOCAL_BUILD_TEST")
    with pytest.raises(PG().RegionOnlyRefused):
        H.record_result(tmp_path, _manifest(marked), "cand-1", True)


def test_unity_bridge_refuses_a_region_packet(tmp_path, marked):
    from factory.avatar import bridge as B
    with pytest.raises(B.BridgeError, match="REGION_ONLY"):
        B.run(tmp_path, _manifest(marked), verb="inspect", dry_run=True)


def test_test_master_pointer_refuses_a_region_packet(tmp_path, marked):
    from factory.avatar import testmaster as T
    with pytest.raises(T.TestMasterRefused, match="REGION_ONLY"):
        T.build_pointer(tmp_path, _manifest(marked))


def test_project_source_pin_refuses_a_region_packet(tmp_path, marked):
    from factory.avatar import project as P
    with pytest.raises(P.ProjectError, match="REGION_ONLY"):
        P.verify_source(tmp_path, {"id": "src", "path": str(marked["path"]), "sha256": marked["sha"]})


def test_freeze_candidate_refuses_a_region_packet(tmp_path, marked):
    from tools import lb_freeze as F
    version = sorted(F.FROZEN_SETS)[0]
    out = tmp_path / "out"
    out.mkdir()
    (out / F.FROZEN_SETS[version][0]).write_bytes(Path(marked["path"]).read_bytes())
    with pytest.raises(SystemExit, match="REGION_ONLY"):
        F.candidate_of(version, out)


def test_component_production_producer_refuses_a_region_packet(tmp_path, marked):
    from factory.components import runner as R
    job = {"repo_root": str(tmp_path), "construction_source": {"path": str(marked["path"]), "sha256": marked["sha"]}}
    with pytest.raises(PG().RegionOnlyRefused):
        R.production_producer(job)


def test_a_human_verdict_cannot_bind_a_region_packet_hash(tmp_path, marked):
    from factory.chronicle import verdict as V
    from factory.chronicle.writer import Chronicle
    _register_region_preview(tmp_path, marked)
    with pytest.raises(V.ChronicleError, match="REGION_ONLY"):
        V.record(Chronicle(tmp_path, "relay"), candidate_id="c", candidate_sha256=marked["sha"], human_test_request_id="r",
                 request_receipt_sha256="0" * 64, verdict="APPROVE_VISUAL", decision_by="gary", decision_utc="2026-10-08T00:00:00Z")


def test_visual_approval_resolves_a_region_packet_hash_as_rejected_never_approved(tmp_path, marked):
    from factory import visualapproval as VA
    _register_region_preview(tmp_path, marked)
    out = VA.resolve_visual_approval(tmp_path, "relay", "GATE-RELAY-FACE-VISUAL", "cand", marked["sha"])
    assert out["resolution"] == "REJECTED" and "REGION_ONLY" in out["why"]


# ------------------------------------------------------------------ generic exit-0 / PASS handlers

def test_cli_success_predicate_is_false_for_a_focused_result():
    from factory.avatar import cli
    assert cli._succeeded("assemble", {"result": "PASS", "result_kind": "FOCUSED_DIAGNOSTIC_PASS"}) is False
    assert cli._succeeded("assemble", {"result": "PASS"}) is True


def test_agent_runner_exit_code_does_not_read_a_focused_exit_zero_as_success():
    from tools.af import runner
    assert runner.exit_code_for({"exit_code": 0}) == 0
    assert runner.exit_code_for({"exit_code": 0, "result_kind": "FOCUSED_DIAGNOSTIC_PASS"}) != 0


def test_a_wave_lane_holding_a_region_packet_is_never_integration_ready(tmp_path, marked):
    pg = PG()
    lane = tmp_path / "builds" / "_agents" / "lane1"
    lane.mkdir(parents=True)
    (lane / "relay-eye-author.glb").write_bytes(Path(marked["path"]).read_bytes())
    assert pg.scan_directory(lane) == [str(lane / "relay-eye-author.glb")]
    plain = tmp_path / "lane2"
    plain.mkdir()
    make_glb(plain / "x.glb", ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"])
    assert pg.scan_directory(plain) == []


# ------------------------------------------------------------------ wiring that cannot be called cheaply (static; replaced by behaviour as each lands)

WIRED = ["tools/af/wave.py", "tools/lb_qa.py", "factory/avatar/livepreview.py"]


@pytest.mark.parametrize("rel", WIRED)
def test_consumer_references_the_packet_guard(rel):
    assert "packet_guard" in (REPO / rel).read_text("utf-8"), f"{rel} never consults factory.qa.packet_guard"


def test_the_eye_author_cli_does_not_return_exit_zero_from_a_bare_status_pass():
    """The sibling interface diagnostics (boundary/semantics/topology/flip_proof) emit no REGION_ONLY packet and keep their exit semantics."""
    src = (REPO / "tools/relay_eye_author.py").read_text("utf-8")
    assert 'return 0 if report["status"] == "PASS" else 1' not in src and "result_kind" in src


# ------------------------------------------------------------------ R4 at the manifest-based consumers: identical rejected bytes under any path

@pytest.fixture
def ruled_copy(tmp_path):
    """A scratch repo whose rulings reject exact bytes, and an UNMARKED copy of those bytes at an ordinary path (no marker, no preview record)."""
    cand = tmp_path / "somewhere" / "candidate.blend"
    cand.parent.mkdir()
    sha = make_glb(cand, ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"], generator="rejected bytes")
    d = tmp_path / "avatar-projects" / "relay"
    d.mkdir(parents=True)
    (d / "candidate-rulings.json").write_text(json.dumps({"rulings": [{"sha256": sha, "ruling": "REJECTED", "basis": "visual", "label": "x"}]}), encoding="utf-8")
    return {"repo": tmp_path, "path": cand, "sha": sha}


def _ruled_manifest(w):
    return {"avatar": {"id": "relay", "blend_source": str(w["path"])}, "source_assets": {"blend": str(w["path"])}}


@pytest.mark.parametrize("name,call", [
    ("certify_motion", lambda C, repo, m: C.certify_motion(repo, m, write=False)),
    ("attest", lambda C, repo, m: C.attest(repo, m, "pc", True)),
    ("certify_release", lambda C, repo, m: C.certify_release(repo, m)),
    ("open_generation", lambda C, repo, m: C.open_generation(repo, m)),
])
def test_certify_functions_refuse_identical_rejected_bytes_under_a_new_path(name, call, ruled_copy):
    from factory.avatar import certify as C
    with pytest.raises(PG().RegionOnlyRefused, match="REJECTED"):
        call(C, ruled_copy["repo"], _ruled_manifest(ruled_copy))


def test_human_test_and_test_master_refuse_identical_rejected_bytes(ruled_copy):
    from factory.avatar import humantest as H, testmaster as T
    with pytest.raises(PG().RegionOnlyRefused, match="REJECTED"):
        H.certify(ruled_copy["repo"], _ruled_manifest(ruled_copy), "pc", "LOCAL_BUILD_TEST")
    with pytest.raises(T.TestMasterRefused, match="REJECTED"):
        T.build_pointer(ruled_copy["repo"], _ruled_manifest(ruled_copy))


def test_a_product_with_no_rulings_file_is_not_hashed_or_refused(tmp_path):
    from factory.qa import packet_guard as pg
    cand = tmp_path / "c.blend"
    make_glb(cand, ["Relay_Body"], generator="g")
    pg.assert_mapping_inputs({"avatar": {"id": "lord-z", "blend_source": str(cand)}}, repo_root=tmp_path, product="lord-z", what="x")
