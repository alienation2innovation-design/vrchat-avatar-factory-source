"""Immutable, defect-driven component iterations.

Iteration zero takes a source import and nothing else. Every later
iteration takes the immediately preceding receipt AND a defect packet
bound to that exact parent, a rejection Gary actually recorded, and a
bounded mask; the correction module and its test must be tracked in
HEAD and hash into the receipt. A retry uses a fresh namespace. Nothing
here can record a visual decision.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from factory.components import catalog, runner as R
from factory.components.runner import (
    withdraw_candidate,
    CorrectionSpec,
    IterationError,
    RejectedVisual,
    authorize_correction,
    begin_iteration,
    load_receipt,
    record_defect,
    run_iteration,
)

from lordz_synthetic import FakeGit, fake_producer, write_contract_tree


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def repo(tmp_path):
    write_contract_tree(tmp_path)
    pin = tmp_path / "contracts" / "components" / "lord-z" / "source-import.json"
    pin.write_text(json.dumps({
        "schema": "af-lord-z-source-import-pin/1",
        "package_path": "builds/_components/lord-z/lord-z-full-rebuild-v1/source/abc",
        "package_digest": "1" * 64,
        "sources": [{"source_id": "meshy-full-body/model.glb", "sha256": "5" * 64}],
    }), encoding="utf-8")
    return tmp_path


@pytest.fixture
def component_plan(repo):
    return repo / "contracts" / "components" / "lord-z" / "plans" / "torso-back-pelvis.json"


@pytest.fixture
def source_import(repo):
    return repo / "contracts" / "components" / "lord-z" / "source-import.json"


def _run(repo, plan, source_import, iteration, run_id, **kw):
    staging = repo / "builds" / "_components" / "lord-z" / \
        "lord-z-full-rebuild-v1" / ".incoming" / run_id
    receipt = repo / "builds" / "_avatar" / "lord-z" / "runs" / run_id / \
        "iteration-receipt.json"
    return run_iteration(plan, iteration, source_import, staging=staging,
                         receipt_out=receipt, repo_root=repo,
                         producer=kw.pop("producer", fake_producer),
                         git=kw.pop("git", FakeGit()), **kw)


# --- sequencing rules ----------------------------------------------------------------

def test_iteration_zero_forbids_parent_and_defect(component_plan, source_import, repo):
    with pytest.raises(IterationError, match="i000.*forbids"):
        _run(repo, component_plan, source_import, "i000", "r0",
             parent_receipt="parent.json", defect="defect.json")


def test_later_iteration_requires_parent_and_defect(component_plan, source_import, repo):
    with pytest.raises(IterationError, match="parent-receipt.*defect"):
        _run(repo, component_plan, source_import, "i001", "r1")


def test_correction_without_bound_defect_refuses(repo):
    context = begin_iteration(repo, "torso-back-pelvis", 1, "a" * 64)
    with pytest.raises(IterationError, match="defect packet"):
        authorize_correction(context, defect_path=None)


def test_iteration_zero_runs_and_binds_everything(component_plan, source_import, repo):
    receipt = _run(repo, component_plan, source_import, "i000", "r0")
    doc = json.loads(receipt.path.read_text("utf-8"))
    assert doc["schema"] == R.RECEIPT_SCHEMA
    assert doc["component_id"] == "torso-back-pelvis" and doc["sequence"] == 0
    assert doc["iteration_id"] == "i000"
    assert doc["candidate_id"].startswith("lord-z-torso-back-pelvis-i000-")
    assert doc["candidate_sha256"] == sha256_file(
        Path(doc["staging_root"]) / "candidate.blend")
    assert doc["plan_sha256"] == sha256_file(component_plan)
    assert doc["source_import_sha256"] == sha256_file(source_import)
    assert doc["foundation_sha256"] == json.loads(
        component_plan.read_text("utf-8"))["foundation_sha256"]
    assert doc["producer_git_sha"] == "c" * 40
    assert doc["parent_receipt_path"] is None and doc["defect_path"] is None
    # every technical row's evidence file is a member of the staging, so the
    # receipt's rehash covers the bytes the rows claim (Plan 2 Task 12)
    assert set(doc["members"]) == {"candidate.blend", "review/front-clay.png",
                                   "review/front-textured.png", "technical.json",
                                   "visual-regression.json", R.STAGE_RECEIPT_NAME} | {
        f"evidence-{stage}.json" for stage in catalog.TECHNICAL_STAGES}
    assert doc["technical"]["motion"]["status"] == "PASS"
    assert doc["transaction_attestation"] == "PASS"
    assert receipt.candidate_sha256 == doc["candidate_sha256"]


def test_a_dirty_tracked_tree_refuses_before_the_producer(component_plan,
                                                          source_import, repo):
    with pytest.raises(IterationError, match="clean"):
        _run(repo, component_plan, source_import, "i000", "r0",
             git=FakeGit(dirty=True))
    assert not (repo / "builds" / "_components").exists() or not any(
        (repo / "builds" / "_components" / "lord-z" / "lord-z-full-rebuild-v1"
         / ".incoming").iterdir())


def test_an_existing_staging_or_receipt_refuses(component_plan, source_import, repo):
    _run(repo, component_plan, source_import, "i000", "r0")
    with pytest.raises(IterationError, match="exists"):
        _run(repo, component_plan, source_import, "i000", "r0")


def test_a_failed_producer_writes_no_receipt(component_plan, source_import, repo):
    def failing(job):
        Path(job["staging"], "candidate.blend").write_bytes(b"partial")
        return {"ok": False, "transaction_attestation": "PASS", "returncode": 17}
    staging = repo / "builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/rf"
    receipt = repo / "builds/_avatar/lord-z/runs/rf/iteration-receipt.json"
    with pytest.raises(IterationError, match="producer"):
        run_iteration(component_plan, "i000", source_import, staging=staging,
                      receipt_out=receipt, repo_root=repo, producer=failing,
                      git=FakeGit())
    assert not receipt.exists()
    assert (staging / "candidate.blend").exists(), "partial output is preserved"


def test_an_unattested_producer_writes_no_receipt(component_plan, source_import, repo):
    def unattested(job):
        fake_producer(job)
        return {"ok": True, "transaction_attestation": "FAIL", "returncode": 0}
    with pytest.raises(IterationError, match="attest"):
        _run(repo, component_plan, source_import, "i000", "ru", producer=unattested)


def test_a_missing_predecessor_pin_refuses_before_blender(repo, source_import):
    plan = repo / "contracts/components/lord-z/plans/neck-shoulders.json"
    calls = []

    def spy(job):
        calls.append(job)
        return fake_producer(job)
    with pytest.raises(IterationError, match="torso-back-pelvis"):
        _run(repo, plan, source_import, "i000", "rn", producer=spy)
    assert calls == []


# --- defects -----------------------------------------------------------------------------

def _spec(repo, component="torso-back-pelvis", slug="tip-taper", mask=None) -> CorrectionSpec:
    path = repo / "correction-spec-i001.json"
    path.write_text(json.dumps({
        "schema": R.CORRECTION_SPEC_SCHEMA,
        "component_id": component,
        "defect_slug": slug,
        "visible_defect": "the lower back flattens where the sheet shows a curve",
        "intended_visible_change": "restore the lumbar curve over the masked band",
        "camera_ids": ["profile-left", "three-quarter"],
        "mutable_mask": mask or {"vertex_ids": [1, 2, 3], "material_slots": [],
                                 "interface_ids": []},
    }), encoding="utf-8")
    return R.load_correction_spec(path)


def _rejected(candidate_sha, request_id="vr-1", gate=None, inputs=()):
    return RejectedVisual(
        request_id=request_id, gate=gate or catalog.visual_gate("torso-back-pelvis"),
        candidate_id="lord-z-torso-back-pelvis-i000-deadbeef",
        candidate_sha256=candidate_sha,
        verdict="REJECT_VISUAL", request_path="chronicle/lord-z/visual-evidence/vr-1/request.json",
        request_sha256="a" * 64, response_path="chronicle/lord-z/visual-evidence/vr-1/response-REJECT_VISUAL.json",
        response_sha256="b" * 64, input_component_sha256s=tuple(inputs),
        camera_ids=("profile-left", "three-quarter"))


def test_defect_must_bind_rejection_parent_and_mask(component_plan, source_import, repo):
    parent_receipt = _run(repo, component_plan, source_import, "i000", "r0")
    rejected_visual = _rejected(parent_receipt.candidate_sha256)
    correction_spec = _spec(repo)
    packet = record_defect(rejected_visual, parent_receipt, correction_spec,
                           repo_root=repo, out=repo / "defect-i001.json")
    assert packet.observed_candidate_sha256 == rejected_visual.candidate_sha256
    assert packet.parent_candidate_sha256 == parent_receipt.candidate_sha256
    assert packet.mutable_mask_sha256 == sha256_file(correction_spec.mask_path)
    assert packet.target_component_id == "torso-back-pelvis"
    assert packet.iteration_module_path == (
        "blender_scripts/authoring/lord_z/iterations/torso_back_pelvis/"
        "i001_tip_taper.py")
    assert packet.iteration_test_path == (
        "tests/unit/avatar/lord_z_iterations/"
        "test_torso_back_pelvis_i001_tip_taper.py")
    assert packet.dispatcher_path == "blender_scripts/authoring/lord_z_component_stage.py"
    assert packet.writer_census_test_path == (
        "tests/unit/supervisor/test_blend_write_paths.py")
    doc = json.loads((repo / "defect-i001.json").read_text("utf-8"))
    assert doc["schema"] == R.DEFECT_SCHEMA
    assert doc["protected_neighbor_hashes"] == {}


def test_a_defect_cannot_be_recorded_against_an_approval_or_another_candidate(
        component_plan, source_import, repo):
    parent = _run(repo, component_plan, source_import, "i000", "r0")
    approved = dataclasses.replace(_rejected(parent.candidate_sha256),
                                   verdict="APPROVE_VISUAL")
    with pytest.raises(IterationError, match="REJECT_VISUAL|CHANGE_AGAIN"):
        record_defect(approved, parent, _spec(repo), repo_root=repo,
                      out=repo / "d1.json")
    other = _rejected("e" * 64)
    with pytest.raises(IterationError, match="observed candidate"):
        record_defect(other, parent, _spec(repo), repo_root=repo,
                      out=repo / "d2.json")


def test_assembly_rejection_may_target_only_a_member_component(
        component_plan, source_import, repo):
    component_pin = _run(repo, component_plan, source_import, "i000", "r0")
    assembly_rejection = _rejected(
        "f" * 64, request_id="vr-asm", gate=catalog.ASSEMBLY_VISUAL_GATE,
        inputs=(component_pin.candidate_sha256, "9" * 64))
    assert component_pin.candidate_sha256 in assembly_rejection.input_component_sha256s
    packet = record_defect(assembly_rejection, component_pin, _spec(repo),
                           repo_root=repo, out=repo / "d3.json")
    assert packet.target_component_id == component_pin.component_id
    assert packet.observed_candidate_sha256 == "f" * 64
    stranger = _rejected("f" * 64, request_id="vr-asm2",
                         gate=catalog.ASSEMBLY_VISUAL_GATE, inputs=("9" * 64,))
    with pytest.raises(IterationError, match="twelve inputs|among"):
        record_defect(stranger, component_pin, _spec(repo), repo_root=repo,
                      out=repo / "d4.json")


def test_the_spec_component_must_match_the_parent(component_plan, source_import, repo):
    parent = _run(repo, component_plan, source_import, "i000", "r0")
    with pytest.raises(IterationError, match="component"):
        record_defect(_rejected(parent.candidate_sha256), parent,
                      _spec(repo, component="hands-digits"), repo_root=repo,
                      out=repo / "d5.json")


def test_an_empty_mask_or_missing_defect_text_refuses(repo):
    with pytest.raises(IterationError, match="mask"):
        _spec(repo, mask={"vertex_ids": [], "material_slots": [], "interface_ids": []})


# --- the next iteration -----------------------------------------------------------------

def _prepare_correction(repo, component_plan, source_import):
    parent = _run(repo, component_plan, source_import, "i000", "r0")
    packet = record_defect(_rejected(parent.candidate_sha256), parent, _spec(repo),
                           repo_root=repo, out=repo / "defect-i001.json")
    module = repo / packet.iteration_module_path
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(
        f'MUTABLE_MASK_SHA256 = "{packet.mutable_mask_sha256}"\n'
        "def apply(context):\n    return None\n", encoding="utf-8")
    test = repo / packet.iteration_test_path
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text("def test_placeholder():\n    assert True\n", encoding="utf-8")
    git = FakeGit(tracked={packet.iteration_module_path, packet.iteration_test_path})
    return parent, packet, git


def test_a_corrected_iteration_binds_parent_defect_and_committed_code(
        component_plan, source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    receipt = _run(repo, component_plan, source_import, "i001", "r1",
                   parent_receipt=parent.path, defect=repo / "defect-i001.json",
                   git=git)
    doc = json.loads(receipt.path.read_text("utf-8"))
    assert doc["sequence"] == 1 and doc["iteration_id"] == "i001"
    assert doc["parent_receipt_sha256"] == sha256_file(parent.path)
    assert doc["parent_candidate_sha256"] == parent.candidate_sha256
    assert doc["defect_sha256"] == sha256_file(repo / "defect-i001.json")
    assert doc["correction_module_sha256"] == sha256_file(
        repo / packet.iteration_module_path)
    assert doc["correction_test_sha256"] == sha256_file(
        repo / packet.iteration_test_path)
    assert doc["input_sha256"] == parent.candidate_sha256


def test_untracked_correction_code_refuses_before_blender(component_plan,
                                                          source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    with pytest.raises(IterationError, match="tracked"):
        _run(repo, component_plan, source_import, "i001", "r1",
             parent_receipt=parent.path, defect=repo / "defect-i001.json",
             git=FakeGit())


def test_a_module_declaring_another_mask_refuses(component_plan, source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    module = repo / packet.iteration_module_path
    module.write_text('MUTABLE_MASK_SHA256 = "' + "0" * 64 + '"\ndef apply(c):\n    pass\n',
                      encoding="utf-8")
    with pytest.raises(IterationError, match="mask"):
        _run(repo, component_plan, source_import, "i001", "r1",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)


def test_a_reused_defect_or_skipped_sequence_refuses(component_plan,
                                                     source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    _run(repo, component_plan, source_import, "i001", "r1",
         parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    with pytest.raises(IterationError, match="consumed|reused"):
        _run(repo, component_plan, source_import, "i001", "r1b",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    with pytest.raises(IterationError, match="preceding|sequence"):
        _run(repo, component_plan, source_import, "i002", "r2",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)


# --- the Lead may withdraw a produced candidate nobody has been asked about --------

def _withdraw(repo, receipt, **kw):
    board = repo / "board.png"
    board.write_bytes(b"png")
    return withdraw_candidate(
        receipt.path, repo_root=repo,
        reason=kw.pop("reason", "the rings zig-zag 57 mm front to back; the "
                                "correction did not do what it says"),
        measured=kw.pop("measured", {"ring_second_difference_mm": 57.7}),
        boards=kw.pop("boards", [board]), **kw)


def test_a_withdrawn_attempt_lets_the_same_defect_run_again_and_is_recorded(
        component_plan, source_import, repo):
    """i002's first run PRODUCED a receipt whose clay boards still showed
    the terracing the packet exists to remove. The packet is consumed
    once, by a candidate Gary is asked about; a candidate the Lead
    withdraws on measured evidence, before any review request names
    it, is an attempt: kept, recorded, and superseded by the rerun."""
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    first = _run(repo, component_plan, source_import, "i001", "r1",
                 parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    withdrawal = _withdraw(repo, first)
    doc = json.loads(withdrawal.read_text("utf-8"))
    assert doc["schema"] == "af-component-candidate-withdrawn/1"
    assert doc["actor_type"] == "lead"
    assert doc["candidate_sha256"] == first.candidate_sha256
    assert doc["iteration_receipt_sha256"] == sha256_file(first.path)
    assert doc["boards"][0]["sha256"] == sha256_file(repo / "board.png")
    assert first.path.is_file() and Path(first.staging_root).is_dir()   # nothing deleted
    second = _run(repo, component_plan, source_import, "i001", "r1b",
                  parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    sdoc = json.loads(second.path.read_text("utf-8"))
    assert [a["withdrawal_sha256"] for a in sdoc["withdrawn_attempts"]] == \
        [sha256_file(withdrawal)]
    assert sdoc["withdrawn_attempts"][0]["candidate_sha256"] == first.candidate_sha256
    marker = json.loads((repo / "defect-i001.json.consumed.json").read_text("utf-8"))
    assert marker["candidate_id"] == second.candidate_id
    assert [a["candidate_sha256"] for a in marker["withdrawn_attempts"]] == \
        [first.candidate_sha256]
    with pytest.raises(IterationError, match="consumed|reused"):
        _run(repo, component_plan, source_import, "i001", "r1c",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)


def test_a_candidate_gary_was_asked_about_cannot_be_withdrawn(
        component_plan, source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    first = _run(repo, component_plan, source_import, "i001", "r1",
                 parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    request_dir = repo / "chronicle" / "lord-z" / "visual-evidence" / "vr-x"
    request_dir.mkdir(parents=True)
    (request_dir / "request.json").write_text(json.dumps({
        "schema": "af-component-visual-request/1",
        "candidate_sha256": first.candidate_sha256}), encoding="utf-8")
    with pytest.raises(IterationError, match="asked|request"):
        _withdraw(repo, first)
    assert not first.path.with_name("iteration-receipt.withdrawn.json").exists()


def test_a_withdrawal_needs_a_reason_measurements_and_the_boards_seen(
        component_plan, source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    first = _run(repo, component_plan, source_import, "i001", "r1",
                 parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    with pytest.raises(IterationError, match="reason"):
        _withdraw(repo, first, reason="  ")
    with pytest.raises(IterationError, match="measure"):
        _withdraw(repo, first, measured={})
    with pytest.raises(IterationError, match="board"):
        _withdraw(repo, first, boards=[])
    with pytest.raises(IterationError, match="board"):
        _withdraw(repo, first, boards=[repo / "missing.png"])
    _withdraw(repo, first)
    with pytest.raises(IterationError, match="already"):
        _withdraw(repo, first)


def test_a_marker_written_before_markers_named_the_candidate_still_frees(
        component_plan, source_import, repo):
    """The first i002 marker was written by the older code: defect_id,
    receipt and candidate_id only. The candidate digest the withdrawal
    must match is the consuming RECEIPT's, rehashed; the marker's copy,
    when present, must agree."""
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    first = _run(repo, component_plan, source_import, "i001", "r1",
                 parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    marker = repo / "defect-i001.json.consumed.json"
    doc = json.loads(marker.read_text("utf-8"))
    del doc["candidate_sha256"]
    del doc["withdrawn_attempts"]
    marker.write_text(json.dumps(doc), encoding="utf-8")
    _withdraw(repo, first)
    second = _run(repo, component_plan, source_import, "i001", "r1b",
                  parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    sdoc = json.loads(second.path.read_text("utf-8"))
    assert sdoc["withdrawn_attempts"][0]["candidate_sha256"] == first.candidate_sha256
    doc = json.loads(marker.read_text("utf-8"))
    doc["candidate_sha256"] = "0" * 64                    # a marker that disagrees
    marker.write_text(json.dumps(doc), encoding="utf-8")
    _withdraw(repo, second)
    with pytest.raises(IterationError, match="consumed"):
        _run(repo, component_plan, source_import, "i001", "r1c",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)


def test_a_withdrawal_of_the_wrong_receipt_does_not_free_the_packet(
        component_plan, source_import, repo):
    """The marker names the consuming receipt; only THAT receipt's
    withdrawal frees the packet, and only while it still rehashes."""
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    first = _run(repo, component_plan, source_import, "i001", "r1",
                 parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)
    forged = first.path.with_name("iteration-receipt.withdrawn.json")
    forged.write_text(json.dumps({"schema": "af-component-candidate-withdrawn/1",
                                  "candidate_sha256": "0" * 64,
                                  "iteration_receipt_sha256": "0" * 64}),
                      encoding="utf-8")
    with pytest.raises(IterationError, match="consumed|withdraw"):
        _run(repo, component_plan, source_import, "i001", "r1b",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)


def test_a_changed_plan_between_iterations_refuses(component_plan, source_import, repo):
    parent, packet, git = _prepare_correction(repo, component_plan, source_import)
    doc = json.loads(component_plan.read_text("utf-8"))
    doc["owned_surfaces"] = doc["owned_surfaces"] + ["fluff"]
    component_plan.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IterationError, match="plan"):
        _run(repo, component_plan, source_import, "i001", "r1",
             parent_receipt=parent.path, defect=repo / "defect-i001.json", git=git)


def test_load_receipt_rehashes_the_staging_members(component_plan, source_import, repo):
    receipt = _run(repo, component_plan, source_import, "i000", "r0")
    loaded = load_receipt(receipt.path, repo_root=repo)
    assert loaded.candidate_sha256 == receipt.candidate_sha256
    (Path(loaded.staging_root) / "candidate.blend").write_bytes(b"X")
    with pytest.raises(IterationError, match="rehash|sha256"):
        load_receipt(receipt.path, repo_root=repo, require_staging=True)
