"""Codex re-review of 3dc76f58: three narrow ENFORCEMENT defects of the two-state legacy baseline.

  1. AMBIGUITY blocks repair authorization (exactly one matching live repair base; zero or several refuse).
  2. The writer's PRIMARY candidate is bound BY ROLE (job["repair"]["primary_candidate"]): incidental evidence/receipt/reference hashes never satisfy it; undeclared geometry-producing inputs refuse; auxiliary sources
     are allowed only as the repair plan's role-bound live authority sources.
  3. The appearance target is resolved through the CANONICAL rank-one target contract (factory.chronicle.iteration.reference_target), never project.targets[0]; its path and sha256 are bound.

Same scaffold and fixtures as test_component_baseline_migration.py.  Registry empty."""
from __future__ import annotations

import json

import pytest

from factory.avatar import component_baseline as CBL_CB

from factory.avatar import carrier_baseline as CBL
from tests.unit.qa import test_component_baseline_migration as M
from tests.unit.qa.test_component_baseline_migration import (BASE, BYTES, CAND_BYTES, REPAIR, TARGET_BYTES, rjob, sh, sha, st, w, write, ready)  # noqa: F401  (fixtures)


# ------------------------------------------------------------------------------------------------ 1. ambiguity blocks repair authorization
def test_must_fail__two_live_repair_bases_for_one_candidate_and_writer_authorize_nothing(w):
    a = w.operation(name="rA", kind=REPAIR)
    w.operation(name="rB", kind=REPAIR, auth_over={"chain_evidence": []})            # same candidate bytes, same writer, a different authority manifest
    assert st(w)["state"] == "AMBIGUOUS"
    with pytest.raises(CBL.BaselineRefused, match="ambiguous"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=rjob(w, a))
    assert CBL.repair_bases(w.root, "relay") == []


def test_must_fail__zero_matching_repair_bases_authorize_nothing(w):
    op = w.operation(kind=REPAIR)
    w.project(lambda d: d["source_approval"].update({"source_ids": []}))             # the authority no longer holds: the repair base is not live
    with pytest.raises(CBL.BaselineRefused, match="0 live REPAIR_BASE_READY plans"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=rjob(w, op))


# ------------------------------------------------------------------------------------------------ 2. the primary candidate is bound by role
def test_the_repair_job_contract_accepts_the_primary_candidate_and_plan_bound_auxiliary_sources(w):
    op = w.operation(kind=REPAIR, plan_over={"auxiliary_sources": [{"role": "hand_source", "source_id": "meshy_hand_raw_v1"}]})
    aux = {"role": "hand_source", "path": "builds/_work/comp/meshy_hand_raw_v1.glb", "sha256": sh(BYTES["meshy_hand_raw_v1"])}
    job = rjob(w, op)
    job["repair"]["auxiliary"] = [aux]
    job["construction_source"] = {"path": aux["path"], "sha256": aux["sha256"]}
    assert CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)["authority"] == "REPAIR_BASE_READY"


def test_must_fail__the_candidate_hash_present_only_as_evidence_does_not_satisfy_the_candidate_check(w):
    op = w.operation(kind=REPAIR)
    for job in ({"evidence": {"sha256": op["csha"]}, "receipt": {"candidate_sha256": op["csha"]}},                      # hash present, no repair block
                {"repair": {"auxiliary": []}, "evidence": {"sha256": op["csha"]}},                                        # block without a primary candidate
                {"repair": {"primary_candidate": {"path": "docs/x.json", "sha256": op["csha"]}}, "evidence": {"sha256": op["csha"]}}):   # primary names a file that does not exist
        with pytest.raises(CBL.BaselineRefused):
            CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)
    other = write(w.root, f"{BASE}/other.glb", b"another construction source")
    job = rjob(w, op)
    job["repair"]["primary_candidate"] = {"path": other.relative_to(w.root).as_posix(), "sha256": sha(other)}           # ANOTHER construction source selected as the primary
    with pytest.raises(CBL.BaselineRefused, match="0 live REPAIR_BASE_READY plans"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)


def test_must_fail__a_declared_hash_that_is_not_the_files_bytes_is_refused(w):
    op = w.operation(kind=REPAIR)
    with pytest.raises(CBL.BaselineRefused, match="declares primary candidate sha256"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=rjob(w, {**op, "csha": "a" * 64}))


def test_must_fail__a_copy_of_the_candidate_bytes_is_not_the_file_the_repair_base_verified(w):
    op = w.operation(kind=REPAIR)
    copy = write(w.root, f"{BASE}/copy.glb", CAND_BYTES)
    job = rjob(w, op)
    job["repair"]["primary_candidate"] = {"path": copy.relative_to(w.root).as_posix(), "sha256": op["csha"]}
    with pytest.raises(CBL.BaselineRefused, match="not the file the repair base was verified on"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)


@pytest.mark.parametrize("extra", [{"construction_source": {"path": "builds/_work/comp/meshy_hand_raw_v1.glb", "sha256": "0" * 64}}, {"inputs": ["builds/_work/other.blend"]},
                                    {"parent": "builds/_work/older/candidate.glb"}, {"nested": {"deep": [{"path": "builds/_work/x/extra.fbx"}]}}])
def test_must_fail__an_undeclared_geometry_producing_input_is_refused(w, extra):
    op = w.operation(kind=REPAIR)
    job = rjob(w, op)
    job.update(extra)
    with pytest.raises(CBL.BaselineRefused, match="undeclared geometry-producing input"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)


def test_must_fail__an_auxiliary_source_the_plan_did_not_role_bind_is_refused(w):
    op = w.operation(kind=REPAIR)                                                      # the plan declares no auxiliary sources
    job = rjob(w, op)
    job["repair"]["auxiliary"] = [{"role": "hand_source", "path": "builds/_work/comp/meshy_hand_raw_v1.glb", "sha256": sh(BYTES["meshy_hand_raw_v1"])}]
    with pytest.raises(CBL.BaselineRefused, match="no role binding in the repair plan"):
        CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)


def test_must_fail__a_repair_plan_auxiliary_that_is_not_a_live_authority_source_is_not_a_repair_base(w):
    w.operation(kind=REPAIR, plan_over={"auxiliary_sources": [{"role": "r", "source_id": "invented"}]})
    s = st(w)
    assert s["state"] != "REPAIR_BASE_READY" and "auxiliary_sources" in s["reason"]


def test_non_geometry_receipts_and_images_in_a_repair_job_are_not_geometry_inputs(w):
    op = w.operation(kind=REPAIR)
    job = rjob(w, op, receipt={"path": "docs/receipt.json", "sha256": op["csha"]}, reference={"path": "assets/ref.png"})
    assert CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=job)["authority"] == "REPAIR_BASE_READY"


# ------------------------------------------------------------------------------------------------ 3. the canonical rank-one target contract
def test_the_target_is_resolved_through_the_contract_not_by_list_position(w):
    w.project(lambda d: d.update({"targets": ["decoy_target", "final_target"]}))      # reordered: the decoy is targets[0]
    op = w.operation()
    assert st(w)["state"] == "VERIFIED_PENDING_VISUAL", st(w).get("reason")
    assert op["info"]["reference_contract_path"] == "contracts/reference/relay-final-target.json" and len(op["info"]["reference_contract_sha256"]) == 64
    assert op["info"]["appearance_target_sha256"] == sh(TARGET_BYTES)


@pytest.mark.parametrize("how,why", [("manifest_names_the_decoy", "contract's rank-1 target"), ("contract_rank1_changed", "contract's rank-1 target"), ("two_rank_ones", "no single rank-1"),
                                      ("no_contract", "no rank-1 reference target contract"), ("foreign_lineage", "reference contract is for lineage"), ("target_bytes_changed", "cannot be resolved"),
                                      ("target_not_in_project_targets", "not a target of the project package")])
def test_must_fail__a_reordered_changed_ambiguous_or_foreign_rank_one_contract_refuses(w, how, why):
    w.project(lambda d: d.update({"targets": ["decoy_target", "final_target"]}))
    kw = {}
    if how == "manifest_names_the_decoy":
        kw["auth_over"] = {"appearance_target": "decoy_target"}
    w.operation(**kw)
    if how == "contract_rank1_changed":
        w.contract(hierarchy=[{"rank": 1, "sha256": sh(b"decoy target")}, {"rank": 2, "sha256": sh(TARGET_BYTES)}])
    elif how == "two_rank_ones":
        w.contract(hierarchy=[{"rank": 1, "sha256": sh(TARGET_BYTES)}, {"rank": 1, "sha256": sh(b"decoy target")}])
    elif how == "no_contract":
        (w.root / "contracts/reference/relay-final-target.json").unlink()
    elif how == "foreign_lineage":
        w.contract(lineage_id="relay-v9")
    elif how == "target_bytes_changed":
        (w.root / "assets/reference/relay/final.png").write_bytes(b"changed target bytes")
    elif how == "target_not_in_project_targets":
        w.project(lambda d: d.update({"targets": ["decoy_target"]}))
    s = st(w)
    assert s["state"] in ("STALE", "UNVERIFIED_OPERATION") and (why in s["reason"] or how == "target_bytes_changed"), (how, s)


def test_must_fail__a_changed_contract_voids_a_verdict_bound_to_the_old_contract_hash(w):
    ready(w)
    assert st(w)["state"] == "BASELINE_READY"
    w.contract(designated_by="someone else")                                          # same rank-1 target, different contract bytes
    s = st(w)
    assert s["state"] == "STALE" and ("different bindings" in s["reason"] or "reference_contract_sha256" in s["reason"]), s


def test_a_refused_or_known_candidate_source_is_neither_required_nor_admissible(w):
    project = json.loads((w.root / "avatar-projects/relay/PROJECT.json").read_text("utf-8"))
    dead = sh(BYTES["meshy_hand_raw_v1"])
    project["candidates"] = {"all_known": [], "refused": [{"sha256": dead, "what": "refused by Gary"}]}
    assert "meshy_hand_raw_v1" not in CBL_CB.required_source_ids(project) and "meshy_figure_raw_v1" in CBL_CB.required_source_ids(project)
