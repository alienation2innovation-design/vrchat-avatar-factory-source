"""Host orchestration for the evaluated z25 refinement run."""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib

import pytest

from factory.motion import pinchfeasibility as pinch
from tools.af import z25_evaluated_feasibility as z25

_REPO = pathlib.Path(__file__).resolve().parents[3]
_MANIFEST = (_REPO / "docs" / "r14" / "evidence"
             / "z25-evaluated-refinement" / "manifest.json")

CONTROL_FIXTURE = (pathlib.Path(__file__).resolve().parents[2] /
                   "fixtures" / "motion" /
                   "zyvrax-thumb-pinch-feasibility-1.json")


def _documents():
    control = pinch.synthetic_control("positive", "Left")
    positions = control["frames"][0]["positions_mm"]
    probe = {
        "schema": "af-posed-hand/1", "read_only": True,
        "subject": {"candidate_sha256": "a" * 64},
        "sides": {},
    }
    pads = {
        "schema": "af-pad-coordinates/1",
        "subject": {"candidate_sha256": "a" * 64},
        "sides": {},
    }
    geometry = {
        "schema": "af-thumb-pinch-geometry/1",
        "provenance": {"source_blend_sha256": "a" * 64},
        "sides": {},
    }
    for side in z25.SIDES:
        ids = list(control["vertex_ids"])
        probe["sides"][side] = {
            "vertex_ids": ids,
            "vertex_region": ["thumb", "thumb", "thumb",
                              "index", "index", "index"],
            "faces": [[0, 1, 2], [3, 4, 5]],
            "faces_index_into": "the per-side vertex_ids order",
            "frames": [{
                "frac": frac,
                "co_palm_mm": [
                    {"F": positions[i][0], "S": positions[i][1],
                     "N": positions[i][2]} for i in ids],
            } for frac in (0.0, 1.0)],
        }
        pads["sides"][side] = {"digits": {
            "thumb": {"vertex_ids": [101, 102, 103]},
            "index": {"vertex_ids": [201, 202, 203]},
        }}
        geometry["sides"][side] = {"rest_chain_palm_mm": {
            "Thumb": [{
                "head_palm": {"F": -10.0, "S": 0.0, "N": 0.0},
                "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
                "length_mm": 20.0,
            }],
            "Index": [{
                "head_palm": {"F": -10.0, "S": 0.0, "N": 0.0},
                "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
                "length_mm": 20.0,
            }],
        }}
    return probe, pads, geometry


def test_plan_is_bilateral_bounded_and_requests_only_control_anchors_here():
    probe, pads, geometry = _documents()

    plan = z25.make_refinement_plan(
        probe, pads, geometry, probe_sha256="b" * 64,
        pads_sha256="c" * 64, geometry_sha256="d" * 64)

    assert plan["sides"] == {"Left": [0.0, 1.0],
                             "Right": [0.0, 1.0]}
    assert plan["details"]["Left"]["adaptive"]["fractions"] == []
    assert "IndexDistal" in plan["details"]["Right"]["anchors"]["reason"]
    assert plan["bilateral_derivation"] == "INDEPENDENT"
    assert plan["continuous_swept_proof"] is False


def test_plan_does_not_derive_right_measurements_from_left():
    probe, pads, geometry = _documents()
    right = copy.deepcopy(probe["sides"]["Right"])
    for frame in right["frames"]:
        for coord in frame["co_palm_mm"][3:]:
            coord["F"] += 100.0
    probe["sides"]["Right"] = right

    plan = z25.make_refinement_plan(
        probe, pads, geometry, probe_sha256="b" * 64,
        pads_sha256="c" * 64, geometry_sha256="d" * 64)

    left_gap = plan["details"]["Left"]["coarse_samples"][0]["pad_gap_mm"]
    right_gap = plan["details"]["Right"]["coarse_samples"][0]["pad_gap_mm"]
    assert right_gap > left_gap + 90.0
    assert plan["details"]["Left"]["coarse_samples"] is not plan[
        "details"]["Right"]["coarse_samples"]


def test_reanalysis_summary_is_small_bilateral_and_hash_bound():
    probe, pads, geometry = _documents()
    plan = z25.make_refinement_plan(
        probe, pads, geometry, probe_sha256="b" * 64,
        pads_sha256="c" * 64, geometry_sha256="d" * 64)

    summary = z25.summarise_refinement_reanalysis(
        plan, executed_plan={}, executed_plan_sha256="e" * 64)

    assert summary["schema"] == z25.REANALYSIS_SCHEMA
    assert len(summary["current_plan_canonical_sha256"]) == 64
    assert summary["executed_plan_sha256"] == "e" * 64
    assert summary["current_plan_matches_executed"] is False
    assert summary["sides"]["Left"] == {
        "coarse_sample_count": 2,
        "frames_with_collision_stop": 0,
        "unique_non_rest_intersection_pairs": 0,
        "endpoint_non_rest_intersection_pairs": 0,
        "candidate_interval_count": 0,
        "truncated_by_cap": False,
        "selected_fractions": [],
        "selected_reasons": {},
    }
    assert summary["bilateral_derivation"] == "INDEPENDENT"


def test_plan_refuses_geometry_bound_to_a_different_candidate():
    probe, pads, geometry = _documents()
    geometry["provenance"]["source_blend_sha256"] = "e" * 64

    with pytest.raises(ValueError, match="geometry candidate"):
        z25.make_refinement_plan(
            probe, pads, geometry, probe_sha256="b" * 64,
            pads_sha256="c" * 64, geometry_sha256="d" * 64)


def test_plan_writer_refuses_to_overwrite(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        z25.write_new(path, {"schema": z25.PLAN_SCHEMA})
    assert path.read_text(encoding="utf-8") == "keep"


def test_manifest_loader_hashes_inputs_and_preserves_supersession(
        tmp_path, monkeypatch):
    document_paths = {}
    for name in (
            "coarse", "refined", "pads", "geometry", "thresholds",
            "controls", "plan", "batch", "candidate_config", "old_pool",
            "search_evidence", "classification_evidence",
            "feasibility_evidence"):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({"name": name}), encoding="utf-8")
        document_paths[name] = path.name
    file_paths = {}
    for name, payload in (
            ("candidate", b"candidate"),
            ("probe_script", b"probe"),
            ("parent_attestation", b'{"half":"parent"}'),
            ("child_attestation", b'{"half":"child"}')):
        path = tmp_path / f"{name}.dat"
        path.write_bytes(payload)
        file_paths[name] = path.name
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({
        "schema": z25.MANIFEST_SCHEMA,
        "documents": document_paths,
        "files": file_paths,
        "superseded": [{"sha256": "f" * 64, "why": "test"}],
    }), encoding="utf-8")
    captured = {}

    def fake_make(documents, digests, transaction, records,
                  source_paths=None, superseded=None):
        captured.update({
            "documents": documents, "digests": digests,
            "records": records, "source_paths": source_paths,
            "superseded": superseded,
        })
        return {"schema": z25.EVIDENCE_SCHEMA, "status": "PARTIAL"}

    monkeypatch.setattr(z25, "make_evidence", fake_make)

    result = z25.make_evidence_from_manifest(manifest_path)

    assert result["status"] == "PARTIAL"
    assert captured["documents"]["coarse"] == {"name": "coarse"}
    assert captured["digests"]["candidate"] == hashlib.sha256(
        b"candidate").hexdigest()
    assert captured["records"] == {
        "parent": {"half": "parent"}, "child": {"half": "child"}}
    assert captured["superseded"] == [{"sha256": "f" * 64,
                                        "why": "test"}]
    assert pathlib.Path(captured["source_paths"]["coarse"]).is_absolute()


def test_uniform_trajectory_view_excludes_adaptive_collision_samples():
    coarse = pinch.synthetic_control("positive", "Left")
    coarse["frames"][-1]["controls"] = {
        "index_distal_tail_palm_mm": {"F": 3.0, "S": -5.0, "N": 2.0}}
    merged = copy.deepcopy(coarse)
    adaptive = copy.deepcopy(coarse["frames"][0])
    adaptive["frac"] = 0.25
    merged["frames"] = [coarse["frames"][0], adaptive,
                        coarse["frames"][1]]

    trajectory = z25.uniform_trajectory_subject(merged, coarse)

    assert [row["frac"] for row in trajectory["frames"]] == [0.0, 1.0]
    assert trajectory["frames"][-1]["controls"][
        "index_distal_tail_palm_mm"]["S"] == -5.0


def test_uniform_trajectory_refuses_non_finite_fraction():
    coarse = pinch.synthetic_control("positive", "Left")
    coarse["frames"][1]["frac"] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        z25.uniform_trajectory_subject(copy.deepcopy(coarse), coarse)


def test_collision_summary_keeps_pair_identities_and_blind_spot():
    pair = ((1, 2, 3), (4, 5, 6))
    result = {
        "status": pinch.PASS,
        "forbidden_intersections": 0,
        "unmeasured_intersections": 0,
        "frames": [{
            "frac": 0.5, "status": pinch.PASS,
            "candidate_pairs": 12, "tested_nonadjacent_pairs": 10,
            "shared_vertex_pairs_excluded": 2,
            "forbidden_intersections": 0,
            "attachment_intersections": 1,
            "unmeasured_intersections": 0,
            "by_classification": {"ATTACHMENT_SEAM": 1},
            "coplanar_blind_spot": True,
            "intersections": [{
                "pair_key": pair, "classification": "ATTACHMENT_SEAM",
                "surface_regions": [["thumb_body"], ["palm"]],
                "attachment_digit": "thumb",
                "attachment_fraction_range": [0.1, 0.2],
                "intersection_above_fraction": False,
                "intersection_segment_mm": 0.125,
            }],
        }],
        "pair_deltas": [{
            "introduced_count": 0, "resolved_count": 0,
            "persistent_count": 1, "introduced_pair_keys": [],
            "resolved_pair_keys": [], "persistent_pair_keys": [pair],
        }],
    }

    summary = z25.compact_collision(result)

    assert "intersections" not in summary["frames"][0]
    assert summary["frames"][0]["coplanar_blind_spot"] is True
    assert summary["pair_catalog"][0]["pair_key"] == pair
    assert summary["pair_catalog"][0]["surface_regions"] == [
        ["thumb_body"], ["palm"]]
    # No collar was authored for this synthetic frame, so the below-cut
    # crossing must NOT read as allowed. The compact form fails closed.
    assert summary["pair_catalog"][0]["occurrences"] == [{
        "frame_index": 0,
        "classification": "ATTACHMENT_SEAM",
        "intersection_above_fraction": False,
        "intersection_segment_mm": 0.125,
        "collar_verdict": pinch.FORBIDDEN_OUTSIDE_COLLAR,
        "in_rest_whitelist": False,
    }]
    assert summary["pair_deltas"][0] == {
        "introduced_count": 0, "resolved_count": 0,
        "persistent_count": 1}
    assert summary["identity_encoding"]["lossless_pair_occurrences"] is True
    assert summary["rest_whitelist_is_diagnostic_only"] is True


def test_collision_summary_records_the_collar_verdict_that_decided_it():
    """The verdict travels per OCCURRENCE. Summarising it would repeat
    the defect the aggregate counts already caused once."""
    faces = [[index, index + 1, index + 2] for index in range(1, 5)]
    regions = {1: "palm", 2: "palm", 3: "palm", 4: "palm",
               5: "thumb_body", 6: "thumb_body"}
    fractions = {5: 0.05, 6: 0.10}
    seam = {
        "pair_key": pinch.stable_pair_key(faces[0], faces[2]),
        "classification": "ATTACHMENT_SEAM",
        "surface_regions": [["palm"], ["palm", "thumb_body"]],
        "attachment_digit": "thumb",
        "attachment_fraction_range": [0.05, 0.10],
        "intersection_above_fraction": False,
        "intersection_segment_mm": 0.5,
    }
    rest = {"frac": 0.0, "intersections": [seam], "status": pinch.PASS}
    allowance = pinch.build_collar_allowance(rest, faces, regions, fractions)
    posed = copy.deepcopy(rest)
    posed["frac"] = 1.0

    summary = z25.compact_collision({
        "status": pinch.PASS,
        "rest_frame_index": 0,
        "allowance_document": allowance,
        "frames": [rest, posed],
        "pair_deltas": [],
    })

    occurrences = summary["pair_catalog"][0]["occurrences"]
    assert [row["collar_verdict"] for row in occurrences] == [
        pinch.ALLOWED_SEAM, pinch.ALLOWED_SEAM]
    assert [row["in_rest_whitelist"] for row in occurrences] == [True, True]


def test_limit_classification_is_complete_and_search_only():
    side_records = {
        side: {
            "endpoint_pad_vertex_gap_mm": 4.0,
            "pinch": {"status": pinch.PASS},
            "collision": {"status": pinch.PASS},
            "opposition": {"conditions": {
                name: {"verdict": pinch.PASS}
                for name in ("across_palm_progress", "volar_excursion",
                             "target_approach", "bilateral_handedness",
                             "executable_trajectory")
            }},
            "pose_control_error_mm": 0.001,
        } for side in z25.SIDES
    }
    candidate = {
        side: {"cmc_deg": 59.0 if side == "Left" else -59.0,
               "mcp_deg": 40.0, "ip_deg": 80.0}
        for side in z25.SIDES
    }
    old_pool = {"sides": {
        "Left": {"endpoint_surface_gap_mm": {"min": 14.2,
                                                "under_5mm": 0}},
        "Right": {"endpoint_surface_gap_mm": {"min": 15.2,
                                                 "under_5mm": 0}},
    }}

    result = z25.classify_limits(side_records, candidate, old_pool)

    assert len(result["limits"]) == 10
    assert {row["id"] for row in result["limits"]} == set(
        z25.LIMIT_IDS)
    assert [row["id"] for row in result["limits"]
            if row["verdict"] == "BINDING"] == [
                "FIXTURE_SOLVER_SEARCH_SPACE_LIMIT"]
    assert result["minimum_change"]["classification"] == "A"
    assert result["sampled_geometry_feasible"] is True
    assert result["current_geometry_feasible"] == "UNRESOLVED_CONTINUOUS"
    assert result["minimum_change"]["terminal_for_full_validity"] is False


def test_limit_classification_cannot_call_a_when_executable_trajectory_stops():
    side_records = {
        side: {
            "endpoint_pad_vertex_gap_mm": 4.0,
            "pinch": {"status": pinch.PASS},
            "collision": {"status": pinch.PASS},
            "opposition": {"conditions": {
                name: {"verdict": (pinch.STOP
                                    if name == "executable_trajectory"
                                    else pinch.PASS)}
                for name in ("across_palm_progress", "volar_excursion",
                             "target_approach", "bilateral_handedness",
                             "executable_trajectory")
            }},
        } for side in z25.SIDES
    }
    candidate = {
        side: {"cmc_deg": 59.0 if side == "Left" else -59.0,
               "mcp_deg": 40.0, "ip_deg": 80.0}
        for side in z25.SIDES
    }
    old_pool = {"sides": {
        "Left": {"endpoint_surface_gap_mm": {"min": 14.2,
                                                "under_5mm": 0}},
        "Right": {"endpoint_surface_gap_mm": {"min": 15.2,
                                                 "under_5mm": 0}},
    }}

    result = z25.classify_limits(side_records, candidate, old_pool)

    assert result["real_pad_gap_reachable"] is True
    assert result["sampled_geometry_feasible"] is None
    assert result["minimum_change"]["classification"] == "UNRESOLVED"
    assert "executable_trajectory" in result["unresolved_conditions"]


@pytest.mark.parametrize("directional_verdict", [pinch.STOP, None])
def test_limit_classification_preserves_unknown_directional_reach(
        directional_verdict):
    side_records = {
        side: {
            "endpoint_pad_vertex_gap_mm": 4.0,
            "pinch": {"status": pinch.PASS},
            "collision": {"status": pinch.PASS},
            "opposition": {"conditions": {
                name: {"verdict": (directional_verdict
                                    if name == "across_palm_progress"
                                    else pinch.PASS)}
                for name in ("across_palm_progress", "volar_excursion",
                             "target_approach", "bilateral_handedness",
                             "executable_trajectory")
            }},
        } for side in z25.SIDES
    }
    candidate = {
        side: {"cmc_deg": 59.0 if side == "Left" else -59.0,
               "mcp_deg": 40.0, "ip_deg": 80.0}
        for side in z25.SIDES
    }
    old_pool = {"sides": {
        "Left": {"endpoint_surface_gap_mm": {"min": 14.2,
                                                "under_5mm": 0}},
        "Right": {"endpoint_surface_gap_mm": {"min": 15.2,
                                                 "under_5mm": 0}},
    }}

    result = z25.classify_limits(side_records, candidate, old_pool)

    assert result["real_pad_gap_reachable"] is True
    assert result["sampled_signed_reach_feasible"] is None
    assert result["minimum_change"]["A_solver_search_only"] == "UNRESOLVED"
    assert result["limits"][0]["verdict"] == "UNRESOLVED"
    assert result["limits"][-1]["verdict"] == "SUSPECT"


def _digest(name):
    return hashlib.sha256(name.encode("ascii")).hexdigest()


def _final_documents():
    candidate = "a" * 64
    probe = {
        "schema": "af-posed-hand/1", "read_only": True,
        "subject": {"candidate_sha256": candidate}, "sides": {},
    }
    refined = {
        "schema": "af-posed-hand/2", "read_only": True,
        "subject": {"candidate_sha256": candidate},
        "config": {"config_sha256": _digest("batch"),
                   "config_mode": "batch"},
        "probe": {"probe_sha256": _digest("probe-script")},
        "bilateral_independence": True, "sides": {},
    }
    pads = {
        "schema": "af-pad-coordinates/1",
        "subject": {"candidate_sha256": candidate}, "sides": {},
    }
    geometry = {
        "schema": "af-thumb-pinch-geometry/1",
        "provenance": {"source_blend_sha256": candidate}, "sides": {},
    }
    config = {}
    plan = {
        "schema": z25.PLAN_SCHEMA,
        "source": {"coarse_probe_sha256": _digest("coarse"),
                   "pads_sha256": _digest("pads"),
                   "geometry_sha256": _digest("geometry")},
        "sides": {}, "details": {},
    }
    pose = {
        "cmc_axis_palm": [0.0, 0.0, 1.0], "cmc_deg": 50.0,
        "mcp_axis_palm": [0.0, 1.0, 0.0], "mcp_deg": 40.0,
        "ip_axis_palm": [0.0, 1.0, 0.0], "ip_deg": 70.0,
    }
    for side, sign in (("Left", 1.0), ("Right", -1.0)):
        start = {
            101: (0.0, 10.0 * sign, 0.0),
            102: (0.0, 11.0 * sign, 0.0),
            103: (0.0, 10.0 * sign, 1.0),
            201: (2.0, -1.0 * sign, 3.0),
            202: (2.0, 0.0, 3.0),
            203: (2.0, -1.0 * sign, 4.0),
        }
        end = {
            101: (0.0, 1.0 * sign, 3.0),
            102: (0.0, 2.0 * sign, 3.0),
            103: (0.0, 1.0 * sign, 4.0),
            201: start[201], 202: start[202], 203: start[203],
        }

        def at(fraction):
            return {vertex: tuple(
                start[vertex][axis] + fraction *
                (end[vertex][axis] - start[vertex][axis])
                for axis in range(3)) for vertex in start}

        ids = list(start)
        base = {
            "vertex_ids": ids,
            "vertex_region": ["thumb", "thumb", "thumb",
                              "index", "index", "index"],
            "faces": [[0, 1, 2], [3, 4, 5]],
            "faces_index_into": "the per-side vertex_ids order",
        }

        def encoded(fraction, controls=False):
            row = {"frac": fraction, "co_palm_mm": [
                {"F": at(fraction)[vertex][0],
                 "S": at(fraction)[vertex][1],
                 "N": at(fraction)[vertex][2]} for vertex in ids]}
            if controls:
                row.update({
                    "thumb_distal_tail_palm_mm": {
                        "F": 0.0, "S": 1.0 * sign, "N": 3.0},
                    "index_distal_tail_palm_mm": {
                        "F": 2.0, "S": -1.0 * sign, "N": 3.0},
                })
            return row

        probe["sides"][side] = {
            **copy.deepcopy(base),
            "frames": [encoded(fraction)
                       for fraction in (0.0, 0.5, 1.0)],
        }
        fractions = [0.0, 0.25, 1.0]
        refined["sides"][side] = {
            **copy.deepcopy(base),
            "candidates": [{
                "id": f"{side.lower()}-current", "pose": copy.deepcopy(pose),
                "pose_sha256": _digest(f"{side}-pose"),
                "fractions": fractions,
                "frames": [encoded(fraction, controls=True)
                           for fraction in fractions],
            }],
        }
        pads["sides"][side] = {"digits": {
            "thumb": {"vertex_ids": [101, 102, 103]},
            "index": {"vertex_ids": [201, 202, 203]},
        }}
        chain = {
            digit: [{"head_palm": {"F": -10.0, "S": 0.0, "N": 0.0},
                     "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
                     "length_mm": 20.0}]
            for digit in ("Thumb", "Index")
        }
        geometry["sides"][side] = {
            "rest_chain_palm_mm": chain, "palm_length_mm": 100.0}
        config[side] = {
            **copy.deepcopy(pose), "predicted_thumb_distal_tail_palm_mm": {
                "F": 0.0, "S": 1.0 * sign, "N": 3.0},
        }
        plan["sides"][side] = fractions
        plan["details"][side] = {"requested_fractions": fractions}

    thresholds = {
        "schema": "af-o4-thresholds/1", "version": "test",
        "raw_mm": {"across_palm_progress_mm": 1.0,
                   "volar_excursion_mm": 1.0,
                   "target_progress_mm": 1.0,
                   "step_ratio_max": 2.0},
        "gate_eligible": False,
    }
    batch = {
        "schema": "af-posed-hand-batch/1",
        "provenance": {"source_config_sha256": _digest("candidate-config")},
        "refinement": copy.deepcopy(plan),
        "sides": {side: {"candidates": [{
            "id": f"{side.lower()}-current",
            "pose": copy.deepcopy(pose), "fractions": plan["sides"][side],
        }]} for side in z25.SIDES},
    }
    controls = json.loads(CONTROL_FIXTURE.read_text(encoding="utf-8"))
    return {
        "coarse": probe, "refined": refined, "pads": pads,
        "geometry": geometry, "thresholds": thresholds,
        "controls": controls, "plan": plan, "batch": batch,
        "candidate_config": config,
        "old_pool": {"schema": "af-pool-rescore-real-pads/1", "sides": {
            "Left": {"endpoint_surface_gap_mm": {
                "min": 14.2, "under_5mm": 0}},
            "Right": {"endpoint_surface_gap_mm": {
                "min": 15.2, "under_5mm": 0}},
        }},
        "search_evidence": {"schema": "af-z25-valid-pinch/1"},
        "classification_evidence": {
            "schema": "af-z25-classification/1",
            "root_cause": {"defect_1": "test", "defect_2": "test"}},
        "feasibility_evidence": {
            "schema": "af-z25-feasibility/1",
            "established": {"pipeline_cross_check": {
                "agreement_mm": 0.01}}},
    }


def _final_evidence_inputs(documents):
    digests = {name: _digest(name) for name in documents}
    digests.update({
        "candidate": "a" * 64, "coarse": _digest("coarse"),
        "pads": _digest("pads"), "geometry": _digest("geometry"),
        "batch": _digest("batch"),
        "candidate_config": _digest("candidate-config"),
        "probe_script": _digest("probe-script"),
        "parent_attestation": _digest("parent"),
        "child_attestation": _digest("child"),
    })
    transaction = {
        "transaction_attestation": "PASS", "stage_outcome": "PASS",
        "source_sha256": "a" * 64, "run_id": "test-run",
        "lease_held_across_subprocess": True,
    }
    return digests, transaction


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"),
                                        -float("inf"), 0.0, -1.0])
def test_final_evidence_refuses_invalid_pose_agreement(bad_value):
    documents = _final_documents()
    documents["feasibility_evidence"]["established"][
        "pipeline_cross_check"]["agreement_mm"] = bad_value
    digests, transaction = _final_evidence_inputs(documents)

    with pytest.raises(ValueError, match="finite and positive"):
        z25.make_evidence(
            documents, digests, transaction,
            {"parent": {"half": "parent"}, "child": {"half": "child"}})


def test_final_evidence_refuses_non_finite_pose_control():
    documents = _final_documents()
    documents["candidate_config"]["Left"][
        "predicted_thumb_distal_tail_palm_mm"]["F"] = float("nan")
    digests, transaction = _final_evidence_inputs(documents)

    with pytest.raises(ValueError, match="finite F, S and N"):
        z25.make_evidence(
            documents, digests, transaction,
            {"parent": {"half": "parent"}, "child": {"half": "child"}})


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"),
                                        -float("inf"), 0.0, -1.0])
def test_identity_palm_frame_requires_finite_positive_length(bad_value):
    with pytest.raises(ValueError, match="palm_length_mm must be finite and positive"):
        z25._identity_palm_frame({"palm_length_mm": bad_value})


def test_final_evidence_binds_uniform_o4_and_all_refinement_collisions():
    documents = _final_documents()
    digests, transaction = _final_evidence_inputs(documents)

    evidence = z25.make_evidence(
        documents, digests, transaction,
        {"parent": {"half": "parent"}, "child": {"half": "child"}})

    assert evidence["schema"] == z25.EVIDENCE_SCHEMA
    assert evidence["status"] == "PASS"
    assert evidence["current_geometry_feasible"] == "UNRESOLVED_CONTINUOUS"
    assert evidence["real_pad_gap_reachable"] is True
    assert evidence["sampled_geometry_feasible"] is True
    assert evidence["gate_eligible"] is False
    assert evidence["continuous_swept_proof"] is False
    assert evidence["sides"]["Left"]["sample_counts"] == {
        "coarse_uniform_o4": 3, "targeted_refinement": 3,
        "merged_unique_collision": 4}
    assert evidence["sides"]["Right"][
        "endpoint_pad_vertex_gap_mm"] < 5.0
    assert evidence["controls"]["positive"]["Left"]["status"] == pinch.PASS
    assert evidence["controls"]["planar"]["Right"]["status"] == pinch.FAIL
    assert [row["id"] for row in evidence["limits"]
            if row["verdict"] == "BINDING"] == [
                "FIXTURE_SOLVER_SEARCH_SPACE_LIMIT"]


# ---------------------------------------------------------------------
# RECORD IS NOT LIVE STATE -- a manifest that names a PATH, not a version
# ---------------------------------------------------------------------

@pytest.mark.record_not_live
def test_editing_a_shared_instrument_must_not_invalidate_finished_evidence():
    """NEGATIVE FIXTURE, found when the Lead applied z36's B4.

    `files.probe_script` names a live PATH, and the manifest hashed
    whatever that path held AT READ TIME. The chain check then compared
    the refined probe document's declared `probe_sha256` against it. So
    an AUTHORISED edit to a shared instrument -- Gary's additive vertex
    census -- retroactively broke four finished z25 documents with
    "refined probe script hash does not match source". The evidence had
    not changed and no run had been repeated; the instrument had been
    edited afterwards.

    A `pins` entry makes the manifest name the VERSION rather than the
    path. That is STRICTER: the refined document must match exactly
    that content, not "whatever is on disk today". The live digest is
    still measured, and the divergence is REPORTED, so nobody may read
    the evidence as reproducible from the current tree.
    """
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    pinned = manifest["pins"]["probe_script"]
    live = hashlib.sha256(
        (_REPO / "blender_scripts/qa/posed_hand_probe.py").read_bytes()
    ).hexdigest()

    # The pin is a MEASURED fact about the past, not a convenience: it
    # is what the finished document itself declares.
    refined = json.loads(pathlib.Path(
        manifest["documents"]["refined"]).read_text(encoding="utf-8"))
    assert refined["probe"]["probe_sha256"] == pinned

    evidence = z25.make_evidence_from_manifest(_MANIFEST)
    assert evidence["pins"]["pinned"]["probe_script"] == pinned
    assert evidence["pins"]["on_disk"]["probe_script"] == live

    if live != pinned:
        # The instrument has moved. The chain still verifies against
        # what produced it, AND the document says so out loud.
        assert evidence["pins"][
            "moved_since_this_evidence_was_produced"] == ["probe_script"]
        assert evidence["pins"][
            "reproducible_from_the_current_tree"] is False
    else:
        assert evidence["pins"][
            "moved_since_this_evidence_was_produced"] == []


def _portable_manifest():
    """The real manifest with every relative path made absolute.

    A forged copy has to live somewhere else, and the manifest resolves
    `documents.*` and `files.*` RELATIVE TO ITSELF -- so a naive copy
    into tmp_path fails on a missing sibling long before it reaches the
    check under test, and would have passed `pytest.raises(ValueError)`
    for entirely the wrong reason.
    """
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    base = _MANIFEST.parent
    for section in ("documents", "files"):
        for name, value in list(manifest.get(section, {}).items()):
            manifest[section][name] = (
                pathlib.Path(value) if pathlib.Path(value).is_absolute()
                else (base / value).resolve()).as_posix()
    return manifest


@pytest.mark.record_not_live
def test_a_pin_that_disagrees_with_the_document_still_refuses(tmp_path):
    """The pin does not make the check optional.

    NEGATIVE FIXTURE for the obvious way to misuse the repair above: if
    a pin merely silenced the mismatch, it would be a way to bless any
    instrument at all. A pin that does not match the refined document
    must still refuse, exactly as an unpinned path does.
    """
    manifest = _portable_manifest()
    manifest["pins"]["probe_script"] = "b" * 64
    forged = tmp_path / "manifest.json"
    forged.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="refined probe script hash"):
        z25.make_evidence_from_manifest(forged)


@pytest.mark.record_not_live
def test_prose_in_the_pins_map_is_refused(tmp_path):
    """A pin maps a source name to a digest. Nothing else.

    NEGATIVE FIXTURE. The first draft of the pin put its explanation
    inside `pins`, so the note read as a pinned source called "why" and
    was reported beside the digests as though it were one.
    """
    manifest = _portable_manifest()
    manifest["pins"]["why"] = "an explanation that does not belong here"
    forged = tmp_path / "manifest.json"
    forged.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="prose belongs in pins_note"):
        z25.make_evidence_from_manifest(forged)


# ---------------------------------------------------------------------
# THE PIN MAY NOT REACH THE SUBJECT
# ---------------------------------------------------------------------

def test_the_candidate_may_not_be_pinned():
    """NEGATIVE CONTROL. A pin is for INSTRUMENTS, never the subject.

    `digests["candidate"]` is the number `bound_candidates` compares
    every document against. If a manifest could pin it, the manifest
    would be supplying the very value the identity check is made
    against -- so it could point `files.candidate` at one .blend and
    assert the digest of another, and the check would pass while the
    evidence was about neither.

    An instrument may be superseded while the evidence it produced
    stands. The subject may not.
    """
    assert "candidate" not in z25.PINNABLE
    assert z25.PINNABLE == frozenset(
        {"probe_script", "evidence_tool", "host_evaluator"})


def test_pinning_the_candidate_is_refused(tmp_path):
    """The bypass itself, attempted."""
    manifest = _portable_manifest()
    manifest.setdefault("pins", {})["candidate"] = "c" * 64
    forged = tmp_path / "manifest.json"
    forged.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="not pinnable"):
        z25.make_evidence_from_manifest(forged)


def test_a_wrong_candidate_file_is_refused(tmp_path):
    """NEGATIVE CONTROL, and the reason the pin whitelist exists.

    Point `files.candidate` at a DIFFERENT file. Every document in the
    chain still declares the real candidate's digest, so this must
    refuse -- and it must refuse ON THE CANDIDATE, not incidentally on
    something else.

    MEASURED, and it is not the guard this test first expected: the
    continuity certificate fires BEFORE `bound_candidates`, so the
    message is "the continuity certificate binds another candidate".
    That is the earlier and better refusal, and the assertion follows
    what the code does rather than what the test author assumed.
    """
    manifest = _portable_manifest()
    impostor = tmp_path / "not-the-candidate.blend"
    impostor.write_bytes(b"this is not the candidate")
    manifest["files"]["candidate"] = impostor.as_posix()
    forged = tmp_path / "manifest.json"
    forged.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError) as raised:
        z25.make_evidence_from_manifest(forged)
    assert "candidate" in str(raised.value), str(raised.value)
    assert "binds another candidate" in str(raised.value)


def test_a_wrong_candidate_file_cannot_be_rescued_by_a_pin(tmp_path):
    """The two halves together -- this is the bypass in full.

    Swap the candidate file AND assert the real digest through a pin.
    Without the whitelist this passes: `digests["candidate"]` becomes
    the asserted value, `bound_candidates` agrees with it, and finished
    evidence is produced for a .blend nobody read.
    """
    manifest = _portable_manifest()
    impostor = tmp_path / "not-the-candidate.blend"
    impostor.write_bytes(b"this is not the candidate")
    manifest["files"]["candidate"] = impostor.as_posix()
    manifest.setdefault("pins", {})["candidate"] = (
        "6071c3ee54837bc4c3b43c78d696280b20041b594b78842"
        "15dd66841a7b6bec1")
    forged = tmp_path / "manifest.json"
    forged.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="not pinnable"):
        z25.make_evidence_from_manifest(forged)


def test_every_binary_source_keeps_its_path_pinned_or_not():
    """REGRESSION. The unpinned branch used to `continue` past this.

    `source_paths` was only assigned on the PINNED branch, so every
    unpinned binary -- the candidate included -- lost its row, and the
    durable evidence kept saying WHAT the candidate hashed to while
    silently dropping WHERE it came from. A provenance record that
    cannot name its source file is not one.
    """
    evidence = z25.make_evidence_from_manifest(_MANIFEST)
    manifest = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    pinned = set(manifest.get("pins") or {})

    binaries = [name for name in manifest["files"]
                if name not in ("parent_attestation", "child_attestation")]
    assert "candidate" in binaries and "candidate" not in pinned

    for name in binaries:
        row = evidence["sources"].get(name)
        assert row, f"{name} has no source row"
        assert row.get("path"), (
            f"{name} lost its path; pinned={name in pinned}")
        assert row.get("sha256")
