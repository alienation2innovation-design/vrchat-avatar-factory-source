from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import torso_source_parameters as SP


ROOT = Path(__file__).resolve().parents[3]
SOURCE = "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"
AUTHORITY = {"glb_sha256": SOURCE}


def test_real_parameter_set_binds_every_measured_parameter_to_source():
    params = SP.load(repo_root=ROOT, authority=AUTHORITY)
    assert params["source_sha256"] == SOURCE
    assert not SP.binding_problems(params, SOURCE)
    measured = list(SP.iter_measured_parameters(params))
    assert measured
    assert all(row[1]["source_sha256"] == SOURCE for row in measured)
    required = {
        "registration", "cut_planes", "ring_heights", "shoulder_planes",
        "extraction", "midline_box", "refinement_zone", "relief_bands_3d",
        "relief_rectangles_rendered", "review_views", "stretch_reference",
    }
    assert required <= set(params["parameters"])


def test_parameter_set_refuses_stale_top_level_or_leaf_source(tmp_path):
    original = json.loads((ROOT / SP.PARAMETER_PATH).read_text("utf-8"))
    path = tmp_path / SP.PARAMETER_PATH
    path.parent.mkdir(parents=True)
    stale = copy.deepcopy(original)
    stale["source_sha256"] = "5" * 64
    path.write_text(json.dumps(stale), "utf-8")
    with pytest.raises(SP.SourceParameterRefused, match="resolved source"):
        SP.load(repo_root=tmp_path, authority=AUTHORITY)

    stale = copy.deepcopy(original)
    stale["parameters"]["cut_planes"]["waistband_z_m"]["source_sha256"] = "5" * 64
    path.write_text(json.dumps(stale), "utf-8")
    with pytest.raises(SP.SourceParameterRefused, match="waistband_z_m"):
        SP.load(repo_root=tmp_path, authority=AUTHORITY)


def test_stretch_reference_must_be_extracted_source_surface_not_prior_plan():
    params = SP.load(repo_root=ROOT, authority=AUTHORITY)
    SP.require_stretch_reference(params, SOURCE)
    stale = copy.deepcopy(params)
    stale["parameters"]["stretch_reference"]["value"]["kind"] = "RETARGETED_TEMPLATE_PLAN"
    with pytest.raises(SP.SourceParameterRefused, match="extracted source surface"):
        SP.require_stretch_reference(stale, SOURCE)


def test_all_plan_spatial_inputs_come_from_the_bound_parameter_set():
    params = SP.load(repo_root=ROOT, authority=AUTHORITY)
    plan = SP.plan_spatial_kwargs(params)
    assert plan["z_top"] == SP.value(params, "cut_planes", "upper_girdle_z_m")
    assert plan["z_hip"] == SP.value(params, "cut_planes", "lower_shorts_z_m")
    assert plan["x_sh"] == SP.value(params, "extraction", "abs_x_max_m")
    assert plan["xmax"] == SP.value(params, "extraction", "abs_x_max_m")
    assert plan["midline_box"][2] == SP.value(params, "midline_box", "abs_x_max_m")
    assert plan["zone"][0]["xmax"] == SP.value(params, "refinement_zone")["abs_x_max_m"]


def test_source_rest_edge_stretch_ignores_authored_edges_and_detects_derived_change():
    vertices = np.array([[0., 0., 0.], [.01, 0., 0.], [.01, .01, 0.], [0., .01, 0.]])
    faces = [[0, 1, 2], [0, 2, 3]]
    derived = np.array([True, True, True, False])
    reference = SP.build_source_rest_reference(vertices, faces, derived, SOURCE)
    moved = vertices.copy()
    moved[1, 0] = .03
    stats = SP.measure_source_rest_stretch(moved, faces, reference, SOURCE)
    assert stats["reference_kind"] == "EXTRACTED_SOURCE_SURFACE_REST_EDGES"
    assert stats["edges"] == 3
    assert stats["max"] == pytest.approx(3.0)
    with pytest.raises(SP.SourceParameterRefused, match="source sha256"):
        SP.measure_source_rest_stretch(moved, faces, reference, "0" * 64)


def test_prior_candidate_without_current_source_parameter_binding_fails():
    prior = {"source_sha256": "5" * 64}
    problems = SP.candidate_binding_problems(prior, SOURCE)
    assert any("does not match resolved source" in row for row in problems)
    assert any("no source-bound torso parameter set" in row for row in problems)


def test_candidate_with_two_source_authorities_hidden_in_parameters_fails():
    current = SP.load(repo_root=ROOT, authority=AUTHORITY)
    record = {"source_sha256": SOURCE, "source_parameters": {
        "source_sha256": SOURCE, "parameters": copy.deepcopy(current["parameters"])}}
    record["source_parameters"]["parameters"]["cut_planes"]["upper_girdle_z_m"]["source_sha256"] = "5" * 64
    problems = SP.candidate_binding_problems(record, SOURCE)
    assert any("upper_girdle_z_m" in row for row in problems)
