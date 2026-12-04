"""Host-only array comparison controls; these never simulate Blender execution."""
import copy

import numpy as np
import pytest

from blender_scripts.qa.relay_normal_roundtrip import compare_snapshots


def snapshot():
    return {
        "positions": np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
        "loop_vertices": np.array([0, 1, 2], dtype=np.int32),
        "polygon_loop_start": np.array([0], dtype=np.int32),
        "polygon_loop_total": np.array([3], dtype=np.int32),
        "polygon_material_index": np.array([0], dtype=np.int32),
        "polygon_use_smooth": np.array([True], dtype=np.bool_),
        "corner_normals": np.array([[0, 0, 1]] * 3, dtype=np.float32),
        "matrix_world": np.eye(4),
        "uv_layers": {"UVMap": np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32)},
        "uv_active": "UVMap", "uv_render": ["UVMap"],
        "custom_normal": {"name": "custom_normal", "type": "FLOAT_VECTOR", "domain": "CORNER", "length": 3},
        "has_custom_normals": True,
    }


def test_identical_arrays_and_storage_are_exactly_preserved():
    before = snapshot()
    got = compare_snapshots(before, copy.deepcopy(before))
    assert got["exactly_preserved"] is True
    assert got["normal_delta"] == {"comparable": True, "max_vector_error": 0.,
        "p99_vector_error": 0., "changed_corners": 0, "corners_over_2e4": 0}
    assert got["before"]["counts"] == {"vertices": 3, "loops": 3, "polygons": 1, "uv_layers": 1}
    assert got["before"] == got["after"]


def test_normal_error_is_reported_without_normalization_or_threshold_hiding():
    before, after = snapshot(), snapshot()
    after["corner_normals"][1, 2] = np.float32(1.01)
    got = compare_snapshots(before, after)
    assert got["exactly_preserved"] is False and got["geometry_preserved"] is True
    assert got["normal_delta"]["max_vector_error"] == pytest.approx(0.009999990463256836)
    assert got["normal_delta"]["changed_corners"] == 1
    assert got["normal_delta"]["corners_over_2e4"] == 1
    assert got["normal_delta"]["p99_vector_error"] == pytest.approx(0.0097999906539917)


def test_a_small_real_delta_is_not_declared_exact():
    before, after = snapshot(), snapshot()
    after["corner_normals"][2, 0] = np.float32(1e-6)
    got = compare_snapshots(before, after)
    assert got["exactly_preserved"] is False
    assert got["normal_delta"]["changed_corners"] == 1
    assert got["normal_delta"]["corners_over_2e4"] == 0


@pytest.mark.parametrize("field", ["positions", "polygon_material_index", "polygon_use_smooth", "matrix_world"])
def test_geometry_or_shading_state_changes_are_not_hidden_by_unchanged_normals(field):
    before, after = snapshot(), snapshot()
    after[field].flat[0] = 1 if field != "polygon_use_smooth" else False
    if field == "matrix_world": after[field][0, 3] = .5
    got = compare_snapshots(before, after)
    assert not got["exactly_preserved"] and not got["geometry_preserved"]
    assert got["normal_delta"]["max_vector_error"] == 0


@pytest.mark.parametrize("change", ["values", "extra_layer", "active_layer", "render_layer"])
def test_uv_values_and_layer_routing_are_preserved_explicitly(change):
    before, after = snapshot(), snapshot()
    if change == "values": after["uv_layers"]["UVMap"][0, 0] = .125
    elif change == "extra_layer": after["uv_layers"]["UVExtra"] = after["uv_layers"]["UVMap"].copy()
    elif change == "active_layer": after["uv_active"] = None
    elif change == "render_layer": after["uv_render"] = []
    got = compare_snapshots(before, after)
    assert not got["geometry_preserved"] and not got["exactly_preserved"]


@pytest.mark.parametrize("storage", [None, {"name": "custom_normal", "type": "INT16_2D", "domain": "CORNER", "length": 3}])
def test_lost_or_converted_normal_storage_is_reported_even_if_vectors_match(storage):
    before, after = snapshot(), snapshot()
    after["custom_normal"] = storage
    got = compare_snapshots(before, after)
    assert got["normal_vectors_preserved"] is True
    assert got["normal_storage_preserved"] is False
    assert got["exactly_preserved"] is False


def test_reordered_corners_do_not_produce_a_misleading_normal_delta():
    before, after = snapshot(), snapshot()
    after["loop_vertices"] = np.array([2, 1, 0], dtype=np.int32)
    got = compare_snapshots(before, after)
    assert not got["exactly_preserved"]
    assert got["normal_delta"]["comparable"] is False
    assert got["normal_delta"]["max_vector_error"] is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_normal_data_refuses_comparison(value):
    after = snapshot()
    after["corner_normals"][0, 0] = value
    with pytest.raises(ValueError, match="nonfinite"):
        compare_snapshots(snapshot(), after)


def test_malformed_normal_count_refuses_instead_of_broadcasting():
    after = snapshot()
    after["corner_normals"] = after["corner_normals"][:1]
    with pytest.raises(ValueError, match="corner"):
        compare_snapshots(snapshot(), after)
