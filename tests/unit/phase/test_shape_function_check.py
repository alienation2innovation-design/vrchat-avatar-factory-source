"""tools/phase/shape_function_check: a toggle is judged on the ITEM (established from the whole delivery mesh), by what can still be SEEN at full weight.  Synthetic PoseDump: a closed cube body and a two-part item (a pair of
quads, like cuffs) -- no avatar data."""
import json

import numpy as np

from tools.phase import shape_function_check as SFC

CUBE_V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * 0.2
CUBE_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)


def _item():
    """Two separate 10 cm quads floating 5 cm outside the cube on opposite sides: vertices 0-3 on the -x side, 4-7 on the +x side."""
    V, F = [], []
    for sx in (-1.0, 1.0):
        b = len(V)
        x = sx * 0.25
        V += [[x, -0.05, -0.05], [x, 0.05, -0.05], [x, 0.05, 0.05], [x, -0.05, 0.05]]
        F += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    return np.array(V, float), np.array(F, np.int32)


def _dump(d, poses, applied=None):
    """poses: {name: item vertex positions}; the cube never moves."""
    d.mkdir(parents=True, exist_ok=True)
    IV, IF = _item()
    meta = {"renderers": [{"name": "Body", "vertices": len(CUBE_V), "submeshes": [{}]}, {"name": "Item", "vertices": len(IV), "submeshes": [{}]}], "poses": [{"name": "rest"}] + [{"name": n} for n in poses],
            "shapes_applied": applied if applied is not None else {n: ["Item:%s=100" % n.split("_", 1)[1]] for n in poses}}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    CUBE_F.tofile(d / "tris_0_0.bin")
    IF.tofile(d / "tris_1_0.bin")
    np.vstack([CUBE_V, IV]).astype(np.float32).tofile(d / "pose_rest.bin")
    for n, P in poses.items():
        np.vstack([CUBE_V, P]).astype(np.float32).tofile(d / ("pose_%s.bin" % n))
    return d


def _one(tmp_path, tag, P, **kw):
    return SFC.measure(_dump(tmp_path / tag, {"tog_x": P}), body="Body", **kw)["shapes"]["tog_x"]


def test_both_ways_of_hiding_pass_and_an_item_that_only_moves_fails(tmp_path):
    IV, _ = _item()
    two_points = IV.copy()
    two_points[:4] = [-0.25, 0.0, 0.0]                      # each part collapses to its OWN point, outside the body: degenerate, nothing to see
    two_points[4:] = [0.25, 0.0, 0.0]
    row = _one(tmp_path, "two_points", two_points)
    assert row["verdict"] == "PASS" and row["per_renderer"]["Item"]["exposed_at_full_weight"]["area_cm2"] == 0.0
    row = _one(tmp_path, "buried", IV * np.array([0.2, 1.0, 1.0]))          # the item shrinks into the body and keeps its area: beneath the skin
    assert row["verdict"] == "PASS" and row["per_renderer"]["Item"]["beneath_skin"]["item_vertices_outside"] == 0
    assert _one(tmp_path, "shifted", IV + np.array([0.0, 0.0, 0.3]))["verdict"] == "FAIL"


def test_one_half_of_a_pair_left_untouched_is_a_failure(tmp_path):
    """Codex's reproduction (2026-11-05): collapse only the first quad; the second stays in plain view.  The item must include the untouched half -- it mirrors the half the toggle owns -- although the shape never moves it."""
    IV, _ = _item()
    half = IV.copy()
    half[:4] = [0.0, 0.0, 0.0]
    res = SFC.measure(_dump(tmp_path / "half", {"tog_x": half}), body="Body")
    row = res["shapes"]["tog_x"]
    pr = row["per_renderer"]["Item"]
    assert row["verdict"] == "FAIL"
    assert pr["moved_vertices"] == 4 and pr["item_vertices"] == 8
    assert pr["exposed_at_full_weight"]["area_cm2"] >= 99.0
    assert pr["attributed_unowned"] == [{"vertices": 4, "why": "mirrors a component this toggle owns"}]
    part = res["delivery_partition"]["Item"]
    assert part["owned_by_no_toggle"] == 4 and part["unowned_clusters"][0]["attributed_to"] == "x"


def test_geometry_no_toggle_owns_is_charged_to_an_item_even_without_a_mirror_or_a_shared_triangle(tmp_path):
    IV, _ = _item()
    spike = IV.copy()
    spike[0] = [0.0, 0.0, 0.0]                              # one vertex collapses: its own quad is half-moved, the other quad is owned by nobody
    row = _one(tmp_path, "spike", spike)
    pr = row["per_renderer"]["Item"]
    assert row["verdict"] == "FAIL" and pr["half_moved_triangles"] == 2 and pr["item_vertices"] == 8
    assert sorted(a["why"].split(";")[0].split(" (")[0] for a in pr["attributed_unowned"]) == ["owned by no toggle", "shares 2 triangle(s) with this toggle's geometry"]


def test_two_toggles_partition_the_mesh_and_a_declared_pair_must_own_both_sides(tmp_path):
    IV, _ = _item()
    left, right = IV.copy(), IV.copy()
    left[:4] = [0.0, 0.0, 0.0]
    right[4:] = [0.0, 0.0, 0.0]
    d = _dump(tmp_path / "two", {"tog_left": left, "tog_right": right})
    res = SFC.measure(d, body="Body")
    assert res["delivery_partition"]["Item"] == {"vertices": 8, "owned_by_one_toggle": 8, "owned_by_several_toggles": 0, "owned_by_no_toggle": 0, "unowned_clusters": []}
    assert res["shapes"]["tog_left"]["verdict"] == "PASS" and res["shapes"]["tog_right"]["verdict"] == "PASS"
    res = SFC.measure(d, body="Body", paired=("left",))     # the contract says `left` is a left/right pair: it owns one side only
    assert res["shapes"]["tog_left"]["verdict"] == "FAIL" and "one side only" in res["shapes"]["tog_left"]["problems"][0]
    assert res["shapes"]["tog_right"]["verdict"] == "PASS"


def test_a_shape_missing_from_every_renderer_is_a_failure_not_a_pass(tmp_path):
    IV, _ = _item()
    row = SFC.measure(_dump(tmp_path / "absent", {"tog_absent": IV}, applied={"tog_absent": []}), body="Body")["shapes"]["tog_absent"]
    assert row["verdict"] == "FAIL" and "not found" in row["problems"][0]
