"""tools/phase/strip_measure: a hanging piece's OWN stretch and folds per driven pose, the piece being what its toggle owns.  Synthetic dumps only."""
import json

import numpy as np
import pytest

from tools.phase import strip_measure as SM


def _strip(n=6):
    """A vertical ladder strip (n rungs) plus an unrelated quad the toggle does not own."""
    V, T = [], []
    for k in range(n):
        V += [[0.0, 1.0 - 0.1 * k, 0.0], [0.05, 1.0 - 0.1 * k, 0.0]]
    for k in range(n - 1):
        a = 2 * k
        T += [[a, a + 1, a + 3], [a, a + 3, a + 2]]
    b = len(V)
    V += [[0.5, 0.0, 0.0], [0.6, 0.0, 0.0], [0.6, 0.1, 0.0], [0.5, 0.1, 0.0]]
    T += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
    return np.array(V, float), np.array(T, np.int64)


def _dumps(tmp_path, posed, shape_rest=None):
    V, T = _strip()
    pd, sd = tmp_path / "pass", tmp_path / "shape"
    pd.mkdir()
    sd.mkdir()
    (pd / "geometry.json").write_text(json.dumps({"vertices": len(V), "triangles": T.ravel().tolist()}), encoding="utf-8")
    V.astype(np.float32).tofile(pd / "rest_driven_V.f32")
    posed.astype(np.float32).tofile(pd / "crouch_driven_V.f32")
    (sd / "meta.json").write_text(json.dumps({"renderers": [{"name": "Garments", "vertices": len(V), "submeshes": [{}]}], "poses": [{"name": "rest"}, {"name": "tog_Toggle_strip_off"}]}), encoding="utf-8")
    (V if shape_rest is None else shape_rest).astype(np.float32).tofile(sd / "pose_rest.bin")
    off = (V if shape_rest is None else shape_rest).copy()
    off[:12] = [0.2, 0.5, 0.3]                              # the toggle owns the strip (12 vertices), not the quad
    off.astype(np.float32).tofile(sd / "pose_tog_Toggle_strip_off.bin")
    return pd, sd, V


def test_the_strip_is_what_its_toggle_owns_and_its_own_stretch_and_fold_are_reported(tmp_path):
    V, _ = _strip()
    posed = V.copy()
    posed[10:12, 1] -= 0.25                                 # the last rung is pulled down: the bottom cell stretches 3.5x along the strip
    posed[4:6, 2] += 0.02
    pd, sd, _ = _dumps(tmp_path, posed)
    res = SM.measure(pd, sd, "Toggle_strip_off")
    assert res["owned_vertices"] == 12 and len(res["parts"]) == 1 and res["parts"][0]["triangles"] == 10          # the unrelated quad is not part of the piece
    row = res["poses"]["crouch_driven"][0]
    assert row["stretch_max"] == pytest.approx(3.5, abs=0.05) and row["edges_over_2x"] >= 2
    assert res["summary"]["worst_stretch"]["pose"] == "crouch_driven"
    assert res["vertex_order_check_mm"] == 0.0


def test_a_different_mesh_or_vertex_order_is_refused(tmp_path):
    V, _ = _strip()
    other = V[::-1].copy() * 1.7
    pd, sd, _ = _dumps(tmp_path, V.copy(), shape_rest=other)
    with pytest.raises(SystemExit):
        SM.measure(pd, sd, "Toggle_strip_off")
