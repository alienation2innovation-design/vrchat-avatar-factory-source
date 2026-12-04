"""The arm-region cut's seam loops, and the refusal that found the pinholes.

`lord_z_arm_region_cut.py` imports `bpy` at module scope, so its pure
guards are compiled from the source file (the `load_pure` pattern of
`tests/unit/preservation/test_w1_instrument_guards.py`), never imported.

THE NEGATIVE FIXTURE is the 1.0.0 case: the budget reclaim had removed
one quad under the Left vest edge and a strip across the Left wrist
ring, so each seam arrived as an OPEN CHAIN -- 63 vertices on 62 edges
-- and the stage must refuse it by name, with both loose ends and the
gap between them in the diagnostic, rather than record a loop that is
not closed.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
CUT = REPO_ROOT / "blender_scripts/authoring/lord_z_arm_region_cut.py"
GUARDS = REPO_ROOT / "tests/unit/preservation/test_w1_instrument_guards.py"


def _load_pure_loader():
    spec = importlib.util.spec_from_file_location("w1_guards", GUARDS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_pure


@pytest.fixture(scope="module")
def cut():
    load_pure = _load_pure_loader()
    return load_pure(CUT, ["order_loop", "seam_diagnostics", "fit_plane", "components"],
                     extra={"np": np})


def _ring(n):
    return [(i, (i + 1) % n) for i in range(n)]


def test_closed_ring_orders_into_one_loop(cut):
    loop, why = cut["order_loop"](_ring(56))
    assert why is None
    assert len(loop) == 56 and sorted(loop) == list(range(56))


def test_open_chain_is_refused_with_both_loose_ends(cut):
    edges = _ring(58)[:-1]                     # 57 edges on 58 vertices: the 1.0.0 Left wrist
    loop, why = cut["order_loop"](edges)
    assert loop is None
    assert "not a simple cycle" in why
    assert "0" in why and "57" in why


def test_seam_diagnostics_name_the_gap(cut):
    n = 58
    co = np.array([[np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n), 0.0] for i in range(n)])
    edges = _ring(n)[:-1]
    edge_count = {tuple(sorted(e)): 1 for e in edges}
    diag = cut["seam_diagnostics"](edges, co, edge_count, 1000.0)
    assert diag["edges"] == 57 and diag["vertices"] == 58
    odd = {d["vertex"]: d for d in diag["odd"]}
    assert set(odd) == {0, 57}
    assert all(d["degree"] == 1 for d in odd.values())
    assert odd[0]["edges"][0]["faces_in_socket"] == 1
    assert odd[0]["edges"][0]["length_mm"] == pytest.approx(
        1000.0 * np.linalg.norm(co[0] - co[1]), abs=1e-3)


def test_two_loops_are_not_one_seam(cut):
    edges = _ring(20) + [(a + 100, b + 100) for a, b in _ring(10)]
    loop, why = cut["order_loop"](edges)
    assert loop is None and "more than one loop" in why


def test_fit_plane_normal_is_unit_and_rms_is_metres(cut):
    rng = np.random.default_rng(3)
    pts = np.column_stack([rng.normal(size=200), rng.normal(size=200), np.zeros(200)])
    pts[:, 2] += 0.001 * rng.normal(size=200)
    centre, normal, rms = cut["fit_plane"](pts)
    assert abs(np.linalg.norm(normal) - 1.0) < 1e-9
    assert abs(abs(normal[2]) - 1.0) < 1e-3
    assert 0.0005 < rms < 0.002


def test_components_split_by_adjacency(cut):
    adjacency = {0: {1}, 1: {0, 2}, 2: {1}, 5: {6}, 6: {5}, 9: set()}
    comps = sorted(sorted(c) for c in cut["components"]({0, 1, 2, 5, 6, 9}, adjacency))
    assert comps == [[0, 1, 2], [5, 6], [9]]
