"""c007 rev 8 C3: the curvature-aware offset and its fold / flip detectors (synthetic open tubes, radial offset)."""
from __future__ import annotations

import numpy as np
import pytest

from factory.avatar import c007_seamless as C
from factory.avatar import c5_derive as D
from tests.unit.avatar.test_c007_orient_sheet import tube


def run(radius, *, t_mm, height=0.05, n_around=48, n_up=14, aware=True, enforce=True):
    v, f = tube(radius=radius, height=height, n_around=n_around, n_up=n_up)
    ls = D.boundary_loops_tri(f)
    zs = [float(v[np.asarray(lp), 2].mean()) for lp in ls]
    spacing = 2.0 * np.pi * radius / n_around * 2.0
    kw = dict(hem_loop=ls[int(np.argmin(zs))], hip_loops=[ls[int(np.argmax(zs))]], t_mm=t_mm, iterations=0, feather_rings=2, radial_only=True)
    if aware:
        kw.update(curvature_aware_spacing_m=spacing, enforce_fold_detectors=enforce)
    return v, f, C.offset_cloth_sheet(v, f, **kw)


def test_a_concave_fold_smaller_than_the_step_flips_under_the_uniform_offset_and_is_capped_by_the_curvature_aware_one():
    # r = 3 mm, offset 5 mm: the uniform step carries the surface through its own axis
    v, f, uniform = run(0.003, t_mm=5.0, aware=False, n_around=16)
    before = C._sheet_face_normals(v, f)
    after = C._sheet_face_normals(uniform["vertices"], f)
    assert int(((before * after).sum(axis=1) <= 0).sum()) > 0, "the uniform offset turns the surface over"

    v, f, aware = run(0.003, t_mm=5.0, aware=True, enforce=True, n_around=16)   # enforcing: must NOT raise (resolution note: below 0.2 R the capped tube is a sliver cone and 48 samples around make numerically degenerate faces)
    r = aware["report"]
    assert r["fold_detectors"] == {"fold_back_edges_introduced": 0, "faces_flipped": 0}
    assert r["t_local_mm"]["min"] <= 0.8 * 3.0 + 0.3
    assert r["t_local_mm"]["fraction_below_t"] > 0.5
    # nothing moved farther than the cap
    assert np.linalg.norm(aware["vertices"] - v, axis=1).max() <= 5.0e-3 * (1 + 1e-9)


def test_the_enforced_detectors_refuse_a_step_that_folds_the_sheet():
    """Recorded finding: the capped step still folds a 3 mm tube sampled 48 times around (4 fold-back edges, sliver cone)."""
    with pytest.raises(RuntimeError, match="folded the sheet"):
        run(0.003, t_mm=5.0, n_around=48, aware=True, enforce=True)
    _, _, record = run(0.003, t_mm=5.0, n_around=48, aware=True, enforce=False)           # recorded, not raised
    assert record["report"]["fold_detectors"]["fold_back_edges_introduced"] > 0


def test_a_convex_only_tube_is_not_capped_and_matches_the_uniform_offset():
    v, f, uniform = run(0.1, t_mm=5.0, aware=False)
    _, _, aware = run(0.1, t_mm=5.0, aware=True)
    assert aware["report"]["t_local_mm"]["fraction_below_t"] == 0.0
    scale = np.linalg.norm(uniform["vertices"] - v, axis=1).max()
    # the only difference is the direction mean over a ball of radius t (shorter by about (t / 2R)^2 / 2)
    assert np.abs(aware["vertices"] - uniform["vertices"]).max() <= 2e-3 * scale


def test_a_nearly_flat_sheet_is_unchanged_by_the_curvature_awareness():
    v, f, uniform = run(50.0, t_mm=5.0, height=0.05, n_around=2000, n_up=10, aware=False)
    _, _, aware = run(50.0, t_mm=5.0, height=0.05, n_around=2000, n_up=10, aware=True)
    scale = np.linalg.norm(uniform["vertices"] - v, axis=1).max()
    assert aware["report"]["t_local_mm"]["fraction_below_t"] == 0.0
    assert np.abs(aware["vertices"] - uniform["vertices"]).max() <= 1e-6 * scale
