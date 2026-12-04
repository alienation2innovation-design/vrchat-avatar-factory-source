"""MUST-FAIL regressions cut from the REAL SUCC1 whole-avatar defects (tests/fixtures/phase5_succ1_wrist_pants_defects.npz, made by `tools.relay_phase5_succ1_fixtures`): the torn wrist / cuff transitions with their
fragments, and the pants defects Gary and Codex saw.  The whole-avatar preflight (no frozen zone) must refuse each, and the foreign-colour rule must flag the wrist fragments on the real samples.  SUCC1 stays an immutable must-fail fixture."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import cKDTree

from factory.qa import face_carrier_bake as CB
from factory.qa import face_graft_checks as G
from factory.qa import face_preflight as PF

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "phase5_succ1_wrist_pants_defects.npz"
pytestmark = pytest.mark.skipif(not FIX.is_file(), reason="phase 5 SUCC1 wrist / pants fixtures absent")
NAMES = ("wrist_left", "wrist_right", "pants_left", "pants_right", "crotch")


@pytest.fixture(scope="module")
def fx():
    return dict(np.load(FIX, allow_pickle=False))


def preflight(fx, name):
    pos = fx[f"{name}_pos"]
    P = pos.reshape(-1, 3)
    F = np.arange(len(P)).reshape(-1, 3)
    lo, hi = fx[f"{name}_box"]
    inside_only = lambda p: ~((p >= lo + 0.005).all(axis=1) & (p <= hi - 0.005).all(axis=1))          # gate only the edges inside the fixture's complete region        # noqa: E731
    S = CB.SourceSurface(fx[f"{name}_srcP"], fx[f"{name}_srcF"], fx[f"{name}_srcN"], fx[f"{name}_srcUV"])
    return PF.run(S, P, F, fx[f"{name}_uv"], fx[f"{name}_n"], fx[f"{name}_fm"], frozen_zone=inside_only, source_vertex_tree=cKDTree(fx[f"{name}_srcP"]), source_components=10 ** 6, source_fold_edges=10 ** 6)


@pytest.mark.parametrize("name", NAMES)
def test_every_real_wrist_and_pants_defect_cube_is_refused_by_the_whole_avatar_preflight(fx, name):
    if f"{name}_pos" not in fx:
        pytest.skip(f"{name} fixture not cut")
    r = preflight(fx, name)
    assert not r["ok"], r["keys"]
    assert set(r["violated"]) & {"faces_over_bound", "boundary_edges_outside", "nonmanifold_edges_outside", "sliver_off_surface", "fold_edges_excess"}


@pytest.mark.parametrize("name", ["wrist_left", "wrist_right"])
def test_the_real_wrist_fragments_are_flagged_as_foreign_colour_on_their_real_samples(fx, name):
    flags = G.corrupt_samples(fx[f"{name}_err_primary"], fx[f"{name}_err_neighbours"], float(fx[f"{name}_bad_err"]))
    assert int(flags.sum()) == int(fx[f"{name}_expected_corrupt_samples"]) and flags.sum() >= 50
    # a colour boundary (the colour exists next door) must not be flagged
    nb = fx[f"{name}_err_neighbours"].copy()
    nb[:, 0] = 0.0
    assert not G.corrupt_samples(fx[f"{name}_err_primary"], nb, float(fx[f"{name}_bad_err"])).any()


def test_the_wrist_cubes_carry_hundreds_of_faces_over_the_declared_bound(fx):
    for name in ("wrist_left", "wrist_right"):
        r = preflight(fx, name)
        assert r["keys"]["faces_over_bound"] >= 300 and r["keys"]["deviation_max_mm"] > 1.0
