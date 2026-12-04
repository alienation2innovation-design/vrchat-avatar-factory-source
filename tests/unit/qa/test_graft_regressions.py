"""MUST-FAIL regressions cut from the REAL SUCC1 defects (tests/fixtures/phase5_succ1_defects.npz, made by `tools.relay_fidelity_graft make-fixtures` from the SUCC1 carrier and the approved Meshy source):
left / right shoulder shards, the off-surface sliver, the ragged neck / collar boundary, the zipper fragments, and changed material / UV / normal evidence.  Declared before SUCC2 is built."""
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_carrier_bake as CB
from factory.qa import face_carrier_defects as D
from factory.qa import face_graft_checks as G

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "phase5_succ1_defects.npz"
pytestmark = pytest.mark.skipif(not FIX.is_file(), reason="phase 5 SUCC1 defect fixtures absent")


@pytest.fixture(scope="module")
def fx():
    return dict(np.load(FIX, allow_pickle=False))


def surface(fx, name):
    P, F, N, UV = fx[f"src_{name}_P"], fx[f"src_{name}_F"], fx[f"src_{name}_N"], fx[f"src_{name}_UV"]
    return CB.SourceSurface(P, F, N, UV)


@pytest.mark.parametrize("name", ["shoulder_left", "shoulder_right"])
def test_a_real_shoulder_shard_stands_off_the_source_by_more_than_the_declared_limit(fx, name):
    P, F = fx[f"succ1_{name}_P"], fx[f"succ1_{name}_F"]
    dev = D.surface_deviation_mm(surface(fx, name), P, F, np.arange(len(F)))
    assert dev.max() > D.DEV_TAU_MM and int((dev > D.DEV_TAU_MM).sum()) >= 1


def test_the_real_off_surface_sliver_is_flagged_by_the_sliver_check(fx):
    P, F = fx["succ1_sliver_P"], fx["succ1_sliver_F"]
    dev = D.surface_deviation_mm(surface(fx, "sliver"), P, F, np.arange(len(F)))
    q = D.shape_quality(P, F)
    assert int(((q < D.SLIVER_Q) & (dev > D.SLIVER_DEV_MM)).sum()) >= 1


def test_the_real_ragged_collar_boundary_has_open_or_non_manifold_edges_the_source_does_not(fx):
    c = fx["collar_centre"]
    box = {"around_defect": (c - 0.005, c + 0.005)}
    carrier = G.region_edge_defects(fx["succ1_collar_P"], fx["succ1_collar_F"], pad=0.0, boxes=box)
    source = G.region_edge_defects(fx["src_collar_P"], fx["src_collar_F"], pad=0.0, boxes=box)
    assert source["boundary_edges"] == 0 and source["nonmanifold_edges"] == 0
    assert carrier["boundary_edges"] + carrier["nonmanifold_edges"] >= 1 and carrier["edges_in_region"] > 0


def test_the_real_zipper_fragments_are_flagged_by_the_neighbourhood_colour_rule(fx):
    flags = G.corrupt_samples(fx["zipper_err_primary"], fx["zipper_err_neighbours"], float(fx["zipper_bad_err"]))
    assert int(flags.sum()) == int(fx["zipper_expected_corrupt_samples"]) and flags.sum() >= 10
    assert len(fx["zipper_corrupt_face_centres"]) >= 10
    # a colour boundary (the carrier colour exists next door) must NOT be flagged: replay with one neighbour replaced by the carrier's own colour error of zero
    nb = fx["zipper_err_neighbours"].copy()
    nb[:, 0] = 0.0
    assert not G.corrupt_samples(fx["zipper_err_primary"], nb, float(fx["zipper_bad_err"])).any()


@pytest.mark.parametrize("what", ["uv", "normal", "material"])
def test_changed_uv_normal_or_material_evidence_on_a_real_patch_fails_retained_identity(fx, what):
    P, F, UV, N, FM = fx["succ1_collar_P"], fx["succ1_collar_F"], fx["succ1_collar_UV"], fx["succ1_collar_N"], fx["succ1_collar_FM"]
    base = G.face_key_set(P, F, UV, N, FM)
    assert G.retained_identity(base, G.face_key_set(P, F, UV, N, FM))["fraction"] == 1.0
    UV2, N2, FM2 = UV.copy(), N.copy(), FM.copy()
    if what == "uv":
        UV2[len(UV2) // 2] += 1e-4
    elif what == "normal":
        N2[len(N2) // 2] = -N2[len(N2) // 2]
    else:
        FM2[0] = FM2[0] + 1
    assert G.retained_identity(base, G.face_key_set(P, F, UV2, N2, FM2))["fraction"] < 1.0
