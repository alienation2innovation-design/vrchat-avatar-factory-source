# tests/unit/preserve/test_synthetic_fixtures.py
"""Synthetic fixtures regenerate byte-identically and carry the properties
the failure classes rely on."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FIX = ROOT / "tests" / "fixtures" / "preserve" / "synthetic"


def test_manifest_matches_regeneration(tmp_path: Path):
    from tests.fixtures.preserve.synthetic import gen
    digests = gen.write_all(tmp_path)
    manifest = json.loads((FIX / "MANIFEST.json").read_text("utf-8"))
    assert manifest["packages"] == digests
    assert manifest["generator"] == "tests/fixtures/preserve/synthetic/gen.py"


def test_featured_sheet_has_a_ridge_landmarks_and_two_classes():
    from tests.fixtures.preserve.synthetic import gen
    from factory.preserve import mesh
    V, F, fc, feats = gen.featured_sheet()
    assert set(fc.tolist()) == {0, 1}
    assert len(feats["ridge_edges"]) >= 10
    n = mesh.face_normals(V, F)
    ridge_faces = np.unique(np.concatenate([np.flatnonzero(np.isin(F, e).sum(1) == 2)
                                            for e in feats["ridge_edges"]]))
    assert len(ridge_faces) >= 10
    assert V[:, 2].max() >= 0.03 - 1e-6


def test_smoothed_keeps_positions_close_but_kills_curvature():
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, feats = gen.featured_sheet()
    Vs = gen.smoothed(V, F, passes=20)
    moved = np.linalg.norm(Vs - V, axis=1)
    assert np.percentile(moved, 95) < 0.006          # "distance looks fine"
    assert (Vs[:, 2].max() - Vs[:, 2].min()) < 0.6 * (V[:, 2].max() - V[:, 2].min())


def test_resampled_rings_share_no_vertex_with_the_source():
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, feats = gen.featured_sheet()
    Vr, Fr = gen.resampled_rings(V, F)
    d = np.min(np.linalg.norm(Vr[:, None, :] - V[None, :, :], axis=2), axis=1)
    assert (d > 1e-9).mean() > 0.95


def test_local_loss_moves_one_region_only():
    from tests.fixtures.preserve.synthetic import gen
    V, F, fc, feats = gen.featured_sheet()
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], radius_m=0.12, depth_m=0.025)
    moved = np.linalg.norm(Vl - V, axis=1)
    assert np.percentile(moved, 90) == 0.0 and moved.max() >= 0.02
