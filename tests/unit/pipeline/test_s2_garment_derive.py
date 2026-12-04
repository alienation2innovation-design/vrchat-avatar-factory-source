"""STOP S2: synthetic checks of the garment derivation primitives (no master mesh needed)."""
import numpy as np
import trimesh

from tools.phase import s2_garment_derive as D
from tools.phase import surface_distance as SD


def _sphere(r=0.1, sub=3):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=r)
    return np.asarray(m.vertices, float), np.asarray(m.faces)


def test_column_inside_matches_an_analytic_sphere():
    V, F = _sphere(0.1)
    ci = D.ColumnInside(V, F)
    rng = np.random.default_rng(0)
    P = rng.uniform(-0.14, 0.14, (4000, 3))
    r = np.linalg.norm(P, axis=1)
    far = np.abs(r - 0.1) > 0.004                      # the test is exact except within a millimetre or two of the surface
    assert (ci.inside(P)[far] == (r[far] < 0.1)).all()


def test_weld_merges_uv_seam_duplicates():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)      # two triangles split along their shared edge (duplicated vertices)
    F = np.array([[0, 1, 2], [3, 4, 5]])
    W, G = D.weld(V, F)
    assert len(W) == 4 and len(G) == 2


def test_fit_lifts_a_garment_that_sits_inside_the_body_to_the_floor():
    BV, BF = _sphere(0.1, 3)
    # a cloth patch (a spherical cap) that lies 15 mm INSIDE the body surface, with a smooth taper at its rim
    GV, GF = _sphere(0.085, 3)
    keep = GV[:, 2] > 0.02
    ids = np.cumsum(keep) - 1
    F = GF[keep[GF].all(axis=1)]
    V = GV[keep]
    F = ids[F]
    X, need0 = D.fit_smooth(V, F, BV, BF)
    md = SD.MeshDistance(BV, BF)
    ci = D.ColumnInside(BV, BF)
    assert need0.max() > 10.0                                   # it really did penetrate
    assert not ci.inside(X).any()
    assert md.distance(X).min() * 1000 >= 2.0


def test_derivation_receipt_roundtrip_is_verified_by_the_gate(tmp_path):
    import hashlib
    import json
    from tools.phase import writer_gate as WG
    npz = tmp_path / "p.npz"
    np.savez(npz, V=np.zeros((3, 3), np.float32), F=np.array([0, 1, 2], np.int32), UV=np.zeros((3, 2), np.float32))
    r = {"schema": "af-derivation-receipt/1", "kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": "a" * 64, "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
         "correspondence": {"p95_mm": 0.4, "tolerance_mm": 0.5}}
    (tmp_path / "p.derivation.json").write_text(json.dumps(r), encoding="utf-8")
    assert WG.verify_piece(npz) == []
