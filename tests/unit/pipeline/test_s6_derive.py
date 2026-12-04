"""S6-M derivation primitives (synthetic)."""
import hashlib
import json

import numpy as np

from tools.phase import s6_garment_derive as S6
from tools.phase import writer_gate as WG


def test_despike_pulls_a_flung_vertex_back_to_its_neighbours():
    g = np.array([[x, y, 0.0] for y in range(5) for x in range(5)], float) * 0.01
    F = []
    for y in range(4):
        for x in range(4):
            a = y * 5 + x
            F += [[a, a + 1, a + 5], [a + 1, a + 6, a + 5]]
    F = np.array(F)
    X = g.copy()
    X[12, 2] += 0.2                                    # one vertex thrown 200 mm
    out = S6.despike(X, g, F)
    assert np.linalg.norm(out[12] - g[12]) < 0.01


def test_the_receipt_max_tolerance_is_enforced(tmp_path):
    npz = tmp_path / "p.npz"
    np.savez(npz, V=np.zeros((3, 3), np.float32), F=np.array([0, 1, 2], np.int32))
    r = {"schema": "af-derivation-receipt/1", "kind": "SOURCE_SURFACE_RETOPOLOGY", "source_sha256": "a" * 64, "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
         "correspondence": {"p95_mm": 1.4, "tolerance_mm": 1.5, "max_mm": 5.8, "max_tolerance_mm": 4.0}}
    (tmp_path / "p.derivation.json").write_text(json.dumps(r), encoding="utf-8")
    assert any("max" in x for x in WG.verify_piece(npz))
    r["correspondence"]["max_mm"] = 3.9
    (tmp_path / "p.derivation.json").write_text(json.dumps(r), encoding="utf-8")
    assert WG.verify_piece(npz) == []


def test_the_garment_source_is_never_the_beeruz_master():
    reg = json.loads((S6.REPO / "contracts/pipeline/writer-gate.json").read_text(encoding="utf-8"))
    assert reg["scripts"]["tools/phase/s6_garment_derive.py"]["class"] == "visible_geometry"
    assert not WG.banned_source_problems(S6.ANCHORS)
