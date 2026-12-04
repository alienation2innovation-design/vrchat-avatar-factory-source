"""Deterministic exact-source fallback of the generic carrier derive: it fires only for a PERSISTENT unexplained face after the declared rounds, keeps the source triangles under that face exactly, never changes a threshold,
leaves unrelated areas simplifiable, stops at material / UV-island / component / layer boundaries, refuses an excessive area, and cannot clear an instrument defect.  Synthetic meshes; no avatar, no Blender."""
import numpy as np
import pytest

from factory.carrier import qem as Q
from factory.carrier import source_geometry as WB
from tools import source_preserving_carrier as SC

N = 24                                            # grid of N x N cells, 2 triangles each, in the z = 0 plane


def grid():
    idx = lambda i, j: i * (N + 1) + j
    P = np.array([[i * 1e-3, j * 1e-3, 0.0] for i in range(N + 1) for j in range(N + 1)])
    F = []
    for i in range(N):
        for j in range(N):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            F += [[a, b, c], [a, c, d]]
    return P, np.array(F, np.int64)


def footprint_fn_for(P, F):
    tri = P[F]

    def fn(points, normals):
        out = np.full(len(points), -1, np.int64)
        for k, p in enumerate(points):
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            v0, v1, v2 = b - a, c - a, p - a
            d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
            d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
            den = d00 * d11 - d01 * d01
            u = (d11 * d20 - d01 * d21) / den
            w = (d00 * d21 - d01 * d20) / den
            inside = np.nonzero((u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9))[0]
            if len(inside):
                out[k] = inside[0]
        return out
    return fn


def attrs(F, island=None, comp=None, mat=None, layer=None):
    z = np.zeros(len(F), np.int64)
    d = {"uv_island": z if island is None else island, "component": z if comp is None else comp, "material": z if mat is None else mat}
    if layer is not None:
        d["semantic_layer"] = layer
    return d


def big_face():
    """A candidate triangle three cells wide, covering many source triangles."""
    return np.array([[[4e-3, 4e-3, 0], [10e-3, 4e-3, 0], [4e-3, 10e-3, 0]]]), np.array([[0, 0, 1.0]])


def test_the_patch_is_every_source_triangle_under_the_violating_face_and_nothing_else():
    P, F = grid()
    pos, nrm = big_face()
    patch = SC.fallback_patch(pos, nrm, footprint_fn_for(P, F), F, attrs(F), max_fraction=0.2)
    under = set(patch["rows"].tolist())
    assert 20 <= len(under) < 0.1 * len(F)
    assert set(np.unique(F[patch["rows"]]).tolist()) == set(patch["vertices"].tolist())
    far = np.array([i for i in range(len(F)) if P[F[i]].mean(0)[0] > 18e-3])
    assert not under & set(far.tolist()), "an unrelated area is not retained"


def test_the_retained_patch_is_source_identical_and_unrelated_areas_stay_simplifiable():
    P, F = grid()
    pos, nrm = big_face()
    patch = SC.fallback_patch(pos, nrm, footprint_fn_for(P, F), F, attrs(F), max_fraction=0.2)
    cuv = P[F][:, :, :2]
    cn = np.tile(np.array([0, 0, 1.0]), (len(F), 3, 1))
    locked = Q.boundary_locks(F, len(P))
    base = Q.decimate(P, F, cuv, cn, locked.copy(), target_faces=1, eps_mm=0.5)
    locked[patch["vertices"]] = True
    out = Q.decimate(P, F, cuv, cn, locked, target_faces=1, eps_mm=0.5)
    keys = {SC.face_key(f) for f in out["F"]}
    assert all(SC.face_key(F[r]) in keys for r in patch["rows"]), "every source triangle of the patch survives exactly"
    assert out["faces_out"] < 0.6 * len(F), "everything outside the patch is still simplified"
    assert out["faces_out"] >= base["faces_out"]


def history_with(keys_prev, keys_last):
    return [{"round": 2, "unexplained_face_keys": [list(k) for k in keys_prev]}, {"round": 3, "unexplained_face_keys": [list(k) for k in keys_last]}]


def final_for(P, F, bad_idx):
    out_F = F.copy()
    bad = np.zeros(len(F), bool)
    bad[bad_idx] = True
    return {"Fw": out_F, "pos": P[out_F], "nrm": np.tile([0, 0, 1.0], (len(F), 1)), "bad": bad}


def test_a_persistent_two_face_defect_activates_exact_source_retention_without_touching_a_threshold():
    P, F = grid()
    bad_idx = [100, 101]
    keys = [SC.face_key(F[i]) for i in bad_idx]
    final = final_for(P, F, bad_idx)
    before = (WB.SHADE_DEG, WB.SHADE_NB_MM, SC.MATCH_M, SC.CREASE_DEG, SC.MEASURE_ROUNDS)
    seen = {}

    def trial(detail):
        seen["detail"] = detail.copy()
        still = [i for i in bad_idx if not detail[F[i]].all()]
        bad = np.zeros(len(F), bool)
        bad[still] = True
        return {"Fw": F, "bad": bad, "record": {"round": 4, "unexplained_colour": 0, "unexplained_shading": len(still), "triangles": len(F), "detail_pins": int(detail.sum())}}
    r = SC.exact_source_fallback(final, history_with(keys, keys), np.zeros(len(P), bool), footprint_fn_for(P, F), F, attrs(F), trial, max_fraction=0.05, allow_unenforced_semantic_boundary=True)
    assert r["entry"]["unexplained_shading"] == 0 and not r["instrument_defect_suspected"]
    assert r["detail"][F[bad_idx]].all() and r["detail"].sum() < 0.1 * len(P)
    assert r["entry"]["fallback"]["persistent_faces"] == 2
    assert before == (WB.SHADE_DEG, WB.SHADE_NB_MM, SC.MATCH_M, SC.CREASE_DEG, SC.MEASURE_ROUNDS), "no acceptance threshold moved"


def test_a_defect_that_did_not_persist_does_not_trigger_retention():
    P, F = grid()
    final = final_for(P, F, [100])
    with pytest.raises(SC.FallbackRefused) as e:
        SC.exact_source_fallback(final, history_with([SC.face_key(F[7])], [SC.face_key(F[100])]), np.zeros(len(P), bool), footprint_fn_for(P, F), F, attrs(F), lambda d: None, allow_unenforced_semantic_boundary=True)
    assert e.value.code == "NOT_PERSISTENT"


@pytest.mark.parametrize("kind", ["uv_island", "component", "material", "semantic_layer"])
def test_each_boundary_stops_the_patch_by_refusing(kind):
    P, F = grid()
    pos, nrm = big_face()
    fp = footprint_fn_for(P, F)
    rows_under = np.unique(fp(np.array([[5e-3, 5e-3, 0], [7e-3, 5e-3, 0], [5e-3, 7e-3, 0]]), None))
    lab = np.zeros(len(F), np.int64)
    lab[rows_under[0]] = 1                       # one triangle under the face belongs to another island / component / material / layer
    kw = {"uv_island": "island", "component": "comp", "material": "mat", "semantic_layer": "layer"}[kind]
    with pytest.raises(SC.FallbackRefused) as e:
        SC.fallback_patch(pos, nrm, fp, F, attrs(F, **{kw: lab}), max_fraction=0.5)
    assert e.value.code == f"BOUNDARY_{kind.upper()}"


def test_growth_to_connect_a_footprint_never_crosses_a_boundary():
    P, F = grid()
    # two source triangles separated by one ring of triangles
    a = 0
    ring = np.unique(np.concatenate([np.nonzero((F == v).any(1))[0] for v in F[a]]))
    far = int(np.nonzero(~np.isin(np.arange(len(F)), ring) & np.isin(np.arange(len(F)), np.concatenate([np.nonzero((F == v).any(1))[0] for v in np.unique(F[ring])])))[0][0])

    def fp(points, normals):
        out = np.full(len(points), a, np.int64)
        out[1::2] = far
        return out
    pos = np.array([[[0, 0, 0], [1e-3, 0, 0], [0, 1e-3, 0]]])
    nrm = np.array([[0, 0, 1.0]])
    ok = SC.fallback_patch(pos, nrm, fp, F, attrs(F), max_fraction=0.5)
    assert len(ok["rows"]) > 2 and ok["growth_steps"] >= 1
    isl = np.zeros(len(F), np.int64)
    isl[np.setdiff1d(ring, [a])] = 1             # the ring that would connect them is another UV island
    isl[far] = 0
    with pytest.raises(SC.FallbackRefused) as e:
        SC.fallback_patch(pos, nrm, fp, F, attrs(F, island=isl), max_fraction=0.5)
    assert e.value.code in ("PATCH_NOT_CONNECTED", "BOUNDARY_UV_ISLAND")


def test_an_excessive_retained_area_refuses_instead_of_silently_preserving_a_large_region():
    P, F = grid()
    pos, nrm = big_face()
    with pytest.raises(SC.FallbackRefused) as e:
        SC.fallback_patch(pos, nrm, footprint_fn_for(P, F), F, attrs(F), max_fraction=0.001)
    assert e.value.code == "EXCESSIVE_AREA"


def test_a_detector_or_instrument_defect_cannot_be_cleared_by_source_retention():
    P, F = grid()
    bad_idx = [100, 101]
    keys = [SC.face_key(F[i]) for i in bad_idx]

    def trial(detail):                           # the detector rejects these faces even though they are now exact source triangles
        bad = np.zeros(len(F), bool)
        bad[bad_idx] = True
        return {"Fw": F, "bad": bad, "record": {"round": 4, "unexplained_colour": 0, "unexplained_shading": 2, "triangles": len(F), "detail_pins": int(detail.sum())}}
    r = SC.exact_source_fallback(final_for(P, F, bad_idx), history_with(keys, keys), np.zeros(len(P), bool), footprint_fn_for(P, F), F, attrs(F), trial, max_fraction=0.05, allow_unenforced_semantic_boundary=True)
    assert r["instrument_defect_suspected"] and r["entry"]["unexplained_shading"] == 2
    assert r["entry"]["fallback"]["source_identical_still_unexplained"] == 2


def test_an_incomplete_derive_is_written_where_build_and_verify_never_read_it(tmp_path, monkeypatch):
    spec = SC.Spec(product="t", source_path=tmp_path / "s.glb", source_sha256="0" * 64, work_dir=tmp_path)
    for f in (spec.baseline_path, spec.face_island_path):
        f.write_bytes(b"x")
    monkeypatch.setattr(SC, "load_surface", lambda s: object())
    monkeypatch.setattr(SC, "measure_parameters", lambda S, s: {"product": "t", "source_sha256": "0" * 64})
    for left, name in ((2, "carrier-parameters.INCOMPLETE_DIAGNOSTIC.json"), (0, "carrier-parameters.json")):
        for old in tmp_path.glob("carrier-parameters*.json"):
            old.unlink()
        monkeypatch.setattr(SC, "measure_detail_pins", lambda S, s, p, log=print, left=left: (np.zeros(5, bool), [{"round": 3, "unexplained_colour": 0, "unexplained_shading": left}]))
        rec = SC.run_derive(spec, lambda *a: None)
        assert (tmp_path / name).is_file() and sorted(p.name for p in tmp_path.glob("carrier-parameters*.json")) == [name]
        assert rec["status"] == ("COMPLETE" if not left else "INCOMPLETE_DIAGNOSTIC")
