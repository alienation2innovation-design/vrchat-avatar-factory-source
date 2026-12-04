"""Rest-form restoration, the Blender-free half (`factory.limbs.restore`,
`factory.limbs.proofs`): the region rule, the hop margin and its
smoothstep, the derived cap, the move application with its two refusals,
and the freeze proofs -- each on a mesh whose answer is known in closed
form. Nothing here opens a file."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import proofs, restore
from limb_meshes import cylinder

# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------


def test_similarity_reads_linear_and_offset_and_round_trips():
    L = 0.15 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    doc = {"linear": L.tolist(), "offset": [0.5, -0.1, 0.9],
           "scale_source_units_to_m": 0.15}
    sim = restore.similarity_from_registration(doc)
    assert sim.scale == pytest.approx(0.15)
    assert sim.reflected is False
    src = np.array([[1.0, 2.0, 3.0], [-4.0, 0.5, 6.0]])
    cand = sim.to_candidate(src)
    assert np.allclose(cand[0], L @ src[0] + doc["offset"])
    assert np.allclose(sim.to_source(cand), src)


def test_similarity_reports_a_reflection_from_the_determinant():
    L = 0.15 * np.diag([1.0, 1.0, -1.0])
    sim = restore.similarity_from_registration({"linear": L.tolist(), "offset": [0, 0, 0]})
    assert sim.reflected is True
    assert sim.scale == pytest.approx(0.15)


@pytest.mark.parametrize("doc", [
    {"offset": [0, 0, 0]},
    {"linear": [[1, 0], [0, 1]], "offset": [0, 0]},
    {"linear": np.zeros((3, 3)).tolist(), "offset": [0, 0, 0]},
    {"linear": np.eye(3).tolist(), "offset": [0, 0, 0], "scale_source_units_to_m": 0.5},
])
def test_malformed_or_self_contradicting_registration_is_refused(doc):
    with pytest.raises(restore.RestoreError):
        restore.similarity_from_registration(doc)


# --------------------------------------------------------------------------
# region: core, hops, weights
# --------------------------------------------------------------------------

def strip_mesh(n_cols=9, n_rows=3):
    """A flat strip of quads split into triangles: vertex (c, r) at x=c,
    y=r. Column c's hop distance from a core column is |c - c_core|."""
    verts, faces = [], []
    for r in range(n_rows):
        for c in range(n_cols):
            verts.append((float(c), float(r), 0.0))
    idx = lambda c, r: r * n_cols + c                                 # noqa: E731
    for r in range(n_rows - 1):
        for c in range(n_cols - 1):
            faces.append((idx(c, r), idx(c + 1, r), idx(c + 1, r + 1)))
            faces.append((idx(c, r), idx(c + 1, r + 1), idx(c, r + 1)))
    return np.array(verts), np.array(faces, dtype=np.int64), idx


def test_core_needs_dominance_and_station_both():
    dominant = np.array([True, True, True, False])
    station = np.array([0.5, -0.1, 1.0, 0.5])
    core = restore.core_mask(dominant, station)
    # digit-dominated (last) and proximal of the origin plane (second) are out
    assert core.tolist() == [True, False, True, False]


def test_hop_counts_walk_mesh_edges_and_stop_at_the_margin():
    V, F, idx = strip_mesh(n_cols=9, n_rows=2)
    edges = restore.edges_from_faces(F)
    core = np.zeros(len(V), dtype=bool)
    core[[idx(4, 0), idx(4, 1)]] = True
    hops = restore.hop_counts(core, edges, max_hops=2)
    for c in range(9):
        expect = abs(c - 4) if abs(c - 4) <= 2 else -1
        assert hops[idx(c, 0)] == expect, (c, hops[idx(c, 0)])
    labels = restore.classify(hops)
    assert labels[idx(4, 0)] == restore.CORE
    assert labels[idx(6, 0)] == restore.MARGIN
    assert labels[idx(7, 0)] == restore.FROZEN


def test_margin_weights_are_one_smoothstep_zero():
    hops = np.array([0, 1, 2, -1])
    w = restore.margin_weights(hops, margin_rings=2)
    assert w[0] == 1.0
    assert w[1] == pytest.approx(1.0 - (3 * (1 / 3) ** 2 - 2 * (1 / 3) ** 3))
    assert w[2] == pytest.approx(1.0 - (3 * (2 / 3) ** 2 - 2 * (2 / 3) ** 3))
    assert w[3] == 0.0
    assert w[0] > w[1] > w[2] > w[3]


def test_diagonal_edges_do_not_shortcut_the_hop_count():
    """A triangle strip has diagonals; a hop is still one mesh edge, so a
    vertex two columns away is two hops even with the diagonal present."""
    V, F, idx = strip_mesh(n_cols=5, n_rows=2)
    core = np.zeros(len(V), dtype=bool)
    core[idx(0, 0)] = True
    hops = restore.hop_counts(core, restore.edges_from_faces(F), max_hops=4)
    assert hops[idx(1, 1)] == 1          # the diagonal reaches it in one hop
    assert hops[idx(2, 0)] == 2
    assert hops[idx(2, 1)] == 2


# --------------------------------------------------------------------------
# normals and cap
# --------------------------------------------------------------------------

def test_cylinder_vertex_normals_are_radial():
    V, F = cylinder(30.0, 100.0, n_around=32, n_along=5, caps=False)
    N = restore.vertex_normals(V, F)
    radial = V.copy()
    radial[:, 2] = 0.0
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    dots = np.abs((N * radial).sum(axis=1))
    assert dots.min() > 0.99


def test_cap_is_twice_the_core_p95_and_records_its_derivation():
    hits = np.array([1.0, -1.5, 2.0, np.nan, 40.0, 0.5])
    core = np.array([True, True, True, True, False, True])   # the 40 is a margin hit
    cap = restore.derive_cap(hits, core)
    p95 = np.percentile([1.0, 1.5, 2.0, 0.5], 95)
    assert cap.value == pytest.approx(2.0 * p95)
    assert cap.derivation["source"] == "derived"
    assert cap.derivation["core_hits"] == 4
    assert cap.derivation["cap_over_p95"] == restore.CAP_OVER_P95


def test_supplied_cap_is_recorded_as_supplied_beside_the_derived_one():
    hits = np.array([1.0, 1.0, 1.0])
    cap = restore.derive_cap(hits, np.ones(3, bool), supplied=0.004)
    assert cap.value == 0.004
    assert cap.derivation["source"] == "supplied"
    assert cap.derivation["derived"] == pytest.approx(2.0)


def test_cap_with_no_core_hit_is_refused():
    with pytest.raises(restore.RestoreError, match="no cap can be derived"):
        restore.derive_cap(np.array([np.nan, 3.0]), np.array([True, False]))
    with pytest.raises(restore.RestoreError):
        restore.derive_cap(np.array([1.0]), np.array([True]), supplied=-1.0)


# --------------------------------------------------------------------------
# moves: application, freeze, refusals
# --------------------------------------------------------------------------

def _tube_case(gap=0.002):
    """A cylinder whose middle rows are the core; every core vertex has a
    signed hit of `gap` outward. Returns everything plan_moves needs."""
    V, F = cylinder(0.030, 0.100, n_around=24, n_along=10, caps=False)
    N = restore.vertex_normals(V, F)
    z = V[:, 2]
    core = (z > 0.035) & (z < 0.065)                   # rows at z = 0.04, 0.05, 0.06
    hops = restore.hop_counts(core, restore.edges_from_faces(F), 2)
    w = restore.margin_weights(hops, 2)
    hits = np.full(len(V), np.nan)
    hits[hops >= 0] = gap
    return V, F, N, core, hops, w, hits


def test_core_moves_by_its_gap_margin_fades_frozen_is_bit_identical():
    V, F, N, core, hops, w, hits = _tube_case(gap=0.002)
    cap = restore.derive_cap(hits, core)
    assert cap.value == pytest.approx(0.004)
    plan = restore.plan_moves(V, N, hits, w, core, cap)
    assert plan.refusals == ()
    r_before = np.linalg.norm(V[:, :2], axis=1)
    r_after = np.linalg.norm(plan.moved[:, :2], axis=1)
    assert np.allclose(r_after[core] - r_before[core], 0.002, atol=1e-9)
    m1, m2 = hops == 1, hops == 2
    assert np.allclose(r_after[m1] - r_before[m1], 0.002 * w[m1][0], atol=1e-9)
    assert np.allclose(r_after[m2] - r_before[m2], 0.002 * w[m2][0], atol=1e-9)
    assert 0.0 < w[m2][0] < w[m1][0] < 1.0
    frozen = hops < 0
    assert frozen.any()
    assert restore.frozen_rows_changed(V, plan.moved, frozen) == 0
    assert restore.changed_vertex_count(V, frozen, plan.moved) == 0
    assert plan.stats["vertices_moved"] == int((hops >= 0).sum())
    assert plan.stats["move_abs"]["max"] == pytest.approx(0.002)
    assert plan.stats["moves_over_cap"] == 0


def test_a_frozen_vertex_that_moves_is_counted_exactly():
    V, F, N, core, hops, w, hits = _tube_case()
    cap = restore.derive_cap(hits, core)
    plan = restore.plan_moves(V, N, hits, w, core, cap)
    tampered = plan.moved.copy()
    i = int(np.flatnonzero(hops < 0)[0])
    tampered[i, 0] += 1e-12                              # below any tolerance anyone would type
    assert restore.frozen_rows_changed(V, tampered, hops < 0) == 1
    assert restore.changed_vertex_count(V, hops < 0, tampered) == 1


def test_changed_vertex_count_is_index_free():
    V, F, N, core, hops, w, hits = _tube_case()
    frozen = hops < 0
    shuffled = V[np.random.default_rng(1).permutation(len(V))]
    assert restore.changed_vertex_count(V, frozen, shuffled) == 0
    with pytest.raises(restore.RestoreError):
        restore.frozen_rows_changed(V, V[:-1], frozen[:-1])


def test_a_move_over_the_cap_is_refused_not_clamped():
    V, F, N, core, hops, w, hits = _tube_case(gap=0.002)
    i = int(np.flatnonzero(core)[0])
    hits[i] = 0.005                                       # one core vertex beyond 2 x p95
    cap = restore.derive_cap(hits, core)
    assert cap.value < 0.005
    plan = restore.plan_moves(V, N, hits, w, core, cap)
    assert any("more than the cap" in r for r in plan.refusals)
    assert plan.stats["moves_over_cap"] == 1
    # nothing was clamped: the planned move IS the hit
    assert plan.displacement[i] == pytest.approx(0.005)


def test_too_many_core_vertices_without_a_hit_is_refused():
    V, F, N, core, hops, w, hits = _tube_case(gap=0.002)
    idx = np.flatnonzero(core)
    n_missing = int(np.ceil(0.06 * len(idx)))
    hits[idx[:n_missing]] = np.nan
    cap = restore.derive_cap(hits, core)
    plan = restore.plan_moves(V, N, hits, w, core, cap)
    assert any("no source hit within" in r for r in plan.refusals)
    assert plan.stats["core_missing"] == n_missing
    # a hit beyond 3 x cap counts as missing too, and is also over the cap
    hits2 = hits.copy()
    hits2[idx[:n_missing]] = 10.0 * cap.value
    plan2 = restore.plan_moves(V, N, hits2, w, core, cap)
    assert plan2.stats["core_missing"] == n_missing
    assert plan2.stats["moves_over_cap"] == n_missing


def test_a_small_missing_fraction_moves_nothing_there_and_passes():
    V, F, N, core, hops, w, hits = _tube_case(gap=0.002)
    idx = np.flatnonzero(core)
    hits[idx[0]] = np.nan                                  # 1 of 72 core vertices
    cap = restore.derive_cap(hits, core)
    plan = restore.plan_moves(V, N, hits, w, core, cap)
    assert plan.refusals == ()
    assert plan.displacement[idx[0]] == 0.0
    assert np.array_equal(plan.moved[idx[0]], V[idx[0]])


def test_face_centroid_offsets_cover_touched_faces_only():
    V, F, N, core, hops, w, hits = _tube_case(gap=0.002)
    cap = restore.derive_cap(hits, core)
    plan = restore.plan_moves(V, N, hits, w, core, cap)
    moved = plan.displacement != 0.0
    offs = restore.face_centroid_offsets(F, V, plan.moved, moved)
    touched = moved[F].any(axis=1)
    assert len(offs) == int(touched.sum())
    assert max(offs) <= 0.002 + 1e-9
    assert restore.face_centroid_offsets(F, V, V, np.zeros(len(V), bool)) == []


# --------------------------------------------------------------------------
# proofs over a host-shaped mesh stub
# --------------------------------------------------------------------------

class _Seq(list):
    def foreach_get(self, attr, out):
        vals = np.asarray([getattr(x, attr) for x in self]).reshape(-1)
        out[:] = vals


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _stub_mesh(uv_shift=0.0, material=1):
    verts = _Seq([_Obj(index=i, co=(float(i), 0.0, 0.0),
                       groups=[_Obj(group=0, weight=1.0)]) for i in range(3)])
    loops = _Seq([_Obj(vertex_index=i) for i in range(3)])
    polys = _Seq([_Obj(material_index=material, loop_indices=[0, 1, 2])])
    uvd = _Seq([_Obj(uv=(0.0 + uv_shift, 0.0)), _Obj(uv=(1.0 + uv_shift, 0.0)),
                _Obj(uv=(0.0 + uv_shift, 1.0))])
    layer = _Obj(name="UVMap", data=uvd)
    layers = _Seq([layer])
    layers.active = layer
    return _Obj(vertices=verts, loops=loops, polygons=polys, uv_layers=layers,
                materials=[_Obj(name="skin"), _Obj(name="cloth")], shape_keys=None)


def test_uv_census_counts_faces_by_slot_and_degenerate_area():
    c = proofs.uv_census(_stub_mesh())
    assert c["faces_by_material"] == {"cloth": 1}
    assert c["degenerate_uv_faces"] == 0
    assert c["faces_on_empty_slot"] == 0
    assert c["material_slots"] == ["skin", "cloth"]
    me = _stub_mesh()
    for d in me.uv_layers.active.data:
        d.uv = (0.2, 0.2)
    assert proofs.uv_census(me)["degenerate_uv_faces"] == 1
    assert proofs.uv_census(_stub_mesh(material=7))["faces_on_empty_slot"] == 1


def test_attribute_digests_name_the_attribute_that_changed():
    a = proofs.attribute_digests(_stub_mesh(), ["Hand"])
    same = proofs.attribute_digests(_stub_mesh(), ["Hand"])
    assert proofs.changed_attributes(a, same) == []
    assert a["shape_keys"] == proofs.NO_SHAPE_KEYS
    uv = proofs.attribute_digests(_stub_mesh(uv_shift=0.01), ["Hand"])
    assert proofs.changed_attributes(a, uv) == ["uv:UVMap"]
    mat = proofs.attribute_digests(_stub_mesh(material=0), ["Hand"])
    assert proofs.changed_attributes(a, mat) == ["material_index"]
    grp = proofs.attribute_digests(_stub_mesh(), ["Hand", "Index"])
    assert proofs.changed_attributes(a, grp) == ["vertex_groups"]
    # coordinates are deliberately not an attribute here
    assert "co" not in a and "coordinates" not in a
