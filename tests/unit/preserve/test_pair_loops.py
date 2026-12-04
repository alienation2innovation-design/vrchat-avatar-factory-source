# tests/unit/preserve/test_pair_loops.py
import numpy as np
import pytest

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES
from tests.unit.preserve.test_project_after import _coarse_patch


def _paired():
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import partition, mesh, domainindex, loops
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    idx = domainindex.DomainIndex(V, F, part)
    states = []
    for d in (0, 1):
        Vq, Fq, faces = _coarse_patch(d, part, V, F)
        states.append(PA.operation_zero(Vq, Fq, faces, d, idx, name=part.domain_names[d]))
    merged = PA.merge_states(states)
    loop = part.loops[0]
    n = loops.resample_count(float(loops.polyline_lengths(V[loop.vertices])[-1]), 1 / 6)
    paired = PA.pair_loops(merged, loop, V, n=n, name="pair:skin|vest", index=idx, radius_m=0.5,
                           min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    return V, F, part, idx, paired, n


def test_both_rings_are_coincident_pinned_and_unshared():
    from factory.preserve import spike
    V, F, part, idx, st, n = _paired()
    pair = st.pairs[0]
    assert len(pair.ring_a) == n and len(pair.ring_b) == n
    assert np.allclose(st.V[pair.ring_a], st.V[pair.ring_b])          # coincident
    assert not set(pair.ring_a.tolist()) & set(pair.ring_b.tolist())   # never the same index
    assert (st.domain[pair.ring_a] == pair.domain_a).all() and (st.domain[pair.ring_b] == pair.domain_b).all()
    assert set(st.pinned.tolist()) >= set(pair.ring_a.tolist()) | set(pair.ring_b.tolist())
    assert spike.straddling_faces(st) == 0
    assert st.history.latest()["domain"].min() >= 0


def test_relaxing_one_domain_cannot_move_the_other_domains_ring():
    """The negative test of spec 3.4/3.7: an owner's operation never moves
    the neighbouring owner's protected boundary."""
    from blender_scripts.authoring.preserve import project_after as PA
    V, F, part, idx, st, n = _paired()
    pair = st.pairs[0]
    before_b = st.V[pair.ring_b].copy()
    before_a = st.V[pair.ring_a].copy()
    only_a = np.flatnonzero(st.domain == pair.domain_a)
    op = PA.relax_op(st.F, factor=0.25, iterations=1, max_step_m=0.02, pinned=st.pinned,
                     only=only_a)
    st2 = PA.project_after(st, "relax:a", op, idx, radius_m=0.5, min_normal_dot=0.0,
                           ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert np.array_equal(st2.V[pair.ring_b], before_b)     # bit-identical
    assert np.array_equal(st2.V[pair.ring_a], before_a)     # pinned on both sides


def test_an_op_that_moves_a_loop_vertex_is_refused():
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import refusals
    V, F, part, idx, st, n = _paired()
    victim = int(st.pairs[0].ring_b[0])

    def nudge(Vc):
        Vc[victim, 1] += 0.001
        return Vc
    with pytest.raises(refusals.Refused) as info:
        PA.project_after(st, "nudge", nudge, idx, radius_m=0.5, min_normal_dot=0.0,
                         ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert info.value.code == "INTERFACE_LOOP_MOVED" and info.value.evidence["vertices"] == [victim]


def _split_setup(patch0_V, patch0_F):
    """Domain 0 is the caller's hand-built coarse patch on x<=0.5; domain 1 is
    the source's own faces on x>=0.5 (dense along the loop x=0.5)."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import partition, mesh, domainindex, loops
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    idx = domainindex.DomainIndex(V, F, part)
    s0 = PA.operation_zero(np.asarray(patch0_V, float), np.asarray(patch0_F, np.int64),
                           partition.faces_of(part, 0), 0, idx, name="a")
    Vq, Fq, faces = _coarse_patch(1, part, V, F)
    s1 = PA.operation_zero(Vq, Fq, faces, 1, idx, name="b")
    merged = PA.merge_states([s0, s1])
    loop = part.loops[0]
    n = loops.resample_count(float(loops.polyline_lengths(V[loop.vertices])[-1]), 0.1)   # 10 samples, edge 1/9
    return V, part, idx, merged, loop, n


def _fan(boundary):
    """A triangle fan over a boundary polygon (counter-clockwise) about its centroid."""
    B = np.asarray(boundary, float)
    V = np.vstack([B, B.mean(axis=0, keepdims=True)])
    c = len(B)
    F = np.array([[i, (i + 1) % c, c] for i in range(c)], dtype=np.int64)
    return V, F


def test_a_ring_sparser_than_the_samples_gets_vertices_inserted_on_the_loop():
    """MEASURED (B0, 2026-09-12): QuadriFlow's boundary spacing is 1.2-1.4x the
    nominal edge, so a domain's ring carries FEWER vertices than the loop's
    arc-length samples. The empty samples are filled by splitting the ring's
    boundary edge at the exact sample point, inside that one domain."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import spike
    V0, F0 = _fan([[0.5, 0, 0], [0.5, 0.5, 0], [0.5, 1, 0], [-0.2, 1, 0], [-0.2, 0, 0]])   # 3 ring vertices on x=0.5
    V, part, idx, merged, loop, n = _split_setup(V0, F0)
    before = int((merged.domain == 0).sum())
    st = PA.pair_loops(merged, loop, V, n=n, name="pair", index=idx, radius_m=0.5,
                       min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    pair = st.pairs[0]
    assert len(pair.ring_a) == n and len(pair.ring_b) == n
    assert np.allclose(st.V[pair.ring_a], pair.samples) and np.allclose(st.V[pair.ring_b], pair.samples)
    assert int((st.domain == 0).sum()) == before + (n - 3)           # the empty samples were filled, in domain 0
    assert (st.domain[pair.ring_a] == 0).all()
    rows = st.history.rows()                                         # every ring vertex, inserted or not, has a domain-0 row
    assert np.isin(pair.ring_a, rows["vertex"]).all() and (rows[np.isin(rows["vertex"], pair.ring_a)]["domain"] == 0).all()
    assert spike.straddling_faces(st) == 0
    assert set(st.pinned.tolist()) >= set(pair.ring_a.tolist())
    # the patch stays a manifold surface: every boundary edge is used once
    from factory.preserve import mesh
    assert max(len(faces) for faces in mesh._edge_table(st.F).values()) <= 2


def test_a_ring_vertex_within_one_edge_of_the_loop_is_snapped():
    from blender_scripts.authoring.preserve import project_after as PA
    V0, F0 = _fan([[0.5, 0, 0], [0.38, 0.5, 0], [0.5, 1, 0], [-0.2, 1, 0], [-0.2, 0, 0]])   # 0.12 off, edge 0.2
    V, part, idx, merged, loop, n = _split_setup(V0, F0)
    st = PA.pair_loops(merged, loop, V, n=n, name="pair", index=idx, radius_m=0.5,
                       min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert len(st.pairs[0].ring_a) == n
    assert np.allclose(st.V[st.pairs[0].ring_a][:, 0], 0.5)          # nothing of domain 0 is left off the loop
    assert not (np.abs(st.V[st.domain == 0][:, 0] - 0.38) < 1e-9).any()


def test_a_boundary_that_leaves_the_loop_between_samples_is_refused():
    """A notch: a domain boundary vertex farther than MAX_RING_OFF_EDGES edges
    from the loop between two on-loop vertices is a hole at the interface,
    never stitched."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import refusals
    V0, F0 = _fan([[0.5, 0, 0], [0.5, 0.4, 0], [-0.1, 0.5, 0], [0.5, 0.6, 0], [0.5, 1, 0], [-0.2, 1, 0], [-0.2, 0, 0]])
    V, part, idx, merged, loop, n = _split_setup(V0, F0)
    with pytest.raises(refusals.Refused) as info:
        PA.pair_loops(merged, loop, V, n=n, name="pair", index=idx, radius_m=0.5,
                      min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert info.value.code == "OWNERSHIP_BOUNDARY_AMBIGUOUS" and "contiguous" in str(info.value)


def test_a_sample_whose_first_vertex_would_lose_every_face_keeps_a_surviving_vertex():
    """Amendment 4 edge case 1 (B0 run 6: 12 loops): three vertices of one
    small component all map to one sample; merging them onto the first
    leaves it without a face. The sample keeps a vertex that still has
    faces, or the stitch refuses -- never a -1 in the ring."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import spike
    V0, F0 = _fan([[0.5, 0, 0], [0.5, 0.5, 0], [0.5, 1, 0], [-0.2, 1, 0], [-0.2, 0, 0]])
    # a sliver component of domain 0 whose three vertices share sample 3 (y = 0.30-0.32)
    sliver_V = np.array([[0.5, 0.30, 0], [0.5, 0.32, 0], [0.46, 0.31, 0]])
    V0 = np.vstack([V0, sliver_V]); F0 = np.vstack([F0, [[6, 7, 8]]])
    V, part, idx, merged, loop, n = _split_setup(V0, F0)
    st = PA.pair_loops(merged, loop, V, n=n, name="pair", index=idx, radius_m=0.5,
                       min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    pair = st.pairs[0]
    assert (pair.ring_a >= 0).all() and len(pair.ring_a) == n
    assert np.allclose(st.V[pair.ring_a], pair.samples)
    assert np.isin(pair.ring_a, st.F).all()                              # every ring vertex has a face
    assert spike.straddling_faces(st) == 0


def test_a_single_vertex_ring_is_extended_along_the_loop():
    """Amendment 4 edge case 2 (B0 run 6: 6 loops): a patch touching its loop
    at ONE vertex gets the loop's samples by splitting that vertex's two
    boundary edges outward; the interface is complete and on the loop."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import spike
    V0, F0 = _fan([[0.5, 0.5, 0], [-0.2, 1, 0], [-0.2, 0, 0]])         # one boundary vertex on x = 0.5
    V, part, idx, merged, loop, n = _split_setup(V0, F0)
    st = PA.pair_loops(merged, loop, V, n=n, name="pair", index=idx, radius_m=0.5,
                       min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    pair = st.pairs[0]
    assert len(pair.ring_a) == n and np.allclose(st.V[pair.ring_a], pair.samples)
    assert (st.domain[pair.ring_a] == 0).all() and spike.straddling_faces(st) == 0


def test_a_sample_whose_component_collapses_is_recorded_and_left_to_the_fill():
    """The collapse itself, in isolation: three vertices of one triangle
    component map to one sample; the merge leaves no face, so the sample
    keeps no vertex, the state log records it, and nothing is -1."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve.correspondence import History
    V = np.array([[0.5, 0.30, 0], [0.5, 0.32, 0], [0.46, 0.31, 0],       # the sliver
                  [0.5, 0.6, 0], [0.5, 0.8, 0], [0.2, 0.7, 0]], float)   # a separate triangle
    F = np.array([[0, 1, 2], [3, 4, 5]])
    st = PA.ProjectedState(V=V, F=F, owner_face=np.zeros(2, np.int64), origin_face=np.zeros(6, np.int64),
                           domain=np.zeros(6, np.int64), history=History())
    st.history.append(0, np.arange(6), np.zeros(6, np.int64), np.tile([1.0, 0, 0], (6, 1)), np.zeros(6, np.int64),
                      np.zeros(6), np.zeros(6))
    kept, slots = PA._collapse_within_ring(st, np.array([0, 1, 2, 3, 4]), np.array([3, 3, 3, 5, 7]))
    assert slots.tolist() == [5, 7] and (kept >= 0).all()
    assert len(st.F) == 1 and len(st.V) == 3                             # the sliver is gone, the triangle intact
    assert st.log[-1]["collapsed_samples"] == [3]


def test_a_hole_smaller_than_the_sample_spacing_is_a_typed_refusal_not_a_closed_seam():
    """B0 run 9, `strand cloth|skin|13`: a closed 52 mm loop round a skin
    island; the cloth remesh's hole had so few ring vertices that merging
    them onto the loop's samples closed the hole into interior edges, and
    the run end then had "0 outward boundary edges". The merge must refuse
    with the loop and the domain, so the ladder can refine that region."""
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import partition, mesh, domainindex, loops, refusals
    from tests.unit.preserve.test_partition import RULES
    V, F = _grid(5, 5)
    c = mesh.face_centroids(V, F)
    island = (c[:, 0] > 0.25) & (c[:, 0] < 0.75) & (c[:, 1] > 0.25) & (c[:, 1] < 0.75)     # the central 2x2 cells
    fc = np.where(island, 1, 0)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    idx = domainindex.DomainIndex(V, F, part)
    states = []
    for d in (0, 1):
        faces = partition.faces_of(part, d)
        used = np.unique(F[faces])
        remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
        states.append(PA.operation_zero(V[used] + np.array([0, 0, 0.005]), remap[F[faces]], faces, d, idx, name=str(d)))
    merged = PA.merge_states(states)
    loop = part.loops[0]
    assert loop.closed
    n = loops.resample_count(float(loops.polyline_lengths(np.vstack([V[loop.vertices], V[loop.vertices][:1]]))[-1]), 1.0)  # 2 samples for 8 ring vertices
    with pytest.raises(refusals.Refused) as info:
        PA.pair_loops(merged, loop, V, n=n, name="pair", index=idx, radius_m=0.5,
                      min_normal_dot=0.0, ambiguity_margin_m=1e-3, tolerance_m=1e-9)
    assert info.value.code == "OWNERSHIP_BOUNDARY_AMBIGUOUS" and "closed" in str(info.value)
    assert info.value.evidence["loop_id"] == loop.loop_id and info.value.evidence["domain"] in (0, 1)
