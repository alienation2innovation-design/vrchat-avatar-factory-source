"""Lesson seq 58 (event ecdc9851-ddbb-5164-8bee-4b89b5681fc0), negative.

Failure mode: the connector assembler's vertex-for-vertex weld was used
on a REDUCED hand -- 72 wrist-contour vertices for a 58-vertex seam -- and
a greedy survivor choice twisted the collar 53.9 deg, an optimal DP still
30.8 deg with 2 real crossings; the rule is a fan annulus through a
measured ring in contiguous DP arcs, the twist gate deciding.

The existing citation (`test_connector_survivor_match`) proves only that
the DP survivor pick beats greedy. These fixtures drive the real
production pieces: `canonical.pair_refusals` and
`canonical.assembly_refusals` (the weld path must refuse the recorded
shapes) and `hand_integration._bucket` / `_fan_annulus` with
`hand_attach.zip_twist` (the fan path must join 72 onto a ring without
welding, moving or dropping a vertex).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from blender_scripts.authoring.hand import hand_attach as HA
from blender_scripts.authoring.lord_z import hand_integration as HI
from factory.connector import assemble as A
from factory.connector import canonical as C

N_LOOP, N_SEAM, N_RING = 72, 58, HA.RING_POSITIONS


# --- the weld path must refuse the recorded shapes -------------------------

def _connector(count):
    return {"schema_version": "1", "region": "wrist", "side": "Left",
            "avatar": {"id": "a", "lineage": "l"}, "connector_id": "c",
            "seam_loop": {"supplied_by": "body", "vertex_count": count}}


def test_a_reduced_contour_cannot_be_welded_vertex_for_vertex():
    out = C.pair_refusals(_connector(N_SEAM), _connector(N_LOOP))
    assert any("seam vertex counts differ" in r for r in out), out


def _proof(**over):
    _mesh, proof = A.positive_control()
    proof = dict(proof)
    proof.update(over)
    return proof


def test_positive_control_the_measured_weld_proof_passes():
    assert C.assembly_refusals(_proof()) == []


def test_the_recorded_greedy_weld_is_refused_by_the_twist_gate():
    """53.9 deg, greedy survivors on the accepted P-8k rest form."""
    out = " | ".join(C.assembly_refusals(
        _proof(seam_correspondence_max_angle_deg=53.9)))
    assert "twisted" in out


def test_the_recorded_optimal_dp_weld_is_still_refused():
    """30.8 deg and 2 real crossings: the best weld is still not a join."""
    proof = _proof(seam_correspondence_max_angle_deg=30.8)
    proof["self_intersections"] = 2
    out = " | ".join(C.assembly_refusals(proof))
    assert "twisted" in out
    assert "2 self-intersections" in out


# --- the fan path joins what the weld cannot --------------------------------

class _V:
    def __init__(self, co):
        self.co = tuple(float(x) for x in co)


class _Face:
    def __init__(self, verts):
        self.verts = verts
        self.smooth = False


class _Faces:
    def __init__(self):
        self.made = []

    def new(self, verts):
        f = _Face(list(verts))
        self.made.append(f)
        return f


class _BM:
    def __init__(self):
        self.faces = _Faces()


def _ragged_loop(n=N_LOOP, seed=3):
    """An irregular, unevenly spaced wrist rim with a local switch-back --
    the shape on which nearest-angle bucketing went non-contiguous."""
    rng = np.random.default_rng(seed)
    gaps = rng.uniform(0.4, 1.6, n)
    ang = np.cumsum(gaps) / gaps.sum() * 2 * np.pi
    ang[20:23] = ang[20:23][::-1]            # locally backwards
    r = 0.030 + 0.004 * np.sin(3 * ang) + rng.uniform(-0.001, 0.001, n)
    z = 0.002 * np.cos(2 * ang)
    return [_V((r[i] * np.cos(ang[i]), r[i] * np.sin(ang[i]), z[i]))
            for i in range(n)]


def _ring(m=N_RING):
    a = np.arange(m) * 2 * np.pi / m + 0.05
    return [_V((0.033 * np.cos(t), 0.033 * np.sin(t), 0.012)) for t in a]


def _fan(loop, ring):
    R, rc, u, v, _axis = HI._ring_frame([x.co for x in ring], (0.0, 0.0, 1.0))
    ring_ang = HI._angles_about(R, rc, u, v)
    centre = np.array([x.co for x in loop]).mean(axis=0)
    arcs, _la = HI._bucket(loop, ring_ang, centre, u, v)
    bm = _BM()
    made = HI._fan_annulus(bm, [arcs[k] for k in range(len(ring))], ring)
    return arcs, made, (centre, u, v)


def _edges(faces):
    use = Counter()
    for f in faces:
        vs = f.verts
        for i in range(3):
            use[frozenset((id(vs[i]), id(vs[(i + 1) % 3])))] += 1
    return use


def test_the_fan_joins_72_onto_the_ring_without_welding_anything():
    loop, ring = _ragged_loop(), _ring()
    before = [x.co for x in loop]
    arcs, made, _frame = _fan(loop, ring)

    # every loop vertex is in exactly one CONTIGUOUS arc; none is dropped
    flat = [x for k in range(N_RING) for x in arcs[k]]
    assert sorted(map(id, flat)) == sorted(map(id, loop))
    pos = {id(x): i for i, x in enumerate(loop)}
    for k in range(N_RING):
        idx = [pos[id(x)] for x in arcs[k]]
        steps = {(b - a) % N_LOOP for a, b in zip(idx, idx[1:])}
        assert steps <= {1, N_LOOP - 1}, f"arc {k} is not contiguous: {idx}"

    # n + m triangles, none degenerate, nothing moved
    assert len(made) == N_LOOP + N_RING
    assert all(len({id(v) for v in f.verts}) == 3 for f in made)
    assert [x.co for x in loop] == before

    # a manifold annulus: loop and ring edges once, every other edge twice
    use = _edges(made)
    boundary = {frozenset((id(a), id(b))) for seq in (loop, ring)
                for a, b in zip(seq, seq[1:] + seq[:1])}
    for edge, n in use.items():
        assert n == (1 if edge in boundary else 2), (edge in boundary, n)
    assert boundary <= set(use)


def test_the_fan_twist_is_measured_and_passes_the_gate():
    loop, ring = _ragged_loop(), _ring()
    arcs, _made, (centre, u, v) = _fan(loop, ring)
    pairs = [(x.co, ring[k].co) for k in range(N_RING) for x in arcs[k]]
    systematic, _worst = HA.zip_twist(pairs, centre, u, v)
    assert systematic <= HA.TWIST_LIMIT_DEG


def test_nearest_angle_buckets_would_have_pinched_the_annulus():
    """The rejected partition, kept as the negative: bucketing each vertex
    by its NEAREST ring angle breaks contiguity on the switch-back, and
    fanning those buckets is not a manifold annulus (the bowtie at Right
    ring position 21). `_bucket` above never does this."""
    loop, ring = _ragged_loop(), _ring()
    R, rc, u, v, _axis = HI._ring_frame([x.co for x in ring], (0.0, 0.0, 1.0))
    ring_ang = HI._angles_about(R, rc, u, v)
    la = HI._angles_about([x.co for x in loop],
                          np.array([x.co for x in loop]).mean(axis=0), u, v)
    nearest = [int(np.argmin(np.abs((ring_ang - a + np.pi) % (2 * np.pi) - np.pi)))
               for a in la]
    arcs = {k: [x for x, b in zip(loop, nearest) if b == k] for k in range(N_RING)}
    made = HI._fan_annulus(_BM(), [arcs[k] for k in range(N_RING)], ring)
    use = _edges(made)
    boundary = {frozenset((id(a), id(b))) for seq in (loop, ring)
                for a, b in zip(seq, seq[1:] + seq[:1])}
    bad = [e for e, n in use.items() if n != (1 if e in boundary else 2)]
    missing = boundary - set(use)
    assert bad or missing, ("the nearest-angle fixture no longer reproduces "
                            "the pinch; it proves nothing")
