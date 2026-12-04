"""`handweb` -- the thumb-little web repair operator.

WHAT THESE TESTS ARE FOR. The writer's promises are geometric and
topological, and every one of them is checkable without Blender:

  * the region is DERIVED from topology and never from a vertex list;
  * the crease is a signed in-plane radial move on ONE loop and nothing
    else moves;
  * a loop that is not one closed cycle is reported as such rather than
    silently returned as a partial ring;
  * the optional skinning ramp refuses to write at or above the 0.35 cut.

They are deliberately NEGATIVE where it matters: each fixture is shaped
so that a lazier implementation would pass a positive assertion. A test
that only checks "the ten vertices came back" passes just as happily
against a hard-coded list.
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.hand import handweb as hw


# ---------------------------------------------------------------------
# A synthetic two-ring band, built the way the candidate's is: two
# coaxial circles of N vertices joined by quads. Nothing here is copied
# from the mesh -- if the derivation only works on real ids, it fails.
# ---------------------------------------------------------------------

def band(n=10, r_lo=12.5911, r_hi=12.2347, pitch=3.1714, extra_rings=1):
    """(faces, position, region_of) for a lathe tube of `2+2*extra` rings.

    Ring 0 .. is ulnar-labelled, the last two are thumb-labelled, so the
    label boundary sits in the middle of a smooth tube exactly as it does
    on the candidate.
    """
    rings, position, region_of = [], {}, {}
    radii = ([r_lo + pitch * 0.1 * (extra_rings - i)
              for i in range(extra_rings)] + [r_lo, r_hi]
             + [r_hi - pitch * 0.1 * (i + 1) for i in range(extra_rings)])
    labels = (["little"] * (extra_rings + 1) + ["thumb"]
              + ["thumb"] * extra_rings)
    vid = 0
    for k, (radius, label) in enumerate(zip(radii, labels)):
        ring = []
        for i in range(n):
            theta = 2.0 * math.pi * i / n
            position[vid] = (radius * math.cos(theta) / 1000.0,
                             radius * math.sin(theta) / 1000.0,
                             k * pitch / 1000.0)
            region_of[vid] = label
            ring.append(vid)
            vid += 1
        rings.append(ring)
    faces = []
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            faces.append((a[i], a[j], b[j], b[i]))
    return faces, position, region_of, rings


def test_the_band_is_derived_from_topology_not_from_ids():
    """The bridge is where two digit labels meet, and only there."""
    faces, position, region_of, rings = band()
    bridges = hw.bridging_faces(faces, region_of)
    assert len(bridges) == 10
    # Exactly the strip between the last `little` ring and the first
    # `thumb` ring -- not the strips on either side of it.
    assert {v for f in bridges for v in f} == set(rings[1]) | set(rings[2])


def test_a_face_touching_only_one_digit_is_not_a_bridge():
    """A NEGATIVE fixture: an all-`little` tube has no bridge at all."""
    faces, position, region_of, _ = band()
    region_of = {v: "little" for v in region_of}
    assert hw.bridging_faces(faces, region_of) == []


def test_a_palm_face_is_not_a_second_digit():
    """`palm` must not count toward "two or more distinct digits"."""
    faces, position, region_of, rings = band()
    for v in rings[2] + rings[3]:
        region_of[v] = "palm"
    assert hw.bridging_faces(faces, region_of) == []


def test_each_loop_closes_and_the_two_do_not_mix():
    faces, position, region_of, rings = band()
    edges = hw.edges_of(faces)
    bridges = hw.bridging_faces(faces, region_of)
    in_bridge = {v for f in bridges for v in f}
    for label, expected in (("thumb", rings[2]), ("little", rings[1])):
        seed = {v for f in bridges for v in f
                if region_of.get(v) == label}
        got = hw.close_under_edges(
            seed, edges,
            lambda v, label=label: (region_of.get(v) == label
                                    and v in in_bridge))
        order, closed = hw.order_loop(got, edges)
        assert closed is True
        assert sorted(order) == sorted(expected)


def test_a_broken_ring_is_reported_not_returned_as_a_loop():
    """NEGATIVE: drop one edge and the walk must refuse to call it a ring.

    A partial ring returned without a flag is how a derived "loop"
    quietly becomes a vertex list again.
    """
    faces, position, region_of, rings = band()
    edges = hw.edges_of(faces)
    a, b = rings[1][0], rings[1][1]
    edges[a].discard(b)
    edges[b].discard(a)
    order, closed = hw.order_loop(set(rings[1]), edges)
    assert closed is False


def test_the_generated_rings_are_planar_and_evenly_spaced():
    """The fixture reproduces the property the candidate actually has."""
    faces, position, region_of, rings = band()
    centres = []
    for ring in rings:
        origin, _, residual = hw.loop_axis(ring, position)
        assert residual < 1e-12
        centres.append(origin)
    gaps = [hw._norm(hw._sub(b, a)) for a, b in zip(centres, centres[1:])]
    assert max(gaps) - min(gaps) < 1e-12


def test_the_crease_moves_only_its_own_loop():
    faces, position, region_of, rings = band()
    moved = hw.crease_field(rings[1], position, -1.2)
    assert set(moved) == set(rings[1])
    for ring in (rings[0], rings[2], rings[3]):
        assert not (set(moved) & set(ring))


def test_the_crease_is_inward_and_in_plane():
    """Negative amplitude shrinks the radius by exactly that much, and
    the loop stays in its own plane -- a displacement that also moved
    along the ring axis would change the band length silently."""
    faces, position, region_of, rings = band()
    origin, normal, _ = hw.loop_axis(rings[1], position)
    moved = hw.crease_field(rings[1], position, -1.2)
    for v, d in moved.items():
        assert abs(hw._norm(d) * 1000.0 - 1.2) < 1e-9
        assert abs(hw._dot(d, normal)) < 1e-12
        before = hw._norm(hw._sub(position[v], origin))
        after = hw._norm(hw._sub(hw._add(position[v], d), origin))
        assert after < before
        assert abs((before - after) * 1000.0 - 1.2) < 1e-9


def test_a_positive_crease_is_the_opposite_displacement():
    """Sign is load-bearing: outward measured four times worse."""
    faces, position, region_of, rings = band()
    inward = hw.crease_field(rings[1], position, -1.0)
    outward = hw.crease_field(rings[1], position, 1.0)
    for v in inward:
        assert all(abs(a + b) < 1e-15
                   for a, b in zip(inward[v], outward[v]))


def test_a_zero_crease_moves_nothing_at_all():
    """The no-change control has to be a control."""
    faces, position, region_of, rings = band()
    assert hw.crease_field(rings[1], position, 0.0) == {}


def test_the_label_floor_is_dominant_influence_not_topology():
    """A ring of the thumb's own shaft labels `little` when the little
    chain carries it -- which is the candidate's actual defect, and the
    reason the label must never be read as anatomy."""
    row = {"LeftLittleProximal": 0.7967, "LeftThumbProximal": 0.1858,
           "LeftLittleIntermediate": 0.0169, "LeftHand": 0.0006}
    assert hw.label_of(row, "Left") == "little"


def test_a_row_under_the_floor_gets_no_label():
    """NEGATIVE: 0.4 on every chain is not a dominant influence."""
    row = {"LeftLittleProximal": 0.4, "LeftThumbProximal": 0.4,
           "LeftHand": 0.2}
    assert hw.label_of(row, "Left") is None


def test_the_ramp_refuses_to_write_at_or_above_the_cut():
    """The 0.35 cut is an acceptance rule this module may not move."""
    faces, position, region_of, rings = band()
    edges = hw.edges_of(faces)
    weights = {v: ({"LeftThumbProximal": 0.5761,
                    "LeftLittleProximal": 0.4239}
                   if region_of[v] == "thumb" else
                   {"LeftLittleProximal": 1.0}) for v in region_of}
    fractions = {v: 0.9 for v in region_of}          # every vertex above
    after, touched = hw.thumb_ramp(weights, "Left", (1.0, 0.6), rings[2],
                                  edges, fractions, protected=set())
    assert touched == 0
    assert after == {v: dict(r) for v, r in weights.items()}


def test_the_ramp_writes_below_the_cut_and_normalises():
    faces, position, region_of, rings = band()
    edges = hw.edges_of(faces)
    weights = {v: ({"LeftThumbProximal": 0.5761,
                    "LeftLittleProximal": 0.4239}
                   if region_of[v] == "thumb" else
                   {"LeftLittleProximal": 1.0}) for v in region_of}
    fractions = {v: 0.1 for v in region_of}
    after, touched = hw.thumb_ramp(weights, "Left", (1.0,), rings[2],
                                  edges, fractions, protected=set())
    assert touched == len(rings[1])
    for v in rings[1]:
        assert abs(sum(after[v].values()) - 1.0) < 1e-12
        assert after[v]["LeftThumbProximal"] == pytest.approx(0.5761)


def test_a_protected_vertex_is_copied_through_untouched():
    faces, position, region_of, rings = band()
    edges = hw.edges_of(faces)
    weights = {v: {"LeftLittleProximal": 1.0} for v in region_of}
    for v in rings[2]:
        weights[v] = {"LeftThumbProximal": 0.5761,
                      "LeftLittleProximal": 0.4239}
    fractions = {v: 0.1 for v in region_of}
    after, touched = hw.thumb_ramp(weights, "Left", (1.0,), rings[2],
                                  edges, fractions,
                                  protected=set(rings[1]))
    # Hop 1 is a SHELL, not a side: rings[1] and rings[3] are both one
    # edge from the seed. Protecting one leaves the other, and the count
    # says so rather than reading as "the protection did nothing".
    assert touched == len(rings[3])
    for v in rings[1]:
        assert after[v] == {"LeftLittleProximal": 1.0}
    after2, touched2 = hw.thumb_ramp(
        weights, "Left", (1.0,), rings[2], edges, fractions,
        protected=set(rings[1]) | set(rings[3]))
    assert touched2 == 0
    assert after2 == {v: dict(r) for v, r in weights.items()}


def test_the_declared_scope_separates_geometry_from_skinning():
    """A vertex whose weights changed but whose position did not is not
    a moved vertex and must never be reported as one."""
    scope = hw.declared_scope({3: (0, 0, 0), 1: (0, 0, 0)}, [7, 1])
    assert scope["geometry_vertices"] == [1, 3]
    assert scope["skinning_vertices"] == [1, 7]
    assert scope["geometry_vertex_count"] == 2
    assert scope["skinning_vertex_count"] == 2


def test_hops_are_bounded_and_the_seed_is_hop_zero():
    faces, position, region_of, rings = band()
    edges = hw.edges_of(faces)
    distance = hw.hops_from(rings[2], edges, 2)
    assert all(distance[v] == 0 for v in rings[2])
    assert all(distance[v] == 1 for v in rings[1])
    assert all(distance[v] == 1 for v in rings[3])
    assert max(distance.values()) == 2


def test_digest_rows_separates_two_different_tables():
    assert hw.digest_rows([[1.0]]) != hw.digest_rows([[1.0000001]])
    assert hw.digest_rows([[1.0]]) == hw.digest_rows([[1.0]])
