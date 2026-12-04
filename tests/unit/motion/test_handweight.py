"""`handweight` -- the thumb-shaft skinning operator.

WHAT THESE TESTS ARE FOR. Every promise this writer makes about WHICH
vertices it touches and WHAT it writes is decidable without Blender, so
all of it is pinned here.

They are deliberately NEGATIVE where it matters. Three of them are
regressions against bugs this lane actually shipped into a run and had
to measure its way back out of, and each fixture is shaped so that the
broken version passes a naive positive assertion:

  * `lathe_rings` binned by a fixed quantum, so a ring whose fraction
    straddled a bin edge split in two, fell under `RING_MIN` and
    VANISHED -- silently dropping exactly the three contaminated rings
    the operator exists for. A fixture whose rings sit mid-bin passes
    against the broken version.
  * the fix, single linkage, then chained the whole palm into one blob
    when the tolerance was loose. A fixture containing only a clean tube
    passes against that too, so the fixture here carries scattered
    non-ring vertices as well.
  * `ramp_anchors` took the GLOBAL minimum ring pitch. This lathe
    crowds toward the tip -- 0.0091 against 0.0283 on the shaft -- so
    the ramp anchored in the wrong place. An evenly pitched fixture
    cannot see that, so this one tapers.
"""
from __future__ import annotations

import math

import pytest

from blender_scripts.authoring.hand import handweight as hw


SIDE = "Left"
THUMB = hw.chain_bones(SIDE, "Thumb")
LITTLE = hw.chain_bones(SIDE, "Little")
HAND = "{0}Hand".format(SIDE)


# ---------------------------------------------------------------------
# A synthetic lathe shaft, built the way the candidate's is: coaxial
# rings of N vertices on a tapering tube, plus scattered vertices that
# are NOT on any ring. Nothing here is copied from the mesh -- an
# implementation that only works on real ids fails.
# ---------------------------------------------------------------------

def shaft(n=10, first=0.4398, pitch=0.02832, rings=5, radius=12.5911,
          taper=0.3564, scatter=40):
    """(positions, frame) for a tapering tube inside a cloud."""
    frame = hw.axis_frame((0.0, 0.0, 0.0), (112.0, 0.0, 0.0))
    positions, vertex = {}, 1000
    for index in range(rings):
        fraction = first + index * pitch
        r = radius - index * taper
        for k in range(n):
            angle = 2.0 * math.pi * k / n
            positions[vertex] = (fraction * 112.0,
                                 r * math.cos(angle), r * math.sin(angle))
            vertex += 1
    # Scattered flesh at ordinary spacing, which must not become a ring.
    for index in range(scatter):
        fraction = first - 0.05 + 0.0037 * index
        positions[vertex] = (fraction * 112.0,
                             9.0 + 0.31 * index, -4.0 + 0.17 * index)
        vertex += 1
    return positions, frame


def field(rings, own, foreign):
    """A weight row per ring vertex: own chain, foreign chain, parent."""
    weights = {}
    for fraction in sorted(rings):
        o, f = own[fraction], foreign[fraction]
        for vertex in rings[fraction]:
            row = {}
            if o > 0.0:
                row[THUMB[0]] = o * 0.9309
                row[THUMB[1]] = o * 0.0691
            if f > 0.0:
                row[LITTLE[0]] = f
            row[HAND] = max(0.0, 1.0 - o - f)
            weights[vertex] = {b: w for b, w in row.items() if w > 0.0}
    return weights


# ---------------------------------------------------------------------
# Deriving the domain
# ---------------------------------------------------------------------

def test_a_ring_straddling_a_bin_edge_is_still_found():
    """THE REGRESSION. Fixed-width bins split a ring across an edge, and
    both halves then fell under RING_MIN and disappeared with no error.

    The offset is chosen so every ring centre lands on a 1e-3 boundary,
    which is the case that used to lose them."""
    positions, frame = shaft(first=0.4395)
    for vertex in list(positions)[:10]:
        x, y, z = positions[vertex]
        positions[vertex] = (x + 1e-9, y, z)
    rings = hw.lathe_rings(positions, frame)
    assert len(rings) == 5, rings.keys()
    assert all(len(members) == 10 for members in rings.values())


def test_scattered_flesh_never_becomes_a_ring():
    """The inverse trap: single linkage with a loose tolerance chains
    unrelated vertices into one enormous group. The fixture carries 40
    scattered vertices at ordinary spacing precisely so a chaining
    implementation reports a ring that is not one."""
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    assert len(rings) == 5
    on_a_ring = {v for members in rings.values() for v in members}
    assert len(on_a_ring) == 50
    # every scattered vertex is outside every ring
    assert all(v not in on_a_ring for v in list(positions)[50:])


def test_a_ring_that_is_not_round_is_not_a_ring():
    positions, frame = shaft()
    victim = sorted(positions)[0]
    x, y, z = positions[victim]
    positions[victim] = (x, y * 1.5, z)
    rings = hw.lathe_rings(positions, frame)
    assert len(rings) == 4, "the deformed ring must be rejected"


def test_the_domain_is_the_contaminated_rings_and_nothing_else():
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0]))
    weights = field(rings, own, foreign)
    domain = hw.contaminated_rings(rings, weights, SIDE, "Thumb")
    assert sorted(domain) == order[:3]
    # a clean ring is excluded even though it is on the same shaft
    assert order[3] not in domain and order[4] not in domain


def test_a_ring_under_the_foreign_floor_is_left_alone():
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = {f: 0.995 for f in order}
    foreign = {f: 0.005 for f in order}
    domain = hw.contaminated_rings(rings, field(rings, own, foreign),
                                   SIDE, "Thumb")
    assert domain == {}


def test_the_junction_ring_is_not_a_shaft_ring():
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0]))
    domain = hw.contaminated_rings(rings, field(rings, own, foreign),
                                   SIDE, "Thumb")
    inner = rings[order[0]]
    outside = 9999
    edges = {v: [outside] for v in inner}
    edges[outside] = list(inner)
    junction = hw.junction_ring(rings, domain, edges)
    assert junction == [outside], (
        "a neighbour that lies on a lathe ring is not the junction")


# ---------------------------------------------------------------------
# Anchoring the ramp
# ---------------------------------------------------------------------

def test_the_ramp_is_anchored_on_the_LOCAL_pitch():
    """THE REGRESSION. The global minimum pitch is the one at the TIP,
    where the rings crowd. The fixture tapers, so an implementation that
    minimises over the whole stack anchors in the wrong place."""
    positions, frame = shaft()
    # crowd the far end, exactly as the real thumb does near its tip
    extra, vertex = {}, 90000
    for index in range(2):
        fraction = 0.90 + index * 0.0091
        for k in range(10):
            angle = 2.0 * math.pi * k / 10
            extra[vertex] = (fraction * 112.0, 3.0 * math.cos(angle),
                             3.0 * math.sin(angle))
            vertex += 1
    positions.update(extra)
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0, 0.0, 0.0]))
    domain = hw.contaminated_rings(rings, field(rings, own, foreign),
                                   SIDE, "Thumb")
    low, high = hw.ramp_anchors(rings, domain)
    assert low == pytest.approx(order[0] - (order[1] - order[0]), abs=1e-9)
    assert high == pytest.approx(order[3], abs=1e-9)


def test_the_even_ramp_is_monotone_and_hits_both_anchors():
    low, high = 0.41148, 0.52475
    values = [hw.even_ramp(low + i * (high - low) / 8, low, high)
              for i in range(9)]
    assert values[0] == pytest.approx(0.0)
    assert values[-1] == pytest.approx(1.0)
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_the_ramp_refuses_unordered_anchors():
    with pytest.raises(hw.HandWeightError):
        hw.even_ramp(0.5, 0.6, 0.6)


# ---------------------------------------------------------------------
# Writing the rows
# ---------------------------------------------------------------------

def test_every_written_row_is_nonnegative_and_normalised():
    row = {THUMB[0]: 0.5363, THUMB[1]: 0.0398,
           LITTLE[0]: 0.3952, LITTLE[1]: 0.0276, HAND: 0.0012}
    for target in (None, 0.25, 0.5, 0.75, 1.0):
        for to_parent in (True, False):
            out = hw.retarget(row, SIDE, "Thumb", target, to_parent)
            assert all(w > 0.0 for w in out.values())
            assert sum(out.values()) == pytest.approx(1.0, abs=1e-12)


def test_to_parent_removes_the_foreign_digit_and_keep_does_not():
    """The two complements answer different questions, and this lane
    measured that they give opposite answers. Conflating them is how a
    single run said nothing about either."""
    row = {THUMB[0]: 0.1858, LITTLE[0]: 0.8135, HAND: 0.0007}
    to_parent = hw.retarget(row, SIDE, "Thumb", 0.25, True)
    keep = hw.retarget(row, SIDE, "Thumb", 0.25, False)
    assert hw.foreign_digit_mass(to_parent, SIDE, "Thumb") == 0.0
    assert hw.foreign_digit_mass(keep, SIDE, "Thumb") > 0.7
    assert to_parent[HAND] > 0.7
    for out in (to_parent, keep):
        assert hw.chain_mass(out, set(THUMB)) == pytest.approx(0.25)


def test_the_split_within_the_chain_is_preserved():
    row = {THUMB[0]: 0.6133, THUMB[1]: 0.3067, LITTLE[0]: 0.08}
    out = hw.retarget(row, SIDE, "Thumb", 0.75, False)
    before = row[THUMB[0]] / row[THUMB[1]]
    after = out[THUMB[0]] / out[THUMB[1]]
    assert after == pytest.approx(before, rel=1e-9)


def test_a_row_with_no_own_mass_is_seeded_on_the_root_bone():
    row = {LITTLE[0]: 1.0}
    out = hw.retarget(row, SIDE, "Thumb", 0.25, True)
    assert out[THUMB[0]] == pytest.approx(0.25)
    assert THUMB[1] not in out


def test_a_row_with_no_positive_mass_is_a_stated_failure():
    with pytest.raises(hw.HandWeightError):
        hw.normalise({THUMB[0]: 0.0})


def test_reweight_touches_only_the_declared_domain():
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0]))
    weights = field(rings, own, foreign)
    domain = hw.contaminated_rings(rings, weights, SIDE, "Thumb")
    low, high = hw.ramp_anchors(rings, domain)
    changed = hw.reweight(weights, domain, SIDE, "Thumb",
                          ramp=lambda f: hw.even_ramp(f, low, high),
                          to_parent=False)
    declared = {v for d in domain.values() for v in d["vertices"]}
    assert set(changed) <= declared
    assert len(changed) == 30
    untouched = set(weights) - declared
    assert all(v not in changed for v in untouched)


def test_the_ramp_may_be_evaluated_per_vertex():
    """The junction ring is not planar -- it runs diagonally across the
    tube -- so giving all of its vertices the ring mean would impose a
    step inside a ring that does not have one."""
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0]))
    weights = field(rings, own, foreign)
    domain = hw.contaminated_rings(rings, weights, SIDE, "Thumb")
    members = domain[order[0]]["vertices"]
    per_vertex = {v: 0.42 + 0.004 * i for i, v in enumerate(members)}
    changed = hw.reweight(
        weights, {order[0]: domain[order[0]]}, SIDE, "Thumb",
        ramp=lambda f: hw.even_ramp(f, 0.41148, 0.52475),
        to_parent=False, fraction_of=lambda v: per_vertex[v])
    masses = [hw.chain_mass(changed[v], set(THUMB)) for v in members]
    assert len(set(round(m, 6) for m in masses)) == len(members), (
        "a per-vertex ramp must not collapse to one value")


# ---------------------------------------------------------------------
# The step, which is the thing a remedy has to move
# ---------------------------------------------------------------------

def test_the_even_ramp_lowers_the_largest_step():
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0]))
    weights = field(rings, own, foreign)
    before = hw.ring_profile(rings, weights, SIDE, "Thumb")
    step_before, at = hw.largest_step(before)
    assert step_before == pytest.approx(0.3903, abs=1e-4)
    assert at == (order[0], order[1])

    domain = hw.contaminated_rings(rings, weights, SIDE, "Thumb")
    low, high = hw.ramp_anchors(rings, domain)
    after = dict(weights)
    after.update(hw.reweight(weights, domain, SIDE, "Thumb",
                             ramp=lambda f: hw.even_ramp(f, low, high),
                             to_parent=False))
    step_after, _ = hw.largest_step(
        hw.ring_profile(rings, after, SIDE, "Thumb"))
    assert step_after == pytest.approx(0.25, abs=1e-3)
    assert step_after < step_before


def test_a_proportional_cap_cannot_move_the_step():
    """Chronicle seq 395, held as an executable statement: scaling a
    chain's mass preserves the RATIO between adjacent rings, so it
    cannot close a step however hard it is applied."""
    positions, frame = shaft()
    rings = hw.lathe_rings(positions, frame)
    order = sorted(rings)
    own = dict(zip(order, [0.1858, 0.5761, 0.9200, 1.0, 1.0]))
    foreign = dict(zip(order, [0.8135, 0.4236, 0.0799, 0.0, 0.0]))
    weights = field(rings, own, foreign)
    plain = hw.ring_profile(rings, weights, SIDE, "Thumb")
    ratio_before = plain[1]["own_mass"] / plain[0]["own_mass"]
    scaled = {v: hw.normalise({b: (w * 0.5 if b in THUMB else w)
                               for b, w in row.items()})
              for v, row in weights.items()}
    after = hw.ring_profile(rings, scaled, SIDE, "Thumb")
    ratio_after = after[1]["own_mass"] / after[0]["own_mass"]
    assert ratio_after > ratio_before * 0.5, (
        "a proportional cap must not be able to invert the profile")
    assert after[1]["own_mass"] > after[0]["own_mass"], (
        "the step survives the cap, which is why cap_out never closed it")


# ---------------------------------------------------------------------
# The digit/palm seam -- the 57, which are declared and NOT edited
# ---------------------------------------------------------------------

def test_a_digit_palm_seam_is_reachable_where_a_digit_digit_rule_is_not():
    """z21's predicate admits a vertex only from a triangle carrying TWO
    OR MORE non-palm digits. Every NT-L1..L4 triangle carries exactly
    {index, palm}, so no parameter of that rule could EVER have reached
    them (Chronicle seq 405). This asserts the structural difference,
    not a setting."""
    faces = [(1, 2, 3), (3, 4, 5)]
    region_of = {1: "index_nonpad", 2: "index_nonpad", 3: "palm",
                 4: "palm", 5: "little"}
    digit_of = {"index_nonpad": "index", "palm": "palm",
                "little": "little"}.get

    def two_non_palm(face):
        digits = {digit_of(region_of.get(v)) for v in face}
        return len({d for d in digits if d != "palm"}) >= 2

    assert not two_non_palm(faces[0]), (
        "the index/palm triangle is invisible to a digit-digit rule")
    seam = hw.digit_palm_seam(faces, region_of, digit_of)
    assert set(seam["index"]) == {1, 2, 3}
    assert 4 in seam["little"] and 5 in seam["little"]


def test_a_pure_digit_bridge_is_not_a_palm_seam():
    faces = [(1, 2, 3)]
    region_of = {1: "index_nonpad", 2: "middle", 3: "little"}
    digit_of = {"index_nonpad": "index", "middle": "middle",
                "little": "little"}.get
    assert hw.digit_palm_seam(faces, region_of, digit_of) == {}


# ---------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------

def test_the_field_digest_is_blind_to_insertion_order_but_not_to_value():
    """`weight_digest` being blind to dict INSERTION ORDER is already a
    paid-for lesson here: two processes matched a digest bit for bit and
    still skinned a vertex ~1e-15 mm apart. So the digest quantises, and
    a reordering must not change it while a real change must."""
    a = {1: {THUMB[0]: 0.25, HAND: 0.75}}
    b = {1: {HAND: 0.75, THUMB[0]: 0.25}}
    assert hw.weight_field_digest(a) == hw.weight_field_digest(b)
    c = {1: {THUMB[0]: 0.25000009, HAND: 0.74999991}}
    assert hw.weight_field_digest(a) == hw.weight_field_digest(c), (
        "below the quantum, two fields are the same field")
    # ...and the quantum is where it is said to be: 1e-6 apart differs.
    edge = {1: {THUMB[0]: 0.250001, HAND: 0.749999}}
    assert hw.weight_field_digest(a) != hw.weight_field_digest(edge)
    d = {1: {THUMB[0]: 0.26, HAND: 0.74}}
    assert hw.weight_field_digest(a) != hw.weight_field_digest(d)


def test_the_declared_scope_keeps_geometry_and_skinning_apart():
    scope = hw.declared_scope([], [7, 3, 3])
    assert scope["geometry_vertices"] == []
    assert scope["geometry_vertex_count"] == 0
    assert scope["skinning_vertices"] == [3, 3, 7]
    assert scope["skinning_vertex_count"] == 2
