"""z30 -- the thumb/palm collar operator.

NEGATIVE WHERE IT MATTERS. Several of these are regressions against
things this lane shipped into a run and measured its way back out of:
the domain that silently overlapped z29's, the coverage check that a
lost-plus-gained pair would have satisfied, and a quantised digest that
disagrees across a float32 round-trip while the field agrees to 3e-08.
A positive test passes just as happily against an operator that believes
everything it is told.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.hand import handcollar as hc

SIDE = "Left"
T = tuple("Left" + n for n in ("ThumbProximal", "ThumbIntermediate",
                               "ThumbDistal"))
HAND = "LeftHand"


def row(**kwargs):
    return {k: float(v) for k, v in kwargs.items() if v}


# ---------------------------------------------------------------------
# the seam -- the transition, not a neighbourhood of a chosen point
# ---------------------------------------------------------------------

def test_a_seam_edge_is_one_that_straddles_the_influence_contour():
    weights = {1: {T[0]: 0.9, HAND: 0.1}, 2: {HAND: 1.0},
               3: {T[0]: 0.95, HAND: 0.05}, 4: {HAND: 1.0}}
    edges = {1: [2, 3], 2: [1, 4], 3: [1], 4: [2]}
    assert hc.seam_edges(weights, edges, SIDE, "Thumb") == [(1, 2)]


def test_an_edge_wholly_on_one_side_of_the_contour_is_not_a_seam():
    """Both endpoints carried, or neither, is not a transition."""
    weights = {1: {T[0]: 0.9, HAND: 0.1}, 2: {T[0]: 0.8, HAND: 0.2},
               3: {HAND: 1.0}, 4: {HAND: 1.0}}
    edges = {1: [2], 2: [1], 3: [4], 4: [3]}
    assert hc.seam_edges(weights, edges, SIDE, "Thumb") == []


def test_the_contour_is_the_CHAIN_total_not_a_single_bone():
    """0.3 + 0.3 across two thumb joints is 0.6 of the thumb chain.

    A single-bone test would call this vertex uncarried and put the seam
    in the wrong place. The label floor is a SINGLE-BONE rule and the
    influence contour is not the same thing -- so much so that this
    vertex is carried by the thumb chain for the purpose of the seam and
    carries no label at all for the purpose of the probe, which would
    drop it from the region map without saying so.
    """
    weights = {1: {T[0]: 0.3, T[1]: 0.3, HAND: 0.4}, 2: {HAND: 1.0}}
    edges = {1: [2], 2: [1]}
    assert hc.seam_edges(weights, edges, SIDE, "Thumb") == [(1, 2)]
    assert hc.chain_mass(weights[1], set(T)) == pytest.approx(0.6)
    assert hc.dominant_label(weights[1], SIDE) is None


# ---------------------------------------------------------------------
# the domain -- four clauses, each of which must actually exclude
# ---------------------------------------------------------------------

def _simple_band(fraction_of, extra=None, region=None):
    weights = {1: {T[0]: 0.9, HAND: 0.1}, 2: {HAND: 1.0}}
    if extra:
        weights.update(extra)
    edges = {1: [2], 2: [1]}
    if extra:
        edges[2] = [1, 3]
        edges[3] = [2]
    labels = {1: "thumb_body", 2: "palm", 3: "palm"}
    labels.update(region or {})
    return hc.collar_band(weights, edges, SIDE, "Thumb", labels, fraction_of)


def test_the_band_splits_by_which_side_of_the_seam_a_vertex_is_on():
    band = _simple_band({1: -0.1})
    assert band[1]["seam_side"] == "thumb"
    assert band[2]["seam_side"] == "palm"
    assert band[1]["hop"] == band[2]["hop"] == 0


def test_a_vertex_on_the_SHAFT_is_excluded_by_the_fraction_clause():
    """Fraction at or above zero is distal to the CMC head: z29's."""
    assert 1 not in _simple_band({1: 0.0})
    assert 1 not in _simple_band({1: 0.4681})
    assert 1 in _simple_band({1: -1e-9})


def test_a_vertex_carrying_a_FOREIGN_DIGIT_is_excluded():
    """THE REGRESSION. Without this clause the band reaches six vertices
    a hand that sit on z29's own shaft rings -- ring B members whose
    LITTLE-chain fraction is negative, so they pass the fraction clause
    honestly while being thumb/little web and not thumb/palm collar.
    Two domains that overlap are one domain with two names.
    """
    weights = {1: {T[0]: 0.9, HAND: 0.1},
               2: {HAND: 1.0},
               3: {T[0]: 0.1858, "LeftLittleProximal": 0.81, HAND: 0.004}}
    edges = {1: [2], 2: [1, 3], 3: [2]}
    labels = {1: "thumb_body", 2: "palm", 3: "little"}
    band = hc.collar_band(weights, edges, SIDE, "Thumb", labels,
                          {1: -0.1, 3: -0.0572})
    assert 3 not in band, "a web vertex is not a thumb/palm collar vertex"
    assert set(band) == {1, 2}


def test_a_pad_vertex_is_never_in_the_domain():
    band = _simple_band({1: -0.1}, region={2: "thumb_pad"})
    assert 2 not in band


def test_the_band_reaches_exactly_the_declared_number_of_hops():
    weights = {i: {HAND: 1.0} for i in range(2, 7)}
    weights[1] = {T[0]: 0.9, HAND: 0.1}
    edges = {1: [2], 2: [1, 3], 3: [2, 4], 4: [3, 5], 5: [4, 6], 6: [5]}
    labels = {i: "palm" for i in range(1, 7)}
    labels[1] = "thumb_body"
    band = hc.collar_band(weights, edges, SIDE, "Thumb", labels,
                          {1: -0.1}, hops=2)
    assert sorted(band) == [1, 2, 3, 4]
    assert band[3]["hop"] == 1 and band[4]["hop"] == 2
    assert 5 not in band


def test_no_seam_means_no_domain():
    weights = {1: {HAND: 1.0}, 2: {HAND: 1.0}}
    assert hc.collar_band(weights, {1: [2], 2: [1]}, SIDE, "Thumb",
                          {1: "palm", 2: "palm"}, {}) == {}


# ---------------------------------------------------------------------
# the field
# ---------------------------------------------------------------------

def test_the_decay_is_pinned_to_zero_one_hop_BEYOND_the_band():
    """A field that ended at a nonzero value would MOVE the step rather
    than remove it: the outermost edited vertex would sit against an
    untouched neighbour at a different value.
    """
    assert hc.decay(3, 2, 1.0) == 0.0
    assert hc.decay(2, 2, 1.0) == pytest.approx(1.0 / 3.0)
    assert hc.decay(0, 2, 1.0) == 1.0


def test_the_decay_is_monotone_in_hop_distance():
    values = [hc.decay(h, 4, 0.7) for h in range(6)]
    assert values == sorted(values, reverse=True)


def test_a_band_with_no_hops_and_a_negative_hop_are_both_refused():
    with pytest.raises(hc.HandCollarError):
        hc.decay(0, 0, 1.0)
    with pytest.raises(hc.HandCollarError):
        hc.decay(-1, 2, 1.0)


def test_blend_row_preserves_the_split_WITHIN_the_chain():
    before = {T[0]: 0.6, T[1]: 0.2, HAND: 0.2}
    after = hc.blend_row(before, SIDE, "Thumb", 0.4)
    assert after[T[0]] / after[T[1]] == pytest.approx(3.0)
    assert after[T[0]] + after[T[1]] == pytest.approx(0.4)


def test_a_row_with_no_chain_mass_receives_it_on_the_chain_ROOT():
    after = hc.blend_row({HAND: 1.0}, SIDE, "Thumb", 0.25)
    assert after[T[0]] == pytest.approx(0.25)
    assert T[1] not in after and T[2] not in after


def test_the_complement_axis_is_DEGENERATE_when_the_parent_is_the_only_other():
    """Measured, and reported rather than claimed as a separation.

    z29 paid for the lesson that who carries the complement moves the
    score in the opposite direction -- but on THIS band every row holds
    only thumb bones and the parent, so both settings hand the remainder
    to the same bone and the axis cannot be exercised at all.
    """
    before = {T[0]: 0.9, HAND: 0.1}
    assert (hc.blend_row(before, SIDE, "Thumb", 0.2, to_parent=True) ==
            hc.blend_row(before, SIDE, "Thumb", 0.2, to_parent=False))


def test_the_complement_axis_is_NOT_degenerate_when_a_third_bone_carries():
    before = {T[0]: 0.6, HAND: 0.1, "LeftIndexProximal": 0.3}
    to_parent = hc.blend_row(before, SIDE, "Thumb", 0.2, to_parent=True)
    kept = hc.blend_row(before, SIDE, "Thumb", 0.2, to_parent=False)
    assert to_parent != kept
    assert to_parent[HAND] > kept[HAND]


def test_every_authored_row_is_nonnegative_and_normalised():
    for target in (0.0, 0.25, 0.5, 1.0):
        out = hc.blend_row({T[0]: 0.9, HAND: 0.1}, SIDE, "Thumb", target)
        assert min(out.values()) >= 0.0
        assert sum(out.values()) == pytest.approx(1.0, abs=1e-9)


def test_a_row_with_no_positive_mass_is_a_stated_failure_not_a_guess():
    with pytest.raises(hc.HandCollarError):
        hc.normalise({HAND: 0.0})


def test_author_collar_returns_only_rows_that_actually_changed():
    weights = {1: {T[0]: 0.9, HAND: 0.1}, 2: {HAND: 1.0}}
    edges = {1: [2], 2: [1]}
    band = hc.collar_band(weights, edges, SIDE, "Thumb",
                          {1: "thumb_body", 2: "palm"}, {1: -0.1})
    # peak 0 leaves the palm side alone; only the thumb side moves
    changed = hc.author_collar(weights, band, SIDE, "Thumb",
                               peak=0.0, relief=1.0)
    assert sorted(changed) == [1]
    assert changed[1] == {HAND: 1.0}


def test_a_zero_operator_writes_nothing():
    weights = {1: {T[0]: 0.9, HAND: 0.1}, 2: {HAND: 1.0}}
    edges = {1: [2], 2: [1]}
    band = hc.collar_band(weights, edges, SIDE, "Thumb",
                          {1: "thumb_body", 2: "palm"}, {1: -0.1})
    assert hc.author_collar(weights, band, SIDE, "Thumb",
                            peak=0.0, relief=0.0) == {}


# ---------------------------------------------------------------------
# labels, coverage and the shrinking subject
# ---------------------------------------------------------------------

def test_the_label_is_a_SINGLE_BONE_rule_and_returns_None_below_it():
    """`posed_hand_probe` drops an unlabelled vertex from the region map
    with NO error, which is how an authored field can shrink the very
    subject it is scored on.
    """
    assert hc.dominant_label({T[0]: 0.5, HAND: 0.5}, SIDE) == "thumb"
    assert hc.dominant_label({T[0]: 0.4999, HAND: 0.5001}, SIDE) == "palm"
    assert hc.dominant_label({T[0]: 0.34, T[1]: 0.33, HAND: 0.33},
                             SIDE) is None


def test_the_label_order_is_the_probes_own_first_match():
    both = {T[0]: 0.5, "LeftIndexProximal": 0.5}
    assert hc.dominant_label(both, SIDE) == "thumb"


def test_EQUAL_COUNTS_DO_NOT_ESTABLISH_COVERAGE():
    """THE REGRESSION. One vertex leaves the labelled set and another
    joins it; the totals match exactly and two defects have cancelled.
    """
    before = {1: "thumb", 2: "palm", 3: None}
    after = {1: None, 2: "palm", 3: "palm"}
    cov = hc.coverage(before, after)
    assert cov["counts_equal"] is True
    assert cov["identity_preserved"] is False
    assert cov["lost"] == [1] and cov["gained"] == [3]


def test_coverage_names_a_relabelled_vertex_without_calling_it_lost():
    cov = hc.coverage({1: "thumb"}, {1: "palm"})
    assert cov["identity_preserved"] is True
    assert cov["lost"] == [] and cov["gained"] == []
    assert cov["relabelled"] == [{"vertex": 1, "from": "thumb",
                                  "to": "palm"}]


def test_ONE_unlabelled_vertex_removes_EVERY_face_touching_it():
    """Face coverage is not vertex coverage: the probe keeps a face only
    when all of its vertices are labelled, so counting vertices alone
    understates what leaves the scored surface.
    """
    faces = [(1, 2, 3), (2, 3, 4), (4, 5, 6)]
    labels = {1: "palm", 2: "palm", 3: "palm", 4: "palm",
              5: "palm", 6: "palm"}
    assert len(hc.face_coverage(faces, labels)) == 3
    labels[3] = None
    kept = hc.face_coverage(faces, labels)
    assert len(kept) == 1 and (4, 5, 6) in kept


# ---------------------------------------------------------------------
# the property the Blender-side re-derivation rests on
# ---------------------------------------------------------------------

def test_the_fraction_SIGN_is_invariant_to_the_normalising_length():
    """The host bench divides by the sum of three bone lengths in
    palm-frame millimetres; the writer divides by whatever positive
    length it holds in Blender units. The domain clause reads only the
    sign, so the two derive the SAME domain by construction.
    """
    point, root, tail = (-1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (5.0, 0.0, 0.0)
    for length in (0.1, 1.0, 112.0, 1e4):
        assert hc.chain_fraction(point, root, tail, length) < 0.0
    for length in (0.1, 1.0, 112.0, 1e4):
        assert hc.chain_fraction((2.0, 0.0, 0.0), root, tail, length) > 0.0


def test_the_fraction_sign_is_invariant_to_a_rigid_transform():
    def rotate(p):
        c, s = math.cos(0.7), math.sin(0.7)
        x, y, z = p
        return (c * x - s * y + 13.0, s * x + c * y - 4.0, z + 2.5)

    point, root, tail = (-1.0, 0.5, 0.25), (0.0, 0.0, 0.0), (5.0, 1.0, 0.0)
    a = hc.chain_fraction(point, root, tail, 3.0)
    b = hc.chain_fraction(rotate(point), rotate(root), rotate(tail), 3.0)
    assert a == pytest.approx(b, abs=1e-12)
    assert (a < 0.0) == (b < 0.0)


def test_a_zero_length_chain_axis_is_refused():
    with pytest.raises(hc.HandCollarError):
        hc.chain_fraction((1.0, 0, 0), (0, 0, 0), (0, 0, 0), 1.0)
    with pytest.raises(hc.HandCollarError):
        hc.chain_fraction((1.0, 0, 0), (0, 0, 0), (1, 0, 0), 0.0)


# ---------------------------------------------------------------------
# the digest, and what it does NOT prove
# ---------------------------------------------------------------------

def test_the_field_digest_is_blind_to_differences_below_the_quantum():
    a = {1: {HAND: 0.5, T[0]: 0.5}}
    b = {1: {HAND: 0.5 + 1e-9, T[0]: 0.5 - 1e-9}}
    assert hc.weight_field_digest(a) == hc.weight_field_digest(b)


def test_the_field_digest_separates_differences_above_the_quantum():
    a = {1: {HAND: 0.5, T[0]: 0.5}}
    b = {1: {HAND: 0.500002, T[0]: 0.499998}}
    assert hc.weight_field_digest(a) != hc.weight_field_digest(b)


def test_A_QUANTISED_DIGEST_STILL_FLIPS_ACROSS_A_ROUNDING_BOUNDARY():
    """THE REGRESSION, measured on this lane's own candidate.

    Vertex 537 of the Right hand came back from the float32 vertex-group
    round trip agreeing to 2.8e-08 per bone and STILL changed the
    digest: 0.267735 against 0.267734. Quantising to 1e-06 makes the
    digest robust to noise in general and NOT to noise that happens to
    straddle a quantum boundary, so a digest mismatch is not by itself
    evidence that a field changed. The magnitude comparison is.
    """
    a = {1: {HAND: 0.7322645, T[0]: 0.2677355}}
    b = {1: {HAND: 0.7322645 + 3e-8, T[0]: 0.2677355 - 3e-8}}
    worst = max(abs(a[1][k] - b[1][k]) for k in a[1])
    assert worst < 1e-7
    assert hc.weight_field_digest(a) != hc.weight_field_digest(b)


def test_the_field_digest_is_blind_to_dict_insertion_order():
    a = {1: {HAND: 0.4, T[0]: 0.6}}
    b = {1: {T[0]: 0.6, HAND: 0.4}}
    assert hc.weight_field_digest(a) == hc.weight_field_digest(b)


# ---------------------------------------------------------------------
# topology helpers
# ---------------------------------------------------------------------

def test_edges_are_undirected_and_come_from_the_face_ring():
    edges = hc.edges_of([(1, 2, 3, 4)])
    assert edges[1] == [2, 4] and edges[3] == [2, 4]


def test_hop_distance_stops_at_the_limit():
    edges = {1: [2], 2: [1, 3], 3: [2, 4], 4: [3]}
    assert hc.hop_distance({1}, edges, 2) == {1: 0, 2: 1, 3: 2}


def test_foreign_digit_mass_ignores_the_vertexs_own_chain():
    r = {T[0]: 0.6, "LeftLittleProximal": 0.3, HAND: 0.1}
    assert hc.foreign_digit_mass(r, SIDE, "Thumb") == pytest.approx(0.3)
    assert hc.foreign_digit_mass(r, SIDE, "Little") == pytest.approx(0.6)


# ---------------------------------------------------------------------
# what the module may not do
# ---------------------------------------------------------------------

SOURCE = Path(hc.__file__).read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)
FUNCTIONS = {node.name: node for node in ast.walk(TREE)
             if isinstance(node, ast.FunctionDef)}


def _calls(node):
    return {ast.unparse(child.func) for child in ast.walk(node)
            if isinstance(child, ast.Call)}


def test_the_BOARDS_path_never_saves_the_blend():
    """A diagnostic render override must not alter the saved candidate.

    `_clay_override` replaces every material slot in memory; if the
    boards path ever saved, a clay-shaded avatar would become the
    candidate. Asserted from the AST rather than from a docstring.
    """
    for name in ("boards_main", "boards_cli", "_clay_override"):
        assert not any("save_as_mainfile" in call
                       for call in _calls(FUNCTIONS[name])), name


def test_only_the_writer_saves_and_only_when_not_a_dry_run():
    savers = [name for name, node in FUNCTIONS.items()
              if any("save_as_mainfile" in c for c in _calls(node))]
    assert savers == ["main"]


def test_the_module_never_writes_a_gate_threshold_or_allowance():
    """No gate, cut, floor or allowance is redefined here. The label
    floor and the attachment cut are READ; a module that assigned to
    them would be tuning the instrument.
    """
    banned = {"LABEL_FLOOR", "CUT", "COLLAR_RING_K", "DISTAL_FRACTION",
              "PAD_WEIGHT_FLOOR", "WEIGHT_FLOOR"}
    assigned = set()
    for node in ast.walk(TREE):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Attribute):
                    assigned.add(target.attr)
    assert not (assigned & banned)


def test_the_label_floor_is_the_probes_own_number():
    import blender_scripts.authoring.hand.handweb as handweb
    assert hc.LABEL_FLOOR == handweb.LABEL_FLOOR == 0.5


def test_the_writer_exits_through_os_exit_because_blender_swallows():
    assert "os._exit" in SOURCE
