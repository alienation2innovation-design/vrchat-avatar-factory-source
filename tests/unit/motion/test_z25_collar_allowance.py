"""The collar allowance, and why exact rest-pair identity was not enough.

The previous rule inherited a posed crossing only when its EXACT triangle
pair had already been seen at ``frac=0``. That rule was right to STOP and
unable to answer: as the CMC rotates roughly sixty degrees the crotch
fold migrates across triangles, so a pair that is the same authored seam
arriving on the neighbouring face is indistinguishable, to that rule,
from the collar folding into the palm. It stopped 514 Left / 568 Right
identities on the 8.4.0 candidate while every one of the 12,885 Left /
14,151 Right sampled occurrences sat below the 0.35 cut with zero
forbidden and zero unmeasured crossings.

The replacement is topology-bound and authored from the REST frame only:
per digit, the triangles that participate in a rest-frame attachment
crossing, closed by ``COLLAR_RING_K = 1`` shared-edge step. k is
pre-registered, not tuned -- these tests prove it is load-bearing in both
directions, because a ring that admits everything and a ring that admits
nothing are equally useless.

One ordering matters and is Gary's ruling of 2026-09-06. Seed membership
is UNCONDITIONAL; the below-cut eligibility test filters only triangles
introduced by the expansion. Applying it to seeds as well removes
rest-seam triangles that ARE the authored seam -- on this candidate,
exactly one on the Left and two on the Right, the little-finger base
carrying thumb weight bleed at fraction 0.4681 -- and then the
allowance's own control, that a rest-frame seam pair is ALLOWED, fails on
both hands. ``zyvrax-collar-seed-immunity-8.4.0.json`` pins those exact
triangles so no later refactor can filter seeds retroactively.
"""
from __future__ import annotations

import copy
import json
import pathlib

import pytest

from factory.motion import pinchfeasibility as pinch

FIXTURE = (pathlib.Path(__file__).resolve().parents[2] / "fixtures" /
           "motion" / "zyvrax-collar-seed-immunity-8.4.0.json")

CUT = 0.35

# ------------------------------------------------------------------
# ONE STRIP RUNNING OUT OF THE PALM AND ALONG A DIGIT
# ------------------------------------------------------------------
# Triangle i is (i+1, i+2, i+3), so consecutive triangles share an edge
# and "one ring" is unambiguous. Vertices 1-6 are palm; 7-12 are thumb
# surface whose measured fraction climbs past the cut.

_FRACTIONS = {7: 0.05, 8: 0.10, 9: 0.15, 10: 0.20, 11: 0.60, 12: 0.70}


def _strip(*, pad_vertex=None):
    faces = [[index, index + 1, index + 2] for index in range(1, 11)]
    region = {vertex: "palm" for vertex in range(1, 7)}
    region.update({vertex: "thumb_body" for vertex in range(7, 13)})
    if pad_vertex is not None:
        region[pad_vertex] = "thumb_pad"
    return faces, region, dict(_FRACTIONS)


def _rest_frame(rows):
    return {"frac": 0.0, "intersections": [dict(row) for row in rows]}


def _seam(left, right, digit="thumb",
          classification="ATTACHMENT_CROTCH_SEAM"):
    """One measured below-cut crossing between two triangles of _strip."""
    faces = [[index, index + 1, index + 2] for index in range(1, 11)]
    return {
        "pair_key": pinch.stable_pair_key(faces[left], faces[right]),
        "attachment_digit": digit,
        "classification": classification,
        "intersection_above_fraction": False,
    }


#: The rest seam: triangle 0 (all palm) against triangle 5 (the collar).
_REST_SEAM = _seam(0, 5)


def _allowance(rows=(_REST_SEAM,), *, ring_k=1, pad_vertex=None):
    faces, region, fractions = _strip(pad_vertex=pad_vertex)
    return pinch.build_collar_allowance(
        _rest_frame(rows), faces, region, fractions, ring_k=ring_k)


def _members(allowance, digit):
    return set(allowance["collars"][digit]["triangle_indices"])


# ------------------------------------------------------------------
# THE CONTROLS THE ALLOWANCE MUST PASS BEFORE IT MAY JUDGE ANYTHING
# ------------------------------------------------------------------


def test_a_rest_frame_seam_pair_is_allowed():
    allowance = _allowance()

    assert pinch.classify_against_collar(
        _REST_SEAM, allowance)["verdict"] == pinch.ALLOWED_SEAM


def test_a_crossing_that_reaches_above_the_cut_is_forbidden_however_close():
    allowance = _allowance()
    reaching = dict(_REST_SEAM, intersection_above_fraction=True)
    named = dict(_REST_SEAM, classification="FORBIDDEN_DISTAL_THUMB_PALM")

    assert pinch.classify_against_collar(
        reaching, allowance)["verdict"] == pinch.FORBIDDEN_ABOVE_CUT
    assert pinch.classify_against_collar(
        named, allowance)["verdict"] == pinch.FORBIDDEN_ABOVE_CUT


def test_one_ring_out_is_allowed_and_the_next_ring_out_is_not():
    allowance = _allowance()

    # Triangles 4 and 6 each share an edge with the seeded triangle 5.
    assert pinch.classify_against_collar(
        _seam(4, 6), allowance)["verdict"] == pinch.ALLOWED_SEAM
    # Triangle 7 is two shared-edge steps away and is not the same seam.
    assert pinch.classify_against_collar(
        _seam(4, 7), allowance)["verdict"] == pinch.FORBIDDEN_OUTSIDE_COLLAR


def test_ring_k_zero_rejects_a_pair_that_ring_k_one_accepts():
    """k is load-bearing in both directions, not decoration."""
    one = _allowance(ring_k=1)
    zero = _allowance(ring_k=0)
    migrated = _seam(4, 6)

    assert pinch.classify_against_collar(
        migrated, one)["verdict"] == pinch.ALLOWED_SEAM
    assert pinch.classify_against_collar(
        migrated, zero)["verdict"] == pinch.FORBIDDEN_OUTSIDE_COLLAR
    assert _members(zero, "thumb") < _members(one, "thumb")


def test_the_builder_refuses_a_posed_frame():
    """A collar derived from the poses it judges would certify anything."""
    faces, region, fractions = _strip()

    for frac in (0.015625, 0.5, 1.0):
        posed = dict(_rest_frame([_REST_SEAM]), frac=frac)
        with pytest.raises(ValueError, match="frac=0"):
            pinch.build_collar_allowance(posed, faces, region, fractions)


def test_the_builder_refuses_a_frame_that_declares_no_fraction():
    faces, region, fractions = _strip()
    nameless = {"intersections": [_REST_SEAM]}

    with pytest.raises(ValueError, match="no numeric frac"):
        pinch.build_collar_allowance(nameless, faces, region, fractions)


def _every_key(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _every_key(value)
    elif isinstance(node, list):
        for value in node:
            yield from _every_key(value)


def test_the_document_names_no_pair_key_and_no_posed_frame():
    """The collar is topology; carrying pair identities back into it
    would smuggle the posed frames into their own authority."""
    allowance = _allowance()
    keys = set(_every_key(allowance))

    assert allowance["rest_frac"] == 0.0
    assert allowance["contains_no_pair_keys"] is True
    assert "pair_key" not in keys
    assert "frame_index" not in keys
    assert not [key for key in keys if "frac" in key and key not in
                ("rest_frac", "cut_fraction", "max_digit_fraction_in_seeds",
                 "max_digit_fraction_in_expanded_ring")]
    assert allowance["derived_from"] == "the exact frac=0 rest frame only"


def test_the_allowance_regenerates_to_an_identical_digest():
    first = _allowance()
    second = _allowance()

    assert first == second
    assert first["canonical_sha256"] == second["canonical_sha256"]
    assert first["canonical_sha256"] == pinch._collar_canonical_sha256(first)


def test_an_edited_allowance_no_longer_matches_its_own_digest():
    """The document is a generated projection, not a place to author."""
    allowance = _allowance()
    tampered = copy.deepcopy(allowance)
    tampered["collars"]["thumb"]["triangle_keys"].append([7, 8, 9])

    assert (pinch._collar_canonical_sha256(tampered) !=
            tampered["canonical_sha256"])


def test_a_pad_owned_triangle_is_never_admitted_to_a_collar():
    """Vertex 9 sits at fraction 0.15, well below the cut. Only the pad
    rule can keep its triangles out."""
    ordinary = _allowance()
    with_pad = _allowance(pad_vertex=9)

    assert 6 in _members(ordinary, "thumb")
    assert 6 not in _members(with_pad, "thumb")


# ------------------------------------------------------------------
# THE ORDERING RULING: SEEDS ARE UNCONDITIONAL
# ------------------------------------------------------------------


def test_a_seed_triangle_above_the_cut_stays_in_its_own_collar():
    # Triangle 8 is (9, 10, 11); vertex 11 sits at fraction 0.60.
    above = _seam(0, 8)
    allowance = _allowance(rows=(above,))
    faces, region, fractions = _strip()

    assert pinch._collar_eligible(
        tuple(faces[8]), region, fractions, CUT) is False
    assert 8 in _members(allowance, "thumb")
    assert allowance["collars"]["thumb"][
        "seed_triangle_indices_above_cut"] == [8]
    assert pinch.classify_against_collar(
        above, allowance)["verdict"] == pinch.ALLOWED_SEAM


def test_the_expansion_never_admits_a_triangle_above_the_cut():
    """The exemption is for seeds alone; the ring stays below the cut."""
    allowance = _allowance(rows=(_seam(0, 7),))

    assert allowance["max_digit_fraction_in_expanded_ring"] < CUT
    assert allowance["expanded_ring_is_below_the_cut"] is True
    # Triangle 8 shares an edge with the seeded triangle 7 and is still
    # refused, because vertex 11 is distal surface.
    assert 8 not in allowance["collars"]["thumb"][
        "introduced_triangle_indices"]


def test_the_document_records_the_ordering_it_was_built_under():
    allowance = _allowance()

    assert allowance["seed_membership_is_unconditional"] is True
    assert "unconditional" in allowance["ordering"]
    assert "ONLY to triangles introduced" in allowance["ordering"]


# ------------------------------------------------------------------
# VERDICTS THAT ARE NEITHER ALLOWED NOR FORBIDDEN
# ------------------------------------------------------------------


def test_a_within_surface_fold_stays_diagnostic():
    allowance = _allowance()
    fold = dict(_REST_SEAM, classification="WITHIN_SURFACE_DIAGNOSTIC",
                attachment_digit=None, intersection_above_fraction=None)

    assert pinch.classify_against_collar(
        fold, allowance)["verdict"] == pinch.COLLAR_DIAGNOSTIC


def test_an_unmeasured_region_is_not_quietly_forbidden_or_allowed():
    allowance = _allowance()
    for classification in ("UNMEASURED_MISSING_REGION",
                           "UNMEASURED_UNKNOWN_REGION",
                           "UNMEASURED_MISSING_FRACTION"):
        row = dict(_REST_SEAM, classification=classification)
        assert pinch.classify_against_collar(
            row, allowance)["verdict"] == pinch.COLLAR_UNMEASURED


def test_a_below_cut_crossing_naming_no_digit_is_not_allowed():
    allowance = _allowance()
    nameless = dict(_REST_SEAM, attachment_digit=None)

    assert pinch.classify_against_collar(
        nameless, allowance)["verdict"] == pinch.FORBIDDEN_OUTSIDE_COLLAR


def test_a_crotch_pair_may_be_allowed_by_either_digit_it_names():
    """`little+thumb` is the real shape on this candidate; it must not
    need BOTH collars to own the pair."""
    seeded = _seam(0, 5, digit="thumb")
    allowance = _allowance(rows=(seeded,))
    crotch = _seam(0, 5, digit="little+thumb")

    assert "little" not in allowance["collars"]
    verdict = pinch.classify_against_collar(crotch, allowance)
    assert verdict["verdict"] == pinch.ALLOWED_SEAM
    assert verdict["allowed_by_digit"] == "thumb"


# ------------------------------------------------------------------
# ROLL-UP: WHAT DECIDES A SIDE
# ------------------------------------------------------------------


def test_one_crossing_outside_the_collar_stops_the_side():
    allowance = _allowance()
    frames = [
        {"frac": 0.0, "intersections": [_REST_SEAM]},
        {"frac": 1.0, "intersections": [_REST_SEAM, _seam(4, 7)]},
    ]

    verdict = pinch.classify_frames_against_collar(frames, allowance)

    assert verdict["status"] == pinch.STOP
    assert verdict["forbidden_outside_collar"] == 1
    assert verdict["allowed"] == 2
    assert verdict["per_frame"][1]["FORBIDDEN_OUTSIDE_COLLAR"] == 1


def test_a_crossing_above_the_cut_fails_rather_than_stops():
    allowance = _allowance()
    frames = [
        {"frac": 0.0, "intersections": [_REST_SEAM]},
        {"frac": 1.0, "intersections": [
            dict(_REST_SEAM, classification="FORBIDDEN_CROSS_SURFACE")]},
    ]

    verdict = pinch.classify_frames_against_collar(frames, allowance)

    assert verdict["status"] == pinch.FAIL
    assert verdict["forbidden_above_cut"] == 1


def test_a_migrating_seam_that_stays_in_the_collar_passes():
    """The whole point: the old rule STOPped exactly this."""
    allowance = _allowance()
    migrated = _seam(4, 6)
    frames = [
        {"frac": 0.0, "intersections": [_REST_SEAM]},
        {"frac": 1.0, "intersections": [migrated]},
    ]

    assert pinch.classify_collision_trajectory(frames)[
        "pair_delta_status"] == pinch.STOP
    verdict = pinch.classify_frames_against_collar(frames, allowance)
    assert verdict["status"] == pinch.PASS
    assert verdict["allowed"] == 2


# ------------------------------------------------------------------
# THE 8.4.0 SEED-IMMUNITY REGRESSION
# ------------------------------------------------------------------


def _fixture():
    return json.loads(FIXTURE.read_bytes())


def _fixture_mesh(row):
    """Rebuild just the triangles this seed was actually seamed against."""
    faces = []
    for pair in row["rest_pairs"]:
        for half in pair["pair_key"]:
            triangle = [int(vertex) for vertex in half]
            if triangle not in faces:
                faces.append(triangle)
    region = {int(vertex): value["region"]
              for vertex, value in row["vertices"].items()}
    fractions = {int(vertex): value["fraction"]
                 for vertex, value in row["vertices"].items()
                 if value["fraction"] is not None}
    return faces, region, fractions


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_8_4_0_rest_seam_seeds_above_the_cut_stay_in_their_collars(side):
    document = _fixture()
    assert document["cut_fraction"] == CUT
    assert document["ring_k"] == pinch.COLLAR_RING_K
    rows = document["sides"][side]["seed_triangles_above_cut"]
    assert rows, "the fixture must pin at least one affected seed"

    for row in rows:
        faces, region, fractions = _fixture_mesh(row)
        seed_key = pinch._triangle_key(row["triangle"])
        allowance = pinch.build_collar_allowance(
            _rest_frame(row["rest_pairs"]), faces, region, fractions)

        # It really would have been dropped: this is not a vacuous fixture.
        assert pinch._collar_eligible(
            tuple(row["triangle"]), region, fractions, CUT) is False

        for digit in row["digits_whose_collar_it_seeds"]:
            collar = allowance["collars"][digit]
            keys = {tuple(key) for key in collar["triangle_keys"]}
            assert seed_key in keys, (
                f"{side} seed {row['triangle_index']} was filtered out of "
                f"its own {digit} collar")
            assert (list(seed_key) in
                    [list(pinch._triangle_key(faces[index]))
                     for index in collar["seed_triangle_indices_above_cut"]])

        for pair in row["rest_pairs"]:
            assert pinch.classify_against_collar(
                pair, allowance)["verdict"] == pinch.ALLOWED_SEAM, (
                f"{side}: a rest-frame seam pair must be ALLOWED")


@pytest.mark.parametrize("side", ["Left", "Right"])
def test_the_8_4_0_expansion_stays_below_the_cut_on_both_hands(side):
    document = _fixture()["sides"][side]

    assert document["max_digit_fraction_in_seeds"] >= CUT
    assert document["max_digit_fraction_in_expanded_ring"] < CUT


# ------------------------------------------------------------------
# THE COMMITTED BILATERAL EVIDENCE DOCUMENT
# ------------------------------------------------------------------

EVIDENCE = (pathlib.Path(__file__).resolve().parents[3] / "docs" / "r14" /
            "evidence" / "z25-evaluated-refinement" / "collar-allowance.json")


def test_the_committed_collar_document_is_bound_and_self_consistent():
    document = json.loads(EVIDENCE.read_bytes())

    assert document["schema"] == "af-z25-collar-allowance/1"
    assert document["ring_k"] == 1
    assert document["cut_fraction"] == CUT
    assert document["bilateral_derivation"] == "INDEPENDENT"
    assert document["rest_source_sha256"] == (
        "fe7707d87fbf170f42a53b71de1fa84b5a6c6c4dde11e1106dd0117ad1281f3c")
    assert document["candidate_sha256"] == (
        "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")

    for side in ("Left", "Right"):
        allowance = document["sides"][side]
        assert allowance["rest_frac"] == 0.0
        assert allowance["ring_k"] == 1
        assert allowance["canonical_sha256"] == (
            pinch._collar_canonical_sha256(allowance))
        assert allowance["expanded_ring_is_below_the_cut"] is True
        assert allowance["max_digit_fraction_in_expanded_ring"] < CUT
        # The seed exemption is live on this candidate, not theoretical.
        assert allowance["max_digit_fraction_in_seeds"] >= CUT


def test_the_committed_collar_document_did_not_mirror_one_hand_onto_the_other():
    document = json.loads(EVIDENCE.read_bytes())
    left = document["sides"]["Left"]
    right = document["sides"]["Right"]

    assert left["canonical_sha256"] != right["canonical_sha256"]
    # The Left hand has an index collar the Right hand does not, which a
    # component mirror would have manufactured on both.
    assert "index" in left["collars"]
    assert "index" not in right["collars"]
    for digit in set(left["collars"]) & set(right["collars"]):
        assert (left["collars"][digit]["triangle_indices"] !=
                right["collars"][digit]["triangle_indices"])


def test_the_seed_immunity_fixture_binds_the_candidate_it_was_measured_on():
    """A fixture that named no candidate would drift silently onto the
    next lineage and keep passing."""
    document = _fixture()

    assert document["schema"] == "af-collar-seed-immunity/1"
    assert document["candidate_sha256"] == (
        "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")
    assert document["coarse_probe_sha256"] == (
        "fe7707d87fbf170f42a53b71de1fa84b5a6c6c4dde11e1106dd0117ad1281f3c")
    assert set(document["sides"]) == {"Left", "Right"}
    # Both hands were derived independently and neither was mirrored, so
    # the affected triangle ids must NOT coincide.
    left = {row["triangle_index"]
            for row in document["sides"]["Left"]["seed_triangles_above_cut"]}
    right = {row["triangle_index"]
             for row in document["sides"]["Right"]["seed_triangles_above_cut"]}
    assert left and right and not (left & right)
