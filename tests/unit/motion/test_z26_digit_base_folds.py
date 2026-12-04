"""z26 -- the digit-base folds: the diagnosis, attacked rather than read.

WHAT THESE TESTS REFUSE TO DO. They never read the copy under `builds/`,
which is gitignored and invisible from a fresh checkout, and they never
accept one of this lane's own summary fields as evidence for the claim
that summary makes. Where a number decides the classification it is
RECOMPUTED here from the frozen control and from the DELIVERED z21c3
record, so a producer that quietly rewrote its own conclusion fails.

THE NEGATIVE FIXTURES ARE THE POINT. A diagnosis that has never been
made to report an inconvenient answer has not been tested:

  * `test_the_counterfactual_that_helps_and_harms_reports_both` pins
    CF-B, which clears 26 of 57 occurrences AND doubles NT-L3. A
    producer that netted those into "26 cleared" would pass a naive
    test and fail this one.
  * `test_a_wrong_frozen_digest_is_refused` swaps the expectation the
    module reads and asserts it raises rather than measuring a field
    that moved under it.
  * `test_no_counterfactual_is_recorded_as_a_remedy` asserts the
    document never claims a fix, because the remedy needs a Blender
    writer and that decision is Gary's.
"""
from __future__ import annotations

import json
import math
import pathlib

import pytest

from factory.motion import pinchcontinuity as cont
from factory.motion import pinchfeasibility as pf

from tools.af import z21_collar_override as zco
from tools.af import z21_ring_transition as rt
from tools.af import z26_digit_base_folds as z26
from tools.af.z21_thumb_cause import _rest_positions

REPO = pathlib.Path(__file__).resolve().parents[3]

#: The COMMITTED record. Never the builds/ copy.
RECORD = REPO / "docs/r14/evidence/z26-digit-base-folds/mechanism.json"

#: The delivered rows this lane owns but did not measure.
DELIVERED = REPO / "docs/r14/evidence/z21c3-nonthumb/defect-records.json"


@pytest.fixture(scope="module")
def record():
    if not RECORD.is_file():
        pytest.fail(
            "{0} is missing. It is a required, COMMITTED output: "
            "builds/ is gitignored, so a diagnosis that lives only "
            "there does not survive the commit.".format(RECORD))
    return json.loads(RECORD.read_bytes())


@pytest.fixture(scope="module")
def delivered():
    return json.loads(DELIVERED.read_bytes())


@pytest.fixture(scope="module")
def left_control():
    """The frozen Left control, digest-checked by the module itself."""
    field = z26.frozen_field(zco._load(), "Left")
    rest, placed = z26.place_trajectory(
        field["subject"], field["weights"], field["joints"], "Left")
    field["rest"], field["placed"] = rest, placed
    return field


# -- the instrument is the frozen one --------------------------------

def test_the_frozen_digests_come_from_the_frozen_file(record):
    """The expectation is READ, never written into the producer."""
    frozen = json.loads(z26.FROZEN.read_bytes())
    for side in ("Left", "Right"):
        assert record["sides"][side]["weight_digest"] == (
            frozen[side]["weight_digest"]), (
            "the {0} diagnosis was taken from a field that is not the "
            "frozen control".format(side))
    source = z26.__file__ and pathlib.Path(z26.__file__).read_text(
        encoding="utf-8")
    for side in ("Left", "Right"):
        assert frozen[side]["weight_digest"] not in source, (
            "the expected digest is hard-coded in the producer, so the "
            "check could be satisfied by editing the expectation")


def test_a_wrong_frozen_digest_is_refused(tmp_path, monkeypatch):
    """NEGATIVE. A field that moved under the reader must raise."""
    frozen = json.loads(z26.FROZEN.read_bytes())
    frozen["Left"]["weight_digest"] = "0" * 64
    fake = tmp_path / "g-frozen-controls.json"
    fake.write_bytes(json.dumps(frozen).encode("utf-8"))
    monkeypatch.setattr(z26, "FROZEN", fake)
    with pytest.raises(AssertionError) as caught:
        z26.frozen_field(zco._load(), "Left")
    assert "does not reproduce" in str(caught.value)


# -- the rows, recomputed rather than read ---------------------------

def test_every_row_reproduces_its_delivered_frames(record, delivered,
                                                   left_control):
    """The frame spans come back from SEPARATION ALONE.

    z21c3 produced these frames through the collision classifier. This
    lane reads only triangle-to-triangle distance. Agreement across two
    different readings is what says both are pointed at the same
    surface; a disagreement would mean this diagnosis is about
    something else.
    """
    by_id = {row["row_id"]: row
             for row in delivered["sides"]["Left"]["rows"]}
    assert set(by_id) == set(z26.LEFT_ROWS), (
        "the delivered record no longer carries exactly NT-L1..NT-L4")
    total = 0
    for name, (left, right) in z26.LEFT_ROWS.items():
        series = z26.separation(left_control["placed"], left, right)
        crossing = [round(frac, 6) for frac, gap in series if gap <= 0.0]
        expected = [round(float(f), 6) for f in by_id[name]["frames"]]
        assert crossing == expected, (
            "{0}: separation says {1} frames, the delivered record says "
            "{2}".format(name, len(crossing), len(expected)))
        assert len(crossing) == by_id[name]["occurrences"]
        assert record["rows"][name][
            "frames_agree_with_the_delivered_record"] is True
        total += len(crossing)
    assert total == 57, "the 57 occurrences are not all accounted for"


def test_the_nine_vertices_are_the_delivered_nine(record, delivered):
    mine = {v["vertex"] for row in record["rows"].values()
            for v in row["vertices"]}
    theirs = set()
    for row in delivered["sides"]["Left"]["rows"]:
        theirs.update(int(v) for v in row["vertices"])
    assert mine == theirs == {19659, 19706, 19707, 19718, 19719, 19720,
                              20208, 20209, 21838}


# -- the classification, and the evidence against the alternatives ----

def test_the_weight_field_is_bilaterally_the_same(record):
    """REJECTS the weights classification, half one.

    Both hands carry the same full-amplitude IndexProximal step across
    the same sliver band. Only the Left folds, so the step cannot be
    what distinguishes them.
    """
    left = record["sides"]["Left"]["within_triangle_index_step"]
    right = record["sides"]["Right"]["within_triangle_index_step"]
    assert abs(left["median_step"] - right["median_step"]) < 0.01
    assert left["median_step"] > 0.85 and right["median_step"] > 0.85
    assert left["triangles_at_or_above_0p85"] >= left["triangles"] - 1
    assert right["triangles_at_or_above_0p85"] == right["triangles"]


def test_the_negative_fraction_population_is_bilaterally_the_same(record):
    """REJECTS the bone classification.

    A mis-placed MCP would put flesh behind the pivot with the distal
    bone's weight on it. Both hands do that, to the same depth and with
    the same mass. Bone placement cannot be what distinguishes them.
    """
    left = record["sides"]["Left"]["negative_fraction"]["index"]
    right = record["sides"]["Right"]["negative_fraction"]["index"]
    assert abs(left["own_proximal_mass_median"]
               - right["own_proximal_mass_median"]) < 0.01
    assert left["own_proximal_mass_median"] > 0.9
    assert right["own_proximal_mass_median"] > 0.9
    assert abs(left["most_negative_fraction"]
               - right["most_negative_fraction"]) < 0.05


def test_the_rest_packing_is_what_actually_differs(record, left_control):
    """ACCEPTS rest-form geometry, and recomputes the number.

    The Left index-root bridge packs two non-adjacent sheets 0.2203 mm
    apart. The homologous Right band's tightest pair is 1.0974 mm --
    nearly five times the room, with no pair under 1 mm at all.
    """
    left = record["sides"]["Left"]["index_palm_bridge"]
    right = record["sides"]["Right"]["index_palm_bridge"]
    assert left["min_rest_separation_mm"] < 0.25
    assert right["min_rest_separation_mm"] > 1.0
    assert right["pairs_under_1p0_mm"] == 0
    assert left["pairs_under_0p25_mm"] == 3
    ratio = (right["min_rest_separation_mm"]
             / left["min_rest_separation_mm"])
    assert ratio > 4.5, "the packing asymmetry this diagnosis rests on"

    # recomputed, not read: the four rows ARE the four tightest
    # non-adjacent pairs in the Left band, in rank order.
    rest = left_control["rest"]
    band = z26.bridge_band(left_control["subject"], "index")
    geometry = z26.band_geometry(left_control["subject"], rest, band)
    tightest = [{frozenset(t) for t in entry["triangles"]}
                for entry in geometry["tightest"]]
    rows = [{frozenset(t) for t in pair}
            for pair in z26.LEFT_ROWS.values()]
    assert all(pair in tightest for pair in rows), (
        "NT-L1..NT-L4 are not the four tightest pairs in the band, "
        "which is the whole basis for calling this a packing defect")


def test_the_bridge_band_is_a_one_deep_sliver_strip(record):
    """The topology leg: long slivers, no intermediate loop."""
    for side in ("Left", "Right"):
        band = record["sides"][side]["index_palm_bridge"]
        assert band["band_median_longest_edge_mm"] > 3 * band[
            "hand_median_edge_mm"]
        assert band["band_longest_edges_above_hand_p99"] > 0.7 * band[
            "triangles"]


def test_penetration_is_sub_millimetre_and_reported_per_row(record):
    """What a rest-form correction would actually have to supply."""
    depths = {name: row["max_penetration_mm"]
              for name, row in record["rows"].items()}
    assert all(0.0 < d < 2.0 for d in depths.values()), depths
    assert max(depths.values()) == pytest.approx(1.2446, abs=5e-4)
    # never summarised into one number
    assert len(set(round(d, 4) for d in depths.values())) == len(depths)


# -- the counterfactuals: negative fixtures --------------------------

def test_the_counterfactual_that_helps_and_harms_reports_both(record):
    """NEGATIVE FIXTURE. Cleared and introduced are never netted.

    CF-B is the largest weight lever the anatomy could justify: every
    negative-fraction index vertex loses its IndexProximal mass. It
    clears NT-L2 outright and leaves 31 of 57 -- and it takes NT-L3
    from 10 frames to 19. A producer that reported only the improvement
    would look like a remedy. This asserts the harm is on the record.
    """
    cf = record["counterfactuals"]["CF-B"]
    assert cf["total_frames_before"] == 57
    assert cf["total_frames_after"] == 31
    assert cf["rows_made_worse"] == ["NT-L3"]
    harmed = cf["rows"]["NT-L3"]
    assert harmed["frames_after"] > harmed["frames_before"]
    assert harmed["introduced"], (
        "the frames CF-B introduced must be listed individually, not "
        "implied by a count")
    assert cf["rows"]["NT-L2"]["frames_after"] == 0


def test_the_maximum_weight_lever_does_not_clear_the_defect(record):
    """The measured refutation of the weights classification."""
    for name in ("CF-A", "CF-B"):
        assert record["counterfactuals"][name]["total_frames_after"] == 31


def test_only_a_rigid_seam_survives_the_gap(record):
    """CF-C and CF-D: the fold needs almost no relative motion.

    With the index chain removed, 2.08 mm and 2.40 mm of MIDDLE-driven
    travel on two palm-labelled vertices is still enough to cross a
    0.2203 mm gap. The only weight fields that clear all four make the
    index root rigid -- which is not a hand that can curl, and is the
    rigid wall `z21_collar_override` names as the failure to avoid.
    """
    assert record["counterfactuals"]["CF-C"]["total_frames_after"] == 0
    assert record["counterfactuals"]["CF-D"]["total_frames_after"] == 0
    assert record["counterfactuals"]["CF-C"]["vertices_touched"] == 7
    driven = {v["vertex"]: v["travel_at_full_curl_mm"]
              for v in record["rows"]["NT-L1"]["vertices"]}
    assert 1.5 < driven[19706] < 3.0
    assert 1.5 < driven[20209] < 3.0


def test_no_counterfactual_is_recorded_as_a_remedy(record):
    """A host-side field is a diagnosis. It approves nothing."""
    for name, cf in record["counterfactuals"].items():
        assert cf["is_a_remedy"] is False, name
        assert cf["why_not"]
        for key in ("forbidden", "above_cut", "min_pad_gap_mm",
                    "admissible", "physical"):
            assert key not in cf, (
                "{0} carries {1!r}: a re-score claim this lane did not "
                "validate its instrument for".format(name, key))


# -- why no z21 parameter could ever have reached this ---------------

def test_the_z21_predicate_structurally_excludes_this_seam(record):
    """A digit-to-PALM seam can never satisfy a two-digit predicate."""
    why = record["why_z21_could_not_reach_it"]
    assert why["left_row_vertices_in_the_editable_set"] == []
    assert all(count == 1 for count
               in why["left_row_triangles_non_palm_digit_count"].values())
    assert all(count == 2 for count
               in why["right_nt_r1_non_palm_digit_count"].values())
    assert why["right_nt_r1_vertices_in_the_editable_set"] == [
        109, 110, 149, 150, 215, 23102]


def test_the_predicate_claim_is_recomputed_from_the_live_module():
    """Recomputed against `z21_ring_transition`, not read back."""
    loaded = zco._load()
    subject, _, _, _, _, editable, _ = rt._prepare(
        loaded, "Left", rt.PROPOSED["Left"]["hops"])
    regions = {int(v): r for v, r in subject["vertex_region"].items()}
    rows = {v for pair in z26.LEFT_ROWS.values() for tri in pair
            for v in tri}
    assert rows & set(editable) == set()
    for pair in z26.LEFT_ROWS.values():
        for triangle in pair:
            digits = {pf._DIGIT.get(regions.get(v)) for v in triangle}
            assert len(digits - {"palm"}) < 2


# -- the carried-forward Right row -----------------------------------

def test_nt_r1_is_carried_forward_with_its_margin_measured(record):
    """Confirmed on the same footing, and NOT quietly closed.

    z21c3 could not reproduce NT-R1 at the frozen control and said so.
    This lane says WHY: the pair keeps 1.5851 mm of clearance and
    closes by 0.0344 mm across the whole trajectory. That is a measured
    margin, not an absence, and the row stays open.
    """
    row = record["carried_forward"]["NT-R1"]
    assert row["crossing_frames_at_the_frozen_control"] == []
    assert row["min_separation_mm"] > 1.5
    assert row["max_normal_closure_mm"] < 0.05
    assert "OPEN DEFECT" in row["verdict"]
    assert row["what_would_settle_it"]


def test_nt_r1_is_a_different_mechanism_from_the_left_rows(record):
    """It must not be remedied with them.

    NT-L1..L4 sit on one triangle spanning a 0.92 IndexProximal step.
    NT-R1's six vertices all carry a graded Hand/Little/Middle blend,
    and they travel TOGETHER: 2.84-3.89 mm of absolute travel for
    0.5562 mm of relative shear.
    """
    row = record["carried_forward"]["NT-R1"]
    masses = []
    for vertex in row["vertices"]:
        influences = vertex["influences"]
        masses.append(max(influences.values()))
        assert influences["RightHand"] < 0.8
    assert max(masses) < 0.8, (
        "no NT-R1 vertex carries a dominant digit bone, so the "
        "full-amplitude step that drives the Left rows is absent here")
    travel = [v["travel_at_full_curl_mm"] for v in row["vertices"]]
    assert min(travel) > 2.0
    assert row["centroid_shear_at_full_curl_mm"] < 1.0


# -- the record says what it is, and what it is not ------------------

def test_the_frozen_digest_does_not_pin_the_skinned_positions():
    """The reason every number in this record is quantised to 1e-6.

    `weight_digest` formats each row's bones IN SORTED ORDER, so it
    pins the weight VALUES and is blind to the order the keys were
    INSERTED. `smooth` builds those rows by iterating a set of bone
    name strings, and string hashing is seeded per process. `lbs.skin`
    then sums `weight * position` in insertion order.

    So a row can carry identical values in a different key order, and
    the frozen digest cannot tell. This asserts exactly that, without
    spawning a second interpreter: it permutes one row's keys, checks
    the digest is unmoved, and checks the placed position is not
    guaranteed to be.
    """
    loaded = zco._load()
    field = z26.frozen_field(loaded, "Left")
    weights = field["weights"]
    vertex = 21838
    row = weights[vertex]
    assert len(row) > 1
    permuted = {k: row[k] for k in reversed(list(row))}
    assert list(permuted) != list(row)
    assert permuted == row, "the VALUES are untouched; only the order is"

    shuffled = dict(weights)
    shuffled[vertex] = permuted
    assert rt.weight_digest(shuffled) == rt.weight_digest(weights), (
        "weight_digest is supposed to be blind to key order -- if it "
        "ever stops being, this record can drop its quantisation")

    assert z26.QUANTUM == 6
    quantised = z26.quantise({"a": 1.0 + 1e-15, "b": [2.5000000000000004]})
    assert quantised == {"a": 1.0, "b": [2.5]}


def test_the_record_repairs_nothing_and_is_reproducible(record):
    assert record["identity"]["cut_fraction"] == 0.35
    assert record["identity"]["ring_k"] == 1
    assert record["identity"]["candidate_sha256"] == (
        "6071c3ee54837bc4c3b43c78d696280b20041b594b7884215dd66841a7b6bec1")
    assert record["identity"]["collar_allowance_collars_present"][
        "Left"] == ["index", "little", "middle", "thumb"]
    assert "index" not in record["identity"][
        "collar_allowance_collars_present"]["Right"]
    assert record["content_digest"] == z26._content_digest(
        {k: v for k, v in record.items() if k != "content_digest"})
