"""The landmark-record producer: refusals first, then the measurement.

Every negative fixture is a hand the producer WOULD have accepted if it
took a fraction, borrowed a digit, or mirrored a side. Each asserts the
typed exception AND that the measurement travels with it.
"""
from __future__ import annotations

import io
import json
import tokenize
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from factory.handmap import landmark_record as lr
import synthetic_hand5 as sh
from handmap_support import mesh_of, produce_for, produce_with
from factory.handmap import HandMapError, require_valid_record, validate_record


# ---------------------------------------------------------------- refusals
def test_four_lobes_raise_with_the_curve():
    with pytest.raises(lr.DigitCountError) as info:
        produce_for(sh.four_digit_design())
    curve = info.value.measurement["lobe_curve"]
    assert len(curve) == lr.SWEEP_RADII
    assert max(row["digits"] for row in curve) == 4
    assert info.value.measurement["longest_five_run"] == 0


def test_two_thumbs_raise_in_the_election_not_the_count():
    """Five lobes -- the count is satisfied -- and two digits that both
    look like the thumb. The 2026-09-08 master's arrangement."""
    with pytest.raises(lr.ThumbElectionError) as info:
        produce_for(sh.two_thumb_design())
    m = info.value.measurement
    assert m["criterion_b_off_row"]["margin_m"] < lr.THUMB_MARGIN_M
    assert "station_m" in m["criterion_a_most_proximal"]


def test_order_disagreement_raises_with_both_orders():
    with pytest.raises(lr.FingerOrderError) as info:
        produce_for(sh.order_disagreement_design())
    m = info.value.measurement
    assert m["order_by_across"] != m["order_by_distance"]
    assert sorted(m["order_by_across"]) == sorted(m["order_by_distance"])


def test_order_function_refuses_a_row_it_cannot_resolve():
    """Two finger bases closer across the palm than the margin."""
    class T:
        def __init__(self, base):
            self.base = np.asarray(base)
    tubes = [T([-0.03, -0.01, 0.0]), T([-0.02, 0.04, 0.0]), T([-0.0195, 0.04, 0.0]),
             T([0.01, 0.04, 0.0]), T([0.03, 0.04, 0.0])]
    with pytest.raises(lr.FingerOrderError, match="undecidable"):
        lr.order_fingers(tubes, 0, np.zeros(3), np.array([1.0, 0.0, 0.0]))


def test_missing_pip_minimum_raises_with_the_profile():
    with pytest.raises(lr.JointMinimaError) as info:
        produce_for(sh.missing_pip_design())
    m = info.value.measurement
    assert m["tube"] == "Index"
    accepted = [row for row in m["profile"]["minima"] if row["accepted"]]
    assert len(accepted) == 1
    assert len(m["profile"]["perimeter_m"]) == lr.PROFILE_STATIONS


def test_bad_digest_is_refused_before_any_measurement():
    hand = sh.build_mesh(sh.right_hand_design())
    frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                         tuple(hand.frame_normal))
    with pytest.raises(lr.SubjectDigestError):
        lr.produce_side(hand.points, hand.triangles, hand.edges, frame,
                        hand.wrist_ring, side="Right", mesh_sha256="abc",
                        wrist_source_kind="ANATOMY")


def test_side_measured_on_another_subject_is_refused_at_assembly(right_hand):
    _hand, block = right_hand
    with pytest.raises(lr.SubjectDigestError):
        lr.produce_record({"Right": block}, mesh_sha256="b" * 64)


def test_substituted_landmark_is_refused_by_the_validator(bilateral_record, contract):
    record = deepcopy(bilateral_record)
    row = next(r for r in record["sides"]["Left"]["landmarks"]
               if r["id"] == "Left.digit.Thumb.CMC")
    row["substituted"] = True
    with pytest.raises(HandMapError) as info:
        require_valid_record(record, contract)
    assert any("substituted" in p for p in info.value.problems)


def test_mirrored_bilateral_record_is_refused_by_the_validator(bilateral_record, contract):
    record = deepcopy(bilateral_record)
    record["mirrored"] = True
    problems = validate_record(record, contract)
    assert any("mirrored:true may not satisfy a bilateral requirement" in p
               for p in problems)


def test_borrowed_index_is_refused_by_the_validator(bilateral_record, contract):
    record = deepcopy(bilateral_record)
    row = next(r for r in record["sides"]["Right"]["landmarks"]
               if r["id"] == "Right.digit.Middle.PIP")
    row["borrowed_vertex_index"] = 4912
    problems = validate_record(record, contract)
    assert any("borrowed vertex" in p for p in problems)


def test_producer_has_no_mirror_or_fraction_argument():
    import inspect
    for fn in (lr.produce_side, lr.produce_record):
        names = set(inspect.signature(fn).parameters)
        assert not names & {"mirror", "mirrored", "fallback", "split", "fraction"}, names


def test_producer_source_carries_no_fallback_token():
    """Tripwire beside the typed refusals: the CODE (strings and comments
    tokenised out) names no substitution, mirror or split fallback."""
    source = Path(lr.__file__).read_text(encoding="utf-8")
    code = " ".join(tok.string for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                    if tok.type not in (tokenize.STRING, tokenize.COMMENT))
    for token in ("FINGER_SPLIT", "substituted", "mirrored_from",
                  "borrowed_vertex_index", "mirror"):
        assert token not in code, token


# ---------------------------------------------------------------- measurement
def _joint_rows(block, digit):
    rows = [r for r in block["landmarks"] if r["kind"] == "digit_joint" and r["digit"] == digit]
    return rows


@pytest.mark.parametrize("which", ["right_hand", "left_hand"])
def test_measured_joints_land_on_the_design(which, request):
    hand, block = request.getfixturevalue(which)
    for digit in lr.DIGITS:
        designed = sh.designed_joints_m(hand.design, digit)
        rows = _joint_rows(block, digit)
        expect = lr.THUMB_JOINTS if digit == "Thumb" else lr.FINGER_JOINTS
        assert [r["joint"] for r in rows] == list(expect)
        errors_mm = [1000.0 * float(np.linalg.norm(np.asarray(r["position_m"]) - g))
                     for r, g in zip(rows, designed)]
        # base: the junction is the sphere-cut boundary, a few mm up the tube
        assert errors_mm[0] < 5.0, (digit, errors_mm)
        # interior minima: the constrictions, to station resolution
        assert errors_mm[1] < 1.5 and errors_mm[2] < 1.5, (digit, errors_mm)
        # tip: the cap vertex exactly
        assert errors_mm[3] < 1.0e-6, (digit, errors_mm)


def test_thumb_and_order_agree_on_both_sides(right_hand, left_hand):
    for hand, block in (right_hand, left_hand):
        names = block["extraction"]["finger_order"]["names"]
        ex = block["extraction"]
        # the elected thumb IS the designed thumb: its tube holds the design's tip vertex
        thumb_seed = ex["thumb_election"]["criterion_a_most_proximal"]["winner"]
        assert names[thumb_seed] == "Thumb"
        assert ex["finger_order"]["order_by_across"] == ex["finger_order"]["order_by_distance"]
        assert ex["five_lobe_run"]["length"] >= lr.FIVE_LOBE_RUN


def test_record_passes_the_real_validator(bilateral_record, contract):
    assert validate_record(bilateral_record, contract) == []
    assert require_valid_record(bilateral_record, contract) is bilateral_record


def test_record_flags_and_provenance(bilateral_record):
    assert bilateral_record["mirrored"] is False
    assert bilateral_record["bilateral_requirement"] is True
    digest = bilateral_record["subject"]["mesh_sha256"]
    for side in ("Left", "Right"):
        rows = bilateral_record["sides"][side]["landmarks"]
        joints = [r for r in rows if r["kind"] == "digit_joint"]
        assert len(joints) == 20
        for r in joints:
            assert r["provenance"] == "MEASURED"
            assert r["source_mesh_sha256"] == digest
            assert 0.0 < r["confidence"] <= 1.0
            assert "substituted" not in r and "mirrored_from" not in r
        assert "palm_frame" in bilateral_record["sides"][side]
    sym = bilateral_record["symmetry_report"]
    assert sym["max_residual_m"] is not None
    assert "never applied" in sym["rule"]


def test_symmetry_residual_is_reported_not_applied(bilateral_record):
    """The two synthetic DESIGNS are exact mirrors; the meshes are not
    quite (the ring phase of `_perp_basis` does not mirror), so the
    sphere-cut junction rings pick different vertices and the residual
    is ~1.3 mm rather than zero. It is reported; the Left's numbers
    are still its own."""
    sym = bilateral_record["symmetry_report"]
    assert 0.0 < sym["max_residual_m"] < 2.0e-3
    left = {r["id"]: r for r in bilateral_record["sides"]["Left"]["landmarks"]}
    right = {r["id"]: r for r in bilateral_record["sides"]["Right"]["landmarks"]}
    lt = left["Left.digit.Index.TIP"]["measurement"]["vertex_index"]
    rt = right["Right.digit.Index.TIP"]["measurement"]["vertex_index"]
    assert lt == rt  # same construction order on separately built meshes


def test_wrist_source_kind_is_declared_not_assumed(right_hand):
    _hand, block = right_hand
    wrist = next(r for r in block["landmarks"] if r["kind"] == "wrist_interface")
    assert wrist["source_kind"] == "ANATOMY" and wrist["anatomical_provenance"] is True
    hand = sh.build_mesh(sh.right_hand_design())
    frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                         tuple(hand.frame_normal))
    cuff = lr.produce_side(hand.points, hand.triangles, hand.edges, frame,
                           hand.wrist_ring, side="Right", mesh_sha256=hand.mesh_sha256,
                           wrist_source_kind="COSTUME_BOUNDARY")
    wrist = next(r for r in cuff["landmarks"] if r["kind"] == "wrist_interface")
    assert wrist["anatomical_provenance"] is False


# ---------------------------------------------------------------- instruments
def test_components_matches_union_find_on_a_broken_ring():
    edges = np.array([[0, 1], [1, 2], [2, 3], [4, 5], [6, 6]])
    groups = lr.components(np.arange(7), edges, 7)
    assert [sorted(g.tolist()) for g in groups] == [[0, 1, 2, 3], [4, 5], [6]]


def test_prominence_ignores_a_shallow_dip():
    values = [10, 10, 9.9, 10, 10, 6, 10, 10, 8, 10, 10]
    found = {i: p for i, _v, p in lr.minima_with_prominence(values)}
    assert found[5] == pytest.approx(4.0)
    assert found[8] == pytest.approx(2.0)
    assert found[2] == pytest.approx(0.1)


# ------------------------------------------- the Lord Z measurement options
#
# Three options, all caller-supplied, all defaulting to what the shared
# instrument already did. They exist because Lord Z's RETOPOLOGY lost
# creases its own sculpt carries: Little's proximal crease measures
# 3.096 mm of perimeter prominence on the 1.93M-triangle hand4-a source
# and 0.019 mm on the 8,000-triangle retopology of it. Every test below
# is a negative fixture for a campaign that would otherwise have moved a
# joint to where the flattened surface put it.


def _interior(block, digit):
    rows = [r for r in block["landmarks"]
            if r["kind"] == "digit_joint" and r.get("digit") == digit]
    return [np.asarray(r["position_m"]) for r in rows]


def test_the_options_default_to_exactly_what_the_instrument_already_did():
    """Passing every option at its default changes nothing at all.

    The shared instrument measures four other campaigns. If the defaults
    were not bit-identical this would be a silent re-measurement of all
    of them, which is the one outcome the approval forbade.
    """
    _h, plain = produce_for(sh.right_hand_design())
    _h2, explicit = produce_with(
        sh.right_hand_design(), profile_mesh=None,
        profile_radius_factor=lr.PROFILE_RADIUS_FACTOR,
        profile_stations=lr.PROFILE_STATIONS,
        selection=lr.SELECT_MOST_PROMINENT, absolute_prominence=None,
        smooth_stations=lr.PROFILE_SMOOTH_STATIONS,
        joint_windows=None, joint_windows_source=None)
    plain = deepcopy(plain)
    explicit = deepcopy(explicit)
    plain["extraction"].pop("measurement_options")
    explicit["extraction"].pop("measurement_options")
    assert json.dumps(explicit, sort_keys=True) == json.dumps(plain, sort_keys=True)


def test_the_options_are_recorded_so_a_record_says_how_it_was_measured():
    _h, block = produce_with(sh.three_crease_design(),
                             selection=lr.SELECT_MOST_DISTAL,
                             absolute_prominence=0.004)
    opts = block["extraction"]["measurement_options"]
    assert opts["selection"] == "most_distal"
    assert opts["absolute_prominence_m"] == pytest.approx(0.004)
    assert opts["profile_mesh_supplied"] is False
    profile = block["extraction"]["tubes"]["Index"]["profile"]
    assert profile["selection"] == "most_distal"
    assert "caller-supplied absolute" in profile["prominence_rule"]


def test_a_crease_below_the_relative_floor_is_refused_on_the_subjects_own_surface():
    """The retopology's defect, reproduced: the joints are exactly where
    the design puts them and the perimeter dip left behind is smaller
    than 4 % of the median, so the producer REFUSES rather than
    inventing one. That refusal is correct and must not be relaxed."""
    with pytest.raises(lr.JointMinimaError) as info:
        produce_for(sh.flattened_design())
    profile = info.value.measurement["profile"]
    accepted = [r for r in profile["minima"] if r["accepted"]]
    assert len(accepted) < 2
    assert "% of the median perimeter" in profile["prominence_rule"]


def test_an_absolute_floor_replaces_the_fraction_of_the_median():
    _h, block = produce_with(sh.right_hand_design(), absolute_prominence=0.004)
    profile = block["extraction"]["tubes"]["Index"]["profile"]
    assert profile["prominence_floor_m"] == pytest.approx(0.004)
    assert profile["median_perimeter_m"] * lr.MIN_PROMINENCE_FRACTION         != pytest.approx(0.004)
    assert "caller-supplied absolute" in profile["prominence_rule"]


def test_the_source_surface_supplies_the_profile_the_subject_lost():
    """The whole point of the change. The subject is the flattened hand
    -- which refuses on its own surface, above -- and the profile is
    swept on the creased source occupying the same space. The joints
    land on the DESIGN, not on the flattened surface's noise."""
    design = sh.right_hand_design()
    _h, block = produce_with(design, subject=sh.flattened_design(),
                             profile_mesh=mesh_of(design),
                             absolute_prominence=0.004)
    for digit in ("Index", "Middle", "Ring", "Little"):
        key = sh.designed_joints_m(design, digit)
        got = _interior(block, digit)
        assert np.linalg.norm(got[0] - key[0]) < 5.0e-3
        assert np.linalg.norm(got[1] - key[1]) < 1.5e-3
        assert np.linalg.norm(got[2] - key[2]) < 1.5e-3
        assert np.linalg.norm(got[3] - key[3]) < 1.0e-9
    assert block["extraction"]["measurement_options"]["profile_mesh_supplied"]
    source = block["extraction"]["tubes"]["Index"]["profile"]["profile_source"]
    assert "cylinder" in source and "supplied mesh" in source


def test_a_profile_mesh_that_is_not_co_located_raises_rather_than_measuring_it():
    """A surface offered as the subject's own, sitting 400 mm away. The
    cylinder about the tube's axis catches nothing and the producer says
    so -- it never falls back to the subject's own triangles, because a
    silent fallback is how the flattened profile got measured in the
    first place."""
    with pytest.raises(lr.TubeError) as info:
        produce_with(sh.right_hand_design(),
                     profile_mesh=mesh_of(sh.displaced_design()),
                     absolute_prominence=0.004)
    assert "not co-located" in str(info.value)


def test_most_distal_takes_pip_and_dip_where_most_prominent_mixes_schemes():
    """Three creases per finger, the DIP the faintest -- hand4-a's own
    arrangement. "The two deepest" then takes MCP and PIP; "the two most
    distal" takes PIP and DIP. Both choose among ACCEPTED minima; neither
    invents one."""
    design = sh.three_crease_design()
    _h, deepest = produce_with(design)
    _h2, distal = produce_with(design, selection=lr.SELECT_MOST_DISTAL)
    for digit in ("Index", "Middle", "Ring", "Little"):
        key = sh.designed_joints_m(design, digit)          # base, c0, c1, c2, tip
        assert len(key) == 5
        got_deep = _interior(deepest, digit)
        got_distal = _interior(distal, digit)
        # the deepest pair is the PROXIMAL two creases
        assert np.linalg.norm(got_deep[1] - key[1]) < 1.5e-3
        assert np.linalg.norm(got_deep[2] - key[2]) < 1.5e-3
        # the distal pair is the DISTAL two
        assert np.linalg.norm(got_distal[1] - key[2]) < 1.5e-3
        assert np.linalg.norm(got_distal[2] - key[3]) < 1.5e-3
        # and the digit base -- the MCP anchor -- is the same landmark
        assert np.linalg.norm(got_distal[0] - got_deep[0]) < 1.0e-12


def test_most_distal_still_refuses_when_only_one_minimum_is_accepted():
    """Selecting differently is not a way past the refusal."""
    with pytest.raises(lr.JointMinimaError):
        produce_with(sh.missing_pip_design(), selection=lr.SELECT_MOST_DISTAL)


def test_an_unknown_selection_rule_is_refused_by_name():
    with pytest.raises(ValueError) as info:
        produce_with(sh.right_hand_design(), selection="most_medial")
    assert "most_medial" in str(info.value)
    with pytest.raises(ValueError):
        lr.measure_tube(None, None, None, None, selection="deepest")


def _station(block, digit, joint):
    for lm in block["landmarks"]:
        if lm.get("digit") == digit and lm.get("joint") == joint:
            return lm["measurement"]["station_index"]
    raise AssertionError("no %s.%s in the block" % (digit, joint))


def test_the_profile_contour_is_chosen_by_the_tubes_own_vertices(monkeypatch):
    """A bowed finger's chord is not where the finger is.

    The sweep plane is right -- perpendicular to the base-to-tip chord --
    but on that plane several digits are cut at once, and the one to
    measure has to be identified. Nearest-to-the-chord is the obvious
    rule and it is wrong: a finger bows off its own chord while its
    neighbours stay where they are, so past the bend the chord is nearer
    a neighbour than it is to this finger. Nearest-to-THIS-TUBE'S-OWN-
    VERTICES cannot drift that way, because those vertices are the
    finger.

    `PROFILE_ANCHOR_BAND = 0` is the old rule exactly -- an empty slab
    falls back to the chord point -- so this is the same code measuring
    the same mesh under the two rules, and the designed crease is the
    referee.
    """
    design = sh.bowed_middle_design(26.0)
    stations = 120
    designed = 0.45 * stations - 0.5              # the Middle's PIP

    _h, anchored = produce_with(design, profile_mesh=mesh_of(design),
                                profile_stations=stations,
                                absolute_prominence=0.0005)
    monkeypatch.setattr(lr, "PROFILE_ANCHOR_BAND", 0.0)
    _h2, chorded = produce_with(design, profile_mesh=mesh_of(design),
                                profile_stations=stations,
                                absolute_prominence=0.0005)

    anchored_err = abs(_station(anchored, "Middle", "PIP") - designed)
    chorded_err = abs(_station(chorded, "Middle", "PIP") - designed)
    assert anchored_err <= 3.0, anchored_err
    assert chorded_err >= 5.0, chorded_err
    # and the straight digits either side are unaffected by the rule,
    # because their chord runs down the middle of them
    for digit in ("Index", "Ring"):
        for joint in ("PIP", "DIP"):
            assert _station(anchored, digit, joint) == _station(chorded, digit,
                                                                joint)


def test_the_anchor_is_recorded_station_by_station():
    """A rule nothing reports cannot be checked afterwards."""
    design = sh.bowed_middle_design(26.0)
    hand = sh.build_mesh(design)
    _h, block = produce_with(design, profile_mesh=(hand.points, hand.triangles),
                             profile_stations=90, absolute_prominence=0.0005)
    for name, row in block["extraction"]["tubes"].items():
        assert row["profile"]["anchored_stations"] == 90, name


# ------------------------------------------------ the fingernail spike
def _accepted(block, digit, stations):
    rows = block["extraction"]["tubes"][digit]["profile"]["minima"]
    return [((r["station_index"] + 0.5) / stations, r["prominence_m"] * 1000.0)
            for r in rows if r["accepted"]]


#: between the designed PIP (0.50) and the designed DIP (0.72), where
#: `nailed_design` puts a nail and where no crease exists. The measured
#: creases land at t 0.52 and 0.71-0.73 on the tube, so this band holds
#: the artefact and nothing else.
BARE_BAND = (0.57, 0.69)


def test_a_fingernail_spike_invents_a_crease_and_a_median_removes_it():
    """The defect that stopped the Lord Z digit rig, reproduced.

    hand4-a's distal "creases" were never waists. Every digit grows a
    nail proud of the skin; the cutting plane grazes it for ONE station
    and the perimeter spikes UPWARD. Prominence is the highest ground a
    minimum meets walking away, so the spike hands its whole height to
    the ordinary value beside it and that value is reported as a crease
    -- 2.63 mm on the Index, 6.52 mm on the Thumb, 17.27 mm on the
    Middle, on a surface that is smooth there.

    So the fixture puts a one-ring nail on BARE digit, on the declining
    side, and the referee is the band between the designed PIP and DIP:
    a crease inside it is manufactured. Unfiltered the producer accepts
    one on every finger. A running median of seven stations erases all
    four while the three designed creases stay within two stations of
    where they were and keep at least 70 % of their depth.
    """
    design = sh.nailed_design(3.0)
    stations = sh.NAIL_STATIONS
    fingers = ("Index", "Middle", "Ring", "Little")

    _h, raw = produce_with(design, profile_stations=stations,
                           absolute_prominence=0.0002, smooth_stations=1)
    _h2, med = produce_with(design, profile_stations=stations,
                            absolute_prominence=0.0002, smooth_stations=7)

    for digit in fingers:
        fake = [r for r in _accepted(raw, digit, stations)
                if BARE_BAND[0] < r[0] < BARE_BAND[1]]
        assert len(fake) == 1, (digit, _accepted(raw, digit, stations))
        assert [r for r in _accepted(med, digit, stations)
                if BARE_BAND[0] < r[0] < BARE_BAND[1]] == [], digit

        designed = sorted(_accepted(raw, digit, stations),
                          key=lambda r: -r[1])[:3]
        assert min(r[1] for r in designed) > 5.0 * fake[0][1], digit
        for t, prom in designed:
            near = min(_accepted(med, digit, stations),
                       key=lambda r: abs(r[0] - t))
            assert abs(near[0] - t) <= 2.0 / stations, (digit, t, near)
            assert near[1] >= 0.70 * prom, (digit, t, prom, near)


def test_a_median_flattens_a_dip_and_the_flat_floor_is_one_crease():
    """A plateau is reported as its two ENDS, never its middle.

    `minima_with_prominence` needs a strictly higher neighbour on one
    side, which the interior of a flat floor does not have, so a floor
    three stations wide comes back as two candidates two apart -- not
    adjacent, so "merge neighbours" does not merge them. They are one
    crease and it sits at the centre.
    """
    series = [10.0, 9.0, 8.0, 7.0, 7.0, 7.0, 8.0, 9.0, 10.0]
    raw = [(i, v, p) for i, v, p in lr.minima_with_prominence(series)]
    assert [r[0] for r in raw] == [3, 5]
    collapsed = lr._collapse_plateaus(raw, series)
    assert [r[0] for r in collapsed] == [4]
    assert collapsed[0][1] == 7.0
    assert collapsed[0][2] == max(r[2] for r in raw)


def test_two_separate_creases_are_not_collapsed_into_one():
    series = [10.0, 7.0, 7.0, 10.0, 12.0, 10.0, 7.0, 7.0, 10.0]
    raw = [(i, v, p) for i, v, p in lr.minima_with_prominence(series)]
    collapsed = lr._collapse_plateaus(raw, series)
    assert [r[0] for r in collapsed] == [1, 6]


def test_an_even_or_zero_smoothing_width_is_refused_by_value():
    """A median of even width has no middle sample; zero has no window."""
    for width in (0, 2, 6, -3):
        with pytest.raises(ValueError, match="odd positive"):
            produce_with(sh.right_hand_design(), smooth_stations=width)


def test_the_smoothing_width_and_the_smoothed_profile_are_recorded():
    """A filtered measurement that does not say it was filtered is a
    perimeter series nobody can check afterwards."""
    design = sh.nailed_design(3.0)
    stations = sh.NAIL_STATIONS
    _h, plain = produce_with(design, profile_stations=stations,
                             absolute_prominence=0.0002)
    _h2, med = produce_with(design, profile_stations=stations,
                            absolute_prominence=0.0002, smooth_stations=7)

    assert plain["extraction"]["measurement_options"]["smooth_stations"] == 1
    assert med["extraction"]["measurement_options"]["smooth_stations"] == 7
    for digit, row in med["extraction"]["tubes"].items():
        profile = row["profile"]
        assert profile["smooth_stations"] == 7, digit
        assert profile["smoothed_m"] is not None, digit
        assert len(profile["smoothed_m"]) == len(profile["perimeter_m"]), digit
        # the RAW series is kept beside it, unaltered
        assert (plain["extraction"]["tubes"][digit]["profile"]["perimeter_m"]
                == profile["perimeter_m"]), digit
        assert plain["extraction"]["tubes"][digit]["profile"]["smoothed_m"]             is None, digit
# ------------------------------------------ the ruling's crease signature
#
# Gary's ruling, 2026-09-13: "Do not assign PIP/DIP merely because exactly
# two minima were accepted. For each non-thumb digit, require a complete,
# ordered, source-bound three-crease signature corresponding to MCP, PIP
# and DIP... If any expected crease is absent, ambiguous, out of order or
# outside its source-derived window, raise JointMinimaError with the
# digit, detected stations, prominence values and missing expected joint.
# Never borrow, mirror, substitute, or infer a joint from the remaining
# minima."
#
# Every refusal below is a negative fixture in this module's own sense: a
# hand the producer WOULD have measured, asserted to be refused.

#: a window table is a claim about ONE surface, so the gate requires the
#: table to say which. The campaign's real value is hand4-a's digest; any
#: well-formed digest exercises the binding.
WINDOW_SOURCE = {
    "path": "builds/_vault/generation/meshy/01a08351-4993-74aa-a001-507c767c2df9/model.glb",
    "sha256": "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0",
}

#: windows around `three_crease_design`'s measured creases -- t 0.225-0.292,
#: 0.475-0.525 and 0.708-0.725 on the fingers, 0.458 and 0.742 on the
#: thumb. Wide enough to hold one crease each, disjoint, and none of them
#: reaches the region where a nail sits.
FINGER_WINDOWS = {"MCP": (0.15, 0.38), "PIP": (0.40, 0.60), "DIP": (0.62, 0.85)}
THUMB_WINDOWS = {"MCP": (0.30, 0.60), "IP": (0.62, 0.88)}


def _windows(finger=None, thumb=None):
    table = {d: dict(FINGER_WINDOWS if finger is None else finger)
             for d in lr.FINGERS}
    table["Thumb"] = dict(THUMB_WINDOWS if thumb is None else thumb)
    return table


def _lord_z_arrangement():
    """hand4-a's actual finger, as six instruments measured it.

    TWO cross-sectional waists per finger -- MCP near t 0.25 and PIP near
    t 0.50 -- a fingernail standing proud at 0.66, and NO third waist.
    The distal "creases" the first digit rig reported were the nail; a
    running median of seven stations returns 0.000 mm there, which is
    what this fixture reproduces and what the gate must be run against.

    The thumb keeps its own two-crease arrangement, so a refusal raised
    here is about a FINGER's missing DIP and not about the thumb.
    """
    base = sh.right_hand_design()
    digits = tuple(
        d if d.label == "Thumb" else
        replace(d, constrictions=(0.26, 0.50), constriction_depths=(0.32, 0.34),
                nail_at=0.66, nail_mm=3.0)
        for d in base.digits)
    return replace(base, digits=digits, digit_stations=sh.NAIL_STATIONS)


def _signature(block, digit):
    return _joint_rows(block, digit)[1]["measurement"]["joint_signature"]


def test_a_complete_signature_classifies_every_crease_by_name():
    """The one case the gate lets through, and what it then records.

    Three creases on each finger and two on the thumb, each alone in its
    own source-derived window. Only then do the two DISTAL creases become
    the interior joints -- PIP and DIP on a finger, MCP and IP on the
    thumb -- while the base stays the proximal reference exactly as the
    ruling requires.
    """
    design = sh.three_crease_design()
    _h, block = produce_with(design, absolute_prominence=0.004,
                             joint_windows=_windows(),
                             joint_windows_source=WINDOW_SOURCE)
    for digit in lr.FINGERS:
        key = sh.designed_joints_m(design, digit)    # base, 0.26, 0.50, 0.72, tip
        rows = _joint_rows(block, digit)
        assert [r["joint"] for r in rows] == list(lr.FINGER_JOINTS), digit

        sig = _signature(block, digit)
        assert sig["expected"] == list(lr.FINGER_CREASES), digit
        assert [j["joint"] for j in sig["joints"]] == list(lr.FINGER_CREASES), digit
        assert sig["interior_joints"] == ["PIP", "DIP"], digit
        assert sig["base_joint"] == "MCP", digit
        assert sig["source"] == WINDOW_SOURCE, digit
        # every classified crease is inside the window that named it
        for found, (name, window) in zip(sig["joints"], FINGER_WINDOWS.items()):
            assert found["joint"] == name, digit
            assert window[0] <= found["t"] < window[1], (digit, found)

        # the MCP crease was FOUND and supplies NO position: the MCP row is
        # still the junction ring centroid, and the two interior joints are
        # the two distal creases.
        got = _interior(block, digit)
        assert rows[0]["measurement"]["rule"] == "junction ring centroid", digit
        assert np.linalg.norm(got[1] - key[2]) < 1.5e-3, digit
        assert np.linalg.norm(got[2] - key[3]) < 1.5e-3, digit
        # and the classification is stated, not left to be inferred
        assert "classified PIP" in rows[1]["measurement"]["rule"], digit
        assert "classified DIP" in rows[2]["measurement"]["rule"], digit

    thumb = _joint_rows(block, "Thumb")
    assert [r["joint"] for r in thumb] == list(lr.THUMB_JOINTS)
    tsig = _signature(block, "Thumb")
    assert tsig["expected"] == list(lr.THUMB_CREASES)
    assert tsig["interior_joints"] == ["MCP", "IP"]
    assert tsig["base_joint"] == "CMC"
    assert "classified MCP" in thumb[1]["measurement"]["rule"]
    assert "classified IP" in thumb[2]["measurement"]["rule"]


def test_two_accepted_minima_are_not_a_pip_and_a_dip():
    """THE RULING, as one comparison.

    The same subject measured twice. `SELECT_MOST_DISTAL` accepts two
    minima and calls them PIP and DIP without ever asking whether a third
    crease exists. The signature asks, finds no crease in the MCP window,
    and refuses. Nothing about the surface changed between the two calls
    -- only whether the instrument was allowed to assume.
    """
    design = sh.right_hand_design()      # two creases per finger, at 0.45/0.75
    _h, permissive = produce_with(design, selection=lr.SELECT_MOST_DISTAL)
    assert len(_interior(permissive, "Index")) == 4       # it answered

    with pytest.raises(lr.JointMinimaError) as info:
        produce_with(design, selection=lr.SELECT_MOST_DISTAL,
                     joint_windows=_windows(),
                     joint_windows_source=WINDOW_SOURCE)
    m = info.value.measurement
    assert m["missing_joint"] == "MCP"
    assert m["reason"] == "absent"


def test_an_absent_dip_raises_with_the_digit_stations_and_prominences():
    """Lord Z's own arrangement, and the payload the ruling asked for.

    Two waists per finger, a nail where a DIP is not, and a width-seven
    median that returns the nail to the flat surface it is. The DIP
    window is then empty, so the digit is refused by name -- and the
    refusal carries the digit, every station actually detected, their
    prominences, and the expected joint that is missing.

    The thumb's own two-crease signature is COMPLETE in the same run, so
    this is a finger being refused and not a subject-wide failure.
    """
    with pytest.raises(lr.JointMinimaError) as info:
        produce_with(_lord_z_arrangement(), profile_stations=sh.NAIL_STATIONS,
                     absolute_prominence=0.001, smooth_stations=7,
                     joint_windows=_windows(),
                     joint_windows_source=WINDOW_SOURCE)
    m = info.value.measurement
    assert m["missing_joint"] == "DIP"
    assert m["reason"] == "absent"
    assert m["tube"] in lr.FINGERS
    assert m["expected_joints"] == list(lr.FINGER_CREASES)
    assert m["window_t"] == [0.62, 0.85]
    assert m["source"] == WINDOW_SOURCE
    assert m["prominence_floor_m"] == pytest.approx(0.001)

    # exactly the two proximal waists were detected, each reported with
    # its station, its t and its prominence -- so the window that failed
    # can be checked against the evidence without a re-run
    assert len(m["detected"]) == 2
    assert len(m["detected_stations"]) == 2
    assert len(m["detected_prominence_m"]) == 2
    assert [round(t, 1) for t in m["detected_t"]] == [0.3, 0.5]
    assert all(p >= m["prominence_floor_m"] for p in m["detected_prominence_m"])
    assert all(d["t"] < 0.62 for d in m["detected"])

    text = str(info.value)
    assert "no mirror of the other hand" in text
    assert "fraction of the length" in text


def test_two_minima_in_one_window_are_ambiguous_and_not_resolved_by_depth():
    """A joint that two creases answer is not settled by taking the
    deeper or the more distal one. That is the substitution the ruling
    forbids, wearing a tie-break for a disguise."""
    wide = {"MCP": (0.15, 0.38), "PIP": (0.40, 0.85), "DIP": (0.86, 0.98)}
    with pytest.raises(lr.JointMinimaError) as info:
        produce_with(sh.three_crease_design(), absolute_prominence=0.004,
                     joint_windows=_windows(wide),
                     joint_windows_source=WINDOW_SOURCE)
    m = info.value.measurement
    assert m["reason"] == "ambiguous"
    assert m["missing_joint"] == "PIP"
    assert len(m["candidates_in_window"]) == 2
    assert m["tube"] in lr.FINGERS


def test_a_crease_outside_every_window_is_refused_not_ignored():
    """An accepted minimum no window explains means the windows or the
    floor do not describe this digit. Reading the signature off the rest
    is exactly "infer a joint from the remaining minima".

    The Little finger's own surface supplies the case: at the relative
    floor it accepts a fourth minimum at t 0.042, which is a real
    measured feature and is not any of MCP, PIP or DIP.
    """
    with pytest.raises(lr.JointMinimaError) as info:
        produce_with(sh.three_crease_design(), joint_windows=_windows(),
                     joint_windows_source=WINDOW_SOURCE)
    m = info.value.measurement
    assert m["reason"] == "outside_window"
    assert m["tube"] == "Little"
    assert m["missing_joint"] is None
    assert len(m["outside_windows"]) == 1
    assert m["outside_windows"][0]["t"] < 0.15
    assert len(m["detected"]) == 4


def test_the_gate_cannot_be_applied_to_four_digits_and_skipped_on_the_fifth():
    table = _windows()
    table.pop("Little")
    with pytest.raises(ValueError, match="every digit"):
        produce_with(sh.three_crease_design(), joint_windows=table,
                     joint_windows_source=WINDOW_SOURCE)


def test_a_window_table_that_omits_or_reorders_a_joint_is_refused_by_value():
    """Leaving DIP out of the table is not a measurement that found no
    DIP. It is declining to look, and it raises as a programming error so
    it can never be mistaken for evidence about the surface."""
    with pytest.raises(ValueError, match="must name exactly"):
        produce_with(sh.three_crease_design(),
                     joint_windows=_windows({"MCP": (0.15, 0.38),
                                             "PIP": (0.40, 0.60)}),
                     joint_windows_source=WINDOW_SOURCE)
    with pytest.raises(ValueError, match="must name exactly"):
        lr.validate_joint_windows({"PIP": (0.40, 0.60), "MCP": (0.15, 0.38),
                                   "DIP": (0.62, 0.85)}, lr.FINGER_CREASES)
    with pytest.raises(ValueError, match="must name exactly"):
        lr.validate_joint_windows(dict(FINGER_WINDOWS), lr.THUMB_CREASES)


def test_overlapping_or_impossible_windows_are_refused_by_value():
    with pytest.raises(ValueError, match="ordered and disjoint"):
        lr.validate_joint_windows({"MCP": (0.15, 0.50), "PIP": (0.40, 0.60),
                                   "DIP": (0.62, 0.85)}, lr.FINGER_CREASES)
    for joint, bad in (("MCP", (0.50, 0.15)), ("MCP", (0.30, 0.30)),
                       ("DIP", (0.62, 1.5))):
        table = dict(FINGER_WINDOWS)
        table[joint] = bad
        with pytest.raises(ValueError, match="t_lo < t_hi"):
            lr.validate_joint_windows(table, lr.FINGER_CREASES)


def test_a_window_table_with_no_source_is_not_source_bound():
    """`Use the exact high-resolution hand4-a Meshy source and its hash as
    authority` -- a t-window is a statement about ONE surface, and a table
    that does not say which surface cannot be checked against anything."""
    with pytest.raises(ValueError, match="joint_windows_source"):
        produce_with(sh.three_crease_design(), joint_windows=_windows())
    with pytest.raises(ValueError, match="missing"):
        produce_with(sh.three_crease_design(), joint_windows=_windows(),
                     joint_windows_source={"path": "model.glb"})
    with pytest.raises(lr.SubjectDigestError):
        produce_with(sh.three_crease_design(), joint_windows=_windows(),
                     joint_windows_source={"path": "model.glb", "sha256": "nope"})
    with pytest.raises(ValueError, match="without joint_windows"):
        lr.measure_tube(None, None, None, None, joint_windows_source=WINDOW_SOURCE)


def test_the_station_convention_is_the_committed_evidences_own():
    """`(i + 0.5) / stations` over the TOTAL station count, matching
    `docs/r14/evidence/lord-z-digit-measurement/median_threshold.py`. A
    window read off that evidence must mean here what it meant there."""
    assert lr.station_t(0, 240) == pytest.approx(0.5 / 240.0)
    assert lr.station_t(62, 240) == pytest.approx(0.26041666666)
    assert lr.station_t(137, 240) == pytest.approx(0.57291666666)
    assert lr.station_t(239, 240) == pytest.approx(239.5 / 240.0)


def test_the_crease_model_is_per_digit_and_refuses_an_unnamed_tube():
    assert lr.crease_model("Thumb") == (lr.THUMB_CREASES, "CMC")
    for finger in lr.FINGERS:
        assert lr.crease_model(finger) == (lr.FINGER_CREASES, "MCP")
    with pytest.raises(ValueError, match="named digit"):
        lr.crease_model(None)


def test_the_signature_option_is_recorded_and_defaults_to_absent():
    """A record must say whether the gate was applied to it, because a
    joint classified by a signature and a joint that is merely the distal
    of two minima are different claims with the same field name."""
    _h, plain = produce_for(sh.right_hand_design())
    opts = plain["extraction"]["measurement_options"]
    assert opts["joint_windows"] is None
    assert opts["joint_windows_source"] is None
    rows = _joint_rows(plain, "Index")
    assert rows[1]["measurement"]["rule"] == "perimeter minimum (proximal)"
    assert rows[2]["measurement"]["rule"] == "perimeter minimum (distal)"
    assert "joint_signature" not in rows[1]["measurement"]
    assert plain["extraction"]["tubes"]["Index"]["profile"][
        "joint_windows_source"] is None

    _h2, gated = produce_with(sh.three_crease_design(), absolute_prominence=0.004,
                              joint_windows=_windows(),
                              joint_windows_source=WINDOW_SOURCE)
    opts = gated["extraction"]["measurement_options"]
    assert set(opts["joint_windows"]) == set(lr.DIGITS)
    assert opts["joint_windows"]["Index"]["DIP"] == [0.62, 0.85]
    assert opts["joint_windows"]["Thumb"] == {"MCP": [0.30, 0.60], "IP": [0.62, 0.88]}
    assert opts["joint_windows_source"] == WINDOW_SOURCE
    assert gated["extraction"]["tubes"]["Index"]["profile"][
        "joint_windows_source"] == WINDOW_SOURCE
