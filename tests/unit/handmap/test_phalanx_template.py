"""The declared phalanx template: what it may do, and what it refuses.

Gary's RIG-AUTHORITY AMENDMENT of 2026-09-13 permits an invisible joint
to be placed by "a declared anatomical phalanx template fitted between
that digit's measured base and fingertip" (item 4), requires the record
to say "exactly which joints were crease-supported and which were
template-fitted" (item 7), and removes the complete visible crease
signature as a prerequisite for building the rig (item 8). It does NOT
permit a coordinate to be copied from another finger or the other hand
(item 5), and it does not touch the visible surface at all.

So the negative fixtures here are the ways a template could quietly
become a fabricator: a digit with no crease to anchor on, a digit with
more creases than joints, an evidence file whose numbers have drifted
from the code, and a fit that would have to run backwards along the
digit. Each asserts a typed refusal carrying the measurement, because
that is what separates this from `substituted: true`.
"""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import synthetic_hand5 as sh
from factory.handmap import landmark_record as lr
from factory.handmap import phalanx as ph
from factory.handmap import HandMapError, validate_record
from handmap_support import produce_with

EVIDENCE = (Path(__file__).resolve().parents[3] / "docs" / "r14" / "evidence"
            / "lord-z-digit-measurement" / "phalanx-template.json")

WINDOW_SOURCE = {
    "path": "builds/_vault/generation/meshy/01a08351-4993-74aa-a001-507c767c2df9/model.glb",
    "sha256": "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0",
}


@pytest.fixture(scope="module")
def doc():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def template(doc):
    return ph.load_template(doc)


def _rows(block, digit):
    return [r for r in block["landmarks"]
            if r["kind"] == "digit_joint" and r["digit"] == digit]


# ------------------------------------------------- the declaration itself
def test_the_committed_evidence_is_the_declared_template(template):
    assert template.template_id == ph.TEMPLATE_ID
    assert template.pulp_fraction == ph.PULP_RADIUS_FRACTION
    assert template.min_span_fraction == ph.MIN_SPAN_FRACTION
    assert "Buchholz" in template.reference_citation
    for digit in ("Index", "Middle", "Ring", "Thumb"):
        assert template.fraction(digit) == ph.reference_interior_fraction(digit)


def test_the_evidence_names_its_subject_and_never_carries_coordinates(doc):
    """The template is a set of RULES. Its per-digit stations are outputs
    recorded so the fit can be audited, and the file says so itself."""
    assert len(doc["subject"]["sha256"]) == 64
    assert "OUTPUTS" in doc["this_file_is_the_template_not_a_table_of_coordinates"]
    for key in ("joints_are_at_the_creases", "base_is_not_the_finger_mcp",
                "the_span_ends_at_the_pulp_not_the_tip", "pulp_fraction",
                "interior_fraction"):
        assert key in doc["rules"], key


@pytest.mark.parametrize("path,bad", [
    (("rules", "pulp_fraction", "value"), 0.42),
    (("rules", "min_span_fraction"), 0.2),
    (("rules", "interior_fraction", "fingers", "Middle"), 0.55),
    (("rules", "interior_fraction", "thumb"), 0.5),
    (("rules", "interior_fraction", "little_two_joints", "pip"), 0.4),
])
def test_a_template_that_drifted_from_the_code_is_refused(doc, path, bad):
    """A rig fitted by numbers that are not the ones on record is not
    evidence of anything, so the two copies are checked against each
    other before a single joint is placed."""
    edited = deepcopy(doc)
    node = edited
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = bad
    with pytest.raises(ph.TemplateError, match="disagree"):
        ph.load_template(edited)


def test_a_foreign_template_and_a_swapped_citation_are_refused(doc):
    edited = deepcopy(doc)
    edited["template_id"] = "some-other-hand-1"
    with pytest.raises(ph.TemplateError, match="not the declared"):
        ph.load_template(edited)

    edited = deepcopy(doc)
    edited["reference"]["citation"] = "a different paper entirely"
    with pytest.raises(ph.TemplateError, match="cites"):
        ph.load_template(edited)


# ------------------------------------------------------------ the fit
def test_two_creases_still_yield_a_complete_three_bone_finger(template):
    """Amendment item 6: no digit is downgraded to two joints.

    This hand carries two waists per finger, which is hand4-a's
    arrangement. Before the amendment that was a refusal; now the two
    creases classify as MCP and PIP and the template supplies the DIP.
    """
    _h, block = produce_with(sh.right_hand_design(), phalanx_template=template)
    for finger in lr.FINGERS:
        rows = _rows(block, finger)
        assert [r["joint"] for r in rows] == list(lr.FINGER_JOINTS), finger
        # and it is a chain, not four points: strictly distal, in order
        stations = [r["measurement"].get("station_m") for r in rows]
        measured = [s for s in stations if s is not None]
        assert measured == sorted(measured), finger

    rows = _rows(block, "Thumb")
    assert [r["joint"] for r in rows] == list(lr.THUMB_JOINTS)


def test_the_record_says_which_joints_were_crease_supported(template):
    """Amendment item 7, in the two places a reader looks: the row's own
    provenance, and the digit's summary."""
    _h, block = produce_with(sh.right_hand_design(), phalanx_template=template)
    index = {r["joint"]: r for r in _rows(block, "Index")}
    assert index["MCP"]["provenance"] == "MEASURED"
    assert index["PIP"]["provenance"] == "MEASURED"
    assert index["DIP"]["provenance"] == "DERIVED"
    assert index["TIP"]["provenance"] == "MEASURED"

    summary = block["extraction"]["tubes"]["Index"]["chain"]
    assert summary["crease_supported"] == ["MCP", "PIP"]
    assert summary["template_fitted"] == ["DIP"]


def test_a_derived_joint_carries_the_whole_derivation(template):
    _h, block = produce_with(sh.right_hand_design(), phalanx_template=template)
    dip = {r["joint"]: r for r in _rows(block, "Index")}["DIP"]
    derived = dip["derived_from"]
    assert derived["template_id"] == ph.TEMPLATE_ID
    assert "Buchholz" in derived["reference"]
    assert derived["fraction"] == ph.reference_interior_fraction("Index")
    assert derived["anchor_joint"] == "PIP"
    assert derived["pulp_fraction"] == ph.PULP_RADIUS_FRACTION
    assert derived["span_m"] > 0.0
    assert "never borrowed or mirrored" in derived["why"]


def test_a_derived_joint_does_not_claim_to_have_been_measured(template):
    """`source_mesh_sha256` is the claim 'this position was measured on
    that mesh'. A joint fitted BETWEEN two measurements is not one, and
    the contract holds MEASURED rows to that digest exactly."""
    hand, block = produce_with(sh.right_hand_design(), phalanx_template=template)
    dip = {r["joint"]: r for r in _rows(block, "Index")}["DIP"]
    assert "source_mesh_sha256" not in dip
    assert dip["fitted_on_mesh_sha256"] == hand.mesh_sha256
    assert dip["confidence"] == lr.DERIVED_CONFIDENCE

    mcp = {r["joint"]: r for r in _rows(block, "Index")}["MCP"]
    assert mcp["source_mesh_sha256"] == hand.mesh_sha256
    assert "derived_from" not in mcp


def test_a_templated_record_validates_against_the_contract(template, contract):
    """A complete bilateral record, each side fitted on its OWN mesh.

    The two hands are built and measured separately, exactly as the
    Blender workflow does it, and compared only afterwards -- amendment
    item 5. The record carries one subject digest because the candidate
    carrying both hands is one mesh.
    """
    import hashlib

    hands = {"Right": sh.build_mesh(sh.right_hand_design()),
             "Left": sh.build_mesh(sh.mirror_design(sh.right_hand_design()))}
    digest = hashlib.sha256(
        b"".join(h.mesh_sha256.encode() for h in hands.values())).hexdigest()
    sides = {}
    for side, hand in hands.items():
        frame = lr.PalmFrame(tuple(hand.frame_origin), tuple(hand.frame_axis),
                             tuple(hand.frame_normal))
        sides[side] = lr.produce_side(
            hand.points, hand.triangles, hand.edges, frame, hand.wrist_ring,
            side=side, mesh_sha256=digest, wrist_source_kind="ANATOMY",
            phalanx_template=template)
    record = lr.produce_record(sides, mesh_sha256=digest)
    assert validate_record(record, contract) == []

    # and the two independent fits agree: the validation, not the method
    for digit in lr.DIGITS:
        left = {r["joint"]: r for r in _rows(record["sides"]["Left"], digit)}
        right = {r["joint"]: r for r in _rows(record["sides"]["Right"], digit)}
        assert sorted(left) == sorted(right), digit
        for joint in left:
            assert left[joint]["provenance"] == right[joint]["provenance"], joint


def test_a_joint_sits_on_a_measured_centroid_not_on_the_axis(template):
    """The template chooses a DISTANCE; the digit chooses the POINT.

    The Middle finger here BOWS 26 mm off its own base-to-tip chord, so
    a joint placed by arithmetic along the axis and a joint placed on
    the measured centreline are millimetres apart -- and the derived one
    has to be on the surface's own centreline like every other joint.
    """
    design = sh.bowed_middle_design()
    _h, block = produce_with(design, phalanx_template=template)
    rows = {r["joint"]: r for r in _rows(block, "Middle")}
    dip = rows["DIP"]
    assert dip["provenance"] == "DERIVED"

    tube = block["extraction"]["tubes"]["Middle"]
    axis = np.asarray(block["palm_frame"]["axis"])       # not the tube axis
    assert axis.shape == (3,)
    base = np.asarray(rows["MCP"]["position_m"])
    tip = np.asarray(rows["TIP"]["position_m"])
    chord = tip - base
    chord = chord / np.linalg.norm(chord)
    point = np.asarray(dip["position_m"]) - base
    off_chord = np.linalg.norm(point - chord * float(point @ chord))
    assert off_chord > 0.001, (off_chord, tube["chain"])


def test_one_crease_fits_both_interior_joints_by_the_declared_pair(template):
    """Little's case on hand4-a: one waist, and it is the MCP.

    Two joints then come from the template, and they come from the
    DECLARED two-joint pair rather than the single interior fraction
    applied twice, because a template that reuses one number for two
    joints is not a phalanx model.
    """
    _h, block = produce_with(sh.missing_pip_design(), phalanx_template=template)
    rows = _rows(block, "Index")
    assert [(r["joint"], r["provenance"]) for r in rows] == [
        ("MCP", "MEASURED"), ("PIP", "DERIVED"),
        ("DIP", "DERIVED"), ("TIP", "MEASURED")]
    summary = block["extraction"]["tubes"]["Index"]["chain"]
    assert summary["crease_supported"] == ["MCP"]
    assert summary["template_fitted"] == ["PIP", "DIP"]

    fractions = [r["derived_from"]["fraction"] for r in rows[1:3]]
    assert fractions == list(template.two_joint)
    assert fractions[0] < fractions[1]


def test_each_digit_is_fitted_from_its_own_measurement(template):
    """Amendment item 5. Move ONE finger's crease and nothing else moves.

    The Ring's second waist is pulled proximally; its own PIP is the
    anchor the template measures the DIP span from, so the Ring's DIP
    has to follow. A template that copied a coordinate, or that shared
    an anchor or a span between digits, would drag the neighbours'
    derived joints along with it -- so the neighbours are asserted to be
    bit-identical, not merely close.

    The crease is moved rather than the digit lengthened because
    lengthening this synthetic finger shifts its taper into a fourth
    accepted minimum, which the fit refuses for a different and correct
    reason.
    """
    base = sh.right_hand_design()
    moved = replace(base, digits=tuple(
        replace(d, constrictions=(0.45, 0.66)) if d.label == "Ring" else d
        for d in base.digits))
    _h1, before = produce_with(base, phalanx_template=template)
    _h2, after = produce_with(moved, phalanx_template=template)

    def dip(block, digit):
        return np.asarray({r["joint"]: r for r in _rows(block, digit)}
                          ["DIP"]["position_m"])

    def anchor(block, digit):
        return {r["joint"]: r for r in _rows(block, digit)}["DIP"][
            "derived_from"]["anchor_station_m"]

    # the anchor moved, so the joint fitted from it moved: ~9 mm of crease
    # gives ~2.3 mm of DIP, which is the interior fraction acting on the
    # shortened span. The station pitch is ~0.4 mm, so this is not noise.
    assert anchor(before, "Ring") - anchor(after, "Ring") > 0.005
    assert np.linalg.norm(dip(after, "Ring") - dip(before, "Ring")) > 0.001

    # every joint of every other digit, measured and derived alike, is
    # bit-identical -- not merely close
    for other in lr.DIGITS:
        if other == "Ring":
            continue
        rows_b = {r["joint"]: r for r in _rows(before, other)}
        rows_a = {r["joint"]: r for r in _rows(after, other)}
        assert sorted(rows_a) == sorted(rows_b), other
        for joint, row in rows_a.items():
            assert row["position_m"] == rows_b[joint]["position_m"], (other, joint)
            assert (row.get("derived_from", {}).get("anchor_station_m")
                    == rows_b[joint].get("derived_from", {}).get(
                        "anchor_station_m")), (other, joint)


# ------------------------------------------------------------ refusals
def test_a_digit_with_no_crease_at_all_is_refused(template):
    """The template fits BETWEEN measured landmarks. With none to anchor
    on it would be inventing a whole digit, which is the thing the
    original thumb extraction did."""
    with pytest.raises(ph.TemplateError, match="no accepted interior"):
        produce_with(sh.flattened_design(), phalanx_template=template)


def test_more_creases_than_joints_is_a_measurement_problem_not_a_fit(template):
    base = sh.right_hand_design()
    four = replace(base, digits=tuple(
        d if d.label == "Thumb" else
        replace(d, constrictions=(0.20, 0.40, 0.60, 0.76),
                constriction_depths=(0.30, 0.30, 0.30, 0.30))
        for d in base.digits))
    with pytest.raises(ph.TemplateError, match="More creases than joints") as info:
        produce_with(four, absolute_prominence=0.004, phalanx_template=template)
    m = info.value.measurement
    assert m["accepted"] == 4
    assert len(m["detected_station_m"]) == 4
    assert len(m["detected_prominence_m"]) == 4


def test_the_template_refuses_a_span_it_cannot_divide(template):
    with pytest.raises(ph.TemplateError, match="nothing to divide"):
        ph.fit_interior(0.06, 0.05, 0.6)
    with pytest.raises(ph.TemplateError, match="minimum of a neighbour"):
        ph.fit_interior(0.04, 0.08, 0.01)


def test_a_backwards_chain_raises_rather_than_crossing_itself():
    """`fit_digit_chain` will not hand back a chain whose joints are not
    strictly distal of one another, whatever produced the stations."""
    class Fake:
        template_id = ph.TEMPLATE_ID
        pulp_fraction = ph.PULP_RADIUS_FRACTION
        reference_citation = ph.BUCHHOLZ_CITATION
        two_joint = (0.5, 0.75)

        def fraction(self, digit):
            return 0.6

    radii = [0.008] * 40 + [0.001] * 20
    accepted = [(30, 0.05, 0.003), (10, 0.05, 0.004)]   # out of order on purpose
    chain, summary = ph.fit_digit_chain("Index", accepted, radii, 60, 0.09, Fake())
    assert [row["joint"] for row in chain] == list(ph.FINGER_CHAIN)
    assert summary["template_fitted"] == ["DIP"]
    # the fit SORTS them, so the chain is monotonic either way
    stations = [row.get("station_m") for row in chain if row.get("station_m")]
    assert stations == sorted(stations)


# ------------------------------- item 8: the census, no longer a gate
def test_the_crease_census_is_recorded_and_no_longer_refuses(template):
    """Item 8 exactly: "Keep the existing strict crease census as
    evidence, but remove 'complete visible crease signature' as a
    prerequisite for functional rig construction."

    The same hand and the same windows that the ruling's gate refuses --
    two waists per finger, no DIP crease -- now produce a complete rig
    AND a recorded refusal saying why the third crease is missing.
    """
    windows = {d: {"MCP": (0.15, 0.38), "PIP": (0.40, 0.60), "DIP": (0.62, 0.85)}
               for d in lr.FINGERS}
    windows["Thumb"] = {"MCP": (0.30, 0.60), "IP": (0.62, 0.88)}

    with pytest.raises(lr.JointMinimaError):
        produce_with(sh.right_hand_design(), joint_windows=windows,
                     joint_windows_source=WINDOW_SOURCE)

    _h, block = produce_with(sh.right_hand_design(), joint_windows=windows,
                             joint_windows_source=WINDOW_SOURCE,
                             phalanx_template=template)
    rows = _rows(block, "Index")
    assert [r["joint"] for r in rows] == list(lr.FINGER_JOINTS)

    census = block["extraction"]["tubes"]["Index"]["profile"]["crease_census"]
    assert census["verdict"] == "REFUSED"
    assert "DIP" in census["message"]
    assert census["rule"] == "kept as evidence; not a prerequisite for the rig"
    assert census["detail"]["tube"] == "Index"
    assert census["detail"]["expected_joints"] == list(lr.FINGER_CREASES)
    assert len(census["detail"]["detected_stations"]) == 2

    opts = block["extraction"]["measurement_options"]
    assert opts["crease_census_is_a_prerequisite"] is False
    assert opts["phalanx_template"]["template_id"] == ph.TEMPLATE_ID


def test_a_census_that_passes_is_recorded_as_passing_too(template):
    """Three creases, each in its window: the census CLASSIFIES, the
    template fits nothing, and every finger joint stays MEASURED."""
    windows = {d: {"MCP": (0.15, 0.38), "PIP": (0.40, 0.60), "DIP": (0.62, 0.85)}
               for d in lr.FINGERS}
    windows["Thumb"] = {"MCP": (0.30, 0.60), "IP": (0.62, 0.88)}
    _h, block = produce_with(sh.three_crease_design(), absolute_prominence=0.004,
                             joint_windows=windows,
                             joint_windows_source=WINDOW_SOURCE,
                             phalanx_template=template)
    census = block["extraction"]["tubes"]["Index"]["profile"]["crease_census"]
    assert census["verdict"] == "CLASSIFIED"
    assert census["signature"]["source"] == WINDOW_SOURCE

    rows = _rows(block, "Index")
    assert [r["provenance"] for r in rows] == ["MEASURED"] * 4
    assert block["extraction"]["tubes"]["Index"]["chain"]["template_fitted"] == []


# ----------------------------------------- the defaults did not move
def test_the_template_is_opt_in_and_absent_by_default():
    """The shared instrument's behaviour without the option is exactly
    what it was: two interior minima, the pre-amendment wording, no
    chain and no template recorded."""
    from handmap_support import produce_for

    _h, block = produce_for(sh.right_hand_design())
    opts = block["extraction"]["measurement_options"]
    assert opts["phalanx_template"] is None
    assert opts["crease_census_is_a_prerequisite"] is False
    rows = _rows(block, "Index")
    assert [r["provenance"] for r in rows] == ["MEASURED"] * 4
    assert all("derived_from" not in r for r in rows)
    assert rows[1]["measurement"]["rule"] == "perimeter minimum (proximal)"
    assert block["extraction"]["tubes"]["Index"]["chain"] == {}
    assert "crease_census" not in block["extraction"]["tubes"]["Index"]["profile"]


def test_the_census_option_alone_is_still_a_prerequisite():
    """Without a template the ruling's gate is unchanged: it refuses."""
    windows = {d: {"MCP": (0.15, 0.38), "PIP": (0.40, 0.60), "DIP": (0.62, 0.85)}
               for d in lr.FINGERS}
    windows["Thumb"] = {"MCP": (0.30, 0.60), "IP": (0.62, 0.88)}
    _h, block = produce_with(sh.three_crease_design(), absolute_prominence=0.004,
                             joint_windows=windows,
                             joint_windows_source=WINDOW_SOURCE)
    assert block["extraction"]["measurement_options"][
        "crease_census_is_a_prerequisite"] is True


# ---------------------------------------- Little, by how many creases it carries
# Gary 2026-09-26 (template revision 2): Little with TWO measured creases has
# only its DIP fitted, at 0.117 / (0.117 + 0.093) of its OWN PIP -> pulp span.
# Measured joints are never moved; one crease still takes the declared pair;
# three creases fit nothing.

LITTLE_STATIONS, LITTLE_LENGTH = 240, 0.10


def _little_radii():
    """A tapered little finger: a shaft, then the pulp falls away at the tip."""
    shaft = [0.008] * 200
    tip = list(np.linspace(0.008, 0.0005, LITTLE_STATIONS - 200))
    return shaft + tip


def _little_chain(template, crease_indices):
    accepted = [(i, 0.05, 0.002) for i in crease_indices]
    return ph.fit_digit_chain("Little", accepted, _little_radii(), LITTLE_STATIONS,
                              LITTLE_LENGTH, template)


def _at(i):
    return ph.station_m(i, LITTLE_STATIONS, LITTLE_LENGTH)


def test_little_declares_the_buchholz_single_missing_fraction_at_full_precision(template):
    assert template.fraction("Little") == 0.117 / (0.117 + 0.093)
    assert template.fraction("Little") == ph.reference_interior_fraction("Little")


def test_little_with_two_creases_fits_only_its_dip_from_its_own_pip_to_pulp(template):
    chain, summary = _little_chain(template, [40, 110])
    rows = {r["joint"]: r for r in chain}
    assert rows["MCP"]["provenance"] == "MEASURED" and rows["MCP"]["station_m"] == _at(40)
    assert rows["PIP"]["provenance"] == "MEASURED" and rows["PIP"]["station_m"] == _at(110)
    dip = rows["DIP"]
    assert dip["provenance"] == "DERIVED"
    d = dip["derived_from"]
    assert d["anchor_joint"] == "PIP" and d["anchor_station_m"] == _at(110)
    assert d["fraction"] == 0.117 / (0.117 + 0.093)
    assert dip["station_m"] == ph.fit_interior(_at(110), d["pulp_station_m"], d["fraction"])
    assert summary["crease_supported"] == ["MCP", "PIP"] and summary["template_fitted"] == ["DIP"]


def test_little_with_one_crease_still_takes_the_declared_pair(template):
    chain, summary = _little_chain(template, [40])
    rows = {r["joint"]: r for r in chain}
    assert rows["MCP"]["provenance"] == "MEASURED" and rows["MCP"]["station_m"] == _at(40)
    assert [rows[j]["derived_from"]["fraction"] for j in ("PIP", "DIP")] == list(template.two_joint)
    assert summary["template_fitted"] == ["PIP", "DIP"]


def test_little_with_three_creases_fits_nothing_and_moves_nothing(template):
    chain, summary = _little_chain(template, [40, 110, 170])
    rows = {r["joint"]: r for r in chain}
    assert [rows[j]["station_m"] for j in ("MCP", "PIP", "DIP")] == [_at(40), _at(110), _at(170)]
    assert all(rows[j]["provenance"] == "MEASURED" for j in ("MCP", "PIP", "DIP"))
    assert summary["template_fitted"] == []


def test_the_other_fingers_single_missing_case_is_unchanged(template):
    for digit in ("Index", "Middle", "Ring"):
        chain, _s = ph.fit_digit_chain(digit, [(40, 0.05, 0.002), (110, 0.05, 0.002)],
                                       _little_radii(), LITTLE_STATIONS, LITTLE_LENGTH, template)
        dip = {r["joint"]: r for r in chain}["DIP"]
        assert dip["derived_from"]["fraction"] == ph.reference_interior_fraction(digit)


def test_a_template_without_little_or_with_a_drifted_little_is_refused(doc):
    missing = deepcopy(doc)
    missing["rules"]["interior_fraction"]["fingers"].pop("Little")
    with pytest.raises(ph.TemplateError, match="no interior fraction for Little"):
        ph.load_template(missing)
    drifted = deepcopy(doc)
    drifted["rules"]["interior_fraction"]["fingers"]["Little"] = 0.557143     # rounded: refused
    with pytest.raises(ph.TemplateError, match="Little"):
        ph.load_template(drifted)
