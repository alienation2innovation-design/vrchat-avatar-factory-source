"""The connector gate: every negative control, and the positive one.

Gary's factory direction of 2026-09-09 lists seventeen conditions that
must REFUSE assembly and one synthetic case that must SUCCEED. Both
halves matter, and the negative half matters more: a gate with only
positive tests passes just as happily against a checker that returns
"fine" unconditionally.

Every negative case here starts from a PAIR THAT WOULD OTHERWISE
ASSEMBLE and breaks exactly one thing, so a refusal cannot be an
accident of a fixture that was never valid to begin with.
"""
from __future__ import annotations

import copy
import json
import math

import pytest

from factory.connector import assemble as A
from factory.connector import canonical as C
from factory.connector.mesh import Mesh

COUNT = 24
RADIUS = 0.035
COLLAR_MM = 46.0
FAKE_SHA = "a" * 64
MASTER_SHA = "b" * 64
CANDIDATE_SHA = "c" * 64


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def _connector(side="left", outward_follows_order=True):
    tag = side.capitalize()
    loop = A.ring(COUNT, RADIUS, 0.0, wobble=0.08)
    normals = [_unit([p[0], p[1], 0.0]) for p in loop]
    tangents = []
    for i, p in enumerate(loop):
        q = loop[(i + 1) % COUNT]
        tangents.append(_unit([q[0] - p[0], q[1] - p[1], q[2] - p[2]]))

    connector = {
        "schema_version": C.SCHEMA_VERSION,
        "connector_id": "synthetic-wrist-%s-r1" % side,
        "avatar": {"id": "synthetic", "lineage": "control-r1"},
        # THE APPROVED SHAPE. A two-authority split was briefly put here
        # on instructions Gary never issued and has been REJECTED as an
        # unapproved contract change; the fixture is back to the field
        # the ratified schema actually defines. See
        # `quarantine/unauthorized-m4-2026-09-16/INCIDENT.md`.
        "source_body": {"path": "builds/_control/body.blend",
                        "sha256": FAKE_SHA, "mesh_name": "Body"},
        "region": "wrist",
        "side": side,
        "bones": {"parent": tag + "LowerArm", "child": tag + "Hand"},
        "frame": {
            "origin": [0.0, 0.0, 0.0],
            "normal": [0.0, 0.0, 1.0],
            "tangent_u": [1.0, 0.0, 0.0],
            "tangent_v": [0.0, 1.0, 0.0],
            "bone_relative": {"bone": tag + "Hand", "station_m": -0.046,
                              "axis": [0.0, 0.0, 1.0]},
            # THE ROLL REFERENCE. A wrist connector without it is
            # refused by the assembler outright, so a fixture without
            # it would be a pair that could never have assembled and
            # every negative below would prove nothing.
            "anatomy": {
                "why": "the body declares where its own palm faces",
                "thumb": {"bone": tag + "ThumbProximal",
                          "direction_world": [0.0, 1.0, 0.0],
                          "direction_local_uv": [0.0, 1.0]},
                "palm_normal": {
                    "instrument": "whole-hand PCA minor axis, signed "
                                  "palmar by claw curl",
                    "vertices": 812,
                    "station_from_m": 0.02,
                    "direction_world": [1.0, 0.0, 0.0],
                    "direction_local_uv": [1.0, 0.0],
                    "uv_angle_deg": 0.0,
                    "axis_component": 0.0,
                    "flatness_ratio_s2_over_s1": 0.31,
                    "sign": {"rule": "claw curl elects palmar",
                             "claw_curl_mm": 6.2,
                             "checks": {}},
                    "band_deg": 2.4,
                    "alternatives_uv_angle_deg": {},
                    "thumb_split": {"direction_world": [0.0, 1.0, 0.0],
                                    "station_mm": 18.0},
                },
            },
        },
        "seam_loop": {
            "vertex_count": COUNT,

            "winding": {"outward_follows_stored_order": outward_follows_order,
                        "signed_area_mm2": 3848.0},
            "anchor": {"rule": "the loop vertex whose local angle about "
                               "+normal is closest to +tangent_u",
                       "local": list(loop[0]), "source_vertex_index": None},
            "local_coordinates": [list(p) for p in loop],
            "world_coordinates": [list(p) for p in loop],
            "normals": normals,
            "tangents": tangents,
            "uvs": [[i / COUNT, 0.5] for i in range(COUNT)],
            "weights": [{tag + "LowerArm": 0.5, tag + "Hand": 0.5}
                        for _ in range(COUNT)],
            "shape_key_participation": {},
        },
        "dimensions": {
            "circumference_mm": C.polyline_length_mm([list(p) for p in loop]),
            "area_mm2": None,
            "principal_mm": [70.0, 70.0],
        },
        "collar": {"overlap_depth_mm": COLLAR_MM, "rings": 6,
                   "ring_spacing_mm": COLLAR_MM / 6.0,
                   "concealed_by": "the wrist cuff",
                   "structurally_valid_without_concealment": True},
        "transition_mask": {"from_station_m": -0.046, "to_station_m": 0.0},
        "protected": {"body_side": "everything proximal of the seam",
                      "part_side": "everything distal of the collar"},
        "materials": {"slots": ["skin"], "seam_material": "skin"},
        "uv": {"texel_density_target_px_per_m": 2048.0,
               "seam_is_a_uv_seam": False},
        "tolerances": {"position_mm": 0.01, "normal_deg": 5.0,
                       "uv": 0.001, "weight": 1e-3},
    }
    connector["content_digest"] = C.content_digest(connector)
    return connector


def _reseal(connector):
    connector["content_digest"] = C.content_digest(connector)
    return connector


@pytest.fixture()
def pair():
    """A body connector and the part copy that WOULD assemble."""
    body = _connector()
    part = copy.deepcopy(body)
    part["seam_loop"]["winding"]["outward_follows_stored_order"] = False
    return body, _reseal(part)


def _said(refusals, *words):
    joined = " | ".join(refusals).lower()
    return all(w.lower() in joined for w in words)


# --------------------------------------------------------------------
# the fixture itself must be clean, or every negative below proves
# nothing
# --------------------------------------------------------------------

def test_the_control_pair_is_accepted(pair):
    body, part = pair
    assert C.refusals(body) == []
    assert C.refusals(part) == []
    assert C.pair_refusals(body, part) == []
    assert C.may_assemble(body, part)


# --------------------------------------------------------------------
# the seventeen negative controls
# --------------------------------------------------------------------

def test_wrong_avatar_is_refused(pair):
    body, part = pair
    part["avatar"]["id"] = "someone-else"
    assert _said(C.pair_refusals(body, _reseal(part)), "avatar.id differs")


def test_stale_body_digest_is_refused(pair):
    """The approved check: the two sides must name the same body.

    A two-authority version of this test was written on rejected
    instructions; this is the form the ratified schema supports.
    """
    body, part = pair
    part["source_body"]["sha256"] = "d" * 64
    assert _said(C.pair_refusals(body, _reseal(part)), "stale")


def test_a_connector_whose_body_file_changed_is_refused(tmp_path):
    body = _connector()
    blend = tmp_path / "builds" / "_control" / "body.blend"
    blend.parent.mkdir(parents=True)
    blend.write_bytes(b"the body as it is now")
    body["source_body"]["sha256"] = C.sha256_file(blend)
    _reseal(body)
    assert C.refusals(body, repo_root=tmp_path) == []

    blend.write_bytes(b"the body after somebody edited it")
    assert _said(C.refusals(body, repo_root=tmp_path), "has since changed")


def test_wrong_side_is_refused(pair):
    body, part = pair
    part["side"] = "right"
    assert _said(C.pair_refusals(body, _reseal(part)), "side differs")


def test_mirrored_handedness_is_refused(pair):
    body, part = pair
    loop = part["seam_loop"]
    loop["local_coordinates"] = [[-x, y, z]
                                 for x, y, z in loop["local_coordinates"]]
    loop["anchor"]["local"] = list(loop["local_coordinates"][0])
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "mirrored", "this is the other hand")


def test_a_mirrored_seam_passes_every_scalar_check(pair):
    """Why the mirror test has to compare COORDINATES, not summaries.

    A mirrored loop has the same vertex count, the same circumference
    and the same enclosed area. Every scalar the connector carries
    agrees; only the arrangement does not.
    """
    body, part = pair
    loop = part["seam_loop"]
    loop["local_coordinates"] = [[-x, y, z]
                                 for x, y, z in loop["local_coordinates"]]
    loop["world_coordinates"] = [list(p) for p in loop["local_coordinates"]]
    loop["anchor"]["local"] = list(loop["local_coordinates"][0])
    _reseal(part)

    assert (part["seam_loop"]["vertex_count"]
            == body["seam_loop"]["vertex_count"])
    assert math.isclose(
        C.polyline_length_mm(part["seam_loop"]["world_coordinates"]),
        C.polyline_length_mm(body["seam_loop"]["world_coordinates"]),
        rel_tol=1e-9)
    assert C.pair_refusals(body, part) != []


def test_wrong_connector_version_is_refused(pair):
    body, part = pair
    part["schema_version"] = "af-region-connector-0"
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "connector version differs")


def test_reversed_winding_is_refused(pair):
    body, part = pair
    loop = part["seam_loop"]
    pts = loop["local_coordinates"]
    loop["local_coordinates"] = [pts[0]] + pts[:0:-1]
    loop["anchor"]["local"] = list(loop["local_coordinates"][0])
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "reverse order", "twisted half a turn")


def test_matching_outward_orientation_is_refused(pair):
    """The other half of winding: both sides facing the same way."""
    body, part = pair
    part["seam_loop"]["winding"]["outward_follows_stored_order"] = True
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "winding is not complementary")


def test_a_shifted_vertex_zero_anchor_is_refused(pair):
    body, part = pair
    loop = part["seam_loop"]
    pts = loop["local_coordinates"]
    loop["local_coordinates"] = pts[1:] + pts[:1]
    loop["anchor"]["local"] = list(loop["local_coordinates"][0])
    problems = C.pair_refusals(body, _reseal(part))
    assert _said(problems, "vertex zero")
    # AND the rotated part is still internally consistent: this is a
    # defect only the PAIR can see, which is why it needs its own gate.
    assert C.refusals(part) == []


def test_unequal_vertex_count_is_refused(pair):
    body, part = pair
    loop = part["seam_loop"]
    loop["vertex_count"] = COUNT - 1
    for field in ("local_coordinates", "world_coordinates", "normals",
                  "tangents", "uvs", "weights"):
        loop[field] = loop[field][:-1]
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "vertex counts differ")


def test_excessive_positional_error_is_refused(pair):
    body, part = pair
    loop = part["seam_loop"]
    moved = list(loop["local_coordinates"][7])
    moved[0] += 0.001                       # 1 mm, against a 0.01 mm tol
    loop["local_coordinates"][7] = moved
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "positional error")


def test_a_sub_tolerance_offset_is_accepted(pair):
    """The tolerance is a tolerance, not a demand for bit equality."""
    body, part = pair
    loop = part["seam_loop"]
    moved = list(loop["local_coordinates"][7])
    moved[0] += 5e-6                        # 0.005 mm, inside 0.01 mm
    loop["local_coordinates"][7] = moved
    assert C.pair_refusals(body, _reseal(part)) == []


def test_excessive_normal_discontinuity_is_refused(pair):
    body, part = pair
    n = part["seam_loop"]["normals"][3]
    angle = math.radians(30.0)
    part["seam_loop"]["normals"][3] = [
        n[0] * math.cos(angle) - n[1] * math.sin(angle),
        n[0] * math.sin(angle) + n[1] * math.cos(angle),
        n[2]]
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "normal discontinuity")


def test_uv_discontinuity_is_refused(pair):
    body, part = pair
    part["seam_loop"]["uvs"][5] = [0.9, 0.9]
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "uv discontinuity")


def test_missing_seam_weights_are_refused(pair):
    body, part = pair
    part["seam_loop"]["weights"] = []
    assert _said(C.pair_refusals(body, _reseal(part)),
                 "carries no weights")


def test_unnormalised_seam_weights_are_refused():
    connector = _connector()
    connector["seam_loop"]["weights"][4] = {"LeftHand": 0.4}
    assert _said(C.refusals(_reseal(connector)), "sums to")


def test_an_empty_weight_row_is_refused():
    connector = _connector()
    connector["seam_loop"]["weights"][4] = {}
    assert _said(C.refusals(_reseal(connector)), "unweighted seam vertex")


def test_insufficient_overlap_is_refused():
    connector = _connector()
    connector["collar"]["overlap_depth_mm"] = 0.0
    assert _said(C.refusals(_reseal(connector)), "butt joint")


def test_a_collar_deeper_than_its_mask_is_refused():
    connector = _connector()
    connector["transition_mask"]["from_station_m"] = -0.010
    assert _said(C.refusals(_reseal(connector)),
                 "does not fit inside the only region allowed to change")


def test_internal_caps_are_refused():
    assert _said(C.assembly_refusals(_proof(internal_cap_faces=3)),
                 "internal cap faces")


def test_a_detached_placement_is_refused():
    """The exact state this campaign once offered as progress."""
    assert _said(C.assembly_refusals(_proof(shells=2)),
                 "detached placement")


def test_intersecting_shells_are_refused():
    assert _said(C.assembly_refusals(_proof(self_intersections=17)),
                 "self-intersections")


def test_edits_outside_the_adapter_mask_are_refused():
    assert _said(
        C.assembly_refusals(_proof(max_deviation_outside_mask_mm=0.9)),
        "outside the adapter mask moved")


def test_an_unmeasured_proof_is_not_a_passed_one():
    proof = _proof()
    del proof["true_non_manifold_edges"]
    assert _said(C.assembly_refusals(proof),
                 "an unmeasured proof is not a passed one")


def test_a_drift_measured_against_nothing_is_refused():
    """THE FALSE GREEN THIS GATE WAS ADDED FOR, as it actually happened.

    A writer edit shadowed the part's placement translation with a
    per-vertex offset, so the preservation probe reconstructed the
    source cloud in the wrong place, filtered it to nothing, and left
    `worst` at its initialiser. The record it wrote said 0.000000 mm --
    BETTER than the 0.000103 mm of the run that really measured it --
    and cleared the 0.05 mm tolerance with room to spare.

    Nothing in the gate objected, because a maximum over an empty set
    is a float like any other. The probe's own counts are the only
    thing in the record that can tell the two apart.
    """
    assert _said(
        C.assembly_refusals(_proof(
            max_deviation_outside_mask_mm=0.0,
            preservation_probe={"distal_vertices": 821665,
                                "source_vertices": 0, "sampled": False})),
        "is 0: the drift")


def test_an_empty_candidate_side_is_refused_too():
    assert _said(
        C.assembly_refusals(_proof(
            max_deviation_outside_mask_mm=0.0,
            preservation_probe={"distal_vertices": 0,
                                "source_vertices": 821667, "sampled": False})),
        "is 0: the drift")


def test_a_drift_with_no_probe_beside_it_is_refused():
    proof = _proof()
    del proof["preservation_probe"]
    assert _said(C.assembly_refusals(proof),
                 "nothing says what that maximum was taken over")


def test_a_probe_whose_counts_are_not_numbers_is_refused():
    assert _said(
        C.assembly_refusals(_proof(
            preservation_probe={"distal_vertices": "many",
                                "source_vertices": None})),
        "taken over an unstated number of points")


def test_a_real_probe_with_real_counts_is_accepted():
    """The boundary that keeps the four negatives above honest."""
    assert C.assembly_refusals(_proof(
        max_deviation_outside_mask_mm=0.000103,
        preservation_probe={"distal_vertices": 821665,
                            "source_vertices": 821667,
                            "sampled": False})) == []


# --------------------------------------------------------------------
# the roll reference: the gate must refuse what the assembler refuses
# --------------------------------------------------------------------

def test_a_wrist_connector_without_a_palm_normal_is_refused(pair):
    """The false green the H4 connectors sat in for a week.

    `assemble_region.py` raises `SystemExit` on a wrist connector with
    no `frame.anatomy.palm_normal` -- "there is no fallback" --
    `extract_connector.py` refuses to WRITE one, and this gate returned
    `[]`. The registry defines EXTRACTED as "passes
    factory.connector.canonical.refusals()", so the empty list was
    promoting an unusable artifact.
    """
    body, _part = pair
    del body["frame"]["anatomy"]["palm_normal"]
    assert _said(C.refusals(_reseal(body)),
                 "palm_normal is absent", "no fallback")


def test_an_anatomy_block_with_only_thumb_and_middle_is_refused(pair):
    """Exactly the shape both live H4 connectors carry."""
    body, _part = pair
    body["frame"]["anatomy"] = {
        "why": "predates the palm-normal iteration",
        "thumb": {"direction_world": [0.0, 1.0, 0.0]},
        "middle": {"direction_world": [0.0, 0.0, 1.0]}}
    assert _said(C.refusals(_reseal(body)), "palm_normal is absent")


def test_a_palm_normal_missing_thumb_split_is_refused(pair):
    """Present is not enough: the assembler dereferences the subkeys.

    `palm_body_rec["thumb_split"]["direction_world"]` is read unguarded,
    so a presence-only check hands the writer a KeyError instead of a
    refusal -- a crash in the expensive stage rather than a NO in the
    cheap one.
    """
    body, _part = pair
    del body["frame"]["anatomy"]["palm_normal"]["thumb_split"]
    assert _said(C.refusals(_reseal(body)),
                 "palm_normal.thumb_split.direction_world is absent")


def test_a_palm_normal_without_a_band_is_refused(pair):
    body, _part = pair
    del body["frame"]["anatomy"]["palm_normal"]["band_deg"]
    assert _said(C.refusals(_reseal(body)), "palm_normal.band_deg is absent")


def test_a_region_with_no_palm_is_not_asked_for_one(pair):
    """A neck has no palm, and demanding one would refuse real work.

    The roll of a neck or a shoulder is just as undetermined and it has
    no declared reference; that is an OPEN contract question, and this
    gate does not pretend a hand instrument closes it.
    """
    body, _part = pair
    body["region"] = "neck"
    body["side"] = "centre"
    body["bones"] = {"parent": "Neck", "child": "Head"}
    body["frame"]["anatomy"] = {"why": "no palm here"}
    assert C.refusals(_reseal(body)) == []


# --------------------------------------------------------------------
# ruling 3: two authorities, never one "body"
# --------------------------------------------------------------------

@pytest.mark.parametrize("authority", C.AUTHORITIES)
@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_a_receipt_missing_either_authority_is_refused(pair, authority):
    body, _part = pair
    del body[authority]
    assert _said(C.refusals(_reseal(body)), authority, "is absent")


@pytest.mark.parametrize("authority", C.AUTHORITIES)
@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_an_authority_without_a_real_digest_is_refused(pair, authority):
    body, _part = pair
    body[authority]["sha256"] = "not-a-digest"
    assert _said(C.refusals(_reseal(body)), authority, "not a 64-hex")


@pytest.mark.parametrize("authority", C.AUTHORITIES)
@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_an_authority_with_no_path_is_refused(pair, authority):
    """A hash with no file behind it cannot be re-verified by anyone."""
    body, _part = pair
    body[authority]["path"] = ""
    assert _said(C.refusals(_reseal(body)), authority, "path is empty")


@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_a_seam_that_does_not_say_which_authority_supplied_it_is_refused(pair):
    body, _part = pair
    del body["seam_loop"]["supplied_by"]
    assert _said(C.refusals(_reseal(body)), "supplied_by", "which one")


@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_a_seam_attributed_to_something_that_is_not_an_authority(pair):
    body, _part = pair
    body["seam_loop"]["supplied_by"] = "the body"
    assert _said(C.refusals(_reseal(body)), "supplied_by")


@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_the_legacy_body_designation_alone_is_named_and_refused():
    """The exact shape both H4 connectors carry, refused BY NAME.

    Saying only "something is missing" would have let the next author
    add the two authorities beside the old field and think the job was
    done. The refusal says what `body` was doing wrong: one field
    answering two different questions.
    """
    legacy = _connector()
    legacy["source_body"] = {"path": "builds/_work/x/c15_solved.blend",
                             "sha256": FAKE_SHA, "mesh_name": "Body"}
    for authority in C.AUTHORITIES:
        del legacy[authority]
    joined = " | ".join(C.refusals(_reseal(legacy)))
    assert "ambiguous 'source_body' designation" in joined
    assert "the two are different questions" in joined


def test_both_authorities_present_is_not_refused_for_the_legacy_field(pair):
    """A migration echo is not itself the defect. The AMBIGUITY is."""
    body, _part = pair
    body["source_body"] = {"path": "builds/_control/candidate.blend",
                           "sha256": CANDIDATE_SHA}
    assert C.refusals(_reseal(body)) == []


# --------------------------------------------------------------------
# ruling 4: the roll reference is measured, never inherited
# --------------------------------------------------------------------

def test_a_palm_normal_with_no_instrument_is_refused(pair):
    body, _part = pair
    body["frame"]["anatomy"]["palm_normal"]["instrument"] = ""
    assert _said(C.refusals(_reseal(body)),
                 "instrument is empty", "measured rather than copied")


def test_a_palm_normal_measured_on_too_few_vertices_is_refused(pair):
    """A transcribed record has no vertex count of its own.

    The hand campaign's own counter-example: a thumb landmark that
    could not be extracted reported `substituted: true` and a 49.34 mm
    length borrowed from the other digits, and that fabricated digit
    was then mirrored onto the other hand. A landmark that cannot be
    measured must RAISE; it may never borrow.
    """
    body, _part = pair
    body["frame"]["anatomy"]["palm_normal"]["vertices"] = 12
    assert _said(C.refusals(_reseal(body)), "vertices is 12", "under the 50")


@pytest.mark.skip(reason=(
    "PROPOSED_NOT_APPROVED: the two-authority receipt is not a ratified contract (quarantine/unauthorized-m4-2026-09-16/INCIDENT.md)"))
def test_a_palm_normal_inherited_from_another_connector_is_refused(pair):
    body, _part = pair
    body["frame"]["anatomy"]["palm_normal"][
        "derived_from_connector_id"] = "lb-wrist-left-h4"
    assert _said(C.refusals(_reseal(body)),
                 "derived_from_connector_id", "never inherited")


# --------------------------------------------------------------------
# self-intersections: the asserted zero
# --------------------------------------------------------------------

def test_a_self_intersection_count_with_no_probe_is_refused():
    """The literal `0` both writers used, refused at the gate.

    It is the drift-against-nothing failure in a second field: a number
    that clears its threshold more comfortably than any measurement
    could, with nothing beside it saying what was examined.
    """
    proof = _proof()
    proof.pop("self_intersection_probe")
    assert _said(C.assembly_refusals(proof),
                 "no self_intersection_probe beside it")


def test_a_self_intersection_probe_over_no_faces_is_refused():
    assert _said(
        C.assembly_refusals(_proof(self_intersection_probe={
            "method": "segment vs triangle", "faces_tested": 0})),
        "faces_tested is 0", "initialiser")


def test_a_self_intersection_probe_with_no_named_method_is_refused():
    assert _said(
        C.assembly_refusals(_proof(self_intersection_probe={
            "method": "  ", "faces_tested": 35472})),
        "method is empty")


def test_an_unmeasured_count_is_not_a_zero():
    """`"UNMEASURED"` used to pass, because it is not an int.

    `isinstance(value, int) and value != 0` was the whole test, so every
    honest non-number -- null, "n/a", the string UNMEASURED -- fell
    through it and read as clean.
    """
    for value in ("UNMEASURED", None, "0", 0.5):
        assert _said(C.assembly_refusals(_proof(self_intersections=value)),
                     "not a count"), value


def test_a_boolean_count_is_not_a_zero():
    """`bool` subclasses `int`, so `false` would have read as clean."""
    assert _said(C.assembly_refusals(_proof(true_non_manifold_edges=False)),
                 "not a count")
    assert _said(C.assembly_refusals(_proof(internal_cap_faces=True)),
                 "not a count")


def test_a_measured_self_intersection_still_refuses_on_the_count():
    assert _said(C.assembly_refusals(_proof(
        self_intersections=17,
        self_intersection_probe={"method": "segment vs triangle",
                                 "faces_tested": 35472,
                                 "pairs_tested": 918442})),
        "17 self-intersections")


def test_concealment_is_never_the_connection():
    assert _said(
        C.assembly_refusals(_proof(passes_with_concealment_removed=False)),
        "concealment is never the connection")


def _proof(**overrides):
    proof = {"shells": 1, "boundary_edges_at_attachment": 0,
             "true_non_manifold_edges": 0, "internal_cap_faces": 0,
             "self_intersections": 0, "max_deviation_outside_mask_mm": 0.0,
             "correspondence_exact": True, "seam_welded": True,
             # A drift of 0.0 is a measurement only if something says
             # what it was taken over. See the preservation-probe
             # negatives.
             "preservation_probe": {"distal_vertices": 821665,
                                    "source_vertices": 821667,
                                    "sampled": False},
             # And the same rule for the self-intersection count, which
             # was the literal 0 in both writers. A count with no probe
             # beside it no longer reads as clean.
             "self_intersection_probe": {
                 "method": "segment vs triangle, both ways",
                 "faces_tested": 35472,
                 "pairs_tested": 918442}}
    proof.update(overrides)
    return proof


# --------------------------------------------------------------------
# single-connector well-formedness
# --------------------------------------------------------------------

def test_a_left_handed_frame_is_refused():
    connector = _connector()
    connector["frame"]["tangent_v"] = [0.0, -1.0, 0.0]
    assert _said(C.refusals(_reseal(connector)), "left-handed")


def test_a_normal_pointing_proximal_is_refused():
    connector = _connector()
    connector["frame"]["bone_relative"]["axis"] = [0.0, 0.0, -1.0]
    assert _said(C.refusals(_reseal(connector)), "+distal")


def test_bones_that_contradict_the_side_are_refused():
    connector = _connector()
    connector["bones"] = {"parent": "RightLowerArm", "child": "RightHand"}
    assert _said(C.refusals(_reseal(connector)), "does not name that side")


def test_an_anchor_that_is_not_vertex_zero_is_refused():
    connector = _connector()
    connector["seam_loop"]["anchor"]["local"] = [9.0, 9.0, 9.0]
    assert _said(C.refusals(_reseal(connector)), "not vertex zero")


def test_an_anchor_without_a_rule_is_refused():
    connector = _connector()
    connector["seam_loop"]["anchor"]["rule"] = "   "
    assert _said(C.refusals(_reseal(connector)), "rotated by a constant")


def test_a_declared_circumference_that_was_not_measured_is_refused():
    connector = _connector()
    connector["dimensions"]["circumference_mm"] += 5.0
    assert _said(C.refusals(_reseal(connector)), "the stored loop measures")


def test_a_short_per_vertex_array_is_refused():
    connector = _connector()
    connector["seam_loop"]["normals"] = connector["seam_loop"]["normals"][:-1]
    assert _said(C.refusals(_reseal(connector)),
                 "against a declared vertex_count")


def test_a_tampered_content_digest_is_refused():
    connector = _connector()
    connector["seam_loop"]["local_coordinates"][0][0] += 0.01
    assert _said(C.refusals(connector), "content_digest is")


def test_the_digest_is_blind_to_key_order_and_float_noise():
    """Two processes that agree to a thousandth of a millimetre agree."""
    a = _connector()
    b = json.loads(json.dumps(a))
    b["seam_loop"] = {k: b["seam_loop"][k]
                      for k in sorted(b["seam_loop"], reverse=True)}
    b["seam_loop"]["local_coordinates"][0][0] += 1e-13
    assert C.content_digest(a) == C.content_digest(b)


def test_the_digest_is_not_blind_to_a_real_move():
    a = _connector()
    b = json.loads(json.dumps(a))
    b["seam_loop"]["local_coordinates"][0][0] += 1e-4      # 0.1 mm
    assert C.content_digest(a) != C.content_digest(b)


# --------------------------------------------------------------------
# the mandatory positive control
# --------------------------------------------------------------------

@pytest.mark.connector_control
def test_the_synthetic_pair_assembles_into_one_manifold_shell():
    mesh, proof = A.positive_control()
    assert proof["shells"] == 1
    assert proof["boundary_edges_at_attachment"] == 0
    assert proof["true_non_manifold_edges"] == 0
    assert proof["internal_cap_faces"] == 0
    assert proof["edge_multiplicity"].get("3") is None
    assert C.assembly_refusals(proof) == []


@pytest.mark.connector_control
def test_assembly_welds_rather_than_stacking_the_two_seams():
    body, body_seam, part, part_seam = A.synthetic_pair()
    mesh, proof = A.assemble(body, body_seam, part, part_seam)
    assert (len(mesh.verts)
            == len(body.verts) + len(part.verts) - len(body_seam))
    assert proof["seam_vertices"] == len(body_seam)


@pytest.mark.connector_control
def test_mismatched_rings_raise_rather_than_fanning_slivers():
    """The failure that produced 1,081 non-manifold edges, refused."""
    body, body_seam, part, part_seam = A.synthetic_pair()
    with pytest.raises(ValueError, match="vertex i connects to vertex i"):
        A.assemble(body, body_seam, part, part_seam[:-1])


@pytest.mark.connector_control
def test_the_assembled_seam_bends_and_twists_without_collapsing():
    mesh, _proof = A.positive_control()
    span = max(v[2] for v in mesh.verts) - min(v[2] for v in mesh.verts)
    low = min(v[2] for v in mesh.verts)
    weights = []
    for v in mesh.verts:
        t = (v[2] - low) / span
        s = t * t * (3.0 - 2.0 * t)
        weights.append({"parent": 1.0 - s, "child": s})

    report = A.deformation_report(mesh, weights)
    for pose in ("bend", "twist"):
        row = report["poses"][pose]
        assert row["collapsed_faces"] == 0, pose
        assert row["min_area_ratio"] > 0.25, (pose, row["min_area_ratio"])
        assert row["topology"]["shells"] == 1
        assert row["topology"]["true_non_manifold_edges"] == 0


@pytest.mark.connector_control
def test_a_leftover_bisect_cap_is_detected_inside_the_join():
    """An internal cap is invisible from outside and is still a defect.

    It is what a bisect-and-cap leaves behind, and it makes every seam
    edge carry a third face. A surface-only inspection cannot see it,
    which is why the proof counts it rather than looking.
    """
    mesh, _proof = A.positive_control()
    seam = [i for i, v in enumerate(mesh.verts) if abs(v[2]) < 1e-12]
    assert len(seam) == COUNT

    capped = Mesh(mesh.verts, mesh.faces + [tuple(seam)])
    proof = capped.measure(seam=seam)
    assert proof["internal_cap_faces"] == 1
    assert proof["true_non_manifold_edges"] == COUNT
    assert C.assembly_refusals(dict(
        proof, boundary_edges_at_attachment=0, self_intersections=0,
        max_deviation_outside_mask_mm=0.0, correspondence_exact=True,
        seam_welded=True)) != []


@pytest.mark.connector_control
def test_the_control_is_deterministic():
    first = A.positive_control()[1]
    second = A.positive_control()[1]
    assert first == second


# --------------------------------------------------------------------
# the twist, which no topology count can see
# --------------------------------------------------------------------

def test_a_twisted_seam_correspondence_is_refused():
    assert _said(C.assembly_refusals(
        _proof(seam_correspondence_max_angle_deg=41.7)), "twisted")


def test_a_small_correspondence_error_is_accepted():
    assert C.assembly_refusals(
        _proof(seam_correspondence_max_angle_deg=3.2)) == []


@pytest.mark.connector_control
def test_a_twisted_assembly_passes_every_topology_check():
    """Why the twist needs its own instrument.

    Rotating the correspondence by a quarter turn still welds, still
    gives one shell, still leaves no boundary edge and no non-manifold
    edge. It is visibly wrong and numerically perfect, which is the
    exact combination this repo keeps meeting.
    """
    body, body_seam, part, part_seam = A.synthetic_pair()
    shift = len(part_seam) // 4
    twisted = part_seam[shift:] + part_seam[:shift]

    mesh, proof = A.assemble(body, body_seam, part, twisted)
    assert proof["shells"] == 1
    assert proof["boundary_edges_at_attachment"] == 0
    assert proof["true_non_manifold_edges"] == 0
    assert proof["internal_cap_faces"] == 0

    # A COMPLETE PROOF, because an incomplete one now refuses for a
    # reason that has nothing to do with the twist under test: a drift
    # figure with no probe beside it does not say what it was taken
    # over.
    proof["max_deviation_outside_mask_mm"] = 0.0
    proof["preservation_probe"] = {"distal_vertices": COUNT,
                                   "source_vertices": COUNT,
                                   "sampled": False}
    assert C.assembly_refusals(proof) == [], (
        "with no angle measured, nothing here objects -- which is the "
        "point")

    proof["seam_correspondence_max_angle_deg"] = 90.0
    assert _said(C.assembly_refusals(proof), "twisted")
