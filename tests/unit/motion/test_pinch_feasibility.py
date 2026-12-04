"""Evaluated-skin pinch feasibility, with geometry small enough to audit."""
from __future__ import annotations

import copy
import hashlib
import json
import pathlib

import pytest

from factory.motion import o4traj
from factory.motion import pinchfeasibility as pinch

FIXTURE = (pathlib.Path(__file__).resolve().parents[2] / "fixtures" /
           "motion" / "zyvrax-thumb-pinch-feasibility-1.json")


def _literal_control(case, side):
    raw = FIXTURE.read_bytes()
    document = json.loads(raw)
    geometry = copy.deepcopy(document["sides"][side])
    geometry["vertex_region"] = {
        int(key): value for key, value in geometry["vertex_region"].items()}
    geometry["vertex_fraction"] = {
        int(key): value for key, value in geometry["vertex_fraction"].items()}
    for frame in geometry["frames"]:
        frame["positions_mm"] = {
            int(key): value for key, value in frame["positions_mm"].items()}
    expected_gap = geometry.pop("expected_gap_mm")
    facts = copy.deepcopy(document["controls"][case][side])
    facts.update({
        "sample_count": 3,
        "handedness": {"declared_side": side, "measured_side": side,
                       "target_across_mm": 10.0 if side == "Left" else -11.0},
        "candidate": geometry["candidate_sha256"],
        "evidence_digest": hashlib.sha256(raw).hexdigest(),
        "producer": FIXTURE.as_posix(),
        "coordinate_frame": {"name": "authored palm frame", "units": "mm"},
        "pose": {"start": "neutral", "end": "opposition",
                 "samples_requested": 3},
        "endpoint_surface_gap_mm": expected_gap,
        "stop_reasons": [],
    })
    geometry.update({
        "schema": "af-pinch-feasibility-side/1",
        "side": side,
        "units": "mm",
        "evidence_digest": hashlib.sha256(raw).hexdigest(),
        "producer": FIXTURE.as_posix(),
        "opposition_facts": facts,
        "opposition_thresholds": copy.deepcopy(document["thresholds"]),
    })
    return geometry, expected_gap, document["controls"][case][
        "expected_status"]


def _crossing_sheets(fraction, z=-5.0):
    positions = {
        101: (0.0, 0.0, 0.0),
        102: (20.0, 0.0, 0.0),
        103: (0.0, 20.0, 0.0),
        301: (4.0, 4.0, z),
        302: (8.0, 4.0, z + 20.0),
        303: (6.0, 10.0, z + 20.0),
    }
    return {
        "faces": [[101, 102, 103], [301, 302, 303]],
        "positions_mm": positions,
        "vertex_region": {
            101: "thumb_body", 102: "thumb_body", 103: "thumb_body",
            301: "palm", 302: "palm", 303: "palm",
        },
        "vertex_fraction": {
            101: fraction, 102: fraction, 103: fraction,
            301: 0.0, 302: 0.0, 303: 0.0,
        },
    }


def test_positive_control_reaches_a_real_pad_gap_below_five_mm():
    result = pinch.evaluate_side(pinch.synthetic_control("positive", "Left"))

    assert result["status"] == pinch.PASS
    assert result["min_pad_vertex_gap_mm"] == pytest.approx(2.828427125)
    assert result["pinch"]["ceiling_mm"] == 5.0
    assert result["pinch"]["status"] == pinch.PASS
    assert result["collision"]["status"] == pinch.PASS
    assert result["gate_eligible"] is False


@pytest.mark.parametrize("case", ["positive", "planar"])
@pytest.mark.parametrize("side", ["Left", "Right"])
def test_literal_feasibility_fixture_separates_positive_and_planar(
        case, side):
    subject, expected_gap, expected_status = _literal_control(case, side)

    result = pinch.evaluate_side(subject)

    assert result["min_pad_vertex_gap_mm"] == pytest.approx(expected_gap)
    assert result["pinch"]["status"] == pinch.PASS
    assert result["status"] == expected_status
    assert result["gate_eligible"] is False


def test_planar_non_oppositional_control_fails_despite_the_same_close_gap():
    result = pinch.evaluate_side(pinch.synthetic_control("planar", "Left"))

    assert result["min_pad_vertex_gap_mm"] == pytest.approx(2.828427125)
    assert result["pinch"]["status"] == pinch.PASS
    assert result["opposition"]["conditions"]["volar_excursion"][
        "verdict"] == pinch.FAIL
    assert result["status"] == pinch.FAIL
    assert result["gate_eligible"] is False


@pytest.mark.parametrize(
    ("fraction", "status", "attachment", "forbidden"),
    [(0.10, pinch.PASS, 1, 0), (0.60, pinch.FAIL, 0, 1)],
)
def test_thumb_palm_crossing_uses_the_existing_anatomical_cut(
        fraction, status, attachment, forbidden):
    result = pinch.analyse_collisions(**_crossing_sheets(fraction))

    assert result["status"] == status
    assert result["attachment_intersections"] == attachment
    assert result["forbidden_intersections"] == forbidden
    assert result["intersections"][0]["intersection_segment_mm"] > 0.0
    assert result["above_fraction"] == pinch.DISTAL_FRACTION == 0.35
    assert result["intersections"][0]["surface_regions"] == [
        ["thumb_body"], ["palm"]]
    assert result["intersections"][0]["thumb_fraction_range"] == [
        fraction, fraction]
    assert sum(result["by_classification"].values()) == 1


@pytest.mark.parametrize("digit_region", ["index_nonpad", "middle", "little"])
@pytest.mark.parametrize(
    ("fraction", "status", "attachment", "forbidden"),
    [(0.10, pinch.PASS, 1, 0), (0.60, pinch.FAIL, 0, 1)],
)
def test_every_digit_palm_crossing_uses_the_same_anatomical_cut(
        digit_region, fraction, status, attachment, forbidden):
    subject = _crossing_sheets(fraction)
    for vertex in (101, 102, 103):
        subject["vertex_region"][vertex] = digit_region

    result = pinch.analyse_collisions(**subject)

    assert result["status"] == status
    assert result["attachment_intersections"] == attachment
    assert result["forbidden_intersections"] == forbidden
    assert result["intersections"][0]["attachment_digit"] == {
        "index_nonpad": "index", "middle": "middle", "little": "little",
    }[digit_region]
    assert result["intersections"][0]["attachment_fraction_range"] == [
        fraction, fraction]


def test_pair_identity_uses_original_vertex_ids_not_face_order():
    first = pinch.analyse_collisions(**_crossing_sheets(0.60))
    reordered = _crossing_sheets(0.60)
    reordered["faces"] = [list(reversed(reordered["faces"][1])),
                          list(reversed(reordered["faces"][0]))]
    second = pinch.analyse_collisions(**reordered)

    assert first["intersections"][0]["pair_key"] == second[
        "intersections"][0]["pair_key"]


def test_sweep_broad_phase_is_deterministic_and_keeps_aabb_overlaps():
    faces = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    positions = {
        1: (0.0, 0.0, 0.0), 2: (2.0, 0.0, 0.0), 3: (0.0, 2.0, 0.0),
        4: (1.0, 1.0, -1.0), 5: (1.0, 1.0, 1.0), 6: (3.0, 1.0, 0.0),
        7: (10.0, 10.0, 10.0), 8: (11.0, 10.0, 10.0),
        9: (10.0, 11.0, 10.0),
    }
    triangles = pinch.topology.triangulate(faces)

    forward = pinch.sweep_aabb_pairs(triangles, positions)
    reverse = pinch.sweep_aabb_pairs(list(reversed(triangles)), positions)

    assert forward == [(0, 1)]
    assert reverse == [(1, 2)]
    explicit = pinch.analyse_collisions(
        faces, positions,
        {1: "thumb_body", 2: "thumb_body", 3: "thumb_body",
         4: "palm", 5: "palm", 6: "palm",
         7: "middle", 8: "middle", 9: "middle"},
        {1: 0.6, 2: 0.6, 3: 0.6, 7: 0.6, 8: 0.6, 9: 0.6},
        candidate_pairs=forward)
    automatic = pinch.analyse_collisions(
        faces, positions,
        {1: "thumb_body", 2: "thumb_body", 3: "thumb_body",
         4: "palm", 5: "palm", 6: "palm",
         7: "middle", 8: "middle", 9: "middle"},
        {1: 0.6, 2: 0.6, 3: 0.6, 7: 0.6, 8: 0.6, 9: 0.6})
    assert automatic["intersections"] == explicit["intersections"]


@pytest.mark.parametrize("eps", [-1.0, float("nan"), float("inf")])
def test_sweep_broad_phase_refuses_invalid_epsilon(eps):
    subject = _crossing_sheets(0.10)
    triangles = pinch.topology.triangulate(subject["faces"])

    with pytest.raises(ValueError, match="finite and non-negative"):
        pinch.sweep_aabb_pairs(
            triangles, subject["positions_mm"], eps=eps)


def test_sweep_broad_phase_matches_a_brute_force_aabb_census():
    faces = [
        [1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12],
    ]
    positions = {
        1: (0.0, 0.0, 0.0), 2: (2.0, 0.0, 0.0), 3: (0.0, 2.0, 0.0),
        4: (1.0, 1.0, -1.0), 5: (1.0, 1.0, 1.0), 6: (3.0, 1.0, 0.0),
        7: (5.0, 0.0, 0.0), 8: (7.0, 0.0, 0.0), 9: (5.0, 2.0, 0.0),
        10: (6.5, 1.0, -1.0), 11: (6.5, 1.0, 1.0),
        12: (8.0, 1.0, 0.0),
    }
    triangles = pinch.topology.triangulate(faces)
    tolerance = pinch.INTERSECTION_EPS_MM

    boxes = []
    for vertices, _source in triangles:
        points = [positions[vertex] for vertex in vertices]
        boxes.append((
            tuple(min(point[axis] for point in points) for axis in range(3)),
            tuple(max(point[axis] for point in points) for axis in range(3)),
        ))
    brute = []
    for left in range(len(boxes)):
        for right in range(left + 1, len(boxes)):
            if all(
                    boxes[left][1][axis] + tolerance >= boxes[right][0][axis]
                    and boxes[right][1][axis] + tolerance
                    >= boxes[left][0][axis]
                    for axis in range(3)):
                brute.append((left, right))

    assert pinch.sweep_aabb_pairs(triangles, positions) == brute


def test_an_intersecting_distal_mixed_triangle_is_forbidden_not_dropped():
    subject = _crossing_sheets(0.60)
    subject["vertex_region"][103] = "thumb_pad"

    result = pinch.analyse_collisions(**subject)

    assert result["status"] == pinch.FAIL
    assert result["unmeasured_intersections"] == 0
    assert result["intersections"][0][
        "classification"] == "FORBIDDEN_ABOVE_CROTCH_MIXED"


def test_mixed_triangle_wholly_below_cut_is_a_measured_crotch_seam():
    subject = _crossing_sheets(0.10)
    subject["vertex_region"][103] = "palm"

    result = pinch.analyse_collisions(**subject)

    assert result["status"] == pinch.PASS
    assert result["attachment_intersections"] == 1
    assert result["unmeasured_intersections"] == 0
    assert result["intersections"][0][
        "classification"] == "ATTACHMENT_CROTCH_SEAM"
    assert result["intersections"][0]["attachment_fraction_range"] == [
        0.10, 0.10]


def _mixed_spanning_cut(crossing_y):
    return {
        "faces": [[1, 2, 3], [4, 5, 6]],
        "positions_mm": {
            1: (0.0, 0.0, 0.0), 2: (10.0, 0.0, 0.0),
            3: (0.0, 10.0, 0.0),
            4: (2.0, crossing_y, -2.0),
            5: (2.0, crossing_y + 2.0, 2.0),
            6: (2.0, crossing_y, 2.0),
        },
        "vertex_region": {
            1: "thumb_body", 2: "thumb_body", 3: "thumb_pad",
            4: "palm", 5: "palm", 6: "palm",
        },
        "vertex_fraction": {1: 0.1, 2: 0.1, 3: 0.6},
    }


def test_mixed_face_is_classified_at_the_crossing_not_its_farthest_corner():
    proximal = pinch.analyse_collisions(**_mixed_spanning_cut(1.0))
    distal = pinch.analyse_collisions(**_mixed_spanning_cut(7.0))

    assert proximal["status"] == pinch.PASS
    assert proximal["intersections"][0][
        "classification"] == "ATTACHMENT_CROTCH_SEAM"
    assert proximal["intersections"][0]["intersection_above_fraction"] is False
    assert distal["status"] == pinch.FAIL
    assert distal["intersections"][0][
        "classification"] == "FORBIDDEN_ABOVE_CROTCH_MIXED"
    assert distal["intersections"][0]["intersection_above_fraction"] is True


def test_mixed_crossing_with_no_digit_fraction_remains_stop():
    subject = _mixed_spanning_cut(1.0)
    del subject["vertex_fraction"][3]

    result = pinch.analyse_collisions(**subject)

    assert result["status"] == pinch.STOP
    assert result["intersections"][0][
        "classification"] == "UNMEASURED_MISSING_FRACTION"


def test_pad_proximity_may_touch_but_a_true_pad_crossing_fails():
    touching = _crossing_sheets(0.60, z=0.0)
    crossing = _crossing_sheets(0.60, z=-5.0)
    for subject in (touching, crossing):
        for vertex in (101, 102, 103):
            subject["vertex_region"][vertex] = "thumb_pad"
        for vertex in (301, 302, 303):
            subject["vertex_region"][vertex] = "index_pad"

    assert pinch.analyse_collisions(**touching)["status"] == pinch.PASS
    measured = pinch.analyse_collisions(**crossing)
    assert measured["status"] == pinch.FAIL
    assert measured["forbidden_intersections"] == 1


def test_equal_collision_counts_do_not_hide_replaced_pair_identities():
    rest = {"intersections": [
        {"pair_key": ((1, 2, 3), (10, 11, 12))},
        {"pair_key": ((4, 5, 6), (13, 14, 15))},
    ]}
    posed = {"intersections": [
        {"pair_key": ((4, 5, 6), (13, 14, 15))},
        {"pair_key": ((7, 8, 9), (16, 17, 18))},
    ]}

    delta = pinch.compare_intersection_sets(rest, posed)

    assert delta["rest_count"] == delta["posed_count"] == 2
    assert delta["persistent_count"] == 1
    assert delta["introduced_count"] == 1
    assert delta["resolved_count"] == 1
    assert delta["counts_alone_are_insufficient"] is True


def test_new_below_cut_attachment_pair_stops_even_when_counts_match():
    old_pair = ((1, 2, 3), (4, 5, 6))
    new_pair = ((7, 8, 9), (10, 11, 12))
    frames = [
        {
            "frac": 0.0, "status": pinch.PASS,
            "intersections": [{
                "pair_key": old_pair,
                "classification": "ATTACHMENT_CROTCH_SEAM",
            }],
        },
        {
            "frac": 1.0, "status": pinch.PASS,
            "intersections": [{
                "pair_key": new_pair,
                "classification": "ATTACHMENT_CROTCH_SEAM",
            }],
        },
    ]

    result = pinch.classify_collision_trajectory(frames)

    assert result["status"] == pinch.STOP
    assert result["pair_delta_status"] == pinch.STOP
    assert result["pair_deltas"][1]["rest_count"] == 1
    assert result["pair_deltas"][1]["posed_count"] == 1
    assert result["pair_deltas"][1]["introduced_pair_keys"] == [new_pair]
    assert result["pair_deltas"][1]["introduced_by_classification"] == {
        "ATTACHMENT_CROTCH_SEAM": 1}
    assert "not in the exact frac=0 whitelist" in result["stop_reasons"][0]


def test_collision_trajectory_does_not_treat_near_zero_as_exact_rest():
    frames = [
        {"frac": 1.0e-13, "status": pinch.PASS, "intersections": []},
        {"frac": 1.0, "status": pinch.PASS, "intersections": []},
    ]

    result = pinch.classify_collision_trajectory(frames)

    assert result["status"] == pinch.STOP
    assert result["rest_frame_index"] is None
    assert "exactly one frac=0" in result["stop_reasons"][0]


def test_subject_validation_requires_literal_zero_rest_fraction():
    subject = pinch.synthetic_control("positive", "Left")
    subject["frames"][0]["frac"] = 1.0e-13

    reasons = pinch._validate_subject(subject)

    assert "frame fractions must start at rest (0.0)" in reasons


def test_vertex_fraction_derivation_does_not_use_near_zero_as_rest():
    subject = pinch.synthetic_control("positive", "Left")
    subject["frames"][0]["frac"] = 1.0e-13
    chains = {
        digit: [{
            "head_palm": {"F": 0.0, "S": 0.0, "N": 0.0},
            "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
            "length_mm": 10.0,
        }] for digit in ("Thumb", "Index")
    }

    with pytest.raises(ValueError, match="exactly one rest frame"):
        pinch.derive_vertex_fractions(subject, chains)


@pytest.mark.parametrize("field", ["candidate_sha256", "evidence_digest"])
def test_incomplete_or_malformed_provenance_stops_instead_of_passing(field):
    subject = pinch.synthetic_control("positive", "Left")
    subject[field] = "not-a-full-sha256"

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert result["stop_reasons"]
    assert field in result["stop_reasons"][0]


def _mini_probe_documents():
    control = pinch.synthetic_control("positive", "Left")
    ids = control["vertex_ids"]
    positions = control["frames"][0]["positions_mm"]
    probe = {
        "schema": "af-posed-hand/1",
        "read_only": True,
        "producer": "blender_scripts/qa/posed_hand_probe.py",
        "subject": {"candidate": "candidate.blend",
                    "candidate_sha256": "a" * 64},
        "sides": {"Left": {
            "vertex_ids": ids,
            "vertex_region": ["thumb", "thumb", "thumb",
                              "index", "index", "index"],
            "faces": [[0, 1, 2], [3, 4, 5]],
            "faces_index_into": "the per-side vertex_ids order",
            "frames": [
                {"frac": frac,
                 "co_palm_mm": [
                     {"F": positions[i][0], "S": positions[i][1],
                      "N": positions[i][2]} for i in ids]}
                for frac in (0.0, 1.0)
            ],
        }},
    }
    pads = {
        "schema": "af-pad-coordinates/1",
        "subject": {"candidate": "candidate.blend",
                    "candidate_sha256": "a" * 64},
        "sides": {"Left": {"digits": {
            "thumb": {"vertex_ids": [101, 102, 103]},
            "index": {"vertex_ids": [201, 202, 203]},
        }}},
    }
    return control, probe, pads


def test_probe_adapter_preserves_original_ids_and_pad_membership():
    control, probe, pads = _mini_probe_documents()
    bound_digest = hashlib.sha256(
        f"probe:{'b' * 64}\npads:{'c' * 64}\n".encode("ascii")
    ).hexdigest()
    control["opposition_facts"]["candidate"] = "a" * 64
    control["opposition_facts"]["evidence_digest"] = bound_digest
    subject = pinch.from_probe_documents(
        probe, pads, "Left", control["vertex_fraction"],
        probe_sha256="b" * 64, pads_sha256="c" * 64,
        opposition_facts=control["opposition_facts"],
        opposition_thresholds=control["opposition_thresholds"])

    assert subject["faces"] == [[101, 102, 103], [201, 202, 203]]
    assert subject["vertex_region"][101] == "thumb_pad"
    assert subject["vertex_region"][201] == "index_pad"
    assert subject["source_digests"] == {
        "probe_sha256": "b" * 64, "pads_sha256": "c" * 64}
    assert pinch.evaluate_side(subject)["status"] == pinch.PASS


def test_probe_adapter_refuses_a_candidate_mismatch():
    control, probe, pads = _mini_probe_documents()
    pads["subject"]["candidate_sha256"] = "d" * 64

    with pytest.raises(ValueError, match="candidate_sha256"):
        pinch.from_probe_documents(
            probe, pads, "Left", control["vertex_fraction"],
            probe_sha256="b" * 64, pads_sha256="c" * 64,
            opposition_facts=control["opposition_facts"],
            opposition_thresholds=control["opposition_thresholds"])


def test_probe_adapter_selects_one_explicit_v2_candidate():
    control, probe, pads = _mini_probe_documents()
    frames = probe["sides"]["Left"].pop("frames")
    probe["schema"] = "af-posed-hand/2"
    probe["sides"]["Left"]["candidates"] = [
        {"id": "left-current", "pose": {"cmc_deg": 59.0},
         "pose_sha256": "d" * 64, "fractions": [0.0, 1.0],
         "frames": frames},
        {"id": "left-other", "pose": {"cmc_deg": 12.0},
         "pose_sha256": "e" * 64, "fractions": [0.0, 1.0],
         "frames": copy.deepcopy(frames)},
    ]

    subject = pinch.from_probe_documents(
        probe, pads, "Left", control["vertex_fraction"],
        probe_sha256="b" * 64, pads_sha256="c" * 64,
        opposition_facts=control["opposition_facts"],
        opposition_thresholds=control["opposition_thresholds"],
        candidate_id="left-current")

    assert subject["probe_candidate_id"] == "left-current"
    assert subject["probe_candidate_pose"] == {"cmc_deg": 59.0}
    assert [row["frac"] for row in subject["frames"]] == [0.0, 1.0]


def test_merge_adds_only_new_fractions_and_recovers_endpoint_controls():
    coarse = pinch.synthetic_control("positive", "Left")
    coarse["source_digests"] = {
        "probe_sha256": "a" * 64, "pads_sha256": "c" * 64}
    refined = copy.deepcopy(coarse)
    refined["source_digests"]["probe_sha256"] = "b" * 64
    middle = copy.deepcopy(refined["frames"][0])
    middle["frac"] = 0.5
    refined["frames"] = [refined["frames"][0], middle,
                         refined["frames"][1]]
    for frame in refined["frames"]:
        frame["controls"] = {
            "index_distal_tail_palm_mm": {"F": 4.0, "S": -2.0,
                                           "N": 3.0}}

    merged = pinch.merge_evaluated_subjects(coarse, refined)

    assert [row["frac"] for row in merged["frames"]] == [0.0, 0.5, 1.0]
    assert merged["frames"][-1]["controls"][
        "index_distal_tail_palm_mm"]["S"] == -2.0
    assert merged["merge"]["duplicate_fractions_validated"] == [0.0, 1.0]
    assert merged["source_digests"]["probe_sha256s"] == ["a" * 64,
                                                          "b" * 64]
    assert len(merged["evidence_digest"]) == 64


def test_merge_refuses_disagreeing_duplicate_evaluated_skin():
    coarse = pinch.synthetic_control("positive", "Left")
    refined = copy.deepcopy(coarse)
    refined["frames"][0]["positions_mm"][101] = (0.01, 0.0, 0.0)

    with pytest.raises(ValueError, match="duplicate frame"):
        pinch.merge_evaluated_subjects(coarse, refined,
                                       duplicate_tolerance_mm=1.0e-6)


def test_v2_probe_adapter_refuses_an_implicit_or_unknown_candidate():
    control, probe, pads = _mini_probe_documents()
    frames = probe["sides"]["Left"].pop("frames")
    probe["schema"] = "af-posed-hand/2"
    probe["sides"]["Left"]["candidates"] = [
        {"id": "left-current", "pose": {}, "frames": frames}]
    kwargs = {
        "probe_sha256": "b" * 64, "pads_sha256": "c" * 64,
        "opposition_facts": control["opposition_facts"],
        "opposition_thresholds": control["opposition_thresholds"],
    }

    with pytest.raises(ValueError, match="candidate_id"):
        pinch.from_probe_documents(
            probe, pads, "Left", control["vertex_fraction"], **kwargs)
    with pytest.raises(ValueError, match="not found"):
        pinch.from_probe_documents(
            probe, pads, "Left", control["vertex_fraction"],
            candidate_id="missing", **kwargs)


def test_trajectory_reports_new_collision_pairs_against_the_rest_frame():
    subject = pinch.synthetic_control("positive", "Left")
    rest = _crossing_sheets(0.60, z=5.0)
    posed = _crossing_sheets(0.60, z=-5.0)
    subject["vertex_ids"] += [301, 302, 303]
    subject["faces"] = posed["faces"] + [[201, 202, 203]]
    subject["vertex_region"].update(posed["vertex_region"])
    subject["vertex_fraction"].update(posed["vertex_fraction"])
    index_positions = {
        201: (50.0, 50.0, 50.0),
        202: (51.0, 50.0, 50.0),
        203: (50.0, 51.0, 50.0),
    }
    rest["positions_mm"].update({i: index_positions[i]
                                 for i in (201, 202, 203)})
    posed["positions_mm"].update({i: index_positions[i]
                                  for i in (201, 202, 203)})
    subject["frames"] = [
        {"frac": 0.0, "positions_mm": rest["positions_mm"]},
        {"frac": 1.0, "positions_mm": posed["positions_mm"]},
    ]

    result = pinch.evaluate_side(subject)

    assert result["collision"]["status"] == pinch.FAIL
    assert result["collision"]["pair_deltas"][1]["introduced_count"] == 1
    assert result["collision"]["pair_deltas"][1]["rest_count"] == 0
    assert result["status"] == pinch.FAIL


def test_bilateral_wrapper_never_derives_one_side_from_the_other():
    result = pinch.evaluate_bilateral({
        "Left": pinch.synthetic_control("positive", "Left"),
        "Right": pinch.synthetic_control("planar", "Right"),
    })

    assert result["sides"]["Left"]["status"] == pinch.PASS
    assert result["sides"]["Right"]["status"] == pinch.FAIL
    assert result["status"] == pinch.FAIL
    assert result["bilateral_independence"] is True


def test_bilateral_wrapper_stops_when_either_side_is_missing():
    result = pinch.evaluate_bilateral({
        "Left": pinch.synthetic_control("positive", "Left")})

    assert result["status"] == pinch.STOP
    assert "Right" in result["stop_reasons"][0]


def test_vertex_gap_above_five_is_inconclusive_not_a_surface_failure():
    subject = pinch.synthetic_control("positive", "Left")
    for frame in subject["frames"]:
        for vertex in subject["index_pad_vertices"]:
            point = frame["positions_mm"][vertex]
            frame["positions_mm"][vertex] = (
                point[0] + 20.0, point[1], point[2])

    result = pinch.evaluate_side(subject)

    assert result["min_pad_vertex_gap_mm"] > 5.0
    assert result["pinch"]["bound_on_true_surface_gap"] == "UPPER"
    assert result["pinch"]["status"] == pinch.STOP
    assert result["status"] == pinch.STOP


def test_adaptive_planner_refines_threshold_minimum_and_pair_change_intervals():
    samples = [
        {"frac": 0.0, "pad_gap_mm": 6.0,
         "clearances_mm": {"middle": 3.0}, "collision_pair_keys": []},
        {"frac": 0.5, "pad_gap_mm": 4.0,
         "clearances_mm": {"middle": 1.0},
         "collision_pair_keys": [((1, 2, 3), (4, 5, 6))]},
        {"frac": 1.0, "pad_gap_mm": 3.0,
         "clearances_mm": {"middle": 3.0},
         "collision_pair_keys": [((1, 2, 3), (4, 5, 6))]},
    ]

    plan = pinch.plan_refinement(samples, max_new_samples=8)

    assert plan["fractions"] == [0.25, 0.75]
    assert plan["bounded_sampled_evidence_only"] is True
    assert plan["continuous_swept_proof"] is False
    assert "pad_gap_threshold_crossing" in plan["reasons"]["0.25"]
    assert "collision_pair_set_change" in plan["reasons"]["0.25"]
    assert "local_clearance_minimum:middle" in plan["reasons"]["0.75"]


def test_adaptive_planner_is_deterministic_and_honours_the_sample_cap():
    samples = [
        {"frac": 1.0, "pad_gap_mm": 4.9, "clearances_mm": {},
         "collision_pair_keys": []},
        {"frac": 0.0, "pad_gap_mm": 5.1, "clearances_mm": {},
         "collision_pair_keys": []},
        {"frac": 0.5, "pad_gap_mm": 4.8, "clearances_mm": {},
         "collision_pair_keys": []},
    ]

    first = pinch.plan_refinement(samples, max_new_samples=1)
    second = pinch.plan_refinement(list(reversed(samples)), max_new_samples=1)

    assert first == second
    assert first["fractions"] == [0.25]
    assert first["truncated_by_cap"] is True


def test_vertex_fractions_use_the_topology_contract_projection():
    fractions = pinch.project_vertex_fractions(
        {10: (-1.0, 0.0, 0.0), 11: (1.0, 0.0, 0.0),
         12: (6.0, 0.0, 0.0)},
        digit_root_mm=(0.0, 0.0, 0.0),
        digit_axis=(10.0, 0.0, 0.0), digit_length_mm=10.0)

    assert fractions == pytest.approx({10: -0.1, 11: 0.1, 12: 0.6})


def test_subject_fractions_are_derived_per_digit_from_rest_chains():
    subject = pinch.synthetic_control("positive", "Left")
    chains = {
        "Thumb": [{"head_palm": {"F": 0.0, "S": 0.0, "N": 0.0},
                   "tail_palm": {"F": 0.0, "S": 10.0, "N": 0.0},
                   "length_mm": 10.0}],
        "Index": [{"head_palm": {"F": 0.0, "S": 0.0, "N": 0.0},
                   "tail_palm": {"F": 0.0, "S": 10.0, "N": 0.0},
                   "length_mm": 10.0}],
    }

    measured = pinch.derive_vertex_fractions(subject, chains)

    assert measured[101] == pytest.approx(0.0)
    assert measured[102] == pytest.approx(0.1)
    assert measured[201] == pytest.approx(0.3)
    assert measured[202] == pytest.approx(0.4)
    assert set(measured) == set(subject["vertex_ids"])


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), -float("inf")],
)
def test_subject_fractions_refuse_non_finite_chain_coordinates(bad_value):
    subject = pinch.synthetic_control("positive", "Left")
    chains = {
        "Thumb": [{
            "head_palm": {"F": bad_value, "S": 0.0, "N": 0.0},
            "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
            "length_mm": 10.0,
        }],
        "Index": [{
            "head_palm": {"F": 0.0, "S": 0.0, "N": 0.0},
            "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
            "length_mm": 10.0,
        }],
    }

    with pytest.raises(ValueError, match="finite F, S and N"):
        pinch.derive_vertex_fractions(subject, chains)


def test_subject_fractions_refuse_non_finite_chain_lengths():
    subject = pinch.synthetic_control("positive", "Left")
    chains = {
        digit: [{
            "head_palm": {"F": 0.0, "S": 0.0, "N": 0.0},
            "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
            "length_mm": float("nan") if digit == "Thumb" else 10.0,
        }] for digit in ("Thumb", "Index")
    }

    with pytest.raises(ValueError, match="lengths must be finite and positive"):
        pinch.derive_vertex_fractions(subject, chains)


def test_subject_fractions_refuse_chain_length_sum_overflow():
    subject = pinch.synthetic_control("positive", "Left")
    chains = {
        digit: [
            {
                "head_palm": {"F": 0.0, "S": 0.0, "N": 0.0},
                "tail_palm": {"F": 5.0, "S": 0.0, "N": 0.0},
                "length_mm": 1.0e308,
            },
            {
                "head_palm": {"F": 5.0, "S": 0.0, "N": 0.0},
                "tail_palm": {"F": 10.0, "S": 0.0, "N": 0.0},
                "length_mm": 1.0e308,
            },
        ] for digit in ("Thumb", "Index")
    }

    with pytest.raises(ValueError, match="sum must be finite and positive"):
        pinch.derive_vertex_fractions(subject, chains)


@pytest.mark.parametrize(
    "positions,root,axis,length",
    [
        ({1: (float("inf"), 0.0, 0.0)}, (0.0, 0.0, 0.0),
         (1.0, 0.0, 0.0), 1.0),
        ({1: (0.0, 0.0, 0.0)}, (float("inf"), 0.0, 0.0),
         (1.0, 0.0, 0.0), 1.0),
        ({1: (0.0, 0.0, 0.0)}, (0.0, 0.0, 0.0),
         (float("inf"), 0.0, 0.0), 1.0),
        ({1: (0.0, 0.0, 0.0)}, (0.0, 0.0, 0.0),
         (1.0, 0.0, 0.0), float("inf")),
        ({1: (1.0e308, 0.0, 0.0)}, (-1.0e308, 0.0, 0.0),
         (1.0, 0.0, 0.0), 1.0),
    ],
)
def test_vertex_fraction_projection_refuses_non_finite_inputs_or_output(
        positions, root, axis, length):
    with pytest.raises(ValueError, match="finite"):
        pinch.project_vertex_fractions(
            positions, digit_root_mm=root, digit_axis=axis,
            digit_length_mm=length)


def test_refinement_measurements_use_distal_thumb_and_actual_regions():
    subject = pinch.synthetic_control("positive", "Left")
    subject["vertex_ids"].append(301)
    subject["vertex_region"][301] = "middle"
    subject["vertex_fraction"][301] = 0.5
    for frame in subject["frames"]:
        frame["positions_mm"][301] = (2.0, 0.0, 0.0)

    rows = pinch.measure_refinement_samples(subject)

    assert [row["frac"] for row in rows] == [0.0, 1.0]
    assert rows[0]["pad_gap_mm"] == pytest.approx(2.828427125)
    assert rows[0]["clearances_mm"]["middle"] == pytest.approx(2.0)
    assert rows[0]["collision_status"] == pinch.PASS
    assert rows[0]["collision_pair_keys"] == []


def test_refinement_does_not_chase_pair_churn_inside_attachment_seams():
    crossing = _crossing_sheets(0.10)
    positions = dict(crossing["positions_mm"])
    positions.update({
        104: (50.0, 50.0, 50.0),
        201: (100.0, 100.0, 100.0),
        202: (101.0, 100.0, 100.0),
        203: (100.0, 101.0, 100.0),
    })
    subject = {
        "faces": [*crossing["faces"], [201, 202, 203]],
        "vertex_region": {
            **crossing["vertex_region"], 104: "thumb_body",
            201: "index_pad", 202: "index_pad", 203: "index_pad",
        },
        "vertex_fraction": {
            **crossing["vertex_fraction"], 104: 0.8,
            201: 0.8, 202: 0.8, 203: 0.8,
        },
        "thumb_pad_vertices": [101, 102, 103],
        "index_pad_vertices": [201, 202, 203],
        "frames": [{"frac": 0.0, "positions_mm": positions}],
    }

    row = pinch.measure_refinement_samples(subject)[0]

    assert row["attachment_intersections"] == 1
    assert row["collision_pair_keys"] == []
    assert len(row["all_intersection_pair_keys"]) == 1


def test_refinement_makes_a_new_attachment_pair_outcome_bearing():
    def crossing(offset, z):
        return {
            offset + 1: (offset + 0.0, 0.0, 0.0),
            offset + 2: (offset + 20.0, 0.0, 0.0),
            offset + 3: (offset + 0.0, 20.0, 0.0),
            offset + 4: (offset + 4.0, 4.0, z),
            offset + 5: (offset + 8.0, 4.0, z + 20.0),
            offset + 6: (offset + 6.0, 10.0, z + 20.0),
        }

    faces = [
        [1, 2, 3], [4, 5, 6],
        [101, 102, 103], [104, 105, 106],
        [201, 202, 203], [301, 302, 303],
    ]
    regions = {
        **{vertex: "thumb_body" for vertex in (1, 2, 3, 101, 102, 103)},
        **{vertex: "palm" for vertex in (4, 5, 6, 104, 105, 106)},
        **{vertex: "thumb_pad" for vertex in (201, 202, 203)},
        **{vertex: "index_pad" for vertex in (301, 302, 303)},
    }
    fractions = {
        **{vertex: 0.10 for vertex in (1, 2, 3, 101, 102, 103)},
        **{vertex: 0.80 for vertex in (201, 202, 203, 301, 302, 303)},
    }
    pads = {
        201: (300.0, 0.0, 0.0), 202: (301.0, 0.0, 0.0),
        203: (300.0, 1.0, 0.0),
        301: (302.0, 0.0, 0.0), 302: (303.0, 0.0, 0.0),
        303: (302.0, 1.0, 0.0),
    }
    rest = {**crossing(0, -5.0), **crossing(100, 30.0), **pads}
    posed = {**crossing(0, 30.0), **crossing(100, -5.0), **pads}
    subject = {
        "faces": faces,
        "vertex_region": regions,
        "vertex_fraction": fractions,
        "thumb_pad_vertices": [201, 202, 203],
        "index_pad_vertices": [301, 302, 303],
        "frames": [
            {"frac": 0.0, "positions_mm": rest},
            {"frac": 1.0, "positions_mm": posed},
        ],
    }

    rows = pinch.measure_refinement_samples(subject)

    assert rows[0]["collision_status"] == pinch.PASS
    assert rows[0]["collision_pair_keys"] == []
    assert rows[1]["attachment_intersections"] == 1
    assert rows[1]["collision_status"] == pinch.STOP
    assert len(rows[1]["introduced_attachment_pair_keys"]) == 1
    assert rows[1]["collision_pair_keys"] == rows[1][
        "introduced_attachment_pair_keys"]


def test_pad_orientation_uses_evaluated_surface_faces_not_bone_roll():
    subject = pinch.synthetic_control("positive", "Left")
    subject["faces"] = [[101, 102, 103], [201, 203, 202]]
    for frame in subject["frames"]:
        frame["positions_mm"].update({
            201: (4.0, 0.0, 0.0),
            202: (4.0, 1.0, 0.0),
            203: (4.0, 0.0, 1.0),
        })

    reading = pinch.pad_orientation_diagnostic(subject, frame_index=-1)

    assert reading["status"] == pinch.PASS
    assert reading["thumb_pad_face_count"] == 1
    assert reading["index_pad_face_count"] == 1
    assert reading["opposing_surface_normals_deg"] == pytest.approx(180.0)
    assert reading["gate_threshold"] is None


def test_observed_trajectory_facts_match_o4_contract_math():
    points = [(0.0, 10.0, 0.0), (1.0, 5.0, 3.0), (2.0, 0.0, 2.0)]
    target = (3.0, -5.0, 2.0)
    palm_frame = {
        "F": [1.0, 0.0, 0.0], "S": [0.0, 1.0, 0.0],
        "N": [0.0, 0.0, 1.0],
        "knuckle_centroid": [0.0, 0.0, 0.0],
        "palm_length_mm": 120.0,
    }
    motion = {
        "kind": "path", "side": "Left", "pivot_palm_mm": [0.0, 0.0, 0.0],
        "start_pose": "neutral", "end_pose": "opposition",
        "knots": [{"t": index / 2.0,
                   "translation": [point[i] - points[0][i]
                                   for i in range(3)]}
                  for index, point in enumerate(points)],
    }
    reference = o4traj.sample_opposition_trajectory(
        {"vertices": [{"co": points[0], "weight": 0.5}],
         "weight_floor": 0.5, "bone": "LeftThumbDistal",
         "space": "palm_mm", "unit": "mm"},
        palm_frame, motion,
        {"point": target, "surface": [target],
         "space": "palm_mm", "unit": "mm"},
        samples=3, provenance={"candidate": "a" * 64})
    subject = {
        "side": "Left", "candidate_sha256": "a" * 64,
        "evidence_digest": "b" * 64,
        "thumb_pad_vertices": [1], "index_pad_vertices": [2],
        "frames": [{
            "frac": index / 2.0,
            "positions_mm": {1: point, 2: target},
            "controls": ({"index_distal_tail_palm_mm": {
                "F": target[0], "S": target[1], "N": target[2]}}
                         if index == 2 else {}),
        } for index, point in enumerate(points)],
    }

    observed = pinch.observed_opposition_facts(
        subject, palm_frame, palm_length_mm=120.0)

    for key in ("across_palm_progress_mm", "volar_excursion_mm",
                "target_progress_mm", "path_length_mm",
                "endpoint_surface_gap_mm"):
        assert observed[key] == pytest.approx(reference[key])
    for key in ("max_step_mm", "median_step_mm", "step_ratio",
                "chord_mm", "straightness"):
        assert observed["continuity"][key] == pytest.approx(
            reference["continuity"][key])
    assert observed["handedness"]["measured_side"] == reference[
        "handedness"]["measured_side"] == "Left"
    assert observed["candidate"] == "a" * 64
    assert observed["evidence_digest"] == "b" * 64


def test_observed_trajectory_refuses_nonuniform_continuity_samples():
    subject = {
        "side": "Left", "candidate_sha256": "a" * 64,
        "evidence_digest": "b" * 64,
        "thumb_pad_vertices": [1], "index_pad_vertices": [2],
        "frames": [{
            "frac": fraction,
            "positions_mm": {1: point, 2: (2.0, -2.0, 1.0)},
            "controls": ({"index_distal_tail_palm_mm": {
                "F": 2.0, "S": -2.0, "N": 1.0}}
                         if fraction == 1.0 else {}),
        } for fraction, point in (
            (0.0, (0.0, 2.0, 0.0)),
            (0.25, (0.5, 1.0, 0.5)),
            (1.0, (1.0, 0.0, 1.0)),
        )],
    }
    frame = {
        "F": [1.0, 0.0, 0.0], "S": [0.0, 1.0, 0.0],
        "N": [0.0, 0.0, 1.0],
        "knuckle_centroid": [0.0, 0.0, 0.0],
        "palm_length_mm": 100.0,
    }

    observed = pinch.observed_opposition_facts(subject, frame)

    assert any("uniform" in reason for reason in observed["stop_reasons"])
    assert observed["pose"]["sample_fractions"] == [0.0, 0.25, 1.0]


def test_empty_surface_topology_stops_instead_of_proving_no_collision():
    subject = pinch.synthetic_control("positive", "Left")
    subject["faces"] = []

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert "faces" in result["stop_reasons"][0]


@pytest.mark.parametrize("field", ["opposition_facts", "opposition_thresholds"])
def test_missing_opposition_evidence_stops_without_raising(field):
    subject = pinch.synthetic_control("positive", "Left")
    del subject[field]

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert field in " ".join(result["stop_reasons"])


def test_opposition_candidate_must_match_the_evaluated_skin_candidate():
    subject = pinch.synthetic_control("positive", "Left")
    subject["opposition_facts"]["candidate"] = "f" * 64

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert "opposition_facts.candidate" in " ".join(result["stop_reasons"])


def test_frame_fractions_must_be_sorted_unique_and_start_at_rest():
    subject = pinch.synthetic_control("positive", "Left")
    subject["frames"] = list(reversed(subject["frames"]))

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert "fractions" in " ".join(result["stop_reasons"])


def test_minimum_and_endpoint_pad_gaps_are_not_conflated():
    subject = pinch.synthetic_control("positive", "Left")

    def frame(frac, x):
        positions = copy.deepcopy(subject["frames"][0]["positions_mm"])
        for vertex in subject["index_pad_vertices"]:
            point = positions[vertex]
            positions[vertex] = (x, point[1], point[2])
        return {"frac": frac, "positions_mm": positions}

    subject["frames"] = [frame(0.0, 10.0), frame(0.5, 2.0),
                         frame(1.0, 4.0)]

    result = pinch.evaluate_side(subject)

    assert result["min_pad_vertex_gap_mm"] == pytest.approx(2.828427125)
    assert result["endpoint_pad_vertex_gap_mm"] == pytest.approx(
        4.472135955)
    assert [row["frac"] for row in result["pad_gap_trajectory"]] == [
        0.0, 0.5, 1.0]


def test_shared_vertex_topology_is_a_seam_not_a_crossing():
    result = pinch.analyse_collisions(
        faces=[[1, 2, 3], [1, 2, 4]],
        positions_mm={1: (0.0, 0.0, 0.0), 2: (20.0, 0.0, 0.0),
                      3: (0.0, 20.0, 0.0), 4: (0.0, 0.0, 20.0)},
        vertex_region={1: "thumb_body", 2: "thumb_body",
                       3: "thumb_body", 4: "index_nonpad"},
        vertex_fraction={1: 0.6, 2: 0.6, 3: 0.6, 4: 0.6})

    assert result["status"] == pinch.PASS
    assert result["intersections"] == []


def test_o4_endpoint_gap_must_match_the_evaluated_pad_measurement():
    subject = pinch.synthetic_control("positive", "Left")
    subject["opposition_facts"]["endpoint_surface_gap_mm"] = 99.0

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert "endpoint_surface_gap_mm" in " ".join(result["stop_reasons"])


def test_this_evidence_cannot_enable_the_o4_gate():
    subject = pinch.synthetic_control("positive", "Left")
    subject["opposition_thresholds"]["gate_eligible"] = True

    result = pinch.evaluate_side(subject)

    assert result["status"] == pinch.STOP
    assert result["gate_eligible"] is False
    assert "gate_eligible" in " ".join(result["stop_reasons"])
