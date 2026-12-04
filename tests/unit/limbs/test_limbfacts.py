"""`limbfacts`: what it reduces, what it leaves absent, and what it must
not move under.

Three kinds of fixture, each labelled: MEASURED censuses of analytic
tubes, RECORDED tables of the figures `01-first-failure.md` and the
replay-r1 posed census wrote for candidate e98e90a6, and SYNTHETIC
runtime dumps. A recorded figure is the document's, not a measurement
made here; the tests check that the reducer returns the document's own
worst numbers and nothing else.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from factory.limbs import gates as limb_gates
from factory.limbs import limbfacts as LF
from factory.limbs import runtime, sections
from factory.motion.gates import FAIL, PASS, UNMEASURED
from limb_census_docs import (SEGMENTS, SIDES, census_report, recorded_replay,
                              recorded_report, replay_report, scaled,
                              segment_frame)
from limb_meshes import cylinder, ellipse_tube, rotation_90_x, rotation_90_z, transform, tube

STATIONS = (0.2, 0.4, 0.5, 0.6, 0.8)


# --------------------------------------------------------------------------
# MEASURED fixtures: analytic tubes
# --------------------------------------------------------------------------

def _tubes(profile_by_segment=None):
    """`{side: {segment: (V, F)}}` of ellipse tubes, one per segment."""
    out = {}
    for side in SIDES:
        out[side] = {}
        for seg in SEGMENTS:
            prof = (profile_by_segment or {}).get(seg)
            if prof is None:
                out[side][seg] = ellipse_tube(40.0, 20.0, 200.0)
            else:
                out[side][seg] = tube(prof, 200.0)
    return out


def _censuses(meshes, R=None, t=None):
    cz = {}
    for side, segs in meshes.items():
        cz[side] = {}
        for seg, (V, F) in segs.items():
            fr = segment_frame(seg, side)
            if R is not None:
                V = transform(V, R, t)
                fr = fr.transformed(R, t)
            cz[side][seg] = sections.census(V, F, fr, STATIONS, "mm")
    return cz


def clean_dump():
    rng = np.random.default_rng(3)
    pts = (rng.random((12, 3)) * 100.0).tolist()
    return {"schema": runtime.SCHEMA, "units": "mm", "tolerance": 1.0,
            "candidate": {"sha256": "c" * 64},
            "export": {"sha256": "e" * 64, "candidate_sha256": "c" * 64},
            "runtime": {"loaded_export_sha256": "e" * 64},
            "drivers": [],
            "poses": [
                {"sweep": "rest", "vertex_ids": list(range(12)),
                 "positions_runtime": copy.deepcopy(pts), "positions_control": copy.deepcopy(pts),
                 "blendshape_weights": {}, "helpers": [
                     {"name": "twist", "rotation_deg_vs_rest": 0.0, "source_rotation_deg": 0.0}],
                 "active_mechanisms": []},
                {"sweep": "elbow_90", "vertex_ids": list(range(12)),
                 "positions_runtime": copy.deepcopy(pts), "positions_control": copy.deepcopy(pts),
                 "blendshape_weights": {}, "helpers": [
                     {"name": "twist", "rotation_deg_vs_rest": 30.0, "source_rotation_deg": 60.0}],
                 "active_mechanisms": []}]}


def identity_inputs():
    """Rest == source, every pose == rest, a driven helper: the fixture
    in which nothing changed anywhere."""
    meshes = _tubes()
    cz = _censuses(meshes)
    rest = census_report(cz, stations=STATIONS)
    source = census_report(_censuses(meshes), stations=STATIONS)
    replay = replay_report(cz, {"arm.elbow_90": _censuses(meshes),
                                "arm.supination": _censuses(meshes)})
    return rest, source, replay, clean_dump()


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


# --------------------------------------------------------------------------
# 1. identity -> every ratio 1.0, every fact present, every gate PASS
# --------------------------------------------------------------------------

def test_identity_reads_one_everywhere_and_every_limb_gate_passes():
    rest, source, replay, dump = identity_inputs()
    facts = LF.facts_from_reports(rest, source, replay, dump)
    limbs = facts["limbs"]
    for seg in SEGMENTS:
        assert limbs[seg]["rest_area_ratio_vs_source_min"] == pytest.approx(1.0, abs=1e-12)
        assert limbs[seg]["rest_depth_ratio_vs_source_min"] == pytest.approx(1.0, abs=1e-12)
        assert limbs[seg]["rest_valid_station_fraction"] == 1.0
        assert limbs[seg]["posed_area_ratio_vs_rest_min"] == pytest.approx(1.0, abs=1e-12)
        assert limbs[seg]["posed_invalid_station_fraction_max"] == 0.0
    assert limbs[LF.ELBOW_FACT] == pytest.approx(1.0, abs=1e-12)
    assert limbs[LF.VALID_FACT] == 1.0
    assert limbs[LF.HELPER_FACT] is True
    assert limbs[LF.DISAGREEMENT_FACT] == 0.0
    assert limbs[LF.TOLERANCE_FACT] == 1.0
    # sides are carried separately, both of them
    for side in SIDES:
        for seg in SEGMENTS:
            assert limbs["sides"][side][seg]["posed_area_ratio_vs_rest_min"] == pytest.approx(1.0)
        assert limbs["sides"][side][LF.ELBOW_FACT] == pytest.approx(1.0)
    assert facts["provenance"]["limbs"]["absent"] == {}
    verdicts = {row["gate"]: row["status"] for row in limb_gates.evaluate(facts)}
    assert set(verdicts) == set(limb_gates.REGISTERED_GATE_NAMES)
    assert all(status == PASS for status in verdicts.values()), verdicts


def test_provenance_names_where_each_worst_figure_came_from():
    """A pinch at one station on one side: the combined fact is that
    side's, at that station, in that pose, and the record says so."""
    meshes = _tubes()
    cz = _censuses(meshes)
    pinched = _tubes({"forearm": lambda z: (40.0, 10.0) if abs(z - 100.0) < 1e-9 else (40.0, 20.0)})
    posed = _censuses(meshes)
    posed["Right"]["forearm"] = _censuses(pinched)["Right"]["forearm"]
    replay = replay_report(cz, {"arm.supination": posed})
    facts = LF.facts_from_reports(census_report(cz, stations=STATIONS), None, replay, None)
    limbs, prov = facts["limbs"], facts["provenance"]["limbs"]
    assert limbs["sides"]["Left"]["forearm"]["posed_area_ratio_vs_rest_min"] == pytest.approx(1.0)
    right = limbs["sides"]["Right"]["forearm"]["posed_area_ratio_vs_rest_min"]
    assert right == pytest.approx(0.5, rel=1e-6)
    assert limbs["forearm"]["posed_area_ratio_vs_rest_min"] == right
    assert prov["combined_from"]["forearm.posed_area_ratio_vs_rest_min"] == "Right"
    where = prov["detail"]["posed"]["Right.forearm.posed_area_ratio_vs_rest_min"]
    assert where["at_pose"] == "arm.supination" and where["at_station"] == 0.5
    # no elbow pose in this replay: the elbow fact is absent, and says why
    assert LF.ELBOW_FACT not in limbs
    assert "elbow" in prov["absent"][f"sides.Left.{LF.ELBOW_FACT}"]


# --------------------------------------------------------------------------
# 2. rigid-transform invariance
# --------------------------------------------------------------------------

@pytest.mark.parametrize("R", [rotation_90_z(), rotation_90_x(),
                               rotation_90_x() @ rotation_90_z()])
def test_a_census_of_a_rotated_copy_gives_identical_facts(R):
    """Rotate every mesh and every frame by an exact 90-degree rotation
    plus a translation; the facts are bit-for-bit the same to 1e-9. A
    reducer that moved under this would be reading the world."""
    t = np.array([123.0, -45.0, 67.0])
    meshes = _tubes()
    pinched = _tubes({"hand": lambda z: (40.0, 14.0) if abs(z - 100.0) < 1e-9 else (40.0, 20.0),
                      # bunched at the forearm's FIRST station (0.2 of 200)
                      "forearm": lambda z: (50.0, 26.0) if abs(z - 40.0) < 1e-9 else (40.0, 20.0)})
    source = _tubes({"hand": lambda z: (42.0, 21.0)})

    def build(R_, t_):
        cz = _censuses(meshes, R_, t_)
        posed = _censuses(pinched, R_, t_)
        return LF.facts_from_reports(
            census_report(cz, stations=STATIONS),
            census_report(_censuses(source, R_, t_), stations=STATIONS),
            replay_report(cz, {"arm.elbow_90": posed, "hand.fist": posed}), None)

    base = _flat(build(None, None)["limbs"])
    moved = _flat(build(R, t)["limbs"])
    assert set(base) == set(moved)
    for key in base:
        if isinstance(base[key], float):
            assert moved[key] == pytest.approx(base[key], abs=1e-9), key
        else:
            assert moved[key] == base[key], key
    # and the fixture is not trivial: the pinch and the source differ from 1
    assert base["hand.posed_area_ratio_vs_rest_min"] < 0.8
    assert base["hand.rest_area_ratio_vs_source_min"] < 0.98
    assert base[LF.ELBOW_FACT] > 1.2


# --------------------------------------------------------------------------
# 3. RECORDED e98e90a6 figures
# --------------------------------------------------------------------------

#: eleven stations, as the replay-r1 censuses were cut
ST11 = tuple((k + 1) / 12 for k in range(11))
#: a base ring: (area, depth); the recorded figures are ratios against it
BASE = [(1000.0, 30.0)] * 11
INV = None

#: `01-first-failure.md` section 1, rest vs the body source (area / depth),
#: and section 2, palm vs the hand source (stations 0.25-0.67; the source
#: palm census carries nothing comparable elsewhere). The upper arm was
#: recorded "every area and depth ratio 0.99-1.01" at 0.33-0.92, and
#: the rest census cut its 0.08-0.25 stations INVALID (candidate side).
REST_RATIOS = {
    "Left": {
        "upper_arm": ([INV, INV, INV, 1.00, 0.99, 1.01, 1.00, 1.00, 0.99, 1.00, 1.01],
                      [INV, INV, INV, 1.00, 1.00, 0.99, 1.01, 1.00, 1.00, 0.99, 1.00]),
        "forearm": ([0.95, 1.00, 1.02, 0.98, 1.00, 1.01, 0.98, 1.07, 0.99, 0.94, 0.77],
                    [0.98, 1.01, 1.01, 0.98, 0.99, 1.01, 1.00, 1.03, 1.00, 0.92, 0.77]),
        "hand": ([INV, INV, 0.92, 0.92, 0.93, 0.93, 0.94, 0.94, INV, INV, INV],
                 [INV, INV, 0.94, 0.96, 0.97, 0.98, 0.97, 0.97, INV, INV, INV]),
    },
    "Right": {
        "upper_arm": ([INV, INV, 1.00, 1.00, 1.01, 1.00, 0.99, 1.00, 1.00, 1.01, 0.99],
                      [INV, INV, 1.00, 0.99, 1.00, 1.00, 1.00, 1.01, 0.99, 1.00, 1.00]),
        "forearm": ([0.95, 1.00, 1.02, 0.96, 1.00, 1.01, 0.99, 1.06, 0.99, 0.92, 0.77],
                    [0.97, 1.01, 1.02, 0.99, 1.00, 1.00, 0.99, 1.03, 1.00, 0.94, 0.86]),
        "hand": ([INV, INV, 0.92, 0.93, 0.93, 0.95, 0.95, INV, INV, INV, INV],
                 [INV, INV, 0.96, 0.96, 0.98, 0.98, 0.97, INV, INV, INV, INV]),
    },
}
#: the candidate's own rest validity (replay-r1 census-e98e90a6-rest):
#: Left upper_arm 8/11, Right 9/11, forearm 11/11, Left hand 9/11, Right 7/11
REST_INVALID = {"Left": {"upper_arm": (0, 1, 2), "forearm": (), "hand": (9, 10)},
                "Right": {"upper_arm": (0, 1), "forearm": (), "hand": (7, 8, 9, 10)}}

#: posed / rest AREA per station, replay-r1 posed-census-e98e90a6 (the
#: figures `01-first-failure.md` quotes; None is a station the posed
#: census marked INVALID)
POSED_AREA = {
    "arm.elbow_90": {
        "Left": {"upper_arm": [INV, INV, INV, 0.97, 0.99, 1.0, 1.0, 1.0, INV, INV, 1.29],
                 "forearm": [1.48, INV, INV, INV, 1.0, 1.0, 0.99, 0.97, 0.93, 0.85, INV],
                 "hand": [INV] * 11},
        "Right": {"upper_arm": [INV, INV, INV, 0.98, 1.0, 1.0, 1.0, 1.0, INV, INV, 1.33],
                  "forearm": [1.49, INV, INV, INV, 1.0, 1.0, 0.98, 0.97, 0.92, INV, INV],
                  "hand": [INV] * 11}},
    "arm.supination": {
        "Left": {"upper_arm": [INV, INV, INV, 0.97, 0.99, 1.0, 1.0, 1.0, 0.99, 0.84, 0.40],
                 "forearm": [0.38, 0.73, 0.96, 1.0, 1.0, 1.0, 0.99, 0.98, 0.95, 0.90, 0.86],
                 "hand": [0.84, 0.84, 0.87, 0.90, 0.91, 0.92, 0.93, 0.95, 0.97, INV, INV]},
        "Right": {"upper_arm": [INV, INV, INV, 0.98, 1.0, 1.0, 1.0, 1.0, 0.99, 0.86, 0.41],
                  "forearm": [0.40, 0.72, 0.91, 0.99, 1.0, 1.0, 0.99, 0.98, 0.96, 0.91, 0.86],
                  "hand": [0.86, 0.85, 0.90, 0.91, 0.91, 0.91, 0.92, INV, INV, INV, INV]}},
    "arm.forward": {
        "Left": {"upper_arm": [INV, INV, INV, 0.98, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.97],
                 "forearm": [0.95, 0.99, 1.0, 1.0, 1.0, 1.0, 0.99, 0.97, 0.93, 0.85, 0.79],
                 "hand": [0.71, 0.74, 0.79, 0.84, 0.88, 0.91, 0.93, 0.96, 0.98, INV, INV]},
        "Right": {"upper_arm": [INV, INV, INV, 0.98, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.96],
                  "forearm": [0.96, 0.99, 1.0, 1.0, 1.0, 1.0, 0.98, 0.97, 0.92, 0.84, 0.78],
                  "hand": [0.71, 0.72, 0.78, 0.83, 0.85, 0.86, 0.89, INV, INV, INV, INV]}},
    "arm.overhead": {
        "Left": {"upper_arm": [INV, INV, INV, 0.91, INV, INV, INV, 1.0, 1.0, 1.0, 0.97],
                 "forearm": [0.95, 0.99, 1.0, 1.0, 1.0, 1.0, 0.99, 0.97, 0.93, 0.85, 0.79],
                 "hand": [0.71, 0.74, 0.79, 0.84, 0.88, 0.91, 0.93, 0.96, 0.98, INV, INV]},
        "Right": {"upper_arm": [INV, INV, INV, 0.92, INV, INV, 1.0, 1.0, 1.0, 1.0, 0.96],
                  "forearm": [0.96, 0.99, 1.0, 1.0, 1.0, 1.0, 0.98, 0.97, 0.92, 0.84, 0.78],
                  "hand": [0.71, 0.72, 0.78, 0.83, 0.85, 0.86, 0.89, INV, INV, INV, INV]}},
    "hand.fist": {
        "Left": {"upper_arm": [INV, INV, INV, 0.97, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0, 0.97],
                 "forearm": [0.95, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.97, 0.90, 0.85],
                 "hand": [0.78, 0.78, 0.75, 0.75, 0.74, 0.73, 0.77, 0.85, 1.93, INV, INV]},
        "Right": {"upper_arm": [INV, INV, INV, 0.98, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.96],
                  "forearm": [0.96, 0.99, 1.0, 1.0, 1.0, 1.0, 0.98, 0.97, 0.94, 0.88, 0.83],
                  "hand": [0.78, 0.76, 0.75, 0.75, 0.74, 0.73, 0.75, INV, INV, INV, INV]}},
    # wrist extension: the palm rings self-intersect; the document records
    # the region INVALID, so here the census marks it so
    "wrist.extend": {
        "Left": {"upper_arm": [INV, INV, INV, 0.97, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0, 0.97],
                 "forearm": [0.95, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 0.88, 0.76, 0.65],
                 "hand": [INV, INV, INV, INV, INV, INV, 0.86, 0.93, 0.96, INV, INV]},
        "Right": {"upper_arm": [INV, INV, INV, 0.98, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.96],
                  "forearm": [0.96, 0.99, 1.0, 1.0, 1.0, 1.0, 1.0, 0.99, 0.87, 0.77, 0.63],
                  "hand": [INV, INV, INV, INV, INV, 0.82, 0.81, INV, INV, INV, INV]}},
}


def recorded_rest_and_source():
    """The candidate's rest census (its own validity) and a source census
    such that candidate / source is the recorded ratio at each station
    both carry; the source is INVALID where the document recorded no
    comparison."""
    rest_table, source_table = {}, {}
    for side, segs in REST_RATIOS.items():
        rest_table[side], source_table[side] = {}, {}
        for seg, (area_r, depth_r) in segs.items():
            rest_rows = [None if i in REST_INVALID[side][seg] else BASE[i] for i in range(11)]
            src_rows = []
            for i in range(11):
                if rest_rows[i] is None or area_r[i] is None:
                    src_rows.append(None)
                    continue
                # candidate = BASE, so source = BASE / ratio
                src_rows.append((BASE[i][0] / area_r[i], BASE[i][1] / depth_r[i]))
            rest_table[side][seg] = rest_rows
            source_table[side][seg] = src_rows
    return recorded_report(rest_table, ST11), recorded_report(source_table, ST11)


def recorded_posed(labels=None):
    rest_table = {side: {seg: list(BASE) for seg in SEGMENTS} for side in SIDES}
    poses = {}
    for label, sides in POSED_AREA.items():
        if labels is not None and label not in labels:
            continue
        poses[label] = {side: {seg: scaled(BASE, ratios) for seg, ratios in segs.items()}
                        for side, segs in sides.items()}
    return recorded_replay(rest_table, poses, ST11)


def test_the_recorded_e98e90a6_figures_reduce_to_the_documents_own_worst_numbers():
    rest, source = recorded_rest_and_source()
    facts = LF.facts_from_reports(rest, source, recorded_posed(), None)
    limbs = facts["limbs"]
    # rest, against the sources
    assert limbs["forearm"]["rest_depth_ratio_vs_source_min"] == pytest.approx(0.77)
    assert limbs["sides"]["Right"]["forearm"]["rest_depth_ratio_vs_source_min"] == pytest.approx(0.86)
    assert limbs["hand"]["rest_area_ratio_vs_source_min"] == pytest.approx(0.92)
    assert limbs["upper_arm"]["rest_area_ratio_vs_source_min"] >= 0.99
    assert limbs["upper_arm"]["rest_depth_ratio_vs_source_min"] >= 0.99
    assert limbs[LF.VALID_FACT] == pytest.approx(7 / 11)
    assert facts["provenance"]["limbs"]["combined_from"][LF.VALID_FACT] == "Right.hand"
    # posed, against rest
    assert limbs["forearm"]["posed_area_ratio_vs_rest_min"] == pytest.approx(0.38)
    assert limbs["sides"]["Right"]["forearm"]["posed_area_ratio_vs_rest_min"] == pytest.approx(0.40)
    assert limbs["hand"]["posed_area_ratio_vs_rest_min"] == pytest.approx(0.71)
    assert limbs[LF.ELBOW_FACT] == pytest.approx(1.49)
    assert limbs["sides"]["Left"][LF.ELBOW_FACT] == pytest.approx(1.48)
    where = facts["provenance"]["limbs"]["detail"]["posed"]
    assert where["Left.forearm.posed_area_ratio_vs_rest_min"]["at_pose"] == "arm.supination"
    assert where["Right.elbow_crease_area_ratio_max"]["segment"] == "forearm"
    assert where["Right.elbow_crease_area_ratio_max"]["at_station"] == pytest.approx(ST11[0])
    # the self-intersecting wrist-extension palm stations are INVALID and
    # so contribute to the invalid fraction, never to a minimum
    assert limbs["sides"]["Left"]["hand"]["posed_invalid_station_fraction_max"] == pytest.approx(11 / 11)
    assert where["Left.hand.posed_invalid_station_fraction_max"]["at_pose"] == "arm.elbow_90"


def test_the_recorded_figures_fail_only_the_named_defects():
    """Forearm posed, palm posed, elbow bunching, forearm rest depth and
    palm rest area go red; the upper arm reads 0.99-1.01 against its
    source and NO gate names it. Gary: an overall rejection does not
    make every metric red."""
    rest, source = recorded_rest_and_source()
    facts = LF.facts_from_reports(rest, source, recorded_posed(), None)
    verdicts = {row["gate"]: row for row in limb_gates.evaluate(facts)}
    red = sorted(name for name, row in verdicts.items() if row["status"] == FAIL)
    assert red == ["limb_elbow_crease_bunching", "limb_forearm_posed_area",
                   "limb_forearm_rest_depth", "limb_palm_posed_area",
                   "limb_palm_rest_area", "limb_section_valid"]
    assert verdicts["limb_forearm_posed_area"]["measured"] == pytest.approx(0.38)
    assert verdicts["limb_palm_posed_area"]["measured"] == pytest.approx(0.71)
    assert verdicts["limb_elbow_crease_bunching"]["measured"] == pytest.approx(1.49)
    # the runtime was never read for this candidate: UNMEASURED, not PASS
    assert verdicts["limb_helper_driven"]["status"] == UNMEASURED
    assert verdicts["limb_runtime_matches_control"]["status"] == UNMEASURED
    # the upper arm is green and ungated
    assert facts["limbs"]["upper_arm"]["rest_area_ratio_vs_source_min"] >= 0.99
    assert not any("upper_arm" in key for g in limb_gates.GATES for key in g.needs)


def test_the_neutral_only_replay_reads_the_documents_neutral_figures():
    """The two poses that equal the runtime's neutral: forearm 0.78 at
    0.92 (Right), palm 0.71 at 0.08; no elbow pose, so no elbow fact."""
    rest, source = recorded_rest_and_source()
    facts = LF.facts_from_reports(rest, source, recorded_posed(("arm.forward", "arm.overhead")), None)
    limbs = facts["limbs"]
    assert limbs["forearm"]["posed_area_ratio_vs_rest_min"] == pytest.approx(0.78)
    assert limbs["hand"]["posed_area_ratio_vs_rest_min"] == pytest.approx(0.71)
    assert LF.ELBOW_FACT not in limbs
    assert "elbow" in facts["provenance"]["limbs"]["absent"][f"sides.Left.{LF.ELBOW_FACT}"]


# --------------------------------------------------------------------------
# 4. absence: missing, INVALID, one-sided, mismatched
# --------------------------------------------------------------------------

def test_missing_runtime_reading_leaves_the_runtime_facts_absent():
    rest, source, replay, _ = identity_inputs()
    facts = LF.facts_from_reports(rest, source, replay, None)
    limbs, absent = facts["limbs"], facts["provenance"]["limbs"]["absent"]
    for key in (LF.HELPER_FACT, LF.DISAGREEMENT_FACT, LF.TOLERANCE_FACT):
        assert key not in limbs
        assert "no runtime reading" in absent[key]
    verdicts = {row["gate"]: row for row in limb_gates.evaluate(facts)}
    assert verdicts["limb_helper_driven"]["status"] == UNMEASURED
    assert verdicts["limb_runtime_matches_control"]["status"] == UNMEASURED
    assert verdicts["limb_helper_driven"]["missing"] == [f"limbs.{LF.HELPER_FACT}"]


@pytest.mark.parametrize("break_", [
    lambda d: d["export"].__setitem__("candidate_sha256", "d" * 64),   # EXPORT_MISMATCH
    lambda d: d.__setitem__("poses", []),                               # NO_POSES
    lambda d: d["poses"][0]["positions_runtime"][2].__setitem__(0, 999.0),  # disagreement, no mechanism
], ids=["export_mismatch", "no_poses", "unexplained_disagreement"])
def test_an_invalid_runtime_reading_leaves_the_runtime_facts_absent_never_a_number(break_):
    rest, source, replay, dump = identity_inputs()
    break_(dump)
    assert runtime.verify(dump).status == runtime.INVALID
    facts = LF.facts_from_reports(rest, source, replay, dump)
    limbs, absent = facts["limbs"], facts["provenance"]["limbs"]["absent"]
    for key in (LF.HELPER_FACT, LF.DISAGREEMENT_FACT, LF.TOLERANCE_FACT):
        assert key not in limbs, key
        assert "INVALID" in absent[key]
    for row in limb_gates.evaluate(facts):
        if row["gate"] in ("limb_helper_driven", "limb_runtime_matches_control"):
            assert row["status"] == UNMEASURED


def test_an_undriven_helper_is_a_measured_false_and_the_gate_fails():
    rest, source, replay, dump = identity_inputs()
    dump["poses"][1]["helpers"][0]["rotation_deg_vs_rest"] = 0.2
    facts = LF.facts_from_reports(rest, source, replay, dump)
    assert facts["limbs"][LF.HELPER_FACT] is False
    # the reading is INVALID, so the runtime figure is still not filed
    assert LF.DISAGREEMENT_FACT not in facts["limbs"]
    verdicts = {row["gate"]: row["status"] for row in limb_gates.evaluate(facts)}
    assert verdicts["limb_helper_driven"] == FAIL
    assert verdicts["limb_runtime_matches_control"] == UNMEASURED


def test_a_reading_that_exercised_no_helper_never_reads_driven():
    rest, source, replay, dump = identity_inputs()
    for pose in dump["poses"]:
        for h in pose["helpers"]:
            h.update({"rotation_deg_vs_rest": 0.0, "source_rotation_deg": 0.0})
    facts = LF.facts_from_reports(rest, source, replay, dump)
    assert LF.HELPER_FACT not in facts["limbs"]
    assert "never exercised" in facts["provenance"]["limbs"]["absent"][LF.HELPER_FACT]
    # the disagreement figure is still a measurement of a PASS reading
    assert facts["limbs"][LF.DISAGREEMENT_FACT] == 0.0


def test_a_runtime_that_differs_by_mechanism_is_filed_and_fails_by_name():
    rest, source, replay, dump = identity_inputs()
    dump["poses"][1]["positions_runtime"][4][1] += 5.0       # helper is on at elbow_90
    facts = LF.facts_from_reports(rest, source, replay, dump)
    assert facts["limbs"][LF.DISAGREEMENT_FACT] == pytest.approx(5.0)
    verdicts = {row["gate"]: row for row in limb_gates.evaluate(facts)}
    assert verdicts["limb_runtime_matches_control"]["status"] == FAIL
    explained = facts["provenance"]["limbs"]["detail"]["runtime"]["disagreement"]["explained_by_mechanism"]
    assert explained and "helper:twist" in explained[0]["detail"]["active_mechanisms"]


def test_a_runtime_surface_comparison_files_the_figure_but_no_tolerance_and_no_helper():
    rest, source, replay, _ = identity_inputs()
    comparison = {"schema": LF.COMPARISON_SCHEMA, "fit_mm": 0.01,
                  "frames": {"Body": {"status": "FOUND", "frame": {"bake": "bake_scaled"}}},
                  "worst_runtime_vs_control_mm": 0.3}
    facts = LF.facts_from_reports(rest, source, replay, comparison)
    assert facts["limbs"][LF.DISAGREEMENT_FACT] == 0.3
    assert LF.TOLERANCE_FACT not in facts["limbs"]
    assert LF.HELPER_FACT not in facts["limbs"]
    verdicts = {row["gate"]: row["status"] for row in limb_gates.evaluate(facts)}
    assert verdicts["limb_runtime_matches_control"] == UNMEASURED
    comparison["frames"]["Body"]["status"] = "UNMEASURED"
    facts = LF.facts_from_reports(rest, source, replay, comparison)
    assert LF.DISAGREEMENT_FACT not in facts["limbs"]


def test_a_unit_other_than_mm_leaves_the_mm_fact_absent():
    rest, source, replay, dump = identity_inputs()
    dump["units"] = "m"
    facts = LF.facts_from_reports(rest, source, replay, dump)
    assert LF.DISAGREEMENT_FACT not in facts["limbs"]
    assert "'m'" in facts["provenance"]["limbs"]["absent"][LF.DISAGREEMENT_FACT]


def test_missing_source_and_missing_replay_leave_their_facts_absent():
    rest, _, _, _ = identity_inputs()
    facts = LF.facts_from_reports(rest, None, None, None)
    limbs, absent = facts["limbs"], facts["provenance"]["limbs"]["absent"]
    for seg in SEGMENTS:
        assert set(limbs[seg]) == {"rest_valid_station_fraction"}
        assert "no source census" in absent[f"sides.Left.{seg}.rest_area_ratio_vs_source_min"]
        assert "no posed replay" in absent[f"{seg}.posed_area_ratio_vs_rest_min"]
    assert "no posed replay" in absent[LF.ELBOW_FACT]
    assert limbs[LF.VALID_FACT] == 1.0
    for row in limb_gates.evaluate(facts):
        assert row["status"] == (PASS if row["gate"] == "limb_section_valid" else UNMEASURED), row


def test_one_missing_side_leaves_the_combined_fact_absent():
    rest, source, replay, _ = identity_inputs()
    del replay["poses"]["arm.supination"]["sides"]["Right"]
    del replay["poses"]["arm.elbow_90"]["sides"]["Right"]
    del rest["censuses"]["Right"]["hand"]
    facts = LF.facts_from_reports(rest, source, replay, None)
    limbs, absent = facts["limbs"], facts["provenance"]["limbs"]["absent"]
    assert limbs["sides"]["Left"]["forearm"]["posed_area_ratio_vs_rest_min"] == pytest.approx(1.0)
    assert "posed_area_ratio_vs_rest_min" not in limbs["forearm"]
    assert "Right" in absent["forearm.posed_area_ratio_vs_rest_min"]
    assert LF.ELBOW_FACT not in limbs
    assert "hand" not in limbs
    assert LF.VALID_FACT in limbs   # every censused segment carries stations


def test_invalid_rest_stations_are_excluded_from_ratios_and_counted_in_validity():
    meshes = _tubes()
    cz = _censuses(meshes)
    Vo, Fo = cylinder(30.0, 200.0, drop_strip=3)          # open along one seam
    cz["Left"]["forearm"] = sections.census(Vo, Fo, segment_frame("forearm", "Left"), STATIONS, "mm")
    facts = LF.facts_from_reports(census_report(cz, stations=STATIONS),
                                  census_report(_censuses(meshes), stations=STATIONS), None, None)
    limbs, absent = facts["limbs"], facts["provenance"]["limbs"]["absent"]
    assert limbs["sides"]["Left"]["forearm"]["rest_valid_station_fraction"] == 0.0
    assert "rest_area_ratio_vs_source_min" not in limbs["sides"]["Left"]["forearm"]
    assert "no station is VALID" in absent["sides.Left.forearm.rest_area_ratio_vs_source_min"]
    assert limbs[LF.VALID_FACT] == 0.0
    assert "forearm.rest_area_ratio_vs_source_min" in absent


def test_mismatched_stations_or_units_between_rest_and_source_are_absent_with_the_reason():
    meshes = _tubes()
    rest = census_report(_censuses(meshes), stations=STATIONS)
    other = {}
    for side, segs in meshes.items():
        other[side] = {seg: sections.census(V, F, segment_frame(seg, side), (0.3, 0.7), "mm")
                       for seg, (V, F) in segs.items()}
    facts = LF.facts_from_reports(rest, census_report(other), None, None)
    assert "rest_area_ratio_vs_source_min" not in facts["limbs"].get("forearm", {})
    assert "station fractions differ" in \
        facts["provenance"]["limbs"]["absent"]["sides.Left.forearm.rest_area_ratio_vs_source_min"]
    metres = {}
    for side, segs in meshes.items():
        metres[side] = {seg: sections.census(V, F, segment_frame(seg, side), STATIONS, "m")
                        for seg, (V, F) in segs.items()}
    facts = LF.facts_from_reports(rest, census_report(metres, units="m", stations=STATIONS),
                                  None, None)
    assert "units differ" in \
        facts["provenance"]["limbs"]["absent"]["sides.Left.forearm.rest_area_ratio_vs_source_min"]


def test_a_refused_segment_in_the_replay_is_recorded_not_read():
    rest, source, replay, _ = identity_inputs()
    replay["poses"]["arm.supination"]["sides"]["Left"]["sections"]["hand"] = {"refused": "rig lacks a bone"}
    facts = LF.facts_from_reports(rest, source, replay, None)
    detail = facts["provenance"]["limbs"]["detail"]["posed"]
    assert detail["refused"]["arm.supination/Left/hand"] == "rig lacks a bone"
    # the other pose still measures the Left hand, so the fact is present
    assert facts["limbs"]["hand"]["posed_area_ratio_vs_rest_min"] == pytest.approx(1.0)
    assert detail["Left.hand.posed_area_ratio_vs_rest_min"]["poses"] == ["arm.elbow_90"]


def test_a_document_of_the_wrong_shape_is_an_error_not_a_fact():
    with pytest.raises(LF.LimbFactsError):
        LF.facts_from_reports({"schema": "something-else"})
    rest, _, _, _ = identity_inputs()
    with pytest.raises(LF.LimbFactsError):
        LF.facts_from_reports(rest, None, {"no": "poses"}, None)
