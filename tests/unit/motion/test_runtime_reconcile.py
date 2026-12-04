"""factory.motion.runtime_reconcile on the B12 (b49d6ae0) excerpts, and the
negative cases that keep each classifier honest: a rest flag stays REST_STATE
whatever the runtime says, a Blender-only pose is never discharged by the
constraints' absence, and a fact nothing produces is NO_PRODUCER.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.motion import runtime_reconcile as RR

FIX = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "motion" / "b12-reconcile"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def prov():
    return _load("provenance.json")


@pytest.fixture(scope="module")
def oracle():
    return _load("mech-oracle.excerpt.json")


@pytest.fixture(scope="module")
def replay():
    return _load("replay.excerpt.json")


@pytest.fixture(scope="module")
def failures():
    return _load("deformation-failures.excerpt.json")["deformation_failures"]


@pytest.fixture(scope="module")
def board():
    return _load("arm-board.excerpt.json")


@pytest.fixture(scope="module")
def cert():
    return _load("certificate.excerpt.json")


@pytest.fixture(scope="module")
def unity():
    return _load("unity-sweep.excerpt.json")


def test_every_excerpt_hashes_as_provenance_records(prov):
    for key, row in prov["excerpts"].items():
        p = FIX.parents[3] / row["path"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == row["sha256"], key
    assert prov["candidate"]["sha256"].startswith("b49d6ae000b2")


# ------------------------------------------------------------ 1. oracle

def test_oracle_lists_twelve_undefined_readings_at_the_fold(oracle):
    r = RR.oracle_readings(oracle)
    assert r["status"] == "FAIL"
    assert r["undefined_count"] == 12
    assert {u["pose"] for u in r["undefined"]} == {"elbow_120+twist_-1", "elbow_120+twist_0", "elbow_120+twist_+1"}
    assert len({u["helper"] for u in r["undefined"]}) == 4
    for u in r["undefined"]:
        assert u["driver_swing_deg"] > 170.0
        assert "exceeds the declared 170.0" in u["reason"]
        assert u["actual_response_deg"] is not None       # recorded, not judged


def test_oracle_residual_failures_are_explicit_and_scale_with_swing(oracle):
    r = RR.oracle_readings(oracle)
    assert set(r["residual"]) == {"ZLeftLowerArmTwist", "ZRightLowerArmTwist",
                                  "ZLeftLowerArmTwist1", "ZRightLowerArmTwist1"}
    for name, h in r["residual"].items():
        assert h["fail_count"] == 19 and h["valid_pass_count"] == 31
        swings = [b["driver_swing_deg"] for b in h["by_swing"]]
        assert swings == sorted(swings) and swings[0] == 30.0
        # forearm twist at a fixed swing does not move the residual
        assert max(b["spread_across_twist_deg"] for b in h["by_swing"]) < 0.003
        peak = max(h["by_swing"], key=lambda b: max(abs(x) for x in b["residual_deg"]))
        assert 119.0 < peak["driver_swing_deg"] < 121.0
    assert r["residual"]["ZLeftLowerArmTwist"]["max_abs_residual_deg"] == pytest.approx(0.2412, abs=1e-4)
    assert r["residual"]["ZRightLowerArmTwist"]["max_abs_residual_deg"] == pytest.approx(0.2150, abs=1e-4)
    for side in ("Left", "Right"):
        ratio = r["node_over_aim_residual_ratio"][side]
        assert ratio["n"] == 19 and -0.502 < ratio["min"] <= ratio["max"] < -0.497


# ------------------------------------------------------------ 2. deformation

EXPECTED = {
    1: RR.NO_COUNTERPART, 2: RR.CONFIRMED, 3: RR.NO_COUNTERPART,
    4: RR.CONFIRMED, 5: RR.CONFIRMED, 6: RR.CONFIRMED, 7: RR.CONFIRMED, 8: RR.CONFIRMED, 9: RR.CONFIRMED,
    10: RR.REST_STATE, 11: RR.REST_STATE,
    12: RR.NO_COUNTERPART, 13: RR.NO_COUNTERPART, 14: RR.NO_COUNTERPART, 15: RR.NO_COUNTERPART,
    16: RR.NO_COUNTERPART,
}


def test_sixteen_findings_classified_individually(failures, replay, oracle, board):
    rows = RR.classify_deformation(failures, replay, oracle, board)
    assert len(rows) == 16
    assert {r["index"]: r["class"] for r in rows} == EXPECTED
    fist_l = rows[3]
    assert fist_l["runtime"] == {"hand.fist": {"Middle/palm": pytest.approx(31.97, abs=0.01)}}
    assert rows[5]["runtime"]["angle.wrist_extend_60"]["cuff/palm"] == pytest.approx(91.75, abs=0.01)
    assert rows[8]["runtime"]["angle.wrist_flex_60"]["cuff/palm"] == pytest.approx(59.99, abs=0.01)


def test_hand_twist_poses_have_no_runtime_counterpart_and_are_not_discharged(failures, replay, oracle, board):
    rows = RR.classify_deformation(failures, replay, oracle, board)
    for i in (1, 3, 12, 13, 14, 15):
        r = rows[i - 1]
        jt = r["runtime_joint_twist"]
        assert jt["joint"] == "Hand|LowerArm" and jt["max_abs_twist_deg"] < 16.0
        assert "discharge nothing" in r["why"]
        assert r["runtime_nearest"]["angle.pronate_90"]["wrist_min_girth_ratio"] > 0.9
    # the set difference, not the count delta: one rest face UN-flipped on
    # the Right hand_roll_in while ten new ones flipped
    assert rows[12]["flipped_faces_set"]["count_delta"] == 9
    assert len(rows[12]["flipped_faces_set"]["new_faces"]) == 10
    assert rows[12]["flipped_faces_set"]["unflipped_rest_faces"] == [32713]
    assert rows[15]["flipped_faces_set"]["new_faces"] == [19821]


def test_rest_state_is_never_discharged_by_a_clean_runtime(replay, oracle):
    row = {"instrument": "arm_deformation_board", "failure": "rest_state_defects",
           "at": "neutral Left", "facts": {"flipped_faces": 7}}
    assert RR.classify_one(row, replay, oracle)["class"] == RR.REST_STATE
    assert RR.classify_one(row, {"poses": {}}, {})["class"] == RR.REST_STATE


def test_a_clean_runtime_pair_reads_not_reproduced(replay, oracle):
    clean = copy.deepcopy(replay)
    clean["poses"]["hand.fist"]["sides"]["Left"]["hand_intersection_by_region"] = {}
    row = {"instrument": "lord_z_digit_deform", "failure": "clipping_by_side", "at": "fist Left",
           "facts": {"pairs_over_floor": 11, "region_pairs": ["Middle/palm"]}}
    out = RR.classify_one(row, clean, oracle)
    assert out["class"] == RR.NOT_REPRODUCED
    assert out["runtime"] == {"hand.fist": {"Middle/palm": 0.0}}


def test_constraint_absence_never_discharges_a_flip(replay, oracle):
    """Even with a runtime pose that DID twist the wrist, a flipped-face
    count has no runtime measure and stays undischarged."""
    twisted = copy.deepcopy(oracle)
    for row in twisted["oracle"]["joint_twists"]:
        row["sides"]["Left"]["Hand|LowerArm"] = {"valid": True, "twist_deg": 75.0}
    row = {"instrument": "arm_deformation_board", "failure": "hard_defects_added_by_pose",
           "at": "hand_roll_in Left", "facts": {"flipped_faces": {"count": 12, "neutral": 7, "added": 5}}}
    out = RR.classify_one(row, replay, twisted)
    assert "runtime_joint_twist" in out and out["runtime_joint_twist"]["max_abs_twist_deg"] == 75.0
    assert out["class"] == RR.NO_COUNTERPART
    assert out["per_fact"]["flipped_faces"]["class"] == RR.NO_COUNTERPART


# ------------------------------------------------------------ 3. certificate

def test_certificate_table_covers_every_refused_requirement(cert, prov, unity):
    files = prov["sources"]["evidence_dir_listing"]["files"]
    t = RR.certificate_requirements(cert, files, unity["samples"], unity["all_labels"])
    required = [g for g in t["gates"] if g["required"]]
    assert len(required) == 30 and sorted(g["gate"] for g in required) == cert["required_unmeasured"]
    assert [s["sweep"] for s in t["sweeps"]] == cert["sweeps"]["missing"] and len(t["sweeps"]) == 20
    assert t["fingerprint"]["class"] == RR.MISSING
    assert len(t["ik_cells"]) == 10
    assert RR.NO_PRODUCER not in t["class_counts"]
    by = {g["gate"]: g["class"] for g in t["gates"]}
    assert by["elbow_bend_direction"] == RR.DISCONNECTED
    assert by["sweep_symmetry"] == RR.DISCONNECTED
    assert by["directional_reach"] == RR.DISCONNECTED
    assert by["thumb_opposition"] == RR.MISSING and by["visemes"] == RR.MISSING
    assert all(s["class"] == RR.MISSING for s in t["sweeps"])
    assert sum("same_label_unity_samples" in s for s in t["sweeps"]) == 11
    assert {c["cell"].split("/")[1] for c in t["ik_cells"] if c["class"] == RR.MISSING} == {"to_chest"}
    assert all(c["class"] == RR.DISCONNECTED for c in t["ik_cells"] if "to_chest" not in c["cell"])


def test_disconnected_names_both_ends(cert, prov, unity):
    files = prov["sources"]["evidence_dir_listing"]["files"]
    t = RR.certificate_requirements(cert, files, unity["samples"])
    g = next(g for g in t["gates"] if g["gate"] == "sweep_symmetry")
    ends = g["facts"][0]["disconnected_ends"]
    assert "MotionProbe.cs" in ends["producer_end"] and "mirror_delta_m" in ends["producer_end"]
    assert "arms.sweep_mirror_worst_mm" in ends["consumer_end"]
    assert g["facts"][0]["primary_producer_status"] == RR.MISSING


def test_unknown_fact_is_no_producer_and_present_output_is_disconnected(cert):
    c = copy.deepcopy(cert)
    c["gates"]["made_up"] = {"gate": "made_up", "status": "UNMEASURED", "missing": ["nobody.writes_this"]}
    t = RR.certificate_requirements(c, ["facts.json", "unity_humanoid_sweep.json", "articulation.json",
                                        "arm_sweep_summary.json"], [])
    by = {g["gate"]: g for g in t["gates"]}
    assert by["made_up"]["class"] == RR.NO_PRODUCER
    assert by["arm_symmetry"]["class"] == RR.DISCONNECTED       # arm_sweep_summary.json present
    assert by["thumb_opposition"]["class"] == RR.MISSING        # hand_opposition.json absent
    assert t["fingerprint"]["class"] == RR.DISCONNECTED         # articulation.json present, fingerprint None
