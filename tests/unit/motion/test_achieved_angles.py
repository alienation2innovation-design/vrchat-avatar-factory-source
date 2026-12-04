"""Achieved angles are MEASURED from the bones, both sides, relative to the
bind -- and a label that says 90 over a pose that reached 142 is flagged.

Why: `arm.elbow_90` drives Forearm Stretch = -1 and was quoted as 90 degrees
because a muscle unit was ASSUMED to be 80 degrees; the transforms put it
near 142. Every fixture here is built from known rotations
(achieved_synthetic.py), the Left arm the exact mirror of the Right."""
from __future__ import annotations

import copy

import pytest

import achieved_synthetic as S
from factory.motion import achieved as A


def _pose(kw, label="p"):
    d = S.dump([("rest", None, {}), ("sweep", label, kw)])
    return A.achieved(d)["poses"][1]["sides"]


def test_the_bind_reads_zero_on_every_angle_both_sides():
    d = S.dump([("rest", None, {})])
    for side in A.SIDES:
        got = A.achieved(d)["poses"][0]["sides"][side]
        for key in A.OUTPUTS:
            assert got[key] == pytest.approx(0.0, abs=1e-6) or key == "elbow_flexion_abs_deg", key
        assert got["elbow_flexion_abs_deg"] == pytest.approx(S.BIND_BEND_DEG, abs=1e-4)


@pytest.mark.parametrize("kw,key,want", [
    ({"elbow": 90.0}, "elbow_flexion_deg", 90.0),
    ({"elbow": 90.0}, "elbow_flexion_abs_deg", 95.0),
    ({"pronate": 60.0}, "forearm_roll_deg", 60.0),
    ({"pronate": -45.0}, "forearm_roll_deg", -45.0),
    ({"lower_twist": 40.0, "pronate": 20.0}, "forearm_roll_deg", 60.0),
    ({"lower_twist": -30.0, "elbow": 80.0}, "forearm_roll_deg", -30.0),
    ({"upper_roll": 30.0, "elbow": 40.0}, "upperarm_roll_deg", 30.0),
    ({"upper_roll": -45.0}, "upperarm_roll_deg", -45.0),
    ({"wrist_flex": 50.0}, "wrist_flex_deg", 50.0),
    ({"wrist_flex": -60.0}, "wrist_flex_deg", -60.0),
    ({"wrist_dev": 20.0}, "wrist_dev_deg", 20.0),
])
def test_each_angle_reads_its_known_rotation_on_both_mirrored_sides(kw, key, want):
    sides = _pose(kw)
    assert sides["Right"][key] == pytest.approx(want, abs=1e-3)
    assert sides["Left"][key] == pytest.approx(want, abs=1e-3), "the mirrored side must read the same"


def test_isolated_motions_do_not_leak_into_the_other_angles():
    sides = _pose({"pronate": 70.0})
    for side in A.SIDES:
        assert sides[side]["elbow_flexion_deg"] == pytest.approx(0.0, abs=1e-4)
        assert sides[side]["wrist_flex_deg"] == pytest.approx(0.0, abs=1e-4)
        assert sides[side]["upperarm_roll_deg"] == pytest.approx(0.0, abs=1e-4)
    sides = _pose({"upper_roll": 40.0, "elbow": 60.0})
    for side in A.SIDES:
        assert sides[side]["forearm_roll_deg"] == pytest.approx(0.0, abs=1e-4)
        assert sides[side]["elbow_flexion_deg"] == pytest.approx(60.0, abs=1e-4)


def test_a_combined_pose_separates_elbow_roll_and_wrist():
    sides = _pose({"elbow": 70.0, "pronate": -45.0, "upper_roll": -20.0, "wrist_flex": -30.0,
                   "wrist_dev": -10.0})
    for side in A.SIDES:
        got = sides[side]
        assert got["elbow_flexion_deg"] == pytest.approx(70.0, abs=1e-3)
        assert got["upperarm_roll_deg"] == pytest.approx(-20.0, abs=1e-3)
        # a flexion composed with a deviation induces a few degrees of twist
        assert got["forearm_roll_deg"] == pytest.approx(-45.0, abs=4.0)
        assert got["wrist_flex_deg"] == pytest.approx(-30.0, abs=1.0)
        assert got["wrist_dev_deg"] == pytest.approx(-10.0, abs=1.0)


def test_a_backward_bend_is_signed_and_measured_not_read_as_flexion():
    sides = _pose({"elbow": -20.0})
    for side in A.SIDES:
        got = sides[side]
        # the UNSIGNED angle grows again past straight: 15 - 5 = +10 ...
        assert got["elbow_flexion_deg"] == pytest.approx(10.0, abs=1e-3)
        # ... the hinge says it went the wrong way
        assert got["elbow_flexion_signed_deg"] == pytest.approx(-20.0, abs=1e-3)
        assert got["elbow_bend_sign"] == -1
        assert got["elbow_backward_bend_deg"] == pytest.approx(15.0, abs=1e-3)
    fwd = _pose({"elbow": 45.0})["Right"]
    assert fwd["elbow_bend_sign"] == 1 and fwd["elbow_backward_bend_deg"] == 0.0


def test_a_straight_bind_has_no_hinge_and_the_sign_is_unmeasured(monkeypatch):
    monkeypatch.setattr(S, "BIND_BEND_DEG", 0.0)
    sides = _pose({"elbow": 30.0})
    got = sides["Right"]
    assert got["elbow_flexion_deg"] == pytest.approx(30.0, abs=1e-3)
    assert got["elbow_bend_sign"] is None and got["elbow_flexion_signed_deg"] is None
    assert "hinge" in got["unmeasured"]["elbow_bend_sign"]


def test_a_missing_digit_pair_leaves_the_wrist_unmeasured_not_zero():
    d = S.dump([("rest", None, {}), ("sweep", "p", {"wrist_flex": 40.0})],
               drop=("RightIndexProximal", "LeftIndexProximal"))
    got = A.achieved(d)["poses"][1]["sides"]["Right"]
    assert got["wrist_flex_deg"] is None and got["wrist_dev_deg"] is None
    assert "IndexProximal" in got["unmeasured"]["wrist_flex_deg"]
    assert got["elbow_flexion_deg"] == pytest.approx(0.0, abs=1e-4)


def test_right_handed_data_flips_the_anatomical_signs():
    d = S.dump([("rest", None, {}), ("sweep", "p", {"pronate": 30.0})])
    left = A.achieved(d)["poses"][1]["sides"]["Right"]["forearm_roll_deg"]
    right = A.achieved(d, left_handed=False)["poses"][1]["sides"]["Right"]["forearm_roll_deg"]
    assert left == pytest.approx(30.0, abs=1e-3) and right == pytest.approx(-30.0, abs=1e-3)


def test_a_dump_needs_exactly_one_rest_row():
    d = S.dump([("sweep", "a", {}), ("sweep", "b", {})])
    with pytest.raises(A.AchievedError):
        A.achieved(d)
    with pytest.raises(A.AchievedError):
        A.achieved({"schema": "something-else"})


def test_the_slot_map_is_read_when_the_bones_have_other_names():
    d = S.dump([("rest", None, {}), ("sweep", "p", {"elbow": 50.0})])
    rename = {b["name"]: "bone_%02d" % i for i, b in enumerate(d["bones"])}
    d2 = copy.deepcopy(d)
    for b in d2["bones"]:
        b["path"] = "/".join(rename.get(seg, seg) for seg in b["path"].split("/"))
        b["name"] = rename[b["name"]]
    d2["humanoid_slots"] = {slot: rename[slot] for slot in rename if not slot.endswith("Shoulder")}
    got = A.achieved(d2)["poses"][1]["sides"]["Left"]
    assert got["elbow_flexion_deg"] == pytest.approx(50.0, abs=1e-3)
    assert got["upperarm_roll_deg"] == pytest.approx(0.0, abs=1e-4)     # parent found by path


# --- the label check: the mislabelled achieved angle -------------------------

def test_a_142_degree_elbow_labelled_90_is_flagged_on_both_sides():
    sides = _pose({"elbow": 142.0}, label="arm.elbow_90")
    v = A.label_check("arm.elbow_90", sides, tolerance_deg=10.0)
    assert v["status"] == "MISLABELLED"
    assert {r["side"] for r in v["flagged"]} == {"Left", "Right"}
    assert v["flagged"][0]["achieved_deg"] == pytest.approx(142.0, abs=1e-3)
    assert v["flagged"][0]["difference_deg"] == pytest.approx(52.0, abs=1e-3)


def test_a_label_the_pose_reaches_is_ok_and_muscle_tokens_are_not_angles():
    sides = _pose({"elbow": 88.0})
    v = A.label_check("elbow_90+twist_0", sides, tolerance_deg=5.0)
    assert v["status"] == "OK" and v["flagged"] == []
    assert v["nominal"] == {"elbow_flexion_deg": 90.0}
    assert v["not_angles"] == ["twist_0"]


@pytest.mark.parametrize("label,nominal", [
    ("angle.elbow_90+pronate_90", {"elbow_flexion_deg": 90.0, "forearm_roll_deg": 90.0}),
    ("angle.elbow_90+supinate_90", {"elbow_flexion_deg": 90.0, "forearm_roll_deg": -90.0}),
    ("angle.pronate_45", {"forearm_roll_deg": 45.0}),
    ("angle.supinate_45", {"forearm_roll_deg": -45.0}),
    ("angle.wrist_flex_60", {"wrist_flex_deg": 60.0}),
    ("angle.wrist_extend_60", {"wrist_flex_deg": -60.0}),
    ("angle.upperarm_twist_in_45", {"upperarm_roll_deg": 45.0}),
    ("angle.upperarm_twist_out_45", {"upperarm_roll_deg": -45.0}),
    ("wrist.flex+elbow_90", {"elbow_flexion_deg": 90.0}),
    ("hand.fist", {}),
])
def test_labels_parse_to_the_achieved_keys(label, nominal):
    assert A.nominal_angles(label)["nominal"] == nominal


def test_a_supination_labelled_pronation_is_flagged():
    sides = _pose({"pronate": -45.0})
    assert A.label_check("angle.pronate_45", sides, tolerance_deg=10.0)["status"] == "MISLABELLED"
    assert A.label_check("angle.supinate_45", sides, tolerance_deg=10.0)["status"] == "OK"


def test_an_unmeasured_angle_is_never_ok():
    sides = {"Right": {"elbow_flexion_deg": None}}
    v = A.label_check("angle.elbow_60", sides)
    assert v["status"] == "UNMEASURED" and v["flagged"] == []
    assert A.label_check("hand.open", sides)["status"] == "NO_ANGLE_IN_LABEL"


def test_the_label_report_lists_every_mislabelled_sweep_row():
    d = S.dump([("rest", None, {}), ("sweep", "arm.elbow_90", {"elbow": 142.0}),
                ("sweep", "angle.elbow_60", {"elbow": 61.0})])
    rep = A.label_report(d, tolerance_deg=5.0)
    assert rep["mislabelled"] == ["arm.elbow_90"]
