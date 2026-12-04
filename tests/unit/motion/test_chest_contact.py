"""The chest-contact harness's pure parts: bounds, limits, verdicts, search.

The Blender half (skinning, rendering) is measured in the run's own
evidence; these tests pin the rules that decide what a number MEANS, so a
gap cannot be read as a pass and a fixed joint cannot be searched.
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from blender_scripts.authoring.motion import chest_contact as cc  # noqa: E402


def zero():
    return {n: 0.0 for n in cc.VARIABLES}


def test_straight_class_fixes_wrist_and_fingers():
    b = cc.class_bounds("straight")
    for name in ("flex", "dev", "cf", "ct", "cx", "cz"):
        assert b[name] == (0.0, 0.0)
    assert b["beta"] == (0.0, cc.ELBOW_MAX)


def test_wrist_class_frees_only_the_wrist():
    b = cc.class_bounds("wrist_flexed")
    assert b["flex"] == (-60.0, 60.0) and b["dev"] == (-25.0, 25.0)
    assert b["cf"] == (0.0, 0.0) and b["ct"] == (0.0, 0.0)


def test_curled_class_frees_only_the_fingers():
    b = cc.class_bounds("fingers_curled")
    assert b["flex"] == (0.0, 0.0)
    assert b["cf"] == (0.0, cc.FINGER_MAX_GRADE)


def test_clavicle_is_off_unless_asked():
    assert cc.class_bounds("both")["cx"] == (0.0, 0.0)
    assert cc.class_bounds("both+clav")["cz"] == (-15.0, 15.0)


def test_unknown_class_is_refused():
    with pytest.raises(ValueError):
        cc.class_bounds("telekinesis")


def test_wider_wrist_limits_are_a_separate_named_source():
    b = cc.class_bounds("both", cc.WRIST_LIMITS_UNITY)
    assert b["flex"] == (-80.0, 80.0)
    assert "RECALLED" in cc.WRIST_LIMITS_UNITY["source"]
    assert "commanded" in cc.WRIST_LIMITS_REPO["source"]


def test_a_fixed_joint_is_never_an_extreme():
    b = cc.class_bounds("straight")
    assert cc.extremes(zero(), b) == []


def test_a_joint_near_its_limit_is_named():
    b = cc.class_bounds("both")
    x = zero()
    x["flex"] = 55.0          # 0.917 of 60
    x["dev"] = 5.0
    assert cc.extremes(x, b) == ["flex"]


def test_shoulder_swing_is_not_judged():
    """It has a search bound, not a sourced limit."""
    b = cc.class_bounds("both")
    x = zero()
    x["ux"] = 110.0
    assert cc.extremes(x, b) == []


def test_naturalness_prefers_the_smaller_articulation():
    b = cc.class_bounds("both")
    small, big = zero(), zero()
    small["flex"], big["flex"] = 10.0, 50.0
    assert cc.naturalness_cost(small, b) < cc.naturalness_cost(big, b)


def test_verdict_is_never_a_pass_and_penetration_wins():
    assert cc.contact_verdict(4.0, 0.5, []) == "CONTACT_NATURAL_POSE"
    assert cc.contact_verdict(4.0, 0.5, ["flex"]) == "CONTACT_AT_AN_EXTREME"
    assert cc.contact_verdict(40.0, 0.0, []) == "NO_CONTACT"
    assert cc.contact_verdict(0.0, 9.0, []) == "PENETRATES"


def test_minimise_finds_a_quadratic_minimum_and_keeps_fixed_joints():
    b = cc.class_bounds("wrist_flexed")

    def cost(x):
        return (x["flex"] - 20.0) ** 2 + (x["beta"] - 90.0) ** 2

    x, c, n = cc.minimise(cost, b, random.Random(1), n_random=300,
                          seeds=3, iterations=80)
    assert abs(x["flex"] - 20.0) < 1.0 and abs(x["beta"] - 90.0) < 1.0
    assert x["cf"] == 0.0 and x["ct"] == 0.0 and x["cx"] == 0.0
    assert n >= 300


def test_minimise_is_deterministic_for_a_seed():
    b = cc.class_bounds("both")

    def cost(x):
        return abs(x["flex"] - 7.0) + abs(x["cf"] - 0.3)

    a = cc.minimise(cost, b, random.Random(5), n_random=100, seeds=2,
                    iterations=20)
    c = cc.minimise(cost, b, random.Random(5), n_random=100, seeds=2,
                    iterations=20)
    assert a == c


def test_minimise_respects_bounds():
    b = cc.class_bounds("both")
    x, _, _ = cc.minimise(lambda x: -x["flex"], b, random.Random(2),
                          n_random=200, seeds=2, iterations=200)
    assert x["flex"] <= 60.0 + 1e-9


def test_candidate_hash_is_the_stated_one():
    assert cc.CANDIDATE_SHA256.startswith("28fc7569")


def test_every_seed_class_is_a_subspace_of_the_class_it_seeds():
    """A class may only be seeded from one it contains: that is what makes
    the reported minimum monotone as articulation is added."""
    for cls, subs in cc.SUBSPACES.items():
        outer = cc.class_bounds(cls)
        for sub in subs:
            inner = cc.class_bounds(sub)
            for name in cc.VARIABLES:
                assert outer[name][0] <= inner[name][0]
                assert inner[name][1] <= outer[name][1], (cls, sub, name)


def test_sign_rule_calls_a_grazing_boundary_point_outside():
    """The regression: a point 79 mm beyond a boundary edge of the open
    torso surface has a ~0 normal component of arbitrary sign; it must
    not read as 79 mm of penetration."""
    assert cc.sign_rule(0.079, 0.0) == 0.079
    assert cc.sign_rule(0.079, -0.001) == 0.079
    assert cc.sign_rule(0.079, +0.001) == 0.079


def test_sign_rule_keeps_real_penetration_negative():
    assert cc.sign_rule(0.002, -0.002) == -0.002
    assert cc.sign_rule(0.002, 0.002) == 0.002
    assert cc.sign_rule(0.0, 0.0) == 0.0


def test_elbow_cap_bounds_only_the_elbow():
    b = cc.class_bounds("both", elbow_max=130.0)
    assert b["beta"] == (0.0, 130.0)
    assert b["flex"] == (-60.0, 60.0)
