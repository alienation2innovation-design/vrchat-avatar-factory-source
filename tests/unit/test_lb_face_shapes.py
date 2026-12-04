"""LB-FACE1: the parts that can be tested without Blender.

``faceops`` is plain numpy and ``shapelib`` is plain data, so both run
in the unit suite. The stage scripts import ``bpy`` and cannot.

The recipe tests are not decoration. ``f1_shapes.combine`` skips any
name it does not recognise, so a typo in a viseme recipe does not raise
-- it silently contributes nothing, and the viseme just comes out a
little weaker than intended. Pinning the referenced-name set is what
turns that into a failure.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from blender_scripts.authoring.lb_face import faceops, shapelib

#: Every atomic name the system knows. A recipe may only reference
#: these. Note ``TongueOut`` and ``TongueUp`` are NOT shell shapes --
#: the shell has no tongue -- they are carried by the tongue object's
#: companion keys, which read the same recipes.
ATOMICS = {
    "JawOpen", "MouthUpperUp", "MouthLowerDown", "MouthPress", "LipBite",
    "LipPucker", "LipFunnel", "MouthClosed", "CheekPuff", "TongueOut",
    "TongueUp",
    *(f"{stem}{side}" for side in ("Left", "Right") for stem in (
        "MouthSmile", "MouthFrown", "MouthStretch", "NoseSneer",
        "EyeClosed", "EyeWide", "EyeSquint", "EyeLidFollowUp",
        "EyeLidFollowDown", "BrowDown", "BrowInnerUp")),
}


def chain(count, step=0.01):
    """A straight line of vertices, each joined to the next."""
    points = np.zeros((count, 3))
    points[:, 0] = np.arange(count) * step
    table = {i: [j for j in (i - 1, i + 1) if 0 <= j < count]
             for i in range(count)}
    return points, table


# ---------------------------------------------------------------- geodesic


def test_geodesic_walks_the_edges_not_the_space():
    points, table = chain(6)
    # Fold the chain so vertex 5 sits next to vertex 0 in SPACE while
    # staying five edges away along the surface. This is the mouth: two
    # lips millimetres apart and a long way round.
    points[5] = points[0] + np.array([0.001, 0.0, 0.0])
    distance = faceops.geodesic(points, table, [0], 1.0)
    assert distance[1] == pytest.approx(0.01)
    assert distance[5] > 0.04
    assert float(np.linalg.norm(points[5] - points[0])) < 0.002


def test_geodesic_respects_its_limit():
    points, table = chain(10)
    distance = faceops.geodesic(points, table, [0], 0.035)
    assert np.isfinite(distance[:4]).all()
    assert not np.isfinite(distance[5:]).any()


def test_geodesic_from_several_seeds_takes_the_nearest():
    points, table = chain(9)
    distance = faceops.geodesic(points, table, [0, 8], 1.0)
    assert distance[4] == pytest.approx(0.04)


# ----------------------------------------------------------------- falloff


def test_falloff_is_one_at_the_seed_and_zero_at_the_radius():
    points, table = chain(12)
    weight, _ = faceops.falloff_from(points, table, [0], 0.05)
    assert weight[0] == pytest.approx(1.0)
    assert weight[5] == pytest.approx(0.0)
    assert (weight[6:] == 0.0).all()
    assert np.all(np.diff(weight[:6]) <= 1e-12)


def test_falloff_plateau_holds_full_strength_then_falls():
    points, table = chain(12)
    weight, _ = faceops.falloff_from(points, table, [0], 0.06,
                                     plateau=0.03)
    assert weight[3] == pytest.approx(1.0)
    assert 0.0 < weight[4] < 1.0


def test_smoothstep_is_flat_at_both_ends():
    assert faceops.smoothstep(np.array([0.0])) == pytest.approx(0.0)
    assert faceops.smoothstep(np.array([1.0])) == pytest.approx(1.0)
    assert faceops.smoothstep(np.array([-3.0])) == pytest.approx(0.0)
    assert faceops.smoothstep(np.array([9.0])) == pytest.approx(1.0)


# ------------------------------------------------------------ smooth_weight


def test_smoothing_keeps_the_field_in_range_and_conserves_nothing_wild():
    _, table = chain(20)
    weight = np.zeros(20)
    weight[8:12] = 1.0
    smoothed = faceops.smooth_weight(table, weight, 4)
    assert smoothed.min() >= 0.0
    assert smoothed.max() <= 1.0 + 1e-12


def test_smoothing_reduces_the_ridge_that_reverses_normals():
    """A product of two falloffs has a ridge; that is what creases."""
    _, table = chain(20)
    weight = np.zeros(20)
    weight[10:] = 1.0
    before = float(np.abs(np.diff(weight)).max())
    after = float(np.abs(np.diff(
        faceops.smooth_weight(table, weight, 4))).max())
    assert after < before


def test_smoothing_leaves_a_constant_field_alone():
    _, table = chain(15)
    weight = np.full(15, 0.4)
    assert faceops.smooth_weight(table, weight, 3) == pytest.approx(weight)


# --------------------------------------------------------------- operators


def test_rotation_is_rigid_where_the_weight_is_one():
    points = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
                       [0.1, 0.05, 0.0]])
    weight = np.ones(3)
    delta = faceops.rotate_about(points, None, weight, (0.0, 0.0, 0.0),
                                 (0.0, 0.0, 1.0), math.radians(37.0))
    moved = points + delta
    for a, b in ((0, 1), (1, 2), (0, 2)):
        assert float(np.linalg.norm(moved[a] - moved[b])) == pytest.approx(
            float(np.linalg.norm(points[a] - points[b])))


def test_rotation_leaves_unweighted_vertices_exactly_alone():
    points = np.array([[0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    weight = np.array([1.0, 0.0])
    delta = faceops.rotate_about(points, None, weight, (0.0, 0.0, 0.0),
                                 (0.0, 0.0, 1.0), 0.5)
    assert delta[1] == pytest.approx(np.zeros(3))
    assert float(np.linalg.norm(delta[0])) > 0.0


def test_a_full_turn_is_the_identity():
    points = np.array([[0.13, -0.02, 0.4]])
    delta = faceops.rotate_about(points, None, np.ones(1),
                                 (0.0, 0.0, 0.0), (0.2, 1.0, -0.3),
                                 2.0 * math.pi)
    assert delta == pytest.approx(np.zeros((1, 3)), abs=1e-12)


def test_translate_scales_with_the_weight_and_normalises_direction():
    points = np.zeros((2, 3))
    delta = faceops.translate(points, np.array([1.0, 0.5]), (0, 3, 0),
                              0.004)
    assert delta[0] == pytest.approx([0.0, 0.004, 0.0])
    assert delta[1] == pytest.approx([0.0, 0.002, 0.0])


def test_toward_axis_pulls_inward_and_ignores_points_on_the_axis():
    points = np.array([[0.02, 0.0, 0.0], [0.0, 0.0, 0.5]])
    delta = faceops.toward_axis(points, np.ones(2), (0.0, 0.0, 0.0),
                                (0.0, 0.0, 1.0), 0.005)
    assert delta[0] == pytest.approx([-0.005, 0.0, 0.0])
    assert delta[1] == pytest.approx(np.zeros(3))


def test_lid_close_leaves_the_lid_seated_on_the_eyeball():
    """The lid must land ON the sphere, not inside it and not off it."""
    centre = np.array([0.0, 0.0, 0.0])
    radius = 0.023
    upper, lower = [0, 1], [2, 3]
    points = np.array([
        [0.0, 0.0, radius], [0.004, 0.0, radius - 0.0002],
        [0.0, -radius * 0.2, -radius * 0.97],
        [0.004, -radius * 0.2, -radius * 0.95],
    ])
    weight = np.array([1.0, 1.0, 0.0, 0.0])
    delta, travel = faceops.lid_close(points, upper, lower, weight,
                                      centre, (1.0, 0.0, 0.0),
                                      (0.0, -1.0, 0.0))
    after = points + delta
    for index in upper:
        distance = float(np.linalg.norm(after[index] - centre))
        assert distance >= radius - 1e-6
    assert abs(travel) > 30.0


# ---------------------------------------------------------------- shapelib


def test_the_fifteen_visemes_are_present_in_oculus_order():
    assert shapelib.VISEME_ORDER == (
        "sil", "pp", "ff", "th", "dd", "kk", "ch", "ss",
        "nn", "rr", "aa", "e", "ih", "oh", "ou")
    assert set(shapelib.VISEMES) == set(shapelib.VISEME_ORDER)


def test_sil_moves_something_but_barely():
    """A zero-delta SIL can be stripped on import; then the avatar
    cannot return to rest between words."""
    recipe = shapelib.VISEMES["sil"]
    assert recipe
    assert 0.0 < sum(recipe.values()) <= 0.1


def test_every_recipe_references_a_shape_that_exists():
    for name, recipe in shapelib.VISEMES.items():
        unknown = set(recipe) - ATOMICS
        assert not unknown, f"viseme {name} references {unknown}"
    for name, recipe in shapelib.EXPRESSIONS.items():
        unknown = set(recipe) - ATOMICS
        assert not unknown, f"expression {name} references {unknown}"
    for name, recipe in shapelib.EYE_LOOK.items():
        unknown = set(recipe) - ATOMICS
        assert not unknown, f"eye-look {name} references {unknown}"


def test_no_recipe_weight_is_out_of_range():
    for group in (shapelib.VISEMES, shapelib.EXPRESSIONS,
                  shapelib.EYE_LOOK):
        for name, recipe in group.items():
            for shape, weight in recipe.items():
                assert 0.0 < weight <= 1.0, f"{name}/{shape} = {weight}"


def test_the_brief_s_twelve_emotions_are_all_there():
    assert set(shapelib.EXPRESSIONS) == {
        "exp_neutral", "exp_happy", "exp_angry", "exp_sad",
        "exp_surprised", "exp_smug", "exp_pout", "exp_sleepy",
        "exp_stoned", "exp_deity", "exp_wink_left", "exp_wink_right"}


def test_no_emotion_drives_the_jaw_hard_enough_to_swallow_speech():
    """An expression that opens the jaw to 1.0 freezes lip sync."""
    for name, recipe in shapelib.EXPRESSIONS.items():
        assert recipe.get("JawOpen", 0.0) <= 0.5, name


def test_eye_look_carries_the_three_names_vrchat_asks_for():
    assert set(shapelib.EYE_LOOK) == {"Blink", "LookUp", "LookDown"}
    assert shapelib.EYE_LOOK["Blink"] == {"EyeClosedLeft": 1.0,
                                          "EyeClosedRight": 1.0}


def test_the_winks_are_one_sided():
    left = shapelib.EXPRESSIONS["exp_wink_left"]
    right = shapelib.EXPRESSIONS["exp_wink_right"]
    assert left["EyeClosedLeft"] == 1.0 and "EyeClosedRight" not in left
    assert right["EyeClosedRight"] == 1.0 and "EyeClosedLeft" not in right


def test_every_combination_names_a_shape_that_will_exist():
    buildable = (ATOMICS
                 | {f"vrc.v_{v}" for v in shapelib.VISEME_ORDER}
                 | set(shapelib.EYE_LOOK) | set(shapelib.EXPRESSIONS))
    for name, recipe in shapelib.COMBINATIONS.items():
        unknown = set(recipe) - buildable
        assert not unknown, f"combination {name} references {unknown}"


def test_the_combinations_the_brief_asks_for_by_name_are_covered():
    for required in ("speech_aa_plus_happy", "speech_oh_plus_angry",
                     "speech_e_plus_surprised", "speech_ou_plus_sleepy",
                     "blink_plus_lookup", "wink_left_plus_aa",
                     "jaw_plus_mouthclosed"):
        assert required in shapelib.COMBINATIONS


def test_symmetric_expressions_weight_both_sides_equally():
    """Only smug and the two winks are meant to be asymmetric."""
    asymmetric = {"exp_smug", "exp_wink_left", "exp_wink_right"}
    for name, recipe in shapelib.EXPRESSIONS.items():
        if name in asymmetric:
            continue
        for shape, weight in recipe.items():
            if shape.endswith("Left"):
                mirror = shape[:-4] + "Right"
                assert recipe.get(mirror) == weight, f"{name}/{shape}"
