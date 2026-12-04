"""The `native_flexion` finger/thumb driver (hand-curl-driver/3).

WHY. `anatomical_flexion` (v2) elects a flexion axis but poses it as a
CARDINAL local axis of the bone, so a bone roll tilts the hinge out of the
knuckle plane (palm-normal component +0.25 Left / -0.11 Right on 28fc7569,
native ~0: a lateral tip error of 6-17 mm at matched angles), and it poses a
hand-picked 60/80/55 table on every joint of every digit, which sends the
fist thumb dorsal. `native_flexion` removes the palm-normal component of the
elected hinge (a free per-bone hinge), turns the thumb's intermediate and
distal joints about the palm normal, and takes its tables from the SDK
HandsLayer's own muscle values. These tests pin each rule; the numpy fake rig
is the one of `test_hand_curl_driver.py`, with the rest frames added.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from blender_scripts.authoring.motion import hand_sweep as hs
import test_hand_curl_driver as base

N = (0.0, 0.0, 1.0)

#: Swing angles of the native Fist state measured off the Unity skeleton
#: (native-gestures run1 native_table.json), mean of Left and Right:
#: Proximal / Intermediate / Distal.
MEASURED_NATIVE_FIST = {
    "Index": (50.0, 49.0, 43.3), "Middle": (58.1, 55.2, 47.0),
    "Ring": (60.6, 56.1, 49.1), "Little": (63.3, 57.5, 53.6)}


@pytest.fixture()
def rig(monkeypatch):
    fake_bpy = type("B", (), {"context": type("C", (), {
        "view_layer": type("L", (), {"update": lambda self: None})()})()})()
    monkeypatch.setattr(hs, "bpy", fake_bpy)
    monkeypatch.setattr(hs, "Vector", lambda v: base.V(v), raising=False)
    monkeypatch.setattr(hs, "Quaternion",
                        lambda axis, ang: ("Q", tuple(axis), ang),
                        raising=False)
    monkeypatch.delenv(hs.DRIVER_ENV, raising=False)
    monkeypatch.setattr(base.Bones, "__iter__",
                        lambda self: iter(self.d.values()), raising=False)

    def make(roll_deg=0.0, digits=("Index", "Middle", "Little")):
        r = base.Rig(roll_deg=roll_deg, digits=digits)
        frame = base._rot(1, math.radians(roll_deg))
        m = np.eye(4)
        m[:3, :3] = frame
        for rest in r.data.bones.d.values():
            rest.matrix_local = m
        return r
    return make


def _world_axis(local, roll_deg):
    return base._rot(1, math.radians(roll_deg)) @ np.asarray(local)


# ------------------------------------------------- the muscle -> degree map

def test_flexion_is_measured_from_rest_not_from_zero():
    assert hs.native_flexion_deg(0.668, -0.327, 50.0) == pytest.approx(49.75,
                                                                       abs=0.01)
    assert hs.native_flexion_deg(0.8, 0.9, 45.0) == 0.0   # extension: no curl


@pytest.mark.parametrize("digit", sorted(MEASURED_NATIVE_FIST))
def test_finger_table_reproduces_the_native_fist_swings(digit):
    full, _ = hs.native_finger_tables(digit)
    for joint, measured in zip(hs.NATIVE_JOINT_ORDER,
                               MEASURED_NATIVE_FIST[digit]):
        assert full[joint] == pytest.approx(measured, abs=3.5), (digit, joint)


def test_documented_index_table_and_caps():
    full, cap = hs.native_finger_tables("Index")
    assert [round(full[j], 1) for j in hs.NATIVE_JOINT_ORDER] == [
        49.7, 49.8, 44.3]
    # (1 + m_rest) * limit: the muscle going to -1
    assert [round(cap[j], 1) for j in hs.NATIVE_JOINT_ORDER] == [
        83.4, 81.4, 81.4]
    assert all(full[j] < cap[j] for j in full)


def test_a_digit_the_platform_table_does_not_name_has_no_table():
    assert hs.native_finger_tables("Spur") is None


def test_thumb_fist_table_is_the_fitted_one_capped_and_records_the_native_swings():
    assert hs.NATIVE_THUMB_FIST_DEG == {
        "Proximal": 24.0, "Intermediate": 42.0, "Distal": 0.25}
    # the native segment swings are recorded but are not what is posed
    assert hs.NATIVE_THUMB_SWING_DEG == {
        "Proximal": 34.2, "Intermediate": 12.15, "Distal": 0.25}
    assert hs.NATIVE_THUMB_SWING_DEG != hs.NATIVE_THUMB_FIST_DEG
    assert all(hs.NATIVE_THUMB_FIST_DEG[j] <= hs.NATIVE_THUMB_LIMIT_DEG[j]
               for j in hs.NATIVE_THUMB_FIST_DEG)
    assert "opposition probes" in hs.NATIVE_TABLE_SOURCE
    # the v1 table (60/80/55) exceeds the native thumb limits: that is the bug
    assert hs.FULL_CURL["Proximal"] > hs.NATIVE_THUMB_LIMIT_DEG["Proximal"]
    assert hs.FULL_CURL["Intermediate"] > hs.NATIVE_THUMB_LIMIT_DEG[
        "Intermediate"]


# ------------------------------------------- the palm-normal-free hinge

def test_palm_normal_component_is_removed_and_recorded():
    roll = 10.0                                   # bone roll about the finger
    frame = base._rot(1, math.radians(roll))
    cols = [tuple(frame[:, i]) for i in range(3)]  # rest-frame axes, world
    out = hs.hinge_without_normal(cols, 0, 1.0, N)
    assert out["component"] == pytest.approx(-math.sin(math.radians(roll)))
    assert out["tilt_deg"] == pytest.approx(-roll)
    world = _world_axis(out["local"], roll)
    assert world @ np.asarray(N) == pytest.approx(0.0, abs=1e-12)
    assert np.linalg.norm(world) == pytest.approx(1.0)
    assert world[0] == pytest.approx(1.0)         # the knuckle-plane hinge


def test_sign_is_carried_into_the_hinge():
    cols = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    plus = hs.hinge_without_normal(cols, 0, 1.0, N)["local"]
    minus = hs.hinge_without_normal(cols, 0, -1.0, N)["local"]
    assert plus == pytest.approx((1.0, 0.0, 0.0))
    assert minus == pytest.approx((-1.0, 0.0, 0.0))


def test_a_hinge_far_out_of_the_knuckle_plane_is_refused_not_repaired():
    frame = base._rot(1, math.radians(65.0))
    cols = [tuple(frame[:, i]) for i in range(3)]
    with pytest.raises(ValueError, match="not a flexion hinge"):
        hs.hinge_without_normal(cols, 0, 1.0, N)
    # just inside the documented bound (sin 30 degrees) is still accepted
    bound = math.asin(hs.MAX_HINGE_NORMAL_COMPONENT) - 1e-6
    frame = base._rot(1, bound)
    cols = [tuple(frame[:, i]) for i in range(3)]
    assert hs.hinge_without_normal(cols, 0, 1.0, N)["local"]


def test_world_to_local_ignores_a_uniform_armature_scale():
    frame = base._rot(1, math.radians(20.0))
    cols = [tuple(100.0 * frame[:, i]) for i in range(3)]
    world = (1.0, 0.0, 0.0)
    local = hs.world_axis_to_local(cols, world)
    assert np.linalg.norm(local) == pytest.approx(1.0)
    assert frame @ np.asarray(local) == pytest.approx(world, abs=1e-12)


def test_sign_toward_picks_the_turn_that_carries_the_tip_to_the_fingers():
    pivot, tip = (0.0, 0.0, 0.0), (0.0, 0.06, 0.0)
    to_fingers = (-1.0, 0.0, 0.0)
    assert hs.sign_toward(N, pivot, tip, to_fingers) == 1.0
    assert hs.sign_toward(N, pivot, tip, (1.0, 0.0, 0.0)) == -1.0
    with pytest.raises(ValueError):
        hs.sign_toward(N, pivot, (0.0, 0.0, 0.06), to_fingers)


def test_graded_curl_uses_the_native_table_and_never_exceeds_its_cap():
    assert hs.full_curl_deg({}, "Proximal", 0.5) == 30.0     # v1 untouched
    bend = {"curl_full_deg": {"Proximal": 50.0},
            "curl_caps_deg": {"Proximal": 60.0}}
    assert hs.full_curl_deg(bend, "Proximal", 0.5) == 25.0
    assert hs.full_curl_deg(bend, "Proximal", 1.5) == 60.0   # capped


# ---------------------------------------- tables at the pose boundary

def test_opposition_probe_tables_are_posed_as_named_under_every_driver(rig):
    """Pinch/grip/object_hold are capability probes with pinned tables: the
    native driver changes the finger HINGE only, never these degrees."""
    r = rig(roll_deg=10.0)
    anat = base.Anatomy()
    b = hs.measure_bend(anat, r, "Left", "Middle", driver=hs.DRIVER_NATIVE)
    assert "axis_local" in b
    table = dict(hs.pinchboards.GRIP_FINGER_CURL)
    hs._pose_digit_table(anat, r, "Left", "Middle", table, b)
    for joint, deg in table.items():
        bone = r.pose.bones.get(f"LeftMiddle{joint}")
        assert math.degrees(bone.rotation_quaternion[2]) == pytest.approx(deg)
        assert bone.rotation_quaternion[1] == pytest.approx(
            b["axis_local"][bone.name])                   # the flat hinge


# --------------------------------------------------------- driver plumbing

def test_native_is_a_named_selectable_mode_and_v1_v2_stay_reachable(
        monkeypatch):
    assert hs.DRIVER_NATIVE in hs.DRIVERS
    assert hs.DRIVER_ANATOMICAL in hs.DRIVERS and hs.DRIVER_LEGACY in hs.DRIVERS
    assert hs.DEFAULT_DRIVER == hs.DRIVER_ANATOMICAL     # not flipped silently
    assert hs.DRIVER_VERSIONS[hs.DRIVER_ANATOMICAL] == "hand-curl-driver/2"
    assert hs.DRIVER_VERSIONS[hs.DRIVER_NATIVE] == "hand-curl-driver/3"
    monkeypatch.setenv(hs.DRIVER_ENV, "native_flexion")
    assert hs.curl_driver_mode() == hs.DRIVER_NATIVE
    monkeypatch.setenv(hs.DRIVER_ENV, "native")
    with pytest.raises(ValueError):
        hs.curl_driver_mode()


def test_native_finger_is_elected_then_flattened_with_native_table(rig):
    r = rig(roll_deg=10.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Middle",
                        driver=hs.DRIVER_NATIVE)
    assert not hs.is_unmeasured(b), b
    assert b["driver"] == hs.DRIVER_NATIVE
    assert b["driver_version"] == "hand-curl-driver/3"
    assert b["election"] == hs.DRIVER_ANATOMICAL     # same election rule
    assert (b["axis"], b["sign"]) == ("X", 1.0)
    for name in ("LeftMiddleProximal", "LeftMiddleIntermediate",
                 "LeftMiddleDistal"):
        world = _world_axis(b["axis_local"][name], 10.0)
        assert world @ np.asarray(N) == pytest.approx(0.0, abs=1e-9)
        assert b["palm_normal_removed"][name]["palm_normal_component"] == \
            pytest.approx(-math.sin(math.radians(10.0)), abs=1e-4)
    full, cap = hs.native_finger_tables("Middle")
    assert b["curl_full_deg"] == full and b["curl_caps_deg"] == cap
    assert b["curl_table_source"] == hs.NATIVE_TABLE_SOURCE


def test_native_finger_is_posed_about_the_free_hinge_at_native_degrees(rig):
    r = rig(roll_deg=10.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Middle",
                        driver=hs.DRIVER_NATIVE)
    hs._pose_digit(base.Anatomy(), r, "Left", "Middle", 1.0, b)
    full = b["curl_full_deg"]
    for joint in hs.NATIVE_JOINT_ORDER:
        bone = r.pose.bones.get(f"LeftMiddle{joint}")
        tag, axis, ang = bone.rotation_quaternion
        assert tag == "Q" and bone.rotation_mode == "QUATERNION"
        assert math.degrees(ang) == pytest.approx(full[joint])
        assert axis == pytest.approx(b["axis_local"][bone.name])
    # a graded sample scales the same table
    hs._pose_digit(base.Anatomy(), r, "Left", "Middle", 0.5, b)
    bone = r.pose.bones.get("LeftMiddleProximal")
    assert math.degrees(bone.rotation_quaternion[2]) == pytest.approx(
        0.5 * full["Proximal"])


def test_anatomical_mode_is_untouched_by_the_native_extension(rig):
    r = rig(roll_deg=10.0)
    b = hs.measure_bend(base.Anatomy(), r, "Left", "Middle",
                        driver=hs.DRIVER_ANATOMICAL)
    assert b["driver_version"] == hs.DRIVER_VERSION
    assert "axis_local" not in b and "curl_full_deg" not in b
    hs._pose_digit(base.Anatomy(), r, "Left", "Middle", 1.0, b)
    bone = r.pose.bones.get("LeftMiddleProximal")
    assert bone.rotation_euler[0] == pytest.approx(math.radians(60.0))


def test_a_digit_without_a_native_table_is_refused_not_given_the_generic_one(
        rig):
    r = rig(digits=("Index", "Middle", "Little", "Spur"))
    b = hs.measure_bend(base.Anatomy(digits=("Thumb", "Index", "Middle",
                                             "Little", "Spur")), r, "Left",
                        "Spur", driver=hs.DRIVER_NATIVE)
    assert hs.is_unmeasured(b)
    assert "no native curl table" in b["reason"]
    assert "curl_full_deg" not in b and "axis_local" not in b


def test_native_thumb_turns_ip_and_dip_about_the_palm_normal(rig):
    r = rig()
    anat = base.Anatomy()
    thumb_bend = {"axis": "X", "sign": 1.0,
                  "finger_side_dir": [-1.0, 0.0, 0.0],
                  "driver": hs.DRIVER_NATIVE}
    frame_info = {"frame": {"F": (0, 1, 0), "S": (1, 0, 0), "N": N},
                  "margin_mm": 10.0}
    out = hs._native_thumb(anat, r, "Left", "Thumb", thumb_bend, frame_info)
    assert not hs.is_unmeasured(out), out
    assert set(out["axis_local"]) == {"LeftThumbIntermediate",
                                      "LeftThumbDistal"}   # proximal stays
    for name in out["axis_local"]:
        world = _world_axis(out["axis_local"][name], 0.0)
        # +N carries the tip (+Y from the pivot) toward -X = the fingers
        assert world == pytest.approx(N)
    assert out["thumb_joint_axes"]["Intermediate"] == "palm normal"
    assert out["curl_full_deg"] == hs.NATIVE_THUMB_FIST_DEG
    assert out["curl_caps_deg"] == hs.NATIVE_THUMB_LIMIT_DEG


def test_native_thumb_flips_the_normal_when_the_fingers_are_on_the_other_side(
        rig):
    r = rig()
    bend = {"axis": "X", "sign": 1.0, "finger_side_dir": [1.0, 0.0, 0.0]}
    frame_info = {"frame": {"F": (0, 1, 0), "S": (1, 0, 0), "N": N},
                  "margin_mm": 10.0}
    out = hs._native_thumb(base.Anatomy(), r, "Left", "Thumb", bend,
                           frame_info)
    world = _world_axis(out["axis_local"]["LeftThumbDistal"], 0.0)
    assert world == pytest.approx((0.0, 0.0, -1.0))


def test_native_thumb_without_a_finger_side_direction_is_refused(rig):
    out = hs._native_thumb(base.Anatomy(), rig(), "Left", "Thumb",
                           {"axis": "X", "sign": 1.0},
                           {"frame": {"N": N}, "margin_mm": 10.0})
    assert hs.is_unmeasured(out) and "finger-side" in out["reason"]


def test_summary_records_native_version_hinge_and_table_provenance(
        rig, monkeypatch):
    monkeypatch.setenv(hs.DRIVER_ENV, hs.DRIVER_NATIVE)
    r = rig(roll_deg=10.0)
    bends = {("Left", d): hs.measure_bend(base.Anatomy(), r, "Left", d)
             for d in ("Index", "Middle")}
    out = hs.driver_summary(bends, "hand.curl_graded")
    assert out["version"] == "hand-curl-driver/3"
    assert out["mode"] == hs.DRIVER_NATIVE
    assert out["curl_table_source"] == hs.NATIVE_TABLE_SOURCE
    row = out["sweeps"]["hand.curl_graded"]["Left.Middle"]
    assert row["hinge_model"].startswith("elected axis, palm-normal")
    assert row["curl_full_deg"] == bends[("Left", "Middle")]["curl_full_deg"]
    assert "LeftMiddleProximal" in row["palm_normal_removed"]
    assert "axis_local" not in row              # vectors stay out of the facts
