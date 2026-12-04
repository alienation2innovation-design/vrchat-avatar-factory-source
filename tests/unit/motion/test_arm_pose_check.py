"""factory.motion.arm_pose_check: a pose counts only as the movement its captured bones show (whole-arm plan 2026-11-08, step 2).  Negative fixtures first: each is a capture that a label-trusting reader
would have accepted."""
import math

from factory.motion import arm_pose_check as APC


def _bones(left_dir, right_dir=None, elbow=0.0, clav_up=0.0):
    """A minimal skeleton facing +z: Left side at -x.  left_dir / right_dir are (elevation, azimuth) in degrees for the upper arm."""
    right_dir = right_dir or left_dir
    b = {}
    for side, sx in (("Left", -1.0), ("Right", 1.0)):
        el, az = left_dir if side == "Left" else right_dir
        sh = [sx * 0.05, 1.40, 0.0]
        ua = [sx * 0.20, 1.40 + 0.15 * math.sin(math.radians(clav_up)), 0.0]
        e, a = math.radians(el), math.radians(az)
        d = [sx * math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)]
        la = [ua[i] + 0.28 * d[i] for i in range(3)]
        # forearm bent in the vertical plane through the upper arm by `elbow` degrees
        up = [0.0, 1.0, 0.0]
        perp = [up[i] - d[1] * d[i] for i in range(3)]
        n = math.sqrt(sum(x * x for x in perp)) or 1.0
        perp = [x / n for x in perp]
        f = [math.cos(math.radians(elbow)) * d[i] + math.sin(math.radians(elbow)) * perp[i] for i in range(3)]
        ha = [la[i] + 0.25 * f[i] for i in range(3)]
        b.update({side + "Shoulder": sh, side + "UpperArm": ua, side + "LowerArm": la, side + "Hand": ha})
    return b


REST = {"name": "rest", "family": "rest", "bones": _bones((-45.0, 0.0))}


def _one(row):
    return next(p for p in APC.check_rows([REST, row])["poses"] if p["name"] == row["name"])


def test_a_forward_label_that_moved_backward_is_invalid():
    p = _one({"name": "tpose_forward", "bones": _bones((10.0, -60.0))})          # v1 naming, no target: the family rule still applies
    assert p["state"] == "INVALID_POSE" and "BACKWARD" in p["problems"][0]


def test_a_target_reached_in_the_wrong_direction_is_wrong_direction():
    p = _one({"name": "forward_e0", "family": "forward_reach", "target": {"elevation_deg": 0.0, "azimuth_deg": 75.0}, "bones": _bones((0.0, -75.0))})
    assert p["sides"]["Left"]["target_status"]["azimuth_deg"] == "WRONG_DIRECTION" and not p["valid"]


def test_an_unreached_overhead_target_is_invalid_even_if_labelled_overhead():
    p = _one({"name": "overhead_e85", "family": "overhead", "target": {"elevation_deg": 85.0, "azimuth_deg": 20.0}, "bones": _bones((56.0, 20.0))})
    assert p["sides"]["Left"]["target_status"]["elevation_deg"] == "NOT_REACHED"
    assert any("overhead" in x for x in p["problems"])


def test_cross_body_requires_the_hand_across_the_midline():
    p = _one({"name": "cross_e0", "family": "cross_body", "bones": _bones((0.0, 100.0))})     # azimuth passes the floor but the hand stays outward of the midline
    assert not p["valid"]


def test_one_bad_side_invalidates_the_pose():
    p = _one({"name": "forward_e0", "family": "forward_reach", "target": {"elevation_deg": 0.0, "azimuth_deg": 75.0}, "bones": _bones((0.0, 75.0), right_dir=(0.0, 20.0))})
    assert not p["valid"] and all(x.startswith("Right") for x in p["problems"])


def test_return_to_rest_must_reproduce_rest():
    p = _one({"name": "return_rest", "family": "rest", "bones": _bones((-40.0, 0.0))})
    assert not p["valid"] and "return to rest" in p["problems"][0]
    ok = _one({"name": "return_rest", "family": "rest", "bones": _bones((-45.0, 0.0))})
    assert ok["valid"]


def test_valid_poses_pass_and_measure_back_their_construction():
    rows = [REST,
            {"name": "forward_e0", "family": "forward_reach", "target": {"elevation_deg": 0.0, "azimuth_deg": 75.0}, "bones": _bones((0.0, 75.0))},
            {"name": "lateral_e60", "family": "lateral_raise", "target": {"elevation_deg": 60.0, "azimuth_deg": 0.0}, "bones": _bones((60.0, 0.0))},
            {"name": "overhead_e85", "family": "overhead", "target": {"elevation_deg": 85.0, "azimuth_deg": 20.0}, "bones": _bones((85.0, 20.0))},
            {"name": "cross_e0", "family": "cross_body", "target": {"elevation_deg": 0.0, "azimuth_deg": 120.0}, "bones": _bones((0.0, 150.0))},
            {"name": "backward_e0", "family": "backward_reach", "target": {"elevation_deg": 0.0, "azimuth_deg": -30.0}, "bones": _bones((0.0, -30.0))},
            {"name": "lateral_e0_elbow90", "family": "elbow", "target": {"elevation_deg": 0.0, "azimuth_deg": 0.0, "elbow_deg": 90.0}, "bones": _bones((0.0, 0.0), elbow=90.0)}]
    out = APC.check_rows(rows)
    bad = {p["name"]: p["problems"] for p in out["poses"] if not p["valid"]}
    assert set(bad) == {"cross_e0"}      # 150 against a 120 target is NOT_REACHED: a target is a target, even when the family rule holds
    fwd = next(p for p in out["poses"] if p["name"] == "forward_e0")
    assert abs(fwd["sides"]["Left"]["azimuth_deg"] - 75.0) < 0.01 and abs(fwd["sides"]["Right"]["azimuth_deg"] - 75.0) < 0.01
    el = next(p for p in out["poses"] if p["name"] == "lateral_e0_elbow90")
    assert abs(el["sides"]["Left"]["elbow_deg"] - 90.0) < 0.01


def test_no_rest_row_is_unverified_not_valid():
    out = APC.check_rows([{"name": "forward_e0", "bones": _bones((0.0, 75.0))}])
    assert out["summary"]["state"] == "UNVERIFIED" and out["poses"] == []


def _with_hand(b, side, roll_deg=0.0, swing_deg=0.0):
    """Add finger bones to a _bones() skeleton: the palm width rotated roll_deg about the forearm; the hand swung swing_deg about the upper arm (both 0 = the base)."""
    import numpy as np
    def rot(v, axis, deg):
        axis = np.array(axis) / np.linalg.norm(axis); v = np.array(v); t = math.radians(deg)
        return v * math.cos(t) + np.cross(axis, v) * math.sin(t) + axis * (axis @ v) * (1 - math.cos(t))
    b = dict(b)
    ua, la = np.array(b[side + "UpperArm"]), np.array(b[side + "LowerArm"])
    hand = la + rot(np.array(b[side + "Hand"]) - la, la - ua, swing_deg)
    b[side + "Hand"] = list(hand)
    ax = (hand - la) / np.linalg.norm(hand - la)
    ref = [0.0, 1.0, 0.0] if abs(ax[1]) < 0.9 else [0.0, 0.0, 1.0]       # a forearm pointing up (elbow 90 in this fixture) needs another reference
    w = np.cross(ax, ref); w = w / np.linalg.norm(w)
    w = rot(w, ax, roll_deg)
    b[side + "MiddleProximal"] = list(hand + ax * 0.08)
    b[side + "IndexProximal"] = list(hand + ax * 0.07 + w * 0.03)
    b[side + "LittleProximal"] = list(hand + ax * 0.07 - w * 0.03)
    return b


def test_twist_poses_must_actually_turn():
    base = {"name": "L_fwd_elbow90", "family": "combined", "only": "Left", "bones": _with_hand(_bones((0.0, 75.0), elbow=90.0), "Left")}
    good = {"name": "L_fwd_elbow90_ftwist_p10", "family": "twist", "only": "Left", "bones": _with_hand(_bones((0.0, 75.0), elbow=90.0), "Left", roll_deg=80.0)}
    flat = {"name": "L_fwd_elbow90_ftwist_p05", "family": "twist", "only": "Left", "bones": _with_hand(_bones((0.0, 75.0), elbow=90.0), "Left", roll_deg=5.0)}
    swing = {"name": "L_fwd_elbow90_utwist_p10", "family": "twist", "only": "Left", "bones": _with_hand(_bones((0.0, 75.0), elbow=90.0), "Left", swing_deg=60.0)}
    out = {p["name"]: p for p in APC.check_rows([REST, base, good, flat, swing])["poses"]}
    assert out["L_fwd_elbow90_ftwist_p10"]["valid"] and abs(abs(out["L_fwd_elbow90_ftwist_p10"]["sides"]["Left"]["palm_roll_deg"]) - 80.0) < 1.0
    assert not out["L_fwd_elbow90_ftwist_p05"]["valid"]
    assert out["L_fwd_elbow90_utwist_p10"]["valid"] and abs(abs(out["L_fwd_elbow90_utwist_p10"]["sides"]["Left"]["forearm_swing_about_upper_arm_deg"]) - 60.0) < 1.0
