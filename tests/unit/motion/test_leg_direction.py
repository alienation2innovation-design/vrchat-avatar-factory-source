import pytest

from tests.unit.motion.leg_twist_fixture import with_twist

from factory.motion import leg_direction as L


def sample(shin=None):
    return {"frame": "pelvis_rotation_local_metres", "thigh_local": [0, -1, 0], "shin_local": shin or [0, -1, -1]}


def limits(**over):
    return {"hinge_axis": [1, 0, 0], "max_off_axis_deg": 10, "max_out_of_plane_deg": 10, "reliable_bend_deg": 20, "reversal_tolerance_deg": 3, "min_signed_flexion_deg": 0, "max_signed_flexion_deg": 140, "direction_min_bend_deg": 1, **over}


def solved(chain, knee, achieved=None):
    """The solver record a capture keeps for one knee: requested, achieved, residual, status, and what it measured (the unsigned three-point angle, not the validator's signed reading)."""
    got = knee if achieved is None else achieved
    return {"chain": chain, "joint": "knee", "measure": "unsigned_three_point", "requested_deg": knee, "achieved_deg": got, "residual_deg": abs(got - knee), "status": "REACHED"}


def profile():
    return {"schema": L.PROFILE_SCHEMA, "author": "fixture-author", "required_samples": {"Left": ["pose:knee45"]}, "chains": {"Left": limits()},
            "sample_targets": {"pose:knee45": {"Left": {"knee_flexion_deg": 45}}}, "target_tolerance_deg": 1.0}


def capture(shin=None):
    from tests.unit.motion.leg_twist_fixture import with_twist
    return with_twist({"poses": [{"pose": "knee45", "leg_motion": {"Left": sample(shin)}, "solve": [solved("Left", 45)]}]})


def test_equal_scalar_angle_cannot_hide_sideways_or_backward_bend():
    good = L.measure(sample(), [1, 0, 0], 1)
    side = L.measure(sample([1, -1, 0]), [1, 0, 0], 1)
    back = L.measure(sample([0, -1, 1]), [1, 0, 0], 1)
    assert good["flexion_deg"] == pytest.approx(side["flexion_deg"]) == pytest.approx(back["flexion_deg"])
    assert good["signed_flexion_deg"] == pytest.approx(45)
    assert back["signed_flexion_deg"] == pytest.approx(-45)
    assert side["off_axis_deg"] == pytest.approx(90)
    assert L.assess(capture(), profile(), ["Left"])["status"] == "PASS"
    for s in ([1, -1, 0], [0, -1, 1]):
        assert L.assess(capture(s), profile(), ["Left"])["status"] == "FAIL"


def test_custom_hinge_is_explicit_and_not_world_axis_or_bad_bind_inference():
    p = profile()
    p["chains"]["Left"]["hinge_axis"] = [0, 0, 1]
    assert L.assess(capture([1, -1, 0]), p, ["Left"])["status"] == "PASS"
    assert L.assess(capture(), None, ["Left"])["status"] == "UNVERIFIED"


@pytest.mark.parametrize("bad", [[0, 0, 0], [float('nan'), 1, 0], [float('inf'), 0, 1], [True, 0, 1], [0, 1]])
def test_invalid_geometry_is_not_a_pass(bad):
    assert L.assess(capture(bad), profile(), ["Left"])["status"] == "UNVERIFIED"


def test_straight_pose_has_no_bend_plane_and_does_not_verify_one():
    r = L.measure(sample([0, -1, 0]), [1, 0, 0], 1)
    assert r["off_axis_deg"] is None and r["signed_flexion_deg"] is None
    assert L.assess(capture([0, -1, 0]), profile(), ["Left"])["status"] == "UNVERIFIED"


@pytest.mark.parametrize("change", ["missing_side", "missing_pose", "duplicate", "no_limits", "empty_required", "hinge_parallel"])
def test_incomplete_contract_or_samples_are_unverified(change):
    c, p = capture(), profile()
    if change == "missing_side": c["poses"][0]["leg_motion"] = {}
    if change == "missing_pose": c["poses"] = []
    if change == "duplicate": c["poses"] *= 2
    if change == "no_limits": del p["chains"]["Left"]["max_off_axis_deg"]
    if change == "empty_required": p["required_samples"] = {"Left": []}
    if change == "hinge_parallel": p["chains"]["Left"]["hinge_axis"] = [0, -1, 0]
    assert L.assess(with_twist(c), p, ["Left"])["status"] == "UNVERIFIED"


def test_transition_frame_is_checked_and_required_frames_cannot_be_skipped():
    c, p = capture(), profile()
    p["required_samples"]["Left"] += ["frame:0", "frame:1"]
    c["transition"] = [{"frame": 0, "leg_motion": {"Left": sample([1, -1, 0])}},
                       {"frame": 1, "leg_motion": {"Left": sample()}}]
    assert L.assess(with_twist(c), p, ["Left"])["status"] == "FAIL"
    c["transition"].pop()
    assert L.assess(with_twist(c), p, ["Left"])["status"] != "PASS"


def test_scale_does_not_change_direction_measurement():
    a = L.measure(sample(), [1, 0, 0], 1)
    s = sample()
    for k in ("thigh_local", "shin_local"):
        s[k] = [v * .001 for v in s[k]]
    b = L.measure(s, [1, 0, 0], 1)
    assert b == pytest.approx(a)


@pytest.mark.parametrize("frame", [None, "world", "upper_leg_rotation_local_metres"])
def test_unknown_or_thigh_relative_frame_cannot_hide_whole_leg_twist(frame):
    c = capture()
    c["poses"][0]["leg_motion"]["Left"]["frame"] = frame
    assert L.assess(with_twist(c), profile(), ["Left"])["status"] == "UNVERIFIED"


def test_different_intended_pose_requires_its_own_independent_expectation():
    c, p = capture([1, -1, 0]), profile()
    assert L.assess(with_twist(c), p, ["Left"])["status"] == "FAIL"
    p["chains"]["Left"]["samples"] = {"pose:knee45": {"hinge_axis": [0, 0, 1]}}
    assert L.measure(c["poses"][0]["leg_motion"]["Left"], [0, 0, 1], 1)["off_axis_deg"] < 1
    assert L.assess(with_twist(c), p, ["Left"])["status"] == "PASS"


def test_custom_chain_declaration_cannot_remove_a_declared_humanoid_side():
    comp = {"parts": [{"id": "limbs", "selector": {"bones": [s+k for s in ("Left", "Right") for k in ("UpperLeg", "LowerLeg", "Foot")]},
                       "leg_motion": {"chains": ["Left", "extra"]}}]}
    assert L.derived_obligations(comp)[0]["needs"]["chains"] == ["Left", "Right", "extra"]


def test_a_real_angled_thigh_is_measured_against_the_declared_axis_not_refused():
    """A rest thigh is about 6 degrees off a lateral hinge on a real rig.  Requiring exact perpendicularity made every real sample UNVERIFIED."""
    import math
    t = math.radians(6)
    thigh = [math.sin(t), 0.0, -math.cos(t)]                        # angled outward; hinge is lateral x
    back = L.measure({"frame": "pelvis_rotation_local_metres", "thigh_local": thigh, "shin_local": [math.sin(t) * .7, .7, -math.cos(t) * .7]}, [1, 0, 0], 2)
    assert back["signed_flexion_deg"] is not None and back["off_axis_deg"] < 1.0
    side = L.measure({"frame": "pelvis_rotation_local_metres", "thigh_local": thigh, "shin_local": [.7, 0.0, -.7]}, [1, 0, 0], 2)
    assert side["off_axis_deg"] > 80                                # the same bend angle sideways is still caught


def test_a_thigh_along_the_declared_axis_has_no_hinge_and_never_passes():
    with pytest.raises(ValueError):
        L.measure({"frame": "pelvis_rotation_local_metres", "thigh_local": [1, 0, .1], "shin_local": [0, 1, 0]}, [1, 0, 0], 2)


# =========================================================================== v2: projected axis, reversed knees, low-bend ambiguity, sideways folds
import math  # noqa: E402


def angled(thigh_out_deg, bend_deg, sideways_deg=0.0):
    """Thigh angled outward from straight down; the shin bends backward by bend_deg, then swings sideways_deg out of the hinge plane.  Forward is +z; the shin goes -z."""
    t = math.radians(thigh_out_deg); b = math.radians(bend_deg); o = math.radians(sideways_deg)
    u = [math.sin(t), -math.cos(t), 0.0]
    h = [math.cos(t), math.sin(t), 0.0]
    back = [0.0, 0.0, -1.0]
    v = [math.cos(o) * (math.cos(b) * u[i] + math.sin(b) * back[i]) + math.sin(o) * h[i] for i in range(3)]
    return {"frame": "pelvis_rotation_local_metres", "thigh_local": u, "shin_local": v}


@pytest.mark.parametrize("thigh", [0.0, 6.0, 20.0, -20.0, 25.0])
def test_projected_axis_reads_a_clean_hinge_the_same_at_any_thigh_angle(thigh):
    r = L.measure(angled(thigh, 60), [1, 0, 0], 1)
    assert abs(r["signed_flexion_deg"]) == pytest.approx(60, abs=1e-6) and r["off_axis_deg"] == pytest.approx(0, abs=1e-6) and r["out_of_plane_deg"] == pytest.approx(0, abs=1e-6)
    assert r["thigh_to_declared_hinge_deg"] == pytest.approx(90 - abs(thigh), abs=1e-6)


def test_the_sign_is_the_same_on_a_mirrored_leg_when_the_hinge_is_declared_once():
    a, b = angled(10, 60), angled(-10, 60)
    assert L.measure(a, [1, 0, 0], 1)["signed_flexion_deg"] == pytest.approx(L.measure(b, [1, 0, 0], 1)["signed_flexion_deg"], abs=1e-6)


def _sign():
    """The sign the measure gives to a backward bend of angled(): which way is 'backward' for the hinge declared in these tests."""
    return 1 if L.measure(angled(0, 60), [1, 0, 0], 1)["signed_flexion_deg"] > 0 else -1


def lim(**over):
    return limits(**({"hinge_axis": [_sign(), 0, 0]} | over))


def test_a_reversed_knee_fails_at_any_bend_even_where_the_plane_is_ambiguous():
    for bend in (-8, -30, -90):
        r = L.measure(angled(6, bend), lim()["hinge_axis"], 1)
        assert r["signed_flexion_deg"] == pytest.approx(bend, abs=1e-6) and L.classify(r, lim())[0] == "FAIL" and "reversed" in L.classify(r, lim())[1]
    small = L.measure(angled(6, -2), lim()["hinge_axis"], 1)
    assert L.classify(small, lim())[0] == "AMBIGUOUS"                                    # inside the tolerance


def test_a_small_bend_with_a_small_fixed_offset_is_ambiguous_not_a_pass_and_not_a_fail():
    r = L.measure(angled(6, 8, sideways_deg=4), lim()["hinge_axis"], 1)
    assert r["off_axis_deg"] > 25                                                        # the plane reading blows up: the v1 failure
    assert r["out_of_plane_deg"] == pytest.approx(4, abs=1e-6)                           # the actual swing does not
    assert L.classify(r, lim())[0] == "AMBIGUOUS"


def test_a_sideways_fold_fails_at_a_large_bend_and_at_a_small_one():
    big = L.measure(angled(6, 60, sideways_deg=40), lim()["hinge_axis"], 1)
    assert L.classify(big, lim()) == ("FAIL", "shin swings sideways, out of the hinge plane")
    pure = {"frame": "pelvis_rotation_local_metres", "thigh_local": [0, -1, 0], "shin_local": [1, -1, 0]}
    assert L.classify(L.measure(pure, lim()["hinge_axis"], 1), lim())[0] == "FAIL"
    tilt = L.measure(angled(6, 60, sideways_deg=9), lim()["hinge_axis"], 1)              # within the swing limit, and its plane is over the tilt limit
    assert tilt["out_of_plane_deg"] < 10 and tilt["off_axis_deg"] > 10 and L.classify(tilt, lim())[1] == "bend plane tilted away from the hinge"


def test_a_clean_bend_above_the_reliable_range_passes_and_only_then():
    assert L.classify(L.measure(angled(6, 45), lim()["hinge_axis"], 1), lim())[0] == "PASS"
    assert L.classify(L.measure(angled(6, 19), lim()["hinge_axis"], 1), lim())[0] == "AMBIGUOUS"
    assert L.classify(L.measure(angled(6, 21), lim()["hinge_axis"], 1), lim())[0] == "PASS"


def _prof(knee=60, **over):
    return {"schema": L.PROFILE_SCHEMA, "required_samples": {"Left": ["pose:a"]}, "chains": {"Left": lim()},
            "sample_targets": {"pose:a": {"Left": {"knee_flexion_deg": knee}}}, "target_tolerance_deg": 1.0, **over}


def test_a_required_sample_that_is_ambiguous_leaves_the_check_unverified():
    c = {"poses": [{"pose": "a", "leg_motion": {"Left": angled(6, 8)}, "solve": [solved("Left", 8)]}]}
    r = L.assess(with_twist(c), _prof(knee=8), ["Left"])
    assert r["status"] == "UNVERIFIED" and r["failures"] == [] and r["ambiguous"] == ["pose:a/Left"]


def test_every_transition_frame_counts_when_the_profile_says_so():
    good = {"pose": "a", "leg_motion": {"Left": angled(6, 60)}, "solve": [solved("Left", 60)]}
    p = _prof(assess_all_transition_frames=True)
    assert L.assess(with_twist({"poses": [good]}), p, ["Left"])["status"] == "UNVERIFIED"            # no transition at all
    low = {"frame": 0, "leg_motion": {"Left": angled(6, 5)}}                             # passing through straight does not block
    assert L.assess(with_twist({"poses": [good], "transition": [low]}), p, ["Left"])["status"] == "PASS"
    rev = {"frame": 1, "leg_motion": {"Left": angled(6, -30)}}
    r = L.assess(with_twist({"poses": [good], "transition": [low, rev]}), p, ["Left"])
    assert r["status"] == "FAIL" and "frame:1/Left: reversed knee" in r["failures"]


def test_the_historical_profile_is_not_assessed_by_this_validator():
    old = {"schema": L.HISTORICAL_SCHEMA, "required_samples": ["pose:a"], "chains": {"Left": lim()}}
    r = L.assess({"poses": [{"pose": "a", "leg_motion": {"Left": angled(6, 60)}}]}, old, ["Left"])
    assert r["status"] == "UNVERIFIED" and "history" in r["problems"][0]


def test_a_limit_missing_from_the_profile_is_never_defaulted():
    p = _prof(); del p["chains"]["Left"]["reliable_bend_deg"]
    r = L.assess({"poses": [{"pose": "a", "leg_motion": {"Left": angled(6, 60)}}]}, p, ["Left"])
    assert r["status"] == "UNVERIFIED" and "reliable_bend_deg" in r["problems"][0]


def test_a_thigh_near_the_declared_axis_is_refused_rather_than_read():
    with pytest.raises(ValueError):
        L.measure(angled(45, 60), [1, 0, 0], 1)
