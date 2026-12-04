"""`factory.limbs.arm_reference_verify.verify`: reads back what the Unity side actually wrote for the exact
successor and checks it against the avatar's OWN declared calibration record -- a file existing or a call
happening is never enough on its own."""
from factory.limbs import arm_reference_verify as V

CAL = {"roll_left_deg": 18.7, "roll_right_deg": -17.1, "tolerance_deg": 3.0}

HUMAN = [{"human": "LeftEye", "bone": "LeftEye"}, {"human": "RightEye", "bone": "RightEye"}, {"human": "LeftUpperArm", "bone": "LeftUpperArm"}]

GOOD_TPOSE = {"tpose": True, "stale": False, "bones": 67, "applied_roll_deg": {"Left": 18.7, "Right": -17.1}, "human": list(HUMAN)}

GOOD_ROUNDTRIP = {"schema": "af-humanoid-roundtrip/1", "result": "PASS", "problems": [],
                  "table": [{"bone": b, "rotation_deg": 0.0, "moved_mm": 0.0} for b in sorted(V.REQUIRED_ROUNDTRIP_BONES)]}

BEFORE = [{"bone": "LeftUpperArm", "world_rot": [0.0, 0.0, 0.0, 1.0]}]
AFTER = [{"bone": "LeftUpperArm", "world_rot": [0.02, 0.3, 0.0, 0.95]}]


def test_happy_path_is_ok():
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=GOOD_ROUNDTRIP, imported_frames=BEFORE, applied_frames=AFTER)
    assert r["ok"], r["problems"]


def test_no_calibration_declared_is_never_silently_ok_isolation():
    """A product with no `arm_reference` record (e.g. a different avatar) must never be treated as verified --
    the chain itself must not call this at all for such a product (see test_ship_finish_chain.py), and if it
    somehow were called, this must refuse rather than default to lord-z's numbers."""
    r = V.verify(None, GOOD_TPOSE, HUMAN)
    assert not r["ok"]
    assert V.PROBLEM_NO_CALIBRATION in r["problems"]
    r2 = V.verify({}, GOOD_TPOSE, HUMAN)
    assert not r2["ok"]


def test_tpose_flag_false_fails_even_if_roll_numbers_look_right():
    """A mocked/forged roll block with AF_TPOSE never having actually taken effect must not pass."""
    bad = {**GOOD_TPOSE, "tpose": False}
    r = V.verify(CAL, bad, HUMAN)
    assert not r["ok"]
    assert V.PROBLEM_NOT_TPOSE in r["problems"]


def test_stale_flag_true_fails():
    bad = {**GOOD_TPOSE, "stale": True}
    r = V.verify(CAL, bad, HUMAN)
    assert not r["ok"]
    assert V.PROBLEM_STALE in r["problems"]


def test_lost_calibration_wrong_roll_value_fails():
    bad = {**GOOD_TPOSE, "applied_roll_deg": {"Left": 0.0, "Right": 0.0}}
    r = V.verify(CAL, bad, HUMAN)
    assert not r["ok"]
    assert any(V.PROBLEM_ROLL_WRONG in p for p in r["problems"])


def test_lost_calibration_missing_side_fails():
    bad = {**GOOD_TPOSE, "applied_roll_deg": {"Left": 18.7}}
    r = V.verify(CAL, bad, HUMAN)
    assert not r["ok"]
    assert any(V.PROBLEM_ROLL_MISSING in p for p in r["problems"])


def test_roll_within_tolerance_still_passes():
    close = {**GOOD_TPOSE, "applied_roll_deg": {"Left": 17.0, "Right": -18.0}}
    r = V.verify(CAL, close, HUMAN)
    assert r["ok"], r["problems"]


def test_preserved_eye_mapping_changed_fails():
    """The eye-mapping fix LordZShip.Build made must survive recover_arm_reference untouched."""
    changed_human = [{"human": "LeftEye", "bone": "LeftEar1"}, {"human": "RightEye", "bone": "RightEye"}, {"human": "LeftUpperArm", "bone": "LeftUpperArm"}]
    bad = {**GOOD_TPOSE, "human": changed_human}
    r = V.verify(CAL, bad, HUMAN)
    assert not r["ok"]
    assert any(V.PROBLEM_HUMAN_CHANGED in p for p in r["problems"])


def test_both_human_snapshots_empty_is_not_silently_preserved():
    """Two empty lists are trivially equal; that must not read as 'preserved' -- it means nobody measured it."""
    r = V.verify(CAL, {**GOOD_TPOSE, "human": []}, [])
    assert not r["ok"]
    assert any(V.PROBLEM_HUMAN_CHANGED in p for p in r["problems"])


def test_fresh_roundtrip_failure_fails_verification():
    bad_rt = {"schema": "af-humanoid-roundtrip/1", "result": "FAIL", "problems": ["LeftUpperArm 9.1 deg > 5.0"]}
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=bad_rt)
    assert not r["ok"]
    assert any(V.PROBLEM_ROUNDTRIP in p for p in r["problems"])


def test_roll_declared_applied_but_bone_never_actually_moved_fails():
    """A record that CLAIMS the roll applied, but the bone's own world rotation is bit-identical to the raw
    bind: the number was written, nothing was actually rotated."""
    same_before_after = [{"bone": "LeftUpperArm", "world_rot": [0.0, 0.0, 0.0, 1.0]}]
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, imported_frames=same_before_after, applied_frames=same_before_after)
    assert not r["ok"]
    assert any(V.PROBLEM_NO_ROTATION_CHANGE in p for p in r["problems"])


def test_missing_roundtrip_and_frames_does_not_fail_only_on_their_absence():
    """roundtrip/imported_frames/applied_frames are optional inputs; omitting them must not itself be a failure
    (callers that genuinely cannot measure them yet should not be blocked by this function alone)."""
    r = V.verify(CAL, GOOD_TPOSE, HUMAN)
    assert r["ok"], r["problems"]


def test_human_mapping_lost_by_the_reimport_itself_fails():
    """A before-only snapshot (the pre-existing `human` / `human_before` check) cannot see a mapping change
    caused BY TPoseSkeleton.cs's own SaveAndReimport. human_after_reimport, read back fresh from the importer
    after that reimport, must catch it even though human_before == tpose_skeleton['human'] agree."""
    dropped_eye = [{"human": "RightEye", "bone": "RightEye"}, {"human": "LeftUpperArm", "bone": "LeftUpperArm"}]
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, human_after_reimport=dropped_eye)
    assert not r["ok"]
    assert any(V.PROBLEM_HUMAN_CHANGED_BY_REIMPORT in p for p in r["problems"])


def test_human_mapping_preserved_by_reimport_passes():
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=GOOD_ROUNDTRIP, human_after_reimport=list(HUMAN))
    assert r["ok"], r["problems"]


def test_human_after_reimport_empty_is_not_silently_preserved():
    """An empty post-reimport snapshot must read as unmeasured, not as 'nothing changed'."""
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, human_after_reimport=[])
    assert not r["ok"]
    assert any(V.PROBLEM_HUMAN_CHANGED_BY_REIMPORT in p for p in r["problems"])


def test_human_after_reimport_omitted_does_not_fail_only_on_absence():
    """Older callers/replays that have no human_after_reimport field at all must not be penalized for its
    absence -- only an actually-measured, changed/empty value should fail."""
    r = V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=GOOD_ROUNDTRIP)
    assert r["ok"], r["problems"]


def test_a_declared_forearm_roll_must_have_been_applied_and_an_undeclared_one_changes_nothing():
    """2026-11-19 (lord-z-ship-z4o): a candidate record may also declare the forearm's reference roll.  What Unity reports as applied must match it; a record that
    declares none behaves exactly as before, whatever the report holds."""
    cal = {**CAL, "lower_roll_left_deg": -15.4, "lower_roll_right_deg": 16.76}
    good = {**GOOD_TPOSE, "applied_lower_roll_deg": {"Left": -15.4, "Right": 16.76}}
    assert V.verify(cal, good, HUMAN, roundtrip=GOOD_ROUNDTRIP, imported_frames=BEFORE, applied_frames=AFTER)["ok"]
    for bad in ({**GOOD_TPOSE}, {**GOOD_TPOSE, "applied_lower_roll_deg": {"Left": -15.4}}, {**GOOD_TPOSE, "applied_lower_roll_deg": {"Left": 0.0, "Right": 0.0}}):
        r = V.verify(cal, bad, HUMAN, roundtrip=GOOD_ROUNDTRIP, imported_frames=BEFORE, applied_frames=AFTER)
        assert not r["ok"] and any("applied_lower_roll_deg" in p for p in r["problems"])
    assert V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=GOOD_ROUNDTRIP, imported_frames=BEFORE, applied_frames=AFTER)["ok"]


def test_a_roundtrip_pass_without_every_limb_row_is_not_a_verification():
    """Codex review R1 (2026-11-20): PASS over a short or empty table used to be accepted as verified"""
    legs = {b for b in V.REQUIRED_ROUNDTRIP_BONES if "Leg" in b or "Foot" in b}
    for dropped in ({"LeftLowerLeg"}, legs, set(V.REQUIRED_ROUNDTRIP_BONES)):
        rt = {**GOOD_ROUNDTRIP, "table": [r for r in GOOD_ROUNDTRIP["table"] if r["bone"] not in dropped]}
        r = V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=rt, imported_frames=BEFORE, applied_frames=AFTER)
        assert not r["ok"]
        assert any(V.PROBLEM_ROUNDTRIP_INCOMPLETE in p and all(b in p for b in dropped) for p in r["problems"]), r["problems"]
    no_table = {"schema": "af-humanoid-roundtrip/1", "result": "PASS", "problems": []}
    assert not V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=no_table)["ok"]
    unmeasured = {**GOOD_ROUNDTRIP, "table": [({**r, "moved_mm": None} if r["bone"] == "RightHand" else r) for r in GOOD_ROUNDTRIP["table"]]}
    assert not V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=unmeasured)["ok"]
    assert V.verify(CAL, GOOD_TPOSE, HUMAN, roundtrip=GOOD_ROUNDTRIP, imported_frames=BEFORE, applied_frames=AFTER)["ok"]       # the complete control still passes
