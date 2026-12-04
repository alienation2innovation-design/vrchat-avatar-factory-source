"""The Humanoid round-trip gate covers the legs (2026-11-20).

lord-z-ship-z4p reached a headset with its thighs 7.1 and its shins 9.9 degrees off their bind in the unchanged rest pose (knee 12 mm away): only the arm chain was
gated.  Synthetic PoseDump metas; the numbers of the bad case are the ones measured on that candidate."""
import math

from tools.phase import roundtrip_gate as G


def _q(axis, deg):
    h = math.radians(deg) / 2.0
    n = math.sqrt(sum(a * a for a in axis))
    return [axis[0] / n * math.sin(h), axis[1] / n * math.sin(h), axis[2] / n * math.sin(h), math.cos(h)]


def _meta(thigh_twist=0.0, shin_twist=0.0, knee_shift=(0.0, 0.0, 0.0), forearm_twist=0.0, hips_shift=(0.0, 0.0, 0.0)):
    I = [0.0, 0.0, 0.0, 1.0]
    pos = {"Hips": (0, 0.9, 0)}
    for s, x in (("Left", -1.0), ("Right", 1.0)):
        pos.update({s + "UpperLeg": (x * 0.1, 0.85, 0), s + "LowerLeg": (x * 0.1, 0.45, 0), s + "Foot": (x * 0.1, 0.08, 0),
                    s + "UpperArm": (x * 0.2, 1.35, 0), s + "LowerArm": (x * 0.45, 1.35, 0), s + "Hand": (x * 0.7, 1.35, 0)})
    bind = {b: {"pos": list(p), "rot": I} for b, p in pos.items()}
    rot = {b: I for b in pos}
    bones = {b: [p[i] + (hips_shift[i] if (b == "Hips" or "Leg" in b or "Foot" in b) else 0.0) for i in range(3)] for b, p in pos.items()}     # the lower body rides with the hips
    for s, sg in (("Left", 1.0), ("Right", -1.0)):
        rot[s + "UpperLeg"] = _q((0, -1, 0), sg * thigh_twist)
        rot[s + "LowerLeg"] = _q((0, -1, 0), sg * shin_twist)
        bones[s + "LowerLeg"] = [bones[s + "LowerLeg"][i] + knee_shift[i] for i in range(3)]
        rot[s + "LowerArm"] = _q((-sg, 0, 0), forearm_twist)
    return {"bind": bind, "poses": [{"name": "rest", "rot": rot, "bones": bones}]}


def test_a_clean_round_trip_passes_and_reports_arms_and_legs():
    r = G.check_dump(_meta())
    assert r["result"] == "PASS" and {"LeftUpperLeg", "RightLowerLeg", "LeftFoot", "LeftLowerArm"} <= {x["bone"] for x in r["table"]}


def test_twisted_legs_fail_with_their_sign_even_when_the_arms_are_clean():
    r = G.check_dump(_meta(thigh_twist=-6.76, shin_twist=-9.56, knee_shift=(0.009, 0.0, -0.008)))      # the z4p reading
    assert r["result"] == "FAIL"
    assert any("LeftUpperLeg rotated 6.76" in p for p in r["problems"]) and any("RightLowerLeg rotated 9.56" in p for p in r["problems"])
    assert any("LeftLowerLeg moved" in p for p in r["problems"])
    row = {x["bone"]: x for x in r["table"]}
    assert row["LeftUpperLeg"]["signed_twist_deg"] == -6.76 and row["RightUpperLeg"]["signed_twist_deg"] == 6.76      # mirrored, signed
    assert not [p for p in r["problems"] if "Arm" in p or "Hand" in p]


def test_a_small_leg_twist_passes_and_a_recentred_body_does_not_count_as_leg_movement():
    r = G.check_dump(_meta(thigh_twist=1.28, shin_twist=-0.41, knee_shift=(0.001, 0.0, 0.001), hips_shift=(0.0, 0.02, 0.01)))    # the z4q reading; the hips and legs moved 22 mm together
    assert r["result"] == "PASS", r["problems"]


def test_the_arm_check_is_unchanged():
    r = G.check_dump(_meta(forearm_twist=18.0))
    assert r["result"] == "FAIL" and any("LeftLowerArm rotated 18.00" in p for p in r["problems"])


# ---- Codex review R1 (2026-11-20): a measurement that is not there is refused, never passed ----

LEGS = sorted(G.LEG_BONES)


def _without(meta, bones, where=("bind", "rot", "bones")):
    import copy
    m = copy.deepcopy(meta)
    for b in bones:
        if "bind" in where:
            m["bind"].pop(b, None)
        if "rot" in where:
            m["poses"][0]["rot"].pop(b, None)
        if "bones" in where:
            m["poses"][0]["bones"].pop(b, None)
    return m


def _refused(r, *named):
    assert r["result"] == "FAIL" and r["table"] == [] and r["missing"], r
    assert "nothing was judged" in r["problems"][0]
    for n in named:
        assert any(m.startswith(n + ":") for m in r["missing"]), (n, r["missing"])


def test_the_complete_control_passes_with_twelve_rows():
    r = G.check_dump(_meta())
    assert r["result"] == "PASS" and len(r["table"]) == 12 and r["missing"] == [] and {x["bone"] for x in r["table"]} == G.REQUIRED_BONES


def test_one_missing_leg_bone_refuses():
    _refused(G.check_dump(_without(_meta(), ["LeftLowerLeg"])), "LeftLowerLeg")
    _refused(G.check_dump(_without(_meta(), ["LeftLowerLeg"], where=("bind",))), "LeftLowerLeg")          # the reviewed case: the row removed from bind only


def test_one_whole_leg_missing_refuses():
    _refused(G.check_dump(_without(_meta(), ["RightUpperLeg", "RightLowerLeg", "RightFoot"], where=("bind",))), "RightUpperLeg", "RightLowerLeg", "RightFoot")


def test_all_legs_missing_refuses():
    _refused(G.check_dump(_without(_meta(), LEGS, where=("bind",))), *LEGS)


def test_all_limbs_missing_refuses():
    r = G.check_dump(_without(_meta(), sorted(G.REQUIRED_BONES), where=("bind",)))
    _refused(r, *sorted(G.REQUIRED_BONES))
    _refused(G.check_dump({"bind": {"Hips": {"pos": [0, 0.9, 0], "rot": [0, 0, 0, 1]}}, "poses": [{"name": "rest", "rot": {}, "bones": {}}]}), "LeftHand", "RightFoot", "Hips")


def test_a_missing_round_trip_rotation_or_position_refuses_instead_of_raising():
    _refused(G.check_dump(_without(_meta(), ["RightLowerArm"], where=("rot",))), "RightLowerArm")
    _refused(G.check_dump(_without(_meta(), ["LeftFoot"], where=("bones",))), "LeftFoot")


def test_missing_hips_refuse_because_the_legs_are_measured_against_them():
    _refused(G.check_dump(_without(_meta(), ["Hips"], where=("bind",))), "Hips")
    _refused(G.check_dump(_without(_meta(), ["Hips"], where=("bones",))), "Hips")


def test_unreadable_values_refuse():
    m = _meta()
    m["bind"]["LeftUpperArm"]["rot"] = [0.0, 0.0, 1.0]                    # three numbers are not a rotation
    _refused(G.check_dump(m), "LeftUpperArm")
    m = _meta()
    m["poses"][0]["bones"]["RightFoot"] = [0.1, float("nan"), 0.0]
    _refused(G.check_dump(m), "RightFoot")
    m = _meta()
    m["bind"]["LeftHand"]["pos"] = None
    _refused(G.check_dump(m), "LeftHand")


def test_missing_data_never_hides_behind_good_rows_and_bad_data_still_fails_on_its_numbers():
    twisted = _meta(thigh_twist=-6.76, shin_twist=-9.56)
    assert G.check_dump(twisted)["result"] == "FAIL" and G.check_dump(twisted)["missing"] == []          # complete and bad: judged on its numbers
    _refused(G.check_dump(_without(twisted, LEGS, where=("bind",))), *LEGS)                               # the bad rows removed: refused, not passed
