"""Per-segment forearm twist (factory/limbs/segtwist.py) -- B10 step 1.

The negatives here are readings that WOULD have fooled the aggregate-only
reader: `achieved.forearm_roll_deg` is the SUM of the LowerArm's twist in the
UpperArm and the Hand's twist in the LowerArm, so equal and opposite segment
twists read as an untwisted forearm. B8 shipped exactly that (LowerArm 17.71
deg about its own axis, hand exact, forearm_roll ~0) and the record called the
forearm clean. Real rows: tests/fixtures/limbs/segtwist (provenance.json)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import mechoracle as O
from factory.limbs import mechruntime
from factory.limbs import segtwist as T
from factory.motion import achieved as A

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "segtwist"
B8 = "b8-pose-transforms-excerpt.json"


# --------------------------------------------------------------------------
# a synthetic two-sided arm: bind frames = world, the arm along +/-x
# --------------------------------------------------------------------------

def _row(p, q):
    """p (3,), q (w,x,y,z) -> px,py,pz,qx,qy,qz,qw."""
    return O.q_to_row(np.asarray(p, float), np.asarray(q, float))


def _sign(side):
    return 1.0 if side == "Right" else -1.0


def _chain(side, la_in_ua=None, hand_in_la=None, helper=True, hand=True):
    """World (position, quaternion) per bone. `la_in_ua` / `hand_in_la` are
    wxyz LOCAL rotations (bind frames are world, so local axes are world)."""
    s = _sign(side)
    I = np.array([1.0, 0.0, 0.0, 0.0])
    la_in_ua = I if la_in_ua is None else la_in_ua
    hand_in_la = I if hand_in_la is None else hand_in_la
    sh = (np.array([s * 0.05, 1.4, 0.0]), I)
    ua = (np.array([s * 0.10, 1.4, 0.0]), I)
    la_q = O.qmul(ua[1], la_in_ua)
    la = (ua[0] + O.qrot(ua[1], [s * 0.30, 0.0, 0.0]), la_q)
    h_q = O.qmul(la_q, hand_in_la)
    out = {"Shoulder": sh, "UpperArm": ua, "LowerArm": la}
    if hand:
        out["Hand"] = (la[0] + O.qrot(la_q, [s * 0.25, 0.0, 0.0]), h_q)
    if helper:
        # the aim helper at the elbow, keeping the upper arm's roll: its world
        # rotation is the swing-only frame, here the UpperArm's
        out["Helper"] = (la[0], ua[1])
    return out


def _dump(poses, helper=True, hand=True):
    """poses: [(label, {side: {"la_in_ua": q, "hand_in_la": q}})]; the rest
    row is prepended."""
    bones, slots = [], {}
    for side in T.SIDES:
        for role in ("Shoulder", "UpperArm", "LowerArm", "Hand", "Helper"):
            if role == "Helper" and not helper or role == "Hand" and not hand:
                continue
            name = T.HELPER_PATTERN.format(side=side) if role == "Helper" else side + role
            path = {"Shoulder": "Root/%s" % name, "UpperArm": "Root/%sShoulder/%s" % (side, name),
                    "LowerArm": "Root/%sShoulder/%sUpperArm/%s" % (side, side, name),
                    "Hand": "Root/%sShoulder/%sUpperArm/%sLowerArm/%s" % (side, side, side, name),
                    "Helper": "Root/%sShoulder/%sUpperArm/%sLowerArm/%s" % (side, side, side, name)}[role]
            bones.append({"name": name, "path": path, "_side": side, "_role": role})
            if role != "Helper":
                slots[side + role] = name

    def row(src, label, spec):
        chains = {side: _chain(side, helper=helper, hand=hand, **(spec.get(side) or {})) for side in T.SIDES}
        r = {"source": src, "transforms": [_row(*chains[b["_side"]][b["_role"]]) for b in bones]}
        if src == "rest":
            r["case"] = "bind.imported"
        else:
            r["sweep"] = label
            r["case"] = "play_mode"
        return r

    rows = [row("rest", None, {})] + [row("sweep", lab, spec) for lab, spec in poses]
    return {"schema": T.POSE_TRANSFORMS_SCHEMA, "humanoid_slots": slots,
            "bones": [{"name": b["name"], "path": b["path"]} for b in bones], "poses": rows}


def _twist_about_forearm(side, anat_deg):
    """A local rotation that is `anat_deg` of PRONATION on that side (the
    algebraic angle about the bind forearm axis f = (s, 0, 0) is s * anat)."""
    s = _sign(side)
    return O.qaxis([s, 0.0, 0.0], s * anat_deg)


def _pose(doc, label):
    return next(p for p in T.seg_twist(doc)["poses"] if p["label"] == label)["sides"]


def _achieved(doc, label):
    return next(p for p in A.achieved(doc)["poses"] if p["label"] == label)["sides"]


# --- (a) opposing internal rotations fool the aggregate --------------------

@pytest.mark.record_not_live
def test_a_plus40_minus40_reads_zero_in_the_aggregate_and_is_flagged():
    doc = _dump([("wring", {side: {"la_in_ua": _twist_about_forearm(side, 40.0),
                                   "hand_in_la": _twist_about_forearm(side, -40.0)} for side in T.SIDES})])
    got = _pose(doc, "wring")
    old = _achieved(doc, "wring")
    for side in T.SIDES:
        g = got[side]
        # the OLD, aggregate-only reading: a VALID zero -- "the forearm is not twisted"
        assert old[side]["forearm_roll_deg"] == pytest.approx(0.0, abs=1e-6)
        assert old[side]["validity"]["forearm_roll_deg"]["status"] == A.VALID
        # the segments, separately
        assert g["lowerarm_in_upperarm_twist"]["deg"] == pytest.approx(40.0, abs=1e-6)
        assert g["hand_in_lowerarm_twist"]["deg"] == pytest.approx(-40.0, abs=1e-6)
        assert g["aggregate_hand_in_upperarm_twist"]["deg"] == pytest.approx(0.0, abs=1e-6)
        assert g["component_sum_deg"] == pytest.approx(0.0, abs=1e-6)
        assert g["cancellation"]["flag"] is True
        assert g["cancellation"]["cancelled_deg"] == pytest.approx(80.0, abs=1e-3)
        # the helper keeps the upper arm's roll: -40 against the LowerArm, 0 against the UpperArm
        assert g["helper_rel_lowerarm_twist"]["deg"] == pytest.approx(-40.0, abs=1e-6)
        assert g["helper_rel_upperarm_twist"]["deg"] == pytest.approx(0.0, abs=1e-6)
        assert g["lowerarm_own_axis_world_twist"]["deg"] == pytest.approx(40.0, abs=1e-6)


def test_a_partial_or_same_sign_twist_is_not_a_cancellation():
    assert T.cancellation(40.0, 40.0)["flag"] is False
    assert T.cancellation(40.0, -20.0)["flag"] is False           # half shows in the aggregate
    assert T.cancellation(3.0, -3.0)["flag"] is False             # below the component minimum
    assert T.cancellation(20.0, -17.0)["flag"] is True
    assert T.cancellation(None, -17.0)["flag"] is None            # unmeasured, never False


# --- (b) a swing near 180 is UNDEFINED, never 0 -----------------------------

def test_b_a_swing_near_180_is_undefined_not_zero():
    bend = {side: {"la_in_ua": O.qmul(O.qaxis([0.0, 0.0, 1.0], 179.0), _twist_about_forearm(side, 25.0))}
            for side in T.SIDES}
    doc = _dump([("fold", bend)])
    got = _pose(doc, "fold")
    for side in T.SIDES:
        la = got[side]["lowerarm_in_upperarm_twist"]
        assert la["status"] == T.UNDEFINED and la["deg"] is None and la["algebraic_deg"] is None
        assert la["swing_deg"] > T.MAX_VALID_SWING_DEG
        assert got[side]["component_sum_deg"] is None
        assert got[side]["cancellation"]["flag"] is None
        # the hand did not move in the LowerArm: that one stays a real zero
        assert got[side]["hand_in_lowerarm_twist"]["status"] == T.VALID


def test_b_real_elbow_120_twist_0_is_undefined_on_b8():
    got = _pose(json.loads((FIX / B8).read_text(encoding="utf-8")), "elbow_120+twist_0")
    for side in T.SIDES:
        la = got[side]["lowerarm_in_upperarm_twist"]
        assert la["status"] == T.UNDEFINED and la["deg"] is None
        assert la["swing_deg"] > 179.5                   # measured 179.93 L / R ~179.9
        assert got[side]["aggregate_hand_in_upperarm_twist"]["deg"] is None


def test_the_singularity_guard_is_one_number_across_modules():
    assert T.MAX_VALID_SWING_DEG == mechruntime.MAX_VALID_SWING_DEG == A.TWIST_MAX_VALID_SWING_DEG


# --- (c) a missing bone is MISSING ------------------------------------------

def test_c_a_missing_helper_is_missing():
    doc = _dump([("p", {side: {"la_in_ua": _twist_about_forearm(side, 30.0)} for side in T.SIDES})], helper=False)
    got = _pose(doc, "p")
    for side in T.SIDES:
        for key in ("helper_rel_lowerarm_twist", "helper_rel_upperarm_twist"):
            q = got[side][key]
            assert q["status"] == T.MISSING and q["deg"] is None
            assert T.HELPER_PATTERN.format(side=side) in q["reason"]
        assert got[side]["lowerarm_in_upperarm_twist"]["deg"] == pytest.approx(30.0, abs=1e-6)


def test_c_a_missing_hand_leaves_no_axis():
    doc = _dump([("p", {})], hand=False)
    got = _pose(doc, "p")
    for side in T.SIDES:
        for key, _, _ in T.QUANTITIES:
            assert got[side][key]["status"] == T.MISSING and got[side][key]["deg"] is None


def test_the_bind_needs_exactly_one_rest_row():
    doc = _dump([])
    doc["poses"].append(dict(doc["poses"][0]))
    with pytest.raises(T.SegTwistError):
        T.seg_twist(doc)


# --- (d) the real B8 case: LowerArm own-axis 17.7 while the aggregate is 0 --

def test_the_excerpt_is_what_its_provenance_says():
    prov = json.loads((FIX / "provenance.json").read_text(encoding="utf-8"))
    rec = prov["files"][B8]
    assert hashlib.sha256((FIX / B8).read_bytes()).hexdigest() == rec["excerpt_sha256"]
    assert rec["source"].startswith("builds/_work/lord-z-replay-r1/verify-d5f8fe43-20260929T084037Z/")
    assert rec["source_sha256"] == "e9906b2c95978f64249ccd299f88a6eacc7c829c1d8bdbb635c5c91aaab6bd4a"


@pytest.mark.record_not_live
def test_d_b8_lowerarm_own_axis_twist_is_visible_while_the_aggregate_reads_zero():
    doc = json.loads((FIX / B8).read_text(encoding="utf-8"))
    got = _pose(doc, "unity.rest")
    old = _achieved(doc, "unity.rest")
    # B8's record: "twist 17.71 / -9.37 deg" -- those are ALGEBRAIC (dump sign)
    expect_alg = {"Left": 17.71, "Right": -9.37}
    for side in T.SIDES:
        g = got[side]
        own = g["lowerarm_own_axis_world_twist"]
        assert own["status"] == T.VALID
        assert own["algebraic_deg"] == pytest.approx(expect_alg[side], abs=0.01)
        assert own["swing_deg"] < 0.1
        # the aggregate-only reader: VALID ~0, i.e. "the forearm is clean"
        assert abs(old[side]["forearm_roll_deg"]) < 0.05
        assert old[side]["validity"]["forearm_roll_deg"]["status"] == A.VALID
        assert abs(g["aggregate_hand_in_upperarm_twist"]["deg"]) < 0.05
        # ...while the LowerArm is wrung against the UpperArm and the Hand wrung back
        assert abs(g["lowerarm_in_upperarm_twist"]["deg"]) == pytest.approx(abs(expect_alg[side]), abs=0.05)
        assert g["hand_in_lowerarm_twist"]["deg"] == pytest.approx(-g["lowerarm_in_upperarm_twist"]["deg"],
                                                                   abs=0.05)
        assert g["cancellation"]["flag"] is True


def test_d_component_sum_is_achieved_forearm_roll_on_real_rows():
    """The equivalence, exactly: forearm_roll_deg (core) == component_sum_deg
    on every real row where both are measured -- and the DIRECT Hand-vs-
    UpperArm decomposition is NOT the same thing under elbow + wrist flexion."""
    doc = json.loads((FIX / B8).read_text(encoding="utf-8"))
    seg = T.seg_twist(doc)
    ach = A.achieved(doc)
    n = 0
    for ps, pa in zip(seg["poses"], ach["poses"]):
        assert ps["label"] == pa["label"]
        for side in T.SIDES:
            v = pa["sides"][side]["validity"]["forearm_roll_deg"]
            c = ps["sides"][side]["component_sum_deg"]
            if v["status"] == A.UNDEFINED:
                assert c is None
                continue
            assert c == pytest.approx(v["raw_deg"], abs=2e-4)
            n += 1
    assert n >= 14
    wf = next(p for p in seg["poses"] if p["label"] == "wrist.flex+elbow_90")["sides"]
    assert wf["Right"]["sum_minus_aggregate_deg"] == pytest.approx(39.76, abs=0.05)


# --- (e) mirrored sides: pronation is positive on both ----------------------

def test_e_mirrored_sides_share_the_anatomical_sign_and_flip_the_algebraic():
    doc = _dump([("pron", {side: {"la_in_ua": _twist_about_forearm(side, 30.0)} for side in T.SIDES})])
    got = _pose(doc, "pron")
    old = _achieved(doc, "pron")
    L, R = got["Left"]["lowerarm_in_upperarm_twist"], got["Right"]["lowerarm_in_upperarm_twist"]
    assert L["deg"] == pytest.approx(30.0, abs=1e-6) and R["deg"] == pytest.approx(30.0, abs=1e-6)
    assert L["algebraic_deg"] == pytest.approx(-30.0, abs=1e-6)
    assert R["algebraic_deg"] == pytest.approx(30.0, abs=1e-6)
    for side in T.SIDES:
        assert old[side]["forearm_roll_deg"] == pytest.approx(got[side]["component_sum_deg"], abs=1e-3)
    # the geometry is a mirror image: reflecting the Right row across x = 0
    # gives the Left row (q -> (w, x, -y, -z), p -> (-x, y, z))
    rows = next(p for p in doc["poses"] if p.get("sweep") == "pron")["transforms"]
    names = [b["name"] for b in doc["bones"]]
    r, l = rows[names.index("RightLowerArm")], rows[names.index("LeftLowerArm")]
    assert l[0] == pytest.approx(-r[0]) and l[3] == pytest.approx(r[3]) and l[4] == pytest.approx(-r[4])
    # a right-handed source flips the anatomical sign, never the algebraic one
    rh = next(p for p in T.seg_twist(doc, left_handed=False)["poses"] if p["label"] == "pron")["sides"]
    assert rh["Right"]["lowerarm_in_upperarm_twist"]["deg"] == pytest.approx(-30.0, abs=1e-6)
    assert rh["Right"]["lowerarm_in_upperarm_twist"]["algebraic_deg"] == pytest.approx(30.0, abs=1e-6)


# --- the document and the CLI ------------------------------------------------

def test_every_emitted_quantity_is_defined():
    res = T.seg_twist(_dump([]))
    keys = set(res["poses"][0]["sides"]["Left"])
    assert keys <= set(res["definitions"]) | {"cancellation"}
    assert res["definitions"]["_convention"]["axis"].startswith("the BIND forearm axis")
    for side in T.SIDES:
        for key, _, _ in T.QUANTITIES:
            q = res["poses"][0]["sides"][side][key]
            assert q["status"] == T.VALID and q["deg"] == pytest.approx(0.0, abs=1e-9)


def test_cli_writes_once_and_prints_the_table(tmp_path, capsys):
    from tools.af import seg_twist as C
    out = tmp_path / "seg.json"
    assert C.main([str(FIX / B8), "--out", str(out), "--table"]) == 0
    printed = capsys.readouterr().out
    assert "unity.rest" in printed and "CANCEL" in printed and "UNDEF" in printed
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["schema"] == T.SCHEMA
    assert doc["input"]["sha256"] == hashlib.sha256((FIX / B8).read_bytes()).hexdigest()
    assert C.main([str(FIX / B8), "--out", str(out)]) == 2          # never overwritten
    assert C.main([str(tmp_path / "absent.json")]) == 2
