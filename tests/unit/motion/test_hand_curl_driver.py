"""The finger-curl DRIVER: anatomical flexion vs the legacy distance election.

THE DEFECT. `hand_sweep.measure_bend` elected each finger's curl axis by
whichever local rotation of the proximal bone brought the tip closest to the
palm bone's HEAD. For a finger off the wrist's centre line a SIDEWAYS swing
toward that line also shortens the distance, and can win: on arm-v4 (28fc7569)
Index and Little curl sideways (lateral fraction ~0.8) while Middle and Ring
flex. The gates that read the resulting pose (no_digit_interpenetration,
curl_restores, distal_digit_gap, ...) were measuring a pose no hand makes.

These tests mock `bpy` with a small numpy rig (no Blender needed) whose
geometry reproduces exactly that trap: an off-centre Index whose sideways
swing beats its flexion on distance-to-wrist.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from blender_scripts.authoring.motion import hand_sweep as hs


# ---------------------------------------------------------------- fake rig

class V(np.ndarray):
    def __new__(cls, seq):
        return np.asarray(seq, float).view(cls)

    @property
    def length(self):
        return float(np.linalg.norm(np.asarray(self)))


def _rot(axis, rad):
    c, s = math.cos(rad), math.sin(rad)
    return {0: np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
            1: np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            2: np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


class Mat3:
    def __init__(self, m):
        self.m = np.asarray(m, float)

    def __matmul__(self, v):
        return V(self.m @ np.asarray(v, float))


class World:
    def to_3x3(self):
        return Mat3(np.eye(3))

    def __matmul__(self, v):
        return V(np.asarray(v, float))


class Pose:
    def __init__(self, name, head, tail):
        self.name = name
        self.head = V(head)
        self._tail = V(tail)
        self.rotation_mode = "XYZ"
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.tail_fn = None

    @property
    def tail(self):
        return self.tail_fn() if self.tail_fn else self._tail


class Rest:
    def __init__(self, head, tail):
        self.head_local = V(head)
        self.tail_local = V(tail)


class Bones:
    def __init__(self, d):
        self.d = d

    def get(self, k):
        return self.d.get(k)


class Rig:
    """Wrist at (0, 0, 0.01); knuckle row at y = 0.09, z = 0; fingers run
    +Y; the palmar side is +Z (the wrist sits on it). Local bone axes are
    the world axes rolled by `roll_deg` about Y, so local X flexes (Y -> Z)
    and local Z swings sideways when roll_deg = 0."""

    KNUCKLE = {"Index": 0.02, "Middle": 0.0, "Ring": -0.02,
               "Little": -0.04}

    def __init__(self, roll_deg=0.0, digits=("Index", "Middle", "Little")):
        self.matrix_world = World()
        frame = _rot(1, math.radians(roll_deg))
        pose, rest = {}, {}
        pose["LeftHand"] = Pose("LeftHand", (0, 0, 0.01), (0, 0.05, 0.01))
        rest["LeftHand"] = Rest((0, 0, 0.01), (0, 0.05, 0.01))
        for digit in digits + ("Thumb",):
            x = self.KNUCKLE.get(digit, 0.05)
            head = np.array([x, 0.09, 0.0])
            tail = np.array([x, 0.15, 0.0])
            prox = Pose(f"Left{digit}Proximal", head, head + [0, .02, 0])
            dist = Pose(f"Left{digit}Distal", tail - [0, .02, 0], tail)
            mid = Pose(f"Left{digit}Intermediate", head, head)
            pose[prox.name], pose[mid.name], pose[dist.name] = prox, mid, dist
            rest[prox.name] = Rest(head, head + [0, .02, 0])
            rest[mid.name] = Rest(head, head)
            rest[dist.name] = Rest(tail - [0, .02, 0], tail)

            def tail_fn(prox=prox, head=head, tail=tail, frame=frame):
                e = prox.rotation_euler
                local = _rot(2, e[2]) @ _rot(1, e[1]) @ _rot(0, e[0])
                world = frame @ local @ frame.T
                return V(head + world @ (tail - head))

            dist.tail_fn = tail_fn
        self.pose = type("P", (), {"bones": Bones(pose)})()
        self.data = type("D", (), {"bones": Bones(rest)})()


class Anatomy:
    sides = ["Left"]

    def __init__(self, digits=("Thumb", "Index", "Middle", "Little")):
        self.digits = list(digits)
        self.contract = type("C", (), {
            "data": {"hands": {"palm_bone": "{side}Hand"}},
            "digit_spec": lambda _s, d: {"opposable": d == "Thumb"}})()

    def digits_on(self, side):
        return list(self.digits)

    def joints(self, digit):
        return ["Proximal", "Intermediate", "Distal"]

    def bone(self, side, digit, joint):
        return f"{side}{digit}{joint}"


@pytest.fixture()
def rig(monkeypatch):
    fake_bpy = type("B", (), {"context": type("C", (), {
        "view_layer": type("L", (), {"update": lambda self: None})()})()})()
    monkeypatch.setattr(hs, "bpy", fake_bpy)
    monkeypatch.setattr(hs, "Vector", lambda v: V(v), raising=False)
    monkeypatch.delenv(hs.DRIVER_ENV, raising=False)
    return Rig()


# ------------------------------------------------------- pure election

FRAME = {"F": (0.0, 1.0, 0.0), "S": (1.0, 0.0, 0.0), "N": (0.0, 0.0, 1.0)}


def _cand(axis, sign, d):
    return {"axis": axis, "sign": sign, "displacement": d}


def test_flexion_axis_is_elected_over_a_sideways_axis_that_moves_further():
    cands = [
        _cand("X", 1.0, (0.0, -0.018, 0.044)),      # flexion: into the palm
        _cand("X", -1.0, (0.0, -0.018, -0.044)),     # extension
        _cand("Z", 1.0, (-0.042, -0.018, 0.0)),      # sideways, big motion
        _cand("Z", -1.0, (0.042, -0.018, 0.0)),
        _cand("Y", 1.0, (0.0, 0.0, 0.0)),
        _cand("Y", -1.0, (0.0, 0.0, 0.0)),
    ]
    out = hs.elect_flexion(cands, FRAME)
    assert (out["elected"]["axis"], out["elected"]["sign"]) == ("X", 1.0)
    assert out["elected"]["lateral_fraction"] < 0.05
    sideways = [r for r in out["candidates"] if r["axis"] == "Z"]
    assert sideways and not any(r["qualifies"] for r in sideways)
    assert sideways[0]["lateral_fraction"] > 0.9


def test_extension_is_never_elected():
    out = hs.elect_flexion([_cand("X", -1.0, (0.0, -0.018, -0.044))], FRAME)
    assert out["elected"] is None


def test_refuses_when_no_axis_qualifies_and_says_why():
    cands = [_cand("X", 1.0, (0.03, 0.0, 0.03)),       # 45 deg off: lateral .71
             _cand("Z", 1.0, (0.04, 0.0, 0.0)),
             _cand("Z", -1.0, (-0.04, 0.0, 0.0))]
    out = hs.elect_flexion(cands, FRAME)
    assert out["elected"] is None
    assert "no local axis" in out["reason"]
    assert "lateral fraction <= 0.35" in out["reason"]


def test_lateral_bound_is_the_documented_one_and_edge_is_inclusive():
    assert hs.MAX_LATERAL_FRACTION == 0.35
    n = math.sqrt(1 - 0.35 ** 2)
    ok = hs.elect_flexion([_cand("X", 1.0, (0.35, 0.0, n))], FRAME)
    bad = hs.elect_flexion([_cand("X", 1.0, (0.36, 0.0, 0.9330))], FRAME)
    assert ok["elected"] is not None and bad["elected"] is None


def _mm(into, lat, total):
    along = math.sqrt(max(total ** 2 - into ** 2 - lat ** 2, 0.0))
    return (lat / 1000.0, -along / 1000.0, into / 1000.0)


def test_measured_left_index_on_28fc7569_elects_the_x_flexion_not_the_twist():
    """The real candidate table (candidates-28fc7569.json, Left.Index,
    reach 66.64 mm): the legacy election was Z+1 (lateral 0.938); X-1 is the
    flexion at lateral 0.317, hinge 15.5 deg off; Y-1 is a 2.2 mm TWIST that
    reads 'palmar, lateral 0.166' and must not win."""
    rows = {("X", 1.0): (-45.55, 8.72, 50.95), ("X", -1.0): (45.17, -16.15, 50.95),
            ("Y", 1.0): (-1.80, 1.25, 2.20), ("Y", -1.0): (2.17, 0.36, 2.20),
            ("Z", 1.0): (-12.52, -47.83, 51.00), ("Z", -1.0): (12.67, 41.97, 51.00)}
    cands = [_cand(a, sg, _mm(*v)) for (a, sg), v in rows.items()]
    naive = hs.elect_flexion(cands, FRAME)              # no reach: the twist wins
    assert (naive["elected"]["axis"], naive["elected"]["sign"]) != ("Z", 1.0)
    out = hs.elect_flexion(cands, FRAME, reach=0.06664)
    assert (out["elected"]["axis"], out["elected"]["sign"]) == ("X", -1.0)
    assert out["elected"]["lateral_fraction"] == pytest.approx(0.317, abs=2e-3)
    twist = [r for r in out["candidates"] if r["axis"] == "Y"]
    assert not any(r["qualifies"] for r in twist)


def test_the_measured_sideways_elections_are_refused_by_the_bound():
    # legacy Right.Index Z-1: lateral 0.973; legacy Left.Little Z-1: 0.926
    for into, lat, tot in ((-5.90, 48.52, 49.88), (8.68, 33.32, 35.99)):
        out = hs.elect_flexion([_cand("Z", -1.0, _mm(into, lat, tot))], FRAME)
        assert out["elected"] is None


def test_palm_frame_puts_the_wrist_on_the_positive_normal():
    fingers = [((0.02, 0.09, 0.0), (0, 1, 0)), ((0.0, 0.09, 0.0), (0, 1, 0)),
               ((-0.04, 0.09, 0.0), (0, 1, 0))]
    frame, margin = hs.palm_frame_from_bones(fingers, (0.0, 0.0, 0.01))
    assert frame["N"][2] > 0.99 and abs(frame["F"][1]) > 0.99
    frame2, _ = hs.palm_frame_from_bones(fingers, (0.0, 0.0, -0.01))
    assert frame2["N"][2] < -0.99
    assert margin > 1.0


def test_palm_frame_refuses_a_single_finger():
    frame, why = hs.palm_frame_from_bones([((0, 0, 0), (0, 1, 0))], (0, 0, 1))
    assert frame is None and "fewer than two" in why


# --------------------------------------------- on the (mocked) rig

def test_legacy_mode_reproduces_the_sideways_index_election(rig):
    idx = hs.measure_bend(Anatomy(), rig, "Left", "Index",
                          driver=hs.DRIVER_LEGACY)
    mid = hs.measure_bend(Anatomy(), rig, "Left", "Middle",
                          driver=hs.DRIVER_LEGACY)
    # THE TRAP: distance-to-wrist picks local Z (a swing) for the off-centre
    # Index, and X (a flexion) for the on-axis Middle.
    assert idx["axis"] == "Z" and mid["axis"] == "X"
    assert idx["driver"] == hs.DRIVER_LEGACY
    assert idx["lateral_fraction"] > 0.8
    assert mid["lateral_fraction"] < 0.05
    assert {"axis", "sign", "rest_tip_to_palm_mm",
            "curled_tip_to_palm_mm"} <= set(idx)


def test_anatomical_mode_elects_flexion_for_every_finger(rig):
    for digit in ("Index", "Middle", "Little"):
        b = hs.measure_bend(Anatomy(), rig, "Left", digit,
                            driver=hs.DRIVER_ANATOMICAL)
        assert not hs.is_unmeasured(b), b
        assert (b["axis"], b["sign"]) == ("X", 1.0)
        assert b["lateral_fraction"] < hs.MAX_LATERAL_FRACTION
        assert b["into_palm_mm"] > 20.0
        assert b["driver"] == hs.DRIVER_ANATOMICAL
        assert b["driver_version"] == hs.DRIVER_VERSION
        assert b["driver_applies"] is True


def test_anatomical_mode_refuses_when_the_rig_offers_no_flexion_axis():
    """A bone frame rolled 45 degrees about the finger: every cardinal is
    half sideways. The old rule would still elect one; this one refuses."""
    import pytest as _pt
    mp = _pt.MonkeyPatch()
    try:
        fake_bpy = type("B", (), {"context": type("C", (), {
            "view_layer": type("L", (), {"update": lambda s: None})()})()})()
        mp.setattr(hs, "bpy", fake_bpy)
        mp.setattr(hs, "Vector", lambda v: V(v), raising=False)
        rolled = Rig(roll_deg=45.0)
        legacy = hs.measure_bend(Anatomy(), rolled, "Left", "Middle",
                                 driver=hs.DRIVER_LEGACY)
        assert legacy["axis"] in "XZ" and "unmeasured" not in legacy
        b = hs.measure_bend(Anatomy(), rolled, "Left", "Middle",
                            driver=hs.DRIVER_ANATOMICAL)
        assert hs.is_unmeasured(b)
        assert "no local axis" in b["reason"]
        assert "axis" not in b            # nothing to drive: no silent fallback
    finally:
        mp.undo()


def test_an_unmeasured_bend_is_never_posed(rig):
    class Spy:
        calls = 0

    bend = {"unmeasured": True, "reason": "x"}
    orig = hs._drive
    hs._drive = lambda *a, **k: setattr(Spy, "calls", Spy.calls + 1)
    try:
        hs._pose_digit(Anatomy(), rig, "Left", "Index", 1.0, bend)
        hs._pose_digit_table(Anatomy(), rig, "Left", "Index",
                             {"Proximal": 60}, bend)
    finally:
        hs._drive = orig
    assert Spy.calls == 0


def test_opposable_digit_keeps_the_original_election_in_legacy_mode(rig):
    # The thumb's OWN election under the anatomical driver is tested in
    # test_thumb_opposition_driver.py; legacy mode is reproducible as it was.
    b = hs.measure_bend(Anatomy(), rig, "Left", "Thumb",
                        driver=hs.DRIVER_LEGACY)
    assert b["driver_applies"] is True
    assert b["election"] == hs.DRIVER_LEGACY
    assert not hs.is_unmeasured(b)


def test_opposable_digit_is_not_elected_as_a_finger_flexion(rig):
    b = hs.measure_bend(Anatomy(), rig, "Left", "Thumb",
                        driver=hs.DRIVER_ANATOMICAL)
    assert b["election"] == hs.DRIVER_THUMB
    assert b["driver_applies"] is True


def test_palmar_sign_cannot_be_read_when_the_wrist_is_on_the_knuckle_plane(rig):
    rig.data.bones.d["LeftHand"].head_local = V((0, 0, 0.0))
    b = hs.measure_bend(Anatomy(), rig, "Left", "Index",
                        driver=hs.DRIVER_ANATOMICAL)
    assert hs.is_unmeasured(b) and "coin flip" in b["reason"]


# --------------------------------------------- driver selection + record

def test_driver_env_selects_the_mode_and_unknown_is_refused(monkeypatch):
    monkeypatch.delenv(hs.DRIVER_ENV, raising=False)
    assert hs.curl_driver_mode() == hs.DEFAULT_DRIVER
    monkeypatch.setenv(hs.DRIVER_ENV, hs.DRIVER_LEGACY)
    assert hs.curl_driver_mode() == hs.DRIVER_LEGACY
    assert hs.curl_driver_mode(hs.DRIVER_ANATOMICAL) == hs.DRIVER_ANATOMICAL
    monkeypatch.setenv(hs.DRIVER_ENV, "closest")
    with pytest.raises(ValueError):
        hs.curl_driver_mode()


def test_measure_bend_follows_the_env_driver(rig, monkeypatch):
    monkeypatch.setenv(hs.DRIVER_ENV, hs.DRIVER_LEGACY)
    assert hs.measure_bend(Anatomy(), rig, "Left", "Index")["axis"] == "Z"
    monkeypatch.setenv(hs.DRIVER_ENV, hs.DRIVER_ANATOMICAL)
    assert hs.measure_bend(Anatomy(), rig, "Left", "Index")["axis"] == "X"


def test_driver_summary_records_version_axis_and_lateral_fraction(rig,
                                                                  monkeypatch):
    monkeypatch.setenv(hs.DRIVER_ENV, hs.DRIVER_ANATOMICAL)
    bends = {("Left", d): hs.measure_bend(Anatomy(), rig, "Left", d)
             for d in ("Index", "Middle")}
    bends[("Left", "Little")] = {"unmeasured": True, "reason": "r",
                                 "driver": hs.DRIVER_ANATOMICAL}
    out = hs.driver_summary(bends, "hand.curl_graded")
    out = hs.driver_summary(bends, "hand.gestures", previous=out)
    assert out["version"] == hs.DRIVER_VERSION
    assert out["mode"] == hs.DRIVER_ANATOMICAL
    row = out["sweeps"]["hand.curl_graded"]["Left.Index"]
    assert row["axis"] == "X" and row["lateral_fraction"] < 0.25
    assert set(out["sweeps"]) == {"hand.curl_graded", "hand.gestures"}
    assert out["unmeasured"] == {"Left.Little": "r"}


# ------------------------------------- live: what the driver does to a control

def _live_probe(blend, mode, tmp_path):
    import json
    import os
    import subprocess
    from factory.blender_locator import locate_blender
    probe = (mhs_root() / "blender_scripts" / "authoring" / "motion"
             / "integrity_probe.py")
    env = dict(os.environ, LB_HAND_CURL_DRIVER=mode)
    r = subprocess.run(
        [str(locate_blender().exe), "--background", "--factory-startup",
         "--python-exit-code", "17", "--python", str(probe), "--",
         "--blend", str(blend), "--avatar", "lord-zyvrax",
         "--out", str(tmp_path)],
        capture_output=True, text=True, timeout=1800, env=env)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads((tmp_path / "integrity_probe.json").read_text(
        encoding="utf-8"))["hands"]["hand.opposition"]


def mhs_root():
    from pathlib import Path
    return Path(__file__).resolve().parents[3]


def _known_bad():
    from tests.unit.motion import test_mesh_integrity_live as live
    return live.FIXTURES["known_bad"]


@pytest.mark.blender
@pytest.mark.live_evidence
def test_known_bad_control_needs_the_legacy_driver_to_fail(tmp_path):
    """CHARACTERISATION, not a requirement. `no_digit_interpenetration`'s
    only known-bad build (pc_wave3_c15_solved, fails_on 2) reads 2 distal
    crossings under the legacy driver and 0 under the anatomical one: the
    control was demonstrated by a sideways-curl artefact. If this ever
    reads 2 under the anatomical driver the gate is demonstrated again and
    this test should be rewritten, not silenced."""
    from tests.unit.motion import test_mesh_integrity_live as live
    row = _known_bad()
    if not row["path"].is_file():
        pytest.skip("control blend absent (builds/_work is gitignored)")
    if live._sha256(row["path"]) != row["sha256"]:
        pytest.skip("control blend is not the one this was measured on")
    legacy = _live_probe(row["path"], hs.DRIVER_LEGACY, tmp_path / "l")
    anat = _live_probe(row["path"], hs.DRIVER_ANATOMICAL, tmp_path / "a")
    assert legacy["distal_cross_digit_self_intersections"] == 2
    assert anat["distal_cross_digit_self_intersections"] == 0
