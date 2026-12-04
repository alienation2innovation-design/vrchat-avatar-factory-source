"""factory.limbs.lbs_attrib: host-side LBS attribution, on analytic tubes
and on a committed excerpt of the real B9 forearm."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import lbs_attrib as LA
from factory.limbs.mechoracle import lbs_ring_analytic

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "lbs-attrib"
SIDE = "Left"
U, L, H, Z = "LeftUpperArm", "LeftLowerArm", "LeftHand", "ZLeftLowerArmTwist"
RADIUS = 0.03
T_STATIONS = np.round(np.arange(0.0, 1.0001, 0.0625), 6)


def _rig():
    """A slightly bent arm (a hinge exists) along +x; identity rest rotations."""
    E = np.array([0.25, 0.0, -0.01])
    Hh = E + np.array([0.25, 0.0, 0.0])
    rest = {U: LA.rigid(np.eye(3), np.zeros(3)), L: LA.rigid(np.eye(3), E),
            H: LA.rigid(np.eye(3), Hh), Z: LA.rigid(np.eye(3), E)}
    return rest, E, Hh


def _tube(E, Hh, n=24):
    """Rings of RADIUS around the forearm axis at T_STATIONS; weights split
    linearly helper (1 - t) / LowerArm t (the twist.split reference)."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    co, t_of = [], []
    for t in T_STATIONS:
        c = E + (Hh - E) * t
        for a in ang:
            co.append(c + RADIUS * np.array([0.0, math.cos(a), math.sin(a)]))
            t_of.append(t)
    t_of = np.array(t_of)
    W = np.stack([np.zeros_like(t_of), 1.0 - t_of, t_of, np.zeros_like(t_of)], axis=1)
    return np.array(co), W, t_of


def _pose(rest, E, Hh, tau, flex=0.0):
    """Pure hinge flexion `flex` about the bind hinge then twist `tau` about
    the bind forearm axis; the helper as designed (cancels the twist)."""
    f = (Hh - E) / np.linalg.norm(Hh - E)
    hinge = np.cross(E - rest[U][:3, 3], Hh - E)
    hinge /= np.linalg.norm(hinge)
    R = LA.axis_angle(hinge, flex) @ LA.axis_angle(f, tau)
    w = dict(rest)
    w[L] = LA.rigid(R, E)
    w[H] = LA.rigid(R, E + R @ (Hh - E))
    w[Z] = LA.rigid(LA.axis_angle(hinge, flex), E)
    return w


def _girths(P, t_of):
    return np.array([np.linalg.norm(P[t_of == t] - P[t_of == t].mean(0), axis=1).mean() for t in T_STATIONS])


@pytest.fixture
def tube():
    rest, E, Hh = _rig()
    co, W, t_of = _tube(E, Hh)
    skin = LA.Skin(co, W, [U, Z, L, H], rest)
    return rest, E, Hh, skin, t_of


@pytest.mark.parametrize("tau", [30.0, 90.0, 120.0, -90.0])
def test_two_bone_tube_follows_the_analytic_lbs_law(tube, tau):
    rest, E, Hh, skin, t_of = tube
    P = skin.deform(_pose(rest, E, Hh, tau))
    ratio = _girths(P, t_of) / _girths(skin.co, t_of)
    want = np.array([lbs_ring_analytic(t, tau)[1] for t in T_STATIONS])
    assert np.allclose(ratio, want, atol=1e-9)
    assert ratio.min() == pytest.approx(abs(math.cos(math.radians(tau) / 2)), abs=1e-9)   # candy wrapper at w=0.5


def test_rest_pose_reproduces_the_rest_vertices(tube):
    rest, E, Hh, skin, _ = tube
    assert np.abs(skin.deform(rest) - skin.co).max() < 1e-12


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("flex", [0.0, 90.0])
def test_a_linear_twist_chain_recovers_girth(tube, k, flex):
    rest, E, Hh, skin, t_of = tube
    tau = 90.0
    w = _pose(rest, E, Hh, tau, flex)
    W, nodes = LA.chain_weights(skin, SIDE, t_of, k)
    defs, got_tau = LA.chain_deforms(w, rest, SIDE, k)
    assert got_tau == pytest.approx(tau, abs=1e-6)
    P = skin.deform(w, W=W, extra=list(zip(nodes, defs)))
    ratio = _girths(P, t_of) / _girths(skin.co, t_of)
    assert ratio.min() == pytest.approx(math.cos(math.radians(tau) / (2 * k)), abs=1e-9)
    # the chain is exact at its ends: elbow (t=0) and wrist (t=1) unchanged vs the actual skin
    Pa = skin.deform(w)
    for t in (0.0, 1.0):
        assert np.abs(P[t_of == t] - Pa[t_of == t]).max() < 1e-12


def test_k1_chain_is_the_linear_split_itself(tube):
    rest, E, Hh, skin, t_of = tube
    w = _pose(rest, E, Hh, 75.0, 40.0)
    W, nodes = LA.chain_weights(skin, SIDE, t_of, 1)
    defs, _ = LA.chain_deforms(w, rest, SIDE, 1)
    assert np.abs(skin.deform(w, W=W, extra=list(zip(nodes, defs))) - skin.deform(w)).max() < 1e-12


def test_expected_helper_and_its_residual(tube):
    rest, E, Hh, skin, _ = tube
    w = _pose(rest, E, Hh, 90.0, 60.0)
    Hexp, tau = LA.expected_helper(w, rest, SIDE)
    assert tau == pytest.approx(90.0, abs=1e-6)
    assert np.abs(Hexp - w[Z]).max() < 1e-9
    js = LA.joint_state(w, rest, SIDE)
    assert js["helper_residual_deg"] == pytest.approx(0.0, abs=1e-6)
    # a helper that under-cancels by 10 deg is reported as a +10 deg residual
    f = (Hh - E) / np.linalg.norm(Hh - E)
    w2 = dict(w)
    w2[Z] = LA.rigid(w[Z][:3, :3] @ LA.axis_angle(f, 10.0), E)
    assert LA.joint_state(w2, rest, SIDE)["helper_residual_deg"] == pytest.approx(10.0, abs=1e-6)


def test_ideal_driver_is_identity_on_an_ideal_pose_and_sees_swing_leakage(tube):
    rest, E, Hh, skin, _ = tube
    w = _pose(rest, E, Hh, 90.0, 90.0)
    new, info = LA.ideal_driver(w, rest, SIDE)
    assert info["lowerarm_actual_vs_ideal_deg"] == pytest.approx(0.0, abs=1e-5)
    assert info["flex_deg"] == pytest.approx(90.0, abs=1e-6)
    assert np.abs(new[L] - w[L]).max() < 1e-9 and np.abs(new[H] - w[H]).max() < 1e-9
    # 8 deg of swing about the axis perpendicular to hinge and forearm: leakage the ideal removes
    f = (Hh - E) / np.linalg.norm(Hh - E)
    hinge = np.cross(E, Hh - E)
    hinge /= np.linalg.norm(hinge)
    n = np.cross(f, hinge)
    w3 = dict(w)
    w3[L] = LA.rigid(LA.axis_angle(w[L][:3, :3] @ n, 8.0) @ w[L][:3, :3], E)
    _, info3 = LA.ideal_driver(w3, rest, SIDE)
    assert info3["lowerarm_actual_vs_ideal_deg"] > 5.0


def test_ring_bound_matches_the_two_bone_analytic_law():
    t = np.linspace(0, 1, 11)
    Wc = np.stack([1 - t, t], axis=1)
    for tau in (45.0, 90.0, 140.0):
        got = LA.ring_bound(Wc, [0.0, tau])
        assert np.allclose(got, [lbs_ring_analytic(x, tau)[1] for x in t], atol=1e-12)


def test_posed_worlds_and_mapping_round_trip():
    """A rest dump mapped by a handedness-flipping P reproduces the rest
    bones; the same mapping is recovered by the replay's fit_mapping."""
    rest, E, Hh = _rig()
    # two off-line bones so the axis permutation is determined (a planar rig is ambiguous)
    rest["Chest"] = LA.rigid(np.eye(3), np.array([0.1, 0.2, 0.3]))
    rest["Head"] = LA.rigid(np.eye(3), np.array([-0.1, 0.05, 0.5]))
    P = np.array([[-1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    names = [U, L, H, Z, "Chest", "Head"]
    rows = []
    for n in names:
        p = np.linalg.solve(P, rest[n][:3, 3])
        rows.append([*p, 0.0, 0.0, 0.0, 1.0])
    rows = np.array(rows)
    dump = {"names": names, "idx": {n: i for i, n in enumerate(names)}, "poses": {"rest": rows}}
    mp = LA.mapping(dump, rest)
    assert np.allclose(mp["P"], P) and mp["handedness_flip"] and mp["rest_residual_mm"]["max"] < 1e-9
    w = LA.posed_worlds(dump, rows, mp, rest)
    for n in names:
        assert np.abs(w[n] - rest[n]).max() < 1e-9


def _excerpt():
    z = np.load(FIX / "b9-left-forearm.npz")
    bones = [U, Z, L, H]
    rest = {b: z["rest"][i] for i, b in enumerate(bones)}
    prov = json.loads((FIX / "provenance.json").read_text(encoding="utf-8"))
    dump = {"names": bones, "idx": {b: i for i, b in enumerate(bones)},
            "poses": {"rest": z["rows__rest"], "angle.pronate_90": z["rows__angle.pronate_90"]}}
    m = prov["mapping"]
    mp = {"P": np.array(m["P"]), "s": m["scale"], "t": np.array(m["translation_m"])}
    return z, rest, dump, mp, prov


def test_excerpt_provenance_is_bound():
    prov = json.loads((FIX / "provenance.json").read_text(encoding="utf-8"))
    assert hashlib.sha256((FIX / "b9-left-forearm.npz").read_bytes()).hexdigest() == prov["excerpt"]["sha256"]
    assert all(len(s["sha256"]) == 64 for s in prov["sources"])


def test_excerpt_reproduces_the_b9_collapse_and_its_attribution():
    """Real Lord Z forearm (d5f8fe43), real B9 transforms: the t=0.5 station
    collapses to the candy-wrapper floor cos(45 deg); the expected helper
    changes nothing; a two-segment chain recovers it."""
    z, rest, dump, mp, prov = _excerpt()
    skin = LA.Skin(z["co"], z["w"], [U, Z, L, H], rest)
    assert np.abs(skin.deform(LA.posed_worlds(dump, dump["poses"]["rest"], mp, rest)) - skin.co).max() < 5e-6
    w = LA.posed_worlds(dump, dump["poses"]["angle.pronate_90"], mp, rest)
    e, h, f = LA.forearm_frame(rest, SIDE)
    t_v = (skin.co - e) @ f / np.linalg.norm(h - e)
    mid = [np.where(np.abs(t_v - 0.5) <= 0.025)[0]]
    g0 = LA.slice_girths(skin.co, mid)
    actual = float((LA.slice_girths(skin.deform(w), mid) / g0)[0])
    assert actual == pytest.approx(prov["full_mesh_reference"]["host_forearm_girth_ratio_t050_left_pronate_90"],
                                   abs=0.003)
    js = LA.joint_state(w, rest, SIDE)
    tau = js["lowerarm_vs_upperarm"]["twist_deg"]
    assert abs(tau) == pytest.approx(90.0, abs=0.2)
    assert abs(js["hand_vs_lowerarm"]["twist_deg"]) < 0.01
    assert actual == pytest.approx(abs(math.cos(math.radians(tau) / 2)), abs=0.005)
    wb = dict(w)
    wb[Z], _ = LA.expected_helper(w, rest, SIDE)
    assert float((LA.slice_girths(skin.deform(wb), mid) / g0)[0]) == pytest.approx(actual, abs=1e-3)
    W, nodes = LA.chain_weights(skin, SIDE, t_v, 2)
    defs, _ = LA.chain_deforms(w, rest, SIDE, 2)
    assert float((LA.slice_girths(skin.deform(w, W=W, extra=list(zip(nodes, defs))), mid) / g0)[0]) > 0.99
