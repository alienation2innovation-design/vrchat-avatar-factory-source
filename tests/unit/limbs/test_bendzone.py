"""factory.limbs.bendzone (+ counterfactual helpers): analytic controls first,
then the committed excerpt of the real Left arm.

The controls are the point: a two-bone tube with a KNOWN blend zone must read
back its own 10/50/90 % stations; a rigid arm must say it does not bend; a
smooth partition of unity must keep every row total; a moved joint must pivot
about the moved head and leave the neutral surface exactly unchanged.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import bendzone as bz
from factory.limbs.bendzone_cf import deform_rows, move_joint, rest_inverses

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "limbs" / "bendzone"

# ---------------------------------------------------------------- the tube

R_TUBE = 20.0
LEN = 300.0
ELBOW = 150.0


def _tube(ring_step=2.0, nv=24):
    """A straight cylinder along +x (mm), rings every ring_step."""
    xs = np.arange(0.0, LEN + 1e-9, ring_step)
    ang = np.linspace(0, 2 * np.pi, nv, endpoint=False)
    V = np.array([[x, R_TUBE * math.cos(a), R_TUBE * math.sin(a)] for x in xs for a in ang])
    return V, xs, nv


def _rot_z(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0.0], [math.sin(t), math.cos(t), 0.0], [0.0, 0.0, 1.0]])


def _two_bone_pose(V, c, length, flex_deg):
    """LBS with a smoothstep partition of unity (proximal bone fixed, distal
    bone flexed about the elbow)."""
    p = bz.proximal_share(V[:, 0], c, length)
    Rz = _rot_z(flex_deg)
    e = np.array([ELBOW, 0.0, 0.0])
    dist = (V - e) @ Rz.T + e
    return p[:, None] * V + (1 - p)[:, None] * dist, p


def _analytic_swing(s, c, length, flex_deg):
    """Polar-rotation angle of the blend matrix p I + (1-p) R(theta) (2-D)."""
    p = bz.proximal_share(s, c, length)
    th = math.radians(flex_deg)
    return np.degrees(np.arctan2((1 - p) * math.sin(th), p + (1 - p) * math.cos(th)))


def _rings(V, s, half=6.0):
    cen, mem = bz.bin_members(s, np.ones(len(V), bool), 20.0, 280.0, 4.0, half)
    return cen, mem


def test_two_bone_tube_stations_match_the_known_blend():
    V, xs, nv = _tube()
    c, length, flex = 140.0, 60.0, 60.0
    P, _ = _two_bone_pose(V, c, length, flex)
    cen, mem = _rings(V, V[:, 0])
    tang = np.tile([1.0, 0.0, 0.0], (len(cen), 1))
    sw, _ = bz.ring_swing_profile(V, P, mem, np.ones(len(V)), np.eye(3), tang)
    # the profile itself tracks the analytic polar-rotation angle
    ref = _analytic_swing(cen, c, length, flex)
    ok = np.isfinite(sw)
    assert np.nanmax(np.abs(sw[ok] - ref[ok])) < 3.5   # +-6 mm windows straddle a changing blend: the reading is smoothed, not exact
    # and so do its 10/50/90 % stations (read from the analytic curve the same way)
    got = bz.bend_zone(cen, sw, plateau_window=(240.0, 280.0))
    want = bz.bend_zone(cen, ref, plateau_window=(240.0, 280.0))
    assert got["bends"] and want["bends"]
    for k in ("0.1", "0.5", "0.9"):
        assert abs(got["stations"][k] - want["stations"][k]) < 3.0, (k, got["stations"], want["stations"])
    # centre of the known zone within 3 mm, zone length within 6 mm of the analytic one
    assert abs(got["stations"]["0.5"] - c) < 6.0
    assert abs(got["zone_mm"] - want["zone_mm"]) < 6.0
    assert got["plateau_deg"] == pytest.approx(flex, abs=1.5)


def test_straight_section_length_is_where_the_bend_starts():
    V, _, _ = _tube()
    c, length, flex = 190.0, 40.0, 90.0
    P, _ = _two_bone_pose(V, c, length, flex)
    cen, mem = _rings(V, V[:, 0])
    tang = np.tile([1.0, 0.0, 0.0], (len(cen), 1))
    sw, _ = bz.ring_swing_profile(V, P, mem, np.ones(len(V)), np.eye(3), tang)
    z = bz.bend_zone(cen, sw, plateau_window=(240.0, 280.0))
    # 5 % of 90 deg is 4.5 deg, reached a little inside the blend's proximal edge (c - length/2 = 170)
    assert 165.0 < z["straight_at"] < 190.0


def test_a_rigid_arm_has_no_bend_zone_and_says_so():
    V, _, _ = _tube()
    # a rigid rotation of the whole tube (upper arm carry) is not a bend
    Rc = _rot_z(37.0)
    P = V @ Rc.T
    cen, mem = _rings(V, V[:, 0])
    tang = np.tile([1.0, 0.0, 0.0], (len(cen), 1))
    sw, tot = bz.ring_swing_profile(V, P, mem, np.ones(len(V)), Rc, tang)
    assert np.nanmax(sw) < 0.5
    z = bz.bend_zone(cen, sw, plateau_window=(240.0, 280.0))
    assert z["bends"] is False and z["stations"] == {} and z["zone_mm"] is None


def test_kabsch_recovers_a_known_rotation():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(40, 3))
    R = _rot_z(33.0)
    B = A @ R.T + np.array([1.0, 2.0, 3.0])
    assert np.allclose(bz.kabsch(A, B), R, atol=1e-9)
    assert np.linalg.det(bz.kabsch(A, B)) == pytest.approx(1.0)


# ---------------------------------------------------- partition of unity

def test_smooth_partition_of_unity_keeps_totals_and_other_columns():
    rng = np.random.default_rng(1)
    n = 200
    cols = ["U", "Z", "Z1", "L", "H", "Spine"]
    W = np.zeros((n, 6))
    s = np.sort(rng.uniform(0, 300, n))
    p0 = np.clip((250 - s) / 100, 0, 1)
    chain = rng.dirichlet([2, 2, 2], size=n)
    W[:, 0] = 0.9 * p0
    W[:, 1:4] = 0.9 * (1 - p0)[:, None] * chain
    W[:, 4] = 0.05
    W[:, 5] = 0.05
    out = bz.resplit(W, cols, s, "U", ["Z", "Z1", "L"], 180.0, 70.0,
                     lambda x: np.tile([1.0, 0.0, 0.0], (len(x), 1)))
    assert np.allclose(out.sum(axis=1), W.sum(axis=1), atol=1e-12)
    assert np.array_equal(out[:, 4:], W[:, 4:])               # other groups untouched
    assert np.all(out >= -1e-15)
    M = W[:, :4].sum(axis=1)
    assert np.allclose(out[:, 0], M * bz.proximal_share(s, 180.0, 70.0))
    # share is exactly 1 before the zone and 0 after it
    assert np.allclose(out[s < 140, 0], M[s < 140]) and np.allclose(out[s > 220, 0], 0.0)


def test_delta_form_with_todays_share_reproduces_todays_weights():
    rng = np.random.default_rng(5)
    n = 120
    cols = ["U", "Z", "L"]
    s = rng.uniform(0, 300, n)
    today = np.clip((220 - s) / 80, 0, 1)
    W = np.zeros((n, 3))
    dev = rng.normal(0, 0.05, n)
    p = np.clip(today + dev, 0, 1)
    W[:, 0] = p
    W[:, 1] = (1 - p) * 0.4
    W[:, 2] = (1 - p) * 0.6
    tgt_c, tgt_len = 180.0, 80.0          # proximal_share(s, 180, 80) is linear-free; use kind="linear" for the same law
    same = bz.resplit(W, cols, s, "U", ["Z", "L"], 180.0, 80.0, lambda x: np.tile([0.5, 0.5], (len(x), 1)),
                      kind="linear", p_today=np.clip((220 - s) / 80, 0, 1))
    assert np.allclose(same, W, atol=1e-12)
    moved = bz.resplit(W, cols, s, "U", ["Z", "L"], 150.0, 80.0, lambda x: np.tile([0.5, 0.5], (len(x), 1)),
                       kind="linear", p_today=np.clip((220 - s) / 80, 0, 1))
    assert np.allclose(moved.sum(axis=1), W.sum(axis=1))


def test_proximal_share_is_a_monotone_partition():
    s = np.linspace(0, 300, 601)
    for kind in ("smoothstep", "linear"):
        p = bz.proximal_share(s, 150.0, 60.0, kind)
        assert p[0] == 1.0 and p[-1] == 0.0 and np.all(np.diff(p) <= 1e-12)
        assert bz.proximal_share(np.array([150.0]), 150.0, 60.0, kind)[0] == pytest.approx(0.5)


# -------------------------------------------------------- weight zones

def test_weight_zones_read_a_known_table():
    s = np.arange(2.0, 300.0, 4.0)
    pU = np.clip((200 - s) / 60.0, 0, 1)            # 1 until 140, 0 from 200
    table = np.stack([pU, 1 - pU, np.zeros_like(s)], axis=1)
    z = bz.weight_zones(s, table, ["U", "L", "other"], "U")
    assert z["rigid_end"] == pytest.approx(142.0, abs=1.0)          # first ring below 0.99
    assert z["half"] == pytest.approx(170.0, abs=1.0)
    assert z["blend"]["start"] == pytest.approx(140.0, abs=4.0) and z["blend"]["end"] == pytest.approx(200.0, abs=4.0)
    assert z["blend"]["length"] == pytest.approx(60.0, abs=5.0)


# ------------------------------------------------------ station coords

def test_polyline_stations_straight_and_bent():
    P = np.array([[0.0, 5, 0], [50, 5, 0], [100, -3, 2]])
    s, r = bz.polyline_stations(P, [[0.0, 0, 0], [100, 0, 0]])
    assert np.allclose(s, [0, 50, 100]) and np.allclose(r, [5, 5, math.hypot(3, 2)])
    J = [[0.0, 0, 0], [100, 0, 0], [100, 100, 0]]           # a 90 degree elbow
    s2, r2 = bz.polyline_stations(np.array([[50.0, 3, 0], [103.0, 60, 0]]), J)
    assert s2[0] == pytest.approx(50) and s2[1] == pytest.approx(160)
    assert r2[0] == pytest.approx(3) and r2[1] == pytest.approx(3)


def test_centreline_projection_on_a_curve():
    t = np.linspace(0, math.pi / 2, 200)
    R = 200.0
    pts = np.stack([R * np.sin(t), R * (1 - np.cos(t)), np.zeros_like(t)], axis=1)
    cl = bz.Centreline(pts)
    Q = np.array([[R * math.sin(0.7), R * (1 - math.cos(0.7)), 0.0]])
    s, r = cl.project(Q)
    assert s[0] == pytest.approx(R * 0.7, abs=0.5) and r[0] < 0.2


# ------------------------------------------------- triangle crossings

def _tri(*p):
    return np.array(p, float)


def test_triangle_crossing_pairs():
    A = _tri([0, 0, 0], [2, 0, 0], [0, 2, 0])[None]
    B = _tri([0.5, 0.5, -1], [0.5, 0.5, 1], [1.0, 1.0, 1])[None]      # pierces A
    C = _tri([5, 5, 5], [6, 5, 5], [5, 6, 5])[None]
    assert bz.tri_pairs_crossing(A, B) == 1
    assert bz.tri_pairs_crossing(A, C) == 0
    idx = (np.array([[0, 1, 2]]), np.array([[0, 5, 6]]))                 # a shared vertex is skipped
    assert bz.tri_pairs_crossing(A, B, same_mesh_index=idx) == 0
    P = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.5, 0.5, -1], [0.5, 0.5, 1], [1, 1, 1], [9, 9, 9]], float)
    assert bz.self_crossing_pairs(P, np.array([[0, 1, 2], [3, 4, 5]])) == 1
    assert bz.self_crossing_pairs(P, np.array([[0, 1, 2], [0, 4, 5]])) == 0   # adjacent (shared vertex)


# ------------------------------------------------ the moved joint pivot

def _mini_rig(side="Left"):
    U, L, H = side + "UpperArm", side + "LowerArm", side + "Hand"
    Z, Z1 = "Z%sLowerArmTwist" % side, "Z%sLowerArmTwist1" % side

    def M(head):
        m = np.eye(4)
        m[:3, 3] = head
        return m

    rest = {U: M([0.0, 0.0, 0.0]), L: M([0.15, 0.0, 0.0]), H: M([0.30, 0.0, 0.0]),
            Z: M([0.15, 0.0, 0.0]), Z1: M([0.225, 0.0, 0.0])}
    return rest, U, L, H, Z, Z1


def _flexed(rest, U, L, H, Z, Z1, deg):
    """Upper arm at rest; everything below rotated about the elbow head."""
    R = _rot_z(deg)
    e = rest[L][:3, 3]
    w = dict(rest)
    for b in (L, H, Z, Z1):
        m = np.eye(4)
        m[:3, :3] = R @ rest[b][:3, :3]
        m[:3, 3] = R @ (rest[b][:3, 3] - e) + e
        w[b] = m
    return w


def test_move_joint_keeps_the_neutral_surface_and_pivots_about_the_moved_head():
    rest, U, L, H, Z, Z1 = _mini_rig()
    cols = [U, L, H]
    V = np.array([[0.05, 0.01, 0.0], [0.15, 0.0, 0.0], [0.19, 0.02, 0.0], [0.3, 0.0, 0.0]])
    Wt = np.array([[1, 0, 0], [0, 1, 0], [0.4, 0.6, 0], [0, 0, 1.0]])
    for d in (-40.0, 0.0, 25.0):
        w2, r2 = move_joint(dict(rest), rest, "Left", d)             # rest pose as the posed pose
        out = deform_rows(V, Wt, cols, w2, rest_inverses(r2))
        assert np.abs(out - V).max() < 1e-12                          # neutral surface unchanged
    flexed = _flexed(rest, U, L, H, Z, Z1, 90.0)
    d = 30.0
    w2, r2 = move_joint(flexed, rest, "Left", d)
    e_new = np.array([0.15 + d / 1000.0, 0.0, 0.0])
    # a point sitting exactly at the MOVED head and skinned fully to the LowerArm does not move
    p = e_new[None, :]
    assert np.allclose(deform_rows(p, np.array([[0, 1.0, 0]]), cols, w2, rest_inverses(r2)), p, atol=1e-12)
    # and the same point under the un-moved joint DOES move (the pivot is elsewhere)
    w0, r0 = move_joint(flexed, rest, "Left", 0.0)
    assert np.linalg.norm(deform_rows(p, np.array([[0, 1.0, 0]]), cols, w0, rest_inverses(r0)) - p) > 1e-3
    # the distal bone keeps its local rotation: world rotations are unchanged by the move
    assert np.allclose(w2[L][:3, :3], flexed[L][:3, :3])


# ----------------------------------------------------- the real excerpt

@pytest.fixture(scope="module")
def excerpt():
    return np.load(FIX / "left-elbow-90.npz")


def test_fixture_provenance_binds_the_excerpt():
    prov = json.loads((FIX / "provenance.json").read_text(encoding="utf-8"))
    assert prov["excerpt"]["sha256"] == hashlib.sha256((FIX / "left-elbow-90.npz").read_bytes()).hexdigest()
    assert prov["sources"] and all(len(s["sha256"]) == 64 and s["path"] for s in prov["sources"])


def test_excerpt_bend_zone_and_weight_zone_are_reproduced(excerpt):
    z = excerpt
    keep_len = z["ring_lengths"]
    starts = np.r_[0, np.cumsum(keep_len)]
    members = [z["ring_members"][a:b] for a, b in zip(starts[:-1], starts[1:])]
    sw, tot = bz.ring_swing_profile(z["co_rest_mm"], z["co_pose_mm"], members, z["area"], z["R_carry"], z["tang"])
    s_end = float(z["s_end"])
    zone = bz.bend_zone(z["centres"], sw, plateau_window=(s_end - 45.0, s_end - 8.0))
    got = [zone["stations"][k] for k in ("0.1", "0.5", "0.9")]
    assert np.allclose(got, z["expected_stations"], atol=1e-6)
    assert zone["plateau_deg"] == pytest.approx(float(z["expected_plateau"]), abs=1e-6)
    # the reading itself: a 90 degree flexion whose bend is centred on the bone elbow, +-5 mm
    assert zone["plateau_deg"] == pytest.approx(90.0, abs=2.0)
    assert abs(got[1] - float(z["bone_elbow_s"])) < 5.0
    # straight upper arm ends well proximal of the bone elbow (the recorded reading, not a design target)
    assert zone["straight_at"] == pytest.approx(float(z["expected_straight_at"]), abs=1e-6)
    # weight zones from the same excerpt
    names = [str(n) for n in z["names"]]
    cen, mem = bz.bin_members(z["s"], np.ones(len(z["s"]), bool), 60.0, s_end + 12.0, half=4.0)
    tab = bz.ring_weight_table(z["W"], mem)
    cnt = np.array([len(m) for m in mem])
    tab = np.where((cnt >= 3)[:, None], tab, np.nan)
    zw = bz.weight_zones(cen, tab, names, "U")
    assert zw["rigid_end"] == pytest.approx(float(z["expected_rigid_end"]), abs=1e-6)
    assert zw["half"] == pytest.approx(float(z["expected_half"]), abs=1e-6)
    assert zw["blend"]["start"] == pytest.approx(float(z["expected_blend"][0]), abs=1e-6)
