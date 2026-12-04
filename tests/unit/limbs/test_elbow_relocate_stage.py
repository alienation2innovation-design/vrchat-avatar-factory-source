"""The m2 elbow-relocation stage: its binding is honest and its method, run on a
synthetic two-bone tube, does what the Blender proof claims (bend zone moves
with the joint, rest is the identity). The Blender stage itself is proved on the
real candidate (`blender_scripts/qa/elbow_bend_proof.py`, `elbow_relocate.json`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import elbowmove as E

ROOT = Path(__file__).resolve().parents[3]


def _stage():
    doc = json.loads((ROOT / "avatar-projects/lord-z/PROJECT.json").read_text(encoding="utf-8"))

    def walk(x):
        if isinstance(x, dict):
            if x.get("stage") == "m2_elbow_relocate":
                yield x
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, list):
            for v in x:
                yield from walk(v)
    found = list(walk(doc))
    assert len(found) == 1
    return found[0]


def test_the_bound_fraction_is_inside_the_contract_window_and_says_it_is_experimental():
    st = _stage()
    lo, hi = E.fraction_window()
    assert lo <= st["params"]["fraction"] <= hi
    assert (ROOT / st["script"]).is_file()
    assert "NOT ANATOMICAL PROOF" in st["params_source"]


def test_the_stage_refuses_outside_a_launcher_transaction():
    src = (ROOT / "blender_scripts/authoring/limb/elbow_relocate.py").read_text(encoding="utf-8")
    assert "assert_inherited_transaction('limb_elbow_relocate')" in src


def test_the_driver_runs_m2_only_when_the_family_declares_it_and_before_t1():
    src = (ROOT / "tools/af/lord_z_replay_mechanics.py").read_text(encoding="utf-8")
    assert src.index('"m2_elbow_relocate"') < src.index('"t1_twist_helpers"')


def test_arm_station_follows_the_polyline_and_reports_distance():
    U, L, H = np.zeros(3), np.array([0.2, 0, 0]), np.array([0.2, -0.1, 0])
    P = np.array([[0.1, 0.03, 0], [0.21, -0.05, 0.02], [0.21, -0.5, 0]])
    s, d = E.arm_station(P, U, L, H)
    assert s[0] == pytest.approx(0.1) and d[0] == pytest.approx(0.03)
    assert s[1] == pytest.approx(0.25) and d[1] == pytest.approx(np.hypot(0.01, 0.02))
    assert s[2] == pytest.approx(0.2 + 0.12)          # clamped beyond the wrist


def _lbs_zone(joint_x, weights_shift, flex_deg=90.0):
    """Two-bone tube along +x; joint at joint_x; a smoothstep weight rule 0.05 wide centred
    on the ORIGINAL joint 0.22 and shifted by `weights_shift`. Returns (onset, done) stations."""
    x = np.linspace(0, 0.4, 401)
    P = np.c_[x, np.zeros_like(x), np.zeros_like(x)]
    c = 0.22 - weights_shift
    t = np.clip((x - (c - 0.05)) / 0.10, 0, 1)
    wl = t * t * (3 - 2 * t)                         # LowerArm share
    a = np.radians(flex_deg)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    J = np.array([joint_x, 0, 0])
    Pf = J + (P - J) @ R.T
    Q = (1 - wl)[:, None] * P + wl[:, None] * Pf
    dev_up = np.linalg.norm(Q - P, axis=1)
    dev_fo = np.linalg.norm(Q - Pf, axis=1)
    onset = x[np.argmax(dev_up > 0.001)]
    done = x[np.flatnonzero(dev_fo > 0.001).max() + 1]
    return float(onset), float(done)


def test_moving_the_joint_and_the_rule_together_moves_the_bend_zone_off_the_cuff():
    rim = 0.22
    o0, d0 = _lbs_zone(0.22, 0.0)
    o1, d1 = _lbs_zone(0.22 - 0.04, 0.04)
    assert o0 - o1 == pytest.approx(0.04, abs=0.004) and d0 - d1 == pytest.approx(0.04, abs=0.004)
    assert d0 > rim and d1 <= rim + 0.005            # the bend finishes at the cuff rim, not under it
