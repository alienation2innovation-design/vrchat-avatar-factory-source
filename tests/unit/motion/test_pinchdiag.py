"""factory.motion.pinchdiag on committed excerpts of three d5f8fe43 probe runs
(B6* palm-down: pinch OK; B4 and B9 hand-carried: Left pinch 3.97 mm).
Sources and hashes: tests/fixtures/motion/pinchdiag/provenance.json."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

from factory.motion import pinchdiag as pd

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "motion" / "pinchdiag"
B6, B4, B9 = ("b6star-20260929T074057Z.json", "b4-20260929T070517Z.json",
              "b9-20260929T103509Z.json")


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def runs():
    ex = {k: _load(n) for k, n in (("B6", B6), ("B4", B4), ("B9", B9))}
    return ex, {k: pd.build_models(v) for k, v in ex.items()}


def test_provenance_hashes_match_the_committed_excerpts():
    prov = json.loads((FIX / "provenance.json").read_text(encoding="utf-8"))
    assert set(prov["excerpts"]) == {B6, B4, B9}
    for name, row in prov["excerpts"].items():
        assert hashlib.sha256((FIX / name).read_bytes()).hexdigest() == row["excerpt_sha256"]
        assert len(row["sources"]) == 3
        for src in row["sources"].values():
            assert src["path"].startswith("builds/_work/lord-z-replay-r1/verify-d5f8fe43-")
            assert len(src["sha256"]) == 64


# ------------------------------------------------------------------ pure math

def test_halftan_forward_and_inverse_round_trip():
    l0 = pd.q_norm((0.1, 0.2, 0.3, 0.9))
    x, y, z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    m = pd.BoneModel("b", l0, [("s", -20, 20, y), ("t", -50, 50, z)], "test", twist_axis=x)
    want = {"s": 0.37, "t": -0.81}
    got, ang, off = m.inverse(m.forward(want))
    assert got["s"] == pytest.approx(0.37, abs=1e-9)
    assert got["t"] == pytest.approx(-0.81, abs=1e-9)
    assert ang["t"] == pytest.approx(-0.81 * 50, abs=1e-7)
    assert off == pytest.approx(0.0, abs=1e-5)


def test_twist_is_removed_before_the_swing_is_read():
    x, z = (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    m = pd.BoneModel("b", (0, 0, 0, 1), [("t", -45, 45, z)], "test", twist_axis=x)
    tw = (math.sin(math.radians(10)), 0.0, 0.0, math.cos(math.radians(10)))  # 20 deg twist
    local = pd.q_mul(m.forward({"t": 0.5}), tw)
    got, _, off = m.inverse(local)
    assert off == pytest.approx(20.0, abs=1e-6)
    assert abs(got["t"] - 0.5) < 0.02


def test_angle_to_muscle_is_not_clamped():
    assert pd.angle_to_muscle(38.25, -20, 20) == pytest.approx(1.9125)
    assert pd.angle_to_muscle(-40.0, -40, 35) == pytest.approx(-1.0)
    assert pd.muscle_to_angle(-0.5, -40, 35) == pytest.approx(-20.0)


def test_point_triangle_distance_regions():
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    assert pd._point_triangle_distance((0.2, 0.2, 0.5), a, b, c) == pytest.approx(0.5)
    assert pd._point_triangle_distance((-1, -1, 0), a, b, c) == pytest.approx(math.sqrt(2))
    assert pd._point_triangle_distance((1, 1, 0), a, b, c) == pytest.approx(math.sqrt(0.5))


# ------------------------------------------------------------ model validation

def test_thumb_model_reproduces_the_probes_baseline_muscles(runs):
    ex, models = runs
    for r in ("B6", "B9"):
        reading = pd.bind_reading(ex[r], models[r])
        for bone, row in reading.items():
            if "Thumb" not in bone:
                continue
            for name, value in row["bind_muscles"].items():
                assert value == pytest.approx(ex[r]["thumb_baselines"][name], abs=2e-4), (r, name)


def test_model_reproduces_unitys_round_trip_on_every_digit(runs):
    ex, models = runs
    for r in ("B6", "B9"):
        for bone, row in pd.bind_reading(ex[r], models[r]).items():
            # Distal twist axis is approximated (thumb check: <= 2.1 deg)
            limit = 0.2 if bone.endswith("Distal") else 0.02
            assert row["roundtrip_model_error_deg"] < limit, (r, bone, row)
            assert row["model_fit_residual_deg"] is None or row["model_fit_residual_deg"] < 0.05


def test_index_proximal_fit_is_an_orthonormal_frame_at_unity_default_limits(runs):
    _, models = runs
    for r in ("B6", "B9"):
        m = models[r]["LeftIndexProximal"]
        assert all(abs(n - 1.0) < 1e-3 for n in m.axis_norms)
        assert m.axis_orthogonality_deg == pytest.approx(90.0, abs=0.05)
        assert m.fit_residual_deg < 0.05


def test_twist_axis_approximation_measured_on_the_thumbs(runs):
    ex, models = runs
    for r in ("B6", "B9"):
        chk = pd.thumb_twist_axis_check(ex[r], models[r])
        assert max(chk.values()) < 2.5
        assert chk["LeftThumbIntermediate"] < 0.01


# ------------------------------------------------------- Q1: reference offset

def test_b4_and_b9_share_every_digit_frame(runs):
    ex, models = runs
    fc = pd.frame_change(ex["B4"], ex["B9"], models["B4"], models["B9"])
    worst = max(max([r["l0_moved_deg"]] + list(r["axis_moved_deg"].values())) for r in fc.values())
    assert worst < 0.02


def test_hand_carried_reference_tilts_every_digit_hinge(runs):
    ex, models = runs
    fc = pd.frame_change(ex["B6"], ex["B9"], models["B6"], models["B9"])
    assert fc["LeftIndexIntermediate"]["l0_moved_deg"] == pytest.approx(15.071, abs=0.01)
    assert fc["RightIndexIntermediate"]["l0_moved_deg"] == pytest.approx(12.154, abs=0.01)
    assert fc["LeftIndexIntermediate"]["axis_moved_deg"]["Left Index 2 Stretched"] == \
        pytest.approx(28.30, abs=0.05)
    assert fc["LeftThumbIntermediate"]["axis_moved_deg"]["Left Thumb 2 Stretched"] == \
        pytest.approx(19.43, abs=0.05)
    for bone, row in fc.items():
        if "Thumb" not in bone:
            assert min(row["axis_moved_deg"].values()) > 17.0, bone


def test_the_48_5_deg_little_distal_is_dropped_off_axis_bind(runs):
    ex, models = runs
    b9 = pd.bind_reading(ex["B9"], models["B9"])
    b6 = pd.bind_reading(ex["B6"], models["B6"])
    assert b9["RightLittleDistal"]["rest_world_move_deg"] == pytest.approx(48.55, abs=0.02)
    b4 = pd.bind_reading(ex["B4"], models["B4"])
    assert b4["RightLittleDistal"]["rest_world_move_deg"] == pytest.approx(48.48, abs=0.02)
    assert b6["RightLittleDistal"]["rest_world_move_deg"] == pytest.approx(20.41, abs=0.05)
    # the chain's three local moves are the off-axis parts of the bind, and
    # no dof is clamped (the bind reads inside [-1, 1])
    for r, reading in (("B9", b9), ("B6", b6)):
        for j in pd.JOINTS:
            row = reading["RightLittle" + j]
            assert row["rest_local_move_deg"] == pytest.approx(row["bind_off_axis_deg"], abs=0.05)
            assert all(abs(v) < 1.0 for v in row["bind_muscles"].values())
    assert sum(b9["RightLittle" + j]["bind_off_axis_deg"] for j in pd.JOINTS) == \
        pytest.approx(49.2, abs=0.3)


# --------------------------------------------- Q2: reconstruct the B6* pinch

def test_b6_pinch_self_inverse_recovers_the_logged_muscles(runs):
    ex, models = runs
    chain = pd.chain_for(ex["B6"]).order
    for st in ex["B6"]["pinch"]["starts"]:
        tgt = ex["B6"]["poses"]["pinch.Left.%d" % st["start"]]["local"]
        rec = pd.reconstruct(tgt, models["B6"], chain)
        for k, v in st["muscles"].items():
            assert rec["muscles"][k] == pytest.approx(v, abs=3e-3), (st["start"], k)


def test_b6_pinch_needs_out_of_range_muscles_under_b9(runs):
    ex, models = runs
    chain = pd.chain_for(ex["B9"]).order
    tgt = ex["B6"]["poses"]["pinch.Left.0"]["local"]
    rec = pd.reconstruct(tgt, models["B9"], chain)
    assert not rec["in_range"]
    assert rec["muscles"]["Left Index Spread"] == pytest.approx(1.9126, abs=2e-3)
    assert rec["muscles"]["Left Thumb 1 Stretched"] == pytest.approx(-1.0778, abs=2e-3)
    assert rec["muscles"]["Left Thumb Spread"] == pytest.approx(1.0267, abs=2e-3)
    # and parts of it are unreachable by ANY muscle: the hinges moved
    assert rec["off_axis_deg"]["LeftIndexIntermediate"] > 15.0
    assert rec["off_axis_deg"]["LeftThumbIntermediate"] > 10.0
    # every B6* contact start needs Index Spread > 1.3 under B9
    for st in ex["B6"]["pinch"]["starts"]:
        r = pd.reconstruct(ex["B6"]["poses"]["pinch.Left.%d" % st["start"]]["local"],
                           models["B9"], chain)
        assert r["muscles"]["Left Index Spread"] > 1.3


def test_surrogate_matches_the_probe_on_the_b9_starts(runs):
    ex, models = runs
    pads = pd.pads_for(ex["B9"])
    chain = pd.chain_for(ex["B9"]).order
    for st in ex["B9"]["pinch"]["starts"]:
        loc = {b: tuple(ex["B9"]["poses"]["pinch.Left.%d" % st["start"]]["local"][b])
               for b in chain}
        assert pd.surrogate_gap(pads, ex["B9"], loc) == pytest.approx(st["gap_mm"], abs=0.02)
        model_loc = pd.chain_locals(models["B9"], ex["B9"], st["muscles"])
        assert pd.surrogate_gap(pads, ex["B9"], model_loc) == pytest.approx(st["gap_mm"], abs=0.02)


def test_proposed_verification_predictions(runs):
    ex, models = runs
    pads = pd.pads_for(ex["B9"])
    for v in pd.PROPOSED_VERIFICATION:
        g = pd.surrogate_gap(pads, ex["B9"], pd.chain_locals(models["B9"], ex["B9"], v["muscles"]))
        assert g == pytest.approx(v["surrogate_mm"], abs=2e-3), v["id"]
    ids = {v["id"]: v for v in pd.PROPOSED_VERIFICATION}
    assert all(abs(x) <= 1.0 for x in ids["V1-in-range-optimum"]["muscles"].values())


# ------------------------------------------------------ Q3: joint curves

def test_index_spread_curve_shift_between_references(runs):
    _, models = runs
    m = pd.muscle_map(models["B6"], models["B9"], "LeftIndexProximal", "Left Index Spread")
    assert m["offset"] == pytest.approx(0.571, abs=0.005)
    assert m["scale"] == pytest.approx(0.922, abs=0.005)
    one = next(r for r in m["rows"] if r["from"] == 1.0)
    assert one["to"]["Left Index Spread"] > 1.4
    curl = pd.muscle_map(models["B6"], models["B9"], "LeftIndexProximal", "Left Index 1 Stretched")
    minus = next(r for r in curl["rows"] if r["from"] == -1.0)
    assert minus["to"]["Left Index Spread"] > 1.4      # B6's curl reads as B9 spread
