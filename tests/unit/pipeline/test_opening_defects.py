"""Damaged-opening check (2026-10-24): crumple around the tail port.  Synthetic fixtures plus the calibration on the saved candidates (D smooth, f3 heavily crumpled, f4 crumpled) read against the generation's own surface.
Real-candidate tests skip when the bytes (sha256) are absent."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from tests.unit.pipeline.test_s6_hybrid import tube
from tools.phase import opening_defects as OD

ROOT = (0.0, 0.15)
SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship")
CAND = {"D": ("pieces-f2", "6737d9169bb638c3644d3b59c23232e37bc58c2f1827b8c17789558d374e19ce"),
        "f3": ("pieces-f3", "ef043554be6fdd5c3edfa9536ed4d5557c3cd0621251c4a4b62e91ffe1c3577d"),
        "f4": ("pieces-f4", "e373b63d411e9969a2d7bf867e6b5f28a8766351c9bb6144e40781be598ce8b0")}


def _wall(noise_mm=0.0, wavelength=0.012, seed=3):
    V, F = tube(0.15, 0.70, 1.10, nz=160, nth=360)
    V = V.copy()
    if noise_mm:
        rng = np.random.default_rng(seed)
        ph = rng.random(len(V)) * 0                      # deterministic ripple: a crumple of the cloth along z and around the tube
        th = np.arctan2(V[:, 1], V[:, 0])
        r = np.hypot(V[:, 0], V[:, 1])
        near = np.hypot(V[:, 0] - ROOT[0], V[:, 1] - ROOT[1]) < 0.12
        d = noise_mm / 1000.0 * np.sin(V[:, 2] / wavelength * 2 * np.pi + 5 * th) * near
        V[:, 0] = (r + d) * np.cos(th)
        V[:, 1] = (r + d) * np.sin(th)
    return V, F


def test_a_smooth_wall_passes_against_itself_as_the_reference():
    V, F = _wall()
    r = OD.tail_port_roughness(V, F, ROOT, (V, F), z_hi=1.07)
    assert r["pass"] and r["p90_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_a_crumpled_wall_fails_against_a_smooth_reference_for_the_roughness_not_the_shape():
    ref = _wall()
    V, F = _wall(noise_mm=3.0)
    r = OD.tail_port_roughness(V, F, ROOT, ref, z_hi=1.07)
    assert not r["pass"] and r["status"] == "FAIL" and r["p90_ratio"] > OD.RATIO_MAX and r["share_over_1mm"] > OD.SHARE_MAX_OVER


def test_a_source_that_is_itself_folded_is_the_standard_the_candidate_is_held_to_not_a_smooth_wall():
    folded_ref = _wall(noise_mm=3.0)
    same = OD.tail_port_roughness(*_wall(noise_mm=3.0), ROOT, folded_ref, z_hi=1.07)
    assert same["p90_ratio"] == pytest.approx(1.0, abs=0.05)                  # equally folded as the source: faithful, no new damage
    assert same["share_over_1mm"] > OD.SHARE_MAX_OVER                         # but the absolute share cap still refuses a heavily crumpled wall: a folded source needs the cap raised by a ruling, not silently
    assert not same["pass"]


def test_missing_reference_or_missing_zone_is_unmeasured_never_a_pass():
    V, F = _wall()
    assert OD.tail_port_roughness(V, F, ROOT, None)["status"] == "UNMEASURED"
    far = OD.tail_port_roughness(V, F, (5.0, 5.0), (V, F))
    assert far["status"] == "UNMEASURED" and far["pass"] is False


def _load(name):
    d, sha = CAND[name]
    p = SHIP / d / "trousers.npz"
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        pytest.skip("saved candidate %s absent or its bytes differ" % name)
    z = np.load(p)
    return z["V"].astype(float), z["F"]


@pytest.fixture(scope="module")
def source_ref():
    p = SHIP / "pieces-f4" / "trousers.source.npz"
    if not p.is_file():
        pytest.skip("pieces-f4 source.npz absent")
    z = np.load(p)
    return z["V"].astype(float), z["F"]


def test_calibration_on_the_saved_candidates_matches_what_is_seen(source_ref):
    root = (0.0, 0.1813)
    out = {n: OD.tail_port_roughness(*_load(n), root, source_ref) for n in ("D", "f3", "f4")}
    assert out["D"]["pass"] and out["D"]["p90_ratio"] < 1.0                   # D's port zone is smooth in the renders
    assert not out["f3"]["pass"] and out["f3"]["p90_ratio"] > 2.0              # f3: heavy fringe at the port and across the hip
    assert not out["f4"]["pass"] and 1.3 < out["f4"]["p90_ratio"] < 1.6 and out["f4"]["share_over_1mm"] > 0.05      # f4: ragged flap edges (visual observation vo-0008)
