"""AC-2.4: the outer-envelope / stack-thickness gate (Astra P2 must FAIL) and the cumulative-displacement gate (23.5 mm applied under an 8 mm cap must FAIL)."""
import numpy as np

from tests.unit.pipeline.test_s6_hybrid import tube
from tools.phase import displacement as DP
from tools.phase import s6_hybrid as HY


def test_P2_a_close_lining_behind_a_shell_40mm_out_passes_standoff_but_fails_the_outer_envelope():
    bv, bf = tube(0.15, 0.6, 1.1)
    iv, iff = tube(0.1545, 0.6, 1.1)
    ov, of = tube(0.19, 0.6, 1.1)
    gv, gf = np.vstack([iv, ov]), np.vstack([iff, of + len(iv)])
    assert HY.fitted_standoff(gv, gf, bv, bf, 0.75, 0.95)["pass"]                       # observed True (Astra P2): the nearest layer hugs
    env = HY.outer_envelope(gv, gf, bv, bf, 0.75, 0.95, outer_max_mm=14.0, thickness_max_mm=8.0)
    assert not env["pass"] and env["outer_max_mm"] > 35.0 and env["thickness_max_mm"] > 30.0


def test_a_single_hugging_wall_passes_the_outer_envelope_and_a_wrap_within_its_thickness_passes_the_sash_limit():
    bv, bf = tube(0.15, 0.6, 1.1)
    wall = HY.outer_envelope(*tube(0.1545, 0.6, 1.1), bv, bf, 0.75, 0.95, outer_max_mm=14.0, thickness_max_mm=8.0)
    assert wall["pass"] and wall["outer_max_mm"] < 6.0 and wall["uncovered"] == 0
    iv, iff = tube(0.1545, 0.6, 1.1)
    ov, of = tube(0.168, 0.6, 1.1)                                                       # a 13.5 mm wrap over a close lining
    gv, gf = np.vstack([iv, ov]), np.vstack([iff, of + len(iv)])
    assert HY.outer_envelope(gv, gf, bv, bf, 0.75, 0.95, outer_max_mm=26.0, thickness_max_mm=18.0)["pass"]
    assert not HY.outer_envelope(gv, gf, bv, bf, 0.75, 0.95, outer_max_mm=14.0, thickness_max_mm=8.0)["pass"]


def test_a_zone_with_no_garment_on_the_normal_is_uncovered_and_fails():
    bv, bf = tube(0.15, 0.6, 1.1)
    gv, gf = tube(0.1545, 0.6, 0.7)                                                      # the garment stops at z 0.7
    assert not HY.outer_envelope(gv, gf, bv, bf, 0.8, 0.95, outer_max_mm=14.0, thickness_max_mm=8.0)["pass"]


def test_cumulative_displacement_counts_every_stage_not_only_the_first_repair_need():
    n = 200
    V0 = np.zeros((n, 3))
    led = DP.Ledger(V0)
    X = V0.copy()
    for name in ("shell_fit", "fit_smooth", "exact_repair", "face_floor", "tail_rim"):
        X = X.copy()
        X[:10, 0] += 0.0047                                                              # 4.7 mm per stage on ten vertices; the FIRST repair need was 4.7 mm, under the 8 mm cap
        led.step(name, X)
    rep = led.report({"all": np.ones(n, bool), "rest": np.arange(n) >= 10}, cap_mm=8.0)
    assert rep["zones"]["all"]["max_net_mm"] > 23.0 and not rep["pass"] and not rep["zones"]["all"]["pass"]       # the 23.5 mm case under an 8 mm cap
    assert rep["zones"]["rest"]["pass"] and [s["stage"] for s in rep["steps"]] == ["shell_fit", "fit_smooth", "exact_repair", "face_floor", "tail_rim"]


def test_back_and_forth_repairs_are_counted_by_path_length_even_when_the_net_is_small():
    V0 = np.zeros((5, 3))
    led = DP.Ledger(V0)
    for k in range(6):
        led.step("ping" if k % 2 == 0 else "pong", V0 + (0.005 if k % 2 == 0 else 0.0))
    rep = led.report({"all": np.ones(5, bool)}, cap_mm=8.0)
    assert rep["zones"]["all"]["max_net_mm"] < 1e-9 and rep["zones"]["all"]["max_path_mm"] > 25.0 and not rep["pass"]   # sequential repair ping-pong fails
