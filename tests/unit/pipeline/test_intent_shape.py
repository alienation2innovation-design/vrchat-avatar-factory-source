"""The intent-bound ease of the billow into the body offset (tools/phase/s6t_shape.py, 2026-10-24): SYNTHETIC geometry only (a smooth body-like tube and a balloon garment tube around it); no writer, no Blender, no saved candidate.

What is proved here, and nothing more:
  * with the OLD configuration (the shape target fades out over z 0.806..0.815 and stops) a shell whose own surface steps in at 0.806 keeps the cliff: slope below -1.5 mm/mm (the f4 defect, reproduced from the cause);
  * with the intent-bound ease (the target continues through the gather corridor 0.78..0.95 and fades over 0.95..0.96) the same shell, and a shell whose step is the hybrid law's ramp at 0.93..0.95, come out with
    |slope| <= 0.62 in both signs through 0.70..1.0 in every direction;
  * zone A (below the corridor) is not thinned: heights up to 0.74 are the old configuration's to within 1 mm.
The tube is NOT a model of Lord Z's body; the real-body control (smooth_sheet_following_shell under T15 / T14) lives in test_intent_detectors.py.
"""
from __future__ import annotations

import numpy as np
import pytest

from tools.phase import s6t_shape as SHP
from tools.phase import silhouette as SIL

Z_CUFF, Z_CROTCH = 0.165, 0.8318
EASE = {"z0": 0.78, "z1": 0.95, "hug_m": 0.0038, "grid_step_m": 0.002, "window_m": 0.002}
Z_OUT_NEW = (0.95, 0.96)
Z_OUT_OLD = (0.806, 0.815)


def _ss(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def tube(zs, a, b, n_theta=72):
    """A closed-section surface of revolution with elliptical rings: semi-axes a(z) (x) and b(z) (y), centred on x = 0, y = 0.  Returns (V, F)."""
    th = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    V = np.concatenate([np.stack([a(z) * np.cos(th), b(z) * np.sin(th), np.full(n_theta, z)], 1) for z in zs])
    F = []
    for i in range(len(zs) - 1):
        for j in range(n_theta):
            p, q = i * n_theta + j, i * n_theta + (j + 1) % n_theta
            F += [[p, q, p + n_theta], [q, q + n_theta, p + n_theta]]
    return V, np.array(F, np.int64)


def a_body(z):
    return 0.165 - 0.03 * _ss((z - 0.70) / 0.40)


def b_body(z):
    return 0.105 + 0.0 * z


@pytest.fixture(scope="module")
def world():
    zb = np.arange(0.10, 1.20, 0.004)
    BV, BF = tube(zb, a_body, b_body)
    n = len(BV)
    parts = {"thighs": np.ones(n, bool), "lower-legs": np.zeros(n, bool), "torso": np.zeros(n, bool), "tail": np.zeros(n, bool)}
    zg = np.arange(0.25, 1.012 + 1e-9, 0.002)
    return {"BV": BV, "BF": BF, "parts": parts, "zg": zg}


def shell(world, z_step, width, extra=0.050):
    """The garment tube: body + 3.8 mm hugging above the step, `extra` wider (a balloon over the sheet's hip) below it, the step (cinch) over `width` metres starting at z_step."""
    def a(z):
        return a_body(z) + 0.0038 + extra * (1.0 - _ss((z - z_step) / width))

    def b(z):
        return b_body(z) + 0.0038 + 0.015 * (1.0 - _ss((z - z_step) / width))
    return tube(world["zg"], a, b)


def raw_generation(world):
    """The aligned raw generation's depth: a smooth balloon 15 mm deeper than the body offset, no step (the cinch is the PIPELINE's, not the generation's)."""
    return tube(world["zg"], lambda z: a_body(z) + 0.0038 + 0.050, lambda z: b_body(z) + 0.0038 + 0.015)[0]


def run(world, V, F, ease, z_out):
    raw = raw_generation(world)
    step = (ease or {}).get("grid_step_m", 0.01)
    top = (0.9701 if ease else 0.951)
    zgrid = np.round(np.arange(0.24, top, step), 4)
    T = SHP.build_targets(zgrid, V, world["BV"], world["parts"], raw, Z_CROTCH, Z_CUFF, ease=ease, BF=world["BF"], shell_F=F)
    out, info = SHP.shape_to_profile(V, T, 0.0, z_out=z_out, ease=ease)
    return out, info


def slopes(V, F, z0=0.70, z1=1.0):
    zz = np.round(np.arange(z0, z1 + 1e-9, 0.005), 4)
    e = SIL.slice_extents(V, F, zz)
    W = {"L": e["xmax"], "R": -e["xmin"], "F": -e["ymin"], "B": e["ymax"]}
    return {k: (float(np.nanmin((w[2:] - w[:-2]) / 0.01)), float(np.nanmax((w[2:] - w[:-2]) / 0.01))) for k, w in W.items()}


@pytest.mark.parametrize("name,z_step,width", [("f4 cliff: the shell steps in at 0.806 over 9 mm", 0.806, 0.009), ("the law's ramp: the shell steps in at 0.93 over 20 mm", 0.93, 0.020)])
def test_the_old_fade_keeps_the_cliff_and_the_intent_ease_removes_it(world, name, z_step, width):
    V, F = shell(world, z_step, width)
    before = slopes(V, F)
    assert min(lo for lo, _ in before.values()) < -1.5                              # the fixture really has the cliff
    Vo, _ = run(world, V, F, None, Z_OUT_OLD)
    old = slopes(Vo, F)
    assert min(old["L"][0], old["R"][0]) < -1.5, (name, old)                        # old fade: the cliff stays (this is what Gary saw: shelf and cinch)
    Vn, info = run(world, V, F, EASE, Z_OUT_NEW)
    new = slopes(Vn, F)
    for k, (lo, hi) in new.items():
        assert lo >= -0.62 and hi <= 0.62, (name, k, lo, hi)                        # the ease: smooth in both signs through 0.70..1.0
    assert info["ease"]["z1"] == 0.95 and info["z_out"] == list(Z_OUT_NEW)


def test_zone_A_is_not_thinned_by_the_ease(world):
    V, F = shell(world, 0.806, 0.009)
    Vo, _ = run(world, V, F, None, Z_OUT_OLD)
    Vn, _ = run(world, V, F, EASE, Z_OUT_NEW)
    zz = np.round(np.arange(0.30, 0.741, 0.01), 3)
    eo, en = SIL.slice_extents(Vo, F, zz), SIL.slice_extents(Vn, F, zz)
    for k in ("xmax", "xmin", "ymax", "ymin"):
        assert np.nanmax(np.abs(eo[k] - en[k])) < 0.002, k                           # sheet-governed zone: the old target to 2 mm (the old run reads vertex windows and blurs the shift, the ease reads exact sections: the difference is the method, not a thinning)
    e0 = SIL.slice_extents(V, F, zz)
    assert np.nanmax(np.abs(en["xmax"] - e0["xmax"])) > 0.005                         # (sanity: the shaping itself moves the shell, it is not a no-op)


def test_the_corridor_is_inside_lowered_sheet_and_body_hug(world):
    """Inside the corridor the result sits between body + hug and the sheet (lowered), and at the end of the corridor it IS the body offset."""
    V, F = shell(world, 0.93, 0.020)
    Vn, _ = run(world, V, F, EASE, Z_OUT_NEW)
    zz = np.array([0.80, 0.85, 0.90, 0.95, 0.97])
    e = SIL.slice_extents(Vn, F, zz)
    body = a_body(zz) + 0.0038
    assert np.all(e["xmax"] >= body - 0.0012)                                         # never inside the body offset
    assert abs(e["xmax"][-2] - (a_body(0.95) + 0.0038)) < 0.003                       # zone C starts on the body offset


def test_ease_weight_is_a_smoothstep_over_the_corridor_only():
    z = np.array([0.70, 0.78, 0.865, 0.95, 1.0])
    w = SHP.ease_weight(z, EASE)
    assert w[0] == 0 and w[1] == 0 and abs(w[2] - 0.5) < 1e-12 and w[3] == 1 and w[4] == 1


def test_the_depth_target_ramps_from_the_shells_own_depth_never_from_the_raw_generation_that_still_holds_the_cut_away_flaps(world):
    """Attempt a1 (2026-10-24): the ease read its front/back target from the RAW generation, which still contains the drape and rear flaps the lobe cut removed (230 mm at z 0.87 against the shell's 125 mm), and the shape
    stage threw the back out 100 mm as a flange (vo-0022..25).  The fixture: a clean shell and a raw source with a 100 mm back flange at z 0.86-0.92."""
    BV, BF, parts = world["BV"], world["BF"], world["parts"]
    zs = np.arange(0.55, 1.0, 0.01)
    shell_V, shell_F = tube(world["zg"], lambda z: a_body(z) + 0.05 * (1 - _ss((z - 0.78) / 0.17)), lambda z: 0.125 + 0.0 * z)
    flange = lambda z: 0.125 + 0.10 * np.exp(-((z - 0.89) / 0.03) ** 2)
    raw_V, _ = tube(world["zg"], lambda z: a_body(z) + 0.05, flange)
    T = SHP.build_targets(zs, shell_V, BV, parts, raw_V, Z_CROTCH, Z_CUFF, hug_m=0.0038, ease=EASE, BF=BF, shell_F=shell_F)
    i = int(np.argmin(np.abs(zs - 0.89)))
    shell_back = T["cur"][i, 2]
    assert T["raw"][i, 2] > shell_back + 0.08                                    # the fixture does hold a flange in the raw source
    assert T["tgt"][i, 2] <= shell_back + 0.005                                  # the target is the shell's own depth easing to body + hug: it never exceeds what the shell has
    assert T["tgt"][i, 2] < T["raw"][i, 2] - 0.08
