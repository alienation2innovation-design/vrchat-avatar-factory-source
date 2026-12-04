"""Fitted-waistband flap flattening (`s6t_run.flatten_flaps`, intent-bound `hybrid.flap_flatten`): a thin ridge standing proud of the cloth wall is compressed as a mesh field; hugging cloth and ordinary relief are left alone."""
import numpy as np

from tools.phase import intent_plan as IP
from tools.phase import s6_hybrid as HY
from tools.phase import s6t_run as T
from tests.unit.pipeline.test_silhouette_clearance_limit import _body, _shell

CFG = {**IP.FLAP_FLATTEN, "z_lo": 0.90, "z_ramp_m": 0.01}


def _setup(ridge_mm):
    """A hugging shell (4 mm) with a second sheet over a window of it standing `ridge_mm` above the wall (a trim flap: two layers over one patch)."""
    BV, BF = _body(r=0.10, z0=0.5, z1=1.3)
    V, F = _shell(r=0.104, z0=0.60, z1=1.20, nz=200, nth=128)
    V2, F2 = _shell(r=0.104 + ridge_mm / 1000.0, z0=1.00, z1=1.05, nz=60, nth=128)
    ang = np.arctan2(V2[:, 1], V2[:, 0])
    win = (ang > 0.0) & (ang < 0.6)
    keepf = win[F2].all(1)
    VV = np.vstack([V, V2])
    FF = np.vstack([F, F2[keepf] + len(V)])
    ridge = np.zeros(len(VV), bool)
    ridge[len(V):] = win
    return VV, FF, ridge, HY.BodyOffset(BV, BF)


def _stand(P, ids):
    return (np.hypot(P[ids, 0], P[ids, 1]) - 0.10) * 1000.0


def test_a_thin_flap_standing_20_mm_proud_is_compressed_and_the_rest_is_untouched():
    V, F, ridge, bo = _setup(20.0)
    out, info = T.flatten_flaps(V, F, bo, CFG)
    assert info["seeds"] > 0 and info["max_compress_mm"] > 8.0
    assert _stand(V, ridge).max() > 22.0
    assert _stand(out, ridge).max() < 14.0
    far = (np.arctan2(V[:, 1], V[:, 0]) < -0.5) & ~ridge                  # away from the flap the cloth does not move
    assert np.abs(out[far] - V[far]).max() < 1e-9


def test_ordinary_relief_below_the_trigger_and_cloth_below_the_zone_are_not_touched():
    V, F, ridge, bo = _setup(2.0)                                         # 2 mm relief: under the 3 mm onset
    out, info = T.flatten_flaps(V, F, bo, CFG)
    assert info["seeds"] == 0 and np.array_equal(out, V)
    V, F, ridge, bo = _setup(20.0)
    out, info = T.flatten_flaps(V, F, bo, {**CFG, "z_lo": 1.30})          # the ridge is below the declared zone
    assert info["seeds"] == 0 and np.array_equal(out, V)


def test_the_setting_is_part_of_the_bound_plan():
    assert IP.FLAP_FLATTEN["cap_m"] > IP.FLAP_FLATTEN["onset_m"] > 0
