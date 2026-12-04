"""The new-key (CorrS/`also`) fitting path: driver coefficients come from the controller's own calibration (blend-tree hat over measured thresholds; an `also` shape's weight equals its host's), and the joint fit produces a nonzero
delta on the intended piece for a key that does not exist yet while existing keys stay solvable."""
import numpy as np

from tools.phase import driver_coefficients as DC
from tools.phase.corrective_fit import fit, welded_graph


def test_hat_is_full_at_own_threshold_linear_between_and_clamped():
    ch = [(0.238, {}), (0.4676, {"Corr_Hip90_R": 1.0, "CorrS_Hip90_R": 1.0}), (0.5687, {"Corr_Hip110_R": 1.0})]
    assert DC.hat(ch, 0.4676) == {"Corr_Hip90_R": 1.0, "CorrS_Hip90_R": 1.0}
    mid = DC.hat(ch, (0.4676 + 0.5687) / 2)
    assert abs(mid["Corr_Hip90_R"] - 0.5) < 1e-9 and abs(mid["Corr_Hip110_R"] - 0.5) < 1e-9 and abs(mid["CorrS_Hip90_R"] - 0.5) < 1e-9
    assert DC.hat(ch, 0.1) == {} and DC.hat(ch, 0.9) == {"Corr_Hip110_R": 1.0}


def test_predict_builds_children_from_fx_spec_and_report_and_validate_flags_disagreement(tmp_path):
    fx = {"joints": [{"param": "AFC_Hip_R", "keys": [{"angle": 90, "shape": "Corr_Hip90_R"}, {"angle": 109, "shape": "Corr_Hip110_R"}]}]}
    (tmp_path / "fx.txt").write_text("  AFC_Hip_R angle 90 measured 90.0 distance_mm 169.7 proximity 0.4676\n  AFC_Hip_R angle 109 measured 109.0 distance_mm 139.4 proximity 0.5687\n", encoding="utf-8")
    pred = DC.predict(fx, tmp_path / "fx.txt", {"AFC_Hip_R": 0.2381514}, {"AFC_Hip_R": 0.5687}, also={"Corr_Hip110_R": ["CorrS_Hip110_R"]})
    assert pred["AFC_Hip_R"]["Corr_Hip110_R"] == 1.0 and pred["AFC_Hip_R"]["CorrS_Hip110_R"] == 1.0
    assert DC.validate(pred, {"Corr_Hip110_R": 1.0, "CorrS_Hip110_R": 1.0}) == []
    assert DC.validate(pred, {"Corr_Hip110_R": 1.0, "CorrS_Hip110_R": 0.0}) == [("CorrS_Hip110_R", 1.0, 0.0)]


def test_a_new_key_with_host_weight_gets_a_nonzero_piece_scoped_delta():
    # four strip vertices in a row, one pose pushing them +z by 5 mm; the NEW key is the only support there, the EXISTING key supports two other vertices with no target
    rest = np.array([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.03, 0, 0], [1, 0, 0], [1.01, 0, 0]], float)
    tri = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 4]])
    wid = np.arange(len(rest))
    nbr = welded_graph(tri, wid)
    ids = np.arange(len(rest))
    strip = np.array([True, True, True, True, False, False])
    supports = {"CorrS_Hip110_R": strip, "Corr_Hip110_R": ~strip}
    posed = rest.copy()
    tgt = np.zeros_like(rest)
    tgt[strip] = [0, 0, 0.005]
    pose_data = {"rhip90": (posed, tgt)}
    weights = {"rhip90": {"CorrS_Hip110_R": 1.0, "Corr_Hip110_R": 1.0}}
    deltas, Rs = fit(rest, nbr, ids, pose_data, weights, supports, ridge=1e-6)
    new = np.linalg.norm(deltas["CorrS_Hip110_R"], axis=1)
    old = np.linalg.norm(deltas["Corr_Hip110_R"], axis=1)
    assert new[strip].min() > 0.004 and new[~strip].max() == 0.0                                # nonzero correction on the intended strip, nothing off-piece
    assert old.max() == 0.0                                                                     # the existing key had no target on its support: untouched
