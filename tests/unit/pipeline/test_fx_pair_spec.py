"""fx_pair_spec.build: a banner's keys become samples of a 2D pair layer over two joints' parameters, gated by the piece's own toggle, and are removed from the one-joint layers."""
import pytest

from tools.phase import fx_pair_spec as FP

FX = {"gate_param": "Toggle_trousers", "joints": [
    {"param": "AFC_Hip_L", "keys": [{"angle": 90, "shape": "Corr_Hip90_L", "also": ["CorrB_Sit", "Other"]}, {"angle": 109, "shape": "Corr_Hip110_L"}]},
    {"param": "AFC_Hip_R", "keys": [{"angle": 90, "shape": "Corr_Hip90_R", "also": ["CorrB_Sit"]}]}], "extra_gates": [{"param": "Toggle_banner", "shapes": ["CorrB_Old"]}]}
S = [{"ax": 90, "ay": 90, "key": "CorrB_Sit"}, {"ax": 90, "ay": 0, "key": "CorrB_LSit"}, {"ax": 0, "ay": 90, "key": "CorrB_RSit"}]


def test_the_pair_layer_has_its_samples_a_rest_sample_and_the_gate():
    out = FP.build(FX, param_x="AFC_Hip_L", param_y="AFC_Hip_R", renderer="Garments", samples=S, gate_param="Toggle_banner")
    p = out["pairs"][0]
    assert p["param_x"] == "AFC_Hip_L" and p["param_y"] == "AFC_Hip_R"
    assert {"ax": 0, "ay": 0, "shape": ""} in p["samples"]                              # the rest sample exists, shape "" (no null strings in JsonUtility)
    assert {"ax": 90, "ay": 0, "shape": "CorrB_LSit"} in p["samples"]
    assert set(out["extra_gates"][0]["shapes"]) == {"CorrB_Old", "CorrB_Sit", "CorrB_LSit", "CorrB_RSit"}      # gated by the piece's toggle, old gated shapes kept


def test_the_piece_keys_leave_the_one_joint_layers_and_nothing_else_does():
    out = FP.build(FX, param_x="AFC_Hip_L", param_y="AFC_Hip_R", renderer="Garments", samples=S)
    assert out["joints"][0]["keys"][0]["also"] == ["Other"]                             # an unrelated `also` row stays
    assert "also" not in out["joints"][1]["keys"][0]
    assert FX["joints"][0]["keys"][0]["also"] == ["CorrB_Sit", "Other"]                 # the input is not mutated


def test_a_pair_needs_calibrated_parameters_and_unique_keys():
    with pytest.raises(ValueError):
        FP.build(FX, param_x="AFC_Hip_L", param_y="AFC_Missing", renderer="G", samples=S)
    with pytest.raises(ValueError):
        FP.build(FX, param_x="AFC_Hip_L", param_y="AFC_Hip_R", renderer="G", samples=S + [{"ax": 109, "ay": 109, "key": "CorrB_Sit"}])
