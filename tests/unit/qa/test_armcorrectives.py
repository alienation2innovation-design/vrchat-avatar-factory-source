"""`factory.qa.armcorrectives`: Unity's bake against Blender's solved frame.

Synthetic fixtures, labelled so: a probe whose baked body IS the
corrected frame (after the axis conversion the FBX import applies) must
read zero; one whose bake is the UNcorrected skin must read the size of
the correction; and a probe with no corrective declared is a refusal,
never a pass.
"""
from __future__ import annotations

import numpy as np

from factory.qa import armcorrectives as ac


def _expectations(rest, corrected):
    return {"schema": "af-arm-corrective-expectations/1", "sides": {"Left": {"flex90": {
        "key": "LZ_Corrective_Left_Flex90", "contact_distance_mm": 127.594, "proximity": 0.362,
        "expected_key_values": {"LZ_Corrective_Left_Flex90": 1.0},
        "region_vertices": list(range(len(rest))), "rest_mm": rest, "posed_corrected_mm": corrected}}}}


def _probe(baked_m, weight=1.0, distance=127.594):
    return {"correctives": {"mechanism": "contacts -> FX tree"},
            "corrective_probe": {"declared": True, "sides": [{"side": "Left", "poses": [{
                "pose": "flex90", "flexion_deg": 90.0, "contact_distance_mm": distance, "proximity": 0.362,
                "animator_vs_expression_max": 0.0,
                "weights": [{"renderer": "Beeruz_Body", "key": "LZ_Corrective_Left_Flex90", "animator": weight, "expression": 1.0}],
                "baked": [{"renderer": "Beeruz_Body", "vertices": len(baked_m), "positions_m_flat": list(np.asarray(baked_m).reshape(-1))}]}]}]}}


def test_a_bake_that_is_the_corrected_frame_reads_zero():
    rest = [[500.0, 10.0, 1000.0], [510.0, 12.0, 1010.0], [520.0, 8.0, 1020.0]]
    corrected = [[505.0, 10.0, 1002.0], [516.0, 13.0, 1011.0], [523.0, 7.0, 1025.0]]
    baked = ac.blender_to_unity_m(corrected)
    out = ac.compare(_probe(baked), _expectations(rest, corrected))
    assert out["refusals"] == []
    assert out["worst"]["corrected_skin_expected_to_baked_max_mm"] < 1e-6
    assert out["worst"]["contact_distance_difference_mm"] == 0.0
    assert out["worst"]["animator_weight_mismatch"] == 0.0


def test_a_bake_that_is_the_uncorrected_skin_reads_the_correction():
    rest = [[500.0, 10.0, 1000.0], [510.0, 12.0, 1010.0]]
    corrected = [[512.0, 10.0, 1000.0], [522.0, 12.0, 1010.0]]     # 12 mm of correction
    baked = ac.blender_to_unity_m(rest)                             # the skin without it
    out = ac.compare(_probe(baked), _expectations(rest, corrected))
    assert abs(out["worst"]["corrected_skin_expected_to_baked_max_mm"] - 12.0) < 1e-6


def test_the_animator_disagreeing_with_blender_is_recorded():
    rest = [[500.0, 10.0, 1000.0]]
    corrected = [[501.0, 10.0, 1000.0]]
    out = ac.compare(_probe(ac.blender_to_unity_m(corrected), weight=0.5), _expectations(rest, corrected))
    assert out["worst"]["animator_weight_mismatch"] == 0.5


def test_no_probe_is_a_refusal_not_a_pass():
    out = ac.compare({"corrective_probe": {"declared": False}}, _expectations([[0, 0, 0]], [[0, 0, 0]]))
    assert out["refusals"]
    assert "worst" not in out


def test_the_axis_conversion_is_the_one_the_bind_check_detected():
    # LeftHand: Blender (580, -12, 934) mm was imported by Unity at (-0.580, 0.934, 0.012) m
    unity = ac.blender_to_unity_m([[580.086, -12.101, 934.237]])[0]
    assert np.allclose(unity, [-0.580086, 0.934237, 0.012101])
