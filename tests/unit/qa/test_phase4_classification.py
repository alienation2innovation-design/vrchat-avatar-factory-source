"""Phase 4 classification wiring in the carrier-control derivation (synthetic rows; no carrier is built or measured)."""
from __future__ import annotations

from factory.qa import face_key_dispositions as KD
from tools import relay_fidelity_carrier_control as K


def _prop(**over):
    geo = {"matched_view_max": {"depth_p95_norm": 0.007, "resid_inward_max_mm": 0.8, "resid_inward_component_mm2": 12.0, "unmasked_depth_dev_max_norm": None, "unmasked_depth_dev_p99_norm": 0.066, "normal_p99_deg": None}, "normal_p99_deg_max": 80.0,
           "material_mismatch_max": 0.02}
    loc = {"max": {"depth_tile_mean_x1": None}, "min": {}}
    geo.update(over.get("geo", {}))
    return {"geometry": geo, "local": loc}


def _app(**over):
    a = {"matched_view_max": {"albedo_err_mean": None, "albedo_err_p95": 0.05, "albedo_bad_fraction": 0.01}, "matched_view_min": {"eye_side_margin": None}, "global_max": {}}
    a.update(over)
    return a


def _row(rid, pol, agg, violates=(), local_violates=()):
    return {"id": rid, "polarity": pol, "agg": agg, "violates": list(violates), "local_violates": list(local_violates), "local_agg": {}}


def _rows(**over):
    pos = {"depth_p95_norm": 0.003, "unmasked_depth_dev_p99_norm": 0.01, "resid_inward_max_mm": 0.0, "resid_inward_component_mm2": 0.0, "unmasked_depth_dev_max_norm": 0.5, "normal_p99_deg": 20.0, "albedo_err_mean": 0.01, "albedo_err_p95": 0.02,
           "albedo_bad_fraction": 0.0, "eye_side_margin": 0.3, "ch.miss_fraction": 0.0, "ch.normal_angle_p95_deg": 1.0}
    neg_dent = {**pos, "resid_inward_max_mm": 2.0, "resid_inward_component_mm2": 60.0, "unmasked_depth_dev_max_norm": 0.5}
    neg_miss = {**pos, "ch.miss_fraction": 0.002}
    neg_blur = {**pos, "albedo_err_p95": 0.2, "albedo_err_mean": 0.09}
    rows = [_row("FW1", "positive", pos), _row("FW2", "positive", dict(pos)),
            _row("N27_dent_forehead_8mm_2mm", "negative", neg_dent, violates=("unmasked_depth_dev_max_norm", "resid_inward_max_mm")),
            _row(K.P4.N32["id"], "negative", neg_miss, violates=("ch.miss_fraction",)),
            _row("N11_bake_blurred_r3", "negative", neg_blur, violates=("albedo_err_mean", "albedo_err_p95"))]
    rows.extend(over.get("extra", []))
    return rows


def test_a_null_key_with_limited_replacements_that_flag_every_declaring_negative_is_DIAGNOSTIC_with_the_proof():
    ch, cls, disp, sc = K.phase4_classify(_prop(), _app(), {"miss_fraction": 0.001, "normal_angle_p95_deg": 2.0, "albedo_err_p95": 0.05, "albedo_bad_fraction": 0.01}, _rows())
    assert cls["unmasked_depth_dev_max_norm"]["class"] == "DIAGNOSTIC"
    assert disp["unmasked_depth_dev_max_norm"]["coverage"] == {"N27_dent_forehead_8mm_2mm": ["resid_inward_max_mm", "resid_inward_component_mm2"]}
    assert cls["albedo_err_mean"]["class"] == "DIAGNOSTIC" and "albedo_err_p95" in disp["albedo_err_mean"]["coverage"]["N11_bake_blurred_r3"]
    assert set(disp) >= {"unmasked_depth_dev_max_norm", "albedo_err_mean"}


def test_a_declaring_negative_no_replacement_flags_leaves_the_key_OPEN_and_names_it():
    rows = _rows()
    rows[2]["agg"]["resid_inward_max_mm"] = 0.0               # the dent is no longer seen by the residual keys
    rows[2]["agg"]["resid_inward_component_mm2"] = 0.0
    rows[2]["agg"]["depth_p95_norm"] = 0.001
    rows[2]["agg"]["unmasked_depth_dev_p99_norm"] = 0.01
    _, cls, disp, _ = K.phase4_classify(_prop(), _app(), {"miss_fraction": 0.001}, rows)
    assert cls["unmasked_depth_dev_max_norm"]["class"] == "OPEN" and cls["unmasked_depth_dev_max_norm"]["uncovered"] == ["N27_dent_forehead_8mm_2mm"]
    assert "unmasked_depth_dev_max_norm" not in disp


def test_a_replacement_without_a_numeric_limit_makes_the_key_OPEN():
    prop = _prop()
    prop["geometry"]["matched_view_max"]["resid_inward_max_mm"] = None
    prop["geometry"]["matched_view_max"]["resid_inward_component_mm2"] = None
    prop["geometry"]["matched_view_max"]["depth_p95_norm"] = None
    _, cls, _, _ = K.phase4_classify(prop, _app(), {"miss_fraction": 0.001}, _rows())
    assert cls["unmasked_depth_dev_max_norm"]["class"] == "OPEN"


def test_miss_fraction_becomes_the_structural_zero_rule_only_when_every_positive_is_exactly_zero():
    ch, cls, _, sc = K.phase4_classify(_prop(), _app(), {"miss_fraction": 0.0009}, _rows())
    assert ch["miss_fraction"] == KD.STRUCTURAL_ZERO_MISSING and cls["ch.miss_fraction"]["class"] == "STRUCTURAL" and sc["ch.miss_fraction"]["derived_midpoint_discarded"] == 0.0009
    rows = _rows()
    rows[1]["agg"]["ch.miss_fraction"] = 1e-6                  # a positive that misses a sample: the exact rule would fail it, so the key is not made structural
    ch2, cls2, _, sc2 = K.phase4_classify(_prop(), _app(), {"miss_fraction": 0.0009}, rows)
    assert ch2["miss_fraction"] == 0.0009 and sc2["ch.miss_fraction"]["positives_all_exactly_zero"] is False
    assert "ch.miss_fraction" not in cls2 or cls2["ch.miss_fraction"]["class"] != "STRUCTURAL"


def test_a_required_key_without_a_separating_limit_stays_OPEN_never_a_number():
    _, cls, _, _ = K.phase4_classify(_prop(), _app(), {"miss_fraction": 0.001}, _rows())
    assert cls["eye_side_margin"]["class"] == "OPEN" and "REQUIRED" in cls["eye_side_margin"]["reason"]


def test_a_key_with_no_declared_mechanism_is_OPEN():
    prop = _prop()
    prop["local"]["max"]["albedo_largest_component_fraction"] = None            # a null key the Phase 4 declaration names no mechanism for
    _, cls, _, _ = K.phase4_classify(prop, _app(), {"miss_fraction": 0.001}, _rows())
    assert cls["albedo_largest_component_fraction"] == {"class": "OPEN", "reason": "no declared replacement, structural rule or requirement"}


def test_the_class_block_carries_the_dispositions_in_its_hash():
    from factory.qa import face_fidelity as FF
    _, cls, disp, _ = K.phase4_classify(_prop(), _app(), {"miss_fraction": 0.001}, _rows())
    base = {"thresholds": {"matched_view_max": {}}, "appearance_thresholds": {}, "local_defect_thresholds": {}, "channel_thresholds": {"max": {}}}
    a = FF.threshold_class_sha(FF.CLASS_OPTIMIZED_CARRIER, base)
    b = FF.threshold_class_sha(FF.CLASS_OPTIMIZED_CARRIER, {**base, KD.BLOCK: disp})
    assert a != b
