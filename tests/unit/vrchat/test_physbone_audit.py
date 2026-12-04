from tools.phase.physbone_audit import audit


def test_clean_setup_passes_and_reads_the_contract():
    r = audit({"physbone_roots": ["Hips/Tail1|7", "Hips/Spine/Chest/Head/LeftEar1|2", "Hips/Spine/Chest/Head/RightEar1|2"]})
    assert r["ok"] and r["components"] == 3 and r["affected_transforms"] == 11 and r["pc_rating_components"] == "Excellent" and r["mobile_hard_cap_ok"]


def test_duplicate_and_nested_roots_are_flagged():
    r = audit({"physbone_roots": ["Hips/Tail1|7", "Hips/Tail1|7", "Hips/Tail1/Tail2|6"]})
    assert not r["ok"] and r["duplicate_roots"] == ["Hips/Tail1"] and r["nested_roots"] == ["Hips/Tail1/Tail2"]


def test_budget_over_the_mobile_cap_is_reported():
    r = audit({"physbone_roots": [f"Hips/B{i}|10" for i in range(9)]})
    assert not r["mobile_hard_cap_ok"] and r["pc_rating_components"] == "Medium"
