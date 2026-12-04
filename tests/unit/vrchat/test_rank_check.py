"""rank_check reads the dated contract: synthetic measured avatars land on the right tier (Good needs <= 70,000 tris; > 32,000 is not Excellent; a third skinned mesh is Medium)."""
from tools.phase import rank_check as R


def base(**kw):
    d = {"raw_triangles": 20000, "raw_texture_memory_mb": 30, "raw_skinned_meshes": 1, "raw_material_slots": 3, "raw_bones": 60, "raw_physbone_components": 2, "raw_physbone_affected_transforms": 10,
         "raw_physbone_colliders": 0, "raw_animators": 1}
    d.update(kw)
    return d


def test_excellent_then_good_then_medium_then_very_poor():
    assert R.check(base())["overall"] == "Excellent"
    assert R.check(base(raw_triangles=59714, raw_skinned_meshes=2))["overall"] == "Good"
    r = R.check(base(raw_skinned_meshes=3))
    assert r["categories"]["skinned_meshes"]["rating"] == "Medium" and r["overall"] == "Medium"
    assert R.check(base(raw_triangles=133000 + 37000))["overall"] == "Very Poor"


def test_mobile_table_is_read_from_the_same_contract():
    assert R.check(base(raw_triangles=9000, raw_skinned_meshes=1, raw_material_slots=1, raw_bones=70), "mobile")["categories"]["triangles"]["rating"] == "Good"
