"""`tools.af.admitted_run`: a Blender family is launched only when physical
memory holds the measured floor plus its demand, and an unanswered query or a
missing measurement never reads as room (2026-09-27: attempt 15 was stopped by
the host at h12 for low memory)."""
import json

from tools.af.admitted_run import admission, family_demand


def test_admits_only_above_floor_plus_demand():
    assert admission(9.5, 6.0, 3.0)[0] is True
    ok, why = admission(8.9, 6.0, 3.0)
    assert ok is False and "9.00" in why


def test_an_unanswered_query_admits_nothing():
    ok, why = admission(None, 6.0, 0.0)
    assert ok is False and "did not answer" in why


def test_demand_is_the_measurement_when_one_exists(tmp_path):
    f = tmp_path / "demand.json"
    f.write_text(json.dumps({"families": {"fam": {"peak_blender_gib": 2.4, "measured_utc": "T",
                                                  "attribution": "owned_process_tree",
                                                  "blender_only_peak_gib": 1.1}}}))
    assert family_demand("fam", 9.0, f) == (2.4, "MEASURED T")


def test_demand_without_a_measurement_is_declared_provisional(tmp_path):
    gib, src = family_demand("fam", 3.0, tmp_path / "absent.json")
    assert gib == 3.0 and src.startswith("PROVISIONAL")


def test_only_the_launched_childs_own_tree_is_attributed():
    from tools.af.admitted_run import owned_tree
    table = {10: (1, "python.exe", 0.1, ""), 11: (10, "blender.exe", 2.0, ""), 12: (11, "blender.exe", 0.5, ""),
             20: (1, "blender.exe", 9.0, "another session's Blender")}
    assert owned_tree(table, 10) == {10, 11, 12}


def test_a_stage_is_named_by_its_blender_childs_own_out_argument():
    from tools.af.admitted_run import stage_of
    assert stage_of(r'blender.exe -b --python s.py -- --subject a.blend --out C:\w\hands-1\h9_digit_rig') == "h9_digit_rig"
    assert stage_of("blender -- --out C:/w/hands-1/a2_arm_centreline/centreline.json") == "a2_arm_centreline"
    assert stage_of("blender -b --python x.py") is None


def test_a_host_wide_record_is_not_a_measured_demand(tmp_path):
    f = tmp_path / "demand.json"
    f.write_text(json.dumps({"families": {"fam": {"peak_blender_gib": 1.1, "measured_utc": "T"}}}))
    gib, src = family_demand("fam", 3.0, f)
    assert gib == 3.0 and "not attributed" in src
    f.write_text(json.dumps({"families": {"fam": {"peak_blender_gib": 1.1, "measured_utc": "T",
                                                  "attribution": "owned_process_tree"}}}))
    gib, src = family_demand("fam", 3.0, f)
    assert gib == 3.0 and "Blender-only" in src          # recorded before whole-tree demand
    f.write_text(json.dumps({"families": {"fam": {"peak_blender_gib": 1.1, "measured_utc": "T",
                                                  "attribution": "owned_process_tree",
                                                  "blender_only_peak_gib": 0.9}}}))
    assert family_demand("fam", 3.0, f) == (1.1, "MEASURED T")
