"""The opening record may lift a skin-through-cloth FAIL only when every binding and every figure holds (2026-11-26).  Each case below is a record that must NOT
be believed, beside the one that may."""
import copy
import json

import pytest

from tools.phase import skin_opening as SO
from tools.phase import skin_showthrough as SS

REQ = ("crouch", "sit")


def _world(tmp_path, crouch=4.4, sit=0.2):
    legacy = {"schema": SS.SCHEMA, "inputs": {"model": {"path": "m.fbx", "sha256": "a" * 64}}, "dump_evidence": {"dir": str(tmp_path), "files": {"rest_driven_V.f32": "b" * 64}},
              "poses": {"crouch": {"through_cloth": {"worst_view_projected_cm2": crouch}}, "sit": {"through_cloth": {"worst_view_projected_cm2": sit}}}}
    lp = tmp_path / "skin-showthrough.json"
    lp.write_text(json.dumps(legacy), encoding="utf-8")
    row = lambda whole, pen=0.0, pu=0.16: {"penetration_cm2": pen, "penetration_or_undecided_cm2": pu, "whole_through_cm2": whole, "posed_unverified_tubes": []}  # noqa: E731
    doc = {"schema": SO.SCHEMA, "first_record": {"path": str(lp), "sha256": SO._sha(lp)}, "inputs": legacy["inputs"], "dump": {"dir": str(tmp_path), "files": legacy["dump_evidence"]["files"]},
           "method": SO.method(), "required_poses": list(REQ), "tubes": 3, "rest_unverified_tubes": 0, "poses": {"crouch": row(crouch), "sit": row(sit)}}
    return legacy, lp, doc


def test_an_opening_only_record_bound_to_the_first_record_lifts_its_fail(tmp_path):
    legacy, lp, doc = _world(tmp_path)
    state, why = SO.resolve(legacy, lp, doc, required=REQ)
    assert state == "PASS" and "crouch" in why and "How that skin looks is not judged" in why


def test_penetration_fails_and_undecided_is_never_clean(tmp_path):
    legacy, lp, doc = _world(tmp_path)
    d = copy.deepcopy(doc); d["poses"]["crouch"].update(penetration_cm2=1.36, penetration_or_undecided_cm2=1.36)
    assert SO.resolve(legacy, lp, d, required=REQ) == ("FAIL", "skin came THROUGH the cloth: crouch 1.36 cm2")
    d = copy.deepcopy(doc); d["poses"]["crouch"].update(penetration_or_undecided_cm2=1.12, posed_unverified_tubes=[2])
    state, why = SO.resolve(legacy, lp, d, required=REQ)
    assert state == "FAIL" and "cannot tell an opening from a penetration" in why and "posed cloth tube not closed" in why
    d = copy.deepcopy(doc); d["poses"]["sit"].update(penetration_cm2=1.0, penetration_or_undecided_cm2=1.0, whole_through_cm2=0.2)       # a pose the first record passed
    assert SO.resolve(legacy, lp, d, required=REQ)[0] == "FAIL"


@pytest.mark.parametrize("case", ["no_record", "other_schema", "first_record_changed", "other_inputs", "other_dump_files", "no_dump_files", "other_classifier", "other_required", "pose_missing",
                                  "over_limit_pose_outside_required_missing", "not_finite", "negative", "bool_figure", "penetration_exceeds_sum", "sum_exceeds_whole", "whole_not_the_first_records",
                                  "no_tube_list", "no_rest_unverified_count", "garbage_rows"])
def test_a_record_that_cannot_be_trusted_leaves_the_fail_standing(tmp_path, case):
    legacy, lp, doc = _world(tmp_path)
    d = copy.deepcopy(doc)
    if case == "no_record":
        d = None
    elif case == "other_schema":
        d["schema"] = "af-skin-opening/0"
    elif case == "first_record_changed":
        lp.write_text(json.dumps(dict(legacy, note="measured again")), encoding="utf-8")
    elif case == "other_inputs":
        d["inputs"] = {"model": {"path": "m.fbx", "sha256": "c" * 64}}
    elif case == "other_dump_files":
        d["dump"]["files"] = {"rest_driven_V.f32": "d" * 64}
    elif case == "no_dump_files":
        d["dump"]["files"] = {}; legacy["dump_evidence"]["files"] = {}
    elif case == "other_classifier":
        d["method"] = dict(d["method"], classifier_sha256="e" * 64)
    elif case == "other_required":
        d["required_poses"] = ["crouch"]
    elif case == "pose_missing":
        del d["poses"]["sit"]
    elif case == "over_limit_pose_outside_required_missing":
        legacy["poses"]["frog"] = {"through_cloth": {"worst_view_projected_cm2": 3.0}}
        lp.write_text(json.dumps(legacy), encoding="utf-8"); d["first_record"]["sha256"] = SO._sha(lp)
    elif case == "not_finite":
        d["poses"]["crouch"]["penetration_cm2"] = float("nan")
    elif case == "negative":
        d["poses"]["crouch"]["penetration_cm2"] = -0.1
    elif case == "bool_figure":
        d["poses"]["crouch"]["penetration_cm2"] = False
    elif case == "penetration_exceeds_sum":
        d["poses"]["crouch"].update(penetration_cm2=0.5, penetration_or_undecided_cm2=0.1)
    elif case == "sum_exceeds_whole":
        d["poses"]["sit"].update(penetration_or_undecided_cm2=0.9)
    elif case == "whole_not_the_first_records":
        d["poses"]["crouch"]["whole_through_cm2"] = 0.3
    elif case == "no_tube_list":
        del d["poses"]["crouch"]["posed_unverified_tubes"]
    elif case == "no_rest_unverified_count":
        d["rest_unverified_tubes"] = None
    elif case == "garbage_rows":
        d["poses"] = {"crouch": "clean", "sit": 7}
    state, why = SO.resolve(legacy, lp, d, required=REQ)
    assert state == "FAIL" and why


def test_the_first_record_is_not_touched_by_this_module():
    import inspect
    src = inspect.getsource(SO)
    assert "skin-showthrough.json\").write" not in src and "legacy_path.write" not in src


def _producer_world(tmp_path):
    dump = tmp_path / "dump"; dump.mkdir()
    (dump / "rest_driven_V.f32").write_bytes(b"rest")
    (dump / "crouch_driven_V.f32").write_bytes(b"crouch")
    files = {f.name: SO._sha(f) for f in dump.iterdir()}
    legacy = {"schema": SS.SCHEMA, "inputs": {"model": {"path": "m.fbx", "sha256": "a" * 64}}, "dump_evidence": {"dir": str(dump), "files": files},
              "poses": {"crouch": {"through_cloth": {"worst_view_projected_cm2": 4.4}}}}
    (tmp_path / "skin-showthrough.json").write_text(json.dumps(legacy), encoding="utf-8")
    row = {"penetration_cm2": 0.0, "penetration_view": "v", "penetration_or_undecided_cm2": 0.1, "pu_view": "v", "whole_through_cm2": 4.4, "whole_view": "v", "in_whole_view": {}, "old_check_cm2": 4.4,
           "posed_unverified_tubes": []}
    return dump, legacy, {"tubes": 1, "unverified_tubes": 0, "poses": {"crouch": row}}


def test_the_producer_binds_what_it_read_and_an_unchanged_run_resolves(tmp_path):
    dump, legacy, res = _producer_world(tmp_path)
    doc = SO.build(tmp_path, required=("crouch",), run=lambda d, poses: res)
    assert doc["first_record"]["sha256"] == SO._sha(tmp_path / "skin-showthrough.json")
    assert SO.resolve(legacy, tmp_path / "skin-showthrough.json", doc, required=("crouch",))[0] == "PASS"


@pytest.mark.parametrize("mutate", ["dump_file_during_run", "dump_file_removed_during_run", "first_record_replaced_during_run", "dump_already_changed"])
def test_the_producer_refuses_when_anything_it_read_changes_under_it(tmp_path, mutate):
    dump, legacy, res = _producer_world(tmp_path)

    def run(d, poses):
        if mutate == "dump_file_during_run":
            (dump / "crouch_driven_V.f32").write_bytes(b"another pose")
        elif mutate == "dump_file_removed_during_run":
            (dump / "crouch_driven_V.f32").unlink()
        elif mutate == "first_record_replaced_during_run":
            (tmp_path / "skin-showthrough.json").write_text(json.dumps(dict(legacy, note="another measurement")), encoding="utf-8")
        return res

    if mutate == "dump_already_changed":
        (dump / "rest_driven_V.f32").write_bytes(b"not what was measured")
    with pytest.raises(ValueError):
        SO.build(tmp_path, required=("crouch",), run=run)
