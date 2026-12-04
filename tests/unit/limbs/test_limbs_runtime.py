"""Runtime dump detectors: each fires on a constructed negative and stays
silent on a clean dump. INVALID is never PASS."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from factory.limbs import runtime

CAND = "c" * 64
EXP = "e" * 64


def clean_dump():
    rng = np.random.default_rng(7)
    pts = (rng.random((20, 3)) * 100.0).tolist()
    return {
        "schema": runtime.SCHEMA, "units": "mm", "tolerance": 1.0,
        "candidate": {"sha256": CAND},
        "export": {"sha256": EXP, "candidate_sha256": CAND},
        "runtime": {"loaded_export_sha256": EXP},
        "drivers": [{"blendshape": "elbow_fold", "driven_by": ["elbow_90"]}],
        "poses": [
            {"sweep": "rest", "vertex_ids": list(range(20)),
             "positions_runtime": copy.deepcopy(pts),
             "positions_control": copy.deepcopy(pts),
             "blendshape_weights": {"elbow_fold": 0.0},
             "helpers": [{"name": "twist_helper", "rotation_deg_vs_rest": 0.0,
                          "source_rotation_deg": 0.0}],
             "active_mechanisms": []},
            {"sweep": "elbow_90", "vertex_ids": list(range(20)),
             "positions_runtime": copy.deepcopy(pts),
             "positions_control": copy.deepcopy(pts),
             "blendshape_weights": {"elbow_fold": 0.8},
             "helpers": [{"name": "twist_helper", "rotation_deg_vs_rest": 22.0,
                          "source_rotation_deg": 45.0}],
             "active_mechanisms": []},
        ],
    }


def test_clean_dump_passes_every_detector():
    v = runtime.verify(clean_dump())
    assert v.status == runtime.PASS
    assert v.findings == ()
    assert v.poses_read == 2
    assert v.to_json()["rule"].startswith("any finding is INVALID")


def test_helper_undriven_fires():
    d = clean_dump()
    d["poses"][1]["helpers"][0]["rotation_deg_vs_rest"] = 0.4
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    assert [f.detector for f in v.findings] == [runtime.HELPER_UNDRIVEN]
    assert v.findings[0].pose == "elbow_90"


def test_helper_is_not_blamed_when_its_source_did_not_move():
    d = clean_dump()
    d["poses"][1]["helpers"][0].update({"rotation_deg_vs_rest": 0.0,
                                        "source_rotation_deg": 2.0})
    assert runtime.verify(d).status == runtime.PASS


def test_blendshape_inactive_fires_when_zero_across_driving_poses():
    d = clean_dump()
    d["poses"][1]["blendshape_weights"]["elbow_fold"] = 0.0
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    kinds = [f.detector for f in v.findings]
    assert kinds == [runtime.BLENDSHAPE_INACTIVE]
    assert v.findings[0].detail["blendshape"] == "elbow_fold"


def test_blendshape_whose_driving_pose_is_absent_is_a_finding():
    d = clean_dump()
    d["drivers"][0]["driven_by"] = ["shoulder_raise"]
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    assert v.findings[0].detector == runtime.BLENDSHAPE_INACTIVE
    assert "none of its driving poses" in v.findings[0].detail["why"]


def test_runtime_control_disagreement_fires_without_a_mechanism():
    d = clean_dump()
    d["poses"][0]["positions_runtime"][3][0] += 5.0        # rest: nothing on
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    (f,) = v.findings
    assert f.detector == runtime.RUNTIME_CONTROL_DISAGREEMENT
    assert f.pose == "rest" and f.detail["vertex_id"] == 3
    assert f.detail["max_distance"] == pytest.approx(5.0)
    assert f.detail["active_mechanisms"] == []


def test_disagreement_with_a_recorded_mechanism_is_explained_not_refused():
    d = clean_dump()
    d["poses"][1]["positions_runtime"][3][0] += 5.0        # blendshape 0.8 on
    v = runtime.verify(d)
    assert v.status == runtime.PASS
    assert len(v.explained_disagreements) == 1
    assert "blendshape:elbow_fold" in \
        v.explained_disagreements[0].detail["active_mechanisms"]
    d2 = clean_dump()
    d2["poses"][0]["positions_runtime"][3][0] += 5.0
    d2["poses"][0]["active_mechanisms"] = ["dual_quaternion"]
    assert runtime.verify(d2).status == runtime.PASS


def test_disagreement_within_tolerance_is_silent():
    d = clean_dump()
    d["poses"][0]["positions_runtime"][3][0] += 0.5
    v = runtime.verify(d)
    assert v.status == runtime.PASS
    assert v.max_disagreement_by_pose["rest"] == pytest.approx(0.5)


@pytest.mark.parametrize("break_", [
    lambda d: d["export"].__setitem__("candidate_sha256", "d" * 64),
    lambda d: d["runtime"].__setitem__("loaded_export_sha256", "f" * 64),
    lambda d: d["runtime"].pop("loaded_export_sha256"),
    lambda d: d.__setitem__("candidate", {}),
])
def test_export_mismatch_fires_on_a_broken_or_missing_chain(break_):
    d = clean_dump()
    break_(d)
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    assert runtime.EXPORT_MISMATCH in [f.detector for f in v.findings]


def test_no_poses_is_invalid_not_pass():
    d = clean_dump()
    d["poses"] = []
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    assert runtime.NO_POSES in [f.detector for f in v.findings]


def test_malformed_dump_is_an_error_not_a_verdict():
    with pytest.raises(runtime.DumpError):
        runtime.verify({"schema": "something-else"})
    d = clean_dump()
    del d["poses"][0]["positions_control"]
    with pytest.raises(runtime.DumpError):
        runtime.verify(d)
    d = clean_dump()
    d["poses"][0]["positions_runtime"] = d["poses"][0]["positions_runtime"][:5]
    with pytest.raises(runtime.DumpError, match="shapes"):
        runtime.verify(d)
    d = clean_dump()
    d["tolerance"] = -1
    with pytest.raises(runtime.DumpError):
        runtime.verify(d)


def test_every_detector_accumulates_and_invalid_wins():
    d = clean_dump()
    d["poses"][1]["helpers"][0]["rotation_deg_vs_rest"] = 0.0
    d["poses"][1]["blendshape_weights"]["elbow_fold"] = 0.0
    d["poses"][0]["positions_runtime"][0][1] -= 9.0
    d["export"]["candidate_sha256"] = "0" * 64
    v = runtime.verify(d)
    assert v.status == runtime.INVALID
    assert {f.detector for f in v.findings} == {
        runtime.HELPER_UNDRIVEN, runtime.BLENDSHAPE_INACTIVE,
        runtime.RUNTIME_CONTROL_DISAGREEMENT, runtime.EXPORT_MISMATCH}
    assert copy.deepcopy(v.to_json())["status"] == "INVALID"
