"""twist-helpers-1: the probe's runtime-mesh dump becomes the reader's
`af-runtime-surface-dump/1`, so `limb_helper_driven` is filed from a REAL run
-- and the conversion refuses what it cannot honestly carry.

NEGATIVE fixtures (each would have fooled a converter that believed what it
saw): a declared helper whose driver turned while the helper stayed still (a
disconnected constraint) must read HELPER_UNDRIVEN and file the fact False; a
dump that declares NO helper where the plan expects them must be refused, not
read as "no helper was undriven"; a helper the runtime never found, and a bake
no frame reproduces, are refused."""
from __future__ import annotations

import copy

import pytest

from factory.limbs import limbfacts, probe_runtime, runtime

CAND, EXP = "c" * 64, "e" * 64
TOL = 0.05                                                     # mm, the caller's noise floor
PTS = [0.1, 1.0, 0.0, 0.12, 0.95, 0.01, 0.2, 0.9, -0.02]      # three vertices, metres


def _renderer(offset=0.0, scale=1.0):
    moved = [v + offset for v in PTS]
    return {"path": "Body", "bake_scaled": [v * 100.0 for v in moved],
            "bake_unscaled": [v * scale for v in moved], "control_lbs": list(moved),
            "matrices": {}, "blendshapes": [{"name": "fold", "weight": 0.0}]}


def _helper(name, delta, driver, kind="rotation", found=True):
    if not found:
        return {"name": name, "found": False, "reason": "no transform of that name under the avatar root"}
    row = {"name": name, "found": True, "kind": kind, "delta_deg": delta, "source_delta_deg": driver,
           "driver_delta_deg": driver}
    if kind == "aim":
        row["source_delta_deg"] = 0.0          # an aim helper is driven by its UP object
    return row


def probe_dump(helper_delta=22.0, driver=45.0, kind="aim", declared=True, found=True):
    names = ["ZLeftLowerArmTwist"] if declared else []
    rest_helpers = [_helper(n, 0.0, 0.0, kind, found) for n in names]
    pose_helpers = [_helper(n, helper_delta, driver, kind, found) for n in names]
    return {
        "schema": "af-unity-runtime-mesh/1", "probe_version": "2026-09-28.twist-helpers-1",
        "renderers": [{"path": "Body", "mesh_vertex_count": 10, "vertex_ids": [2, 5, 7]}],
        "helpers": [{"name": n, "kind": kind, "found": found} for n in names],
        "rest": dict(source="rest", renderers=[_renderer()], helpers=rest_helpers),
        "poses": [
            {"source": "sweep", "sweep": "unity.rest", "renderers": [_renderer()],
             "helpers": copy.deepcopy(rest_helpers)},
            {"source": "sweep", "sweep": "angle.pronate_90", "renderers": [_renderer(0.01)],
             "helpers": pose_helpers},
        ]}


def _convert(doc, **kw):
    return probe_runtime.convert(doc, tolerance=TOL, candidate_sha256=CAND, export_sha256=EXP,
                                 export_candidate_sha256=CAND, loaded_export_sha256=EXP, **kw)


def test_a_driven_aim_helper_converts_passes_and_files_the_fact_true():
    out = _convert(probe_dump(), expected_helpers=["ZLeftLowerArmTwist"])
    assert out["schema"] == runtime.SCHEMA and out["units"] == "mm"
    assert [p["sweep"] for p in out["poses"]] == ["rest", "unity.rest", "angle.pronate_90"]
    pose = out["poses"][2]
    assert pose["vertex_ids"] == [2, 5, 7]
    # the bake through the FOUND frame, in mm
    assert pose["positions_runtime"][0] == pytest.approx([110.0, 1010.0, 10.0])
    assert pose["helpers"] == [{"name": "ZLeftLowerArmTwist", "rotation_deg_vs_rest": 22.0,
                                "source_rotation_deg": 45.0, "kind": "aim"}]
    assert runtime.verify(out).status == runtime.PASS
    facts = limbfacts.runtime_facts(out)
    assert facts["facts"][limbfacts.HELPER_FACT] is True
    assert facts["detail"]["helpers_exercised"][0]["pose"] == "angle.pronate_90"


def test_negative_a_disconnected_driver_reads_helper_undriven_and_files_false():
    """The up object rolled 45 deg; the helper stayed at rest."""
    out = _convert(probe_dump(helper_delta=0.2, driver=45.0))
    v = runtime.verify(out)
    assert v.status == runtime.INVALID
    assert [f.detector for f in v.findings] == [runtime.HELPER_UNDRIVEN]
    assert v.findings[0].pose == "angle.pronate_90"
    assert limbfacts.runtime_facts(out)["facts"][limbfacts.HELPER_FACT] is False


def test_negative_a_rotation_helper_with_a_still_source_is_not_blamed():
    out = _convert(probe_dump(helper_delta=0.0, driver=2.0, kind="rotation"))
    assert runtime.verify(out).status == runtime.PASS
    # ... and nothing was exercised, so the fact is ABSENT, never True
    facts = limbfacts.runtime_facts(out)
    assert limbfacts.HELPER_FACT not in facts["facts"]
    assert limbfacts.HELPER_FACT in facts["absent"]


def test_negative_an_empty_declaration_where_the_plan_expects_helpers_is_refused():
    with pytest.raises(probe_runtime.ConversionRefused) as exc:
        _convert(probe_dump(declared=False), expected_helpers=["ZLeftLowerArmTwist", "ZLeftUpperArmTwist"])
    assert "declares NONE" in str(exc.value)
    # without the plan's expectation the same dump converts -- and files no fact
    out = _convert(probe_dump(declared=False))
    assert limbfacts.HELPER_FACT in limbfacts.runtime_facts(out)["absent"]


def test_a_helper_the_plan_expects_but_the_dump_lacks_is_refused():
    with pytest.raises(probe_runtime.ConversionRefused) as exc:
        _convert(probe_dump(), expected_helpers=["ZLeftLowerArmTwist", "ZLeftUpperArmTwist"])
    assert "ZLeftUpperArmTwist" in str(exc.value)


def test_a_declared_helper_the_runtime_did_not_find_is_refused_not_dropped():
    with pytest.raises(probe_runtime.ConversionRefused) as exc:
        _convert(probe_dump(found=False))
    assert "not in the runtime hierarchy" in str(exc.value)


def test_a_bake_no_frame_reproduces_is_refused():
    doc = probe_dump()
    doc["rest"]["renderers"][0]["bake_unscaled"] = [v * (1.3 if i % 3 == 0 else 1.0) for i, v in enumerate(PTS)]
    doc["rest"]["renderers"][0]["bake_scaled"] = [v * 7.0 - 1.0 for v in PTS[::-1]]
    with pytest.raises(probe_runtime.ConversionRefused) as exc:
        _convert(doc)
    assert "renderer Body" in str(exc.value)


def test_a_missing_hash_link_is_left_missing_for_the_reader_to_refuse():
    out = probe_runtime.convert(probe_dump(), tolerance=TOL, candidate_sha256=CAND)
    v = runtime.verify(out)
    assert runtime.EXPORT_MISMATCH in [f.detector for f in v.findings]


def test_another_schema_is_refused():
    with pytest.raises(probe_runtime.ConversionRefused):
        probe_runtime.convert({"schema": "af-unity-pose-transforms/1"}, tolerance=TOL)
