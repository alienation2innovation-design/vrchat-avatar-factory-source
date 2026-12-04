"""Postflight: a declared construction source is not a consumed one, and a
receipt's declared numbers are not a proof.

The gate reads ARTIFACTS: the candidate and the proof file, each inside the
staging and re-hashed against the receipt; the proof's raw per-object samples
are recomputed (numpy percentile, default linear) and compared with the
JOB's bound acceptance -- never with a tolerance the receipt carries. Each
negative breaks exactly one thing; the positive control proves the same
artifact set passes whole.
"""
from __future__ import annotations

import json
import math
import os
import time

import pytest

from factory.qa import sourcegate as SG
from tests.unit.qa import proof_fixture as PF

SRC = "3d54e77e0c440fd2cc39ea1fd2845cbb15cbd017b394f7165ea5ff49f5bb424c"
MASTER = "7f6fdab0ffaedf699669b6374038921f8cf9ebba954c046af0d5cf941ec03d1f"
OTHER = "0" * 64


def _job(tmp_path, **over):
    job = {"operation_id": "lord-z-op-20260925T120000Z",
           "action": "cuff-source-pilot",
           "region": "forearms-wrists",
           "derivation": "SOURCE_SURFACE_RETOPOLOGY",
           "construction_source": {
               "id": "meshy-arm-extract-2-2-1",
               "path": "builds/_work/lord-z-expedited/2.2.1-arm-extract/arm-source.blend",
               "sha256": SRC, "objects": ["MeshyCuff_Left", "MeshyCuff_Right"],
               "appearance_sources": [{"id": "meshy-master-blend",
                                       "path": "builds/_work/master.blend",
                                       "sha256": MASTER}]},
           "acceptance": json.loads(json.dumps(PF.ACCEPTANCE)),
           "staging": str(tmp_path / "staging"),
           "receipt": str(tmp_path / "evidence" / "receipt.json")}
    job.update(over)
    return job


def _run(job, *, started=None, **kw):
    files, receipt = PF.artifacts(job, **kw)
    PF.write(job, files, receipt)
    return SG.postflight(job, receipt, job["staging"], started=started)


def _any(problems, *words):
    return any(all(w in p for w in words) for p in problems), problems


# --- positive control ---------------------------------------------------------

def test_a_proved_consumption_passes(tmp_path):
    assert _run(_job(tmp_path), started=time.time() - 1) == []


def test_the_diagnostics_block_is_never_read(tmp_path):
    def junk(proof):
        proof["diagnostics"] = {"p99_mm": float("nan"), "verdict": "FAIL", "x": [1e9]}
    assert _run(_job(tmp_path), mutate_proof=junk) == []


# --- the receipt must be THIS launch's ----------------------------------------

def test_no_receipt_refuses(tmp_path):
    for receipt in (None, {}):
        problems = SG.postflight(_job(tmp_path), receipt, tmp_path)
        assert problems and _any(problems, "receipt")[0], problems


@pytest.mark.record_not_live
def test_a_stale_receipt_from_an_earlier_operation_refuses(tmp_path):
    """record_not_live `declared_consumption_is_not_proof`: a complete,
    internally consistent receipt from an EARLIER run is a record of that
    run, not of this launch."""
    def earlier(r):
        r["operation_id"] = "lord-z-op-20260924T000000Z"
    problems = _run(_job(tmp_path), mutate_receipt=earlier)
    assert _any(problems, "operation_id")[0], problems


def test_a_receipt_for_another_action_refuses(tmp_path):
    def other(r):
        r["action"] = "meshy-cuff-transfer"
    assert _any(_run(_job(tmp_path), mutate_receipt=other), "action")[0]


def test_a_job_without_an_operation_id_refuses(tmp_path):
    job = _job(tmp_path, operation_id="")
    assert _any(_run(job), "operation_id")[0]


def test_artifacts_older_than_the_launch_refuse(tmp_path):
    """The files exist and hash correctly, but were there before the
    child started: they are left over, not produced by this run."""
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    PF.write(job, files, receipt)
    old = time.time() - 3600
    for rel in files:
        os.utime(os.path.join(job["staging"], rel), (old, old))
    problems = SG.postflight(job, receipt, job["staging"], started=time.time() - 5)
    assert _any(problems, "candidate", "older")[0], problems
    assert _any(problems, "proof", "older")[0], problems


# --- the candidate and the proof are FILES, re-hashed -------------------------

def test_a_missing_candidate_refuses(tmp_path):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    del files["candidate.blend"]
    PF.write(job, files, receipt)
    assert _any(SG.postflight(job, receipt, job["staging"]), "candidate", "missing")[0]


def test_a_candidate_replaced_after_the_receipt_refuses(tmp_path):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    files["candidate.blend"] = b"BLEND:someone else's candidate"
    PF.write(job, files, receipt)
    assert _any(SG.postflight(job, receipt, job["staging"]), "candidate", "hashes")[0]


def test_a_missing_proof_refuses(tmp_path):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    del files["proof/source-consumption.json"]
    PF.write(job, files, receipt)
    assert _any(SG.postflight(job, receipt, job["staging"]), "proof", "missing")[0]


def test_a_receipt_that_names_no_proof_refuses(tmp_path):
    def no_proof(r):
        r["source_consumption"].pop("proof")
    assert _any(_run(_job(tmp_path), mutate_receipt=no_proof), "proof")[0]


def test_a_proof_replaced_after_the_receipt_refuses(tmp_path):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    doc = json.loads(files["proof/source-consumption.json"])
    doc["per_object"]["MeshyCuff_Left"]["samples"]["candidate_to_source_mm"][0] = 0.02
    files["proof/source-consumption.json"] = json.dumps(doc).encode("utf-8")
    PF.write(job, files, receipt)
    assert _any(SG.postflight(job, receipt, job["staging"]), "proof", "hashes")[0]


@pytest.mark.parametrize("which", ["candidate", "proof"])
def test_an_artifact_outside_the_staging_refuses(tmp_path, which):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    PF.write(job, files, receipt)
    outside = tmp_path / "elsewhere.bin"
    rel = "candidate.blend" if which == "candidate" else "proof/source-consumption.json"
    outside.write_bytes(files[rel])
    block = receipt["candidate"] if which == "candidate" \
        else receipt["source_consumption"]["proof"]
    for path in (str(outside), "../elsewhere.bin"):
        block["path"] = path
        assert _any(SG.postflight(job, receipt, job["staging"]), which, "outside")[0]


# --- the proof must bind the bound work ---------------------------------------

@pytest.mark.record_not_live
def test_substituted_appearance_data_refuses(tmp_path):
    """record_not_live `declared_consumption_is_not_proof`: the stage read
    another appearance source than the one the plan bound."""
    def swap(proof):
        proof["appearance_sources"] = [{"id": "meshy-master-blend",
                                        "path": "builds/_work/master.blend",
                                        "sha256": OTHER}]
    assert _any(_run(_job(tmp_path), mutate_proof=swap), "appearance")[0]


def test_an_extra_appearance_source_refuses(tmp_path):
    def extra(proof):
        proof["appearance_sources"].append({"id": "x", "path": "x.png", "sha256": OTHER})
    assert _any(_run(_job(tmp_path), mutate_proof=extra), "appearance")[0]


def test_another_construction_source_refuses(tmp_path):
    def other(proof):
        proof["construction_source"]["sha256"] = OTHER
    assert _any(_run(_job(tmp_path), mutate_proof=other), "construction source")[0]


def test_an_unconsumed_object_refuses(tmp_path):
    def drop(proof):
        proof["construction_source"]["objects"] = ["MeshyCuff_Left"]
        proof["per_object"].pop("MeshyCuff_Right")
    problems = _run(_job(tmp_path), mutate_proof=drop)
    assert _any(problems, "MeshyCuff_Right")[0], problems


def test_a_proof_for_another_candidate_refuses(tmp_path):
    def other(proof):
        proof["candidate"]["sha256"] = OTHER
    assert _any(_run(_job(tmp_path), mutate_proof=other), "candidate")[0]


def test_a_proof_from_another_operation_refuses(tmp_path):
    def other(proof):
        proof["operation_id"] = "lord-z-op-earlier"
    assert _any(_run(_job(tmp_path), mutate_proof=other), "operation_id")[0]


def test_a_proof_of_another_schema_refuses(tmp_path):
    def other(proof):
        proof["schema"] = "af-source-consumption-proof/0"
    assert _any(_run(_job(tmp_path), mutate_proof=other), "schema")[0]


def test_no_surviving_face_ids_refuses(tmp_path):
    def none(proof):
        proof["per_object"]["MeshyCuff_Left"]["source_face_ids"] = []
    assert _any(_run(_job(tmp_path), mutate_proof=none), "face ids")[0]


# --- the measurements themselves ----------------------------------------------

@pytest.mark.record_not_live
@pytest.mark.parametrize("direction", ["candidate_to_source_mm", "source_to_candidate_mm"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_nonfinite_sample_refuses(tmp_path, direction, value):
    """record_not_live `declared_consumption_is_not_proof`: `nan > tol` is
    False, so a NaN used to pass every threshold it was compared with."""
    def poison(proof):
        proof["per_object"]["MeshyCuff_Right"]["samples"][direction][3] = value
    problems = _run(_job(tmp_path), mutate_proof=poison)
    assert _any(problems, "MeshyCuff_Right", direction.replace("_mm", ""), "nonfinite")[0], problems


def test_a_negative_distance_refuses(tmp_path):
    def neg(proof):
        proof["per_object"]["MeshyCuff_Left"]["samples"]["candidate_to_source_mm"][0] = -0.1
    assert _any(_run(_job(tmp_path), mutate_proof=neg), "negative")[0]


@pytest.mark.record_not_live
def test_a_summary_the_proof_does_not_support_refuses(tmp_path):
    """record_not_live `declared_consumption_is_not_proof`: the receipt
    declares a p99 its own proof's samples do not produce."""
    def rosy(r):
        r["source_consumption"]["summary"]["MeshyCuff_Left"]["source_to_candidate"]["p99_mm"] = 0.01
    problems = _run(_job(tmp_path), mutate_receipt=rosy)
    assert _any(problems, "MeshyCuff_Left", "source_to_candidate", "summary")[0], problems


def test_a_summary_with_the_wrong_sample_count_refuses(tmp_path):
    def n(r):
        r["source_consumption"]["summary"]["MeshyCuff_Left"]["candidate_to_source"]["n"] += 1
    assert _any(_run(_job(tmp_path), mutate_receipt=n), "summary")[0]


def test_a_missing_summary_refuses(tmp_path):
    def gone(r):
        r["source_consumption"]["summary"].pop("MeshyCuff_Right")
    assert _any(_run(_job(tmp_path), mutate_receipt=gone), "MeshyCuff_Right", "summary")[0]


@pytest.mark.parametrize("direction,limit_key,value", [
    ("candidate_to_source_mm", "max_mm", 1.5),       # max over 1.0
    ("source_to_candidate_mm", "max_mm", 2.5),       # max over 2.0
])
def test_a_max_over_the_bound_acceptance_refuses(tmp_path, direction, limit_key, value):
    def spike(proof):
        proof["per_object"]["MeshyCuff_Left"]["samples"][direction][-1] = value
    problems = _run(_job(tmp_path), mutate_proof=spike)
    assert _any(problems, "MeshyCuff_Left", direction.replace("_mm", ""), limit_key)[0], problems


def test_a_p99_over_the_bound_acceptance_refuses(tmp_path):
    """Every sample 0.9 mm: under the 1.0 mm max, over the 0.5 mm p99."""
    def lift(proof):
        s = proof["per_object"]["MeshyCuff_Left"]["samples"]["candidate_to_source_mm"]
        s[:] = [0.9] * len(s)
    problems = _run(_job(tmp_path), mutate_proof=lift)
    assert _any(problems, "MeshyCuff_Left", "candidate_to_source", "p99_mm")[0], problems
    assert not _any(problems, "max_mm")[0], problems


def test_a_tolerance_the_receipt_declares_is_never_used(tmp_path):
    """The receipt may say anything about tolerances; the JOB binds them."""
    def lift(proof):
        s = proof["per_object"]["MeshyCuff_Left"]["samples"]["candidate_to_source_mm"]
        s[:] = [0.9] * len(s)

    def generous(r):
        r["source_consumption"]["tolerance_mm"] = 100.0
        r["source_consumption"]["acceptance"] = {"correspondence": {
            "candidate_to_source": {"p99_mm": 100.0, "max_mm": 100.0}}}
    problems = _run(_job(tmp_path), mutate_proof=lift, mutate_receipt=generous)
    assert _any(problems, "p99_mm")[0], problems


def test_too_few_face_interior_samples_refuses(tmp_path):
    problems = _run(_job(tmp_path), interior=3)
    assert _any(problems, "face_interior")[0], problems


def test_a_sample_length_mismatch_refuses(tmp_path):
    def short(proof):
        proof["per_object"]["MeshyCuff_Left"]["samples"]["source_to_candidate_mm"].pop()
    problems = _run(_job(tmp_path), mutate_proof=short)
    assert _any(problems, "MeshyCuff_Left", "source_to_candidate", "samples")[0], problems


def test_a_vertex_count_the_sampling_does_not_cover_refuses(tmp_path):
    """Vertices excluded from the measurement: the sampling counts fewer
    candidate vertices than the candidate object has."""
    def excluded(proof):
        proof["per_object"]["MeshyCuff_Left"]["candidate_vertex_count"] += 37
    problems = _run(_job(tmp_path), mutate_proof=excluded)
    assert _any(problems, "MeshyCuff_Left", "candidate_vertices")[0], problems


def test_a_job_without_acceptance_refuses(tmp_path):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    PF.write(job, files, receipt)
    job.pop("acceptance")
    assert _any(SG.postflight(job, receipt, job["staging"]), "acceptance")[0]


def test_a_job_with_a_nonfinite_acceptance_refuses(tmp_path):
    job = _job(tmp_path)
    files, receipt = PF.artifacts(job)
    PF.write(job, files, receipt)
    job["acceptance"]["correspondence"]["candidate_to_source"]["p99_mm"] = math.inf
    assert _any(SG.postflight(job, receipt, job["staging"]), "acceptance")[0]


# --- appearance: a bound UV-displacement acceptance, recomputed ----------------

def _app(proof, obj="MeshyCuff_Left"):
    return proof["per_object"][obj]["appearance_samples"]


def test_appearance_samples_are_bound_and_pass(tmp_path):
    """Positive control: the fixture binds `appearance` and every sample
    sits under the 8-texel threshold."""
    job = _job(tmp_path)
    assert "appearance" in job["acceptance"]
    files, receipt = PF.artifacts(job)
    assert receipt["source_consumption"]["summary"]["MeshyCuff_Left"]["appearance"] == \
        {"area_fraction_over": 0.0}
    assert _run(job) == []


def test_no_appearance_bound_needs_no_appearance_samples(tmp_path):
    """Positive control: `appearance` is optional in the acceptance."""
    job = _job(tmp_path)
    job["acceptance"].pop("appearance")
    assert _run(job) == []


def test_a_missing_appearance_block_refuses_when_bound(tmp_path):
    def drop(proof):
        proof["per_object"]["MeshyCuff_Right"].pop("appearance_samples")
    problems = _run(_job(tmp_path), mutate_proof=drop)
    assert _any(problems, "MeshyCuff_Right", "appearance_samples")[0], problems


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_nonfinite_appearance_sample_refuses(tmp_path, value):
    def poison(proof):
        _app(proof)["uv_offset_texels"][1] = value
    problems = _run(_job(tmp_path), mutate_proof=poison)
    assert _any(problems, "MeshyCuff_Left", "appearance", "nonfinite")[0], problems


def test_an_appearance_sample_length_mismatch_refuses(tmp_path):
    def short(proof):
        _app(proof)["uv_offset_texels"].pop()
    problems = _run(_job(tmp_path), mutate_proof=short)
    assert _any(problems, "MeshyCuff_Left", "appearance", "candidate_face_interior")[0], problems


@pytest.mark.parametrize("atlas", [0, -4096, 4096.0, "4096", None, True])
def test_an_appearance_atlas_that_is_not_a_positive_int_refuses(tmp_path, atlas):
    def bad(proof):
        _app(proof)["atlas_px"] = atlas
    problems = _run(_job(tmp_path), mutate_proof=bad)
    assert _any(problems, "MeshyCuff_Left", "atlas_px")[0], problems


def test_an_appearance_fraction_over_the_bound_limit_refuses(tmp_path):
    """2 of 8 face-interior samples displaced 20 texels: 0.25 > 0.01."""
    def displace(proof):
        s = _app(proof)["uv_offset_texels"]
        s[0] = s[1] = 20.0
    problems = _run(_job(tmp_path), mutate_proof=displace)
    assert _any(problems, "MeshyCuff_Left", "0.25", "0.01")[0], problems


def test_an_appearance_sample_at_the_threshold_is_not_over_it(tmp_path):
    """`samples > uv_offset_texels`, strictly: 8.0 is not displaced."""
    def at(proof):
        _app(proof)["uv_offset_texels"][0] = 8.0
    assert _run(_job(tmp_path), mutate_proof=at) == []


def test_an_appearance_summary_that_disagrees_refuses(tmp_path):
    def rosy(r):
        r["source_consumption"]["summary"]["MeshyCuff_Left"]["appearance"] = \
            {"area_fraction_over": 0.004}

    def displace(proof):
        _app(proof)["uv_offset_texels"][0] = 20.0          # 1/8 = 0.125
    problems = _run(_job(tmp_path), mutate_proof=displace, mutate_receipt=rosy)
    assert _any(problems, "MeshyCuff_Left", "area_fraction_over", "summary")[0], problems


def test_an_appearance_threshold_the_receipt_declares_is_never_used(tmp_path):
    def displace(proof):
        s = _app(proof)["uv_offset_texels"]
        s[0] = s[1] = 20.0

    def generous(r):
        r["source_consumption"]["appearance"] = {"uv_offset_texels": 50.0,
                                                 "max_area_fraction": 1.0}
    problems = _run(_job(tmp_path), mutate_proof=displace, mutate_receipt=generous)
    assert _any(problems, "MeshyCuff_Left", "0.25")[0], problems


# --- READ_ONLY and missing derivation (unchanged rules) -----------------------

def test_a_read_only_action_that_wrote_a_blend_refuses(tmp_path):
    (tmp_path / "stage-x").mkdir()
    (tmp_path / "stage-x" / "candidate.blend").write_bytes(b"x")
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / "model.blend").write_bytes(b"x")
    problems = SG.postflight({"derivation": "READ_ONLY"}, {}, tmp_path)
    assert problems and "stage-x" in problems[0] and "snapshots" not in problems[0]


def test_a_read_only_action_needs_no_receipt(tmp_path):
    assert SG.postflight({"derivation": "READ_ONLY"}, None, tmp_path) == []


def test_a_job_without_a_derivation_refuses(tmp_path):
    assert SG.postflight({}, {}, tmp_path)
