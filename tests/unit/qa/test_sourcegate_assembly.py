import copy
import json

import pytest

from factory.qa import sourcegate as SG
from tests.unit.avatar import assembly_fixture as F


def test_two_source_append_preservation_has_separate_proofs_for_same_output(tmp_path):
    job, receipt, staging = F.output(tmp_path, F.package(tmp_path))
    assert SG.postflight(job, receipt, staging) == []


@pytest.mark.parametrize("change", ["omit", "extra", "duplicate", "wrong_output", "wrong_source",
    "swapped_chain", "transformed", "changed_uv", "changed_normals", "weights", "nonzero_distance",
    "wrong_output_object", "foreign_product", "proof_tamper", "source_tamper", "extra_output", "weld"])
def test_assembly_refuses_incomplete_or_changed_source_preservation(tmp_path, change):
    job, receipt, staging = F.output(tmp_path, F.package(tmp_path))
    entry = receipt["sources"]["donor"][F.OBJECT]
    pin = entry["proof"]
    proof = json.loads((staging / pin["path"]).read_text())
    if change == "omit": receipt["sources"].pop("donor")
    elif change == "extra": receipt["sources"]["extra"] = copy.deepcopy(receipt["sources"]["donor"])
    elif change == "duplicate": receipt["sources"]["donor"] = copy.deepcopy(receipt["sources"]["body"])
    elif change == "wrong_output": proof["candidate"] = {"path": "other.blend", "sha256": "f" * 64}
    elif change == "wrong_source": proof["source_id"] = "body"
    elif change == "swapped_chain": proof["input"]["prepared"] = copy.deepcopy(job["construction_source"]["inputs"][0]["prepared"])
    elif change == "transformed": proof["append_preservation"]["after"]["matrix_world"][0][3] = 1
    elif change == "changed_uv": proof["append_preservation"]["after"]["loop_uv"] = "f" * 64
    elif change == "changed_normals": proof["append_preservation"]["after"]["corner_normals"] = "f" * 64
    elif change == "weights": proof["append_preservation"]["before"]["vertex_groups"] = proof["append_preservation"]["after"]["vertex_groups"] = 1
    elif change == "nonzero_distance": proof["measurement"]["samples"]["candidate_to_source_mm"][0] = .00001
    elif change == "wrong_output_object": proof["measurement"]["candidate_object"] = "Relay_body"
    elif change == "foreign_product": job["product"] = job["avatar_id"] = "lord-z"
    elif change == "source_tamper": (tmp_path / "sources/donor.glb").write_bytes(b"changed")
    elif change == "extra_output": receipt["output_objects"].append("unbound")
    elif change == "weld": receipt["operation"] = "WELD"
    entry["proof"] = F.write(staging, pin["path"], proof)
    if change == "proof_tamper": (staging / pin["path"]).write_text("{}")
    assert SG.postflight(job, receipt, staging)


@pytest.mark.parametrize("derivation", ["EXACT_SOURCE_EXTRACTION", "READ_ONLY", "TARGET_AUTHORING", "RECIPE_REPLAY"])
def test_assembly_container_cannot_pass_an_old_derivation(tmp_path, derivation):
    job, receipt, staging = F.output(tmp_path, F.package(tmp_path))
    job["derivation"] = derivation
    assert SG.postflight(job, receipt, staging)
