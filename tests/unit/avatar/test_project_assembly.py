import copy
import json

import pytest

from factory.avatar import project as P
from factory.chronicle import iteration as IT
from tests.unit.avatar import assembly_fixture as F


def test_two_verified_sources_bind_through_existing_stamp(tmp_path):
    doc = F.package(tmp_path)
    P.validate(doc)
    got = P.work_request(doc, "append-sources", repo_root=tmp_path)
    assert got == F.work(doc)
    stamped = IT.stamp_work(tmp_path, {"avatar_id": "relay", "action": "append-sources"})
    assert stamped["construction_source"] == F.canonical_source(doc)
    assert "sha256" not in stamped["construction_source"]


@pytest.mark.parametrize("change", ["second_raw", "second_scene", "second_proof", "second_report", "second_receipt"])
def test_second_source_bytes_are_rehashed(tmp_path, change):
    doc = F.package(tmp_path)
    inp = doc["writers"]["append-sources"]["assembly"]["inputs"][1]
    pin = doc["sources"][1] if change == "second_raw" else inp["prepared"][change[7:]]
    (tmp_path / pin["path"]).write_bytes(b"changed")
    with pytest.raises(P.ProjectError):
        P.work_request(doc, "append-sources", repo_root=tmp_path)


@pytest.mark.parametrize("field", ["sha256", "objects", "prepared", "output_object", "transform"])
def test_second_source_changes_are_not_canonicalized_away(tmp_path, field):
    doc = F.package(tmp_path)
    before = F.work(doc)
    after = copy.deepcopy(before)
    after["construction_source"]["inputs"][1][field] = "tampered"
    assert P.work_digest(before) != P.work_digest(after)
    assert P.first_difference(P.canonical_work(before), P.canonical_work(after)) == "construction_source"
    with pytest.raises((IT.IterationError, P.ProjectError)):
        IT.stamp_work(tmp_path, {"avatar_id": "relay", **after})


@pytest.mark.parametrize("change", ["omit", "extra", "duplicate", "output_collision", "swap_imports",
                                   "foreign_report", "translated", "weld", "duplicate_raw", "extra_field"])
def test_unsupported_or_ambiguous_assembly_refuses(tmp_path, change):
    doc = F.package(tmp_path)
    writer = doc["writers"]["append-sources"]
    inputs = writer["assembly"]["inputs"]
    if change == "omit": inputs.pop()
    elif change == "extra": inputs.append(copy.deepcopy(inputs[0]))
    elif change == "duplicate": inputs[1]["source_id"] = "body"
    elif change == "output_collision": inputs[1]["output_object"] = inputs[0]["output_object"]
    elif change == "swap_imports": inputs[0]["prepared"], inputs[1]["prepared"] = inputs[1]["prepared"], inputs[0]["prepared"]
    elif change == "foreign_report":
        pin = inputs[1]["prepared"]["report"]
        report = json.loads((tmp_path / pin["path"]).read_text())
        report["product"] = "lord-z"
        inputs[1]["prepared"]["report"] = F.write(tmp_path, pin["path"], report)
    elif change == "translated": inputs[1]["transform"][0][3] = .2
    elif change == "weld": writer["assembly"]["operation"] = "WELD"
    elif change == "duplicate_raw": doc["sources"][1].update(path=doc["sources"][0]["path"], sha256=doc["sources"][0]["sha256"])
    elif change == "extra_field": inputs[1]["fit_scale"] = 2
    with pytest.raises(P.ProjectError):
        P.work_request(doc, "append-sources", repo_root=tmp_path)


def test_legacy_single_source_cannot_smuggle_assembly_data(tmp_path):
    from tests.unit.avatar.test_avatar_project import _package
    doc = _package(tmp_path)
    doc["writers"]["cuff-pilot"]["assembly"] = {"inputs": ["hidden donor"]}
    with pytest.raises(P.ProjectError):
        P.work_request(doc, "cuff-pilot", repo_root=tmp_path)
    old = {"region": "r", "derivation": "EXACT_SOURCE_EXTRACTION", "construction_source": None}
    with pytest.raises(P.ProjectError):
        P.canonical_work({**old, "construction_sources": ["hidden donor"]})


@pytest.mark.record_not_live
def test_a_two_source_plan_does_not_authorize_a_changed_second_input(tmp_path):
    from tests.unit.chronicle.conftest import make_authority_repo
    root = make_authority_repo(tmp_path / "repo")
    doc = F.package(root)
    plan = IT.open_iteration(root, "relay", kind="plan", subject="fixture append",
                            scope="identity append diagnostic", source_sha256="NONE", actions=["append-sources"])
    IT.open_iteration(root, "relay", kind="writer", subject="fixture writer", parent=plan["iteration_id"])
    job = IT.stamp_work(root, {"avatar_id": "relay", "action": "append-sources", "lineage_id": "relay-v1"})
    IT.require_open(root, "relay", kind="writer", expect=IT.job_expectations(root, job))
    doc["writers"]["append-sources"]["assembly"]["inputs"][1]["output_object"] = "ChangedDonor"
    F.save_package(root, doc)
    new_job = IT.stamp_work(root, {"avatar_id": "relay", "action": "append-sources", "lineage_id": "relay-v1"})
    with pytest.raises(IT.IterationError, match="construction_source"):
        IT.require_open(root, "relay", kind="writer", expect=IT.job_expectations(root, new_job))


@pytest.mark.parametrize("field", ["inputs", "assembly", "prepared"])
def test_legacy_container_does_not_silently_drop_nested_multisource_fields(field):
    old = {"derivation": "EXACT_SOURCE_EXTRACTION", "construction_source": {
        "id": "body", "path": "body.glb", "sha256": "a" * 64, "objects": [F.OBJECT],
        "appearance_sources": [], field: ["unbound donor"]}}
    with pytest.raises(P.ProjectError):
        P.canonical_work(old)
