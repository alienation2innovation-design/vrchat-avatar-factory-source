"""Closure requires measurements of the actual defect, not a hashed attachment."""
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import defect_inventory as DI
from tools.phase import repair_cycle as RC


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_ref(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return file_ref(path)


def opened(tmp_path, *, criterion=None, candidate=None, reference=None, product="p", component="gown"):
    candidate = candidate or tmp_path / "candidate.blend"
    if not candidate.exists():
        candidate.write_bytes(b"candidate geometry")
    reference = reference or tmp_path / "approved.png"
    if not reference.exists():
        reference.write_bytes(b"approved reference")
    row = dict(event="open", defect_id="hem", product=product, lineage="p/finish", component=component,
               candidate_sha256=file_ref(candidate)["sha256"], region="hem", symptom="clips", kind="technical",
               owner="lead", dependencies=[], hypotheses=[], measured={"clip_mm": 4},
               authority={"scope": "finish", "citation": "authorized fixture"},
               closure_criterion=criterion or {"text": "clearance", "metric": "clip_mm", "op": "<=", "value": 1},
               reference_views=[file_ref(reference)], candidate_views=[file_ref(reference)])
    RC.append_event(row, repo=tmp_path)
    return row, candidate


def document(row, candidate, measured=None):
    return {"schema": "af-evidence/1", "type": "MEASUREMENT", "tool": "test.closure_measure",
            "run_utc": "2026-10-29T00:00:00Z",
            "subject": {k: row[k] for k in ("product", "lineage", "component", "defect_id", "candidate_sha256")}
            | {"candidate": file_ref(candidate), "sources": {r["path"]: r["sha256"] for r in row["reference_views"]}},
            "covers": {row["defect_id"]: {"verdict": "PASS", "measured": measured or {"clip_mm": .4},
                                           "criterion_sha256": digest(row["closure_criterion"])}}}


def close(tmp_path, row, refs, wrapper=None):
    event = {k: row[k] for k in ("product", "lineage", "component", "defect_id", "candidate_sha256")}
    event.update(event="closure", closure={"evidence": refs, "measured": wrapper or {"clip_mm": .1}})
    RC.append_event(event, repo=tmp_path)
    return DI.inventory(tmp_path, row["product"], row["lineage"], row["candidate_sha256"])["defects"][0]


def test_valid_numeric_measurement_closes_and_wrapper_measurements_are_ignored(tmp_path):
    row, candidate = opened(tmp_path)
    doc = document(row, candidate)
    d = close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)], {"clip_mm": 999})
    assert d["status"] == "closed"
    assert d["measured"]["clip_mm"] == .4


@pytest.mark.record_not_live
@pytest.mark.parametrize("data", [b"PNG bytes", b"PASS", b"{}", b"null", b"[]"])
def test_arbitrary_hashed_file_cannot_close_numeric_or_textual_defect(tmp_path, data):
    row, _ = opened(tmp_path)
    path = tmp_path / "unrelated.png"
    path.write_bytes(data)
    assert close(tmp_path, row, [file_ref(path)])["status"] != "closed"


@pytest.mark.record_not_live
@pytest.mark.parametrize("field", ["candidate_sha256", "product", "lineage", "component", "defect_id"])
def test_foreign_measurement_identity_is_refused(tmp_path, field):
    row, candidate = opened(tmp_path)
    doc = document(row, candidate)
    doc["subject"][field] = "f" * 64 if field == "candidate_sha256" else "foreign"
    assert close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])["status"] != "closed"


@pytest.mark.record_not_live
@pytest.mark.parametrize("fault", ["reference_hash", "missing_reference", "criterion", "candidate_bytes", "reference_bytes", "tool", "time", "type", "unrelated_metric", "failed_measurement"])
def test_measurement_must_establish_this_criterion_on_live_bytes(tmp_path, fault):
    row, candidate = opened(tmp_path)
    doc = document(row, candidate)
    cov = doc["covers"][row["defect_id"]]
    if fault == "reference_hash":
        doc["subject"]["sources"] = {row["reference_views"][0]["path"]: "f" * 64}
    elif fault == "missing_reference":
        doc["subject"].pop("sources")
    elif fault == "criterion":
        cov["criterion_sha256"] = "f" * 64
    elif fault == "candidate_bytes":
        candidate.write_bytes(b"other geometry")
    elif fault == "reference_bytes":
        Path(row["reference_views"][0]["path"]).write_bytes(b"different reference")
    elif fault == "tool":
        doc["tool"] = ""
    elif fault == "time":
        doc["run_utc"] = "yesterday"
    elif fault == "type":
        doc["type"] = "FEASIBILITY"
    elif fault == "unrelated_metric":
        cov["measured"] = {"triangles": 100}
    else:
        cov["measured"] = {"clip_mm": 8}
    assert close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])["status"] != "closed"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_nonfinite_or_boolean_metric_cannot_close(tmp_path, value):
    row, candidate = opened(tmp_path)
    doc = document(row, candidate, {"clip_mm": value})
    assert close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])["status"] != "closed"


@pytest.mark.parametrize("field,value", [("subject", []), ("covers", []), ("covers", {"hem": []}), ("subject", "p"), ("covers", None)])
def test_malformed_typed_evidence_refuses_without_crashing(tmp_path, field, value):
    row, candidate = opened(tmp_path)
    doc = document(row, candidate)
    doc[field] = value
    assert close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])["status"] != "closed"


def test_textual_appearance_is_not_automatically_true(tmp_path):
    row, candidate = opened(tmp_path, criterion={"text": "the hem matches the approved shape"})
    doc = document(row, candidate, {"triangles": 100})
    doc["covers"]["hem"]["appearance"] = {"verdict": "PASS", "reviewer": "lead"}
    d = close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])
    assert d["status"] != "closed"
    assert any("appearance" in reason.lower() for reason in d["ignored"])


def test_numeric_appearance_criterion_cannot_omit_comparison(tmp_path):
    row, candidate = opened(tmp_path, criterion={"text": "looks smooth", "metric": "roughness", "op": "<=", "value": 1, "purpose": "appearance"})
    doc = document(row, candidate, {"roughness": .1})
    assert close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])["status"] != "closed"


def test_closed_evidence_is_rechecked_at_consumption(tmp_path):
    row, candidate = opened(tmp_path)
    ref = write_json(tmp_path / "measurement.json", document(row, candidate))
    assert close(tmp_path, row, [ref])["status"] == "closed"
    candidate.write_bytes(b"changed later")
    assert DI.inventory(tmp_path, "p", "p/finish", row["candidate_sha256"])["defects"][0]["status"] != "closed"


def test_conflicting_measurement_documents_cannot_cherry_pick_a_pass(tmp_path):
    row, candidate = opened(tmp_path)
    good = write_json(tmp_path / "good.json", document(row, candidate))
    bad = write_json(tmp_path / "bad.json", document(row, candidate, {"clip_mm": 9}))
    assert close(tmp_path, row, [good, bad])["status"] != "closed"


def appearance_fixture(tmp_path, monkeypatch):
    from tests.unit.pipeline.test_review_binding import reviewed_fixture
    from tools.phase import visual_review as VR

    candidate, reviews = reviewed_fixture(tmp_path, monkeypatch, production=True)
    row, candidate = opened(tmp_path, candidate=candidate, reference=Path(reviews[0]["reference_image"]["path"]),
                            product="lord-z", component="trousers", criterion={"text": "the hem matches the approved appearance", "views": ["front"]})
    review = {**reviews[0], "lineage": row["lineage"], "defect_id": row["defect_id"], "criterion_sha256": digest(row["closure_criterion"])}
    review = VR.record_view_review(review, tmp_path)
    doc = document(row, candidate, {"views_compared": 1})
    doc["covers"]["hem"]["appearance_reviews"] = [write_json(tmp_path / "comparison.json", review)]
    return row, candidate, doc, review


def test_bound_renderer_comparison_can_close_supported_appearance(tmp_path, monkeypatch):
    row, candidate, doc, review = appearance_fixture(tmp_path, monkeypatch)
    ref = write_json(tmp_path / "measurement.json", doc)
    assert close(tmp_path, row, [ref])["status"] == "closed"
    Path(review["evidence_image"]["path"]).write_bytes(b"wrong image")
    assert DI.inventory(tmp_path, "lord-z", row["lineage"], row["candidate_sha256"])["defects"][0]["status"] != "closed"


def test_generic_product_and_component_use_their_own_reference_binding(tmp_path, monkeypatch):
    row, candidate, doc, review = appearance_fixture(tmp_path, monkeypatch)
    # Same provenance mechanism, independent product/component. No Lord-Z lookup.
    row.update(product="relay", lineage="relay/finish", component="collar", defect_id="collar-profile")
    RC.append_event(row, repo=tmp_path)
    review.update({k: row[k] for k in ("product", "lineage", "component", "defect_id")})
    doc = document(row, candidate, {"views_compared": 1})
    doc["covers"][row["defect_id"]]["appearance_reviews"] = [write_json(tmp_path / "relay-review.json", review)]
    assert close(tmp_path, row, [write_json(tmp_path / "relay-measurement.json", doc)])["status"] == "closed"


@pytest.mark.parametrize("fault", ["candidate", "reference", "defect", "lineage", "criterion", "reviewer", "notes", "verdict", "image", "mode", "camera", "duplicate", "missing_view"])
def test_appearance_wrapper_cannot_substitute_for_bound_comparison(tmp_path, monkeypatch, fault):
    row, candidate, doc, review = appearance_fixture(tmp_path, monkeypatch)
    if fault == "candidate":
        review["candidate_sha256"] = "f" * 64
    elif fault == "reference":
        other = tmp_path / "other.png"
        other.write_bytes(b"unapproved target")
        review["reference_image"] = file_ref(other)
    elif fault == "defect":
        review["defect_id"] = "other"
    elif fault == "lineage":
        review["lineage"] = "other/finish"
    elif fault == "criterion":
        review["criterion_sha256"] = "f" * 64
    elif fault == "reviewer":
        review["reviewer"] = ""
    elif fault == "notes":
        review["notes"] = ""
    elif fault == "verdict":
        review["verdict"] = "DEFECTS"
    elif fault == "image":
        review["evidence_image"] = review["reference_image"]
    elif fault in ("mode", "camera"):
        identity = Path(review["render_evidence"]["path"])
        record = json.loads(identity.read_text())
        if fault == "mode":
            record["mode"] = "DIAGNOSTIC"
        else:
            record["views"][0]["camera"]["dir"] = [0, 1, 0]
        review["render_evidence"] = write_json(identity, record)
    elif fault == "missing_view":
        row["closure_criterion"]["views"].append("back")
        RC.append_event(row, repo=tmp_path)
        review["criterion_sha256"] = digest(row["closure_criterion"])
        doc["covers"]["hem"]["criterion_sha256"] = digest(row["closure_criterion"])
    reviews = [write_json(tmp_path / "comparison.json", review)]
    doc["covers"]["hem"]["appearance_reviews"] = reviews * (2 if fault == "duplicate" else 1)
    assert close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])["status"] != "closed"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True])
def test_nonfinite_threshold_is_not_a_valid_closure_criterion(tmp_path, value):
    row, candidate = opened(tmp_path)
    doc = document(row, candidate)
    row["closure_criterion"]["value"] = value
    RC.append_event(row, repo=tmp_path)
    if value is True:
        doc["covers"]["hem"]["criterion_sha256"] = digest(row["closure_criterion"])
    d = close(tmp_path, row, [write_json(tmp_path / "measurement.json", doc)])
    # requirements are append-only: a non-finite (or boolean) threshold arrives as an AMENDMENT that loosens the original and is rejected, so the criterion in force stays the finite original and its real numbers decide;
    # either way a non-finite threshold never closes anything
    assert d["status"] != "closed" or (any("amendment rejected" in x for x in d["ignored"]) and isinstance(d["closure_criterion"]["value"], (int, float)) and d["closure_criterion"]["value"] == 1.0)
