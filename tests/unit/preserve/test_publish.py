# tests/unit/preserve/test_publish.py
import json
from pathlib import Path

import numpy as np
import pytest

from factory.fidelity import sealed
from factory.components import catalog


def _evidence(staging: Path):
    paths = {}
    for stage in catalog.TECHNICAL_STAGES:
        schema = {"rest_form": "af-preserve-fidelity-report/1", "matched_review": "af-preserve-visual-regression-report/1"}.get(
            stage, "af-preserve-record/1")
        doc = {"schema": schema}
        if stage == "rest_form":
            doc["failing"] = []
        if stage == "matched_review":
            doc["verdict"] = "VISUAL_REGRESSION_CLEAR"
        sealed.seal(doc)
        (staging / f"{stage}.json").write_text(json.dumps(doc), encoding="utf-8", newline="\n")
        paths[stage] = f"{stage}.json"
    return paths


class _Cls:
    def __init__(self, classes):
        self.face_class = np.array(classes, dtype=object)


class _Census:
    ok = True


def test_publication_builds_evidence_bound_rows(tmp_path: Path):
    from factory.preserve import publish
    pub = publish.publish_component(candidate_sha256="c" * 64, staging=tmp_path,
                                    classification=_Cls(["VISIBLE_SOURCE_PROJECTED"] * 3), fidelity=None, visual=None,
                                    census=_Census(), certification_manifests=None, canonical=False,
                                    evidence_paths=_evidence(tmp_path))
    assert set(pub.technical) == set(catalog.TECHNICAL_STAGES)
    assert all(len(r["evidence_sha256"]) == 64 for r in pub.technical.values())
    assert pub.technical["matched_review"]["instrument"] == "preserve.visualgate"


@pytest.mark.parametrize("classes,code", [
    (["VISIBLE_SOURCE_PROJECTED", "UNVERIFIED_MISSING_SURFACE_DRAFT"], "DRAFT_IN_CANDIDATE"),
    (["VISIBLE_SOURCE_PROJECTED", "UNRESOLVED"], "VISIBILITY_UNRESOLVED"),
])
def test_drafts_and_unresolved_cannot_publish(tmp_path: Path, classes, code):
    from factory.preserve import publish, refusals
    with pytest.raises(refusals.Refused) as info:
        publish.publish_component(candidate_sha256="c" * 64, staging=tmp_path, classification=_Cls(classes),
                                  fidelity=None, visual=None, census=_Census(), certification_manifests=None,
                                  canonical=False, evidence_paths=_evidence(tmp_path))
    assert info.value.code == code


def test_canonical_publication_needs_certification_fixtures(tmp_path: Path):
    from factory.preserve import publish, refusals
    manifest = sealed.seal({"schema": "af-preserve-fixture-manifest/1", "fixture_id": "lordz-source-torso",
                            "original": {"path": "x", "sha256": None, "kind": "package"},
                            "package": {"path": str(tmp_path / "absent"), "digest": "0" * 64},
                            "extraction": {"script": "s", "commit": "0" * 40, "job": {}}})
    with pytest.raises(refusals.Refused) as info:
        publish.publish_component(candidate_sha256="c" * 64, staging=tmp_path,
                                  classification=_Cls(["VISIBLE_SOURCE_PROJECTED"]), fidelity=None, visual=None,
                                  census=_Census(), certification_manifests=[manifest], canonical=True,
                                  evidence_paths=_evidence(tmp_path))
    assert info.value.code == "CERTIFICATION_FIXTURES_ABSENT"


def test_failed_census_cannot_publish(tmp_path: Path):
    from factory.preserve import publish, refusals

    class Bad:
        ok = False
        findings = ()
    with pytest.raises(refusals.Refused) as info:
        publish.publish_component(candidate_sha256="c" * 64, staging=tmp_path,
                                  classification=_Cls(["VISIBLE_SOURCE_PROJECTED"]), fidelity=None, visual=None,
                                  census=Bad(), certification_manifests=None, canonical=False,
                                  evidence_paths=_evidence(tmp_path))
    assert info.value.code == "CENSUS_FAILED"
