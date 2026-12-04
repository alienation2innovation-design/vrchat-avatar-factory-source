"""Technology registry — every guard is shown FIRING, not merely passing.

A check that cannot be made to fail is not a check. That is the whole
lesson Wave 0 taught and the reason Wave F1 exists, so this module is
organised around hostile fixtures: each one is the clean record with a
single deliberate defect, and each asserts the exact rule that refuses
it. The controls matter just as much — a rule that fires on the clean
record would be worse than no rule, so the permissive cases
(`adoption_status: RESEARCH` with an unknown licence, a note that marks a
licence change as historical) are asserted not to fire.

The fixture corpus is also the source of `refusal_matrix.json`: the same
fixtures that this suite verifies are the ones the produced evidence
records, so the matrix cannot drift away from what the code actually
does.

Nothing here touches `assets/`, downloads anything, or writes into the
lane's output namespace. Every file-based case uses `tmp_path`.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import pytest

from factory import techreg


# ---------------------------------------------------------------------------
# fixture construction
# ---------------------------------------------------------------------------

def licence(license_id="MIT", status="VERIFIED_PRIMARY_SOURCE",
            evidence_url="https://github.com/example/tool/blob/v1.0/LICENSE",
            retrieved="2026-08-25T00:00:00Z", reviewed_by="Gary Barrios",
            **extra):
    block = {
        "license": license_id,
        "status": status,
        "evidence_url": evidence_url,
        "retrieved_utc": retrieved,
        "reviewed_by": reviewed_by,
    }
    block.update(extra)
    return block


def not_applicable(reason="this technology ships no weights"):
    """A positive, reviewed claim that the artifact does not exist. Still
    needs a reviewer and a date — 'there is no model here' is somebody's
    signed statement, not a blank."""
    return {
        "license": "NOT_APPLICABLE",
        "status": "NOT_APPLICABLE",
        "evidence_url": None,
        "retrieved_utc": "2026-08-25T00:00:00Z",
        "reviewed_by": "Gary Barrios",
        "note": reason,
    }


def clean_record(**overrides):
    """An offline validator with nothing wrong with it."""
    record = {
        "name": "Instant Meshes",
        "source_url": "https://github.com/example/instant-meshes",
        "pinned_version": "1.0",
        "classification": "OFFLINE_VALIDATOR",
        "code_license": licence(),
        "model_license": not_applicable(),
        "dataset_license": not_applicable("this technology ships no dataset"),
        "dependency_licenses": [],
        "commercial_use": "yes",
        "redistribution": "permitted with attribution and licence text",
        "attribution": "upstream copyright and licence text preserved",
        "contamination_risk": "NONE",
        "supported_os": ["Windows"],
        "role_in_factory": "offline retopology quality measurement",
        "canonical_output_dependency": False,
        "adoption_status": "EVALUATING",
        "evidence": [],
        "last_license_review": "2026-08-25",
        "notes": "Evaluated for retopology only; never enters a built avatar.",
    }
    record.update(overrides)
    return record


def clean_canonical_record(**overrides):
    """A vendored, hash-pinned, commercially clear canonical dependency —
    the posture vendor/blender-mcp/ already holds."""
    record = clean_record(
        name="Vendored authoring adapter",
        classification="SHIPPED_COMPONENT",
        canonical_output_dependency=True,
        adoption_status="ACCEPTED",
        commercial_use="yes",
        contamination_risk="NONE",
        pinned_version="1.8.7",
        evidence=[{
            "kind": techreg.EVIDENCE_VENDOR_PIN,
            "path": "vendor/example-tool/1.8.7/",
            "sha256": "4f34f67d1d306a6a520ee7b01bac38f92e821cee4ac216906c2ce9095630a9df",
        }],
        role_in_factory="ships inside the avatar payload",
        notes="Pinned to an immutable vendored copy with per-file hashes.",
    )
    record.update(overrides)
    return record


def registry(records: dict | None = None, **kwargs):
    """Mapping form — the shape assets/REGISTRY.json already uses."""
    return {
        "schema_version": techreg.SCHEMA_VERSION,
        "technologies": records if records is not None else {},
        **kwargs,
    }


def one(tech_id="instant-meshes", record=None):
    return registry({tech_id: record if record is not None else clean_record()})


def rules(problems):
    return {p["rule"] for p in problems}


# ---------------------------------------------------------------------------
# baseline — the clean cases must be clean, or every firing test below is
# measuring the baseline instead of the defect
# ---------------------------------------------------------------------------

def test_clean_record_produces_no_violations():
    assert techreg.check(one()) == []


def test_clean_canonical_dependency_produces_no_violations():
    problems = techreg.check(one("vendored-adapter", clean_canonical_record()))
    assert problems == [], rules(problems)


def test_empty_registry_is_clean():
    assert techreg.check(registry()) == []


# ---------------------------------------------------------------------------
# loading — absent fails CLOSED, exactly as the asset gate does
# ---------------------------------------------------------------------------

def test_absent_registry_is_refused_never_an_empty_pass(tmp_path):
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.load_registry(tmp_path / "TECHNOLOGY.json")
    assert rules(exc.value.errors) == {"REGISTRY_ABSENT"}


def test_malformed_registry_json_is_refused(tmp_path):
    path = tmp_path / "TECHNOLOGY.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.load_registry(path)
    assert rules(exc.value.errors) == {"REGISTRY_MALFORMED"}


def test_check_refuses_an_in_memory_registry_with_no_technologies_container():
    """`load_registry` refuses this shape on the way in, but `check` is
    also called on registries built in memory — and there it returned a
    silent empty pass until the hostile fixture caught it. An absent
    container is a refusal, never 'nothing to refuse'."""
    doc = {"schema_version": techreg.SCHEMA_VERSION, "technologies": None}
    assert rules(techreg.check(doc)) == {"REGISTRY_MALFORMED"}
    assert techreg.check([]) != []
    assert techreg.check({}) != []


def test_registry_without_technologies_container_is_refused(tmp_path):
    path = tmp_path / "TECHNOLOGY.json"
    path.write_text(json.dumps({"schema_version": techreg.SCHEMA_VERSION}),
                    encoding="utf-8")
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.load_registry(path)
    assert rules(exc.value.errors) == {"REGISTRY_MALFORMED"}


def test_default_registry_path_lives_under_assets_and_is_not_lane_writable():
    """assets/ is NEVER_OWNABLE in tools/af/manifest.py — no task, no role,
    no override — because it is the licensing and provenance registry. The
    Lead authors this file directly. Until it exists, every check refuses."""
    assert techreg.DEFAULT_REGISTRY_PATH.parent.name == "assets"
    problems = techreg.check_registry_file(techreg.DEFAULT_REGISTRY_PATH)
    if not techreg.DEFAULT_REGISTRY_PATH.exists():
        assert rules(problems) == {"REGISTRY_ABSENT"}
    else:
        assert isinstance(problems, list)


def test_wrong_schema_version_is_refused():
    doc = one()
    doc["schema_version"] = "af-technology-registry/0"
    assert "REGISTRY_SCHEMA_VERSION" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# both authored shapes load, because the Lead picks the shape, not this
# module
# ---------------------------------------------------------------------------

def test_array_form_normalises_by_technology_id():
    record = clean_record(technology_id="instant-meshes")
    doc = {"schema_version": techreg.SCHEMA_VERSION, "technologies": [record]}
    assert set(techreg.normalise(doc)) == {"instant-meshes"}
    assert techreg.check(doc) == []


def test_array_form_duplicate_id_is_refused():
    a = clean_record(technology_id="instant-meshes")
    b = clean_record(technology_id="instant-meshes", name="Shadowing copy")
    doc = {"schema_version": techreg.SCHEMA_VERSION, "technologies": [a, b]}
    assert "TECHNOLOGY_ID_DUPLICATE" in rules(techreg.check(doc))


def test_key_and_declared_id_must_agree():
    doc = one("instant-meshes", clean_record(technology_id="something-else"))
    assert "TECHNOLOGY_ID_MISMATCH" in rules(techreg.check(doc))


def test_malformed_technology_id_is_refused():
    doc = one("Instant Meshes!", clean_record())
    assert "TECHNOLOGY_ID_MALFORMED" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# THE ENFORCEMENT RULE
# ---------------------------------------------------------------------------

def test_unknown_dataset_licence_caps_adoption_at_research():
    """The named hostile fixture: ACCEPTED with an UNKNOWN dataset licence."""
    doc = one("instant-meshes", clean_record(
        adoption_status="ACCEPTED",
        dataset_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None)))
    assert "UNCLEAR_LICENCE_CAPS_ADOPTION" in rules(techreg.check(doc))


def test_unverified_model_licence_caps_adoption_at_research():
    doc = one("instant-meshes", clean_record(
        adoption_status="EVALUATING",
        model_license=licence("Apache-2.0", status="UNVERIFIED")))
    assert "UNCLEAR_LICENCE_CAPS_ADOPTION" in rules(techreg.check(doc))


def test_unclear_licence_forces_canonical_output_dependency_false():
    doc = one("vendored-adapter", clean_canonical_record(
        dataset_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None)))
    assert "UNCLEAR_LICENCE_FORBIDS_CANONICAL" in rules(techreg.check(doc))


def test_unclear_dependency_licence_also_trips_the_rule():
    """The rule says ANY licence field, and a dependency licence is one."""
    doc = one("instant-meshes", clean_record(
        adoption_status="ACCEPTED",
        dependency_licenses=[dict(licence("BSD-3-Clause", status="UNVERIFIED"),
                                  component="third_party/solver")]))
    assert "UNCLEAR_LICENCE_CAPS_ADOPTION" in rules(techreg.check(doc))


def test_research_with_an_unknown_licence_is_permitted():
    """The control. RESEARCH is exactly where an unread licence belongs;
    a rule that refused this would stop the registry recording reality."""
    doc = one("instant-meshes", clean_record(
        adoption_status="RESEARCH",
        canonical_output_dependency=False,
        dataset_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None)))
    assert techreg.check(doc) == []


def test_rejected_with_an_unknown_licence_is_permitted():
    """Refusing a technology whose licence nobody could establish is the
    DESIRED outcome, so REJECTED is off the ladder and never capped."""
    doc = one("instant-meshes", clean_record(
        adoption_status="REJECTED",
        canonical_output_dependency=False,
        code_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None)))
    assert techreg.check(doc) == []


def test_missing_licence_block_is_refused_rather_than_ignored():
    doc = one("instant-meshes", clean_record(model_license=None))
    assert "LICENCE_BLOCK_MISSING" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# a repository's top-level licence NEVER satisfies a model or dataset field
# ---------------------------------------------------------------------------

def test_top_level_licence_cannot_satisfy_the_model_field():
    """The named hostile fixture: an entry whose top-level licence is used
    to satisfy a model field. Detected by the shared evidence URL."""
    shared = "https://github.com/example/tool/blob/v1.0/LICENSE"
    doc = one("instant-meshes", clean_record(
        code_license=licence(evidence_url=shared),
        model_license=licence("MIT", evidence_url=shared)))
    assert "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY" in rules(techreg.check(doc))


def test_a_licence_file_basename_cannot_satisfy_the_dataset_field():
    """Detected even when the code block points somewhere else — pointing a
    dataset licence at a repo COPYING file is the same substitution."""
    doc = one("instant-meshes", clean_record(
        code_license=licence(evidence_url="https://example.org/legal/terms"),
        dataset_license=licence(
            "MIT", evidence_url="https://github.com/example/tool/blob/main/COPYING")))
    assert "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY" in rules(techreg.check(doc))


def test_satisfied_by_repository_licence_is_refused_explicitly():
    doc = one("instant-meshes", clean_record(
        model_license=licence("MIT",
                              evidence_url="https://example.org/model-card",
                              satisfied_by="repository_license")))
    assert "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY" in rules(techreg.check(doc))


def test_verified_primary_source_without_evidence_url_is_refused():
    doc = one("instant-meshes", clean_record(code_license=licence(evidence_url=None)))
    assert "VERIFIED_WITHOUT_EVIDENCE" in rules(techreg.check(doc))


def test_a_model_field_verified_against_its_own_primary_source_passes():
    """The control: a real model card IS a primary source and must pass."""
    doc = one("instant-meshes", clean_record(
        model_license=licence("CreativeML-OpenRAIL-M",
                              evidence_url="https://example.org/models/tool/MODEL_CARD.md")))
    assert techreg.check(doc) == []


# ---------------------------------------------------------------------------
# VERIFIED FINDING 1 — libigl is MPL-2.0, and its BBW path is not
# ---------------------------------------------------------------------------

def libigl_record(**overrides):
    """libigl's bounded-biharmonic-weights path needs a tetrahedralisation,
    and include/igl/copyleft/tetgen requires accepting AGPLv3. TetGen is
    dual-licensed; commercial use otherwise needs a paid WIAS licence."""
    record = clean_record(
        name="libigl (bounded biharmonic weights)",
        source_url="https://github.com/libigl/libigl",
        pinned_version="2.5.0",
        classification="SOURCE_AUTHORING",
        code_license=licence("MPL-2.0",
                             evidence_url="https://github.com/libigl/libigl/blob/main/LICENSE.MPL2"),
        dependency_licenses=[dict(
            licence("AGPL-3.0-or-later",
                    evidence_url="https://example.org/tetgen/licence"),
            component="include/igl/copyleft/tetgen (TetGen, dual-licensed)")],
        commercial_use="yes",
        role_in_factory="candidate skin-weight solver",
        notes="Bounded biharmonic weights require a tetrahedralisation.",
    )
    record.update(overrides)
    return record


def test_libigl_mpl_code_licence_does_not_clear_an_agpl_dependency():
    """An entry whose code_license says MPL-2.0 while a dependency is AGPL
    must NOT read as commercially clear."""
    doc = one("libigl-bbw", libigl_record())
    assert "COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY" in rules(techreg.check(doc))


def test_libigl_agpl_dependency_blocks_canonical_output_without_a_grant():
    doc = one("libigl-bbw", libigl_record(
        canonical_output_dependency=True,
        commercial_use="QUALIFIED",
        pinned_version="2.5.0",
        evidence=[{"kind": techreg.EVIDENCE_VENDOR_PIN,
                   "path": "vendor/libigl/2.5.0/",
                   "sha256": "a" * 64}]))
    assert "COPYLEFT_DEPENDENCY_NOT_CLEARED" in rules(techreg.check(doc))


def test_a_qualified_commercial_claim_with_a_purchased_grant_is_permitted():
    """The control: the paid WIAS licence is what actually clears TetGen,
    and once it is on file the dependency rules go quiet."""
    doc = one("libigl-bbw", libigl_record(
        commercial_use="QUALIFIED",
        adoption_status="EVALUATING",
        canonical_output_dependency=False,
        evidence=[{"kind": techreg.EVIDENCE_COMMERCIAL_GRANT,
                   "path": "assets/licences/tetgen-wias-grant.pdf",
                   "sha256": "b" * 64}]))
    fired = rules(techreg.check(doc))
    assert "COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY" not in fired
    assert "COPYLEFT_DEPENDENCY_NOT_CLEARED" not in fired


def test_lgpl_is_not_treated_as_a_commercial_contradiction():
    """Weak copyleft is a licence judgement this module does not make; it
    is raised for the Lead rather than guessed at in code."""
    doc = one("instant-meshes", clean_record(
        dependency_licenses=[dict(licence("LGPL-2.1-or-later"),
                                  component="third_party/widget")]))
    assert "COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY" not in rules(techreg.check(doc))


def test_a_dependency_licence_must_name_its_component():
    """libigl's AGPL exposure is exactly one named path; 'a dependency' is
    not identifiable."""
    doc = one("libigl-bbw", libigl_record(
        dependency_licenses=[licence("AGPL-3.0-or-later")]))
    assert "DEPENDENCY_COMPONENT_MISSING" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# VERIFIED FINDING 2 — AutoRemesher relicensed GPL -> MIT at 1.0
# ---------------------------------------------------------------------------

def autoremesher_record(**overrides):
    record = clean_record(
        name="AutoRemesher",
        source_url="https://github.com/huxingyi/autoremesher",
        pinned_version="1.0.0",
        classification="SOURCE_AUTHORING",
        code_license=licence("MIT",
                             evidence_url="https://github.com/huxingyi/autoremesher/blob/1.0.0/LICENSE",
                             retrieved="2026-08-25T00:00:00Z"),
        role_in_factory="candidate automatic quad retopology",
        notes="Quad remeshing candidate for the retopology stage.",
    )
    record.update(overrides)
    return record


def test_a_stale_gpl_note_is_refused():
    """AutoRemesher relicensed GPL -> MIT at 1.0 with the MIT-incompatible
    dependencies reimplemented, so a note still calling it GPL is stale."""
    doc = one("autoremesher", autoremesher_record(
        notes="AutoRemesher is GPL-3.0 and therefore unusable commercially."))
    assert "NOTE_LICENCE_NOT_IN_RECORD" in rules(techreg.check(doc))


def test_a_note_that_marks_the_relicensing_as_historical_is_permitted():
    """The control, and the whole point of the rule: the correct note and
    the stale note name the same licence, and only the vocabulary of
    'relicensed' distinguishes them."""
    doc = one("autoremesher", autoremesher_record(
        notes=("Relicensed from GPL-3.0 to MIT at 1.0; the "
               "MIT-incompatible dependencies were reimplemented.")))
    assert techreg.check(doc) == []


def test_missing_retrieved_utc_is_refused_because_staleness_becomes_invisible():
    doc = one("autoremesher", autoremesher_record(
        code_license=licence("MIT", retrieved=None)))
    assert "LICENCE_FIELD_MISSING" in rules(techreg.check(doc))


def test_a_retrieval_timestamp_without_a_timezone_is_refused():
    doc = one("autoremesher", autoremesher_record(
        code_license=licence("MIT", retrieved="2026-08-25 00:00:00")))
    assert "RETRIEVED_UTC_UNPARSEABLE" in rules(techreg.check(doc))


def test_an_unparseable_last_license_review_is_refused():
    doc = one("autoremesher", autoremesher_record(
        last_license_review="last summer"))
    assert "LAST_REVIEW_UNPARSEABLE" in rules(techreg.check(doc))


def test_review_age_is_reported_but_no_staleness_horizon_is_invented():
    """How old a licence review may be before it stops counting is not
    derivable from anything measured here, so it is reported and left to
    policy rather than guessed at."""
    now = datetime(2026, 9, 2, tzinfo=timezone.utc)
    record = autoremesher_record(last_license_review="2020-01-01")
    age = techreg.review_age_days(record, now=now)
    assert age > 2400
    # Reported, not enforced: an ancient review is not by itself a refusal.
    assert "STALE" not in " ".join(rules(techreg.check(one("autoremesher", record))))
    assert techreg.review_age_days(clean_record(last_license_review=None)) is None


# ---------------------------------------------------------------------------
# classification coherence
# ---------------------------------------------------------------------------

def test_shipped_component_with_canonical_false_is_refused():
    """The named hostile fixture. The combination exempts a component that
    travels inside the avatar from the clearance and vendor-pin rules."""
    doc = one("vendored-adapter", clean_canonical_record(
        canonical_output_dependency=False, evidence=[]))
    assert "SHIPPED_COMPONENT_MUST_BE_CANONICAL" in rules(techreg.check(doc))


def test_a_research_reference_cannot_be_a_canonical_dependency():
    doc = one("openxr-pose-refs", clean_record(
        classification="RESEARCH_REFERENCE",
        canonical_output_dependency=True,
        adoption_status="RESEARCH"))
    assert "CLASSIFICATION_CANNOT_BE_CANONICAL" in rules(techreg.check(doc))


def test_a_test_only_dependency_cannot_be_a_canonical_dependency():
    doc = one("test-harness", clean_record(
        classification="AUTOMATED_TEST", canonical_output_dependency=True))
    assert "CLASSIFICATION_CANNOT_BE_CANONICAL" in rules(techreg.check(doc))


def test_source_authoring_may_be_a_canonical_dependency():
    """The control: the pinned Blender never ships, yet canonical output
    depends on it entirely. Shipping and depending are different questions."""
    doc = one("authoring-tool", clean_canonical_record(
        classification="SOURCE_AUTHORING",
        role_in_factory="pinned headless authoring executable"))
    assert techreg.check(doc) == []


def test_an_unknown_classification_is_refused():
    doc = one("instant-meshes", clean_record(classification="MISC"))
    assert "CLASSIFICATION_UNKNOWN_VALUE" in rules(techreg.check(doc))


def test_an_unknown_adoption_status_is_refused():
    doc = one("instant-meshes", clean_record(adoption_status="APPROVED"))
    assert "ADOPTION_STATUS_UNKNOWN_VALUE" in rules(techreg.check(doc))


def test_a_non_boolean_canonical_flag_is_refused():
    doc = one("instant-meshes", clean_record(canonical_output_dependency="yes"))
    assert "CANONICAL_FLAG_NOT_BOOLEAN" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# canonical_output_dependency: commercially clear AND vendored + hash-pinned
# ---------------------------------------------------------------------------

def test_canonical_dependency_requires_a_vendor_pin():
    doc = one("vendored-adapter", clean_canonical_record(evidence=[]))
    assert "CANONICAL_REQUIRES_VENDOR_PIN" in rules(techreg.check(doc))


def test_a_vendor_pin_without_a_sha256_is_a_filename():
    doc = one("vendored-adapter", clean_canonical_record(
        evidence=[{"kind": techreg.EVIDENCE_VENDOR_PIN,
                   "path": "vendor/example-tool/1.8.7/"}]))
    assert "VENDOR_PIN_NOT_HASHED" in rules(techreg.check(doc))


def test_a_vendor_pin_outside_vendor_is_refused():
    doc = one("vendored-adapter", clean_canonical_record(
        evidence=[{"kind": techreg.EVIDENCE_VENDOR_PIN,
                   "path": "C:/Program Files/example-tool/",
                   "sha256": "c" * 64}]))
    assert "VENDOR_PIN_NOT_VENDORED" in rules(techreg.check(doc))


def test_prose_evidence_does_not_satisfy_a_vendor_pin():
    doc = one("vendored-adapter", clean_canonical_record(
        evidence=[{"kind": "NOTE", "path": "we downloaded it and it seemed fine"}]))
    assert "CANONICAL_REQUIRES_VENDOR_PIN" in rules(techreg.check(doc))


def test_canonical_dependency_requires_a_pinned_version():
    doc = one("vendored-adapter", clean_canonical_record(pinned_version=""))
    assert "CANONICAL_REQUIRES_PIN" in rules(techreg.check(doc))


def test_canonical_dependency_requires_unqualified_commercial_use():
    doc = one("vendored-adapter", clean_canonical_record(commercial_use="QUALIFIED"))
    assert "CANONICAL_REQUIRES_COMMERCIAL_CLEARANCE" in rules(techreg.check(doc))


def test_unknown_contamination_risk_blocks_a_canonical_dependency():
    doc = one("vendored-adapter", clean_canonical_record(contamination_risk="UNKNOWN"))
    assert "CONTAMINATION_RISK_BLOCKS_CANONICAL" in rules(techreg.check(doc))


def test_high_contamination_risk_blocks_a_canonical_dependency():
    doc = one("vendored-adapter", clean_canonical_record(contamination_risk="HIGH"))
    assert "CONTAMINATION_RISK_BLOCKS_CANONICAL" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# standing exclusions
# ---------------------------------------------------------------------------

def smpl_record(**overrides):
    record = clean_record(
        name="SMPL-X parametric body model",
        source_url="https://example.org/smplx",
        classification="RESEARCH_REFERENCE",
        code_license=licence("SMPL-X Model License",
                             evidence_url="https://example.org/smplx/licence"),
        role_in_factory="parametric body reference",
        adoption_status="RESEARCH",
        canonical_output_dependency=False,
        commercial_use="no",
        notes="Body-model reference only.",
    )
    record.update(overrides)
    return record


def test_smplx_cannot_be_accepted():
    doc = one("smplx-body-model", smpl_record(adoption_status="ACCEPTED"))
    assert "STANDING_EXCLUSION_NOT_ACCEPTED" in rules(techreg.check(doc))


def test_smpl_derivatives_cannot_be_a_canonical_dependency():
    doc = one("manopth-hands", smpl_record(
        name="manopth (MANO hand model, PyTorch)",
        source_url="https://example.org/manopth",
        classification="SHIPPED_COMPONENT",
        canonical_output_dependency=True))
    assert "STANDING_EXCLUSION_NOT_CANONICAL" in rules(techreg.check(doc))


def test_smplx_at_research_is_permitted():
    """The control: recording that we looked at it and did not adopt it is
    exactly what the registry is for."""
    assert techreg.check(one("smplx-body-model", smpl_record())) == []


def test_lpips_model_licence_may_not_be_claimed_verified():
    """LPIPS weights derive from ImageNet-trained backbones, so the model
    licence stays UNKNOWN."""
    doc = one("lpips-metric", clean_record(
        name="LPIPS perceptual metric",
        classification="OFFLINE_VALIDATOR",
        adoption_status="RESEARCH",
        canonical_output_dependency=False,
        model_license=licence("BSD-2-Clause",
                              evidence_url="https://example.org/lpips/model-card"),
        role_in_factory="perceptual comparison metric",
        notes="Perceptual similarity metric candidate."))
    assert "IMAGENET_DERIVED_MODEL_STAYS_UNKNOWN" in rules(techreg.check(doc))


def test_lpips_with_an_unknown_model_licence_at_research_is_permitted():
    doc = one("lpips-metric", clean_record(
        name="LPIPS perceptual metric",
        classification="OFFLINE_VALIDATOR",
        adoption_status="RESEARCH",
        canonical_output_dependency=False,
        model_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None),
        role_in_factory="perceptual comparison metric",
        notes="Perceptual similarity metric candidate."))
    assert techreg.check(doc) == []


def test_an_anthropometric_dataset_licence_cannot_be_not_applicable():
    doc = one("ansur-ii", clean_record(
        name="ANSUR II anthropometric survey",
        classification="RESEARCH_REFERENCE",
        adoption_status="RESEARCH",
        canonical_output_dependency=False,
        role_in_factory="body proportion reference",
        notes="Anthropometric proportion reference."))
    assert "ANTHROPOMETRIC_DATASET_LICENCE_REQUIRED" in rules(techreg.check(doc))


# ---------------------------------------------------------------------------
# all errors at once — the factory's standing discipline
# ---------------------------------------------------------------------------

def test_every_violation_is_reported_in_one_pass():
    doc = one("vendored-adapter", clean_canonical_record(
        classification="MISC",
        contamination_risk="UNKNOWN",
        commercial_use="QUALIFIED",
        pinned_version="",
        evidence=[],
        dataset_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None)))
    fired = rules(techreg.check(doc))
    assert {
        "CLASSIFICATION_UNKNOWN_VALUE",
        "CONTAMINATION_RISK_BLOCKS_CANONICAL",
        "CANONICAL_REQUIRES_COMMERCIAL_CLEARANCE",
        "CANONICAL_REQUIRES_PIN",
        "CANONICAL_REQUIRES_VENDOR_PIN",
        "UNCLEAR_LICENCE_FORBIDS_CANONICAL",
    } <= fired, fired


def test_violations_from_several_technologies_are_all_reported():
    doc = registry({
        "libigl-bbw": libigl_record(),
        "autoremesher": autoremesher_record(notes="AutoRemesher is GPL-3.0."),
    })
    offenders = {p["technology_id"] for p in techreg.check(doc)}
    assert offenders == {"libigl-bbw", "autoremesher"}


def test_a_missing_required_field_is_reported_per_field():
    record = clean_record()
    del record["role_in_factory"]
    del record["attribution"]
    missing = {p["field"] for p in techreg.check(one("instant-meshes", record))
               if p["rule"] == "FIELD_MISSING"}
    assert missing == {"$.role_in_factory", "$.attribution"}


def test_require_clean_raises_carrying_every_violation():
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.require_clean(one("libigl-bbw", libigl_record()))
    assert len(exc.value.errors) >= 1
    assert all("rule" in e for e in exc.value.errors)


# ---------------------------------------------------------------------------
# the enforcement point — the counterpart of check_asset_references
# ---------------------------------------------------------------------------

def write_registry(tmp_path, doc):
    path = tmp_path / "TECHNOLOGY.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_an_unregistered_technology_reference_is_refused(tmp_path):
    path = write_registry(tmp_path, one())
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.check_technology_references(["libigl-bbw"], path)
    assert rules(exc.value.errors) == {"TECHNOLOGY_UNREGISTERED"}


def test_a_registered_clean_reference_passes(tmp_path):
    path = write_registry(tmp_path, one())
    assert techreg.check_technology_references(["instant-meshes"], path) is None


def test_no_references_passes_trivially(tmp_path):
    path = write_registry(tmp_path, one())
    assert techreg.check_technology_references([], path) is None


def test_a_rejected_technology_cannot_be_referenced_again(tmp_path):
    path = write_registry(tmp_path, one(
        "instant-meshes", clean_record(adoption_status="REJECTED")))
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.check_technology_references(["instant-meshes"], path)
    assert "TECHNOLOGY_REJECTED" in rules(exc.value.errors)


def test_canonical_output_may_only_reference_a_canonical_dependency(tmp_path):
    path = write_registry(tmp_path, one())
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.check_technology_references(
            ["instant-meshes"], path, for_canonical_output=True)
    assert "NOT_A_CANONICAL_DEPENDENCY" in rules(exc.value.errors)


def test_a_declared_canonical_dependency_clears_canonical_reference(tmp_path):
    path = write_registry(tmp_path, one("vendored-adapter", clean_canonical_record()))
    assert techreg.check_technology_references(
        ["vendored-adapter"], path, for_canonical_output=True) is None


def test_the_reference_gate_refuses_when_the_registry_is_absent(tmp_path):
    """Fail closed: no registry means no clearance, not a free pass."""
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.check_technology_references(
            ["instant-meshes"], tmp_path / "nope.json")
    assert rules(exc.value.errors) == {"REGISTRY_ABSENT"}


def test_a_referenced_but_defective_record_is_refused(tmp_path):
    path = write_registry(tmp_path, one("libigl-bbw", libigl_record()))
    with pytest.raises(techreg.TechnologyRegistryError) as exc:
        techreg.check_technology_references(["libigl-bbw"], path)
    assert "COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY" in rules(exc.value.errors)


# ---------------------------------------------------------------------------
# CLI: check | show | list
# ---------------------------------------------------------------------------

def read_json(capsys):
    return json.loads(capsys.readouterr().out)


def test_cli_check_exits_zero_on_a_clean_registry(tmp_path, capsys):
    path = write_registry(tmp_path, one())
    assert techreg.main(["--registry", str(path), "check"]) == 0
    assert read_json(capsys)["status"] == "clean"


def test_cli_check_exits_one_and_names_every_violation(tmp_path, capsys):
    path = write_registry(tmp_path, one("libigl-bbw", libigl_record()))
    assert techreg.main(["--registry", str(path), "check"]) == 1
    payload = read_json(capsys)
    assert payload["status"] == "refused"
    assert payload["violation_count"] == len(payload["violations"])


def test_cli_check_exits_one_when_the_registry_is_absent(tmp_path, capsys):
    assert techreg.main(["--registry", str(tmp_path / "nope.json"), "check"]) == 1
    assert read_json(capsys)["violations"][0]["rule"] == "REGISTRY_ABSENT"


def test_cli_show_prints_the_record(tmp_path, capsys):
    path = write_registry(tmp_path, one())
    assert techreg.main(["--registry", str(path), "show", "instant-meshes"]) == 0
    assert read_json(capsys)["record"]["name"] == "Instant Meshes"


def test_cli_show_refuses_an_unregistered_id(tmp_path, capsys):
    path = write_registry(tmp_path, one())
    assert techreg.main(["--registry", str(path), "show", "libigl-bbw"]) == 1
    assert read_json(capsys)["violations"][0]["rule"] == "TECHNOLOGY_UNREGISTERED"


def test_cli_list_summarises_and_flags_the_unclear_fields(tmp_path, capsys):
    path = write_registry(tmp_path, registry({
        "instant-meshes": clean_record(),
        "libigl-bbw": libigl_record(),
    }))
    assert techreg.main(["--registry", str(path), "list"]) == 1
    rows = {r["technology_id"]: r for r in read_json(capsys)["technologies"]}
    assert rows["instant-meshes"]["clean"] is True
    assert rows["libigl-bbw"]["clean"] is False


def test_cli_list_exits_zero_when_every_record_is_clean(tmp_path, capsys):
    path = write_registry(tmp_path, one())
    assert techreg.main(["--registry", str(path), "list"]) == 0
    assert read_json(capsys)["status"] == "clean"


def test_cli_usage_error_exits_two(tmp_path, capsys):
    assert techreg.main([]) == 2


# ---------------------------------------------------------------------------
# the refusal matrix — the produced evidence, verified against the code
# ---------------------------------------------------------------------------

#: (name, registry, rules that MUST fire). The three named in the brief
#: come first. `build_refusal_matrix` records what each actually produced,
#: so the artifact cannot drift away from this suite.
HOSTILE_FIXTURES = [
    (
        "accepted-with-unknown-dataset-licence",
        one("instant-meshes", clean_record(
            adoption_status="ACCEPTED",
            dataset_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None))),
        {"UNCLEAR_LICENCE_CAPS_ADOPTION"},
    ),
    (
        "shipped-component-not-a-canonical-dependency",
        one("vendored-adapter", clean_canonical_record(
            canonical_output_dependency=False, evidence=[])),
        {"SHIPPED_COMPONENT_MUST_BE_CANONICAL"},
    ),
    (
        "top-level-licence-used-to-satisfy-the-model-field",
        one("instant-meshes", clean_record(
            code_license=licence(
                evidence_url="https://github.com/example/tool/blob/v1.0/LICENSE"),
            model_license=licence(
                "MIT",
                evidence_url="https://github.com/example/tool/blob/v1.0/LICENSE"))),
        {"TOP_LEVEL_LICENCE_DOES_NOT_SATISFY"},
    ),
    (
        "unverified-licence-on-a-canonical-dependency",
        one("vendored-adapter", clean_canonical_record(
            dataset_license=licence("UNKNOWN", status="UNKNOWN", evidence_url=None))),
        {"UNCLEAR_LICENCE_FORBIDS_CANONICAL"},
    ),
    (
        "libigl-mpl-code-licence-over-an-agpl-bbw-dependency",
        one("libigl-bbw", libigl_record()),
        {"COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY"},
    ),
    (
        "libigl-canonical-without-a-purchased-commercial-grant",
        one("libigl-bbw", libigl_record(
            canonical_output_dependency=True,
            commercial_use="QUALIFIED",
            evidence=[{"kind": techreg.EVIDENCE_VENDOR_PIN,
                       "path": "vendor/libigl/2.5.0/", "sha256": "a" * 64}])),
        {"COPYLEFT_DEPENDENCY_NOT_CLEARED"},
    ),
    (
        "autoremesher-note-still-calling-it-gpl",
        one("autoremesher", autoremesher_record(
            notes="AutoRemesher is GPL-3.0 and therefore unusable commercially.")),
        {"NOTE_LICENCE_NOT_IN_RECORD"},
    ),
    (
        "licence-block-with-no-retrieval-date",
        one("autoremesher", autoremesher_record(
            code_license=licence("MIT", retrieved=None))),
        {"LICENCE_FIELD_MISSING"},
    ),
    (
        "verified-primary-source-with-no-evidence-url",
        one("instant-meshes", clean_record(code_license=licence(evidence_url=None))),
        {"VERIFIED_WITHOUT_EVIDENCE"},
    ),
    (
        "dataset-licence-verified-against-a-repo-copying-file",
        one("instant-meshes", clean_record(
            code_license=licence(evidence_url="https://example.org/legal/terms"),
            dataset_license=licence(
                "MIT",
                evidence_url="https://github.com/example/tool/blob/main/COPYING"))),
        {"TOP_LEVEL_LICENCE_DOES_NOT_SATISFY"},
    ),
    (
        "canonical-dependency-with-no-vendor-pin",
        one("vendored-adapter", clean_canonical_record(evidence=[])),
        {"CANONICAL_REQUIRES_VENDOR_PIN"},
    ),
    (
        "vendor-pin-with-no-sha256",
        one("vendored-adapter", clean_canonical_record(
            evidence=[{"kind": techreg.EVIDENCE_VENDOR_PIN,
                       "path": "vendor/example-tool/1.8.7/"}])),
        {"VENDOR_PIN_NOT_HASHED"},
    ),
    (
        "canonical-dependency-with-unknown-contamination-risk",
        one("vendored-adapter", clean_canonical_record(contamination_risk="UNKNOWN")),
        {"CONTAMINATION_RISK_BLOCKS_CANONICAL"},
    ),
    (
        "smplx-marked-accepted",
        one("smplx-body-model", smpl_record(adoption_status="ACCEPTED")),
        {"STANDING_EXCLUSION_NOT_ACCEPTED"},
    ),
    (
        "mano-derivative-as-a-canonical-dependency",
        one("manopth-hands", smpl_record(
            name="manopth (MANO hand model, PyTorch)",
            source_url="https://example.org/manopth",
            classification="SHIPPED_COMPONENT",
            canonical_output_dependency=True)),
        {"STANDING_EXCLUSION_NOT_CANONICAL"},
    ),
    (
        "lpips-model-licence-claimed-verified",
        one("lpips-metric", clean_record(
            name="LPIPS perceptual metric",
            classification="OFFLINE_VALIDATOR",
            adoption_status="RESEARCH",
            canonical_output_dependency=False,
            model_license=licence(
                "BSD-2-Clause", evidence_url="https://example.org/lpips/model-card"),
            role_in_factory="perceptual comparison metric",
            notes="Perceptual similarity metric candidate.")),
        {"IMAGENET_DERIVED_MODEL_STAYS_UNKNOWN"},
    ),
    (
        "anthropometric-dataset-declared-not-applicable",
        one("ansur-ii", clean_record(
            name="ANSUR II anthropometric survey",
            classification="RESEARCH_REFERENCE",
            adoption_status="RESEARCH",
            canonical_output_dependency=False,
            role_in_factory="body proportion reference",
            notes="Anthropometric proportion reference.")),
        {"ANTHROPOMETRIC_DATASET_LICENCE_REQUIRED"},
    ),
    (
        "registry-with-no-technologies-container",
        {"schema_version": techreg.SCHEMA_VERSION, "technologies": None},
        {"REGISTRY_MALFORMED"},
    ),
]


def hostile_fixtures():
    """`(name, registry)` pairs for `build_refusal_matrix`. Deep-copied so
    the matrix generator cannot mutate the corpus this suite asserts on."""
    return [(name, copy.deepcopy(doc)) for name, doc, _ in HOSTILE_FIXTURES]


@pytest.mark.parametrize("name,doc,expected",
                         HOSTILE_FIXTURES,
                         ids=[f[0] for f in HOSTILE_FIXTURES])
def test_every_hostile_fixture_is_refused(name, doc, expected):
    fired = rules(techreg.check(doc))
    assert fired, f"{name} produced no refusal at all"
    assert expected <= fired, f"{name}: expected {expected}, fired {fired}"


def test_the_refusal_matrix_refuses_every_fixture():
    matrix = techreg.build_refusal_matrix(hostile_fixtures())
    assert matrix["fixtures_total"] == len(HOSTILE_FIXTURES)
    assert matrix["fixtures_refused"] == matrix["fixtures_total"]
    assert all(row["refused"] for row in matrix["matrix"])


def test_the_refusal_matrix_records_the_rule_each_fixture_fired():
    matrix = techreg.build_refusal_matrix(hostile_fixtures())
    by_name = {row["fixture"]: row for row in matrix["matrix"]}
    for name, _doc, expected in HOSTILE_FIXTURES:
        assert expected <= set(by_name[name]["rules"]), name


def test_the_refusal_matrix_exercises_the_named_enforcement_rules():
    exercised = set(techreg.build_refusal_matrix(hostile_fixtures())["rules_exercised"])
    assert {
        "UNCLEAR_LICENCE_CAPS_ADOPTION",
        "UNCLEAR_LICENCE_FORBIDS_CANONICAL",
        "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY",
        "SHIPPED_COMPONENT_MUST_BE_CANONICAL",
        "COMMERCIAL_CLAIM_CONTRADICTED_BY_DEPENDENCY",
        "COPYLEFT_DEPENDENCY_NOT_CLEARED",
        "NOTE_LICENCE_NOT_IN_RECORD",
    } <= exercised, exercised


def test_the_matrix_generator_does_not_mutate_the_corpus():
    before = json.dumps(HOSTILE_FIXTURES[0][1], sort_keys=True)
    techreg.build_refusal_matrix(hostile_fixtures())
    assert json.dumps(HOSTILE_FIXTURES[0][1], sort_keys=True) == before


# ---------------------------------------------------------------------------
# additive by construction — this lane changes no existing verdict
# ---------------------------------------------------------------------------

def test_the_asset_licensing_gate_is_untouched():
    """factory/licensing.py is a forbidden path for this lane and the
    technology registry is a separate registry, not a replacement."""
    from factory import licensing

    assert licensing.DEFAULT_REGISTRY_PATH != techreg.DEFAULT_REGISTRY_PATH
    assert licensing.DEFAULT_REGISTRY_PATH.name == "REGISTRY.json"
    assert techreg.DEFAULT_REGISTRY_PATH.name == "TECHNOLOGY.json"


def test_no_blender_or_network_import_is_reachable():
    """Pure host-side Python: the module must import with no bpy, no
    third-party dependency and no socket work."""
    import inspect

    source = inspect.getsource(techreg)
    for forbidden in ("import bpy", "import requests", "urllib.request",
                      "import socket", "subprocess"):
        assert forbidden not in source, forbidden


# =====================================================================
# LEAD ADDITIONS AT F1 INTEGRATION
#
# Two inconsistencies surfaced the moment the Lead authored the real
# assets/TECHNOLOGY.json against this module. Both were found by the
# registry refusing something true, not by review.
# =====================================================================

def test_a_not_applicable_block_may_have_no_licence_name():
    """NOT_APPLICABLE is an answer, and its answer is 'there is none'.

    The status was introduced as "a positive, reviewed claim that no
    such artifact exists" -- Blender ships no trained weights, and
    saying so is a finding. But the required-field loop still demanded a
    non-empty `license`, so the only way to record the claim was to
    invent a licence name for a licence that does not exist.
    """
    block = {"license": None, "status": "NOT_APPLICABLE",
             "retrieved_utc": "2026-08-25T00:00:00Z",
             "reviewed_by": "Gary Barrios",
             "note": "ships no trained model weights"}
    problems = techreg.check(one(record=clean_record(model_license=block)))
    assert "LICENCE_FIELD_MISSING" not in rules(problems), problems


def test_an_unknown_block_may_have_no_licence_name():
    """UNKNOWN means we have no name to write down."""
    block = {"license": None, "status": "UNKNOWN",
             "retrieved_utc": "2026-08-25T00:00:00Z",
             "reviewed_by": "Gary Barrios",
             "note": "not read"}
    problems = techreg.check(one(record=clean_record(model_license=block)))
    assert "LICENCE_FIELD_MISSING" not in rules(problems), problems


def test_an_unverified_block_still_needs_a_licence_name():
    """The status that DOES require one, and why.

    UNVERIFIED means somebody wrote a licence down and nobody confirmed
    it. The written claim has to be visible or there is nothing to check
    later -- which is the whole difference between UNVERIFIED and
    UNKNOWN.
    """
    block = {"license": None, "status": "UNVERIFIED",
             "retrieved_utc": "2026-08-25T00:00:00Z",
             "reviewed_by": "Gary Barrios"}
    problems = techreg.check(one(record=clean_record(model_license=block)))
    assert "LICENCE_FIELD_MISSING" in rules(problems)


def test_a_licence_read_off_disk_counts_as_a_primary_source():
    """Blender's licence is inside the pinned build, not on the web.

    It was read from `license/license.md` SHIPPED INSIDE the pinned
    4.5.12 install -- stronger evidence about THAT build than the
    vendor's website, which returned HTTP 403 to the session that tried
    it. Requiring a URL would have forced either a false UNVERIFIED or a
    fabricated link.
    """
    block = licence(evidence_url=None,
                    evidence_path="C:/Tools/Blender/4.5.12/license/license.md")
    problems = techreg.check(one(record=clean_record(code_license=block)))
    assert "VERIFIED_WITHOUT_EVIDENCE" not in rules(problems), problems


def test_verified_with_neither_a_url_nor_a_path_is_still_refused():
    """The rule itself is unchanged: exactly one of the two is required,
    because a verification nobody can re-open is an assertion."""
    problems = techreg.check(one(record=clean_record(
        code_license=licence(evidence_url=None))))
    assert "VERIFIED_WITHOUT_EVIDENCE" in rules(problems)


def test_a_model_block_may_not_be_verified_from_a_top_level_licence_path():
    """Allowing disk evidence must not open a second door.

    Pointing a MODEL block at a repository's top-level licence FILE is
    the same substitution the URL check already refuses, and a local
    path is not less capable of it.
    """
    block = licence(evidence_url=None,
                    evidence_path="/opt/tool/COPYING")
    problems = techreg.check(one(record=clean_record(model_license=block)))
    assert "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY" in rules(problems)


def test_a_real_model_card_path_is_accepted():
    """The control: a genuine model-specific document passes cleanly."""
    block = licence(evidence_url=None,
                    evidence_path="/opt/tool/models/weights-v2/MODEL_CARD.md")
    problems = techreg.check(one(record=clean_record(model_license=block)))
    assert "TOP_LEVEL_LICENCE_DOES_NOT_SATISFY" not in rules(problems), \
        problems
