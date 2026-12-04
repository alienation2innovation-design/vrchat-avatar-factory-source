"""A new schema version, not new required fields on the old one.

THE CLASS OF LIE THIS FILE PREVENTS -- and the cheaper mistake it also
prevents. `agents/tasks/af-task-0.1.0.schema.json` declares
`additionalProperties: false`, and 239 manifests on disk declare that
version. So there were exactly two ways to add the E0 bindings:

  add required fields to 0.1.0    -> all 239 manifests become INVALID at
                                     once, and the repair is a mass edit
                                     nobody can review
  add a version                   -> the 239 stay valid and readable, and
                                     become UNSCHEDULABLE under E0

The second is what is implemented, and the difference matters more than
it looks: an invalid manifest cannot be loaded, so its history cannot be
read either. Preserving old records READABLE while refusing to act on
them is the same distinction this tranche draws everywhere else --
`LEGACY_UNBOUND` is not `deleted`.

MIGRATION IS EXPLICIT AND NEVER IN PLACE. A migration that happened as a
side effect of reading would produce a manifest indistinguishable from
one that was always bound, which is precisely the provenance question
the binding exists to answer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "af"))

import manifest as af  # noqa: E402


def _base(**over):
    doc = {
        "schema_version": af.SCHEMA_VERSION,
        "task_id": "synthetic-lane",
        "milestone": "AF-SYNTHETIC",
        "role": "candidate-worker",
        "status": "created",
        "base_sha": "0" * 40,
        "branch": "agents/synthetic-lane",
        "worktree_path": "worktrees/synthetic-lane",
        "owned_paths": ["builds/_agents/synthetic-lane/"],
        "forbidden_paths": ["builds/lord-zyvrax/"],
        "input_artifact_hashes": {},
        "output_namespace": "builds/_agents/synthetic-lane/",
        "required_outputs": ["builds/_agents/synthetic-lane/result.json"],
        "required_tests": ["tests/unit/fidelity"],
        "canonical_write": False,
        "completion_commit": None,
        "created_resources": [],
        "qa_status": "pending",
        "integration_status": "pending",
    }
    doc.update(over)
    return doc


def _e0(**over):
    doc = _base(schema_version=af.E0_SCHEMA_VERSION,
                mission_authority_digest="a" * 64,
                dependency_claims=[])
    doc.update(over)
    return doc


# --- both versions load and validate -----------------------------------

def test_both_versions_have_a_schema_on_disk():
    for version in af.SUPPORTED_VERSIONS:
        assert af.schema_path(version).is_file()
        assert af.load_schema(version)["properties"]["schema_version"][
            "const"] == version


def test_the_nullary_load_schema_still_means_0_1_0():
    """Every existing caller passes no argument. If the default moved,
    239 manifests would start failing against a schema they never
    claimed."""
    assert af.load_schema()["properties"]["schema_version"]["const"] == \
        af.SCHEMA_VERSION


def test_an_unknown_version_is_refused_rather_than_defaulted():
    with pytest.raises(af.TaskManifestError, match="unknown task manifest"):
        af.schema_path("af-task-9.9.9")


# --- 0.1.0 stays readable ----------------------------------------------

def test_a_0_1_0_manifest_is_still_valid():
    assert af.validate_manifest(_base()) == []


#: Three manifests in `agents/tasks/` were ALREADY invalid before version
#: dispatch existed, each carrying an enum value af-task-0.1.0 does not
#: declare. They are named here rather than hidden behind a softened
#: assertion, because an unexplained exception list is how a real
#: regression later gets waved through as "one of the known ones".
PRE_EXISTING_INVALID = {
    "z-limb-depgraph.json": "integration_status 'superseded'",
    "z32-hand-uv-pass.json": "status 'cleaned'",
    "z32-mutation-detector.json": "integration_status 'held_for_review'",
}


def _on_disk_manifests():
    for path in sorted((REPO / "agents" / "tasks").glob("*.json")):
        if not path.name.endswith(".schema.json"):
            yield path


def test_version_dispatch_changed_no_manifest_on_disk():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: a version bump that looked
    clean because nobody re-validated the 239 files it governs.

    Asserting "all valid" would have been the wrong assertion -- three of
    them are not, and were not before this change. What must hold is that
    dispatch changed NOTHING: every manifest still routes to 0.1.0 and
    produces exactly the errors the pinned 0.1.0 schema produces.
    """
    import jsonschema
    pinned = jsonschema.Draft202012Validator(af.load_schema(af.SCHEMA_VERSION))
    drifted = []
    for path in _on_disk_manifests():
        doc = af.load_manifest(path)
        assert af.manifest_version(doc) == af.SCHEMA_VERSION, path.name
        via_dispatch = [(e["path"], e["message"])
                        for e in af._schema_errors(doc)]
        direct = sorted(((e.json_path, e.message)
                         for e in pinned.iter_errors(doc)),
                        key=lambda row: row[0])
        if sorted(via_dispatch) != sorted(direct):
            drifted.append(path.name)
    assert not drifted, ("dispatch produced different errors than the pinned "
                         "0.1.0 schema for: %r" % drifted)


def test_the_pre_existing_invalid_manifests_are_exactly_these_three():
    """A ratchet in both directions. If a fourth appears, this fails and
    somebody looks; if one is repaired, this fails and the list shrinks
    deliberately rather than by attrition."""
    invalid = {}
    for path in _on_disk_manifests():
        errors = af.validate_manifest(af.load_manifest(path))
        if errors:
            invalid[path.name] = errors[0]["message"]
    assert set(invalid) == set(PRE_EXISTING_INVALID), (
        "the set of already-invalid task manifests moved. Now invalid: %r"
        % sorted(invalid))


def test_a_0_1_0_manifest_is_readable_but_unschedulable():
    doc = _base()
    assert af.validate_manifest(doc) == []
    ok, why = af.e0_schedulable(doc)
    assert ok is False
    with pytest.raises(af.TaskManifestError, match="not schedulable under E0"):
        af.require_e0_schedulable(doc)


def test_a_0_1_0_manifest_names_its_migration_in_the_refusal():
    """A refusal that does not say what to do instead gets worked around,
    usually by widening the thing that refused."""
    with pytest.raises(af.TaskManifestError) as caught:
        af.require_e0_schedulable(_base())
    text = str(caught.value)
    assert "migrate_manifest" in text
    assert af.E0_SCHEMA_VERSION in text


def test_the_e0_bindings_cannot_be_bolted_onto_a_0_1_0_manifest():
    """`additionalProperties: false` is why a version was needed at all.
    Without this test the whole design decision looks like taste."""
    smuggled = _base(mission_authority_digest="a" * 64)
    errors = af.validate_manifest(smuggled)
    assert errors, ("0.1.0 accepted a field it does not declare; if that "
                    "were true, no new version would have been necessary")


# --- 0.2.0 -------------------------------------------------------------

def test_a_0_2_0_manifest_is_valid_and_schedulable():
    doc = _e0()
    assert af.validate_manifest(doc) == []
    assert af.require_e0_schedulable(doc) is doc


def test_a_0_2_0_manifest_that_binds_to_nothing_is_not_schedulable():
    """BOUNDARY on the version check: a newer version STRING is not a
    binding, and a manifest carrying only the string is a 0.1.0 manifest
    wearing a badge."""
    doc = _e0(mission_authority_digest="")
    with pytest.raises(af.TaskManifestError, match="binds to nothing|empty"):
        af.require_e0_schedulable(doc)


def test_a_dependency_claim_must_name_a_receipt_digest():
    doc = _e0(dependency_claims=[{"task_id": "alpha"}])
    assert af.validate_manifest(doc), (
        "a dependency claim with no receipt behind it was accepted; that is "
        "how a PARTIAL lane once satisfied its successors' edges")


def test_a_well_formed_dependency_claim_is_accepted():
    """BOUNDARY."""
    doc = _e0(dependency_claims=[{"task_id": "alpha",
                                  "receipt_digest": "b" * 64}])
    assert af.validate_manifest(doc) == []


# --- migration ---------------------------------------------------------

def test_migration_is_explicit_and_not_in_place():
    original = _base()
    frozen = json.dumps(original, sort_keys=True)
    migrated = af.migrate_manifest(original, mission_authority_digest="c" * 64)
    assert json.dumps(original, sort_keys=True) == frozen, (
        "the input manifest was mutated; a migration that happens to the "
        "object you were reading is a migration nobody can decline")
    assert migrated is not original
    assert migrated["schema_version"] == af.E0_SCHEMA_VERSION
    assert af.validate_manifest(migrated) == []
    assert af.require_e0_schedulable(migrated) is migrated


def test_migration_without_a_binding_refuses():
    with pytest.raises(af.TaskManifestError, match="needs the mission"):
        af.migrate_manifest(_base(), mission_authority_digest="")


def test_migrating_an_already_migrated_manifest_refuses():
    """Re-migrating would silently overwrite an existing binding, which
    is how a lane gets rebound to a mission it never ran against."""
    with pytest.raises(af.TaskManifestError, match="already declares"):
        af.migrate_manifest(_e0(), mission_authority_digest="d" * 64)


def test_migration_writes_nothing_to_disk(tmp_path):
    path = tmp_path / "synthetic-lane.json"
    path.write_text(json.dumps(_base()), encoding="utf-8")
    before = path.read_bytes()
    af.migrate_manifest(af.load_manifest(path),
                        mission_authority_digest="e" * 64)
    assert path.read_bytes() == before


# --- the version is read, never inferred ------------------------------

def test_the_version_is_read_from_the_manifest_not_guessed_from_fields():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: a 0.1.0 manifest carrying
    an E0-shaped field. Inferring the version from which fields are
    present would validate it as 0.2.0 and pass it."""
    smuggled = _base(mission_authority_digest="a" * 64)
    assert af.manifest_version(smuggled) == af.SCHEMA_VERSION
    assert af.validate_manifest(smuggled)


def test_a_manifest_declaring_no_version_validates_as_0_1_0_and_fails():
    doc = _base()
    del doc["schema_version"]
    assert af.manifest_version(doc) == af.SCHEMA_VERSION
    assert af.validate_manifest(doc)
