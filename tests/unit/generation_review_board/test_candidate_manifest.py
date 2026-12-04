"""The candidate manifest: the thing N2 did not have.

N2's candidate table was a module-level constant tuple hard-wired to
two paths, with no CLI that accepted candidates. Two consequences, both
of which cost real work:

1. N2's own integration step -- "re-render every N2 candidate through
   lane B's review-fit boards" -- **could not be executed** as tracked
   code stood.
2. Its `PICK.md` lettered two meshes A and B while the neighbouring
   lane's boards lettered a different five A to E. Two committed
   artifacts, two meanings for "candidate A".

So these tests are about a contract, not about a picture: what a
manifest must say, what is refused, what is reported, and what a letter
means.
"""

from __future__ import annotations

import json

import pytest

import afgen_review_board_support as support
from afgen_review_board_support import RB


FIXTURE = support.FIXTURE_GLB


# ---------------------------------------------------------------------
# The schema is a published contract, not an internal detail
# ---------------------------------------------------------------------


def test_the_schema_is_emitted_as_a_required_output(tmp_path):
    """It is how the Lead and the generating lane know what to hand
    this CLI. A contract nobody can read is not a contract."""
    namespace = tmp_path / "ns"
    RB.run(namespace, render=False, views=["sheet_front"])
    path = namespace / "candidate_manifest.schema.json"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == \
        RB.candidate_manifest_schema()


def test_the_schema_is_a_copy_and_cannot_be_mutated_by_a_caller():
    first = RB.candidate_manifest_schema()
    first["properties"].clear()
    assert RB.candidate_manifest_schema()["properties"]


def test_the_schema_requires_every_fact_the_brief_names():
    """id, letter, title, glb, sha256, conditioning id, recipe id,
    seed, generator params digest, and the STATED front/up axes."""
    required = set(RB.CANDIDATE_MANIFEST_SCHEMA["$defs"]["candidate"][
        "required"])
    assert required == {
        "id", "letter", "title", "glb", "sha256", "conditioning_id",
        "recipe_id", "seed", "generator_params_digest",
        "stated_front", "stated_up"}


def test_an_axis_is_stated_and_never_inferred():
    """A coordinate is meaningless without its view, and this lane does
    not own the question of which way a generated mesh faces."""
    axes = RB.CANDIDATE_MANIFEST_SCHEMA["$defs"]["candidate"][
        "properties"]["stated_front"]
    assert set(axes["enum"]) == {"+X", "-X", "+Y", "-Y", "+Z", "-Z"}
    assert "STATED" in axes["description"]


# ---------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------


def test_two_candidates_may_not_claim_the_same_letter():
    """The exact N2 collision, refused rather than printed."""
    entries = [support.candidate_entry(FIXTURE, id="ONE", letter="A"),
               support.candidate_entry(FIXTURE, id="TWO", letter="A")]
    with pytest.raises(RB.CandidateManifestRefused) as excinfo:
        RB.validate_candidate_manifest(
            support.candidate_manifest(entries))
    message = str(excinfo.value)
    assert "'A'" in message
    assert "ONE" in message and "TWO" in message


def test_two_candidates_may_not_share_an_id():
    entries = [support.candidate_entry(FIXTURE, id="SAME", letter="A"),
               support.candidate_entry(FIXTURE, id="SAME", letter="B")]
    with pytest.raises(RB.CandidateManifestRefused):
        RB.validate_candidate_manifest(
            support.candidate_manifest(entries))


def test_the_fixture_letter_is_reserved_against_candidates():
    """A board drawn against the stand-in must never be mistakable for
    a board drawn against a candidate."""
    entry = support.candidate_entry(FIXTURE, letter=RB.FIXTURE_LETTER)
    with pytest.raises(RB.CandidateManifestRefused):
        RB.validate_candidate_manifest(
            support.candidate_manifest([entry]))


@pytest.mark.parametrize("field", RB.NULLABLE_WITH_REASON)
def test_a_null_fact_must_carry_its_reason(field):
    """"Absence of evidence is not success." A candidate with no recipe
    records that it has none and WHY; nobody invents one to fill the
    slot, and nobody leaves the slot silently empty either."""
    entry = support.candidate_entry(FIXTURE, **{field: None})
    with pytest.raises(RB.CandidateManifestRefused) as excinfo:
        RB.validate_candidate_manifest(
            support.candidate_manifest([entry]))
    assert f"{field}_why" in str(excinfo.value)

    entry[f"{field}_why"] = "recorded, not invented"
    assert RB.validate_candidate_manifest(
        support.candidate_manifest([entry]))


def test_an_unknown_field_is_refused_rather_than_ignored():
    """A typo in a manifest that is silently dropped is a fact nobody
    finds out was missing."""
    entry = support.candidate_entry(FIXTURE, sha_256="oops")
    with pytest.raises(RB.CandidateManifestRefused):
        RB.validate_candidate_manifest(
            support.candidate_manifest([entry]))


def test_a_relative_glb_path_is_refused(tmp_path):
    """A relative path in a manifest means a different mesh depending
    on who runs the CLI."""
    entry = support.candidate_entry(FIXTURE)
    entry["glb"] = "fixture_head.glb"
    path = tmp_path / "m.json"
    path.write_text(json.dumps(support.candidate_manifest([entry])),
                    encoding="utf-8")
    with pytest.raises(RB.CandidateManifestRefused) as excinfo:
        RB.load_candidate_manifest(path)
    assert "ABSOLUTE" in str(excinfo.value)


def test_a_missing_manifest_is_refused_by_name(tmp_path):
    with pytest.raises(RB.CandidateManifestRefused) as excinfo:
        RB.load_candidate_manifest(tmp_path / "nope.json")
    assert "nope.json" in str(excinfo.value)


def test_unreadable_json_is_refused_as_json(tmp_path):
    path = tmp_path / "m.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RB.CandidateManifestRefused) as excinfo:
        RB.load_candidate_manifest(path)
    assert "readable JSON" in str(excinfo.value)


# ---------------------------------------------------------------------
# Hash pinning: an unidentified mesh is not boarded
# ---------------------------------------------------------------------


def test_a_mesh_that_does_not_match_its_declared_hash_is_refused():
    entry = support.candidate_entry(FIXTURE, sha256="0" * 64)
    with pytest.raises(RB.CandidateManifestRefused) as excinfo:
        RB.candidate_columns(support.candidate_manifest([entry]))
    message = str(excinfo.value)
    assert "unidentified mesh" in message
    assert support.sha256(FIXTURE) in message


def test_a_matching_mesh_is_boarded_and_records_that_it_was_verified():
    entry = support.candidate_entry(FIXTURE, id="OK-1", letter="A")
    columns, notes = RB.candidate_columns(
        support.candidate_manifest([entry]))
    assert [column["key"] for column in columns] == ["OK-1"]
    assert columns[0]["sha256_verified"] is True
    assert columns[0]["mesh_sha256"] == support.sha256(FIXTURE)
    assert notes[0]["present"] is True
    assert notes[0]["sha256_matched_manifest"] is True


def test_a_candidate_is_read_only_and_never_copied_into_the_namespace(
        tmp_path):
    entry = support.candidate_entry(FIXTURE, id="RO-1", letter="A")
    manifest_path = support.write_manifest(tmp_path / "m.json", [entry])
    namespace = tmp_path / "ns"
    manifest = RB.run(namespace, candidates=manifest_path,
                      render=False, views=["sheet_front"])

    column = next(c for c in manifest["columns"] if c["key"] == "RO-1")
    assert column["read_only"] is True
    assert column["copied_into_namespace"] is False
    assert not list(namespace.rglob("*.glb"))


# ---------------------------------------------------------------------
# Absent is a reported fact, not a blocker
# ---------------------------------------------------------------------


def test_an_absent_candidate_is_reported_and_does_not_block(tmp_path):
    entry = support.candidate_entry(
        tmp_path / "never-existed.glb", id="GONE", letter="A",
        sha256="1" * 64)
    manifest_path = support.write_manifest(tmp_path / "m.json", [entry])
    namespace = tmp_path / "ns"

    manifest = RB.run(namespace, candidates=manifest_path,
                      render=False, views=["sheet_front"])

    note = next(n for n in manifest["optional_inputs"]
                if n.get("id") == "GONE")
    assert note["present"] is False
    assert "not a blocker" in note["why"]
    assert manifest["candidate_manifest"]["absent_candidates"] == \
        ["GONE"]
    assert manifest["candidate_manifest"][
        "fell_back_to_the_tracked_fixture"] is True
    assert (namespace / "review_manifest.json").is_file()


def test_one_absent_candidate_does_not_remove_a_present_one(tmp_path):
    entries = [
        support.candidate_entry(FIXTURE, id="HERE", letter="A"),
        support.candidate_entry(tmp_path / "gone.glb", id="GONE",
                                letter="B", sha256="2" * 64),
    ]
    columns, notes = RB.candidate_columns(
        support.candidate_manifest(entries))
    assert [column["key"] for column in columns] == ["HERE"]
    assert [note["present"] for note in notes] == [True, False]


# ---------------------------------------------------------------------
# The letters, which are the whole point
# ---------------------------------------------------------------------


def test_a_letter_survives_the_set_growing(tmp_path):
    """The property Gary actually depends on: adding a candidate must
    not rename one he has already looked at."""
    first = [support.candidate_entry(FIXTURE, id="A1", letter="A")]
    second = first + [support.candidate_entry(FIXTURE, id="B1",
                                              letter="B")]

    before = RB.run(tmp_path / "one", render=False,
                    views=["sheet_front"],
                    candidates=support.write_manifest(
                        tmp_path / "one.json", first))
    after = RB.run(tmp_path / "two", render=False,
                   views=["sheet_front"],
                   candidates=support.write_manifest(
                       tmp_path / "two.json", second))

    assert before["letters"] == {"A": "A1"}
    assert after["letters"] == {"A": "A1", "B": "B1"}


def test_a_letter_is_not_derived_from_position(tmp_path):
    """Declared order and letter order are independent, and the letter
    is the one that is pinned."""
    entries = [support.candidate_entry(FIXTURE, id="FIRST", letter="R"),
               support.candidate_entry(FIXTURE, id="SECOND",
                                       letter="B")]
    manifest = RB.run(tmp_path / "ns", render=False,
                      views=["sheet_front"],
                      candidates=support.write_manifest(
                          tmp_path / "m.json", entries))
    assert manifest["letters"] == {"R": "FIRST", "B": "SECOND"}
    keys = [column["key"] for column in manifest["columns"]
            if column.get("is_candidate")]
    assert keys == ["FIRST", "SECOND"]


def test_the_manifest_records_which_set_a_board_was_drawn_over(
        tmp_path):
    entries = [support.candidate_entry(FIXTURE, id="S1", letter="A")]
    manifest = RB.run(tmp_path / "ns", render=False,
                      views=["sheet_front"],
                      candidates=support.write_manifest(
                          tmp_path / "m.json", entries,
                          set_id="a-named-set"))
    record = manifest["candidate_manifest"]
    assert record["given"] is True
    assert record["set_id"] == "a-named-set"
    assert record["declared_candidates"] == 1
    assert record["boarded_candidates"] == 1
    assert len(record["sha256"]) == 64
    assert record["schema_version"] == \
        RB.CANDIDATE_MANIFEST_SCHEMA_VERSION


def test_no_manifest_is_a_reported_fact_and_still_produces_a_board(
        tmp_path):
    """The lane reaches done against the tracked fixture alone, with no
    candidate anywhere, and says exactly that."""
    manifest = RB.run(tmp_path / "ns", render=False,
                      views=["sheet_front"])
    record = manifest["candidate_manifest"]
    assert record["given"] is False
    assert "not a failure" in record["why"]
    assert manifest["letters"] == {RB.FIXTURE_LETTER: "fixture"}


# ---------------------------------------------------------------------
# The stated frame is checked against the mesh, not applied to it
# ---------------------------------------------------------------------


def test_a_stated_frame_that_contradicts_the_mesh_is_refused():
    """The frozen normalizer refuses rather than rotating the mesh to
    match a claim about it. That refusal reaches the caller: a manifest
    that mis-states a candidate's axes does not produce a board with a
    quietly wrong mesh in it."""
    entry = support.candidate_entry(FIXTURE, stated_front="+X",
                                    stated_up="+Z")
    with pytest.raises(Exception) as excinfo:
        RB.candidate_columns(support.candidate_manifest([entry]))
    assert "stated frame conflicts with measurement" in \
        str(excinfo.value)


def test_the_stated_axes_are_recorded_as_stated_never_as_measured():
    entry = support.candidate_entry(FIXTURE, id="AX", letter="A")
    columns, _ = RB.candidate_columns(
        support.candidate_manifest([entry]))
    column = columns[0]
    assert column["stated_front"] == support.FIXTURE_STATED_FRONT
    assert column["stated_up"] == support.FIXTURE_STATED_UP
    assert "STATED_BY_OPERATOR" in column["axes_are"]
