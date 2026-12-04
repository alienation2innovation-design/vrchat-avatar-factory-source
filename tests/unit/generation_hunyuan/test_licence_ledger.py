"""The licence ledger. It records rights; it never invents one.

Two facts here are cheap to record now and impossible to reconstruct
later, which is the entire reason they are tested rather than trusted:

  * `usable_as_training_data` is False, because the licence forbids
    using outputs to improve ANY other AI model -- read from the licence
    text, which is broader than the usual "competing model" summary of
    it. Once a mesh is sitting
    in a folder with no provenance, nobody can recover this.
  * `commercial_use_cleared` is False, because licence permission and
    project clearance are two different gates and this record answers
    only the first.
"""

from __future__ import annotations

import pytest

from factory.generation.providers.hunyuan import licence


@pytest.fixture
def entry():
    return licence.ledger_entry(
        weights_digests={"model.safetensors": "a" * 64},
        date="2026-08-29",
        verified_from=["https://example.invalid/LICENSE"],
        revision="deadbeef")


def test_every_required_field_is_present(entry):
    assert licence.missing_ledger_fields(entry) == []


def test_missing_fields_are_all_reported_at_once():
    bad = licence.missing_ledger_fields({"creator": "x"})
    assert len(bad) == len(licence.REQUIRED_LEDGER_FIELDS) - 1
    assert "usable_as_training_data" in bad
    assert "weights_digests" in bad


def test_usable_as_training_data_is_false(entry):
    assert entry["usable_as_training_data"] is False
    assert licence.USABLE_AS_TRAINING_DATA is False


def test_the_training_prohibition_is_recorded_as_the_reason(entry):
    """The clause is BROADER than "competing models", and is quoted so.

    The licence forbids improving **any other AI model**, not merely a
    competitor's. A paraphrase narrowed to "competing" would understate
    it, and understating this one is what would let a future Avatar
    Factory model be trained on these outputs.
    """
    assert entry["usable_as_training_data_reason"] == \
        licence.VERBATIM_CLAUSES["training_prohibition"]
    assert "improve any other AI model" in \
        entry["usable_as_training_data_reason"]
    assert "competing" not in entry["usable_as_training_data_reason"]


def test_commercial_use_is_not_cleared(entry):
    assert licence.COMMERCIAL_USE_CLEARED is False
    assert entry["commercial_use"]["cleared_for_this_project"] is False


def test_licence_permission_and_project_clearance_are_separate(entry):
    """Two gates. A ledger that merges them has invented a right."""
    commercial = entry["commercial_use"]
    assert commercial["permitted_by_licence"] is True
    assert commercial["cleared_for_this_project"] is False
    assert "LB-17" in commercial["blocking"]


def test_the_territory_exclusion_is_verbatim_not_summarised(entry):
    verbatim = entry["territory"]["verbatim"]
    assert "EUROPEAN UNION" in verbatim
    assert "UNITED KINGDOM" in verbatim
    assert "SOUTH KOREA" in verbatim
    assert entry["territory"]["excluded"] == [
        "European Union", "United Kingdom", "South Korea"]


def test_the_scale_limit_is_a_number_not_a_vibe(entry):
    assert entry["revenue_or_scale_limit"]["monthly_active_users"] == \
        1000000


def test_output_rights_are_recorded_verbatim(entry):
    rights = entry["generated_output_rights"]
    assert rights["creator_claims_rights_in_outputs"] is False
    assert "claims no rights in Outputs" in rights["verbatim"]


def test_weights_are_bound_by_digest(entry):
    """A record that names a model but not its bytes proves nothing."""
    assert entry["weights_digests"] == {"model.safetensors": "a" * 64}


def test_the_record_says_where_the_claims_were_read_from(entry):
    assert entry["verified_from"] == ["https://example.invalid/LICENSE"]


def test_redistribution_records_that_weights_stay_out_of_git(entry):
    assert entry["redistribution"][
        "weights_may_enter_this_repository"] is False


def test_an_unverified_ledger_says_so_rather_than_implying_proof(entry):
    """A quote nobody checked is a recollection, and must read as one."""
    assert entry["clause_verification"]["verified"] is False
    assert "unverified" in entry["clause_verification"]["reason"]


def test_clause_verification_finds_every_quote_in_a_matching_text(
        tmp_path):
    text = tmp_path / "LICENSE"
    text.write_text(
        "preamble\n" + "\n".join(licence.VERBATIM_CLAUSES.values()),
        encoding="utf-8")
    result = licence.verify_against(text)
    assert result["verified"] is True
    assert result["missing"] == []


def test_a_line_wrapped_clause_still_matches(tmp_path):
    """Line wrapping is formatting, not a different licence."""
    clause = licence.VERBATIM_CLAUSES["output_rights"]
    wrapped = clause.replace(" ", "\n   ", 3)
    text = tmp_path / "LICENSE"
    text.write_text(wrapped, encoding="utf-8")
    assert licence.verify_against(text)["present"].get("output_rights")


def test_a_changed_clause_is_reported_not_glossed_over(tmp_path):
    """A clause that MOVED means the licence changed under us."""
    text = tmp_path / "LICENSE"
    text.write_text("nothing relevant here", encoding="utf-8")
    result = licence.verify_against(text)
    assert result["verified"] is False
    assert set(result["missing"]) == set(licence.VERBATIM_CLAUSES)


def test_a_missing_licence_file_is_not_a_pass(tmp_path):
    result = licence.verify_against(tmp_path / "absent")
    assert result["verified"] is False
    assert "no licence text" in result["reason"]


def test_the_produced_ledger_file_if_present_is_complete():
    """The artifact this lane actually emits, checked as emitted."""
    import json
    from pathlib import Path

    path = (Path(licence.__file__).resolve().parents[4] / "builds"
            / "_agents" / "afgen-runtime-hunyuan"
            / "model_ledger_entry.json")
    if not path.exists():
        pytest.skip("model_ledger_entry.json has not been written yet")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert licence.missing_ledger_fields(record) == []
    assert record["usable_as_training_data"] is False
    assert record["commercial_use"]["cleared_for_this_project"] is False
    assert record["weights_digests"], (
        "the emitted ledger must bind to the weights actually on this "
        "machine")
