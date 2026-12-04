"""The champion-pick pack, the manifest, and everything this lane
refuses to produce.

A lane that ranks candidates has taken Gary's decision. These tests
exist so that a later, well-meant "just add a score so it is easier to
choose" fails loudly instead of landing.
"""

from __future__ import annotations

import re

import pytest

import afgen_review_board_support as support
from afgen_review_board_support import RB, walk_keys


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One no-Blender build over a two-candidate manifest, reused.

    The panels are blank placeholders and the boards are NOT evidence
    -- everything asserted here is structure, provenance and wording.
    The manifest is real, though: this is the CLI path N2 did not have.
    """
    root = tmp_path_factory.mktemp("pack")
    manifest_path = support.write_manifest(
        root / "candidates.json",
        [support.candidate_entry(support.FIXTURE_GLB, id="FIX-1",
                                 letter="A"),
         support.candidate_entry(support.FIXTURE_GLB, id="FIX-2",
                                 letter="B", recipe_id=None,
                                 recipe_id_why="a stand-in has no "
                                               "recipe and one is not "
                                               "invented here")],
        set_id="pack-test-set")
    namespace = root / "ns"
    manifest = RB.run(namespace, candidates=manifest_path,
                      render=False,
                      views=["sheet_front", "sheet_three_quarter"])
    return namespace, manifest


# ---------------------------------------------------------------------
# The pack exists and is readable
# ---------------------------------------------------------------------


def test_the_required_outputs_are_all_on_disk(built):
    namespace, manifest = built
    for relative in ("boards/accepted_camera/sheet_front.png",
                     "boards/review_fit/sheet_front.png",
                     "boards/review_fit/sheet_three_quarter.png",
                     "champion_pick/contact_sheet.png",
                     "champion_pick/PICK.md",
                     "review_manifest.json",
                     "result.json"):
        assert (namespace / relative).is_file(), relative


def test_result_json_is_written_by_the_code_that_did_the_work(built):
    """A lane's account of itself, hashed from the artifacts rather
    than typed afterwards. `result.json` is written last, so it can
    honestly say which outputs exist."""
    import json

    namespace, _ = built
    result = json.loads((namespace / "result.json").read_text(
        encoding="utf-8"))
    assert result["task_id"] == "afgen-n3-review-board"
    assert result["accepted_camera_file_written"] is False
    assert result["approves"].startswith("NOTHING")
    assert result["deliberately_not_done"]
    assert result["assumptions"]
    # This build renders only two of the four views, so the pack is
    # deliberately incomplete and result.json must say so rather than
    # claiming success.
    assert result["required_outputs_all_present"] is False
    # ...and it does not pretend to carry its own hash.
    assert result["outputs"]["result.json"]["self"] is True
    assert "sha256" not in result["outputs"]["result.json"]
    hashed = [entry for name, entry in result["outputs"].items()
              if entry["present"] and not entry.get("self")]
    assert hashed
    assert all(len(entry["sha256"]) == 64 for entry in hashed)


def test_every_candidate_has_a_stable_letter(built):
    _, manifest = built
    letters = manifest["champion_pick"]["letters"]
    assert letters
    assert len(set(letters)) == len(letters)
    assert "STABLE" in manifest["champion_pick"]["letters_are"]


def test_the_letters_come_from_the_manifest_not_from_the_run_order(
        built):
    """Gary answers with a letter, so a letter must not move when the
    set grows. They are pinned in the DATA now, and the manifest
    records that they were."""
    _, manifest = built
    declared = manifest["candidate_manifest"][
        "letters_pinned_in_the_manifest"]
    assert declared == {"A": "FIX-1", "B": "FIX-2"}
    assert manifest["letters"] == declared
    assert "PINNED IN THE CANDIDATE MANIFEST" in manifest["letters_are"]


def test_a_letter_is_never_the_only_identifier(built):
    """The N2 collision: two committed artifacts, two meanings for
    'candidate A'. A letter is now always printed beside the
    candidate's own id, in PICK.md and in the panel text."""
    namespace, manifest = built
    text = (namespace / "champion_pick" / "PICK.md").read_text(
        encoding="utf-8")
    for letter, identifier in manifest["letters"].items():
        assert f"### {letter} - {identifier} -" in text
        assert f"letter `{letter}` = candidate `{identifier}`" in text
    for bands in manifest["panel_lines"].values():
        for panels in bands.values():
            for panel in panels:
                if panel["key"] not in manifest["letters"].values():
                    continue
                letter = next(key for key, value
                              in manifest["letters"].items()
                              if value == panel["key"])
                assert f"LETTER {letter} = {panel['key']}" in \
                    panel["lines"]


def test_pick_md_names_every_letter_and_what_it_was_conditioned_on(
        built):
    namespace, manifest = built
    text = (namespace / "champion_pick" / "PICK.md").read_text(
        encoding="utf-8")
    for letter in manifest["champion_pick"]["letters"]:
        assert f"### {letter} -" in text
    assert "conditioned on:" in text
    assert "answer with a LETTER" in text


def test_pick_md_refuses_to_rank(built):
    namespace, _ = built
    text = (namespace / "champion_pick" / "PICK.md").read_text(
        encoding="utf-8")
    assert "no ranking, no score," in text
    assert "no similarity number" in text
    assert "commercial_use_cleared` is **false**" in text


# ---------------------------------------------------------------------
# What is deliberately absent
# ---------------------------------------------------------------------


FORBIDDEN_KEY = re.compile(
    r"similarity|rank|winner|recommend|verdict|_pass|pass_|score",
    re.IGNORECASE)

#: Key names that match the pattern above and are NOT a candidate
#: ranking. Listed by exact name, with the reason, rather than by a
#: quietly loosened pattern -- a scan that has been narrowed without
#: saying so is worse than no scan.
NOT_A_RANKING = {
    # The frozen normalizer's evidence for WHICH AXIS is front: a
    # measurement about a coordinate frame, not about a candidate.
    "axis_score",
}


def test_the_manifest_contains_no_ranking_or_similarity_field(built):
    _, manifest = built
    keys = walk_keys(manifest)
    offenders = [path for path, key in keys
                 if FORBIDDEN_KEY.search(key)
                 and key not in NOT_A_RANKING]
    assert offenders == []
    # Positive control: the exemption is real, so it cannot be padded
    # with names that never occur.
    present = {key for _, key in keys}
    assert NOT_A_RANKING <= present


def test_the_only_iou_is_the_renderers_self_check(built):
    """`render_agreement` compares a render against this module's OWN
    projection of the SAME mesh through the SAME camera. It is what
    makes a derived camera trustworthy, and it is not a similarity
    score against the reference."""
    _, manifest = built
    ious = {key for _, key in walk_keys(manifest) if "iou" in key}
    assert ious <= {"iou_vs_analytic"}
    assert "NOT a similarity score" in manifest["render_agreement_is"]
    assert "self-check" in manifest["render_agreement_is"]


def test_the_manifest_approves_nothing(built):
    _, manifest = built
    assert manifest["approves"].startswith("NOTHING")
    assert manifest["rights"]["commercial_use_cleared"] is False
    assert manifest["rights"]["exact_reproduction"] is False
    assert manifest["rights"]["reference_ownership"] == "OWNED_ORIGINAL"
    assert "T1 VISUAL ONLY" in manifest["scoring_tier"]
    assert manifest["beautified"] is False


def test_the_excluded_reference_was_not_an_input(built):
    _, manifest = built
    proof = manifest["reference"]
    assert proof["excluded_was_an_input"] is False
    assert proof["excluded_sha256"] not in proof["design_target_sha256"]
    assert proof["sheet"]["sha256"] in proof["design_target_sha256"]


# ---------------------------------------------------------------------
# The manifest answers "which camera, with what parameters, and did it
# fit" for every candidate in every view
# ---------------------------------------------------------------------


def test_every_column_view_and_band_has_a_framing_number(built):
    _, manifest = built
    views = ["sheet_front", "sheet_three_quarter"]
    keys = {column["key"] for column in manifest["columns"]}
    assert set(manifest["framing"]) == keys
    for key in keys:
        assert set(manifest["framing"][key]) == set(views)
        for view in views:
            bands = manifest["framing"][key][view]
            assert set(bands) == set(RB.BAND_ORDER)
            for band, report in bands.items():
                assert isinstance(report["fits_in_frame"], bool)
                assert report["camera_provenance"] == band
                assert 0.0 <= report["vertices_in_frame_fraction"] <= 1.0


def test_every_camera_is_recorded_with_its_provenance(built):
    _, manifest = built
    for view, bands in manifest["cameras"].items():
        assert set(bands) == set(RB.BAND_ORDER)
        assert bands[RB.BAND_ACCEPTED]["is_accepted_camera"] is True
        assert bands[RB.BAND_ACCEPTED]["shared_by_every_column"] is True
        assert bands[RB.BAND_COMMON]["shared_by_every_column"] is True
        assert bands[RB.BAND_COMMON]["is_accepted_camera"] is False
        per = bands[RB.BAND_PER_CANDIDATE]
        assert per["shared_by_every_column"] is False
        for record in per["per_column"].values():
            fit = record["fit"]
            assert fit["margin_frame_widths"] == RB.DEFAULT_MARGIN
            assert "bounds_right_up_forward" in fit
            assert fit["accepted_camera_digest"]


def test_the_whole_mesh_columns_fit_under_both_review_bands(built):
    """The definition of done, checked as a number rather than as an
    impression."""
    _, manifest = built
    regions = {column["key"]: column.get("fit_region")
               for column in manifest["columns"]}
    for key, views in manifest["framing"].items():
        if regions[key] != RB.FIT_WHOLE_MESH:
            continue
        for view, bands in views.items():
            for band in (RB.BAND_PER_CANDIDATE, RB.BAND_COMMON):
                assert bands[band]["fits_in_frame"] is True, (key, view)
                assert bands[band]["vertices_in_frame_fraction"] == 1.0


def test_a_full_figure_overflow_is_flagged_as_expected_with_its_reason(
        built):
    """An overflow under a review band must never be read as the defect
    this lane exists to fix. The two are different facts and they say
    so."""
    _, manifest = built
    regions = {column["key"]: column.get("fit_region")
               for column in manifest["columns"]}
    head_subset = [key for key, region in regions.items()
                   if region == RB.FIT_HEAD_SUBSET]
    assert head_subset
    for key in head_subset:
        for view, bands in manifest["framing"][key].items():
            report = bands[RB.BAND_PER_CANDIDATE]
            assert report["fits_in_frame"] is False
            assert report["overflow_expected"] is True
            assert "1.20 M" in report["overflow_reason"].upper()


def test_the_framing_number_reaches_the_panel_not_only_the_manifest(
        built):
    """Every panel on every band states what fraction of its mesh the
    frame holds, so the reader is never shown a crop without being told
    it is one."""
    _, manifest = built
    for view, bands in manifest["panel_lines"].items():
        for band, panels in bands.items():
            for panel in panels:
                if panel["key"] == "reference":
                    continue
                assert any(line.startswith("IN FRAME")
                           for line in panel["lines"]), (view, band,
                                                         panel["key"])


def test_the_procedural_panel_says_its_overflow_is_expected(built):
    """...and that the two kinds of overflow do not read alike."""
    _, manifest = built
    for bands in manifest["panel_lines"].values():
        for band in (RB.BAND_PER_CANDIDATE, RB.BAND_COMMON):
            panel = next(p for p in bands[band]
                         if p["key"] == "procedural")
            line = next(text for text in panel["lines"]
                        if text.startswith("IN FRAME"))
            assert "EXPECTED" in line
            assert "OFF THE PICTURE" not in line


def test_an_accepted_camera_overflow_is_named_as_the_defect(built):
    _, manifest = built
    reasons = [
        bands[RB.BAND_ACCEPTED].get("overflow_reason", "")
        for views in manifest["framing"].values()
        for bands in views.values()]
    assert any("THE DEFECT THIS LANE EXISTS TO SHOW" in reason
               for reason in reasons)
    for views in manifest["framing"].values():
        for bands in views.values():
            assert bands[RB.BAND_ACCEPTED]["overflow_expected"] is False


def test_the_panel_text_is_recorded_so_the_label_claim_is_checkable(
        built):
    """"Every review-fit panel carries its label" should be checkable
    without opening a picture."""
    _, manifest = built
    for view, bands in manifest["panel_lines"].items():
        for band in (RB.BAND_PER_CANDIDATE, RB.BAND_COMMON):
            for panel in bands[band]:
                if panel["key"] == "reference":
                    continue
                assert RB.REVIEW_FIT_LABEL in panel["lines"]
        for panel in bands[RB.BAND_ACCEPTED]:
            if panel["key"] == "reference":
                continue
            assert RB.REVIEW_FIT_LABEL not in panel["lines"]
            assert RB.ACCEPTED_LABEL in panel["lines"]


def test_the_borrowed_private_names_are_declared(built, module):
    """A private name used across a module boundary is a dependency and
    should be visible as one -- the frozen module says so about its
    own, and this lane borrows more of them."""
    _, manifest = built
    declared = set(manifest["borrowed_private_names"])
    assert "landmarks._draw_text" in declared
    for name in ("_panel_free", ):
        assert name not in declared
    for name in declared:
        if not name.startswith("afgen_candidate_render."):
            continue
        assert hasattr(module.AR, name.split(".", 1)[1])


def test_the_optional_inputs_are_recorded_present_or_absent(built):
    _, manifest = built
    assert isinstance(manifest["optional_inputs"], list)
    assert "never copied" in manifest["optional_inputs_policy"].lower() \
        or "Never copied" in manifest["optional_inputs_policy"]
