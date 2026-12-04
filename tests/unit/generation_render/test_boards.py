"""Board composition: N candidate columns, and the header that says
what the picture is and is not.

Wave N1 fans out to several candidates. A two-column board would force
the comparison to happen in someone's head, so the layout takes an
arbitrary number of columns and is tested at one, two and four.
"""

from __future__ import annotations

import numpy as np
import pytest

from afgen_render_support import grey


def _columns(count: int, height: int = 120, width: int = 100) -> list:
    columns = [{"title": "REFERENCE", "subtitle": "concept sheet",
                "image": grey(height, width, 40)},
               {"title": "CURRENT PROCEDURAL BEERUZ",
                "subtitle": "feline-head-2.0.0",
                "image": grey(height, width, 70)}]
    for order in range(count):
        columns.append({
            "title": f"CANDIDATE {chr(ord('A') + order)}",
            "subtitle": f"digest{order}",
            "image": grey(height, width, 100 + 10 * order)})
    return columns


# ---------------------------------------------------------------------
# The panel and the row
# ---------------------------------------------------------------------


def test_the_caption_sits_above_the_picture_not_over_it(module):
    """The reference column has to be the raw crop undisturbed; a
    caption drawn over the only clean view of the painting defeats the
    point of showing one."""
    image = grey(60, 50, 200)
    panel = module._panel(image, "TITLE", "SUBTITLE")
    assert panel.shape[1] == image.shape[1]
    assert panel.shape[0] > image.shape[0]
    assert np.array_equal(panel[-image.shape[0]:, :], image)


def test_a_greyscale_image_is_widened_to_rgb(module):
    panel = module._panel(np.full((30, 20), 128, dtype=np.uint8),
                          "T", "S")
    assert panel.shape[2] == 3


def test_an_rgba_render_is_reduced_to_rgb(module):
    image = np.zeros((30, 20, 4), dtype=np.uint8)
    image[..., :3] = 90
    panel = module._panel(image, "T", "S")
    assert panel.shape[2] == 3
    assert (panel[-30:, :] == 90).all()


def test_a_row_is_as_wide_as_its_panels_plus_the_gaps(module):
    panels = [grey(40, 30), grey(40, 50), grey(40, 20)]
    row = module._row(panels, gap=10)
    assert row.shape[1] == 30 + 50 + 20 + 10 * 2
    assert row.shape[0] == 40


def test_an_empty_row_is_refused(module):
    with pytest.raises(module.BoardError):
        module._row([])


def test_scaling_is_nearest_neighbour_only(module):
    """An interpolated pixel is an invented pixel, and this board
    exists to show what was actually rendered."""
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    image[0, 0] = (255, 0, 0)
    scaled = module._scale_to_height(image, 8)
    assert scaled.shape == (8, 8, 3)
    assert set(np.unique(scaled)) <= {0, 255}


def test_scaling_preserves_aspect(module):
    scaled = module._scale_to_height(grey(100, 200), 50)
    assert scaled.shape[:2] == (50, 100)


# ---------------------------------------------------------------------
# N columns
# ---------------------------------------------------------------------


@pytest.mark.parametrize("candidates", [1, 2, 4])
def test_a_board_composes_with_any_number_of_candidates(module,
                                                        candidates):
    columns = _columns(candidates)
    board = module.compose_board(
        "sheet_front", columns, model_id="fixture",
        weights_digest="NONE", seed=0,
        normalization_confidence="ESTIMATED", panel_height=120)
    assert board.ndim == 3 and board.shape[2] == 3
    # reference + procedural + N candidates, all present at full width
    expected = (len(columns) * 100
                + module.PAD * (len(columns) - 1))
    assert board.shape[1] == expected


def test_more_candidates_makes_a_wider_board_not_a_squashed_one(module):
    narrow = module.compose_board(
        "sheet_front", _columns(1), model_id="m", weights_digest="d",
        seed=1, normalization_confidence="ESTIMATED", panel_height=120)
    wide = module.compose_board(
        "sheet_front", _columns(4), model_id="m", weights_digest="d",
        seed=1, normalization_confidence="ESTIMATED", panel_height=120)
    assert wide.shape[1] > narrow.shape[1]
    assert wide.shape[0] == narrow.shape[0]


def test_a_board_with_no_columns_is_refused(module):
    with pytest.raises(module.BoardError):
        module.compose_board("sheet_front", [], model_id="m",
                             weights_digest="d", seed=1,
                             normalization_confidence="UNKNOWN")


def test_columns_of_different_sizes_are_brought_to_one_height(module):
    columns = _columns(1)
    columns[0]["image"] = grey(460, 425)
    columns[1]["image"] = grey(548, 512)
    board = module.compose_board(
        "sheet_front", columns, model_id="m", weights_digest="d",
        seed=1, normalization_confidence="ESTIMATED", panel_height=200)
    # every panel is 200 tall plus one caption strip, so the body is
    # one uniform band rather than a ragged one
    assert board.shape[0] > 200


# ---------------------------------------------------------------------
# The header says what the picture is NOT
# ---------------------------------------------------------------------


def test_three_quarter_always_carries_the_restriction_strip(module):
    lines = module.board_header_lines(
        "sheet_three_quarter", model_id="m", weights_digest="d",
        seed=1, normalization_confidence="MEASURED")
    text = " ".join(line for _colour, line in lines)
    assert "RESTRICTED_DIAGNOSTIC" in text
    assert "NEVER AUTHORITATIVE" in text


@pytest.mark.parametrize("view", ["sheet_front", "sheet_closeup",
                                  "sheet_profile"])
def test_the_other_views_do_not_carry_it(module, view):
    text = " ".join(line for _colour, line
                    in module.board_header_lines(
                        view, model_id="m", weights_digest="d", seed=1,
                        normalization_confidence="MEASURED"))
    assert "RESTRICTED_DIAGNOSTIC" not in text


@pytest.mark.parametrize("view", ["sheet_front", "sheet_closeup",
                                  "sheet_profile",
                                  "sheet_three_quarter"])
def test_every_board_carries_the_standing_disclaimers(module, view):
    text = " ".join(line for _colour, line
                    in module.board_header_lines(
                        view, model_id="m", weights_digest="d", seed=1,
                        normalization_confidence="UNKNOWN"))
    assert "APPROVES ANYTHING" in text
    assert "A CANDIDATE IS A CANDIDATE" in text
    assert "COMMERCIAL_USE_CLEARED = FALSE" in text
    assert "NOTHING BEAUTIFIED" in text
    assert "NO SIMILARITY SCORE" in text


@pytest.mark.parametrize("view", ["sheet_front", "sheet_three_quarter"])
def test_every_header_character_can_actually_be_drawn(module, view):
    """The frozen glyph set renders an unknown character as a literal
    "?", which turns a disclaimer into a typo. Every character that
    reaches the canvas must be drawable."""
    lines = module.board_header_lines(
        view, model_id="hy3d-2mv", weights_digest="abc123",
        seed=7, normalization_confidence="ESTIMATED",
        extra=["THE SILHOUETTE TRIANGLES ONLY, 1.20 M AND ABOVE"])
    for _colour, line in lines:
        drawn = module.drawable_text(line)
        assert set(drawn) <= module.DRAWABLE, (
            f"undrawable characters "
            f"{sorted(set(drawn) - module.DRAWABLE)} in {line!r}")


def test_a_substituted_character_is_not_silently_a_question_mark(module):
    assert module.drawable_text("a;b") == "A,B"
    assert "?" not in module.drawable_text("z >= 1.2")


def test_the_procedural_note_is_drawable(module):
    baseline_note = ("the SILHOUETTE triangles only, 1.20 m and above, "
                     "so the flat cut at the foot of the frame is the "
                     "metric's floor and not a modelling decision")
    assert set(module.drawable_text(baseline_note)) <= module.DRAWABLE


def test_the_header_carries_the_generator_pins(module):
    text = " ".join(line for _colour, line
                    in module.board_header_lines(
                        "sheet_front", model_id="hy3d-2mv",
                        weights_digest="abcdef123456", seed=1234,
                        normalization_confidence="ESTIMATED"))
    assert "hy3d-2mv" in text
    assert "abcdef123456" in text
    assert "1234" in text
    assert "ESTIMATED" in text


def test_the_restriction_strip_makes_the_board_taller(module):
    plain = module.compose_board(
        "sheet_front", _columns(1), model_id="m", weights_digest="d",
        seed=1, normalization_confidence="MEASURED", panel_height=100)
    restricted = module.compose_board(
        "sheet_three_quarter", _columns(1), model_id="m",
        weights_digest="d", seed=1,
        normalization_confidence="MEASURED", panel_height=100)
    assert restricted.shape[0] > plain.shape[0]


def test_a_view_order_covering_all_four_sheets(module):
    assert set(module.VIEW_ORDER) == {
        "sheet_front", "sheet_closeup", "sheet_profile",
        "sheet_three_quarter"}
    assert module.RESTRICTED_VIEW in module.VIEW_ORDER


# ---------------------------------------------------------------------
# The reference gate
# ---------------------------------------------------------------------


def test_the_excluded_graffiti_image_is_not_a_design_target(module):
    """The one legal door is build_package_from_manifest ->
    design_target_views, and it cannot return 9eac8bff on any code
    path. The manifest proves it by hash."""
    proof = module.reference_gate()
    assert module.EXCLUDED_REFERENCE_SHA256 not in proof[
        "design_target_sha256"]
    assert proof["excluded_was_an_input"] is False
    assert proof["sheet"]["sha256"] in proof["design_target_sha256"]


def test_the_gate_carries_both_rights_gates_separately(module):
    proof = module.reference_gate()
    rights = proof["rights"]
    assert rights["mode"] == "OWNED_ORIGINAL"
    assert rights["exact_reproduction"] is False
    assert rights["commercial_use_cleared"] is False
    assert "protected-character" in rights["originality_constraint"]
    assert module.RIGHTS["commercial_use_cleared"] is False
    assert (module.RIGHTS["neural_reconstruction_authorization"]
            != module.RIGHTS["commercial_clearance"])


def test_a_reference_crop_is_the_raw_undimmed_sheet(module):
    crop = module.reference_crop("sheet_front")
    assert crop.dtype == np.uint8
    assert crop.shape == (182, 170, 3)


def test_the_module_states_it_produces_no_similarity_number(module):
    assert "no similarity score" in module.RIGHTS[
        "originality_note"].lower()
