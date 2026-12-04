"""The panel, the ID card, and the labels that must be IN the picture.

"Labelled" is checked in PIXELS, not in the caller's list of strings. A
panel that carried the right label in JSON and drew none of it would
pass a string test and fail a reader, and a reader is the point.
"""

from __future__ import annotations

import numpy as np
import pytest

from afgen_review_board_support import RB, grey, label_probe


BANDS = (RB.BAND_PER_CANDIDATE, RB.BAND_COMMON, RB.BAND_ACCEPTED)
REVIEW_BANDS = (RB.BAND_PER_CANDIDATE, RB.BAND_COMMON)


# ---------------------------------------------------------------------
# The label, in the pixels
# ---------------------------------------------------------------------


#: The width of a real board panel: the accepted grid is 128 columns
#: wide and every render is `grid * REVIEW_ZOOM`. Asserting the label
#: at 512 px would be asserting it at a width no board is ever drawn
#: at, and the label is 41 characters -- long enough that the
#: difference decides whether it wraps.
BOARD_PANEL_WIDTH = 128 * RB.REVIEW_ZOOM


@pytest.mark.parametrize("band", REVIEW_BANDS)
def test_every_review_fit_panel_carries_its_label_in_the_pixels(
        fixture_column, accepted, band):
    record = RB.review_fit_camera(accepted["sheet_front"],
                                  fixture_column["verts"])
    lines = RB.wrap_card_lines(
        RB.id_card_lines(fixture_column, band=band,
                         camera_record=record),
        BOARD_PANEL_WIDTH, letter=True)
    texts = [text for _, text in lines]
    assert RB.REVIEW_FIT_LABEL in texts

    panel = RB.card_panel(grey(120, BOARD_PANEL_WIDTH), lines,
                          letter="A", border=RB._AMBER)
    index = texts.index(RB.REVIEW_FIT_LABEL)
    mask, probe = label_probe(panel, RB.REVIEW_FIT_LABEL, RB._AMBER,
                              index=index, letter=True)
    assert mask.sum() > 0
    assert np.array_equal(panel[mask], probe[mask])


def test_the_review_fit_label_fits_a_real_panel_on_one_line():
    """The label is the one thing on a review-fit panel that must not
    be read as two half-sentences. At a real board width it is a single
    unbroken line, and this is the test that notices if it stops
    being one."""
    wrapped = RB.wrap_card_lines([(RB._AMBER, RB.REVIEW_FIT_LABEL)],
                                 BOARD_PANEL_WIDTH, letter=True)
    assert [text for _, text in wrapped] == [RB.REVIEW_FIT_LABEL]


def test_the_label_says_metric_because_that_is_the_confusion():
    """"Not an accepted camera" invites "accepted by whom". The word
    that matters is METRIC: this camera is not the frame anything is
    measured in, and a number read off it is not a measurement."""
    assert "METRIC" in RB.REVIEW_FIT_LABEL
    assert "NOT AN ACCEPTED METRIC CAMERA" in RB.REVIEW_FIT_LABEL


@pytest.mark.parametrize("width", [220, 300, 512, BOARD_PANEL_WIDTH])
def test_the_label_is_never_truncated_at_any_panel_width(width):
    """Narrower panels wrap it; none of them drops a word. A label that
    silently lost its second half would be worse than no label."""
    wrapped = RB.wrap_card_lines([(RB._AMBER, RB.REVIEW_FIT_LABEL)],
                                 width, letter=True)
    assert " ".join(text for _, text in wrapped).split() == \
        RB.REVIEW_FIT_LABEL.split()


def test_the_accepted_panel_says_in_the_picture_how_much_is_cropped():
    """The number was always in the manifest. It belongs in the PANEL:
    a board that shows a cropped head while keeping the crop fraction
    in a JSON file has reproduced the defect with better bookkeeping."""
    report = {"vertices_in_frame_fraction": 0.87999,
              "fits_in_frame": False, "overflow_expected": False}
    colour, text = RB.framing_card_line(report, RB.BAND_ACCEPTED)
    assert colour == RB._AMBER
    assert "0.8800" in text
    assert "12.0%" in text
    assert "OFF THE PICTURE" in text


def test_a_contained_panel_says_so_plainly():
    report = {"vertices_in_frame_fraction": 1.0, "fits_in_frame": True}
    colour, text = RB.framing_card_line(report, RB.BAND_COMMON)
    assert colour == RB._DIM
    assert "1.0000" in text and "WHOLE MESH" in text


def test_an_expected_overflow_is_not_dressed_as_a_defect():
    """A full-figure column leaving a head-sized panel is expected and
    carries its reason. It must not read like the accepted camera
    shearing a candidate's ears off."""
    report = {"vertices_in_frame_fraction": 0.31,
              "fits_in_frame": False, "overflow_expected": True}
    _, text = RB.framing_card_line(report, RB.BAND_PER_CANDIDATE)
    assert "EXPECTED" in text
    assert "OFF THE PICTURE" not in text


def test_an_unmeasurable_framing_prints_unknown_and_no_number():
    """Absence of evidence is not success, and it is certainly not
    100% in frame."""
    _, text = RB.framing_card_line({}, RB.BAND_ACCEPTED)
    assert text == "IN FRAME UNKNOWN"


def test_the_framing_line_is_drawable(frozen):
    for report, band in (
            ({"vertices_in_frame_fraction": 0.88,
              "fits_in_frame": False}, RB.BAND_ACCEPTED),
            ({"vertices_in_frame_fraction": 1.0,
              "fits_in_frame": True}, RB.BAND_COMMON),
            ({"vertices_in_frame_fraction": 0.31, "fits_in_frame": False,
              "overflow_expected": True}, RB.BAND_PER_CANDIDATE),
            ({}, RB.BAND_ACCEPTED)):
        _, text = RB.framing_card_line(report, band)
        assert set(text.upper()) <= frozen.DRAWABLE, text


def test_the_per_candidate_band_says_sizes_are_not_comparable(
        fixture_column):
    texts = [text for _, text in RB.id_card_lines(
        fixture_column, band=RB.BAND_PER_CANDIDATE)]
    assert RB.PER_CANDIDATE_LABEL in texts
    assert "NOT COMPARABLE" in RB.PER_CANDIDATE_LABEL


def test_the_common_band_says_sizes_are_comparable(fixture_column):
    texts = [text for _, text in RB.id_card_lines(
        fixture_column, band=RB.BAND_COMMON)]
    assert RB.COMMON_LABEL in texts


def test_the_accepted_panel_never_claims_to_be_review_fit(
        fixture_column):
    texts = [text for _, text in RB.id_card_lines(
        fixture_column, band=RB.BAND_ACCEPTED)]
    assert RB.ACCEPTED_LABEL in texts
    assert RB.REVIEW_FIT_LABEL not in texts


def test_an_unknown_band_has_no_labels_and_is_refused():
    with pytest.raises(RB.ReviewBoardRefused):
        RB.panel_camera_labels("SOMETHING_ELSE")


# ---------------------------------------------------------------------
# The ID card carries the facts the brief asks for
# ---------------------------------------------------------------------


def test_the_id_card_carries_every_named_fact():
    column = {
        "key": "candidate_x", "letter": "C", "title": "CANDIDATE X",
        "conditioning_id": "recipe-run-01", "recipe_id": "R2-HIRES-MV",
        "mesh_sha8": "DEADBEEF",
        "inspection": {"vertices": 123, "faces": 456,
                       "component_count": 7, "boundary_edges": 89},
        "generator": {"seed": 20260829, "params_digest8": "AB407C84"},
        "conditioned_on": "FRONT 425X460",
        "reference_authority": "PRIMARY",
    }
    # Upper case, because that is what reaches the pixels: the frozen
    # glyph set draws upper case only and `drawable_text` folds the
    # card on the way in.
    text = " ".join(t for _, t in RB.id_card_lines(
        column, band=RB.BAND_COMMON)).upper()
    for fact in ("RECIPE-RUN-01", "R2-HIRES-MV", "20260829",
                 "AB407C84", "DEADBEEF", "123", "456", "7", "89",
                 "425X460"):
        assert fact in text


def test_an_absent_fact_prints_unknown_and_is_never_invented():
    """Absence of evidence is not success. UNKNOWN, with no value."""
    column = {"key": "c", "title": "C", "inspection": {},
              "generator": {}}
    text = " ".join(t for _, t in RB.id_card_lines(
        column, band=RB.BAND_COMMON))
    assert text.count("UNKNOWN") >= 4


def test_a_disagreement_with_the_generation_record_is_shown_not_hidden():
    """`inspect_mesh` counts vertex-connected components; the runtime
    lane's record counts face-adjacent ones. A board that printed only
    the first would hide the loose parts lane C is measuring."""
    column = {
        "key": "c", "title": "C",
        "inspection": {"vertices": 1, "faces": 1, "component_count": 1,
                       "boundary_edges": 0, "is_watertight": True},
        "generator": {},
        "recorded_at_generation": {
            "components": 11, "is_watertight": False,
            "disagrees_with_measurement_here": True},
    }
    text = " ".join(t for _, t in RB.id_card_lines(
        column, band=RB.BAND_COMMON))
    assert "VERTEX-CONNECTED" in text
    assert "FACE-ADJACENCY" in text
    assert "11" in text


# ---------------------------------------------------------------------
# SECONDARY_REFERENCE_EXPERIMENT must be impossible to miss
# ---------------------------------------------------------------------


def test_a_secondary_conditioned_column_is_flagged_in_words():
    column = {"key": "f", "title": "F", "inspection": {},
              "generator": {},
              "reference_authority": RB.SECONDARY_LABEL}
    lines = RB.id_card_lines(column, band=RB.BAND_COMMON)
    texts = [text for _, text in lines]
    assert RB.SECONDARY_BANNER in texts
    assert lines[1][0] == RB._FLAG
    assert any("PRIMARY TURNAROUND" in text for text in texts)


def test_a_secondary_conditioned_column_is_flagged_in_pixels():
    plain = RB.card_panel(grey(60, 400), [(RB._INK, "X")],
                          flagged=False)
    flagged = RB.card_panel(grey(60, 400), [(RB._INK, "X")],
                            flagged=True)
    flag = np.asarray(RB._FLAG, dtype=np.uint8)
    assert not np.any(np.all(plain == flag, axis=2))
    assert np.any(np.all(flagged == flag, axis=2))


def test_a_primary_conditioned_column_is_not_flagged():
    column = {"key": "p", "title": "P", "inspection": {},
              "generator": {}, "reference_authority": "PRIMARY"}
    texts = [text for _, text in RB.id_card_lines(
        column, band=RB.BAND_COMMON)]
    assert RB.SECONDARY_BANNER not in texts


# ---------------------------------------------------------------------
# The palette, and the reason there is no green in it
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["_BG", "_INK", "_DIM", "_AMBER",
                                  "_RULE", "_ACCEPTED_INK", "_FLAG"])
def test_no_colour_on_this_board_is_green(name):
    """The reference's eyes, tiara gems, pendant and smoke are all
    saturated green. A green marker over a green eye is unreadable
    exactly where a reader needs to look."""
    red, green, blue = getattr(RB, name)
    assert not (green > red and green > blue)


def test_the_flag_colour_is_used_for_nothing_else(module):
    """A colour that means one thing has to mean only that thing."""
    source = open(module.__file__, encoding="utf-8").read()
    assert source.count("_FLAG = ") == 1
    assert "_FLAG" in source


# ---------------------------------------------------------------------
# Layout: a card that does not fit is wrapped, never truncated
# ---------------------------------------------------------------------


def test_a_long_card_line_is_wrapped_and_nothing_is_lost():
    text = ("ON FRONT 425X460 COVER 0.224 / LEFT 170X182 COVER 0.2333 "
            "/ BACK ABSENT / RIGHT ABSENT")
    wrapped = RB.wrap_card_lines([(RB._DIM, text)], 400, letter=True)
    assert len(wrapped) > 1
    assert " ".join(t for _, t in wrapped).split() == text.split()


def test_a_single_word_longer_than_the_line_is_split_not_dropped():
    word = "A" * 400
    wrapped = RB.wrap_card_lines([(RB._DIM, word)], 300, letter=False)
    assert "".join(t for _, t in wrapped) == word


def test_the_card_keeps_its_colour_through_wrapping():
    wrapped = RB.wrap_card_lines(
        [(RB._FLAG, "X" * 200)], 300, letter=False)
    assert {colour for colour, _ in wrapped} == {RB._FLAG}


def test_panels_in_a_band_start_their_pictures_at_the_same_row():
    """Pictures that begin at different heights read as a size
    difference, and on the common band a size difference is supposed to
    mean something."""
    short = RB.card_panel(grey(100, 300), [(RB._INK, "A")],
                          min_lines=9)
    tall = RB.card_panel(grey(100, 300),
                         [(RB._INK, f"L{n}") for n in range(9)],
                         min_lines=9)
    assert short.shape == tall.shape


def test_a_wide_set_wraps_into_further_blocks():
    """Reference + procedural + six candidates in one row is roughly
    5,600 px: technically a board, practically unreadable."""
    panels = [grey(200, 700) for _ in range(8)]
    assert len(RB.wrap_blocks(panels, max_width=4000)) > 1
    assert len(RB.wrap_blocks(panels[:4], max_width=4000)) == 1
    for block in RB.wrap_blocks(panels, max_width=4000):
        assert block.shape[1] <= 4000


def test_an_empty_block_is_refused():
    with pytest.raises(RB.ReviewBoardRefused):
        RB.wrap_blocks([])
    with pytest.raises(RB.ReviewBoardRefused):
        RB.compose_sheet("T", [])


# ---------------------------------------------------------------------
# The standing disclaimers are unconditional
# ---------------------------------------------------------------------


def test_the_header_always_refuses_to_approve_anything():
    texts = " ".join(t for _, t in RB.header_lines("ANY BOARD"))
    assert "NOTHING HERE APPROVES ANYTHING" in texts
    assert "COMMERCIAL_USE_CLEARED = FALSE" in texts
    assert "NO RANKING, NO SCORE, NO RECOMMENDATION" in texts
    assert "GARY IS THE VISUAL GATE" in texts
    assert "POSE_CAMERAS.JSON IS UNCHANGED" in texts


def test_the_restricted_view_says_so():
    texts = [t for _, t in RB.header_lines("B",
                                           view=RB.RESTRICTED_VIEW)]
    assert any("RESTRICTED_DIAGNOSTIC" in text for text in texts)
    plain = [t for _, t in RB.header_lines("B", view="sheet_front")]
    assert not any("RESTRICTED_DIAGNOSTIC" in text for text in plain)


def test_every_header_line_is_drawable(frozen):
    """A character the frozen glyph set cannot draw renders as a
    literal '?', which turns a disclaimer into a typo."""
    for view in list(RB.VIEW_ORDER) + [None]:
        for _, text in RB.header_lines("AFGEN REVIEW BOARD",
                                       view=view):
            assert frozen.drawable_text(text) == text.upper()
            assert set(text.upper()) <= frozen.DRAWABLE


def test_every_standing_label_is_drawable(frozen):
    for label in (RB.REVIEW_FIT_LABEL, RB.PER_CANDIDATE_LABEL,
                  RB.COMMON_LABEL, RB.ACCEPTED_LABEL,
                  RB.SECONDARY_BANNER):
        assert set(label.upper()) <= frozen.DRAWABLE
        assert frozen.drawable_text(label) == label.upper()
