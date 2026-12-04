"""Four failures, four regression tests, each a replay of the real one.

None of these is hypothetical. Every fixture below is the actual value
that produced a false statement about Lord Z's ear, asserted to no longer
produce one.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.qa import overlayproof as O


# --- 1: `remove` cannot enter or overwrite the freeze branch -------------

def test_remove_and_overlay_read_the_frozen_mask_and_never_decide_one():
    """THE REAL FAILURE. A `remove` run re-entered the freeze branch with
    chosen_patches = {}, selected zero polygons, painted an empty red
    set, and wrote plain grey over ear-left-selected.png. Those files
    went into evidence."""
    assert O.branch_for("remove") == "frozen-mask"
    assert O.branch_for("overlay") == "frozen-mask"
    assert O.may_write_a_selection("remove") is False
    assert O.may_write_a_selection("overlay") is False


def test_only_freeze_decides_a_selection():
    assert O.branch_for("freeze") == "freeze"
    assert O.may_write_a_selection("freeze") is True
    assert O.may_write_a_selection("explore") is False


def test_an_unknown_mode_is_refused_rather_than_defaulted():
    with pytest.raises(O.OverlayError):
        O.branch_for("selected")


def test_the_blender_stage_uses_this_mapping_and_not_its_own():
    """A second copy of the rule is a copy that drifts."""
    import inspect

    from blender_scripts.authoring.lord_z import ear_mask

    source = inspect.getsource(ear_mask)
    assert "overlayproof" in source
    assert "branch_for" in source or "may_write_a_selection" in source


# --- 2: an overlay output refuses an overwrite ---------------------------

def test_an_existing_evidence_path_is_refused(tmp_path):
    path = tmp_path / "ear-left-outer-overlay.png"
    path.write_bytes(b"an earlier run")
    with pytest.raises(O.OverlayError, match="written once"):
        O.refuse_if_exists(path)


def test_a_fresh_evidence_path_is_allowed(tmp_path):
    assert O.refuse_if_exists(tmp_path / "new.png").name == "new.png"


def test_an_evidence_filename_carries_its_operation():
    """`ear-left-selected.png` said nothing about which run wrote it."""
    name = O.evidence_name("ear", side="left", facing="outer",
                           role="overlay", operation_id="op-20260918T1614")
    assert "op-20260918T1614" in name
    assert name != O.evidence_name("ear", side="left", facing="outer",
                                   role="overlay", operation_id="op-other")


# --- 3: the control occludes exactly as the overlay does -----------------

def test_the_control_differs_from_the_overlay_in_base_colour_alone():
    """THE REAL FAILURE. The control rendered the mask faces ALONE
    against empty space -- 1,175 red pixels -- and was compared with 128
    in an overlay where the ear blade stands in front of the mask. Two
    different quantities, and a 0.89 drift refusal about the control."""
    assert O.settings_differ_only_in_base("overlay", "control") == \
        ["base_colour"]


def test_the_control_keeps_the_whole_occluding_head():
    assert O.settings_for("control")["subject_objects"] == \
        O.settings_for("overlay")["subject_objects"]
    assert "occluding" in O.settings_for("control")["subject_objects"]


def test_the_unoccluded_role_is_marked_as_a_different_measurement():
    """`alone` is kept -- it is how the occluded share is stated -- but it
    is not the comparison, and it must not look like one."""
    assert "no occluder" in O.settings_for("alone")["subject_objects"]
    assert "subject_objects" in O.settings_differ_only_in_base(
        "overlay", "alone")


@pytest.mark.parametrize("field", ["engine", "light", "color_type",
                                   "show_shadows", "show_cavity",
                                   "world_color", "mask_colour"])
def test_every_other_render_setting_is_shared(field):
    assert O.settings_for("overlay")[field] == O.settings_for("control")[field]


def test_lighting_cannot_dim_the_red():
    settings = O.settings_for("overlay")
    assert settings["light"] == "FLAT"
    assert settings["show_shadows"] is False
    assert settings["show_cavity"] is False


# --- 4: red detection is calibrated from the saved PNG -------------------

#: The ACTUAL colour measured in the saved overlay: sRGB (250, 101, 93).
RENDERED_RED = (250 / 255, 101 / 255, 93 / 255, 1.0)
#: What the material was authored as, in LINEAR.
AUTHORED_RED = (0.96, 0.13, 0.11, 1.0)
GREY = (0.808, 0.808, 0.831, 1.0)
BACKGROUND = (0.247, 0.247, 0.271, 1.0)


def test_the_rendered_red_is_detected():
    """THE REAL FAILURE. A threshold of g <= 0.35, written against the
    AUTHORED linear colour, counted 128 pixels out of 57,302 present."""
    assert bool(O.classify_red([RENDERED_RED])[0])


def test_the_old_absolute_threshold_would_have_missed_it():
    """The falsifier. Without this the test above passes against any
    permissive rule."""
    r, g, b, _a = RENDERED_RED
    assert not (r >= 0.55 and g <= 0.35 and b <= 0.35), (
        "the rendered red must FAIL the old test, or this regression is "
        "not reproducing the bug")


def test_the_authored_linear_red_is_also_detected():
    """Dominance survives the transfer function in both directions."""
    assert bool(O.classify_red([AUTHORED_RED])[0])


def test_grey_scaffold_and_dark_background_are_not_red():
    assert not O.classify_red([GREY])[0]
    assert not O.classify_red([BACKGROUND])[0]


def test_a_desaturated_pink_is_not_counted_as_the_mask():
    assert not O.classify_red([(0.60, 0.52, 0.51, 1.0)])[0]


def test_the_report_carries_a_real_measured_pixel():
    """How a later reader checks the threshold against what was RENDERED
    rather than against what someone meant to render."""
    pixels = [GREY, RENDERED_RED, BACKGROUND, RENDERED_RED]
    report = O.red_report(pixels, width=2, height=2, path="x.png")
    assert report["red_pixels"] == 2
    assert report["a_measured_red_pixel"] == [
        round(RENDERED_RED[0], 4), round(RENDERED_RED[1], 4),
        round(RENDERED_RED[2], 4)]
    assert report["calibrated_from"].startswith("the saved PNG")


def test_an_image_with_no_red_reports_none_rather_than_a_number():
    report = O.red_report([GREY, BACKGROUND], width=1, height=2)
    assert report["red_pixels"] == 0
    assert report["a_measured_red_pixel"] is None


# --- the coverage verdicts ----------------------------------------------

def test_zero_red_is_refused_with_the_filename_sentence():
    problems = O.coverage_refusals("left", "outer", {"red_pixels": 0},
                                   {"red_pixels": 900})
    assert any("is not evidence" in p for p in problems)


def test_the_real_numbers_pass():
    assert O.coverage_refusals("left", "outer", {"red_pixels": 57304},
                               {"red_pixels": 57638}) == []


def test_the_numbers_from_the_broken_control_are_refused():
    """128 against 1,175 -- what the un-occluded control produced."""
    assert O.coverage_refusals("left", "outer", {"red_pixels": 128},
                               {"red_pixels": 1175})


def test_a_mask_mostly_invisible_across_both_views_is_refused():
    assert O.union_refusals("right", 278, 1612)
    assert O.union_refusals("left", 72133, 77752) == []
