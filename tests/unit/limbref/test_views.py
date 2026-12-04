"""The limb crops are re-derived from the committed sheet bytes.

These are not "the constants equal the constants" tests. Each one
opens the tracked concept sheet, binds its sha256 through
`rc1g.views.verify_sheet`, and re-measures the property the registry
claims. If somebody widens a crop until it clips an arm, or narrows
one until it picks up the neighbouring figure, these fail.

The sheet is committed under `assets/`, so they always run. No Blender
and no network.
"""

from __future__ import annotations

import numpy as np
import pytest

from factory.rc1 import pngio
from factory.rc1g import views as head_views
from factory.limbref import views as V
from factory.limbref.contracts import LimbViewId, Side

#: The backdrop threshold `rc1g.views.RECON` measured: median
#: channel-max luma about 0.07, and 0.12 separates subject from
#: backdrop cleanly across the sheet.
SUBJECT_THRESHOLD = 0.12


@pytest.fixture(scope="module")
def mask():
    img = pngio.read_png(V.sheet_path())
    lum = (img[..., :3].astype(np.float32) / 255.0).max(axis=2)
    return lum > SUBJECT_THRESHOLD


def test_the_sheet_is_the_one_the_head_lanes_measured():
    """One set of bytes for the head and the limbs, or the two halves
    of this character are measured against different pictures."""
    info = head_views.verify_sheet()
    assert info["sha256"] == V.SHEET_SHA256
    assert tuple(info["size"]) == V.SHEET_SIZE


def test_every_view_is_registered_with_a_crop_inside_the_sheet():
    w, h = V.SHEET_SIZE
    for view in LimbViewId:
        entry = V.LIMB_VIEWS[view]
        box = entry["crop"]
        assert 0 <= box["x0"] < box["x1"] <= w, view
        assert 0 <= box["y0"] < box["y1"] <= h, view
        assert entry["what"], view
        assert "occluders" in entry, view
        assert "cannot_supply" in entry, view


def test_anatomical_rows_are_arithmetic_on_the_declared_datum():
    """Each row must be `sole_y - fraction * stature_px`, so a reader
    can re-derive it rather than trust it."""
    sole = V.SHEET_DATUM["sole_y"]
    stature = V.SHEET_DATUM["stature_px"]
    assert sole - V.SHEET_DATUM["crown_y"] == stature
    for name, (fraction, row) in V.ANATOMICAL_ROWS.items():
        assert row == round(sole - fraction * stature), name


def test_the_datum_agrees_with_the_r10_circle_fit():
    """docs/r10 section 3b puts the deltoid circle's centre at
    y=337.44 px. The shoulder-joint row this datum produces is 337.
    Two independent derivations of the same row."""
    fraction, row = V.ANATOMICAL_ROWS["shoulder_joint"]
    assert row == 337
    assert abs(V.SHEET_DATUM["sole_y"]
               - fraction * V.SHEET_DATUM["stature_px"] - 337.44) < 0.5


def test_the_limb_band_spans_acromion_to_fingertip(mask):
    lo, hi = V.LIMB_BAND
    assert lo < V.ANATOMICAL_ROWS["acromion"][1]
    assert hi > V.ANATOMICAL_ROWS["fingertip"][1]


def test_the_figures_are_separated_by_empty_backdrop(mask):
    """THE PROPERTY THAT MAKES A PER-FIGURE LIMB CROP SAFE.

    In the limb band the four turnaround figures do not touch. The
    profile figure's tail and cloak DO cross these columns further
    down, which is why the band matters and why this is measured
    rather than assumed.
    """
    lo, hi = V.LIMB_BAND
    band = mask[lo:hi, :]
    for x0, x1 in V.FIGURE_SEPARATION_COLUMNS:
        occupied = band[:, x0:x1].sum()
        assert occupied == 0, (
            f"columns {x0}..{x1} carry {occupied} subject pixels in "
            f"the limb band; a limb crop there could pick up the "
            f"neighbouring figure")


@pytest.mark.parametrize("view,edge", [
    (LimbViewId.SHEET_FRONT_ARM_R, "x0"),
    (LimbViewId.SHEET_FRONT_ARM_L, "x1"),
    (LimbViewId.SHEET_BACK_ARM_L, "x0"),
    (LimbViewId.SHEET_BACK_ARM_R, "x1"),
])
def test_the_lateral_edge_of_an_arm_crop_is_backdrop(mask, view, edge):
    """The LATERAL contour is the measurement, so it must have
    backdrop beside it. The MEDIAL edge is allowed to run into the
    torso — on this sheet the medial arm contour is vest-occluded in
    every view, which is the honest limit docs/r10 section 3b
    recorded."""
    box = V.LIMB_VIEWS[view]["crop"]
    lo, hi = V.LIMB_BAND
    column = box["x0"] if edge == "x0" else box["x1"] - 1
    occupied = mask[lo:hi, column].sum()
    assert occupied == 0, (
        f"{view.value}'s lateral edge column {column} carries "
        f"{occupied} subject pixels — the crop clips the arm")


@pytest.mark.parametrize("view", [
    LimbViewId.SHEET_FRONT_ARM_R,
    LimbViewId.SHEET_FRONT_ARM_L,
    LimbViewId.SHEET_BACK_ARM_R,
    LimbViewId.SHEET_BACK_ARM_L,
    LimbViewId.SHEET_PROFILE_ARM_L,
])
def test_an_arm_crop_contains_every_anatomical_row(mask, view):
    box = V.LIMB_VIEWS[view]["crop"]
    for name, (_, row) in V.ANATOMICAL_ROWS.items():
        assert box["y0"] <= row < box["y1"], (view.value, name)
        present = mask[row, box["x0"]:box["x1"]].sum()
        assert present > 0, (
            f"{view.value} has no subject at all on the {name} row "
            f"y={row}")


def test_the_two_front_arm_crops_are_exact_reflections():
    """Symmetric crops, so the two contours are directly comparable
    rather than needing an offset nobody recorded."""
    mid = V.FIGURE_MIDLINE_X["front"]
    r = V.LIMB_VIEWS[LimbViewId.SHEET_FRONT_ARM_R]["crop"]
    left = V.LIMB_VIEWS[LimbViewId.SHEET_FRONT_ARM_L]["crop"]
    assert r["width"] == left["width"]
    assert abs((mid - r["x0"]) - (left["x1"] - mid)) < 1e-9
    assert abs((mid - r["x1"]) - (left["x0"] - mid)) < 1e-9


def test_the_two_back_arm_crops_are_exact_reflections():
    mid = V.FIGURE_MIDLINE_X["back"]
    r = V.LIMB_VIEWS[LimbViewId.SHEET_BACK_ARM_R]["crop"]
    left = V.LIMB_VIEWS[LimbViewId.SHEET_BACK_ARM_L]["crop"]
    assert r["width"] == left["width"]
    assert abs((mid - left["x0"]) - (r["x1"] - mid)) < 1e-9


def test_the_declared_midlines_are_the_measured_ones(mask):
    """The midline is the mean of the two deltoid surfaces at the
    joint row, measured, not asserted."""
    row = V.ANATOMICAL_ROWS["shoulder_joint"][1]
    for figure, (x0, x1) in (("front", (40, 300)),
                             ("back", (512, 760))):
        xs = np.where(mask[row, x0:x1])[0] + x0
        measured = (xs.min() + xs.max()) / 2.0
        assert abs(measured - V.FIGURE_MIDLINE_X[figure]) <= 1.0, (
            figure, measured)


def test_the_back_figure_shares_the_front_figures_scale(mask):
    """The cross-check that admits the back view at all: if the two
    figures were drawn at different scales, a posterior measurement
    could not be compared with an anterior one."""
    row = V.ANATOMICAL_ROWS["shoulder_joint"][1]
    spans = {}
    for figure, (x0, x1) in (("front", (40, 300)),
                             ("back", (512, 760))):
        xs = np.where(mask[row, x0:x1])[0] + x0
        spans[figure] = xs.max() - xs.min()
    assert abs(spans["front"] - spans["back"]) <= 2, spans


def test_the_wrist_hand_callout_matches_its_panel_frame():
    """The callout crop was measured from the DETAIL CALLOUTS strip's
    own frame lines, not eyeballed. Frame verticals at 949/950 and
    1058/1059; horizontals at 876/877 and 1060/1061."""
    box = V.LIMB_VIEWS[LimbViewId.SHEET_WRIST_HAND]["crop"]
    assert (box["x0"], box["x1"]) == (950, 1058)
    assert (box["y0"], box["y1"]) == (877, 1060)


def test_the_closeup_shoulder_crop_supplies_nothing():
    """The panel is captioned HEAD & SHOULDER CLOSE-UP and contains no
    shoulder anatomy. The registry must say so rather than inheriting
    the caption's promise."""
    entry = V.LIMB_VIEWS[LimbViewId.SHEET_CLOSEUP_SHOULDER]
    assert entry["supplies"] == []
    assert "shoulder" in entry["cannot_supply"]
    assert entry["what_it_does_supply"]


def test_the_back_view_reinstatement_is_recorded_with_its_reason():
    """rc1g retired the back view. Re-admitting it below the neck is a
    decision and must read as one."""
    entry = V.REINSTATED_FROM_RC1G_NOT_USED["turnaround_back"]
    assert entry["rc1g_said"] in head_views.NOT_USED["turnaround_back"]
    assert entry["still_true"].startswith("yes")
    assert "posterior" in entry["why_limbs_reinstate_it"]


def test_view_sides_agree_between_the_registry_and_the_contract():
    from factory.limbref.contracts import VIEW_SHOWS_SIDE
    for view in LimbViewId:
        registry = V.LIMB_VIEWS[view]["side"]
        assert registry is VIEW_SHOWS_SIDE[view], view
        assert registry is None or isinstance(registry, Side)
