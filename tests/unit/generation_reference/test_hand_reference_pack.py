"""The hand reference pack, and the two ways cutting it went wrong.

Gary's instruction is the thing under test: do not submit blueprint
grids, labels or multi-hand collages as geometry. The image he APPROVED
is all three -- a titled four-panel sheet with captions, frames and a
footer -- so the approval and the generation input cannot be the same
file, and the module has to enforce that rather than remember it.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from factory.generation import handreference as HR
from factory.generation.reference import (
    ReferencePackError, erode, fill_holes, largest_component, read_png,
)
from factory.rc1.silhouette import dilate


@pytest.fixture(scope="module")
def anchor():
    return HR.open_anchor()


@pytest.fixture(scope="module")
def pack(tmp_path_factory, anchor):
    out = tmp_path_factory.mktemp("hand-pack")
    return out, HR.build_pack(out)


# ---------------------------------------------------------------------
# the approved image is not the input
# ---------------------------------------------------------------------

def test_the_approved_composite_may_not_be_submitted():
    """The rule as a call, not as a comment."""
    with pytest.raises(ReferencePackError, match="may not be submitted"):
        HR.refuse_composite_as_a_view(HR.ANCHOR_RELATIVE)


@pytest.mark.parametrize("name", sorted(HR.NOT_A_GENERATION_INPUT))
def test_every_excluded_image_is_refused_and_says_why(name):
    with pytest.raises(ReferencePackError) as raised:
        HR.refuse_composite_as_a_view(name)
    assert HR.NOT_A_GENERATION_INPUT[name] in str(raised.value)


def test_a_cut_view_is_not_refused(pack):
    out, doc = pack
    for view in doc["views_by_id"].values():
        HR.refuse_composite_as_a_view(view["path"])


def test_the_anchor_is_bound_to_the_bytes_gary_approved(anchor):
    assert anchor["sha256"] == HR.ANCHOR_SHA256


def test_a_different_anchor_is_refused_rather_than_re_pointed(tmp_path):
    """An approval is bound to the bytes it was given.

    NEGATIVE FIXTURE. The tempting repair when an image is re-exported
    is to update the constant. That silently moves an approval onto
    content Gary never saw.
    """
    fake = tmp_path / HR.ANCHOR_RELATIVE
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"not the approved sheet")
    with pytest.raises(ReferencePackError, match="has changed"):
        HR.open_anchor(tmp_path)


# ---------------------------------------------------------------------
# what the pack contains
# ---------------------------------------------------------------------

def test_four_views_one_per_panel(pack):
    out, doc = pack
    assert doc["ordered_view_ids"] == list(HR.PANEL_ORDER)
    assert len(doc["views_by_id"]) == 4
    assert doc["source"]["is_itself_a_generation_input"] is False
    for name, view in doc["views_by_id"].items():
        assert (out / view["path"]).is_file()
        assert view["caption"] == HR.PANEL_CAPTIONS[name]


def test_every_view_is_rgba_with_a_real_cut(pack):
    """A view that is all-opaque was not cut at all."""
    out, doc = pack
    for name, view in doc["views_by_id"].items():
        array = read_png(out / view["path"])
        assert array.shape[2] == 4, name
        alpha = array[:, :, 3]
        assert set(np.unique(alpha)) <= {0, 255}, name
        coverage = float((alpha == 255).mean())
        # Measured band. All four sit at 0.41-0.50; a value near 1.0
        # means the panel came through instead of the hand, which is
        # exactly the defect recorded below.
        assert 0.25 < coverage < 0.75, (name, coverage)


def test_no_view_seals_in_a_neighbouring_hand(pack):
    """`build_pack` refuses this; here it is confirmed on the output."""
    out, doc = pack
    for name, view in doc["views_by_id"].items():
        alpha = read_png(out / view["path"])[:, :, 3]
        labels, sizes = None, None
        from factory.generation.reference import label_components
        labels, sizes = label_components(alpha == 255)
        big = [s for s in sizes[1:] if s > 5_000]
        assert len(big) == 1, (name, big)


def test_the_pack_is_deterministic(tmp_path, anchor):
    """A view's own SHA-256 is only evidence if it is reproducible."""
    first = HR.build_pack(tmp_path / "a")
    second = HR.build_pack(tmp_path / "b")
    for name in HR.PANEL_ORDER:
        assert first["views_by_id"][name]["sha256"] == \
            second["views_by_id"][name]["sha256"], name


def test_the_pack_records_that_nothing_was_submitted(pack):
    out, doc = pack
    assert doc["spend"]["submitted"] is False


# ---------------------------------------------------------------------
# NEGATIVE FIXTURES -- both of these produced a wrong pack first
# ---------------------------------------------------------------------

def test_too_small_an_opening_returns_the_whole_panel(anchor):
    """NEGATIVE FIXTURE. `FRAME_RADIUS` is measured, not chosen.

    The panel frame is about 6 px thick in the texture mask, so an
    opening at radius 2.5 -- which removes structure thinner than 5 px
    -- LEFT it. In the two panels where the forearm exits the panel the
    hand touches the frame, the component became hand-plus-frame, and
    the subject came back as the entire panel: caption, border and all.

    This asserts the failure still exists at the old radius, so nobody
    can lower the constant back and see green tests.
    """
    tex = HR.textured(anchor["rgb"])
    height, width = tex.shape
    window = np.zeros_like(tex)
    window[height // 2:, : width // 2] = tex[height // 2:, : width // 2]

    def subject_at(radius):
        opened = dilate(erode(window, radius), radius)
        return fill_holes(largest_component(opened))

    too_small = subject_at(2.5)
    correct = subject_at(HR.FRAME_RADIUS)
    assert HR.FRAME_RADIUS >= 3.5
    # The frame survives r=2.5 and takes the panel with it.
    assert too_small.sum() > 2.5 * correct.sum()


def test_filling_before_the_frame_is_removed_fills_the_panel(anchor):
    """NEGATIVE FIXTURE, and the reason the ORDER is not cosmetic.

    `fill_holes` fills everything a closed outline encloses. The panel
    frame IS a closed outline. So filling while the frame is still in
    the mask returns the whole panel no matter how good the rest of the
    rule is -- the first version grew an eroded seed back into the raw
    window, the seed re-touched the frame, and the fill did the rest.
    """
    tex = HR.textured(anchor["rgb"])
    height, width = tex.shape
    window = np.zeros_like(tex)
    window[height // 2:, : width // 2] = tex[height // 2:, : width // 2]

    seed = largest_component(erode(window, 2.5))
    grown_then_filled = fill_holes(
        largest_component(dilate(seed, 3.5) & window))
    opened_then_filled = fill_holes(largest_component(
        dilate(erode(window, HR.FRAME_RADIUS), HR.FRAME_RADIUS)))

    assert grown_then_filled.sum() > 2.5 * opened_then_filled.sum()


def test_the_cut_drops_the_cast_shadow_not_just_the_background(anchor):
    """The shadow is DARKER than the plate, so brightness cannot do it.

    Measured on this sheet: plate luminance 0.846, cast shadow 0.721,
    hand skin 0.516. Any brightness cut that keeps the hand keeps the
    shadow too, and a mesher reads a shadow as geometry. Local variance
    separates them by an order of magnitude -- 0.0027 plate, 0.0090
    shadow, 0.0590 skin.
    """
    rgb = anchor["rgb"]
    lum = rgb.mean(axis=2)
    tex = HR.textured(rgb)

    shadow = (slice(770, 820), slice(250, 300))
    skin = (slice(700, 760), slice(380, 460))

    assert lum[shadow].mean() < 0.80          # darker than the plate
    assert lum[shadow].mean() > lum[skin].mean()
    # ...and still excluded, because it carries no detail.
    assert tex[shadow].mean() < 0.20
    assert tex[skin].mean() > 0.80


def test_the_rule_survives_a_repaint(anchor):
    """It must not be a statement about the skin being purple.

    Rotating the colour channels changes every hue on the sheet and
    leaves luminance structure alone. A hue or chroma rule would move;
    this one must not.
    """
    rgb = anchor["rgb"]
    before = HR.textured(rgb)
    after = HR.textured(rgb[:, :, [1, 2, 0]])
    agree = float((before == after).mean())
    assert agree > 0.99, agree


# ---------------------------------------------------------------------
# THE MASKING DEFECTS, each found by looking at the actual output on a
# contrasting matte. All three were MASKING faults: every pixel in
# question was in the approved sheet the whole time.
# ---------------------------------------------------------------------

def test_no_view_admits_a_halo_of_ground(pack, anchor):
    """NEGATIVE FIXTURE. A texture rule admits the anti-aliased EDGE.

    `local_std` is LARGEST exactly at the subject's boundary, because
    that is where the image varies most. So a texture-only rule kept a
    one-to-two pixel ring of blended GROUND all the way round the hand:
    invisible on a light matte, a pale halo on a dark one. Measured
    before the repair, 3.6%-5.9% of kept pixels were brighter than
    0.78, up to 0.988 -- which is the plate itself.

    `HALO_MARGIN` is what removes it, and this holds it removed.
    """
    out, doc = pack
    lum = anchor["rgb"].mean(axis=2)
    for name, view in doc["views_by_id"].items():
        crop = view["crop"]
        alpha = read_png(out / view["path"])[:, :, 3] == 255
        window = lum[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        plate = HR.plate_luminance(anchor["rgb"], crop)
        kept = window[alpha]
        near_ground = float((kept > plate - HR.HALO_MARGIN).mean())
        assert near_ground < 0.02, (name, near_ground)

        # The boundary ring must be SUBJECT, not blended plate.
        ring = alpha & ~erode(alpha, 2.0)
        assert float(np.median(window[ring])) < plate - 0.25, name


def test_the_flat_black_cuff_survives_a_texture_rule(pack, anchor):
    """NEGATIVE FIXTURE. Detail is not the only evidence of subject.

    The cuff's black band is FLAT, so it carries almost no local
    variance, and a texture-only rule threw it away. `DARK_MARGIN`
    admits it on depth instead -- and the ground clause is what stops
    depth from readmitting the cast shadow at 0.721.
    """
    out, doc = pack
    rgb = anchor["rgb"]
    lum = rgb.mean(axis=2)
    tex = HR.textured(rgb)

    for name in ("hand_back", "hand_palm_front"):
        view = doc["views_by_id"][name]
        crop = view["crop"]
        alpha = read_png(out / view["path"])[:, :, 3] == 255
        window = lum[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        flat = ~tex[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        plate = HR.plate_luminance(rgb, crop)

        # Flat AND deep: the cuff. It must be kept.
        cuff = flat & (window < plate - HR.DARK_MARGIN)
        assert cuff.sum() > 500, (name, int(cuff.sum()))
        kept = float(alpha[cuff].mean())
        assert kept > 0.90, (name, kept)

        # Flat and NOT deep: shadow and plate. It must not be.
        ground = flat & (window > plate - HR.HALO_MARGIN)
        assert float(alpha[ground].mean()) < 0.02, name


def test_the_panels_are_split_through_the_gap_not_the_middle(anchor):
    """NEGATIVE FIXTURE, and it cost the cuff.

    The split was `height // 2, width // 2`. The panels are not
    centred: the BACK panel's cuff runs to row 529 and the naive split
    cut at 512, so seventeen rows of gold rim, black band and leaf
    glyphs fell into the NEXT quadrant's window and were dropped.
    Row-by-row against the source: dark content present at 512-529,
    kept ZERO.

    A MASKING defect, not missing anatomy -- the pixels were in the
    sheet all along, which is the distinction that decides whether to
    repair the mask or to go back to the source.
    """
    rgb = anchor["rgb"]
    row_split, col_split = HR.panel_splits(rgb)
    height, width = rgb.shape[:2]

    assert row_split != height // 2, "the naive split is the defect"
    assert row_split > 529, row_split      # past the BACK cuff
    assert row_split < 546, row_split      # before the 3q hand

    # The split lands where there is almost nothing to cut through.
    lum = rgb.mean(axis=2)
    ink = lum < (HR.plate_luminance(rgb) - HR.HALO_MARGIN)
    assert ink.sum(axis=1)[row_split] <= HR.GAP_INK_FLOOR
    assert ink.sum(axis=0)[col_split] <= HR.GAP_INK_FLOOR


def test_the_repairs_did_not_reshape_the_hand(pack, anchor):
    """Gary: clean the masking artifacts, do not reshape the hands.

    So every pixel the repairs REMOVED must be ground, and every pixel
    they ADDED must be subject that was in the sheet already. Stated as
    a property of the final mask against the SOURCE, because that is
    the only thing that can tell a repair from a reshape.
    """
    out, doc = pack
    rgb = anchor["rgb"]
    lum = rgb.mean(axis=2)
    tex = HR.textured(rgb)

    for name, view in doc["views_by_id"].items():
        crop = view["crop"]
        alpha = read_png(out / view["path"])[:, :, 3] == 255
        window = lum[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        detail = tex[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        plate = HR.plate_luminance(rgb, crop)

        # Everything kept is either detailed or deep. Nothing kept is
        # ground. `fill_holes` may close small interior gaps, so a
        # small tolerance, measured rather than assumed.
        admissible = (detail | (window < plate - HR.DARK_MARGIN)) \
            & (window < plate - HR.HALO_MARGIN)
        stray = alpha & ~admissible
        assert float(stray.sum()) / float(alpha.sum()) < 0.03, (
            name, int(stray.sum()), int(alpha.sum()))

        # Five digits' worth of subject is still there: the view is not
        # a shrunken version of itself.
        assert view["subject_pixels"] > 60_000, (name,
                                                 view["subject_pixels"])
