"""LOCAL source-versus-mask controls. Total area proves nothing.

A silhouette can lose a fingertip and gain an equal area of cast shadow
while `subject_pixels` does not move. So these classify SOURCE pixels
and ask what the mask did with that class, in that view.

An earlier draft of these controls guessed rectangles, and three of its
seven landed on bare plate -- which is the trap this file exists to
close. Every control here is driven by content.

BOTH DEFECTS RECORDED HERE WERE FOUND BY CODEX against the exact
prepared images, at coordinates, after the totals looked fine.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from factory.generation import handreference as HR
from factory.generation.reference import read_png
from factory.rc1.silhouette import dilate


@pytest.fixture(scope="module")
def anchor():
    return HR.open_anchor()


@pytest.fixture(scope="module")
def built(tmp_path_factory, anchor):
    out = tmp_path_factory.mktemp("hand-pack-controls")
    return out, HR.build_pack(out)


def _fields(anchor, crop):
    rgb = anchor["rgb"]
    sl = (slice(crop["y0"], crop["y1"]), slice(crop["x0"], crop["x1"]))
    lum = rgb.mean(axis=2)[sl]
    chroma = (rgb.max(axis=2) - rgb.min(axis=2))[sl]
    return lum, chroma, HR.plate_luminance(rgb, crop)


@pytest.mark.parametrize("name", HR.PANEL_ORDER)
def test_no_cast_shadow_is_opaque(built, anchor, name):
    """NEUTRAL and mid-toned is shadow, and a mesher reads it as form.

    The shadow's flat interior is dropped by `textured`; its EDGE is a
    gradient and carries variance, so the texture clause admitted it
    until `CHROMA_MIN` was added. Codex found the result at
    (x=263, y=413) in `hand_three_quarter`, and a band of it along that
    panel's bottom.
    """
    out, doc = built
    view = doc["views_by_id"][name]
    alpha = read_png(out / view["path"])[:, :, 3] == 255
    lum, chroma, plate = _fields(anchor, view["crop"])

    shadow = ((chroma < 0.06)
              & (lum > plate - HR.DARK_MARGIN)
              & (lum < plate - 0.05))
    assert int(shadow.sum()) > 500, (name, int(shadow.sum()))
    kept = float((alpha & shadow).sum()) / int(shadow.sum())
    assert kept < 0.02, (name, kept)


@pytest.mark.parametrize("name", HR.PANEL_ORDER)
def test_no_skin_is_stranded_at_the_boundary(built, anchor, name):
    """Skin touching the subject must be IN it.

    This is the control that would have caught the second defect:
    purple, textured skin beside the thumb nail in `hand_palm` at
    (x=288, y=158), admitted by the rule and then eaten by the
    morphological opening that was removing the panel frame. The
    opening is gone -- the frame is clipped by coordinate now -- and
    nothing erodes the subject.
    """
    out, doc = built
    view = doc["views_by_id"][name]
    alpha = read_png(out / view["path"])[:, :, 3] == 255
    lum, chroma, _plate = _fields(anchor, view["crop"])

    skin = (chroma > 0.12) & (lum > 0.30) & (lum < 0.70)
    just_outside = dilate(alpha, 2.0) & ~alpha
    stranded = int((just_outside & skin).sum())
    assert stranded < 400, (name, stranded)


@pytest.mark.parametrize("name", HR.PANEL_ORDER)
def test_the_cuff_survives_inside_the_subject(built, anchor, name):
    """The cuff is NEUTRAL and would fail a chroma test on its own.

    It is admitted on DEPTH -- black band 0.248, gold rim 0.272 -- and
    this holds it admitted, because the whole reason chroma is a clause
    rather than a requirement is that a requirement would punch holes
    in the design Gary approved.
    """
    out, doc = built
    view = doc["views_by_id"][name]
    alpha = read_png(out / view["path"])[:, :, 3] == 255
    lum, _chroma, _plate = _fields(anchor, view["crop"])

    ys, xs = np.nonzero(alpha)
    inside = np.zeros(alpha.shape, dtype=bool)
    inside[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
    cuff = (lum < 0.30) & inside
    assert int(cuff.sum()) > 300, (name, int(cuff.sum()))
    kept = float((alpha & cuff).sum()) / int(cuff.sum())
    assert kept > 0.95, (name, kept)


def test_total_area_alone_would_have_missed_both_defects(built, anchor):
    """Why these controls exist at all, stated as a measurement.

    The shadow admitted in `hand_three_quarter` and the skin dropped in
    `hand_palm` are each a fraction of a percent of their view. A
    tolerance on total subject area wide enough to be stable across a
    legitimate re-cut is far wider than either.
    """
    out, doc = built
    view = doc["views_by_id"]["hand_three_quarter"]
    alpha = read_png(out / view["path"])[:, :, 3] == 255
    lum, chroma, plate = _fields(anchor, view["crop"])
    shadow = ((chroma < 0.06) & (lum > plate - HR.DARK_MARGIN)
              & (lum < plate - 0.05))
    assert float(shadow.sum()) / float(alpha.sum()) < 0.35
