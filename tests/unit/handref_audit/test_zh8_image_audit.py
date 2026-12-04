"""ZH8 pixel audit for the four hand reference views.

This lane does not mutate the generator; it audits the current output.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import handreference as HR
from factory.generation.reference import label_components, read_png
from factory.rc1.silhouette import dilate


EXPECTED_DIGESTS = {
    "hand_palm_front":
        "ce8094664647d0493a57c0af82a87fe4b0a4195cbb0dc9bcea7bcd8ce00eb6e5",
    "hand_back":
        "f41c593e9fb466555bd5cece6930e74776874429d591884aaf593e55901c9457",
    "hand_three_quarter":
        "c8452712be1cc7573b15b3e30823a7fa3defe2e5aeb53cd4fdd55d27d8d3c95b",
    "hand_thumb_palm":
        "3bd0cfc0eb2aeb8fc577e15597c89d620a321d9633c1e187ec111077733a7965",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    out = tmp_path_factory.mktemp("zh8-image-audit")
    doc = HR.build_pack(out)
    anchor = HR.open_anchor()
    return out, doc, anchor


def _view_fields(anchor, view):
    crop = view["crop"]
    rgb = anchor["rgb"]
    sl = (slice(crop["y0"], crop["y1"]), slice(crop["x0"], crop["x1"]))
    lum = rgb.mean(axis=2)[sl]
    chroma = (rgb.max(axis=2) - rgb.min(axis=2))[sl]
    return lum, chroma


def _holes_ge_10(alpha: np.ndarray) -> int:
    ys, xs = np.nonzero(alpha)
    if not len(ys):
        return 0
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    inv = ~alpha[y0:y1, x0:x1]

    seen = np.zeros(inv.shape, dtype=bool)
    stack = []
    h, w = inv.shape
    for x in range(w):
        if inv[0, x]:
            stack.append((0, x))
        if inv[h - 1, x]:
            stack.append((h - 1, x))
    for y in range(h):
        if inv[y, 0]:
            stack.append((y, 0))
        if inv[y, w - 1]:
            stack.append((y, w - 1))

    while stack:
        y, x = stack.pop()
        if y < 0 or x < 0 or y >= h or x >= w or seen[y, x] or not inv[y, x]:
            continue
        seen[y, x] = True
        stack.extend(((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)))

    hole_mask = inv & ~seen
    if not hole_mask.any():
        return 0
    _labels, sizes = label_components(hole_mask)
    return int(sum(1 for s in sizes[1:] if s >= 10))


def test_view_digests_match_the_current_contract(built):
    _out, doc, _anchor = built
    got = {name: doc["views_by_id"][name]["sha256"] for name in HR.PANEL_ORDER}
    assert got == EXPECTED_DIGESTS


def test_known_coordinates_recheck_as_expected(built):
    out, doc, anchor = built
    rgb = anchor["rgb"]

    # Known shadow coordinate in hand_three_quarter must be excluded.
    shadow = doc["views_by_id"]["hand_three_quarter"]
    a_shadow = read_png(out / shadow["path"])[:, :, 3]
    assert int(a_shadow[413, 263]) == 0

    # Known previously dropped skin coordinate in PALM must now be kept.
    palm = doc["views_by_id"]["hand_palm_front"]
    a_palm = read_png(out / palm["path"])[:, :, 3]
    assert int(a_palm[158, 288]) == 255

    # Source at the fourth-defect coordinate is textured skin, not print.
    thumb = doc["views_by_id"]["hand_thumb_palm"]
    gx = thumb["crop"]["x0"] + 309
    gy = thumb["crop"]["y0"] + 429
    pixel = rgb[gy, gx]
    lum = float(pixel.mean())
    chroma = float(pixel.max() - pixel.min())
    assert 0.30 < lum < 0.70
    assert chroma > 0.12


@pytest.mark.parametrize("name", HR.PANEL_ORDER)
def test_no_printed_rule_coordinates_survive_in_alpha(built, name):
    out, doc, _anchor = built
    view = doc["views_by_id"][name]
    alpha = read_png(out / view["path"])[:, :, 3] == 255
    hits = HR.frame_coordinates(
        alpha, {"x0": 0, "x1": alpha.shape[1], "y0": 0, "y1": alpha.shape[0]}
    )
    assert hits["rows"] == []
    assert hits["cols"] == []
    assert hits["thin_rows"] == []
    assert hits["thin_cols"] == []


@pytest.mark.parametrize("name", HR.PANEL_ORDER)
def test_one_component_and_no_interior_holes(built, name):
    out, doc, _anchor = built
    view = doc["views_by_id"][name]
    alpha = read_png(out / view["path"])[:, :, 3] == 255
    _labels, sizes = label_components(alpha)
    large = [int(s) for s in sizes[1:] if s > 5000]
    assert len(large) == 1, (name, large)
    assert _holes_ge_10(alpha) == 0, name


def test_no_skin_is_stranded_at_a_thin_rule_row(built):
    out, doc, anchor = built
    rgb = anchor["rgb"]
    lum_all = rgb.mean(axis=2)
    chroma_all = rgb.max(axis=2) - rgb.min(axis=2)

    totals = {}
    max_rows = {}
    for name in HR.PANEL_ORDER:
        view = doc["views_by_id"][name]
        crop = view["crop"]
        alpha = read_png(out / view["path"])[:, :, 3] == 255
        lum = lum_all[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        chroma = chroma_all[crop["y0"]:crop["y1"], crop["x0"]:crop["x1"]]
        skin = (chroma > 0.12) & (lum > 0.30) & (lum < 0.70)
        stranded = (dilate(alpha, 2.0) & ~alpha) & skin
        totals[name] = int(stranded.sum())
        row_counts = stranded.sum(axis=1)
        row = int(np.argmax(row_counts))
        max_rows[name] = (row, int(row_counts[row]), int(crop["y0"] + row))

    # REPAIRED. This lane measured 34 stranded skin pixels on
    # `hand_thumb_palm`, ALL on one row -- global y=968, local row 429 --
    # with alpha 1 directly above them. The cause was the Lead's own
    # thin-rule removal: a one-pixel printed rule lies ON the hand's
    # last row there, and CLIPPING the panel at it took the hand's row
    # with it.
    #
    # Thin rules are SUBTRACTED now rather than clipped: on a thin-rule
    # line a pixel survives only where the neighbouring line towards
    # the subject is also subject, so every column the hand occupies is
    # kept and only the rule's run beyond the hand is removed.
    #
    # Chroma could not have separated them: the rule measures
    # 0.086-0.094 against this skin at 0.149, and CHROMA_MIN is 0.08.
    # Support, not colour, is the discriminator.
    for name in HR.PANEL_ORDER:
        assert totals[name] == 0, (name, totals[name], max_rows[name])

    thumb = doc["views_by_id"]["hand_thumb_palm"]
    alpha = read_png(out / thumb["path"])[:, :, 3]
    # The exact pixel this lane reported: global (1221, 968).
    assert int(alpha[429, 309]) == 255
    assert int(alpha[428, 309]) == 255

    # AND THE RULE DID NOT COME BACK WITH IT. The printed rule covered
    # 0.738 of the panel width; the hand's own last row covers far less.
    width = alpha.shape[1]
    assert float((alpha[429] == 255).sum()) / width < 0.40
