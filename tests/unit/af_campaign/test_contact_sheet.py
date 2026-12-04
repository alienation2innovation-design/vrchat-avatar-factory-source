"""The picture Gary looks at before a credit is spent.

Its job is to make a wrong set of images, a wrong order or a bad cut
VISIBLE. So these tests check that the sheet actually says what it
claims — the labels are drawn where the layout says, the panels are the
crops at 1:1, and transparency shows through — rather than checking
only that a PNG appeared.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from factory.generation import campaign_refs as REFS
from factory.rc1.pngio import read_png

PAPER = np.asarray(REFS._PAPER, dtype=np.uint8)


@pytest.fixture
def resolved(campaign, pack_dir, pack):
    return REFS.resolve_references(campaign, pack_dir, pack=pack)


def render_line(text: str, width: int, scale: int) -> np.ndarray:
    """The same glyphs, drawn alone, so a test can look for them."""
    strip = np.empty((5 * scale + 2, width, 3), dtype=np.uint8)
    strip[...] = PAPER
    REFS._text(strip, 0, 0, text, scale=scale, colour=REFS._INK)
    return strip[:, :, 0] != PAPER[0]


def test_the_sheet_is_written_and_described(resolved, tmp_path):
    record = REFS.write_contact_sheet(resolved, tmp_path / "sheet.png")
    assert (tmp_path / "sheet.png").is_file()
    assert record["sha256"] == REFS.file_digest(tmp_path / "sheet.png")
    assert record["bytes"] > 100_000
    assert record["approves"] == "NOTHING."
    assert "no resampling" in record["renderer"]


def test_the_sheet_is_deterministic(resolved, tmp_path):
    """Two runs, byte for byte. A sheet whose hash moves cannot be
    quoted as evidence in a record."""
    first = REFS.write_contact_sheet(resolved, tmp_path / "a.png")
    second = REFS.write_contact_sheet(resolved, tmp_path / "b.png")
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png"
                                                 ).read_bytes()


def test_the_panels_are_the_crops_at_native_scale(resolved):
    """Not "about the right size" - the exact pixels, in place. This is
    what proves nothing was resized, padded or letterboxed."""
    sheet = REFS.contact_sheet_image(resolved)
    layout = REFS.contact_sheet_layout(resolved)
    for view, spec in zip(resolved.views, layout["panels"]):
        expected = REFS._composite_native(view.path)
        block = sheet[spec["y"]:spec["y"] + spec["height"],
                      spec["x"]:spec["x"] + spec["width"]]
        assert block.shape == expected.shape
        assert np.array_equal(block, expected), view.view_id


def test_transparency_shows_as_a_checkerboard(resolved):
    """A bad cut has to be VISIBLE, not merely reported in a field."""
    sheet = REFS.contact_sheet_image(resolved)
    layout = REFS.contact_sheet_layout(resolved)
    spec = layout["panels"][0]
    raw = read_png(resolved.views[0].path)
    alpha = raw[:, :, 3]
    block = sheet[spec["y"]:spec["y"] + spec["height"],
                  spec["x"]:spec["x"] + spec["width"]]
    transparent = alpha == 0
    assert transparent.any()
    seen = {tuple(int(c) for c in v)
            for v in np.unique(block[transparent].reshape(-1, 3), axis=0)}
    assert seen == {REFS._CHECK_A, REFS._CHECK_B}


def test_every_label_the_layout_promises_is_actually_drawn(resolved):
    """Exact: each label line is rendered independently with the same
    font and found at the coordinate the layout names."""
    sheet = REFS.contact_sheet_image(resolved)
    layout = REFS.contact_sheet_layout(resolved)
    scale = layout["text_scale"]
    for spec in layout["panels"]:
        y = spec["label_y"]
        for line in spec["lines"]:
            expected = render_line(line, spec["width"], scale)
            block = sheet[y:y + expected.shape[0],
                          spec["label_x"]:spec["label_x"]
                          + expected.shape[1]]
            drawn = ~np.all(block == PAPER, axis=2)
            assert np.array_equal(drawn, expected), (spec["view_id"], line)
            y += layout["line_advance"]


def test_each_panel_is_labelled_with_index_id_size_and_digest(resolved):
    layout = REFS.contact_sheet_layout(resolved)
    for view, spec in zip(resolved.views, layout["panels"]):
        joined = " ".join(spec["lines"])
        assert f"[{view.index}]" in joined
        assert view.view_id.upper() in joined
        assert f"{view.width} X {view.height}" in joined
        assert view.sha256[:8].upper() in joined
        assert "ALPHA CUT TRUE" in joined


def test_the_caption_carries_the_pack_content_digest(resolved):
    layout = REFS.contact_sheet_layout(resolved)
    caption = " ".join(layout["caption"]["lines"])
    assert resolved.pack_content_digest.upper() in caption
    assert resolved.reference_digest().upper() in caption
    assert resolved.sheet_sha256.upper() in caption
    assert "APPROVES NOTHING" in caption


def test_the_caption_is_drawn(resolved):
    sheet = REFS.contact_sheet_image(resolved)
    layout = REFS.contact_sheet_layout(resolved)
    y = layout["caption"]["y"]
    x = layout["caption"]["x"]
    for line in layout["caption"]["lines"]:
        expected = render_line(line, layout["size"][0] - 2 * x,
                               layout["text_scale"])
        block = sheet[y:y + expected.shape[0], x:x + expected.shape[1]]
        drawn = ~np.all(block == PAPER, axis=2)
        assert drawn.sum() > 0
        assert np.array_equal(drawn, expected), line
        y += layout["line_advance"]


def test_the_sheet_changes_when_the_pack_digest_changes(campaign, pack_dir,
                                                        broken_pack, pack,
                                                        tmp_path):
    """Proof the caption digest reaches a pixel rather than a comment."""
    base = REFS.write_contact_sheet(
        REFS.resolve_references(campaign, pack_dir, pack=pack),
        tmp_path / "base.png")
    broken_pack["content_digest"] = "d" * 64
    moved = REFS.write_contact_sheet(
        REFS.resolve_references(campaign, pack_dir, pack=broken_pack),
        tmp_path / "moved.png")
    assert base["sha256"] != moved["sha256"]


def test_send_order_is_the_order_on_the_sheet(campaign, pack_dir, pack):
    swapped = copy.deepcopy(campaign)
    swapped["reference"]["ordered_view_ids"] = [
        "figure_front", "figure_back", "figure_three_quarter",
        "figure_profile"]
    layout = REFS.contact_sheet_layout(
        REFS.resolve_references(swapped, pack_dir, pack=pack))
    assert [p["view_id"] for p in layout["panels"]] == \
        swapped["reference"]["ordered_view_ids"]
    xs = [p["x"] for p in layout["panels"]]
    assert xs == sorted(xs)


def test_a_bad_cut_is_framed_in_amber(campaign, pack_dir, broken_pack):
    """A false alpha_cut changes the frame colour, so the failure is a
    thing you can see across the room rather than a field in a JSON."""
    campaign["reference"]["require_alpha_cut"] = False
    for entry in broken_pack["views"]:
        if entry["view"] == "figure_profile":
            entry["alpha_cut"] = False
    resolved = REFS.resolve_references(campaign, pack_dir, pack=broken_pack)
    sheet = REFS.contact_sheet_image(resolved)
    layout = REFS.contact_sheet_layout(resolved)
    spec = layout["panels"][1]
    frame = sheet[spec["y"] - 1, spec["x"] - 1]
    assert tuple(int(c) for c in frame) == REFS._AMBER
    good = layout["panels"][0]
    assert tuple(int(c) for c in sheet[good["y"] - 1, good["x"] - 1]) == \
        REFS._DIM
    assert "ALPHA CUT FALSE" in " ".join(spec["lines"])


def test_the_registration_rules_are_drawn_in_the_gutters(resolved):
    """The rules are what a human reads to see that four crops start
    and end on the same row."""
    sheet = REFS.contact_sheet_image(resolved)
    layout = REFS.contact_sheet_layout(resolved)
    first, second = layout["panels"][0], layout["panels"][1]
    gutter_x = first["x"] + first["width"] + 4
    for row in layout["rule_rows"]:
        assert tuple(int(c) for c in sheet[row, gutter_x]) == REFS._RULE
    assert layout["rule_rows"][1] - layout["rule_rows"][0] == \
        max(v.height for v in resolved.views) + 4
    assert second["y"] == first["y"]


def test_the_font_is_inherited_and_extended_not_reinvented():
    from factory.generation import conditioning

    table = REFS._glyphs()
    assert set(conditioning._GLYPHS).issubset(set(table))
    for char in ("_", "#"):
        assert char in table
        assert char not in conditioning._GLYPHS
    assert REFS.INHERITED_FONT.startswith("factory.generation.conditioning")


def test_an_empty_view_list_cannot_produce_a_sheet(resolved):
    empty = REFS.ResolvedReferences(
        campaign_id="x", pack_dir=resolved.pack_dir,
        pack_content_digest="0" * 64, sheet_sha256="1" * 64, variant="rgba",
        views=(), registration={"per_family": {}}, caps=REFS.DEFAULT_CAPS,
        excluded_proof={"checked_digests": []}, pinned=False)
    with pytest.raises(REFS.CampaignError):
        REFS.contact_sheet_image(empty)
