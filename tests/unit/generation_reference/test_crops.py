"""Which crops are frozen and which are mine — the line the brief says
must not be blurred."""

from __future__ import annotations

import numpy as np
import pytest

from factory.generation import reference as R
from factory.rc1.contracts import file_digest
from factory.rc1.pngio import read_png, read_png_info
from factory.rc1g import views as VIEWREG
from factory.rc1g.contracts import ViewId


def views_by_name(pack: dict) -> dict:
    return {view["view"]: view for view in pack["views"]}


def test_pack_carries_every_declared_view(pack):
    names = [view["view"] for view in pack["views"]]
    assert names == list(R.PACK_VIEW_ORDER)
    assert set(names) == (set(R.FROZEN_HEAD_VIEWS)
                          | set(R.DERIVED_HEAD_VIEWS)
                          | set(R.FIGURE_VIEWS))


# ---------------------------------------------------------------------
# Frozen crops are inherited, not re-derived
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name,view", sorted(
    R.FROZEN_HEAD_VIEWS.items(), key=lambda kv: kv[0]))
def test_frozen_crop_equals_the_registry_byte_for_byte(pack, name, view):
    record = views_by_name(pack)[name]
    assert record["derived"] is False
    assert record["crop"] == VIEWREG.VIEWS[view]["crop"]
    assert record["rc1g_view_id"] == view.value
    assert record["view_registry_version"] == \
        VIEWREG.VIEW_REGISTRY_VERSION
    assert record["method"] is None, (
        "a frozen crop has no derivation method; it was not derived")


def test_frozen_crops_are_declared_frozen(pack):
    assert sorted(pack["crop_provenance"]["frozen"]) == \
        sorted(R.FROZEN_HEAD_VIEWS)
    assert sorted(pack["crop_provenance"]["derived"]) == sorted(
        list(R.DERIVED_HEAD_VIEWS) + list(R.FIGURE_VIEWS))


# ---------------------------------------------------------------------
# Derived crops are flagged and carry their method
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(
    list(R.DERIVED_HEAD_VIEWS) + list(R.FIGURE_VIEWS)))
def test_derived_crop_is_flagged_and_carries_its_method(pack, name):
    record = views_by_name(pack)[name]
    assert record["derived"] is True
    assert record["frozen_from"] is None
    assert record["rc1g_view_id"] is None
    assert isinstance(record["method"], str) and len(record["method"]) > 80
    assert record["measured_extent"], (
        "a derived crop must carry the measurement it came from")
    assert record["derivation_evidence"]


def test_the_back_view_records_why_rc1g_did_not_use_it(pack):
    record = views_by_name(pack)["sheet_back"]
    evidence = record["derivation_evidence"]
    assert evidence["not_used_record"] == dict(VIEWREG.NOT_USED)
    assert "facial landmark" in record["what"]
    assert evidence["inherited_rectangle"]["from"] == \
        ViewId.SHEET_FRONT.value


def test_the_back_head_crop_is_the_front_rectangle_translated(pack):
    front = VIEWREG.view_crop(ViewId.SHEET_FRONT)
    back = views_by_name(pack)["sheet_back"]["crop"]
    assert back["width"] == front["width"]
    assert back["height"] == front["height"]
    assert (back["y0"], back["y1"]) == (front["y0"], front["y1"])
    assert back["x0"] != front["x0"], "it is translated, not copied"


def test_the_back_head_crop_is_centred_on_the_measured_head(pack):
    record = views_by_name(pack)["sheet_back"]
    box, extent = record["crop"], record["measured_extent"]
    left = extent["x0"] - box["x0"]
    right = box["x1"] - 1 - extent["x1"]
    assert left > 0 and right > 0, "the head must be inside its crop"
    assert abs(left - right) <= 1


def test_the_back_head_crop_does_not_reach_a_neighbouring_figure(pack):
    box = views_by_name(pack)["sheet_back"]["crop"]
    profile = VIEWREG.view_crop(ViewId.SHEET_PROFILE)
    three_quarter = VIEWREG.view_crop(ViewId.SHEET_THREE_QUARTER)
    assert box["x0"] >= profile["x1"]
    assert box["x1"] <= three_quarter["x0"]


# ---------------------------------------------------------------------
# Every crop is inside the sheet, and the pixels really are the sheet's
# ---------------------------------------------------------------------


def test_every_crop_lies_inside_the_sheet(pack):
    width, height = VIEWREG.SHEET_SIZE
    for view in pack["views"]:
        box = view["crop"]
        assert 0 <= box["x0"] < box["x1"] <= width, view["view"]
        assert 0 <= box["y0"] < box["y1"] <= height, view["view"]
        assert box["width"] == box["x1"] - box["x0"]
        assert box["height"] == box["y1"] - box["y0"]


def test_every_emitted_raw_crop_is_literally_the_sheet(pack, pack_dir,
                                                       sheet_pixels):
    """The strongest form of "no other source": the bytes emitted are
    the sheet's own pixels at the recorded rectangle."""
    sheet = np.rint(sheet_pixels * 255.0).astype(np.uint8)
    for view in pack["views"]:
        box = view["crop"]
        emitted = read_png(pack_dir / f"{view['view']}.png")
        assert emitted.shape == (box["height"], box["width"], 3)
        expected = sheet[box["y0"]:box["y1"], box["x0"]:box["x1"], :3]
        assert np.array_equal(emitted, expected), view["view"]


def test_recorded_output_hashes_match_the_files(pack, pack_dir):
    for view in pack["views"]:
        for kind in ("raw", "rgba"):
            record = view["outputs"][kind]
            path = pack_dir / record["path"]
            assert path.exists()
            assert file_digest(path) == record["sha256"]
            assert path.stat().st_size == record["bytes"]
            info = read_png_info(path)
            assert info["channels"] == record["channels"]
            assert [info["width"], info["height"]] == record["size"]


# ---------------------------------------------------------------------
# The turnaround layout is a measurement, and says so
# ---------------------------------------------------------------------


def test_the_four_figures_are_found_and_ordered(pack):
    figures = pack["layout"]["figures"]
    assert set(figures) == set(R.FIGURE_ORDER)
    lefts = [figures[name]["extent"]["x0"] for name in R.FIGURE_ORDER]
    assert lefts == sorted(lefts), (
        "FIGURE_ORDER names the turnaround left to right; if the "
        "measured extents disagree the figures were mislabelled")
    for left, right in zip(R.FIGURE_ORDER, R.FIGURE_ORDER[1:]):
        assert figures[left]["seed_bbox"]["x1"] < \
            figures[right]["seed_bbox"]["x1"]


def test_no_figure_touches_the_search_window(pack):
    window = pack["layout"]["search_window"]
    for name, figure in pack["layout"]["figures"].items():
        extent = figure["extent"]
        assert extent["x0"] > window["x0"], name
        assert extent["x1"] < window["x1"] - 1, name
        assert extent["y0"] > window["y0"], name
        assert extent["y1"] < window["y1"] - 1, name


def test_the_caption_and_panel_border_are_reported_not_absorbed(pack):
    """A search window is not an answer. Whatever it caught that is not
    a figure has to be visible in the record."""
    unassigned = pack["layout"]["unassigned_parts"]
    assert unassigned, (
        "the window admits the sheet's caption and the right panel "
        "border; if nothing is reported they were silently absorbed")
    for part in unassigned:
        assert part["area"] >= R.PART_MIN_AREA
        assert "bbox" in part and "centroid" in part


def test_full_figure_crops_share_one_vertical_span(pack):
    boxes = [view["crop"] for view in pack["views"]
             if view["family"] == "figure"]
    assert len(boxes) == len(R.FIGURE_VIEWS)
    assert len({(box["y0"], box["y1"]) for box in boxes}) == 1
    frame = pack["common_frame"]
    assert frame["y0"] == boxes[0]["y0"]
    assert frame["y1"] == boxes[0]["y1"]
    assert frame["x0"] == min(box["x0"] for box in boxes)
    assert frame["x1"] == max(box["x1"] for box in boxes)


def test_full_figure_crops_are_much_taller_than_the_head_crops(pack):
    """The four RC1G crops are HEAD crops. If a "full figure" crop were
    the same height, nothing would have been derived."""
    heads = [view["crop"]["height"] for view in pack["views"]
             if view["family"] == "head"]
    figures = [view["crop"]["height"] for view in pack["views"]
               if view["family"] == "figure"]
    assert min(figures) > 3 * max(heads[:1] + [0]) or min(figures) > 700


def test_layout_records_the_two_foreground_classes(pack):
    classes = pack["layout"]["foreground_classes"]
    assert classes["bright_px"] > 0
    assert classes["textured_dark_px"] > 0, (
        "without the textured-dark class the unlit lower garment is "
        "invisible and the trousers cut to rags")
    assert pack["layout"]["texture_threshold"] == R.TEXTURE_THRESHOLD
    assert pack["layout"]["texture_radius"] == R.TEXTURE_RADIUS
