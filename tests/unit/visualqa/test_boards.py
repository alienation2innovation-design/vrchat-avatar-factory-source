"""Board composition: deterministic bytes, absolute paths, honest placeholders.

Every test here is portable to a checkout where `builds/` is empty,
which is every worktree. Panels whose source is absent degrade to a
labelled `SOURCE ABSENT` placeholder and the tests assert on that
label — so the suite means the same thing in a lane worktree as it does
in the main repo, instead of passing for different reasons in each.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.rc1 import pngio
from factory.visualqa import boards as B, plan as P
from factory.visualqa.contracts import Comparability, VisualQAError

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def body():
    return P.build()


@pytest.fixture
def row(body):
    return next(r for r in body["rows"]
                if r["region"] == "shoulder" and r["pose"] == "t_pose")


# ---------------------------------------------------------------------
# the font
# ---------------------------------------------------------------------

def test_every_glyph_is_five_by_seven_and_fits_in_five_bits():
    for char, rows in B.FONT_5X7.items():
        assert len(rows) == 7, char
        assert all(0 <= bits < 32 for bits in rows), char


def test_the_labels_a_board_actually_draws_are_all_in_the_font():
    """A missing glyph degrades to '?', which is legible but wrong. The
    labels the composer draws are known in advance, so check them."""
    labels = ["ORIGINAL", "REJECTED", "NEW", "AUTHORITY", "PENDING RENDER",
              "NOT AVAILABLE", "SOURCE ABSENT", "REFERENCE GAP:"]
    labels += [c.value for c in Comparability]
    for label in labels:
        assert "?" not in B._normalise(label), label


def test_draw_text_clips_instead_of_raising():
    canvas = np.zeros((20, 20, 3), dtype=np.uint8)
    B.draw_text(canvas, "A VERY LONG LABEL INDEED", 0, 0, scale=3)
    assert canvas.any()


# ---------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------

def test_compose_refuses_a_relative_output_directory(row):
    with pytest.raises(VisualQAError, match="ABSOLUTE"):
        B.compose(row, "builds/_agents/z-visual-qa/boards")


def test_a_board_is_written_with_a_manifest_beside_it(row, tmp_path):
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    png = Path(manifest["path"])
    assert png.exists() and png.suffix == ".png"
    assert (tmp_path / f"{manifest['board_id']}.json").exists()
    assert len(manifest["sha256"]) == 64
    assert manifest["bytes"] == png.stat().st_size


def test_board_bytes_are_deterministic(row, tmp_path):
    """`pngio.WRITE_COMPRESS_LEVEL` is pinned and the resampler is
    integer index arithmetic, so a recomposed board is byte-identical
    and its sha256 means something."""
    first = B.compose(row, tmp_path / "a", repo_root=REPO_ROOT)
    second = B.compose(row, tmp_path / "b", repo_root=REPO_ROOT)
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "a" / f"{first['board_id']}.png").read_bytes() == \
        (tmp_path / "b" / f"{second['board_id']}.png").read_bytes()


def test_a_board_carries_a_panel_for_every_leg(row, tmp_path):
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    assert manifest["reading_order"] == [
        "approved_master", "low_shoulder", "z3_candidates", "concept_sheet"]
    assert len(manifest["panels"]) == 4


def test_a_pending_panel_becomes_a_labelled_placeholder(row, tmp_path):
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    pending = [p for p in manifest["panels"]
               if p.get("placeholder") == "PENDING RENDER"]
    assert {p["leg_id"] for p in pending} == {"low_shoulder", "z3_candidates"}


def test_the_original_panel_is_headed_pose_confounded(row, tmp_path):
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    original = next(p for p in manifest["panels"]
                    if p["leg_id"] == "approved_master")
    assert original["comparability"] == Comparability.POSE_CONFOUNDED.value
    assert original["pose_mismatch"] is True
    assert original["pose"] == "as_authored"


def test_no_header_colour_is_green(row):
    """A green header on a board this package produces would read as
    approval, and this package approves nothing."""
    for name, (red, green, blue) in B.HEADER_COLOURS.items():
        assert not (green > red + 20 and green > blue + 20), name


def test_the_board_manifest_says_it_approves_nothing(row, tmp_path):
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    assert "Gary is the visual gate" in \
        manifest["this_board_approves_nothing"]
    assert "approved" not in manifest
    assert "verdict" not in manifest


def test_a_gap_row_records_its_gap_on_the_board(body, tmp_path):
    row = next(r for r in body["rows"]
               if r["region"] == "thumb" and r["pose"] == "elbow_90")
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    assert manifest["reference_gap"]["id"] == "thumb_trajectory"


def test_a_row_with_no_view_still_produces_a_board(body, tmp_path):
    """The axilla has no usable view at all. A missing board would read
    as a region nobody had to think about."""
    row = next(r for r in body["rows"]
               if r["region"] == "axilla" and r["pose"] == "arms_down")
    assert row["view"] is None
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    assert Path(manifest["path"]).exists()
    assert manifest["reference_gap"]["id"] == "axilla_shape"


def test_an_absent_source_is_labelled_not_silently_blank(row, tmp_path):
    """builds/ is gitignored, so a worktree legitimately cannot see the
    Z2-R frames. The panel must say so."""
    manifest = B.compose(row, tmp_path, repo_root=tmp_path / "empty-checkout")
    labels = {p.get("placeholder") for p in manifest["panels"]}
    assert "SOURCE ABSENT" in labels


# ---------------------------------------------------------------------
# the image maths, driven directly
# ---------------------------------------------------------------------

def test_alpha_is_composited_over_the_backdrop_not_discarded():
    """The Z2-R frames are film-transparent. Dropping alpha paints the
    subject onto whatever the RGB channels hold outside it, which on a
    transparent render is black on black — an apparently empty panel."""
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[..., :3] = 255
    rgba[0, 0, 3] = 255
    rgb = B._to_rgb(rgba)
    assert tuple(rgb[0, 0]) == (255, 255, 255)
    assert tuple(rgb[1, 1]) == B.BACKDROP


def test_an_exact_divisor_resample_is_reported_as_an_integer_downsample():
    image = np.zeros((2048, 2048, 3), dtype=np.uint8)
    scaled, how = B._nearest_resize(image, 1024)
    assert scaled.shape[:2] == (1024, 1024)
    assert how.startswith("integer downsample")


def test_a_non_divisor_resample_is_reported_as_nearest():
    image = np.zeros((1536, 1536, 3), dtype=np.uint8)
    scaled, how = B._nearest_resize(image, 1024)
    assert scaled.shape[:2] == (1024, 1024)
    assert how.startswith("nearest")


def test_resampling_is_index_arithmetic_and_invents_no_colours():
    """Nearest neighbour, not interpolation: every output pixel is a
    pixel that was in the input."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    scaled, _ = B._nearest_resize(image, 100)
    source = {tuple(px) for px in image.reshape(-1, 3)}
    assert {tuple(px) for px in scaled.reshape(-1, 3)} <= source


def test_a_panel_at_native_height_is_not_resampled():
    image = np.zeros((B.PANEL_HEIGHT, 40, 3), dtype=np.uint8)
    scaled, how = B._nearest_resize(image, B.PANEL_HEIGHT)
    assert how == "none"
    assert scaled is image


def test_compose_all_writes_an_index(body, tmp_path):
    index = B.compose_all(body, tmp_path, repo_root=REPO_ROOT, limit=3)
    assert index["board_count"] == 3
    assert index["plan_digest"] == body["plan_digest"]
    written = json.loads((tmp_path / "board-index.json").read_text("utf-8"))
    assert written["index_digest"] == index["index_digest"]


def test_a_composed_board_reads_back_as_a_png(row, tmp_path):
    manifest = B.compose(row, tmp_path, repo_root=REPO_ROOT)
    info = pngio.read_png_info(manifest["path"])
    assert [info["width"], info["height"]] == manifest["resolution"]
