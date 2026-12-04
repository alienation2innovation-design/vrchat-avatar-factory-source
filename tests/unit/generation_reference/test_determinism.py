"""Two runs, identical bytes — and the local morphology agrees with the
frozen layer it stands in for."""

from __future__ import annotations

import numpy as np
import pytest

from factory.generation import reference as R
from factory.rc1.contracts import file_digest
from factory.rc1.pngio import read_png, write_png
from factory.rc1.silhouette import largest_component as frozen_largest
from factory.rc1g.silhouettes import fill_holes as frozen_fill_holes


def test_reference_pack_json_is_byte_identical_across_runs(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    R.build_pack(first)
    R.build_pack(second)
    a = (first / "reference_pack.json").read_bytes()
    b = (second / "reference_pack.json").read_bytes()
    assert a == b
    assert b"\r\n" not in a, "the pack is written LF-only"


def test_every_emitted_png_is_byte_identical_across_runs(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    R.build_pack(first)
    R.build_pack(second)
    names = sorted(path.name for path in first.glob("*.png"))
    assert names, "the pack must emit view PNGs"
    assert names == sorted(path.name for path in second.glob("*.png"))
    for name in names:
        assert file_digest(first / name) == file_digest(second / name), \
            name


def test_the_pack_emits_both_a_raw_and_an_rgba_for_every_view(pack_dir,
                                                              pack):
    for view in pack["views"]:
        assert (pack_dir / f"{view['view']}.png").exists()
        assert (pack_dir / f"{view['view']}_rgba.png").exists()
    assert len(list(pack_dir.glob("*.png"))) == 2 * len(pack["views"])


def test_content_digest_covers_the_pack(pack, pack_dir):
    from factory.rc1.contracts import digest

    recomputed = digest({key: value for key, value in pack.items()
                         if key != "content_digest"})
    assert recomputed == pack["content_digest"]


def test_no_absolute_path_leaks_into_the_pack(pack_dir, repo_root):
    """An absolute path would bake in whichever worktree built the
    pack, so the same inputs would digest differently in the main
    repo. The pack's hashes are evidence; evidence must not depend on
    where it was produced."""
    text = (pack_dir / "reference_pack.json").read_text(encoding="utf-8")
    assert str(repo_root) not in text
    assert repo_root.as_posix() not in text
    assert str(pack_dir) not in text
    assert "worktrees" not in text
    assert "reference_root" in text


def test_no_timestamp_leaks_into_the_pack(pack_dir):
    """A clock in the record would make byte identity impossible."""
    import re

    text = (pack_dir / "reference_pack.json").read_text(encoding="utf-8")
    assert not re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", text)
    assert not re.search(r'"\d{9,}(\.\d+)?"', text)
    assert not re.search(r'"(built_at|generated_at|created_at|'
                         r'ingested_at|now)"', text)


# ---------------------------------------------------------------------
# The local morphology is a faster equivalent, not a different one
# ---------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_local_largest_component_matches_the_frozen_one(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((60, 80)) > 0.45
    assert np.array_equal(R.largest_component(mask),
                          frozen_largest(mask))


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_local_fill_holes_matches_the_frozen_one(seed):
    rng = np.random.default_rng(seed)
    mask = rng.random((60, 80)) > 0.35
    assert np.array_equal(R.fill_holes(mask), frozen_fill_holes(mask))


def test_label_components_is_raster_order_deterministic():
    mask = np.zeros((5, 9), dtype=bool)
    mask[1, 1:3] = True          # first in raster order
    mask[1, 5:8] = True          # second, and larger
    mask[3, 1:2] = True
    labels, sizes = R.label_components(mask)
    assert labels[1, 1] == 1
    assert labels[1, 5] == 2
    assert labels[3, 1] == 3
    assert sizes.tolist() == [0, 2, 3, 1]
    assert np.array_equal(R.label_components(mask)[0], labels)


def test_label_components_unions_across_rows():
    mask = np.zeros((3, 5), dtype=bool)
    mask[0, 0] = True
    mask[0, 4] = True
    mask[1, :] = True
    labels, sizes = R.label_components(mask)
    assert len(sizes) == 2
    assert int(sizes[1]) == 7


def test_label_components_handles_an_empty_mask():
    labels, sizes = R.label_components(np.zeros((4, 4), dtype=bool))
    assert not labels.any()
    assert sizes.sum() == 0
    assert not R.largest_component(np.zeros((4, 4), dtype=bool)).any()


def test_padded_closing_does_not_grow_a_mask_at_the_array_edge():
    """The bug this exists to prevent: a search window's own boundary
    deciding where a figure starts."""
    mask = np.zeros((10, 10), dtype=bool)
    mask[3:, :] = True
    assert R.closing(mask, 3.0).all(), (
        "the unpadded closing DOES grow at the edge — the dilation is "
        "clipped there and the erosion has no background to eat back "
        "into; that is exactly why the padded one exists")
    assert np.array_equal(R.padded_closing(mask, 3.0), mask)


def test_padded_closing_still_seals_a_real_channel():
    """Padding must not cost the closing its actual job."""
    mask = np.zeros((24, 24), dtype=bool)
    mask[6:18, 4:10] = True
    mask[6:18, 14:20] = True
    assert not R.padded_closing(mask, 1.0)[12, 12], (
        "a 4 px channel survives a 1 px closing")
    assert R.padded_closing(mask, 3.0)[12, 12], (
        "and is sealed by a 3 px one")


def test_local_std_is_zero_on_a_flat_field_and_positive_on_texture():
    flat = np.full((30, 30), 0.07)
    assert float(R.local_std(flat, 2).max()) == pytest.approx(0.0,
                                                              abs=1e-12)
    textured = flat.copy()
    textured[::2, ::2] = 0.20
    assert float(R.local_std(textured, 2).min()) > 0.0


def test_local_std_matches_a_direct_computation():
    rng = np.random.default_rng(7)
    field = rng.random((17, 23))
    fast = R.local_std(field, 2)
    padded = np.pad(field, 2, mode="edge")
    for y in (0, 5, 16):
        for x in (0, 11, 22):
            block = padded[y:y + 5, x:x + 5]
            assert fast[y, x] == pytest.approx(float(block.std()),
                                               abs=1e-12)


# ---------------------------------------------------------------------
# RGBA output
# ---------------------------------------------------------------------


def test_write_rgba_png_round_trips(tmp_path):
    rng = np.random.default_rng(3)
    colour = rng.integers(0, 256, (9, 11, 3), dtype=np.uint8)
    alpha = rng.random((9, 11)) > 0.5
    path = R.write_rgba_png(tmp_path / "x.png", colour, alpha)
    back = read_png(path)
    assert back.shape == (9, 11, 4)
    assert np.array_equal(back[:, :, :3], colour)
    assert np.array_equal(back[:, :, 3] > 127, alpha)


def test_write_rgba_png_is_byte_deterministic(tmp_path):
    rng = np.random.default_rng(4)
    colour = rng.integers(0, 256, (12, 7, 3), dtype=np.uint8)
    alpha = rng.random((12, 7)) > 0.5
    a = R.write_rgba_png(tmp_path / "a.png", colour, alpha)
    b = R.write_rgba_png(tmp_path / "b.png", colour, alpha)
    assert a.read_bytes() == b.read_bytes()


def test_write_rgba_png_refuses_a_mismatched_alpha(tmp_path):
    colour = np.zeros((4, 4, 3), dtype=np.uint8)
    with pytest.raises(R.ReferencePackError):
        R.write_rgba_png(tmp_path / "x.png", colour,
                         np.zeros((5, 5), dtype=bool))
    with pytest.raises(R.ReferencePackError):
        R.write_rgba_png(tmp_path / "y.png", np.zeros((4, 4)),
                         np.zeros((4, 4), dtype=bool))


def test_the_frozen_writer_still_cannot_do_rgba(tmp_path):
    """Why `write_rgba_png` exists at all, asserted rather than
    remembered. `factory/rc1/` is forbidden to this lane."""
    from factory.rc1.pngio import PngError

    with pytest.raises(PngError):
        write_png(tmp_path / "x.png",
                  np.zeros((4, 4, 4), dtype=np.uint8))
