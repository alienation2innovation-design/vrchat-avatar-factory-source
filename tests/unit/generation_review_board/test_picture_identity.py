"""A PNG file hash is NOT picture identity.

THE MEASURED FACT BEHIND THIS FILE
    At N2 integration the Lead found that candidates N2-C and N2-D are
    **byte-identical GLBs** whose board PNGs carry **different
    `sha256`** and **decode to identical pixels**. PNG encoding is not
    canonical here, so a file hash answers "are these the same bytes"
    and never "are these the same picture".

    That matters because the two questions get confused in exactly the
    situation where the answer decides something: "did this board
    change", "are these two candidates rendering the same", "is this
    the same panel Gary looked at last week".

WHAT IS TESTED, AND HOW IT IS CONSTRUCTED
    The trap is reproduced from a real file rather than asserted in
    prose. A `tEXt` chunk is ancillary -- every decoder skips it -- so
    inserting one produces a file whose bytes and whose sha256 both
    differ while the decoded picture is unchanged. If a comparison in
    this module can be fooled by that, it is comparing the wrong thing.

    Nothing here is a similarity score. Two pictures being the same
    picture is an identity question, not a quality one.
"""

from __future__ import annotations

import numpy as np
import pytest

import afgen_review_board_support as support
from afgen_review_board_support import RB


@pytest.fixture
def twins(tmp_path):
    """Two files, different bytes, one picture."""
    from factory.rc1 import pngio

    rng = np.random.default_rng(20260829)
    image = rng.integers(0, 256, size=(24, 31, 3), dtype=np.uint8)
    first = pngio.write_png(tmp_path / "first.png", image)
    second = support.append_png_text_chunk(first, tmp_path / "second.png")
    return first, second


def test_the_construction_really_does_change_the_file(twins):
    """Positive control. If the two files hashed the same, every test
    below would pass for the wrong reason."""
    first, second = twins
    assert first.read_bytes() != second.read_bytes()
    assert support.sha256(first) != support.sha256(second)


def test_the_construction_really_does_not_change_the_picture(twins):
    from factory.rc1 import pngio

    first, second = twins
    assert np.array_equal(pngio.read_png(first), pngio.read_png(second))


def test_the_pixel_digest_sees_one_picture_where_the_file_hash_sees_two(
        twins):
    first, second = twins
    assert RB.png_pixel_digest(first) == RB.png_pixel_digest(second)
    assert support.sha256(first) != support.sha256(second)


def test_image_identity_decides_on_pixels_and_says_so(twins):
    first, second = twins
    verdict = RB.image_identity(first, second)
    assert verdict["file_sha256_equal"] is False
    assert verdict["pixels_equal"] is True
    assert verdict["same_picture"] is True
    assert verdict["same_picture_decided_by"] == "the DECODED pixels"
    assert "not canonical" in verdict["why_not_the_file_hash"]


def test_a_genuinely_different_picture_is_not_called_the_same(tmp_path):
    """The negative control: the decoded comparison is not simply
    returning True."""
    from factory.rc1 import pngio

    a = pngio.write_png(tmp_path / "a.png",
                        np.zeros((8, 8, 3), dtype=np.uint8))
    b = pngio.write_png(tmp_path / "b.png",
                        np.full((8, 8, 3), 255, dtype=np.uint8))
    verdict = RB.image_identity(a, b)
    assert verdict["pixels_equal"] is False
    assert verdict["same_picture"] is False


def test_the_file_hash_is_kept_for_provenance_not_discarded(twins):
    """Recording the file hash is right -- it says which bytes were on
    disk. Using it as identity is the error, not recording it."""
    first, second = twins
    verdict = RB.image_identity(first, second)
    assert verdict["file_sha256"][str(first)] == support.sha256(first)
    assert verdict["file_sha256"][str(second)] == support.sha256(second)


# ---------------------------------------------------------------------
# The digest itself
# ---------------------------------------------------------------------


def test_the_pixel_digest_covers_shape_and_dtype_not_only_bytes():
    """Two arrays with the same bytes and different shapes are not the
    same picture, and a digest over raw bytes alone would say they
    were."""
    flat = np.arange(12, dtype=np.uint8)
    assert RB.pixel_digest(flat.reshape(3, 4)) != \
        RB.pixel_digest(flat.reshape(4, 3))


def test_the_pixel_digest_is_stable_across_memory_layout():
    """A non-contiguous view of the same picture is the same picture."""
    image = np.arange(60, dtype=np.uint8).reshape(5, 12)
    assert RB.pixel_digest(image) == \
        RB.pixel_digest(image[::1, :][:, :])
    assert RB.pixel_digest(image) == RB.pixel_digest(image.copy())


# ---------------------------------------------------------------------
# The grouping the manifest reports
# ---------------------------------------------------------------------


def test_the_grouping_counts_pairs_the_file_hash_would_have_missed():
    entries = [
        {"name": "c/one", "file_sha256": "aa", "pixel_digest": "P"},
        {"name": "d/one", "file_sha256": "bb", "pixel_digest": "P"},
        {"name": "e/one", "file_sha256": "cc", "pixel_digest": "Q"},
    ]
    report = RB.pixel_identity_groups(entries)
    assert report["groups"] == {"P": ["c/one", "d/one"]}
    assert report["identical_picture_group_count"] == 1
    assert report["pairs_with_equal_pixels_and_unequal_file_hashes"] \
        == 1
    assert report["identity_decided_by"] == "the DECODED pixels, always"


def test_files_that_agree_on_both_are_grouped_but_not_counted_as_a_trap():
    entries = [
        {"name": "a", "file_sha256": "zz", "pixel_digest": "P"},
        {"name": "b", "file_sha256": "zz", "pixel_digest": "P"},
    ]
    report = RB.pixel_identity_groups(entries)
    assert report["groups"] == {"P": ["a", "b"]}
    assert report["pairs_with_equal_pixels_and_unequal_file_hashes"] \
        == 0


def test_distinct_pictures_produce_no_group():
    entries = [
        {"name": "a", "file_sha256": "aa", "pixel_digest": "P"},
        {"name": "b", "file_sha256": "bb", "pixel_digest": "Q"},
    ]
    report = RB.pixel_identity_groups(entries)
    assert report["groups"] == {}
    assert report["identical_picture_group_count"] == 0


# ---------------------------------------------------------------------
# ...and the policy is carried in the manifest, not only in this file
# ---------------------------------------------------------------------


def test_the_manifest_states_that_identity_is_never_the_file_hash(
        tmp_path):
    manifest = RB.run(tmp_path / "ns", render=False,
                      views=["sheet_front"])
    policy = manifest["picture_identity_policy"]
    assert "NOT canonical" in policy
    assert "is ever made from a file hash" in policy


@pytest.mark.blender
def test_every_render_carries_both_digests_and_names_which_is_identity(
        tmp_path):
    """On real renders, not on a constructed pair: both digests are
    recorded and the manifest says which one is the identity."""
    manifest = RB.run(tmp_path / "ns", render=True,
                      views=["sheet_front"])
    shots = [shot for shots in manifest["render_meta"]["renders"].values()
             for shot in shots.values()]
    assert shots
    for shot in shots:
        assert len(shot["file_sha256"]) == 64
        assert len(shot["pixel_digest"]) == 64
        assert shot["identity_is"].startswith("pixel_digest")
    assert "identity_decided_by" in manifest["pixel_identity"]
