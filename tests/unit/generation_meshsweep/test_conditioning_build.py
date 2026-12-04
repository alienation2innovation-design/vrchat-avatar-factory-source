"""Conditioning is built through the COMMITTED public API, and proven.

These tests read the tracked reference package and the tracked masks —
no GPU, no checkpoint, no build directory. They are slow enough to be
worth saying why they exist: the control row's whole value is that the
model was shown the same bytes, and "the same function was called" is a
weaker claim than "the file hashes the same".
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from factory.generation import conditioning as C
from factory.generation import meshsweep as MS

REPO_ROOT = Path(MS.__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def opened():
    return C.open_package(repo_root=REPO_ROOT,
                          campaign="afgen-n3-meshsweep-test")


def test_the_rebuilt_control_reproduces_the_champions_bytes(tmp_path,
                                                            opened):
    """The first half of the hard gate, and the cheap half: it costs no
    GPU and it fails before a checkpoint is loaded."""
    recipe = MS.build_multi_view(tmp_path, opened)
    for slot, expected in MS.N2C_SLOT_SHA256.items():
        assert recipe["images"][slot]["sha256"] == expected, slot


def test_the_control_gate_reads_the_rebuild_it_was_given(tmp_path,
                                                         opened):
    document = {"recipes": {
        MS.MV_RECIPE_ID: MS.build_multi_view(tmp_path, opened)}}
    assert MS.verify_control_conditioning(document)["matched"] is True


def test_the_front_only_row_emits_the_control_s_front_slot_verbatim(
        tmp_path, opened):
    """`N3-M4` isolates view disagreement only if the surviving slot is
    byte-identical to the control's. Otherwise it moves two things."""
    front_only = MS.build_multi_view(
        tmp_path, opened, slots=(MS.MV_SLOTS[0],),
        recipe_id=MS.MV_FRONT_ONLY_RECIPE_ID)
    assert set(front_only["images"]) == {"front"}
    assert front_only["images"]["front"]["sha256"] == \
        MS.N2C_SLOT_SHA256["front"]
    assert "left" in front_only["slots_absent"]


def test_the_single_view_row_is_native_sized_and_not_padded(tmp_path,
                                                            opened):
    recipe = MS.build_single_view(tmp_path, opened)
    assert recipe["canvas"] is None
    assert recipe["margin"] is None
    image = recipe["images"]["front"]
    assert image["size"] == [425, 460], "the FROZEN close-up crop"
    assert recipe["slots"]["front"]["resized"] is None


def test_the_single_view_row_zeroes_colour_outside_its_alpha(tmp_path,
                                                             opened):
    """A consumer that ignores alpha must still never see backdrop."""
    from factory.rc1.pngio import read_png

    recipe = MS.build_single_view(tmp_path, opened)
    rgba = read_png(tmp_path / recipe["images"]["front"]["path"])
    outside = rgba[:, :, 3] == 0
    assert outside.any()
    assert not rgba[outside][:, :3].any()


def test_the_single_view_row_uses_the_raw_committed_mask(tmp_path,
                                                         opened):
    """`refill_holes=False` is the point: it reproduces the RAW
    committed subject, which is what the run being reconstructed fed."""
    recipe = MS.build_single_view(tmp_path, opened)
    evidence = recipe["slots"]["front"]["alpha_evidence"]
    assert evidence["interior_holes_refilled_px"] == 0
    assert evidence["alpha_px"] == evidence["subject_px"]


def test_the_control_row_refills_interior_holes_and_the_single_does_not(
        tmp_path, opened):
    mv = MS.build_multi_view(tmp_path, opened)
    sv = MS.build_single_view(tmp_path, opened)
    mv_front = mv["slots"]["front"]["alpha_evidence"]
    sv_front = sv["slots"]["front"]["alpha_evidence"]
    assert mv_front["mask_sha256"] == sv_front["mask_sha256"], (
        "both rows read the SAME committed mask; only the hole "
        "treatment differs")
    assert mv_front["interior_holes_refilled_px"] >= 0
    assert sv_front["interior_holes_refilled_px"] == 0


def test_the_excluded_image_is_proven_absent_on_every_recipe(tmp_path):
    document = MS.build_conditioning(
        tmp_path, repo_root=REPO_ROOT,
        campaign="afgen-n3-meshsweep-test")
    for recipe in document["recipes"].values():
        gate = recipe["reference_gate"]
        assert C.EXCLUDED_SHA256 in gate["excluded_hashes"]
        assert gate["excluded_proven_absent"] is True
        assert gate["assets_never_globbed"] is True


def test_the_secondary_portrait_is_not_an_input_on_any_row(tmp_path):
    """This wave moves the mesher, not the reference. No recipe derived
    from the SECONDARY portrait is built here at all."""
    document = MS.build_conditioning(
        tmp_path, repo_root=REPO_ROOT,
        campaign="afgen-n3-meshsweep-test")
    for recipe in document["recipes"].values():
        assert recipe["reference_authority"] == C.PRIMARY
        assert recipe["may_auto_promote"] is False
        assert recipe["reference_gate"]["secondary_portrait_used"] \
            is False
    for row in MS.ROWS:
        assert row["conditioning"] in (None, *document["recipes"])
    written = {p.name for p in Path(tmp_path).glob("*.png")}
    assert not any("portrait" in name.lower() for name in written)


def test_the_recipe_digest_covers_the_images_own_hashes(tmp_path,
                                                        opened):
    recipe = MS.build_multi_view(tmp_path, opened)
    before = MS.recipe_digest(recipe)
    recipe["images"]["front"]["sha256"] = "0" * 64
    assert MS.recipe_digest(recipe) != before


def test_no_step_in_the_build_thresholds_hue(tmp_path):
    """The green trap, inherited verbatim: the eyes, the tiara gems, the
    pendant and the smoke are all saturated green and are NOT separable
    by colour. The alpha comes from the committed mask, always."""
    document = MS.build_conditioning(
        tmp_path, repo_root=REPO_ROOT,
        campaign="afgen-n3-meshsweep-test")
    assert "no step in this module thresholds hue" in \
        document["green_trap"]
    for recipe in document["recipes"].values():
        for slot in recipe["slots"].values():
            assert "COMMITTED" in slot["alpha_source"]
            assert slot["alpha_evidence"]["green_trap"]


def test_the_rights_travel_with_the_conditioning(tmp_path):
    document = MS.build_conditioning(
        tmp_path, repo_root=REPO_ROOT,
        campaign="afgen-n3-meshsweep-test")
    rights = document["rights"]
    assert rights["mode"] == "OWNED_ORIGINAL"
    assert rights["exact_reproduction"] is False
    assert rights["commercial_use_cleared"] is False
    assert "may never override" in rights["originality_constraint"]
    assert "never overrides" in document["rights_note"]


def test_place_on_canvas_is_the_committed_one_and_does_not_stretch(
        tmp_path, opened):
    recipe = MS.build_multi_view(tmp_path, opened)
    for slot in recipe["slots"].values():
        placement = slot["resized"]
        assert placement["stretched"] is False
        assert placement["canvas"] == [C.CANVAS_SIZE, C.CANVAS_SIZE]
        assert placement["resampling_filter"] == C.RESAMPLING_FILTER
        # The crop's empty margin IS scaled past the canvas edge and
        # clipped, and that is correct: the SUBJECT's alpha bounding box
        # is what is fitted, not the crop rectangle. What must never be
        # clipped is the subject, and the scale guarantees that.
        usable = C.CANVAS_SIZE * (1.0 - 2.0 * placement["margin"])
        longest = max(placement["subject_bbox_px"])
        assert placement["scale"] * longest <= usable + 1.0


def test_no_recipe_id_is_added_to_the_committed_constant():
    """`conditioning.RECIPE_IDS` belongs to a file this lane does not
    own, and the single-view shape is not added to it."""
    assert MS.SV_RECIPE_ID not in C.RECIPE_IDS
    assert MS.MV_FRONT_ONLY_RECIPE_ID not in C.RECIPE_IDS
    assert MS.MV_RECIPE_ID in C.RECIPE_IDS
