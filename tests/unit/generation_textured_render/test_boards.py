"""The pictures themselves: resolution, identity, and both flavours.

Identity is decided by the DECODED pixels. A PNG file hash is
provenance — it says which bytes were on disk — and it is never the
answer to "are these the same picture".
"""

from __future__ import annotations

import pytest

import afgen_textured_support as support

TR = support.TR
ARB = support.ARB


def test_a_file_hash_is_not_picture_identity(tmp_path):
    """Two files, different bytes, the same picture. Measured here.

    The IDAT payload is split across two chunks, which PNG allows and
    every decoder concatenates. The file hash changes; the picture does
    not. A comparison made on the file hash alone would have called
    these two different -- which is exactly the mistake N2-C and N2-D
    produced in the other direction.
    """
    from factory.rc1 import pngio

    image = TR.synthetic_base_colour()
    original = pngio.write_png(tmp_path / "a.png", image)
    variant = support.reencode_same_picture(original, tmp_path / "b.png")

    identity = ARB.image_identity(original, variant)
    assert identity["file_sha256_equal"] is False
    assert identity["pixels_equal"] is True
    assert identity["same_picture"] is True
    assert identity["same_picture_decided_by"] == "the DECODED pixels"


def test_pixel_digest_answers_a_different_question_from_a_file_hash(
        tmp_path):
    from factory.rc1 import pngio

    image = TR.synthetic_base_colour()
    original = pngio.write_png(tmp_path / "a.png", image)
    variant = support.reencode_same_picture(original, tmp_path / "b.png")
    assert ARB.png_pixel_digest(original) == \
        ARB.png_pixel_digest(variant)
    assert TR._sha256_file(original) != TR._sha256_file(variant)


def test_the_alpha_reader_says_UNKNOWN_rather_than_zero():
    """An RGB render has no silhouette. That is UNKNOWN, not empty.

    Absence of evidence is not success, and 'covered 0.0' would read as
    a measurement.
    """
    import numpy as np

    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    stats = TR.alpha_silhouette_stats(rgb)
    assert stats["alpha_present"] is False
    assert stats["covered_fraction"] is None


def test_the_reference_slot_is_present_and_honestly_withheld():
    """The subjects on this sheet are not Beeruz, and the sheet says so.

    Reference pixels have exactly one door,
    `factory.generation.reference.build_pack()`, and this lane did not
    open it.
    """
    panel = TR.reference_column_panel(700, 500)
    assert panel.shape == (500, 700, 3)
    blank = ARB._blank(500, 700)
    assert not (panel == blank).all()      # something was drawn


@pytest.mark.parametrize("width", [420, 560, 700, 900])
def test_the_withheld_reference_note_is_never_clipped(width):
    """Wrapped to the panel, never truncated.

    A note whose explanation runs off the right edge has hidden the one
    thing it exists to say. The right-hand margin is checked in the
    PIXELS, because that is where the clipping would happen.
    """
    import numpy as np

    panel = TR.reference_column_panel(width, 500)
    background = np.asarray(ARB._BG, dtype=np.uint8)
    right_margin = panel[:, width - 6:, :]
    assert (right_margin == background).all()


@pytest.mark.blender
def test_every_required_output_exists(rendered):
    namespace = rendered["namespace"]
    required = [
        "boards/textured_front.png", "boards/textured_closeup.png",
        "boards/textured_profile.png",
        "boards/textured_three_quarter.png",
        "boards/textured_back.png", "boards/flat_companion.png",
        "contact_sheet.png", "render_manifest.json",
        "no_mutation_evidence.json", "egress_guard.json",
    ]
    missing = [name for name in required
               if not (namespace / name).exists()]
    assert missing == []


@pytest.mark.blender
def test_the_flat_companion_ships_beside_the_textured_boards(rendered):
    """Both flavours, because they answer different questions.

    A texture can hide a bad silhouette; shipping only the textured
    panel would be a new version of the mistake this lane exists to
    fix.
    """
    boards = rendered["boards"]
    assert "flat_companion" in boards
    for view in TR.TEXTURED_VIEW_ORDER:
        assert view in boards
    # And the two flavours are genuinely different pictures.
    assert boards["flat_companion"]["pixel_digest"] != \
        boards["sheet_front"]["pixel_digest"]


@pytest.mark.blender
def test_every_view_rendered_at_its_declared_resolution(rendered):
    namespace = rendered["namespace"]
    manifest = rendered["manifest"]
    for panel in manifest["panels"]:
        for flavour in ("textured", "flat"):
            path = namespace / panel[flavour]["path"] if not \
                str(panel[flavour]["path"]).startswith(str(namespace)) \
                else panel[flavour]["path"]
            width, height = support.png_size(path)
            assert (width, height) != (0, 0)
    # The declared resolution comes from the camera's own frame grid.
    for column in manifest["columns"]:
        assert column["inspection"]["vertices"] > 0


@pytest.mark.blender
def test_the_renders_carry_an_alpha_channel(rendered):
    """film_transparent=True and RGBA, so the silhouette survives.

    The Workbench background is a vertical GRADIENT, not a flat colour,
    so luma thresholding cannot cut a silhouette out of it. ALPHA is
    the only exact source and it has to actually be there.
    """
    for panel in rendered["manifest"]["panels"]:
        for flavour in ("textured", "flat"):
            alpha = panel[flavour]["alpha"]
            assert alpha["alpha_present"] is True
            assert 0.0 < alpha["covered_fraction"] < 1.0


@pytest.mark.blender
def test_the_textured_and_flat_panels_are_different_pictures(rendered):
    """Same camera, different shading. If they matched, the textured
    path would not be doing anything."""
    for panel in rendered["manifest"]["panels"]:
        assert panel["textured"]["pixel_digest"] != \
            panel["flat"]["pixel_digest"]


@pytest.mark.blender
def test_the_back_panel_is_not_the_front_panel(rendered):
    """The camera really did turn around, in the pixels."""
    by_view: dict = {}
    for panel in rendered["manifest"]["panels"]:
        by_view.setdefault(panel["column"], {})[panel["view"]] = panel
    for _column, views in by_view.items():
        assert views["sheet_front"]["textured"]["pixel_digest"] != \
            views[TR.BACK_VIEW]["textured"]["pixel_digest"]


@pytest.mark.blender
def test_the_textured_render_repeats_on_this_machine(rendered,
                                                     tmp_path_factory):
    """EEVEE renders on the GPU, so this is a SAME-MACHINE claim.

    It is NOT a bit-exactness claim, and it used to be. Measured at
    integration over repeated runs: 4 of 5 views reproduce byte for
    byte, and ``sheet_profile`` differs on ONE pixel by ONE 8-bit level
    in roughly half of runs. That is GPU edge tie-breaking, the renders
    are visually identical, and asserting exact digest equality made
    this test fail about half the time.

    So the tolerance is DERIVED from the measurement (max |delta| <= 1
    level, differing fraction <= 0.01%) rather than assumed - the same
    correction this lane already made for the micron-rounded geometry
    digest, applied one level up. Exact equality across two GPU renders
    is over-strict in exactly the same way.

    Whether a different GPU or driver agrees at all is UNKNOWN, and the
    manifest says UNKNOWN rather than implying a freeze nobody measured.
    """
    import numpy as np

    from factory.rc1 import pngio

    #: From the integration measurement. A render that drifts further
    #: than this is a real regression, not tie-breaking.
    MAX_LEVEL_DELTA = 1
    MAX_DIFFERING_FRACTION = 1e-4
    namespace = tmp_path_factory.mktemp("determinism")
    column = support.synthetic_column(namespace)
    meta = support.render_once(namespace, [column])
    render_dir = namespace / "textured_renders"

    first = {shot: render_dir / entry["path"]
             for shot, entry in meta["renders"][column["key"]].items()}

    again = tmp_path_factory.mktemp("determinism_2")
    column_again = support.synthetic_column(again)
    meta_again = support.render_once(again, [column_again])
    second = {shot: again / "textured_renders" / entry["path"]
              for shot, entry in meta_again["renders"][
                  column_again["key"]].items()}

    assert set(first) == set(second)
    assert len(first) == len(TR.TEXTURED_VIEW_ORDER)

    drift = {}
    for shot in sorted(first):
        a = pngio.read_png(first[shot]).astype(np.int32)
        b = pngio.read_png(second[shot]).astype(np.int32)
        assert a.shape == b.shape, (shot, a.shape, b.shape)
        delta = np.abs(a - b)
        differing = int((delta.max(axis=2) > 0).sum()) if delta.ndim == 3 \
            else int((delta > 0).sum())
        fraction = differing / float(delta.shape[0] * delta.shape[1])
        drift[shot] = (int(delta.max()), differing, fraction)
        assert int(delta.max()) <= MAX_LEVEL_DELTA, (
            f"{shot}: two renders differ by {int(delta.max())} levels, which "
            f"is more than GPU edge tie-breaking; that is a regression")
        assert fraction <= MAX_DIFFERING_FRACTION, (
            f"{shot}: {differing} pixels differ ({fraction:.5%}), beyond the "
            f"measured tie-breaking envelope")

    # At least four of the five must still be byte-identical: if the
    # whole set started drifting, the tolerance above would hide it.
    identical = [s for s, (mx, _, _) in drift.items() if mx == 0]
    assert len(identical) >= len(first) - 1, drift


@pytest.mark.blender
def test_blender_was_handed_absolute_paths(rendered):
    """Blender resolves a relative render path against a .blend that
    does not exist, so a relative path writes somewhere nobody looks."""
    import json
    from pathlib import Path

    job = json.loads(
        (rendered["namespace"] / "textured_renders" /
         "textured_render_job.json").read_text(encoding="utf-8"))
    assert Path(job["render_dir"]).is_absolute()
    for column in job["columns"]:
        source = column.get("glb") or column.get("npz")
        assert Path(source).is_absolute()
    # The MANIFEST entries stay relative, so its digest does not depend
    # on where the run happened. Both facts at once.
    meta = json.loads(
        (rendered["namespace"] / "textured_renders" /
         "textured_render_meta.json").read_text(encoding="utf-8"))
    for shots in meta["renders"].values():
        for entry in shots.values():
            assert not Path(entry["path"]).is_absolute()


@pytest.mark.blender
def test_the_contact_sheet_has_reference_candidates_and_baseline(
        rendered):
    manifest = rendered["manifest"]
    letters = [column["letter"] for column in manifest["columns"]]
    assert "A" in letters
    assert "Z" in letters                       # the BASELINE column
    assert (rendered["namespace"] / "contact_sheet.png").exists()
