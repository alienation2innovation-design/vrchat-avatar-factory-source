"""AF-RC1G reference silhouettes — tests.

The point of these is not that the code runs. It is that the committed
masks say what they claim about the concept sheet: that the earrings
are out and the ears are in, that the smoke is not jaw, that a re-run
reproduces the exact bytes that are committed, and that a mask which
was quietly resaved by something else is refused rather than measured.

Every hard-coded coordinate below was CHECKED against the sheet before
it was written down — the RGB assertions next to each one are there so
that a future change to the crops cannot leave a landmark pointing at
the wrong pixel while the test still passes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.rc1.contracts import Confidence
from factory.rc1.silhouette import largest_component
from factory.rc1g import silhouettes as sil
from factory.rc1g import views
from factory.rc1g.contracts import VIEW_ORDER, MaskKind, ViewId

pytestmark = pytest.mark.filterwarnings("error")


# ---------------------------------------------------------------------
# Verified reference pixels
# ---------------------------------------------------------------------
#
# (row, column) in the view's own crop, with the RGB that must be there.
# "charL"/"charR" are ANATOMICAL sides: in a frontal view the
# character's left is on the VIEWER's right.

GOLD_HOOP_PIXELS = {
    # SHEET_FRONT, the two big dangling ear rings. Both hang clear of
    # the head outline, so both must be excluded outright.
    (ViewId.SHEET_FRONT, "hoop_charR"): (122, 36, (0.706, 0.588, 0.271)),
    (ViewId.SHEET_FRONT, "hoop_charL"): (109, 142, (0.741, 0.608, 0.263)),
    # SHEET_CLOSEUP, the same two rings at 2.5x the resolution.
    (ViewId.SHEET_CLOSEUP, "hoop_charR"): (219, 94, (0.886, 0.863, 0.647)),
    (ViewId.SHEET_CLOSEUP, "hoop_charL"): (170, 329, (0.694, 0.573, 0.031)),
}

EAR_PIXELS = {
    (ViewId.SHEET_FRONT, "ear_charR"): (55, 45, (0.271, 0.157, 0.224)),
    (ViewId.SHEET_FRONT, "ear_charL"): (55, 125, (0.067, 0.043, 0.075)),
    (ViewId.SHEET_CLOSEUP, "ear_charR"): (100, 120, (0.024, 0.004, 0.012)),
    (ViewId.SHEET_CLOSEUP, "ear_charL"): (100, 300, (0.082, 0.035, 0.075)),
}

#: green smoke plume, well clear of the head
SMOKE_PIXEL = (138, 354, (0.529, 0.714, 0.275))
#: the lit joint, midway between the mouth and the ember
JOINT_PIXEL = (295, 261, (0.737, 0.635, 0.498))
#: the panel caption "HEAD & SHOULDER CLOSE-UP"
CAPTION_PIXEL = (447, 218, (0.537, 0.525, 0.510))
#: the forehead tiara: jewelry lying INSIDE the head outline, which
#: must be restored to the anatomy rather than bitten out of it
TIARA_PIXEL = (185, 205, (0.427, 0.290, 0.161))
#: bare skin on the nose pad
NOSE_PIXEL = (255, 200, (0.439, 0.337, 0.482))

TOL = 0.004


@pytest.fixture(scope="module")
def extracted():
    return {view: sil.extract(view) for view in VIEW_ORDER}


@pytest.fixture(scope="module")
def committed():
    return {view: sil.load_masks(view) for view in VIEW_ORDER}


def _rgb(view):
    if not hasattr(_rgb, "cache"):
        _rgb.cache = {}
    if view not in _rgb.cache:
        _rgb.cache[view] = sil.crop_rgb(view)
    return _rgb.cache[view]


# ---------------------------------------------------------------------
# The pixels the assertions stand on
# ---------------------------------------------------------------------


@pytest.mark.parametrize("key", sorted(GOLD_HOOP_PIXELS,
                                       key=lambda k: (k[0].value, k[1])))
def test_hoop_reference_pixel_is_still_gold(key):
    """A landmark that has drifted onto a different pixel must fail
    LOUDLY, not keep passing against the wrong thing."""
    view, _name = key
    row, col, expected = GOLD_HOOP_PIXELS[key]
    red, green, blue = _rgb(view)[row, col]
    assert np.allclose([red, green, blue], expected, atol=TOL)
    # gold: red > green > blue, and bright
    assert red > green > blue
    assert max(red, green, blue) > 0.45


@pytest.mark.parametrize("key", sorted(EAR_PIXELS,
                                       key=lambda k: (k[0].value, k[1])))
def test_ear_reference_pixel_is_still_skin(key):
    view, _name = key
    row, col, expected = EAR_PIXELS[key]
    red, green, blue = _rgb(view)[row, col]
    assert np.allclose([red, green, blue], expected, atol=TOL)
    # purple: blue AND red both above green
    assert red > green and blue > green


def test_smoke_joint_caption_and_tiara_pixels_are_where_recorded():
    rgb = _rgb(ViewId.SHEET_CLOSEUP)
    for row, col, expected in (SMOKE_PIXEL, JOINT_PIXEL, CAPTION_PIXEL,
                               TIARA_PIXEL, NOSE_PIXEL):
        assert np.allclose(rgb[row, col], expected, atol=TOL), (row, col)
    # and the green trap really is a trap: the smoke passes the same
    # "is it green" test the eyes and the gems do, so nothing may be
    # separated by hue
    smoke = rgb[SMOKE_PIXEL[0], SMOKE_PIXEL[1]]
    assert smoke[1] > smoke[0] and smoke[1] > smoke[2]


# ---------------------------------------------------------------------
# The masks themselves
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_masks_are_the_crops_own_size(view, committed):
    box = views.view_crop(view)
    for kind, mask in committed[view]["masks"].items():
        assert mask.shape == (box["height"], box["width"]), kind


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_masks_are_strictly_zero_or_255(view):
    """`from_bytes` refuses anything else, so reading them at all is
    the assertion — plus a direct check on the raw file samples."""
    from factory.rc1.pngio import read_png, read_png_info

    for kind in [k.value for k in MaskKind] + list(sil.DIAGNOSTIC_KINDS):
        path = sil.mask_path(view, kind)
        info = read_png_info(path)
        assert info["bit_depth"] == 8, kind
        assert info["channels"] == 1, kind
        assert info["interlaced"] is False, kind
        raw = read_png(path)
        assert set(np.unique(raw).tolist()) <= {0, 255}, kind
        sil.from_bytes(raw)  # must not raise


def test_from_bytes_refuses_an_antialiased_mask():
    """A mask that has been through an image editor and picked up an
    intermediate value is not a mask; accepting it would soften every
    boundary measured against it without saying so."""
    soft = np.array([[0, 255, 128]], dtype=np.uint8)
    with pytest.raises(sil.SilhouetteExtractionError) as caught:
        sil.from_bytes(soft)
    assert "0/255" in str(caught.value)


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_subject_and_excluded_do_not_overlap(view, committed):
    masks = committed[view]["masks"]
    subject = masks[MaskKind.SUBJECT.value]
    excluded = masks[MaskKind.EXCLUDED.value]
    uncertain = masks[MaskKind.UNCERTAIN.value]
    assert not (subject & excluded).any()
    assert not (subject & uncertain).any()
    assert not (excluded & uncertain).any()


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_subject_is_one_connected_component(view, committed):
    subject = committed[view]["masks"][MaskKind.SUBJECT.value]
    assert subject.any()
    assert int(largest_component(subject).sum()) == int(subject.sum())


@pytest.mark.parametrize("key", sorted(GOLD_HOOP_PIXELS,
                                       key=lambda k: (k[0].value, k[1])))
def test_the_gold_hoops_are_not_in_the_subject(key, committed):
    """The whole point of the lane. A naive threshold measures a head
    WEARING EARRINGS, and every boundary distance downstream then
    inherits a brass ring welded to the cheek."""
    view, name = key
    row, col, _rgb_expected = GOLD_HOOP_PIXELS[key]
    masks = committed[view]["masks"]
    assert not masks[MaskKind.SUBJECT.value][row, col], name
    assert masks[MaskKind.EXCLUDED.value][row, col], name


@pytest.mark.parametrize("key", sorted(EAR_PIXELS,
                                       key=lambda k: (k[0].value, k[1])))
def test_the_ears_are_in_the_subject(key, committed):
    view, name = key
    row, col, _rgb_expected = EAR_PIXELS[key]
    masks = committed[view]["masks"]
    assert masks[MaskKind.SUBJECT.value][row, col], name


def test_the_smoke_plume_is_not_in_the_subject(committed):
    """`views.RECON` expects a largest-component step to drop the
    smoke. It does not: the plume is CONNECTED to the head through the
    lit joint. This asserts the outcome, and
    `test_smoke_is_connected_to_the_head_through_the_joint` asserts the
    reason, so a future 'simplification' back to connectivity alone
    cannot pass quietly."""
    masks = committed[ViewId.SHEET_CLOSEUP]["masks"]
    row, col, _ = SMOKE_PIXEL
    assert not masks[MaskKind.SUBJECT.value][row, col]
    assert masks[MaskKind.EXCLUDED.value][row, col]


def test_smoke_is_connected_to_the_head_through_the_joint():
    view = ViewId.SHEET_CLOSEUP
    rgb = sil.crop_rgb(view)
    par = sil.params_for(view)
    foreground = sil.channel_max(rgb) > par["t_backdrop"]
    blob = largest_component(foreground)
    smoke_row, smoke_col, _ = SMOKE_PIXEL
    nose_row, nose_col, _ = NOSE_PIXEL
    assert blob[nose_row, nose_col]
    assert blob[smoke_row, smoke_col], (
        "if this ever fails the RECON assumption has become true and "
        "the module's justification needs revisiting")


def test_the_joint_and_the_caption_are_not_anatomy(committed):
    masks = committed[ViewId.SHEET_CLOSEUP]["masks"]
    for row, col, _ in (JOINT_PIXEL, CAPTION_PIXEL):
        assert not masks[MaskKind.SUBJECT.value][row, col]
        assert masks[MaskKind.EXCLUDED.value][row, col]


def test_interior_jewelry_is_restored_to_the_anatomy(committed):
    """A hoop over the cheek must be removed from `excluded` AND the
    anatomy behind it restored, or the silhouette reads as a bitten-out
    cheek. The forehead tiara is the clearest case: gold, unmistakably
    not skin, and unmistakably with a head behind it."""
    masks = committed[ViewId.SHEET_CLOSEUP]["masks"]
    row, col, _ = TIARA_PIXEL
    assert masks[MaskKind.SUBJECT.value][row, col]
    assert not masks[MaskKind.EXCLUDED.value][row, col]


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_the_subject_has_no_interior_hole_where_the_eyes_are(view,
                                                             committed):
    """Green is not separable by hue from the smoke, so the eyes are
    never detected as eyes — they are restored because they are
    ENCLOSED by anatomy. Checked structurally: the subject's own holes
    must be a small fraction of it, i.e. the fill actually happened."""
    subject = committed[view]["masks"][MaskKind.SUBJECT.value]
    holes = sil.fill_holes(subject) & ~subject
    assert holes.sum() < 0.06 * subject.sum(), (
        f"{view.value}: {int(holes.sum())} px of hole in a "
        f"{int(subject.sum())} px subject")


# ---------------------------------------------------------------------
# Determinism and the committed bytes
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_extraction_is_deterministic(view, extracted):
    """Two runs give byte-identical masks. Nothing here may depend on
    iteration order, hash order or thread count."""
    again = sil.extract(view)
    first = extracted[view]
    layers = list(first["masks"]) + list(first["diagnostics"])
    for kind in layers:
        a = first["masks"].get(kind, first["diagnostics"].get(kind))
        b = again["masks"].get(kind, again["diagnostics"].get(kind))
        assert np.array_equal(a, b), kind
        assert (sil.to_bytes(a).tobytes()
                == sil.to_bytes(b).tobytes()), kind
    assert first["content_digest"] == again["content_digest"]


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_committed_bytes_match_what_extract_regenerates(view, tmp_path):
    """The check that makes the committed masks EVIDENCE rather than
    decoration."""
    result = sil.verify_committed(view)
    assert result["matches"], result["mismatched_layers"]
    assert result["content_digest"] == result["committed_content_digest"]

    fresh = sil.write_masks(view, root=tmp_path)
    for kind in [k.value for k in MaskKind] + list(sil.DIAGNOSTIC_KINDS):
        assert (sil.mask_path(view, kind).read_bytes()
                == (tmp_path / f"{view.value}_{kind}.png").read_bytes()), kind
        assert fresh[kind] == sil.mask_digest(view, kind)


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_sidecar_records_the_masks_it_describes(view, committed):
    sidecar = committed[view]["sidecar"]
    assert sidecar["provenance"]["sheet"]["sha256"] == views.SHEET_SHA256
    assert (sidecar["provenance"]["silhouettes_version"]
            == sil.SILHOUETTES_VERSION)
    for kind in [k.value for k in MaskKind]:
        assert sidecar["mask_sha256"][kind] == sil.mask_digest(view, kind)
    assert sidecar["counts"]["subject"] == int(
        committed[view]["masks"][MaskKind.SUBJECT.value].sum())


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_load_masks_never_silently_recomputes(view, tmp_path):
    """A caller that believes it is measuring against committed
    evidence must not be handed a fresh computation instead."""
    with pytest.raises(sil.SilhouetteExtractionError) as caught:
        sil.load_masks(view, root=tmp_path)
    assert "no committed mask" in str(caught.value)


# ---------------------------------------------------------------------
# Contours
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_contour_sampling_is_deterministic_and_stable_on_reload(view):
    first = sil.contour_samples(view, 180)
    second = sil.contour_samples(view, 180)
    assert first.shape == (180,)
    assert np.array_equal(np.isnan(first), np.isnan(second))
    assert np.array_equal(first[~np.isnan(first)],
                          second[~np.isnan(second)])
    # stable under a re-load, and against the same profile taken
    # straight from the in-memory mask
    subject = sil.load_masks(view)["masks"][MaskKind.SUBJECT.value]
    centre = sil.contour_centre(subject)
    assert centre == sil.contour_centre(subject)
    record = sil.contour_record(view, 180)
    assert record["digest"] == sil.contour_record(view, 180)["digest"]
    assert record["mask_sha256"] == sil.mask_digest(view, MaskKind.SUBJECT)
    assert record["rays_hit"] > 150


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_a_missed_contour_ray_is_nan_and_never_zero(view):
    radii = sil.contour_samples(view, 720)
    finite = radii[np.isfinite(radii)]
    assert finite.size
    assert (finite > 0).all(), (
        "a zero radius would read as perfect agreement; a ray that saw "
        "nothing must be NaN")


# ---------------------------------------------------------------------
# The head/neck cut
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_the_neck_cut_is_measured_and_says_how(view, committed):
    cut = committed[view]["sidecar"]["neck_cut"]
    box = views.view_crop(view)
    assert 0 < cut["row"] < box["height"]
    lo, hi = cut["search_band"]
    assert lo < cut["row"] <= hi
    assert cut["confidence"] in {Confidence.MEASURED.value,
                                 Confidence.ESTIMATED.value}
    assert cut["method"]
    assert cut["width_at_cut"] < cut["widest_body_width"], (
        "a 'neck' at least has to be narrower than the head")
    assert cut["limited_by"] in {"visible-anatomy-ends",
                                 "measured-narrowing"}


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_nothing_in_the_subject_lies_below_the_cut(view, committed):
    subject = committed[view]["masks"][MaskKind.SUBJECT.value]
    cut = committed[view]["sidecar"]["neck_cut"]["row"]
    assert not subject[cut + 1:, :].any()


def test_axis_run_width_ignores_a_detached_projection():
    """The measurement that the close-up's neck cut depends on: the
    lit joint sticks far out past the jaw at the same height as the
    neck, and a leftmost-to-rightmost span would call the neck the
    widest part of the figure."""
    mask = np.zeros((6, 40), dtype=bool)
    mask[2, 10:20] = True          # the body
    mask[2, 30:36] = True          # something projecting into space
    widths = sil.axis_run_widths(mask, 15)
    assert widths[2] == 10
    assert sil.row_spans(mask)[2] == 26


def test_row_spans_sees_through_an_interior_shadow():
    """In SHEET_FRONT the neck's painted interior drops below the
    backdrop level while its two edges stay bright, so a pixel count
    reads a solid neck as a pair of thin lines."""
    mask = np.zeros((3, 20), dtype=bool)
    mask[1, 4] = mask[1, 5] = mask[1, 14] = mask[1, 15] = True
    assert int(mask[1].sum()) == 4
    assert sil.row_spans(mask)[1] == 12
    assert sil.row_runs(mask)[1] == 2


# ---------------------------------------------------------------------
# Morphology helpers
# ---------------------------------------------------------------------


def test_fill_holes_fills_only_what_is_enclosed():
    mask = np.zeros((9, 9), dtype=bool)
    mask[1:8, 1:8] = True
    mask[3:6, 3:6] = False          # an enclosed hole
    mask[4, 1:4] = False            # a channel out to the frame
    filled = sil.fill_holes(mask)
    assert not filled[4, 2], "an open channel is not a hole"
    mask[4, 1:4] = True
    assert sil.fill_holes(mask)[4, 4], "an enclosed hole is a hole"


def test_erode_is_the_dual_of_dilate():
    rng = np.zeros((21, 21), dtype=bool)
    rng[6:15, 6:15] = True
    assert np.array_equal(sil.erode(rng, 2.0),
                          ~sil.dilate(~rng, 2.0))
    assert sil.erode(rng, 2.0).sum() < rng.sum() < sil.dilate(rng, 2.0).sum()
    assert np.array_equal(sil.closing(rng, 2.0), rng), (
        "closing a convex block must leave it alone")


# ---------------------------------------------------------------------
# Provenance, rights and the re-derived reconnaissance
# ---------------------------------------------------------------------


def test_the_only_image_read_is_the_tracked_primary_sheet(monkeypatch):
    record = views.verify_sheet()
    assert record["sha256"] == views.SHEET_SHA256

    source = Path(sil.__file__).read_text(encoding="utf-8")
    assert "9eac8bff" not in source, (
        "the EXCLUDED_FROM_DESIGN_TARGET image may never appear on any "
        "code path")

    # and prove it at run time rather than by reading the source: every
    # PNG this module decodes must be the tracked sheet or a mask under
    # its own data directory.
    opened: list[Path] = []
    real_read = sil.read_png

    def watched(path):
        opened.append(Path(path).resolve())
        return real_read(path)

    monkeypatch.setattr(sil, "read_png", watched)
    sil.extract(ViewId.SHEET_PROFILE)
    sil.load_masks(ViewId.SHEET_PROFILE)
    assert opened
    allowed = {views.sheet_path().resolve()}
    for path in opened:
        assert path in allowed or path.parent == sil.MASK_DIR, path


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_provenance_names_the_evidence_and_the_parameters(view, committed):
    provenance = committed[view]["sidecar"]["provenance"]
    assert provenance["view"] == view.value
    assert provenance["crop"] == {
        k: views.view_crop(view)[k]
        for k in ("x0", "y0", "x1", "y1", "width", "height")}
    for key in ("t_backdrop", "t_backdrop_lo", "t_backdrop_hi",
                "r_seal", "r_rim", "r_contact", "r_cut_rows"):
        assert key in provenance["params"]
    assert provenance["mask_format"]["values"] == [0, 255]
    assert len(provenance["pipeline"]) >= 5


def test_backdrop_threshold_is_re_derived_not_inherited():
    """`views.RECON` is input evidence. This is the lane paying for the
    right to use its 0.12: the filled subject area must be flatter
    around 0.12 than it is on either side of the plateau."""
    checks = sil.recon_checks(ViewId.SHEET_FRONT)
    plateau = checks["backdrop_plateau_filled_area_by_threshold"]
    at12 = plateau["0.12"]
    step_inside = abs(plateau["0.13"] - at12) / at12
    step_outside = abs(plateau["0.16"] - plateau["0.14"]) / plateau["0.14"]
    assert step_inside < step_outside
    assert 0.05 < step_outside


def test_recon_disagreements_are_recorded_not_patched():
    """views.py is frozen. A finding that contradicts it is reported,
    never edited into a shared base by a lane."""
    assert "joint_is_on_the_character_s_LEFT" in sil.RECON_CHECKS
    assert ("largest_component_does_not_remove_the_smoke"
            in sil.RECON_CHECKS)


def test_the_joint_is_measured_onto_the_characters_left():
    measured = sil.joint_side_measurement()
    assert measured["anatomical_side"] == "L"
    assert measured["appears_on"] == "viewer-right"
    assert measured["agrees_with_frozen_registry"] is False
    assert measured["occluder_centroid_x"] > measured["muzzle_midline_x"]


@pytest.mark.parametrize("view", VIEW_ORDER, ids=lambda v: v.value)
def test_counts_add_up_and_uncertain_is_not_empty(view, committed):
    counts = committed[view]["sidecar"]["counts"]
    masks = committed[view]["masks"]
    total = sum(int(masks[k.value].sum()) for k in MaskKind)
    assert total <= counts["crop_pixels"]
    assert counts["uncertain"] > 0, (
        "a silhouette taken off a painted illustration with jewelry "
        "crossing the outline that reports NO uncertainty is claiming "
        "something it cannot know")
    assert (counts["uncertain_contact"] + counts["uncertain_threshold"]
            + counts["uncertain_neck_cut"]
            + counts["uncertain_detached_anatomy"]
            + counts["orphaned_to_uncertain"]) >= counts["uncertain"]


def test_extract_refuses_rather_than_guessing_on_a_skinless_view(
        monkeypatch):
    """If the material assumption ever stops holding, the module must
    stop, not fall back to a threshold and call the result a head."""
    monkeypatch.setattr(sil, "skin_mask",
                        lambda rgb: np.zeros(rgb.shape[:2], dtype=bool))
    with pytest.raises(sil.SilhouetteExtractionError) as caught:
        sil.extract(ViewId.SHEET_FRONT)
    assert "skin" in str(caught.value)


def test_sidecar_json_is_readable_and_states_what_the_masks_omit():
    text = (sil.MASK_DIR / "sheet_front_masks.json").read_text(
        encoding="utf-8")
    sidecar = json.loads(text)
    assert "below_neck" in sidecar["note"]
    assert sidecar["diagnostic_kinds"] == list(sil.DIAGNOSTIC_KINDS)
