"""Alpha: what was cut, how it was cut, and what happens when it
cannot be."""

from __future__ import annotations

import numpy as np
import pytest

from factory.generation import reference as R
from factory.rc1.pngio import read_png
from factory.rc1.silhouette import iou
from factory.rc1g import silhouettes as SIL
from factory.rc1g import views as VIEWREG
from factory.rc1g.contracts import MaskKind


def views_by_name(pack: dict) -> dict:
    return {view["view"]: view for view in pack["views"]}


# ---------------------------------------------------------------------
# The frozen head views reuse the committed masks, they do not recompute
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name,view", sorted(
    R.FROZEN_HEAD_VIEWS.items(), key=lambda kv: kv[0]))
def test_frozen_head_alpha_is_the_committed_mask(pack, name, view):
    evidence = views_by_name(pack)[name]["alpha_evidence"]
    assert evidence["mask_kind"] == MaskKind.SUBJECT.value
    assert evidence["mask_sha256"] == SIL.mask_digest(
        view, MaskKind.SUBJECT)
    assert evidence["interior_holes_refilled_px"] >= 0
    assert evidence["uncertain_px_left_out"] > 0, (
        "AF-RC1G carves an uncertain band; if none were left out the "
        "boundary was regrown, which this alpha must never do")


def test_frozen_head_alpha_is_a_subset_of_the_head(pack_dir):
    """Conservative by construction: never a superset."""
    for name, view in R.FROZEN_HEAD_VIEWS.items():
        loaded = SIL.load_masks(view)
        head = R.fill_holes(loaded["masks"][MaskKind.SUBJECT.value]
                            | loaded["masks"][MaskKind.UNCERTAIN.value])
        alpha = read_png(pack_dir / f"{name}_rgba.png")[:, :, 3] > 127
        assert not (alpha & ~head).any(), name


# ---------------------------------------------------------------------
# The derived head cut is measured the same way the frozen ones were
# ---------------------------------------------------------------------


def test_head_stability_floor_is_measured_not_asserted(pack):
    calibration = pack["head_stability_calibration"]
    assert sorted(calibration["views"]) == sorted(R.FROZEN_HEAD_VIEWS)
    floors = calibration["floors"]
    assert floors["iou_at_t_hi"] == min(
        row["iou_at_t_hi"] for row in calibration["views"].values())
    assert floors["iou_at_t_lo"] == min(
        row["iou_at_t_lo"] for row in calibration["views"].values())
    assert floors["iou_at_t_hi"] < R.ALPHA_STABILITY_MIN_IOU, (
        "if the head recipe cleared the figure floor there would be "
        "nothing to calibrate and the constant would do")


def test_the_rederived_recipe_lands_on_the_committed_masks(pack):
    """The back view is only comparable with the other four if the
    recipe reimplemented here is the same recipe."""
    for name, row in pack["head_stability_calibration"]["views"].items():
        assert row["iou_against_committed_subject"] > 0.90, name


def test_the_back_head_cut_is_at_least_as_stable_as_the_frozen_four(pack):
    evidence = views_by_name(pack)["sheet_back"]["alpha_evidence"]
    floors = evidence["stability_floors"]
    assert evidence["iou_at_t_hi"] >= floors["iou_at_t_hi"]
    assert evidence["iou_at_t_lo"] >= floors["iou_at_t_lo"]
    assert evidence["neck_cut"]["method"]
    assert evidence["components"] == 1


# ---------------------------------------------------------------------
# The figure cuts
# ---------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(R.FIGURE_VIEWS))
def test_figure_cut_contains_no_other_figure(pack, name):
    evidence = views_by_name(pack)[name]["alpha_evidence"]
    assert evidence["foreign_foreground_px"] == 0


@pytest.mark.parametrize("name", sorted(R.FIGURE_VIEWS))
def test_figure_cut_is_stable_across_both_thresholds(pack, name):
    evidence = views_by_name(pack)[name]["alpha_evidence"]
    assert evidence["iou_at_t_hi"] >= R.ALPHA_STABILITY_MIN_IOU
    assert evidence["iou_at_double_texture_threshold"] >= \
        R.ALPHA_STABILITY_MIN_IOU
    assert evidence["iou_at_t_lo_is_optimistic"] is True, (
        "the low cut is clipped to the figure's own component and must "
        "say so rather than look like a boundary measurement")


@pytest.mark.parametrize("name", sorted(R.FIGURE_VIEWS))
def test_figure_alpha_covers_a_plausible_share_of_its_crop(pack, name):
    view = views_by_name(pack)[name]
    assert 0.30 < view["alpha_coverage"] < 0.75, (
        "a near-empty alpha means the figure was lost; a near-full one "
        "means the backdrop was kept")


def test_the_textured_class_is_what_saves_the_trousers(sheet_pixels):
    """The claim the whole figure segmentation rests on, checked."""
    window = R.TURNAROUND_WINDOW
    sub = sheet_pixels[window["y0"]:window["y1"],
                       window["x0"]:window["x1"]]
    cmax = SIL.channel_max(sub)
    bright = cmax > SIL.T_BACKDROP
    textured = R.local_std(cmax, R.TEXTURE_RADIUS) > R.TEXTURE_THRESHOLD

    layout = R.derive_layout(sheet_pixels)
    figure = layout["figures"]["front"]["mask"]
    lower = np.zeros_like(figure)
    box = R.bbox(figure)
    knee = box["y0"] + int(0.72 * (box["y1"] - box["y0"]))
    lower[knee:box["y1"] + 1, box["x0"]:box["x1"] + 1] = True
    trousers = figure & lower

    recovered = float((trousers & ~bright).sum()) / float(trousers.sum())
    assert recovered > 0.25, (
        "if brightness alone already covered the lower garment there "
        "would be no dark-garment problem to solve")
    assert (trousers & ~bright & textured).sum() > 0


def test_nothing_in_the_module_thresholds_hue(repo_root):
    """THE GREEN TRAP. The eyes, tiara gems, necklace pendant and smoke
    are all saturated green. Any rule that reached for green would find
    all four, so this checks the EXECUTABLE source with every comment
    and docstring removed — the prose is allowed to say "never hue"
    precisely because the code may not do it."""
    import tokenize

    path = repo_root / "factory" / "generation" / "reference.py"
    prose = {tokenize.COMMENT, tokenize.STRING}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        if hasattr(tokenize, name):
            prose.add(getattr(tokenize, name))
    kept = []
    with open(path, "rb") as handle:
        for token in tokenize.tokenize(handle.readline):
            if token.type in prose:
                continue
            kept.append(token.string)
    code = " ".join(kept).lower()
    for banned in ("[:, :, 1]", "[:,:,1]", "[..., 1]", "hue", "hsv",
                   "saturation", "green"):
        assert banned not in code, (
            f"a hue-shaped expression appeared in executable code: "
            f"{banned!r}")
    assert "channel_max" in code, (
        "the module is expected to separate by a channel MAX, which "
        "is colour-blind, not by a channel")


# ---------------------------------------------------------------------
# An uncuttable view is DECLARED, never silently emitted
# ---------------------------------------------------------------------


def _flat_grey_sheet(height=120, width=100):
    """A synthetic crop whose subject sits inside the AF-RC1G backdrop
    ambiguity band, so the cut genuinely moves with the threshold."""
    rgb = np.full((height, width, 3), 0.07, dtype=np.float64)
    rgb[30:90, 25:75] = 0.13          # only just above t=0.12
    rgb[40:80, 35:65] = 0.11          # and just below it
    return rgb


def test_an_unstable_cut_is_refused_rather_than_emitted():
    rgb = _flat_grey_sheet()
    box = {"x0": 0, "y0": 0, "x1": 100, "y1": 120,
           "width": 100, "height": 120}
    keep = np.ones(rgb.shape[:2], dtype=bool)
    alpha, ok, evidence = R.derived_alpha(rgb, box, keep=keep, seal=2.0)
    assert ok is False
    assert evidence["failures"]
    assert alpha.shape == (120, 100)


def test_an_empty_cut_is_refused():
    rgb = np.full((40, 40, 3), 0.02, dtype=np.float64)
    box = {"x0": 0, "y0": 0, "x1": 40, "y1": 40,
           "width": 40, "height": 40}
    keep = np.zeros(rgb.shape[:2], dtype=bool)
    _alpha, ok, evidence = R.derived_alpha(rgb, box, keep=keep, seal=2.0)
    assert ok is False
    assert "empty subject" in " ".join(evidence["failures"])


def test_a_declared_failure_emits_an_opaque_plate_not_a_bad_mask(
        tmp_path, monkeypatch):
    """An unmarked bad cut is worse than a missing one. When the gate
    refuses, the RGBA must be fully opaque so nobody can mistake a
    rejected mask for an accepted one."""
    monkeypatch.setattr(R, "ALPHA_STABILITY_MIN_IOU", 1.01)
    pack = R.build_pack(tmp_path)
    for view in pack["views"]:
        if view["family"] != "figure":
            continue
        assert view["alpha_cut"] is False
        assert view["alpha_cut_reason"] != \
            "the subject was separated defensibly"
        assert view["alpha_coverage"] == 1.0
        alpha = read_png(tmp_path / f"{view['view']}_rgba.png")[:, :, 3]
        assert (alpha == 255).all()
        raw = read_png(tmp_path / f"{view['view']}.png")
        rgba = read_png(tmp_path / f"{view['view']}_rgba.png")
        assert np.array_equal(raw, rgba[:, :, :3]), (
            "the raw crop is still emitted unchanged alongside it")


def test_an_accepted_alpha_is_actually_used(pack, pack_dir):
    for view in pack["views"]:
        alpha = read_png(pack_dir / f"{view['view']}_rgba.png")[:, :, 3]
        cut = (alpha > 127)
        assert set(np.unique(alpha).tolist()) <= {0, 255}
        if view["alpha_cut"]:
            assert not cut.all(), (
                f"{view['view']} claims a cut but is fully opaque")
            assert abs(float(cut.mean()) - view["alpha_coverage"]) < 1e-6
        else:
            assert cut.all()


def test_alpha_and_raw_agree_on_colour(pack, pack_dir):
    for view in pack["views"]:
        raw = read_png(pack_dir / f"{view['view']}.png")
        rgba = read_png(pack_dir / f"{view['view']}_rgba.png")
        assert np.array_equal(raw, rgba[:, :, :3]), view["view"]


def test_iou_helper_agrees_with_the_frozen_layer(pack):
    """Sanity: the number the gate is built on is the frozen one."""
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[:5, :] = True
    b[2:7, :] = True
    assert float(iou(a, b)) == pytest.approx(30 / 70)
    assert VIEWREG.SHEET_SIZE == (1448, 1086)
