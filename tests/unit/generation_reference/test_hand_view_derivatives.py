"""The submission derivatives may repair the cutout and nothing else.

A cleanup step that quietly restyled the approved appearance would be
worse than the defect it fixed: the whole point of the derivative is
that Gary's approval of the anchor still covers what gets sent. So the
preservation is ASSERTED here rather than described in a docstring.

The defect being repaired was found on 2026-09-08 and had never been
recorded. All four panels of the REJECTED attempt carry caption text,
border rules and plate in the RGB channels BENEATH transparent alpha --
240 / 578 / 840 / 636 ink pixels, including the literal strings "RTER"
and "PALM".

PROPER ALPHA COMPOSITING HIDES THEM COMPLETELY, and an earlier wording
here saying a consumer that FLATTENS would see them was wrong: src-over
at a=0 contributes exactly zero. What CAN expose them is DISCARDING OR
IGNORING the alpha channel. Both halves are measured below rather than
argued.

Whether Meshy discards alpha is UNKNOWN and untested, and the cause of
the rejected hand remains UNPROVEN. The repair is input hygiene.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

from factory.generation import handderivative as HD
from factory.generation.handreference import build_pack
from factory.rc1.pngio import read_png

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def packs(tmp_path_factory):
    root = tmp_path_factory.mktemp("h1packs")
    base = build_pack(root / "base")
    derived = HD.build_submission_pack(root / "sub")
    return base, derived, root


# =====================================================================
# the approved appearance survives
# =====================================================================

def test_every_opaque_pixel_keeps_its_exact_colour(packs):
    """Bit-identical, not merely similar.

    `_edge_extend` averages neighbourhoods, and an average that reached
    one subject pixel would restyle the hand by a hair. The builder
    writes the original RGB back over the whole silhouette rather than
    trusting it not to have moved -- and this is what proves it did.
    """
    base, derived, root = packs
    for entry in derived["views"]:
        name = entry["view"]
        src = read_png(root / "sub" / "_source" / f"{name}.png")
        out = read_png(root / "sub" / f"{name}.png")
        solid = src[:, :, 3] > 127
        assert (out[:, :, :3][solid] == src[:, :, :3][solid]).all(), name


def test_the_silhouette_can_only_grow(packs):
    """The feather is added OUTSIDE. Nothing is eroded.

    An anti-aliasing pass that softened INWARD would eat a pixel of
    fingertip and nail edge on every panel -- a real change to the
    approved outline, dressed up as a cleanup.
    """
    base, derived, root = packs
    for entry in derived["views"]:
        name = entry["view"]
        src = read_png(root / "sub" / "_source" / f"{name}.png")
        out = read_png(root / "sub" / f"{name}.png")
        was = src[:, :, 3] > 127
        now = out[:, :, 3] > 0
        assert (out[:, :, 3][was] == 255).all(), f"{name}: subject dimmed"
        assert (now | ~was).all(), f"{name}: silhouette lost a pixel"


def test_the_repair_reports_preservation_per_view(packs):
    base, derived, root = packs
    for entry in derived["views"]:
        r = entry["repair"]
        assert r["subject_rgb_identical"] is True, entry["view"]
        assert r["subject_fully_opaque"] is True, entry["view"]


# =====================================================================
# the defect is actually gone
# =====================================================================

def test_the_original_panels_really_do_hide_furniture(packs):
    """The NEGATIVE half. Without it, the repair proves nothing.

    If the sources were already clean, every assertion below would pass
    against a builder that did nothing at all.
    """
    base, derived, root = packs
    total = 0
    for entry in base["views"]:
        img = read_png(root / "base" / f"{entry['view']}.png")
        clear = img[:, :, 3] == 0
        ink = int((img[:, :, :3][clear].mean(axis=1) < HD.INK_LUM).sum())
        assert ink > 0, f"{entry['view']} was already clean"
        total += ink
    assert total > 1000, total


def test_no_original_furniture_survives_into_the_derivative(packs):
    base, derived, root = packs
    for entry in derived["views"]:
        r = entry["repair"]
        assert r["hidden_ink_before"] > 0, entry["view"]
        assert r["hidden_ink_surviving"] == 0, entry["view"]


def test_the_transparent_field_is_overwhelmingly_flat(packs):
    """A flat plate carries no structure for a reconstructor to read."""
    base, derived, root = packs
    for entry in derived["views"]:
        r = entry["repair"]
        share = r["flat_plate_px"] / r["transparent_px"]
        assert share > 0.90, f"{entry['view']}: only {share:.1%} flat"


def test_the_hard_binary_cut_gains_a_feather(packs):
    """Zero partial-alpha pixels is what made the edges read as ragged."""
    base, derived, root = packs
    for entry in base["views"]:
        a = read_png(root / "base" / f"{entry['view']}.png")[:, :, 3]
        assert int(((a > 0) & (a < 255)).sum()) == 0, "source was not binary"
    for entry in derived["views"]:
        assert entry["repair"]["feathered_rim_px"] > 500, entry["view"]


# =====================================================================
# it stays usable as evidence
# =====================================================================

def test_the_builder_is_deterministic(tmp_path):
    """Digests get PINNED in a campaign, so they have to reproduce."""
    a = HD.build_submission_pack(tmp_path / "a")
    b = HD.build_submission_pack(tmp_path / "b")
    assert [v["sha256"] for v in a["views"]] == [v["sha256"]
                                                 for v in b["views"]]


def test_each_derivative_names_the_source_it_came_from(packs):
    base, derived, root = packs
    by_id = {v["view"]: v for v in base["views"]}
    for entry in derived["views"]:
        origin = entry["derived_from"]
        assert origin["sha256"] == by_id[entry["view"]]["sha256"]
        assert origin["builder"].endswith("handreference:build_pack")


def test_the_historical_submitted_bytes_are_untouched():
    """LIVE. The rejected attempt's files still match the ledger.

    They are evidence of what was sent. A repair that edited them in
    place would leave the record describing an attempt that no longer
    exists anywhere.
    """
    import hashlib

    ledger = (REPO_ROOT / "builds" / "_ledger" / "generation"
              / "zyvrax-hand-1" / "slots" / "hand1-a.json")
    if not ledger.is_file():
        pytest.skip("the ledger record is not in this checkout")
    record = json.loads(ledger.read_text(encoding="utf-8"))
    views = REPO_ROOT / "docs" / "r14" / "evidence" / "h1-views"

    for view_id, pinned in zip(record["ordered_view_ids"],
                               record["ordered_view_digests"]):
        path = views / f"{view_id}.submitted.png"
        assert path.is_file(), path
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        assert got == pinned, f"{view_id} no longer matches the ledger"


# =====================================================================
# who can actually see the furniture
# =====================================================================

def test_compositing_hides_the_furniture_and_discarding_alpha_shows_it():
    """The corrected claim, pinned so it cannot drift back.

    src-over is out = src.rgb*a + dst.rgb*(1-a). At a=0 the hidden RGB
    contributes exactly zero, so a correct compositor CANNOT show the
    caption. Only reading the RGB planes without the alpha can.

    The composite over BLACK is deliberately NOT asserted on: the whole
    transparent field is dark there, so a dark-pixel count says nothing
    either way. Quoting only the white result without saying that would
    be picking the flattering column.
    """
    ledger = (REPO_ROOT / "builds" / "_ledger" / "generation"
              / "zyvrax-hand-1" / "slots" / "hand1-a.json")
    if not ledger.is_file():
        pytest.skip("the ledger record is not in this checkout")
    views = REPO_ROOT / "docs" / "r14" / "evidence" / "h1-views"

    for view in json.loads(ledger.read_text(encoding="utf-8"))[
            "ordered_view_ids"]:
        img = read_png(views / f"{view}.submitted.png")
        rgb = img[:, :, :3].astype(np.float32)
        a = img[:, :, 3:4].astype(np.float32) / 255.0
        was_ink = (img[:, :, 3] == 0) & (rgb.mean(axis=2) < HD.INK_LUM)
        assert was_ink.sum() > 0, f"{view} carries no furniture to hide"

        over_white = rgb * a + 255.0 * (1.0 - a)
        assert int((over_white[was_ink].mean(axis=1) < HD.INK_LUM).sum()) == 0, (
            f"{view}: proper compositing must not reveal the caption")

        discarded = rgb
        assert int((discarded[was_ink].mean(axis=1) < HD.INK_LUM).sum()) == (
            int(was_ink.sum())), (
            f"{view}: discarding alpha must reproduce every ink pixel")
