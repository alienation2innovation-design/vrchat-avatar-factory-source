"""Zone derivation: located from measured evidence, UNKNOWN without it.

Every head below is built from stated parts, so each assertion can name
the number it expects and why. The two properties that matter most have
their own tests:

  * a zone whose evidence is absent comes back UNKNOWN with a reason,
    never guessed and never merged into a neighbour;
  * a detached fragment cannot move the anchor of the zone that exists
    to find it.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.generation import defectmap as dm

from .conftest import sphere_points, synthetic_head, with_fragment


def zones_of(points, labels):
    return dm.derive_zones(points, labels=labels)["zones"]


# ---------------------------------------------------------------- muzzle


def test_muzzle_is_located_on_a_head_with_a_snout():
    """The snout is built at y in [-0.25, -0.11]; the cranium's front
    is y = -0.13. The half-protrusion plane must land between them."""
    points, labels = synthetic_head()
    muzzle = zones_of(points, labels)["muzzle"]
    assert muzzle["located"]
    assert -0.25 < muzzle["box"]["y_max"] < -0.13
    evidence = muzzle["evidence"]
    assert evidence["apex_y"] == pytest.approx(-0.25, abs=1e-6)
    assert evidence["protrusion"] > 0
    assert muzzle["box"]["z_min"] <= 1.545
    assert muzzle["box"]["z_max"] >= 1.63


def test_jaw_sits_below_the_apex_and_behind_the_muzzle_plane():
    points, labels = synthetic_head()
    zones = zones_of(points, labels)
    muzzle, jaw = zones["muzzle"], zones["jaw"]
    assert jaw["located"]
    # Disjoint by construction: the plane that closes one opens the
    # other, so no point can be in both.
    assert jaw["box"]["y_min"] == muzzle["box"]["y_max"]
    assert jaw["box"]["z_max"] == muzzle["evidence"]["apex_z"]


def test_muzzle_and_jaw_are_unknown_without_a_snout():
    points, labels = synthetic_head(snout=False)
    zones = zones_of(points, labels)
    for name in ("muzzle", "jaw"):
        assert zones[name]["located"] is False
        assert zones[name]["box"] is None
        assert "no measurable muzzle" in zones[name]["unknown_reason"]


def test_muzzle_unknown_reason_quotes_the_measurement_that_failed():
    points, labels = synthetic_head(snout=False)
    reason = zones_of(points, labels)["muzzle"]["unknown_reason"]
    assert str(dm.MIN_PROTRUSION_SHARE) in reason


# ------------------------------------------------------------- ear roots


def test_ear_roots_are_located_and_correctly_sided():
    """+X is CHARACTER LEFT. The left root must be bounded BELOW in x
    and the right one bounded ABOVE, or the two are swapped."""
    points, labels = synthetic_head()
    zones = zones_of(points, labels)
    left, right = zones["ear_root_L"], zones["ear_root_R"]
    assert left["located"] and right["located"]
    assert left["box"]["x_min"] > 0 and left["box"]["x_max"] is None
    assert right["box"]["x_max"] < 0 and right["box"]["x_min"] is None
    assert "VIEWER-RIGHT" in left["derivation"]
    assert "VIEWER-LEFT" in right["derivation"]


def test_ear_root_is_the_LOWER_half_of_the_shelf():
    points, labels = synthetic_head()
    left = zones_of(points, labels)["ear_root_L"]
    shelf_lo, shelf_hi = left["evidence"]["shelf_z_range"]
    assert left["box"]["z_min"] == pytest.approx(shelf_lo)
    assert left["box"]["z_max"] == pytest.approx(
        shelf_lo + 0.5 * (shelf_hi - shelf_lo))
    # The ears are built at z 1.700..1.912, so the ROOT is their base.
    assert left["box"]["z_max"] < 1.85


def test_ear_roots_are_unknown_on_a_straight_flanked_head():
    """A box has no lateral flare: its sides are at full width from the
    floor up, so there is no step for a shelf to sit on."""
    points, labels = synthetic_head(snout=False, ears="none",
                                    neck="none")
    zones = zones_of(points, labels)
    for name in ("ear_root_L", "ear_root_R"):
        assert zones[name]["located"] is False
        assert "no step for a flare" in zones[name]["unknown_reason"]


def test_one_ear_locates_one_root_and_refuses_the_other():
    """The sides are measured independently. A zone that cannot be
    located on one side is not filled in from the other."""
    points, labels = synthetic_head(snout=False, ears="left_only",
                                    neck="none")
    zones = zones_of(points, labels)
    assert zones["ear_root_L"]["located"] is True
    assert zones["ear_root_R"]["located"] is False


def test_the_flare_envelope_is_measured_below_the_shelf():
    """Not a global median. On every candidate this project has made,
    the flare occupies more than half the profile, so a global median
    sits INSIDE the flare and reports almost no protrusion."""
    points, labels = synthetic_head()
    evidence = zones_of(points, labels)["ear_root_L"]["evidence"]
    assert evidence["envelope_slices"][1] < evidence["shelf_slices"][0]
    # The cranium (0.150) and the neck stub (0.070) both sit below the
    # ears (0.250), so the envelope must land between them.
    assert 0.07 <= evidence["envelope_half_width"] <= 0.15
    assert evidence["lateral_protrusion"] > 0.09


def test_ear_root_states_that_it_cannot_certify_an_ear():
    points, labels = synthetic_head()
    derivation = zones_of(points, labels)["ear_root_L"]["derivation"]
    assert "does not certify" in derivation
    assert "no landmark detector" in derivation


# -------------------------------------------------------------- neck cut


def test_neck_cut_is_located_on_a_flat_termination():
    points, labels = synthetic_head(neck="flat")
    neck = zones_of(points, labels)["neck_cut"]
    assert neck["located"]
    assert neck["box"]["z_min"] == pytest.approx(1.45, abs=1e-6)
    assert neck["evidence"]["spread_ratio"] > dm.CAP_SPREAD_RATIO


def test_neck_cut_is_unknown_on_a_taper():
    points, labels = synthetic_head(neck="taper")
    neck = zones_of(points, labels)["neck_cut"]
    assert neck["located"] is False
    assert "taper" in neck["unknown_reason"]


def test_neck_cut_is_unknown_on_a_sphere():
    """A sphere terminates in a point, however many vertices sit there."""
    points = sphere_points((0.0, 0.0, 1.68), 0.23, rings=90)
    labels = np.zeros(len(points), dtype=np.int64)
    assert zones_of(points, labels)["neck_cut"]["located"] is False


# ------------------------------------------- the contamination property


def test_a_detached_fragment_cannot_move_a_zone_anchor():
    """The whole point of deriving anchors from the bulk alone.

    A fragment is placed far outside the head, where it would wreck
    every extreme it touched. Every zone box must come back identical.
    """
    points, labels = synthetic_head()
    clean = zones_of(points, labels)
    dirty_points, dirty_labels = with_fragment(
        points, labels, (0.60, -0.60, 1.95), (0.02, 0.02, 0.02))
    dirty = zones_of(dirty_points, dirty_labels)
    for name in dm.ZONE_NAMES:
        assert clean[name]["located"] == dirty[name]["located"], name
        assert clean[name]["box"] == dirty[name]["box"], name


def test_derive_zones_needs_labels_or_faces():
    points, _labels = synthetic_head()
    with pytest.raises(dm.DefectMapError, match="component labels"):
        dm.derive_zones(points)


# --------------------------------------------------------- the box model


def test_zone_mask_treats_a_missing_bound_as_unbounded():
    points = np.array([[0.5, 0.0, 1.7], [-0.5, 0.0, 1.7],
                       [0.5, 0.0, 9.9]], dtype=np.float64)
    mask = dm.zone_mask(points, {"x_min": 0.1, "x_max": None,
                                 "y_min": None, "y_max": None,
                                 "z_min": None, "z_max": 2.0})
    assert mask.tolist() == [True, False, False]


def test_box_intersects_catches_a_centroid_near_miss():
    """The N2-E case, in miniature: a fragment whose centroid sits just
    outside a zone while its body crosses the boundary."""
    box = {"x_min": 0.20, "x_max": None, "y_min": None, "y_max": None,
           "z_min": 1.68, "z_max": 1.80}
    centroid = np.array([[0.1932, 0.0070, 1.6652]])
    bounds = [[0.1770, -0.0090, 1.6490], [0.2100, 0.0230, 1.6820]]
    assert not dm.zone_mask(centroid, box)[0]
    assert dm.box_intersects(bounds, box)


def test_box_intersects_says_no_when_it_really_misses():
    box = {"x_min": 0.20, "x_max": None, "y_min": None, "y_max": None,
           "z_min": 1.68, "z_max": 1.80}
    assert not dm.box_intersects(
        [[0.10, -0.01, 1.50], [0.15, 0.01, 1.55]], box)
    assert not dm.box_intersects(
        [[0.30, -0.01, 1.50], [0.35, 0.01, 1.60]], box)


def test_box_intersects_treats_a_missing_bound_as_unbounded():
    box = {"x_min": None, "x_max": None, "y_min": None, "y_max": None,
           "z_min": None, "z_max": None}
    assert dm.box_intersects([[-9.0, -9.0, -9.0], [9.0, 9.0, 9.0]], box)


def test_zone_masks_skips_unlocated_zones():
    points, labels = synthetic_head(snout=False, ears="none",
                                    neck="none")
    derived = dm.derive_zones(points, labels=labels)
    masks = dm.zone_masks(points, derived["zones"])
    assert not derived["zones"]["ear_root_L"]["located"]
    assert "ear_root_L" not in masks
    assert "neck_cut" in masks


def test_the_record_says_the_zones_are_not_a_partition():
    points, labels = synthetic_head()
    derived = dm.derive_zones(points, labels=labels)
    assert "not a cover" in derived["zones_are_not_a_partition"]
    assert "LARGEST" in derived["anchors_derived_from"]


def test_every_zone_name_is_answered_one_way_or_the_other():
    points, labels = synthetic_head(snout=False, ears="none",
                                    neck="taper")
    zones = zones_of(points, labels)
    assert set(zones) == set(dm.ZONE_NAMES)
    for name in dm.ZONE_NAMES:
        entry = zones[name]
        assert entry["located"] in (True, False)
        if not entry["located"]:
            assert entry["unknown_reason"]
            assert entry["box"] is None


def test_every_located_zone_carries_a_short_rule_and_a_derivation():
    points, labels = synthetic_head()
    for name, entry in zones_of(points, labels).items():
        assert entry["rule"] == dm.ZONE_RULES[name]
        if entry["located"]:
            assert len(entry["derivation"]) > 80


def test_marker_solids_are_annotation_placed_at_the_centroids():
    centres = np.array([[0.0, 0.0, 1.7], [0.2, -0.1, 1.8]])
    verts, faces = dm.marker_solids(centres, 0.01)
    assert len(verts) == 12 and len(faces) == 16
    assert np.allclose(verts[:6].mean(axis=0), centres[0])
    assert np.allclose(verts[6:].mean(axis=0), centres[1])


def test_marker_solids_of_nothing_are_nothing():
    verts, faces = dm.marker_solids(np.zeros((0, 3)), 0.01)
    assert len(verts) == 0 and len(faces) == 0


def test_wrap_never_truncates():
    text = "the quick brown fox " * 6
    lines = dm._wrap(text, 20)
    assert all(len(line) <= 20 for line in lines)
    assert " ".join(lines).split() == text.split()


def test_wrap_breaks_a_word_longer_than_the_budget():
    lines = dm._wrap("a" * 25, 10)
    assert lines == ["a" * 10, "a" * 10, "a" * 5]
