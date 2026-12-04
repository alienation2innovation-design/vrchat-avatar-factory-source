"""AF-RC1G reference landmarks — the annotation set's own guardrails.

These tests are not about whether the numbers are pretty. They are
about the four ways an annotation set can be WRONG WITHOUT LOOKING
WRONG, because every one of them survives a visual glance and then
poisons every downstream camera fit and regional error:

  1. a MIRRORED set. A globally mirrored annotation still "improves" a
     symmetric metric, so nothing downstream would complain. Hence
     `test_character_left_is_on_the_viewers_right`, which pins the
     handedness against the frozen `viewer_side_of` convention rather
     than against a comment.
  2. an INVENTED point — a coordinate on something nobody could see.
     Hence the occlusion tests, which insist that an unseen point
     carries no number at all.
  3. a LAUNDERED point — a judged position recorded as MEASURED, so a
     later reader treats a guess as evidence. Hence the provenance
     tests.
  4. a DRIFTED file — data edited by hand until it no longer describes
     what the builder would produce, or bound to a different crop than
     the one it is read against. Hence the digest and crop tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# PYTHONPATH in this environment carries the MAIN repository ahead of a
# worktree, and the shared conftest only inserts the repo root if it is
# not already present — which it is. Without this the tests would
# import a DIFFERENT factory package than the one they are testing and
# fail with an unrelated ImportError. Front of the path, unconditionally.
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

from factory.rc1.contracts import Confidence, Region          # noqa: E402
from factory.rc1g import landmarks as L                       # noqa: E402
from factory.rc1g import views as V                           # noqa: E402
from factory.rc1g.contracts import (                          # noqa: E402
    BILATERAL_VIEWS,
    LANDMARK_SCHEMA_VERSION,
    LANDMARKS,
    SILHOUETTE_DERIVABLE,
    VIEW_ORDER,
    AnnotationError,
    Side,
    ViewId,
    Visibility,
    landmark_side,
    mirror_of,
    usable_landmark,
    viewer_side_of,
)


@pytest.fixture(scope="module")
def data() -> dict:
    return L.load_landmarks()


def _all_records(data):
    for view_name, block in data["views"].items():
        for landmark_id, record in block["landmarks"].items():
            yield view_name, landmark_id, record


# ---------------------------------------------------------------------
# The module under test is the one that lives beside these tests
# ---------------------------------------------------------------------


def test_the_module_under_test_is_this_worktrees_copy():
    """Guards against testing a same-named package from PYTHONPATH.

    Every number below is compared against `factory/rc1g/data/
    reference_landmarks.json`. If `factory` resolved to another
    checkout, the suite would be green about a file nobody edited.
    """
    assert Path(L.__file__).resolve().parents[2] == _REPO_ROOT
    assert Path(V.__file__).resolve().parents[2] == _REPO_ROOT


# ---------------------------------------------------------------------
# Vocabulary and framing
# ---------------------------------------------------------------------


def test_every_view_is_present_and_no_others(data):
    assert set(data["views"]) == {v.value for v in VIEW_ORDER}


def test_schema_and_versions_are_declared(data):
    assert data["schema_version"] == LANDMARK_SCHEMA_VERSION
    assert data["landmarks_version"] == L.LANDMARKS_VERSION
    assert data["view_registry_version"] == V.VIEW_REGISTRY_VERSION


def test_every_id_is_in_the_frozen_vocabulary(data):
    for view_name, landmark_id, _ in _all_records(data):
        assert landmark_id in LANDMARKS, (
            f"{view_name}/{landmark_id} is not in the frozen "
            f"vocabulary; a landmark nothing measures is a typo")


def test_no_landmark_is_silently_missing_from_a_view(data):
    """Absence must be RECORDED, not implied by omission.

    A missing key and a key that says OCCLUDED read the same to a
    careless consumer, but only one of them proves somebody looked.
    """
    for view in VIEW_ORDER:
        present = set(data["views"][view.value]["landmarks"])
        assert present == set(LANDMARKS), (
            f"{view.value} is missing "
            f"{sorted(set(LANDMARKS) - present)}")


def test_the_stored_crop_is_the_frozen_crop(data):
    """A coordinate is meaningless without its view — rule 1."""
    for view in VIEW_ORDER:
        assert data["views"][view.value]["crop"] == V.view_crop(view)


def test_every_coordinate_is_inside_its_own_crop(data):
    for view_name, landmark_id, record in _all_records(data):
        if record["u"] is None:
            continue
        assert 0.0 <= record["u"] <= 1.0, f"{view_name}/{landmark_id}"
        assert 0.0 <= record["v"] <= 1.0, f"{view_name}/{landmark_id}"


def test_region_and_side_agree_with_the_contract(data):
    for view_name, landmark_id, record in _all_records(data):
        assert record["region"] == LANDMARKS[landmark_id][0].value
        assert record["side"] == landmark_side(landmark_id).value
        assert record["silhouette_derivable"] == (
            landmark_id in SILHOUETTE_DERIVABLE)


# ---------------------------------------------------------------------
# Absence of evidence is not success — rule 3
# ---------------------------------------------------------------------


def test_a_point_that_cannot_be_seen_carries_no_position(data):
    for view_name, landmark_id, record in _all_records(data):
        unseen = record["visibility"] in (
            Visibility.OCCLUDED.value, Visibility.OUT_OF_FRAME.value)
        if unseen:
            assert record["u"] is None and record["v"] is None, (
                f"{view_name}/{landmark_id} is {record['visibility']} "
                f"but carries a coordinate — that is an invented point")


def test_a_visible_point_carries_a_position(data):
    for view_name, landmark_id, record in _all_records(data):
        if record["visibility"] in (Visibility.VISIBLE.value,
                                    Visibility.PARTIAL.value):
            assert record["u"] is not None, (
                f"{view_name}/{landmark_id} claims to be visible but "
                f"records no position")


def test_unknown_confidence_never_carries_a_number(data):
    for view_name, landmark_id, record in _all_records(data):
        if record["confidence"] == Confidence.UNKNOWN.value:
            assert record["u"] is None, f"{view_name}/{landmark_id}"


# ---------------------------------------------------------------------
# Provenance — rule 4
# ---------------------------------------------------------------------


def test_every_record_states_how_it_was_obtained(data):
    for view_name, landmark_id, record in _all_records(data):
        assert record.get("method"), (
            f"{view_name}/{landmark_id} records no method; how a point "
            f"was obtained is the difference between evidence and a "
            f"guess")
        assert len(record["method"]) > 20, (
            f"{view_name}/{landmark_id}: method is too thin to audit")
        assert record.get("derived_by"), (
            f"{view_name}/{landmark_id} records no derived_by")


def test_every_record_carries_a_real_confidence(data):
    allowed = {c.value for c in Confidence}
    for view_name, landmark_id, record in _all_records(data):
        assert record["confidence"] in allowed


def test_a_point_placed_by_eye_is_never_recorded_as_measured(data):
    """The laundering test.

    MEASURED must mean "an operation on pixels produced this". If a
    hand-placed point could be MEASURED, the confidence field would
    stop carrying information exactly when a reader most needs it.
    """
    for view_name, landmark_id, record in _all_records(data):
        if record.get("derived_by") == "READ":
            assert record["confidence"] != Confidence.MEASURED.value, (
                f"{view_name}/{landmark_id} was placed by eye but is "
                f"recorded as MEASURED")


def test_measured_points_are_all_mechanical(data):
    for view_name, landmark_id, record in _all_records(data):
        if record["confidence"] == Confidence.MEASURED.value:
            assert record["derived_by"] == "MECHANICAL", (
                f"{view_name}/{landmark_id} is MEASURED but was "
                f"derived by {record.get('derived_by')!r}")


def test_occlusion_is_explained_not_merely_asserted(data):
    """Every recorded absence names a reason a reader can check."""
    for view_name, landmark_id, record in _all_records(data):
        if record["u"] is None:
            reason = (record.get("method", "") + " "
                      + (record.get("note") or ""))
            assert len(reason.strip()) > 25, (
                f"{view_name}/{landmark_id} is absent with no usable "
                f"reason")


# ---------------------------------------------------------------------
# THE MIRROR TEST — rule 2
# ---------------------------------------------------------------------


@pytest.mark.parametrize("view", sorted(BILATERAL_VIEWS,
                                        key=lambda v: v.value))
def test_character_left_is_on_the_viewers_right(data, view):
    """The one test that catches a globally mirrored annotation set.

    A mirror error is invisible to every symmetric metric downstream:
    the candidate head would be "corrected" toward the mirror image of
    the reference and the error would still go down. So the handedness
    is pinned here, against `contracts.viewer_side_of` — the frozen
    convention — and not against any prose.
    """
    assert viewer_side_of(Side.LEFT, view) == "viewer-right"
    records = data["views"][view.value]["landmarks"]
    pairs_checked = 0
    for landmark_id, record in records.items():
        if landmark_side(landmark_id) is not Side.LEFT:
            continue
        other = records[mirror_of(landmark_id)]
        if record["u"] is None or other["u"] is None:
            continue
        assert record["u"] > other["u"], (
            f"{view.value}: {landmark_id} (the character's LEFT) is at "
            f"u={record['u']:.4f}, which is not to the VIEWER's right "
            f"of its mirror at u={other['u']:.4f}. The whole set is "
            f"mirrored.")
        pairs_checked += 1
    assert pairs_checked >= 8, (
        f"{view.value}: only {pairs_checked} mirrored pairs were "
        f"available, too few for this test to mean anything")


@pytest.mark.parametrize("view", sorted(BILATERAL_VIEWS,
                                        key=lambda v: v.value))
def test_the_eye_corners_specifically_are_not_mirrored(data, view):
    """The brief's own named case, spelled out so a failure is legible."""
    records = data["views"][view.value]["landmarks"]
    left = records["canthus_outer.L"]
    right = records["canthus_outer.R"]
    assert left["u"] is not None and right["u"] is not None
    assert left["u"] > right["u"]


@pytest.mark.parametrize("view", sorted(BILATERAL_VIEWS,
                                        key=lambda v: v.value))
def test_a_bilateral_view_records_both_sides_of_every_pair(data, view):
    """If one side is positioned the other must at least be RECORDED.

    Silence on the far side would let a half-annotated pair look like
    an asymmetric face.
    """
    records = data["views"][view.value]["landmarks"]
    for landmark_id, record in records.items():
        if landmark_side(landmark_id) is Side.CENTRE:
            continue
        twin = mirror_of(landmark_id)
        assert twin in records, f"{view.value}: {twin} is missing"
        if record["u"] is not None:
            other = records[twin]
            assert (other["u"] is not None
                    or other["visibility"] in (
                        Visibility.OCCLUDED.value,
                        Visibility.OUT_OF_FRAME.value)), (
                f"{view.value}: {landmark_id} is positioned but "
                f"{twin} is neither positioned nor explicitly absent")


@pytest.mark.parametrize(
    "view", [v for v in VIEW_ORDER if v not in BILATERAL_VIEWS])
def test_a_one_sided_view_emits_no_mirrored_pair(data, view):
    """`views.shows_both_sides()` is False for these, so a pair here
    would be an invention rather than a measurement."""
    block = data["views"][view.value]
    assert V.shows_both_sides(view) is False
    shown = block["shows_anatomical_side"]
    assert shown in ("L", "R")
    for landmark_id, record in block["landmarks"].items():
        side = landmark_side(landmark_id)
        if side is Side.CENTRE or record["u"] is None:
            continue
        assert side.value == shown, (
            f"{view.value} shows only the character's {shown} side but "
            f"positions {landmark_id}")


def test_the_shown_side_matches_the_measured_facing(data):
    """Sides in a one-sided view are derived from pixels, not asserted.

    A subject facing the viewer's right presents their RIGHT side —
    forced by `viewer_side_of`, since yawing the head toward its own
    left swings the nose to the viewer's right and that same side away
    from the camera.
    """
    for view in VIEW_ORDER:
        block = data["views"][view.value]
        sign = block["facing_sign"]
        if view in BILATERAL_VIEWS:
            assert sign == 0
            assert block["shows_anatomical_side"] == "both"
        else:
            assert sign in (-1, 1)
            expected = "R" if sign > 0 else "L"
            assert block["shows_anatomical_side"] == expected


# ---------------------------------------------------------------------
# What each view is allowed to claim
# ---------------------------------------------------------------------


def test_a_profile_claims_no_lateral_extent(data):
    """A profile projects both sides onto each other and measures
    depth. A lateral number read off it would be an anterior or
    posterior contour wearing the wrong name."""
    block = data["views"][ViewId.SHEET_PROFILE.value]
    for landmark_id, record in block["landmarks"].items():
        stem = landmark_id.rsplit(".", 1)[0]
        if stem in L.LATERAL_LANDMARK_STEMS:
            assert record["u"] is None, (
                f"sheet_profile positions {landmark_id}, a lateral "
                f"extent that a profile cannot show")


def test_the_close_up_records_the_joint_over_the_left_mouth_corner(data):
    """The occluder the brief calls out, recorded on the side the
    PIXELS put it — the character's LEFT, i.e. the VIEWER's right."""
    records = data["views"][ViewId.SHEET_CLOSEUP.value]["landmarks"]
    occluded_corner = records["mouth_corner.L"]
    clear_corner = records["mouth_corner.R"]
    assert occluded_corner["visibility"] in (
        Visibility.PARTIAL.value, Visibility.OCCLUDED.value)
    assert clear_corner["visibility"] == Visibility.VISIBLE.value
    if occluded_corner["u"] is not None:
        assert occluded_corner["u"] > clear_corner["u"]


def test_the_lateral_cranium_is_recorded_as_unmeasurable(data):
    """`skull_side` has no pixel anywhere on this sheet: the ear base
    covers it in every view. Recorded rather than approximated, so no
    downstream lane can grade a head on a width nobody measured."""
    for view in VIEW_ORDER:
        records = data["views"][view.value]["landmarks"]
        for side in ("L", "R"):
            record = records[f"skull_side.{side}"]
            assert record["u"] is None
            assert record["confidence"] == Confidence.UNKNOWN.value


# ---------------------------------------------------------------------
# Digest and tamper-resistance
# ---------------------------------------------------------------------


def test_the_digest_is_deterministic_across_two_loads():
    first = L.load_landmarks()
    second = L.load_landmarks()
    assert L.landmarks_digest(first) == L.landmarks_digest(second)
    assert first["digest"] == L.landmarks_digest(first)
    assert first == second


def test_the_digest_excludes_itself(data):
    """Otherwise the stored digest could never be recomputed."""
    payload = {k: v for k, v in data.items() if k != "digest"}
    assert L.landmarks_digest(payload) == data["digest"]


def test_loading_refuses_a_file_whose_digest_does_not_match(
        data, tmp_path):
    tampered = json.loads(json.dumps(data))
    view = ViewId.SHEET_CLOSEUP.value
    tampered["views"][view]["landmarks"]["eye_centre.L"]["u"] = 0.5
    path = tmp_path / "tampered.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AnnotationError, match="digest"):
        L.load_landmarks(path)


def test_loading_refuses_an_occluded_point_given_a_coordinate(
        data, tmp_path):
    """The contract, not the file, decides what a record may say."""
    tampered = json.loads(json.dumps(data))
    view = ViewId.SHEET_PROFILE.value
    record = tampered["views"][view]["landmarks"]["skull_side.R"]
    record["u"], record["v"] = 0.4, 0.4
    path = tmp_path / "invented.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AnnotationError):
        L.load_landmarks(path)


def test_loading_refuses_data_bound_to_a_different_crop(data, tmp_path):
    tampered = json.loads(json.dumps(data))
    tampered["views"][ViewId.SHEET_FRONT.value]["crop"]["x0"] += 5
    path = tmp_path / "recropped.json"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AnnotationError, match="crop"):
        L.load_landmarks(path)


def test_the_data_is_bound_to_the_sheet_it_was_measured_from(data):
    assert data["sheet"]["sha256"] == V.SHEET_SHA256
    assert data["sheet"]["size"] == list(V.SHEET_SIZE)


# ---------------------------------------------------------------------
# Coverage — reported, and reported honestly
# ---------------------------------------------------------------------


def test_every_region_has_a_usable_landmark_somewhere(data):
    report = L.coverage(data)
    assert report["uncovered_regions"] == [], (
        f"no usable landmark anywhere for {report['uncovered_regions']}")


def test_coverage_counts_only_positioned_points(data):
    report = L.coverage(data)
    for view in VIEW_ORDER:
        block = report["per_view"][view.value]
        records = data["views"][view.value]["landmarks"]
        expected = sum(1 for r in records.values() if usable_landmark(r))
        assert block["usable"] == expected
        assert block["usable"] + block["recorded_absent"] == len(LANDMARKS)


def test_nothing_is_positionable_yet_left_unplaced(data):
    """A VISIBLE record with no coordinate would be a slot somebody
    started and abandoned."""
    report = L.coverage(data)
    for view in VIEW_ORDER:
        assert report["per_view"][view.value][
            "positionable_but_unplaced"] == []


def test_the_close_up_is_the_densest_view(data):
    """It is the highest-resolution view, so if any other view is
    denser something has been invented where the pixels are worst."""
    report = L.coverage(data)["per_view"]
    close_up = report[ViewId.SHEET_CLOSEUP.value]["usable"]
    for view in VIEW_ORDER:
        assert report[view.value]["usable"] <= close_up


def test_the_one_sided_views_are_sparser_than_the_frontal_ones(data):
    report = L.coverage(data)["per_view"]
    for one_sided in (ViewId.SHEET_PROFILE, ViewId.SHEET_THREE_QUARTER):
        for frontal in BILATERAL_VIEWS:
            assert (report[one_sided.value]["usable"]
                    < report[frontal.value]["usable"])


# ---------------------------------------------------------------------
# The stored data really is what the sheet produces
# ---------------------------------------------------------------------


def test_the_eyes_are_re_derivable_from_the_sheet(data):
    """Re-runs the eye search against the reference pixels.

    Only SHEET_FRONT, the smallest crop, so the check stays cheap while
    still exercising the real path: verify the sheet, threshold it,
    seal the mask, find the mirror-symmetric green pair. If the stored
    file and the sheet ever part company this fails.
    """
    view = ViewId.SHEET_FRONT
    pair = L._eye_pair(view)
    assert pair is not None, "the symmetric green pair was not found"
    viewer_left, viewer_right = pair
    records = data["views"][view.value]["landmarks"]
    box = V.view_crop(view)
    for blob, side in ((viewer_left, Side.RIGHT),
                       (viewer_right, Side.LEFT)):
        stored = records[f"eye_centre.{side.value}"]
        expected_u = blob["cx"] / box["width"]
        expected_v = blob["cy"] / box["height"]
        assert abs(stored["u"] - expected_u) < 1e-9
        assert abs(stored["v"] - expected_v) < 1e-9


def test_the_tiara_gems_are_not_mistaken_for_eyes():
    """The green trap, tested directly.

    The gems are MORE saturated than the eyes, so any hue threshold
    returns them. What rejects them is that they sit near the midline
    and are stacked vertically rather than being a distant symmetric
    pair.
    """
    view = ViewId.SHEET_FRONT
    blobs = L._green_blobs(view)
    assert len(blobs) > 2, (
        "the test is vacuous unless the gems are actually found")
    pair = L._eye_pair(view)
    chosen = {(round(b["cx"], 3), round(b["cy"], 3)) for b in pair}
    mask = L.anatomy_mask(view)
    xs = mask.any(axis=0).nonzero()[0]
    midline = (float(xs.min()) + float(xs.max())) / 2.0
    for blob in blobs:
        key = (round(blob["cx"], 3), round(blob["cy"], 3))
        if key in chosen:
            continue
        assert abs(blob["cx"] - midline) < 0.15 * (xs.max() - xs.min()), (
            "a rejected blob sat far off the midline, so the pair "
            "selection may have picked the wrong two")


def test_the_backdrop_threshold_is_the_one_that_was_verified():
    """Pinned because every mask here depends on it, and the sweep that
    justified it lives in the module docstring, not in a memory."""
    assert L.BACKDROP_THRESHOLD == 0.12
    assert L.BRIDGE_RADIUS == 1


def test_asking_a_one_sided_view_which_side_is_on_the_left_refuses():
    """Answering would invite exactly the mirror error rule 2 names."""
    for view in (ViewId.SHEET_PROFILE, ViewId.SHEET_THREE_QUARTER):
        with pytest.raises(AnnotationError):
            L._side_at_viewer_left(view)


# ---------------------------------------------------------------------
# Rights
# ---------------------------------------------------------------------


def test_only_the_authorised_sheet_is_ever_read(data):
    """`EXCLUDED_FROM_DESIGN_TARGET` art must not appear on any path."""
    assert data["sheet"]["path"] == V.SHEET_RELATIVE
    source = Path(L.__file__).read_text(encoding="utf-8")
    assert "9eac8bff" not in source
    assert "graffiti" not in source.lower() or \
        "EXCLUDED_FROM_DESIGN_TARGET" in source
