"""The one thing that makes a DERIVED camera trustworthy.

An accepted camera is trusted because it was calibrated and accepted. A
camera this lane worked out for itself has no such standing, so it
earns its place a different way: the picture Blender produces through
it has to reproduce the projection this module computed for the same
mesh through the same camera. If those disagree, the arithmetic is
wrong and every board is wrong with it.

Marked `blender` and SKIPPED when the pinned executable is absent --
never faked, never forced.
"""

from __future__ import annotations

import pytest

from afgen_review_board_support import RB


pytestmark = pytest.mark.blender


#: Below this the render and the projection are not describing the same
#: silhouette. Measured on the tracked fixture and on both N1
#: candidates at 0.998 or better in every view and every band, so the
#: floor is not tight against the evidence.
MIN_AGREEMENT = 0.99


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, request):
    namespace = tmp_path_factory.mktemp("render") / "ns"
    return namespace, RB.run(namespace, render=True,
                             views=["sheet_front"])


def test_the_render_reproduces_the_projection_through_every_band(
        rendered):
    _, manifest = rendered
    for key, views in manifest["render_agreement"].items():
        for view, bands in views.items():
            assert set(bands) == set(RB.BAND_ORDER)
            for band, check in bands.items():
                assert check["iou_vs_analytic"] >= MIN_AGREEMENT, (
                    key, view, band, check["iou_vs_analytic"])


def test_the_agreement_check_says_what_it_is_not(rendered):
    _, manifest = rendered
    sample = next(iter(next(iter(
        manifest["render_agreement"].values())).values()))
    for band, check in sample.items():
        assert "NOT a similarity score" in check["what_it_is_not"]


def test_the_silhouette_came_from_alpha_and_the_film_was_transparent(
        rendered):
    """The Workbench background is NOT `world.color`: it paints a
    vertical gradient (0.377 luma at the top, 0.427 at the bottom), so
    a luma threshold cannot cut a silhouette out of it. That cost this
    project real time once already."""
    _, manifest = rendered
    film = manifest["render_meta"]["film"]
    assert "film_transparent=True" in film
    assert "ALPHA" in film
    assert manifest["render_meta"]["beautified"] is False


def test_the_child_process_read_no_camera_file(rendered):
    """The frozen renderer hands Blender a camera FILE. This one hands
    it camera RECORDS, because a per-candidate fit is a different
    camera per column and per view."""
    _, manifest = rendered
    assert "No camera file is read" in \
        manifest["render_meta"]["cameras_came_from"]


def test_the_render_paths_are_names_and_never_absolute(rendered):
    namespace, manifest = rendered
    for key, shots in manifest["render_meta"]["renders"].items():
        for shot_id, shot in shots.items():
            assert "/" not in shot["path"]
            assert "\\" not in shot["path"]
            assert (namespace / "renders" / shot["path"]).is_file()


def test_the_boards_on_disk_match_their_recorded_digests(rendered):
    from factory.rc1.contracts import file_digest

    namespace, manifest = rendered
    for group in manifest["boards"].values():
        for entry in group.values():
            path = namespace / entry["path"]
            assert path.is_file()
            assert file_digest(path) == entry["digest"]
    sheet = manifest["champion_pick"]["contact_sheet"]
    assert file_digest(namespace / sheet["path"]) == sheet["digest"]
