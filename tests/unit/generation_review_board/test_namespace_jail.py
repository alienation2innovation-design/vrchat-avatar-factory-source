"""`pose_cameras.json` is never written, and neither is anything else
outside this lane's namespace.

The frozen renderer's whole correctness argument is that it consumes an
ACCEPTED camera file and refuses to refit it. This lane derives a second
camera, which is the one change that could quietly destroy that
argument -- so the file is protected by a jail every write goes through,
by name and by namespace, and the jail is tested from both sides.
"""

from __future__ import annotations

import pytest

from afgen_review_board_support import (ACCEPTED_CAMERA_PATH, RB,
                                        functions_containing_writes,
                                        sha256)


def test_the_accepted_camera_file_is_refused_by_name(tmp_path):
    with pytest.raises(RB.ReviewBoardRefused) as excinfo:
        RB.guard_write(ACCEPTED_CAMERA_PATH, tmp_path)
    assert "pose_cameras.json" in str(excinfo.value)


def test_a_path_outside_the_namespace_is_refused(tmp_path):
    outside = tmp_path.parent / "elsewhere" / "board.png"
    with pytest.raises(RB.ReviewBoardRefused):
        RB.guard_write(outside, tmp_path)


def test_a_traversal_out_of_the_namespace_is_refused(tmp_path):
    with pytest.raises(RB.ReviewBoardRefused):
        RB.guard_write(tmp_path / ".." / "escaped.png", tmp_path)


def test_a_path_inside_the_namespace_is_allowed_and_its_parent_made(
        tmp_path):
    target = RB.guard_write(tmp_path / "a" / "b" / "c.png", tmp_path)
    assert target.parent.is_dir()
    assert target.parent.parent.name == "a"


def test_every_write_in_the_module_goes_through_the_jail(module):
    """Read as CODE, not as text. A substring search cannot tell a call
    from a comment explaining why the call is not made, and this
    module's docstring names the very file it must never write."""
    allowed = {
        "write_json", "write_text", "write_png",
        "render_shots",         # np.savez onto a guard_write() result
        "_render_in_blender",   # the child, into the dir the parent guarded
    }
    writers = functions_containing_writes(module)
    assert writers <= allowed
    # ...and the scan is not vacuous: it does find every wrapper.
    assert {"write_text", "write_png", "write_json"} <= writers


def test_the_accepted_camera_file_survives_a_full_build(tmp_path,
                                                        module):
    """The end-to-end proof: build every board and every camera, then
    show the measurement frame is byte-identical."""
    from factory.rc1g import posecamera

    before = sha256(ACCEPTED_CAMERA_PATH)
    before_digest = posecamera.verify_file_digest()

    module.run(tmp_path / "ns", render=False,
               views=["sheet_front"])

    assert sha256(ACCEPTED_CAMERA_PATH) == before
    assert posecamera.verify_file_digest() == before_digest


def test_a_full_build_writes_only_inside_its_namespace(tmp_path,
                                                       module):
    outside = tmp_path / "outside.txt"
    outside.write_text("untouched", encoding="utf-8")
    namespace = tmp_path / "ns"

    module.run(namespace, render=False, views=["sheet_front"])

    assert outside.read_text(encoding="utf-8") == "untouched"
    written = {path for path in tmp_path.rglob("*") if path.is_file()}
    assert written - {outside} != set()
    for path in written - {outside}:
        assert namespace.resolve() in path.resolve().parents


def test_the_manifest_states_the_file_was_not_written(tmp_path,
                                                      module):
    from factory.rc1g import posecamera

    manifest = module.run(tmp_path / "ns", render=False,
                          views=["sheet_front"])
    assert manifest["accepted_camera_file_written"] is False
    assert manifest["refitted_accepted_cameras_used"] is False
    assert manifest["review_fit_cameras_promoted"] is False
    assert manifest["accepted_camera_file_digest"] == \
        posecamera.verify_file_digest()
    # The brief asks for the digest BEFORE and AFTER, and for the two
    # to be shown equal rather than asserted equal in prose.
    assert manifest["accepted_camera_file_digest_before_this_run"] == \
        manifest["accepted_camera_file_digest"]
    assert manifest["accepted_camera_file_digest_unchanged"] is True
