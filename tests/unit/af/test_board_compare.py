"""Pairing two boards, and the two ways a pair lies about itself.

A before/after sheet is the artifact a visual decision gets made on, so
the two ways it can be wrong are both worth a negative fixture:

  THE CAMERA MOVED. Every camera in `wrist_attachment_board` is rebuilt
  from the subject's own armature, so "same cameras" is a property of
  the two subjects, not of the script. A board that never recorded its
  cameras cannot be shown to have matched anything -- and reading that
  silence as agreement is `record_not_live` exactly: a fact about what
  the record CONTAINS, read as a fact about what is TRUE.

  THE DIGESTS DIFFERED AND THE IMAGES DID NOT. This campaign has a
  board where 7 of 24 frames were pixel-identical while all 120 files
  differed by sha256. A comparison that answers "did it change" with a
  hash answers a different question.
"""
from __future__ import annotations

import json

import pytest

from tools.af import board_compare as BC

CAM = {
    "framing": "hand",
    "ortho_scale": 0.2,
    "location": [1.0, 2.0, 3.0],
    "rotation_euler": [0.1, 0.2, 0.3],
    "target": [0.0, 0.0, 0.0],
    "direction": [0.0, 0.0, 1.0],
    "shading": "SINGLE",
    "resolution": [1400, 1400],
}


def _board(tmp, name, cameras, subject="s.blend"):
    d = tmp / name
    d.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "af-wrist-attachment-board/1", "subject": subject}
    if cameras is not None:
        doc["cameras"] = cameras
    (d / "board.json").write_text(json.dumps(doc), encoding="utf-8")
    return d


def _png(path, colour, size=(40, 30), **save):
    from PIL import Image
    Image.new("RGB", size, colour).save(path, **save)


# --- the camera ------------------------------------------------------

@pytest.mark.record_not_live
def test_a_board_with_no_recorded_cameras_is_refused_not_assumed_matched(tmp_path):
    """The fixture that would have fooled it: two boards that look
    perfectly ordinary and simply never said where the camera was."""
    before = _board(tmp_path, "before", None)
    after = _board(tmp_path, "after", None)
    report = BC.build(before, after, tmp_path / "out", "b", "a")
    assert report["cameras"]["usable"] is False
    assert report["pairs"] == {}
    assert report["refused"], "silence was accepted as agreement"
    assert "cannot be established" in report["refused"][0]


def test_a_moved_camera_refuses_that_view_rather_than_laying_it_out(tmp_path):
    moved = dict(CAM, location=[1.0, 2.0, 3.5])
    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": moved})
    _png(before / "radial.png", (10, 10, 10))
    _png(after / "radial.png", (200, 10, 10))
    report = BC.build(before, after, tmp_path / "out", "b", "a")
    assert report["pairs"] == {}
    assert any("same camera" in r for r in report["refused"])
    assert report["cameras"]["unmatched"][0]["view"] == "radial"


def test_a_sub_micron_difference_is_still_the_same_camera(tmp_path):
    """A rebuilt armature can reproduce a bone head to the last bit or
    to the last nanometre, and a nanometre cannot move a 1400 px
    orthographic render by a pixel."""
    jittered = dict(CAM, location=[1.0, 2.0, 3.0 + 1e-10])
    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": jittered})
    _png(before / "radial.png", (10, 10, 10))
    _png(after / "radial.png", (200, 10, 10))
    report = BC.build(before, after, tmp_path / "out", "b", "a")
    assert report["cameras"]["matched"] == ["radial"]
    assert report["pairs"]["radial"]["verdict"] == "CHANGED"


def test_a_changed_shading_is_not_a_matched_camera(tmp_path):
    """Clay against textured is two treatments, not a before and an
    after -- the same mistake `s9_board` made from the other side."""
    textured = dict(CAM, shading="TEXTURE")
    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": textured})
    _png(before / "radial.png", (10, 10, 10))
    _png(after / "radial.png", (10, 10, 10))
    report = BC.build(before, after, tmp_path / "out", "b", "a")
    assert report["pairs"] == {}
    assert any("shading" in r for u in report["cameras"]["unmatched"]
               for r in u["reasons"])


def test_a_view_missing_from_one_board_is_reported_not_dropped(tmp_path):
    before = _board(tmp_path, "before", {"radial": CAM, "palm": CAM})
    after = _board(tmp_path, "after", {"radial": CAM})
    _png(before / "radial.png", (10, 10, 10))
    _png(after / "radial.png", (10, 10, 10))
    report = BC.build(before, after, tmp_path / "out", "b", "a",
                      views=["radial", "palm"])
    assert any("palm" in r for r in report["refused"])
    assert report["cameras"]["only_in_before"] == ["palm"]


# --- the pixels ------------------------------------------------------

def test_two_files_with_different_digests_can_be_the_same_image(tmp_path):
    """THE NEGATIVE THAT NAMES THE TRAP.

    Same pixels, different bytes -- here by asking the encoder for a
    different compression level, which is exactly the kind of thing a
    renderer changes between runs without being asked.
    """
    import hashlib

    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": CAM})
    _png(before / "radial.png", (123, 45, 67), compress_level=1)
    _png(after / "radial.png", (123, 45, 67), compress_level=9)
    digests = {hashlib.sha256((d / "radial.png").read_bytes()).hexdigest()
               for d in (before, after)}
    assert len(digests) == 2, (
        "this fixture needs the two files to differ as bytes; if the "
        "encoder became deterministic the trap it stands for did not")

    report = BC.build(before, after, tmp_path / "out", "b", "a")
    assert report["pairs"]["radial"]["verdict"] == "UNCHANGED"
    assert report["pairs"]["radial"]["changed_pixels"] == 0
    assert report["pairs"]["radial"]["changed_bbox"] is None


def test_a_real_difference_is_localised(tmp_path):
    from PIL import Image

    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": CAM})
    _png(before / "radial.png", (0, 0, 0))
    img = Image.new("RGB", (40, 30), (0, 0, 0))
    for x in range(5, 9):
        for y in range(11, 14):
            img.putpixel((x, y), (255, 255, 255))
    img.save(after / "radial.png")

    report = BC.build(before, after, tmp_path / "out", "b", "a")
    pair = report["pairs"]["radial"]
    assert pair["verdict"] == "CHANGED"
    assert pair["changed_pixels"] == 12
    assert pair["changed_bbox"] == [5, 11, 9, 14]
    assert (tmp_path / "out" / "radial_before_after.png").is_file()


def test_the_sheet_is_the_two_images_side_by_side(tmp_path):
    from PIL import Image

    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": CAM})
    _png(before / "radial.png", (10, 20, 30))
    _png(after / "radial.png", (40, 50, 60))
    BC.build(before, after, tmp_path / "out", "b", "a")
    sheet = Image.open(tmp_path / "out" / "radial_before_after.png")
    assert sheet.width == 80
    assert sheet.height > 30           # the label band
    assert sheet.getpixel((10, sheet.height - 5)) == (10, 20, 30)
    assert sheet.getpixel((70, sheet.height - 5)) == (40, 50, 60)


def test_differently_sized_images_are_not_differenced(tmp_path):
    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": CAM})
    _png(before / "radial.png", (0, 0, 0), size=(40, 30))
    _png(after / "radial.png", (0, 0, 0), size=(41, 30))
    report = BC.build(before, after, tmp_path / "out", "b", "a")
    assert report["pairs"]["radial"]["comparable"] is False


def test_an_unchanged_pair_exits_zero_and_says_so(tmp_path, capsys):
    before = _board(tmp_path, "before", {"radial": CAM})
    after = _board(tmp_path, "after", {"radial": CAM})
    _png(before / "radial.png", (7, 7, 7))
    _png(after / "radial.png", (7, 7, 7))
    code = BC.main(["--before", str(before), "--after", str(after),
                    "--out", str(tmp_path / "out")])
    assert code == 0
    assert "UNCHANGED views: radial" in capsys.readouterr().err


def test_a_refusal_exits_non_zero(tmp_path):
    before = _board(tmp_path, "before", None)
    after = _board(tmp_path, "after", None)
    code = BC.main(["--before", str(before), "--after", str(after),
                    "--out", str(tmp_path / "out")])
    assert code == 1
