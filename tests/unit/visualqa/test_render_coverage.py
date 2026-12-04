"""Negative fixtures for `factory.visualqa.rendercoverage`.

Every case here is something that PASSED. The H4 v3 wrist packet was
green on every numeric gate it had, and an independent visual
inspection then found views named `full_arm` that omit the shoulder,
before/after boards that are effectively blank, and blank white wrist
adapters. Each of those is reproduced below as a fixture that WOULD
have passed, asserted to fail now.

A positive test passes just as happily against a reader that believes
everything it sees, which is why the accepting cases here exist only as
BOUNDARIES -- the one framing that genuinely does cover the arm, and
the one render that genuinely shows a subject. Without them a check
that refuses everything would look identical to a check that works.

REAL_CAMERA and REAL_LANDMARKS are the recorded H4 v3 right-side board,
not invented numbers. The camera block is copied from
`builds/_lead/h4-board-v3/right-after/board.json`; the landmarks are
the same rig's rest-pose bone heads, and three of them were
independently re-derived from the board's own framing centres before
being used (see the module comment on REAL_LANDMARKS). Nothing in this
file reads a path under `builds/`.
"""
from __future__ import annotations

import hashlib
import struct
import zlib

import numpy as np
import pytest

from factory.rc1.pngio import read_png, write_png
from factory.visualqa.rendercoverage import (
    VIEW_CLAIMS,
    camera_frame,
    claims_for,
    coverage_refusals,
    emptiness_refusals,
    measure_emptiness,
    normalise_view_name,
)

# The `full_arm` camera exactly as `wrist_attachment_board.py` recorded
# it: framing centre `(low_head + hand_tail) * 0.5` and the CONSTANT
# span of 0.42 that `spans["arm"]` supplies.
REAL_CAMERA = {
    "direction": [0.0, -1.0, 0.0],
    "framing": "arm",
    "location": [-0.699200034, -1.452845097, 1.196238518],
    "ortho_scale": 0.419999987,
    "resolution": [1400, 1400],
    "rotation_euler": [1.57079649, -0.0, 0.0],
    "shading": "SINGLE",
    "target": [-0.699200034, -0.052845161, 1.196238518],
}

# Rest-pose world positions on the same right arm.
#
# `elbow`, `wrist` and `shoulder` are ALSO derivable from the board's
# own three framing centres, and were checked that way before being
# trusted: `arm` minus `hand` gives (low_head - hand_head) / 2, whose
# length is 257.4516 mm -- the recorded `lower_arm_mm` to four decimals
# -- and `seam = hand_head - limb * 0.023` then pins hand_head. The
# reconstruction reproduces these coordinates exactly, so the board and
# the rig record agree and neither is being taken on trust.
REAL_LANDMARKS = {
    "shoulder": [-0.205450, 0.052619, 1.196239],   # RightUpperArm head
    "elbow": [-0.513172, -0.013110, 1.196239],     # RightLowerArm head
    "wrist": [-0.764944, -0.066888, 1.196239],     # RightHand head
    "fingertip": [-0.924346, -0.126980, 1.198854],  # RightMiddleDistal head
}


def _reasons(refusals, needle):
    return [r for r in refusals if needle in r]


# --------------------------------------------------------------------
# COVERAGE -- the naming defect
# --------------------------------------------------------------------

def test_real_h4_full_arm_camera_does_not_cover_the_shoulder():
    """THE SHIPPED CAMERA. It passed; it does not reach the shoulder.

    Nothing about this fixture is hypothetical. These are the numbers
    the H4 v3 board wrote for itself while every gate it had was green.
    """
    out = coverage_refusals("full_arm", REAL_CAMERA,
                            VIEW_CLAIMS["full_arm"], REAL_LANDMARKS)

    assert out, "the recorded H4 v3 full_arm camera must not pass"
    shoulder = _reasons(out, "shoulder")
    assert len(shoulder) == 1, out
    assert "outside the frame" in shoulder[0]
    # 493.750 mm of offset against a 209.9999935 mm half-extent.
    assert "283.7" in shoulder[0], shoulder[0]


def test_real_h4_full_arm_camera_also_misses_the_fingertip():
    """The same camera, the other end. 15.15 mm short."""
    out = coverage_refusals("full_arm", REAL_CAMERA,
                            VIEW_CLAIMS["full_arm"], REAL_LANDMARKS)
    fingertip = _reasons(out, "fingertip")
    assert len(fingertip) == 1, out
    assert "15.1" in fingertip[0], fingertip[0]


def test_real_h4_full_arm_camera_does_cover_the_wrist_and_elbow():
    """The boundary that keeps the negative honest.

    The elbow clears the frame edge by 23.97 mm and the wrist by
    144.26 mm. A check that refused all four regions would satisfy the
    two tests above while measuring nothing, so the two regions the
    camera really does cover must NOT be refused.
    """
    out = coverage_refusals("full_arm", REAL_CAMERA,
                            VIEW_CLAIMS["full_arm"], REAL_LANDMARKS)
    assert _reasons(out, "elbow") == []
    assert _reasons(out, "wrist") == []


def test_a_correctly_framed_full_arm_camera_is_accepted():
    """The repair, so the refusal above is a measurement not a verdict.

    Same direction and same roll, re-centred on the shoulder/fingertip
    midpoint with a span that actually spans them. If this did not pass,
    the check would be refusing the name rather than the framing.
    """
    shoulder = np.array(REAL_LANDMARKS["shoulder"])
    fingertip = np.array(REAL_LANDMARKS["fingertip"])
    centre = (shoulder + fingertip) * 0.5
    span = float(abs(shoulder[0] - fingertip[0])) * 1.06

    camera = dict(REAL_CAMERA)
    camera["target"] = [float(x) for x in centre]
    camera["ortho_scale"] = span

    assert coverage_refusals("full_arm", camera, VIEW_CLAIMS["full_arm"],
                             REAL_LANDMARKS) == []


def test_the_shipped_camera_still_passes_a_close_up_claim():
    """A second boundary: the same camera under a name it can honour.

    `wrist_close` claims only the wrist, and this camera covers the
    wrist. The defect is the NAME, and this proves the check is reading
    the name rather than disliking the camera.
    """
    assert coverage_refusals("wrist_close", REAL_CAMERA,
                             VIEW_CLAIMS["wrist_close"],
                             REAL_LANDMARKS) == []


def test_a_textured_twin_is_held_to_the_same_claim():
    """`full_arm_textured` is the SAME camera, rendered twice.

    Letting the clay half be checked and the textured half through
    unchecked would halve the gate for no reason.
    """
    out = coverage_refusals("full_arm_textured", REAL_CAMERA, None,
                            REAL_LANDMARKS)
    assert _reasons(out, "shoulder"), out
    assert _reasons(out, "UNCLAIMED") == [], out


def test_an_unknown_view_name_is_unclaimed_not_passed():
    """A name nobody wrote down must not return a clean pass.

    The failure mode this guards is the quiet one: a name with no entry
    in VIEW_CLAIMS has nothing to check against, and a check with
    nothing to check must not return an empty list -- an empty list is
    what authorises the next step.
    """
    out = coverage_refusals("mystery_angle", REAL_CAMERA, None,
                            REAL_LANDMARKS)
    assert out, "an unclaimed name must not return a clean pass"
    assert _reasons(out, "UNCLAIMED"), out


@pytest.mark.parametrize("view", ["rest", "flexion", "extension", "rotation"])
def test_the_deformation_views_are_claimed_not_unclaimed(view):
    """FOUR OF FIFTEEN H4 VIEWS WERE OUTSIDE THE CHECK ENTIRELY.

    The first VIEW_CLAIMS left the pose views out, reasoning that a
    name like `flexion` promises a pose and not a region. They are
    `radial`'s camera at `radial`'s framing with the Hand bone rotated,
    they are the frames a reviewer reads the deformation from, and a
    deformation view that misses the fingertips is the same defect as
    `full_arm` missing the shoulder. Reported UNCLAIMED, they could
    never fail for it.
    """
    assert VIEW_CLAIMS[view] == ("wrist", "fingertip")
    out = coverage_refusals(view, REAL_CAMERA, None, REAL_LANDMARKS)
    assert _reasons(out, "UNCLAIMED") == [], out


def test_a_pose_view_can_still_fail_coverage():
    """Claimed is not the same as passing, or the entry buys nothing.

    The `seam_close_up` camera -- 75 mm of ortho scale -- under a
    deformation view's name must refuse the fingertip it now claims.
    """
    tight = dict(REAL_CAMERA)
    tight["target"] = [-0.742451191, -0.062083531, 1.196238518]
    tight["ortho_scale"] = 0.075000003
    out = coverage_refusals("flexion", tight, None, REAL_LANDMARKS)
    assert _reasons(out, "fingertip"), out


@pytest.mark.parametrize("twin,base", [
    ("full_arm_textured", "full_arm"),
    ("three_quarter_textured", "three_quarter"),
    ("textured_three_quarter", "three_quarter"),
    ("radial_textured", "radial"),
    ("seam_close_up_textured", "seam_close_up"),
])
def test_a_shading_twin_inherits_its_clay_twins_claim(twin, base):
    """The twins are NOT separate VIEW_CLAIMS entries, and must not be.

    Both halves of a matched pair come from the SAME camera in the same
    run. Duplicating the entry would let the two drift apart, and a
    clay view held to the shoulder while its textured twin was not is
    exactly the half-covered gate this module exists to close. So the
    table stays single-sourced and `normalise_view_name` does the work
    -- which only holds if it is pinned.
    """
    assert twin not in VIEW_CLAIMS
    assert normalise_view_name(twin) == base
    assert claims_for(twin) == VIEW_CLAIMS[base]
    assert _reasons(coverage_refusals(twin, REAL_CAMERA, None,
                                      REAL_LANDMARKS), "UNCLAIMED") == []


@pytest.mark.parametrize("view", ["anterior", "posterior", "lateral_left",
                                  "lateral_right", "dorsal_high"])
def test_the_remaining_board_names_are_claimed(view):
    """Names the generators emit. An emitted name with no claim is a
    view that can never be measured against what it promises."""
    assert VIEW_CLAIMS[view]
    assert _reasons(coverage_refusals(view, REAL_CAMERA, None,
                                      REAL_LANDMARKS), "UNCLAIMED") == []


def test_a_missing_landmark_is_refused_never_passed():
    """The cheapest way to make a coverage check green.

    Drop the landmark it would have failed on. Here the shipped camera
    is handed landmarks with no shoulder in them: the shoulder refusal
    must survive, changed in wording but not in verdict.
    """
    without_shoulder = {k: v for k, v in REAL_LANDMARKS.items()
                        if k != "shoulder"}
    out = coverage_refusals("full_arm", REAL_CAMERA,
                            VIEW_CLAIMS["full_arm"], without_shoulder)
    shoulder = _reasons(out, "shoulder")
    assert len(shoulder) == 1, out
    assert "no landmark was supplied" in shoulder[0]


def test_no_landmarks_at_all_raises():
    """Not a mapping at all is a caller bug, not a subject defect."""
    with pytest.raises(TypeError):
        coverage_refusals("full_arm", REAL_CAMERA, VIEW_CLAIMS["full_arm"],
                          None)


def test_depth_along_the_view_direction_is_not_a_bound():
    """AN ORTHO CAMERA HAS NO DEPTH BOUND, and using one passes all.

    The shipped `full_arm` camera looks along -Y and every landmark on
    this arm sits within a few centimetres of the target in Y. A check
    that bounded depth as well as the imaged plane would be doing most
    of its work on that harmless coordinate and would never reach the
    283.75 mm that actually decides. Here the wrist is pushed 5 metres
    along the view direction -- ten times the ortho scale -- and must
    still read as covered, because its projection has not moved.
    """
    far = dict(REAL_LANDMARKS)
    far["wrist"] = [REAL_LANDMARKS["wrist"][0],
                    REAL_LANDMARKS["wrist"][1] - 5.0,
                    REAL_LANDMARKS["wrist"][2]]

    assert coverage_refusals("wrist_close", REAL_CAMERA,
                             VIEW_CLAIMS["wrist_close"], far) == []

    # And the same point, moved the same distance IN THE IMAGED PLANE,
    # is refused -- so the acceptance above is about the axis, not about
    # the check being asleep.
    sideways = dict(REAL_LANDMARKS)
    sideways["wrist"] = [REAL_LANDMARKS["wrist"][0],
                         REAL_LANDMARKS["wrist"][1],
                         REAL_LANDMARKS["wrist"][2] + 5.0]
    assert coverage_refusals("wrist_close", REAL_CAMERA,
                             VIEW_CLAIMS["wrist_close"], sideways) != []

    # AND THE SAME ON THE ROLL-UNKNOWN PATH. Projecting onto the
    # camera's right/up basis discards the depth coordinate whether or
    # not anyone meant it to, so the assertions above hold even in a
    # build that forgot to strip it. The inscribed-disc fallback takes
    # the LENGTH of the in-plane offset, and there an unstripped depth
    # component really does decide -- 5 metres of it against a 210 mm
    # half-extent. This is the branch where the stripping is load
    # bearing, so this is where it has to be pinned.
    roll_unknown = dict(REAL_CAMERA)
    roll_unknown["rotation_euler"] = [0.0, 0.0, 0.0]  # contradicts direction
    assert camera_frame(roll_unknown) is None
    assert coverage_refusals("wrist_close", roll_unknown,
                             VIEW_CLAIMS["wrist_close"], far) == []


def test_a_malformed_camera_refuses_without_inventing_coverage():
    """A zero ortho_scale must not report per-region distances.

    Reporting "the shoulder is 283 mm outside" off a camera record
    already known to be broken is manufacturing evidence.
    """
    broken = dict(REAL_CAMERA)
    broken["ortho_scale"] = 0.0
    out = coverage_refusals("full_arm", broken, VIEW_CLAIMS["full_arm"],
                            REAL_LANDMARKS)
    assert _reasons(out, "ortho_scale"), out
    assert _reasons(out, "outside the frame") == [], out


def test_a_camera_whose_rotation_contradicts_its_direction_is_not_trusted():
    """The record contradicts itself, so the roll is unknown.

    Falling back to the inscribed disc under-reports coverage; silently
    keeping the contradictory euler would have rotated the window.
    """
    contradictory = dict(REAL_CAMERA)
    contradictory["rotation_euler"] = [0.0, 0.0, 0.0]  # looks along +Z
    out = coverage_refusals("full_arm", contradictory,
                            VIEW_CLAIMS["full_arm"], REAL_LANDMARKS)
    assert _reasons(out, "inscribed disc"), out


def test_the_claims_table_and_the_caller_may_not_diverge():
    """A caller that quietly narrows the claim is refused.

    Requiring only the wrist of a view called `full_arm` is exactly the
    defect, expressed in code instead of in a camera.
    """
    out = coverage_refusals("full_arm", REAL_CAMERA, ["wrist"],
                            REAL_LANDMARKS)
    assert _reasons(out, "disagree about what this name means"), out


# --------------------------------------------------------------------
# EMPTINESS -- the blank boards and the blank white adapter
# --------------------------------------------------------------------

BOARD_GREY = (63, 63, 63)

#: The eight-byte PNG signature, spelled out here rather than imported
#: from `pngio`'s private constant so the fixture writer below does not
#: share a definition with the reader it is meant to check.
PNG_SIGNATURE = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])


def _write(path, array):
    """An 8-bit RGB PNG through the repo's own deterministic writer.

    NOT Pillow. `test_discipline.py` allows `factory.visualqa` numpy,
    `factory` and a stdlib set and no more, on the grounds that the
    installed dependency set is numpy and trimesh -- and a fixture
    written with a library the module under test may not import is a
    fixture that proves nothing about the module. `write_png` pins its
    compression, so identical pixels give identical bytes; the
    byte-independence test below has to break that on purpose.
    """
    return write_png(path, np.rint(array).astype(np.uint8))


def _write_rgba(path, array):
    """An 8-bit RGBA PNG, hand-assembled on zlib and struct.

    `write_png` deliberately writes only greyscale and RGB, and the
    alpha branch of the emptiness check needs a transparent render to
    exercise. Filter type 0 on every scanline, which is all a fixture
    needs.
    """
    array = np.rint(array).astype(np.uint8)
    height, width = array.shape[:2]
    rows = np.zeros((height, width * 4 + 1), dtype=np.uint8)
    rows[:, 1:] = array.reshape(height, width * 4)

    def chunk(kind, payload):
        return (struct.pack(">I", len(payload)) + kind + payload
                + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF))

    path.write_bytes(
        PNG_SIGNATURE
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows.tobytes(), 6))
        + chunk(b"IEND", b""))
    return path


def _respell(source, destination, note):
    """The same PIXELS in different BYTES.

    An ancillary tEXt chunk is spliced in after the IHDR. A PNG decoder
    must ignore it, so the pixels are bit-identical while the file
    length and every digest of it change -- which is the whole point:
    this is the board where 7 of 24 frames were pixel-identical and all
    120 files had distinct sha256s.
    """
    data = source.read_bytes()
    cut = 8 + 8 + 13 + 4  # signature + IHDR length/kind + IHDR + CRC
    payload = b"af_note" + bytes([0]) + note.encode("ascii")
    text = (struct.pack(">I", len(payload)) + b"tEXt" + payload
            + struct.pack(">I", zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF))
    destination.write_bytes(data[:cut] + text + data[cut:])
    return destination


def _blank(size=256, colour=BOARD_GREY):
    return np.tile(np.array(colour, dtype=np.uint8), (size, size, 1))


def _shaded_subject(size=256, colour=BOARD_GREY, radius=0.32,
                    low=40.0, high=230.0):
    """A grey field with one shaded blob in it: a plausible render."""
    field = _blank(size, colour).astype(np.float64)
    ys, xs = np.mgrid[0:size, 0:size]
    u = (xs - size / 2.0) / size
    v = (ys - size / 2.0) / size
    r = np.sqrt(u * u + v * v)
    inside = r < radius
    shade = low + (high - low) * (1.0 - r / radius)
    for c in range(3):
        field[..., c] = np.where(inside, shade, field[..., c])
    return field


def test_an_all_background_board_is_refused_for_emptiness(tmp_path):
    """THE BLANK BEFORE/AFTER BOARD. Valid PNG, plausible size, no subject."""
    path = _write(tmp_path / "blank.png", _blank())
    out = emptiness_refusals(path)

    assert out, "an empty grey field must not pass"
    assert _reasons(out, "effectively blank"), out
    assert _reasons(out, "UNMEASURABLE"), out


def test_a_near_uniform_subject_is_refused_for_no_readable_form(tmp_path):
    """THE BLANK WHITE ADAPTER. A subject is in frame and reads as nothing.

    This is the case a whole-frame luminance measurement passes: white
    against board grey has a span of about 190. The subject's OWN span
    is zero, and that is what the reviewer cannot read.
    """
    flat = _blank().astype(np.float64)
    flat[64:192, 64:192] = 255.0
    path = _write(tmp_path / "flat_white.png", flat)

    measured = measure_emptiness(path)
    assert measured["subject_fraction"] > 0.02, measured
    assert measured["frame_luminance_span"] > 100.0, measured

    out = emptiness_refusals(path)
    assert _reasons(out, "no readable form"), out
    assert _reasons(out, "effectively blank") == [], out


def test_a_normal_render_is_accepted(tmp_path):
    """The boundary. A shaded blob on board grey must pass cleanly."""
    path = _write(tmp_path / "normal.png", _shaded_subject())
    assert emptiness_refusals(path) == []


def test_a_subject_just_under_the_area_floor_is_refused(tmp_path):
    """A tiny subject in a huge frame is still a blank board.

    A 24x24 blob in 256x256 is 0.88% of the frame -- under the 2%
    floor -- and carries plenty of luminance span, so only the area
    refusal may fire.
    """
    field = _blank().astype(np.float64)
    field[120:144, 120:144] = np.linspace(20, 240, 24).reshape(1, 24, 1)
    path = _write(tmp_path / "speck.png", field)

    out = emptiness_refusals(path)
    assert _reasons(out, "effectively blank"), out
    assert _reasons(out, "no readable form") == [], out


def test_a_transparent_render_with_no_subject_is_refused(tmp_path):
    """The alpha half. film_transparent boards have no grey to mode."""
    path = _write_rgba(tmp_path / "transparent_empty.png",
                       np.zeros((256, 256, 4), dtype=np.uint8))

    measured = measure_emptiness(path)
    assert measured["basis"] == "alpha", measured
    assert _reasons(emptiness_refusals(path), "effectively blank")


def test_a_white_background_board_is_not_read_as_all_subject(tmp_path):
    """The background is DETECTED, not assumed to be board grey.

    Hard-coding (63, 63, 63) would make a white-backed blank board read
    as 100% subject with a wide span, and pass.
    """
    path = _write(tmp_path / "white_blank.png", _blank(colour=(255, 255, 255)))
    out = emptiness_refusals(path)
    assert _reasons(out, "effectively blank"), out
    assert measure_emptiness(path)["background"] == [255, 255, 255]


def test_one_stray_pixel_cannot_rescue_a_flat_subject(tmp_path):
    """max-minus-min would; the 2nd-98th percentile does not.

    A single antialiased edge pixel is enough to give a flat white
    adapter a raw span of 200, and a check one pixel can flip is not a
    check.
    """
    flat = _blank().astype(np.float64)
    flat[64:192, 64:192] = 255.0
    flat[128, 128] = 0.0
    path = _write(tmp_path / "flat_plus_speck.png", flat)
    assert _reasons(emptiness_refusals(path), "no readable form")


def test_identical_pixels_with_different_bytes_give_the_same_verdict(tmp_path):
    """A PIXEL DECISION, NEVER A FILE DECISION.

    This repo has a board where 7 of 24 frames were pixel-identical
    while all 120 files differed by sha256. The two files here are the
    same blank frame written at different compression with different
    embedded text; their bytes and digests differ and their verdicts
    must not.
    """
    a = _write(tmp_path / "a.png", _blank())
    b = _respell(a, tmp_path / "b.png", "same pixels, different bytes")

    bytes_a, bytes_b = a.read_bytes(), b.read_bytes()
    assert bytes_a != bytes_b
    assert hashlib.sha256(bytes_a).hexdigest() != \
        hashlib.sha256(bytes_b).hexdigest()
    assert len(bytes_a) != len(bytes_b)

    assert np.array_equal(read_png(a), read_png(b))

    assert emptiness_refusals(a) == emptiness_refusals(b)
    for key in ("subject_pixels", "subject_fraction",
                "subject_luminance_span", "frame_luminance_span"):
        assert measure_emptiness(a)[key] == measure_emptiness(b)[key]


def test_the_same_holds_for_a_render_that_passes(tmp_path):
    """The boundary for the byte-independence claim.

    Two byte-different copies of a GOOD render must both be accepted,
    not merely agree with each other while both being refused.
    """
    a = _write(tmp_path / "good_a.png", _shaded_subject())
    b = _respell(a, tmp_path / "good_b.png", "a second copy")
    assert a.read_bytes() != b.read_bytes()
    assert np.array_equal(read_png(a), read_png(b))
    assert emptiness_refusals(a) == emptiness_refusals(b) == []


# ---------------------------------------------------------------------
# (c) close-up REGION coverage for PERSPECTIVE review cameras
# ---------------------------------------------------------------------
#
# The two blocks below are the wrist-corrected stage's own records for
# `corrected-wrist-Left-dorsal-textured.png` and
# `corrected-full-front-textured.png` (lord-z-wrist-corrected-
# 20260924T191000Z), copied as numbers; nothing here reads builds/. The
# stage writes the 85 mm LENS under `ortho_scale`; the tests add the
# explicit perspective fields the coverage reader requires.

from factory.visualqa.rendercoverage import (  # noqa: E402
    closeup_region_coverage,
    measure_emptiness_array,
    region_subject_fraction,
)

_WRIST_LEFT_DORSAL = {
    "direction": [0.0, 0.547785938, -0.836618423],
    "framing": "full",
    "location": [0.541115522, -0.296409965, 1.458876252],
    "ortho_scale": 85.0,
    "resolution": [900, 900],
    "rotation_euler": [0.57971549, -0.0, 0.0],
    "shading": "textured",
    "target": [0.541115522, 0.014002077, 0.984792411],
}
_FULL_FRONT = {
    "direction": [0.0, 0.998204947, -0.059891999],
    "framing": "full",
    "location": [0.010527502, -4.587582588, 1.314763784],
    "ortho_scale": 85.0,
    "resolution": [900, 900],
    "rotation_euler": [1.510868192, -0.0, 0.0],
    "shading": "textured",
    "target": [0.010527502, 0.008318713, 1.03900969],
}
#: The bound wrist-left loop (pre-authoring-geometry.json) moved into
#: the candidate frame: centroid + candidate_to_master_offset_m.
_WRIST_LEFT_CENTRE = [0.540689547 + 0.000426, -0.120620923 + 0.134623006,
                      0.034637418 + 0.95015502]
_WRIST_LEFT_RADIUS = 0.046778435


def _persp(block):
    return dict(block, projection="PERSP", lens_mm=block["ortho_scale"],
                sensor_width_mm=36.0, sensor_fit="AUTO")


def test_closeup__the_real_wrist_review_camera_is_a_close_up():
    refusals, measured = closeup_region_coverage(
        _persp(_WRIST_LEFT_DORSAL), _WRIST_LEFT_CENTRE, _WRIST_LEFT_RADIUS)
    assert refusals == []
    # aimed at the ring centre, so it lands mid-frame, ~39% across
    assert abs(measured["centre_px"][0] - 450) < 2
    assert abs(measured["centre_px"][1] - 450) < 2
    assert 0.35 < measured["frame_fraction"] < 0.45


def test_closeup__the_real_full_front_is_distant_and_refused():
    """The wrist IS in this frame -- and spans under 5% of it."""
    refusals, measured = closeup_region_coverage(
        _persp(_FULL_FRONT), _WRIST_LEFT_CENTRE, _WRIST_LEFT_RADIUS)
    assert 0 <= measured["centre_px"][0] < 900
    assert measured["frame_fraction"] < 0.06
    assert _reasons(refusals, "DISTANT view")


def test_closeup__ortho_scale_is_never_read_as_a_lens():
    """As recorded, the block has no projection and no lens_mm."""
    refusals, measured = closeup_region_coverage(
        _WRIST_LEFT_DORSAL, _WRIST_LEFT_CENTRE, _WRIST_LEFT_RADIUS)
    assert measured is None
    assert _reasons(refusals, "lens_mm")
    assert _reasons(refusals, "projection")


def test_closeup__a_self_contradicting_camera_is_refused():
    cam = _persp(_WRIST_LEFT_DORSAL)
    cam["direction"] = [0.0, 1.0, 0.0]
    refusals, _ = closeup_region_coverage(cam, _WRIST_LEFT_CENTRE,
                                          _WRIST_LEFT_RADIUS)
    assert _reasons(refusals, "contradicts itself")


def test_closeup__a_region_behind_the_camera_is_refused():
    cam = _persp(_WRIST_LEFT_DORSAL)
    behind = [0.541115522, -0.6, 1.9]
    refusals, measured = closeup_region_coverage(cam, behind, 0.05)
    assert measured is None and _reasons(refusals, "behind the camera")


def test_region_subject_fraction__empty_frame_has_no_subject_in_the_disc():
    frame = np.full((200, 200, 3), 63, dtype=np.uint8)
    frame[:20, :20] = 200                      # subject, but not there
    assert region_subject_fraction(frame, (100, 100), 30) == 0.0
    frame[70:130, 70:130] = 180
    assert region_subject_fraction(frame, (100, 100), 30) > 0.9


def test_measure_emptiness_array_matches_the_path_reader(tmp_path):
    subject = _shaded_subject()
    path = _write(tmp_path / "s.png", subject)
    from_path = measure_emptiness(path)
    from_array = measure_emptiness_array(read_png(path))
    assert from_path["path"] == str(path) and from_array["path"] is None
    from_path.pop("path"), from_array.pop("path")
    assert from_path == from_array
