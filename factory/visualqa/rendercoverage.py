"""Two things a review board can be objectively wrong about: what its
cameras COVER, and whether its images contain a SUBJECT.

Neither is a matter of taste, and that is the whole reason this module
exists. Gary judges appearance; nothing here approves or rejects an
appearance. What it does is refuse to let a board CLAIM something its
own recorded numbers and its own pixels contradict.

WHAT MOTIVATED IT. The H4 v3 wrist packet passed every numeric gate it
had -- one shell, zero boundary edges, zero true non-manifold edges,
every named view present on disk. An independent visual inspection then
found three defects that not one of those gates could see:

  * views named `full_arm` whose camera does not reach the shoulder.
    The recorded framing centre is `(low_head + hand_tail) * 0.5` --
    the midpoint of the ELBOW and the HAND TAIL -- with a CONSTANT
    `ortho_scale` of 0.42. On the right arm that puts the shoulder
    joint 283.75 mm outside the frame and the middle fingertip 15.15 mm
    outside it, while clearing the elbow by only 23.97 mm. A reviewer
    handed `full_arm.png` believes they have seen the shoulder. They
    have not, and the topology report agreed with them.
  * two before/after boards that were effectively blank.
  * blank white wrist adapters -- a subject IS in frame, and it carries
    no readable form at all.

The first is a NAMING defect: the name asserts coverage the camera does
not deliver. The second and third are EMPTINESS defects: the file
exists, is a valid PNG, has a plausible size and a unique digest, and
shows nothing. Both are objectively detectable from data the board
already writes, which is why they belong in a gate rather than in a
reviewer's patience.

    coverage_refusals(view_name, camera, required_regions, landmarks)
    emptiness_refusals(png_path)

Each returns EVERY reason at once, and an empty list is the only thing
that authorises the next step. There is no severity field and no
warning tier, for the same reason `factory.connector.canonical` has
none: a warning is a refusal somebody is allowed to ignore.

WHAT THIS CANNOT SEE, stated plainly so nobody reads it as more than it
is:

  * ANATOMY. A camera can cover the shoulder and the shoulder can still
    be the wrong shape. A frame can be full of subject and the subject
    can be wrong in every particular. Coverage is a precondition for a
    visual review, never a substitute for one.
  * OCCLUSION. This is a window test against POINTS. A landmark inside
    the window that is hidden behind the torso reads as covered,
    because an orthographic window says nothing about what is in front
    of what.
  * RESOLUTION. A shoulder occupying nine pixels is covered. Whether it
    is LEGIBLE is a judgement this module does not make.
  * WHETHER THE LANDMARKS ARE TRUE. The caller supplies them. If the
    rig's shoulder is in the wrong place, this agrees with the rig.
  * WHETHER THE SUBJECT IN FRAME IS THE SUBJECT CLAIMED. A board of the
    left hand rendered where the right was promised passes both checks.
    That is a provenance problem and `u0_export` owns it.

WHAT WOULD FOOL IT:

  * a view name nobody has claimed. An unknown name cannot be checked
    against anything, so it is reported as UNCLAIMED rather than
    passed -- an unchecked name must never read as a checked one.
  * a landmark set that omits the region that is missing. Absence of a
    landmark is refused for exactly this reason: the cheapest way to
    make a coverage check green is to stop supplying the landmark it
    would have failed on.
  * noise. A frame of pure sensor noise has a wide luminance span and a
    large non-background fraction, and would be accepted. Nothing here
    claims an accepted image is a GOOD image.
  * a subject rendered in exactly the background colour. It is
    invisible to a human too, so this is arguably correct, but it is
    worth naming: the emptiness test measures CONTRAST WITH THE
    BACKGROUND, not the presence of geometry.

THIS FILE IMPORTS NO `bpy`. It is the gate, and a gate that only runs
inside Blender cannot be run by a test, a reviewer, or CI.

IT IMPORTS NO PILLOW EITHER, and that is a correction rather than a
preference. The brief for this module said "numpy and PIL", and
`tests/unit/visualqa/test_discipline.py` -- committed, and not this
lane's to edit -- allows this package `numpy`, `factory` and a named
stdlib set, with the reason written out: the installed dependency set
is numpy and trimesh, and "a board composed with a library that is not
there is a board nobody can reproduce". Pillow happens to be present on
this workstation, which is exactly the condition under which that rule
gets quietly broken and the breakage only shows up somewhere else.

`factory.rc1.pngio` already decodes PNG on `zlib` and `struct` for the
AF-RC1 comparator, refusing interlaced and palette files rather than
mis-decoding them, so the pixels here come from that. The conflict is
named in the lane report; the stricter control is the one followed.
"""
from __future__ import annotations

import math

import numpy as np

from factory.rc1.pngio import alpha_channel, read_png, to_luma

__all__ = [
    "SCHEMA_VERSION",
    "VIEW_CLAIMS",
    "background_colour",
    "camera_frame",
    "claims_for",
    "closeup_region_coverage",
    "coverage_refusals",
    "emptiness_refusals",
    "emptiness_refusals_of",
    "measure_emptiness",
    "measure_emptiness_array",
    "normalise_view_name",
    "project_point",
    "region_subject_fraction",
    "subject_mask",
    "window_half_extents",
]

SCHEMA_VERSION = "af-render-coverage-1"

#: What each view NAME asserts about its own camera.
#:
#: A name in this table is a PROMISE to the reviewer, and the promise is
#: what gets checked. `full_arm` claims the whole arm -- shoulder,
#: elbow, wrist and fingertip -- because that is what a reviewer looking
#: at a file called `full_arm.png` believes they are looking at. A
#: close-up claims only its own region, which is the point of a
#: close-up; a close-up is not failed for omitting the shoulder.
#:
#: A name ABSENT from this table is reported UNCLAIMED. It is not
#: passed.
#:
#: THE POSE VIEWS ARE CLAIMED, and the reason they nearly were not is
#: worth keeping. `rest`, `flexion`, `extension` and `rotation` are
#: named for a POSE, so the first version of this table left them out
#: on the grounds that a pose name promises no region. That was wrong
#: in the direction this module exists to prevent: they are the SAME
#: camera and framing as `radial`, they are the frames a reviewer reads
#: the deformation from, and a deformation view that misses the
#: fingertips is the same defect as `full_arm` missing the shoulder.
#: Leaving them unclaimed left four of the fifteen H4 views outside the
#: only check that could catch it.
#:
#: WHAT A POSED VIEW NEEDS FROM ITS CALLER, and this is a real trap: a
#: posed frame must be checked against POSED landmarks. `flexion`
#: rotates the Hand bone 45 degrees, so the fingertip is not where the
#: rest pose left it. Handing rest landmarks to a posed view measures
#: the rest arm against the posed camera and can pass a frame whose
#: subject has swung out of it. Nothing in this module can detect that
#: substitution -- the landmarks are the caller's evidence -- so it is
#: named here instead.
VIEW_CLAIMS = {
    "full_arm":       ("shoulder", "elbow", "wrist", "fingertip"),
    "three_quarter":  ("wrist", "fingertip"),
    "radial":         ("wrist", "fingertip"),
    "seam_close_up":  ("wrist",),
    "anterior":       ("shoulder", "elbow", "wrist", "fingertip"),
    "posterior":      ("shoulder", "elbow", "wrist", "fingertip"),
    "lateral":        ("shoulder", "elbow", "wrist", "fingertip"),
    "lateral_left":   ("shoulder", "elbow", "wrist", "fingertip"),
    "lateral_right":  ("shoulder", "elbow", "wrist", "fingertip"),
    "dorsal":         ("wrist", "fingertip"),
    "dorsal_high":    ("wrist", "fingertip"),
    "palm":           ("wrist", "fingertip"),
    "shoulder_close": ("shoulder",),
    "elbow_close":    ("elbow",),
    "wrist_close":    ("wrist",),
    "cuff_close":     ("wrist",),
    # The deformation views: `radial`'s camera, four poses.
    "rest":           ("wrist", "fingertip"),
    "flexion":        ("wrist", "fingertip"),
    "extension":      ("wrist", "fingertip"),
    "rotation":       ("wrist", "fingertip"),
}

#: The shading twins are NOT listed above, on purpose.
#: `normalise_view_name` strips the treatment, so `full_arm_textured`
#: resolves to `full_arm` and inherits its claim. Duplicating the
#: entries would let the twins drift apart -- and a clay view held to
#: the shoulder while its textured twin was not is exactly the kind of
#: half-covered gate this module exists to close.

#: Shading treatments that do not change what the camera covers.
#: `full_arm` and `full_arm_textured` are rendered from the SAME camera
#: in the same run -- clay and texture -- so holding one to the claim
#: and letting the other through unchecked would be arbitrary.
_TREATMENT_SUFFIXES = ("_textured", "_texture", "_clay")
_TREATMENT_PREFIXES = ("textured_", "clay_")

#: Alpha at or below this counts as background in a transparent render.
_ALPHA_FLOOR = 8

#: Per-channel distance from the modal corner colour at which a pixel
#: stops being background in an opaque render. The boards render
#: Workbench on a flat grey near (63, 63, 63); PNG is lossless, so the
#: background is exact and this only has to survive dithering.
_BACKGROUND_TOLERANCE = 12.0


# --------------------------------------------------------------------
# small vector helpers. Kept local and elementary on purpose: numpy is
# imported for the image half, and the geometry half must stay readable
# next to the arithmetic it is asserting.
# --------------------------------------------------------------------

def _dot(a, b):
    return sum(float(x) * float(y) for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(_dot(a, a))


def _sub(a, b):
    return [float(x) - float(y) for x, y in zip(a, b)]


def _scale(a, k):
    return [float(x) * float(k) for x in a]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _is_vec3(value):
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(isinstance(x, (int, float)) and not isinstance(x, bool)
                    and math.isfinite(float(x)) for x in value))


def normalise_view_name(view_name):
    """The base view name, with any shading treatment stripped.

    `full_arm_textured` and `textured_three_quarter` are the same
    cameras as `full_arm` and `three_quarter`. Stripping the treatment
    is what stops half a matched pair from escaping its own claim.
    """
    name = str(view_name)
    for prefix in _TREATMENT_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    for suffix in _TREATMENT_SUFFIXES:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name


def claims_for(view_name):
    """The regions a view name promises, or None if nobody claimed it."""
    return VIEW_CLAIMS.get(normalise_view_name(view_name))


# --------------------------------------------------------------------
# (a) COVERAGE
# --------------------------------------------------------------------

def _euler_xyz_matrix(euler):
    """Blender's default XYZ euler, as R = Rz @ Ry @ Rx."""
    cx, sx = math.cos(euler[0]), math.sin(euler[0])
    cy, sy = math.cos(euler[1]), math.sin(euler[1])
    cz, sz = math.cos(euler[2]), math.sin(euler[2])
    rx = [[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]]
    ry = [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]]
    rz = [[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]]

    def mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
                for i in range(3)]

    return mul(rz, mul(ry, rx))


def _apply(matrix, vec):
    return [sum(matrix[i][k] * vec[k] for k in range(3)) for i in range(3)]


def camera_frame(camera):
    """The camera's (right, up) basis in the plane it images, or None.

    THE ROLL IS PART OF THE WINDOW. An orthographic camera covers a
    RECTANGLE, and a rectangle rotated about the view axis is a
    different set of points -- a landmark forty degrees round from the
    frame's own axes sits inside one and outside the other. Guessing an
    arbitrary perpendicular basis would therefore invent coverage at
    the corners, so the roll is derived from what the board actually
    recorded, in descending order of directness:

      1. an explicit `up`, if the caller supplies one;
      2. `rotation_euler`, which the board generators write. It is
         cross-checked against `direction`: if the recorded rotation
         does not look where the recorded direction says, the record
         contradicts itself and no basis is returned;
      3. Blender's `direction.to_track_quat("Z", "Y")` convention,
         which is literally what the generators call. That aligns
         camera +Z to `direction` and puts camera +Y as near world +Z
         as it can -- fully determined EXCEPT when `direction` is
         parallel to world +Z, where there is no nearest and the
         convention picks for itself.

    Returning None means the roll is genuinely unknown. The caller then
    falls back to the INSCRIBED disc, which under-reports coverage and
    never over-reports it.
    """
    direction = camera.get("direction")
    if not _is_vec3(direction) or _norm(direction) < 1e-9:
        return None
    d = _scale(direction, 1.0 / _norm(direction))

    def orthonormalise(up):
        u = _sub(up, _scale(d, _dot(up, d)))
        if _norm(u) < 1e-6:
            return None
        u = _scale(u, 1.0 / _norm(u))
        right = _cross(d, u)
        if _norm(right) < 1e-6:
            return None
        return _scale(right, 1.0 / _norm(right)), u

    if _is_vec3(camera.get("up")):
        return orthonormalise(camera["up"])

    euler = camera.get("rotation_euler")
    if _is_vec3(euler):
        matrix = _euler_xyz_matrix([float(x) for x in euler])
        forward = _apply(matrix, [0.0, 0.0, 1.0])
        if _norm(_sub(forward, d)) > 1e-4:
            return None
        return orthonormalise(_apply(matrix, [0.0, 1.0, 0.0]))

    return orthonormalise([0.0, 0.0, 1.0])


def window_half_extents(camera):
    """Half-width and half-height of the imaged rectangle, in metres.

    Blender spends `ortho_scale` across the LARGER pixel dimension and
    scales the smaller one by the aspect. Every board here renders
    square, where the two are equal and the rectangle is the square of
    side `ortho_scale`; the general form is written out anyway, because
    a non-square board that silently used the square rule would carry a
    coverage error in whichever axis was short.
    """
    scale = float(camera["ortho_scale"])
    width = int(camera["resolution"][0])
    height = int(camera["resolution"][1])
    longest = float(max(width, height))
    return (0.5 * scale * width / longest, 0.5 * scale * height / longest)


def _camera_refusals(camera):
    out = []
    if not isinstance(camera, dict):
        return ["the camera record is not an object"]
    if not _is_vec3(camera.get("target")):
        out.append("camera.target %r is not three finite floats"
                   % (camera.get("target"),))
    direction = camera.get("direction")
    if not _is_vec3(direction):
        out.append("camera.direction %r is not three finite floats"
                   % (direction,))
    elif _norm(direction) < 1e-9:
        out.append("camera.direction is the zero vector, so it looks nowhere")
    scale = camera.get("ortho_scale")
    if (not isinstance(scale, (int, float)) or isinstance(scale, bool)
            or not math.isfinite(float(scale)) or float(scale) <= 0.0):
        out.append("camera.ortho_scale %r is not a positive finite number"
                   % (scale,))
    resolution = camera.get("resolution")
    if (not isinstance(resolution, (list, tuple)) or len(resolution) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0
                       for v in resolution)):
        out.append("camera.resolution %r is not two positive integers"
                   % (resolution,))
    return out


def coverage_refusals(view_name, camera, required_regions, landmarks):
    """Every reason this view does not cover what its name claims.

    An empty list is the only thing that authorises handing the image to
    a reviewer under this name.

    Pass `required_regions=None` to use the view's own VIEW_CLAIMS
    entry; pass an explicit list and any disagreement with the table is
    itself refused, so the two can never quietly diverge.

    DEPTH IS NOT A BOUND. An orthographic camera has no convergence: a
    landmark one metre behind the target along `direction`, and one
    metre in front of it, project to the SAME point in the imaged plane
    and are equally in frame. Only the component PERPENDICULAR to
    `direction` is tested. Bounding the depth as well is the mistake
    that makes a coverage check pass everything, because every landmark
    on a limb sits close to the framing centre in depth and the
    perpendicular offset -- the one that actually decides -- is never
    reached.
    """
    out = []
    out.extend(_camera_refusals(camera))

    claimed = claims_for(view_name)
    if claimed is None:
        out.append(
            "view name %r is UNCLAIMED: it is not in VIEW_CLAIMS, so what it "
            "promises a reviewer has never been written down and cannot be "
            "checked. An unchecked name is not a passed name." % (view_name,))

    if required_regions is None:
        required_regions = claimed or ()
    if isinstance(required_regions, str):
        required_regions = (required_regions,)
    required_regions = tuple(required_regions)

    if claimed is not None and set(required_regions) != set(claimed):
        out.append(
            "the caller requires %s while VIEW_CLAIMS says %r promises %s; "
            "the table and the caller disagree about what this name means"
            % (sorted(required_regions), normalise_view_name(view_name),
               sorted(claimed)))

    if not isinstance(landmarks, dict):
        raise TypeError(
            "landmarks must be a mapping of region -> three floats, got %r. "
            "A coverage check with no landmarks cannot pass, and must not be "
            "allowed to look as though it did."
            % (type(landmarks).__name__,))

    if _camera_refusals(camera):
        # The camera record is malformed. Reporting per-region coverage
        # from numbers already known to be wrong would be inventing
        # evidence, so the record's own refusals are the whole answer.
        return out

    target = [float(x) for x in camera["target"]]
    d = _scale(camera["direction"], 1.0 / _norm(camera["direction"]))
    half_w, half_h = window_half_extents(camera)
    frame = camera_frame(camera)
    inscribed = min(half_w, half_h)

    for region in required_regions:
        point = landmarks.get(region)
        if point is None:
            out.append(
                "region %r is required by view %r but no landmark was "
                "supplied. Absence of evidence is not coverage -- a landmark "
                "that cannot be produced must raise, never pass."
                % (region, view_name))
            continue
        if not _is_vec3(point):
            out.append("landmark %r is %r, not three finite floats"
                       % (region, point))
            continue

        offset = _sub([float(x) for x in point], target)
        # Strip the depth component. See the docstring: for an ortho
        # camera this coordinate is unbounded and must not be tested.
        planar = _sub(offset, _scale(d, _dot(offset, d)))

        if frame is None:
            radius = _norm(planar)
            if radius > inscribed:
                out.append(
                    "view %r claims %s, but that landmark is %.2f mm from the "
                    "framing centre in the imaged plane against an inscribed "
                    "half-extent of %.2f mm (the camera roll is not "
                    "recoverable from this record, so the conservative "
                    "inscribed disc was used)"
                    % (view_name, region, radius * 1000.0, inscribed * 1000.0))
            continue

        right, up = frame
        u, v = _dot(planar, right), _dot(planar, up)
        over_u, over_v = abs(u) - half_w, abs(v) - half_h
        if over_u > 0.0 or over_v > 0.0:
            out.append(
                "view %r claims %s, but that landmark falls outside the frame "
                "by %.2f mm horizontally and %.2f mm vertically (offset "
                "%.2f / %.2f mm against half-extents %.2f / %.2f mm)"
                % (view_name, region,
                   max(over_u, 0.0) * 1000.0, max(over_v, 0.0) * 1000.0,
                   u * 1000.0, v * 1000.0, half_w * 1000.0, half_h * 1000.0))

    return out


# --------------------------------------------------------------------
# (b) EMPTINESS
# --------------------------------------------------------------------

def _rgb_0_255(image):
    """Any decoded PNG array as float64 RGB on a 0-255 scale.

    `read_png` returns the file's own samples -- 1, 2, 3 or 4 channels,
    8 or 16 bit -- and every threshold in this module is stated on the
    familiar 0-255 scale, so the rescale happens once, here, rather
    than at each comparison where one of them would eventually be
    forgotten.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    maximum = 65535.0 if array.dtype == np.uint16 else 255.0
    values = array.astype(np.float64) * (255.0 / maximum)
    if array.shape[2] in (1, 2):
        return np.repeat(values[:, :, :1], 3, axis=2)
    return values[:, :, :3]


def background_colour(rgb):
    """The modal corner colour: what this render treats as empty.

    The boards render Workbench against a flat grey near (63, 63, 63),
    but the constant is deliberately NOT hard-coded. A board rendered on
    white, or on a theme grey that shifted by a point, would then read
    as entirely subject and every emptiness check would pass. Taking the
    mode of the four corner patches makes the test follow whatever
    background the render actually used.

    Corners are used rather than the whole-image mode because a subject
    that fills the frame can legitimately be the most common colour in
    it -- and a subject that reaches all four corners is not one this
    check needs to defend against.
    """
    h, w = rgb.shape[:2]
    ph, pw = max(1, h // 16), max(1, w // 16)
    patches = np.concatenate([
        rgb[:ph, :pw].reshape(-1, 3), rgb[:ph, -pw:].reshape(-1, 3),
        rgb[-ph:, :pw].reshape(-1, 3), rgb[-ph:, -pw:].reshape(-1, 3),
    ])
    patches = np.rint(patches).astype(np.int64)
    packed = patches[:, 0] * 65536 + patches[:, 1] * 256 + patches[:, 2]
    values, counts = np.unique(packed, return_counts=True)
    winner = int(values[int(np.argmax(counts))])
    return np.array([winner >> 16, (winner >> 8) & 255, winner & 255],
                    dtype=np.float64)


def measure_emptiness(png_path):
    """The numbers behind an emptiness verdict, from the PIXELS.

    A PIXEL DECISION, NEVER A FILE DECISION. Nothing here reads a size,
    an mtime or a digest. This repo has a board where 7 of 24 frames
    were pixel-identical while all 120 files differed by sha256 --
    every byte-level instrument called that board twenty-four distinct
    images, and it was seventeen. A gate built on digests would have
    agreed with them.

    `subject_luminance_span` is measured over the SUBJECT, not the
    frame, because the blank white adapter is exactly the case where
    the frame has enormous span -- white against grey -- and the
    subject has none. `frame_luminance_span` is reported beside it and
    catches the all-one-colour image, where there is no subject to
    measure.

    Both spans are the 2nd-to-98th percentile rather than max minus
    min. A single antialiased edge pixel is enough to give a blank
    frame a span of 200, and a check that one stray pixel can rescue is
    not a check.

    Luma is `pngio.to_luma` -- Rec. 709 -- rescaled to 0-255 so the
    floors read on the familiar scale. Which luma weighting is used
    barely moves a span, but sharing the repo's one weighting means a
    span quoted here and a span quoted by the AF-RC1 comparator are the
    same quantity.
    """
    measured = measure_emptiness_array(read_png(png_path))
    measured["path"] = str(png_path)
    return measured


def subject_mask(image):
    """(mask, basis, background) for one decoded image array.

    The same subject decision `measure_emptiness` has always made --
    alpha where the render is transparent, difference from the modal
    corner colour where it is opaque -- exposed so a caller holding the
    pixels (decoded from bytes it has already hashed) does not have to
    re-read a path and measure a file it never hashed.
    """
    rgb = _rgb_0_255(image)
    alpha = alpha_channel(image)
    if alpha is not None and bool((alpha < 1.0).any()):
        return alpha * 255.0 > _ALPHA_FLOOR, "alpha", None
    background = background_colour(rgb)
    distance = np.abs(rgb - background.reshape(1, 1, 3)).max(axis=2)
    return distance > _BACKGROUND_TOLERANCE, "background-difference",         background


def measure_emptiness_array(image):
    """`measure_emptiness` on an already-decoded array. No path."""
    image = np.asarray(image)
    rgb = _rgb_0_255(image)
    total = int(rgb.shape[0]) * int(rgb.shape[1])
    subject, basis, background = subject_mask(image)

    luma = to_luma(image) * 255.0
    subject_count = int(subject.sum())
    if subject_count:
        subject_luma = luma[subject]
        subject_span = float(np.percentile(subject_luma, 98)
                             - np.percentile(subject_luma, 2))
    else:
        subject_span = None

    return {
        "schema": SCHEMA_VERSION,
        "path": None,
        "basis": basis,
        "resolution": [int(rgb.shape[1]), int(rgb.shape[0])],
        "background": (None if background is None
                       else [int(c) for c in background]),
        "subject_pixels": subject_count,
        "subject_fraction": subject_count / float(total),
        "subject_luminance_span": subject_span,
        "frame_luminance_span": float(np.percentile(luma, 98)
                                      - np.percentile(luma, 2)),
    }


def emptiness_refusals(png_path, *, min_subject_fraction=0.02,
                       min_luminance_span=25):
    """Every reason this image does not show a subject, in one pass.

    Two independent defects, reported separately because they are
    separate repairs:

      * NOTHING IN FRAME. The subject occupies less than
        `min_subject_fraction` of the pixels. Two of the H4 before/after
        boards were this: valid PNGs of an empty grey field.
      * NOTHING TO READ. A subject is in frame and carries no luminance
        variation across it -- the blank white adapter. Form is only
        visible as shading, so a region with no shading has no readable
        form, whatever its silhouette says.

    When there is no subject at all the subject span is UNMEASURABLE,
    and that is reported as unmeasurable rather than quietly omitted. A
    missing measurement is not a passing one.
    """
    return emptiness_refusals_of(
        measure_emptiness(png_path),
        min_subject_fraction=min_subject_fraction,
        min_luminance_span=min_luminance_span)


def emptiness_refusals_of(measured, *, min_subject_fraction=0.02,
                          min_luminance_span=25):
    """`emptiness_refusals` over a measurement already taken -- from
    `measure_emptiness_array` on pixels the caller decoded itself."""
    out = []
    fraction = measured["subject_fraction"]
    if fraction < float(min_subject_fraction):
        out.append(
            "the subject occupies %.4f%% of the frame, under the %.4f%% "
            "floor (%d of %d pixels differ from the %s background) -- this "
            "image is effectively blank"
            % (fraction * 100.0, float(min_subject_fraction) * 100.0,
               measured["subject_pixels"],
               measured["resolution"][0] * measured["resolution"][1],
               measured["basis"]))

    span = measured["subject_luminance_span"]
    if span is None:
        out.append(
            "the subject luminance span is UNMEASURABLE because no subject "
            "pixels were found; the frame span is %.2f. An unmeasured span "
            "is not a passing span."
            % (measured["frame_luminance_span"],))
    elif span < float(min_luminance_span):
        out.append(
            "the subject's luminance span is %.2f, under the %.2f floor -- "
            "there is something in frame and it carries no readable form "
            "(frame span %.2f, which is why a whole-frame measurement would "
            "have passed this)"
            % (span, float(min_luminance_span),
               measured["frame_luminance_span"]))

    if measured["frame_luminance_span"] < float(min_luminance_span):
        out.append(
            "the whole frame's luminance span is %.2f, under the %.2f floor "
            "-- the image is one flat colour"
            % (measured["frame_luminance_span"], float(min_luminance_span)))

    return out


# --------------------------------------------------------------------
# (c) CLOSE-UP REGION COVERAGE, for PERSPECTIVE review cameras
# --------------------------------------------------------------------
#
# WHY A SECOND COVERAGE TEST. `coverage_refusals` answers "is this
# landmark inside an ORTHOGRAPHIC window". The wrist review boards are
# not orthographic: `render_common.place_camera` builds an 85 mm
# PERSPECTIVE camera `size * 85 / 36` metres from its aim. Worse, the
# block `render_common.camera_block` records writes `camera.data.lens`
# under the key `ortho_scale`, so the ortho test would read an 85 mm
# lens as an 85 METRE window and cover everything. Nothing here
# reinterprets that key: a perspective record must say `lens_mm` and
# `sensor_width_mm` in so many words, or it is refused.
#
# WHAT IT PROVES. That a named region -- a centre and a radius the
# caller takes from a bound contract -- projects INTO the frame and
# spans at least `min_frame_fraction` of the frame's shorter side. A
# full-character front puts a 94 mm wrist across about 5% of the frame
# and is refused; the 0.24 m wrist review framing puts it across about
# 39% and is not. It says nothing about whether the wrist is RIGHT.

#: Blender's default sensor fit. The only one implemented: under AUTO
#: the sensor width spans the LARGER pixel dimension.
_SENSOR_FITS = ("AUTO",)

#: A close-up must put the region across at least this share of the
#: frame's shorter side.
CLOSE_UP_MIN_FRAME_FRACTION = 0.25


def _perspective_refusals(camera):
    out = []
    if not isinstance(camera, dict):
        return ["the camera record is not an object"]
    if camera.get("projection") != "PERSP":
        out.append(
            "camera.projection is %r, not 'PERSP'; a review camera must "
            "state its projection rather than have it inferred"
            % (camera.get("projection"),))
    for key in ("lens_mm", "sensor_width_mm"):
        value = camera.get(key)
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(float(value)) or float(value) <= 0.0):
            out.append(
                "camera.%s %r is not a positive finite number%s"
                % (key, value,
                   ". `render_common.camera_block` records the lens under "
                   "`ortho_scale`; that key is NOT read as a lens here"
                   if key == "lens_mm" else ""))
    if camera.get("sensor_fit", "AUTO") not in _SENSOR_FITS:
        out.append("camera.sensor_fit %r is not supported (only %s)"
                   % (camera.get("sensor_fit"), list(_SENSOR_FITS)))
    for key in ("location", "rotation_euler", "direction"):
        if not _is_vec3(camera.get(key)):
            out.append("camera.%s %r is not three finite floats"
                       % (key, camera.get(key)))
    resolution = camera.get("resolution")
    if (not isinstance(resolution, (list, tuple)) or len(resolution) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0
                       for v in resolution)):
        out.append("camera.resolution %r is not two positive integers"
                   % (resolution,))
    if out:
        return out
    matrix = _euler_xyz_matrix([float(x) for x in camera["rotation_euler"]])
    forward = _apply(matrix, [0.0, 0.0, -1.0])
    d = _scale(camera["direction"], 1.0 / max(_norm(camera["direction"]),
                                               1e-12))
    if _norm(_sub(forward, d)) > 1e-3:
        out.append(
            "camera.rotation_euler looks along %s but camera.direction says "
            "%s; the record contradicts itself"
            % ([round(v, 6) for v in forward], [round(v, 6) for v in d]))
    return out


def project_point(camera, point):
    """(column, row, depth) of a world point in pixels, Blender
    convention (camera looks down its local -Z, +Y up). None when the
    point is at or behind the camera."""
    matrix = _euler_xyz_matrix([float(x) for x in camera["rotation_euler"]])
    right = _apply(matrix, [1.0, 0.0, 0.0])
    up = _apply(matrix, [0.0, 1.0, 0.0])
    forward = _apply(matrix, [0.0, 0.0, -1.0])
    rel = _sub([float(x) for x in point], camera["location"])
    depth = _dot(rel, forward)
    if depth <= 1e-9:
        return None
    width, height = (int(v) for v in camera["resolution"])
    px_per_unit = (float(camera["lens_mm"]) / float(camera["sensor_width_mm"])
                   * float(max(width, height)))
    col = 0.5 * width + _dot(rel, right) / depth * px_per_unit
    row = 0.5 * height - _dot(rel, up) / depth * px_per_unit
    return col, row, depth


def closeup_region_coverage(camera, centre_m, radius_m, *,
                            min_frame_fraction=CLOSE_UP_MIN_FRAME_FRACTION):
    """(refusals, measured) for "this camera is a close-up of that region".

    `centre_m` and `radius_m` must come from a bound contract, never
    from the camera record: a region derived from where the camera
    already looks would prove the camera looks where it looks.
    """
    out = list(_perspective_refusals(camera))
    if not _is_vec3(centre_m):
        out.append("region centre %r is not three finite floats"
                   % (centre_m,))
    if (not isinstance(radius_m, (int, float)) or isinstance(radius_m, bool)
            or not math.isfinite(float(radius_m)) or float(radius_m) <= 0.0):
        out.append("region radius %r is not a positive finite number"
                   % (radius_m,))
    if out:
        return out, None
    projected = project_point(camera, centre_m)
    if projected is None:
        return ["the region centre is at or behind the camera"], None
    col, row, depth = projected
    width, height = (int(v) for v in camera["resolution"])
    px_per_unit = (float(camera["lens_mm"]) / float(camera["sensor_width_mm"])
                   * float(max(width, height)))
    radius_px = float(radius_m) / depth * px_per_unit
    fraction = 2.0 * radius_px / float(min(width, height))
    measured = {
        "centre_px": [round(col, 2), round(row, 2)],
        "radius_px": round(radius_px, 2),
        "depth_m": round(depth, 6),
        "frame_fraction": round(fraction, 4),
        "min_frame_fraction": float(min_frame_fraction),
        "resolution": [width, height],
    }
    if not (0.0 <= col < width and 0.0 <= row < height):
        out.append(
            "the region centre projects to pixel (%.1f, %.1f), outside the "
            "%d x %d frame" % (col, row, width, height))
    if fraction < float(min_frame_fraction):
        out.append(
            "the region spans %.4f of the frame's shorter side, under the "
            "%.4f close-up floor: this is a DISTANT view, and a distant "
            "view cannot stand in for a close-up"
            % (fraction, float(min_frame_fraction)))
    return out, measured


def region_subject_fraction(image, centre_px, radius_px):
    """Share of the in-frame projected region disc that is SUBJECT.

    Geometry says the region is framed; this says something was actually
    rendered there. A camera aimed correctly at an empty scene passes the
    first and fails this.
    """
    mask, _basis, _bg = subject_mask(image)
    height, width = mask.shape
    yy, xx = np.mgrid[0:height, 0:width]
    disc = ((xx + 0.5 - float(centre_px[0])) ** 2
            + (yy + 0.5 - float(centre_px[1])) ** 2
            <= float(radius_px) ** 2)
    area = int(disc.sum())
    if area == 0:
        return None
    return float(mask[disc].sum()) / float(area)
