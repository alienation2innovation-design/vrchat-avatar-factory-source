"""Per-segment anatomical frames: where the limb axis is and which way it bends.

A `SegmentFrame` is four vectors and a length: `origin` (the proximal
joint), `axis` (unit, proximal -> distal), `flexion` (unit, the hinge
the distal joint bends about, perpendicular to `axis`), `depth` (unit,
`axis x flexion`, so the three are right-handed), and `length` (origin
to the distal joint). A station fraction f in 0..1 names the point
`origin + f * length * axis`, and a section plane at that station has
normal `axis`. Width is measured along `flexion`, depth along `depth`.

THREE WAYS TO GET ONE, and each RECORDS which it used, because they do
not agree in general and a downstream reader must be able to tell a
rig-derived hinge from a section-derived one:

  (a) `from_rig`: bone head/tail positions. Flexion is
      `cross(upper_dir, lower_dir)` with a SIGN TEST -- a positive
      rotation about the axis must close the joint (bring the distal end
      toward the proximal one) -- exactly as
      `blender_scripts/qa/arm_deformation_board.py:_derive_axes` does
      it. A straight chain (bend below `min_bend_deg`) is REFUSED: the
      cross product of two near-parallel vectors is noise, and a frame
      built on noise photographs the wrong motion confidently.

  (b) `from_landmarks`: rigless source centreline points (proximal,
      bend, distal). The hinge comes from the bend plane if the chain
      bends, else from a caller-supplied section MINOR axis (the elbow
      section's thinner direction, which is what `sections.py`'s PCA
      ellipse reports) and is recorded as `source_section_minor_axis`.
      `docs/r14/ARM-DEFORMATION-V1.md` records why this is a fallback
      and not the rule: on one subject the elbow section's MAJOR axis
      pointed anterior, 80-85 degrees from any hinge an elbow can have.

  (c) `from_hand_registration`: a wrist centre and the MCP row heads.
      The axis is wrist -> MCP row centroid; the row direction is the
      principal axis of the MCP heads; the palm normal is
      `cross(axis, row)`. Finger flexion at the MCP row is ABOUT the row
      direction, so `flexion` = row direction made perpendicular to the
      axis, and `depth` = palm normal. Two or more MCP heads are needed;
      the row order is recorded.

Nothing here reads a mesh, opens a file or knows a bone by a fixed
name; bone names come from `anatomy.Segment`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

#: Below this bend, cross(upper, lower) is noise. Same figure and same
#: reasoning as `arm_deformation_board.MIN_BEND_DEG`: it separates "a
#: chain that bends" from "a straight rod", nothing finer.
MIN_BEND_DEG = 5.0

#: How far from perpendicular a supplied hinge may be before it is
#: refused rather than projected. cos(80 deg) = 0.17: a hinge within 10
#: degrees of the limb axis is not a hinge.
MAX_AXIS_ALIGNMENT = math.cos(math.radians(80.0))

RIG_HINGE = "rig_hinge"
LANDMARK_BEND_PLANE = "landmark_bend_plane"
SOURCE_SECTION_MINOR_AXIS = "source_section_minor_axis"
HAND_REGISTRATION = "hand_registration"


class FrameError(ValueError):
    """The inputs cannot yield a frame; nothing is guessed in their place."""


def _unit(v, what: str) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise FrameError(f"{what} has zero length")
    return v / n


def _perp(v, axis, what: str) -> np.ndarray:
    """`v` with its component along `axis` removed, unit; refuse if collinear."""
    v = np.asarray(v, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    p = v - axis * float(np.dot(v, axis))
    n = float(np.linalg.norm(p))
    # |p| / |v| is sin(angle to the axis); below sin(10 deg) the hinge
    # is nearly the limb itself.
    if n < MAX_AXIS_ALIGNMENT * max(float(np.linalg.norm(v)), 1e-12):
        raise FrameError(
            f"{what} is within 10 degrees of the limb axis; it cannot be a "
            "flexion axis and will not be projected into one")
    return p / n


@dataclass(frozen=True)
class SegmentFrame:
    segment: str
    side: str
    origin: np.ndarray
    axis: np.ndarray
    flexion: np.ndarray
    depth: np.ndarray
    length: float
    flexion_source: str
    notes: dict = field(default_factory=dict)

    def station_point(self, fraction: float) -> np.ndarray:
        """The axis point at station `fraction` (0 = proximal joint, 1 = distal)."""
        return self.origin + self.axis * (float(fraction) * self.length)

    def station_fraction(self, point) -> float:
        """Where along the segment a 3D point projects (may lie outside 0..1)."""
        return float(np.dot(np.asarray(point, dtype=np.float64) - self.origin,
                            self.axis) / self.length)

    def transformed(self, rotation, translation) -> "SegmentFrame":
        """The same frame after a rigid transform `p -> R p + t`.

        Used to prove that a section census is invariant under rigid
        motion when the frame FOLLOWS the mesh; a census whose ratios
        move under a rotation is measuring the world, not the limb.
        """
        R = np.asarray(rotation, dtype=np.float64)
        t = np.asarray(translation, dtype=np.float64)
        return SegmentFrame(self.segment, self.side, R @ self.origin + t,
                            R @ self.axis, R @ self.flexion, R @ self.depth,
                            self.length, self.flexion_source,
                            dict(self.notes, transformed=True))

    def to_json(self) -> dict:
        return {"segment": self.segment, "side": self.side,
                "origin": self.origin.tolist(), "axis": self.axis.tolist(),
                "flexion": self.flexion.tolist(), "depth": self.depth.tolist(),
                "length": self.length, "flexion_source": self.flexion_source,
                "notes": self.notes}

    @classmethod
    def from_json(cls, doc: dict) -> "SegmentFrame":
        """Rebuild a frame a census JSON recorded. Nothing is re-derived."""
        return cls(doc["segment"], doc["side"],
                   np.asarray(doc["origin"], dtype=np.float64),
                   np.asarray(doc["axis"], dtype=np.float64),
                   np.asarray(doc["flexion"], dtype=np.float64),
                   np.asarray(doc["depth"], dtype=np.float64),
                   float(doc["length"]), doc["flexion_source"],
                   dict(doc.get("notes", {})))


def _assemble(segment, side, origin, distal, flexion, source, notes) -> SegmentFrame:
    origin = np.asarray(origin, dtype=np.float64)
    distal = np.asarray(distal, dtype=np.float64)
    length = float(np.linalg.norm(distal - origin))
    if length < 1e-12:
        raise FrameError(f"{side} {segment}: proximal and distal joints coincide")
    axis = (distal - origin) / length
    flex = _perp(flexion, axis, f"{side} {segment} flexion axis")
    depth = np.cross(axis, flex)
    return SegmentFrame(segment, side, origin, axis, flex, depth, length,
                        source, dict(notes))


def hinge_with_sign(proximal_dir, distal_dir, pivot, distal_end, proximal_end,
                    min_bend_deg: float = MIN_BEND_DEG):
    """`cross(proximal_dir, distal_dir)`, signed so +rotation CLOSES the joint.

    `pivot` is the joint, `distal_end` the far end of the distal bone,
    `proximal_end` the far end of the proximal bone. A 10-degree trial
    rotation of `distal_end` about the axis through `pivot` must bring it
    closer to `proximal_end`; if it does not, the axis is flipped. This
    is the mirrored-side trap: the cross product flips with chirality
    and an unsigned hinge flexes one side while extending the other.

    Returns (axis, bend_deg). Refuses below `min_bend_deg`.
    """
    a = _unit(proximal_dir, "proximal bone direction")
    b = _unit(distal_dir, "distal bone direction")
    bend = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))
    if bend < min_bend_deg:
        raise FrameError(
            f"bones are {bend:.3f} deg apart, below the {min_bend_deg:.1f} deg "
            "needed for cross(proximal, distal) to be a hinge rather than "
            "noise; no axis is chosen for a straight chain")
    axis = _unit(np.cross(a, b), "hinge")
    pivot = np.asarray(pivot, dtype=np.float64)
    far = np.asarray(distal_end, dtype=np.float64)
    near = np.asarray(proximal_end, dtype=np.float64)
    probe = rotate_about(far - pivot, axis, math.radians(10.0)) + pivot
    if np.linalg.norm(probe - near) > np.linalg.norm(far - near):
        axis = -axis
    return axis, bend


def rotate_about(v, axis, angle_rad):
    """Rodrigues rotation of vector `v` about unit `axis`."""
    v = np.asarray(v, dtype=np.float64)
    k = np.asarray(axis, dtype=np.float64)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return v * c + np.cross(k, v) * s + k * float(np.dot(k, v)) * (1.0 - c)


def from_rig(bones: dict, segment_name: str, side: str, axis_bone: str,
             hinge_bones: tuple[str, str] | None, distal_bone: str | None = None,
             min_bend_deg: float = MIN_BEND_DEG) -> SegmentFrame:
    """Frame of a segment from bone head/tail positions.

    `bones` maps bone name -> (head, tail) in ONE space (armature or
    world; the caller chooses and says so in the driver). The segment
    runs from `axis_bone`'s head to `distal_bone`'s head if given, else
    to `axis_bone`'s tail. `hinge_bones` = (proximal, distal) whose
    directions cross into the flexion axis; the sign test uses the
    hinge's own pivot (the distal hinge bone's head).
    """
    if axis_bone not in bones:
        raise FrameError(f"{side} {segment_name}: rig has no bone {axis_bone!r}")
    head, tail = (np.asarray(p, dtype=np.float64) for p in bones[axis_bone])
    if distal_bone is not None:
        if distal_bone not in bones:
            raise FrameError(f"{side} {segment_name}: rig has no bone {distal_bone!r}")
        distal = np.asarray(bones[distal_bone][0], dtype=np.float64)
    else:
        distal = tail
    if hinge_bones is None:
        raise FrameError(
            f"{side} {segment_name}: no hinge bones declared; a frame without "
            "a flexion axis cannot orient width against depth")
    pb, db = hinge_bones
    for b in (pb, db):
        if b not in bones:
            raise FrameError(f"{side} {segment_name}: rig has no hinge bone {b!r}")
    ph, pt = (np.asarray(p, dtype=np.float64) for p in bones[pb])
    dh, dt = (np.asarray(p, dtype=np.float64) for p in bones[db])
    axis, bend = hinge_with_sign(pt - ph, dt - dh, dh, dt, ph, min_bend_deg)
    return _assemble(segment_name, side, head, distal, axis, RIG_HINGE,
                     {"hinge_bones": list(hinge_bones), "bend_deg": bend,
                      "sign_test": "a +10 deg rotation about the hinge closes "
                                   "the joint"})


def from_landmarks(segment_name: str, side: str, proximal, distal,
                   bend_point=None, bend_distal_end=None, section_minor_axis=None,
                   min_bend_deg: float = MIN_BEND_DEG) -> SegmentFrame:
    """Frame from rigless source centreline landmarks.

    `proximal` and `distal` are the segment's joint centres. The hinge
    is derived one of two ways, recorded in `flexion_source`:

      * `bend_point` + `bend_distal_end`: the chain proximal -> distal ->
        bend_distal_end bends at `distal` (e.g. shoulder centre, elbow
        centre, wrist centre for an upper arm); the hinge is the signed
        cross product of the two spans, as for a rig.
      * `section_minor_axis`: the thinner direction of the section at the
        bending joint, supplied by the caller from `sections.py`. Recorded
        as `source_section_minor_axis` because it is an ASSUMPTION about
        the joint's shape, not a measurement of its motion.

    Both given: the bend plane wins and the minor axis is recorded
    beside it with its angle, so the disagreement is visible.
    """
    proximal = np.asarray(proximal, dtype=np.float64)
    distal = np.asarray(distal, dtype=np.float64)
    notes = {}
    flex = None
    source = None
    if bend_point is not None and bend_distal_end is not None:
        bend_point = np.asarray(bend_point, dtype=np.float64)
        far = np.asarray(bend_distal_end, dtype=np.float64)
        try:
            flex, bend = hinge_with_sign(bend_point - proximal, far - bend_point,
                                         bend_point, far, proximal, min_bend_deg)
            source = LANDMARK_BEND_PLANE
            notes["bend_deg"] = bend
        except FrameError as e:
            if section_minor_axis is None:
                raise
            notes["bend_plane_refused"] = str(e)
    if flex is None:
        if section_minor_axis is None:
            raise FrameError(
                f"{side} {segment_name}: neither a bending chain nor a section "
                "minor axis was supplied; no hinge can be derived")
        flex = _unit(section_minor_axis, "section minor axis")
        source = SOURCE_SECTION_MINOR_AXIS
        notes["assumption"] = ("the joint section's minor axis is taken as the "
                               "hinge; this is a shape assumption, not a "
                               "motion measurement")
    elif section_minor_axis is not None:
        m = _unit(section_minor_axis, "section minor axis")
        notes["section_minor_axis_vs_hinge_deg"] = math.degrees(
            math.acos(min(1.0, abs(float(np.dot(m, flex))))))
    return _assemble(segment_name, side, proximal, distal, flex, source, notes)


def from_hand_registration(side: str, wrist_centre, mcp_heads: dict,
                           segment_name: str = "hand") -> SegmentFrame:
    """Palm frame from a wrist centre and the MCP row heads.

    `mcp_heads` maps digit name -> xyz of the metacarpophalangeal joint
    (the proximal phalanx head). The palm normal is `cross(axis, row)`
    where `row` is the first principal direction of the MCP heads,
    oriented from the first-listed digit to the last so the normal's
    sign is a declared convention (recorded), not an accident of PCA.
    """
    wrist = np.asarray(wrist_centre, dtype=np.float64)
    names = list(mcp_heads)
    if len(names) < 2:
        raise FrameError(f"{side} hand: a palm frame needs at least two MCP "
                         f"heads, got {len(names)}")
    pts = np.array([mcp_heads[n] for n in names], dtype=np.float64)
    centroid = pts.mean(axis=0)
    rel = pts - centroid
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    row = vt[0]
    span = pts[-1] - pts[0]
    if float(np.dot(row, span)) < 0.0:
        row = -row
    # CHIRALITY. cross(axis, row) with the row running first -> last digit
    # points out of the palm on one hand and out of the back on the other
    # (2026-09-27: the Left palm view rendered the palm, the Right "palm"
    # view rendered the knuckles). The convention is that `depth` points
    # OUT OF THE PALM on both sides, so the row is reversed for a Left
    # hand and the convention is recorded with the side it was applied to.
    left = str(side).strip().upper().startswith("L")
    if left:
        row = -row
    frame = _assemble(segment_name, side, wrist, centroid, row, HAND_REGISTRATION,
                      {"mcp_order": names,
                       "row_convention": (f"row runs {names[-1]} -> {names[0]} (reversed for a "
                                          f"Left hand)" if left else
                                          f"row runs {names[0]} -> {names[-1]}")
                                         + "; palm normal = cross(axis, row) points OUT of the palm",
                       "palm_normal_points": "out_of_palm",
                       "mcp_row_rms_off_line": float(np.sqrt(
                           (np.linalg.norm(rel - np.outer(rel @ row, row),
                                           axis=1) ** 2).mean()))})
    return frame


def hand_frame_from_rig(bones: dict, side: str, palm_bone: str,
                        digits: dict, exclude=("Thumb",),
                        segment_name: str = "hand") -> SegmentFrame:
    """Palm frame from a rig: wrist = palm bone head, MCP heads = the head
    of each digit's FIRST bone. `digits` maps digit name -> bone chain
    (proximal first), as `anatomy.LimbAnatomy.digits` gives it. Digits in
    `exclude` are left out of the row because an opposable thumb's MCP
    sits off the finger row and would tilt it; which digits are excluded
    is recorded. The registration convention is `from_hand_registration`'s.
    """
    if palm_bone not in bones:
        raise FrameError(f"{side} hand: rig has no palm bone {palm_bone!r}")
    mcp = {}
    for name, chain in digits.items():
        if name in exclude or not chain:
            continue
        first = chain[0]
        if first not in bones:
            raise FrameError(f"{side} hand: rig has no bone {first!r} for "
                             f"digit {name!r}; a missing MCP is refused, not "
                             "skipped")
        mcp[name] = np.asarray(bones[first][0], dtype=np.float64)
    fr = from_hand_registration(side, bones[palm_bone][0], mcp, segment_name)
    fr.notes["excluded_digits"] = list(exclude)
    fr.notes["mcp_source"] = "rig: head of each digit's first bone"
    return fr


def station_fractions(count: int) -> tuple[float, ...]:
    """`count` fractions evenly spaced in (0, 1), end points excluded.

    Sections AT a joint cut the neighbouring segment too; the end
    stations are excluded so every station is inside its own segment.
    """
    if count < 1:
        raise FrameError("at least one station is needed")
    return tuple(float((i + 1) / (count + 1)) for i in range(count))
