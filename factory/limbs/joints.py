"""Where a joint is, from cues that do not share an instrument.

THE DEFECT THIS EXISTS FOR. A hinge placed where the surface says the
joint is NOT: on one measured arm the bone elbow sat 49-52 mm proximal
of the visible elbow, with every gate green, because the one figure it
was checked against was itself transposed (CLAUDE.md, "the elbow is a
third kind"). One cue cannot catch its own error. Several cues from
independent instruments can -- IF none of them is quietly elected when
they disagree.

CUES. Each is a station `along` the segment from its proximal joint, in
the mesh's length unit, with the instrument that produced it:

  SOURCE_LANDMARK         -- a joint centre the source (a rig, a
                             registration, a landmark file) declares
  SECTION_DEPTH_MINIMUM   -- the station where the section DEPTH is
                             least: the waist a hinge makes
  CREASE_APEX             -- the extremum of a curvature profile along
                             the segment: the crease on the inner side
                             or the olecranon on the outer
  BAND_CENTROID           -- the weighted centre of a bone's weight band
                             on the surface: where the RIG thinks it bends
  BEND_CONSISTENCY        -- from a trial pose: the arc length along the
                             inner surface to the fold apex and along the
                             outer surface to the bulge apex. In a pure
                             hinge both paths bend at the joint station;
                             their MEAN is the cue and their DIFFERENCE is
                             its own inconsistency, reported.

AGREEMENT. `agree(cues, uncertainty)` reports the spread of all cues.
Within the uncertainty: AGREE, elected centre = mean, agreeing set =
all. Otherwise: AMBIGUOUS, elected = None, and the largest mutually
consistent cluster is named for information only. A single cue is
INSUFFICIENT -- it cannot agree with itself. Nothing here picks a
winner; a caller that wants one must record which cue it chose and why.

THE UNCERTAINTY IS THE CALLER'S, DERIVED FROM THE SOURCE.
`anatomical_uncertainty()` takes the extent of the feature that marks
the joint, the section radius at the joint and the segment length, all
measured on the SOURCE. It never takes a mesh edge length: a coarser
retopology does not make the joint less certain, and an uncertainty
that scales with the mesh lets a coarse candidate agree with anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SOURCE_LANDMARK = "SOURCE_LANDMARK"
SECTION_DEPTH_MINIMUM = "SECTION_DEPTH_MINIMUM"
CREASE_APEX = "CREASE_APEX"
BAND_CENTROID = "BAND_CENTROID"
BEND_CONSISTENCY = "BEND_CONSISTENCY"

AGREE = "AGREE"
AMBIGUOUS = "AMBIGUOUS"
INSUFFICIENT = "INSUFFICIENT_CUES"


class JointError(ValueError):
    pass


@dataclass(frozen=True)
class JointCue:
    kind: str
    along: float
    instrument: str
    own_uncertainty: float = 0.0
    detail: dict | None = None

    def to_json(self) -> dict:
        return {"kind": self.kind, "along": self.along,
                "instrument": self.instrument,
                "own_uncertainty": self.own_uncertainty,
                "detail": self.detail or {}}


def anatomical_uncertainty(feature_extent: float, section_radius: float,
                           segment_length: float) -> float:
    """How far apart two honest joint cues may legitimately sit.

    DERIVATION (all three inputs measured on the SOURCE, same unit):

      A. FEATURE WIDTH. The joint is marked by a feature with an extent
         `e` along the limb -- a crease's width, the olecranon's length,
         the waist's flat bottom. Any cue that locates an extremum on it
         is placed somewhere on that feature, so two such cues differ by
         up to e/2 while both being right.            term_a = e / 2

      B. SURFACE-TO-AXIS PROJECTION. Surface cues (crease, apex, band)
         sit a section radius `r` from the axis. Projecting them onto
         the axis is exact only if the projection is perpendicular to
         the true axis; the axis is itself estimated from two joint
         centres a segment length `L` apart, each known to about `r`,
         so its tilt is about atan(r / L) and the along-axis error of a
         point at radius r is r * tan(atan(r / L)) = r^2 / L.
                                                       term_b = r^2 / L

      The two are independent, so    u = sqrt(term_a^2 + term_b^2).

    Worked example: e = 20, r = 45, L = 280 -> term_a = 10, term_b =
    7.23, u = 12.34. A joint whose cues spread wider than that is
    disputed by the source itself, not by the mesh.

    Refuses non-positive inputs: a zero-radius limb or a zero-length
    segment is not a limb, and an uncertainty of 0 would make every
    disagreement AMBIGUOUS and every agreement exact.
    """
    e, r, L = float(feature_extent), float(section_radius), float(segment_length)
    if not (e > 0 and r > 0 and L > 0):
        raise JointError("feature extent, section radius and segment length "
                         "must all be positive source measurements")
    term_a = e / 2.0
    term_b = r * r / L
    return math.sqrt(term_a * term_a + term_b * term_b)


# --------------------------------------------------------------------------
# cue constructors
# --------------------------------------------------------------------------

def source_landmark_cue(along: float, instrument: str,
                        own_uncertainty: float = 0.0) -> JointCue:
    return JointCue(SOURCE_LANDMARK, float(along), instrument,
                    float(own_uncertainty))


def section_depth_minimum_cue(alongs, depths, instrument: str) -> JointCue:
    """Station of least section depth. Sees the waist a hinge makes.

    `alongs` and `depths` are per-station arrays from a census (only
    VALID stations should be passed; an INVALID station's depth is not a
    depth). The cue's own uncertainty is half the station step, since
    the minimum is resolved only to the grid. A flat minimum (several
    stations within 1e-9 of the least) is reported by its centre with
    the flat width added to the uncertainty.
    """
    a = np.asarray(alongs, dtype=np.float64)
    d = np.asarray(depths, dtype=np.float64)
    if a.shape != d.shape or a.ndim != 1 or len(a) < 3:
        raise JointError("need at least three (along, depth) stations")
    order = np.argsort(a)
    a, d = a[order], d[order]
    lo = d.min()
    flat = np.where(d <= lo + 1e-9)[0]
    step = float(np.median(np.diff(a))) if len(a) > 1 else 0.0
    along = float(a[flat].mean())
    width = float(a[flat[-1]] - a[flat[0]])
    return JointCue(SECTION_DEPTH_MINIMUM, along, instrument,
                    step / 2.0 + width / 2.0,
                    {"min_depth": float(lo), "flat_stations": int(len(flat))})


def crease_apex_cue(alongs, curvature, instrument: str) -> JointCue:
    """Station of greatest |curvature| along the segment.

    Sees the crease (inner) or the olecranon (outer). Which surface line
    the curvature was sampled on is the caller's to record in
    `instrument`. Own uncertainty: half the station step.
    """
    a = np.asarray(alongs, dtype=np.float64)
    k = np.abs(np.asarray(curvature, dtype=np.float64))
    if a.shape != k.shape or len(a) < 3:
        raise JointError("need at least three (along, curvature) stations")
    order = np.argsort(a)
    a, k = a[order], k[order]
    i = int(np.argmax(k))
    step = float(np.median(np.diff(a)))
    return JointCue(CREASE_APEX, float(a[i]), instrument, step / 2.0,
                    {"peak_abs_curvature": float(k[i])})


def band_centroid_cue(alongs, weights, instrument: str) -> JointCue:
    """Weight-weighted mean station of a bone's blend band.

    Sees where the RIG bends, which is a claim about the deformation and
    not about the surface; disagreement with the surface cues is the
    joint-placement defect itself. Own uncertainty: the weighted standard
    deviation of the band (a wide band is a vague hinge).
    """
    a = np.asarray(alongs, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if a.shape != w.shape or w.sum() <= 0:
        raise JointError("band needs matching stations and positive weights")
    mean = float((a * w).sum() / w.sum())
    sd = float(math.sqrt(((a - mean) ** 2 * w).sum() / w.sum()))
    return JointCue(BAND_CENTROID, mean, instrument, sd,
                    {"weight_mass": float(w.sum())})


def bend_consistency_cue(inner_arc_to_fold: float, outer_arc_to_apex: float,
                         instrument: str) -> JointCue:
    """Mean of the inner-fold and outer-apex arc stations from a trial pose.

    In a pure hinge the inner surface folds and the outer surface bulges
    at the SAME station; the two arc lengths from the proximal end agree.
    Their difference is the pose's own inconsistency and becomes the
    cue's uncertainty, so a smeared bend (a hose) reports itself vague
    rather than precise.
    """
    i, o = float(inner_arc_to_fold), float(outer_arc_to_apex)
    if i < 0 or o < 0:
        raise JointError("arc lengths are non-negative")
    return JointCue(BEND_CONSISTENCY, (i + o) / 2.0, instrument, abs(i - o) / 2.0,
                    {"inner_arc_to_fold": i, "outer_arc_to_apex": o})


# --------------------------------------------------------------------------
# agreement
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Agreement:
    status: str
    uncertainty: float
    spread: float
    cues: tuple[JointCue, ...]
    agreeing: tuple[JointCue, ...]
    outliers: tuple[JointCue, ...]
    elected_along: float | None
    note: str

    def to_json(self) -> dict:
        return {"status": self.status, "uncertainty": self.uncertainty,
                "spread": self.spread,
                "cues": [c.to_json() for c in self.cues],
                "agreeing": [c.kind for c in self.agreeing],
                "outliers": [c.kind for c in self.outliers],
                "elected_along": self.elected_along, "note": self.note}


def agree(cues, uncertainty: float) -> Agreement:
    """Do the cues place the joint within one anatomical uncertainty?

    `spread` = max(along) - min(along) over ALL cues. AGREE when spread
    <= uncertainty: elected = mean of all cues. Otherwise AMBIGUOUS:
    elected = None; `agreeing` is the largest set of cues whose spread
    fits in the uncertainty (ties: the earliest along), `outliers` the
    rest -- named so the caller can see WHICH instrument disputes, and
    never used to elect. Fewer than two cues: INSUFFICIENT.
    """
    cues = tuple(cues)
    u = float(uncertainty)
    if u <= 0:
        raise JointError("uncertainty must be positive; derive it with "
                         "anatomical_uncertainty() from the source")
    if len(cues) < 2:
        return Agreement(INSUFFICIENT, u, 0.0, cues, (), cues, None,
                         "one cue cannot corroborate itself; no centre elected")
    alongs = np.array([c.along for c in cues])
    spread = float(alongs.max() - alongs.min())
    if spread <= u:
        return Agreement(AGREE, u, spread, cues, cues, (), float(alongs.mean()),
                         f"{len(cues)} cues within {u:.4g}; centre is their mean")
    order = np.argsort(alongs, kind="stable")
    best: tuple[int, ...] = ()
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and alongs[order[j + 1]] - alongs[order[i]] <= u:
            j += 1
        if j - i + 1 > len(best):
            best = tuple(int(x) for x in order[i:j + 1])
    agreeing = tuple(cues[i] for i in sorted(best))
    outliers = tuple(c for k, c in enumerate(cues) if k not in best)
    return Agreement(AMBIGUOUS, u, spread, cues, agreeing, outliers, None,
                     f"spread {spread:.4g} exceeds uncertainty {u:.4g}; "
                     f"{[c.kind for c in outliers]} dispute "
                     f"{[c.kind for c in agreeing]}; no centre elected")
