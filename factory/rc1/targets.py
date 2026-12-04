"""AF-RC1 TARGET SPEC — reference evidence as measurable targets.

A target spec is the versioned, provenance-carrying answer to "what
numbers must this head hit, and how sure are we of each one?".

IT REUSES THE ANATOMY CONTRACT; IT DOES NOT REPLACE IT

`builder.v2.feline_anatomy` already names every quantity the art
direction cares about — `cheek_to_jaw_ratio`, `eye_aperture_width_mm`,
`chin_projection_mm`, `ear_height_over_skull` and the rest — as
`TARGETS` bands read off the tracked PRIMARY concept sheet. Inventing
a second vocabulary would guarantee the two drifted apart, and a
correction worker would then not know which one it was being held to.

So this module adds what the anatomy contract lacks and AF-RC1 needs:

  - a REGION for every quantity, over `contracts.REGION_ORDER`, so an
    error is attributable to something a worker can own;
  - a BASIS, so an image-space number can never be silently
    differenced against a world-space one;
  - a CONFIDENCE with real provenance, so an authored band is never
    mistaken for a pixel measurement;
  - the matching OBSERVED measurement, taken from a built avatar with
    exactly the same names, so target-vs-observed is like for like.

BANDS, NOT POINTS

The art direction is a set of ranges — "the ears should be 0.72 to
1.15 of the skull's height" — not a set of exact values. A band target
carries its `low`/`high` and, for callers that need a point (the
comparator's `proportion_metrics`), the midpoint as an ESTIMATED
value. The band verdict is the honest gate; the midpoint is a
convenience and is labelled as one.

WHAT IS DELIBERATELY NOT DONE HERE

No target is read off reference PIXELS. Doing that needs a calibrated
camera, which `factory.rc1.camera` owns; until a view is calibrated,
an image-space target would be a number without a frame. Every target
here is therefore world-space or dimensionless, and
`convert_image_to_world` refuses to run without a camera rather than
inventing a scale.
"""

from __future__ import annotations

import math

import numpy as np

from factory.rc1.contracts import (
    Basis,
    BasisError,
    Confidence,
    Direction,
    RC1Error,
    Region,
    REGION_ORDER,
    algorithm,
    digest,
    measurement,
    region_for_head_vertex,
)

TARGET_SPEC_VERSION = "rc1-target-spec-0.1.0"


class TargetError(RC1Error):
    """A target could not be built or measured meaningfully."""


# ---------------------------------------------------------------------
# The table: every anatomy TARGETS key, given a region and a basis
# ---------------------------------------------------------------------

#: name -> (region, basis, note)
#:
#: The basis is declared HERE rather than parsed from the name,
#: because the anatomy contract's own naming is not self-consistent:
#: `jaw_width_mm` and `muzzle_width_mm` carry bands of 0.60-0.82 and
#: 0.34-0.56, which are plainly RATIOS of the face width, not
#: millimetres. Reading the basis off the suffix would have quietly
#: compared a ratio against a length. The names are kept as they are
#: (they are the vocabulary the anatomy contract and its 84
#: self-checks already use); the inconsistency is recorded instead of
#: silently "fixed".
TARGET_TABLE: dict = {
    "head_height_mm": (
        Region.CRANIUM, Basis.WORLD_M,
        "skull height excluding ears, in millimetres"),
    "face_width_mm": (
        Region.JAW, Basis.WORLD_M,
        "widest point of the head (the cheekbones), millimetres"),
    "jaw_width_mm": (
        Region.JAW, Basis.RATIO,
        "NAME IS MISLEADING: the anatomy band 0.60-0.82 is a RATIO of "
        "the face width, not millimetres"),
    "muzzle_width_mm": (
        Region.MUZZLE, Basis.RATIO,
        "NAME IS MISLEADING: the anatomy band 0.34-0.56 is a RATIO of "
        "the face width, not millimetres"),
    "cheek_to_jaw_ratio": (
        Region.JAW, Basis.RATIO,
        "the inverted-triangle read: cheeks wider than jaw"),
    "eye_aperture_width_mm": (
        Region.EYES, Basis.WORLD_M, "aperture width, millimetres"),
    "eye_aperture_height_mm": (
        Region.EYES, Basis.WORLD_M, "aperture height, millimetres"),
    "eye_slant_deg": (
        Region.EYES, Basis.DEGREES,
        "outer canthus above inner"),
    "chin_projection_mm": (
        Region.CHIN, Basis.WORLD_M,
        "how far the chin projects forward of the jaw angle"),
    "ear_height_mm": (
        Region.EARS, Basis.WORLD_M, "ear height, millimetres"),
    "ear_base_width_mm": (
        Region.EARS, Basis.WORLD_M,
        "ear breadth at the root, millimetres"),
    "ear_height_over_skull": (
        Region.EARS, Basis.RATIO, "the ears rival the skull"),
    "ear_h_over_w": (
        Region.EARS, Basis.RATIO, "tall, not blocky"),
    "rear_front_ratio": (
        Region.CRANIUM, Basis.RATIO,
        "skull mass behind the interface vs in front of it"),
}

#: Regions the anatomy contract carries no numeric band for. They are
#: emitted as UNKNOWN targets rather than omitted: a region that
#: silently vanishes from the spec vanishes from every error map.
UNBANDED_REGIONS = tuple(
    region for region in REGION_ORDER
    if region not in {entry[0] for entry in TARGET_TABLE.values()})


# ---------------------------------------------------------------------
# Building the target spec
# ---------------------------------------------------------------------


def _anatomy():
    try:
        from builder.v2 import feline_anatomy
    except ImportError as error:                     # pragma: no cover
        raise TargetError(
            "builder.v2.feline_anatomy is not importable; add "
            "blender_scripts to sys.path the way the v2 tests do"
        ) from error
    return feline_anatomy


def band_target(name: str, low: float, high: float, *, region: Region,
                basis: Basis, source: str, provenance: str,
                confidence: Confidence = Confidence.ESTIMATED,
                note: str | None = None) -> dict:
    """One banded target: a range plus a midpoint for point callers."""
    if not (math.isfinite(low) and math.isfinite(high)):
        raise TargetError(f"target {name!r} has a non-finite band")
    if low > high:
        raise TargetError(
            f"target {name!r} band is inverted: {low} > {high}")
    midpoint = (low + high) / 2.0
    record = measurement(name, midpoint, basis, confidence,
                         source=source, provenance=provenance,
                         note=note)
    record.update({
        "region": region.value,
        "low": float(low),
        "high": float(high),
        "value_is": "band midpoint, for callers that need a point; "
                    "the BAND is the gate",
    })
    return record


def unknown_target(name: str, *, region: Region, basis: Basis,
                   source: str, provenance: str) -> dict:
    """A quantity the evidence does not establish. Carries no value."""
    record = measurement(name, None, basis, Confidence.UNKNOWN,
                         source=source, provenance=provenance)
    record["region"] = region.value
    record["low"] = None
    record["high"] = None
    return record


def build_target_spec(package: dict | None = None, *,
                      regions=REGION_ORDER) -> dict:
    """The versioned target spec for a head campaign.

    `package` is a `factory.rc1.reference` package dict (taken as a
    plain dict so this module does not depend on that one). It is used
    for provenance only: the numeric bands come from the tracked
    anatomy contract, which is itself derived from the PRIMARY concept
    sheet. If a package is supplied, its PRIMARY entries are recorded
    as the evidence chain and its rights are carried through, so a
    campaign cannot lose sight of the originality constraint.
    """
    anatomy = _anatomy()
    wanted = tuple(Region(r) for r in regions)

    source = anatomy.REFERENCE
    provenance = (
        f"{anatomy.ANATOMY_VERSION} TARGETS, authored from the tracked "
        f"PRIMARY concept sheet as PROPORTION DIRECTION (sha256 "
        f"{anatomy.REFERENCE_SHA256[:12]}...); art direction, not a "
        f"pixel measurement of the sheet")

    targets: list[dict] = []
    for name, (region, basis, note) in sorted(TARGET_TABLE.items()):
        if region not in wanted:
            continue
        low, high = anatomy.TARGETS[name]
        targets.append(band_target(
            name, low, high, region=region, basis=basis,
            source=source, provenance=provenance,
            confidence=Confidence.ESTIMATED, note=note))

    for region in wanted:
        if region in UNBANDED_REGIONS:
            targets.append(unknown_target(
                f"{region.value}_band", region=region,
                basis=Basis.RATIO, source=source,
                provenance=(
                    f"{anatomy.ANATOMY_VERSION} carries no numeric "
                    f"band for the {region.value} region; recorded "
                    f"UNKNOWN so the region cannot silently drop out "
                    f"of an error map")))

    spec = {
        "schema_version": TARGET_SPEC_VERSION,
        "algorithm": algorithm("build_target_spec", "1.0.0", {
            "anatomy_version": anatomy.ANATOMY_VERSION,
            "regions": [r.value for r in wanted],
        }),
        "anatomy_version": anatomy.ANATOMY_VERSION,
        "reference": {"path": anatomy.REFERENCE,
                      "sha256": anatomy.REFERENCE_SHA256,
                      "role": anatomy.REFERENCE_ROLE},
        "frame": {"origin": "neck-interface centroid", "up": "+z",
                  "forward": "-y", "left": "+x"},
        "targets": targets,
    }
    if package is not None:
        spec["reference_package"] = {
            "campaign": package.get("campaign"),
            "rights": package.get("rights"),
            "primary_entries": sorted(
                entry["sha256"] for entry in package.get("entries", [])
                if entry.get("classification") == "PRIMARY"),
            "excluded_entries": sorted(
                entry["sha256"] for entry in package.get("entries", [])
                if entry.get("classification")
                == "EXCLUDED_FROM_DESIGN_TARGET"),
        }
    return spec


def target_digest(spec: dict) -> str:
    return digest(spec)


def targets_for_region(spec: dict, region) -> list[dict]:
    region = Region(region)
    return [record for record in spec["targets"]
            if record["region"] == region.value]


# ---------------------------------------------------------------------
# Observing a built avatar in the SAME vocabulary
# ---------------------------------------------------------------------


def _head_frame(avatar: dict):
    """Head-local vertices, grouped by AF-RC1 region.

    Origin is the frozen neck-interface centroid, on the centreline —
    the same frame the anatomy contract is written in, so an observed
    number and a target number mean the same thing.
    """
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    regions = avatar["regions"]
    centroid = avatar["interface"]["centroid"]
    origin = np.array([0.0, centroid[1], centroid[2]])
    local = verts - origin
    grouped: dict = {}
    for index, name in enumerate(regions):
        region = region_for_head_vertex(name)
        if region is not None:
            grouped.setdefault(region, []).append(index)
    if not grouped:
        raise TargetError("avatar carries no head vertices")
    return local, grouped


def _span(points: np.ndarray, axis: int) -> float:
    return float(points[:, axis].max() - points[:, axis].min())


#: Half-thickness of the z slab a level width is measured in, in
#: metres of head-local space before height scaling. Wide enough to
#: catch a lattice row, narrow enough not to blend two levels: the
#: closest pair of anatomy levels are 11 mm apart.
LEVEL_TOLERANCE_M = 0.004


def _principal_extents(points: np.ndarray) -> tuple[float, float]:
    """An appendage's own (long, broad) extents, via its principal
    axes.

    An ear is measured along ITS axes, not the world's. This ear leans
    outward in x and backward in y by design, so a world-axis extent
    would measure the lean rather than the shape: the same ear reads
    94 mm "wide" in x and 49 mm in y while its true broad axis is
    79 mm. Principal axes are architecture-independent — any ear-like
    appendage has a long axis and a broad one — and the extents are
    sign-invariant, so the eigenvector sign ambiguity cannot move the
    number.
    """
    centred = points - points.mean(axis=0)
    covariance = centred.T @ centred / len(centred)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    projected = centred @ vectors[:, order]
    return (float(np.ptp(projected[:, 0])),
            float(np.ptp(projected[:, 1])))


def _measure_eye_aperture(avatar: dict):
    """(width, height, slant_deg) of one eye aperture, from its RIM.

    Both head architectures expose an `aperture_rim` vertex loop in
    their metadata, but only 2.0.0 records an authored aperture size —
    1.x cut its apertures out of a grid and recorded no dimensions at
    all. Measuring the rim geometry directly is the only way a head
    that was REJECTED for slit eyes can be scored on its eyes, which
    is the whole point of the historical corpus.

    Width and height are the rim's extents along its own principal
    axes in the frontal (x, z) plane; the slant is that long axis's
    angle above horizontal. Returns None when no rim is exposed.
    """
    head = avatar.get("head") or {}
    eyes = (head.get("metadata") or {}).get("eyes") or {}
    head_verts = head.get("verts")
    if not eyes or not head_verts:
        return None
    side = sorted(eyes)[0]
    rim = eyes[side].get("aperture_rim")
    if not rim or len(rim) < 6:
        return None
    points = np.asarray([head_verts[i] for i in rim],
                        dtype=np.float64)[:, [0, 2]]
    centred = points - points.mean(axis=0)
    covariance = centred.T @ centred / len(centred)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    axes = vectors[:, order]
    projected = centred @ axes
    width = float(np.ptp(projected[:, 0]))
    height = float(np.ptp(projected[:, 1]))
    long_axis = axes[:, 0]
    # orient the long axis to point away from the centreline, so the
    # sign of the slant means "outer end up" rather than depending on
    # an arbitrary eigenvector sign
    if (long_axis[0] < 0) != (float(points[:, 0].mean()) < 0):
        long_axis = -long_axis
    slant = math.degrees(math.atan2(long_axis[1], abs(long_axis[0])))
    return width, height, slant


def _level_width(local: np.ndarray, indices, level: str,
                 height_scale: float,
                 tolerance: float = LEVEL_TOLERANCE_M):
    """Full width of the head in the slab at a named anatomy LEVEL.

    Returns `(width, Confidence)` or None.

    Widths are taken at LEVELS, not over region membership, because
    region membership makes some of them tautological: the AF-RC1 JAW
    region absorbs the head builder's `cheek` vertices, so a
    region-based "jaw width" would equal the face width by
    construction and `cheek_to_jaw_ratio` would be exactly 1.000 for
    every head ever built. Measuring in a slab at `jaw_angle` and
    `midface` reproduces the anatomy contract's own derived numbers
    exactly.

    THE FALLBACK, AND WHY IT IS ONLY AN ESTIMATE

    `feline_anatomy` was authored FOR the 2.0.0 architecture. The 1.x
    heads — the ones that were actually rejected, and therefore the
    ones the historical corpus most needs scored — predate it and lay
    their rows out differently, so the absolute slab is empty and
    every width would come back UNKNOWN. Since "the muzzle is blunt"
    and "there is no chin" are precisely why those heads were
    rejected, refusing to measure them would blind the corpus at the
    one place it matters.

    So when the absolute slab misses, the level is located
    PROPORTIONALLY within the head's own z extent instead, with a slab
    scaled to that extent. That is a real approximation — a head with
    a different vertical distribution will place the cheekbone
    slightly differently — so the result is returned as ESTIMATED, and
    `band_verdicts` reports the confidence alongside the verdict.
    """
    anatomy = _anatomy()
    if level not in anatomy.LEVELS:
        return None
    z = anatomy.LEVELS[level] * height_scale
    reach = tolerance * max(height_scale, 1e-9)
    slab = [i for i in indices if abs(local[i][2] - z) <= reach]
    if len(slab) >= 8:
        return (2.0 * float(np.abs(local[slab][:, 0]).max()),
                Confidence.MEASURED)

    z_lo = float(local[indices][:, 2].min())
    z_hi = float(local[indices][:, 2].max())
    span = z_hi - z_lo
    if span <= 0.0:
        return None
    fraction = anatomy.LEVELS[level] / anatomy.LEVELS["crown"]
    z_est = z_lo + fraction * span
    reach_est = 0.03 * span
    slab = [i for i in indices if abs(local[i][2] - z_est) <= reach_est]
    if len(slab) < 8:
        return None
    return (2.0 * float(np.abs(local[slab][:, 0]).max()),
            Confidence.ESTIMATED)


def observe(avatar: dict) -> dict:
    """Measure a BUILT avatar in the target vocabulary.

    Everything here is MEASURED from geometry in the head-local frame.
    A quantity that cannot be taken from this avatar is emitted
    UNKNOWN with no value rather than approximated.
    """
    local, grouped = _head_frame(avatar)
    head_indices = sorted(i for idx in grouped.values() for i in idx)
    ear_indices = grouped.get(Region.EARS, [])
    skull_indices = sorted(set(head_indices) - set(ear_indices))
    if not skull_indices:
        raise TargetError("avatar has no non-ear head geometry")

    skull = local[skull_indices]
    source = f"built avatar {avatar.get('version', '?')}"
    provenance = ("measured from the assembled mesh in head-local "
                  "space (origin = frozen neck-interface centroid)")

    def measured(name, value, basis, note=None,
                 confidence=Confidence.MEASURED):
        record = measurement(name, value, basis, confidence,
                             source=source, provenance=provenance,
                             note=note)
        record["region"] = TARGET_TABLE[name][0].value
        return record

    def unknown(name, reason):
        record = measurement(name, None, TARGET_TABLE[name][1],
                             Confidence.UNKNOWN, source=source,
                             provenance=reason)
        record["region"] = TARGET_TABLE[name][0].value
        return record

    anatomy = _anatomy()
    height_scale = float(
        avatar.get("head", {}).get("params", {}).get("height_scale",
                                                     1.0))
    out: list[dict] = []

    # the skull, as the anatomy contract measures it: from where the
    # mandible starts up to the crown, NOT down through the throat and
    # weld band (which would inflate it by a third and drag every
    # ratio built on it)
    jaw_base_z = anatomy.LEVELS["jaw_base"] * height_scale
    head_height = float(skull[:, 2].max()) - jaw_base_z
    if head_height > 0.0:
        out.append(measured("head_height_mm", head_height * 1000.0,
                            Basis.WORLD_M,
                            "crown down to the jaw_base level, the "
                            "anatomy contract's own definition"))
    else:
        out.append(unknown("head_height_mm",
                           "the skull does not reach above the "
                           "jaw_base level"))

    face = _level_width(local, skull_indices, "midface", height_scale)
    jaw_slab = _level_width(local, skull_indices, "jaw_angle",
                            height_scale)
    face_width = face[0] if face else None
    if face:
        out.append(measured("face_width_mm", face_width * 1000.0,
                            Basis.WORLD_M,
                            "width in the slab at the midface "
                            "(cheekbone) level", confidence=face[1]))
    else:
        out.append(unknown("face_width_mm",
                           "no geometry at the midface level, "
                           "absolute or proportional"))

    if face and jaw_slab:
        jaw_width = jaw_slab[0]
        # the weaker of the two confidences governs the derived pair
        pair = (Confidence.ESTIMATED
                if Confidence.ESTIMATED in (face[1], jaw_slab[1])
                else Confidence.MEASURED)
        out.append(measured("jaw_width_mm", jaw_width / face_width,
                            Basis.RATIO,
                            "width at the jaw_angle (gonial) level "
                            "as a fraction of the cheekbone width",
                            confidence=pair))
        out.append(measured("cheek_to_jaw_ratio",
                            face_width / jaw_width, Basis.RATIO,
                            "the inverted-triangle read",
                            confidence=pair))
    else:
        out.append(unknown("jaw_width_mm",
                           "no geometry at the jaw_angle level"))
        out.append(unknown("cheek_to_jaw_ratio",
                           "no geometry at the jaw_angle level"))

    # the MUZZLE mass alone. Whisker pads are a separate anatomical
    # mass and a separate AF-RC1 region; folding them in measures the
    # whole lower face and reads ~0.78 where the art direction wants
    # ~0.5. The anatomy contract's own check takes the whisker STATION
    # at the muzzle level, which is lattice-specific; the muzzle
    # region's own lateral extent is the architecture-independent
    # equivalent and agrees with it on the verdict.
    muzzle = grouped.get(Region.MUZZLE)
    if muzzle and face_width:
        muzzle_width = 2.0 * float(np.abs(local[muzzle][:, 0]).max())
        out.append(measured("muzzle_width_mm",
                            muzzle_width / face_width, Basis.RATIO,
                            "lateral extent of the muzzle mass as a "
                            "fraction of the cheekbone width"))
    else:
        out.append(unknown("muzzle_width_mm",
                           "no muzzle geometry, or no cheekbone "
                           "width to normalise by"))

    aperture = _measure_eye_aperture(avatar)
    if aperture is None:
        for name in ("eye_aperture_width_mm", "eye_aperture_height_mm",
                     "eye_slant_deg"):
            out.append(unknown(name, "this head architecture exposes "
                                     "no eye aperture rim"))
    else:
        width, height, slant = aperture
        note = ("measured from the aperture RIM vertices, not from a "
                "builder's authored parameter: the 1.x architecture "
                "records no aperture size, and a head rejected for "
                "slit eyes has to be scorable on its eyes")
        out.append(measured("eye_aperture_width_mm", width * 1000.0,
                            Basis.WORLD_M, note))
        out.append(measured("eye_aperture_height_mm", height * 1000.0,
                            Basis.WORLD_M, note))
        out.append(measured("eye_slant_deg", slant, Basis.DEGREES,
                            "angle of the aperture's long axis above "
                            "horizontal, outer end up"))

    chin = grouped.get(Region.CHIN)
    jaw = grouped.get(Region.JAW)
    if chin and jaw:
        # -y is forward, so the most forward point is the MINIMUM y
        chin_front = float(local[chin][:, 1].min())
        jaw_front = float(local[jaw][:, 1].min())
        out.append(measured("chin_projection_mm",
                            (jaw_front - chin_front) * 1000.0,
                            Basis.WORLD_M,
                            "how far the chin reaches forward of the "
                            "jaw's own forward extreme"))
    else:
        out.append(unknown("chin_projection_mm",
                           "no chin or no jaw geometry"))

    if ear_indices:
        ears = local[ear_indices]
        right = ears[ears[:, 0] > 0.0]
        one_ear = right if len(right) > 8 else ears
        ear_height, ear_width = _principal_extents(one_ear)
        out.append(measured("ear_height_mm", ear_height * 1000.0,
                            Basis.WORLD_M,
                            "extent along the ear's own long axis"))
        out.append(measured("ear_base_width_mm", ear_width * 1000.0,
                            Basis.WORLD_M,
                            "extent along the ear's own broad axis"))
        out.append(measured("ear_height_over_skull",
                            ear_height / head_height, Basis.RATIO))
        out.append(measured("ear_h_over_w", ear_height / ear_width,
                            Basis.RATIO))
    else:
        for name in ("ear_height_mm", "ear_base_width_mm",
                     "ear_height_over_skull", "ear_h_over_w"):
            out.append(unknown(name, "no ear geometry"))

    rear = float(skull[:, 1].max())
    front = float(-skull[:, 1].min())
    if front > 1e-9:
        out.append(measured("rear_front_ratio", rear / front,
                            Basis.RATIO,
                            "skull mass behind the interface origin "
                            "over the mass in front of it"))
    else:
        out.append(unknown("rear_front_ratio",
                           "the skull has no forward extent"))

    return {
        "schema_version": TARGET_SPEC_VERSION,
        "kind": "observed",
        "algorithm": algorithm("observe", "1.0.0", {}),
        "source": source,
        "frame": {"origin": "neck-interface centroid", "up": "+z",
                  "forward": "-y", "left": "+x"},
        "targets": sorted(out, key=lambda r: r["name"]),
    }


# ---------------------------------------------------------------------
# Band verdicts — the honest gate for an art-direction range
# ---------------------------------------------------------------------


def band_verdicts(spec: dict, observed: dict) -> dict:
    """Compare an observed spec against a banded target spec.

    Per target: whether the observation falls inside the band, how far
    outside it is (as a fraction of the band's own width, so a wide
    tolerance is not treated like a tight one), and which DIRECTION it
    must move. A bounded correction needs the direction.
    """
    targets = {r["name"]: r for r in spec["targets"]}
    actual = {r["name"]: r for r in observed["targets"]}
    results: dict = {}
    for name in sorted(targets):
        target = targets[name]
        entry = {"region": target["region"],
                 "basis": target["basis"]}
        if target["confidence"] == Confidence.UNKNOWN.value:
            entry.update({"verdict": "UNKNOWN",
                          "reason": "no banded target"})
            results[name] = entry
            continue
        if name not in actual:
            entry.update({"verdict": "UNKNOWN",
                          "reason": "not observed"})
            results[name] = entry
            continue
        record = actual[name]
        if record["confidence"] == Confidence.UNKNOWN.value:
            entry.update({"verdict": "UNKNOWN",
                          "reason": record["provenance"]})
            results[name] = entry
            continue
        if record["basis"] != target["basis"]:
            raise BasisError(
                f"target {name!r} is {target['basis']} but the "
                f"observation is {record['basis']}")
        low, high = target["low"], target["high"]
        value = float(record["value"])
        width = max(high - low, 1e-12)
        entry.update({"observed": value, "low": low, "high": high})
        if value < low:
            entry.update({
                "verdict": "BELOW",
                "band_error": (low - value) / width,
                "direction": Direction.INCREASE.value,
            })
        elif value > high:
            entry.update({
                "verdict": "ABOVE",
                "band_error": (value - high) / width,
                "direction": Direction.DECREASE.value,
            })
        else:
            entry.update({"verdict": "WITHIN", "band_error": 0.0,
                          "direction": Direction.NONE.value})
        results[name] = entry

    by_region: dict = {}
    for name, entry in results.items():
        by_region.setdefault(entry["region"], []).append(name)
    return {
        "algorithm": algorithm("band_verdicts", "1.0.0", {}),
        "targets": results,
        "by_region": {k: sorted(v) for k, v in sorted(by_region.items())},
        "outside_band": sorted(
            name for name, e in results.items()
            if e.get("verdict") in ("BELOW", "ABOVE")),
        "unknown": sorted(name for name, e in results.items()
                          if e.get("verdict") == "UNKNOWN"),
        "worst": max(
            (name for name, e in results.items()
             if e.get("band_error")),
            key=lambda n: results[n]["band_error"], default=None),
    }


# ---------------------------------------------------------------------
# The image/world firewall
# ---------------------------------------------------------------------


def convert_image_to_world(record: dict, camera: dict | None,
                           raster_px: float | None = None) -> dict:
    """Convert an image-space measurement into world space.

    Requires a calibrated camera carrying a `subject_scale`. Without
    one this raises: an image length has no world meaning, and
    inventing a scale would silently make an image-space target
    comparable to a world-space one — the exact failure
    `contracts.require_comparable` exists to prevent.

    THE CONVERSION DIVIDES, because `subject_scale` is NORMALISED
    IMAGE UNITS PER WORLD METRE. That is how `camera.camera()` defines
    it and how `camera.project` uses it::

        u = centre_u + subject_scale * x_world

    so recovering `x_world` is the inverse. This function multiplied
    for the whole of AF-RC1 and AF-RC1G Wave B2 (finding F1), on a
    docstring that called `subject_scale` "world units per pixel".
    Multiplying inflates a length by `subject_scale ** 2` — a factor
    of 6.51 for the `sheet_front` camera, which turns a 182 mm head
    into a 1186 mm one. `tests/unit/rc1/test_targets.py` now pins the
    direction against `camera.project` itself rather than against a
    hand-typed number, so the two cannot drift apart again.

    `IMAGE_PX` additionally needs `raster_px`, the width of the frame
    the pixels were measured in, because `subject_scale` is defined
    against the NORMALISED frame precisely so that a camera stays
    valid at any resolution. The camera therefore does not carry a
    raster size, and this refuses rather than assuming one — the same
    fail-closed stance as refusing without a camera. `IMAGE_NORM` is
    already in the camera's own units and needs no raster size.
    """
    basis = Basis(record["basis"])
    if basis not in (Basis.IMAGE_PX, Basis.IMAGE_NORM):
        raise BasisError(
            f"{record['name']!r} is already {basis.value}; there is "
            f"nothing to convert")
    if not camera:
        raise BasisError(
            f"converting {record['name']!r} from {basis.value} to "
            f"world space requires a calibrated camera; AF-RC1 does "
            f"not guess a scale")
    scale = camera.get("subject_scale")
    if not scale or not math.isfinite(float(scale)) or float(scale) <= 0:
        raise BasisError(
            f"camera carries no usable subject_scale; cannot convert "
            f"{record['name']!r}")
    if record["value"] is None:
        raise BasisError(
            f"{record['name']!r} is UNKNOWN and has no value to "
            f"convert")

    normalised, frame_note = float(record["value"]), ""
    if basis is Basis.IMAGE_PX:
        if raster_px is None or not math.isfinite(float(raster_px)) \
                or float(raster_px) <= 0:
            raise BasisError(
                f"converting {record['name']!r} from IMAGE_PX needs "
                f"raster_px, the frame width the pixels were measured "
                f"in: subject_scale is per NORMALISED frame, so a "
                f"pixel count alone does not determine a world length. "
                f"AF-RC1 does not assume a resolution")
        normalised = normalised / float(raster_px)
        frame_note = f"; normalised by raster_px {float(raster_px):g}"

    converted = measurement(
        record["name"], normalised / float(scale),
        Basis.WORLD_M, Confidence(record["confidence"]),
        source=record["source"],
        provenance=(f"{record['provenance']}; converted from "
                    f"{basis.value}{frame_note} through camera "
                    f"{camera.get('digest', '<undigested>')} by "
                    f"DIVIDING by subject_scale "
                    f"{float(scale):g} (normalised image units per "
                    f"world metre)"),
        note=record.get("note"))
    converted["region"] = record.get("region")
    converted["converted_through_camera"] = camera.get("digest")
    return converted
