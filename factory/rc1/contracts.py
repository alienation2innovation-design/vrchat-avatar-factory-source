"""AF-RC1 FROZEN COMMON CONTRACT — the shared vocabulary.

Every AF-RC1 module (reference package, target spec, camera
calibration, comparator, regional error map, iteration ledger, dry-run
harness) depends on this module and on nothing else of each other's.
It is frozen BEFORE those modules are written so they can be built
concurrently by separate owners without editing shared source.

The rules this module enforces, rather than merely documents:

  1. CONFIDENCE IS NEVER INVENTED. Every measurement declares
     MEASURED, ESTIMATED or UNKNOWN, and an UNKNOWN measurement may
     not carry a value.
  2. IMAGE SPACE AND WORLD SPACE NEVER MIX IMPLICITLY. Every scalar
     carries a Basis. Comparing or combining two scalars of different
     bases raises; converting between them is always explicit and
     always records the camera that authorised the conversion.
  3. ONE CANONICALISATION. Everything that is digested is digested by
     `canonical_json`/`digest` here, so a digest computed in one
     module is the same digest computed in another.
  4. NO HIDDEN AGGREGATE SCORE. There is no single "similarity"
     number in this contract. A comparison result is a per-region
     record; any roll-up must be built explicitly by a caller that
     names its own weighting.
  5. RIGHTS ARE FAIL-CLOSED. An operation that needs a rights mode it
     was not granted raises `RightsError`; there is no default that
     silently permits reproduction.

Versioning: every algorithm and schema in AF-RC1 carries its own
version string. `CONTRACT_VERSION` below covers only this vocabulary.
Changing an enum member, a region name, a basis rule or the
canonicalisation is a breaking change and must bump it.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from enum import Enum
from typing import Any, Iterable, Mapping

CONTRACT_VERSION = "af-rc1-contract-0.1.0"


class RC1Error(RuntimeError):
    """Base class for every AF-RC1 contract violation."""


class RightsError(RC1Error):
    """A rights mode does not permit the requested operation."""


class BasisError(RC1Error):
    """Image-space and world-space quantities were mixed."""


class ConfidenceError(RC1Error):
    """A measurement's confidence and value disagree."""


class ImmutabilityError(RC1Error):
    """An attempt to overwrite frozen evidence."""


# ---------------------------------------------------------------------
# Rights
# ---------------------------------------------------------------------


class RightsMode(str, Enum):
    """What a reference package is allowed to make us build.

    OWNED_ORIGINAL
        The references are the user's own work (including AI-generated
        art made at their direction). Convergence may pursue the art
        direction fully, subject to any recorded originality
        constraint. This is the Lord Beeruz campaign's mode.

    LICENSED_EXACT_REPRODUCTION
        Rights records explicitly support reproducing the depicted
        character. Only this mode permits an exact-reconstruction
        campaign, and only when `RightsRecord.exact_reproduction` is
        also true. It is NEVER inferred.

    INSPIRATION_ONLY
        The references may steer style and proportion direction but
        must not be converged toward as a likeness. Silhouette and
        landmark targets may be used as loose direction; a campaign
        may not optimise similarity as its objective.

    PERSONAL_FAN_BUILD
        A non-commercial personal build. Reproduction is permitted for
        the owner's private use; commercial promotion is refused.
    """

    OWNED_ORIGINAL = "OWNED_ORIGINAL"
    LICENSED_EXACT_REPRODUCTION = "LICENSED_EXACT_REPRODUCTION"
    INSPIRATION_ONLY = "INSPIRATION_ONLY"
    PERSONAL_FAN_BUILD = "PERSONAL_FAN_BUILD"


#: Modes under which a campaign may optimise toward a LIKENESS of the
#: depicted character. Everything else may only use the references as
#: proportion/style direction.
_LIKENESS_MODES = frozenset({
    RightsMode.LICENSED_EXACT_REPRODUCTION,
    RightsMode.PERSONAL_FAN_BUILD,
})

#: Modes under which the produced avatar may be offered commercially
#: WITHOUT an additional human clearance step recorded on the campaign.
_COMMERCIAL_MODES = frozenset({
    RightsMode.OWNED_ORIGINAL,
    RightsMode.LICENSED_EXACT_REPRODUCTION,
})


def require_mode(mode: RightsMode, allowed: Iterable[RightsMode],
                 operation: str) -> None:
    """Fail closed unless `mode` is explicitly in `allowed`."""
    allowed = frozenset(allowed)
    if mode not in allowed:
        raise RightsError(
            f"{operation!r} is not permitted under rights mode "
            f"{mode.value}; permitted modes: "
            f"{sorted(m.value for m in allowed)}")


def require_likeness_convergence(mode: RightsMode,
                                 exact_reproduction: bool) -> None:
    """Gate the one operation that must never be granted by accident:
    optimising a candidate toward the LIKENESS of a depicted
    character. Requires both a likeness-capable mode AND an explicit
    `exact_reproduction` flag on the rights record."""
    require_mode(mode, _LIKENESS_MODES,
                 "likeness convergence (exact reconstruction)")
    if not exact_reproduction:
        raise RightsError(
            "likeness convergence requires rights records that "
            "explicitly set exact_reproduction=true; the mode alone "
            "is not sufficient")


def permits_commercial_use(mode: RightsMode) -> bool:
    """Whether the mode alone clears commercial use. A False result is
    not a refusal — it means a human clearance record is required."""
    return mode in _COMMERCIAL_MODES


# ---------------------------------------------------------------------
# Confidence
# ---------------------------------------------------------------------


class Confidence(str, Enum):
    """How a number came to exist. There is no numeric confidence in
    AF-RC1: a fabricated 0.73 would be indistinguishable from a real
    one, so the contract records provenance instead."""

    #: read directly off a reference image or a built mesh
    MEASURED = "MEASURED"
    #: derived from a MEASURED quantity plus a stated assumption
    ESTIMATED = "ESTIMATED"
    #: the reference does not show this; no value may be carried
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------
# Bases — the image/world firewall
# ---------------------------------------------------------------------


class Basis(str, Enum):
    """The space and unit a scalar lives in.

    IMAGE_PX     pixels in one specific reference or render image
    IMAGE_NORM   fraction of that image's subject height (scale-free,
                 but still IMAGE space: it depends on the camera)
    WORLD_M      metres in head-local or avatar-local world space
    RATIO        a dimensionless ratio of two same-basis lengths
    DEGREES      an angle
    COUNT        an integer count
    """

    IMAGE_PX = "IMAGE_PX"
    IMAGE_NORM = "IMAGE_NORM"
    WORLD_M = "WORLD_M"
    RATIO = "RATIO"
    DEGREES = "DEGREES"
    COUNT = "COUNT"


_IMAGE_BASES = frozenset({Basis.IMAGE_PX, Basis.IMAGE_NORM})
_WORLD_BASES = frozenset({Basis.WORLD_M})


def is_image_basis(basis: Basis) -> bool:
    return basis in _IMAGE_BASES


def is_world_basis(basis: Basis) -> bool:
    return basis in _WORLD_BASES


def require_same_basis(a: Basis, b: Basis, operation: str) -> Basis:
    """Comparing or differencing two scalars requires an identical
    basis. This is the firewall: a 46 mm muzzle and a 46 px muzzle
    must never silently subtract."""
    if a is not b:
        raise BasisError(
            f"{operation!r} mixes basis {a.value} with {b.value}; "
            f"image-space and world-space quantities must be "
            f"converted explicitly through a calibrated camera")
    return a


def require_comparable(a: Basis, b: Basis, operation: str) -> Basis:
    """Looser than `require_same_basis`: permits IMAGE_PX against
    IMAGE_PX only, but explicitly refuses any image/world pairing even
    when both sides are lengths."""
    if is_image_basis(a) != is_image_basis(b):
        raise BasisError(
            f"{operation!r} compares an image-space quantity "
            f"({a.value}) with a world-space one ({b.value})")
    return require_same_basis(a, b, operation)


# ---------------------------------------------------------------------
# Regions — the shared anatomical vocabulary
# ---------------------------------------------------------------------


class Region(str, Enum):
    """The regions AF-RC1 attributes error to.

    These deliberately mirror `builder.v2.feline_anatomy`'s anatomy so
    that a failing region maps onto parameters a correction worker can
    actually own. They are NOT a second vocabulary.
    """

    CRANIUM = "cranium"
    BROW = "brow"
    EYES = "eyes"
    NOSE = "nose"
    MUZZLE = "muzzle"
    WHISKER_PADS = "whisker_pads"
    MOUTH = "mouth"
    JAW = "jaw"
    CHIN = "chin"
    EARS = "ears"
    NECK = "neck"


#: Deterministic ordering for every serialised per-region structure.
#: Roughly top-of-skull to neck, face before sides.
REGION_ORDER: tuple[Region, ...] = (
    Region.CRANIUM,
    Region.BROW,
    Region.EYES,
    Region.NOSE,
    Region.MUZZLE,
    Region.WHISKER_PADS,
    Region.MOUTH,
    Region.JAW,
    Region.CHIN,
    Region.EARS,
    Region.NECK,
)

#: Maps a `feline_head2` vertex-region name onto an AF-RC1 Region.
#: Every region name the head builder can emit must appear here, so a
#: new head architecture cannot silently drop out of attribution.
HEAD_REGION_MAP: Mapping[str, Region] = {
    "skin": Region.CRANIUM,
    "muzzle": Region.MUZZLE,
    "whisker_pad": Region.WHISKER_PADS,
    "nose": Region.NOSE,
    "brow": Region.BROW,
    "cheek": Region.JAW,
    "jaw": Region.JAW,
    "chin": Region.CHIN,
    "eye_lid": Region.EYES,
    "eye_rim": Region.EYES,
    "eye_socket": Region.EYES,
    "lip": Region.MOUTH,
    "oral_cavity": Region.MOUTH,
    "ear_outer": Region.EARS,
    "ear_inner": Region.EARS,
    "neck_interface": Region.NECK,
}


def region_for_head_vertex(region_name: str) -> Region | None:
    """The AF-RC1 region a head vertex belongs to, or None for body
    vertices. Raises on an UNKNOWN head region name rather than
    guessing — an unmapped region would silently vanish from every
    error map, which is exactly the failure this contract exists to
    prevent."""
    if region_name == "body":
        return None
    try:
        return HEAD_REGION_MAP[region_name]
    except KeyError:
        raise RC1Error(
            f"head vertex region {region_name!r} has no AF-RC1 region "
            f"mapping; add it to HEAD_REGION_MAP (an unmapped region "
            f"would disappear from every error map)") from None


# ---------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------


class ViewRole(str, Enum):
    """What a reference view or a render shows."""

    FRONT = "front"
    THREE_QUARTER = "three_quarter"
    PROFILE = "profile"
    BACK = "back"
    TOP = "top"
    DETAIL = "detail"


VIEW_ORDER: tuple[ViewRole, ...] = (
    ViewRole.FRONT,
    ViewRole.THREE_QUARTER,
    ViewRole.PROFILE,
    ViewRole.BACK,
    ViewRole.TOP,
    ViewRole.DETAIL,
)


# ---------------------------------------------------------------------
# Verdicts, priorities and stop reasons
# ---------------------------------------------------------------------


class Verdict(str, Enum):
    """A region's state in one iteration."""

    PASS = "PASS"
    FAIL = "FAIL"
    #: passing, and therefore defended: a correction that breaks it is
    #: rejected even if it improves its own target region
    PROTECTED = "PROTECTED"
    #: was passing in the parent, is failing now
    REGRESSED = "REGRESSED"
    #: no trustworthy measurement exists for this region
    UNKNOWN = "UNKNOWN"


class Direction(str, Enum):
    """Which way a failing region has to move. A bounded correction
    task needs a direction, not just a magnitude."""

    INCREASE = "INCREASE"
    DECREASE = "DECREASE"
    RESHAPE = "RESHAPE"
    NONE = "NONE"


class ThresholdState(str, Enum):
    """How much authority a threshold has. Thresholds start
    EXPERIMENTAL and may only become PRODUCTION on recorded evidence
    of the distribution they separate."""

    EXPERIMENTAL = "EXPERIMENTAL"
    CALIBRATING = "CALIBRATING"
    PRODUCTION = "PRODUCTION"


class StopReason(str, Enum):
    """Why a convergence campaign stopped."""

    CONVERGED = "CONVERGED"
    MAX_ITERATIONS = "MAX_ITERATIONS"
    NO_PROGRESS = "NO_PROGRESS"
    OSCILLATION = "OSCILLATION"
    ARCHITECTURE_LIMIT = "ARCHITECTURE_LIMIT"
    REFERENCE_CONFLICT = "REFERENCE_CONFLICT"
    RIGHTS_BLOCK = "RIGHTS_BLOCK"
    TECHNICAL_QA_FAIL = "TECHNICAL_QA_FAIL"
    HUMAN_REVIEW_REQUIRED = "HUMAN_REVIEW_REQUIRED"


# ---------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,63}$")


def measurement(name: str, value: float | int | None, basis: Basis,
                confidence: Confidence, source: str,
                provenance: str, view: ViewRole | None = None,
                note: str | None = None) -> dict:
    """Build one measurement record.

    Enforces the contract rather than trusting the caller:

      - UNKNOWN carries no value; MEASURED/ESTIMATED must carry one.
      - an image-basis measurement must name the view it was read in.
      - NaN and infinity are refused outright: they poison every
        downstream comparison silently.
      - `source` names the artefact the number came from (a reference
        file, a render, a mesh); `provenance` says how it was
        obtained. Neither may be empty — a number with no traceable
        origin is exactly the "invented confidence" this forbids.
    """
    if not _NAME_RE.match(name):
        raise RC1Error(
            f"measurement name {name!r} must be lower_snake_case, "
            f"2-64 chars")
    basis = Basis(basis)
    confidence = Confidence(confidence)
    if confidence is Confidence.UNKNOWN:
        if value is not None:
            raise ConfidenceError(
                f"measurement {name!r} is UNKNOWN but carries value "
                f"{value!r}; an unknown quantity has no value")
    else:
        if value is None:
            raise ConfidenceError(
                f"measurement {name!r} is {confidence.value} but "
                f"carries no value")
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            raise RC1Error(
                f"measurement {name!r} value is not finite ({value!r})")
    if not source or not source.strip():
        raise RC1Error(f"measurement {name!r} has no source")
    if not provenance or not provenance.strip():
        raise RC1Error(f"measurement {name!r} has no provenance")
    if is_image_basis(basis) and view is None:
        raise BasisError(
            f"measurement {name!r} is in image space ({basis.value}) "
            f"but names no view; an image-space number is meaningless "
            f"without the view it was read in")
    record = {
        "name": name,
        "value": value,
        "basis": basis.value,
        "confidence": confidence.value,
        "source": source,
        "provenance": provenance,
        "view": view.value if view is not None else None,
    }
    if note:
        record["note"] = note
    return record


def usable(record: Mapping[str, Any]) -> bool:
    """Whether a measurement may drive a gate. UNKNOWN never can."""
    return record.get("confidence") != Confidence.UNKNOWN.value


# ---------------------------------------------------------------------
# Canonicalisation and digests — ONE implementation, shared
# ---------------------------------------------------------------------

#: Floats are rounded to this many decimals before digesting. Chosen
#: so that metre-scale geometry is distinguished at the nanometre and
#: normalised image metrics at 1e-9 of the frame, while last-bit
#: float noise from a different interpreter cannot change a digest.
DIGEST_DECIMALS = 9


def _canonicalise(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise RC1Error(
                f"refusing to digest non-finite float {value!r}")
        rounded = round(value, DIGEST_DECIMALS)
        # normalise -0.0 to 0.0 so sign-of-zero cannot split a digest
        return rounded + 0.0 if rounded == 0 else rounded
    if isinstance(value, Mapping):
        return {str(k): _canonicalise(v)
                for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canonicalise(v) for v in value]
    if value is None or isinstance(value, str):
        return value
    raise RC1Error(
        f"{type(value).__name__} is not canonicalisable; AF-RC1 "
        f"evidence must be JSON-native")


def canonical_json(payload: Any) -> str:
    """The single canonical serialisation used everywhere in AF-RC1.

    Sorted keys, no insignificant whitespace, floats rounded to
    DIGEST_DECIMALS, -0.0 normalised, non-finite refused. Two modules
    that canonicalise the same logical payload produce the same bytes
    on any interpreter."""
    return json.dumps(_canonicalise(payload), sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def digest(payload: Any) -> str:
    """SHA-256 of `canonical_json(payload)`."""
    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")).hexdigest()


def file_digest(path) -> str:
    """SHA-256 of a file's bytes, streamed. Reference binding uses
    this; it must match the hashes already recorded in
    `assets/reference/lord-beeruz/MANIFEST.json`."""
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def short(digest_hex: str, length: int = 8) -> str:
    """The short form used in directory names and reports."""
    if len(digest_hex) < length:
        raise RC1Error(f"digest {digest_hex!r} is too short")
    return digest_hex[:length]


# ---------------------------------------------------------------------
# Algorithm versioning
# ---------------------------------------------------------------------


def algorithm(name: str, version: str, params: Mapping[str, Any]
              ) -> dict:
    """Every metric records the algorithm and the exact parameters that
    produced it, so a threshold can never be moved by an unversioned
    behaviour change."""
    if not _NAME_RE.match(name):
        raise RC1Error(f"algorithm name {name!r} must be "
                       f"lower_snake_case")
    if not re.match(r"^\d+\.\d+\.\d+$", version):
        raise RC1Error(f"algorithm version {version!r} must be "
                       f"semver-like MAJOR.MINOR.PATCH")
    return {"algorithm": name, "version": version,
            "params": _canonicalise(dict(params)),
            "contract": CONTRACT_VERSION}


#: Third-party libraries AF-RC1 permits inside a PASS/FAIL calculation,
#: with the exact pins recorded in pyproject's `qa` extra. Anything not
#: listed here may not influence a gate. Adding an entry requires a
#: pin, a determinism argument and a commercial-licence check.
GATE_DEPENDENCIES: Mapping[str, str] = {
    "numpy": "2.2.6",
}


def assert_gate_dependencies() -> dict:
    """Verify at runtime that every library allowed to move a gate is
    present at its exact pin. An unpinned metric library silently
    moving a threshold is a stop condition, so this is checked rather
    than trusted."""
    import importlib

    observed = {}
    for name, pin in sorted(GATE_DEPENDENCIES.items()):
        module = importlib.import_module(name)
        found = getattr(module, "__version__", None)
        observed[name] = found
        if found != pin:
            raise RC1Error(
                f"{name} is pinned at {pin} for AF-RC1 gate "
                f"calculations but {found!r} is installed; a gate may "
                f"not depend on an unpinned library version")
    return observed
